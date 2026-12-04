// PSD2Live Pure WebGPU Player (`stage/p2l.js` v9.0.0 — WGSL + WebGPU, zero WebGL fallback).
// Plays a .p2lrt rig with the PSD2Live WebAssembly runtime on a pure WebGPU canvas.
// MIT License.
//
//   import { P2LPlayer } from "./p2l.js";
//   const player = await P2LPlayer.create(canvas, "p2l_runtime.wasm", "model.p2lrt");
//
// Drawing follows p2l_runtime.h ("Drawing") on premultiplied color in WebGPU:
// - Normal over and Cubism add/multiply use fixed-function GPU blend states.
// - All other W3C color blend + Porter-Duff/conjoint/disjoint alpha pairs copy the active target's
//   bounding rect into a destination texture and composite pixel-exact via textureLoad in WGSL.
// - Isolated groups render into cleared offscreen layer textures, then composite onto their parent.
// - Clip masks write 1 into a depth24plus-stencil8 attachment where alpha >= 0.5, then test equal/not-equal.

import { extractIrisGlossFromRegion } from "./modules/iris_gloss.js";

const BLINK = 1, BREATH = 2, LOOK = 4, LIP_SYNC = 8;

const WGSL_COMMON = /* wgsl */ `
struct DrawUniforms {
  view: vec4<f32>,      // sx, sy, ox, oy
  multiply: vec4<f32>,  // mul.rgb, opacity
  screen: vec4<f32>,    // scr.rgb, maskThreshold
  modes: vec4<i32>,     // colorBlend, alphaBlend, 0, 0
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct MeshOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_mesh(@location(0) position: vec2<f32>, @location(1) uv: vec2<f32>) -> MeshOut {
  var out: MeshOut;
  out.pos = vec4<f32>(position * u.view.xy + u.view.zw, 0.0, 1.0);
  out.uv = uv;
  return out;
}

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var q = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0,  1.0),
  );
  return vec4<f32>(q[vid], 0.0, 1.0);
}
`;

const WGSL_COMPOSITE_FN = /* wgsl */ `
fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.3, 0.59, 0.11)); }

fn clipColor(cIn: vec3<f32>) -> vec3<f32> {
  var c = cIn;
  let l = lum(c);
  let n = min(c.r, min(c.g, c.b));
  let x = max(c.r, max(c.g, c.b));
  if (n < 0.0) { c = l + (c - l) * l / (l - n); }
  if (x > 1.0) { c = l + (c - l) * (1.0 - l) / (x - l); }
  return c;
}

fn setLum(c: vec3<f32>, l: f32) -> vec3<f32> { return clipColor(c + vec3<f32>(l - lum(c))); }

fn sat(c: vec3<f32>) -> f32 { return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b)); }

fn setSat(c: vec3<f32>, s: f32) -> vec3<f32> {
  let lo = min(c.r, min(c.g, c.b));
  let hi = max(c.r, max(c.g, c.b));
  if (hi > lo) { return (c - vec3<f32>(lo)) * s / (hi - lo); }
  return vec3<f32>(0.0);
}

fn hardLight(b: f32, s: f32) -> f32 {
  if (s <= 0.5) { return b * 2.0 * s; }
  let t = 2.0 * s - 1.0;
  return b + t - b * t;
}

fn softLightD(b: f32) -> f32 {
  if (b <= 0.25) { return ((16.0 * b - 12.0) * b + 4.0) * b; }
  return sqrt(b);
}

fn separable(b: f32, s: f32, cb: i32) -> f32 {
  if (cb == 1 || cb == 3 || cb == 4) { return min(1.0, b + s); }
  if (cb == 2 || cb == 6) { return b * s; }
  if (cb == 5) { return min(b, s); }
  if (cb == 7) {
    if (b >= 1.0) { return 1.0; }
    if (s <= 0.0) { return 0.0; }
    return 1.0 - min(1.0, (1.0 - b) / s);
  }
  if (cb == 8) { return max(0.0, b + s - 1.0); }
  if (cb == 9) { return max(b, s); }
  if (cb == 10) { return b + s - b * s; }
  if (cb == 11) {
    if (b <= 0.0) { return 0.0; }
    if (s >= 1.0) { return 1.0; }
    return min(1.0, b / (1.0 - s));
  }
  if (cb == 12) { return hardLight(s, b); }
  if (cb == 13) {
    if (s <= 0.5) { return b - (1.0 - 2.0 * s) * b * (1.0 - b); }
    return b + (2.0 * s - 1.0) * (softLightD(b) - b);
  }
  if (cb == 14) { return hardLight(b, s); }
  if (cb == 15) { return clamp(b + 2.0 * s - 1.0, 0.0, 1.0); }
  return s;
}

fn blendColor(b: vec3<f32>, s: vec3<f32>, cb: i32) -> vec3<f32> {
  if (cb == 16) { return setLum(setSat(s, sat(b)), lum(b)); }
  if (cb == 17) { return setLum(s, lum(b)); }
  return vec3<f32>(separable(b.r, s.r, cb), separable(b.g, s.g, cb), separable(b.b, s.b, cb));
}

fn compositeOver(s: vec4<f32>, d: vec4<f32>, colorBlend: i32, alphaBlend: i32) -> vec4<f32> {
  var o: vec4<f32>;
  if (colorBlend == 1) {
    o = vec4<f32>(s.rgb + d.rgb, d.a);
  } else if (colorBlend == 2) {
    o = vec4<f32>(s.rgb * d.rgb + d.rgb * (1.0 - s.a), d.a);
  } else if (colorBlend == 0 && alphaBlend == 0) {
    o = s + d * (1.0 - s.a);
  } else {
    let sa = s.a;
    let da = d.a;
    let cs = select(vec3<f32>(0.0), clamp(s.rgb / sa, vec3<f32>(0.0), vec3<f32>(1.0)), sa > 0.0);
    let cb = select(vec3<f32>(0.0), clamp(d.rgb / da, vec3<f32>(0.0), vec3<f32>(1.0)), da > 0.0);
    var p = sa * da;
    if (alphaBlend == 3) { p = min(sa, da); }
    else if (alphaBlend == 4) { p = max(sa + da - 1.0, 0.0); }
    let w = select(0.0, p / sa, sa > 0.0);
    let m = (1.0 - w) * cs + w * blendColor(cb, cs, colorBlend);
    var fa = 1.0;
    var fb = 1.0 - sa;
    if (alphaBlend == 1) { fa = da; }
    else if (alphaBlend == 2) { fa = 0.0; }
    else if (alphaBlend == 3) { fb = select(1.0 - sa / da, 0.0, da <= 0.0 || sa >= da); }
    else if (alphaBlend == 4) { fb = select(min(1.0, (1.0 - sa) / da), 0.0, da <= 0.0); }
    o = vec4<f32>(sa * fa * m + da * fb * cb, sa * fa + da * fb);
  }
  return clamp(o, vec4<f32>(0.0), vec4<f32>(1.0));
}
`;

const WGSL_MESH = WGSL_COMMON + /* wgsl */ `
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
  var c = textureSample(tex, samp, in.uv);
  if (u.screen.w > 0.0) {
    if (c.a < u.screen.w) { discard; }
    return vec4<f32>(0.0);
  }
  c = vec4<f32>(c.rgb * u.multiply.rgb, c.a);
  c = vec4<f32>(c.rgb + u.screen.rgb * c.a - c.rgb * u.screen.rgb, c.a);
  return c * u.multiply.w;
}
`;

const WGSL_MESH_COMPOSITE = WGSL_COMMON + WGSL_COMPOSITE_FN + /* wgsl */ `
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
@group(1) @binding(2) var destination: texture_2d<f32>;

@fragment
fn fs_mesh_comp(in: MeshOut) -> @location(0) vec4<f32> {
  var c = textureSample(tex, samp, in.uv);
  c = vec4<f32>(c.rgb * u.multiply.rgb, c.a);
  c = vec4<f32>(c.rgb + u.screen.rgb * c.a - c.rgb * u.screen.rgb, c.a);
  c = c * u.multiply.w;
  let d = textureLoad(destination, vec2<i32>(in.pos.xy), 0);
  return compositeOver(c, d, u.modes.x, u.modes.y);
}
`;

const WGSL_GROUP = WGSL_COMMON + /* wgsl */ `
@group(1) @binding(0) var layerTex: texture_2d<f32>;

@fragment
fn fs_group(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let l = textureLoad(layerTex, vec2<i32>(pos.xy), 0) * u.multiply.w;
  var c = select(vec3<f32>(0.0), clamp(l.rgb / l.a, vec3<f32>(0.0), vec3<f32>(1.0)), l.a > 0.0);
  c = c * u.multiply.rgb;
  c = c + u.screen.rgb - c * u.screen.rgb;
  return vec4<f32>(c * l.a, l.a);
}
`;

const WGSL_GROUP_COMPOSITE = WGSL_COMMON + WGSL_COMPOSITE_FN + /* wgsl */ `
@group(1) @binding(0) var layerTex: texture_2d<f32>;
@group(1) @binding(1) var destination: texture_2d<f32>;

@fragment
fn fs_group_comp(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let xy = vec2<i32>(pos.xy);
  let l = textureLoad(layerTex, xy, 0) * u.multiply.w;
  var c = select(vec3<f32>(0.0), clamp(l.rgb / l.a, vec3<f32>(0.0), vec3<f32>(1.0)), l.a > 0.0);
  c = c * u.multiply.rgb;
  c = c + u.screen.rgb - c * u.screen.rgb;
  let s = vec4<f32>(c * l.a, l.a);
  let d = textureLoad(destination, xy, 0);
  return compositeOver(s, d, u.modes.x, u.modes.y);
}
`;

const WGSL_MIPMAP = /* wgsl */ `
struct MipOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_mip(@builtin(vertex_index) vid: u32) -> MipOut {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var u = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(2.0, 1.0), vec2<f32>(0.0, -1.0));
  var o: MipOut;
  o.pos = vec4<f32>(p[vid], 0.0, 1.0);
  o.uv = u[vid];
  return o;
}

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSamp: sampler;

@fragment
fn fs_mip(in: MipOut) -> @location(0) vec4<f32> {
  return textureSample(srcTex, srcSamp, in.uv);
}
`;

function fixedFunction(blend, alphaBlend) {
  return blend === 1 || blend === 2 || (blend === 0 && alphaBlend === 0);
}

// Shared singleton GPUDevice + compiled shader modules so switching characters is instant and leak-free.
let sharedGpuPromise = null;

async function getSharedWebGPU() {
  if (sharedGpuPromise) return sharedGpuPromise;
  sharedGpuPromise = (async () => {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      throw new Error("当前浏览器不支持 WebGPU（本站已切换纯 WebGPU 架构，无 WebGL 兜底）。请使用 Chrome 113+ / Edge 113+ / Safari 18+。");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("未检测到可用的 WebGPU 图形适配器（GPU Adapter unavailable）。");
    }
    const device = await adapter.requestDevice();
    device.lost.then(() => { sharedGpuPromise = null; });
    const format = navigator.gpu.getPreferredCanvasFormat();

    const uniformBgl = device.createBindGroupLayout({
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 64 },
      }],
    });
    const meshTexBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    const meshCompBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const groupTexBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const groupCompBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });

    const layouts = {
      mesh: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, meshTexBgl] }),
      meshComp: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, meshCompBgl] }),
      group: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, groupTexBgl] }),
      groupComp: device.createPipelineLayout({ bindGroupLayouts: [uniformBgl, groupCompBgl] }),
    };
    const modules = {
      mesh: device.createShaderModule({ code: WGSL_MESH }),
      meshComp: device.createShaderModule({ code: WGSL_MESH_COMPOSITE }),
      group: device.createShaderModule({ code: WGSL_GROUP }),
      groupComp: device.createShaderModule({ code: WGSL_GROUP_COMPOSITE }),
    };

    const mipMod = device.createShaderModule({ code: WGSL_MIPMAP });
    const mipPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: mipMod, entryPoint: "vs_mip" },
      fragment: { module: mipMod, entryPoint: "fs_mip", targets: [{ format: "rgba8unorm" }] },
      primitive: { topology: "triangle-list" },
    });
    const mipSampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
    const linearSampler = device.createSampler({
      minFilter: "linear",
      magFilter: "linear",
      mipmapFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
      maxAnisotropy: 4,
    });
    const noMipSampler = device.createSampler({
      minFilter: "linear",
      magFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    return {
      adapter,
      adapterInfo: adapter.info || {},
      device,
      format,
      uniformBgl,
      meshTexBgl,
      meshCompBgl,
      groupTexBgl,
      groupCompBgl,
      layouts,
      modules,
      mipPipeline,
      mipSampler,
      linearSampler,
      noMipSampler,
      pipelines: new Map(),
    };
  })().catch((err) => {
    sharedGpuPromise = null;
    throw err;
  });
  return sharedGpuPromise;
}

function gpuBlendState(mode) {
  if (mode === 1) {
    return {
      color: { srcFactor: "one", dstFactor: "one", operation: "add" },
      alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
    };
  }
  if (mode === 2) {
    return {
      color: { srcFactor: "dst", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
    };
  }
  return {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
}

function getOrCreatePipeline(gpu, kind, blendMode, cull, stencilMode) {
  const key = `${kind}|${blendMode}|${cull ? 1 : 0}|${stencilMode}`;
  let pipe = gpu.pipelines.get(key);
  if (pipe) return pipe;

  const isMesh = kind === "mesh" || kind === "meshComp";
  const isComp = kind === "meshComp" || kind === "groupComp";
  const isMaskWrite = stencilMode === "write";

  const stencilFace = isMaskWrite
    ? { compare: "always", failOp: "keep", depthFailOp: "keep", passOp: "replace" }
    : stencilMode === "equal"
      ? { compare: "equal", failOp: "keep", depthFailOp: "keep", passOp: "keep" }
      : stencilMode === "not-equal"
        ? { compare: "not-equal", failOp: "keep", depthFailOp: "keep", passOp: "keep" }
        : { compare: "always", failOp: "keep", depthFailOp: "keep", passOp: "keep" };

  const target = {
    format: gpu.format,
    writeMask: isMaskWrite ? 0 : GPUColorWrite.ALL,
  };
  if (!isMaskWrite && !isComp) {
    target.blend = gpuBlendState(blendMode);
  }

  const fsEntry =
    kind === "mesh" ? "fs_mesh"
    : kind === "meshComp" ? "fs_mesh_comp"
    : kind === "group" ? "fs_group"
    : "fs_group_comp";

  pipe = gpu.device.createRenderPipeline({
    layout: gpu.layouts[kind],
    vertex: {
      module: gpu.modules[kind],
      entryPoint: isMesh ? "vs_mesh" : "vs_quad",
      buffers: isMesh
        ? [
            { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] },
            { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x2" }] },
          ]
        : [],
    },
    fragment: {
      module: gpu.modules[kind],
      entryPoint: fsEntry,
      targets: [target],
    },
    primitive: {
      topology: isMesh ? "triangle-list" : "triangle-strip",
      frontFace: "ccw",
      cullMode: isMesh && cull && !isMaskWrite ? "back" : "none",
    },
    depthStencil: {
      format: "depth24plus-stencil8",
      depthWriteEnabled: false,
      depthCompare: "always",
      stencilReadMask: 0xff,
      stencilWriteMask: isMaskWrite ? 0xff : 0x00,
      stencilFront: stencilFace,
      stencilBack: stencilFace,
    },
  });
  gpu.pipelines.set(key, pipe);
  return pipe;
}

export class P2LPlayer {
  /** Loads the runtime and a rig and starts drawing on [canvas] using pure WebGPU. */
  static async create(canvas, wasmUrl, rigUrl) {
    const [wasm, rig] = await Promise.all([
      fetch(wasmUrl).then((r) => r.arrayBuffer()),
      fetch(rigUrl).then((r) => r.arrayBuffer()),
    ]);
    const { instance } = await WebAssembly.instantiate(wasm, {});
    const player = new P2LPlayer(canvas, instance.exports, new Uint8Array(rig));
    await player.initWebGPU();
    await player.loadTextures();
    player.start();
    return player;
  }

  /** Compiles the WebAssembly runtime once so switching characters never re-fetches or re-compiles WASM. */
  static async compileRuntime(wasmUrl) {
    const resp = await fetch(wasmUrl);
    if (typeof WebAssembly.compileStreaming === "function") {
      try {
        return await WebAssembly.compileStreaming(resp.clone());
      } catch (_) {}
    }
    return WebAssembly.compile(await resp.arrayBuffer());
  }

  /** A player on an instantiated [runtime] for [bytes] of a rig; not started. */
  static async fromBytes(canvas, runtime, bytes, options = null) {
    const player = new P2LPlayer(canvas, runtime, bytes, options);
    await player.initWebGPU();
    await player.loadTextures();
    return player;
  }

  constructor(canvas, runtime, bytes, options = null) {
    this.canvas = canvas;
    this.rt = runtime;
    this.maxDpr = (options && options.maxDpr) ? options.maxDpr : 2;
    this.gpuBackend = "webgpu";
    this.isWebGPU = true;

    const at = runtime.p2l_alloc(bytes.length);
    new Uint8Array(runtime.memory.buffer, at, bytes.length).set(bytes);
    const error = runtime.p2l_alloc(512);
    this.rig = runtime.p2l_rig_load(at, bytes.length, error, 512);
    runtime.p2l_dealloc(at, bytes.length);
    if (!this.rig) {
      const message = this.string(error);
      runtime.p2l_dealloc(error, 512);
      throw new Error("The rig could not be loaded: " + message);
    }
    runtime.p2l_dealloc(error, 512);
    runtime.p2l_behaviors(this.rig, BLINK | BREATH | LOOK);

    const width = runtime.p2l_alloc(8);
    runtime.p2l_canvas(this.rig, width, width + 4);
    [this.width, this.height] = new Float32Array(runtime.memory.buffer, width, 2);
    runtime.p2l_dealloc(width, 8);

    this.clips = this.list(runtime.p2l_clip_count, runtime.p2l_clip_id);
    this.parameters = this.list(runtime.p2l_parameter_count, runtime.p2l_parameter_id);
    this.paramIndex = new Map(this.parameters.map((id, i) => [id, i]));
    this.expressions = this.list(runtime.p2l_expression_count, runtime.p2l_expression_id);
    this.hitAreas = this.list(runtime.p2l_hit_area_count, runtime.p2l_hit_area_id);
    this.advancedFeatures = runtime.p2l_advanced_available(this.rig);

    this.meshes = [];
    const count = runtime.p2l_mesh_count(this.rig);
    const scratch = runtime.p2l_alloc(16);
    let totalPosFloats = 0;
    for (let m = 0; m < count; m++) {
      const vertices = runtime.p2l_mesh_vertex_count(this.rig, m);
      const indexPointer = runtime.p2l_mesh_indices(this.rig, m, scratch);
      const indexCount = new Uint32Array(runtime.memory.buffer, scratch, 1)[0];
      const blend = runtime.p2l_mesh_blend(this.rig, m, scratch + 4);
      const culling = new Uint8Array(runtime.memory.buffer, scratch + 4, 1)[0] !== 0;
      const alphaBlend = runtime.p2l_mesh_alpha_blend(this.rig, m);
      const masks = this.indices((out, capacity, inverted) => runtime.p2l_mesh_masks(this.rig, m, out, capacity, inverted), true);
      this.meshes.push({
        vertices,
        posFloatOffset: totalPosFloats,
        posByteOffset: totalPosFloats * 4,
        uvs: new Float32Array(new Float32Array(runtime.memory.buffer, runtime.p2l_mesh_uvs(this.rig, m), vertices * 2)),
        indices: new Uint32Array(new Uint32Array(runtime.memory.buffer, indexPointer, indexCount)),
        texture: runtime.p2l_mesh_texture(this.rig, m),
        blend,
        alphaBlend,
        culling,
        fixed: fixedFunction(blend, alphaBlend),
        masks: masks.list,
        invertMask: masks.inverted,
      });
      totalPosFloats += vertices * 2;
    }
    this.totalPosFloats = Math.max(2, totalPosFloats);

    this.groups = [];
    const parts = runtime.p2l_part_count(this.rig);
    for (let p = 0; p < parts; p++) {
      runtime.p2l_part_group(this.rig, p, scratch, scratch + 4, scratch + 8);
      const [blend, alphaBlend] = new Int32Array(runtime.memory.buffer, scratch, 2);
      const invertMask = new Uint8Array(runtime.memory.buffer, scratch + 8, 1)[0] !== 0;
      const masks = this.indices((out, capacity) => runtime.p2l_part_masks(this.rig, p, out, capacity), false).list;
      this.groups.push({ blend, alphaBlend, invertMask, masks, fixed: fixedFunction(blend, alphaBlend) });
    }
    runtime.p2l_dealloc(scratch, 16);

    this.commandCapacity = count + 2 * parts;
    this.commandsPointer = runtime.p2l_alloc(this.commandCapacity * 4 + 4);
    this.colors = runtime.p2l_alloc(28);
    this.meshIds = this.list(runtime.p2l_mesh_count, runtime.p2l_mesh_id);
    this.bones = this.list(runtime.p2l_bone_count, runtime.p2l_bone_id);
    this.view = { zoom: 1, x: 0, y: 0 };
    this.textures = [];
    this.texViews = [];
    this.texBindGroups = [];
    this.texCompBindGroups = [];
    this.layers = [];
    this.targetWidth = 0;
    this.targetHeight = 0;
  }

  async initWebGPU() {
    const gpu = await getSharedWebGPU();
    this.gpu = gpu;
    this.device = gpu.device;
    this.format = gpu.format;
    this.adapterInfo = gpu.adapterInfo;

    const ctx = this.canvas.getContext("webgpu");
    if (!ctx) throw new Error("无法获取 canvas 的 WebGPU 上下文。");
    this.ctx = ctx;

    this.cssWidth = this.canvas.clientWidth || 1;
    this.cssHeight = this.canvas.clientHeight || 1;
    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver((entries) => {
        for (const e of entries) {
          this.cssWidth = e.contentRect.width || this.canvas.clientWidth || 1;
          this.cssHeight = e.contentRect.height || this.canvas.clientHeight || 1;
        }
      });
      this._ro.observe(this.canvas);
    }

    ctx.configure({
      device: this.device,
      format: this.format,
      alphaMode: "premultiplied",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    // Single per-frame concatenated position staging buffer (zero per-draw allocations!)
    this.framePosCpu = new Float32Array(this.totalPosFloats);
    this.posBuffer = this.device.createBuffer({
      size: Math.max(16, this.framePosCpu.byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // Per-draw 256-byte-aligned dynamic uniform ring
    this.uniformSlotCapacity = 512;
    this.uniformCpu = new ArrayBuffer(this.uniformSlotCapacity * 256);
    this.uniformF32 = new Float32Array(this.uniformCpu);
    this.uniformI32 = new Int32Array(this.uniformCpu);
    this.uniformBuffer = this.device.createBuffer({
      size: this.uniformCpu.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformBindGroup = this.device.createBindGroup({
      layout: gpu.uniformBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer, offset: 0, size: 64 } }],
    });

    // Static per-mesh UV and 32-bit index buffers
    for (const mesh of this.meshes) {
      if (mesh.vertices === 0 || mesh.indices.length === 0) continue;
      mesh.uvBuffer = this.device.createBuffer({
        size: Math.max(8, mesh.uvs.byteLength),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(mesh.uvBuffer, 0, mesh.uvs);

      mesh.indexBuffer = this.device.createBuffer({
        size: Math.max(4, mesh.indices.byteLength),
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(mesh.indexBuffer, 0, mesh.indices);
    }

    this.needsDestination = this.meshes.some((m) => !m.fixed) || this.groups.some((g) => !g.fixed);
    this.destination = null;
    this.destinationView = null;
    this.depthStencil = null;
    this.depthStencilView = null;
  }

  ensureUniformCapacity(slotsNeeded) {
    if (slotsNeeded <= this.uniformSlotCapacity) return;
    while (this.uniformSlotCapacity < slotsNeeded) this.uniformSlotCapacity *= 2;
    const oldBuf = this.uniformCpu;
    this.uniformCpu = new ArrayBuffer(this.uniformSlotCapacity * 256);
    new Uint8Array(this.uniformCpu).set(new Uint8Array(oldBuf));
    this.uniformF32 = new Float32Array(this.uniformCpu);
    this.uniformI32 = new Int32Array(this.uniformCpu);
    if (this.uniformBuffer) this.uniformBuffer.destroy();
    this.uniformBuffer = this.device.createBuffer({
      size: this.uniformCpu.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformBindGroup = this.device.createBindGroup({
      layout: this.gpu.uniformBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer, offset: 0, size: 64 } }],
    });
  }

  writeUniformSlot(slot, mulR, mulG, mulB, opacity, scrR, scrG, scrB, maskThreshold, colorBlend, alphaBlend, dxModel = 0, dyModel = 0) {
    this.ensureUniformCapacity(slot + 1);
    const f = slot * 64;
    const f32 = this.uniformF32;
    const i32 = this.uniformI32;
    const tr = this.transform;
    f32[f + 0] = tr[0]; f32[f + 1] = tr[1]; f32[f + 2] = tr[2] + dxModel * tr[0]; f32[f + 3] = tr[3] + dyModel * tr[1];
    f32[f + 4] = mulR;  f32[f + 5] = mulG;  f32[f + 6] = mulB;  f32[f + 7] = opacity;
    f32[f + 8] = scrR;  f32[f + 9] = scrG;  f32[f + 10] = scrB; f32[f + 11] = maskThreshold;
    i32[f + 12] = colorBlend; i32[f + 13] = alphaBlend; i32[f + 14] = 0; i32[f + 15] = 0;
  }

  indices(read, withFlag) {
    const rt = this.rt;
    const n = read(0, 0, 0);
    const out = rt.p2l_alloc(n * 4 + 4);
    read(out, n, withFlag ? out + n * 4 : 0);
    const list = Array.from(new Uint32Array(rt.memory.buffer, out, n));
    const inverted = withFlag && new Uint8Array(rt.memory.buffer, out + n * 4, 1)[0] !== 0;
    rt.p2l_dealloc(out, n * 4 + 4);
    return { list, inverted };
  }

  parameterRanges() {
    const rt = this.rt;
    const out = rt.p2l_alloc(12);
    const ranges = this.parameters.map((id, i) => {
      rt.p2l_parameter_range(this.rig, i, out, out + 4, out + 8);
      const [min, max, value] = new Float32Array(rt.memory.buffer, out, 3);
      return { id, min, max, default: value };
    });
    rt.p2l_dealloc(out, 12);
    return ranges;
  }

  parameterValues() {
    return Array.from(new Float32Array(this.rt.memory.buffer, this.rt.p2l_parameter_current(this.rig), this.parameters.length));
  }

  meshVertices(m) {
    return new Float32Array(this.rt.memory.buffer, this.rt.p2l_mesh_vertices(this.rig, m), this.meshes[m].vertices * 2);
  }

  hitAreaMeshes(i) {
    const n = this.rt.p2l_hit_area_meshes(this.rig, i, 0, 0);
    const out = this.rt.p2l_alloc(n * 4 + 4);
    this.rt.p2l_hit_area_meshes(this.rig, i, out, n);
    const meshes = Array.from(new Uint32Array(this.rt.memory.buffer, out, n));
    this.rt.p2l_dealloc(out, n * 4 + 4);
    return meshes;
  }

  boneFrames() {
    const out = this.rt.p2l_alloc(24);
    const frames = [];
    this.bones.forEach((id, i) => {
      if (this.rt.p2l_bone_transform(this.rig, i, out)) frames.push({ id, m: Array.from(new Float32Array(this.rt.memory.buffer, out, 6)) });
    });
    this.rt.p2l_dealloc(out, 24);
    return frames;
  }

  colliders() {
    const n = this.rt.p2l_sim_colliders(this.rig, 0, 0);
    if (n === 0) return [];
    const out = this.rt.p2l_alloc(n * 24);
    this.rt.p2l_sim_colliders(this.rig, out, n);
    const flat = Array.from(new Float32Array(this.rt.memory.buffer, out, n * 6));
    this.rt.p2l_dealloc(out, n * 24);
    return Array.from({ length: n }, (_, i) => flat.slice(i * 6, i * 6 + 6));
  }

  poseGroups() {
    return Array.from({ length: this.rt.p2l_pose_group_count(this.rig) }, (_, g) => this.rt.p2l_pose_group_size(this.rig, g));
  }

  showPose(group, entry) {
    return this.rt.p2l_pose_show(this.rig, group, entry);
  }

  resetSimulation() {
    this.rt.p2l_sim_reset(this.rig);
  }

  wind(x, y) {
    this.rt.p2l_sim_wind(this.rig, x, y);
  }

  behaviors(flags) {
    this.rt.p2l_behaviors(this.rig, flags);
  }

  layout() {
    const cssW = this.cssWidth || this.canvas.clientWidth || 1;
    const cssH = this.cssHeight || this.canvas.clientHeight || 1;
    const scale = Math.min(cssW / this.width, cssH / this.height) * this.view.zoom;
    return { scale, left: cssW / 2 + this.view.x - (this.width / 2) * scale, top: cssH / 2 + this.view.y - (this.height / 2) * scale };
  }

  dispose() {
    this.stop();
    if (this._ro) { this._ro.disconnect(); this._ro = null; }
    for (const t of this.textures || []) t.destroy();
    for (const m of this.meshes || []) {
      if (m.uvBuffer) { m.uvBuffer.destroy(); m.uvBuffer = null; }
      if (m.indexBuffer) { m.indexBuffer.destroy(); m.indexBuffer = null; }
      if (m.gloss) {
        if (m.gloss.texture) m.gloss.texture.destroy();
        if (m.gloss.uvBuffer) m.gloss.uvBuffer.destroy();
        m.gloss = null;
      }
    }
    if (this.posBuffer) { this.posBuffer.destroy(); this.posBuffer = null; }
    if (this.uniformBuffer) { this.uniformBuffer.destroy(); this.uniformBuffer = null; }
    for (const layer of this.layers || []) {
      if (layer.texture) layer.texture.destroy();
    }
    if (this.destination) { this.destination.destroy(); this.destination = null; }
    if (this.depthStencil) { this.depthStencil.destroy(); this.depthStencil = null; }
    this.textures = [];
    this.texViews = [];
    this.texBindGroups = [];
    this.texCompBindGroups = [];
    this.layers = [];
    if (this.rig) {
      this.rt.p2l_dealloc(this.commandsPointer, this.commandCapacity * 4 + 4);
      this.rt.p2l_dealloc(this.colors, 28);
      this.rt.p2l_rig_free(this.rig);
      this.rig = 0;
    }
  }

  string(pointer) {
    const bytes = new Uint8Array(this.rt.memory.buffer, pointer);
    let end = 0;
    while (bytes[end] !== 0) end++;
    return new TextDecoder().decode(bytes.subarray(0, end));
  }

  list(count, id) {
    return Array.from({ length: count(this.rig) }, (_, i) => this.string(id(this.rig, i)));
  }

  rebuildCompositeBindGroups() {
    if (!this.destinationView) return;
    const gpu = this.gpu;
    this.texCompBindGroups = this.texViews.map((view, idx) =>
      this.device.createBindGroup({
        layout: gpu.meshCompBgl,
        entries: [
          { binding: 0, resource: view },
          { binding: 1, resource: this.texHasMip[idx] ? gpu.linearSampler : gpu.noMipSampler },
          { binding: 2, resource: this.destinationView },
        ],
      })
    );
    for (const layer of this.layers) {
      layer.compBindGroup = this.device.createBindGroup({
        layout: gpu.groupCompBgl,
        entries: [
          { binding: 0, resource: layer.view },
          { binding: 1, resource: this.destinationView },
        ],
      });
    }
  }

  resizeTargets(w, h) {
    this.targetWidth = w;
    this.targetHeight = h;
    if (this.depthStencil) this.depthStencil.destroy();
    this.depthStencil = this.device.createTexture({
      size: [w, h],
      format: "depth24plus-stencil8",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthStencilView = this.depthStencil.createView();

    if (this.needsDestination) {
      if (this.destination) this.destination.destroy();
      this.destination = this.device.createTexture({
        size: [w, h],
        format: this.format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.destinationView = this.destination.createView();
    }

    for (const layer of this.layers) {
      if (layer.texture) layer.texture.destroy();
      layer.texture = this.device.createTexture({
        size: [w, h],
        format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      layer.view = layer.texture.createView();
      layer.bindGroup = this.device.createBindGroup({
        layout: this.gpu.groupTexBgl,
        entries: [{ binding: 0, resource: layer.view }],
      });
      layer.used = null;
    }
    this.rebuildCompositeBindGroups();
  }

  layer(depth) {
    while (this.layers.length <= depth) {
      const texture = this.device.createTexture({
        size: [this.targetWidth, this.targetHeight],
        format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
      });
      const view = texture.createView();
      const bindGroup = this.device.createBindGroup({
        layout: this.gpu.groupTexBgl,
        entries: [{ binding: 0, resource: view }],
      });
      const compBindGroup = this.destinationView
        ? this.device.createBindGroup({
            layout: this.gpu.groupCompBgl,
            entries: [
              { binding: 0, resource: view },
              { binding: 1, resource: this.destinationView },
            ],
          })
        : null;
      this.layers.push({ texture, view, bindGroup, compBindGroup, used: null, part: 0 });
    }
    return this.layers[depth];
  }

  generateMipmaps(texture, mipLevelCount) {
    if (mipLevelCount <= 1) return;
    const gpu = this.gpu;
    const enc = this.device.createCommandEncoder();
    for (let level = 1; level < mipLevelCount; level++) {
      const srcView = texture.createView({ baseMipLevel: level - 1, mipLevelCount: 1 });
      const dstView = texture.createView({ baseMipLevel: level, mipLevelCount: 1 });
      const bg = this.device.createBindGroup({
        layout: gpu.mipPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: gpu.mipSampler },
        ],
      });
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: dstView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
      });
      pass.setPipeline(gpu.mipPipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
    this.device.queue.submit([enc.finish()]);
  }

  async loadTextures() {
    const rt = this.rt;
    const gpu = this.gpu;
    const out = rt.p2l_alloc(16);
    this.textures = [];
    this.texViews = [];
    this.texHasMip = [];
    this.texBindGroups = [];
    this.texCompBindGroups = [];
    this.textureSizes = [];
    this.textureAlphaPages = [];

    const isMobile = typeof navigator !== "undefined" && /iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent || "");
    const texCount = rt.p2l_texture_count(this.rig);
    const rawPages = [];
    for (let i = 0; i < texCount; i++) {
      const pointer = rt.p2l_texture_png(this.rig, i, out, out + 8, out + 12);
      const length = new Uint32Array(rt.memory.buffer, out, 1)[0];
      const raw = new Uint8Array(rt.memory.buffer, pointer, length).slice();
      const isWebp = raw.length >= 12 && raw[0] === 0x52 && raw[1] === 0x49 && raw[2] === 0x46 && raw[3] === 0x46
        && raw[8] === 0x57 && raw[9] === 0x45 && raw[10] === 0x42 && raw[11] === 0x50;
      rawPages.push({ raw, mime: isWebp ? "image/webp" : "image/png" });
    }
    rt.p2l_dealloc(out, 16);

    const decodePage = async ({ raw, mime }) => {
      const blob = new Blob([raw], { type: mime });
      if (!isMobile && typeof createImageBitmap === "function") {
        try {
          return await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
        } catch (_) {}
      }
      const url = URL.createObjectURL(blob);
      try {
        const img = new Image();
        img.decoding = "async";
        img.src = url;
        if (typeof img.decode === "function") await img.decode();
        else await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = () => reject(new Error("Image decode failed")); });
        return img;
      } finally {
        URL.revokeObjectURL(url);
      }
    };

    const extractAlphaPage = (img, w, h) => {
      if (!w || !h || typeof document === "undefined") return null;
      const maxDim = 2048;
      const sc = Math.min(1, maxDim / Math.max(w, h));
      const tw = Math.max(1, Math.round(w * sc));
      const th = Math.max(1, Math.round(h * sc));
      const c2 = document.createElement("canvas");
      c2.width = tw;
      c2.height = th;
      const ctx2 = c2.getContext("2d", { willReadFrequently: true });
      if (!ctx2) return null;
      ctx2.drawImage(img, 0, 0, tw, th);
      const rgba = ctx2.getImageData(0, 0, tw, th).data;
      const alpha = new Uint8Array(tw * th);
      const luma = new Uint8Array(tw * th);
      for (let k = 0; k < alpha.length; k++) {
        const p4 = k * 4;
        alpha[k] = rgba[p4 + 3];
        luma[k] = Math.round(0.299 * rgba[p4] + 0.587 * rgba[p4 + 1] + 0.114 * rgba[p4 + 2]);
      }
      return { alpha, luma, tw, th };
    };

    const hasSeparateHighlight = this.meshIds.some(id => /eye.?highlight|iris.?gloss|catchlight/i.test(id));
    this.irisGlossInfo = [];
    if (!hasSeparateHighlight) this.update(0);

    for (let i = 0; i < rawPages.length; i++) {
      const image = await decodePage(rawPages[i]);
      rawPages[i] = null;
      const w = image.naturalWidth || image.width || 0;
      const h = image.naturalHeight || image.height || 0;
      this.textureAlphaPages.push(extractAlphaPage(image, w, h));

      let uploadSource = image;
      if (!hasSeparateHighlight && w > 0 && h > 0 && typeof document !== "undefined") {
        const pageIrises = [];
        for (let mi = 0; mi < this.meshes.length; mi++) {
          const id = this.meshIds[mi] || "";
          const m = this.meshes[mi];
          if (m.texture === i && /^ArtMeshIrides[LR]\d*$/i.test(id) && m.vertices > 5 && m.uvs && m.masks?.length > 0) {
            pageIrises.push(mi);
          }
        }
        if (pageIrises.length) {
          const editCanvas = document.createElement("canvas");
          editCanvas.width = w;
          editCanvas.height = h;
          const ectx = editCanvas.getContext("2d", { willReadFrequently: true });
          if (ectx) {
            ectx.drawImage(image, 0, 0, w, h);
            let modified = false;
            for (const mi of pageIrises) {
              const m = this.meshes[mi];
              const uvs = m.uvs;
              let u0 = 1, u1 = 0, v0 = 1, v1 = 0;
              for (let k = 0; k < uvs.length; k += 2) {
                if (uvs[k] < u0) u0 = uvs[k]; if (uvs[k] > u1) u1 = uvs[k];
                if (uvs[k + 1] < v0) v0 = uvs[k + 1]; if (uvs[k + 1] > v1) v1 = uvs[k + 1];
              }
              const px0 = Math.max(0, Math.floor(u0 * w) - 2);
              const py0 = Math.max(0, Math.floor(v0 * h) - 2);
              const px1 = Math.min(w, Math.ceil(u1 * w) + 2);
              const py1 = Math.min(h, Math.ceil(v1 * h) + 2);
              const rw = px1 - px0, rh = py1 - py0;
              if (rw < 12 || rh < 12) continue;
              const sub = ectx.getImageData(px0, py0, rw, rh);
              const res = extractIrisGlossFromRegion(sub.data, rw, rh);
              if (!res || res.keepCount < 4) continue;
              sub.data.set(res.base);
              ectx.putImageData(sub, px0, py0);
              modified = true;

              const premul = new Uint8Array(rw * rh * 4);
              for (let k = 0; k < rw * rh; k++) {
                const p4 = k * 4;
                const a = res.gloss[p4 + 3];
                const af = a / 255;
                premul[p4] = Math.round(res.gloss[p4] * af);
                premul[p4 + 1] = Math.round(res.gloss[p4 + 1] * af);
                premul[p4 + 2] = Math.round(res.gloss[p4 + 2] * af);
                premul[p4 + 3] = a;
              }
              const glossTex = this.device.createTexture({
                size: [rw, rh],
                format: "rgba8unorm",
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
              });
              this.device.queue.writeTexture(
                { texture: glossTex },
                premul,
                { bytesPerRow: rw * 4, rowsPerImage: rh },
                [rw, rh]
              );
              const glossView = glossTex.createView();
              const glossBindGroup = this.device.createBindGroup({
                layout: gpu.meshTexBgl,
                entries: [
                  { binding: 0, resource: glossView },
                  { binding: 1, resource: gpu.noMipSampler },
                ],
              });
              const localUvs = new Float32Array(uvs.length);
              for (let k = 0; k < uvs.length; k += 2) {
                localUvs[k] = (uvs[k] * w - px0) / rw;
                localUvs[k + 1] = (uvs[k + 1] * h - py0) / rh;
              }
              const glossUvBuffer = this.device.createBuffer({
                size: Math.max(8, localUvs.byteLength),
                usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
              });
              this.device.queue.writeBuffer(glossUvBuffer, 0, localUvs);

              const iv = this.meshVertices(mi);
              let icx = 0, icy = 0, ix0 = 1e9, ix1 = -1e9, iy0 = 1e9, iy1 = -1e9;
              const nIv = iv.length >> 1;
              for (let k = 0; k < nIv; k++) {
                const vx = iv[k * 2], vy = iv[k * 2 + 1];
                icx += vx; icy += vy;
                if (vx < ix0) ix0 = vx; if (vx > ix1) ix1 = vx;
                if (vy < iy0) iy0 = vy; if (vy > iy1) iy1 = vy;
              }
              icx /= Math.max(1, nIv);
              icy /= Math.max(1, nIv);
              const irisRadius = Math.max(8, 0.25 * ((ix1 - ix0) + (iy1 - iy0)));

              const sockMi = m.masks[0];
              const sv = this.meshVertices(sockMi);
              const nSv = sv.length >> 1;
              let minSi = 0, maxSi = 0, minSx = 1e9, maxSx = -1e9, minSy = 1e9, maxSy = -1e9;
              for (let k = 0; k < nSv; k++) {
                const vx = sv[k * 2];
                const vy = sv[k * 2 + 1];
                if (vx < minSx) { minSx = vx; minSi = k; }
                if (vx > maxSx) { maxSx = vx; maxSi = k; }
                if (vy < minSy) minSy = vy;
                if (vy > maxSy) maxSy = vy;
              }
              const scx = 0.5 * (sv[minSi * 2] + sv[maxSi * 2]);
              const scy = 0.5 * (sv[minSi * 2 + 1] + sv[maxSi * 2 + 1]);
              const restSockH = Math.max(4, maxSy - minSy);
              const eyeOpenName = /L\d*$/i.test(this.meshIds[mi]) ? "ParamEyeLOpen" : "ParamEyeROpen";
              const eyeOpenIdx = this.paramIndex.has(eyeOpenName) ? this.paramIndex.get(eyeOpenName) : -1;
              const info = {
                id: this.meshIds[mi],
                keepCount: res.keepCount,
                lastDx: 0,
                lastDy: 0,
                lastAlpha: 1,
              };
              this.irisGlossInfo.push(info);
              m.gloss = {
                texture: glossTex,
                bindGroup: glossBindGroup,
                uvBuffer: glossUvBuffer,
                sockMi,
                cornerA: minSi * 2,
                cornerB: maxSi * 2,
                restRelX: icx - scx,
                restRelY: icy - scy,
                restSockH,
                eyeOpenIdx,
                irisRadius,
                info,
              };
            }
            if (modified) uploadSource = editCanvas;
          }
        }
      }

      const allowMip = !(isMobile && Math.max(w, h) > 2048);
      const mipLevelCount = allowMip ? Math.floor(Math.log2(Math.max(1, Math.max(w, h)))) + 1 : 1;
      const texture = this.device.createTexture({
        size: [w, h],
        format: "rgba8unorm",
        mipLevelCount,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture(
        { source: uploadSource },
        { texture, premultipliedAlpha: true },
        [w, h]
      );
      if (mipLevelCount > 1) this.generateMipmaps(texture, mipLevelCount);
      if (typeof image.close === "function") image.close();

      const view = texture.createView();
      this.textures.push(texture);
      this.texViews.push(view);
      this.texHasMip.push(mipLevelCount > 1);
      this.texBindGroups.push(
        this.device.createBindGroup({
          layout: gpu.meshTexBgl,
          entries: [
            { binding: 0, resource: view },
            { binding: 1, resource: mipLevelCount > 1 ? gpu.linearSampler : gpu.noMipSampler },
          ],
        })
      );
      this.textureSizes.push([w, h]);
    }
    this.rebuildCompositeBindGroups();
  }

  play(id) {
    this.rt.p2l_play(this.rig, id == null ? -1 : this.clips.indexOf(id));
  }

  expression(id) {
    this.rt.p2l_expression(this.rig, id == null ? -1 : this.expressions.indexOf(id));
  }

  setAdvanced(features) {
    return this.rt.p2l_set_advanced(this.rig, features);
  }

  toRig(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const { scale, left, top } = this.layout();
    return [(clientX - rect.left - left) / scale, (clientY - rect.top - top) / scale];
  }

  hitTest(clientX, clientY) {
    const [x, y] = this.toRig(clientX, clientY);
    const i = this.rt.p2l_hit_test(this.rig, x, y);
    return i < 0 ? null : this.hitAreas[i];
  }

  lookAt(x, y) {
    this.rt.p2l_look_at(this.rig, x, y);
  }

  lipSync(level) {
    this.rt.p2l_behaviors(this.rig, BLINK | BREATH | LOOK | LIP_SYNC);
    this.rt.p2l_lip_sync(this.rig, level);
  }

  setParameter(id, value) {
    const i = this.paramIndex.get(id);
    if (i !== undefined) this.rt.p2l_set_parameter(this.rig, i, value);
  }

  start() {
    let last = performance.now();
    const frame = (now) => {
      this.update(Math.min((now - last) / 1000, 0.1));
      last = now;
      this.draw();
      this.animation = requestAnimationFrame(frame);
    };
    this.animation = requestAnimationFrame(frame);
  }

  stop() {
    if (this.animation) cancelAnimationFrame(this.animation);
    this.animation = 0;
  }

  update(dt) {
    this.rt.p2l_update(this.rig, dt);
  }

  /** Framebuffer bounding rect [x0, y0, x1, y1] in WebGPU top-down pixel coordinates (y=0 at top). */
  meshRect(m) {
    const v = this.meshVertices(m);
    const [sx, sy, ox, oy] = this.transform;
    const w = this.targetWidth, h = this.targetHeight;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < v.length; i += 2) {
      const x = v[i], y = v[i + 1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
    if (!(x0 <= x1 && y0 <= y1)) return v.length > 0 && v.some((c) => !Number.isFinite(c)) ? [0, 0, w, h] : null;
    // NDC y is +1 top / -1 bottom -> WebGPU framebuffer y is 0 top / h bottom: fy = ((1 - ndcY) / 2) * h
    const fx = (x) => ((x * sx + ox + 1) / 2) * w;
    const fy = (y) => ((1 - (y * sy + oy)) / 2) * h;
    const ax = fx(x0), bx = fx(x1), ay = fy(y0), by = fy(y1);
    return this.clip([
      Math.floor(Math.min(ax, bx)) - 1,
      Math.floor(Math.min(ay, by)) - 1,
      Math.ceil(Math.max(ax, bx)) + 1,
      Math.ceil(Math.max(ay, by)) + 1,
    ]);
  }

  clip(r) {
    const x0 = Math.max(0, r[0]), y0 = Math.max(0, r[1]);
    const x1 = Math.min(this.targetWidth, r[2]), y1 = Math.min(this.targetHeight, r[3]);
    return x0 < x1 && y0 < y1 ? [x0, y0, x1, y1] : null;
  }

  touch(target, r) {
    const u = target.used;
    target.used = u ? [Math.min(u[0], r[0]), Math.min(u[1], r[1]), Math.max(u[2], r[2]), Math.max(u[3], r[3])] : r.slice();
  }

  draw() {
    if (!this.device || !this.ctx || !this.rig) return;
    const rt = this.rt;
    const canvas = this.canvas;
    const ratio = Math.min(window.devicePixelRatio || 1, this.maxDpr || 2);
    const cssW = this.cssWidth || canvas.clientWidth;
    const cssH = this.cssHeight || canvas.clientHeight;
    const w = Math.round(cssW * ratio), h = Math.round(cssH * ratio);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    if (w === 0 || h === 0) return;
    if (this.targetWidth !== w || this.targetHeight !== h) this.resizeTargets(w, h);

    // 1. Snapshot ALL live mesh vertices into ONE contiguous CPU array & upload in a single writeBuffer
    const mem = rt.memory.buffer;
    for (let m = 0; m < this.meshes.length; m++) {
      const mesh = this.meshes[m];
      if (mesh.vertices === 0) continue;
      const ptr = rt.p2l_mesh_vertices(this.rig, m);
      this.framePosCpu.set(new Float32Array(mem, ptr, mesh.vertices * 2), mesh.posFloatOffset);
    }
    this.device.queue.writeBuffer(this.posBuffer, 0, this.framePosCpu);

    const fit = Math.min(w / this.width, h / this.height) * this.view.zoom;
    const sx = (2 * fit) / w, sy = (-2 * fit) / h;
    const px = (2 * this.view.x * ratio) / w, py = (-2 * this.view.y * ratio) / h;
    this.transform = [sx, sy, -this.width * sx / 2 + px, -this.height * sy / 2 + py];

    const count = Math.min(rt.p2l_render_commands(this.rig, this.commandsPointer, this.commandCapacity), this.commandCapacity);
    const commands = new Int32Array(rt.memory.buffer, this.commandsPointer, count);

    const swapTex = this.ctx.getCurrentTexture();
    const swapView = swapTex.createView();
    const enc = this.device.createCommandEncoder();

    let slot = 0;
    let pass = null;
    let passTarget = null;

    const closePass = () => {
      if (pass) { pass.end(); pass = null; passTarget = null; }
    };

    const openPass = (target, clearColor = false, clearStencil = false) => {
      closePass();
      passTarget = target;
      pass = enc.beginRenderPass({
        colorAttachments: [{
          view: target.view,
          loadOp: clearColor ? "clear" : "load",
          storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
        depthStencilAttachment: {
          view: this.depthStencilView,
          depthLoadOp: "clear",
          depthStoreOp: "discard",
          depthClearValue: 1.0,
          stencilLoadOp: clearStencil ? "clear" : "load",
          stencilStoreOp: "store",
          stencilClearValue: 0,
        },
      });
      pass.setViewport(0, 0, w, h, 0, 1);
    };

    const copyDest = (target, r) => {
      closePass();
      enc.copyTextureToTexture(
        { texture: target.texture, origin: [r[0], r[1], 0] },
        { texture: this.destination, origin: [r[0], r[1], 0] },
        [r[2] - r[0], r[3] - r[1], 1]
      );
    };

    const drawMaskList = (masks, target, r) => {
      // Open pass clearing stencil to 0 while preserving color
      openPass(target, false, true);
      pass.setScissorRect(r[0], r[1], r[2] - r[0], r[3] - r[1]);
      pass.setStencilReference(1);
      const maskPipe = getOrCreatePipeline(this.gpu, "mesh", 0, false, "write");
      pass.setPipeline(maskPipe);
      for (const maskIdx of masks) {
        const mm = this.meshes[maskIdx];
        if (!mm || mm.vertices === 0 || !mm.indexBuffer || !this.texBindGroups[mm.texture]) continue;
        const s = slot++;
        this.writeUniformSlot(s, 1, 1, 1, 1, 0, 0, 0, 0.5, 0, 0);
        pass.setBindGroup(0, this.uniformBindGroup, [s * 256]);
        pass.setBindGroup(1, this.texBindGroups[mm.texture]);
        pass.setVertexBuffer(0, this.posBuffer, mm.posByteOffset, mm.vertices * 8);
        pass.setVertexBuffer(1, mm.uvBuffer);
        pass.setIndexBuffer(mm.indexBuffer, "uint32");
        pass.drawIndexed(mm.indices.length);
      }
    };

    const rootTarget = { texture: swapTex, view: swapView, used: null };
    const stack = [rootTarget];
    // Start frame by clearing the canvas swapchain + stencil
    openPass(rootTarget, true, true);

    for (let ci = 0; ci < count; ci++) {
      const command = commands[ci];
      const top = stack[stack.length - 1];

      if (command >= 0) {
        const mesh = this.meshes[command];
        const opacity = rt.p2l_mesh_opacity(this.rig, command);
        if (!(opacity > 0) || !mesh || !mesh.indexBuffer || !this.texBindGroups[mesh.texture] || mesh.vertices === 0) continue;
        const r = this.meshRect(command);
        if (!r) continue;

        const hasMasks = mesh.masks.length > 0;
        const stencilMode = hasMasks ? (mesh.invertMask ? "not-equal" : "equal") : "none";

        const maskR = (hasMasks && mesh.gloss) ? (this.clip([r[0] - 16, r[1] - 16, r[2] + 16, r[3] + 16]) || r) : r;
        if (hasMasks) {
          drawMaskList(mesh.masks, top, maskR);
          if (!mesh.fixed) {
            copyDest(top, maskR);
            openPass(top, false, false);
          }
        } else if (!mesh.fixed) {
          copyDest(top, r);
          openPass(top, false, false);
        } else if (!pass || passTarget !== top) {
          openPass(top, false, false);
        }

        pass.setScissorRect(r[0], r[1], r[2] - r[0], r[3] - r[1]);
        if (hasMasks) pass.setStencilReference(1);

        rt.p2l_mesh_colors(this.rig, command, this.colors, this.colors + 12);
        const colors = new Float32Array(rt.memory.buffer, this.colors, 6);
        const s = slot++;
        this.writeUniformSlot(
          s,
          colors[0], colors[1], colors[2], Math.min(opacity, 1),
          colors[3], colors[4], colors[5], 0.0,
          mesh.blend, mesh.alphaBlend
        );

        const kind = mesh.fixed ? "mesh" : "meshComp";
        const pipe = getOrCreatePipeline(this.gpu, kind, mesh.blend, mesh.culling, stencilMode);
        pass.setPipeline(pipe);
        pass.setBindGroup(0, this.uniformBindGroup, [s * 256]);
        pass.setBindGroup(1, mesh.fixed ? this.texBindGroups[mesh.texture] : this.texCompBindGroups[mesh.texture]);
        pass.setVertexBuffer(0, this.posBuffer, mesh.posByteOffset, mesh.vertices * 8);
        pass.setVertexBuffer(1, mesh.uvBuffer);
        pass.setIndexBuffer(mesh.indexBuffer, "uint32");
        pass.drawIndexed(mesh.indices.length);

        if (mesh.gloss) {
          const gl = mesh.gloss;
          const sv = this.meshVertices(gl.sockMi);
          const nSv = sv.length >> 1;
          let minSy = 1e9, maxSy = -1e9;
          for (let k = 0; k < nSv; k++) {
            const vy = sv[k * 2 + 1];
            if (vy < minSy) minSy = vy;
            if (vy > maxSy) maxSy = vy;
          }
          const sockRatio = Math.max(0, (maxSy - minSy) / gl.restSockH);
          const pOpen = gl.eyeOpenIdx >= 0
            ? new Float32Array(rt.memory.buffer, rt.p2l_parameter_current(this.rig), this.parameters.length)[gl.eyeOpenIdx]
            : 1.0;
          const openEff = Math.min(sockRatio, pOpen);
          const glossAlpha = openEff <= 0.16 ? 0 : Math.min(1, (openEff - 0.16) / 0.14);
          gl.info.lastAlpha = +glossAlpha.toFixed(3);
          if (glossAlpha > 1e-3) {
            const iv = this.meshVertices(command);
            const nIv = iv.length >> 1;
            let icx = 0, icy = 0;
            for (let k = 0; k < nIv; k++) { icx += iv[k * 2]; icy += iv[k * 2 + 1]; }
            icx /= Math.max(1, nIv);
            icy /= Math.max(1, nIv);
            const scx = 0.5 * (sv[gl.cornerA] + sv[gl.cornerB]);
            const scy = 0.5 * (sv[gl.cornerA + 1] + sv[gl.cornerB + 1]);
            const gazeDx = (icx - scx) - gl.restRelX;
            const gazeDy = (icy - scy) - gl.restRelY;
            const lim = gl.irisRadius * 0.36;
            const gdx = Math.max(-lim, Math.min(lim, -0.45 * gazeDx));
            const gdy = Math.max(-lim, Math.min(lim, -0.45 * gazeDy));
            gl.info.lastDx = +gdx.toFixed(2);
            gl.info.lastDy = +gdy.toFixed(2);
            const padPx = Math.ceil(Math.max(Math.abs(gdx), Math.abs(gdy)) * fit) + 2;
            const gr = this.clip([r[0] - padPx, r[1] - padPx, r[2] + padPx, r[3] + padPx]);
            if (gr) {
              const sg = slot++;
              this.writeUniformSlot(
                sg,
                colors[0], colors[1], colors[2], Math.min(opacity, 1) * glossAlpha,
                colors[3], colors[4], colors[5], 0.0,
                0, 0, gdx, gdy
              );
              const gPipe = getOrCreatePipeline(this.gpu, "mesh", 0, mesh.culling, stencilMode);
              pass.setScissorRect(gr[0], gr[1], gr[2] - gr[0], gr[3] - gr[1]);
              if (hasMasks) pass.setStencilReference(1);
              pass.setPipeline(gPipe);
              pass.setBindGroup(0, this.uniformBindGroup, [sg * 256]);
              pass.setBindGroup(1, gl.bindGroup);
              pass.setVertexBuffer(0, this.posBuffer, mesh.posByteOffset, mesh.vertices * 8);
              pass.setVertexBuffer(1, gl.uvBuffer);
              pass.setIndexBuffer(mesh.indexBuffer, "uint32");
              pass.drawIndexed(mesh.indices.length);
              this.touch(top, gr);
            }
          } else {
            gl.info.lastDx = 0;
            gl.info.lastDy = 0;
          }
        }
        this.touch(top, r);
      } else if (command <= -2) {
        const layer = this.layer(stack.length - 1);
        layer.used = null;
        layer.part = -2 - command;
        stack.push(layer);
        openPass(layer, true, false);
      } else if (stack.length > 1) {
        const layer = stack.pop();
        const parent = stack[stack.length - 1];
        const r = layer.used;
        const group = this.groups[layer.part];
        if (!r || !group) {
          openPass(parent, false, false);
          continue;
        }
        const c = this.colors;
        if (!rt.p2l_part_composite(this.rig, layer.part, c, c + 4, c + 16)) {
          openPass(parent, false, false);
          continue;
        }
        const values = new Float32Array(rt.memory.buffer, c, 7);
        const opacity = Math.min(values[0], 1);
        if (!(opacity > 0)) {
          openPass(parent, false, false);
          continue;
        }

        const hasMasks = group.masks.length > 0;
        const stencilMode = hasMasks ? (group.invertMask ? "not-equal" : "equal") : "none";
        if (hasMasks) {
          drawMaskList(group.masks, parent, r);
          if (!group.fixed) {
            copyDest(parent, r);
            openPass(parent, false, false);
          }
        } else if (!group.fixed) {
          copyDest(parent, r);
          openPass(parent, false, false);
        } else {
          openPass(parent, false, false);
        }

        pass.setScissorRect(r[0], r[1], r[2] - r[0], r[3] - r[1]);
        if (hasMasks) pass.setStencilReference(1);

        const s = slot++;
        this.writeUniformSlot(
          s,
          values[1], values[2], values[3], opacity,
          values[4], values[5], values[6], 0.0,
          group.blend, group.alphaBlend
        );
        const kind = group.fixed ? "group" : "groupComp";
        const pipe = getOrCreatePipeline(this.gpu, kind, group.blend, false, stencilMode);
        pass.setPipeline(pipe);
        pass.setBindGroup(0, this.uniformBindGroup, [s * 256]);
        pass.setBindGroup(1, group.fixed ? layer.bindGroup : layer.compBindGroup);
        pass.draw(4);
        this.touch(parent, r);
      }
    }

    closePass();
    if (slot > 0) {
      this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformCpu, 0, slot * 256);
    }
    this.device.queue.submit([enc.finish()]);
  }
}
