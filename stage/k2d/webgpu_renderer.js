import { clothFlex } from './cloth.js';
import { createPaintCache } from './acrylic.js?v=1';
import { hairSurface, clothSurface } from './hair_surface.js?v=10.3.12';
import { MEDIUM } from './wgsl_surface.js?v=10.3.13';
import { SHADER_WGSL, MIP_WGSL } from './wgsl_sprite.js?v=10.3.13';
import { GBUF_WGSL } from './wgsl_gbuffer.js?v=10.3.14';
import { RELIGHT_POST_WGSL } from './wgsl_relight.js?v=10.3.14';
import { BLOOM_WGSL } from './wgsl_bloom.js?v=10.3.13';
import { PARTICLES_WGSL, PARTICLES_DRAW_WGSL } from './wgsl_particles.js?v=10.3.13';

export { MEDIUM };

// Some depth maps pack metalness in G. Grayscale exports repeat depth
// across RGB, with small channel errors after lossy compression.
export function hasPackedMetal(rgba) {
  let samples = 0, distinct = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] < 128) continue;
    samples++;
    if (Math.abs(rgba[i] - rgba[i + 1]) > 12) distinct++;
  }
  return distinct > samples * 0.05;
}

export function resolveMedium(fx) {
  switch (fx?.style) {
    case 'gold': return MEDIUM.GOLD;
    case 'comic': return MEDIUM.COMIC;
    case 'acrylic': return MEDIUM.ACRYLIC;
    case 'holo': return MEDIUM.HOLO;
    case 'cel': return MEDIUM.CEL;
    case 'wash': return MEDIUM.WASH;
    default: return fx?.optics === 'classic' || fx?.enabled === false ? MEDIUM.CLASSIC : MEDIUM.OPTICS;
  }
}


const UNIFORM_STRIDE = 256;
const MAX_DRAWS_PER_FRAME = 4096;
const DYN_VB_BYTES = 16 * 1024 * 1024;
const ONE_TINT = [1, 1, 1];
const NONE_MASK = [0, 0, 0, 0];

let sharedGPU = null;

async function getSharedGPU() {
  if (!navigator.gpu) throw new Error('WebGPU is required');
  if (sharedGPU) return sharedGPU;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter available');
  const reqLimits = {};
  if (adapter.limits && adapter.limits.maxColorAttachmentBytesPerSample >= 64) {
    reqLimits.maxColorAttachmentBytesPerSample = 64;
  } else if (adapter.limits && adapter.limits.maxColorAttachmentBytesPerSample >= 40) {
    reqLimits.maxColorAttachmentBytesPerSample = adapter.limits.maxColorAttachmentBytesPerSample;
  }
  const device = await adapter.requestDevice({ requiredLimits: reqLimits });
  device.addEventListener('uncapturederror', (ev) => {
    console.error('[WebGPU uncapturederror]', ev.error && ev.error.message ? ev.error.message : ev);
  });
  const adapterInfo = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
  device.lost.then(() => { if (sharedGPU && sharedGPU.device === device) sharedGPU = null; });
  sharedGPU = { adapter, device, adapterInfo };
  return sharedGPU;
}

export async function createWebGPURenderer(canvas) {
  const { adapter, device, adapterInfo } = await getSharedGPU();
  const ctx = canvas.getContext('webgpu');
  if (!ctx) throw new Error('WebGPU canvas context unavailable');
  const swapFormat = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: swapFormat, alphaMode: 'premultiplied' });
  const trackedTextures = [];
  const trackedBuffers = [];

  const shaderMod = device.createShaderModule({ code: SHADER_WGSL });
  const mipMod = device.createShaderModule({ code: MIP_WGSL });
  const gbufMod = device.createShaderModule({ code: GBUF_WGSL });
  const relightMod = device.createShaderModule({ code: RELIGHT_POST_WGSL });
  const bloomMod = device.createShaderModule({ code: BLOOM_WGSL });
  const particleCsMod = device.createShaderModule({ code: PARTICLES_WGSL });
  const particleDrawMod = device.createShaderModule({ code: PARTICLES_DRAW_WGSL });

  const group0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const group1Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [group0Layout, group1Layout] });

  const vertexBuffers = [
    { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] },
    { arrayStride: 8, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }] },
  ];

  const MSAA_SAMPLES = 4;

  const makePipeline = (format, blend, writeMask = GPUColorWrite.ALL) =>
    device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: shaderMod, entryPoint: 'vs_main', buffers: vertexBuffers },
      fragment: {
        module: shaderMod,
        entryPoint: 'fs_main',
        targets: [{ format, blend, writeMask }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      multisample: { count: MSAA_SAMPLES },
    });

  const premulBlend = {
    color: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
    alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
  };
  const multiplyBlend = {
    color: { operation: 'add', srcFactor: 'dst', dstFactor: 'zero' },
    alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
  };
  const addBlend = {
    color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
    alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
  };
  const maxBlend = {
    color: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
    alpha: { operation: 'max', srcFactor: 'one', dstFactor: 'one' },
  };

  const pipelines = {
    normal: makePipeline(swapFormat, premulBlend),
    multiply: makePipeline(swapFormat, multiplyBlend),
    normalOff: makePipeline('rgba8unorm', premulBlend),
    multiplyOff: makePipeline('rgba8unorm', multiplyBlend),
    layerAdd: makePipeline('rgba8unorm', addBlend),
    maskR: makePipeline('rgba8unorm', maxBlend, GPUColorWrite.RED),
    maskG: makePipeline('rgba8unorm', maxBlend, GPUColorWrite.GREEN),
    maskB: makePipeline('rgba8unorm', maxBlend, GPUColorWrite.BLUE),
    coverIris: makePipeline('rgba8unorm', {
      color: premulBlend.color,
      alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src-alpha' },
    }, GPUColorWrite.ALPHA),
    maskA: makePipeline('rgba8unorm', maxBlend, GPUColorWrite.ALPHA),
  };

  const gbufGroup0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 208 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const gbufFlowLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const makeGbuf = (cloth, inherit = false) => device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [gbufGroup0Layout, group1Layout, gbufFlowLayout, group1Layout] }),
    vertex: { module: gbufMod, entryPoint: 'vs_gbuf', buffers: [...vertexBuffers, { arrayStride: 8, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x2' }] }] },
    fragment: {
      module: gbufMod,
      entryPoint: 'fs_gbuf',
      targets: [
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        ...(cloth ? [{ format: 'rgba8unorm', writeMask: inherit ? 0 : GPUColorWrite.ALL }] : []),
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: MSAA_SAMPLES },
  });
  const gbufPipeline = makeGbuf(false);
  let clothPipeline = null, trimPipeline = null;

  const relightLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 336 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', multisampled: true } },
      { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const relightPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [relightLayout] }),
    vertex: { module: relightMod, entryPoint: 'vs_post' },
    fragment: { module: relightMod, entryPoint: 'fs_post', targets: [{ format: swapFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const relightHdrPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [relightLayout] }),
    vertex: { module: relightMod, entryPoint: 'vs_post' },
    fragment: {
      module: relightMod,
      entryPoint: 'fs_post_hdr',
      targets: [
        { format: 'rgba16float' },
        { format: 'rgba16float' },
      ],
    },
    primitive: { topology: 'triangle-list' },
  });
  const relightUniformBuf = device.createBuffer({
    size: 336,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const relightUniformData = new Float32Array(84);

  const bloomLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const bloomPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [bloomLayout] });
  const bloomDownPipeline = device.createRenderPipeline({
    layout: bloomPipeLayout,
    vertex: { module: bloomMod, entryPoint: 'vs_bloom' },
    fragment: { module: bloomMod, entryPoint: 'fs_kawase_down', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list' },
  });
  const bloomUpPipeline = device.createRenderPipeline({
    layout: bloomPipeLayout,
    vertex: { module: bloomMod, entryPoint: 'vs_bloom' },
    fragment: { module: bloomMod, entryPoint: 'fs_kawase_up', targets: [{ format: 'rgba16float' }] },
    primitive: { topology: 'triangle-list' },
  });
  const compositePipeline = device.createRenderPipeline({
    layout: bloomPipeLayout,
    vertex: { module: bloomMod, entryPoint: 'vs_bloom' },
    fragment: { module: bloomMod, entryPoint: 'fs_composite', targets: [{ format: swapFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const bloomUniformBuf = device.createBuffer({
    size: UNIFORM_STRIDE * 6,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const bloomUniformStage = new Float32Array((UNIFORM_STRIDE / 4) * 6);

  const PARTICLE_COUNT = 220;
  const particleBuf = device.createBuffer({
    size: PARTICLE_COUNT * 32,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const particleUniformBuf = device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const particleUniformData = new Float32Array(16);
  const particleCsLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 64 } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ],
  });
  const particleDrawLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 64 } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
    ],
  });
  const particleCsPipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [particleCsLayout] }),
    compute: { module: particleCsMod, entryPoint: 'cs_particles' },
  });
  const particleDrawPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [particleDrawLayout] }),
    vertex: { module: particleDrawMod, entryPoint: 'vs_particle' },
    fragment: {
      module: particleDrawMod,
      entryPoint: 'fs_particle',
      targets: [{ format: swapFormat, blend: addBlend }],
    },
    primitive: { topology: 'triangle-list' },
  });
  const particleCsBG = device.createBindGroup({
    layout: particleCsLayout,
    entries: [
      { binding: 0, resource: { buffer: particleUniformBuf } },
      { binding: 1, resource: { buffer: particleBuf } },
    ],
  });
  const particleDrawBG = device.createBindGroup({
    layout: particleDrawLayout,
    entries: [
      { binding: 0, resource: { buffer: particleUniformBuf } },
      { binding: 1, resource: { buffer: particleBuf } },
    ],
  });
  function resetParticles() {
    const init = new Float32Array(PARTICLE_COUNT * 8);
    let seed = 19991211;
    const rnd = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const o = i * 8;
      init[o] = rnd();
      init[o + 1] = rnd();
      init[o + 2] = (rnd() - 0.5) * 0.014;
      init[o + 3] = -0.008 - rnd() * 0.016;
      init[o + 4] = rnd();
      init[o + 5] = 0.65 + rnd() * 0.90;
      init[o + 6] = rnd();
      init[o + 7] = rnd();
    }
    device.queue.writeBuffer(particleBuf, 0, init);
  }
  resetParticles();

  const mipLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const mipPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [mipLayout] }),
    vertex: { module: mipMod, entryPoint: 'vs_mip' },
    fragment: { module: mipMod, entryPoint: 'fs_mip', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });

  const linearSampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });
  const mipSampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  });

  const uniformBuf = device.createBuffer({
    size: UNIFORM_STRIDE * MAX_DRAWS_PER_FRAME,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uniformStage = new Float32Array((UNIFORM_STRIDE / 4) * MAX_DRAWS_PER_FRAME);

  const dynVB = device.createBuffer({
    size: DYN_VB_BYTES,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const dynVBStage = new Float32Array(DYN_VB_BYTES / 4);

  const dummyMaskTex = device.createTexture({
    size: [2, 2],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: dummyMaskTex },
    new Uint8Array(16),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const dummyNormTex = device.createTexture({
    size: [2, 2],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: dummyNormTex },
    new Uint8Array([128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255, 128, 128, 255, 255]),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const dummyDepthTex = device.createTexture({
    size: [2, 2],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: dummyDepthTex },
    new Uint8Array([140, 140, 140, 255, 140, 140, 140, 255, 140, 140, 140, 255, 140, 140, 140, 255]),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const dummyMatTex = device.createTexture({
    size: [2, 2],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: dummyMatTex },
    new Uint8Array([166, 0, 140, 255, 166, 0, 140, 255, 166, 0, 140, 255, 166, 0, 140, 255]),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const dummyFlowTex = device.createTexture({
    size: [2, 2],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture: dummyFlowTex },
    new Uint8Array([128, 255, 128, 255, 128, 255, 128, 255, 128, 255, 128, 255, 128, 255, 128, 255]),
    { bytesPerRow: 8 },
    [2, 2],
  );
  const dummyFlowBG = device.createBindGroup({
    layout: gbufFlowLayout,
    entries: [{ binding: 0, resource: dummyFlowTex.createView() }],
  });
  const dummyMaskBG0 = device.createBindGroup({
    layout: group0Layout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 80 } },
      { binding: 1, resource: linearSampler },
      { binding: 2, resource: dummyMaskTex.createView() },
    ],
  });

  let rtW = 2, rtH = 2;
  let swapMsaaTex = null, swapMsaaView = null;
  let maskTex = null, maskView = null, maskMsaaTex = null, maskMsaaView = null, maskBG0 = null;
  let layerTex = null, layerView = null, layerMsaaTex = null, layerMsaaView = null, layerTexBind = null;
  let sceneColorTex = null, sceneColorView = null, sceneColorMsaaTex = null, sceneColorMsaaView = null;
  let gbufNormTex = null, gbufNormView = null, gbufNormMsaaTex = null, gbufNormMsaaView = null;
  let gbufDepthTex = null, gbufDepthView = null, gbufDepthMsaaTex = null, gbufDepthMsaaView = null;
  let gbufMatTex = null, gbufMatView = null, gbufMatMsaaTex = null, gbufMatMsaaView = null;
  let gbufAuxTex = null, gbufAuxView = null, gbufAuxMsaaTex = null, gbufAuxMsaaView = null;
  let gbufFxTex = null, gbufFxView = null, gbufFxMsaaTex = null, gbufFxMsaaView = null;
  let hdrBaseTex = null, hdrBaseView = null;
  let bloomSeedTex = null, bloomSeedView = null;
  let bloomDown1Tex = null, bloomDown1View = null;
  let bloomDown2Tex = null, bloomDown2View = null;
  let bloomDown3Tex = null, bloomDown3View = null;
  let bloomUp2Tex = null, bloomUp2View = null;
  let bloomUp1Tex = null, bloomUp1View = null;
  let bloomBGs = null;
  let bloomDims = null;
  let relightNormTex = null, relightDepthTex = null, relightMatTex = null, relightBgTex = null;
  let relightBgAspect = 4 / 3;
  let hasRelightMaps = false;
  let hasRelightMatMap = false;
  let packedMetal = false;
  let hasRelightBg = false;
  let hairMaps = null;
  const clothMaps = new Map();
  function clearClothMaps() {
    for (const { maps } of clothMaps.values()) maps.forEach(tex => tex.destroy());
    clothMaps.clear();
  }
  let gbufBG0 = null;
  let relightBG = null;
  let relightActive = false;

  function makeBloomBG(srcView, addView, sparkView) {
    return device.createBindGroup({
      layout: bloomLayout,
      entries: [
        { binding: 0, resource: { buffer: bloomUniformBuf, offset: 0, size: 32 } },
        { binding: 1, resource: mipSampler },
        { binding: 2, resource: srcView },
        { binding: 3, resource: addView },
        { binding: 4, resource: sparkView },
      ],
    });
  }

  function surfaceGroup(maps) {
    return device.createBindGroup({
      layout: gbufGroup0Layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 208 } },
        { binding: 1, resource: linearSampler },
        { binding: 2, resource: maskView },
        { binding: 3, resource: (relightNormTex || dummyNormTex).createView() },
        { binding: 4, resource: (relightDepthTex || dummyDepthTex).createView() },
        { binding: 5, resource: (relightMatTex || dummyMatTex).createView() },
        { binding: 6, resource: (hairMaps?.[0] || dummyNormTex).createView() },
        { binding: 7, resource: (hairMaps?.[1] || dummyMatTex).createView() },
        { binding: 8, resource: (maps?.[0] || dummyMaskTex).createView() },
        { binding: 9, resource: (maps?.[1] || dummyMatTex).createView() },
      ],
    });
  }

  function rebuildRelightBindGroups() {
    if (!maskView) return;
    gbufBG0 = surfaceGroup(null);
    for (const entry of clothMaps.values()) entry.group = surfaceGroup(entry.maps);
    if (sceneColorView && gbufNormView && gbufDepthView && gbufMatView && gbufAuxView && gbufFxView) {
      relightBG = device.createBindGroup({
        layout: relightLayout,
        entries: [
          { binding: 0, resource: { buffer: relightUniformBuf } },
          { binding: 1, resource: linearSampler },
          { binding: 2, resource: sceneColorView },
          { binding: 3, resource: gbufNormView },
          { binding: 4, resource: gbufDepthView },
          { binding: 5, resource: (relightBgTex || dummyDepthTex).createView() },
          { binding: 6, resource: maskView },
          { binding: 7, resource: gbufMatView },
          { binding: 8, resource: gbufAuxView },
          { binding: 9, resource: gbufFxView },
          { binding: 10, resource: sceneColorMsaaView },
        ],
      });
    }
    if (hdrBaseView && bloomSeedView && bloomDown1View && bloomDown2View && bloomDown3View && bloomUp2View && bloomUp1View) {
      bloomBGs = {
        down1: makeBloomBG(bloomSeedView, bloomSeedView, bloomSeedView),
        down2: makeBloomBG(bloomDown1View, bloomDown1View, bloomSeedView),
        down3: makeBloomBG(bloomDown2View, bloomDown2View, bloomSeedView),
        up2: makeBloomBG(bloomDown3View, bloomDown2View, bloomSeedView),
        up1: makeBloomBG(bloomUp2View, bloomDown1View, bloomSeedView),
        comp: makeBloomBG(hdrBaseView, bloomUp1View, bloomSeedView),
      };
    }
  }

  function destroyRelightTargets() {
    const arr = [
      sceneColorTex, sceneColorMsaaTex,
      gbufNormTex, gbufNormMsaaTex,
      gbufDepthTex, gbufDepthMsaaTex,
      gbufMatTex, gbufMatMsaaTex,
      gbufAuxTex, gbufAuxMsaaTex,
      gbufFxTex, gbufFxMsaaTex,
      hdrBaseTex, bloomSeedTex, bloomDown1Tex, bloomDown2Tex, bloomDown3Tex, bloomUp2Tex, bloomUp1Tex,
    ];
    for (const t of arr) { if (t) { try { t.destroy(); } catch (_) {} } }
    sceneColorTex = sceneColorMsaaTex = null;
    gbufNormTex = gbufNormMsaaTex = gbufDepthTex = gbufDepthMsaaTex = null;
    gbufMatTex = gbufMatMsaaTex = gbufAuxTex = gbufAuxMsaaTex = gbufFxTex = gbufFxMsaaTex = null;
    hdrBaseTex = bloomSeedTex = bloomDown1Tex = bloomDown2Tex = bloomDown3Tex = bloomUp2Tex = bloomUp1Tex = null;
    sceneColorView = sceneColorMsaaView = null;
    gbufNormView = gbufNormMsaaView = gbufDepthView = gbufDepthMsaaView = null;
    gbufMatView = gbufMatMsaaView = gbufAuxView = gbufAuxMsaaView = gbufFxView = gbufFxMsaaView = null;
    hdrBaseView = bloomSeedView = bloomDown1View = bloomDown2View = bloomDown3View = bloomUp2View = bloomUp1View = null;
    bloomBGs = null;
  }

  function ensureRelightTargets() {
    if (sceneColorTex && sceneColorTex.width === rtW && sceneColorTex.height === rtH) return;
    destroyRelightTargets();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const msaaUsage = GPUTextureUsage.RENDER_ATTACHMENT;
    sceneColorTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    sceneColorView = sceneColorTex.createView();
    sceneColorMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage | GPUTextureUsage.TEXTURE_BINDING });
    sceneColorMsaaView = sceneColorMsaaTex.createView();
    gbufNormTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufNormView = gbufNormTex.createView();
    gbufNormMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
    gbufNormMsaaView = gbufNormMsaaTex.createView();
    gbufDepthTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufDepthView = gbufDepthTex.createView();
    gbufDepthMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
    gbufDepthMsaaView = gbufDepthMsaaTex.createView();
    gbufMatTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufMatView = gbufMatTex.createView();
    gbufMatMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
    gbufMatMsaaView = gbufMatMsaaTex.createView();
    gbufAuxTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufAuxView = gbufAuxTex.createView();
    gbufAuxMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
    gbufAuxMsaaView = gbufAuxMsaaTex.createView();
    gbufFxTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufFxView = gbufFxTex.createView();
    gbufFxMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
    gbufFxMsaaView = gbufFxMsaaTex.createView();
    const w1 = Math.max(2, rtW >> 1), h1 = Math.max(2, rtH >> 1);
    const w2 = Math.max(2, w1 >> 1), h2 = Math.max(2, h1 >> 1);
    const w3 = Math.max(2, w2 >> 1), h3 = Math.max(2, h2 >> 1);
    hdrBaseTex = device.createTexture({ size: [rtW, rtH], format: 'rgba16float', usage });
    hdrBaseView = hdrBaseTex.createView();
    bloomSeedTex = device.createTexture({ size: [rtW, rtH], format: 'rgba16float', usage });
    bloomSeedView = bloomSeedTex.createView();
    bloomDown1Tex = device.createTexture({ size: [w1, h1], format: 'rgba16float', usage });
    bloomDown1View = bloomDown1Tex.createView();
    bloomDown2Tex = device.createTexture({ size: [w2, h2], format: 'rgba16float', usage });
    bloomDown2View = bloomDown2Tex.createView();
    bloomDown3Tex = device.createTexture({ size: [w3, h3], format: 'rgba16float', usage });
    bloomDown3View = bloomDown3Tex.createView();
    bloomUp2Tex = device.createTexture({ size: [w2, h2], format: 'rgba16float', usage });
    bloomUp2View = bloomUp2Tex.createView();
    bloomUp1Tex = device.createTexture({ size: [w1, h1], format: 'rgba16float', usage });
    bloomUp1View = bloomUp1Tex.createView();
    bloomDims = { w0: rtW, h0: rtH, w1, h1, w2, h2, w3, h3 };
    rebuildRelightBindGroups();
  }

  function makeFlowTexture(flow) {
    if (!flow || !flow.w || !flow.h || !Array.isArray(flow.tx) || !Array.isArray(flow.ty)) return null;
    const w = flow.w | 0, h = flow.h | 0;
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const tx = Math.max(-1, Math.min(1, (flow.tx[i] || 0) * 0.01));
      const ty = Math.max(-1, Math.min(1, (flow.ty[i] || 0) * 0.01));
      const k = Math.max(-1, Math.min(1, ((flow.k && flow.k[i]) || 0) * 0.01));
      const len = Math.hypot(tx, ty) || 1;
      const o = i * 4;
      data[o] = Math.round(((tx / len) * 0.5 + 0.5) * 255);
      data[o + 1] = Math.round(((ty / len) * 0.5 + 0.5) * 255);
      data[o + 2] = Math.round((k * 0.5 + 0.5) * 255);
      data[o + 3] = 255;
    }
    const tex = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    trackedTextures.push(tex);
    device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: w * 4 }, [w, h]);
    const bg = device.createBindGroup({
      layout: gbufFlowLayout,
      entries: [{ binding: 0, resource: tex.createView() }],
    });
    return { tex, bg, w, h };
  }

  function uploadRawTex(source) {
    const w = Math.max(2, source.naturalWidth || source.width || 2);
    const h = Math.max(2, source.naturalHeight || source.height || 2);
    const tex = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture(
      { source },
      { texture: tex, premultipliedAlpha: false },
      [w, h],
    );
    return { tex, w, h };
  }

  function buildSurfaceMaps(normal, depth, material, clothLayers = null) {
    const ref = material || normal;
    const width = ref.naturalWidth || ref.width;
    const height = ref.naturalHeight || ref.height;
    const scale = Math.min(1, 512 / Math.max(width, height));
    const w = Math.round(width * scale), h = Math.round(height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    function read(source) {
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(source, 0, 0, w, h);
      return ctx.getImageData(0, 0, w, h).data;
    }
    function upload(maps) {
      if (!maps) return null;
      return [maps.surface, maps.response].map(data => {
        const tex = device.createTexture({ size: [w, h], format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: w * 4 }, [w, h]);
        return tex;
      });
    }
    const nData = read(normal);
    const dData = read(depth);
    packedMetal = !material && hasPackedMetal(dData);
    const mData = material ? read(material) : null;
    const hair = mData ? upload(hairSurface(w, h, nData, dData, mData)) : null;
    if (!clothLayers) return hair;
    const sx = w / Math.max(1, clothLayers.cw);
    const sy = h / Math.max(1, clothLayers.ch);
    const stack = clothLayers.surfaces ?? [
      ...clothLayers.backings.map(l => ({ ...l, backing: true })),
      ...clothLayers.occluders,
    ];
    // A rest-space map describes only the topmost material. Walk the
    // painter stack backwards and reconstruct each hidden surface from
    // that draw's own exposed samples, including cloth over other cloth.
    const above = new Uint8Array(w * h * 4);
    for (let i = stack.length - 1; i >= 0; i--) {
      const l = stack[i];
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(l.img, l.x * sx, l.y * sy, l.w * sx, l.h * sy);
      const pixels = ctx.getImageData(0, 0, w, h).data;
      if (l.backing && l.tex && !clothMaps.has(l.tex)) {
        const maps = upload(clothSurface(w, h, nData, dData, mData, above, pixels));
        if (maps) clothMaps.set(l.tex, { maps });
      }
      for (let a = 3; a < above.length; a += 4) above[a] = Math.max(above[a], pixels[a]);
    }
    return hair;
  }

  function setRelightMaps(normSource, depthSource, matSource = null, clothLayers = null) {
    packedMetal = false;
    hairMaps?.forEach(tex => tex.destroy());
    hairMaps = null;
    clearClothMaps();
    if (relightNormTex) { try { relightNormTex.destroy(); } catch (_) {} relightNormTex = null; }
    if (relightDepthTex) { try { relightDepthTex.destroy(); } catch (_) {} relightDepthTex = null; }
    if (relightMatTex) { try { relightMatTex.destroy(); } catch (_) {} relightMatTex = null; }
    if (normSource && depthSource) {
      relightNormTex = uploadRawTex(normSource).tex;
      relightDepthTex = uploadRawTex(depthSource).tex;
      if (matSource) {
        relightMatTex = uploadRawTex(matSource).tex;
        hasRelightMatMap = true;
      } else {
        hasRelightMatMap = false;
      }
      try {
        hairMaps = buildSurfaceMaps(normSource, depthSource, matSource, clothLayers);
      } catch (e) { console.warn('Surface map completion unavailable', e); }
      hasRelightMaps = true;
    } else {
      hasRelightMaps = false;
      hasRelightMatMap = false;
    }
    rebuildRelightBindGroups();
  }

  function setRelightBg(bgSource) {
    if (relightBgTex) { try { relightBgTex.destroy(); } catch (_) {} relightBgTex = null; }
    if (bgSource) {
      const r = uploadRawTex(bgSource);
      relightBgTex = r.tex;
      relightBgAspect = r.w / Math.max(1, r.h);
      hasRelightBg = true;
    } else {
      hasRelightBg = false;
      relightBgAspect = 4 / 3;
    }
    rebuildRelightBindGroups();
  }

  function makeTexBind(tex) {
    return {
      tex,
      bg: device.createBindGroup({
        layout: group1Layout,
        entries: [{ binding: 0, resource: tex.createView() }],
      }),
    };
  }

  function resizeTargets(w, h) {
    w = Math.max(2, w | 0);
    h = Math.max(2, h | 0);
    if (maskTex && rtW === w && rtH === h) return;
    rtW = w;
    rtH = h;
    if (swapMsaaTex) swapMsaaTex.destroy();
    if (maskTex) maskTex.destroy();
    if (maskMsaaTex) maskMsaaTex.destroy();
    if (layerTex) layerTex.destroy();
    if (layerMsaaTex) layerMsaaTex.destroy();
    swapMsaaTex = device.createTexture({
      size: [w, h],
      sampleCount: MSAA_SAMPLES,
      format: swapFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    swapMsaaView = swapMsaaTex.createView();
    maskTex = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    maskView = maskTex.createView();
    maskMsaaTex = device.createTexture({
      size: [w, h],
      sampleCount: MSAA_SAMPLES,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    maskMsaaView = maskMsaaTex.createView();
    maskBG0 = device.createBindGroup({
      layout: group0Layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 112 } },
        { binding: 1, resource: linearSampler },
        { binding: 2, resource: maskView },
      ],
    });
    layerTex = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    layerView = layerTex.createView();
    layerMsaaTex = device.createTexture({
      size: [w, h],
      sampleCount: MSAA_SAMPLES,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    layerMsaaView = layerMsaaTex.createView();
    layerTexBind = makeTexBind(layerTex);
    if (sceneColorTex) {
      destroyRelightTargets();
    }
    rebuildRelightBindGroups();
  }
  resizeTargets(canvas.width || 2, canvas.height || 2);

  function generateMipmaps(tex, mipCount) {
    if (mipCount <= 1) return;
    const enc = device.createCommandEncoder();
    for (let i = 1; i < mipCount; i++) {
      const bg = device.createBindGroup({
        layout: mipLayout,
        entries: [
          { binding: 0, resource: mipSampler },
          { binding: 1, resource: tex.createView({ baseMipLevel: i - 1, mipLevelCount: 1 }) },
        ],
      });
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: tex.createView({ baseMipLevel: i, mipLevelCount: 1 }),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        }],
      });
      pass.setPipeline(mipPipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
    device.queue.submit([enc.finish()]);
  }

  function makeTexture(source, mipmap = true) {
    const w = Math.max(1, source.naturalWidth || source.width || 2);
    const h = Math.max(1, source.naturalHeight || source.height || 2);
    const mipLevelCount = mipmap ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1;
    const tex = device.createTexture({
      size: [w, h],
      mipLevelCount,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    trackedTextures.push(tex);
    device.queue.copyExternalImageToTexture(
      { source },
      { texture: tex, premultipliedAlpha: true },
      [w, h],
    );
    if (mipLevelCount > 1) generateMipmaps(tex, mipLevelCount);
    const bind = makeTexBind(tex);
    bind.w = w;
    bind.h = h;
    bind.mipLevelCount = mipLevelCount;
    return bind;
  }

  function updateTexture(texObj, source) {
    texObj.revision = (texObj.revision || 0) + 1;
    const w = source.width || texObj.w;
    const h = source.height || texObj.h;
    device.queue.copyExternalImageToTexture(
      { source },
      { texture: texObj.tex, premultipliedAlpha: true },
      [w, h],
    );
    if (texObj.mipLevelCount > 1) generateMipmaps(texObj.tex, texObj.mipLevelCount);
  }

  function makeStaticBuffer(typed, usage) {
    const byteLen = Math.max(4, Math.ceil(typed.byteLength / 4) * 4);
    const buf = device.createBuffer({ size: byteLen, usage: usage | GPUBufferUsage.COPY_DST });
    trackedBuffers.push(buf);
    device.queue.writeBuffer(buf, 0, typed);
    return buf;
  }

  function makeMesh(pos, uv, idx) {
    const posBuf = makeStaticBuffer(pos, GPUBufferUsage.VERTEX);
    const uvBuf = makeStaticBuffer(uv, GPUBufferUsage.VERTEX);
    const idxBuf = makeStaticBuffer(idx, GPUBufferUsage.INDEX);
    return {
      pos,
      uv,
      idx,
      posBuf,
      uvBuf,
      idxBuf,
      count: idx.length,
      nv: pos.length >> 1,
      dynOffset: -1,
      dynFrame: -1,
    };
  }

  function gridMesh(L, cell, maxDiv = 0) {
    const effCell = maxDiv > 0 ? Math.max(cell, Math.ceil(Math.max(L.w, L.h) / maxDiv)) : cell;
    const nx = Math.max(2, Math.ceil(L.w / effCell));
    const ny = Math.max(2, Math.ceil(L.h / effCell));
    const n = (nx + 1) * (ny + 1);
    const rest = new Float32Array(n * 2);
    const uv = new Float32Array(n * 2);
    const idx = [];
    for (let j = 0, k = 0; j <= ny; j++) {
      for (let i = 0; i <= nx; i++, k++) {
        rest[k * 2] = L.x + (L.w * i) / nx;
        rest[k * 2 + 1] = L.y + (L.h * j) / ny;
        uv[k * 2] = i / nx;
        uv[k * 2 + 1] = j / ny;
        if (i < nx && j < ny) idx.push(k, k + 1, k + nx + 1, k + 1, k + nx + 2, k + nx + 1);
      }
    }
    const m = makeMesh(new Float32Array(n * 2), uv, new Uint16Array(idx));
    m.columns = nx + 1;
    m.rest = rest;
    m.n = n;
    return m;
  }

  function stripMesh(maxVerts) {
    const m = makeMesh(new Float32Array(maxVerts * 2), new Float32Array(maxVerts * 2), new Uint16Array(maxVerts * 3));
    m.count = 0;
    return m;
  }

  const whiteCanvas = document.createElement('canvas');
  whiteCanvas.width = 2;
  whiteCanvas.height = 2;
  const wctx = whiteCanvas.getContext('2d');
  wctx.fillStyle = '#ffffff';
  wctx.fillRect(0, 0, 2, 2);
  const WHITE = makeTexture(whiteCanvas, false);

  const glossCanvas = document.createElement('canvas');
  glossCanvas.width = 64;
  glossCanvas.height = 64;
  const gctx = glossCanvas.getContext('2d');
  const ggrad = gctx.createRadialGradient(32, 32, 3, 32, 32, 28);
  ggrad.addColorStop(0, 'rgba(255,255,255,1)');
  ggrad.addColorStop(0.68, 'rgba(255,255,255,0.95)');
  ggrad.addColorStop(1, 'rgba(255,255,255,0)');
  gctx.fillStyle = ggrad;
  gctx.fillRect(0, 0, 64, 64);
  const GLOSS_TEX = makeTexture(glossCanvas, false);

  // Fullscreen NDC quad: vertex shader negates y so aPos.y=-1 maps to NDC y=+1 (top, uv.y=0).
  const fsQuad = makeMesh(
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
    new Uint16Array([0, 1, 2, 1, 3, 2]),
  );
  const outlineQuad = makeMesh(
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]),
    new Uint16Array([0, 1, 2, 1, 3, 2]),
  );

  let frameSeq = 0;
  let drawCount = 0;
  let dynFloatOffset = 0;
  let currentView = [0, 0, 1, 1];
  let encoder = null;
  let swapView = null;
  let mainPass = null;
  let mainCleared = false;
  let activePass = null;
  let activePipe = null;
  let inLayerPass = false;
  const pendingStaticUploads = [];

  function allocUniform(view4, sel1, sel2, tint, alpha, mode, invFace = 0) {
    if (drawCount >= MAX_DRAWS_PER_FRAME) return -1;
    const off = drawCount * (UNIFORM_STRIDE / 4);
    const s = uniformStage;
    s[off] = view4[0]; s[off + 1] = view4[1]; s[off + 2] = view4[2]; s[off + 3] = view4[3];
    s[off + 4] = sel1[0]; s[off + 5] = sel1[1]; s[off + 6] = sel1[2]; s[off + 7] = sel1[3];
    s[off + 8] = sel2[0]; s[off + 9] = sel2[1]; s[off + 10] = sel2[2]; s[off + 11] = sel2[3];
    s[off + 12] = tint[0]; s[off + 13] = tint[1]; s[off + 14] = tint[2]; s[off + 15] = alpha;
    s[off + 16] = mode; s[off + 17] = invFace; s[off + 18] = 0; s[off + 19] = 0;
    const byteOff = drawCount * UNIFORM_STRIDE;
    drawCount++;
    return byteOff;
  }

  function stagePos(mesh, countFloats) {
    const n = countFloats || mesh.pos.length;
    if (dynFloatOffset + n > dynVBStage.length) return -1;
    const byteOff = dynFloatOffset * 4;
    dynVBStage.set(n === mesh.pos.length ? mesh.pos : mesh.pos.subarray(0, n), dynFloatOffset);
    dynFloatOffset += n;
    mesh.dynOffset = byteOff;
    mesh.dynFrame = frameSeq;
    return byteOff;
  }

  function uploadPos(mesh) {
    stagePos(mesh, mesh.pos.length);
  }

  function uploadAll(mesh, nv, ni) {
    mesh.nv = nv;
    mesh.count = ni;
    stagePos(mesh, nv * 2);
    pendingStaticUploads.push({ buf: mesh.uvBuf, data: mesh.uv.slice(0, nv * 2) });
    pendingStaticUploads.push({ buf: mesh.idxBuf, data: mesh.idx.slice(0, ni) });
  }

  let frameStartMs = 0;
  let frameMsEma = 0;
  let frameSamples = 0;
  let lastFrameMs = 0;

  function beginFrame(view4, useRelight = false) {
    frameStartMs = performance.now();
    resizeTargets(canvas.width, canvas.height);
    relightActive = !!useRelight;
    if (relightActive) ensureRelightTargets();
    frameSeq++;
    drawCount = 0;
    dynFloatOffset = 0;
    pendingStaticUploads.length = 0;
    currentView = view4;
    encoder = device.createCommandEncoder();
    swapView = ctx.getCurrentTexture().createView();
    mainPass = null;
    mainCleared = false;
    activePass = null;
    activePipe = null;
    inLayerPass = false;
  }

  function beginMaskPass() {
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = encoder.beginRenderPass({
      colorAttachments: [{
        view: maskMsaaView,
        resolveTarget: maskView,
        loadOp: 'clear',
        storeOp: 'discard',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    activePipe = null;
  }

  const dynamicOffset = new Uint32Array(1);
  function setUniform(group, offset) {
    dynamicOffset[0] = offset;
    activePass.setBindGroup(0, group, dynamicOffset, 0, 1);
  }

  function drawIndexed(mesh) {
    if (mesh.dynFrame === frameSeq && mesh.dynOffset >= 0) {
      activePass.setVertexBuffer(0, dynVB, mesh.dynOffset, mesh.nv * 8);
    } else {
      activePass.setVertexBuffer(0, mesh.posBuf);
    }
    activePass.setVertexBuffer(1, mesh.uvBuf);
    activePass.setIndexBuffer(mesh.idxBuf, 'uint16');
    activePass.drawIndexed(mesh.count);
  }

  const maskPipelines = [pipelines.maskR, pipelines.maskG, pipelines.maskB, pipelines.maskA, pipelines.coverIris];
  function drawMask(channel, mesh, tex, alpha) {
    if (!mesh || mesh.count <= 0 || alpha <= 0.003) return;
    const pipe = maskPipelines[channel];
    const uOff = allocUniform(currentView, NONE_MASK, NONE_MASK, ONE_TINT, alpha, 2);
    if (uOff < 0) return;
    if (activePipe !== pipe) { activePass.setPipeline(pipe); activePipe = pipe; }
    setUniform(dummyMaskBG0, uOff);
    activePass.setBindGroup(1, tex.bg);
    drawIndexed(mesh);
  }

  function endMaskPass() {
    if (activePass) { activePass.end(); activePass = null; }
    activePipe = null;
  }

  function ensureMainPass() {
    if (mainPass) return;
    mainPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: relightActive ? sceneColorMsaaView : swapMsaaView,
        resolveTarget: relightActive ? sceneColorView : swapView,
        loadOp: mainCleared ? 'load' : 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    mainCleared = true;
    activePass = mainPass;
    activePipe = null;
  }

  function drawMesh(mesh, tex, alpha, opts = {}) {
    if (!mesh || mesh.count <= 0 || alpha <= 0.003) return;
    const sel1 = opts.sel1 || NONE_MASK;
    const sel2 = opts.sel2 || NONE_MASK;
    const tint = opts.tint || ONE_TINT;
    const multiply = !!opts.multiply;
    const view4 = opts.view || currentView;
    const mode = multiply ? 1 : 0;
    const normPipe = relightActive ? pipelines.normalOff : pipelines.normal;
    const multPipe = relightActive ? pipelines.multiplyOff : pipelines.multiply;
    const pipe = inLayerPass ? pipelines.layerAdd : (multiply ? multPipe : normPipe);
    if (!inLayerPass) ensureMainPass();
    const invFace = !inLayerPass && opts.excludeFace ? 1 : 0;
    const uOff = allocUniform(view4, inLayerPass ? NONE_MASK : sel1, inLayerPass ? NONE_MASK : sel2, tint, alpha, mode, invFace);
    if (uOff < 0) return;
    // params.zw holds the iris view slope, or the out-of-range tag for a
    // separate pupil / catchlight that must stay inside the visible iris.
    if (opts.irisRay) {
      uniformStage[uOff / 4 + 18] = opts.irisRay.x;
      uniformStage[uOff / 4 + 19] = opts.irisRay.y;
    } else if (opts.clipIris) {
      uniformStage[uOff / 4 + 18] = 2;
    }
    const bg0 = inLayerPass ? dummyMaskBG0 : maskBG0;
    if (activePipe !== pipe) { activePass.setPipeline(pipe); activePipe = pipe; }
    setUniform(bg0, uOff);
    activePass.setBindGroup(1, tex.bg);
    drawIndexed(mesh);
  }

  function drawFaceOutline(inkRgb, alpha, strokePx, jawStartScrY, jawEndScrY, ndcBox = null) {
    if (alpha <= 0.004 || strokePx <= 0.1 || inLayerPass) return;
    ensureMainPass();
    const stepX = strokePx / Math.max(2, rtW);
    const stepY = strokePx / Math.max(2, rtH);
    const uOff = allocUniform([0, 0, 1, 1], [stepX, stepY, jawStartScrY, jawEndScrY], NONE_MASK, inkRgb || [0.22, 0.18, 0.17], alpha, 3, 0);
    if (uOff < 0) return;
    const normPipe = relightActive ? pipelines.normalOff : pipelines.normal;
    if (activePipe !== normPipe) { activePass.setPipeline(normPipe); activePipe = normPipe; }
    setUniform(maskBG0, uOff);
    activePass.setBindGroup(1, WHITE.bg);
    if (ndcBox) {
      const p = outlineQuad.pos;
      p[0] = ndcBox[0]; p[1] = ndcBox[1];
      p[2] = ndcBox[2]; p[3] = ndcBox[1];
      p[4] = ndcBox[0]; p[5] = ndcBox[3];
      p[6] = ndcBox[2]; p[7] = ndcBox[3];
      const off = stagePos(outlineQuad, 8);
      if (off >= 0) {
        activePass.setVertexBuffer(0, dynVB, off, 32);
      } else {
        activePass.setVertexBuffer(0, fsQuad.posBuf);
      }
    } else {
      activePass.setVertexBuffer(0, fsQuad.posBuf);
    }
    activePass.setVertexBuffer(1, fsQuad.uvBuf);
    activePass.setIndexBuffer(fsQuad.idxBuf, 'uint16');
    activePass.drawIndexed(fsQuad.count);
  }

  function makeLayer(drawFn, sel1, sel2, alpha = 1) {
    if (alpha <= 0.003) return;
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = encoder.beginRenderPass({
      colorAttachments: [{
        view: layerMsaaView,
        resolveTarget: layerView,
        loadOp: 'clear',
        storeOp: 'discard',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    inLayerPass = true;
    activePipe = null;
    drawFn();
    activePass.end();
    activePass = null;
    inLayerPass = false;
    activePipe = null;
    ensureMainPass();
    drawMesh(fsQuad, layerTexBind, alpha, { sel1, sel2, view: [0, 0, 1, 1] });
  }

  const paintSprite = createPaintCache(device, linearSampler, makeTexBind, generateMipmaps, trackedTextures);
  let medium = MEDIUM.CLASSIC;
  let clothGain = device.limits.maxColorAttachmentBytesPerSample >= 48 ? 1.30 : 0, clothDebug = false;
  function beginGbufPass(selectedMedium) {
    medium = selectedMedium;
    if (!relightActive || (!hasRelightMaps && medium === MEDIUM.CLASSIC)) return false;
    if (mainPass) { mainPass.end(); mainPass = null; }
    // Scene color has resolved. Reuse its MSAA surface for fabric slopes,
    // keeping alpha-blended hair tangents independent at garment boundaries.
    const cloth = (clothGain > 0 || clothDebug) && medium === MEDIUM.OPTICS;
    if (cloth) clothPipeline ??= makeGbuf(true);
    activePass = encoder.beginRenderPass({
      colorAttachments: [
        { view: gbufNormMsaaView, resolveTarget: gbufNormView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufDepthMsaaView, resolveTarget: gbufDepthView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufMatMsaaView, resolveTarget: gbufMatView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufAuxMsaaView, resolveTarget: gbufAuxView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufFxMsaaView, resolveTarget: gbufFxView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ...(cloth ? [{ view: sceneColorMsaaView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }] : []),
      ],
    });
    activePipe = cloth ? clothPipeline : gbufPipeline;
    activePass.setPipeline(activePipe);
    return true;
  }

  function drawGbufMesh(mesh, tex, rect4, rot3, opts = {}) {
    if (!mesh || mesh.count <= 0 || !activePass || drawCount >= MAX_DRAWS_PER_FRAME) return;
    const sel1 = opts.sel1 || NONE_MASK;
    const sel2 = opts.sel2 || NONE_MASK;
    const invFace = opts.excludeFace ? 1 : 0;
    const matType = opts.matType !== undefined ? opts.matType : (opts.isSkin ? 2 : 0);
    const off = drawCount * (UNIFORM_STRIDE / 4);
    const s = uniformStage;
    s[off] = currentView[0]; s[off + 1] = currentView[1]; s[off + 2] = currentView[2]; s[off + 3] = currentView[3];
    s[off + 4] = sel1[0]; s[off + 5] = sel1[1]; s[off + 6] = sel1[2]; s[off + 7] = sel1[3];
    s[off + 8] = sel2[0]; s[off + 9] = sel2[1]; s[off + 10] = sel2[2]; s[off + 11] = sel2[3];
    s[off + 12] = rect4[0]; s[off + 13] = rect4[1]; s[off + 14] = rect4[2]; s[off + 15] = rect4[3];
    const fc = opts.faceCenter;
    const cr = opts.cuvRoll;
    const fm = opts.flowMap;
    s[off + 16] = rot3[0]; s[off + 17] = rot3[1]; s[off + 18] = rot3[2]; s[off + 19] = invFace + matType * 2;
    s[off + 20] = fc ? fc[0] : 0; s[off + 21] = fc ? fc[1] : 0;
    s[off + 22] = hairMaps ? 3 : hasRelightMatMap ? 2 : !hasRelightMaps ? -1 : packedMetal ? 1 : 0;
    s[off + 23] = opts.canvasAspect || 1;
    s[off + 24] = cr ? cr[0] : 0; s[off + 25] = cr ? cr[1] : 0; s[off + 26] = cr ? cr[2] : 1; s[off + 27] = cr ? cr[3] : 0;
    s[off + 28] = fm ? fm[0] : 1; s[off + 29] = fm ? fm[1] : 1; s[off + 30] = fm ? fm[2] : 0; s[off + 31] = fm ? fm[3] : 0;
    s[off + 32] = opts.isAccessory ? 1 : 0;
    s[off + 33] = opts.frontRelief ? 1 : 0;
    s[off + 34] = opts.flowTex ? 1 : 0;
    s[off + 35] = opts.layerAspect || 1;
    s[off + 36] = opts.shadowOrder ?? 0;
    s[off + 37] = opts.opacity ?? 1;
    s[off + 38] = opts.torso ? 1 : 0;
    const textile = (clothGain || clothDebug) && medium === MEDIUM.OPTICS;
    if (textile) {
      // Painted piping follows the cloth below. Its sparse cutout would
      // otherwise erase the underlying slope along each stroke.
      if (opts.piping) trimPipeline ??= makeGbuf(true, true);
      const pipe = opts.piping ? trimPipeline : clothPipeline;
      if (pipe !== activePipe) {
        activePass.setPipeline(pipe);
        activePipe = pipe;
      }
    }
    const cloth = textile && !opts.piping && opts.clothRole &&
      mesh.columns && dynFloatOffset + mesh.nv * 2 <= dynVBStage.length;
    s[off + 39] = cloth ? opts.clothRole : 0;
    if (cloth) {
      clothFlex(mesh, dynVBStage, dynFloatOffset);
      activePass.setVertexBuffer(2, dynVB, dynFloatOffset * 4, mesh.nv * 8);
      dynFloatOffset += mesh.nv * 2;
    } else {
      activePass.setVertexBuffer(2, mesh.uvBuf);
    }
    s[off + 40] = medium;
    if (opts.portraitFrame) s.set(opts.portraitFrame, off + 41);
    if (opts.ir) s.set(opts.ir.mat, off + 44);
    s[off + 48] = opts.ir?.overrideMaterial ? 1 : 0;
    s[off + 49] = opts.ir?.domain === 'metal' ? 1 : 0;
    s[off + 50] = opts.ir?.occluder === false ? 0 : 1;
    if (matType === 1) s[off + 39] = opts.frontRelief ? -1 : -2;
    const uOff = drawCount * UNIFORM_STRIDE;
    drawCount++;
    setUniform(clothMaps.get(tex)?.group ?? gbufBG0, uOff);
    activePass.setBindGroup(1, tex.bg);
    activePass.setBindGroup(2, opts.flowTex ? opts.flowTex.bg : dummyFlowBG);
    const needsPaint = medium === MEDIUM.ACRYLIC && (matType < 2 || matType === 5) && !opts.isAccessory;
    activePass.setBindGroup(3, needsPaint ? paintSprite(tex) : tex.bg);
    drawIndexed(mesh);
  }

  function endGbufPass() {
    if (activePass) { activePass.end(); activePass = null; }
    activePipe = null;
  }

  function writeBloomSlot(slot, invW, invH, offsetOrBg, gain, extraX = 1, extraY = 0) {
    const o = slot * (UNIFORM_STRIDE / 4);
    bloomUniformStage[o] = invW;
    bloomUniformStage[o + 1] = invH;
    bloomUniformStage[o + 2] = offsetOrBg;
    bloomUniformStage[o + 3] = gain;
    bloomUniformStage[o + 4] = extraX;
    bloomUniformStage[o + 5] = extraY;
    bloomUniformStage[o + 6] = 0;
    bloomUniformStage[o + 7] = 0;
  }

  function endFrame(relightCfg = null) {
    if (!mainCleared) ensureMainPass();
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = null;
    if (relightActive && relightCfg && relightBG) {
      const u = relightUniformData;
      const bgM = relightCfg.bgMode === 'darkWarm' ? 2
        : relightCfg.bgMode === 'darkCool' ? 3
        : (relightCfg.bgMode === 'img' && hasRelightBg ? 1 : 0);
      const aspect = Math.max(1, rtW) / Math.max(1, rtH);
      u[0] = relightCfg.timeSec || 0; u[1] = hasRelightMaps ? 1 : 0; u[2] = aspect; u[3] = bgM;
      const sa = relightCfg.skyAmb || [0.30, 0.36, 0.50];
      u[4] = sa[0]; u[5] = sa[1]; u[6] = sa[2]; u[7] = relightCfg.aoStrength ?? 0.65;
      const ga = relightCfg.gndAmb || [0.26, 0.22, 0.22];
      u[8] = ga[0]; u[9] = ga[1]; u[10] = ga[2]; u[11] = relightCfg.sssStrength ?? 0.72;
      const kd = relightCfg.keyDir || [-0.82, 0.44, 0.36];
      u[12] = kd[0]; u[13] = kd[1]; u[14] = kd[2]; u[15] = relightCfg.selfShadowStrength ?? 0.78;
      const kc = relightCfg.keyCol || [1.38, 1.14, 0.78];
      u[16] = kc[0]; u[17] = kc[1]; u[18] = kc[2]; u[19] = relightCfg.keyWrap ?? 0.16;
      const rd = relightCfg.rimDir || [-0.48, 0.92, -0.52];
      u[20] = rd[0]; u[21] = rd[1]; u[22] = rd[2]; u[23] = relightCfg.rimStrength ?? 0.72;
      const rc = relightCfg.rimCol || [1.0, 0.85, 0.52];
      u[24] = rc[0]; u[25] = rc[1]; u[26] = rc[2]; u[27] = relightCfg.rimPower ?? 2.4;
      u[28] = relightCfg.rayStrength ?? 1.0;
      u[29] = relightCfg.rayShadow ?? 0.78;
      u[30] = relightCfg.parallaxX ?? 0;
      u[31] = relightCfg.parallaxY ?? 0;
      u[32] = relightCfg.metalGain ?? 1.25;
      u[33] = relightCfg.hairGain ?? 0.65;
      u[34] = relightBgAspect;
      u[35] = relightCfg.bgExposure ?? 0.68;
      const lan = relightCfg.lantern;
      const lanOn = Boolean(lan && lan.strength > 0.005);
      if (lanOn) {
        u[36] = lan.x; u[37] = lan.y; u[38] = lan.z ?? 0.86; u[39] = lan.strength;
        u[40] = lan.color[0]; u[41] = lan.color[1]; u[42] = lan.color[2]; u[43] = lan.falloffK ?? 2.8;
      } else {
        u[36] = 0.5; u[37] = 0.5; u[38] = 0.86; u[39] = 0;
        u[40] = 1.4; u[41] = 1.05; u[42] = 0.65; u[43] = 2.8;
      }
      const mfx = relightCfg.matfx;
      const fxMaster = mfx && mfx.enabled ? 1 : 0;
      const bloomGain = fxMaster ? (mfx.bloom ?? 1) : 0;
      const particlesGain = fxMaster ? (mfx.particles ?? 0) : 0;
      u[44] = fxMaster;
      u[45] = fxMaster ? (mfx.jewel ?? 1) : 0;
      u[46] = fxMaster ? (mfx.hairShadow ?? 1) : 0;
      u[47] = fxMaster ? (mfx.hairAniso ?? 1) : 0;
      u[48] = fxMaster ? (mfx.eye ?? 1) : 0;
      u[49] = fxMaster ? (mfx.impasto ?? 1) : 0;
      u[50] = bloomGain;
      u[51] = particlesGain;
      const hs = relightCfg.headState || [0, 0, 0, 1];
      u[52] = hs[0] || 0; u[53] = hs[1] || 0; u[54] = hs[2] || 0; u[55] = hs[3] ?? 1;
      const lanVx = (lan && lan.vx) || 0;
      const lanVy = (lan && lan.vy) || 0;
      const dtSec = relightCfg.dtSec || 0;
      const moodId = bgM === 2 ? 2 : (bgM === 3 ? 3 : 1);
      const zoomScale = relightCfg.zoomScale || 1;
      u[56] = lanVx; u[57] = lanVy; u[58] = dtSec; u[59] = zoomScale;
      u[60] = medium;
      u[61] = bgM === 1 && medium === MEDIUM.OPTICS && relightCfg.windowLight ? 1 : 0;
      u[62] = relightCfg.irisLens ? 1 : 0;
      u[63] = mfx?.hairShader === 'matte' ? 1 : mfx?.hairShader === 'silk' ? 2 : mfx?.hairShader === 'band' ? 3 : 0;
      const ec = relightCfg.eyeCenters || [0, 0, 0, 0];
      const er = relightCfg.eyeRadii || [0.001, 0.001, 0.001, 0.001];
      u[64] = ec[0] || 0; u[65] = ec[1] || 0; u[66] = ec[2] || 0; u[67] = ec[3] || 0;
      u[68] = er[0] || 0.001; u[69] = er[1] || 0.001; u[70] = er[2] || 0.001; u[71] = er[3] || 0.001;
      u[72] = hasRelightMatMap ? 1 : 0;
      u[81] = medium === MEDIUM.OPTICS && clothDebug ? 1 : 0;
      u[80] = medium === MEDIUM.OPTICS ? clothGain : 0;
      if (relightCfg.irisLens) u.set(relightCfg.irisLens, 76);
      device.queue.writeBuffer(relightUniformBuf, 0, u);

      const useParticles = particlesGain > 0.01 && bgM > 0.5;
      if (useParticles) {
        const p = particleUniformData;
        const pLanX = lanOn ? lan.x : (bgM === 2 ? kd[0] : 0.5);
        const pLanY = lanOn ? lan.y : (bgM === 2 ? kd[1] : 0.45);
        const w = relightCfg.wind || [0, 0];
        const wx = Number(w[0]) || 0;
        const wy = Number(w[1]) || 0;
        const wMag = Math.min(1.5, Math.hypot(wx, wy) / 6.0);
        p[0] = relightCfg.timeSec || 0; p[1] = dtSec; p[2] = aspect; p[3] = moodId;
        p[4] = pLanX; p[5] = pLanY; p[6] = lanVx; p[7] = lanVy;
        p[8] = lanOn ? lan.strength : 0; p[9] = particlesGain; p[10] = bgM; p[11] = PARTICLE_COUNT;
        p[12] = wx; p[13] = wy; p[14] = wMag; p[15] = wMag > 0.02 ? 1 : 0;
        device.queue.writeBuffer(particleUniformBuf, 0, p, 0, 16);
        const cPass = encoder.beginComputePass();
        cPass.setPipeline(particleCsPipeline);
        cPass.setBindGroup(0, particleCsBG);
        cPass.dispatchWorkgroups(Math.ceil(PARTICLE_COUNT / 64));
        cPass.end();
      }

      const useBloom = fxMaster && bloomGain > 0.01 && bloomBGs && bloomDims;
      if (useBloom) {
        const postPass = encoder.beginRenderPass({
          colorAttachments: [
            { view: hdrBaseView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
            { view: bloomSeedView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
          ],
        });
        postPass.setPipeline(relightHdrPipeline);
        postPass.setBindGroup(0, relightBG);
        postPass.draw(3);
        postPass.end();

        const bd = bloomDims;
        writeBloomSlot(0, 1 / bd.w0, 1 / bd.h0, 1.0, 2.0);
        writeBloomSlot(1, 1 / bd.w1, 1 / bd.h1, 1.0, 1.0);
        writeBloomSlot(2, 1 / bd.w2, 1 / bd.h2, 1.25, 1.0);
        writeBloomSlot(3, 1 / bd.w3, 1 / bd.h3, 1.0, 0.72);
        writeBloomSlot(4, 1 / bd.w2, 1 / bd.h2, 1.0, 0.62);
        writeBloomSlot(5, 1 / bd.w0, 1 / bd.h0, bgM > 0.5 ? 1.0 : 0.0, 0.52 * bloomGain, zoomScale, relightCfg.timeSec || 0);
        device.queue.writeBuffer(bloomUniformBuf, 0, bloomUniformStage);

        const runBloomPass = (view, pipe, bg, slot) => {
          const bp = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
          });
          bp.setPipeline(pipe);
          bp.setBindGroup(0, bg, [slot * UNIFORM_STRIDE]);
          bp.draw(3);
          bp.end();
        };
        runBloomPass(bloomDown1View, bloomDownPipeline, bloomBGs.down1, 0);
        runBloomPass(bloomDown2View, bloomDownPipeline, bloomBGs.down2, 1);
        runBloomPass(bloomDown3View, bloomDownPipeline, bloomBGs.down3, 2);
        runBloomPass(bloomUp2View, bloomUpPipeline, bloomBGs.up2, 3);
        runBloomPass(bloomUp1View, bloomUpPipeline, bloomBGs.up1, 4);

        const compPass = encoder.beginRenderPass({
          colorAttachments: [{ view: swapView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } }],
        });
        compPass.setPipeline(compositePipeline);
        compPass.setBindGroup(0, bloomBGs.comp, [5 * UNIFORM_STRIDE]);
        compPass.draw(3);
        if (useParticles) {
          compPass.setPipeline(particleDrawPipeline);
          compPass.setBindGroup(0, particleDrawBG);
          compPass.draw(6, PARTICLE_COUNT);
        }
        compPass.end();
      } else {
        const postPass = encoder.beginRenderPass({
          colorAttachments: [{
            view: swapView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          }],
        });
        postPass.setPipeline(relightPipeline);
        postPass.setBindGroup(0, relightBG);
        postPass.draw(3);
        if (useParticles) {
          postPass.setPipeline(particleDrawPipeline);
          postPass.setBindGroup(0, particleDrawBG);
          postPass.draw(6, PARTICLE_COUNT);
        }
        postPass.end();
      }
    }
    if (dynFloatOffset > 0) {
      device.queue.writeBuffer(dynVB, 0, dynVBStage, 0, dynFloatOffset);
    }
    for (const u of pendingStaticUploads) {
      device.queue.writeBuffer(u.buf, 0, u.data);
    }
    if (drawCount > 0) {
      device.queue.writeBuffer(uniformBuf, 0, uniformStage, 0, drawCount * (UNIFORM_STRIDE / 4));
    }
    device.queue.submit([encoder.finish()]);
    encoder = null;
    swapView = null;
    const elapsed = performance.now() - frameStartMs;
    lastFrameMs = elapsed;
    frameMsEma = frameSamples === 0 ? elapsed : frameMsEma * 0.90 + elapsed * 0.10;
    frameSamples++;
  }

  function getFrameStats() {
    return {
      frameCount: frameSamples,
      lastCpuMs: +lastFrameMs.toFixed(3),
      emaCpuMs: +frameMsEma.toFixed(3),
      rtW,
      rtH,
    };
  }

  function dispose() {
    for (const t of trackedTextures) { try { t.destroy(); } catch (_) {} }
    trackedTextures.length = 0;
    for (const b of trackedBuffers) { try { b.destroy(); } catch (_) {} }
    trackedBuffers.length = 0;
    try { if (swapMsaaTex) swapMsaaTex.destroy(); } catch (_) {}
    try { if (maskTex) maskTex.destroy(); } catch (_) {}
    try { if (maskMsaaTex) maskMsaaTex.destroy(); } catch (_) {}
    try { if (layerTex) layerTex.destroy(); } catch (_) {}
    try { if (layerMsaaTex) layerMsaaTex.destroy(); } catch (_) {}
    destroyRelightTargets();
    try { if (relightNormTex) relightNormTex.destroy(); } catch (_) {}
    try { if (relightDepthTex) relightDepthTex.destroy(); } catch (_) {}
    hairMaps?.forEach(tex => tex.destroy());
    clearClothMaps();
    try { if (relightMatTex) relightMatTex.destroy(); } catch (_) {}
    try { if (relightBgTex) relightBgTex.destroy(); } catch (_) {}
    try { dummyMaskTex.destroy(); } catch (_) {}
    try { dummyNormTex.destroy(); } catch (_) {}
    try { dummyDepthTex.destroy(); } catch (_) {}
    try { dummyMatTex.destroy(); } catch (_) {}
    try { dummyFlowTex.destroy(); } catch (_) {}
    try { uniformBuf.destroy(); } catch (_) {}
    try { relightUniformBuf.destroy(); } catch (_) {}
    try { bloomUniformBuf.destroy(); } catch (_) {}
    try { particleBuf.destroy(); } catch (_) {}
    try { particleUniformBuf.destroy(); } catch (_) {}
    try { dynVB.destroy(); } catch (_) {}
  }

  return {
    adapter,
    adapterInfo,
    device,
    swapFormat,
    WHITE,
    GLOSS_TEX,
    makeTexture,
    makeFlowTexture,
    updateTexture,
    makeMesh,
    gridMesh,
    stripMesh,
    uploadPos,
    uploadAll,
    stagePos,
    beginFrame,
    beginMaskPass,
    drawMask,
    endMaskPass,
    drawMesh,
    drawFaceOutline,
    makeLayer,
    beginGbufPass,
    drawGbufMesh,
    garmentStrength: () => Math.min(1, clothGain),
    setClothGain(value, debug = false) {
      const supported = device.limits.maxColorAttachmentBytesPerSample >= 48;
      clothGain = supported && Number.isFinite(value) ? Math.max(0, Math.min(value, 1.5)) : 0;
      clothDebug = supported && debug;
    },
    endGbufPass,
    setRelightMaps,
    setRelightBg,
    hasRelightMaps: () => hasRelightMaps,
    resetParticles,
    getFrameStats,
    endFrame,
    resizeTargets,
    dispose,
  };
}
