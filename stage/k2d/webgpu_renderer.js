import { createPaintCache } from './acrylic.js?v=1';
import { hairSurface, clothSurface } from './hair_surface.js?v=10.3.12';

const SHADER_WGSL = `
struct Uniforms {
  view: vec4f,
  sel1: vec4f,
  sel2: vec4f,
  tintAlpha: vec4f,
  params: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var uSampler: sampler;
@group(0) @binding(2) var uMaskTex: texture_2d<f32>;
@group(1) @binding(0) var uTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) scr: vec2f,
};

@vertex
fn vs_main(@location(0) aPos: vec2f, @location(1) aUV: vec2f) -> VSOut {
  let p = vec2f((aPos.x - u.view.x) * u.view.z, -(aPos.y - u.view.y) * u.view.w);
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = aUV;
  out.scr = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

// Work in the iris sprite before composition, so the lens cannot fetch a lash
// or a pixel of sclera. Subtract the frontal ray already painted into the art.
fn irisUV(uv: vec2f, view: vec2f) -> vec2f {
  let p = 2.0 * uv - 1.0;
  let r2 = dot(p, p);
  let N = normalize(vec3f(p * 0.61, sqrt(max(0.1, 1.0 - 0.3721 * r2))));
  let ray = refract(-normalize(vec3f(view, 1.0)), N, 1.0 / 1.38);
  let front = refract(vec3f(0.0, 0.0, -1.0), N, 1.0 / 1.38);
  let slope = ray.xy / max(-ray.z, 0.3) - front.xy / max(-front.z, 0.3);
  let bowl = 0.23 * (1.0 - 0.65 * min(r2, 1.0));
  let depth = mix(0.44, bowl, smoothstep(0.075, 0.40, r2));
  return uv - slope * (0.5 * depth * (1.0 - smoothstep(0.45, 0.73, r2)));
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  var sampleUV = in.uv;
  if (u.params.z < 1.0 && any(u.params.zw != vec2f(0.0))) {
    sampleUV = irisUV(in.uv, u.params.zw);
  }
  var c = textureSample(uTex, uSampler, sampleUV);
  let mode = u.params.x;
  let alpha = u.tintAlpha.a;
  if (mode < 0.5 && c.a > 0.002) {
    let tStep = vec2f(1.0) / max(vec2f(textureDimensions(uTex, 0)), vec2f(4.0));
    let tN = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, -tStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let tS = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, tStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let tW = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(-tStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let tE = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(tStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let minA = min(min(tN.a, tS.a), min(tW.a, tE.a));
    if (c.a < 0.95 || minA < 0.78) {
      let cRgb = c.rgb / max(c.a, 0.004);
      let cMax = max(cRgb.r, max(cRgb.g, cRgb.b));
      let cMin = min(cRgb.r, min(cRgb.g, cRgb.b));
      let cSat = (cMax - cMin) / max(cMax, 0.004);
      if (cSat < 0.24 && cMax > 0.34) {
        let lumaW = vec3f(0.299, 0.587, 0.114);
        let curL = dot(cRgb, lumaW);
        let tN2 = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, -2.0 * tStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
        let tS2 = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, 2.0 * tStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
        let tW2 = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(-2.0 * tStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
        let tE2 = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(2.0 * tStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
        var darkRgb = cRgb;
        var darkL = curL;
        var found = false;
        let taps = array<vec4f, 8>(tN, tS, tW, tE, tN2, tS2, tW2, tE2);
        for (var k: i32 = 0; k < 8; k = k + 1) {
          let s = taps[k];
          if (s.a > 0.55) {
            let sRgb = s.rgb / max(s.a, 0.004);
            let sL = dot(sRgb, lumaW);
            if (sL < darkL) {
              darkL = sL;
              darkRgb = sRgb;
              found = true;
            }
          }
        }
        if (found) {
          let brightDiff = smoothstep(0.10, 0.30, curL - darkL) * smoothstep(0.24, 0.12, cSat);
          if (brightDiff > 0.005) {
            let cleanRgb = mix(cRgb, darkRgb, brightDiff * 0.94);
            let edgeCut = (1.0 - smoothstep(0.12, 0.82, c.a)) * 0.55 + (1.0 - smoothstep(0.0, 0.50, minA)) * 0.22;
            let cleanA = c.a * (1.0 - brightDiff * min(edgeCut, 0.72));
            c = vec4f(cleanRgb * cleanA, cleanA);
          }
        }
      }
    }
  }
  if (mode > 2.5) {
    let uvS = clamp(in.scr, vec2f(0.0), vec2f(1.0));
    let jawBand = smoothstep(u.sel1.z, u.sel1.w, uvS.y);
    let c0 = textureSampleLevel(uMaskTex, uSampler, uvS, 0.0).r;
    let dx = u.sel1.x;
    let dy = u.sel1.y;
    let d2 = 0.70710678;
    let m1 = max(
      max(textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(dx, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r,
          textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(-dx, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).r),
      max(textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(0.0, dy), vec2f(0.0), vec2f(1.0)), 0.0).r,
          textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(0.0, -dy), vec2f(0.0), vec2f(1.0)), 0.0).r)
    );
    let m2 = max(
      max(textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(dx * d2, dy * d2), vec2f(0.0), vec2f(1.0)), 0.0).r,
          textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(-dx * d2, dy * d2), vec2f(0.0), vec2f(1.0)), 0.0).r),
      max(textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(dx * d2, -dy * d2), vec2f(0.0), vec2f(1.0)), 0.0).r,
          textureSampleLevel(uMaskTex, uSampler, clamp(uvS + vec2f(-dx * d2, -dy * d2), vec2f(0.0), vec2f(1.0)), 0.0).r)
    );
    let mMax = max(m1, m2);
    let ring = smoothstep(0.08, 0.72, mMax) * (1.0 - smoothstep(0.32, 0.90, c0));
    let a = ring * jawBand * alpha;
    return vec4f(u.tintAlpha.rgb * a, a);
  }
  c = vec4f(c.rgb * u.tintAlpha.rgb, c.a);
  if (mode > 1.5) {
    let a = c.a * alpha;
    return vec4f(a, a, a, a);
  }
  var f = 1.0;
  let s1 = dot(u.sel1, vec4f(1.0));
  let s2 = dot(u.sel2, vec4f(1.0));
  let invFace = u.params.y;
  if (s1 > 0.5 || s2 > 0.5 || invFace > 0.5) {
    let m = textureSample(uMaskTex, uSampler, clamp(in.scr, vec2f(0.0), vec2f(1.0)));
    if (s1 > 0.5) { f *= dot(m, u.sel1); }
    if (s2 > 0.5) { f *= dot(m, u.sel2); }
    if (invFace > 0.5) { f *= (1.0 - m.r); }
    if (u.params.z > 1.0) { f *= m.a; }
  }
  c *= alpha * f;
  if (mode > 0.5) {
    return vec4f(vec3f(1.0 - c.a) + c.rgb, 1.0);
  }
  return c;
}
`;

const MIP_WGSL = `
@group(0) @binding(0) var mipSampler: sampler;
@group(0) @binding(1) var mipTex: texture_2d<f32>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_mip(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var u = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var o: VOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = u[vi];
  return o;
}

@fragment
fn fs_mip(in: VOut) -> @location(0) vec4f {
  return textureSample(mipTex, mipSampler, in.uv);
}
`;

export const MEDIUM = { CLASSIC: 0, OPTICS: 1, GOLD: 2, COMIC: 3, ACRYLIC: 4, HOLO: 5, CEL: 6, WASH: 7 };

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

const SURFACE_WGSL = `
${Object.entries(MEDIUM).map(([name, id]) => `const ${name}: i32 = ${id};`).join('\n')}

fn vHash(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let h = q + dot(q, q.yx + 33.33);
  return fract((h.x + h.y) * h.x);
}

fn vNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(vHash(i), vHash(i + vec2f(1.0, 0.0)), u.x),
    mix(vHash(i + vec2f(0.0, 1.0)), vHash(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}
`;

export function accessorySurface(accessory, surface) {
  if (!accessory) return 0;
  switch (surface) {
    case 'silver': return 2;
    case 'wax': return 3;
    case 'matte': return 4;
    default: return 1;
  }
}

const GBUF_WGSL = `
struct GbufUniforms {
  view: vec4f,
  sel1: vec4f,
  sel2: vec4f,
  rect: vec4f,
  rotAlpha: vec4f,
  faceCenter: vec4f,
  cuvRoll: vec4f,
  flowMap: vec4f,
  extra: vec4f,
  layer: vec4f, // x = ordered surface, y = live draw opacity, z = torso or neck
  look: vec4f, // mode, eye midpoint in canvas UV, face height
};

@group(0) @binding(0) var<uniform> u: GbufUniforms;
@group(0) @binding(1) var uSampler: sampler;
@group(0) @binding(2) var uMaskTex: texture_2d<f32>;
@group(0) @binding(3) var uNormMap: texture_2d<f32>;
@group(0) @binding(4) var uDepthMap: texture_2d<f32>;
@group(0) @binding(5) var uMatMap: texture_2d<f32>;
@group(0) @binding(6) var uHairSurface: texture_2d<f32>;
@group(0) @binding(7) var uHairResponse: texture_2d<f32>;
@group(0) @binding(8) var uClothSurface: texture_2d<f32>;
@group(0) @binding(9) var uClothResponse: texture_2d<f32>;
@group(1) @binding(0) var uTex: texture_2d<f32>;
@group(2) @binding(0) var uFlowTex: texture_2d<f32>;
@group(3) @binding(0) var uPigment: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) scr: vec2f,
  @location(2) cuv: vec2f,
};

struct GbufOut {
  @location(0) norm: vec4f,
  @location(1) depth: vec4f,
  @location(2) mat: vec4f,
  @location(3) aux: vec4f,
  @location(4) fx: vec4f,
};

@vertex
fn vs_gbuf(@location(0) aPos: vec2f, @location(1) aUV: vec2f) -> VSOut {
  let p = vec2f((aPos.x - u.view.x) * u.view.z, -(aPos.y - u.view.y) * u.view.w);
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = aUV;
  out.scr = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  var cuv = u.rect.xy + aUV * u.rect.zw;
  if (abs(u.cuvRoll.w) > 1e-4) {
    let asp = select(1.0, u.faceCenter.w, u.faceCenter.w > 0.1);
    let d = vec2f((cuv.x - u.cuvRoll.x) * asp, cuv.y - u.cuvRoll.y);
    cuv = vec2f(
      u.cuvRoll.x + (d.x * u.cuvRoll.z - d.y * u.cuvRoll.w) / asp,
      u.cuvRoll.y + (d.x * u.cuvRoll.w + d.y * u.cuvRoll.z),
    );
  }
  out.cuv = cuv;
  return out;
}

${SURFACE_WGSL}

fn layerColor(uv: vec2f, level: f32, fallback: vec3f) -> vec3f {
  let s = textureSampleLevel(uTex, uSampler, uv, level);
  return mix(fallback, s.rgb / max(0.02, s.a), smoothstep(0.35, 0.95, s.a));
}

const LUMA = vec3f(0.299, 0.587, 0.114);

// All marks use undeformed layer coordinates. Filter by the projected pixel
// footprint before writing to the existing multisampled material attachment.
fn media(uv: vec2f, coord: vec2f, src: vec3f, id: i32, hair: bool, px: f32, lod: f32) -> vec3f {
  let p = coord * vec2f(u.faceCenter.w, 1.0) * 2048.0;
  if (id == HOLO) {
    let phase = p.x * 0.0072 + p.y * 0.0046 + 0.21 * sin(p.y * 0.012);
    let prism = p * 0.008;
    let cut = abs(fract(vec2f(prism.x + prism.y, prism.y - prism.x)) - 0.5);
    let aa = clamp(px * 0.008, 0.008, 0.08);
    let engraving = 1.0 - smoothstep(0.0, 0.019 + aa, min(cut.x, cut.y));
    let sparkle = vNoise(p * 0.15) * (1.0 - smoothstep(3.0, 8.0, px));
    return vec3f(0.5 + 0.5 * sin(phase), engraving, sparkle);
  }

  if (id == ACRYLIC) {
    let raw = textureSampleLevel(uPigment, uSampler, uv, lod);
    let y = raw.r / max(raw.a, 0.02);
    let du = exp2(lod) / vec2f(textureDimensions(uPigment));
    let dx = vec2f(du.x, 0.0);
    let dy = vec2f(0.0, du.y);
    let l = textureSampleLevel(uPigment, uSampler, uv - dx, lod);
    let r = textureSampleLevel(uPigment, uSampler, uv + dx, lod);
    let t = textureSampleLevel(uPigment, uSampler, uv - dy, lod);
    let b = textureSampleLevel(uPigment, uSampler, uv + dy, lod);
    let valid = smoothstep(0.60, 0.98, min(min(l.a,r.a),min(t.a,b.a)));
    let relief = vec2f(l.g-r.g, b.g-t.g) * valid;
    return vec3f(y, 0.5 + relief);
  }

  let blur = textureSampleLevel(uTex, uSampler, uv, 2.55);
  let contrast = dot(blur.rgb / max(0.04, blur.a) - src, LUMA);
  let edge = max(smoothstep(0.038, 0.19, contrast), 1.0 - smoothstep(0.39, 0.94, blur.a));
  if (id == CEL) {
    let local = (coord - u.look.yz) * vec2f(u.faceCenter.w, 1.0) / max(0.001, u.look.w);
    let arc = local.y + 0.38 - 0.32*local.x*local.x + 0.029*(vNoise(p*vec2f(0.095,0.009)) - 0.5);
    let shine = 1.0 - smoothstep(0.024, 0.042, abs(arc));
    let l = dot(src, LUMA);
    let broken = smoothstep(0.13, 0.39, l - contrast*0.82);
    return vec3f(edge, shine*broken, clamp(l+contrast,0.0,1.0));
  }
  if (id == WASH) {
    let tide = vNoise(p * 0.018 + vNoise(p * 0.063)*0.57);
    let grain = (vNoise(p * vec2f(0.32,0.53))-0.5) * (1.0 - smoothstep(1.3, 3.6, px));
    let drift = (vec2f(tide, vNoise(p*0.034)) - 0.5) * 14.0 / vec2f(textureDimensions(uTex));
    let wet = layerColor(uv + drift, 3.45, src);
    let bank = exp(-abs(tide - 0.56)*29.0) * smoothstep(0.022, 0.16, length(src-wet));
    let stain = mix(src, wet, 0.16 + 0.47*tide);
    let mineral = vec3f(0.21,0.055,-0.16)*(tide-0.5)*(0.55+0.45*smoothstep(0.15,0.6,dot(src,LUMA))) + grain*0.078;
    return stain + mineral - (0.17*edge + bank*0.156)*(0.24 + stain);
  }
  if (id == COMIC) {
    let q = vec2f(p.x*0.866 + p.y*0.5, p.y*0.866 - p.x*0.5) / 14.0;
    let fade = smoothstep(3.4, 7.0, px);
    let dots = mix(length(fract(q) - 0.5), 0.38, fade);
    let hatch = (0.5 + 0.5 * cos((q.x + q.y) * 6.283)) * (1.0 - fade);
    let shift = vec2f(2.1, -0.6) / vec2f(textureDimensions(uTex));
    let offset = dot(layerColor(uv + shift, 0.8, src) - layerColor(uv - shift, 0.8, src), LUMA);
    return vec3f(dots, hatch, 0.5 + 0.5 * clamp(offset * 1.7, -1.0, 1.0) * edge);
  }

  // Seigaiha. Each nearer staggered fan occludes the rings behind it.
  let q = p / 128.0;
  let row = floor(q.y * 4.0);
  let dx = abs(fract(q.x + 0.5 * row) - 0.5);
  let dy = fract(q.y * 4.0) * 0.25;
  let back = length(vec2f(dx, dy - 0.25));
  let front = length(vec2f(0.5 - dx, dy - 0.5));
  let prev = length(vec2f(0.5 - dx, dy));
  let radius = select(select(prev, back, back < 0.5), front, front < 0.5);
  let dist = abs(fract(radius * 8.0 + 0.5) - 0.5);
  let aa = clamp(px / 32.0, 0.02, 0.16);
  let arcs = 1.0 - smoothstep(0.071 - aa, 0.071 + aa, dist);
  let cloud = vNoise(p * 0.006 + vNoise(p * 0.027) * 0.52);
  let grain = mix(0.5, vNoise(p * 0.17), 1.0 - smoothstep(2.2, 7.0, px));
  let leaf = arcs * smoothstep(0.25, 0.72, cloud) * select(1.0, 0.0, hair);
  return vec3f(max(edge, smoothstep(0.075, 0.21, -contrast)), grain, leaf);
}

@fragment
fn fs_gbuf(in: VSOut) -> GbufOut {
  let footprint = fwidth(in.cuv * vec2f(u.faceCenter.w, 1.0) * 2048.0);
  let dux = dpdx(in.uv.x);
  let duy = dpdy(in.uv.x);
  let dvx = dpdx(in.uv.y);
  let dvy = dpdy(in.uv.y);
  let dim = vec2f(textureDimensions(uTex));
  let scale = max(length(vec2f(dux, dvx)*dim), length(vec2f(duy, dvy)*dim));
  let lod = clamp(log2(max(scale, 1.0)), 0.0, 3.0);
  let c = textureSampleLevel(uTex, uSampler, in.uv, 0.0);
  var f = 1.0;
  let s1 = dot(u.sel1, vec4f(1.0));
  let s2 = dot(u.sel2, vec4f(1.0));
  let matType = floor(u.rotAlpha.w * 0.5 + 0.01);
  let invFace = u.rotAlpha.w - matType * 2.0;
  if (s1 > 0.5 || s2 > 0.5 || invFace > 0.5) {
    let m = textureSampleLevel(uMaskTex, uSampler, clamp(in.scr, vec2f(0.0), vec2f(1.0)), 0.0);
    if (s1 > 0.5) { f *= dot(m, u.sel1); }
    if (s2 > 0.5) { f *= dot(m, u.sel2); }
    if (invFace > 0.5) { f *= (1.0 - m.r); }
  }
  let a = c.a * f * u.layer.y;
  if (a < 0.004) {
    discard;
  }
  let cuv = clamp(in.cuv, vec2f(0.001), vec2f(0.999));
  let ns = textureSampleLevel(uNormMap, uSampler, cuv, 0.0).rgb;
  let dm = textureSampleLevel(uDepthMap, uSampler, cuv, 0.0);
  let matS = textureSampleLevel(uMatMap, uSampler, cuv, 0.0);
  // Map layout: -1 absent, 0 depth, 1 packed depth, 2 material, 3 completed hair.
  let hasMat = u.faceCenter.z > 1.5;
  var ds = max(dm.r, 0.28);
  var isSkinOut = select(0.0, 1.0, matType > 1.5);
  if (matType == 5.0) {
    // Older bundles bake hands or thighs into a clothing layer.
    let local = textureSampleLevel(uTex, uSampler, in.uv, 2.3);
    let rgb = mix(c.rgb / max(0.02, c.a), local.rgb / max(0.02, local.a), 0.52);
    isSkinOut = smoothstep(0.46, 0.72, rgb.r) * smoothstep(0.015, 0.073, rgb.r - rgb.g)
              * smoothstep(0.036, 0.094, rgb.r - rgb.b);
  }
  let isHairLayer = matType > 0.5 && matType < 1.5;
  let isAcc = min(1.0, u.extra.x);
  let frontRelief = u.extra.y;
  let hasFlow = u.extra.z > 0.5;
  let layerAspect = max(0.05, u.extra.w);
  let rawMetal = select(select(dm.g, matS.g, hasMat), 0.0, u.faceCenter.z < 0.5);
  var ms = select(select(rawMetal * (1.0 - isSkinOut), 0.0, isHairLayer), max(rawMetal, 0.72), isAcc > 0.5);
  var roughOut = select(select(0.65, matS.r, hasMat), max(select(0.50, matS.r, hasMat), 0.44), isHairLayer);
  if (isAcc > 0.5) {
    roughOut = min(roughOut, 0.24);
  }
  var sheenOut = select(select(0.55, matS.b, hasMat), min(select(0.58, matS.b, hasMat), 0.72), isHairLayer);
  var aoOut = select(1.0, matS.a, hasMat);
  var n = ns * 2.0 - vec3f(1.0);
  let nlen = length(n);
  if (nlen < 0.1) {
    n = vec3f(0.0, 0.0, 1.0);
  } else {
    n = n / nlen;
  }
  if (u.faceCenter.z < -0.5 && isSkinOut < 0.5 && isAcc < 0.5) {
    // Bundles without normal maps use the same sprite's mip-filtered folds.
    let step = 5.0 / vec2f(textureDimensions(uTex));
    let src = c.rgb / max(0.02, c.a);
    let dx = vec2f(step.x, 0.0);
    let dy = vec2f(0.0, step.y);
    let gx = layerColor(in.uv - dx, 2.2, src) - layerColor(in.uv + dx, 2.2, src);
    let gy = layerColor(in.uv + dy, 2.2, src) - layerColor(in.uv - dy, 2.2, src);
    n = normalize(vec3f(vec2f(dot(gx, LUMA), dot(gy, LUMA)) * 0.68, 1.0));
  }
  if (isHairLayer) {
    if (u.faceCenter.z > 2.5) {
      let surface = textureSampleLevel(uHairSurface, uSampler, cuv, 0.0);
      let response = textureSampleLevel(uHairResponse, uSampler, cuv, 0.0);
      let blend = max(surface.a, max(1.0 - smoothstep(0.36, 0.62, matS.b), smoothstep(0.14, 0.32, rawMetal)));
      let step = 1.5 / vec2f(textureDimensions(uTex, 0));
      let luma = vec3f(0.299, 0.587, 0.114);
      let dx = vec2f(step.x, 0.0);
      let dy = vec2f(0.0, step.y);
      let gx = dot(luma, textureSampleLevel(uTex, uSampler, in.uv - dx, 0.0).rgb - textureSampleLevel(uTex, uSampler, in.uv + dx, 0.0).rgb);
      let gy = dot(luma, textureSampleLevel(uTex, uSampler, in.uv + dy, 0.0).rgb - textureSampleLevel(uTex, uSampler, in.uv - dy, 0.0).rgb);
      let relief = clamp(vec2f(gx, gy) * 0.8, vec2f(-0.10), vec2f(0.10));
      let filled = normalize(mix(surface.xyz * 2.0 - vec3f(1.0), vec3f(0.0, 0.0, 1.0), 0.48) + vec3f(relief, 0.0));
      n = normalize(mix(n, filled, blend) + vec3f(0.0, 0.0, 0.001));
      ds = mix(ds, max(response.r, 0.28), blend);
      roughOut = mix(roughOut, max(response.g, 0.44), blend);
      sheenOut = mix(sheenOut, min(response.b, 0.72), blend);
      aoOut = mix(aoOut, response.a, blend);
    } else if (hasMat) {
      let mStep = vec2f(0.0040, 0.0040);
      let mR = textureSampleLevel(uMatMap, uSampler, clamp(cuv + vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let mL = textureSampleLevel(uMatMap, uSampler, clamp(cuv - vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let mU = textureSampleLevel(uMatMap, uSampler, clamp(cuv - vec2f(0.0, mStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let mD = textureSampleLevel(uMatMap, uSampler, clamp(cuv + vec2f(0.0, mStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let minSheen = min(matS.b, min(min(mR.b, mL.b), min(mU.b, mD.b)));
      let maxMetal = max(rawMetal, max(max(mR.g, mL.g), max(mU.g, mD.g)));
      let hairOcc = clamp(max(smoothstep(0.58, 0.24, minSheen), smoothstep(0.24, 0.44, maxMetal)), 0.0, 1.0);
      if (hairOcc > 0.005) {
        let nHairClean = normalize(vec3f(clamp((in.uv.x - 0.5) * 0.45, -0.32, 0.32), 0.06, 0.94));
        let dHairClean = 0.56;
        let aoHairClean = 0.92;
        n = normalize(mix(n, nHairClean, hairOcc * 0.94));
        ds = mix(ds, dHairClean, hairOcc * 0.94);
        roughOut = mix(roughOut, 0.48, hairOcc);
        sheenOut = mix(sheenOut, 0.66, hairOcc);
        aoOut = mix(aoOut, aoHairClean, hairOcc);
      }
    } else if (rawMetal > 0.28) {
      n = normalize(mix(n, vec3f(0.0, 0.08, 0.996), clamp((rawMetal - 0.28) * 2.2, 0.0, 0.92)));
    }
  }
  if (!isHairLayer && matType == 0.0 && frontRelief < 0.5 && isAcc < 0.5 && u.faceCenter.z > -0.5) {
    let surface = textureSampleLevel(uClothSurface, uSampler, cuv, 0.0);
    if (surface.a > 0.005) {
      let response = textureSampleLevel(uClothResponse, uSampler, cuv, 0.0);
      let filled = normalize(surface.xyz * 2.0 - vec3f(1.0) + vec3f(0.0, 0.0, 0.001));
      ms *= 1.0 - surface.a;
      n = normalize(mix(n, filled, surface.a));
      ds = mix(ds, max(response.r, 0.28), surface.a);
      if (hasMat) {
        roughOut = mix(roughOut, response.g, surface.a);
        sheenOut = mix(sheenOut, response.b, surface.a);
        aoOut = mix(aoOut, response.a, surface.a);
      }
    }
  }
  let isDetailRelief = frontRelief > 0.5 && !isHairLayer && isAcc < 0.5;
  var nacre = 0.0;
  if (isAcc > 0.5 || isDetailRelief) {
    let dim = vec2f(textureDimensions(uTex, 0));
    let stp = vec2f(select(1.35, 2.20, isDetailRelief)) / max(dim, vec2f(4.0));
    let cR = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(stp.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let cL = textureSampleLevel(uTex, uSampler, clamp(in.uv - vec2f(stp.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let cU = textureSampleLevel(uTex, uSampler, clamp(in.uv - vec2f(0.0, stp.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let cD = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, stp.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let aGrad = vec2f(cL.a - cR.a, cD.a - cU.a);
    if (isAcc > 0.5) {
      // Use neighboring texels of the original layer, before compositing against hair or skin.
      let neighbors = c + cL + cR + cU + cD;
      let color = neighbors.rgb / max(0.05, neighbors.a);
      let warmth = (color.r - color.b) / max(0.08, color.r);
      let outer = textureSampleLevel(uTex, uSampler, in.uv + vec2f(4.0 * stp.x, 0.0), 0.0)
                + textureSampleLevel(uTex, uSampler, in.uv - vec2f(4.0 * stp.x, 0.0), 0.0)
                + textureSampleLevel(uTex, uSampler, in.uv + vec2f(0.0, 4.0 * stp.y), 0.0)
                + textureSampleLevel(uTex, uSampler, in.uv - vec2f(0.0, 4.0 * stp.y), 0.0);
      let broadWarmth = (outer.r - outer.b) / max(0.08, outer.r);
      let support = smoothstep(1.2, 3.0, outer.a);
      nacre = (1.0 - smoothstep(0.22, 0.46, mix(warmth, broadWarmth, 0.65 * support))) * smoothstep(0.18, 0.42, color.r);
    }
    let lR = dot(cR.rgb / max(cR.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lL = dot(cL.rgb / max(cL.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lU = dot(cU.rgb / max(cU.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lD = dot(cD.rgb / max(cD.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lGrad = clamp(vec2f(lL - lR, lD - lU), vec2f(-0.45), vec2f(0.45));
    let aGain = select(1.15, 1.35, isDetailRelief);
    let lGain = select(0.65, 0.92, isDetailRelief);
    let nLocal = normalize(vec3f(aGrad.x * aGain + lGrad.x * lGain, aGrad.y * aGain + lGrad.y * lGain, select(0.88, 0.78, isDetailRelief)));
    n = normalize(mix(n, nLocal, select(0.46, 0.58, isDetailRelief)));
    if (isDetailRelief) {
      ds = clamp(ds + 0.036, 0.0, 1.0);
      roughOut = min(roughOut, 0.42);
      sheenOut = max(sheenOut, 0.52);
    }
  }
  if (matType == 3.0) {
    let fcx = select(0.50, u.faceCenter.x, u.faceCenter.x > 0.05);
    let fcy = select(0.65, u.faceCenter.y, u.faceCenter.y > 0.05);
    let fx = clamp((in.uv.x - fcx) * 1.48, -0.76, 0.76);
    let fy = clamp((fcy - in.uv.y) * 0.58 + 0.05, -0.18, 0.42);
    let fz = sqrt(max(0.36, 1.0 - fx * fx * 0.62 - fy * fy * 0.42));
    let nSphere = normalize(vec3f(fx, fy, fz));
    var matOcc = 0.0;
    if (hasMat) {
      let mStep = vec2f(0.0068, 0.0068);
      let mR = textureSampleLevel(uMatMap, uSampler, clamp(cuv + vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let mL = textureSampleLevel(uMatMap, uSampler, clamp(cuv - vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let mU = textureSampleLevel(uMatMap, uSampler, clamp(cuv - vec2f(0.0, mStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let mD = textureSampleLevel(uMatMap, uSampler, clamp(cuv + vec2f(0.0, mStep.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let maxSheen = max(matS.b, max(max(mR.b, mL.b), max(mU.b, mD.b)));
      let minRough = min(matS.r, min(min(mR.r, mL.r), min(mU.r, mD.r)));
      let maxMetal = max(rawMetal, max(max(mR.g, mL.g), max(mU.g, mD.g)));
      matOcc = clamp(max(smoothstep(0.14, 0.34, maxSheen), max(smoothstep(0.54, 0.40, minRough), smoothstep(0.14, 0.36, maxMetal))), 0.0, 1.0);
    }
    let centerSculpt = exp(-pow((in.uv.x - fcx) / 0.22, 2.0) - pow((in.uv.y - fcy) / 0.26, 2.0));
    let nDev = smoothstep(0.24, 0.54, length(n - nSphere)) * (1.0 - centerSculpt * 0.72);
    let occMask = clamp(max(matOcc, nDev), 0.0, 1.0);
    n = normalize(mix(n, nSphere, mix(0.26, 0.96, occMask)));
    ds = mix(max(dm.r, 0.35), 0.64 + 0.08 * fz, mix(0.28, 0.96, occMask));
    aoOut = mix(aoOut, 1.0, occMask);
  } else if (matType == 2.0) {
    let nNeckSoft = normalize(vec3f(n.x * 0.78, clamp(n.y, -0.06, 0.38), max(n.z, 0.76)));
    var neckOcc = 0.0;
    if (hasMat) {
      let mStep = vec2f(0.0040, 0.0040);
      let mR = textureSampleLevel(uMatMap, uSampler, clamp(cuv + vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let mL = textureSampleLevel(uMatMap, uSampler, clamp(cuv - vec2f(mStep.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let maxSheen = max(matS.b, max(mR.b, mL.b));
      let maxMetal = max(rawMetal, max(mR.g, mL.g));
      let minRough = min(matS.r, min(mR.r, mL.r));
      neckOcc = clamp(max(smoothstep(0.18, 0.42, maxSheen), max(smoothstep(0.16, 0.40, maxMetal), smoothstep(0.50, 0.38, minRough))), 0.0, 1.0);
    }
    n = normalize(mix(n, nNeckSoft, mix(0.38, 0.94, neckOcc)));
    ds = mix(max(dm.r, 0.35), 0.65, mix(0.28, 0.88, neckOcc));
    aoOut = mix(aoOut, 1.0, neckOcc * 0.85);
  }
  let yaw = u.rotAlpha.x;
  let pitch = u.rotAlpha.y;
  let roll = u.rotAlpha.z;
  if (abs(yaw) + abs(pitch) + abs(roll) > 0.001) {
    let cy = cos(yaw); let sy = sin(yaw);
    let nx1 = n.x * cy + n.z * sy;
    let nz1 = -n.x * sy + n.z * cy;
    let cp = cos(pitch); let sp = sin(pitch);
    let ny2 = n.y * cp - nz1 * sp;
    let nz2 = n.y * sp + nz1 * cp;
    let cr = cos(roll); let sr = sin(roll);
    n = normalize(vec3f(nx1 * cr - ny2 * sr, nx1 * sr + ny2 * cr, nz2));
  }
  var t2 = vec2f(0.0, -1.0);
  var flowCurv = 0.5;
  if (isHairLayer) {
    var txImg = 0.0;
    var tyImg = 1.0;
    if (hasFlow) {
      let fuv = clamp(in.uv * u.flowMap.xy + u.flowMap.zw, vec2f(0.01), vec2f(0.99));
      let fs = textureSampleLevel(uFlowTex, uSampler, fuv, 0.0);
      let rawT = fs.rg * 2.0 - vec2f(1.0);
      let rl = length(rawT);
      if (rl > 0.08) {
        txImg = rawT.x / rl;
        tyImg = rawT.y / rl;
      }
      flowCurv = fs.b;
    } else {
      let rx = (in.uv.x - 0.5) * 0.85;
      let ry = max(0.35, in.uv.y);
      let rl = max(0.05, length(vec2f(rx, ry)));
      txImg = rx / rl;
      tyImg = ry / rl;
    }
    let dUV = vec2f(txImg / layerAspect, tyImg);
    let det = dux * dvy - duy * dvx;
    if (abs(det) > 1e-9) {
      let sx = (dvy * dUV.x - duy * dUV.y) / det;
      let sy = (-dvx * dUV.x + dux * dUV.y) / det;
      let sl = length(vec2f(sx, sy));
      if (sl > 1e-5) {
        t2 = vec2f(sx / sl, -sy / sl);
      }
    } else {
      let cr = cos(roll); let sr = sin(roll);
      let tyUp = -tyImg;
      t2 = normalize(vec2f(txImg * cr - tyUp * sr, txImg * sr + tyUp * cr));
    }
    let t3Raw = vec3f(t2.x, t2.y, 0.0);
    let t3Proj = t3Raw - n * dot(t3Raw, n);
    let t3L = length(t3Proj);
    if (t3L > 0.05) {
      t2 = (t3Proj / t3L).xy;
    }
  } else if (isAcc > 0.5) {
    flowCurv = nacre;
    let nxyL = length(n.xy);
    if (nxyL > 0.06) {
      t2 = vec2f(-n.y / nxyL, n.x / nxyL);
    } else {
      t2 = vec2f(0.866, 0.5);
    }
  }
  if (i32(u.look.x) == OPTICS && matType == 0.0 && isAcc < 0.5) {
    let thread = textureSampleLevel(uTex, uSampler, in.uv, 1.4);
    let broad = textureSampleLevel(uTex, uSampler, in.uv, 3.7);
    let weave = smoothstep(0.20,0.48,broad.a)*(1.0-smoothstep(0.77,0.98,broad.a));
    let gauze = weave * smoothstep(0.28,0.74,thread.a);
    sheenOut = mix(sheenOut,0.91,gauze);
    roughOut = mix(roughOut,0.49,gauze);
    aoOut = mix(aoOut,1.0,gauze);
  }
  let dVal = clamp(ds + yaw * (cuv.x - 0.5) * 0.14 - pitch * (cuv.y - 0.5) * 0.10, 0.0, 1.0);
  var out: GbufOut;
  let nEnc = n * 0.5 + vec3f(0.5);
  let tEnc = clamp(t2 * 0.5 + vec2f(0.5), vec2f(0.0), vec2f(1.0));
  let hairOut = select(0.0, 1.0, isHairLayer);
  out.norm = vec4f(nEnc * a, a);
  out.depth = vec4f(dVal * a, ms * a, isSkinOut * a, a);
  out.mat = vec4f(roughOut * a, sheenOut * a, aoOut * a, a);
  // The art modes use the material target for layer-local marks. The original
  // and optical modes keep the authored roughness, sheen and occlusion.
  if (i32(u.look.x) >= GOLD) {
    let dye = media(in.uv, cuv, c.rgb / max(c.a,0.012), i32(u.look.x), isHairLayer, max(footprint.x, footprint.y), lod);
    out.mat = vec4f(clamp(dye,vec3f(0.0),vec3f(1.0))*a, a);
  }
  out.aux = vec4f(tEnc.x * a, tEnc.y * a, hairOut * a, a);
  // FX.b holds curvature on hair and nacre on accessories. On the torso
  // the same slot marks continuity across the neck / painted chest split.
  let fxB = select(flowCurv, 1.0, u.layer.z > 0.5);
  out.fx = vec4f(isAcc * a, u.layer.x * a, fxB * a, a);
  // Keep relief and shadow casting independent of the jewelry response.
  if (u.extra.x >= 2.0) {
    out.depth.g = 0.0;
    if (u.extra.x >= 3.0) {
      out.fx.r = 0.0;
      if (i32(u.look.x) < GOLD) {
        let finish = select(vec2f(0.80, 0.12), vec2f(0.94, 0.04), u.extra.x == 4.0);
        out.mat = vec4f(finish * a, out.mat.ba);
      }
    }
  }
  return out;
}
`;

const RELIGHT_POST_WGSL = `
struct RelightUniforms {
  flags: vec4f,      // x=timeSec, y=hasMaps, z=aspect, w=bgMode(0=trans,1=img,2=candle,3=moon)
  skyAmb: vec4f,     // rgb=sky/upper ambient, w=aoStrength
  gndAmb: vec4f,     // rgb=ground/bounce ambient, w=sssStrength
  keyDir: vec4f,     // xyz=3D key dir (or 3D candle pos when bgMode==2), w=selfShadowStrength
  keyCol: vec4f,     // rgb=3D key HDR color, w=keyWrap
  rimDir: vec4f,     // xyz=3D backlit rim & sunUV dir, w=rimStrength
  rimCol: vec4f,     // rgb=rim & volumetric ray color, w=rimPower
  volCfg: vec4f,     // x=rayStrength, y=rayShadow, z=parallaxX, w=parallaxY
  matCfg: vec4f,     // x=metalGain, y=hairGain, z=bgAspect, w=bgExposure
  lanternPos: vec4f, // x=u, y=v, z=depthZ, w=strength
  lanternCol: vec4f, // rgb=lantern HDR color, w=falloffK
  matFx1: vec4f,     // x=masterOn, y=jewelGain, z=hairShadowGain, w=hairAnisoGain
  matFx2: vec4f,     // x=eyeGain, y=impastoGain, z=bloomGain, w=particlesGain
  headState: vec4f,  // x=sinY, y=sinP, z=sinR, w=eyeOpenAvg
  lanVel: vec4f,     // x=lanVx, y=lanVy, z=dtSec, w=zoomScale
  styleCfg: vec4f,   // x=medium, y=window light, z=iris depth, w=hair response
  eyeCenters: vec4f, // xy=rightEyeUV, zw=leftEyeUV
  eyeRadii: vec4f,   // xy=rightEyeRadUV, zw=leftEyeRadUV
  studioCfg: vec4f,  // x=jewels, y=skin from layer IDs, z=fabric, w=silver present
  irisLens: vec4f,   // xy = view slope, zw = right and left aperture gates
};

@group(0) @binding(0) var<uniform> r: RelightUniforms;
@group(0) @binding(1) var rSampler: sampler;
@group(0) @binding(2) var uSceneColor: texture_2d<f32>;
@group(0) @binding(3) var uGbufNorm: texture_2d<f32>;
@group(0) @binding(4) var uGbufDepth: texture_2d<f32>;
@group(0) @binding(5) var uBgTex: texture_2d<f32>;
@group(0) @binding(6) var uMaskTex: texture_2d<f32>;
@group(0) @binding(7) var uGbufMat: texture_2d<f32>;
@group(0) @binding(8) var uGbufAux: texture_2d<f32>;
@group(0) @binding(9) var uGbufFx: texture_2d<f32>;

struct POut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

struct PostResult {
  @location(0) baseOut: vec4f,
  @location(1) bloomSeed: vec4f,
};

@vertex
fn vs_post(@builtin(vertex_index) vi: u32) -> POut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var u = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var o: POut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = u[vi];
  return o;
}

fn coverUV(uv: vec2f, scrAspect: f32, texAspect: f32, px: f32, py: f32) -> vec2f {
  var c = uv - vec2f(0.5);
  if (scrAspect > texAspect) {
    c.y *= texAspect / max(0.01, scrAspect);
  } else {
    c.x *= scrAspect / max(0.01, texAspect);
  }
  c = c * 0.94 + vec2f(0.5) + vec2f(px, py);
  return clamp(c, vec2f(0.002), vec2f(0.998));
}

${SURFACE_WGSL}

fn fbm3(p: vec2f) -> f32 {
  var v = 0.0;
  var amp = 0.54;
  var q = p;
  for (var i: i32 = 0; i < 3; i = i + 1) {
    v += amp * vNoise(q);
    q = q * 2.04 + vec2f(13.7, 7.3);
    amp *= 0.48;
  }
  return v;
}

fn screenBlend(base: vec3f, addCol: vec3f) -> vec3f {
  let b = clamp(base, vec3f(0.0), vec3f(1.0));
  let c = clamp(addCol, vec3f(0.0), vec3f(1.0));
  return vec3f(1.0) - (vec3f(1.0) - b) * (vec3f(1.0) - c);
}

fn toLinear(c: vec3f) -> vec3f {
  return pow(max(c, vec3f(0.0)), vec3f(2.2));
}

fn toSrgb(c: vec3f) -> vec3f {
  return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2));
}

fn filmicShoulderLin(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.0));
  let peak = max(x.r, max(x.g, x.b));
  if (peak <= 0.56) {
    return x;
  }
  let hlW = smoothstep(0.56, 1.45, peak);
  let agxInset = vec3f(
    dot(x, vec3f(0.842479, 0.078433, 0.079223)),
    dot(x, vec3f(0.042328, 0.878468, 0.079166)),
    dot(x, vec3f(0.042375, 0.078433, 0.879142)),
  );
  let y = mix(x, agxInset, hlW * 0.55);
  let pY = max(y.r, max(y.g, y.b));
  let excess = max(pY - 0.56, 0.0);
  let pOut = 0.56 + (excess * 0.44) / (0.44 + excess * 1.15);
  let comp = y * (pOut / max(pY, 0.0001));
  let agxOut = vec3f(
    dot(comp, vec3f(1.196879, -0.098020, -0.099029)),
    dot(comp, vec3f(-0.052896, 1.151903, -0.098961)),
    dot(comp, vec3f(-0.052971, -0.098043, 1.151073)),
  );
  let res = mix(comp, agxOut, hlW * 0.42);
  let lum = dot(res, vec3f(0.2126, 0.7152, 0.0722));
  return clamp(mix(res, vec3f(lum), smoothstep(0.86, 1.06, pOut) * 0.22), vec3f(0.0), vec3f(1.0));
}

fn decodeNorm(gn: vec4f) -> vec3f {
  if (gn.a <= 0.01) {
    return vec3f(0.0, 0.0, 1.0);
  }
  let nDec = (gn.rgb / gn.a) * 2.0 - vec3f(1.0);
  let nl = length(nDec);
  return select(vec3f(0.0, 0.0, 1.0), nDec / nl, nl > 0.05);
}

fn ggxIso(N: vec3f, V: vec3f, L: vec3f, rough: f32) -> f32 {
  let ndotl = max(dot(N, L), 0.0);
  let ndotv = max(dot(N, V), 0.001);
  if (ndotl <= 0.0001) { return 0.0; }
  let H = normalize(L + V);
  let ndoth = max(dot(N, H), 0.0);
  let a = max(0.04, rough * rough);
  let a2 = a * a;
  let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * max(0.0002, d * d));
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let gV = ndotv / (ndotv * (1.0 - k) + k);
  let gL = ndotl / (ndotl * (1.0 - k) + k);
  return min(D * gV * gL / max(0.04, 4.0 * ndotv * ndotl), 10.0);
}

fn ggxAniso(N: vec3f, V: vec3f, L: vec3f, T: vec3f, B: vec3f, alphaT: f32, alphaB: f32) -> f32 {
  let ndotl = max(dot(N, L), 0.0);
  let ndotv = max(dot(N, V), 0.001);
  if (ndotl <= 0.0001) { return 0.0; }
  let H = normalize(L + V);
  let ndoth = max(dot(N, H), 0.0);
  let tdoth = dot(T, H);
  let bdoth = dot(B, H);
  let a2 = max(0.0004, alphaT * alphaB);
  let dDenom = (tdoth * tdoth) / (alphaT * alphaT) + (bdoth * bdoth) / (alphaB * alphaB) + ndoth * ndoth;
  let D = 1.0 / (3.14159265 * a2 * max(0.0004, dDenom * dDenom));
  let k = 0.5 * (alphaT + alphaB);
  let gV = ndotv / (ndotv * (1.0 - k) + k);
  let gL = ndotl / (ndotl * (1.0 - k) + k);
  return min(D * gV * gL / max(0.05, 4.0 * ndotv * ndotl), 12.0);
}

fn kajiyaKay(T: vec3f, H: vec3f, expPow: f32) -> f32 {
  let tdoth = clamp(dot(T, H), -1.0, 1.0);
  let sinTH = sqrt(max(0.0, 1.0 - tdoth * tdoth));
  let dirAtten = smoothstep(-0.92, 0.08, tdoth);
  return dirAtten * pow(sinTH, expPow);
}

fn schlickFresnel(f0: vec3f, cosTheta: f32) -> vec3f {
  let x = clamp(1.0 - cosTheta, 0.0, 1.0);
  let x2 = x * x;
  return f0 + (vec3f(1.0) - f0) * (x2 * x2 * x);
}

fn evalCharlieSheen(roughness: f32, ndoth: f32) -> f32 {
  let r = clamp(roughness, 0.12, 1.0);
  let invR = 1.0 / (r * r);
  let cos2h = ndoth * ndoth;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return min((2.0 + invR) * pow(sin2h, invR * 0.5) / 6.2831853, 4.5);
}

fn evalIridescence(cosTheta: f32, thicknessNm: f32) -> vec3f {
  let opd = 2.0 * 1.33 * thicknessNm * sqrt(max(0.05, 1.0 - (1.0 - cosTheta * cosTheta) / 1.7689));
  let phase = opd * vec3f(0.0101, 0.0116, 0.0136);
  return clamp(vec3f(0.5) + vec3f(0.5) * cos(phase + vec3f(0.15, 0.45, 0.85)), vec3f(0.0), vec3f(1.0));
}

fn sampleEnvIBL(R: vec3f, rough: f32, bgMode: f32, L_key: vec3f, keyCol: vec3f, rimCol: vec3f) -> vec3f {
  let rDir = normalize(R);
  let sharp = clamp(1.0 - rough, 0.0, 1.0);
  let pKey = mix(3.5, 44.0, sharp * sharp);
  let pSoft = mix(2.0, 14.0, sharp);
  let up = clamp(rDir.y * 0.5 + 0.5, 0.0, 1.0);
  var dome = vec3f(0.0);
  if (bgMode < 1.5) {
    let skyCol = vec3f(0.58, 0.68, 0.82);
    let gndCol = vec3f(0.28, 0.19, 0.12);
    let wallCol = vec3f(0.14, 0.19, 0.18);
    dome = mix(gndCol, mix(wallCol, skyCol, smoothstep(0.35, 0.92, up)), smoothstep(0.12, 0.62, up));
    let winDir = normalize(vec3f(-0.74, 0.46, 0.48));
    let winDot = max(dot(rDir, winDir), 0.0);
    let winPane = pow(winDot, pSoft) * 1.35 + pow(winDot, pKey) * 1.85;
    let sunHot = pow(max(dot(rDir, normalize(L_key)), 0.0), pKey * 1.4) * 2.4;
    let fillDir = normalize(vec3f(0.62, 0.18, 0.76));
    let fillGlow = pow(max(dot(rDir, fillDir), 0.0), 4.0) * vec3f(0.22, 0.28, 0.30);
    dome += keyCol * (winPane * 0.65 + sunHot * 0.45) + rimCol * pow(winDot, pSoft * 0.7) * 0.35 + fillGlow;
  } else if (bgMode >= 1.5 && bgMode < 2.5) {
    let ceilCol = vec3f(0.11, 0.08, 0.12);
    let floorCol = vec3f(0.18, 0.09, 0.045);
    dome = mix(floorCol, ceilCol, smoothstep(0.18, 0.82, up));
    let kDot = max(dot(rDir, normalize(L_key)), 0.0);
    let hearth = pow(kDot, pSoft) * 1.25 + pow(kDot, pKey * 1.2) * 2.6;
    let secDir = normalize(vec3f(-L_key.x * 0.65, 0.25, 0.70));
    let secGlow = pow(max(dot(rDir, secDir), 0.0), mix(3.0, 18.0, sharp)) * vec3f(0.55, 0.30, 0.14);
    let coolBack = pow(max(dot(rDir, normalize(vec3f(0.55, 0.58, -0.58))), 0.0), 6.0) * vec3f(0.22, 0.26, 0.40);
    dome += keyCol * hearth * 0.72 + secGlow * 0.45 + coolBack * 0.35;
  } else {
    let zenCol = vec3f(0.16, 0.22, 0.38);
    let horCol = vec3f(0.08, 0.10, 0.18);
    dome = mix(horCol, zenCol, smoothstep(0.15, 0.88, up));
    let mDot = max(dot(rDir, normalize(L_key)), 0.0);
    let moonDisk = pow(mDot, pKey * 1.5) * 2.8 + pow(mDot, pSoft) * 1.05;
    let silverRim = pow(max(dot(rDir, normalize(vec3f(-0.45, 0.68, 0.56))), 0.0), mix(4.0, 22.0, sharp)) * vec3f(0.32, 0.40, 0.58);
    dome += mix(vec3f(0.86, 0.91, 1.04), rimCol, 0.50) * moonDisk * 0.75 + silverRim * 0.42;
  }
  return max(dome, vec3f(0.0));
}

fn marchSelfShadow(uv: vec2f, D: f32, L3: vec3f, aspect: f32) -> f32 {
  let dirUV = vec2f(L3.x / max(0.5, aspect), -L3.y);
  let zSlope = max(L3.z, 0.16) * 1.32;
  let dists = array<f32, 6>(0.0050, 0.0110, 0.0195, 0.0305, 0.0440, 0.0620);
  let wts   = array<f32, 6>(0.24,   0.22,   0.19,   0.15,   0.12,   0.08);
  var occSum = 0.0;
  for (var s: i32 = 0; s < 6; s = s + 1) {
    let d = dists[s];
    let p = uv + dirUV * d;
    if (p.x >= 0.002 && p.x <= 0.998 && p.y >= 0.002 && p.y <= 0.998) {
      let gd = textureSampleLevel(uGbufDepth, rSampler, p, 0.0);
      if (gd.a > 0.45) {
        let dHit = gd.r / gd.a;
        let rayD = D + zSlope * d;
        let dz = dHit - rayD;
        let hitW = smoothstep(0.032, 0.120, dz) * smoothstep(0.32, 0.16, dz);
        occSum += hitW * wts[s];
      }
    }
  }
  return 1.0 - clamp(occSum * 1.65, 0.0, 0.86);
}

fn torsoSkin(skin: f32) -> f32 {
  return smoothstep(0.02, 0.30, skin);
}

// FX.g contains premultiplied order. Test each filtered tap independently;
// comparing the mean of several ranks lets a lower layer cast across a seam.
fn castTap(p: vec2f, receiver: f32, depth: f32, body: vec2f, t: f32) -> f32 {
  let fx = textureSampleLevel(uGbufFx, rSampler, p, 0.0);
  let delta = fx.g / max(fx.a, 0.01) - receiver;
  if (delta <= 0.006 || fx.a <= 0.28) { return 0.0; }
  let nearer = smoothstep(0.006, 0.040, delta);
  let z = textureSampleLevel(uGbufDepth, rSampler, p, 0.0);
  // A collar rests close to the neck. Keep its contact, but do not
  // project through a cutout onto exposed skin far inside the shirt.
  // Jaw and arm skin move independently and retain their full reach.
  let torso = body.x * smoothstep(0.59, 0.83, fx.b / fx.a) * (1.0 - fx.r / fx.a);
  // The extra shirt patch over a sleeve is a copy of the same fabric.
  let contact = body.y * (1.0 - torsoSkin(z.b / max(z.a, 0.01))) * (1.0 - smoothstep(0.07, 0.32, t));
  let seam = torso * (1.0 - contact);
  // Depth maps describe the rest pose. Reject large depth reversals but
  // allow a moved detail to sit on its own backing at equal depth.
  let valid = (1.0 - seam) * smoothstep(-0.32, -0.06, z.r / max(z.a, 0.01) - depth);
  let inside = all(p >= vec2f(0.0)) && all(p <= vec2f(1.0));
  return select(0.0, nearer * valid * smoothstep(0.28, 0.86, fx.a), inside);
}

fn layerShadow(uv: vec2f, order: f32, depth: f32, body: vec2f, L: vec3f, aspect: f32, zoom: f32, jitter: vec2f) -> vec2f {
  let axis = vec2f(L.x, -L.y);
  let scale = vec2f(1.0 / aspect, 1.0) * clamp(zoom, 0.5, 5.0);
  let ray = axis * scale;
  let side = vec2f(-axis.y, axis.x) * scale;
  // Keep contact resolved when the full ray spans less than one pixel per tap.
  let contactScale = min(1.0, scale.y * 0.020 * f32(textureDimensions(uGbufFx).y) / 24.0);
  // Stagger radial and lateral distances. Repeated distances produce
  // visible bands on flat cloth, while per-frame noise shimmers in motion.
  var edge = 0.0;
  var soft = 0.0;
  for (var i = 0; i < 24; i++) {
    let t = (f32(i) + jitter.x) / 24.0;
    let spread = fract(f32(i) * 0.618034 + jitter.y) - 0.5;
    let p = uv + (ray + side * (0.42 * spread)) * (0.00035 + t * 0.020);
    let hit = castTap(p, order, depth, body, t * contactScale);
    let midpoint = (f32(i) + 0.5) / 24.0;
    edge += hit * max(0.0, 1.0 - midpoint * 4.0) / 3.0;
    soft += hit * (1.0 - midpoint) / 12.0;
  }
  return vec2f(edge, soft);
}

fn lidShadow(uv: vec2f, L: vec3f, aspect: f32, zoom: f32) -> f32 {
  let ray = vec2f(L.x / aspect, -L.y) * min(zoom, 3.5);
  var shadow = 0.0;
  for (var i = 1; i <= 3; i++) {
    let opening = textureSampleLevel(uMaskTex, rSampler, uv + ray * (0.0022 * f32(i)), 0.0).gb;
    shadow += 1.0 - max(opening.x, opening.y);
  }
  return shadow * smoothstep(0.0, 0.42, L.y) / 3.0;
}

// The stage backdrop is a single plate. Use it as a filtered reflection probe,
// falling back to the procedural dome for scenes without an image.
fn studioReflection(R: vec3f, rough: f32, L: vec3f, rim: vec3f) -> vec3f {
  if (r.flags.w != 1.0) {
    return sampleEnvIBL(R, rough, r.flags.w, L, r.keyCol.rgb, rim) * 0.28;
  }
  let p = vec2f(0.5) + R.xy * vec2f(0.47, -0.47);
  let dx = vec2f(0.07 * rough, 0.0);
  let dy = vec2f(0.0, 0.07 * rough);
  let env = (textureSampleLevel(uBgTex, rSampler, p + dx, 0.0).rgb
           + textureSampleLevel(uBgTex, rSampler, p - dx, 0.0).rgb
           + textureSampleLevel(uBgTex, rSampler, p + dy, 0.0).rgb
           + textureSampleLevel(uBgTex, rSampler, p - dy, 0.0).rgb) * 0.25;
  return toLinear(env) * r.matCfg.w * 1.9;
}

fn studioLight(N: vec3f, V: vec3f, L: vec3f, weights: vec3f, base: vec3f) -> vec3f {
  let nl = max(dot(N, L), 0.0);
  let ndv = clamp(dot(N, V), 0.04, 1.0);
  let gold = vec3f(1.0, 0.68, 0.28) * ggxIso(N, V, L, 0.26) * 0.46;
  let pearl = vec3f(0.98, 0.98, 1.0) * (ggxIso(N, V, L, 0.41) * 0.11 + ggxIso(N, V, L, 0.24) * 0.04);
  let hue = clamp(base / max(max(base.r, max(base.g, base.b)), 0.04), vec3f(0.04), vec3f(1.0));
  let beer = exp(-(vec3f(1.0) - hue) * (1.65 - ndv * 0.68));
  let transR = refract(-L, N, 1.0 / 1.73);
  let transG = refract(-L, N, 1.0 / 1.77);
  let transB = refract(-L, N, 1.0 / 1.83);
  let pavilion = normalize(vec3f(-N.xy * 1.24, 0.62));
  let fire = vec3f(
    pow(max(0.0, dot(reflect(transR, pavilion), V)), 6.0),
    pow(max(0.0, dot(reflect(transG, pavilion), V)), 6.6),
    pow(max(0.0, dot(reflect(transB, pavilion), V)), 5.0),
  );
  let oppRaw = smoothstep(-0.08, 0.82, dot(N.xy, -L.xy) + 0.14);
  let causticCrescent = oppRaw * oppRaw * (0.35 + 0.65 * pow(1.0 - ndv, 1.35));
  let causticCol = mix(hue * vec3f(0.42, 0.96, 1.55), beer * vec3f(0.55, 1.18, 1.72), 0.65);
  let internal = causticCol * (fire * (0.45 + 1.15 * oppRaw) + vec3f(causticCrescent * 0.72));
  let crown = vec3f(ggxIso(N, V, L, 0.048) * 0.78 + ggxIso(N, V, L, 0.14) * 0.10) * (0.30 + 0.70 * nl);
  let rimCrystal = pow(1.0 - ndv, 3.0) * beer * 0.54;
  let stone = crown + internal * 0.95 + rimCrystal;
  return (weights.x * gold + weights.y * pearl) * nl + weights.z * stone;
}

fn conductorNormal(uv: vec2f, N: vec3f, slope: vec2f, step: vec2f) -> vec3f {
  // Filter the small normal fluctuations before reflecting the full-contrast plate.
  let a = decodeNorm(textureSampleLevel(uGbufNorm, rSampler, uv + step, 0.0));
  let b = decodeNorm(textureSampleLevel(uGbufNorm, rSampler, uv - step, 0.0));
  let c = decodeNorm(textureSampleLevel(uGbufNorm, rSampler, uv + vec2f(step.x, -step.y), 0.0));
  let d = decodeNorm(textureSampleLevel(uGbufNorm, rSampler, uv - vec2f(step.x, -step.y), 0.0));
  return normalize(mix(N, (a + b + c + d) * 0.25, 0.84) + vec3f(slope, 0.0));
}

fn conductorLight(N: vec3f, V: vec3f, L: vec3f, T: vec3f, f0: vec3f) -> vec3f {
  let H = normalize(L + V);
  let nh = clamp(dot(N, H), 0.0, 1.0);
  let nl = max(0.0, dot(N, L));
  let fresnel = schlickFresnel(f0, clamp(dot(V, H), 0.0, 1.0));
  // Finite emitter footprint, separate from the much wider brushed lobe.
  let mirror = exp((nh * nh - 1.0) / (0.09 * 0.09));
  let brushed = ggxAniso(N, V, L, T, cross(N, T), 0.38, 0.079);
  return fresnel * nl * (mirror * 2.4 + brushed * 0.32);
}

fn conductorProbe(N: vec3f, V: vec3f, L: vec3f, f0: vec3f, silver: f32) -> vec3f {
  let R = reflect(-V, N);
  let env = studioReflection(R, 0.18, L, r.rimCol.rgb);
  let y = dot(env, vec3f(0.2126, 0.7152, 0.0722));
  let radiance = mix(env, vec3f(y), 0.60 + silver * 0.34);
  return schlickFresnel(f0, clamp(dot(N, V), 0.0, 1.0)) * radiance * (0.12 + 0.68 * smoothstep(0.32, 1.02, y));
}

fn strandLight(T: vec3f, N: vec3f, V: vec3f, L: vec3f, light: vec3f, base: vec3f, shift: f32, gloss: f32) -> vec3f {
  let H = normalize(L + V);
  let h = dot(T, H);
  let n = max(dot(N, H), 0.0);
  let primary = h - (0.085 - shift * 0.64) * n;
  let secondary = h + (0.155 + shift * 0.78) * n;
  let band = exp(-primary * primary * 320.0);
  let echo = exp(-secondary * secondary * 64.0);
  let visible = smoothstep(0.04, 0.54, dot(N, L)) * smoothstep(0.23, 0.78, n);
  return (gloss * band * mix(vec3f(1.0), light, 0.57) + base * light * echo * 0.75) * visible;
}

fn paintedJewel(N: vec3f, V: vec3f, L: vec3f, base: vec3f, f0: vec3f, rough: f32, gem: f32) -> vec3f {
  let spec = ggxIso(N, V, L, rough);
  let surface = f0 * spec / (1.0 + spec);
  if (gem <= 0.0) { return surface; }
  let through = refract(-L, N, 1.0 / 1.52);
  let back = normalize(vec3f(-N.xy, 0.72));
  let focus = pow(max(0.0, dot(reflect(through, back), V)), 8.0);
  let fresnel = schlickFresnel(vec3f(0.043), clamp(dot(N, V), 0.0, 1.0));

  // Internal light crosses the painted medium. Only the surface glint is colorless.
  let glass = base * focus * 0.56 + fresnel * spec / (1.0 + 0.10 * spec);
  return mix(surface, glass, gem);
}

fn portraitLight(nl: f32, shadow: f32, sss: f32) -> vec3f {
  // Red scatters farther across the light terminator. Keep the drawn features sharp.
  let wrap = vec3f(0.29) + vec3f(0.26, 0.08, 0.03) * sss;
  return smoothstep(-wrap, vec3f(0.87), vec3f(nl)) * (0.30 + 0.70 * shadow);
}

fn fabricLight(N: vec3f, L: vec3f, V: vec3f, base: vec3f, knit: f32, satin: f32) -> vec3f {
  let nl = max(dot(N, L), 0.0);
  let nh = clamp(dot(N, normalize(L + V)), 0.0, 1.0);
  let nap = evalCharlieSheen(0.76, nh) * (1.0 - clamp(dot(N, V), 0.0, 1.0));
  let T = normalize(vec3f(max(0.15, N.z), 0.0, -N.x));
  let B = normalize(cross(N, T));
  let lobe = ggxAniso(N, V, L, T, B, 0.19, 0.45);
  let baseLuma = dot(base, vec3f(0.299, 0.587, 0.114));
  let brightW = smoothstep(0.06, 0.42, baseLuma);
  let silkTint = mix(base * 1.45 + vec3f(0.032), mix(base, vec3f(1.0), 0.24), brightW);
  let silk = silkTint * (lobe / (1.0 + lobe)) * mix(0.22, 0.48, brightW);
  return (knit * base * nap * 0.55 + satin * silk) * nl;
}

struct JewelOut {
  addLin: vec3f,
  bloomLin: vec3f,
};

fn evalGemLight(baseLin: vec3f, N_sharp: vec3f, N_facet: vec3f, V: vec3f, L: vec3f, Lcol: vec3f, att: f32, shad: f32) -> JewelOut {
  var res: JewelOut;
  let ndotv = clamp(dot(N_sharp, V), 0.05, 1.0);
  let lInR = refract(-L, N_facet, 1.0 / 1.74);
  let lInG = refract(-L, N_facet, 1.0 / 1.78);
  let lInB = refract(-L, N_facet, 1.0 / 1.85);
  let nPav = normalize(vec3f(-N_facet.x * 1.22, -N_facet.y * 1.22, 0.64));
  let exitR = reflect(lInR, -nPav);
  let exitG = reflect(lInG, -nPav);
  let exitB = reflect(lInB, -nPav);
  let fireR = pow(clamp(dot(exitR, V), 0.0, 1.0), 3.6);
  let fireG = pow(clamp(dot(exitG, V), 0.0, 1.0), 4.2);
  let fireB = pow(clamp(dot(exitB, V), 0.0, 1.0), 3.0);
  let oppBevel = smoothstep(-0.22, 0.72, dot(N_sharp.xy, -L.xy) + 0.28);
  let dispFire = vec3f(fireR * 0.92, fireG * 1.05, fireB * 1.38) * (0.50 + 0.78 * oppBevel);
  let basePeak = max(baseLin.r, max(baseLin.g, baseLin.b));
  let gemHue = clamp(baseLin / max(basePeak, 0.04), vec3f(0.06), vec3f(1.0));
  let beerAbsorb = exp(-(vec3f(1.0) - gemHue) * (1.15 - ndotv * 0.45));
  let gemLcol = mix(vec3f(0.84, 0.93, 1.12), Lcol, 0.42);
  let internalGlow = mix(gemHue * 1.55, beerAbsorb * vec3f(0.60, 0.94, 1.48) + vec3f(0.06, 0.18, 0.52), 0.54);
  let vis = mix(0.42, 1.0, shad) * att;
  let internalFire = internalGlow * dispFire * gemLcol * vis * 2.15;

  let prismSpec = vec3f(
    ggxIso(normalize(N_facet + vec3f(0.075, -0.03, 0.0)), V, L, 0.065),
    ggxIso(N_facet, V, L, 0.06),
    ggxIso(normalize(N_facet + vec3f(-0.075, 0.035, 0.0)), V, L, 0.065),
  ) * 0.42;
  let crownSpec = ggxIso(N_facet, V, L, 0.05) * 0.68 + ggxIso(N_sharp, V, L, 0.12) * 0.24;
  let fres = schlickFresnel(vec3f(0.09), ndotv);
  let rimCrystal = pow(1.0 - ndotv, 2.5) * beerAbsorb * 0.52;
  let crownLin = (fres * crownSpec + prismSpec + rimCrystal) * mix(vec3f(1.0), Lcol, 0.42) * vis;
  res.addLin = internalFire * 0.88 + crownLin * 0.76;
  res.bloomLin = max(crownLin * 0.42 + internalFire * 0.18 - vec3f(0.68), vec3f(0.0)) * 0.42;
  return res;
}

fn evalGoldLight(baseLin: vec3f, N_sharp: vec3f, T: vec3f, B: vec3f, V: vec3f, L: vec3f, Lcol: vec3f, att: f32, shad: f32, metalGain: f32) -> JewelOut {
  var res: JewelOut;
  let H = normalize(L + V);
  let hdotv = clamp(dot(H, V), 0.0, 1.0);
  let f0 = mix(vec3f(1.0, 0.74, 0.22), max(baseLin * 1.32, vec3f(0.38, 0.24, 0.05)), 0.24);
  let F = schlickFresnel(f0, hdotv);
  let specAniso = ggxAniso(N_sharp, V, L, T, B, 0.10, 0.30);
  let specBroad = ggxIso(N_sharp, V, L, 0.28) * 0.28;
  let ndoth = max(dot(N_sharp, H), 0.0);
  let ndotv = clamp(dot(N_sharp, V), 0.0, 1.0);
  let grazeGlint = pow(ndoth, 82.0) * (0.65 + 1.25 * pow(1.0 - ndotv, 1.35)) * 2.25;
  let vis = mix(0.24, 1.0, shad) * att * metalGain;
  let specLin = F * (specAniso * 0.84 + specBroad) * Lcol * vis;
  let sparkLin = mix(f0, vec3f(1.0, 0.94, 0.74), 0.40) * grazeGlint * Lcol * vis;
  res.addLin = specLin + sparkLin;
  res.bloomLin = max(sparkLin * 0.58 + specLin * 0.20 - vec3f(0.62), vec3f(0.0)) * 0.54;
  return res;
}

fn evalPearlLight(baseLin: vec3f, N_sharp: vec3f, V: vec3f, L: vec3f, Lcol: vec3f, att: f32, shad: f32) -> JewelOut {
  var res: JewelOut;
  let ndotl = dot(N_sharp, L);
  let ndotv = clamp(dot(N_sharp, V), 0.05, 1.0);
  let H = normalize(L + V);
  let ndoth = max(dot(N_sharp, H), 0.0);
  let iridAiry = evalIridescence(ndotv, 465.0 + dot(N_sharp.xy, L.xy) * 105.0 + ndoth * 80.0);
  let iridNacre = mix(vec3f(0.92, 0.96, 1.05), iridAiry * vec3f(0.88, 1.00, 1.24), 0.62);
  let orientRing = (0.32 + 0.86 * pow(1.0 - ndotv, 1.35)) * smoothstep(-0.36, 0.52, ndotl) * 0.80;
  let sssPearl = exp(-pow((ndotl - 0.08) / 0.52, 2.0)) * vec3f(0.18, 0.22, 0.30) * 0.46;
  let satinSpec = ggxIso(N_sharp, V, L, 0.17) * 0.52 + ggxIso(N_sharp, V, L, 0.07) * 0.46;
  let pearlLcol = mix(vec3f(0.94, 0.97, 1.08), Lcol, 0.18);
  let vis = mix(0.50, 1.0, shad) * att;
  let addCol = (iridNacre * (orientRing + satinSpec) + sssPearl) * pearlLcol * vis;
  res.addLin = addCol;
  res.bloomLin = max(iridNacre * satinSpec * pearlLcol * vis - vec3f(0.68), vec3f(0.0)) * 0.36;
  return res;
}

// Evaluate both the key and the lantern in the deformed strand frame.
fn fiberResponse(T: vec3f, N: vec3f, V: vec3f, L: vec3f, mode: f32, shift: f32, strand: f32) -> f32 {
  let H = normalize(L + V);
  let h = dot(T, H);
  let n = clamp(dot(N, H), 0.0, 1.0);
  let across = sqrt(max(0.0, 1.0 - dot(T, L) * dot(T, L)));
  let primaryAngle = h - shift * n;
  if (mode < 1.5) {
    return 0.12 * across * across * (0.35 + 0.65 * n);
  }
  if (mode < 2.5) {
    let primary = exp(-primaryAngle * primaryAngle * 72.0);
    let secondaryAngle = h + 0.22 * n;
    let secondary = exp(-secondaryAngle * secondaryAngle * 15.0);
    return (1.25 * primary * smoothstep(0.28, 0.88, n) + 0.25 * secondary * across) * strand;
  }
  let width = 0.055 + 0.063 * strand;
  let ribbon = 1.0 - smoothstep(width, width + 0.037, abs(primaryAngle));
  let echo = 1.0 - smoothstep(0.025, 0.048, abs(primaryAngle + 0.23));
  return (ribbon + echo * 0.38) * smoothstep(0.34, 0.72, n) * smoothstep(0.23, 0.64, strand);
}

fn crystalEyeLight(p: vec2f, N: vec3f, V: vec3f, L: vec3f, color: vec3f, pigment: vec3f) -> vec3f {
  let H = normalize(L + V);
  let align = clamp(dot(N, H), 0.0, 1.0);
  let glint = pow(align, 260.0) + 0.12 * pow(align, 56.0);
  // The transmitted ray reaches the far wall of the iris bowl.
  let ray = refract(-L, N, 1.0 / 1.38);
  let radius = length(p);
  let facing = dot(p, ray.xy) / max(0.001, radius * length(ray.xy));
  let arc = exp(-180.0 * pow(abs(radius - 0.53), 2.0)) * smoothstep(0.18, 0.96, facing);
  let core = exp(-240.0 * pow(abs(radius - 0.34), 2.0)) * smoothstep(0.58, 1.0, facing);
  let transmission = pigment * (0.68 * arc + 0.20 * core) * smoothstep(0.05, 0.48, length(ray.xy));
  return (vec3f(glint * 1.28) + transmission) * mix(vec3f(1.0), color, 0.28);
}

fn computePost(uv: vec2f) -> PostResult {
  let tSec = r.flags.x;
  let hasMaps = r.flags.y > 0.5;
  let aspect = r.flags.z;
  let bgMode = r.flags.w;
  let mode = i32(r.styleCfg.x);
  let art = mode >= GOLD;
  let afternoon = r.styleCfg.y > 0.5;
  let inkLum = vec3f(0.299,0.587,0.114);
  var paint = vec3f(0.0);
  let fxOn = r.matFx1.x > 0.5;
  let fxJewel = select(0.0, r.matFx1.y, fxOn);
  let fxHairShad = select(0.0, r.matFx1.z, fxOn);
  let fxHairAniso = select(0.0, r.matFx1.w, fxOn);
  let fxEye = select(0.0, r.matFx2.x, fxOn);
  let fxImpasto = select(0.0, r.matFx2.y, fxOn && !art);
  let fxBloom = select(0.0, r.matFx2.z, fxOn);
  let fiber = r.styleCfg.w;
  let dimsPost = vec2f(textureDimensions(uSceneColor, 0));
  let dpiK = clamp(dimsPost.y / 900.0, 0.85, 2.4);

  let sc = textureSampleLevel(uSceneColor, rSampler, uv, 0.0);
  let a = clamp(sc.a, 0.0, 1.0);

  var N_sharp = vec3f(0.0, 0.0, 1.0);
  var D = 0.55;
  var metalRaw = 0.0;
  var matEnc = 0.0;
  var roughVal = 0.65;
  var sheenVal = 0.55;
  var bakedAO = 1.0;
  var tang2 = vec2f(0.0, -1.0);
  var hairMask = 0.0;
  var accMask = 0.0;
  var surfaceOrder = 0.0;
  var flowCurv = 0.5;

  if (hasMaps || mode != CLASSIC) {
    let gn = textureSampleLevel(uGbufNorm, rSampler, uv, 0.0);
    let gd = textureSampleLevel(uGbufDepth, rSampler, uv, 0.0);
    let gm = textureSampleLevel(uGbufMat, rSampler, uv, 0.0);
    let ga = textureSampleLevel(uGbufAux, rSampler, uv, 0.0);
    let gf = textureSampleLevel(uGbufFx, rSampler, uv, 0.0);
    N_sharp = decodeNorm(gn);
    if (gd.a > 0.01) {
      D = clamp(gd.r / gd.a, 0.0, 1.0);
      metalRaw = clamp(gd.g / gd.a, 0.0, 1.0);
      matEnc = clamp(gd.b / gd.a, 0.0, 1.0);
    }
    if (art) {
      paint = gm.rgb / max(gm.a,0.012);
    } else if (gm.a > 0.01) {
      roughVal = clamp(gm.r / gm.a, 0.05, 1.0);
      sheenVal = clamp(gm.g / gm.a, 0.0, 1.0);
      bakedAO = clamp(gm.b / gm.a, 0.45, 1.0);
    }
    if (ga.a > 0.01) {
      tang2 = (ga.rg / ga.a) * 2.0 - vec2f(1.0);
      hairMask = clamp(ga.b / ga.a, 0.0, 1.0);
    }
    if (gf.a > 0.01) {
      accMask = clamp(gf.r / gf.a, 0.0, 1.0);
      surfaceOrder = clamp(gf.g / gf.a, 0.0, 1.0);
      flowCurv = clamp(gf.b / gf.a, 0.0, 1.0);
    }
  } else if (a > 0.01) {
    let eps = vec2f(0.0042 / max(0.5, aspect), 0.0042);
    let aR = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(eps.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aL = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(eps.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aU = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, eps.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aD = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, eps.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    N_sharp = normalize(vec3f((aL - aR) * 1.4, (aD - aU) * 1.4, 0.85));
    D = clamp(0.48 + 0.35 * (1.0 - length(uv - vec2f(0.5, 0.44))), 0.15, 0.90);
  }

  let hasBgOpaque = bgMode > 0.5;
  var bgRgb = vec3f(0.0);
  var bloomEmit = vec3f(0.0);
  var starEmit = 0.0;
  let bgUV = coverUV(uv, aspect, r.matCfg.z, r.volCfg.z, r.volCfg.w);
  let vig = 1.0 - 0.34 * smoothstep(0.32, 0.98, length((uv - vec2f(0.5, 0.45)) * vec2f(aspect * 0.72, 1.0)));
  let lanOn = r.lanternPos.w > 0.005;

  let rayOrigin = select(vec2f(-0.34, -0.36), vec2f(1.36, -0.42), bgMode >= 2.5);
  let toLightUV = rayOrigin - uv;
  let lightDirUV = toLightUV / max(0.001, length(toLightUV));

  if (bgMode < 1.5) {
    let rawBg = textureSampleLevel(uBgTex, rSampler, bgUV, 0.0).rgb;
    bgRgb = pow(clamp(rawBg, vec3f(0.0), vec3f(1.0)), vec3f(1.12)) * r.matCfg.w * vig;
  } else if (bgMode >= 1.5 && bgMode < 2.5) {
    let cPos = select(r.keyDir.xy, r.lanternPos.xy, lanOn);
    let dGlow = length((uv - cPos) * vec2f(aspect * 0.78, 1.0));
    bgRgb = mix(vec3f(0.16, 0.125, 0.105), vec3f(0.016, 0.016, 0.026), smoothstep(0.04, 0.86, dGlow));
    bgRgb = screenBlend(bgRgb, vec3f(1.0, 0.88, 0.70) * exp(-dGlow * 6.0) * 0.24);
  } else if (bgMode >= 2.5) {
    let skyGrad = smoothstep(0.0, 1.25, length((uv - vec2f(0.92, 0.06)) * vec2f(aspect * 0.65, 1.0)));
    let skyCloud = fbm3(vec2f(uv.x * aspect * 1.8 - tSec * 0.018, uv.y * 2.6 + 1.4));
    bgRgb = mix(vec3f(0.072, 0.102, 0.182), vec3f(0.016, 0.023, 0.048), skyGrad);
    let cloudMist = smoothstep(0.36, 0.78, skyCloud) * (1.0 - skyGrad * 0.65) * 0.12;
    bgRgb = screenBlend(bgRgb, vec3f(0.76, 0.86, 1.0) * cloudMist);
  }

  let rayStr = r.volCfg.x;
  let rayShad = r.volCfg.y;
  let rimColor = r.rimCol.rgb;
  let L_rim = normalize(r.rimDir.xyz);

  var volBeam = 0.0;
  var volShadow = 0.0;
  var volWrap = 0.0;
  if (rayStr > 0.005 || rayShad > 0.005) {
    let perp = vec2f(-lightDirUV.y / max(0.5, aspect), lightDirUV.x);
    if (bgMode < 1.5) {
      let stepLen = 0.0115;
      var scatter = 0.0;
      var od = 0.0;
      var odSoft = 0.0;
      var decay = 1.0;
      var wNorm = 0.0;
      for (var s: i32 = 1; s <= 56; s = s + 1) {
        let fi = f32(s) - 0.5;
        let p = uv + lightDirUV * (stepLen * fi);
        if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) {
          break;
        }
        let aC = textureSampleLevel(uSceneColor, rSampler, p, 0.0).a;
        let aL = textureSampleLevel(uSceneColor, rSampler, clamp(p - perp * 0.018, vec2f(0.0), vec2f(1.0)), 0.0).a;
        let aR = textureSampleLevel(uSceneColor, rSampler, clamp(p + perp * 0.018, vec2f(0.0), vec2f(1.0)), 0.0).a;
        let occ = smoothstep(0.20, 0.85, aC * 0.50 + (aL + aR) * 0.25);
        od += occ * 0.105;
        odSoft += occ * 0.048;

        let pBgUV = coverUV(p, aspect, r.matCfg.z, r.volCfg.z, r.volCfg.w);
        let bl = dot(textureSampleLevel(uBgTex, rSampler, pBgUV, 0.0).rgb, vec3f(0.299, 0.587, 0.114));
        let winEmit = smoothstep(0.46, 0.84, bl) * smoothstep(0.68, 0.42, p.y);
        scatter += decay * winEmit * exp(-od);
        wNorm += decay;
        decay *= 0.980;
      }
      let normS = scatter / max(0.001, wNorm);
      let diagReach = smoothstep(1.30, 0.18, uv.x * 0.92 + uv.y * 0.32);
      volBeam = normS * 1.45 * diagReach;
      volShadow = (1.0 - exp(-od * 0.65)) * diagReach * smoothstep(0.18, 0.55, uv.x);
      volWrap = clamp(exp(-odSoft) * diagReach, 0.0, 1.0);
    } else if (bgMode >= 2.5) {
      let stepLen = 0.0115;
      var od = 0.0;
      var odSoft = 0.0;
      for (var s: i32 = 1; s <= 56; s = s + 1) {
        let fi = f32(s) - 0.5;
        let p = uv + lightDirUV * (stepLen * fi);
        if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) {
          break;
        }
        let aC = textureSampleLevel(uSceneColor, rSampler, p, 0.0).a;
        let aL = textureSampleLevel(uSceneColor, rSampler, clamp(p - perp * 0.026, vec2f(0.0), vec2f(1.0)), 0.0).a;
        let aR = textureSampleLevel(uSceneColor, rSampler, clamp(p + perp * 0.026, vec2f(0.0), vec2f(1.0)), 0.0).a;
        let occ = smoothstep(0.20, 0.85, aC * 0.44 + (aL + aR) * 0.28);
        od += occ * 0.070;
        odSoft += occ * 0.0325;
      }
      let shaftCoord = dot(uv * vec2f(aspect, 1.0), vec2f(0.62, 0.78));
      let cBand1 = fbm3(vec2f(shaftCoord * 3.2 - tSec * 0.028, 1.7));
      let cBand2 = fbm3(vec2f(shaftCoord * 6.4 - tSec * 0.020, 5.3));
      let cloudShaft = smoothstep(0.28, 0.74, cBand1 * 0.65 + cBand2 * 0.35);
      let topFalloff = smoothstep(1.25, -0.05, uv.y * 0.85 + (1.0 - uv.x) * 0.55);
      let softVis = mix(0.28, 1.0, exp(-od));
      volBeam = cloudShaft * topFalloff * softVis * 0.62;
      volShadow = (1.0 - exp(-od * 0.55)) * topFalloff * 0.42;
      volWrap = clamp(exp(-odSoft) * topFalloff, 0.0, 1.0);
    }
  }

  if (hasBgOpaque) {
    let bgLuma = dot(bgRgb, vec3f(0.299, 0.587, 0.114));
    bgRgb *= (1.0 - clamp(volShadow * rayShad * 0.46, 0.0, 0.40));
    let beamGain = volBeam * rayStr * 0.72 * (1.0 - bgLuma * 0.52);
    bgRgb = screenBlend(bgRgb, rimColor * beamGain);
  }

  if (hasBgOpaque && lanOn && !(bgMode >= 1.5 && bgMode < 2.5)) {
    let ld = length((r.lanternPos.xy - uv) * vec2f(aspect, 1.0));
    bgRgb = screenBlend(bgRgb, r.lanternCol.rgb * exp(-ld * 4.6) * r.lanternPos.w * 0.16);
  }
  if (afternoon) {
    // Conservatory plate. The existing upper rail runs into the back wall
    // at about (0.37,0.30). Stop its penumbra before the shelving.
    let wall = smoothstep(0.38, 0.46, bgUV.x) * (1.0 - smoothstep(0.57, 0.74, bgUV.x));
    let crossbar = bgUV.y - 0.30 - (bgUV.x - 0.37) * 0.85;
    let shade = 1.0 - smoothstep(0.0, 0.052, abs(crossbar));
    let recess = smoothstep(0.34, 0.70, bgUV.x);
    bgRgb *= vec3f(1.0) - vec3f(0.182, 0.161, 0.121) * recess - 0.28 * wall * shade;
  }

  if (hasBgOpaque && art) {
    let y = dot(bgRgb,inkLum);
    if (mode == COMIC) {
      let dotGrid = length(fract(bgUV*vec2f(130.0,97.5))-0.5);
      bgRgb = mix(vec3f(0.044,0.036,0.155),vec3f(0.95,0.19,0.32),smoothstep(0.05,0.54,y));
      bgRgb *= 0.78+0.22*smoothstep(0.14,0.27,dotGrid);
    }
    if (mode == HOLO) { bgRgb = bgRgb*vec3f(0.71,0.78,1.08) + vec3f(0.029,0.020,0.062); }
    if (mode == CEL) { bgRgb = mix(vec3f(y),bgRgb,1.14) * vec3f(0.86,0.92,1.10); }
    if (mode == WASH) { bgRgb = mix(bgRgb, vec3f(0.67,0.78,0.86), 0.067 + 0.43*y); }
    if (mode == GOLD) { bgRgb = mix(vec3f(0.014,0.054,0.088),vec3f(0.93,0.56,0.17),smoothstep(0.01,0.60,y)); }
    if (mode == ACRYLIC) { bgRgb = mix(bgRgb, vec3f(y) * vec3f(0.91, 0.83, 1.1), 0.36) + vec3f(0.034, 0.018, 0.051); }
  }
  let zoomScale = max(0.5, r.lanVel.w);

  let invPost = (vec2f(1.0) / max(dimsPost, vec2f(64.0))) * clamp(dpiK * 0.9, 0.85, 1.6);
  var charRgb = vec3f(0.0);
  var edgeDeHaloAlpha = a;
  if (a > 0.002) {
    var baseRgb = clamp(sc.rgb / max(a, 0.012), vec3f(0.0), vec3f(1.0));
    if (a < 0.92) {
      let s1 = invPost;
      let s2 = invPost * 2.4;
      let nN = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, -s1.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let nS = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, s1.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let nW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-s1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let nE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(s1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let fN = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, -s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let fS = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let fW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-s2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let fE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(s2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let fNW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-s2.x, -s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let fNE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(s2.x, -s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let fSW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-s2.x, s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let fSE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(s2.x, s2.y), vec2f(0.0), vec2f(1.0)), 0.0);
      var best = sc;
      if (nN.a > best.a) { best = nN; }
      if (nS.a > best.a) { best = nS; }
      if (nW.a > best.a) { best = nW; }
      if (nE.a > best.a) { best = nE; }
      if (fN.a > best.a) { best = fN; }
      if (fS.a > best.a) { best = fS; }
      if (fW.a > best.a) { best = fW; }
      if (fE.a > best.a) { best = fE; }
      if (fNW.a > best.a) { best = fNW; }
      if (fNE.a > best.a) { best = fNE; }
      if (fSW.a > best.a) { best = fSW; }
      if (fSE.a > best.a) { best = fSE; }
      if (best.a > a + 0.05 && best.a > 0.25) {
        let bestRgb = clamp(best.rgb / max(best.a, 0.012), vec3f(0.0), vec3f(1.0));
        let curL = dot(baseRgb, inkLum);
        let bestL = dot(bestRgb, inkLum);
        let brightDiff = smoothstep(0.025, 0.14, curL - bestL);
        let haloW = brightDiff * (1.0 - smoothstep(0.18, 0.90, a));
        baseRgb = mix(baseRgb, bestRgb, haloW * 0.96);
        edgeDeHaloAlpha = a * (1.0 - brightDiff * (1.0 - smoothstep(0.06, 0.42, a)) * 0.68);
      }
    }
    let solidAlpha = smoothstep(0.12, 0.72, a);

    let maskVal = textureSampleLevel(uMaskTex, rSampler, uv, 0.0);
    let skinLayer = clamp(matEnc, 0.0, 1.0);
    let faceLayer = clamp(maskVal.r * skinLayer, 0.0, 1.0);
    let eyeLayer = clamp(max(maskVal.g, maskVal.b), 0.0, 1.0) * smoothstep(0.35, 0.85, skinLayer);
    let irisMask = clamp(maskVal.a, 0.0, 1.0) * eyeLayer;

    let depthEyes = r.styleCfg.z > 0.5 && mode == OPTICS;
    var eyeGate = 0.0;
    var eyeLocal = vec2f(0.0);
    var hasEyeDome = false;
    var lidOcc = 0.0;
    var lowerTear = 0.0;
    if (fxEye > 0.01 && eyeLayer > 0.05) {
      let zEye = clamp(zoomScale, 0.65, 3.5);
      let dR = (uv - r.eyeCenters.xy) / max(r.eyeRadii.xy, vec2f(0.002));
      let dL = (uv - r.eyeCenters.zw) / max(r.eyeRadii.zw, vec2f(0.002));
      let useR = dot(dR, dR) <= dot(dL, dL);
      let eRad = select(r.eyeRadii.zw, r.eyeRadii.xy, useR);
      let pRaw = select(dL, dR, useR);
      if (eRad.x > 0.0035 && length(pRaw) < 2.2) {
        eyeLocal = clamp(pRaw, vec2f(-1.2), vec2f(1.2));
        hasEyeDome = true;
      }

      eyeGate = select(r.irisLens.w, r.irisLens.z, useR);
      if (!depthEyes && hasEyeDome && irisMask > 0.25) {
        let r2 = clamp(dot(eyeLocal, eyeLocal), 0.0, 1.0);
        let depthK = (1.0 - r2 * 0.78);
        let refractShift = (vec2f(r.headState.x * 0.16 - r.volCfg.z * 2.8, -r.headState.y * 0.14 + r.volCfg.w * 2.4) - eyeLocal * 0.08) * eRad * depthK;
        let ruv = clamp(uv + refractShift * select(1.0,1.22,mode == OPTICS), vec2f(0.002), vec2f(0.998));
        let rMask = textureSampleLevel(uMaskTex, rSampler, ruv, 0.0);
        let rValid = smoothstep(0.35, 0.85, rMask.a * max(rMask.g, rMask.b));
        let rSc = textureSampleLevel(uSceneColor, rSampler, ruv, 0.0);
        if (rSc.a > 0.45 && rValid > 0.05) {
          let rRgb = clamp(rSc.rgb / max(rSc.a, 0.012), vec3f(0.0), vec3f(1.0));
          baseRgb = mix(baseRgb, rRgb, rValid * smoothstep(0.30, 0.80, irisMask) * 0.72 * fxEye);
        }
      }

      let lidDists = array<f32, 5>(0.0012, 0.0025, 0.0042, 0.0062, 0.0086);
      let lidWts   = array<f32, 5>(0.34,   0.26,   0.19,   0.13,   0.08);
      var aboveMissing = 0.0;
      for (var s: i32 = 0; s < 5; s = s + 1) {
        let pUp = clamp(uv - vec2f(0.0, lidDists[s] * zEye), vec2f(0.001), vec2f(0.999));
        let mUp = textureSampleLevel(uMaskTex, rSampler, pUp, 0.0);
        let openUp = max(mUp.g, mUp.b);
        aboveMissing += (1.0 - openUp) * lidWts[s];
      }
      let pDn = clamp(uv + vec2f(0.0, 0.0024 * zEye), vec2f(0.001), vec2f(0.999));
      let mDn = textureSampleLevel(uMaskTex, rSampler, pDn, 0.0);
      lowerTear = (1.0 - max(mDn.g, mDn.b)) * eyeLayer * fxEye;
      let blinkDeepen = 1.0 + (1.0 - clamp(r.headState.w, 0.0, 1.0)) * 0.72 + clamp(-r.headState.y, 0.0, 0.5) * 0.85;
      lidOcc = clamp(aboveMissing * 1.32 * blinkDeepen, 0.0, 0.82) * eyeLayer * fxEye;
    }

    let baseLin = toLinear(baseRgb);
    let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
    let lineProtect = smoothstep(0.07, 0.24, luma);

    let warmBareSkin = smoothstep(0.42, 0.70, luma) *
                       smoothstep(0.055, 0.14, baseRgb.r - baseRgb.b) *
                       smoothstep(0.01, 0.06, baseRgb.r - baseRgb.g) *
                       smoothstep(0.08, 0.02, metalRaw) *
                       (1.0 - eyeLayer) * (1.0 - accMask);
    let portrait = r.studioCfg.y > 0.5 && hasMaps && fxOn;
    let singlePass = mode == OPTICS && fxOn && r.studioCfg.x < 0.5;
    let fabric = r.studioCfg.z > 0.5 && hasMaps && fxOn;
    let skinMask = max(skinLayer, warmBareSkin * select(0.0, 0.92, hasMaps && !portrait)) * (1.0 - accMask);

    var N_use = N_sharp;
    if (hasMaps) {
      let bodySkin = skinMask * (1.0 - faceLayer);
      let filtPx = mix(0.0030, 0.0072, bodySkin) + faceLayer * 0.0012;
      let nr = vec2f(filtPx / max(0.5, aspect), filtPx);
      let nOffs = array<vec2f, 4>(vec2f(nr.x, 0.0), vec2f(-nr.x, 0.0), vec2f(0.0, nr.y), vec2f(0.0, -nr.y));
      let centerW = mix(0.46, 0.24, bodySkin);
      var nSum = N_sharp * centerW;
      var wSum = centerW;
      for (var k: i32 = 0; k < 4; k = k + 1) {
        let p = clamp(uv + nOffs[k], vec2f(0.001), vec2f(0.999));
        let gnk = textureSampleLevel(uGbufNorm, rSampler, p, 0.0);
        let gdk = textureSampleLevel(uGbufDepth, rSampler, p, 0.0);
        if (gnk.a > 0.35 && gdk.a > 0.35) {
          let dk = gdk.r / gdk.a;
          let sk = gdk.b / gdk.a;
          let dw = smoothstep(0.08, 0.015, abs(dk - D)) * smoothstep(0.45, 0.05, abs(sk - skinLayer));
          nSum += decodeNorm(gnk) * dw;
          wSum += dw;
        }
      }
      let nSmooth = normalize(nSum / max(0.001, wSum));
      var blendAmt = mix(0.46, 0.66, bodySkin);
      if (faceLayer > 0.5) { blendAmt = 0.40; }
      if (fxJewel > 0.01) { blendAmt *= (1.0 - accMask * 0.94); }
      if (fxHairAniso > 0.01) { blendAmt = mix(blendAmt, 0.24, hairMask); }
      N_use = normalize(mix(N_sharp, nSmooth, blendAmt));
    }

    var eyeSocketFlatten = 0.0;
    if (hasMaps && faceLayer > 0.05 && eyeLayer < 0.95) {
      let dRo = (uv - r.eyeCenters.xy) / max(r.eyeRadii.xy, vec2f(0.002));
      let dLo = (uv - r.eyeCenters.zw) / max(r.eyeRadii.zw, vec2f(0.002));
      let useRo = dot(dRo, dRo) <= dot(dLo, dLo);
      let pOrb = select(dLo, dRo, useRo);
      let eRadO = select(r.eyeRadii.zw, r.eyeRadii.xy, useRo);
      if (eRadO.x > 0.0035) {
        let sideSign = select(1.0, -1.0, useRo);
        let xScale = select(1.85, 1.32, pOrb.x * sideSign < 0.0);
        let yOff = pOrb.y - 0.22;
        let rOrb = length(vec2f(pOrb.x / xScale, yOff / 1.65));
        eyeSocketFlatten = (1.0 - smoothstep(0.65, 1.42, rOrb)) * faceLayer * (1.0 - eyeLayer);
        if (eyeSocketFlatten > 0.005) {
          let nCheek = normalize(vec3f(N_use.x * 0.52, max(N_use.y, 0.08), max(N_use.z, 0.88)));
          N_use = normalize(mix(N_use, nCheek, eyeSocketFlatten * 0.92));
          N_sharp = normalize(mix(N_sharp, nCheek, eyeSocketFlatten * 0.92));
          bakedAO = mix(bakedAO, 1.0, eyeSocketFlatten * 0.90);
        }
      }
    }

    let matteW = smoothstep(0.68, 0.90, roughVal);
    let clothBase = (1.0 - skinMask) * (1.0 - eyeLayer) * (1.0 - hairMask) * (1.0 - accMask) * (1.0 - smoothstep(0.55, 0.82, metalRaw)) * solidAlpha;
    let knitCloth = clothBase * matteW;
    let silkCloth = clothBase * (1.0 - matteW) * smoothstep(0.18, 0.44, sheenVal);

    var metalSlope = vec2f(0.0);
    let metalRelief = singlePass && fxJewel > 0.01 && (accMask > 0.01 || metalRaw > 0.60);
    if ((fxImpasto > 0.01 || metalRelief) && solidAlpha > 0.15) {
      let dims = vec2f(textureDimensions(uSceneColor, 0));
      let texel1 = vec2f(1.20) / max(dims, vec2f(64.0));
      let texel2 = vec2f(2.60) / max(dims, vec2f(64.0));
      let sR = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(texel1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let sL = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(texel1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
      let sU = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, texel1.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let sD = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, texel1.y), vec2f(0.0), vec2f(1.0)), 0.0);
      let lR = dot(sR.rgb / max(sR.a, 0.05), vec3f(0.299, 0.587, 0.114));
      let lL = dot(sL.rgb / max(sL.a, 0.05), vec3f(0.299, 0.587, 0.114));
      let lU = dot(sU.rgb / max(sU.a, 0.05), vec3f(0.299, 0.587, 0.114));
      let lD = dot(sD.rgb / max(sD.a, 0.05), vec3f(0.299, 0.587, 0.114));
      let alphaCont = smoothstep(0.65, 0.95, min(min(sR.a, sL.a), min(sU.a, sD.a)));
      var gRaw = vec2f(lL - lR, lD - lU);
      if (metalRelief) {
        metalSlope = tanh(gRaw * 2.4) * (0.078 * alphaCont);
      }
      if (knitCloth > 0.15 || silkCloth > 0.15) {
        let bR = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(texel2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
        let bL = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(texel2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
        let bU = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, texel2.y), vec2f(0.0), vec2f(1.0)), 0.0);
        let bD = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, texel2.y), vec2f(0.0), vec2f(1.0)), 0.0);
        let blR = dot(bR.rgb / max(bR.a, 0.05), vec3f(0.299, 0.587, 0.114));
        let blL = dot(bL.rgb / max(bL.a, 0.05), vec3f(0.299, 0.587, 0.114));
        let blU = dot(bU.rgb / max(bU.a, 0.05), vec3f(0.299, 0.587, 0.114));
        let blD = dot(bD.rgb / max(bD.a, 0.05), vec3f(0.299, 0.587, 0.114));
        let alphaCont2 = smoothstep(0.65, 0.95, min(min(bR.a, bL.a), min(bU.a, bD.a)));
        gRaw = gRaw * 0.62 + vec2f(blL - blR, blD - blU) * 0.55 * alphaCont2;
      }
      let gMag = length(gRaw);
      let edgeSoft = smoothstep(0.38, 0.08, gMag);
      let gx = tanh(gRaw.x * 4.2) * 0.30 * edgeSoft * alphaCont;
      let gy = tanh(gRaw.y * 4.2) * 0.30 * edgeSoft * alphaCont;
      let reliefStr = (knitCloth * 0.68 + silkCloth * 0.28 + clothBase * (1.0 - matteW) * 0.16 + hairMask * 0.18) * fxImpasto * lineProtect;
      if (reliefStr > 0.005) {
        N_use = normalize(N_use + vec3f(gx, gy, 0.0) * reliefStr);
      }
    }

    var ao = 1.0;
    if (hasMaps && r.skyAmb.w > 0.01) {
      let aoDirs = array<vec2f, 8>(
        vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0),
        vec2f(0.707, 0.707), vec2f(-0.707, 0.707), vec2f(0.707, -0.707), vec2f(-0.707, -0.707)
      );
      var aoOcc = 0.0;
      for (var k: i32 = 0; k < 8; k = k + 1) {
        let rad = select(0.015, 0.008, (k & 1) == 0);
        let p = clamp(uv + vec2f(aoDirs[k].x / max(0.5, aspect), aoDirs[k].y) * rad, vec2f(0.001), vec2f(0.999));
        let gdk = textureSampleLevel(uGbufDepth, rSampler, p, 0.0);
        if (gdk.a > 0.55) {
          let dz = (gdk.r / gdk.a) - D;
          aoOcc += smoothstep(0.048, 0.145, dz) * smoothstep(0.30, 0.16, dz);
        }
      }
      let aoScale = (1.0 - eyeLayer * 0.90) * (1.0 - eyeSocketFlatten * 0.82) * (1.0 - skinMask * 0.28) * solidAlpha;
      ao = 1.0 - clamp((aoOcc * 0.125) * r.skyAmb.w * aoScale, 0.0, 0.30);
    }
    ao *= mix(1.0, bakedAO, 0.75 * solidAlpha * (1.0 - eyeLayer));

    let isCandlePoint = bgMode >= 1.5 && bgMode < 2.5;
    var L_key = vec3f(-0.7, 0.5, 0.5);
    var keyAtt = 1.0;
    if (isCandlePoint) {
      let cPos = select(r.keyDir.xyz, r.lanternPos.xyz, lanOn);
      let dxy = (cPos.xy - uv) * vec2f(aspect, 1.0);
      let dz = clamp((cPos.z - D) * 0.28, 0.16, 0.28);
      let toC = vec3f(dxy.x, -dxy.y, dz);
      let d2 = dot(toC, toC);
      L_key = toC / sqrt(max(d2, 0.0008));
      keyAtt = 1.0 / (1.0 + d2 * 3.4);
    } else {
      L_key = normalize(r.keyDir.xyz);
      if (lanOn) {
        keyAtt = mix(1.0, 0.40, clamp(r.lanternPos.w, 0.0, 1.0));
      }
    }

    var selfShad = 1.0;
    if (hasMaps && r.keyDir.w > 0.01) {
      let rawShad = marchSelfShadow(uv, D, L_key, aspect);
      let faceSoftShad = mix(1.0, 0.56, faceLayer) * (1.0 - eyeSocketFlatten * 0.70);
      let shadGain = r.keyDir.w * mix(mix(0.90, 0.74, matteW), 0.62 * faceSoftShad, skinMask) * solidAlpha;
      selfShad = mix(1.0, rawShad, shadGain);
    }

    let receive = solidAlpha * (1.0 - eyeLayer * 0.84) * fxHairShad;
    let canCast = (hasMaps || mode != CLASSIC) && receive > 0.01 && surfaceOrder < 0.999;
    let torso = smoothstep(0.59, 0.83, flowCurv) * (1.0 - max(hairMask, accMask));
    let body = vec2f(torso, torsoSkin(skinLayer));
    // Interleaved gradient noise indexes the pixel, never the frame. Only
    // move the samples within their strata so the weight sum stays fixed.
    let pixel = floor(uv * dimsPost);
    let seed = vec2f(0.06711056, 0.00583715);
    let jitter = fract(52.9829189 * fract(vec2f(dot(pixel, seed), dot(pixel.yx, seed))));
    var castKey = vec2f(0.0);
    if (canCast) {
      castKey = layerShadow(uv, surfaceOrder, D, body, L_key, aspect, zoomScale, jitter) * receive;
    }
    let lanActive = lanOn && !isCandlePoint;
    var Ll_save = vec3f(0.0, 0.0, 1.0);
    var lAtt_save = 0.0;
    var castLamp = vec2f(0.0);
    if (lanActive) {
      let dxy = (r.lanternPos.xy - uv) * vec2f(aspect, 1.0);
      let dz = clamp((r.lanternPos.z - D) * 0.22, 0.11, 0.24);
      let toL = vec3f(dxy.x, -dxy.y, dz);
      let d2 = dot(toL, toL);
      let Ll = toL / sqrt(max(d2, 0.0008));
      let lAtt = r.lanternPos.w / (1.0 + d2 * 4.2);
      Ll_save = Ll;
      lAtt_save = lAtt;
      if (canCast) {
        castLamp = layerShadow(uv, surfaceOrder, D, body, Ll, aspect, zoomScale, jitter) * receive;
      }
    }

    let lampShare = lAtt_save / (keyAtt + lAtt_save);
    let cool = smoothstep(0.86, 1.19, r.keyCol.b / max(0.01, r.keyCol.r));
    let skinWrap = vec3f(0.095, 0.034, 0.032) * skinMask;
    let warmTint = vec3f(0.42, 0.29, 0.37) + skinWrap;
    let castTint = mix(warmTint, vec3f(0.32, 0.36, 0.55) + skinWrap, cool);
    let keyCastCol = mix(vec3f(1.0), castTint, min(1.0, dot(castKey, vec2f(0.35, 1.13))));
    let lCast_save = mix(vec3f(1.0), warmTint, min(1.0, dot(castLamp, vec2f(0.35, 1.13))));
    let contact = min(0.86, dot(mix(castKey, castLamp, lampShare), vec2f(0.53, 0.47)));
    let ambContact = mix(vec3f(1.0), mix(castTint, warmTint, lampShare), contact);

    let hemi = N_use.y * 0.5 + 0.5;
    let oppBounce = max(dot(N_use, -L_key), 0.0) * 0.16;
    let isMoon = bgMode >= 2.5;
    var ambLin = (mix(r.gndAmb.rgb, r.skyAmb.rgb, hemi) + r.gndAmb.rgb * oppBounce) * ao * ambContact;
    if (isMoon && faceLayer > 0.1) {
      let moonFaceWarm = mix(vec3f(1.0), vec3f(1.09, 1.01, 0.90), faceLayer * 0.72);
      ambLin *= moonFaceWarm;
    }
    ambLin = mix(ambLin, max(ambLin, vec3f(0.32, 0.34, 0.42)), eyeLayer * 0.72);

    let ndotl = dot(N_use, L_key);
    let nEye = normalize(vec3f(N_use.x * 0.45, N_use.y * 0.55, max(N_use.z, 0.68)));
    let kwEff = r.keyCol.w * 0.62;
    let clothDiff = smoothstep(-kwEff - 0.04 - matteW * 0.08, 0.74 + matteW * 0.08, ndotl) * mix(mix(0.18, 0.30, matteW), 1.0, selfShad);
    let skinFloor = mix(0.32, 0.44, faceLayer);
    let skinDiff = smoothstep(-kwEff - 0.08, 0.68, ndotl) * mix(skinFloor, 1.0, selfShad);
    let eyeBaseDiff = smoothstep(-kwEff - 0.04, 0.58, dot(nEye, L_key)) * mix(0.68, 1.0, selfShad);
    let eyeDiff = mix(0.72, 1.0, eyeBaseDiff);
    var diff = mix(clothDiff, skinDiff, skinMask);
    diff = mix(diff, eyeDiff, eyeLayer);

    let termVal = ndotl * mix(0.62, 1.0, selfShad);
    let sssTerm = exp(-pow((termVal - 0.06) / 0.26, 2.0));
    let sssFill = smoothstep(-0.42, 0.28, termVal) * (1.0 - smoothstep(0.24, 0.72, termVal)) * 0.38;

    let sssBand = (sssTerm * 0.72 + sssFill) * skinMask * (1.0 - eyeLayer) * lineProtect * solidAlpha;
    let sssHue = select(vec3f(0.24, 0.115, 0.115), vec3f(0.22, 0.125, 0.155), isMoon);
    let sssLin = sssHue * sssBand * r.gndAmb.w * keyAtt * keyCastCol;

    var keySkinCol = r.keyCol.rgb;
    if (isMoon && faceLayer > 0.1) {
      keySkinCol *= mix(vec3f(1.0), vec3f(1.07, 1.00, 0.90), faceLayer * 0.70);
    }
    var totalIrrad = ambLin + keySkinCol * (diff * keyAtt) * keyCastCol + sssLin;

    // Live view vector (gently shifted by head yaw/pitch & pointer parallax for gem/pearl/eye optical shift)
    let V_live = normalize(vec3f(r.headState.x * 0.36 - r.volCfg.z * 3.2, -r.headState.y * 0.30 + r.volCfg.w * 2.8, 1.0));
    let V_base = vec3f(0.0, 0.0, 1.0);

    // Per-pixel jewelry sub-classification (generic across all characters: gem / pearl / antique gold)
    let cMax = max(baseRgb.r, max(baseRgb.g, baseRgb.b));
    let cMin = min(baseRgb.r, min(baseRgb.g, baseRgb.b));
    let sat = (cMax - cMin) / max(cMax, 0.001);
    let isCoolGem = smoothstep(0.18, 0.38, sat) * smoothstep(0.08, 0.20, cMax) *
                    max(smoothstep(0.84, 1.06, baseRgb.b / max(baseRgb.r, 0.02)),
                        smoothstep(1.02, 1.20, baseRgb.g / max(baseRgb.r, 0.02)));
    let redChroma = smoothstep(0.52, 0.72, sat) * smoothstep(1.45, 1.95, baseRgb.r / max(baseRgb.g, 0.02));
    let isRedGem = redChroma * smoothstep(1.40, 1.85, baseRgb.r / max(baseRgb.b, 0.02));
    let metalMask = smoothstep(0.60, 0.88, metalRaw) * (1.0 - skinMask) * (1.0 - eyeLayer) * solidAlpha;
    // All unhinted jewelry writes at least 0.72 metal per unit of accessory
    // coverage. Recover silver from the remaining coverage after MSAA resolve.
    var silver = 0.0;
    if (r.studioCfg.w > 0.5) {
      silver = max(0.0, accMask - metalRaw / 0.72);
      silver *= smoothstep(0.01, 0.05, silver);
    }
    let jewelry = accMask - silver;
    let studio = r.studioCfg.x > 0.5 && fxJewel > 0.01 && jewelry > 0.01;
    let legacyAcc = select(jewelry, 0.0, studio || singlePass);
    let wGem = legacyAcc * clamp(max(isCoolGem, isRedGem), 0.0, 1.0) * smoothstep(0.05, 0.14, luma) * solidAlpha * fxJewel;
    let pearlGate = smoothstep(0.54, 0.72, luma) * smoothstep(0.38, 0.20, sat);
    let wPearl = legacyAcc * (1.0 - clamp(max(isCoolGem, isRedGem), 0.0, 1.0)) * pearlGate * solidAlpha * fxJewel;
    let wGold = max(legacyAcc * (1.0 - clamp(max(isCoolGem, isRedGem), 0.0, 1.0)) * (1.0 - pearlGate) * smoothstep(0.08, 0.22, luma), select(metalMask * (1.0 - accMask), 0.0, studio || singlePass)) * solidAlpha * fxJewel;

    // Virtual crystalline facet normal for gemstones
    var N_facet = N_sharp;
    if (wGem > 0.01 && mode == CLASSIC) {
      let fCell = floor(uv * vec2f(aspect, 1.0) * 190.0 + N_sharp.xy * 6.5);
      let fh1 = vHash(fCell) - 0.5;
      let fh2 = vHash(fCell + vec2f(17.3, 9.1)) - 0.5;
      let quantN = floor(N_sharp.xy * 4.5 + 0.5) / 4.5;
      N_facet = normalize(mix(N_sharp, normalize(vec3f(quantN.x + fh1 * 0.28, quantN.y + fh2 * 0.28, max(0.55, N_sharp.z))), 0.62));
    }

    // Reconstruct 3D tangent frame for Kajiya-Kay hair and brushed antique gold
    var T_surf = vec3f(0.0, -1.0, 0.0);
    var B_surf = vec3f(1.0, 0.0, 0.0);
    if ((fxHairAniso > 0.01 && hairMask > 0.02) || wGold > 0.01) {
      let tRaw = vec3f(tang2.x, tang2.y, -(tang2.x * N_use.x + tang2.y * N_use.y) / max(abs(N_use.z), 0.22));
      let tProj = tRaw - N_use * dot(tRaw, N_use);
      let tL = length(tProj);
      T_surf = select(vec3f(0.0, -1.0, 0.0), tProj / tL, tL > 0.04);
      B_surf = normalize(cross(N_use, T_surf));
    }

    var lanSpecLin = vec3f(0.0);
    var lShad_save = 1.0;
    if (lanActive) {
      let Ll = Ll_save;
      let lAtt = lAtt_save;
      var lShad = 1.0;
      if (hasMaps) {
        lShad = mix(1.0, marchSelfShadow(uv, D, Ll, aspect), 0.82 * mix(mix(0.92, 0.74, matteW), 0.72, skinMask) * solidAlpha);
      }
      let lCastCol = lCast_save;
      lShad_save = lShad;

      let lNdotL = dot(N_use, Ll);
      let lCloth = smoothstep(-0.10 - matteW * 0.08, 0.74 + matteW * 0.08, lNdotL) * mix(mix(0.16, 0.28, matteW), 1.0, lShad);
      let lSkin = smoothstep(-0.10, 0.72, lNdotL) * mix(0.26, 1.0, lShad);
      let lEye = mix(0.62, 1.0, smoothstep(-0.10, 0.64, dot(nEye, Ll)) * mix(0.56, 1.0, lShad));
      let lDiff = mix(mix(lCloth, lSkin, skinMask), lEye, eyeLayer);
      let lSss = exp(-pow((lNdotL * mix(0.65, 1.0, lShad) - 0.06) / 0.24, 2.0)) * skinMask * (1.0 - eyeLayer) * lineProtect * solidAlpha;
      totalIrrad += r.lanternCol.rgb * (lDiff * lAtt) * lCastCol + vec3f(0.20, 0.095, 0.095) * lSss * lAtt * 0.55 * lCastCol;

      let Hl = normalize(Ll + V_base);
      let mMaskL = metalMask;
      if (fxJewel <= 0.01) {
        let spL = (pow(max(dot(N_sharp, Hl), 0.0), 48.0) * 1.40 + pow(max(dot(N_sharp, Hl), 0.0), 14.0) * 0.22) * mMaskL * lAtt * lShad * r.matCfg.x;
        lanSpecLin = mix(baseLin, r.lanternCol.rgb, 0.45) * spL;
      }
      if (!fabric && !singlePass && sheenVal > 0.08 && matteW < 0.45) {
        let hairSuppressL = select(1.0, 1.0 - hairMask, fxHairAniso > 0.01);
        let nonSkinL = (1.0 - skinMask) * (1.0 - eyeLayer) * (1.0 - mMaskL) * (1.0 - accMask) * solidAlpha * hairSuppressL;
        let sExpL = mix(10.0, 26.0, clamp(1.0 - roughVal, 0.0, 1.0));
        let shL = pow(max(dot(N_use, Hl), 0.0), sExpL) * smoothstep(-0.04, 0.48, lNdotL) * lShad * lAtt * sheenVal * (1.0 - matteW) * 0.14 * smoothstep(0.10, 0.48, luma);
        lanSpecLin += mix(baseLin, r.lanternCol.rgb, 0.45) * shL * nonSkinL;
      }
    }

    if (portrait && skinMask > 0.01) {
      var skinLight = ambLin * vec3f(1.16, 1.07, 1.01) + keySkinCol * keyAtt * keyCastCol * portraitLight(ndotl, selfShad, r.gndAmb.w);
      if (lanActive) {
        skinLight += r.lanternCol.rgb * lAtt_save * lCast_save * portraitLight(dot(N_use, Ll_save), lShad_save, r.gndAmb.w);
      }
      let bounce = vec3f(0.19, 0.15, 0.13) * ao * ambContact * (1.0 - 0.46 * contact);
      let response = skinLight * 0.80 + bounce;
      totalIrrad = mix(totalIrrad, response, skinMask * (1.0 - eyeLayer));
    }
    if (fabric && clothBase > 0.01) {
      let scatter = mix(0.23, 0.43, silkCloth);
      let response = mix(totalIrrad, vec3f(1.06, 1.01, 0.94) * mix(1.0, ao, 0.55) * ambContact, scatter);
      totalIrrad = mix(totalIrrad, response, clothBase);
    }
    if (singlePass) {
      // The source already contains diffuse shading. Preserve the directional
      // contrast of the incident light with a partially adapted white point.
      let irradiance = max(0.001, dot(totalIrrad, vec3f(0.2126, 0.7152, 0.0722)));
      let adapted = mix(vec3f(irradiance), totalIrrad, 0.27) * pow(irradiance, -0.32);
      totalIrrad = mix(totalIrrad, adapted, max(max(clothBase, hairMask), jewelry));
    }
    var litLin = baseLin * totalIrrad;

    if (wGem > 0.01) {
      let deepGemLin = pow(max(baseLin, vec3f(0.003)), vec3f(1.56)) * (ambLin * 0.65 + r.keyCol.rgb * (diff * keyAtt) * 1.05);
      litLin = mix(litLin, deepGemLin, wGem * 0.78);
    }
    if (wGold > 0.01) {
      litLin = mix(litLin, litLin * 0.60, wGold * 0.62);
    }
    if (wPearl > 0.01) {
      let pearlLum = dot(litLin, vec3f(0.28, 0.56, 0.16));
      let coolNacreBase = vec3f(pearlLum) * vec3f(0.93, 0.98, 1.09);
      litLin = mix(litLin, coolNacreBase, wPearl * 0.50);
    }

    if (fxEye > 0.01 && eyeLayer > 0.05) {
      let lidTint = select(vec3f(0.56, 0.52, 0.68), vec3f(0.46, 0.50, 0.70), bgMode >= 2.5);
      // Trace the moving upper aperture before adding corneal highlights.
      var lid = lidShadow(uv, L_key, aspect, zoomScale);
      if (lanActive) {
        let lampLid = lidShadow(uv, Ll_save, aspect, zoomScale);
        lid = mix(lid, lampLid, lampShare);
      }
      let occlusion = 0.54 * lidOcc + 0.58 * lid * eyeLayer * fxEye;
      litLin *= mix(vec3f(1.0), lidTint, min(0.84, occlusion));
    }
    if (depthEyes && hasEyeDome && irisMask > 0.02 && eyeGate > 0.0) {
      let V = normalize(vec3f(r.irisLens.xy * vec2f(1.0, -1.0), 1.0));
      let p = eyeLocal * vec2f(1.0, -1.0);
      let N = normalize(vec3f(p * vec2f(0.95, 1.16), sqrt(max(0.14, 1.0 - dot(p, p)))));
      let pigment = baseLin / max(0.075, max(baseLin.r, max(baseLin.g, baseLin.b)));
      let coverage = smoothstep(0.12, 0.94, irisMask) * eyeGate * (1.0 - lidOcc) * min(1.0, fxEye);
      let wall = p + V.xy * (0.20 * eyeGate);
      var shine = crystalEyeLight(wall, N, V, L_key, r.keyCol.rgb, pigment) * keyAtt;
      if (lanActive) {
        shine += crystalEyeLight(wall, N, V, Ll_save, r.lanternCol.rgb, pigment) * lAtt_save;
      }
      let env = studioReflection(reflect(-V, N), 0.14, L_key, rimColor);
      let NoV = clamp(dot(N, V), 0.0, 1.0);
      let F = schlickFresnel(vec3f(0.0255), NoV) * smoothstep(0.23, 0.58, NoV) * (1.0 - smoothstep(0.42, 0.64, dot(p, p)));
      litLin += (shine + F * env - 0.12 * litLin) * coverage;
    }
    if (!depthEyes && fxEye > 0.01 && eyeLayer > 0.05) {
      let pE = select(vec2f(0.0, 0.45), eyeLocal, hasEyeDome);
      let rE = length(pE);
      let outDir = select(vec2f(0.0, 1.0), pE / max(rE, 0.001), rE > 0.05);
      let nCornea = normalize(vec3f(pE.x * 0.78, -pE.y * 0.78, sqrt(max(0.28, 1.0 - min(rE * rE, 0.92) * 0.58))));
      let irisRing = irisMask * smoothstep(0.10, 0.42, luma) * smoothstep(0.90, 0.58, luma) * smoothstep(0.16, 0.74, rE) * smoothstep(1.12, 0.84, rE);
      let openGate = smoothstep(0.18, 0.52, r.headState.w) * (1.0 - lidOcc * 0.72)
                   * select(0.31, 1.0, mode == CLASSIC);

      let cDirK = normalize(vec2f(-L_key.x, L_key.y) + vec2f(0.0, 0.30));
      let caustK = pow(clamp(dot(outDir, cDirK), 0.0, 1.0), 2.1) * irisRing * openGate * keyAtt;
      let irisGlowCol = pow(max(baseLin, vec3f(0.06, 0.09, 0.20)), vec3f(0.76)) * mix(vec3f(0.92, 0.98, 1.22), r.keyCol.rgb, 0.36);
      litLin += irisGlowCol * caustK * 1.65 * fxEye;

      let hEyeK = normalize(L_key + V_live);
      let catchK = (pow(max(dot(nCornea, hEyeK), 0.0), 105.0) * 1.55 + pow(max(dot(nCornea, hEyeK), 0.0), 26.0) * 0.24) * irisMask * openGate * keyAtt * fxEye;
      let catchColK = mix(vec3f(1.0, 0.99, 1.0), r.keyCol.rgb, 0.32) * catchK;
      litLin += catchColK;
      if (fxBloom > 0.01) {
        bloomEmit += max(catchColK - vec3f(0.50), vec3f(0.0)) * 0.42;
      }

      if (lowerTear > 0.05) {
        let tearGlint = lowerTear * smoothstep(-0.15, 0.55, dot(nCornea, L_key)) * openGate * keyAtt * 0.42;
        litLin += mix(vec3f(0.92, 0.96, 1.05), r.keyCol.rgb, 0.35) * tearGlint;
      }

      if (lanActive) {
        let cDirL = normalize(vec2f(-Ll_save.x, Ll_save.y) + vec2f(0.0, 0.24));
        let caustL = pow(clamp(dot(outDir, cDirL), 0.0, 1.0), 2.0) * irisRing * openGate * lAtt_save;
        litLin += pow(max(baseLin, vec3f(0.06, 0.09, 0.20)), vec3f(0.76)) * mix(vec3f(1.0), r.lanternCol.rgb, 0.62) * caustL * 1.45 * fxEye;
        let hEyeL = normalize(Ll_save + V_live);
        let catchL = (pow(max(dot(nCornea, hEyeL), 0.0), 125.0) * 1.35 + pow(max(dot(nCornea, hEyeL), 0.0), 32.0) * 0.22) * irisMask * openGate * lAtt_save * fxEye;
        let catchColL = mix(vec3f(1.0), r.lanternCol.rgb, 0.42) * catchL;
        litLin += catchColL;
        if (fxBloom > 0.01) {
          bloomEmit += max(catchColL - vec3f(0.50), vec3f(0.0)) * 0.52;
        }
        if (lowerTear > 0.05) {
          litLin += mix(vec3f(0.96, 0.98, 1.04), r.lanternCol.rgb, 0.50) * lowerTear * openGate * lAtt_save * 0.50;
        }
      }
    }

    let nonSkin = (1.0 - skinMask) * (1.0 - eyeLayer) * (1.0 - metalMask) * (1.0 - accMask) * solidAlpha;
    let H = normalize(L_key + V_base);
    let ndoth = max(dot(N_sharp, H), 0.0);

    var specLin = lanSpecLin;

    let glass = max(isCoolGem, redChroma);
    // The accessory floor (0.72) alone is not evidence for overriding nacre.
    let metalPart = (1.0 - glass) * max(1.0 - flowCurv, smoothstep(0.74, 0.95, metalRaw));
    let mapped = metalMask * (1.0 - accMask) * (1.0 - hairMask) * (1.0 - glass);
    let conductor = silver + metalPart * jewelry + mapped;
    if (singlePass && conductor > 0.01 && fxJewel > 0.01) {
      let coverage = min(1.0, conductor * fxJewel) * solidAlpha;
      let cool = silver / conductor;
      let N = conductorNormal(uv, N_sharp, metalSlope, (0.82 * dpiK) / dimsPost);
      let axis = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(N.y) > 0.98);
      let T = normalize(axis - N * dot(axis, N));
      let tint = baseLin / max(0.04, max(baseLin.r, max(baseLin.g, baseLin.b)));
      let f0 = mix(mix(vec3f(0.92), tint, 0.52), vec3f(0.88, 0.94, 0.99), cool);
      let env = conductorProbe(N, V_live, L_key, f0, cool);
      var direct = conductorLight(N, V_live, L_key, T, f0) * r.keyCol.rgb * keyAtt * selfShad;
      if (lanActive) {
        direct += conductorLight(N, V_live, Ll_save, T, f0) * r.lanternCol.rgb * lAtt_save * lShad_save;
      }
      let level = smoothstep(0.13, 0.59, luma);
      let diffuse = mix(litLin, vec3f(dot(litLin, vec3f(0.28, 0.56, 0.16))) * f0, cool);
      litLin = mix(litLin, diffuse * 0.29, coverage);
      let shine = (env + direct * r.matCfg.x) * coverage * level;
      specLin += shine;
      bloomEmit += max(shine - vec3f(0.90), vec3f(0.0)) * 0.08;
    } else if (!singlePass && silver > 0.01 && fxJewel > 0.01) {
      let coverage = silver * solidAlpha * min(1.0, fxJewel);
      let level = smoothstep(0.10, 0.82, luma);
      let env = studioReflection(reflect(-V_live, N_sharp), 0.22, L_key, rimColor);
      var highlight = ggxIso(N_sharp, V_live, L_key, 0.24) * keyAtt * selfShad;
      if (lanActive) {
        highlight += ggxIso(N_sharp, V_live, Ll_save, 0.24) * lAtt_save * lShad_save;
      }
      let neutral = vec3f(0.89, 0.95, 1.0);
      let lum = dot(litLin, vec3f(0.28, 0.56, 0.16));
      litLin = mix(litLin, neutral * lum, coverage * 0.72);
      let reflection = mix(env, vec3f(dot(env, vec3f(0.28, 0.56, 0.16))), 0.65);
      specLin += neutral * (reflection * 0.56 + highlight / (1.8 + highlight)) * level * coverage;
    }

    let dielectric = jewelry * (1.0 - metalPart);
    if (singlePass && dielectric > 0.01 && fxJewel > 0.01) {
      // Retain saturated reds through magenta, including the gap between the legacy gates.
      let gem = glass / (1.0 - metalPart);
      let N = N_sharp;
      let cosV = clamp(dot(N, V_live), 0.0, 1.0);
      let rough = mix(0.42, 0.17, gem);
      let env = studioReflection(reflect(-V_live, N), rough, L_key, rimColor);
      let f0 = vec3f(0.043);
      let reflection = env * schlickFresnel(f0, cosV) * smoothstep(0.08, 0.68, luma);
      var direct = paintedJewel(N, V_live, L_key, baseLin, f0, rough, gem) * r.keyCol.rgb * keyCastCol * keyAtt * selfShad;
      if (lanActive) {
        direct += paintedJewel(N, V_live, Ll_save, baseLin, f0, rough, gem) * r.lanternCol.rgb * lCast_save * lAtt_save * lShad_save;
      }
      specLin += (reflection + direct) * dielectric * solidAlpha * fxJewel;
    } else if (studio) {
      let gem = max(isCoolGem, isRedGem);
      let pearl = (1.0 - gem) * flowCurv;
      let weights = vec3f(1.0 - gem - pearl, pearl, gem);
      let coverage = jewelry * solidAlpha * fxJewel;
      let N = N_sharp;
      let ndv = clamp(dot(N, V_live), 0.04, 1.0);
      let rough = dot(weights, vec3f(0.26, 0.41, 0.08));
      let f0 = weights.x * vec3f(1.0, 0.68, 0.28) + vec3f(pearl * 0.04 + gem * 0.09);
      let env = studioReflection(reflect(-V_live, N), rough, L_key, rimColor);
      let paintedMetal = smoothstep(0.10, 0.86, luma);
      let reflected = env * schlickFresnel(f0, ndv) * mix(0.16 + 0.80 * paintedMetal, 0.92, gem);
      var direct = studioLight(N, V_live, L_key, weights, baseLin) * r.keyCol.rgb * keyCastCol * keyAtt * selfShad;
      if (lanActive) {
        direct += studioLight(N, V_live, Ll_save, weights, baseLin) * r.lanternCol.rgb * lCast_save * lAtt_save * lShad_save;
      }
      let gemHueS = clamp(baseLin / max(max(baseLin.r, max(baseLin.g, baseLin.b)), 0.04), vec3f(0.04), vec3f(1.0));
      let gemBeer = exp(-(vec3f(1.0) - gemHueS) * (1.85 - ndv * 0.72));
      let gemOpp = smoothstep(-0.10, 0.78, dot(N.xy, -L_key.xy) + 0.12);
      let gemClearCenter = mix(vec3f(0.56, 0.76, 1.12), vec3f(0.32, 0.48, 0.82), smoothstep(0.45, 0.92, ndv) * (1.0 - gemOpp * 0.65));
      let gemCaustic = gemBeer * vec3f(0.42, 0.98, 1.56) * gemOpp * gemOpp * (0.28 + 0.45 * smoothstep(0.08, 0.65, luma)) * (0.45 + 0.55 * keyAtt) * gem;
      let body = litLin * mix(vec3f(dot(weights, vec3f(0.80, 0.96, 1.0))), gemClearCenter, gem) + gemCaustic;
      litLin = mix(litLin, body, min(1.0, coverage));
      specLin += (reflected + direct / (1.0 + direct * 0.44)) * coverage;
    }

    if (!singlePass && fxJewel > 0.01 && hasMaps) {
      let R_sharp = reflect(-V_live, N_sharp);
      let ndvS = clamp(dot(N_sharp, V_live), 0.04, 1.0);
      if (wGold > 0.01) {
        let envGold = sampleEnvIBL(R_sharp, 0.20, bgMode, L_key, r.keyCol.rgb, rimColor);
        let fGold = schlickFresnel(vec3f(1.0, 0.78, 0.34), ndvS);
        specLin += envGold * fGold * wGold * 0.58 * r.matCfg.x;
      }
      if (wGem > 0.01) {
        let R_facet = reflect(-V_live, N_facet);
        let envGem = sampleEnvIBL(R_facet, 0.06, bgMode, L_key, r.keyCol.rgb, rimColor);
        let fGem = schlickFresnel(vec3f(0.08), clamp(dot(N_facet, V_live), 0.04, 1.0));
        specLin += envGem * fGem * wGem * 0.52;
      }
      if (wPearl > 0.01) {
        let envPearl = sampleEnvIBL(R_sharp, 0.24, bgMode, L_key, r.keyCol.rgb, rimColor);
        let envPearlCool = mix(envPearl, vec3f(dot(envPearl, vec3f(0.28, 0.56, 0.16))) * vec3f(0.92, 0.98, 1.12), 0.58);
        let fPearl = schlickFresnel(vec3f(0.05), ndvS);
        specLin += envPearlCool * fPearl * wPearl * 0.46;
      }
    }
    if (!depthEyes && fxEye > 0.01 && eyeLayer > 0.05 && hasEyeDome) {
      let rE2 = min(dot(eyeLocal, eyeLocal), 0.92);
      let nCorneaIbl = normalize(vec3f(eyeLocal.x * 0.78, -eyeLocal.y * 0.78, sqrt(max(0.28, 1.0 - rE2 * 0.58))));
      let R_eye = reflect(-V_live, nCorneaIbl);
      let envEye = sampleEnvIBL(R_eye, 0.04, bgMode, L_key, r.keyCol.rgb, rimColor);
      let fEye = schlickFresnel(vec3f(0.05), clamp(dot(nCorneaIbl, V_live), 0.05, 1.0));
      let openGateIbl = smoothstep(0.18, 0.52, r.headState.w) * (1.0 - lidOcc * 0.72);
      specLin += envEye * fEye * irisMask * openGateIbl * 0.78 * fxEye;
    }

    // Shader 1: Jewelry (Sapphire/Gem Refraction & Dispersion + Antique Brushed Gold Aniso GGX + Pearlescent Nacre)
    if (fxJewel > 0.01) {
      var gemPhysPeak = 0.0;
      var goldPhysPeak = 0.0;
      if (wGem > 0.01) {
        let gK = evalGemLight(baseLin, N_sharp, N_facet, V_live, L_key, r.keyCol.rgb, keyAtt, selfShad);
        specLin += gK.addLin * wGem;
        gemPhysPeak = max(gemPhysPeak, max(gK.addLin.r, max(gK.addLin.g, gK.addLin.b)));
        if (fxBloom > 0.01) { bloomEmit += gK.bloomLin * wGem; }
        if (lanActive) {
          let gL = evalGemLight(baseLin, N_sharp, N_facet, V_live, Ll_save, r.lanternCol.rgb, lAtt_save, lShad_save);
          specLin += gL.addLin * wGem;
          gemPhysPeak = max(gemPhysPeak, max(gL.addLin.r, max(gL.addLin.g, gL.addLin.b)));
          if (fxBloom > 0.01) { bloomEmit += gL.bloomLin * wGem; }
        }
      }
      if (wGold > 0.01) {
        let mK = evalGoldLight(baseLin, N_sharp, T_surf, B_surf, V_live, L_key, r.keyCol.rgb, keyAtt, selfShad, r.matCfg.x);
        specLin += mK.addLin * wGold;
        goldPhysPeak = max(goldPhysPeak, max(mK.addLin.r, max(mK.addLin.g, mK.addLin.b)));
        if (fxBloom > 0.01) { bloomEmit += mK.bloomLin * wGold; }
        if (lanActive) {
          let mL = evalGoldLight(baseLin, N_sharp, T_surf, B_surf, V_live, Ll_save, r.lanternCol.rgb, lAtt_save, lShad_save, r.matCfg.x);
          specLin += mL.addLin * wGold;
          goldPhysPeak = max(goldPhysPeak, max(mL.addLin.r, max(mL.addLin.g, mL.addLin.b)));
          if (fxBloom > 0.01) { bloomEmit += mL.bloomLin * wGold; }
        }
      }
      if (wPearl > 0.01) {
        let pK = evalPearlLight(baseLin, N_sharp, V_live, L_key, r.keyCol.rgb, keyAtt, selfShad);
        specLin += pK.addLin * wPearl;
        if (fxBloom > 0.01) { bloomEmit += pK.bloomLin * wPearl; }
        if (lanActive) {
          let pL = evalPearlLight(baseLin, N_sharp, V_live, Ll_save, r.lanternCol.rgb, lAtt_save, lShad_save);
          specLin += pL.addLin * wPearl;
          if (fxBloom > 0.01) { bloomEmit += pL.bloomLin * wPearl; }
        }
      }
      let anyJewel = max(wGem, max(wGold, wPearl));
      if (anyJewel > 0.05 && mode == CLASSIC) {
        let microCell = floor(uv * vec2f(aspect, 1.0) * 44.0);
        let pHash = vHash(microCell);
        let pHashB = vHash(microCell + vec2f(17.3, 9.7));
        let nMicro = normalize(N_sharp + vec3f((pHash - 0.5) * 0.72, (pHashB - 0.5) * 0.72, 0.25));
        let H_kLive = normalize(L_key + V_live);
        let alignK = pow(max(dot(nMicro, H_kLive), 0.0), 42.0) * keyAtt * mix(0.30, 1.0, selfShad);
        var alignL = 0.0;
        if (lanActive) {
          let H_lLive = normalize(Ll_save + V_live);
          alignL = pow(max(dot(nMicro, H_lLive), 0.0), 36.0) * lAtt_save * mix(0.30, 1.0, lShad_save) * 1.45;
        }
        let angSweep = r.headState.x * 16.0 + r.headState.y * 12.0 + r.headState.z * 20.0 + L_key.x * 11.0 + L_key.y * 9.0 + r.lanternPos.x * 18.0 + r.lanternPos.y * 14.0;
        let angleWave = pow(max(0.0, sin(angSweep + tSec * (0.95 + 0.45 * pHashB) + pHash * 6.283)), 9.0);
        let physFlash = clamp(max(alignK, alignL) * 1.55 + angleWave * (0.55 + 0.85 * max(alignK, alignL)), 0.0, 2.0);
        let litAtt = clamp(keyAtt + lAtt_save * 0.9, 0.35, 1.80);
        if (wGem > 0.05) {
          let gemFacet = smoothstep(0.42, 0.88, cMax) * smoothstep(0.10, 0.46, sat);
          let physBoost = smoothstep(0.55, 1.65, gemPhysPeak);
          let gSpark = physFlash * max(gemFacet, physBoost * 0.85) * wGem * litAtt;
          let gCol = mix(vec3f(0.65, 0.88, 1.48), vec3f(1.0, 0.99, 0.97), 0.45);
          specLin += gCol * gSpark * 0.55;
          bloomEmit += gCol * gSpark * 0.34;
          starEmit += gSpark * 4.4;
        }
        if (wGold > 0.12) {
          let goldWave = pow(max(0.0, sin(angSweep * 0.88 + tSec * (0.85 + 0.42 * pHash) + pHashB * 6.283)), 11.0);
          let goldFlash = clamp(max(alignK, alignL) * 1.45 + goldWave * (0.42 + 0.85 * max(alignK, alignL)), 0.0, 1.85);
          let goldFacet = smoothstep(0.56, 0.92, luma) * smoothstep(0.14, 0.42, sat);
          let goldBoost = smoothstep(0.70, 1.85, goldPhysPeak);
          let mSpark = goldFlash * max(goldFacet, goldBoost * 0.80) * wGold * litAtt;
          let mCol = vec3f(1.30, 1.04, 0.58);
          specLin += mCol * mSpark * 0.72;
          bloomEmit += mCol * mSpark * 0.34;
          starEmit += mSpark * 3.4;
        }
        if (wPearl > 0.15) {
          let pearlWave = pow(max(0.0, sin(angSweep * 0.78 + tSec * (0.75 + 0.35 * pHashB) + pHash * 6.283)), 12.0);
          let pearlFlash = clamp(max(alignK, alignL) * 1.10 + pearlWave * 0.55, 0.0, 1.40);
          let pearlApex = smoothstep(0.76, 0.97, luma);
          let pSpark = pearlApex * pearlFlash * wPearl * litAtt;
          let pCol = vec3f(0.95, 1.00, 1.14);
          specLin += pCol * pSpark * 0.48;
          starEmit += pSpark * 1.65;
        }
      }
    } else if (metalMask > 0.01) {
      let mSpec = (pow(ndoth, 52.0) * 1.65 + pow(ndoth, 14.0) * 0.28) * metalMask * selfShad * keyAtt * r.matCfg.x;
      specLin += mix(baseLin, r.keyCol.rgb, 0.45) * mSpec;
    }

    if (fxHairAniso > 0.01 && hairMask > 0.02 && (hasMaps || singlePass)) {
      if (fiber > 0.5) {
        let coverage = hairMask * solidAlpha * (1.0 - accMask);
        let strength = r.matCfg.y * fxHairAniso;
        var detail = 0.0;
        if (fiber > 1.5) {
          // Sample across the strand, in screen coordinates, to preserve the dark ink between locks.
          let offset = vec2f(-tang2.y, -tang2.x) * (2.6 * dpiK) / dimsPost;
          let s0 = textureSampleLevel(uSceneColor, rSampler, uv - offset, 0.0);
          let s1 = textureSampleLevel(uSceneColor, rSampler, uv + offset, 0.0);
          let areaLum = dot((s0.rgb + s1.rgb) / max(0.02, s0.a + s1.a), vec3f(0.299, 0.587, 0.114));
          detail = clamp((luma - areaLum) * 6.0, -0.5, 0.5);
        }
        let strand = smoothstep(0.105, 0.38, luma + detail * 0.28);
        let shift = 0.078 + 0.12 * (flowCurv - 0.5) + detail * 0.10;
        let keyVis = smoothstep(-0.04, 0.55, ndotl) * selfShad * keyAtt;
        var gloss = r.keyCol.rgb * keyVis * keyCastCol * fiberResponse(T_surf, N_use, V_live, L_key, fiber, shift, strand);
        if (lanActive) {
          let lampVis = smoothstep(-0.04, 0.55, dot(N_use, Ll_save)) * lShad_save * lAtt_save;
          gloss += r.lanternCol.rgb * lampVis * lCast_save * fiberResponse(T_surf, N_use, V_live, Ll_save, fiber, shift, strand);
        }
        let tint = mix(baseLin, vec3f(dot(baseLin, vec3f(0.299, 0.587, 0.114))), 0.25);
        // Leave headroom where the illustration already has a bright painted highlight.
        let headroom = 1.0 - 0.85 * smoothstep(0.34, 0.73, luma);
        let energy = (1.0 - exp(-gloss * strength * 1.75)) * headroom;
        if (fiber < 1.5) {
          litLin *= 1.0 - 0.28 * coverage * smoothstep(0.18, 0.70, luma);
          specLin += tint * energy * coverage;
        } else if (fiber < 2.5) {
          let comb = clamp(0.61 + 1.05 * detail, 0.12, 1.0);
          specLin += (tint * 1.55 + vec3f(0.068, 0.063, 0.075)) * energy * comb * coverage;
        } else {
          let band = smoothstep(0.22, 0.32, ndotl * selfShad);
          litLin *= mix(vec3f(1.0), mix(vec3f(0.68, 0.70, 0.91), vec3f(0.89, 0.86, 0.93), band), coverage);
          specLin += (tint + vec3f(0.111, 0.097, 0.141)) * energy * coverage;
        }
      } else if (singlePass) {
        let coverage = hairMask * (1.0 - accMask) * solidAlpha * fxHairAniso * r.matCfg.y;
        let guard = 1.0 - smoothstep(0.72, 0.97, luma);
        let gloss = mix(0.15, 0.50, smoothstep(0.10, 0.56, luma));
        let shift = (luma - 0.25) * 0.22 + (flowCurv - 0.5) * 0.16;
        var shine = strandLight(T_surf, N_use, V_live, L_key, r.keyCol.rgb, baseLin, shift, gloss) * keyAtt * selfShad * keyCastCol;
        if (lanActive) {
          shine += strandLight(T_surf, N_use, V_live, Ll_save, r.lanternCol.rgb, baseLin, shift, gloss) * lAtt_save * lShad_save * lCast_save;
        }
        let edge = pow(1.0 - clamp(dot(N_use, V_live), 0.0, 1.0), 2.0);
        let rim = edge * smoothstep(0.0, 0.68, dot(N_use, L_rim)) * r.rimDir.w * rimColor;
        specLin += (shine + rim * (0.09 + baseLin)) * coverage * guard;
      } else {
        let strandFreq = 46.0 / clamp(zoomScale, 0.7, 3.2);
        let strandCoord = dot(uv * vec2f(aspect, 1.0), B_surf.xy) * strandFreq;
        let strandN0 = vNoise(vec2f(strandCoord, dot(uv * vec2f(aspect, 1.0), T_surf.xy) * (strandFreq * 0.18))) - 0.5;
        let strandN = select(0.0,strandN0,mode == CLASSIC);
        let shiftBase = (luma - 0.20) * 0.22 + strandN * 0.12 + (flowCurv - 0.5) * 0.16;
        let T1 = normalize(T_surf + N_use * (-0.08 + shiftBase * 0.72));
        let T2 = normalize(T_surf + N_use * (0.16 + shiftBase * 0.92));
        let Hk = normalize(L_key + V_live);
        let kk1K = kajiyaKay(T1, Hk, 108.0);
        let kk2K = kajiyaKay(T2, Hk, 54.0);
        let scalpGuard = 1.0 - smoothstep(0.36, 0.62, luma);
        let hairVisK = smoothstep(-0.04, 0.50, ndotl) * mix(0.20, 1.0, selfShad) * keyAtt * hairMask * solidAlpha * r.matCfg.y * fxHairAniso * scalpGuard;
        let gloss = 0.05 + 0.29 * smoothstep(0.08, 0.52, luma);
        let hairPrimaryCol = mix(vec3f(1.0), r.keyCol.rgb, 0.44) * gloss;
        let hairSecCol = baseLin * mix(vec3f(1.0), r.keyCol.rgb, 0.32);
        let R_hair = reflect(-V_live, N_use);
        let hairIbl = sampleEnvIBL(R_hair, 0.34, bgMode, L_key, r.keyCol.rgb, rimColor) * pow(1.0 - clamp(dot(N_use, V_live), 0.0, 1.0), 2.4) * 0.22 * hairSecCol;
        let hairLobeK = (hairPrimaryCol * kk1K * 0.56 + hairSecCol * kk2K * 0.26) * hairVisK + hairIbl * hairMask * solidAlpha * scalpGuard * fxHairAniso;
        specLin += hairLobeK;
        if (fxBloom > 0.01) {
          bloomEmit += max(hairPrimaryCol * kk1K * 0.56 * hairVisK - vec3f(0.64), vec3f(0.0)) * 0.22;
        }
        if (lanActive) {
          let Hl = normalize(Ll_save + V_live);
          let kk1L = kajiyaKay(T1, Hl, 112.0);
          let kk2L = kajiyaKay(T2, Hl, 54.0);
          let hairVisL = smoothstep(-0.16, 0.44, dot(N_use, Ll_save)) * mix(0.28, 1.0, lShad_save) * lAtt_save * hairMask * solidAlpha * r.matCfg.y * fxHairAniso * scalpGuard;
          let hairLobeL = (mix(vec3f(1.0), r.lanternCol.rgb, 0.44) * gloss * kk1L * 0.54 +
                           baseLin * mix(vec3f(1.0), r.lanternCol.rgb, 0.32) * kk2L * 0.26) * hairVisL;
          specLin += hairLobeL;
        }
      }
    }

    let hairSuppress = select(1.0, 1.0 - hairMask, fxHairAniso > 0.01);
    if (!singlePass && !fabric && nonSkin * hairSuppress > 0.05 && sheenVal > 0.02) {
      let ndothSmooth = max(dot(N_use, H), 0.0);
      let smoothF = clamp(1.0 - roughVal, 0.0, 1.0);
      let specExp = mix(8.0, 26.0, smoothF);
      let hairSheen = pow(ndothSmooth, specExp) * smoothstep(-0.04, 0.48, ndotl) * selfShad * keyAtt * r.matCfg.y * 0.15 * sheenVal * (1.0 - matteW * 0.98) * smoothstep(0.10, 0.48, luma);
      let velvetSheen = pow(1.0 - clamp(N_use.z, 0.0, 1.0), 2.8) * smoothstep(-0.18, 0.52, ndotl) * selfShad * keyAtt * 0.10 * sheenVal * (1.0 - matteW) * smoothstep(0.40, 0.08, luma);
      specLin += mix(baseLin, r.keyCol.rgb, 0.45) * (hairSheen + velvetSheen) * nonSkin * hairSuppress;
    }

    if (fxImpasto > 0.01 && (fabric || singlePass) && clothBase > 0.01) {
      var shine = fabricLight(N_use, L_key, V_base, baseLin, knitCloth, silkCloth) * r.keyCol.rgb * keyCastCol * keyAtt * selfShad;
      if (lanActive) {
        shine += fabricLight(N_use, Ll_save, V_base, baseLin, knitCloth, silkCloth) * r.lanternCol.rgb * lCast_save * lAtt_save * lShad_save;
      }
      specLin += shine * fxImpasto;
    } else if (!singlePass && fxImpasto > 0.01) {
      let ndvCloth = clamp(dot(N_use, V_live), 0.04, 1.0);
      if (knitCloth > 0.05) {
        let H_k = normalize(L_key + V_live);
        let charlieK = evalCharlieSheen(0.76, max(dot(N_use, H_k), 0.0));
        let grazeWool = pow(1.0 - ndvCloth, 2.2) * (0.45 + 0.55 * charlieK);
        let lightGateK = smoothstep(-0.26, 0.58, ndotl) * mix(0.36, 1.0, selfShad) * keyAtt;
        let isDarkTwill = 1.0 - smoothstep(0.18, 0.40, luma);
        let woolTint = mix(mix(baseLin * 1.32, r.keyCol.rgb * baseLin * 1.48, 0.45), baseLin * vec3f(1.25, 1.32, 1.55) + vec3f(0.02, 0.025, 0.045), isDarkTwill);
        litLin += woolTint * grazeWool * lightGateK * knitCloth * mix(0.42, 0.24, isDarkTwill) * fxImpasto * lineProtect;
        if (lanActive) {
          let H_l = normalize(Ll_save + V_live);
          let charlieL = evalCharlieSheen(0.76, max(dot(N_use, H_l), 0.0));
          let grazeL = pow(1.0 - ndvCloth, 2.2) * (0.45 + 0.55 * charlieL) * smoothstep(-0.26, 0.58, dot(N_use, Ll_save)) * mix(0.36, 1.0, lShad_save) * lAtt_save;
          litLin += woolTint * r.lanternCol.rgb * grazeL * knitCloth * 0.34 * fxImpasto * lineProtect;
        }
      }
      if (silkCloth > 0.05) {
        let slope = dot(N_use.xy, N_use.xy);
        let silkT = select(vec3f(1.0, 0.0, 0.0),
            vec3f(-N_use.y, N_use.x, 0.0) * inverseSqrt(max(slope, 1e-12)), slope > 1e-12);
        let warp = 0.16;
        let weft = 0.42;
        let weight = smoothstep(0.0, warp * warp, slope);
        let widthT = mix(sqrt(warp * weft), warp, weight);
        let widthB = warp * weft / widthT;
        let silkB = normalize(cross(N_use, silkT));
        let silkSpec = ggxAniso(N_use, V_live, L_key, silkT, silkB, widthT, widthB) * smoothstep(-0.08, 0.52, ndotl) * mix(0.36, 1.0, selfShad) * keyAtt;
        let silkIrid = mix(vec3f(0.96, 0.98, 1.04), evalIridescence(ndvCloth, 465.0) * vec3f(0.92, 0.99, 1.14), 0.24);
        let silkFres = schlickFresnel(vec3f(0.045), ndvCloth);
        let R_silk = reflect(-V_live, N_use);
        let envSilk = sampleEnvIBL(R_silk, 0.28, bgMode, L_key, r.keyCol.rgb, rimColor);
        let envSilkCool = mix(envSilk, vec3f(dot(envSilk, vec3f(0.28, 0.56, 0.16))) * vec3f(0.96, 0.99, 1.06), 0.42);
        let silkRim = pow(1.0 - ndvCloth, 2.0) * smoothstep(-0.12, 0.55, ndotl) * keyAtt * 0.42;
        let darkSilkW = smoothstep(0.08, 0.46, luma);
        let silkWhiteMix = mix(0.08, 0.36, darkSilkW);
        specLin += (mix(baseLin, mix(vec3f(0.98, 0.99, 1.04), r.keyCol.rgb, 0.55), silkWhiteMix) * (silkSpec * mix(0.24, 0.56, darkSilkW) + silkRim * mix(0.35, 1.0, darkSilkW)) + envSilkCool * silkFres * mix(0.16, 0.36, darkSilkW)) * silkIrid * silkCloth * fxImpasto;
        if (lanActive) {
          let silkSpecL = ggxAniso(N_use, V_live, Ll_save, silkT, silkB, widthT, widthB) * smoothstep(-0.08, 0.52, dot(N_use, Ll_save)) * mix(0.36, 1.0, lShad_save) * lAtt_save;
          specLin += mix(baseLin, mix(vec3f(0.98, 0.99, 1.04), r.lanternCol.rgb, 0.62), mix(0.08, 0.38, darkSilkW)) * silkSpecL * mix(0.22, 0.52, darkSilkW) * silkIrid * silkCloth * fxImpasto;
        }
      }
    }

    let lampMix = select(0.0, clamp(lAtt_save * 1.35,0.0,0.93),lanActive);
    if (mode == OPTICS && fxOn) {
      let key = normalize(mix(L_key,Ll_save,lampMix) + vec3f(0.0,0.0,0.01));
      let halfway = normalize(key+V_live);
      let power = mix(keyAtt,lAtt_save,lampMix);
      let visibleLight = mix(keyCastCol, lCast_save, lampMix);
      let nl = dot(N_use,key);
      let nh = clamp(dot(N_use,halfway),0.0,1.0);
      let facing = clamp(dot(N_use,V_live),0.0,1.0);
      let soft = smoothstep(-0.42,0.60,nl);
      let visible = soft * lineProtect * power * select(0.62, 1.0, hasMaps);
      let shadeTint = mix(vec3f(0.73,0.85,1.0),vec3f(1.0,0.85,0.69),soft);
      if (skinLayer > 0.02 && eyeLayer < 0.95) {
        let transmission = exp(-abs(nl+0.08)*3.5) + 0.67 * pow(1.0-facing,1.4);
        let warmth = vec3f(0.21,0.074,0.045)*transmission*power*(1.0-0.44*luma);
        let wrap = mix(vec3f(0.082,0.096,0.129),vec3f(0.040,0.028,0.027),soft);
        let silk = pow(nh,32.0)*vec3f(0.052,0.036,0.032)*(1.0-0.55*luma);
        litLin += (baseLin*(warmth+wrap)+silk*power) * visibleLight * skinLayer*(1.0-eyeLayer)*lineProtect;
      }
      if (!singlePass && clothBase > 0.01) {
        let pile = 1.0 - smoothstep(0.24, 0.54, luma);
        let fuzz = pow(1.0 - facing, 1.45) * (0.38 + 0.62 * soft) * power;
        let darkCloth = smoothstep(0.08, 0.46, luma);
        let velvetTint = mix(vec3f(0.075, 0.082, 0.145), baseLin * 1.15 + vec3f(0.03), 0.50);
        let velvet = velvetTint * fuzz * (0.42 + 0.78 * pile);
        let nap = evalCharlieSheen(0.65, nh) * (1.0 - facing) * soft;
        let axis = normalize(vec3f(max(0.2, N_use.z), 0.0, -N_use.x));
        let satin = ggxAniso(N_use, V_live, key, axis, normalize(cross(N_use, axis)), 0.16, 0.44);
        let silkGain = select(1.0, 0.38, fabric) * mix(0.16, 1.0, darkCloth);
        let silk = satin / (1.0 + satin) * (0.46 + 0.63 * sheenVal) * visible * (1.0 - matteW) * (1.0 - 0.67 * luma * luma) * silkGain;
        let silkTint = mix(baseLin * 1.35 + vec3f(0.035), shadeTint, darkCloth);
        let fold = smoothstep(0.42, 0.90, nh);
        let silkShade = mix(vec3f(0.63, 0.70, 0.92), vec3f(1.04, 0.995, 0.96), fold);
        litLin *= mix(vec3f(1.0), silkShade, clothBase * (1.0 - 0.65 * matteW) * mix(0.35, 1.0, darkCloth));
        specLin += (velvet + nap * matteW * 0.75 * shadeTint + silk * silkTint) * clothBase;
      }
      if (!singlePass && hairMask > 0.01 && fxHairAniso > 0.01) {
        let t = dot(T_surf,halfway) + 0.16*(flowCurv-0.5);
        let main = exp(-112.0*(t-0.08)*(t-0.08));
        let tail = exp(-32.0*(t+0.18)*(t+0.18));
        let strand = smoothstep(0.085,0.46,luma);
        let gloss = main * vec3f(0.25,0.245,0.31) + tail * vec3f(0.15,0.095,0.067);
        let rim = pow(1.0-facing,2.15) * vec3f(0.36,0.14,0.076) * (1.0-soft);
        litLin *= 1.0 - hairMask * (0.22 - 0.17*strand);
        specLin += (gloss*(0.27+0.84*soft)*strand*visibleLight+rim)*power*hairMask;
      }
      if (!singlePass && jewelry > 0.02 && fxJewel > 0.01) {
        let spread = vec3f(-0.047,0.0,0.047);
        let flash = exp(-abs(vec3f(dot(N_sharp.xy-halfway.xy,vec2f(0.71,0.71)))+spread)*21.0);
        let pearl = 0.55+0.45*cos(vec3f(0.0,2.1,4.2)+facing*11.0+key.x*1.4);
        let glint = mix(vec3f(1.0,0.62,0.20),pearl,flowCurv);
        let polished = pow(nh,120.0);
        let satinGold = pow(max(0.0,1.0-abs(dot(T_surf,halfway))),18.0) * (1.0-flowCurv);
        let lustre = glint * (0.085 + 1.48*polished + 0.41*satinGold);
        let jewel = (flash * (0.062+0.46*sat) + lustre) * visible * jewelry;
        let fire = max(isCoolGem,isRedGem) * jewelry;
        litLin = mix(litLin,litLin*vec3f(0.76,0.96,1.24),fire*isCoolGem*0.58);
        specLin += (pearl - 0.30)*0.12*flowCurv*visible*jewelry;
        litLin *= 1.0 - sat*jewelry*(1.0 - fire*0.82)*0.23;
        specLin += jewel / (1.0 + 0.48*jewel);
        bloomEmit += max(jewel-0.51,vec3f(0.0))*0.19;
      }
      if (!depthEyes && eyeLayer > 0.01 && hasEyeDome) {
        let reflection = vec2f(halfway.x*0.73 + 0.19, -0.32 - 0.24 * halfway.y);
        let offset = (eyeLocal-reflection)*vec2f(1.0,1.32);
        let glint = exp(-dot(offset,offset)*116.0);
        let pool = exp(-abs(length(eyeLocal)-0.68)*8.0)*smoothstep(0.18,0.60,eyeLocal.y);
        let visibleEye = irisMask*smoothstep(0.24,0.68,r.headState.w)*(1.0-lidOcc);
        litLin *= 1.0 - (0.28+0.22*lidOcc)*irisMask;
        let irisTint = baseRgb / max(0.18, max(baseRgb.r, max(baseRgb.g, baseRgb.b)));
        let caustic = mix(vec3f(0.10,0.24,0.37), irisTint*irisTint*0.44, 0.72);
        litLin += (caustic*pool + vec3f(1.56,1.54,1.50)*glint)*visibleEye*fxEye;
      }
    }

    litLin += specLin * lineProtect * select(1.0, 0.21 + 0.79*max(eyeLayer,accMask), art);

    let rimStr = r.rimDir.w;
    if (rimStr > 0.005) {
      let fres = pow(1.0 - clamp(N_use.z, 0.0, 1.0), r.rimCol.w + 0.5);
      let nxyL = length(N_use.xy);
      let lxyL = length(L_rim.xy);
      var rimAlign = 0.0;
      if (nxyL > 0.08 && lxyL > 0.04) {
        rimAlign = smoothstep(0.12, 0.84, dot(N_use.xy / nxyL, L_rim.xy / lxyL));
      }
      let matRimScale = mix(1.0, 0.34, matteW);
      var rimBand = fres * mix(0.85 * matRimScale, 0.38, skinMask) * (1.0 - eyeLayer * 0.90) * solidAlpha;
      let rimTintLin = mix(vec3f(1.0), toLinear(rimColor), 0.60);
      if (fxHairAniso > 0.01 && fiber > 0.5) { rimBand *= 1.0 - 0.65 * hairMask * (1.0 - accMask); }
      let rimLin = rimTintLin * rimBand * rimAlign * rimStr * lineProtect * mix(0.45, 1.0, volWrap);
      litLin += rimLin * (0.28 + 0.72 * baseLin);
    }

    if (rayStr > 0.005) {
      let depthFog = mix(1.0, 0.0, smoothstep(0.24, 0.62, D));
      let airTint = mix(vec3f(1.0), toLinear(rimColor), 0.55);
      let airLin = airTint * volWrap * rayStr * depthFog * (1.0 - skinMask * 0.90) * solidAlpha * 0.10;
      litLin += airLin * select(vec3f(1.0), mix(vec3f(1.0), baseLin, max(hairMask, clothBase)), singlePass);
    }

    if (afternoon) {
      // The greenhouse's left transom ends at (0.36,0.565) in the plate.
      // Project only that rail onto fabric, separated in depth from the wall.
      let x = bgUV.x;
      let y = bgUV.y;
      let oblique = y - 0.85 * (x - 0.36);
      let railOffset = oblique - 0.565 - 0.132 - 0.067 * (D - 0.5) + 0.005 * N_use.y;
      let hem = smoothstep(0.48, 0.64, y) * (1.0 - smoothstep(0.51, 0.65, x));
      let rail = (1.0 - smoothstep(0.008, 0.048, abs(railOffset))) * hem * clothBase;
      let field = smoothstep(0.04, 0.41, oblique) * (1.0 - smoothstep(0.827, 1.0, oblique));
      let left = 1.0 - smoothstep(0.355, 0.572, x + (0.52 - D) * 0.043);
      let normalLight = smoothstep(-0.14, 0.71, dot(N_use, L_key));
      let occlusion = clamp(0.78 * castKey.x + 0.62 * castKey.y, 0.0, 1.0);
      let incident = (0.53 + 0.47 * normalLight) * (0.46 + 0.54 * selfShad) * (1.0 - occlusion * 0.81);
      let shaft = field * left * incident;
      let sun = vec3f(1.0, 0.83, 0.61);
      let room = vec3f(0.54, 0.60, 0.73);
      let lit = litLin;
      let openLight = shaft * (1.0 - 0.81 * rail);
      let textile = lit * mix(room, vec3f(1.72, 1.64, 1.47), openLight)
                    + sun * openLight * (0.052 + 0.144 * luma) * (0.41 + 0.59 * normalLight);
      let sky = 1.0 - smoothstep(0.32, 0.64, x);
      let hairLight = sky * incident * lineProtect;
      let toward = vec2f(-0.006 / aspect, -0.0038) * zoomScale;
      let outer = 1.0 - textureSampleLevel(uSceneColor, rSampler, uv + toward, 0.0).a;
      let outsideHair = 1.0 - textureSampleLevel(uGbufAux, rSampler, uv + toward * 1.8, 0.0).b;
      let edge = (0.174 * outer + 0.091 * outsideHair) * hairLight;
      let locks = lit * mix(vec3f(0.75, 0.79, 0.88), vec3f(1.68, 1.43, 1.19), hairLight)
                + sun * (edge + 0.063 * hairLight * luma);
      let cheek = smoothstep(0.26, 0.65, x);
      let skin = lit * (vec3f(1.0) + vec3f(0.12, 0.074, 0.024) * sky * incident
                - vec3f(0.18, 0.17, 0.124) * cheek - vec3f(0.34, 0.38, 0.38) * occlusion);
      var targetColor = mix(textile, locks, hairMask);
      targetColor = mix(targetColor, skin, skinMask);
      let protect = max(max(eyeLayer, faceLayer * maskVal.a), max(accMask, eyeSocketFlatten));
      let coverage = (1.0 - protect) * solidAlpha * lineProtect * (1.0 - lampMix);
      litLin = mix(lit, targetColor, coverage);
    }

    charRgb = toSrgb(filmicShoulderLin(litLin));

    if (art) {
      let lit = dot(charRgb, inkLum);
      let light = normalize(mix(L_key, Ll_save, lampMix) + vec3f(0.0,0.0,0.01));
      let diffuse = dot(N_use,light) * mix(0.55,1.0,selfShad) - castKey.y*0.28;
      let value = mix(luma,lit,0.62);
      let protect = max(eyeLayer, maskVal.a * faceLayer);
      let halfway = normalize(light + V_live);
      let ang = clamp(dot(N_use, halfway), 0.0, 1.0);
      var result = charRgb;
      if (mode == COMIC) {
        let shadow = 1.0 - smoothstep(0.13, 0.83, value*0.82 + diffuse*0.22);
        let radius = shadow*0.38 + 0.032;
        let dots = 1.0 - smoothstep(radius-0.082, radius+0.082, paint.r);
        let hatch = smoothstep(0.62, 0.96, paint.g) * smoothstep(0.59, 0.92, shadow);
        let cyan = vec3f(0.055, 0.76, 0.86);
        let red = vec3f(0.98, 0.15, 0.26);
        let navy = vec3f(0.039, 0.031, 0.135);
        let cream = vec3f(1.0, 0.962, 0.811);
        let tint = mix(cyan, red, smoothstep(-0.022, 0.085, baseRgb.r-baseRgb.b));
        let poster = mix(navy, tint, smoothstep(0.073, 0.32, value));
        let paper = mix(vec3f(1.0, 0.69, 0.52), cream, smoothstep(0.51, 0.83, value + diffuse*0.046));
        let print = mix(poster, paper, smoothstep(0.47, 0.62, value));
        let offset = 2.0 * paint.b - 1.0;
        let ink = max(dots, hatch)*0.94;
        let keyline = smoothstep(0.14, 0.56, abs(offset));
        result = mix(print, navy, max(ink, keyline));
        result = mix(result, select(red, cyan, offset > 0.0), 0.39 * abs(offset));
        let blush = mix(vec3f(0.94, 0.49, 0.44), cream, smoothstep(0.51, 0.76, value + diffuse*0.085));
        result = mix(result, mix(charRgb, blush, 0.38*lineProtect), skinLayer);
      } else if (mode == HOLO) {
        let slide = dot(light.xy + V_live.xy, vec2f(0.52, 0.22));
        let thickness = 307.0 + 148.0*paint.r + 56.0*slide;
        let path = 2.0 * thickness * sqrt(1.19 + ang*ang);
        let spectrum = 0.5 + 0.5*cos(6.28318*path/vec3f(650.0, 535.0, 450.0));
        let band = abs(paint.r - 0.49 - 0.58*slide + 0.12*N_use.x);
        let blaze = exp(-band*5.8);
        let etch = paint.g * (0.015 + 0.19*blaze);
        let sparks = smoothstep(0.78, 0.96, paint.b)*blaze;
        let foil = (0.041 + 0.118*ang + 0.49*blaze + etch) * (1.0 - 0.51*hairMask);
        let metal = charRgb * vec3f(0.71, 0.77, 0.91) + vec3f(0.014, 0.018, 0.073);
        let chroma = spectrum * vec3f(1.08, 1.0, 1.27);
        let caustic = exp(-band*22.0) * (1.0 - 0.64*hairMask);
        let headroom = 1.0 - 0.47*smoothstep(0.50, 0.92, value);
        let shine = (chroma*foil*(0.79 + 0.27*value) + sparks*0.42 + etch*0.22 + caustic*0.16)*headroom;
        result = metal + (1.0-metal) * (1.0-exp(-shine*1.49));
        result = mix(result, charRgb, skinLayer);
      } else if (mode == CEL) {
        let object = (1.0-skinLayer)*(1.0-accMask);
        let tone = smoothstep(0.225, 0.33, diffuse*0.72 + value*0.34);
        let bound = mix(value, paint.b, 0.21*object);
        let q = floor(bound*5.0) + smoothstep(0.32,0.68,fract(bound*5.0));
        let block = mix(value, q/5.0, 0.61*object);
        let flat = vec3f(block) + (baseRgb-luma)*1.29;
        let cool = vec3f(0.09,0.09,0.20);
        let shade = flat*vec3f(0.65,0.69,0.89) + vec3f(0.074,0.046,0.126);
        let sun = flat*vec3f(1.09,1.06,1.02) + vec3f(0.032,0.017,0.03);
        let band = hairMask * paint.g * (0.45 + 0.55*tone);
        let keyline = paint.r * object;
        result = mix(shade,sun,tone) + smoothstep(0.73,0.82,diffuse)*vec3f(0.038,0.035,0.024);
        result = mix(result,charRgb,0.14+0.53*skinLayer+0.37*accMask);
        result += mix(vec3f(0.28,0.31,0.56),vec3f(0.57,0.50,0.67),ang)*band;
        result = mix(result,cool*0.52 + baseRgb*0.15,keyline*0.76);
      } else if (mode == WASH) {
        let stroke = mix(baseRgb,paint,0.92);
        let y = dot(stroke,inkLum);
        let lift = smoothstep(0.16,0.93,y);
        let paper = vec3f(0.998,0.988,0.965);
        let glaze = mix(vec3f(y),stroke,1.42) * vec3f(0.89,0.991,1.08);
        let tint = mix(vec3f(0.023,0.25,0.40),vec3f(1.0,0.55,0.47),lift);
        let lightWash = mix(glaze,tint,0.30) + (lit-luma)*0.57;
        let reserve = 0.073 + 0.25*lift + 0.56*smoothstep(0.79,0.998,y);
        let portrait = mix(charRgb,paper,0.17*lineProtect);
        result = mix(lightWash,paper,reserve);
        result = mix(result,portrait,skinLayer);
        result = mix(result,charRgb,accMask*0.77);
      } else if (mode == GOLD) {
        let paper = vec3f(1.0, 0.935, 0.79);
        let azurite = mix(vec3f(0.024, 0.041, 0.081), vec3f(0.035, 0.40, 0.38), smoothstep(0.12, 0.53, value));
        let clay = mix(vec3f(0.61, 0.148, 0.13), paper, smoothstep(0.49, 0.88, value));
        let mineral = mix(azurite, clay, smoothstep(0.43, 0.67, value));
        let slope = dot(N_sharp.xy - halfway.xy, vec2f(0.81, -0.59));
        let sweep = exp(-abs(slope + (paint.g-0.5)*0.24)*6.5);
        let dust = smoothstep(0.79, 0.96, paint.g) * smoothstep(0.18, 0.65, value);
        let gild = max(paint.r * mix(0.82, 0.36, hairMask), max(dust, paint.b));
        let leaf = mix(vec3f(0.48, 0.19, 0.07), vec3f(0.99, 0.76, 0.37), 0.22 + 0.39*paint.g + 0.38*ang);
        let flash = smoothstep(0.19, 0.97, sweep*0.86 + pow(ang, 24.0)*0.25 + dust*0.48);
        let gold = mix(leaf, vec3f(1.0, 0.963, 0.78), flash);
        result = mix(mineral + (paint.g-0.5)*0.072, gold, max(accMask, gild));
        result = mix(result, mix(charRgb, paper, 0.15*lineProtect), skinLayer);
      } else if (mode == ACRYLIC) {
        let relief = paint.gb - 0.5;
        let stroke = mix(luma, paint.r, mix(0.93, 0.75, hairMask));
        let v = clamp(stroke + (lit-luma)*0.46, 0.0, 1.0);
        let x = v*7.0;
        let planes = (floor(x) + smoothstep(0.31, 0.69, fract(x))) / 7.0;
        let form = mix(v, planes, 0.48);
        let plum = vec3f(0.128, 0.095, 0.175);
        let violet = vec3f(0.466, 0.408, 0.506);
        let lilac = vec3f(0.778, 0.735, 0.834);
        let ivory = vec3f(1.0, 0.949, 0.88);
        let shadow = mix(plum, violet, smoothstep(0.0, 0.39, form));
        let body = mix(shadow, lilac, smoothstep(0.30, 0.69, form));
        let gouache = mix(body, ivory, smoothstep(0.60, 0.92, form));
        let chroma = baseRgb - vec3f(luma);
        let chestnut = mix(vec3f(0.134, 0.089, 0.124), vec3f(0.57, 0.392, 0.404), smoothstep(0.01, 0.58, form));
        let strand = mix(chestnut, ivory, smoothstep(0.40, 0.80, form));
        let pigment = mix(gouache, strand, hairMask*0.65) + chroma * (0.95 - 0.52*smoothstep(0.58,0.97,form));
        let raking = normalize(vec2f(-0.31, 0.55) + light.xy*1.53 + V_live.xy*0.7);
        let side = dot(relief, raking);
        let shine = smoothstep(0.095, 0.34, side) * (0.31 + 0.69*ang);
        let ridge = side*0.30 + shine*0.114;
        let brushed = pigment + ridge * (0.42 + 0.58*lineProtect)*(1.0-0.22*hairMask);
        let ink = smoothstep(0.03, 0.19, luma);
        result = mix(plum * 0.62 + baseRgb*0.36, brushed, ink);
        let portrait = mix(charRgb, baseRgb, 0.29) * vec3f(1.02, 0.99, 1.018);
        let blush = mix(portrait, vec3f(1.0,0.87,0.82), 0.23*lineProtect);
        result = mix(result, blush, skinLayer);
        result = mix(result, charRgb, accMask*0.94);
      }
      charRgb = mix(charRgb,clamp(result,vec3f(0.0),vec3f(1.0)), (1.0-protect) * smoothstep(0.06,0.60,a));
    }
  }

  var aOut = edgeDeHaloAlpha;
  if (a > 0.002) {
    let step1 = invPost * 1.15;
    let step2 = invPost * 2.15;
    let aN = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, -step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aS = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-step1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(step1.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aN2 = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, -step2.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aS2 = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, step2.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aW2 = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-step2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aE2 = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(step2.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aMin4 = min(min(aN, aS), min(aW, aE));
    let aMin8 = min(aMin4, min(min(aN2, aS2), min(aW2, aE2)));
    if (aMin8 < 0.97) {
      let aNW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-step1.x, -step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
      let aNE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(step1.x, -step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
      let aSW = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(-step1.x, step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
      let aSE = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(step1.x, step1.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
      let aRing1 = (edgeDeHaloAlpha * 4.0 + (aN + aS + aW + aE) * 2.0 + (aNW + aNE + aSW + aSE)) * 0.0625;
      let aRing2 = (aN2 + aS2 + aW2 + aE2) * 0.25;
      let aBlur = mix(aRing1, aRing2, mix(0.28, 0.14, hairMask));
      let edgeSoftW = mix(0.80, 0.56, hairMask) * (1.0 - smoothstep(0.76, 0.97, aMin8));
      aOut = mix(edgeDeHaloAlpha, aBlur, edgeSoftW);
      if (hasBgOpaque) {
        let outerWrap = (1.0 - smoothstep(0.14, 0.94, aOut)) * (1.0 - smoothstep(0.40, 0.94, aMin8));
        charRgb = mix(charRgb, mix(charRgb, bgRgb, 0.34), outerWrap);
      }
    }
  }

  var out: PostResult;
  out.bloomSeed = vec4f(clamp(bloomEmit * fxBloom, vec3f(0.0), vec3f(6.0)), clamp(starEmit * fxBloom, 0.0, 4.0));
  if (hasBgOpaque) {
    let outRgb = mix(bgRgb, charRgb, aOut);
    out.baseOut = vec4f(clamp(outRgb, vec3f(0.0), vec3f(1.0)), 1.0);
  } else {
    let premul = charRgb * aOut;
    if (rayStr > 0.005) {
      let addR = rimColor * volBeam * rayStr * (1.0 - aOut * 0.72) * 0.65;
      let ra = clamp(max(addR.r, max(addR.g, addR.b)), 0.0, 1.0);
      out.baseOut = vec4f(clamp(premul + addR, vec3f(0.0), vec3f(1.0)), clamp(aOut + ra * (1.0 - aOut), 0.0, 1.0));
    } else {
      out.baseOut = vec4f(premul, aOut);
    }
  }
  return out;
}

@fragment
fn fs_post(in: POut) -> @location(0) vec4f {
  return computePost(in.uv).baseOut;
}

@fragment
fn fs_post_hdr(in: POut) -> PostResult {
  return computePost(in.uv);
}
`;

const BLOOM_WGSL = `
struct BloomUniforms {
  texel: vec4f, // xy=invSrcSize, z=offset, w=gain
  extra: vec4f, // x=zoomScale, y=timeSec, z=0, w=0
};

@group(0) @binding(0) var<uniform> b: BloomUniforms;
@group(0) @binding(1) var bSampler: sampler;
@group(0) @binding(2) var uSrc: texture_2d<f32>;
@group(0) @binding(3) var uAdd: texture_2d<f32>;
@group(0) @binding(4) var uSpark: texture_2d<f32>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_bloom(@builtin(vertex_index) vi: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var u = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
  var o: VOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = u[vi];
  return o;
}

@fragment
fn fs_kawase_down(in: VOut) -> @location(0) vec4f {
  let hp = b.texel.xy * b.texel.z;
  let c = textureSampleLevel(uSrc, bSampler, in.uv, 0.0).rgb * 4.0;
  let s1 = textureSampleLevel(uSrc, bSampler, clamp(in.uv - hp, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  let s2 = textureSampleLevel(uSrc, bSampler, clamp(in.uv + hp, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  let s3 = textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  let s4 = textureSampleLevel(uSrc, bSampler, clamp(in.uv - vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  let res = (c + s1 + s2 + s3 + s4) * 0.125;
  return vec4f(res, 1.0);
}

@fragment
fn fs_kawase_up(in: VOut) -> @location(0) vec4f {
  let hp = b.texel.xy * b.texel.z;
  var sum = vec3f(0.0);
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(-hp.x * 2.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(-hp.x, hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb * 2.0;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(0.0, hp.y * 2.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(hp.x, hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb * 2.0;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(hp.x * 2.0, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb * 2.0;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(0.0, -hp.y * 2.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  sum += textureSampleLevel(uSrc, bSampler, clamp(in.uv + vec2f(-hp.x, -hp.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb * 2.0;
  let addTap = textureSampleLevel(uAdd, bSampler, in.uv, 0.0).rgb;
  return vec4f(sum / 12.0 + addTap * b.texel.w, 1.0);
}

fn fxaaLuma(c: vec4f) -> f32 {
  return dot(c.rgb, vec3f(0.299, 0.587, 0.114)) + c.a * 0.25;
}

fn sampleFxaaBase(uv: vec2f, inv: vec2f) -> vec4f {
  let cM = textureSampleLevel(uSrc, bSampler, uv, 0.0);
  let cN = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(0.0, -inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let cS = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(0.0, inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let cW = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(-inv.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
  let cE = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(inv.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
  let lM = fxaaLuma(cM);
  let lN = fxaaLuma(cN);
  let lS = fxaaLuma(cS);
  let lW = fxaaLuma(cW);
  let lE = fxaaLuma(cE);
  let lMin = min(lM, min(min(lN, lS), min(lW, lE)));
  let lMax = max(lM, max(max(lN, lS), max(lW, lE)));
  let lRange = lMax - lMin;
  if (lRange < max(0.045, lMax * 0.125)) {
    return cM;
  }
  let cNW = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(-inv.x, -inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let cNE = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(inv.x, -inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let cSW = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(-inv.x, inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let cSE = textureSampleLevel(uSrc, bSampler, clamp(uv + vec2f(inv.x, inv.y), vec2f(0.0), vec2f(1.0)), 0.0);
  let lNW = fxaaLuma(cNW);
  let lNE = fxaaLuma(cNE);
  let lSW = fxaaLuma(cSW);
  let lSE = fxaaLuma(cSE);
  let lNS = lN + lS;
  let lWE = lW + lE;
  let edgeH = abs(-2.0 * lW + lNW + lSW) + abs(-2.0 * lM + lNS) * 2.0 + abs(-2.0 * lE + lNE + lSE);
  let edgeV = abs(-2.0 * lN + lNW + lNE) + abs(-2.0 * lM + lWE) * 2.0 + abs(-2.0 * lS + lSW + lSE);
  let isHorz = edgeH >= edgeV;
  let l1 = select(lW, lN, isHorz);
  let l2 = select(lE, lS, isHorz);
  let g1 = abs(l1 - lM);
  let g2 = abs(l2 - lM);
  let stepSign = select(1.0, -1.0, g1 >= g2);
  let stepDir = select(vec2f(inv.x, 0.0), vec2f(0.0, inv.y), isHorz) * stepSign;
  let subAvg = (lNS + lWE) * 0.25;
  let subFactor = smoothstep(0.0, 1.0, clamp(abs(subAvg - lM) / max(lRange, 0.001), 0.0, 1.0));
  let blend = subFactor * subFactor * 0.55;
  let cShift = textureSampleLevel(uSrc, bSampler, clamp(uv + stepDir * blend, vec2f(0.0), vec2f(1.0)), 0.0);
  return mix(cM, cShift, 0.85);
}

@fragment
fn fs_composite(in: VOut) -> @location(0) vec4f {
  let base = sampleFxaaBase(in.uv, b.texel.xy);
  var bloom = textureSampleLevel(uAdd, bSampler, in.uv, 0.0).rgb * (b.texel.w * 0.82);
  if (b.texel.w > 0.01) {
    let zStar = sqrt(clamp(b.extra.x, 0.65, 3.6));
    let ang = 0.33 + 0.045 * sin(b.extra.y * 0.85);
    let ca = cos(ang); let sa = sin(ang);
    let dA = vec2f(ca, sa) * b.texel.xy * zStar;
    let dB = vec2f(-sa, ca) * b.texel.xy * zStar;
    let radii = array<f32, 16>(1.4, 3.0, 4.8, 6.6, 8.6, 10.6, 12.8, 15.0, 17.4, 19.8, 22.4, 25.0, 27.8, 30.8, 34.0, 37.4);
    var star = vec3f(0.0);
    let s0 = textureSampleLevel(uSpark, bSampler, in.uv, 0.0);
    let p0 = smoothstep(0.35, 1.30, s0.a);
    if (p0 > 0.01) {
      let sc0 = max(s0.rgb, vec3f(0.92, 0.96, 1.0));
      star += (sc0 / max(max(sc0.r, max(sc0.g, sc0.b)), 0.4)) * p0 * 0.65;
    }
    for (var i: i32 = 0; i < 16; i = i + 1) {
      let rr = radii[i];
      let fi = f32(i) / 15.0;
      let w = 0.34 * pow(1.0 - fi * 0.92, 2.35);
      let specDisp = vec3f(
        1.0 + 0.36 * cos(fi * 4.8),
        1.0 + 0.14 * cos(fi * 4.8 - 2.0),
        1.0 + 0.40 * cos(fi * 4.8 - 3.7),
      );
      let a1 = textureSampleLevel(uSpark, bSampler, clamp(in.uv + dA * rr, vec2f(0.0), vec2f(1.0)), 0.0);
      let a2 = textureSampleLevel(uSpark, bSampler, clamp(in.uv - dA * rr, vec2f(0.0), vec2f(1.0)), 0.0);
      let b1 = textureSampleLevel(uSpark, bSampler, clamp(in.uv + dB * rr, vec2f(0.0), vec2f(1.0)), 0.0);
      let b2 = textureSampleLevel(uSpark, bSampler, clamp(in.uv - dB * rr, vec2f(0.0), vec2f(1.0)), 0.0);
      let pa1 = smoothstep(0.55, 1.55, a1.a);
      let pa2 = smoothstep(0.55, 1.55, a2.a);
      let pb1 = smoothstep(0.55, 1.55, b1.a);
      let pb2 = smoothstep(0.55, 1.55, b2.a);
      let cA1 = mix(vec3f(1.0, 0.99, 0.96), a1.rgb / max(max(a1.r, max(a1.g, a1.b)), 0.35), 0.56) * pa1;
      let cA2 = mix(vec3f(1.0, 0.99, 0.96), a2.rgb / max(max(a2.r, max(a2.g, a2.b)), 0.35), 0.56) * pa2;
      let cB1 = mix(vec3f(1.0, 0.99, 0.96), b1.rgb / max(max(b1.r, max(b1.g, b1.b)), 0.35), 0.56) * pb1;
      let cB2 = mix(vec3f(1.0, 0.99, 0.96), b2.rgb / max(max(b2.r, max(b2.g, b2.b)), 0.35), 0.56) * pb2;
      star += (cA1 + cA2 + cB1 + cB2) * specDisp * w;
    }
    bloom += star * 0.54 * min(1.0, b.texel.w / 0.42);
  }
  let bMax = max(bloom.r, max(bloom.g, bloom.b));
  if (bMax <= 0.0005) {
    return base;
  }
  let hasBg = b.texel.z > 0.5;
  if (hasBg) {
    let lin = pow(max(base.rgb, vec3f(0.0)), vec3f(2.2)) + bloom;
    let peak = max(lin.r, max(lin.g, lin.b));
    let knee = select(1.0, (0.85 + (peak - 0.85) / (1.0 + (peak - 0.85) * 2.2)) / max(peak, 0.001), peak > 0.85);
    let outRgb = pow(clamp(lin * knee, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
    return vec4f(outRgb, 1.0);
  }
  let bloomSrgb = pow(clamp(bloom / (vec3f(1.0) + bloom), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  let ba = clamp(max(bloomSrgb.r, max(bloomSrgb.g, bloomSrgb.b)), 0.0, 1.0);
  return vec4f(clamp(base.rgb + bloomSrgb, vec3f(0.0), vec3f(1.0)), clamp(base.a + ba * (1.0 - base.a), 0.0, 1.0));
}
`;

const PARTICLES_WGSL = `
struct Particle {
  pos: vec2f,
  vel: vec2f,
  phase: f32,
  size: f32,
  life: f32,
  depth: f32,
};

struct ParticleParams {
  timeDt: vec4f,  // x=timeSec, y=dtSec, z=aspect, w=moodId(1=golden,2=candle,3=moon)
  lan: vec4f,     // x=lanX, y=lanY, z=lanVx, w=lanVy
  cfg: vec4f,     // x=lanStrength, y=opacityGain, z=bgMode, w=count
  wind: vec4f,    // x=windX, y=windY, z=gustMag, w=breezeOn
};

@group(0) @binding(0) var<uniform> p: ParticleParams;
@group(0) @binding(1) var<storage, read_write> pts: array<Particle>;

@compute @workgroup_size(64)
fn cs_particles(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= u32(p.cfg.w)) { return; }
  let dt = clamp(p.timeDt.y, 0.0, 0.05);
  if (dt <= 1e-5) { return; }
  var pt = pts[idx];
  let t = p.timeDt.x;
  let mood = p.timeDt.w;
  let isCandle = mood > 1.5 && mood < 2.5;
  let isEmber = isCandle && fract(pt.phase * 13.73) < 0.22;
  let ph = pt.phase * 6.2831853;
  let depthPar = mix(0.45, 1.55, pt.depth);

  let curlX = sin(t * 0.55 + pt.pos.y * 5.2 + ph) * 0.015 + cos(t * 0.31 + pt.pos.x * 3.7 - ph * 0.7) * 0.009;
  let curlY = cos(t * 0.44 + pt.pos.x * 4.8 + ph * 1.1) * 0.012 + sin(t * 0.27 - pt.pos.y * 3.4 + ph) * 0.007;

  let windDriftX = p.wind.x * 0.0155 * depthPar;
  let windDriftY = p.wind.y * 0.0105 * depthPar;
  let targetVx = curlX + windDriftX;
  let baseVy = select(-0.0045 - pt.depth * 0.005, -0.036 - pt.depth * 0.022, isEmber);
  let targetVy = curlY + windDriftY + baseVy;

  let resp = min(1.0, dt * mix(2.2, 3.6, clamp(p.wind.z, 0.0, 1.0)));
  pt.vel.x += (targetVx - pt.vel.x) * resp;
  pt.vel.y += (targetVy - pt.vel.y) * resp;

  let lanOn = p.cfg.x > 0.02 || isCandle;
  if (lanOn) {
    let aspect = max(0.5, p.timeDt.z);
    let d = (pt.pos - p.lan.xy) * vec2f(aspect, 1.0);
    let d2 = dot(d, d);
    let inf = exp(-d2 * 12.0) * (0.42 + p.cfg.x * 0.90);
    let invL = 1.0 / sqrt(max(d2, 0.004));
    let radial = d * invL;
    let tang = vec2f(-radial.y, radial.x);
    pt.vel.x += (p.lan.z * 0.30 + tang.x * 0.036 + radial.x * 0.018) * inf * dt * 8.0;
    pt.vel.y += (p.lan.w * 0.30 - 0.044 + tang.y * 0.024) * inf * dt * 8.0;
  }

  pt.pos += pt.vel * dt * mix(0.58, 1.28, pt.depth);
  pt.life += dt * mix(0.085, 0.165, pt.depth);

  if (pt.pos.x < -0.06) { pt.pos.x += 1.12; }
  if (pt.pos.x > 1.06) { pt.pos.x -= 1.12; }

  if (pt.pos.y < -0.06 || pt.pos.y > 1.07 || pt.life > 1.0) {
    let seed = f32(idx) * 1.6180339 + fract(t * 0.137);
    pt.pos.x = fract(sin(seed * 12.9898) * 43758.5453);
    pt.pos.y = select(fract(sin(seed * 78.233) * 43758.5453), 0.72 + fract(sin(seed * 41.17) * 12345.6) * 0.30, isEmber);
    pt.vel = vec2f(windDriftX * 0.75, baseVy);
    pt.life = 0.0;
  }
  pts[idx] = pt;
}
`;

const PARTICLES_DRAW_WGSL = `
struct Particle {
  pos: vec2f,
  vel: vec2f,
  phase: f32,
  size: f32,
  life: f32,
  depth: f32,
};

struct ParticleParams {
  timeDt: vec4f,
  lan: vec4f,
  cfg: vec4f,
  wind: vec4f,
};

@group(0) @binding(0) var<uniform> p: ParticleParams;
@group(0) @binding(1) var<storage, read> pts: array<Particle>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) col: vec4f,
  @location(2) bokeh: f32,
};

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var quad = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let pt = pts[ii];
  let q = quad[vi];
  let t = p.timeDt.x;
  let aspect = max(0.5, p.timeDt.z);
  let mood = p.timeDt.w;
  let isGolden = mood < 1.5;
  let isCandle = mood > 1.5 && mood < 2.5;
  let isMoon = mood >= 2.5;
  let isEmber = isCandle && fract(pt.phase * 13.73) < 0.22;

  let isBokeh = smoothstep(0.76, 0.90, pt.depth);
  let baseRad = select(
    mix(0.0020, 0.0068, smoothstep(0.0, 0.78, pt.depth)),
    mix(0.0115, 0.0235, clamp((pt.depth - 0.76) / 0.24, 0.0, 1.0)),
    pt.depth >= 0.76
  );
  let rad = pt.size * baseRad;

  let spd = length(pt.vel);
  let dir = select(vec2f(1.0, 0.0), pt.vel / max(spd, 1e-4), spd > 0.003);
  let perp = vec2f(-dir.y, dir.x);
  let stretch = mix(1.0 + clamp(spd * 5.8, 0.0, 0.55), 1.0 + clamp(spd * 1.4, 0.0, 0.14), isBokeh);
  let off = (dir * (q.x * stretch) + perp * q.y) * rad;
  let ndc = vec2f(pt.pos.x * 2.0 - 1.0, 1.0 - pt.pos.y * 2.0) + vec2f(off.x / aspect, -off.y);

  let dLan = length((pt.pos - p.lan.xy) * vec2f(aspect, 1.0));
  let lanGlow = exp(-dLan * dLan * 9.5) * (0.35 + p.cfg.x * 1.15);

  var beamLit = 0.55;
  if (isGolden) {
    let bDir = normalize(vec2f(0.66, 0.75));
    let dBeam = abs(dot(pt.pos - vec2f(0.15, 0.05), vec2f(-bDir.y, bDir.x)));
    let shaft = exp(-dBeam * dBeam * 5.6) * (0.84 + 0.16 * sin(dBeam * 20.0 - t * 0.35));
    beamLit = clamp(0.26 + shaft * 1.65 + lanGlow * 0.75, 0.22, 1.85);
  } else if (isCandle) {
    let dPool = length((pt.pos - vec2f(0.48, 0.54)) * vec2f(aspect * 0.85, 1.0));
    let pool = exp(-dPool * dPool * 2.8);
    beamLit = clamp(0.20 + pool * 0.72 + lanGlow * 0.92, 0.16, 1.38);
  } else {
    let mDir = normalize(vec2f(-0.62, 0.78));
    let dBeam = abs(dot(pt.pos - vec2f(0.84, 0.05), vec2f(-mDir.y, mDir.x)));
    let shaft = exp(-dBeam * dBeam * 6.2) * (0.84 + 0.16 * sin(dBeam * 18.0 + t * 0.30));
    beamLit = clamp(0.24 + shaft * 1.25 + lanGlow * 0.78, 0.20, 1.55);
  }

  let fadeLife = sin(clamp(pt.life, 0.0, 1.0) * 3.14159265);
  let twBase = 0.58 + 0.42 * sin(t * (1.4 + pt.depth * 2.1) + pt.phase * 12.566);
  let glint = pow(max(0.0, sin(t * (2.4 + pt.depth * 2.5) + pt.phase * 31.415)), 6.0) * 0.46 * (1.0 - isBokeh);
  let dFace = length((pt.pos - vec2f(0.50, 0.30)) * vec2f(aspect, 1.0));
  let faceMask = smoothstep(0.10, 0.26, dFace);
  let faceQuiet = mix(mix(0.32, 1.0, faceMask), mix(0.24, 1.0, faceMask), isBokeh);

  let depthAlpha = mix(mix(0.24, 0.48, smoothstep(0.0, 0.76, pt.depth)), 0.16, isBokeh);
  let moodBoost = select(1.0, 1.35, isGolden);
  let alpha = clamp(fadeLife * (twBase + glint) * beamLit * p.cfg.y * depthAlpha * faceQuiet * moodBoost, 0.0, 0.88);

  let dustCol = select(
    select(vec3f(1.0, 0.94, 0.78), vec3f(0.84, 0.92, 1.0), isMoon),
    select(vec3f(1.0, 0.94, 0.84), vec3f(1.0, 0.82, 0.58), isEmber),
    isCandle
  );
  let litCol = dustCol * mix(0.88, 1.24, clamp(glint + lanGlow * 0.55, 0.0, 1.0));

  var o: VOut;
  o.pos = vec4f(ndc, 0.0, 1.0);
  o.local = q;
  o.col = vec4f(litCol, alpha);
  o.bokeh = isBokeh;
  return o;
}

@fragment
fn fs_particle(in: VOut) -> @location(0) vec4f {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  let r = sqrt(r2);
  let sharpCore = exp(-r2 * 4.4) * (1.0 - r2);
  let bokehDisc = smoothstep(1.0, 0.24, r) * (0.68 + 0.32 * smoothstep(0.45, 0.82, r) * (1.0 - smoothstep(0.82, 1.0, r)));
  let shape = mix(sharpCore, bokehDisc * 0.72, in.bokeh);
  let a = shape * in.col.a;
  return vec4f(in.col.rgb * a, a * 0.22);
}
`;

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
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 176 } },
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
  const gbufPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [gbufGroup0Layout, group1Layout, gbufFlowLayout, group1Layout] }),
    vertex: { module: gbufMod, entryPoint: 'vs_gbuf', buffers: vertexBuffers },
    fragment: {
      module: gbufMod,
      entryPoint: 'fs_gbuf',
      targets: [
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    multisample: { count: MSAA_SAMPLES },
  });

  const relightLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 320 } },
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
    size: 320,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const relightUniformData = new Float32Array(80);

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
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 176 } },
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
    sceneColorMsaaTex = device.createTexture({ size: [rtW, rtH], sampleCount: MSAA_SAMPLES, format: 'rgba8unorm', usage: msaaUsage });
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
  let hasSilver = false;
  function beginGbufPass(selectedMedium) {
    medium = selectedMedium;
    hasSilver = false;
    if (!relightActive || (!hasRelightMaps && medium === MEDIUM.CLASSIC)) return false;
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = encoder.beginRenderPass({
      colorAttachments: [
        { view: gbufNormMsaaView, resolveTarget: gbufNormView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufDepthMsaaView, resolveTarget: gbufDepthView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufMatMsaaView, resolveTarget: gbufMatView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufAuxMsaaView, resolveTarget: gbufAuxView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufFxMsaaView, resolveTarget: gbufFxView, loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      ],
    });
    activePass.setPipeline(gbufPipeline);
    activePipe = gbufPipeline;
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
    s[off + 32] = accessorySurface(opts.isAccessory, opts.surface);
    if (s[off + 32] === 2) hasSilver = true;
    s[off + 33] = opts.frontRelief ? 1 : 0;
    s[off + 34] = opts.flowTex ? 1 : 0;
    s[off + 35] = opts.layerAspect || 1;
    s[off + 36] = opts.shadowOrder ?? 0;
    s[off + 37] = opts.opacity ?? 1;
    s[off + 38] = opts.torso ? 1 : 0;
    s[off + 40] = medium;
    if (medium === MEDIUM.CEL) s.set(opts.portraitFrame, off + 41);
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
      u[72] = mfx?.jewelShader === 'studio' ? 1 : 0;
      u[73] = mfx?.skinShader ? 1 : 0;
      u[74] = mfx?.clothShader ? 1 : 0;
      u[75] = hasSilver ? 1 : 0;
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
