import { SURFACE_WGSL } from './wgsl_surface.js?v=10.3.13';

export const GBUF_WGSL = `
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
  material: vec4f, // roughness, metalness, sheen, transmission
  info: vec4f, // authored IR, conductor, casts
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
  @location(3) flex: vec2f,
};

struct GbufOut {
  @location(0) norm: vec4f,
  @location(1) depth: vec4f,
  @location(2) mat: vec4f,
  @location(3) aux: vec4f,
  @location(4) fx: vec4f,
  @location(5) textile: vec4f,
};

@vertex
fn vs_gbuf(@location(0) aPos: vec2f, @location(1) aUV: vec2f, @location(2) flex: vec2f) -> VSOut {
  let p = vec2f((aPos.x - u.view.x) * u.view.z, -(aPos.y - u.view.y) * u.view.w);
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = aUV;
  out.flex = flex;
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

fn brushAxis(uv: vec2f, dim: vec2f, src: vec3f, guide: vec2f) -> vec2f {
  // Accumulating doubled angles lets opposing brush edges vote for one axis.
  var grid: array<f32,9>;
  for (var i = 0; i < 9; i++) {
    let p = uv + (vec2f(f32(i % 3), f32(i / 3)) - 1.0) * 5.0 / dim;
    grid[i] = dot(layerColor(p,2.45,src),LUMA);
  }
  var axis = vec2f(0.0);
  var energy = 0.0;
  for (var j = 0; j < 4; j++) {
    let k = j + j / 2;
    let d = grid[k+4] - grid[k];
    let e = grid[k+3] - grid[k+1];
    let dx = d-e;
    let dy = d+e;
    axis += vec2f(dy*dy-dx*dx, -2.0*dx*dy);
    energy += dx*dx + dy*dy;
  }
  let strength = length(axis);
  if (strength < 0.0001) { return guide; }
  let angle = 0.5 * atan2(axis.y, axis.x);
  let t = vec2f(cos(angle),sin(angle));
  let aligned = select(-t, t, dot(t,guide) >= 0.0);
  return normalize(mix(guide, aligned, 0.85*smoothstep(0.18,0.84,strength/(energy+0.003))));
}

fn fiberMean(uv: vec2f, along: vec2f, level: f32, src: vec3f) -> f32 {
  let center = layerColor(uv,level,src);
  let near = layerColor(uv-along,level,src) + layerColor(uv+along,level,src);
  let far = layerColor(uv-2.0*along,level,src) + layerColor(uv+2.0*along,level,src);
  let ends = layerColor(uv-3.0*along,level,src) + layerColor(uv+3.0*along,level,src);
  return dot(0.22*center + 0.19*near + 0.13*far + 0.07*ends,LUMA);
}

fn brushSlope(uv: vec2f, texel: vec2f, level: f32, src: vec3f) -> vec2f {
  let x = vec2f(texel.x,0.0);
  let y = vec2f(0.0,texel.y);
  let gx = layerColor(uv-x,level,src) - layerColor(uv+x,level,src);
  let gy = layerColor(uv+y,level,src) - layerColor(uv-y,level,src);
  return vec2f(dot(gx,LUMA),dot(gy,LUMA));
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
  let isSkinOut = select(0.0, 1.0, matType > 1.5 && matType < 4.5);
  let isHairLayer = matType > 0.5 && matType < 1.5;
  let isAcc = min(1.0, u.extra.x);
  let frontRelief = u.extra.y;
  let hasFlow = u.extra.z > 0.5;
  let layerAspect = max(0.05, u.extra.w);
  let rawMetal = select(select(dm.g, matS.g, hasMat), 0.0, u.faceCenter.z < 0.5);
  var ms = select(rawMetal * (1.0 - isSkinOut), 0.0, isHairLayer);
  var roughOut = select(select(0.65, matS.r, hasMat), max(select(0.50, matS.r, hasMat), 0.44), isHairLayer);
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
  let lockVolume = isHairLayer && u.layer.w < -0.5;
  let rearLock = u.layer.w < -1.5;
  if (rearLock) {
    // The composite atlas describes the foreground object at disocclusions.
    // No atlas channel can identify the hidden hair at that coordinate.
    n = vec3f(0.0,0.0,1.0);
    ds = 0.45;
    roughOut = 0.42;
    sheenOut = 0.70;
    aoOut = 0.97;
  } else if (isHairLayer) {
    if (u.faceCenter.z > 2.5) {
      let surface = textureSampleLevel(uHairSurface, uSampler, cuv, 0.0);
      let response = textureSampleLevel(uHairResponse, uSampler, cuv, 0.0);
      let blend = max(surface.a, max(1.0 - smoothstep(0.36, 0.62, matS.b), smoothstep(0.14, 0.32, rawMetal)));
      let volume = surface.xyz * 2.0 - vec3f(1.0);
      n = normalize(vec3f(volume.xy, max(0.45, volume.z)));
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
  if (isAcc > 0.5 || isDetailRelief || ms > 0.60) {
    let dim = vec2f(textureDimensions(uTex, 0));
    let stp = vec2f(select(1.35, 2.20, isDetailRelief)) / max(dim, vec2f(4.0));
    let cR = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(stp.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let cL = textureSampleLevel(uTex, uSampler, clamp(in.uv - vec2f(stp.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0);
    let cU = textureSampleLevel(uTex, uSampler, clamp(in.uv - vec2f(0.0, stp.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let cD = textureSampleLevel(uTex, uSampler, clamp(in.uv + vec2f(0.0, stp.y), vec2f(0.0), vec2f(1.0)), 0.0);
    let aGrad = vec2f(cL.a - cR.a, cD.a - cU.a);
    let lR = dot(cR.rgb / max(cR.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lL = dot(cL.rgb / max(cL.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lU = dot(cU.rgb / max(cU.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lD = dot(cD.rgb / max(cD.a, 0.05), vec3f(0.299, 0.587, 0.114));
    let lGrad = clamp(vec2f(lL - lR, lD - lU), vec2f(-0.45), vec2f(0.45));
    let aGain = select(1.15, 1.35, isDetailRelief);
    let lGain = select(0.84, 0.92, isDetailRelief);
    let grad = aGrad * aGain + lGrad * lGain;
    let bevel = vec2f(dot(grad,vec2f(dux,-dvx)*dim),dot(grad,vec2f(-duy,dvy)*dim)) / max(scale, 0.001);
    let nLocal = normalize(vec3f(bevel, select(0.88, 0.78, isDetailRelief)));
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
  if (matType == 2.0) {
    let brush = brushSlope(in.uv, 1.6/dim, max(lod,0.8), c.rgb / max(c.a,0.02));
    n = normalize(n + vec3f(0.09*brush,0.0));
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
  var filament = 1.0;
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
    let src = c.rgb / max(c.a, 0.02);
    let axis = brushAxis(in.uv,dim,src,vec2f(txImg,tyImg));
    txImg = axis.x;
    tyImg = axis.y;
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
    if (lockVolume) {
      let width = vec2f(tyImg,-txImg);
      let crossUV = width / dim;
      let across = vec2f(-t2.y,t2.x);
      let restWidth = vec2f(tyImg,txImg);
      let rot = vec2f(dot(restWidth,across),restWidth.x*across.y-restWidth.y*across.x);
      let warped = mat2x2f(rot,vec2f(-rot.y,rot.x))*n.xy;
      var shape = mix(n.xy, warped, 0.75);

      // Only disocclusions and unmapped strands need a synthetic shell.
      if (rearLock || u.faceCenter.z < 2.5) {
        let span = crossUV * max(5.0, u.look.w * 2048.0 * 0.024);
        let left = layerColor(in.uv-span, max(lod,1.8), src);
        let right = layerColor(in.uv+span, max(lod,1.8), src);
        let curve = clamp(dot(left-right,LUMA)*1.45,-0.48,0.48);
        let cap = (u.rect.xy + in.uv*u.rect.zw - u.look.yz) * vec2f(u.faceCenter.w,-1.0) / max(u.look.w,0.01);
        let crown = 1.0 - smoothstep(0.06,0.48,-cap.y);
        shape = shape*0.42 + across*curve*0.32 + vec2f(cap.x,cap.y-0.06)*crown*0.58;
        flowCurv += 0.22*curve;
      }

      // Fine texture shifts the fiber tangent only, never the diffuse normal.
      let along = axis * 1.95 / dim;
      let level = max(0.12,lod);
      let center = fiberMean(in.uv,along,level,src);
      let left = fiberMean(in.uv - 1.6*crossUV,along,level,src);
      let right = fiberMean(in.uv + 1.6*crossUV,along,level,src);
      let mean = 0.5*(left+right);
      let detail = smoothstep(0.24,0.94,a) * (1.0-smoothstep(0.88,2.35,lod));
      let ridge = clamp((center-mean)/(0.08+mean),-0.5,0.5)*detail;
      let gap = smoothstep(0.015,0.17,-ridge);
      filament = (1.0-gap) * mix(0.40,1.52,smoothstep(-0.020,0.083,ridge));
      let strandShift = 1.86*ridge + 0.13*detail*tanh((left-right)/(0.11+mean));
      flowCurv = clamp(flowCurv + strandShift,0.0,1.0);
      n = normalize(vec3f(shape, max(0.48,n.z)));
    }
    let t3Raw = vec3f(t2.x, t2.y, 0.0);
    let t3Proj = t3Raw - n * dot(t3Raw, n);
    let t3L = length(t3Proj);
    if (t3L > 0.05) {
      t2 = (t3Proj / t3L).xy;
    }
  } else if (isAcc > 0.5) {
    flowCurv = u.material.w;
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
  if (u.info.x > 0.5 || isAcc > 0.5) {
    roughOut = u.material.x;
    sheenOut = u.material.z;
    // Only an explicit finish can override the metal in mixed legacy jewelry.
    if (u.info.x > 0.5 || !hasMat) { ms = u.material.y * u.info.y; }
  }
  if (isHairLayer) { sheenOut = min(1.0, sheenOut * filament); }
  let dVal = clamp(ds + yaw * (cuv.x - 0.5) * 0.14 - pitch * (cuv.y - 0.5) * 0.10, 0.0, 1.0);
  var out: GbufOut;
  let nEnc = n * 0.5 + vec3f(0.5);
  out.textile = vec4f(0.0);
  if (u.layer.w > 0.5 && isSkinOut < 0.02 && ms < 0.16 && a > 0.985) {
    let velvet = u.info.x > 0.5 && roughOut >= 0.72 && sheenOut >= 0.72;
    let knit = !velvet && roughOut >= 0.82 && (u.layer.w == 2.0 || u.info.x > 0.5);
    let silk = roughOut < 0.64 && (u.layer.w == 3.0 || u.info.x > 0.5);
    let pleat = u.layer.w == 1.0 && !knit && !silk;
    let texel = 1.0 / dim;
    let span = select(select(4.0, 6.0, pleat), 1.6, knit);
    let level = max(lod, select(select(1.65, 2.25, pleat), 0.55, knit));
    let dx = vec2f(span * texel.x, 0.0);
    let dy = vec2f(0.0, span * texel.y);
    let left = textureSampleLevel(uTex,uSampler,in.uv-dx,level);
    let right = textureSampleLevel(uTex,uSampler,in.uv+dx,level);
    let top = textureSampleLevel(uTex,uSampler,in.uv-dy,level);
    let bottom = textureSampleLevel(uTex,uSampler,in.uv+dy,level);
    let interior = smoothstep(0.86, 0.998, min(min(left.a,right.a),min(top.a,bottom.a)));
    let grad = vec2f(dot(left.rgb-right.rgb,LUMA),dot(bottom.rgb-top.rgb,LUMA));
    let yarn = grad / (0.24 + dot(c.rgb,LUMA) + 4.5 * length(grad));
    let broad = textureSampleLevel(uTex,uSampler,in.uv,max(3.2,lod));
    let valley = dot(broad.rgb*c.a - c.rgb*broad.a,LUMA);
    // Follow folds in the painted layer, even if several pleats share a cell.
    let stepX = vec2f(texel.x * select(12.0, 21.0, pleat), 0.0);
    let stepY = vec2f(0.0, texel.y * 14.0);
    let wide = max(lod,3.35);
    let l = textureSampleLevel(uTex,uSampler,in.uv-stepX,wide);
    let h = textureSampleLevel(uTex,uSampler,in.uv+stepX,wide);
    let t = textureSampleLevel(uTex,uSampler,in.uv-stepY,wide);
    let b = textureSampleLevel(uTex,uSampler,in.uv+stepY,wide);
    let foldGradient = vec2f(dot(l.rgb*h.a-h.rgb*l.a,LUMA), dot(b.rgb*t.a-t.rgb*b.a,LUMA));
    let ridge = foldGradient / (0.18 + dot(broad.rgb,LUMA) + 1.55*length(foldGradient));
    let center = dot(broad.rgb,LUMA);
    let groove = dot(l.rgb + h.rgb + t.rgb + b.rgb, LUMA) * broad.a - center * (l.a + h.a + t.a + b.a);
    let cavity = clamp(select(3.0,1.2,pleat)*valley + 1.2*groove,-1.0,1.0);
    let flex = in.flex * (1.0 + 0.60*cavity) + vec2f(n.y,-n.x)*in.flex.x;
    var tilt = yarn*1.2 + ridge*0.88 + flex*1.15;
    var kind = 0.0;
    if (knit) {
      kind = 1.0;
      tilt = yarn*1.35 + ridge*0.78 + flex*1.14;
    } else if (silk) {
      kind = 2.0;
      tilt = yarn*0.75 + ridge*1.55 + flex*3.25;
    } else if (pleat && (hasMat || u.info.x > 0.5)) {
      kind = 3.0;
      let turn = flex.x + 0.52*flex.y;
      let roll = turn * (1.35 + 2.5*cavity + 4.0*ridge.x);
      tilt = yarn*0.57 + vec2f(ridge.x*2.6 + roll, ridge.y*0.72 + flex.y*1.2);
    }
    if (!silk) {
      let pitch = 1.35 * texel;
      let src = c.rgb / max(c.a, 0.02);
      let thread = brushSlope(in.uv, pitch, max(lod,0.35), src);
      tilt += thread * (0.38 / (0.28 + length(thread)));
    }
    let slope = tilt / sqrt(1.0 + dot(tilt,tilt));
    let finish = (kind + 0.5 + cavity*0.46)*0.25;
    let mattePanel = hasMat && u.info.x < 0.5 && (pleat || u.layer.w == 2.0);
    let coverage = interior * select(1.0, smoothstep(0.80, 0.90, roughOut), mattePanel);
    out.textile = vec4f(0.5 + 0.5*slope, finish, coverage);
  }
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
  // Keep receiver order even when an IR layer cannot cast. Hair has no
  // metalness and other materials do not need a strand tangent.
  if (isHairLayer && u.info.z < 0.5) { out.depth.g = u.layer.x * a; }
  let auxiliary = select(tEnc, vec2f(u.layer.x, 0.5), !isHairLayer && u.info.z < 0.5);
  out.aux = vec4f(auxiliary * a, hairOut * a, a);
  // FX.b holds curvature on hair and transmission on accessories. On the torso
  // the same slot marks continuity across the neck / painted chest split.
  let fxB = select(flowCurv, 1.0, u.layer.z > 0.5);
  out.fx = vec4f(isAcc * a, u.layer.x * u.info.z * a, fxB * a, a);
  return out;
}
`;
