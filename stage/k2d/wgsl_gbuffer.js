import { SURFACE_WGSL } from './wgsl_surface.js';

export const GBUF_WGSL = `
struct GbufUniforms {
  view: vec4f,
  sel1: vec4f,
  sel2: vec4f,
  rect: vec4f,
  rotAlpha: vec4f,
  faceCenter: vec4f,
  cuvRoll: vec4f,
  reserved: vec4f,
  extra: vec4f,
  layer: vec4f, // x = ordered surface, y = live draw opacity, z = torso or neck
  look: vec4f, // mode, eye midpoint in canvas UV, face height
  material: vec4f, // roughness, metalness, sheen, transmission
  info: vec4f, // authored IR, conductor, casts
};

@group(0) @binding(0) var<uniform> u: GbufUniforms;
@group(0) @binding(1) var uSampler: sampler;
@group(0) @binding(2) var uMaskTex: texture_2d<f32>;
@group(0) @binding(3) var uForm: texture_2d<f32>;
@group(1) @binding(0) var uTex: texture_2d<f32>;
@group(2) @binding(0) var uStrand: texture_2d<f32>;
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
  let isSkinOut = select(0.0, 1.0, matType > 1.5 && matType < 4.5);
  let isHairLayer = matType > 0.5 && matType < 1.5;
  let isAcc = min(1.0, u.extra.x);
  let layerAspect = max(0.05, u.extra.w);
  let ms = u.material.y * u.info.y;
  let roughOut = u.material.x;
  var sheenOut = u.material.z;
  let local = (in.uv - 0.5)*vec2f(0.42,-0.42);
  var form = vec4f(0.5 + local, 0.5-dot(local,local), 1.0);
  if (u.faceCenter.z > 0.5) {
    form = textureSampleLevel(uForm, uSampler, in.uv, 0.0);
    if (isAcc > 0.5) {
      let depthSize = ceil(dim * 0.25);
      let formSize = vec2f(textureDimensions(uForm));
      if (any(formSize > depthSize)) {
        // Preserve the original 8-bit bilinear weights across the UV rescale.
        let depthTexel = round(in.uv * depthSize * 256.0) / 256.0;
        form.b = textureSampleLevel(uForm, uSampler, depthTexel / formSize, 0.0).b;
      }
    }
  }
  let ds = form.b;
  let aoOut = form.a;
  let xy = form.rg*2.0-1.0;
  var n = normalize(vec3f(xy, sqrt(max(0.025,1.0-dot(xy,xy)))));
  let yaw = u.rotAlpha.x;
  let pitch = u.rotAlpha.y;
  let roll = u.rotAlpha.z;
  if (abs(yaw) + abs(pitch) + abs(roll) > 0.001) {
    let cy = cos(yaw); let sy = sin(yaw);
    let nx1 = n.x * cy + n.z * sy;
    let nz1 = -n.x * sy + n.z * cy;
    let cp = cos(pitch); let sp = sin(pitch);
    let ny2 = n.y * cp + nz1 * sp;
    let nz2 = -n.y * sp + nz1 * cp;
    let cr = cos(roll); let sr = sin(roll);
    n = normalize(vec3f(nx1 * cr - ny2 * sr, nx1 * sr + ny2 * cr, nz2));
  }
  var t2 = vec2f(0.0, -1.0);
  var flowCurv = 0.5;
  if (isHairLayer) {
    var axis = normalize(vec2f((in.uv.x - 0.5)*0.85, max(0.35,in.uv.y)));
    if (u.extra.z > 0.5) {
      let strand = textureSampleLevel(uStrand, uSampler, in.uv, 0.0);
      let tangent = strand.rg*2.0-1.0;
      if (dot(tangent,tangent) > 0.01) { axis = normalize(tangent); }
      flowCurv = strand.b;
      sheenOut *= strand.a;
    }
    let txImg = axis.x;
    let tyImg = axis.y;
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
    let rest = vec2f(txImg,-tyImg);
    let rot = vec2f(dot(rest,t2),rest.x*t2.y-rest.y*t2.x);
    n = vec3f(mat2x2f(rot,vec2f(-rot.y,rot.x))*n.xy,n.z);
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
  let dVal = clamp(ds - yaw * (cuv.x - 0.5) * 0.14 + pitch * (cuv.y - 0.5) * 0.12, 0.0, 1.0);
  var out: GbufOut;
  let nEnc = n * 0.5 + vec3f(0.5);
  out.textile = vec4f(0.0);
  if (u.layer.w > 0.5 && isSkinOut < 0.02 && ms < 0.16 && a > 0.985) {
    let kind = select(floor(u.layer.w + 0.1), 0.0, u.layer.w > 3.5);
    let satin = kind == 2.0;
    let pleat = kind == 3.0;
    let pStep = select(clamp(scale * 1.85, 1.5, 3.4), clamp(scale * 2.8, 2.4, 4.8), satin);
    let tapLod = select(0.5, 1.35, satin);
    let dxUV = vec2f(dux, dvx) * pStep;
    let dyUV = vec2f(duy, dvy) * pStep;
    let lC = dot(c.rgb / max(0.02, c.a), LUMA);
    let sL = textureSampleLevel(uTex, uSampler, in.uv - dxUV, tapLod);
    let sR = textureSampleLevel(uTex, uSampler, in.uv + dxUV, tapLod);
    let sT = textureSampleLevel(uTex, uSampler, in.uv - dyUV, tapLod);
    let sB = textureSampleLevel(uTex, uSampler, in.uv + dyUV, tapLod);
    let validTap = smoothstep(0.82, 0.98, min(min(sL.a, sR.a), min(sT.a, sB.a)));
    let lL = dot(sL.rgb / max(0.02, sL.a), LUMA);
    let lR = dot(sR.rgb / max(0.02, sR.a), LUMA);
    let lT = dot(sT.rgb / max(0.02, sT.a), LUMA);
    let lB = dot(sB.rgb / max(0.02, sB.a), LUMA);
    let reliefW = validTap * smoothstep(0.04, 0.20, lC) * smoothstep(0.03, 0.16, min(min(lL, lR), min(lT, lB)));
    let microScale = select(select(select(1.45, 2.25, pleat), 2.00, kind == 1.0), 1.15, satin);
    let microAmp = select(0.46, 0.30, satin);
    let microTilt = tanh(vec2f(lL - lR, lB - lT) * microScale) * (microAmp * reliefW);
    let microCav = clamp((0.25 * (lL + lR + lT + lB) - lC) * select(2.6, 4.0, kind == 1.0 || pleat), 0.0, 0.70) * reliefW;
    let cavity = clamp(5.0 * (1.0 - aoOut) + microCav * select(0.76, 0.45, satin), 0.0, 1.0);
    let flexIn = select(vec2f(0.0), in.flex, u.info.w > 0.5);
    let flex = flexIn * (1.0 + 0.60 * cavity) + vec2f(n.y, -n.x) * flexIn.x;
    var tilt = n.xy * 0.72 + microTilt + flex * select(1.14, 3.25, satin);
    if (pleat) {
      let turn = flex.x + 0.52 * flex.y;
      tilt = vec2f(n.x * 1.28 + microTilt.x * 1.35 + turn * (1.35 + 2.5 * cavity + 2.0 * n.x), n.y * 0.72 + microTilt.y * 0.80 + flex.y * 1.2);
    }
    let slope = tilt / sqrt(1.0 + dot(tilt, tilt));
    let finish = (kind + 0.5 + cavity * 0.46) * 0.25;
    out.textile = vec4f(0.5 + 0.5 * slope, finish, 1.0);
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
  // FX.b holds tangent shift on hair and transmission on accessories. On the torso
  // the same slot marks continuity across the neck / painted chest split.
  let fxB = select(flowCurv, 1.0, u.layer.z > 0.5);
  out.fx = vec4f(isAcc * a, u.layer.x * u.info.z * a, fxB * a, a);
  return out;
}
`;
