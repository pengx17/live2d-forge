export const SHADER_WGSL = `
struct Uniforms {
  view: vec4f,
  sel1: vec4f,
  sel2: vec4f,
  tintAlpha: vec4f,
  params: vec4f,
  eye: vec4f, // iris (+1) or sclera (-1), detail, far-eye occlusion, side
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
    if (u.eye.x != 0.0 && u.eye.y > 0.0) {
      let p = 2.0 * in.uv - 1.0;
      let inner = smoothstep(0.24, 0.92, -p.x * u.eye.w);
      var shade = 1.0 - 0.20 * inner * u.eye.z;
      if (u.eye.x > 0.0) {
        let up = vec2f(0.0, 0.085 * fwidth(in.scr.y) / max(fwidth(in.uv.y), 0.0001));
        let open = dot(textureSampleLevel(uMaskTex, uSampler, in.scr - up, 0.0), u.sel2);
        let r = length(p);
        let arc = smoothstep(0.10, 0.67, p.y) * (1.0 - smoothstep(0.06, 0.27, abs(r - 0.64)));
        shade += 0.31 * arc - 0.18 * (1.0 - open) - 0.10 * smoothstep(0.63, 0.94, r);
      } else {
        shade -= 0.16 * min(dot(p, p), 1.0);
      }
      c = vec4f(min(vec3f(c.a), c.rgb * mix(1.0, shade, u.eye.y)), c.a);
    }
  }
  c *= alpha * f;
  if (mode > 0.5) {
    return vec4f(vec3f(1.0 - c.a) + c.rgb, 1.0);
  }
  return c;
}
`;

export const MIP_WGSL = `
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
