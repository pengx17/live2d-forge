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

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  var c = textureSample(uTex, uSampler, in.uv);
  let mode = u.params.x;
  let alpha = u.tintAlpha.a;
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

const GBUF_WGSL = `
struct GbufUniforms {
  view: vec4f,
  sel1: vec4f,
  sel2: vec4f,
  rect: vec4f,
  rotAlpha: vec4f,
};

@group(0) @binding(0) var<uniform> u: GbufUniforms;
@group(0) @binding(1) var uSampler: sampler;
@group(0) @binding(2) var uMaskTex: texture_2d<f32>;
@group(0) @binding(3) var uNormMap: texture_2d<f32>;
@group(0) @binding(4) var uDepthMap: texture_2d<f32>;
@group(1) @binding(0) var uTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) scr: vec2f,
  @location(2) cuv: vec2f,
};

struct GbufOut {
  @location(0) norm: vec4f,
  @location(1) depth: vec4f,
};

@vertex
fn vs_gbuf(@location(0) aPos: vec2f, @location(1) aUV: vec2f) -> VSOut {
  let p = vec2f((aPos.x - u.view.x) * u.view.z, -(aPos.y - u.view.y) * u.view.w);
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  out.uv = aUV;
  out.scr = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  out.cuv = u.rect.xy + aUV * u.rect.zw;
  return out;
}

@fragment
fn fs_gbuf(in: VSOut) -> GbufOut {
  let c = textureSampleLevel(uTex, uSampler, in.uv, 0.0);
  var f = 1.0;
  let s1 = dot(u.sel1, vec4f(1.0));
  let s2 = dot(u.sel2, vec4f(1.0));
  let invFace = u.rotAlpha.w;
  if (s1 > 0.5 || s2 > 0.5 || invFace > 0.5) {
    let m = textureSampleLevel(uMaskTex, uSampler, clamp(in.scr, vec2f(0.0), vec2f(1.0)), 0.0);
    if (s1 > 0.5) { f *= dot(m, u.sel1); }
    if (s2 > 0.5) { f *= dot(m, u.sel2); }
    if (invFace > 0.5) { f *= (1.0 - m.r); }
  }
  let a = c.a * f;
  if (a < 0.025) {
    discard;
  }
  let cuv = clamp(in.cuv, vec2f(0.001), vec2f(0.999));
  let ns = textureSampleLevel(uNormMap, uSampler, cuv, 0.0).rgb;
  let ds = textureSampleLevel(uDepthMap, uSampler, cuv, 0.0).r;
  var n = ns * 2.0 - vec3f(1.0);
  let nlen = length(n);
  if (nlen < 0.1) {
    n = vec3f(0.0, 0.0, 1.0);
  } else {
    n = n / nlen;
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
  let dVal = clamp(ds + yaw * (cuv.x - 0.5) * 0.14 - pitch * (cuv.y - 0.5) * 0.10, 0.0, 1.0);
  var out: GbufOut;
  let nEnc = n * 0.5 + vec3f(0.5);
  out.norm = vec4f(nEnc * a, a);
  out.depth = vec4f(dVal * a, dVal * a, dVal * a, a);
  return out;
}
`;

const RELIGHT_POST_WGSL = `
struct RelightUniforms {
  flags: vec4f,      // x=viewMode(0=color,1=depth,2=norm), y=hasMaps, z=aspect, w=hasBg(0=none,1=img,2=dark)
  relight0: vec4f,  // x=relightStr, y=ambient, z=sunIntensity, w=specular
  relight1: vec4f,  // x=rimIntensity, y=rimThresh, z=lightThresh, w=bgAspect
  dirVec: vec4f,    // xyz=dirXYZ(world/sun), w=dirIntensity
  dirCol: vec4f,    // rgb=dirColor, w=dirEnabled
  godRay: vec4f,    // x=godRayStr, y=godRayShadow, z=parallaxX, w=parallaxY
  orbPos0: vec4f,   // x=u, y=v, z=depthZ, w=intensity
  orbCol0: vec4f,   // rgb=color, w=enabled
  orbPos1: vec4f,
  orbCol1: vec4f,
  orbPos2: vec4f,
  orbCol2: vec4f,
  orbPos3: vec4f,
  orbCol3: vec4f,
};

@group(0) @binding(0) var<uniform> r: RelightUniforms;
@group(0) @binding(1) var rSampler: sampler;
@group(0) @binding(2) var uSceneColor: texture_2d<f32>;
@group(0) @binding(3) var uGbufNorm: texture_2d<f32>;
@group(0) @binding(4) var uGbufDepth: texture_2d<f32>;
@group(0) @binding(5) var uBgTex: texture_2d<f32>;

struct POut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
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

fn ignHash(p: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

fn evalPointOrb(
  orbPos: vec4f,
  orbCol: vec4f,
  uv: vec2f,
  aspect: f32,
  N: vec3f,
  D: f32,
  baseRgb: vec3f,
  lightThresh: f32,
  specStr: f32,
  lineProtect: f32
) -> vec3f {
  if (orbCol.w < 0.5 || orbPos.w <= 0.001) { return vec3f(0.0); }
  let dxy = (orbPos.xy - uv) * vec2f(aspect, 1.0);
  // Flip Y so positive Y points UP in OpenGL normal space
  let dz = (orbPos.z - D) * 0.72;
  let toL = vec3f(dxy.x, -dxy.y, dz);
  let dist2 = dot(toL, toL);
  let dist = sqrt(max(dist2, 0.0004));
  let L = toL / dist;
  let att = orbPos.w / (1.0 + dist2 * 15.5);
  let rawDot = dot(N, L);
  let cel = smoothstep(lightThresh - 0.18, lightThresh + 0.34, rawDot);
  let wrap = max(0.0, rawDot * 0.5 + 0.5);
  let shade = (cel * 0.62 + wrap * 0.38) * lineProtect;
  let H = normalize(L + vec3f(0.0, 0.0, 1.0));
  let spec = pow(max(dot(N, H), 0.0), 32.0) * specStr * 0.42;
  let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
  let hiRoom = 1.0 - 0.62 * smoothstep(0.66, 0.96, luma);
  let body = (0.28 + 0.72 * baseRgb) * shade * hiRoom + vec3f(spec);
  return orbCol.rgb * att * body * 0.48;
}

fn evalOrbHalo(orbPos: vec4f, orbCol: vec4f, uv: vec2f, aspect: f32) -> vec3f {
  if (orbCol.w < 0.5 || orbPos.w <= 0.001) { return vec3f(0.0); }
  let dxy = (orbPos.xy - uv) * vec2f(aspect, 1.0);
  let d = length(dxy);
  let halo = exp(-d * 9.5) * 0.18 * min(orbPos.w, 2.8);
  let core = exp(-d * 36.0) * 0.42 * min(orbPos.w, 2.2);
  return orbCol.rgb * halo + mix(orbCol.rgb, vec3f(1.0), 0.65) * core;
}

@fragment
fn fs_post(in: POut) -> @location(0) vec4f {
  let uv = in.uv;
  let aspect = r.flags.z;
  let sc = textureSampleLevel(uSceneColor, rSampler, uv, 0.0);
  let a = clamp(sc.a, 0.0, 1.0);
  let hasMaps = r.flags.y > 0.5;
  let viewMode = r.flags.x;

  // Decode deformed normal & depth (with real-time silhouette fallback if character has no NB3 maps)
  var N = vec3f(0.0, 0.0, 1.0);
  var D = 0.55;
  if (hasMaps) {
    let gn = textureSampleLevel(uGbufNorm, rSampler, uv, 0.0);
    let gd = textureSampleLevel(uGbufDepth, rSampler, uv, 0.0);
    if (gn.a > 0.01) {
      let nDec = (gn.rgb / gn.a) * 2.0 - vec3f(1.0);
      let nl = length(nDec);
      N = select(vec3f(0.0, 0.0, 1.0), nDec / nl, nl > 0.05);
    }
    if (gd.a > 0.01) {
      D = clamp(gd.r / gd.a, 0.0, 1.0);
    }
  } else if (a > 0.01) {
    let eps = vec2f(0.0045 / max(0.5, aspect), 0.0045);
    let aR = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(eps.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aL = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(eps.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aU = textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, eps.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let aD = textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, eps.y), vec2f(0.0), vec2f(1.0)), 0.0).a;
    let lR = dot(textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(eps.x * 0.5, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.3, 0.59, 0.11));
    let lL = dot(textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(eps.x * 0.5, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.3, 0.59, 0.11));
    let lU = dot(textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, eps.y * 0.5), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.3, 0.59, 0.11));
    let lD = dot(textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, eps.y * 0.5), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.3, 0.59, 0.11));
    let gx = (aL - aR) * 1.45 + (lL - lR) * 0.55;
    let gy = (aD - aU) * 1.45 + (lD - lU) * 0.55;
    N = normalize(vec3f(gx, gy, 0.82));
    D = clamp(0.45 + 0.40 * (1.0 - length(uv - vec2f(0.5, 0.45)) * 0.9), 0.15, 0.92);
  }

  // Inspection views: Depth / Normals (matching @de_nier_ai viewer tabs)
  if (viewMode > 0.5 && viewMode < 1.5) {
    let bg = vec3f(0.04, 0.04, 0.05);
    let col = mix(bg, vec3f(D), a);
    return vec4f(col, 1.0);
  }
  if (viewMode >= 1.5) {
    let bg = vec3f(0.04, 0.04, 0.05);
    let col = mix(bg, N * 0.5 + vec3f(0.5), a);
    return vec4f(col, 1.0);
  }

  // Background sampling (0=transparent stage default, 1=scene image, 2=dark studio)
  let bgMode = r.flags.w;
  var hasBgOpaque = bgMode > 0.5;
  var bgRgb = vec3f(0.0);
  var bgUV = coverUV(uv, aspect, r.relight1.w, r.godRay.z, r.godRay.w);
  if (bgMode > 0.5 && bgMode < 1.5) {
    let rawBg = textureSampleLevel(uBgTex, rSampler, bgUV, 0.0).rgb;
    bgRgb = pow(clamp(rawBg, vec3f(0.0), vec3f(1.0)), vec3f(1.08)) * 0.80;
  } else if (bgMode >= 1.5) {
    let rDist = length((uv - vec2f(0.5, 0.44)) * vec2f(aspect * 0.72, 1.0));
    bgRgb = mix(vec3f(0.09, 0.075, 0.115), vec3f(0.025, 0.025, 0.038), smoothstep(0.05, 0.95, rDist));
  }

  // Volumetric God Rays + Silhouette Shadow Columns (screen-space radial raymarch from directional window light)
  let dirOn = r.dirCol.w > 0.5;
  let dirLen = max(0.001, length(r.dirVec.xyz));
  let Lsun = r.dirVec.xyz / dirLen;
  let dirInt = r.dirVec.w;
  let dirCol = r.dirCol.rgb;
  let grStr = r.godRay.x;
  let grShad = r.godRay.y;

  var rayShaft = 0.0;
  var rayShadow = 0.0;
  if (dirOn && (grStr > 0.005 || grShad > 0.005)) {
    let sunUV = vec2f(0.5 + clamp(r.dirVec.x, -1.2, 1.2) * 0.40, 0.5 - clamp(r.dirVec.y, -1.2, 1.2) * 0.42);
    let delta = (sunUV - uv) / 34.0;
    let dither = ignHash(in.pos.xy);
    var curUV = uv + delta * dither;
    var weight = 1.0;
    var wSum = 0.0;
    for (var s: i32 = 0; s < 34; s = s + 1) {
      let inBounds = curUV.x >= 0.0 && curUV.x <= 1.0 && curUV.y >= 0.0 && curUV.y <= 1.0;
      if (inBounds) {
        let occ = textureSampleLevel(uSceneColor, rSampler, curUV, 0.0).a;
        var srcLuma = 0.65;
        if (bgMode > 0.5 && bgMode < 1.5) {
          let sBgUV = coverUV(curUV, aspect, r.relight1.w, r.godRay.z, r.godRay.w);
          let bC = textureSampleLevel(uBgTex, rSampler, sBgUV, 0.0).rgb;
          let bl = dot(bC, vec3f(0.299, 0.587, 0.114));
          srcLuma = 0.25 + 1.15 * smoothstep(0.32, 0.90, bl);
        } else {
          let sd = length((curUV - sunUV) * vec2f(aspect, 1.0));
          srcLuma = 0.08 + 1.15 * exp(-sd * 3.8);
        }
        let openAir = 1.0 - occ;
        rayShaft += weight * openAir * srcLuma;
        rayShadow += weight * occ;
      }
      wSum += weight;
      weight *= 0.942;
      curUV += delta;
    }
    let normF = 1.0 / max(0.001, wSum);
    rayShaft *= normF;
    rayShadow *= normF;
    let sunDist = length((uv - sunUV) * vec2f(aspect, 1.0));
    let sunBeamFalloff = exp(-sunDist * 0.85);
    rayShaft *= (0.45 + 0.85 * sunBeamFalloff);
    rayShadow *= (0.35 + 0.65 * sunBeamFalloff);
  }

  // Apply shadow beams & god rays onto background
  if (hasBgOpaque) {
    bgRgb *= (1.0 - clamp(rayShadow * grShad * 0.72, 0.0, 0.62));
    bgRgb += dirCol * rayShaft * grStr * dirInt * select(0.56, 0.68, bgMode < 1.5);
    // Soft room glow from point orbs behind/around character
    let bgOrb = evalOrbHalo(r.orbPos0, r.orbCol0, uv, aspect) +
                evalOrbHalo(r.orbPos1, r.orbCol1, uv, aspect) +
                evalOrbHalo(r.orbPos2, r.orbCol2, uv, aspect) +
                evalOrbHalo(r.orbPos3, r.orbCol3, uv, aspect);
    bgRgb += bgOrb * 0.28;
  }

  // Character 2D-Safe Cel / Threshold Relighting
  var charRgb = vec3f(0.0);
  if (a > 0.002) {
    let baseRgb = clamp(sc.rgb / a, vec3f(0.0), vec3f(1.0));
    let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
    let lineProtect = smoothstep(0.05, 0.22, luma);
    // Preserve highlight headroom on already-bright pale 2D anime skin so face never blows out to flat white!
    let hiRoom = 1.0 - 0.66 * smoothstep(0.68, 0.96, luma);

    let relStr = r.relight0.x;
    let amb = r.relight0.y;
    let sunInt = r.relight0.z;
    let specStr = r.relight0.w;
    let rimInt = r.relight1.x;
    let rimThresh = r.relight1.y;
    let lightThresh = r.relight1.z;

    // Silhouette edge softness for hair-tip backlight rim
    let re = vec2f(0.0038 / max(0.5, aspect), 0.0038);
    let aMin = min(
      min(textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(re.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a,
          textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(re.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).a),
      min(textureSampleLevel(uSceneColor, rSampler, clamp(uv + vec2f(0.0, re.y), vec2f(0.0), vec2f(1.0)), 0.0).a,
          textureSampleLevel(uSceneColor, rSampler, clamp(uv - vec2f(0.0, re.y), vec2f(0.0), vec2f(1.0)), 0.0).a)
    );
    let edgeMask = 1.0 - smoothstep(0.18, 0.96, aMin);

    // 1. Directional light (2D cel band, NEVER gray 3D wax and NEVER chalky overexposure!)
    var litRgb = baseRgb;
    if (dirOn) {
      let ndotl = dot(N, Lsun);
      let cel = smoothstep(lightThresh - 0.14, lightThresh + 0.18, ndotl);
      let shadowTint = mix(vec3f(0.74, 0.77, 0.89), vec3f(1.0), 0.24 + 0.76 * cel);
      let sunBoost = dirCol * (cel * sunInt * dirInt * 0.56 * lineProtect * hiRoom);
      let relit = baseRgb * (shadowTint + vec3f(amb)) + baseRgb * sunBoost;
      litRgb = mix(baseRgb, relit, clamp(relStr * 1.45, 0.0, 1.0));

      // Crisp Anime Rim Light facing the directional light (strongest on hair & shoulder silhouette)
      let fresnel = 1.0 - clamp(N.z, 0.0, 1.0);
      let nxyLen = length(N.xy);
      let lxyLen = length(Lsun.xy);
      var rimDir = 0.65;
      if (nxyLen > 0.05 && lxyLen > 0.05) {
        rimDir = smoothstep(-0.35, 0.78, dot(N.xy / nxyLen, Lsun.xy / lxyLen));
      }
      let backBias = clamp(0.65 - Lsun.z * 0.45, 0.35, 1.25);
      let rimSignal = fresnel * 0.70 + edgeMask * 0.52;
      let rimBand = smoothstep(rimThresh - 0.16, rimThresh + 0.06, rimSignal);
      let rimGlow = dirCol * rimBand * rimDir * backBias * rimInt * (0.45 + 0.55 * dirInt) * lineProtect * (0.45 + 0.55 * hiRoom);
      litRgb += rimGlow * (0.42 + 0.58 * baseRgb);

      // Optional specular (0.00 by default -> zero wax!)
      if (specStr > 0.002) {
        let H = normalize(Lsun + vec3f(0.0, 0.0, 1.0));
        let sp = pow(max(dot(N, H), 0.0), 36.0) * specStr * dirInt * 0.50 * lineProtect;
        litRgb += dirCol * sp;
      }

      // Delicate warm atmospheric light-wrap along backlit edges ONLY (keeps face crisp!)
      let wrapAmt = rayShaft * grStr * dirInt * (0.04 + 0.16 * edgeMask) * (0.35 + 0.65 * hiRoom);
      litRgb += dirCol * wrapAmt * (0.35 + 0.65 * baseRgb);
    }

    // 2. Interactive 3D Point Light Orbs
    litRgb += evalPointOrb(r.orbPos0, r.orbCol0, uv, aspect, N, D, baseRgb, lightThresh, specStr, lineProtect);
    litRgb += evalPointOrb(r.orbPos1, r.orbCol1, uv, aspect, N, D, baseRgb, lightThresh, specStr, lineProtect);
    litRgb += evalPointOrb(r.orbPos2, r.orbCol2, uv, aspect, N, D, baseRgb, lightThresh, specStr, lineProtect);
    litRgb += evalPointOrb(r.orbPos3, r.orbCol3, uv, aspect, N, D, baseRgb, lightThresh, specStr, lineProtect);

    // Smooth highlight shoulder rolloff preserving 2D skin tone & eye detail
    let over = max(litRgb - vec3f(0.84), vec3f(0.0));
    charRgb = min(litRgb, vec3f(0.84)) + over / (vec3f(1.0) + over * 2.2);
  }

  // Front orb halo glow (subtle additive bloom where orbs sit in front of the character)
  let frontOrbHalo =
    (select(vec3f(0.0), evalOrbHalo(r.orbPos0, r.orbCol0, uv, aspect), r.orbPos0.z >= D - 0.12)) +
    (select(vec3f(0.0), evalOrbHalo(r.orbPos1, r.orbCol1, uv, aspect), r.orbPos1.z >= D - 0.12)) +
    (select(vec3f(0.0), evalOrbHalo(r.orbPos2, r.orbCol2, uv, aspect), r.orbPos2.z >= D - 0.12)) +
    (select(vec3f(0.0), evalOrbHalo(r.orbPos3, r.orbCol3, uv, aspect), r.orbPos3.z >= D - 0.12));

  if (hasBgOpaque) {
    var outRgb = mix(bgRgb, charRgb, a);
    // Add delicate foreground volumetric veil + orb halo
    if (dirOn && grStr > 0.005) {
      outRgb += dirCol * rayShaft * grStr * dirInt * 0.12;
    }
    outRgb += frontOrbHalo * 0.42;
    return vec4f(clamp(outRgb, vec3f(0.0), vec3f(1.0)), 1.0);
  } else {
    // Transparent backdrop mode (preserves standard stage CSS atmosphere!)
    let premulChar = clamp(charRgb, vec3f(0.0), vec3f(1.0)) * a;
    let rayAdd = select(vec3f(0.0), dirCol * rayShaft * grStr * dirInt * 0.36, dirOn && grStr > 0.005);
    let haloAdd = frontOrbHalo * 0.45 + rayAdd;
    let haloA = clamp(max(haloAdd.r, max(haloAdd.g, haloAdd.b)) * 0.7, 0.0, 1.0);
    let outA = clamp(a + haloA * (1.0 - a), 0.0, 1.0);
    let outRgb = clamp(premulChar + haloAdd * (1.0 - a * 0.65), vec3f(0.0), vec3f(1.0));
    return vec4f(outRgb, outA);
  }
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
  const device = await adapter.requestDevice();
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
    maskA: makePipeline('rgba8unorm', maxBlend, GPUColorWrite.ALPHA),
  };

  const gbufGroup0Layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const gbufPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [gbufGroup0Layout, group1Layout] }),
    vertex: { module: gbufMod, entryPoint: 'vs_gbuf', buffers: vertexBuffers },
    fragment: {
      module: gbufMod,
      entryPoint: 'fs_gbuf',
      targets: [
        { format: 'rgba8unorm', blend: premulBlend },
        { format: 'rgba8unorm', blend: premulBlend },
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });

  const relightLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 224 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const relightPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [relightLayout] }),
    vertex: { module: relightMod, entryPoint: 'vs_post' },
    fragment: { module: relightMod, entryPoint: 'fs_post', targets: [{ format: swapFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const relightUniformBuf = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const relightUniformData = new Float32Array(64);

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
  const dummyMaskBG0 = device.createBindGroup({
    layout: group0Layout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 80 } },
      { binding: 1, resource: linearSampler },
      { binding: 2, resource: dummyMaskTex.createView() },
    ],
  });

  let rtW = 2, rtH = 2;
  let maskTex = null, maskView = null, maskBG0 = null;
  let layerTex = null, layerView = null, layerTexBind = null;
  let sceneColorTex = null, sceneColorView = null;
  let gbufNormTex = null, gbufNormView = null;
  let gbufDepthTex = null, gbufDepthView = null;
  let relightNormTex = null, relightDepthTex = null, relightBgTex = null;
  let relightBgAspect = 4 / 3;
  let hasRelightMaps = false;
  let hasRelightBg = false;
  let gbufBG0 = null;
  let relightBG = null;
  let relightActive = false;

  function rebuildRelightBindGroups() {
    if (!maskView) return;
    gbufBG0 = device.createBindGroup({
      layout: gbufGroup0Layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 80 } },
        { binding: 1, resource: linearSampler },
        { binding: 2, resource: maskView },
        { binding: 3, resource: (relightNormTex || dummyNormTex).createView() },
        { binding: 4, resource: (relightDepthTex || dummyDepthTex).createView() },
      ],
    });
    if (sceneColorView && gbufNormView && gbufDepthView) {
      relightBG = device.createBindGroup({
        layout: relightLayout,
        entries: [
          { binding: 0, resource: { buffer: relightUniformBuf } },
          { binding: 1, resource: linearSampler },
          { binding: 2, resource: sceneColorView },
          { binding: 3, resource: gbufNormView },
          { binding: 4, resource: gbufDepthView },
          { binding: 5, resource: (relightBgTex || dummyDepthTex).createView() },
        ],
      });
    }
  }

  function ensureRelightTargets() {
    if (sceneColorTex && sceneColorTex.width === rtW && sceneColorTex.height === rtH) return;
    if (sceneColorTex) sceneColorTex.destroy();
    if (gbufNormTex) gbufNormTex.destroy();
    if (gbufDepthTex) gbufDepthTex.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    sceneColorTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    sceneColorView = sceneColorTex.createView();
    gbufNormTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufNormView = gbufNormTex.createView();
    gbufDepthTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufDepthView = gbufDepthTex.createView();
    rebuildRelightBindGroups();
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

  function setRelightMaps(normSource, depthSource) {
    if (relightNormTex) { try { relightNormTex.destroy(); } catch (_) {} relightNormTex = null; }
    if (relightDepthTex) { try { relightDepthTex.destroy(); } catch (_) {} relightDepthTex = null; }
    if (normSource && depthSource) {
      relightNormTex = uploadRawTex(normSource).tex;
      relightDepthTex = uploadRawTex(depthSource).tex;
      hasRelightMaps = true;
    } else {
      hasRelightMaps = false;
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
    if (maskTex) maskTex.destroy();
    if (layerTex) layerTex.destroy();
    maskTex = device.createTexture({
      size: [w, h],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    maskView = maskTex.createView();
    maskBG0 = device.createBindGroup({
      layout: group0Layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 80 } },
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
    layerTexBind = makeTexBind(layerTex);
    if (sceneColorTex) {
      sceneColorTex.destroy(); sceneColorTex = null;
      if (gbufNormTex) { gbufNormTex.destroy(); gbufNormTex = null; }
      if (gbufDepthTex) { gbufDepthTex.destroy(); gbufDepthTex = null; }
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
  let activeBG0 = null;
  let inLayerPass = false;
  let pendingStaticUploads = [];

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

  function beginFrame(view4, useRelight = false) {
    resizeTargets(canvas.width, canvas.height);
    relightActive = !!useRelight;
    if (relightActive) ensureRelightTargets();
    frameSeq++;
    drawCount = 0;
    dynFloatOffset = 0;
    pendingStaticUploads = [];
    currentView = view4;
    encoder = device.createCommandEncoder();
    swapView = ctx.getCurrentTexture().createView();
    mainPass = null;
    mainCleared = false;
    activePass = null;
    activePipe = null;
    activeBG0 = null;
    inLayerPass = false;
  }

  function beginMaskPass() {
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = encoder.beginRenderPass({
      colorAttachments: [{
        view: maskView,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    activePipe = null;
    activeBG0 = dummyMaskBG0;
  }

  function drawMask(channel, mesh, tex, alpha) {
    if (!mesh || mesh.count <= 0 || alpha <= 0.003) return;
    const pipe = channel === 0 ? pipelines.maskR : channel === 1 ? pipelines.maskG : channel === 2 ? pipelines.maskB : pipelines.maskA;
    const uOff = allocUniform(currentView, NONE_MASK, NONE_MASK, ONE_TINT, alpha, 2);
    if (uOff < 0) return;
    if (activePipe !== pipe) { activePass.setPipeline(pipe); activePipe = pipe; }
    activePass.setBindGroup(0, dummyMaskBG0, [uOff]);
    activePass.setBindGroup(1, tex.bg);
    if (mesh.dynFrame === frameSeq && mesh.dynOffset >= 0) {
      activePass.setVertexBuffer(0, dynVB, mesh.dynOffset, mesh.nv * 8);
    } else {
      activePass.setVertexBuffer(0, mesh.posBuf);
    }
    activePass.setVertexBuffer(1, mesh.uvBuf);
    activePass.setIndexBuffer(mesh.idxBuf, 'uint16');
    activePass.drawIndexed(mesh.count);
  }

  function endMaskPass() {
    if (activePass) { activePass.end(); activePass = null; }
    activePipe = null;
  }

  function ensureMainPass() {
    if (mainPass) return;
    mainPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: relightActive ? sceneColorView : swapView,
        loadOp: mainCleared ? 'load' : 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
    });
    mainCleared = true;
    activePass = mainPass;
    activePipe = null;
    activeBG0 = maskBG0;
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
    const bg0 = inLayerPass ? dummyMaskBG0 : maskBG0;
    if (activePipe !== pipe) { activePass.setPipeline(pipe); activePipe = pipe; }
    activePass.setBindGroup(0, bg0, [uOff]);
    activePass.setBindGroup(1, tex.bg);
    if (mesh.dynFrame === frameSeq && mesh.dynOffset >= 0) {
      activePass.setVertexBuffer(0, dynVB, mesh.dynOffset, mesh.nv * 8);
    } else {
      activePass.setVertexBuffer(0, mesh.posBuf);
    }
    activePass.setVertexBuffer(1, mesh.uvBuf);
    activePass.setIndexBuffer(mesh.idxBuf, 'uint16');
    activePass.drawIndexed(mesh.count);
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
    activePass.setBindGroup(0, maskBG0, [uOff]);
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
        view: layerView,
        loadOp: 'clear',
        storeOp: 'store',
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

  function beginGbufPass() {
    if (!relightActive || !hasRelightMaps) return false;
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = encoder.beginRenderPass({
      colorAttachments: [
        { view: gbufNormView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: gbufDepthView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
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
    const off = drawCount * (UNIFORM_STRIDE / 4);
    const s = uniformStage;
    s[off] = currentView[0]; s[off + 1] = currentView[1]; s[off + 2] = currentView[2]; s[off + 3] = currentView[3];
    s[off + 4] = sel1[0]; s[off + 5] = sel1[1]; s[off + 6] = sel1[2]; s[off + 7] = sel1[3];
    s[off + 8] = sel2[0]; s[off + 9] = sel2[1]; s[off + 10] = sel2[2]; s[off + 11] = sel2[3];
    s[off + 12] = rect4[0]; s[off + 13] = rect4[1]; s[off + 14] = rect4[2]; s[off + 15] = rect4[3];
    s[off + 16] = rot3[0]; s[off + 17] = rot3[1]; s[off + 18] = rot3[2]; s[off + 19] = invFace;
    const uOff = drawCount * UNIFORM_STRIDE;
    drawCount++;
    activePass.setBindGroup(0, gbufBG0, [uOff]);
    activePass.setBindGroup(1, tex.bg);
    if (mesh.dynFrame === frameSeq && mesh.dynOffset >= 0) {
      activePass.setVertexBuffer(0, dynVB, mesh.dynOffset, mesh.nv * 8);
    } else {
      activePass.setVertexBuffer(0, mesh.posBuf);
    }
    activePass.setVertexBuffer(1, mesh.uvBuf);
    activePass.setIndexBuffer(mesh.idxBuf, 'uint16');
    activePass.drawIndexed(mesh.count);
  }

  function endGbufPass() {
    if (activePass) { activePass.end(); activePass = null; }
    activePipe = null;
  }

  function endFrame(relightCfg = null) {
    if (!mainCleared) ensureMainPass();
    if (mainPass) { mainPass.end(); mainPass = null; }
    activePass = null;
    if (relightActive && relightCfg && relightBG) {
      const u = relightUniformData;
      const vm = relightCfg.viewMode === 'depth' ? 1 : relightCfg.viewMode === 'normals' ? 2 : 0;
      const bgM = relightCfg.bgMode === 'dark' ? 2 : (relightCfg.bgMode !== 'none' && hasRelightBg ? 1 : 0);
      u[0] = vm; u[1] = hasRelightMaps ? 1 : 0; u[2] = Math.max(1, rtW) / Math.max(1, rtH); u[3] = bgM;
      u[4] = relightCfg.relightStrength ?? 0.22;
      u[5] = relightCfg.ambient ?? 0.0;
      u[6] = relightCfg.sunIntensity ?? 0.65;
      u[7] = relightCfg.specular ?? 0.0;
      u[8] = relightCfg.rimIntensity ?? 0.42;
      u[9] = relightCfg.rimThreshold ?? 0.82;
      u[10] = relightCfg.lightThreshold ?? 0.09;
      u[11] = relightBgAspect;
      u[12] = relightCfg.dirX ?? -0.78;
      u[13] = relightCfg.dirY ?? 0.72;
      u[14] = relightCfg.dirZ ?? -0.65;
      u[15] = relightCfg.dirIntensity ?? 0.48;
      const dc = relightCfg.dirColor || [1.0, 0.94, 0.82];
      u[16] = dc[0]; u[17] = dc[1]; u[18] = dc[2]; u[19] = relightCfg.dirEnabled === false ? 0 : 1;
      u[20] = relightCfg.godRayStrength ?? 1.02;
      u[21] = relightCfg.godRayShadow ?? 0.36;
      u[22] = relightCfg.parallaxX ?? 0;
      u[23] = relightCfg.parallaxY ?? 0;
      const orbs = relightCfg.orbs || [];
      for (let i = 0; i < 4; i++) {
        const o = orbs[i];
        const b = 24 + i * 8;
        if (o && o.enabled !== false) {
          u[b] = o.x; u[b + 1] = o.y; u[b + 2] = o.z; u[b + 3] = o.intensity;
          u[b + 4] = o.color[0]; u[b + 5] = o.color[1]; u[b + 6] = o.color[2]; u[b + 7] = 1;
        } else {
          u[b] = 0.5; u[b + 1] = 0.5; u[b + 2] = 0.85; u[b + 3] = 0;
          u[b + 4] = 0; u[b + 5] = 0; u[b + 6] = 0; u[b + 7] = 0;
        }
      }
      device.queue.writeBuffer(relightUniformBuf, 0, u, 0, 56);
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
      postPass.end();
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
  }

  function dispose() {
    for (const t of trackedTextures) { try { t.destroy(); } catch (_) {} }
    trackedTextures.length = 0;
    for (const b of trackedBuffers) { try { b.destroy(); } catch (_) {} }
    trackedBuffers.length = 0;
    try { if (maskTex) maskTex.destroy(); } catch (_) {}
    try { if (layerTex) layerTex.destroy(); } catch (_) {}
    try { if (sceneColorTex) sceneColorTex.destroy(); } catch (_) {}
    try { if (gbufNormTex) gbufNormTex.destroy(); } catch (_) {}
    try { if (gbufDepthTex) gbufDepthTex.destroy(); } catch (_) {}
    try { if (relightNormTex) relightNormTex.destroy(); } catch (_) {}
    try { if (relightDepthTex) relightDepthTex.destroy(); } catch (_) {}
    try { if (relightBgTex) relightBgTex.destroy(); } catch (_) {}
    try { dummyMaskTex.destroy(); } catch (_) {}
    try { dummyNormTex.destroy(); } catch (_) {}
    try { dummyDepthTex.destroy(); } catch (_) {}
    try { uniformBuf.destroy(); } catch (_) {}
    try { relightUniformBuf.destroy(); } catch (_) {}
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
    endFrame,
    resizeTargets,
    dispose,
  };
}
