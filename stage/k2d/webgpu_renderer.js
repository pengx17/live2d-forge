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
  faceCenter: vec4f,
  cuvRoll: vec4f,
};

@group(0) @binding(0) var<uniform> u: GbufUniforms;
@group(0) @binding(1) var uSampler: sampler;
@group(0) @binding(2) var uMaskTex: texture_2d<f32>;
@group(0) @binding(3) var uNormMap: texture_2d<f32>;
@group(0) @binding(4) var uDepthMap: texture_2d<f32>;
@group(0) @binding(5) var uMatMap: texture_2d<f32>;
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
  @location(2) mat: vec4f,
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

@fragment
fn fs_gbuf(in: VSOut) -> GbufOut {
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
  let a = c.a * f;
  if (a < 0.004) {
    discard;
  }
  let cuv = clamp(in.cuv, vec2f(0.001), vec2f(0.999));
  let ns = textureSampleLevel(uNormMap, uSampler, cuv, 0.0).rgb;
  let dm = textureSampleLevel(uDepthMap, uSampler, cuv, 0.0);
  let matS = textureSampleLevel(uMatMap, uSampler, cuv, 0.0);
  let hasMat = u.faceCenter.z > 0.5;
  var ds = max(dm.r, 0.28);
  let isSkinOut = select(0.0, 1.0, matType > 1.5);
  let isHairLayer = matType > 0.5 && matType < 1.5;
  let rawMetal = select(dm.g, matS.g, hasMat);
  let ms = select(rawMetal * (1.0 - isSkinOut), 0.0, isHairLayer);
  let roughOut = select(select(0.65, matS.r, hasMat), max(select(0.50, matS.r, hasMat), 0.44), isHairLayer);
  let sheenOut = select(select(0.55, matS.b, hasMat), min(select(0.58, matS.b, hasMat), 0.72), isHairLayer);
  let aoOut = select(1.0, matS.a, hasMat);
  var n = ns * 2.0 - vec3f(1.0);
  let nlen = length(n);
  if (nlen < 0.1) {
    n = vec3f(0.0, 0.0, 1.0);
  } else {
    n = n / nlen;
  }
  if (isHairLayer && rawMetal > 0.28) {
    // Strip baked earring/hairpin normal bump from hair layers behind swinging pendulum accessories.
    n = normalize(mix(n, vec3f(0.0, 0.08, 0.996), clamp((rawMetal - 0.28) * 2.2, 0.0, 0.92)));
  }
  // Face uses live analytical 3D ellipsoid normal + depth so static hair curls/earrings in the
  // flattened NB3 map NEVER stamp ghost imprints onto moving cheeks or jawline.
  if (matType > 2.5) {
    let fcx = select(0.50, u.faceCenter.x, u.faceCenter.x > 0.05);
    let fcy = select(0.65, u.faceCenter.y, u.faceCenter.y > 0.05);
    let fx = clamp((in.uv.x - fcx) * 1.15, -0.58, 0.58);
    let fy = clamp((fcy - in.uv.y) * 0.55 + 0.08, -0.10, 0.40);
    let fz = sqrt(max(0.45, 1.0 - fx * fx * 0.52 - fy * fy * 0.36));
    let nSphere = normalize(vec3f(fx, fy, fz));
    n = normalize(mix(n, nSphere, 0.62));
    ds = mix(max(dm.r, 0.35), 0.64 + 0.08 * fz, 0.40);
  } else if (matType > 1.5) {
    let nNeckSoft = normalize(vec3f(n.x * 0.66, max(n.y, 0.06), max(n.z, 0.80)));
    n = normalize(mix(n, nNeckSoft, 0.60));
    ds = mix(max(dm.r, 0.35), 0.66, 0.42);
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
  out.depth = vec4f(dVal * a, ms * a, isSkinOut * a, a);
  out.mat = vec4f(roughOut * a, sheenOut * a, aoOut * a, a);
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
};

@group(0) @binding(0) var<uniform> r: RelightUniforms;
@group(0) @binding(1) var rSampler: sampler;
@group(0) @binding(2) var uSceneColor: texture_2d<f32>;
@group(0) @binding(3) var uGbufNorm: texture_2d<f32>;
@group(0) @binding(4) var uGbufDepth: texture_2d<f32>;
@group(0) @binding(5) var uBgTex: texture_2d<f32>;
@group(0) @binding(6) var uMaskTex: texture_2d<f32>;
@group(0) @binding(7) var uGbufMat: texture_2d<f32>;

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
  if (peak <= 0.66) {
    return x;
  }
  let excess = peak - 0.66;
  let peakOut = 0.66 + excess / (1.0 + excess * 2.75);
  let scaled = x * (peakOut / max(peak, 0.0001));
  let lum = dot(scaled, vec3f(0.2126, 0.7152, 0.0722));
  return clamp(mix(scaled, vec3f(lum), smoothstep(0.84, 1.05, peakOut) * 0.18), vec3f(0.0), vec3f(1.0));
}

fn decodeNorm(gn: vec4f) -> vec3f {
  if (gn.a <= 0.01) {
    return vec3f(0.0, 0.0, 1.0);
  }
  let nDec = (gn.rgb / gn.a) * 2.0 - vec3f(1.0);
  let nl = length(nDec);
  return select(vec3f(0.0, 0.0, 1.0), nDec / nl, nl > 0.05);
}

// Smooth geometric multi-scale soft-area shadow (weighted average, NOT max-step):
// Eliminates 8px step-skipping ripple waves while keeping silky soft 3D shadows under bangs, chin, and arms.
fn marchSelfShadow(uv: vec2f, D: f32, L3: vec3f, aspect: f32) -> f32 {
  let dirUV = vec2f(L3.x / max(0.5, aspect), -L3.y);
  let zSlope = max(L3.z, 0.18) * 1.45;
  let dists = array<f32, 6>(0.0045, 0.0095, 0.0165, 0.0255, 0.0370, 0.0520);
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
        let hitW = smoothstep(0.038, 0.135, dz) * smoothstep(0.30, 0.16, dz);
        occSum += hitW * wts[s];
      }
    }
  }
  return 1.0 - clamp(occSum * 1.35, 0.0, 0.72);
}

@fragment
fn fs_post(in: POut) -> @location(0) vec4f {
  let uv = in.uv;
  let tSec = r.flags.x;
  let hasMaps = r.flags.y > 0.5;
  let aspect = r.flags.z;
  let bgMode = r.flags.w;
  let sc = textureSampleLevel(uSceneColor, rSampler, uv, 0.0);
  let a = clamp(sc.a, 0.0, 1.0);

  var N_sharp = vec3f(0.0, 0.0, 1.0);
  var D = 0.55;
  var metalRaw = 0.0;
  var matEnc = 0.0;
  var roughVal = 0.65;
  var sheenVal = 0.55;
  var bakedAO = 1.0;
  if (hasMaps) {
    let gn = textureSampleLevel(uGbufNorm, rSampler, uv, 0.0);
    let gd = textureSampleLevel(uGbufDepth, rSampler, uv, 0.0);
    let gm = textureSampleLevel(uGbufMat, rSampler, uv, 0.0);
    N_sharp = decodeNorm(gn);
    if (gd.a > 0.01) {
      D = clamp(gd.r / gd.a, 0.0, 1.0);
      metalRaw = clamp(gd.g / gd.a, 0.0, 1.0);
      matEnc = clamp(gd.b / gd.a, 0.0, 1.0);
    }
    if (gm.a > 0.01) {
      roughVal = clamp(gm.r / gm.a, 0.05, 1.0);
      sheenVal = clamp(gm.g / gm.a, 0.0, 1.0);
      bakedAO = clamp(gm.b / gm.a, 0.45, 1.0);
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
  let bgUV = coverUV(uv, aspect, r.matCfg.z, r.volCfg.z, r.volCfg.w);
  let vig = 1.0 - 0.34 * smoothstep(0.32, 0.98, length((uv - vec2f(0.5, 0.45)) * vec2f(aspect * 0.72, 1.0)));
  let lanOn = r.lanternPos.w > 0.005;

  // Far-field sun/moon direction in screen UV space (parallel-diagonal cinema rays from outside the frame,
  // never a radial point bulb exploding inside the room!)
  let rayOrigin = select(vec2f(-0.34, -0.36), vec2f(1.36, -0.42), bgMode >= 2.5);
  let toLightUV = rayOrigin - uv;
  let lightDirUV = toLightUV / max(0.001, length(toLightUV));

  if (bgMode > 0.5 && bgMode < 1.5) {
    let rawBg = textureSampleLevel(uBgTex, rSampler, bgUV, 0.0).rgb;
    bgRgb = pow(clamp(rawBg, vec3f(0.0), vec3f(1.0)), vec3f(1.12)) * r.matCfg.w * vig;
  } else if (bgMode >= 1.5 && bgMode < 2.5) {
    let cPos = select(r.keyDir.xy, r.lanternPos.xy, lanOn);
    let dGlow = length((uv - cPos) * vec2f(aspect * 0.78, 1.0));
    bgRgb = mix(vec3f(0.24, 0.125, 0.068), vec3f(0.018, 0.015, 0.026), smoothstep(0.04, 0.88, dGlow));
    bgRgb = screenBlend(bgRgb, vec3f(1.0, 0.62, 0.24) * exp(-dGlow * 6.5) * 0.26);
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

  // Far-field parallel-diagonal volumetric scattering:
  // In Golden mode, marches up-left along the true window sunlight angle and scatters ONLY from bright window glass panes,
  // softly attenuated by the character's live silhouette (zero backwards spokes, zero hard black cutout triangle!).
  // In Moon mode, softly streams high-altitude cloud-break moonlight down-left across the velvet sky.
  var volBeam = 0.0;
  var volShadow = 0.0;
  var volWrap = 0.0;
  if (rayStr > 0.005 || rayShad > 0.005) {
    let perp = vec2f(-lightDirUV.y / max(0.5, aspect), lightDirUV.x);
    if (bgMode > 0.5 && bgMode < 1.5) {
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
        // Soft wide window-aperture occlusion (2-tap lateral average gives natural feathered penumbra, never a harsh stencil)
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
      // Soft diagonal reach across the sunlit room (peaks mid-room, fades cleanly into far shadows)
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
      // Project pixel onto perpendicular axis of the parallel moonbeam -> natural soft parallel cloud-break shafts!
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

  var charRgb = vec3f(0.0);
  if (a > 0.002) {
    let baseRgb = clamp(sc.rgb / max(a, 0.012), vec3f(0.0), vec3f(1.0));
    let baseLin = toLinear(baseRgb);
    let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
    let lineProtect = smoothstep(0.07, 0.24, luma);
    // Gate all additive shading by solid coverage so anti-aliased fringe pixels NEVER produce chalky outlines!
    let solidAlpha = smoothstep(0.12, 0.72, a);

    // gbufDepth.b is a single continuous boolean (0=hair/cloth, 1=skin) -> ZERO intermediate enum-crust artifacts!
    // Live eye & face silhouettes come directly from uMaskTex (binding 6).
    let maskVal = textureSampleLevel(uMaskTex, rSampler, uv, 0.0);
    let skinLayer = clamp(matEnc, 0.0, 1.0);
    let faceLayer = clamp(maskVal.r * skinLayer, 0.0, 1.0);
    let eyeLayer = clamp(max(maskVal.g, maskVal.b), 0.0, 1.0) * smoothstep(0.35, 0.85, skinLayer);
    let warmBareSkin = smoothstep(0.42, 0.70, luma) *
                       smoothstep(0.055, 0.14, baseRgb.r - baseRgb.b) *
                       smoothstep(0.01, 0.06, baseRgb.r - baseRgb.g) *
                       smoothstep(0.08, 0.02, metalRaw) *
                       (1.0 - eyeLayer);
    let skinMask = clamp(max(skinLayer, warmBareSkin * select(0.0, 0.92, hasMaps)), 0.0, 1.0);

    // Depth-aware bilateral normal pre-filter (tighter 3px cloth/hair, 6px neck/body skin, strict depth gate
    // so normals never bleed across the jawline or hair edges!)
    var N_use = N_sharp;
    if (hasMaps) {
      let filtPx = mix(0.0030, 0.0060, skinMask * (1.0 - faceLayer * 0.6));
      let nr = vec2f(filtPx / max(0.5, aspect), filtPx);
      let nOffs = array<vec2f, 4>(vec2f(nr.x, 0.0), vec2f(-nr.x, 0.0), vec2f(0.0, nr.y), vec2f(0.0, -nr.y));
      let centerW = mix(0.46, 0.30, skinMask);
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
      let blendAmt = mix(0.58, 0.80, skinMask);
      N_use = normalize(mix(N_sharp, nSmooth, blendAmt));
    }

    // Soft low-frequency depth AO (strictly ignoring face/eye seams and tiny inter-layer depth deltas)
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
      let aoScale = (1.0 - eyeLayer * 0.90) * (1.0 - skinMask * 0.28) * solidAlpha;
      ao = 1.0 - clamp((aoOcc * 0.125) * r.skyAmb.w * aoScale, 0.0, 0.30);
    }
    ao *= mix(1.0, bakedAO, 0.75 * solidAlpha * (1.0 - eyeLayer));

    let isCandlePoint = bgMode >= 1.5 && bgMode < 2.5;
    var L_key = vec3f(-0.7, 0.5, 0.5);
    var keyAtt = 1.0;
    if (isCandlePoint) {
      let cPos = select(r.keyDir.xyz, r.lanternPos.xyz, lanOn);
      let dxy = (cPos.xy - uv) * vec2f(aspect, 1.0);
      let dz = (cPos.z - D) * 0.48;
      let toC = vec3f(dxy.x, -dxy.y, dz);
      let d2 = dot(toC, toC);
      L_key = toC / sqrt(max(d2, 0.0008));
      keyAtt = 1.0 / (1.0 + d2 * 2.6);
    } else {
      L_key = normalize(r.keyDir.xyz);
      if (lanOn) {
        keyAtt = mix(1.0, 0.48, clamp(r.lanternPos.w, 0.0, 1.0));
      }
    }

    let matteW = smoothstep(0.68, 0.92, roughVal);
    var selfShad = 1.0;
    if (hasMaps && r.keyDir.w > 0.01) {
      let rawShad = marchSelfShadow(uv, D, L_key, aspect);
      let shadGain = r.keyDir.w * mix(mix(0.84, 0.62, matteW), 0.40, skinMask) * solidAlpha;
      selfShad = mix(1.0, rawShad, shadGain);
    }

    let hemi = N_use.y * 0.5 + 0.5;
    let oppBounce = max(dot(N_use, -L_key), 0.0) * 0.24;
    var ambLin = (mix(r.gndAmb.rgb, r.skyAmb.rgb, hemi) + r.gndAmb.rgb * oppBounce) * ao;
    ambLin = mix(ambLin, max(ambLin, vec3f(0.36, 0.38, 0.46)), eyeLayer * 0.78);

    let ndotl = dot(N_use, L_key);
    let nEye = normalize(vec3f(N_use.x * 0.35, N_use.y * 0.55, max(N_use.z, 0.72)));
    let kw = r.keyCol.w;
    let clothDiff = smoothstep(-kw - 0.06 - matteW * 0.14, 0.56 + matteW * 0.14, ndotl) * mix(mix(0.28, 0.42, matteW), 1.0, selfShad);
    let skinDiff = smoothstep(-kw - 0.02, 0.54, ndotl) * mix(0.46, 1.0, selfShad);
    let eyeBaseDiff = smoothstep(-kw - 0.02, 0.54, dot(nEye, L_key)) * mix(0.68, 1.0, selfShad);
    let eyeDiff = mix(0.72, 1.0, eyeBaseDiff);
    var diff = mix(clothDiff, skinDiff, skinMask);
    diff = mix(diff, eyeDiff, eyeLayer);

    let termVal = ndotl * mix(0.65, 1.0, selfShad);
    let sssBand = exp(-pow((termVal - 0.14) / 0.34, 2.0)) * skinMask * (1.0 - eyeLayer) * lineProtect * solidAlpha * 0.80;
    let sssHue = select(vec3f(0.30, 0.065, 0.015), vec3f(0.18, 0.095, 0.085), bgMode >= 2.5);
    let sssLin = sssHue * sssBand * r.gndAmb.w * keyAtt;

    var totalIrrad = ambLin + r.keyCol.rgb * (diff * keyAtt) + sssLin;

    var lanSpecLin = vec3f(0.0);
    if (lanOn && !isCandlePoint) {
      let dxy = (r.lanternPos.xy - uv) * vec2f(aspect, 1.0);
      let dz = (r.lanternPos.z - D) * 0.48;
      let toL = vec3f(dxy.x, -dxy.y, dz);
      let d2 = dot(toL, toL);
      let Ll = toL / sqrt(max(d2, 0.0008));
      let lAtt = r.lanternPos.w / (1.0 + d2 * r.lanternCol.w);
      var lShad = 1.0;
      if (hasMaps) {
        lShad = mix(1.0, marchSelfShadow(uv, D, Ll, aspect), 0.65 * mix(mix(0.84, 0.60, matteW), 0.40, skinMask) * solidAlpha);
      }
      let lNdotL = dot(N_use, Ll);
      let lCloth = smoothstep(-0.20 - matteW * 0.12, 0.54 + matteW * 0.14, lNdotL) * mix(mix(0.28, 0.42, matteW), 1.0, lShad);
      let lSkin = smoothstep(-0.18, 0.54, lNdotL) * mix(0.46, 1.0, lShad);
      let lEye = mix(0.72, 1.0, smoothstep(-0.18, 0.54, dot(nEye, Ll)) * mix(0.68, 1.0, lShad));
      let lDiff = mix(mix(lCloth, lSkin, skinMask), lEye, eyeLayer);
      let lSss = exp(-pow((lNdotL * mix(0.65, 1.0, lShad) - 0.06) / 0.24, 2.0)) * skinMask * (1.0 - eyeLayer) * lineProtect * solidAlpha;
      totalIrrad += r.lanternCol.rgb * (lDiff * lAtt) + vec3f(0.22, 0.075, 0.025) * lSss * lAtt * 0.65;

      let Hl = normalize(Ll + vec3f(0.0, 0.0, 1.0));
      let mMaskL = smoothstep(0.60, 0.88, metalRaw) * (1.0 - skinMask) * (1.0 - eyeLayer) * solidAlpha;
      let spL = (pow(max(dot(N_sharp, Hl), 0.0), 48.0) * 1.40 + pow(max(dot(N_sharp, Hl), 0.0), 14.0) * 0.22) * mMaskL * lAtt * lShad * r.matCfg.x;
      lanSpecLin = mix(baseLin, r.lanternCol.rgb, 0.45) * spL;
      if (sheenVal > 0.08 && matteW < 0.45) {
        let nonSkinL = (1.0 - skinMask) * (1.0 - eyeLayer) * (1.0 - mMaskL) * solidAlpha;
        let sExpL = mix(10.0, 26.0, clamp(1.0 - roughVal, 0.0, 1.0));
        let shL = pow(max(dot(N_use, Hl), 0.0), sExpL) * smoothstep(-0.04, 0.48, lNdotL) * lShad * lAtt * sheenVal * (1.0 - matteW) * 0.14 * smoothstep(0.10, 0.48, luma);
        lanSpecLin += mix(baseLin, r.lanternCol.rgb, 0.45) * shL * nonSkinL;
      }
    }

    var litLin = baseLin * totalIrrad;

    let metalMask = smoothstep(0.60, 0.88, metalRaw) * (1.0 - skinMask) * (1.0 - eyeLayer) * solidAlpha;
    let nonSkin = (1.0 - skinMask) * (1.0 - eyeLayer) * (1.0 - metalMask) * solidAlpha;
    let H = normalize(L_key + vec3f(0.0, 0.0, 1.0));
    let ndoth = max(dot(N_sharp, H), 0.0);

    var specLin = lanSpecLin;
    if (metalMask > 0.01) {
      let mSpec = (pow(ndoth, 52.0) * 1.65 + pow(ndoth, 14.0) * 0.28) * metalMask * selfShad * keyAtt * r.matCfg.x;
      specLin += mix(baseLin, r.keyCol.rgb, 0.45) * mSpec;
    }
    if (nonSkin > 0.05 && sheenVal > 0.02) {
      let ndothSmooth = max(dot(N_use, H), 0.0);
      let smoothF = clamp(1.0 - roughVal, 0.0, 1.0);
      let specExp = mix(8.0, 26.0, smoothF);
      let hairSheen = pow(ndothSmooth, specExp) * smoothstep(-0.04, 0.48, ndotl) * selfShad * keyAtt * r.matCfg.y * 0.15 * sheenVal * (1.0 - matteW * 0.92) * smoothstep(0.10, 0.48, luma);
      let velvetSheen = pow(1.0 - clamp(N_use.z, 0.0, 1.0), 2.8) * smoothstep(-0.18, 0.52, ndotl) * selfShad * keyAtt * 0.10 * sheenVal * (1.0 - matteW) * smoothstep(0.40, 0.08, luma);
      specLin += mix(baseLin, r.keyCol.rgb, 0.45) * (hairSheen + velvetSheen) * nonSkin;
    }
    litLin += specLin * lineProtect;

    // Pure 3D Fresnel backlit rim ONLY (roughness-damped on matte wool/pleats so fabric never turns PVC!)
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
      let rimBand = fres * mix(0.85 * matRimScale, 0.38, skinMask) * (1.0 - eyeLayer * 0.90) * solidAlpha;
      let rimTintLin = mix(vec3f(1.0), toLinear(rimColor), 0.60);
      let rimLin = rimTintLin * rimBand * rimAlign * rimStr * lineProtect * mix(0.45, 1.0, volWrap);
      litLin += rimLin * (0.28 + 0.72 * baseLin);
    }

    // Subtle 3D depth-based aerial perspective strictly on solid deep-Z back hair (zero alpha-edge white halo!)
    if (rayStr > 0.005) {
      let depthFog = mix(1.0, 0.0, smoothstep(0.24, 0.62, D));
      let airTint = mix(vec3f(1.0), toLinear(rimColor), 0.55);
      let airLin = airTint * volWrap * rayStr * depthFog * (1.0 - skinMask * 0.90) * solidAlpha * 0.10;
      litLin += airLin;
    }

    charRgb = toSrgb(filmicShoulderLin(litLin));
  }

  if (hasBgOpaque) {
    let outRgb = mix(bgRgb, charRgb, a);
    return vec4f(clamp(outRgb, vec3f(0.0), vec3f(1.0)), 1.0);
  } else {
    let premul = charRgb * a;
    if (rayStr > 0.005) {
      let addR = rimColor * volBeam * rayStr * (1.0 - a * 0.72) * 0.65;
      let ra = clamp(max(addR.r, max(addR.g, addR.b)), 0.0, 1.0);
      return vec4f(clamp(premul + addR, vec3f(0.0), vec3f(1.0)), clamp(a + ra * (1.0 - a), 0.0, 1.0));
    }
    return vec4f(premul, a);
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
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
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
        { format: 'rgba8unorm', blend: premulBlend },
      ],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });

  const relightLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 176 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const relightPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [relightLayout] }),
    vertex: { module: relightMod, entryPoint: 'vs_post' },
    fragment: { module: relightMod, entryPoint: 'fs_post', targets: [{ format: swapFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const relightUniformBuf = device.createBuffer({
    size: 176,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const relightUniformData = new Float32Array(44);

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
  let gbufMatTex = null, gbufMatView = null;
  let relightNormTex = null, relightDepthTex = null, relightMatTex = null, relightBgTex = null;
  let relightBgAspect = 4 / 3;
  let hasRelightMaps = false;
  let hasRelightMatMap = false;
  let hasRelightBg = false;
  let gbufBG0 = null;
  let relightBG = null;
  let relightActive = false;

  function rebuildRelightBindGroups() {
    if (!maskView) return;
    gbufBG0 = device.createBindGroup({
      layout: gbufGroup0Layout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf, offset: 0, size: 112 } },
        { binding: 1, resource: linearSampler },
        { binding: 2, resource: maskView },
        { binding: 3, resource: (relightNormTex || dummyNormTex).createView() },
        { binding: 4, resource: (relightDepthTex || dummyDepthTex).createView() },
        { binding: 5, resource: (relightMatTex || dummyMatTex).createView() },
      ],
    });
    if (sceneColorView && gbufNormView && gbufDepthView && gbufMatView) {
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
        ],
      });
    }
  }

  function ensureRelightTargets() {
    if (sceneColorTex && sceneColorTex.width === rtW && sceneColorTex.height === rtH) return;
    if (sceneColorTex) sceneColorTex.destroy();
    if (gbufNormTex) gbufNormTex.destroy();
    if (gbufDepthTex) gbufDepthTex.destroy();
    if (gbufMatTex) gbufMatTex.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    sceneColorTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    sceneColorView = sceneColorTex.createView();
    gbufNormTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufNormView = gbufNormTex.createView();
    gbufDepthTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufDepthView = gbufDepthTex.createView();
    gbufMatTex = device.createTexture({ size: [rtW, rtH], format: 'rgba8unorm', usage });
    gbufMatView = gbufMatTex.createView();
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

  function setRelightMaps(normSource, depthSource, matSource = null) {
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
    layerTexBind = makeTexBind(layerTex);
    if (sceneColorTex) {
      sceneColorTex.destroy(); sceneColorTex = null;
      if (gbufNormTex) { gbufNormTex.destroy(); gbufNormTex = null; }
      if (gbufDepthTex) { gbufDepthTex.destroy(); gbufDepthTex = null; }
      if (gbufMatTex) { gbufMatTex.destroy(); gbufMatTex = null; }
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
        { view: gbufMatView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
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
    s[off + 16] = rot3[0]; s[off + 17] = rot3[1]; s[off + 18] = rot3[2]; s[off + 19] = invFace + matType * 2;
    s[off + 20] = fc ? fc[0] : 0; s[off + 21] = fc ? fc[1] : 0; s[off + 22] = hasRelightMatMap ? 1 : 0; s[off + 23] = opts.canvasAspect || 1;
    s[off + 24] = cr ? cr[0] : 0; s[off + 25] = cr ? cr[1] : 0; s[off + 26] = cr ? cr[2] : 1; s[off + 27] = cr ? cr[3] : 0;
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
      const bgM = relightCfg.bgMode === 'darkWarm' ? 2
        : relightCfg.bgMode === 'darkCool' ? 3
        : (relightCfg.bgMode === 'img' && hasRelightBg ? 1 : 0);
      u[0] = relightCfg.timeSec || 0; u[1] = hasRelightMaps ? 1 : 0; u[2] = Math.max(1, rtW) / Math.max(1, rtH); u[3] = bgM;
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
      if (lan && lan.strength > 0.005) {
        u[36] = lan.x; u[37] = lan.y; u[38] = lan.z ?? 0.86; u[39] = lan.strength;
        u[40] = lan.color[0]; u[41] = lan.color[1]; u[42] = lan.color[2]; u[43] = lan.falloffK ?? 2.8;
      } else {
        u[36] = 0.5; u[37] = 0.5; u[38] = 0.86; u[39] = 0;
        u[40] = 1.4; u[41] = 1.05; u[42] = 0.65; u[43] = 2.8;
      }
      device.queue.writeBuffer(relightUniformBuf, 0, u, 0, 44);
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
    try { if (gbufMatTex) gbufMatTex.destroy(); } catch (_) {}
    try { if (relightNormTex) relightNormTex.destroy(); } catch (_) {}
    try { if (relightDepthTex) relightDepthTex.destroy(); } catch (_) {}
    try { if (relightMatTex) relightMatTex.destroy(); } catch (_) {}
    try { if (relightBgTex) relightBgTex.destroy(); } catch (_) {}
    try { dummyMaskTex.destroy(); } catch (_) {}
    try { dummyNormTex.destroy(); } catch (_) {}
    try { dummyDepthTex.destroy(); } catch (_) {}
    try { dummyMatTex.destroy(); } catch (_) {}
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
