import { SURFACE_WGSL } from './wgsl_surface.js?v=10.3.13';
import { BRDF_WGSL } from './wgsl_brdf.js?v=10.3.13';
import { SHADOWS_WGSL } from './wgsl_shadows.js?v=10.3.13';
import { MATERIALS_WGSL } from './wgsl_materials.js?v=10.3.13';

export const RELIGHT_POST_WGSL = `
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
${BRDF_WGSL}${SHADOWS_WGSL}${MATERIALS_WGSL}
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
