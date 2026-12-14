export const BLOOM_WGSL = `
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
  if (b.texel.w > 0.01 && any(bloom > vec3f(0.000002))) {
    let dA = vec2f(0.966, 0.259) * b.texel.xy;
    let dB = vec2f(-0.259, 0.966) * b.texel.xy;
    let core = textureSampleLevel(uSpark, bSampler, in.uv, 0.0).a;
    var star = vec3f(core * 0.55);
    for (var i = 1; i <= 24; i++) {
      let radius = f32(i);
      let fi = radius / 24.0;
      let fade = (1.0 - smoothstep(0.04, 1.0, fi)) / (1.0 + radius * 0.12);
      let a = textureSampleLevel(uSpark, bSampler, in.uv + dA * radius, 0.0).a
            + textureSampleLevel(uSpark, bSampler, in.uv - dA * radius, 0.0).a;
      let c = textureSampleLevel(uSpark, bSampler, in.uv + dB * radius, 0.0).a
            + textureSampleLevel(uSpark, bSampler, in.uv - dB * radius, 0.0).a;
      let dispersion = mix(vec3f(1.0, 0.97, 0.90), vec3f(0.82, 0.96, 1.14), fi);
      star = max(star, dispersion * max(a, 0.85 * c) * fade);
    }
    bloom += star * 0.39;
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
