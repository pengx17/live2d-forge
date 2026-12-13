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
