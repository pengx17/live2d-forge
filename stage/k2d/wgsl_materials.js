export const MATERIALS_WGSL = `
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
`;
