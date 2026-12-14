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
  let reflection = normalize(T + N * (shift - 0.085));
  let transmission = normalize(T + N * (0.155 + 0.72*shift));
  let h1 = dot(reflection,H);
  let h2 = dot(transmission,H);
  let band = pow(max(0.0,1.0-h1*h1), 590.0);
  let echo = pow(max(0.0,1.0-h2*h2), 148.0);
  let visible = smoothstep(0.04,0.54,dot(N,L)) * smoothstep(0.23,0.78,dot(N,H));
  let dye = sqrt(base) * mix(vec3f(1.0), light, 0.64);
  return (gloss * dye * band * 0.86 + base * light * echo * 0.66) * visible;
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

fn satinLobe(n: vec3f, v: vec3f, l: vec3f, axis: vec3f, warp: f32, weft: f32) -> f32 {
  let weight = smoothstep(0.0, warp * warp, dot(n.xy, n.xy));
  let widthT = mix(sqrt(warp * weft), warp, weight);
  let widthB = warp * weft / widthT;
  return ggxAniso(n, v, l, axis, normalize(cross(n, axis)), widthT, widthB);
}

// x is the change in diffuse exposure, y is the directional fiber lobe.
fn textileLight(rest: vec3f, n: vec3f, l: vec3f, v: vec3f, kind: i32, cavity: f32, slope: vec2f, rough: f32, sheen: f32) -> vec2f {
  let h = normalize(v+l);
  let nl = dot(n,l);
  let nh = clamp(dot(n,h),0.0,1.0);
  let grazing = 1.0 - clamp(dot(n,v),0.0,1.0);
  let facing = smoothstep(-0.39,0.55,nl);
  let change = nl - dot(rest,l);
  if (kind == 1) {
    let wrap = smoothstep(-0.91,0.91,nl);
    let restWrap = smoothstep(-0.91,0.91,dot(rest,l));
    let pile = 1.0-smoothstep(-0.36,0.22,cavity);
    let nap = evalCharlieSheen(0.94,nh)*(0.20+1.10*grazing+0.40*pile);
    let velvet = smoothstep(-0.78,0.30,nl)*(nap + 0.27*grazing + 0.06*pile);
    return vec2f(1.23*(wrap-restWrap) - 0.40*cavity - 0.09, velvet*(1.0-smoothstep(0.02,0.55,cavity)));
  }
  if (kind == 2) {
    let warp = vec3f(1.0,-slope.x*0.7,0.0);
    let axis = normalize(warp - n*dot(n,warp));
    let silk = satinLobe(n, v, l, axis, 0.15, 0.52);
    let along = dot(h,axis);
    let ribbon = exp(-31.0*along*along) * nh*nh;
    return vec2f(1.68*change - 0.55*cavity - 0.36, facing*(ribbon + 0.46*silk/(0.66+silk)));
  }
  let nap = evalCharlieSheen(rough,nh);
  // The material buffer stores 8-bit UNORM. Compare the rounded bin.
  let pile = select(0.0, 0.76 + 0.24*sheen, min(rough,sheen) >= 184.0/255.0);
  let rim = grazing*grazing * smoothstep(-0.74,0.36,nl);
  let fuzz = nap * (0.14 + 0.86*sheen) * (0.10*facing + 0.62*rim);
  let side = smoothstep(0.04,0.58,grazing) * smoothstep(-0.56,0.42,nl);
  let velvet = (nap + 0.19)*side*4.4;
  let fiber = mix(fuzz, velvet, pile) * (1.0-smoothstep(0.05,0.64,cavity));
  if (kind == 3) {
    let face = dot(n.xy,l.xy);
    return vec2f(change*1.86 + 1.14*face - 1.20*cavity - 0.06 - 0.32*pile, fiber);
  }
  return vec2f(change*1.25 - 0.48*cavity - 0.32*pile, fiber);
}

fn fabricLight(N: vec3f, L: vec3f, V: vec3f, base: vec3f, knit: f32, satin: f32) -> vec3f {
  let nl = max(dot(N, L), 0.0);
  let nh = clamp(dot(N, normalize(L + V)), 0.0, 1.0);
  let nap = evalCharlieSheen(0.76, nh) * (1.0 - clamp(dot(N, V), 0.0, 1.0));
  let wool = knit * base * nap * 0.55;
  if (satin <= 0.0) { return wool * nl; }
  let T = normalize(vec3f(max(0.15, N.z), 0.0, -N.x));
  let lobe = satinLobe(N, V, L, T, 0.19, 0.45);
  let baseLuma = dot(base, vec3f(0.299, 0.587, 0.114));
  let brightW = smoothstep(0.06, 0.42, baseLuma);
  let silkTint = mix(base * 1.45 + vec3f(0.032), mix(base, vec3f(1.0), 0.24), brightW);
  let silk = silkTint * (lobe / (1.0 + lobe)) * mix(0.22, 0.48, brightW);
  return (wool + satin * silk) * nl;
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
