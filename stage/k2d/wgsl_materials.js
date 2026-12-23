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
  let mirror = exp((nh * nh - 1.0) / (0.165 * 0.165));
  let brushed = ggxAniso(N, V, L, T, cross(N, T), 0.42, 0.14);
  return fresnel * nl * (mirror * 0.88 + brushed * 0.36);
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

fn pavilion(N: vec3f, V: vec3f, L: vec3f, back: vec3f, ior: f32) -> f32 {
  let incoming = refract(-L, N, 1.0/ior);
  let outgoing = -refract(-V, N, 1.0/ior);
  let focus = dot(reflect(incoming, back), outgoing);
  return exp(46.0 * (min(1.0, focus) - 1.0));
}

fn paintedJewel(N: vec3f, V: vec3f, L: vec3f, base: vec3f, f0: vec3f, rough: f32, clarity: f32, curvature: f32) -> vec3f {
  let spec = ggxIso(N, V, L, rough);
  let H = normalize(V + L);
  let align = clamp(dot(N, H), 0.0, 1.0);
  let peak = exp(520.0 * (align - 1.0)) * max(dot(N, L), 0.0);
  let shell = f0 * (spec / (1.0 + 0.76 * spec) + (1.4 + 4.0 * curvature) * peak);
  if (clarity <= 0.0) { return shell; }
  let back = normalize(vec3f(-N.xy, 0.92));
  let bounce = vec3f(pavilion(N,V,L,back,1.74), pavilion(N,V,L,back,1.77), pavilion(N,V,L,back,1.82));
  let nv = clamp(dot(N, V), 0.0, 1.0);
  let farSide = smoothstep(0.02, 0.34, -dot(N.xy, L.xy));
  let offset = nv - (0.84 + 0.08 * L.z);
  let arc = farSide * exp(-190.0 * offset * offset);
  let hue = base / max(0.02, max(base.r, max(base.g, base.b)));
  let absorption = -log(max(hue, vec3f(0.014)));
  let transmission = exp(-absorption * (0.24 + 0.55 * nv - 0.44 * arc));
  let internal = transmission * (0.068 + 1.02 * bounce + 2.22 * arc);
  let fresnel = schlickFresnel(f0, nv);
  return mix(shell, internal * (1.0 - fresnel) + fresnel * (peak * 17.0 + spec * 0.34), clarity);
}

fn glint(N: vec3f, V: vec3f, L: vec3f, energy: vec3f, width: f32) -> f32 {
  let align = dot(N, normalize(V + L));
  return smoothstep(1.0 - width, 0.99995, align) * max(0.0, dot(N, L)) * dot(energy, vec3f(0.213, 0.715, 0.072));
}

fn portraitLight(nl: f32, shadow: f32, sss: f32) -> vec3f {
  // Red scatters farther across the light terminator. Keep the drawn features sharp.
  let wrap = vec3f(0.29) + vec3f(0.26, 0.08, 0.03) * sss;
  return smoothstep(-wrap, vec3f(0.87), vec3f(nl)) * (0.30 + 0.70 * shadow);
}

// Painted skin is already lit. Divide its response by the response of an
// unshadowed plane facing the viewer so that plane keeps its painted color.
fn portraitResponse(ambient: vec3f, direct: vec3f, bounce: vec3f) -> vec3f {
  return (ambient * vec3f(1.16, 1.07, 1.01) + direct) * 0.80 + vec3f(0.19, 0.15, 0.13) * bounce;
}

// The painting is display referred. Scale the tone curve so a pixel under the
// reference white returns its painted value instead of a compressed one.
fn paintedTone(lit: vec3f, paint: vec3f, weight: f32) -> vec3f {
  let rest = filmicShoulderLin(paint);
  let gain = max(max(paint.r, max(paint.g, paint.b)), 0.001) / max(max(rest.r, max(rest.g, rest.b)), 0.001);
  return filmicShoulderLin(lit) * mix(1.0, gain, weight);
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
    let pile = 1.0-smoothstep(-0.36,0.28,cavity);
    let nap = evalCharlieSheen(0.86,nh)*(0.28+1.40*grazing+0.55*pile);
    let fuzzy = smoothstep(-0.78,0.34,nl)*(nap + 0.34*pow(grazing, 1.40) + 0.08*pile);
    return vec2f(1.52*(wrap-restWrap) - 0.54*cavity - 0.05, fuzzy*(1.0-smoothstep(0.05,0.62,cavity)));
  }
  if (kind == 2) {
    let warp = vec3f(1.0,-slope.x*0.75,0.0);
    let axis = normalize(warp - n*dot(n,warp));
    let silk = satinLobe(n, v, l, axis, 0.15, 0.54);
    let along = dot(h,axis);
    let ribbon = exp(-24.0*along*along) * pow(nh, 2.2) * 1.15;
    let broad = 0.54 * silk / (0.64 + silk);
    let grazSilk = pow(grazing, 2.5) * smoothstep(-0.35, 0.45, nl) * 0.20;
    return vec2f(1.85*change - 0.62*cavity - 0.22, facing*(ribbon + broad) + grazSilk);
  }
  let nap = evalCharlieSheen(rough,nh);
  // The material buffer stores 8-bit UNORM. Compare the rounded bin.
  let pile = select(0.0, 0.76 + 0.24*sheen, min(rough,sheen) >= 184.0/255.0);
  let rim = pow(grazing, 1.85) * smoothstep(-0.74,0.36,nl);
  let fuzz = nap * (0.20 + 0.80*sheen) * (0.14*facing + 0.72*rim) + 0.18*rim*(0.40+0.60*sheen);
  let side = smoothstep(0.04,0.58,grazing) * smoothstep(-0.56,0.42,nl);
  let velvet = (nap + 0.20)*side*4.5;
  let fiber = mix(fuzz, velvet, pile) * (1.0-smoothstep(0.05,0.66,cavity));
  if (kind == 3) {
    let face = dot(n.xy,l.xy);
    let twillAxis = normalize(vec3f(0.707, 0.707, 0.0) - n * (0.707 * (n.x + n.y)));
    let twill = satinLobe(n, v, l, twillAxis, 0.34, 0.66) * facing * 0.28 + 0.22*pow(grazing,1.9)*smoothstep(-0.55,0.45,nl);
    return vec2f(change*2.05 + 1.35*face - 1.30*cavity - 0.04 - 0.32*pile, fiber + twill);
  }
  return vec2f(change*1.62 - 0.56*cavity - 0.36*pile, fiber);
}

fn crystalEyeLight(p: vec2f, N: vec3f, L: vec3f, color: vec3f, pigment: vec3f) -> vec3f {
  // The transmitted ray reaches the far wall of the iris bowl.
  let ray = refract(-L, N, 1.0 / 1.38);
  let radius = length(p);
  let facing = dot(p, ray.xy) / max(0.001, radius * length(ray.xy));
  let arc = exp(-180.0 * pow(abs(radius - 0.53), 2.0)) * smoothstep(0.18, 0.96, facing);
  let core = exp(-240.0 * pow(abs(radius - 0.34), 2.0)) * smoothstep(0.58, 1.0, facing);
  let transmission = pigment * (0.68 * arc + 0.20 * core) * smoothstep(0.05, 0.48, length(ray.xy));
  return transmission * mix(vec3f(1.0), color, 0.28);
}
`;
