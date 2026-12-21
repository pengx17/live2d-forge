export function shadowsWgsl(mobile = false) {
  const taps = mobile ? 8 : 24, tapsF = mobile ? '8.0' : '24.0';
  const edgeDiv = mobile ? '' : ' / 3.0', softDiv = mobile ? '4.0' : '12.0';
  return `
fn marchSelfShadow(uv: vec2f, D: f32, L3: vec3f, aspect: f32) -> f32 {
  let dirUV = vec2f(L3.x / max(0.5, aspect), -L3.y);
  let zSlope = max(L3.z, 0.16) * 1.32;
  let dists = array<f32, 6>(0.0050, 0.0110, 0.0195, 0.0305, 0.0440, 0.0620);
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
        let hitW = smoothstep(0.032, 0.120, dz) * smoothstep(0.32, 0.16, dz);
        occSum += hitW * wts[s];
      }
    }
  }
  return 1.0 - clamp(occSum * 1.65, 0.0, 0.86);
}

fn torsoSkin(skin: f32) -> f32 {
  return smoothstep(0.02, 0.30, skin);
}

// FX.g contains premultiplied order. Test each filtered tap independently;
// comparing the mean of several ranks lets a lower layer cast across a seam.
fn castTap(p: vec2f, receiver: f32, depth: f32, body: vec3f, t: f32) -> f32 {
  let fx = textureSampleLevel(uGbufFx, rSampler, p, 0.0);
  let delta = fx.g / max(fx.a, 0.01) - receiver;
  if (delta <= 0.006 || fx.a <= 0.28) { return 0.0; }
  let nearer = smoothstep(0.006, 0.040, delta);
  let z = textureSampleLevel(uGbufDepth, rSampler, p, 0.0);
  // A collar rests close to the neck. Keep its contact, but do not
  // project through a cutout onto exposed skin far inside the shirt.
  // Jaw and arm skin move independently and retain their full reach.
  let torso = body.x * smoothstep(0.59, 0.83, fx.b / fx.a) * (1.0 - fx.r / fx.a);
  // The extra shirt patch over a sleeve is a copy of the same fabric.
  var continuity = 0.0;
  if (torso > 0.0 && body.y > 0.0) {
    let src = textureSampleLevel(uSceneColor, rSampler, p, 0.0);
    let contrast = abs(dot(src.rgb / max(src.a, 0.01), vec3f(0.299,0.587,0.114)) - body.z);
    continuity = 1.0 - smoothstep(0.035, 0.11, contrast);
  }
  let contact = body.y * (1.0 - continuity) * (1.0 - torsoSkin(z.b / max(z.a, 0.01))) * (1.0 - smoothstep(0.07, 0.32, t));
  let seam = torso * (1.0 - contact);
  // Depth maps describe the rest pose. Reject large depth reversals but
  // allow a moved detail to sit on its own backing at equal depth.
  let valid = (1.0 - seam) * smoothstep(-0.32, -0.06, z.r / max(z.a, 0.01) - depth);
  let inside = all(p >= vec2f(0.0)) && all(p <= vec2f(1.0));
  return select(0.0, nearer * valid * smoothstep(0.28, 0.86, fx.a), inside);
}

fn layerShadow(uv: vec2f, order: f32, depth: f32, body: vec3f, L: vec3f, aspect: f32, zoom: f32, jitter: vec2f) -> vec2f {
  let axis = vec2f(L.x, -L.y);
  let scale = vec2f(1.0 / aspect, 1.0) * clamp(zoom, 0.5, 5.0);
  let ray = axis * scale;
  let side = vec2f(-axis.y, axis.x) * scale;
  // Keep contact resolved when the full ray spans less than one pixel per tap.
  let contactScale = min(1.0, scale.y * 0.020 * f32(textureDimensions(uGbufFx).y) / 24.0);
  // Stagger radial and lateral distances. Repeated distances produce
  // visible bands on flat cloth, while per-frame noise shimmers in motion.
  var edge = 0.0;
  var soft = 0.0;
  for (var i = 0; i < ${taps}; i++) {
    let t = (f32(i) + jitter.x) / ${tapsF};
    let spread = fract(f32(i) * 0.618034 + jitter.y) - 0.5;
    let p = uv + (ray + side * (0.42 * spread)) * (0.00035 + t * 0.020);
    let hit = castTap(p, order, depth, body, t * contactScale);
    let midpoint = (f32(i) + 0.5) / ${tapsF};
    edge += hit * max(0.0, 1.0 - midpoint * 4.0)${edgeDiv};
    soft += hit * (1.0 - midpoint) / ${softDiv};
  }
  return vec2f(edge, soft);
}

fn lidShadow(uv: vec2f, L: vec3f, aspect: f32, zoom: f32) -> f32 {
  let ray = vec2f(L.x / aspect, -L.y) * min(zoom, 3.5);
  var shadow = 0.0;
  for (var i = 1; i <= 3; i++) {
    let opening = textureSampleLevel(uMaskTex, rSampler, uv + ray * (0.0022 * f32(i)), 0.0).gb;
    shadow += 1.0 - max(opening.x, opening.y);
  }
  return shadow * smoothstep(0.0, 0.42, L.y) / 3.0;
}
`;
}

export const SHADOWS_WGSL = shadowsWgsl(false);
