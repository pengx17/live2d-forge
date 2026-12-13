export const MEDIUM = { CLASSIC: 0, OPTICS: 1, GOLD: 2, COMIC: 3, ACRYLIC: 4, HOLO: 5, CEL: 6, WASH: 7 };

export const SURFACE_WGSL = `
${Object.entries(MEDIUM).map(([name, id]) => `const ${name}: i32 = ${id};`).join('\n')}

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
`;
