export const PARTICLES_WGSL = `
struct Particle {
  pos: vec2f,
  vel: vec2f,
  phase: f32,
  size: f32,
  life: f32,
  depth: f32,
};

struct ParticleParams {
  timeDt: vec4f,  // x=timeSec, y=dtSec, z=aspect, w=moodId(1=golden,2=candle,3=moon)
  lan: vec4f,     // x=lanX, y=lanY, z=lanVx, w=lanVy
  cfg: vec4f,     // x=lanStrength, y=opacityGain, z=bgMode, w=count
  wind: vec4f,    // x=windX, y=windY, z=gustMag, w=breezeOn
};

@group(0) @binding(0) var<uniform> p: ParticleParams;
@group(0) @binding(1) var<storage, read_write> pts: array<Particle>;

@compute @workgroup_size(64)
fn cs_particles(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= u32(p.cfg.w)) { return; }
  let dt = clamp(p.timeDt.y, 0.0, 0.05);
  if (dt <= 1e-5) { return; }
  var pt = pts[idx];
  let t = p.timeDt.x;
  let mood = p.timeDt.w;
  let isCandle = mood > 1.5 && mood < 2.5;
  let isEmber = isCandle && fract(pt.phase * 13.73) < 0.22;
  let ph = pt.phase * 6.2831853;
  let depthPar = mix(0.45, 1.55, pt.depth);

  let curlX = sin(t * 0.55 + pt.pos.y * 5.2 + ph) * 0.015 + cos(t * 0.31 + pt.pos.x * 3.7 - ph * 0.7) * 0.009;
  let curlY = cos(t * 0.44 + pt.pos.x * 4.8 + ph * 1.1) * 0.012 + sin(t * 0.27 - pt.pos.y * 3.4 + ph) * 0.007;

  let windDriftX = p.wind.x * 0.0155 * depthPar;
  let windDriftY = p.wind.y * 0.0105 * depthPar;
  let targetVx = curlX + windDriftX;
  let baseVy = select(-0.0045 - pt.depth * 0.005, -0.036 - pt.depth * 0.022, isEmber);
  let targetVy = curlY + windDriftY + baseVy;

  let resp = min(1.0, dt * mix(2.2, 3.6, clamp(p.wind.z, 0.0, 1.0)));
  pt.vel.x += (targetVx - pt.vel.x) * resp;
  pt.vel.y += (targetVy - pt.vel.y) * resp;

  let lanOn = p.cfg.x > 0.02 || isCandle;
  if (lanOn) {
    let aspect = max(0.5, p.timeDt.z);
    let d = (pt.pos - p.lan.xy) * vec2f(aspect, 1.0);
    let d2 = dot(d, d);
    let inf = exp(-d2 * 12.0) * (0.42 + p.cfg.x * 0.90);
    let invL = 1.0 / sqrt(max(d2, 0.004));
    let radial = d * invL;
    let tang = vec2f(-radial.y, radial.x);
    pt.vel.x += (p.lan.z * 0.30 + tang.x * 0.036 + radial.x * 0.018) * inf * dt * 8.0;
    pt.vel.y += (p.lan.w * 0.30 - 0.044 + tang.y * 0.024) * inf * dt * 8.0;
  }

  pt.pos += pt.vel * dt * mix(0.58, 1.28, pt.depth);
  pt.life += dt * mix(0.085, 0.165, pt.depth);

  if (pt.pos.x < -0.06) { pt.pos.x += 1.12; }
  if (pt.pos.x > 1.06) { pt.pos.x -= 1.12; }

  if (pt.pos.y < -0.06 || pt.pos.y > 1.07 || pt.life > 1.0) {
    let seed = f32(idx) * 1.6180339 + fract(t * 0.137);
    pt.pos.x = fract(sin(seed * 12.9898) * 43758.5453);
    pt.pos.y = select(fract(sin(seed * 78.233) * 43758.5453), 0.72 + fract(sin(seed * 41.17) * 12345.6) * 0.30, isEmber);
    pt.vel = vec2f(windDriftX * 0.75, baseVy);
    pt.life = 0.0;
  }
  pts[idx] = pt;
}
`;

export const PARTICLES_DRAW_WGSL = `
struct Particle {
  pos: vec2f,
  vel: vec2f,
  phase: f32,
  size: f32,
  life: f32,
  depth: f32,
};

struct ParticleParams {
  timeDt: vec4f,
  lan: vec4f,
  cfg: vec4f,
  wind: vec4f,
};

@group(0) @binding(0) var<uniform> p: ParticleParams;
@group(0) @binding(1) var<storage, read> pts: array<Particle>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec2f,
  @location(1) col: vec4f,
  @location(2) bokeh: f32,
};

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var quad = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let pt = pts[ii];
  let q = quad[vi];
  let t = p.timeDt.x;
  let aspect = max(0.5, p.timeDt.z);
  let mood = p.timeDt.w;
  let isGolden = mood < 1.5;
  let isCandle = mood > 1.5 && mood < 2.5;
  let isMoon = mood >= 2.5;
  let isEmber = isCandle && fract(pt.phase * 13.73) < 0.22;

  let isBokeh = smoothstep(0.76, 0.90, pt.depth);
  let baseRad = select(
    mix(0.0020, 0.0068, smoothstep(0.0, 0.78, pt.depth)),
    mix(0.0115, 0.0235, clamp((pt.depth - 0.76) / 0.24, 0.0, 1.0)),
    pt.depth >= 0.76
  );
  let rad = pt.size * baseRad;

  let spd = length(pt.vel);
  let dir = select(vec2f(1.0, 0.0), pt.vel / max(spd, 1e-4), spd > 0.003);
  let perp = vec2f(-dir.y, dir.x);
  let stretch = mix(1.0 + clamp(spd * 5.8, 0.0, 0.55), 1.0 + clamp(spd * 1.4, 0.0, 0.14), isBokeh);
  let off = (dir * (q.x * stretch) + perp * q.y) * rad;
  let ndc = vec2f(pt.pos.x * 2.0 - 1.0, 1.0 - pt.pos.y * 2.0) + vec2f(off.x / aspect, -off.y);

  let dLan = length((pt.pos - p.lan.xy) * vec2f(aspect, 1.0));
  let lanGlow = exp(-dLan * dLan * 9.5) * (0.35 + p.cfg.x * 1.15);

  var beamLit = 0.55;
  if (isGolden) {
    let bDir = normalize(vec2f(0.66, 0.75));
    let dBeam = abs(dot(pt.pos - vec2f(0.15, 0.05), vec2f(-bDir.y, bDir.x)));
    let shaft = exp(-dBeam * dBeam * 5.6) * (0.84 + 0.16 * sin(dBeam * 20.0 - t * 0.35));
    beamLit = clamp(0.26 + shaft * 1.65 + lanGlow * 0.75, 0.22, 1.85);
  } else if (isCandle) {
    let dPool = length((pt.pos - vec2f(0.48, 0.54)) * vec2f(aspect * 0.85, 1.0));
    let pool = exp(-dPool * dPool * 2.8);
    beamLit = clamp(0.20 + pool * 0.72 + lanGlow * 0.92, 0.16, 1.38);
  } else {
    let mDir = normalize(vec2f(-0.62, 0.78));
    let dBeam = abs(dot(pt.pos - vec2f(0.84, 0.05), vec2f(-mDir.y, mDir.x)));
    let shaft = exp(-dBeam * dBeam * 6.2) * (0.84 + 0.16 * sin(dBeam * 18.0 + t * 0.30));
    beamLit = clamp(0.24 + shaft * 1.25 + lanGlow * 0.78, 0.20, 1.55);
  }

  let fadeLife = sin(clamp(pt.life, 0.0, 1.0) * 3.14159265);
  let twBase = 0.58 + 0.42 * sin(t * (1.4 + pt.depth * 2.1) + pt.phase * 12.566);
  let glint = pow(max(0.0, sin(t * (2.4 + pt.depth * 2.5) + pt.phase * 31.415)), 6.0) * 0.46 * (1.0 - isBokeh);
  let dFace = length((pt.pos - vec2f(0.50, 0.30)) * vec2f(aspect, 1.0));
  let faceMask = smoothstep(0.10, 0.26, dFace);
  let faceQuiet = mix(mix(0.32, 1.0, faceMask), mix(0.24, 1.0, faceMask), isBokeh);

  let depthAlpha = mix(mix(0.24, 0.48, smoothstep(0.0, 0.76, pt.depth)), 0.16, isBokeh);
  let moodBoost = select(1.0, 1.35, isGolden);
  let alpha = clamp(fadeLife * (twBase + glint) * beamLit * p.cfg.y * depthAlpha * faceQuiet * moodBoost, 0.0, 0.88);

  let dustCol = select(
    select(vec3f(1.0, 0.94, 0.78), vec3f(0.84, 0.92, 1.0), isMoon),
    select(vec3f(1.0, 0.94, 0.84), vec3f(1.0, 0.82, 0.58), isEmber),
    isCandle
  );
  let litCol = dustCol * mix(0.88, 1.24, clamp(glint + lanGlow * 0.55, 0.0, 1.0));

  var o: VOut;
  o.pos = vec4f(ndc, 0.0, 1.0);
  o.local = q;
  o.col = vec4f(litCol, alpha);
  o.bokeh = isBokeh;
  return o;
}

@fragment
fn fs_particle(in: VOut) -> @location(0) vec4f {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  let r = sqrt(r2);
  let sharpCore = exp(-r2 * 4.4) * (1.0 - r2);
  let bokehDisc = smoothstep(1.0, 0.24, r) * (0.68 + 0.32 * smoothstep(0.45, 0.82, r) * (1.0 - smoothstep(0.82, 1.0, r)));
  let shape = mix(sharpCore, bokehDisc * 0.72, in.bokeh);
  let a = shape * in.col.a;
  return vec4f(in.col.rgb * a, a * 0.22);
}
`;
