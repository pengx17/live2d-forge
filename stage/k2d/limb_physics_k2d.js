import { clamp, lerp, sstep, smoother, TAU } from './head3d_k2d.js?v=10.3.19';
import { createBreathFollow } from './breath_follow.js';

// 240Hz fixed-substep 3-tier articulated limb, torso-masked wide-sleeve, and lower-garment physics.
// References:
// - Kavan et al. (I3D 2007 / TOG 2008): 2D specialization of volume-preserving rotational skinning (angle interpolation).
// - Perlin (SIGGRAPH 2002): C2 quintic smootherstep weights for seam-free curvature continuity.
// - Thomas & Johnston (1981) / Live2D Cubism multi-stage pendulum hierarchy: coupled proximal->distal overlapping action.

export const LIMB_FIXED_DT = 1 / 240;

export const isLegLayer = L => L.path === '下装/脚' || /^leg_(support|lifted|near|far|(?:viewer_)?(?:left|right))$/i.test(L.name);

const bottom = l => l.y + l.h;
const center = l => l.x + l.w / 2;

export function hemFreedom(layer, y, waistY, bodyBottom, faceHeight, vertical = false) {
  const lowerSpan = Math.max(1, bodyBottom - waistY);
  const root = Math.max(waistY, layer.y);
  const t = (y - root) / Math.max(1, bottom(layer) - root);
  const clearance = (bodyBottom - bottom(layer)) / lowerSpan;
  const fullLength = sstep(2.5, 4, lowerSpan / faceHeight);
  const contact = fullLength * (1 - sstep(0, 0.16, clearance));
  return 1 - contact * (vertical ? sstep(0.86, 0.96, t) : sstep(0.15, 1, t));
}

export function lowerRigLeg(layer, lowerRig) {
  if (!layer || ![1, 2].includes(lowerRig?.version) || !Array.isArray(lowerRig.legs)) return null;
  return lowerRig.legs.find(leg => leg && (leg.layer === layer.name || leg.shoe === layer.name)) || null;
}

export function isPlantedLeg(layer, layers, floor, lowerRig) {
  const spec = lowerRigLeg(layer, lowerRig);
  if (spec && Array.isArray(lowerRig.contacts)) return lowerRig.contacts.some(c => c.link === spec.frame && c.state === 'anchored');
  if (spec && (spec.stance === 'planted' || spec.stance === 'lifted')) return spec.stance === 'planted';
  if (layer.name === 'leg_lifted') return false;
  if (layer.name === 'leg_support' || Math.abs(bottom(layer) - floor) < 0.02 * layer.h) return true;
  // Perspective raises the far sole by up to a foot length. Require a
  // second, floor-touching leg starting at the same hip level.
  if (Math.abs(bottom(layer) - floor) >= 0.15 * layer.h) return false;
  return layers.some(other => other !== layer && !other.hidden && isLegLayer(other) &&
    other.name !== 'leg_lifted' && Math.abs(bottom(other) - floor) < 0.02 * other.h &&
    Math.abs(layer.y - other.y) < 0.1 * layer.h);
}

export function legTransform(layer, planted, torso, legs, spec, size) {
  const root = [0, 0];
  const offset = size && point2(spec?.hip) && point2(spec.ankle) ? [spec.hip[0]*size[0], spec.hip[1]*size[1]] : null;
  const x0 = offset ? offset[0] : layer.x + layer.w * 0.5;
  const y0 = offset ? offset[1] : layer.y + layer.h * 0.04;
  const axis = offset ? sub([spec.ankle[0]*size[0], spec.ankle[1]*size[1]], offset) : [0, layer.h];
  const span = Math.max(1, dot(axis, axis));
  const lockEnd = offset ? 1 : 0.66;
  return (x, y, out) => {
    torso(x, y, out);
    const t = offset ? ((x - x0)*axis[0] + (y - y0)*axis[1]) / span : (y - y0) / layer.h;
    if (planted) {
      const lock = sstep(0, lockEnd, t);
      out[0] = lerp(out[0], x, lock);
      out[1] = lerp(out[1], y, lock);
    } else if (t > 0) {
      torso(x0, y0, root);
      const angle = clamp(legs.theta * 3 - legs.omega * 0.25, -0.14, 0.14);
      const c = Math.cos(angle), s = Math.sin(angle), mix = sstep(0, 0.32, t);
      out[0] = lerp(out[0], root[0] + (x - x0) * c - (y - y0) * s, mix);
      out[1] = lerp(out[1], root[1] + (x - x0) * s + (y - y0) * c, mix);
    }
  };
}

const point2 = p => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1]);
const plus = (p, q) => [p[0] + q[0], p[1] + q[1]];
const sub = (p, q) => [p[0] - q[0], p[1] - q[1]];
const mul = (p, k) => [p[0] * k, p[1] * k];
const dot = (p, q) => p[0] * q[0] + p[1] * q[1];
const perp = p => [-p[1], p[0]];
const norm = p => Math.hypot(p[0], p[1]);
const unit = p => mul(p, 1 / norm(p));
const turn = (p, a) => plus(mul(p, Math.cos(a)), mul(perp(p), Math.sin(a)));
const ease = t => smoother(clamp(t, 0, 1));
const zero = [0, 0];

function bindChain(link, H, K, A, sole = []) {
  const thigh = sub(K, H), shin = sub(A, K), axis = sub(A, H);
  const a = norm(thigh), b = norm(shin), d = norm(axis);
  if (!(a > 1e-5 && b > 1e-5)) throw Error('Invalid joint length');
  const u = unit(d > 1e-6 ? axis : thigh);
  const s = dot(thigh, perp(u));
  return { link, H, K, A, sole, a, b, d, u, s, hip: H, knee: K, end: A, z: 0,
    upper: unit(thigh), lower: unit(shin), load: 0 };
}

// Row orthogonalization applies I - J⁺J without forming a dense inverse.
function project(rows, v) {
  for (const r of rows) {
    const d = dot(r, v) + r[2] * v[2] + r[3] * v[3] + r[4] * v[4];
    for (let i = 0; i < v.length; i++) v[i] -= r[i] * d;
  }
  return v;
}

export function createSupport(model, collar) {
  const rig = model.lowerRig;
  if (!rig || ![1, 2].includes(rig.version)) return null;
  const px = p => [p[0] * model.size[0], p[1] * model.size[1]];
  const specs = rig.legs || [];
  if (!Array.isArray(specs) || specs.some(l => !l?.frame ||
    ![l.hip, l.knee, l.ankle, l.heel, l.toe].every(point2))) return null;
  const chains = specs.map(l => bindChain(l.frame, px(l.hip), px(l.knee), px(l.ankle), [px(l.heel), px(l.toe)]));
  if (!chains.length && !rig.pelvis) return null;
  const P = rig.pelvis ? px(rig.pelvis) : mul(chains.reduce((v, c) => plus(v, c.H), zero), 1 / chains.length);
  const spine = sub(rig.collar ? px(rig.collar) : collar, P), height = norm(spine);
  if (!(height > 1e-5)) return null;
  const U = unit(spine), S = perp(U), L = chains.length
    ? chains.reduce((n, c) => n + c.a + c.b, 0) / chains.length : height;
  const basis = (x, y) => plus(mul(S, x), mul(U, y));
  const g = rig.gravity ?? zero;
  if (!Number.isFinite(norm(g))) throw Error('Invalid gravity');
  const contacts = rig.contacts !== undefined ? rig.contacts : (rig.version === 1
    ? specs.filter(l => l.stance === 'planted').map(l => ({ link: l.frame, state: 'anchored' })) : null);
  if (!Array.isArray(contacts)) throw Error('Missing contact declaration');
  const pins = [], fixed = [], arms = new Map();
  for (const { link, state, local = zero, target } of contacts) {
    if (state === 'free') continue;
    if (state !== 'anchored') throw Error('Invalid contact state');
    const [frame, bone] = link.split('.');
    const arm = model.limbs?.arms?.find(a => frame === (a.side < 0 ? 'arm_l' : 'arm_r'));
    if (arm && !arms.has(arm.side)) arms.set(arm.side, bindChain(frame, arm.sh, arm.el, arm.tip));
    const c = arm ? arms.get(arm.side) : chains.find(x => x.link === frame);
    if (!c && link !== 'pelvis') throw Error('Unknown contact link');
    const origin = !bone ? c?.A ?? P : arm
      ? { elbow: c.K, tip: c.A }[bone]
      : { knee: c.K, ankle: c.A, heel: c.sole[0], toe: c.sole[1] }[bone];
    if (!Array.isArray(origin)) throw Error('Unknown contact point');
    const p = plus(origin, px(local)), to = target ? px(target) : p;
    if (![...p, ...to].every(Number.isFinite)) throw Error('Invalid contact point');
    if (c) {
      const joint = origin === c.K || norm(sub(p, c.K)) < 1e-5 ? 'pivot' : 'anchor';
      const goal = plus(joint === 'pivot' ? c.K : c.A, sub(to, p));
      if (c[joint] && norm(sub(c[joint], goal)) > 1e-6) throw Error('Conflicting contacts');
      c[joint] = goal;
    } else fixed.push({ offset: sub(p, P), to });
    pins.push({ p: to, c, w: 0 });
  }
  const all = [...chains, ...arms.values()];
  const com = mul(spine, 0.34), q = [0, 0, 0, 0, 0], v = [0, 0, 0];
  const delay = [2, 3, 5];
  const tracks = delay.map(() => [0, 0]);
  const span = pins.map(p => dot(p.p, S));
  const width = pins.length ? Math.max(...span) - Math.min(...span) : 0;
  const mix = sstep(0.06, 0.33, width / L);
  const rows = [], spring = [0, 0, 0];
  let age = 0;
  const tilt = t => 1 - sstep(0.08, 0.64, t);
  const rot = x => turn(x, q[2] / L);
  const root = x => plus(plus(P, q), rot(sub(x, P)));
  const field = { P, U, S, length: L, chains, arms, q, step, reset, bodyT, breath: 0 };
  for (const c of all) c.skin = chainSkin(c, bodyT);
  function bodyT(x, y, out) {
    const dx = x - P[0], dy = y - P[1];
    const t = (dx * U[0] + dy * U[1]) / height;
    const a = sstep(0.41, 0.78, t), b = sstep(0.78, 0.98, t), c = sstep(0.98, 1.12, t);
    const angle = q[2] / L * tilt(t);
    const co = Math.cos(angle) - 1, si = Math.sin(angle);
    for (let j = 0; j < 2; j++) {
      out[j] = (j ? y + si * dx + co * dy : x + co * dx - si * dy)
        + lerp(q[j], tracks[0][j] + q[j + 3], a) + b * (tracks[1][j] - tracks[0][j]) + c * (tracks[2][j] - tracks[1][j]);
    }
  }
  function row(n, offset, gap, chest = 0) {
    const r = project(rows, [(1 - chest) * n[0], (1 - chest) * n[1], dot(n, perp(offset)) / L, chest * n[0], chest * n[1]]);
    const len = Math.hypot(...r);
    if (len < 1e-8) return;
    for (let i = 0; i < r.length; i++) {
      r[i] /= len;
      q[i] += gap * r[i] / len;
    }
    rows.push(r);
  }
  function solve(flex) {
    for (const c of all) {
      const free = clamp(1 - c.load, 0, 1);
      const pole = Math.abs(c.s) > 1e-6 ? Math.sign(c.s) : dot(sub(c.H, P), S) < -1e-6 ? -1 : 1;
      c.side = c.s + pole * flex * free * (c.a + c.b) * (0.0026 + 0.007 * ease((Math.abs(c.s) / (c.a + c.b) - 0.006) / 0.049));
      const radius = c.side ** 2 + ((c.a + c.b) * flex * (0.006 + 0.034 * free)) ** 2;
      if (c.pivot) {
        if (c.anchor && Math.abs(norm(sub(c.anchor, c.pivot)) - c.b) > 1e-6) return false;
        c.min = c.max = c.a;
      } else {
        const a = Math.sqrt(c.a*c.a - radius), b = Math.sqrt(c.b*c.b - radius);
        if (!Number.isFinite(a + b)) return false;
        c.min = Math.abs(a - b); c.max = a + b;
      }
    }
    for (let pass = 0; pass < 12; pass++) {
      rows.length = 0;
      let error = 0;
      for (const { offset, to } of fixed) {
        for (const axis of [S, U]) {
          const r = rot(offset), gap = dot(sub(to, plus(plus(P, q), r)), axis);
          error = Math.max(error, Math.abs(gap));
          row(axis, r, gap);
        }
      }
      const fixedRank = rows.length;
      for (const c of all) {
        const end = c.pivot || c.anchor;
        if (!end) continue;
        const hip = root(c.H), r = sub(c.H, P);
        const t = chains.includes(c) ? 0 : dot(r, U) / height;
        const chest = sstep(0.41, 0.78, t);
        if (t) bodyT(...c.H, hip);
        const delta = sub(hip, end), d = norm(delta), gap = clamp(d, c.min, c.max) - d;
        if (gap || Math.min(Math.abs(d - c.min), Math.abs(d - c.max)) < 1e-7) {
          error = Math.max(error, Math.abs(gap));
          const k = tilt(t);
          row(d > 1e-7 ? unit(delta) : U, mul(turn(r, k * q[2] / L), k), gap, chest);
        }
      }
      if (error < 1e-7) {
        rows.length = fixedRank;
        return true;
      }
    }
    return false;
  }
  function pose(c) {
    const H = c.hip = root(c.H);
    if (!chains.includes(c)) bodyT(...c.H, H);
    if (c.pivot) {
      c.knee = c.pivot;
      c.end = c.anchor || plus(c.knee, rot(sub(c.A, c.K)));
      c.z = 0;
    } else {
      const delta = c.anchor ? sub(c.anchor, H) : rot(sub(c.A, c.H));
      const d = c.anchor ? norm(delta) : clamp(c.d, c.min, c.max);
      const u = norm(delta) > 1e-6 ? unit(delta) : rot(c.u);
      c.end = c.anchor || plus(H, mul(u, d));
      const along = d > 1e-6 ? (c.a*c.a - c.b*c.b + d*d) / (2*d) : 0;
      c.knee = d > 1e-6 ? plus(H, plus(mul(u, along), mul(perp(u), c.side))) : plus(H, rot(sub(c.K, c.H)));
      c.z = Math.sqrt(Math.max(0, c.a*c.a - norm(sub(c.knee, H)) ** 2));
    }
  }

  function reset() {
    q.fill(0); v.fill(0); spring.fill(0);
    for (const p of tracks) p.fill(0);
    for (const p of pins) p.w = 1 / pins.length;
    field.breath = age = 0;
    if (!solve(0)) throw Error('Conflicting contacts');
    all.forEach(pose);
  }
  function step(dt, ms, F, gain, breath, drag) {
    if (!gain) return reset();
    const t = ms / 1000, h = Math.min(dt, 0.1);
    age += h;
    const amount = ease(age / 1.4) * gain;
    field.breath = gain * breath;
    const shift = amount * Math.sin(TAU * t / 5.6);
    const drive = 0.55 * shift + gain * ((F.bodyX || 0) - 0.32 * drag);
    const balance = plus(plus(P, com), mul(S, L * 0.042 * shift + 4.2 * dot(spring, S)));
    if (pins.length) {
      let center = pins.reduce((p, a) => plus(p, mul(a.p, a.w)), zero);
      for (let i = 1; i < pins.length; i++) {
        for (let j = 0; j < i; j++) {
          const a = pins[i], b = pins[j], axis = sub(a.p, b.p);
          const d = clamp(dot(sub(balance, center), axis) / Math.max(1e-8, dot(axis, axis)), -a.w, b.w);
          a.w += d; b.w -= d;
          center = plus(center, mul(axis, d));
        }
      }
      for (const c of all) c.load = 0;
      for (const p of pins) if (p.c) p.c.load += p.w;
    }
    const gainAlong = n => {
      const m = project(rows, [n[0], n[1], dot(n, perp(rot(com))) / L, 0, 0]);
      return Math.min(1, Math.hypot(...m));
    };
    const x = (0.009 + 0.011 * mix) * drive * gainAlong(S);
    const cycle = 0.5 - 0.5 * Math.cos(TAU * t / 3);
    const y = (0.009 * gain * (F.bodyY || 0) - amount * (0.001 + (0.014 - 0.005 * mix) * cycle)) * gainAlong(U);
    const target = [...plus(basis(L * x, L * y), mul(g, amount * L / 144)), L * (0.014 * gain * (F.bodyZ || 0) - 0.017 * drive)];
    const n = Math.ceil(h / LIMB_FIXED_DT);
    for (let j = 0; j < n; j++) for (let i = 0; i < 3; i++) {
      v[i] += (144 * (target[i] - spring[i]) - 19 * v[i]) * h / n;
      spring[i] += v[i] * h / n;
    }
    const lastRows = rows.slice(), old = q.slice(), prev = tracks.map(p => p.slice());
    const gaze = amount * Math.sin(TAU * t / 6.8) + gain * ((F.yaw || 0) / 32 + (F.bodyLean || 0) * 0.3);
    const offsets = tracks.map((p, i) => {
      const goal = basis(
        (0.78 - 0.08 * i) * dot(spring, S) + (0.001 + 0.0008 * i) * gaze * L,
        0.32 * dot(spring, U) + (0.0026 + 0.00055 * i) * amount * breath * L,
      );
      const a = -Math.expm1(-h * 60 / delay[i]);
      return p.map((z, j) => lerp(z, goal[j], a));
    });
    for (let w = 1; w >= 1 / 64; w *= 0.5) {
      for (let j = 0; j < 3; j++) {
        q[j] = lerp(old[j], spring[j], w);
        for (let k = 0; k < 2; k++) tracks[j][k] = lerp(prev[j][k], offsets[j][k], w);
      }
      q[3] = q[4] = 0;
      if (solve(amount * w)) {
        all.forEach(pose);
        return;
      }
    }
    rows.splice(0, rows.length, ...lastRows);
    q.splice(0, q.length, ...old);
    tracks.splice(0, 3, ...prev);
  }
  reset();
  return field;
}

function boneMap(p, v, a, b, length, out) {
  const x = p[0], y = p[1], dx = b[0] - a[0], dy = b[1] - a[1];
  const t = (x * v[0] + y * v[1]) / length, d = y * v[0] - x * v[1];
  const r = Math.hypot(dx, dy);
  out[0] = a[0] + dx * t - d * (r > 1e-6 ? dy / r : v[1]);
  out[1] = a[1] + dy * t + d * (r > 1e-6 ? dx / r : v[0]);
  return t;
}

function chainSkin(c, torso) {
  const hi = [], lo = [], p = [];
  const edge = Math.max(-0.4, Math.min(0, ...c.sole.map(pt => dot(sub(pt, c.A), c.lower) / c.b)));
  return (x, y, out) => {
    p[0] = x - c.H[0]; p[1] = y - c.H[1];
    const t = boneMap(p, c.upper, c.hip, c.knee, c.a, hi);
    p[0] = x - c.K[0]; p[1] = y - c.K[1];
    const u = boneMap(p, c.lower, c.knee, c.end, c.b, lo);
    const bisector = (u * c.b + (t - 1) * c.a) / Math.min(c.a, c.b);
    const joint = ease(0.5 + bisector / Math.min(0.48, Math.max(1e-5, 1 + dot(c.lower, c.upper))));
    const end = ease((u - edge - 0.58) / 0.29) * joint;
    const start = Math.max(joint, ease(t / 0.24));
    torso(x, y, out);
    for (let j = 0; j < 2; j++) {
      const rigid = (j ? y : x) + (c.end[j] - c.A[j]);
      out[j] = lerp(lerp(out[j], lerp(hi[j], lo[j], joint), start), rigid, end);
    }
  };
}

export function bindContactMesh(mesh, c) {
  const { rest, pos, idx } = mesh, locked = new Map();
  function pin([x, y], goal, origin) {
    for (let j = 0; j < idx.length; j += 3) {
      const a = idx[j]*2, b = idx[j+1]*2, d = idx[j+2]*2;
      const ux = rest[b]-rest[a], uy = rest[b+1]-rest[a+1], vx = rest[d]-rest[a], vy = rest[d+1]-rest[a+1];
      const det = ux*vy - uy*vx;
      if (!det) continue;
      const u = ((x-rest[a])*vy - (y-rest[a+1])*vx)/det;
      const v = ((y-rest[a+1])*ux - (x-rest[a])*uy)/det;
      if (u < -1e-7 || v < -1e-7 || u+v > 1.0000001) continue;
      for (const i of [a,b,d]) locked.set(i, sub(goal, origin));
      break;
    }
  }
  if (c.pivot) pin(c.K, c.pivot, c.K);
  if (c.anchor) for (const p of [c.A, ...c.sole]) pin(p, c.anchor, c.A);
  return () => {
    for (const [i, delta] of locked) {
      pos[i] = rest[i] + delta[0];
      pos[i+1] = rest[i+1] + delta[1];
    }
  };
}

function skirtContact(mesh, field) {
  const { rest, pos } = mesh, tmp = [], binds = [];
  for (let i = 0; i < rest.length; i += 2) {
    const weights = [];
    let sum = 0;
    for (const c of field.chains) {
      const p = [rest[i] - c.H[0], rest[i+1] - c.H[1]];
      const t = dot(p, c.upper) / c.a, radius = Math.abs(dot(p, perp(c.upper))) / c.a;
      const w = sstep(-0.32, 0.22, t) * (1 - sstep(0.12, 0.40, radius)) * (1 - sstep(0.76, 1.1, t));
      if (w > 0) weights.push({ w, c });
      sum += w;
    }
    if (sum) binds.push({ i, weights, sum });
  }
  return () => {
    for (const { i, weights, sum } of binds) {
      let dx = 0, dy = 0;
      for (const { w, c } of weights) {
        c.skin(rest[i], rest[i+1], tmp);
        dx += (tmp[0] - pos[i]) * w;
        dy += (tmp[1] - pos[i+1]) * w;
      }
      pos[i] += dx / Math.max(1, sum);
      pos[i+1] += dy / Math.max(1, sum);
    }
  };
}

export function createLimbPhysics(model, layers, byName, head, user) {
  const { HX, R0, S, CHIN_Y, FACE_H, BODY_BOTTOM, body, bodyT, dressHemT } = head;
  const BODY_SPAN = Math.max(200 * S, BODY_BOTTOM - CHIN_Y);
  const waistY = (model.limbs && model.limbs.legs && model.limbs.legs.waistY) || model.waistY || (CHIN_Y + 0.45 * BODY_SPAN);

  const limbDrive = {
    active: false, breathRaw: 0.5, dragNormX: 0, velYaw: 0,
    bodyX: 0, bodyZ: 0, headTilt: 0, mouthOpen: 0,
    handLX: 0, handLY: 0, handRX: 0, handRY: 0,
    isJelly: false, jellySqVel: 0, jellyBend: 0,
    tapW: 0, patW: 0, tapSide: 1, outYaw: 0,
  };

  const layerIndexByName = {};
  for (let i = 0; i < layers.length; i++) layerIndexByName[layers[i].name] = i;

  const twL = byName['上衣'] || layers.find((L) => L.bustTarget || (L.path === '上半身' && L.name !== '首'));
  const support = createSupport(model, [HX, head.collarY ?? CHIN_Y]);
  if (support) body.support = support;
  const rawArms = (model.limbs && Array.isArray(model.limbs.arms)) ? model.limbs.arms : [];
  const gripSide = byName.held_grip?.limbSide;

  const arms = rawArms.map((sp) => {
    const shX = sp.sh[0], shY = sp.sh[1];
    const elX = sp.el[0], elY = sp.el[1];
    const tipX = sp.tip[0], tipY = sp.tip[1];
    const d1x = elX - shX, d1y = elY - shY;
    const L1 = Math.max(20 * S, Math.hypot(d1x, d1y));
    const u1x = d1x / L1, u1y = d1y / L1;
    const d2x = tipX - elX, d2y = tipY - elY;
    const L2 = Math.max(20 * S, Math.hypot(d2x, d2y));
    const u2x = d2x / L2, u2y = d2y / L2;
    const dax = tipX - shX, day = tipY - shY;
    const Ltot = Math.max(36 * S, Math.hypot(dax, day));
    const uax = dax / Ltot, uay = day / Ltot;
    const side = sp.side < 0 ? -1 : 1;

    let handAnchored = !!sp.handAnchored;
    if (sp.handAnchored === undefined && twL) {
      const out1 = side * d1x / L1;
      const in2 = side * d2x / L2;
      const tipInTorso = tipX >= twL.x - 40 && tipX <= twL.x + twL.w + 40 && tipY >= twL.y && tipY <= twL.y + twL.h + 120;
      handAnchored = tipInTorso && ((out1 > 0.18 && in2 < -0.22) || in2 < -0.35);
    }

    const sleeveExitS = sp.sleeveExit && typeof sp.sleeveExit.s === 'number' ? clamp(sp.sleeveExit.s, 0, 0.85) : 0;
    const pivX = sp.sleeveExit && Array.isArray(sp.sleeveExit.pt) ? sp.sleeveExit.pt[0] : shX;
    const pivY = sp.sleeveExit && Array.isArray(sp.sleeveExit.pt) ? sp.sleeveExit.pt[1] : shY;
    const remLen = Math.max(40 * S, Ltot - sleeveExitS * L1);

    const wrX = Array.isArray(sp.wr) && sp.wr.length >= 2 ? sp.wr[0] : lerp(elX, tipX, 0.72);
    const wrY = Array.isArray(sp.wr) && sp.wr.length >= 2 ? sp.wr[1] : lerp(elY, tipY, 0.72);
    const wrProj1 = ((wrX - shX) * u1x + (wrY - shY) * u1y) / L1;
    const wrProjAll = ((wrX - shX) * uax + (wrY - shY) * uay) / Ltot;

    let elOutX, elOutY;
    if (Array.isArray(sp.elOut) && sp.elOut.length >= 2) {
      elOutX = sp.elOut[0];
      elOutY = sp.elOut[1];
    } else {
      const projChord = ((elX - shX) * uax + (elY - shY) * uay);
      const bx = (elX - shX) - projChord * uax;
      const by = (elY - shY) - projChord * uay;
      const bLen = Math.hypot(bx, by);
      if (bLen > 12 * S) {
        elOutX = bx / bLen;
        elOutY = by / bLen;
        if (side * elOutX < 0) { elOutX = -elOutX; elOutY = -elOutY; }
      } else {
        elOutX = side * 0.92;
        elOutY = 0.39;
      }
    }

    const refL1 = 480 * S;
    const lenScale1 = clamp(Math.sqrt(refL1 / Math.max(120 * S, L1)), 0.80, 1.24);
    const lenScale2 = clamp(Math.sqrt(refL1 / Math.max(120 * S, L2)), 0.80, 1.24);

    const evalBaseW1 = (px, py) => {
      if (sleeveExitS > 0) {
        const sPiv = ((px - pivX) * u1x + (py - pivY) * u1y) / remLen;
        return smoother(clamp(sPiv / 0.28, 0, 1));
      }
      const pAll = ((px - shX) * uax + (py - shY) * uay) / Ltot;
      return smoother(clamp((pAll - 0.02) / 0.36, 0, 1));
    };
    const elW1 = evalBaseW1(elX, elY);
    const wrW1 = evalBaseW1(wrX, wrY);
    const wrW2 = smoother(clamp((wrProj1 - 0.72) / 0.50, 0, 1));
    const poseGain = typeof sp.poseGain === 'number' ? sp.poseGain : (handAnchored ? 0.56 : 1.0);
    const dx = wrX - elX, dy = wrY - elY;
    const forearm = Math.hypot(dx, dy);
    const mobile = (!model.heldGrip || gripSide === -side) && Array.isArray(sp.wr) && sp.wr.length >= 2 &&
      forearm > 20 * S && (tipX - wrX) * dx + (tipY - wrY) * dy >= 0;
    let wristLift = 0, elbowDrape = 0.028 * poseGain * L2;
    if (mobile && handAnchored) {
      const upper = Math.hypot(elX - pivX, elY - pivY);
      const slack = 1 - Math.hypot(wrX - pivX, wrY - pivY) / (upper + forearm);
      const limit = 0.022 * Math.min(upper, forearm, FACE_H) * sstep(0, 0.1, slack);
      elbowDrape = Math.min(elbowDrape, poseGain * limit);
    } else if (mobile && wrW1 === 1) {
      // Only the free span beyond the supported span can add lift at the cuff.
      const compliance = clamp(poseGain, 0, 1) * sstep(0, 1, 1 - 2 * sleeveExitS);
      wristLift = 0.065 * Math.min(forearm, 1.5 * FACE_H) * Math.abs(dx) / forearm * compliance;
    }

    let minArmLayerIdx = 1e9;
    let armMinX = 1e9, armMaxX = -1e9, armMinY = 1e9, armMaxY = -1e9;
    for (let i = 0; i < layers.length; i++) {
      const L = layers[i];
      if (L.limbSide === side) {
        if (i < minArmLayerIdx) minArmLayerIdx = i;
        if (L.x < armMinX) armMinX = L.x;
        if (L.x + L.w > armMaxX) armMaxX = L.x + L.w;
        if (L.y < armMinY) armMinY = L.y;
        if (L.y + L.h > armMaxY) armMaxY = L.y + L.h;
      }
    }

    return {
      side,
      layer: sp.layer || (side < 0 ? '腕R' : '腕L'),
      shX, shY, elX, elY, wrX, wrY, tipX, tipY,
      L1, u1x, u1y, L2, u2x, u2y, Ltot, uax, uay,
      elOutX, elOutY,
      poseGain, wristLift, elbowDrape,
      projWrX: wristLift ? dx / (forearm * forearm) : 0,
      projWrY: wristLift ? dy / (forearm * forearm) : 0,
      handAnchored,
      sleeveExitS, pivX, pivY, remLen,
      lenScale1, lenScale2,
      elW1, wrW1, wrW2, wrProj1, wrProjAll,
      minArmLayerIdx,
      armBox: armMinX < armMaxX ? [armMinX, armMinY, armMaxX, armMaxY] : null,
      theta1: 0, omega1: 0, prevOmega1: 0,
      theta2: 0, omega2: 0, prevOmega2: 0,
      theta3: 0, omega3: 0,
      liftY: 0, liftVy: 0,
      cuffDropY: 0,
      c1: 1, s1: 0, c2: 1, s2: 0, c3: 1, s3: 0,
      rotElX: elX, rotElY: elY,
      rotWrX: wrX, rotWrY: wrY,
      lastWristDx: 0, lastWristDy: 0,
    };
  });

  const bySide = {};
  const follow = createBreathFollow();
  for (const a of arms) bySide[a.side] = a;

  // Automatically detect hanging wide-sleeve layers on sides without a rigged arm (e.g. wide Hanfu sleeves).
  // Chest lapels stay 100% locked inside |x - HX| <= lapelGuard; only outer hanging sleeve fabric articulates.
  const wideSleeves = [];
  const wideSleeveByLayer = {};
  for (let i = 0; i < layers.length; i++) {
    const L = layers[i];
    if (L.hidden || L.path !== '上半身' || typeof L.limbSide === 'number' || L.bustTarget || L.name === '首' || isLegLayer(L)) continue;
    if (L.h < 3.6 * R0) continue;
    const leftExt = HX - L.x;
    const rightExt = (L.x + L.w) - HX;
    if (leftExt > 2.2 * R0 && rightExt > 2.2 * R0) continue; // symmetric centered topwear, not a side sleeve
    const side = rightExt > leftExt ? 1 : -1;
    if (bySide[side]) continue; // side already has a full articulated arm rig
    const farExt = side < 0 ? leftExt : rightExt;
    if (farExt < 2.6 * R0) continue;
    const ws = {
      name: L.name,
      side,
      x0: L.x, y0: L.y, w: L.w, h: L.h,
      pivX: HX + side * 2.05 * R0,
      pivY: L.y + 0.16 * L.h,
      lapelInner: 1.92 * R0,
      lapelOuter: 2.95 * R0,
      phi1: 0, w1: 0, prevW1: 0,
      phi2: 0, w2: 0,
      liftY: 0, liftVy: 0,
    };
    wideSleeves.push(ws);
    wideSleeveByLayer[L.name] = ws;
  }

  const looseHands = !arms.length && wideSleeves.length
    ? layers.filter(l => !l.hidden && l.path === '上半身' && /^hand(_|$)/.test(l.name)) : [];
  const palmY = Math.min(...looseHands.map(l => l.y));
  function palmLift(x, y, out) {
    const w = looseHands.length ? sstep(palmY - FACE_H, palmY, y) : 0;
    bodyT(x, y - 0.012 * FACE_H * w * follow.sample(0), out);
  }

  // Automatically detect hanging open-front garment layers (cardigan plackets / long coat tails)
  // that extend well below the waist and/or overlap an arm's medial edge in front of it.
  const tailSpanRef = Math.max(80 * S, BODY_BOTTOM - waistY);
  const topwearSeamMeta = {};
  for (let i = 0; i < layers.length; i++) {
    const L = layers[i];
    if (L.hidden || L.path !== '上半身' || typeof L.limbSide === 'number' || L.name === '首' || isLegLayer(L)) continue;
    const belowWaist = (L.y + L.h) - waistY;
    const hasLongTail = belowWaist > 0.36 * tailSpanRef;
    const placketSides = [];
    for (const a of arms) {
      if (a.handAnchored || a.sleeveExitS > 0 || !a.armBox) continue;
      if (i <= a.minArmLayerIdx) continue;
      const ab = a.armBox;
      const ox0 = Math.max(L.x, ab[0]), oy0 = Math.max(L.y, ab[1]);
      const ox1 = Math.min(L.x + L.w, ab[2]), oy1 = Math.min(L.y + L.h, ab[3]);
      if (ox1 > ox0 + 16 * S && oy1 > oy0 + 140 * S && (L.y + L.h) > a.elY + 0.25 * a.L2) {
        placketSides.push(a.side);
      }
    }
    if (hasLongTail || placketSides.length > 0) {
      topwearSeamMeta[L.name] = {
        hasLongTail,
        placketSides,
        placketTopY: Math.max(CHIN_Y + 0.80 * FACE_H, waistY - 0.14 * BODY_SPAN),
        tailBottomY: L.y + L.h,
      };
    }
  }

  let tipPhi = 0, tipVelocity = 0, opening = 0, openingVelocity = 0;
  let swing = 0, swingVelocity = 0;
  const supports = support ? [] : layers.filter(l => !l.hidden && isLegLayer(l) && isPlantedLeg(l, layers, BODY_BOTTOM))
    .sort((a, b) => center(a) - center(b));
  const [left, right] = supports;
  const stance = supports.length === 2
    ? clamp((bottom(right) - bottom(left)) / (0.1 * Math.min(left.h, right.h)), -1, 1)
    : 0;
  // As the panel swings toward the nearer foot, transfer less of the
  // lateral hip travel to its edge. Unpaired flounces keep their full bend.
  const isolation = 0.4 + 0.3 * Math.abs(stance);
  const legs = {
    theta: 0, omega: 0, prevOmega: 0,
    hemTheta: 0, hemOmega: 0,
    c: 1, s: 0,
    spread: 0, weightY: 0, weightVy: 0,
    waistY,
  };

  let prevYawForLimbs = 0;
  let prevBodySv = 0;
  let prevBodyRv = 0;
  let prevBodyBounceV = 0;
  let filtAccX = 0, filtAccR = 0, filtAccY = 0;
  let prevDrv = null;
  let accum = 0;

  function applyUnilateralWall(theta, omega, side, wNat, wallStart, hardCap) {
    const inward = -side * theta;
    const inVel = -side * omega;
    let extraAcc = 0;
    if (inward > wallStart) {
      extraAcc += -side * (-4.8 * wNat * wNat * (inward - wallStart));
      if (inVel > 0) extraAcc += -side * (-2.8 * wNat * inVel);
    }
    return { extraAcc, hardCap };
  }

  function stepSub(h, t, drv) {
    follow.step(h, clamp(drv.inhale * drv.kOn, -1, 1));
    const {
      kOn, cs, breathRaw, dragNormX, velYaw, bodyX, bodyZ, headTilt, mouthOpen,
      handLX, handLY, handRX, handRY, isJelly, jAmp, jSqNorm, jellyBend,
      tapW, patW, tapSide, outYaw, bodyAccX, bodyAccR, bodyAccY,
    } = drv;

    for (let i = 0; i < arms.length; i++) {
      const a = arms[i];
      const side = a.side;
      const phase = side < 0 ? 0.0 : 2.15;

      const breathPhase = breathRaw - 0.5;
      const breathFloat = side * (
        0.004 * breathPhase +
        0.002 * Math.sin(t * 0.52 + phase)
      );
      const hX = side < 0 ? handRX : handLX;
      const hY = side < 0 ? handRY : handLY;
      const speakDrive = hX * 0.008;

      const gravPendulum = body.roll * (a.handAnchored ? 0.24 : 0.85);
      const shoulderInert = -clamp(bodyAccX * 0.00005, -0.014, 0.014) - clamp(bodyAccR * 0.004, -0.010, 0.010);
      const turnCounter = -bodyZ * 0.0014 - bodyX * 0.0008 - outYaw * 0.0004 - headTilt * 0.0005 - velYaw * 0.0004;
      const dragTrail = -dragNormX * 0.038;
      const isTappedSide = (side * tapSide) > 0 ? 1.0 : 0.45;
      const gestureArm1 = tapW * (side * 0.024 * isTappedSide) + patW * (-side * 0.016);
      const jellyFlare = isJelly ? (side * jSqNorm * 0.040 - jellyBend * 0.30) : (side * jSqNorm * 0.007);

      const rawT1 = kOn * a.poseGain * (
        (breathFloat + speakDrive + turnCounter + dragTrail + gestureArm1 + gravPendulum + shoulderInert) * jAmp + jellyFlare
      );
      const max1 = isJelly ? 0.075 : 0.015;
      const max1Eff = (!a.handAnchored && (-side * rawT1 > 0)) ? Math.min(max1, 0.010) : max1;
      const tgt1 = max1Eff * Math.tanh(rawT1 / max1Eff);

      a.prevOmega1 = a.omega1;
      const w1 = (isJelly ? 9.2 : 7.4) * a.lenScale1;
      const z1 = isJelly ? 0.60 : 0.84;
      let acc1 = w1 * w1 * (tgt1 - a.theta1) - 2 * z1 * w1 * a.omega1;
      if (!a.handAnchored) {
        acc1 += applyUnilateralWall(a.theta1, a.omega1, side, w1, 0.004, 0.012).extraAcc;
      }
      a.omega1 += acc1 * h;
      a.theta1 += a.omega1 * h;
      if (!a.handAnchored && (-side * a.theta1 > 0.012)) {
        a.theta1 = -side * 0.012;
        if (-side * a.omega1 > 0) a.omega1 = 0;
      }

      const lag2 = -Math.tanh(a.omega1 * 0.03) * (isJelly ? 0.010 : 0.004);
      const breathElbow = side * (0.0015 * Math.sin(t * 0.52 - 0.65 + phase));
      const anchBoost = a.handAnchored ? 1.50 : 1.0;
      const rawT2 = kOn * a.poseGain * anchBoost * (
        (a.handAnchored ? a.theta1 * 0.55 : -a.theta1 * 0.32 + body.roll * 0.12) +
        lag2 + breathElbow
      );
      const max2In = isJelly ? 0.020 : 0.010;
      const max2Out = a.handAnchored ? (isJelly ? 0.11 : 0.055) : (isJelly ? 0.014 : 0.005);
      const lim2 = (!a.handAnchored && (-side * rawT2 > 0)) ? max2In : max2Out;
      const tgt2 = lim2 * Math.tanh(rawT2 / Math.max(lim2, 1e-4));

      a.prevOmega2 = a.omega2;
      const w2 = (isJelly ? 8.4 : 7.0) * a.lenScale2;
      const z2 = isJelly ? 0.58 : 0.82;
      let acc2 = w2 * w2 * (tgt2 - a.theta2) - 2 * z2 * w2 * a.omega2;
      if (!a.handAnchored) {
        acc2 += applyUnilateralWall(a.theta2, a.omega2, side, w2, 0.006, max2In).extraAcc;
      }
      a.omega2 += acc2 * h;
      a.theta2 += a.omega2 * h;
      if (!a.handAnchored) {
        if (-side * a.theta2 > max2In) {
          a.theta2 = -side * max2In;
          if (-side * a.omega2 > 0) a.omega2 = 0;
        } else if (side * a.theta2 > max2Out) {
          a.theta2 = side * max2Out;
          if (side * a.omega2 > 0) a.omega2 = 0;
        }
      }

      const lag3 = -Math.tanh((a.omega1 + a.omega2) * 0.025) * (isJelly ? 0.008 : 0.004);
      const breathWrist = side * (0.002 * Math.sin(t * 0.52 - 1.25 + phase));
      const rawT3 = kOn * a.poseGain * (lag3 + breathWrist);
      const max3 = isJelly ? 0.016 : 0.006;
      const tgt3 = max3 * Math.tanh(rawT3 / max3);
      const w3 = isJelly ? 7.6 : 6.6;
      const z3 = isJelly ? 0.58 : 0.80;
      let acc3 = w3 * w3 * (tgt3 - a.theta3) - 2 * z3 * w3 * a.omega3;
      a.omega3 += acc3 * h;
      a.theta3 = clamp(a.theta3 + a.omega3 * h, -max3, max3);

      const tgtLiftY = kOn * a.poseGain * (
        -2.2 * cs * breathPhase -
        hY * 0.8 * cs +
        0.6 * cs * Math.sin(t * 0.52 - 0.35 + phase) -
        tapW * 2.2 * cs * isTappedSide -
        patW * 1.2 * cs -
        clamp(bodyAccY * 0.004, -2.5 * cs, 2.5 * cs) -
        (isJelly ? jSqNorm * 4.0 * cs : jSqNorm * 1.2 * cs)
      );
      const wLift = 4.8, zLift = 0.82;
      a.liftVy += (wLift * wLift * (tgtLiftY - a.liftY) - 2 * zLift * wLift * a.liftVy) * h;
      a.liftY = clamp(a.liftY + a.liftVy * h, -7 * cs, 7 * cs);
      a.cuffDropY = kOn * a.poseGain * (0.6 * cs * Math.sin(t * 0.52 - 1.1 + phase) - a.liftVy * 0.025);
    }

    for (let i = 0; i < wideSleeves.length; i++) {
      const ws = wideSleeves[i];
      const side = ws.side;
      const phase = side < 0 ? 0.35 : 2.50;
      const breathPhase = breathRaw - 0.5;
      const rawP1 = kOn * (
        side * (0.034 * breathPhase + 0.026 * Math.sin(t * 0.50 + phase) + 0.015 * Math.sin(t * 0.88 + phase)) -
        dragNormX * 0.115 -
        bodyZ * 0.0102 -
        outYaw * 0.0024 -
        clamp(bodyAccX * 0.00022, -0.054, 0.054) +
        body.roll * 0.42
      ) * jAmp;
      const maxP1 = isJelly ? 0.098 : 0.078;
      const maxP1Eff = (-side * rawP1 > 0) ? Math.min(maxP1, 0.016) : maxP1;
      const tgtP1 = maxP1Eff * Math.tanh(rawP1 / maxP1Eff);
      ws.prevW1 = ws.w1;
      const wS1 = isJelly ? 8.0 : 7.4, zS1 = isJelly ? 0.46 : 0.54;
      ws.w1 += (wS1 * wS1 * (tgtP1 - ws.phi1) - 2 * zS1 * wS1 * ws.w1) * h;
      ws.phi1 = clamp(ws.phi1 + ws.w1 * h, -maxP1, maxP1);
      if (-side * ws.phi1 > 0.022) { ws.phi1 = -side * 0.022; if (-side * ws.w1 > 0) ws.w1 = 0; }

      const lagS2 = -Math.tanh(ws.w1 * 0.07) * 0.018;
      const rawP2 = kOn * (
        ws.phi1 * 0.86 + lagS2 +
        side * (0.026 * Math.sin(t * 0.50 - 0.95 + phase) + 0.016 * Math.cos(t * 1.15 + phase))
      );
      const maxP2 = isJelly ? 0.118 : 0.092;
      const tgtP2 = maxP2 * Math.tanh(rawP2 / maxP2);
      const wS2 = isJelly ? 7.0 : 6.4, zS2 = isJelly ? 0.42 : 0.50;
      ws.w2 += (wS2 * wS2 * (tgtP2 - ws.phi2) - 2 * zS2 * wS2 * ws.w2) * h;
      ws.phi2 = clamp(ws.phi2 + ws.w2 * h, -maxP2, maxP2);

      const tgtL = kOn * (-6.8 * cs * breathPhase + 3.4 * cs * Math.sin(t * 0.50 - 0.4 + phase) - jSqNorm * 6.0 * cs);
      ws.liftVy += (24 * (tgtL - ws.liftY) - 6.4 * ws.liftVy) * h;
      ws.liftY = clamp(ws.liftY + ws.liftVy * h, -13 * cs, 13 * cs);
    }

    const lg = legs;
    const breathPhase = breathRaw - 0.5;
    if (support) {
      lg.prevOmega = lg.omega;
      lg.omega = (support.q[2] / support.length - lg.theta) / h;
      lg.theta = support.q[2] / support.length;
    } else {
      const rawHip = kOn * (
        0.006 * Math.sin(t * 0.43 + 0.40) +
        bodyX * 0.0024 +
        bodyZ * 0.0020 +
        outYaw * 0.0005 -
        dragNormX * 0.045 -
        clamp(bodyAccX * 0.00009, -0.020, 0.020) +
        (isJelly ? jellyBend * 0.20 : 0)
      );
      const maxHip = isJelly ? 0.042 : 0.020;
      const tgtHip = maxHip * Math.tanh(rawHip / maxHip);
      lg.prevOmega = lg.omega;
      const wHip = isJelly ? 8.2 : 7.4, zHip = isJelly ? 0.56 : 0.78;
      lg.omega += (wHip * wHip * (tgtHip - lg.theta) - 2 * zHip * wHip * lg.omega) * h;
      lg.theta += lg.omega * h;
    }

    const lagHem = -Math.tanh(lg.omega * 0.06) * (isJelly ? 0.014 : 0.008);
    const rawHem = kOn * (
      lg.theta * 0.55 +
      lagHem +
      0.005 * Math.sin(t * 0.43 - 0.78)
    );
    const maxHem = isJelly ? 0.055 : 0.024;
    const tgtHem = maxHem * Math.tanh(rawHem / maxHem);
    const wHem = isJelly ? 7.2 : 6.4, zHem = isJelly ? 0.50 : 0.70;
    lg.hemOmega += (wHem * wHem * (tgtHem - lg.hemTheta) - 2 * zHem * wHem * lg.hemOmega) * h;
    lg.hemTheta += lg.hemOmega * h;

    // Follow the moving waist with a delay. The signed breath opens both
    // sides together even when the lateral pendulum is nearly at rest.
    const flare = clamp(kOn * (drv.flare + 0.012 * jSqNorm), -0.05, 0.05);
    openingVelocity += (64 * (flare - opening) - 13 * openingVelocity) * h;
    opening += openingVelocity * h;
    swingVelocity += (36 * (kOn * drv.rebound - swing) - 10 * swingVelocity) * h;
    swing += swingVelocity * h;
    tipVelocity += (64 * (body.hemPhi - tipPhi) - 13 * tipVelocity) * h;
    tipPhi += tipVelocity * h;

    lg.spread = kOn * (
      0.005 * breathPhase +
      0.003 * Math.sin(t * 0.52 + 1.0) +
      Math.abs(lg.hemTheta) * 0.14 +
      (isJelly ? Math.abs(jSqNorm) * 0.014 : Math.abs(jSqNorm) * 0.005)
    );
    if (support) return;
    const tgtWeightY = kOn * (
      1.4 * cs * Math.sin(t * 0.43 + 0.40) +
      bodyZ * 0.22 * cs +
      bodyX * 0.12 * cs
    );
    lg.weightVy += (22 * (tgtWeightY - lg.weightY) - 7.6 * lg.weightVy) * h;
    lg.weightY = clamp(lg.weightY + lg.weightVy * h, -6 * cs, 6 * cs);
  }

  function step(dt, timeMs, state) {
    const totalDt = Math.min(Math.max(dt, 0), 0.12);
    const { F, idle, dragAccX } = state;
    const active = user.body > 0.01 && (idle || limbDrive.active);
    const kOn = active ? user.body : 0;
    const cs = S;
    const extOn = limbDrive.active;
    const breathRaw = support ? 0.5 + 0.5 * support.breath : extOn ? limbDrive.breathRaw : (0.5 + 0.5 * body.breath);
    const dragNormX = extOn ? limbDrive.dragNormX : clamp(dragAccX / 12000, -1, 1);
    const velYaw = extOn ? limbDrive.velYaw : (totalDt > 1e-4 ? clamp((F.yaw - prevYawForLimbs) / totalDt, -180, 180) : 0);
    prevYawForLimbs = F.yaw;

    const rawAccX = totalDt > 1e-4 ? clamp((body.sv - prevBodySv) / totalDt, -900, 900) : 0;
    const rawAccR = totalDt > 1e-4 ? clamp((body.rv - prevBodyRv) / totalDt, -24, 24) : 0;
    const rawAccY = totalDt > 1e-4 ? clamp((body.bounceV - prevBodyBounceV) / totalDt, -1200, 1200) : 0;
    const aAcc = totalDt > 1e-5 ? (1 - Math.exp(-totalDt * 22)) : 1;
    filtAccX += (rawAccX - filtAccX) * aAcc;
    filtAccR += (rawAccR - filtAccR) * aAcc;
    filtAccY += (rawAccY - filtAccY) * aAcc;
    prevBodySv = body.sv;
    prevBodyRv = body.rv;
    prevBodyBounceV = body.bounceV;

    const inhale = support ? support.breath : extOn ? 2 * breathRaw - 1 : (F._actingBreath ?? body.breath - 0.5);
    const rebound = support && limbDrive.noBreath ? 0 : extOn ? limbDrive.rebound : F._actingRebound;
    const drv = {
      rebound: rebound ?? 0,
      flare: rebound == null ? 0.029 * inhale : 0.004 * inhale + 0.038 * rebound,
      kOn, cs, breathRaw, inhale, dragNormX, velYaw,
      bodyX: support ? F.bodyX * 11 : extOn ? limbDrive.bodyX : F.bodyX * 10,
      bodyZ: support ? (F.bodyZ || 0) * 8 : extOn ? limbDrive.bodyZ : F.roll * 0.35,
      headTilt: extOn ? limbDrive.headTilt : F.roll * 0.5,
      mouthOpen: extOn ? limbDrive.mouthOpen : clamp(F.mouthOpen, 0, 1),
      handLX: extOn ? limbDrive.handLX : 0,
      handLY: extOn ? limbDrive.handLY : 0,
      handRX: extOn ? limbDrive.handRX : 0,
      handRY: extOn ? limbDrive.handRY : 0,
      isJelly: extOn ? limbDrive.isJelly : false,
      jAmp: (extOn && limbDrive.isJelly) ? 1.30 : 1.0,
      jSqNorm: (extOn && limbDrive.isJelly)
        ? clamp(limbDrive.jellySqVel * 4.2, -1, 1)
        : clamp(body.bounceY / Math.max(12 * S, 1), -1, 1) * 0.65,
      jellyBend: extOn ? limbDrive.jellyBend : 0,
      tapW: extOn ? limbDrive.tapW : 0,
      patW: extOn ? limbDrive.patW : 0,
      tapSide: extOn ? limbDrive.tapSide : 1,
      outYaw: extOn ? limbDrive.outYaw : F.yaw,
      bodyAccX: filtAccX, bodyAccR: filtAccR, bodyAccY: filtAccY,
    };

    if (totalDt > 1e-6) {
      const pD = prevDrv || drv;
      accum += totalDt;
      const nSub = Math.floor((accum + 1e-9) / LIMB_FIXED_DT);
      const tEnd = timeMs * 0.001;
      const subDrv = Object.assign({}, drv);
      for (let sub = 0; sub < nSub; sub++) {
        const f = nSub > 1 ? (sub + 1) / nSub : 1;
        subDrv.breathRaw = lerp(pD.breathRaw, drv.breathRaw, f);
        subDrv.inhale = lerp(pD.inhale, drv.inhale, f);
        subDrv.rebound = lerp(pD.rebound, drv.rebound, f);
        subDrv.flare = lerp(pD.flare, drv.flare, f);
        subDrv.dragNormX = lerp(pD.dragNormX, drv.dragNormX, f);
        subDrv.velYaw = lerp(pD.velYaw, drv.velYaw, f);
        subDrv.bodyX = lerp(pD.bodyX, drv.bodyX, f);
        subDrv.bodyZ = lerp(pD.bodyZ, drv.bodyZ, f);
        subDrv.headTilt = lerp(pD.headTilt, drv.headTilt, f);
        subDrv.outYaw = lerp(pD.outYaw, drv.outYaw, f);
        subDrv.bodyAccX = lerp(pD.bodyAccX, drv.bodyAccX, f);
        subDrv.bodyAccR = lerp(pD.bodyAccR, drv.bodyAccR, f);
        subDrv.bodyAccY = lerp(pD.bodyAccY, drv.bodyAccY, f);
        const t = tEnd - (nSub - 1 - sub) * LIMB_FIXED_DT;
        stepSub(LIMB_FIXED_DT, t, subDrv);
        accum -= LIMB_FIXED_DT;
      }
      prevDrv = drv;
    }

    for (let i = 0; i < arms.length; i++) {
      const a = arms[i];
      a.c1 = Math.cos(a.theta1);
      a.s1 = Math.sin(a.theta1);
      const th12 = a.theta1 + a.theta2;
      a.c2 = Math.cos(th12);
      a.s2 = Math.sin(th12);
      const th123 = th12 + a.theta3;
      a.c3 = Math.cos(th123);
      a.s3 = Math.sin(th123);

      const ec1 = Math.cos(a.theta1 * a.elW1), es1 = Math.sin(a.theta1 * a.elW1);
      const elDx = a.elX - a.pivX, elDy = a.elY - a.pivY;
      a.rotElX = a.pivX + (elDx * ec1 + elDy * es1);
      a.rotElY = a.pivY + (-elDx * es1 + elDy * ec1);

      const wc1 = Math.cos(a.theta1 * a.wrW1), ws1 = Math.sin(a.theta1 * a.wrW1);
      const wrDx1 = a.wrX - a.pivX, wrDy1 = a.wrY - a.pivY;
      const wx1 = a.pivX + (wrDx1 * wc1 + wrDy1 * ws1);
      const wy1 = a.pivY + (-wrDx1 * ws1 + wrDy1 * wc1);
      const wc2 = Math.cos(a.theta2 * a.wrW2), ws2 = Math.sin(a.theta2 * a.wrW2);
      const wrDx2 = wx1 - a.rotElX, wrDy2 = wy1 - a.rotElY;
      a.rotWrX = a.rotElX + (wrDx2 * wc2 + wrDy2 * ws2);
      a.rotWrY = a.rotElY + (-wrDx2 * ws2 + wrDy2 * wc2);
    }
    legs.c = Math.cos(legs.theta);
    legs.s = Math.sin(legs.theta);
  }

  function armLocalPoint(a, x, y, out) {
    const th1 = a.theta1, th2 = a.theta2, th3 = a.theta3, ly = a.liftY;
    if (Math.abs(th1) < 1e-5 && Math.abs(th2) < 1e-5 && Math.abs(th3) < 1e-5 && Math.abs(ly) < 1e-4 &&
        !follow.sample(0) && !follow.sample(1)) {
      out[0] = x; out[1] = y;
      return 0;
    }
    const ox = x - a.shX, oy = y - a.shY;

    if (a.handAnchored) {
      const rawP1 = (ox * a.u1x + oy * a.u1y) / a.L1;
      const p1 = clamp(rawP1, 0, 1);
      const d1 = Math.hypot(x - (a.shX + p1 * a.L1 * a.u1x), y - (a.shY + p1 * a.L1 * a.u1y));
      const ex = x - a.elX, ey = y - a.elY;
      const p2 = clamp((ex * a.u2x + ey * a.u2y) / a.L2, 0, 1);
      const d2 = Math.hypot(x - (a.elX + p2 * a.L2 * a.u2x), y - (a.elY + p2 * a.L2 * a.u2y));
      const fB = smoother(clamp((d1 - d2 + 22 * S) / (44 * S), 0, 1));
      const sArc = (fB < 0.5 && rawP1 < 0) ? 0 : lerp(p1 * 0.5, 0.5 + p2 * 0.5, fB);

      // rootStart >= 0.5 * sleeveExitS keeps bellW(piv) === 0 (Law 7 sleeve-exit gap invariant).
      const rootStart = Math.max(0.05, a.sleeveExitS * 0.50);
      const rootSpan = Math.max(0.10, Math.min(0.22, 0.50 - rootStart));
      const rootW = smoother(clamp((sArc - rootStart) / rootSpan, 0, 1));
      const endW = 1 - 0.95 * smoother(clamp((sArc - 0.56) / 0.38, 0, 1));
      const bellW = rootW * endW;
      if (bellW <= 1e-4) {
        out[0] = x; out[1] = y;
        return 0;
      }

      const ang1 = th1 * bellW;
      const c1 = Math.cos(ang1), s1 = Math.sin(ang1);
      const px = x - a.pivX, py = y - a.pivY;
      let tx = a.pivX + (px * c1 + py * s1);
      let ty = a.pivY + (-px * s1 + py * c1);

      const elbowBell = rootW * (1 - smoother(clamp((sArc - 0.50) / 0.40, 0, 1)));
      if (elbowBell > 1e-4) {
        const bowPx = a.side * (th2 * 0.85 + th1 * 0.28) * a.L1 * 0.38;
        const drape = a.elbowDrape * follow.sample(p2);
        tx += a.elOutX * (bowPx + drape) * elbowBell;
        ty += a.elOutY * bowPx * elbowBell + ly * 0.85 * elbowBell;
      }
      out[0] = tx;
      out[1] = ty;
      return 0;
    }

    const proj1 = (ox * a.u1x + oy * a.u1y) / a.L1;
    let w1;
    if (a.sleeveExitS > 0) {
      if (proj1 <= a.sleeveExitS) {
        out[0] = x; out[1] = y;
        return 0;
      }
      const sFromPiv = ((x - a.pivX) * a.u1x + (y - a.pivY) * a.u1y) / a.remLen;
      w1 = smoother(clamp(sFromPiv / 0.28, 0, 1));
    } else {
      const projAll = (ox * a.uax + oy * a.uay) / a.Ltot;
      const wAxial = smoother(clamp((projAll - 0.02) / 0.36, 0, 1));
      // Medial armpit attenuation strictly vanishes by proj1 >= 0.56 so forearm/cuff/bracelet/hand share one rigid field (Law 12).
      const armpitZone = 1 - smoother(clamp((proj1 - 0.10) / 0.46, 0, 1));
      let medialFade = 1.0;
      if (armpitZone > 1e-4) {
        const outDist = a.side * (ox * a.u1y - oy * a.u1x);
        if (outDist < 0) {
          const mPin = smoother(clamp(-outDist / (0.28 * a.L1), 0, 1)) * armpitZone * 0.62;
          medialFade = 1 - mPin;
        }
      }
      w1 = wAxial * medialFade;
    }

    if (w1 <= 1e-4) {
      out[0] = x; out[1] = y;
      return 0;
    }

    const ang1 = th1 * w1;
    const c1 = Math.cos(ang1), s1 = Math.sin(ang1);
    const px = x - a.pivX, py = y - a.pivY;
    let tx = a.pivX + (px * c1 + py * s1);
    let ty = a.pivY + (-px * s1 + py * c1);

    const w2 = smoother(clamp((proj1 - 0.72) / 0.50, 0, 1)) * w1;
    if (w2 > 1e-4 && Math.abs(th2) > 1e-5) {
      const ang2 = th2 * w2;
      const c2 = Math.cos(ang2), s2 = Math.sin(ang2);
      const ex = tx - a.rotElX, ey = ty - a.rotElY;
      tx = a.rotElX + (ex * c2 + ey * s2);
      ty = a.rotElY + (-ex * s2 + ey * c2);
    }

    const proj2 = ((x - a.elX) * a.u2x + (y - a.elY) * a.u2y) / a.L2;
    const w3 = smoother(clamp((proj2 - 0.40) / 0.44, 0, 1)) * w1;
    if (w3 > 1e-4 && Math.abs(th3) > 1e-5) {
      const ang3 = th3 * w3;
      const c3 = Math.cos(ang3), s3 = Math.sin(ang3);
      const wx = tx - a.rotWrX, wy = ty - a.rotWrY;
      tx = a.rotWrX + (wx * c3 + wy * s3);
      ty = a.rotWrY + (-wx * s3 + wy * c3);
    }

    const liftProfile = 0.42 + 0.58 * smoother(clamp(proj1 / 1.15, 0, 1));
    ty += ly * w1 * liftProfile + a.cuffDropY * w3;

    // Use one continuous field for skin, cuff and jewellery, including painted overlaps.
    const reach = sstep(0, 1, proj2);
    const swing = 0.032 * Math.min(a.L2, 1.5 * FACE_H) * a.poseGain * w1 * reach;
    tx += a.side * swing * follow.sample(1 - w3);

    out[0] = tx;
    out[1] = ty;
    if (!a.wristLift) return 0;
    const wrist = smoother(clamp((x - a.elX) * a.projWrX + (y - a.elY) * a.projWrY, 0, 1));
    return a.wristLift * w1 * wrist * follow.sample(1 - wrist);
  }

  const tmpArm = [0, 0];
  function armDeform(a, x, y, out) {
    const anchored = support?.arms.get(a.side);
    if (anchored) return anchored.skin(x, y, out);
    const lift = armLocalPoint(a, x, y, tmpArm);
    bodyT(tmpArm[0], tmpArm[1], out);
    // Keep the vertical component out of body roll and the placket's local follow.
    out[1] -= lift;
  }

  // Wide-sleeve drape deformer: chest lapel stays 100% rigid on bodyT; only outer hanging sleeve cloth drapes.
  function wideSleeveDeform(ws, x, y, out) {
    const latDist = ws.side * (x - HX);
    if (latDist <= ws.lapelInner) {
      palmLift(x, y, out);
      return;
    }
    const wLat = smoother(clamp((latDist - ws.lapelInner) / Math.max(20 * S, ws.lapelOuter - ws.lapelInner), 0, 1));
    const wVert = smoother(clamp((y - (ws.y0 + 0.12 * ws.h)) / Math.max(40 * S, 0.28 * ws.h), 0, 1));
    const wDrape = wLat * wVert;
    if (wDrape <= 1e-4) {
      palmLift(x, y, out);
      return;
    }
    const wLower = smoother(clamp((y - (ws.y0 + 0.40 * ws.h)) / Math.max(40 * S, 0.46 * ws.h), 0, 1));
    const ang = (ws.phi1 + ws.phi2 * wLower) * wDrape;
    const c = Math.cos(ang), s = Math.sin(ang);
    const px = x - ws.pivX, py = y - ws.pivY;
    const ripple = (ws.phi2 - ws.phi1) * 34 * S * Math.sin(((y - ws.pivY) / Math.max(80 * S, ws.h * 0.45)) * Math.PI) * wLower * wDrape;
    const tx = ws.pivX + (px * c + py * s) + ripple;
    const ty = ws.pivY + (-px * s + py * c) + ws.liftY * wDrape;
    const lag = 0.012 * FACE_H * wDrape * follow.sample(1);
    palmLift(tx + ws.side * lag, ty, out);
  }

  const lowerSpan = Math.max(1, BODY_BOTTOM - waistY);
  function evalLowerOffset(x, y, outDelta, root = waistY, span = lowerSpan, suspended = 0) {
    const lg = legs;
    const sY = clamp((y - root) / span, 0, 1);
    const wHip = smoother(clamp((sY - 0.04) / 0.34, 0, 1));
    if (wHip <= 1e-4) {
      outDelta[0] = 0; outDelta[1] = 0;
      return;
    }
    const wHem = smoother(clamp((sY - 0.22) / 0.62, 0, 1));
    const hip = lg.theta * (1 - 0.75 * wHem * suspended);
    const ang = hip * wHip + lg.hemTheta * wHem;
    const c = Math.cos(ang), s = Math.sin(ang);
    const dx = x - HX;
    const dy = y - root;
    const flare = 1 + lg.spread * (0.45 * wHip + 0.55 * wHem);
    const rx = HX + (dx * c + dy * s) * flare;
    const sideSmooth = Math.tanh(dx / Math.max(40 * S, 0.72 * R0));
    const hemLift = Math.abs(lg.hemTheta) * span * 0.024 * wHem * sideSmooth * sideSmooth;
    const ry = root + (-dx * s + dy * c) + lg.weightY * sideSmooth * wHip * 0.36 - hemLift;
    outDelta[0] = rx - x;
    outDelta[1] = ry - y;
  }

  const tmpLow = [0, 0];
  function lowerLimbDeform(x, y, out, layer) {
    if (support) {
      bodyT(x, y, out);
      const { P, U, S: side, length } = support;
      const dx = x - P[0], dy = y - P[1];
      const r = dx * side[0] + dy * side[1], d = -(dx * U[0] + dy * U[1]);
      const free = sstep(-0.24, 0.48, d / length);
      const swing = (legs.hemTheta + tipPhi) * (d + length * 0.24) + opening * r;
      out[0] += free * (side[0] * swing + U[0] * r * legs.hemTheta);
      out[1] += free * (side[1] * swing + U[1] * r * legs.hemTheta);
      return;
    }
    const root = Math.max(waistY, layer.y);
    const span = Math.max(1, layer.y + layer.h - root);
    const t = clamp((y - root) / span, 0, 1);
    const distal = smoother(clamp((t - 0.3) / 0.55, 0, 1));
    const clearance = (BODY_BOTTOM - layer.y - layer.h) / lowerSpan;
    const suspended = sstep(0.02, 0.35, clearance);
    const phi = lerp(body.hemPhi, tipPhi, distal) * (1 - 0.28 * suspended);
    dressHemT(x, y, out, root, span, phi);
    evalLowerOffset(x, y, tmpLow, root, span, suspended);
    const radius = x - (layer.x + layer.w * 0.5);
    const free = suspended * distal;
    const drift = 0.011 * Math.min(span, layer.w) * stance * swing;
    out[0] = x + (out[0] - x + tmpLow[0]) * (1 - isolation * free) + (radius * opening + drift) * free;
    out[1] += tmpLow[1];
    out[0] = lerp(x, out[0], hemFreedom(layer, y, waistY, BODY_BOTTOM, FACE_H));
    out[1] = lerp(y, out[1], hemFreedom(layer, y, waistY, BODY_BOTTOM, FACE_H, true));
    if (byName.leg_support && byName.leg_lifted) {
      const jointY = byName.leg_support.y;
      const weight = sstep(waistY, jointY, y);
      bodyT(x, y, tmpLow);
      out[0] = lerp(out[0], tmpLow[0], weight);
      out[1] = lerp(out[1], tmpLow[1], weight);
    }
  }

  // Soft lower-tail & open-cardigan placket seam compliance (0.00px drift above chest/waist so Law 7 & bust stay untouched!).
  const tmpPlack = [0, 0];
  function applyTopwearSeamFollow(layerName, x, y, out) {
    const meta = topwearSeamMeta[layerName];
    if (!meta) return;

    if (meta.hasLongTail && y > waistY) {
      evalLowerOffset(x, y, tmpLow);
      const sTail = smoother(clamp((y - waistY) / Math.max(80 * S, 0.45 * tailSpanRef), 0, 1));
      out[0] += tmpLow[0] * 0.55 * sTail;
      out[1] += tmpLow[1] * 0.40 * sTail;
    }

    if (meta.placketSides.length > 0 && y > meta.placketTopY) {
      const vW = smoother(clamp((y - meta.placketTopY) / Math.max(60 * S, 0.38 * tailSpanRef), 0, 1));
      if (vW > 1e-4) {
        for (let si = 0; si < meta.placketSides.length; si++) {
          const side = meta.placketSides[si];
          const a = bySide[side];
          if (!a) continue;
          const lat = side * (x - HX);
          if (lat <= 0.70 * R0) continue;
          const lW = smoother(clamp((lat - 0.70 * R0) / (1.35 * R0), 0, 1));
          armLocalPoint(a, x, y, tmpPlack);
          const armDx = tmpPlack[0] - x;
          const armDy = tmpPlack[1] - y;
          if (side * armDx > 0) {
            const kFollow = 0.68 * vW * lW;
            out[0] += armDx * kFollow;
            out[1] += armDy * kFollow * 0.45;
          }
        }
      }
    }
  }

  function reset() {
    support?.reset();
    prevYawForLimbs = 0;
    prevBodySv = 0;
    prevBodyRv = 0;
    prevBodyBounceV = 0;
    filtAccX = filtAccR = filtAccY = 0;
    prevDrv = null;
    follow.reset();
    accum = 0;
    Object.assign(limbDrive, {
      rebound: undefined,
      active: false, breathRaw: 0.5, dragNormX: 0, velYaw: 0,
      bodyX: 0, bodyZ: 0, headTilt: 0, mouthOpen: 0,
      handLX: 0, handLY: 0, handRX: 0, handRY: 0,
      isJelly: false, jellySqVel: 0, jellyBend: 0,
      tapW: 0, patW: 0, tapSide: 1, outYaw: 0,
    });
    for (const a of arms) {
      a.theta1 = a.omega1 = a.prevOmega1 = 0;
      a.theta2 = a.omega2 = a.prevOmega2 = 0;
      a.theta3 = a.omega3 = 0;
      a.liftY = a.liftVy = a.cuffDropY = 0;
      a.c1 = 1; a.s1 = 0; a.c2 = 1; a.s2 = 0; a.c3 = 1; a.s3 = 0;
      a.rotElX = a.elX; a.rotElY = a.elY;
      a.rotWrX = a.wrX; a.rotWrY = a.wrY;
      a.lastWristDx = a.lastWristDy = 0;
    }
    for (const ws of wideSleeves) {
      ws.phi1 = ws.w1 = ws.prevW1 = ws.phi2 = ws.w2 = ws.liftY = ws.liftVy = 0;
    }
    legs.theta = legs.omega = legs.prevOmega = legs.hemTheta = legs.hemOmega = 0;
    tipPhi = tipVelocity = opening = openingVelocity = 0;
    swing = swingVelocity = 0;
    legs.spread = legs.weightY = legs.weightVy = 0;
    legs.c = 1; legs.s = 0;
  }

  return {
    support,
    bindSkirt: mesh => skirtContact(mesh, support),
    arms,
    bySide,
    wideSleeves,
    wideSleeveByLayer,
    looseHands,
    palmLift,
    topwearSeamMeta,
    legs,
    waistY,
    limbDrive,
    step,
    armDeform,
    wideSleeveDeform,
    lowerLimbDeform,
    applyTopwearSeamFollow,
    reset,
  };
}
