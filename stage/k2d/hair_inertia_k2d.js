import { scalpForRig, constrainRearMesh } from './scalp_k2d.js';
import { createBreathFollow } from './breath_follow.js';
import { clamp, lerp, sstep, DEG, TAU, smoother } from './head3d_k2d.js?v=10.0.50';

export function contactWeight(map, x, y) {
  const u = (x - map.x) / map.step, v = (y - map.y) / map.step;
  if (!(u >= 0 && v >= 0 && u < map.w - 1 && v < map.h - 1)) return 0;
  const i = Math.floor(u), j = Math.floor(v), a = j * map.w + i, b = a + map.w;
  const w = map.weights;
  return clamp(lerp(lerp(w[a], w[a + 1], u - i), lerp(w[b], w[b + 1], u - i), v - j) / 255, 0, 1);
}

export function jawAttachment(x, y, pivot, chin, radius, height) {
  const u = Math.abs(x - pivot) / radius;
  const v = (y - chin) / height;
  return (1 - sstep(0.48, 0.9, u)) * (1 - sstep(-0.035, 0.20, v));
}

export const FIXED_DT = 1 / 240;

export function puruXY(dt, out) {
  out[0] = out[1] = 0;
  if (dt < 0 || dt > 0.95) return;
  const ANT = 0.04, SWELL = 0.082;
  if (dt < ANT) { out[0] = out[1] = -smoother(dt / ANT) * 0.16; return; }
  if (dt < ANT + SWELL) {
    const e = smoother((dt - ANT) / SWELL);
    out[0] = lerp(-0.16, 0.22, e);
    out[1] = lerp(-0.16, 0.42, e);
    return;
  }
  const bt = dt - (ANT + SWELL), decay = Math.exp(-bt * 4.2);
  out[0] = decay * (Math.cos(TAU * bt * 4.0) * 0.78 + Math.sin(TAU * bt * 6.9 + 0.25) * 0.22) * 0.21;
  out[1] = decay * (Math.cos(TAU * bt * 5.0 + 0.08) * 0.8 + Math.sin(TAU * bt * 8.3 + 0.65) * 0.2) * 0.39;
}

export function createHairInertiaPhysics(model, byName, head, tune, eyeTune, user, q = new URLSearchParams()) {
  const { HX, R0, S, CHIN_Y, FACE_H, TILT_Y0, isTrue3D, SKIN, SHELL, pose, body, surfMap, pitchY, headPose, bodyT, clumpPose, hairPose } = head;

  const scalp = scalpForRig(model, byName, head);
  const scalpOn = scalp && q.get('scalp') !== '0';
  const anchor = [0, 0];
  const pin = (x, y, weight, out) => {
    if (weight <= 0) return;
    // Project the unperturbed root in the head frame, before any free strand displacement.
    surfMap(SHELL.clumpBack, x, y, anchor);
    headPose(anchor);
    out[0] = lerp(out[0], anchor[0], weight);
    out[1] = lerp(out[1], anchor[1], weight);
  };

  const SWAY = {
    bangs: { k: 215, c: 13.0, gain: 0.54, grav: 0.10, z: 1.0, turn: 0.92, drag: 0.34 },
    side: { k: 132, c: 9.2, gain: 0.88, grav: 0.25, z: 0.75, turn: 1.24, drag: 0.68 },
    back: { k: 116, c: 8.4, gain: 1.02, grav: 0.32, z: -0.82, turn: 1.32, drag: 0.78 },
    tail: { k: 96, c: 7.4, gain: 1.15, grav: 0.38, z: -0.90, turn: 1.38, drag: 0.86 },
    ahoge: { k: 155, c: 6.4, gain: 1.32, grav: 0.14, z: 0.5, turn: 1.10, drag: 0.55 },
    ribbon: { k: 124, c: 9.2, gain: 0.74, grav: 0.22, z: -0.6, turn: 1.05, drag: 0.55 },
  };
  const CLUMP_SWAY = {
    bangs: { k: 215, c: 12.6, gain: 0.56, grav: 0.10, z: 0.90, turn: 0.95, drag: 0.34, seed: 1.1 },
    side: { k: 132, c: 9.2, gain: 0.90, grav: 0.24, z: 0.72, turn: 1.24, drag: 0.66, seed: 2.7 },
    back: { k: 116, c: 8.4, gain: 1.02, grav: 0.30, z: -0.82, turn: 1.32, drag: 0.76, seed: 4.3 },
  };
  for (const k in SWAY) {
    Object.assign(SWAY[k], {
      phi: 0, w: 0, phi2: 0, w2: 0,
      q1: 0, w1: 0, q2: 0, w2c: 0, q3: 0, w3: 0,
      by: 0, wy: 0, by2: 0, wy2: 0, yv: 0, ys: 0,
      seed: 1.7 + Object.keys(SWAY).indexOf(k) * 1.9, lenScale: 1, lenPx: 760 * S, longW: 0.5,
    });
  }

  const SWAY_INST = [];
  const swayByLayer = {};
  const CLUMP_DEF = {};
  const clumpResetters = [];
  const lift = createBreathFollow();
  function liftAt(x, y, root, length, load = 0) {
    if (length <= 0 || y <= root) return 0;
    const t = clamp((y - root) / length, 0, 1);
    const span = Math.min(length, 3 * FACE_H) * sstep(0.75, 1.6, length / FACE_H);
    // Fanned ends lift together. Extending the quadratic ramp here stretches the outer curls.
    const free = sstep(R0, 4 * R0, Math.abs(x - HX));
    const weight = lerp(t * t, sstep(0, 0.75, t), free);
    return 0.02 * span * weight * lift.sample(t) / (1 + load * sstep(0.7, 1, t));
  }

  function swayInst(grp, clump = false, lenPx = 0, groupId = null) {
    const g = (clump && CLUMP_SWAY[grp]) || SWAY[grp];
    const i = SWAY_INST.length;
    const faceRef = Math.max(FACE_H, 100);
    const refFace = grp === 'bangs' ? 0.95 : grp === 'side' ? 1.45 : 2.15;
    const effLen = lenPx > 1 ? lenPx : refFace * faceRef;
    const lenFace = effLen / faceRef;
    const lenScale = clamp(Math.sqrt(refFace / Math.max(0.35, lenFace)), 0.62, 1.28);
    const longW = sstep(0.95, 2.35, lenFace);
    const s = {
      g, grp, clump, lenScale, lenPx: effLen, lenFace, longW, groupId,
      shoulder: grp === 'back' ? sstep(1, 2, lenFace) * (1 - sstep(2.4, 3.2, lenFace)) : 0,
      phi: 0, w: 0, phi2: 0, w2: 0,
      q1: 0, w1: 0, q2: 0, w2c: 0, q3: 0, w3: 0,
      by: 0, wy: 0, by2: 0, wy2: 0, yv: 0, ys: 0,
      vk: Math.sin(i * 2.4 + 0.5),
      vc: Math.sin(i * 4.1 + 1.1),
      vg: Math.sin(i * 1.3 + 2.0),
      ds: i * 1.9,
      maxPeakDeg: 0,
    };
    SWAY_INST.push(s);
    return s;
  }

  const PHYS_DEF = {
    jelly: { k: 120, c: 6, gain: 1, grav: 0, tip: 1.6, squash: 1, pulse: 0, max: 0.35 },
    cloth: { k: 96, c: 6.2, gain: 1.15, grav: 0.32, tip: 1.7, squash: 1, pulse: 0, max: 0.58 },
    pendulum: { k: 72, c: 5.2, gain: 0.72, grav: 1, tip: 1.18, squash: 0, pulse: 0, max: 0.38 },
    rigid: { k: 160, c: 9, gain: 0.5, grav: 0, tip: 1, squash: 0, pulse: 0, max: 0.08 },
    sprout: { k: 90, c: 6.2, gain: 1.35, grav: 0.16, tip: 1.28, squash: 2.5, pulse: 0, max: 0.36 },
  };
  const PHYS = [];
  const PHYS_BY_ID = {};
  const PHYS_BY_LAYER = {};
  for (const spec of model.physics || []) {
    const base = byName[(spec.layers || [])[0]];
    if (!base || !PHYS_DEF[spec.type]) continue;
    const s = Object.assign({}, PHYS_DEF[spec.type], spec, { phi: 0, w: 0, phi2: 0, w2: 0, by: 0, wy: 0, seed: PHYS.length * 1.7, ug: 1 });
    if (s.type === 'pendulum') {
      if (s.frame?.surf === 'ear' && Array.isArray(spec.layers) && spec.layers.every(n =>
        byName[n]?.path === '頭/耳飾' && byName[n].rigidity === 'rigid')) s.stiff = true;
      s.c = Math.max(s.c, 4.8);
      s.gain = Math.min(s.gain, 0.78);
      s.max = Math.min(s.max, 0.40);
      s.tip = Math.min(s.tip, 1.22);
    }
    const pv = spec.pivot || [0.5, 0];
    s.px = base.x + pv[0] * base.w;
    s.py = base.y + pv[1] * base.h;
    s.len = Math.max(8 * S, (typeof spec.len === 'number' ? spec.len : 1 - pv[1]) * base.h);
    if (s.type === 'pendulum' && s.frame && s.frame.surf === 'ear' && s.len < 0.85 * R0) {
      s.stiff = true;
      s.k = Math.max(s.k, 84);
      s.c = Math.max(s.c, 4.6);
    }
    s.up = Math.max(8 * S, s.py - base.y);
    s.hw = Math.max(8 * S, base.w / 2);
    s.rad = Math.max(s.up, 0.9 * Math.max(s.px - base.x, base.x + base.w - s.px));
    PHYS.push(s);
    PHYS_BY_ID[s.id] = s;
    for (const n of spec.layers) PHYS_BY_LAYER[n] = s;
  }

  const forcedSway = q.has('sway') ? +q.get('sway') : null;
  const swaySpread = q.has('swaySpread') ? +q.get('swaySpread') : 0;
  const forcedPhys = q.has('physPhi') ? +q.get('physPhi') : null;
  const forcedPhysBy = q.has('physBy') ? +q.get('physBy') : 0;
  const forcedPuru = q.has('puruT') ? +q.get('puruT') : null;
  const HAIR_BEND = q.has('hairBend') ? +q.get('hairBend') : 1;
  const HAIR_WRAP = clamp(q.has('hairWrap') ? +q.get('hairWrap') : (typeof model.hairWrap === 'number' ? model.hairWrap : 0), 0, 1);
  const HAIR_FLOW = clamp(q.has('hairFlow') ? +q.get('hairFlow') : 1, 0, 2);

  function sampleFlow(flow, x, y, outF) {
    const gw = flow.w, gh = flow.h;
    const fx = clamp(((x - flow.x) / Math.max(1, flow.bw)) * gw - 0.5, 0, gw - 1.001);
    const fy = clamp(((y - flow.y) / Math.max(1, flow.bh)) * gh - 0.5, 0, gh - 1.001);
    const x0 = Math.floor(fx), y0 = Math.floor(fy);
    const x1 = Math.min(gw - 1, x0 + 1), y1 = Math.min(gh - 1, y0 + 1);
    const ux = fx - x0, uy = fy - y0;
    const i00 = y0 * gw + x0, i10 = y0 * gw + x1, i01 = y1 * gw + x0, i11 = y1 * gw + x1;
    const tx = lerp(lerp(flow.tx[i00], flow.tx[i10], ux), lerp(flow.tx[i01], flow.tx[i11], ux), uy) * 0.01;
    const ty = lerp(lerp(flow.ty[i00], flow.ty[i10], ux), lerp(flow.ty[i01], flow.ty[i11], ux), uy) * 0.01;
    const nrm = Math.hypot(tx, ty) || 1;
    outF[0] = tx / nrm;
    outF[1] = ty / nrm;
    outF[2] = lerp(lerp(flow.k[i00], flow.k[i10], ux), lerp(flow.k[i01], flow.k[i11], ux), uy) * 0.01;
  }

  let accum = 0;
  let simTimeMs = 0;
  let windX = 0, windY = 0;
  let prevHx = null, prevHy = null, prevYawS = null, prevBx = null, prevBy = null;
  let frameKinPrev = null;
  let headVX = 0, headVY = 0, bodyVX = 0, bodyVY = 0;
  let physPulse = 0;
  let pendingKickX = 0, pendingKickY = 0;
  const puruTmp = [0, 0];

  function injectImpulse(kickX = 0, kickY = 0, bounceVel = 0) {
    pendingKickX += kickX;
    pendingKickY += kickY;
    if (bounceVel !== 0) {
      body.bounceV += bounceVel * S;
      body.hemW += bounceVel * 0.0007;
    }
  }

  function stepSub(h, state, kin) {
    simTimeMs += h * 1000;
    const { eyes, eyeRest, idle, exprName, dragAccX = 0, dragAccY = 0 } = state;
    const inertia = typeof tune.inertia === 'number' ? tune.inertia : 1;
    const swayGain = tune.sway * user.sway * inertia;
    lift.step(h, idle && forcedSway === null ? kin.inhale * clamp(swayGain, 0, 1) * (user.body ?? 1) : 0);

    // Normalize kinematic displacements to chiwa-scale reference coordinates so inertia gain is identical across canvas resolutions.
    const invS = 1 / Math.max(S, 1e-4);
    const hx = kin.hx;
    const hy = kin.hy;
    const yawS = kin.yawS;

    const vx = prevHx === null ? 0 : (hx - prevHx) / h;
    prevHx = hx;
    const dv = (vx - headVX) + dragAccX * h + pendingKickX;
    headVX = vx;

    const vy = prevHy === null ? 0 : (hy - prevHy) / h;
    prevHy = hy;
    const dvy = (vy - headVY) + dragAccY * h + pendingKickY;
    headVY = vy;

    const yawComp = clamp(24 / Math.max(10, tune.yawMax || 24), 1.0, 1.55);
    const yawV = prevYawS === null ? 0 : ((yawS - prevYawS) / h) * yawComp;
    prevYawS = yawS;

    pendingKickX = 0;
    pendingKickY = 0;

    const bx = kin.bx, bvx = prevBx === null ? 0 : (bx - prevBx) / h;
    prevBx = bx;
    const dvB = bvx - bodyVX; bodyVX = bvx;
    const byy = kin.byy - body.bounceY * invS, bvy = prevBy === null ? 0 : (byy - prevBy) / h;
    prevBy = byy;
    const dvyB = bvy - bodyVY; bodyVY = bvy;

    body.bounceV += (-165 * body.bounceY - 11.5 * body.bounceV) * h;
    body.bounceY = clamp(body.bounceY + body.bounceV * h, -52 * S, 64 * S);
    const hemBreezeOn = idle ? clamp(Math.hypot(windX, windY) / 2.2, 0, 1) : 0;
    const hemWindRest = hemBreezeOn * windX * 0.011 * user.sway;
    body.hemW += (-58 * (body.hemPhi - hemWindRest) - 3.6 * body.hemW - dvB * 0.0045 * inertia) * h;
    body.hemPhi = clamp(body.hemPhi + body.hemW * h, -0.55, 0.55);

    const roll = kin.roll;
    const ts = simTimeMs / 1000;
    const follow = 1 - Math.exp(-h * 38);
    const amt = swayGain / 1.5;

    let blinkKick = 0;
    for (const key of ['R', 'L']) {
      const e = eyes[key];
      if (!e) continue;
      const j = e.jig, late = key === 'L';
      const op = Math.min(e.open, 1);
      if (op < 0.4 * eyeRest) j.armed = true;
      else if (j.armed && op >= 0.94 * eyeRest) { j.armed = false; j.t0 = ts + (late ? 0.026 : 0); blinkKick = 1; }
      if (forcedPuru !== null) {
        puruXY(forcedPuru, puruTmp);
        j.px = puruTmp[0]; j.py = puruTmp[1]; j.sh = 0;
      } else {
        puruXY(ts - j.t0, puruTmp);
        j.px += (puruTmp[0] * (late ? 0.96 : 1) - j.px) * follow;
        j.py += (puruTmp[1] * (late ? 0.96 : 1) - j.py) * follow;
        const idx = late ? 1 : 0;
        j.sh = idle ? Math.sin(TAU * (ts * 1.45 + idx * 0.17)) * 0.006 + Math.sin(TAU * (ts * 2.35 + idx * 0.31)) * 0.003 : 0;
      }
      if (forcedSway !== null) {
        j.jx = j.jy = 0; j.pgx = e.gx; j.pgy = e.gy;
      } else {
        j.vx += (-(e.gx - j.pgx) * 20 * 9 - dv * 0.004) * amt;
        j.vy += (-(e.gy - j.pgy) * 13 * 9 - dvy * 0.004) * amt;
        j.pgx = e.gx; j.pgy = e.gy;
        j.vx += (-260 * j.jx - 13 * j.vx) * h; j.jx += j.vx * h;
        j.vy += (-260 * j.jy - 13 * j.vy) * h; j.jy += j.vy * h;
        j.jx = clamp(j.jx, -9, 9);
        j.jy = clamp(j.jy, -7, 7);
      }
    }

    physPulse = idle ? Math.sin(simTimeMs * 0.0023) : 0;

    for (const s of PHYS) {
      if (forcedPhys !== null || forcedSway !== null) {
        s.phi = s.phi2 = forcedPhys !== null ? forcedPhys : forcedSway;
        s.by = forcedPhysBy;
        continue;
      }
      const onBody = s.attach === 'body';
      const rawA = onBody ? dvB : dv;
      const rawAy = onBody ? dvyB : dvy;
      const a = 3200 * Math.tanh(rawA / 3200);
      const ay = 2800 * Math.tanh(rawAy / 2800);
      const exA = s.expr ? (s.expr[exprName] || 0) * DEG : 0;
      const breezeOn = idle ? clamp(Math.hypot(windX, windY) / 2.2, 0, 1) : 0;
      const windGain = s.type === 'rigid' ? 0 : (s.type === 'pendulum' ? 0.08 : 1);
      const physBreeze = (windX * 0.007 + 0.012 * Math.sin(ts * 2.15 + s.seed)) * breezeOn * user.sway * windGain;
      const idleMicro = (s.type === 'rigid' || s.type === 'pendulum') ? 0 : 0.004 * Math.sin(simTimeMs * 0.0013 + s.seed) * breezeOn * user.sway;
      const rest = (onBody ? body.roll : roll) * s.grav * (s.type === 'rigid' ? -1 : 1) + idleMicro + physBreeze + exA;
      const sg = s.gain * user.sway * s.ug * inertia;
      s.w -= (a * sg) / (s.type === 'pendulum' ? 920 : 520);
      if (s.twitch && idle) {
        const tw = s.twitch, ev = tw.every || [4, 9];
        const rnd = (i) => { const v = Math.sin((s.seed + 1) * 12.9898 + i * 78.233) * 43758.5453; return v - Math.floor(v); };
        if (s.twT === undefined) { s.twI = 0; s.twL = 0; s.twT = ev[0] + (ev[1] - ev[0]) * rnd(0); }
        s.twT -= h;
        if (s.twT <= 0) {
          s.w += tw.kick; s.w2 += tw.kick * 1.3;
          if (++s.twL < (tw.n || 1)) s.twT = tw.gap || 0.13;
          else { s.twL = 0; s.twT = ev[0] + (ev[1] - ev[0]) * rnd(++s.twI); }
        }
      }
      s.wy -= (ay * sg) / 1050 + (Math.abs(a) * sg) / 8500;
      const sprout = s.type === 'sprout';
      s.w += (-s.k * (s.phi - rest) - s.c * s.w) * h;
      s.phi += s.w * h;
      if (sprout) {
        s.w2 += (-s.k * 1.8 * (s.phi2 - (rest + (s.phi - rest) * s.tip)) - s.c * 1.3 * s.w2) * h;
        s.phi2 += s.w2 * h;
        s.wy += (-s.k * 1.3 * s.by - s.c * 1.2 * s.wy) * h;
      } else {
        s.w2 += (-s.k * 0.55 * (s.phi2 - (rest + (s.phi - rest) * s.tip)) - s.c * 0.42 * s.w2) * h;
        s.phi2 += s.w2 * h;
        s.wy += (-s.k * 1.3 * s.by - s.c * 0.48 * s.wy) * h;
      }
      s.by += s.wy * h;
      s.phi = clamp(s.phi, exA - s.max, exA + s.max);
      const tipCap = s.type === 'pendulum' ? s.max * 1.22 : s.max * 1.6;
      s.phi2 = clamp(s.phi2, exA - tipCap, exA + tipCap);
      s.by = clamp(s.by, -0.11, 0.11);
      if (s.stiff) { s.phi2 = s.phi; s.w2 = s.w; }
    }

    const oneSway = (s, g, K, C, G, seed) => {
      if (forcedSway !== null) {
        s.phi = s.q1 = s.q2 = s.q3 = s.phi2 = forcedSway;
        s.by = s.by2 = q.has('swayBy') ? +q.get('swayBy') : 0;
        return;
      }
      const refR0 = R0 * invS;
      const yv = yawV * (g.z * g.turn - 150 / Math.max(refR0, 1)) * tune.turn * user.sway * inertia;
      const dyv = yv - s.yv;
      s.yv = yv;
      s.ys += (yv - s.ys) * (1 - Math.exp(-h * 12));
      const flow = clamp(s.ys * 0.00024 * g.drag * swayGain / 1.5, -0.20, 0.20);
      // Strictly gated by breezeOn (windX/windY != 0) so breeze=false physics-law tests keep zero residual energy.
      const breezeOn = idle ? clamp(Math.hypot(windX, windY) / 2.2, 0, 1) : 0;
      const d2 = g.drag * g.drag;
      const idleWave = breezeOn * d2 * user.sway * (
        0.048 * Math.sin(ts * 2.15 + seed * 0.55) +
        0.026 * Math.sin(ts * 1.28 + seed * 1.15 + 0.8)
      );
      const rebound = idle && s.shoulder ? 0.010 * s.shoulder * kin.rebound * clamp(swayGain, 0, 1) * (user.body ?? 1) : 0;
      const rest = roll * g.grav - flow + windX * 0.011 * g.drag * user.sway + idleWave + rebound + 0.006 * Math.sin(simTimeMs * 0.0011 + seed) * breezeOn;
      const byRest = breezeOn * d2 * user.sway * (
        -windY * 0.0048 + 0.026 * Math.sin(ts * 2.15 + seed * 0.50 - 0.65)
      );

      const impX = 4200 * Math.tanh((dv + dyv) / 4200);
      const impY = 3600 * Math.tanh(dvy / 3600);
      s.w -= (impX * G * swayGain) / 880;
      s.wy -= (impY * G * swayGain) / 1380;
      if (blinkKick && breezeOn > 0.01 && (s.grp === 'bangs' || s.grp === 'side')) {
        s.wy += 0.14 * breezeOn * user.sway;
      }

      const lw = s.longW ?? 0.5;
      s.w += (-K * (s.phi - rest) - C * s.w) * h;
      s.phi += s.w * h;

      const k1 = K * lerp(0.96, 0.88, lw), c1 = C * lerp(0.92, 0.80, lw), m1 = lerp(1.05, 1.12, lw);
      const k2 = K * lerp(0.86, 0.68, lw), c2 = C * lerp(0.80, 0.64, lw), m2 = lerp(1.04, 1.10, lw);
      const k3 = K * lerp(0.76, 0.52, lw), c3 = C * lerp(0.70, 0.52, lw), m3 = lerp(1.03, 1.08, lw);

      const wv1 = breezeOn * d2 * user.sway * 0.020 * Math.sin(ts * 2.15 + seed * 0.55 - 0.75);
      const wv2 = breezeOn * d2 * user.sway * 0.026 * Math.sin(ts * 2.15 + seed * 0.55 - 1.50);
      const wv3 = breezeOn * d2 * user.sway * 0.032 * Math.sin(ts * 2.15 + seed * 0.55 - 2.25);

      s.w1 += (-k1 * (s.q1 - (s.phi * m1 + wv1)) - c1 * s.w1) * h;
      s.q1 += s.w1 * h;
      s.w2c += (-k2 * (s.q2 - (s.q1 * m2 + wv2)) - c2 * s.w2c) * h;
      s.q2 += s.w2c * h;
      s.w3 += (-k3 * (s.q3 - (s.q2 * m3 + wv3)) - c3 * s.w3) * h;
      s.q3 += s.w3 * h;

      s.wy += (-K * 1.15 * (s.by - byRest) - C * 0.54 * s.wy) * h;
      s.by += s.wy * h;
      s.wy2 += (-K * 0.76 * (s.by2 - s.by * 1.15) - C * 0.44 * s.wy2) * h;
      s.by2 += s.wy2 * h;

      s.phi = clamp(s.phi, -0.34, 0.34);
      s.q1 = clamp(s.q1, -0.44, 0.44);
      s.q2 = clamp(s.q2, -0.54, 0.54);
      s.q3 = clamp(s.q3, -0.62, 0.62);
      s.phi2 = s.q3;
      s.w2 = s.w3;
      s.by = clamp(s.by, -0.12, 0.12);
      s.by2 = clamp(s.by2, -0.15, 0.15);
    };

    for (const key in SWAY) {
      const s = SWAY[key];
      oneSway(s, s, s.k, s.c, s.gain, s.seed);
    }
    const sv = typeof tune.strand === 'number' ? tune.strand : 1;
    const dampScale = clamp(1 / Math.sqrt(Math.max(0.5, inertia)), 0.78, 1.3);
    for (const s of SWAY_INST) {
      const g = s.g, v = s.field ? sv * 0.35 : sv * 0.65;
      const longSide = s.grp === 'side' ? s.longW : 0;
      const baseK = lerp(g.k, 114, longSide * 0.75);
      const baseC = lerp(g.c, 8.0, longSide * 0.75);
      const baseG = lerp(g.gain, 1.04, longSide * 0.75);
      const K = baseK * s.lenScale * (1 + 0.09 * s.vk * v);
      const C = baseC * dampScale * (1 + 0.08 * s.vc * v);
      const G = baseG * (1 + 0.09 * s.vg * v);
      oneSway(s, g, K, C, G, g.seed + s.ds * sv);
    }
    // Length-similarity-weighted, root-strong / tip-light cohesion: prevents continuous mesh tearing
    // while letting long side braids and fine wisps keep distinct natural period and phase lag.
    const byGrp = {};
    for (const s of SWAY_INST) {
      if (!s.groupId) continue;
      (byGrp[s.groupId] || (byGrp[s.groupId] = [])).push(s);
    }
    const p0 = 1 - Math.exp(-h * 18);
    const p1 = 1 - Math.exp(-h * 11);
    const p2 = 1 - Math.exp(-h * 6);
    const p3 = 1 - Math.exp(-h * 3.5);
    for (const grpKey in byGrp) {
      const arr = byGrp[grpKey];
      const n = arr.length;
      if (n < 2) continue;
      for (let i = 0; i < n; i++) {
        const si = arr[i];
        let sw = 0, m0 = 0, m1 = 0, m2 = 0, m3 = 0, mby = 0;
        for (let j = 0; j < n; j++) {
          const sj = arr[j];
          const relL = (si.lenPx - sj.lenPx) / Math.max(1, 0.35 * Math.max(si.lenPx, sj.lenPx));
          const w = Math.exp(-relL * relL);
          sw += w;
          m0 += w * sj.phi; m1 += w * sj.q1; m2 += w * sj.q2; m3 += w * sj.q3; mby += w * sj.by;
        }
        const inv = 1 / sw;
        si.phi += (m0 * inv - si.phi) * p0 * 0.72;
        si.q1 += (m1 * inv - si.q1) * p1 * 0.46;
        si.q2 += (m2 * inv - si.q2) * p2 * 0.26;
        si.q3 += (m3 * inv - si.q3) * p3 * 0.14;
        si.phi2 = si.q3;
        si.by += (mby * inv - si.by) * p1 * 0.48;
      }
    }
  }

  function sampleKin() {
    const invS = 1 / Math.max(S, 1e-4);
    const roll = pose.headRollDelta + body.roll;
    const srDyn = Math.sin(roll);
    return {
      hx: (pose.sinY * 150 * S + pose.ox + srDyn * 420 * S) * invS,
      hy: (pose.oy - pose.sinP * 260 * S + Math.abs(srDyn) * 60 * S) * invS,
      yawS: pose.sinY * (R0 * invS),
      bx: body.sway * 0.22,
      byy: -body.breath * 7,
      roll,
    };
  }

  function step(dt, state) {
    if (dt <= 0) return;
    const curK = sampleKin();
    curK.inhale = state.inhale ?? 0;
    curK.rebound = state.rebound ?? 0;
    const prevK = frameKinPrev || curK;
    accum += Math.min(dt, 0.1);
    const nSub = Math.floor((accum + 1e-9) / FIXED_DT);
    if (nSub <= 0) {
      frameKinPrev = curK;
      return;
    }
    // Interpolate frame-level head/body kinematics across 240Hz substeps so 30-240Hz head turns produce identical hair momentum.
    const kin = { hx: 0, hy: 0, yawS: 0, bx: 0, byy: 0, roll: 0 };
    for (let i = 1; i <= nSub; i++) {
      const f = i / nSub;
      kin.hx = lerp(prevK.hx, curK.hx, f);
      kin.hy = lerp(prevK.hy, curK.hy, f);
      kin.yawS = lerp(prevK.yawS, curK.yawS, f);
      kin.bx = lerp(prevK.bx, curK.bx, f);
      kin.byy = lerp(prevK.byy, curK.byy, f);
      kin.roll = lerp(prevK.roll, curK.roll, f);
      kin.inhale = lerp(prevK.inhale, curK.inhale, f);
      kin.rebound = lerp(prevK.rebound, curK.rebound, f);
      stepSub(FIXED_DT, state, kin);
      accum -= FIXED_DT;
    }
    frameKinPrev = curK;
  }

  const CL_N = 24;
  function makeStrandCurve(st, ir) {
    const back = st.g === 'back';
    const rx = st.root[0], ry = st.root[1];
    const tx = st.tip[0], ty = st.tip[1];
    const dx0 = tx - rx, dy0 = ty - ry;
    const len = Math.max(40 * S, Math.hypot(dx0, dy0));
    const ux = dx0 / len, uy = dy0 / len, wx = uy, wy = -ux;
    const grp = SWAY[st.g] ? st.g : 'bangs';
    const group = ir?.fixedGroup ? 'seam:' + ir.fixedGroup : st.groupId || null;
    const s = st.shared ? SWAY[grp] : swayInst(grp, true, len, group);
    const u = clamp((tx - HX) / (1.15 * R0), -1, 1);
    const longW = s.longW ?? sstep(0.95, 2.35, len / Math.max(FACE_H, 100));
    const pinned = ir?.attach.occluded ? 0.08 : 0;
    const t0 = Math.min(0.76, Math.max(ir?.root || 0, back ? 0.07 : lerp(0.18, 0.10, longW)) + pinned);
    const compliance = (1 - (ir?.rigidity ?? 0.18))/0.82;
    const delay = ((ir?.weight ?? 0.35)-0.35)*0.032;
    const ph = SWAY_INST.length * 1.3;
    const span = len * 1.35, stepLen = span / CL_N;
    const AMAX_BASE = st.g === 'bangs' ? 0.24 : st.g === 'side' ? lerp(0.32, 0.46, longW) : lerp(0.36, 0.48, longW);
    const IN_MAX = 0.095;
    const sgIn = st.g === 'side' ? (u < 0 ? -1 : 1) : 0;
    const tab = new Float32Array((CL_N + 1) * 5);
    const bW0 = new Float32Array(CL_N + 1);
    const bW1 = new Float32Array(CL_N + 1);
    const bW2 = new Float32Array(CL_N + 1);
    const bW3 = new Float32Array(CL_N + 1);
    const ttSq = new Float32Array(CL_N + 1);
    const faceGuard = new Float32Array(CL_N + 1);
    const aMaxArr = new Float32Array(CL_N + 1);
    // Clamped-root uniform cubic B-spline over [0, 0, 0, q0, q1, q2, q3, q3, q3] guarantees a(0)=a'(0)=0 and C2 S-curves.
    for (let i = 1; i <= CL_N; i++) {
      const arc = i * stepLen;
      const tt = clamp((arc / len - t0) / (1 - t0), 0, 1.25);
      const sp = clamp(tt, 0, 1.12) * 5.0;
      const seg = Math.min(5, sp | 0);
      const f = sp - seg;
      const omf = 1 - f;
      const bs = [
        (omf * omf * omf) / 6,
        (3 * f * f * f - 6 * f * f + 4) / 6,
        (-3 * f * f * f + 3 * f * f + 3 * f + 1) / 6,
        (f * f * f) / 6,
      ];
      let w0 = 0, w1 = 0, w2 = 0, w3 = 0;
      for (let k = 0; k < 4; k++) {
        const ci = seg + k;
        if (ci === 3) w0 += bs[k];
        else if (ci === 4) w1 += bs[k];
        else if (ci === 5) w2 += bs[k];
        else if (ci >= 6) w3 += bs[k];
      }
      bW0[i] = w0; bW1[i] = w1; bW2[i] = w2; bW3[i] = w3;
      ttSq[i] = tt * tt;
      const sampleY = ry + uy * arc;
      faceGuard[i] = sgIn ? (1 - sstep(CHIN_Y + 0.06 * FACE_H, CHIN_Y + 0.42 * FACE_H, sampleY)) : 0;
      aMaxArr[i] = lerp(AMAX_BASE * 0.72, AMAX_BASE, sstep(0.15, 0.75, tt));
    }
    const nCap = Math.max(1, 110 * S);
    let lastTipDeg = 0;

    const update = (frameT, idle) => {
      const f = tune.fluff;
      const sp = forcedSway !== null ? 1 + swaySpread * (s.vk || 0) : 1;
      const lag = delay + 0.016 * u * (1 + 0.35 * f);
      const wind = forcedSway !== null ? 0 : f * (idle ? 1 : 0.35) * 0.008 * Math.sin(frameT * 0.00125 + u * 2.2 + ph);
      const q0 = (s.phi - s.w * lag) * sp + wind;
      const q1 = (s.q1 - s.w1 * lag * 1.15) * sp + wind * 1.15;
      const q2 = (s.q2 - s.w2c * lag * 1.30) * sp + wind * 1.30;
      const q3 = (s.q3 - s.w3 * lag * 1.45) * sp + wind * 1.45;
      const bloom = s.by2 * u * 1.05;
      const vStretch = clamp(s.by * 0.24 * compliance, -0.042, 0.042);
      let X = 0, Y = 0, a0 = 0;
      tab[0] = 0; tab[1] = 0; tab[2] = 0; tab[3] = 1; tab[4] = 0;
      for (let i = 1; i <= CL_N; i++) {
        let a = HAIR_BEND * compliance * (bW0[i] * q0 + bW1[i] * q1 + bW2[i] * q2 + bW3[i] * q3 + bloom * ttSq[i]);
        const amax = aMaxArr[i];
        a = amax * Math.tanh(a / amax);
        if (sgIn && faceGuard[i] > 0.001 && a * sgIn < 0) {
          const clamped = -sgIn * IN_MAX * Math.tanh(-a * sgIn / IN_MAX);
          a = lerp(a, clamped, faceGuard[i]);
        }
        const am = (a + a0) * 0.5;
        const ds = stepLen * (1 + vStretch * Math.min(ttSq[i], 1));
        X += Math.cos(am) * ds;
        Y += Math.sin(am) * ds;
        a0 = a;
        const j = i * 5;
        tab[j] = X; tab[j + 1] = Y; tab[j + 2] = a; tab[j + 3] = Math.cos(a); tab[j + 4] = Math.sin(a);
      }
      lastTipDeg = Math.abs(tab[CL_N * 5 + 2]) / DEG;
      if (lastTipDeg > s.maxPeakDeg) s.maxPeakDeg = lastTipDeg;
    };

    const disp = (x, y, outD) => {
      const a = (x - rx) * ux + (y - ry) * uy;
      if (a <= 0) { outD[0] = 0; outD[1] = 0; return; }
      const n = (x - rx) * wx + (y - ry) * wy;
      const fi = Math.min(a / stepLen, CL_N - 1e-3), i = fi | 0, fr = fi - i, j = i * 5;
      const c = tab[j + 3] + (tab[j + 8] - tab[j + 3]) * fr;
      const sn = tab[j + 4] + (tab[j + 9] - tab[j + 4]) * fr;
      const ex = a - Math.min(a, span);
      const nSoft58 = nCap * Math.tanh(n / nCap) * 0.58;
      const X = tab[j] + (tab[j + 5] - tab[j]) * fr + ex * c - nSoft58 * sn;
      const Y = tab[j + 1] + (tab[j + 6] - tab[j + 1]) * fr + ex * sn + n + nSoft58 * (c - 1);
      outD[0] = (rx + ux * X + wx * Y) - x;
      outD[1] = (ry + uy * X + wy * Y) - y;
    };

    return { rx, ry, tx, ty, ux, uy, wx, wy, span, stepLen, nCap, tab, len, s, update, disp, getTipDeg: () => lastTipDeg };
  }

  function clumpPart(L, k, getFrameT) {
    const back = k.g === 'back';
    const Sh = (k.shell && SHELL[k.shell]) || (back ? SHELL.clumpBack : SHELL.clumpFront);
    const wcx = L.x + L.w / 2 - HX;
    const wz = -0.5 * R0 * Math.sqrt(Math.max(0, 1 - (wcx / (1.75 * R0)) ** 2));
    const wrap = back && !k.shared && !isTrue3D ? HAIR_WRAP : 0;
    const tmpD = [0, 0];

    if (k.field && Array.isArray(k.strands) && k.strands.length) {
      const strands = k.strands.map((st) => makeStrandCurve(st, L.runtime));
      swayByLayer[L.name] = strands[Math.floor(strands.length / 2)].s;
      const rxs = strands.map((st) => st.rx).sort((a, b) => a - b);
      let avgSp = Math.max(80 * S, L.w / Math.max(1, strands.length));
      if (rxs.length >= 2) {
        let sumSp = 0;
        for (let i = 1; i < rxs.length; i++) sumSp += rxs[i] - rxs[i - 1];
        avgSp = Math.max(54 * S, sumSp / (rxs.length - 1));
      }
      const sigmaX = Math.max(88 * S, avgSp * 1.48);
      const sigmaY = 180 * S;
      const flow = k.flow && k.flow.w > 1 && Array.isArray(k.flow.tx) ? k.flow : null;
      const topRootY = Math.min(...strands.map((st) => st.ry));
      const maxTipY = Math.max(...strands.map((st) => st.ty));
      const liftRoot = Math.max(...strands.map(st => st.ry));
      // Each guide carries a share of the sheet. Keep the load continuous
      // across guide boundaries so adjacent vertices cannot split.
      const load = back ? 0.46 * sstep(0.5, 1.5, L.w / (strands.length * FACE_H)) : 0;
      const isLongSideDrape = !back && (k.g === 'side' || k.shell === 'sideL' || k.shell === 'sideR' || k.shell === 'midHair') && maxTipY > CHIN_Y + 0.20 * FACE_H;
      const isMid = Sh === SHELL.midHair;
      const target = back ? '中髪' : isMid ? '前髪' : null;
      const contact = target && k.contact?.step > 0 && Array.isArray(k.contact.weights)
        && k.contact.weights.length === k.contact.w * k.contact.h ? k.contact : null;
      const scalpWeight = back && scalp ? (x, y) => {
        const held = contact ? contactWeight(contact, x, y) : 0;
        return scalp.weight(x, y) * (1 - held);
      } : null;
      const attached = [0, 0];
      const attach = (x, y, out) => {
        const weight = contactWeight(contact, x, y);
        if (weight <= 0 || !CLUMP_DEF[target]) return;
        CLUMP_DEF[target](x, y, attached);
        out[0] = lerp(out[0], attached[0], weight);
        out[1] = lerp(out[1], attached[1], weight);
      };
      const lead = strands.reduce((a, b) => a.ty > b.ty ? a : b);
      const leftSts = strands.filter((st) => st.rx < HX);
      const rightSts = strands.filter((st) => st.rx >= HX);
      const meanRx = (arr, fb) => arr.length ? arr.reduce((acc, st) => acc + st.rx, 0) / arr.length : fb;
      const anchorXAll = meanRx(strands, HX);
      const anchorXL = meanRx(leftSts, anchorXAll);
      const anchorXR = meanRx(rightSts, anchorXAll);
      const bilateralTraction = leftSts.length > 0 && rightSts.length > 0;
      let gatherSide = back ? (k.gatherSide || '') : '';
      if (back && !gatherSide && model.hairClumps && model.hairClumps['中髪'] && Array.isArray(model.hairClumps['中髪'].strands) && model.hairClumps['中髪'].strands.length) {
        const ms = model.hairClumps['中髪'].strands;
        const mL = ms.filter((st) => st.root[0] < HX).length;
        const mR = ms.length - mL;
        if (mL > 0 && mR === 0) gatherSide = 'left';
        else if (mR > 0 && mL === 0) gatherSide = 'right';
      }
      const oppSign = gatherSide === 'left' ? 1 : (gatherSide === 'right' ? -1 : 0);
      const hasNapeGather = back && oppSign !== 0;
      const gatherAnchorX = hasNapeGather
        ? (Array.isArray(k.gatherPt) ? k.gatherPt[0] : HX - oppSign * 0.46 * R0)
        : HX;
      const anchorY = Math.max(topRootY + 0.16 * FACE_H, CHIN_Y - 0.26 * FACE_H);
      const restCr = Math.cos(pose.restRoll), restSr = Math.sin(pose.restRoll);
      const pivX = head.PIV[0], pivY = head.PIV[1];
      const mkRestPt = (ax) => [
        pivX + (ax - pivX) * restCr - (anchorY - pivY) * restSr,
        pivY + (ax - pivX) * restSr + (anchorY - pivY) * restCr,
      ];
      const restL = mkRestPt(anchorXL);
      const restR = mkRestPt(anchorXR);
      const restGather = mkRestPt(gatherAnchorX);
      const rootWorld = [0, 0];
      const bodyRef = [0, 0];
      let rootDxL = 0, rootDyL = 0, rootDxR = 0, rootDyR = 0, gatherDx = 0, gatherDy = 0;
      const updateRootTraction = () => {
        if (hasNapeGather) {
          surfMap(Sh, gatherAnchorX, anchorY, rootWorld);
          headPose(rootWorld);
          gatherDx = rootWorld[0] - restGather[0];
          gatherDy = rootWorld[1] - restGather[1];
        }
        if (!isLongSideDrape) return;
        surfMap(Sh, anchorXL, anchorY, rootWorld);
        headPose(rootWorld);
        rootDxL = rootWorld[0] - restL[0];
        rootDyL = rootWorld[1] - restL[1];
        if (bilateralTraction) {
          surfMap(Sh, anchorXR, anchorY, rootWorld);
          headPose(rootWorld);
          rootDxR = rootWorld[0] - restR[0];
          rootDyR = rootWorld[1] - restR[1];
        } else {
          rootDxR = rootDxL;
          rootDyR = rootDyL;
        }
      };
      const applyNapeGather = (x, y, sx, sy, outPt) => {
        if (!hasNapeGather) return;
        const oppW = sstep(-0.12 * R0, 0.52 * R0, (x - HX) * oppSign);
        if (oppW <= 0.001) return;
        const napeT = sstep(CHIN_Y - 0.34 * FACE_H, CHIN_Y + 0.30 * FACE_H, y);
        const wG = oppW * napeT;
        if (wG <= 0.001) return;
        const rxS = sx - pivX, ryS = sy - pivY;
        const wx0 = pivX + rxS * restCr - ryS * restSr;
        const wy0 = pivY + rxS * restSr + ryS * restCr;
        bodyT(wx0, wy0, bodyRef);
        const pullIn = -oppSign * 14 * S * Math.max(0, oppSign * pose.sinY);
        const targetX = bodyRef[0] + gatherDx * 0.62 + 0.14 * R0 * pose.sinY + pullIn;
        const targetY = bodyRef[1] + gatherDy * 0.45;
        outPt[0] = lerp(outPt[0], targetX, wG * 0.58);
        outPt[1] = lerp(outPt[1], targetY, wG * 0.52);
      };
      const applySideTraction = (x, y, sx, sy, outPt) => {
        if (isMid) {
          const pin = jawAttachment(x, y, pivX, CHIN_Y, R0, FACE_H);
          if (pin > 0) {
            surfMap(SKIN, x, y, bodyRef);
            headPose(bodyRef);
            outPt[0] = lerp(outPt[0], bodyRef[0], pin);
            outPt[1] = lerp(outPt[1], bodyRef[1], pin);
          }
        }
        if (!isLongSideDrape) return;
        const drapeT = sstep(CHIN_Y - 0.04 * FACE_H, CHIN_Y + 0.52 * FACE_H, y);
        if (drapeT <= 0.001) return;
        // A gathered tail should bend as a unit when shorter strands end.
        if (isMid && !bilateralTraction) {
          const gather = sstep(0, 0.50 * FACE_H, y - CHIN_Y);
          lead.disp(x, y, tmpD);
          sx = lerp(sx, x + tmpD[0], gather);
          sy = lerp(sy, y + tmpD[1], gather);
        }
        const sideW = bilateralTraction ? sstep(HX - 0.25 * R0, HX + 0.25 * R0, x) : 0;
        const rootDx = lerp(rootDxL, rootDxR, sideW);
        const rootDy = lerp(rootDyL, rootDyR, sideW);
        const tipT = clamp((y - CHIN_Y) / Math.max(40 * S, maxTipY - CHIN_Y), 0, 1);
        const pullX = lerp(0.94, 0.62, tipT) * rootDx;
        const effDy = rootDy < 0 ? rootDy * 0.20 : rootDy * 0.68;
        const pullY = lerp(0.84, 0.42, tipT) * effDy;
        const slideX = 0.16 * R0 * pose.sinY * (1 - 0.30 * tipT);
        const rxS = sx - pivX, ryS = sy - pivY;
        const wx0 = pivX + rxS * restCr - ryS * restSr;
        const wy0 = pivY + rxS * restSr + ryS * restCr;
        bodyT(wx0, wy0, bodyRef);
        const tractX = bodyRef[0] + pullX + slideX;
        const tractY = bodyRef[1] + pullY;
        outPt[0] = lerp(outPt[0], tractX, drapeT);
        outPt[1] = lerp(outPt[1], tractY, drapeT);
      };
      const avgLen = strands.reduce((acc, st) => acc + st.len, 0) / strands.length;
      const tmpF = [0, 1, 0];
      const tmpOut = [0, 0];
      let stamp = -1;
      let meshCache = null;
      clumpResetters.push(() => { stamp = -1; if (meshCache) meshCache.frame = undefined; });
      const ensureCache = (mesh) => {
        if (meshCache && meshCache.rest === mesh.rest && meshCache.n === mesh.n) return meshCache;
        const nv = mesh.n, M = strands.length, rest = mesh.rest;
        const pins = scalpOn && scalpWeight ? new Float32Array(nv) : null;
        const joins = pins && contact ? new Float32Array(nv) : null;
        const damp = hasNapeGather ? new Float64Array(nv) : null;
        const vW = new Float32Array(nv * M);
        const vJ = new Int32Array(nv * M);
        const vFr = new Float32Array(nv * M);
        const vEx = new Float32Array(nv * M);
        const vN = new Float32Array(nv * M);
        const vNS58 = new Float32Array(nv * M);
        const vFlow = flow ? new Float32Array(nv * 6) : null;
        const lenDen = Math.max(60 * S, avgLen);
        const arcDen = Math.max(90 * S, avgLen * 0.45);
        for (let vi = 0; vi < nv; vi++) {
          const x = rest[vi * 2], y = rest[vi * 2 + 1];
          if (pins) pins[vi] = scalpWeight(x, y);
          if (joins) joins[vi] = contactWeight(contact, x, y);
          if (damp) {
            const oppW = sstep(-0.12 * R0, 0.52 * R0, (x - HX) * oppSign);
            const napeT = sstep(CHIN_Y - 0.34 * FACE_H, CHIN_Y + 0.30 * FACE_H, y);
            damp[vi] = 1 - 0.72 * oppW * napeT;
          }
          let sumW = 0;
          const base = vi * M;
          for (let i = 0; i < M; i++) {
            const st = strands[i];
            const fracY = clamp((y - st.ry) / Math.max(1, st.ty - st.ry), 0, 1);
            const cx = lerp(st.rx, st.tx, fracY);
            const dx = (x - cx) / sigmaX;
            const overY = Math.max(0, y - (st.ty + 48 * S)) / sigmaY;
            const w = Math.exp(-(dx * dx + overY * overY)) + 1e-6;
            vW[base + i] = w;
            sumW += w;
            const a = (x - st.rx) * st.ux + (y - st.ry) * st.uy;
            if (a <= 0) {
              vJ[base + i] = -1;
            } else {
              const n = (x - st.rx) * st.wx + (y - st.ry) * st.wy;
              const fi = Math.min(a / st.stepLen, CL_N - 1e-3);
              const idx = fi | 0;
              vJ[base + i] = idx * 5;
              vFr[base + i] = fi - idx;
              vEx[base + i] = a - Math.min(a, st.span);
              vN[base + i] = n;
              vNS58[base + i] = st.nCap * Math.tanh(n / st.nCap) * 0.58;
            }
          }
          const invSum = 1 / sumW;
          for (let i = 0; i < M; i++) vW[base + i] *= invSum;
          if (vFlow) {
            const rootFade = sstep(0.08, 0.34, clamp((y - topRootY) / lenDen, 0, 1));
            const fb = vi * 6;
            if (rootFade > 0.001) {
              sampleFlow(flow, x, y, tmpF);
              vFlow[fb] = tmpF[0];
              vFlow[fb + 1] = tmpF[1];
              vFlow[fb + 2] = tmpF[2];
              vFlow[fb + 3] = rootFade;
              vFlow[fb + 4] = ((y - topRootY) / arcDen) * Math.PI;
              vFlow[fb + 5] = x < HX ? -1 : 1;
            } else {
              vFlow[fb + 3] = 0;
            }
          }
        }
        const area = pins && mesh.idx ? constrainRearMesh(mesh, pins, joins) : null;
        meshCache = { n: nv, rest, pins, area, damp, M, vW, vJ, vFr, vEx, vN, vNS58, vFlow };
        return meshCache;
      };
      const part = {
        cell: Math.max(12, Math.round(22 * S)),
        maxDiv: 40,
        scalpWeight,
        clump: strands[0].s,
        getTipDeg: () => Math.max(...strands.map((st) => st.getTipDeg())),
        deformMesh: (mesh) => {
          const stF = getFrameT();
          if (stamp !== stF.time) {
            stamp = stF.time;
            for (let i = 0; i < strands.length; i++) strands[i].update(stF.time, stF.idle);
          }
          updateRootTraction();
          const cache = ensureCache(mesh);
          const { n: nv, damp, M, vW, vJ, vFr, vEx, vN, vNS58, vFlow } = cache;
          const rest = mesh.rest, dst = mesh.pos;
          const useFlow = vFlow !== null && HAIR_FLOW > 0.001;
          const flowBlendBase = 0.36 * Math.min(HAIR_FLOW, 1.4);
          const zWrap = wrap > 0 ? wz * tune.depth : 0;
          const wrapCosY = pose.cosY, wrapSinY = pose.sinY, wrapTilt = pose.tiltT;
          for (let vi = 0; vi < nv; vi++) {
            const x = rest[vi * 2], y = rest[vi * 2 + 1];
            const base = vi * M;
            const fb = vi * 6;
            const rootFade = useFlow ? vFlow[fb + 3] : 0;
            let dx0 = 0, dy0 = 0, avgPhi = 0, avgQ1 = 0, avgQ2 = 0, avgPhi2 = 0, avgW = 0;
            for (let i = 0; i < M; i++) {
              const w = vW[base + i];
              const st = strands[i];
              const j = vJ[base + i];
              if (j >= 0) {
                const tab = st.tab;
                const fr = vFr[base + i];
                const c = tab[j + 3] + (tab[j + 8] - tab[j + 3]) * fr;
                const sn = tab[j + 4] + (tab[j + 9] - tab[j + 4]) * fr;
                const ex = vEx[base + i];
                const ns58 = vNS58[base + i];
                const X = tab[j] + (tab[j + 5] - tab[j]) * fr + ex * c - ns58 * sn;
                const Y = tab[j + 1] + (tab[j + 6] - tab[j + 1]) * fr + ex * sn + vN[base + i] + ns58 * (c - 1);
                dx0 += w * ((st.rx + st.ux * X + st.wx * Y) - x);
                dy0 += w * ((st.ry + st.uy * X + st.wy * Y) - y);
              }
              if (rootFade > 0.001) {
                avgPhi += w * st.s.phi;
                avgQ1 += w * st.s.q1;
                avgQ2 += w * st.s.q2;
                avgPhi2 += w * st.s.phi2;
                avgW += w * st.s.w;
              }
            }
            if (rootFade > 0.001) {
              const ftx = vFlow[fb], fty = vFlow[fb + 1], fkap = vFlow[fb + 2];
              const fnx = fty, fny = -ftx;
              const mag = Math.hypot(dx0, dy0);
              if (mag > 0.05) {
                const dotN = dx0 * fnx + dy0 * fny;
                // A sign-only projection flips by twice the amplitude when a curved lock turns tangent.
                const normal = cache.pins ? dotN : dotN >= 0 ? mag : -mag;
                const blendN = flowBlendBase * rootFade;
                dx0 += (normal * fnx - dx0) * blendN;
                dy0 += (normal * fny - dy0) * blendN;
              }
              const curlDrive = clamp((avgPhi2 * 0.90 + avgW * 0.036) * fkap, -0.55, 0.55) * rootFade * HAIR_FLOW;
              if (Math.abs(curlDrive) > 1e-4) {
                const absC = Math.abs(curlDrive);
                dx0 += ftx * curlDrive * 42 * S + fnx * absC * 15 * S * vFlow[fb + 5];
                dy0 += fty * curlDrive * 42 * S + fny * absC * 11 * S;
              }
              const waveFlex = clamp((avgQ2 - avgPhi) * 0.75 + (avgPhi2 - avgQ1) * 0.55, -0.65, 0.65);
              const rip = Math.sin(vFlow[fb + 4] - avgPhi * 4.2) * fkap * waveFlex * 28 * S * rootFade * HAIR_FLOW;
              dx0 += fnx * rip;
              dy0 += fny * rip * 0.55;
            }
            if (damp) {
              dx0 *= damp[vi];
              dy0 *= damp[vi];
            }
            const sx = x + dx0, sy = y + dy0;
            surfMap(Sh, sx, sy, tmpOut);
            if (wrap > 0) {
              tmpOut[0] = lerp(tmpOut[0], sx + wcx * (wrapCosY - 1) + zWrap * wrapSinY + wrapTilt * (sy - TILT_Y0), wrap);
              tmpOut[1] = lerp(tmpOut[1], pitchY(sy, zWrap * wrapCosY), wrap);
            }
            clumpPose(sx, sy, tmpOut);
            applySideTraction(x, y, sx, sy, tmpOut);
            applyNapeGather(x, y, sx, sy, tmpOut);
            tmpOut[1] -= liftAt(x, y, liftRoot, maxTipY - liftRoot, load);
            if (cache.pins) pin(x, y, cache.pins[vi], tmpOut);
            if (contact) attach(x, y, tmpOut);
            dst[vi * 2] = tmpOut[0];
            dst[vi * 2 + 1] = tmpOut[1];
          }
          if (cache.area) { cache.area.project(); cache.frame = stamp; }
        },
        deform: (x, y, out) => {
          const stF = getFrameT();
          if (stamp !== stF.time) {
            stamp = stF.time;
            for (let i = 0; i < strands.length; i++) strands[i].update(stF.time, stF.idle);
          }
          updateRootTraction();
          let sumW = 0, accX = 0, accY = 0, accPhi = 0, accQ1 = 0, accQ2 = 0, accPhi2 = 0, accW = 0;
          for (let i = 0; i < strands.length; i++) {
            const st = strands[i];
            const fracY = clamp((y - st.ry) / Math.max(1, st.ty - st.ry), 0, 1);
            const cx = lerp(st.rx, st.tx, fracY);
            const dx = (x - cx) / sigmaX;
            const overY = Math.max(0, y - (st.ty + 48 * S)) / sigmaY;
            const w = Math.exp(-(dx * dx + overY * overY)) + 1e-6;
            st.disp(x, y, tmpD);
            sumW += w;
            accX += w * tmpD[0];
            accY += w * tmpD[1];
            accPhi += w * st.s.phi;
            accQ1 += w * st.s.q1;
            accQ2 += w * st.s.q2;
            accPhi2 += w * st.s.phi2;
            accW += w * st.s.w;
          }
          let dx0 = accX / sumW;
          let dy0 = accY / sumW;
          if (flow && HAIR_FLOW > 0.001) {
            const rootFade = sstep(0.08, 0.34, clamp((y - topRootY) / Math.max(60 * S, avgLen), 0, 1));
            if (rootFade > 0.001) {
              sampleFlow(flow, x, y, tmpF);
              const ftx = tmpF[0], fty = tmpF[1], fkap = tmpF[2];
              const fnx = fty, fny = -ftx;
              const avgPhi = accPhi / sumW;
              const avgQ1 = accQ1 / sumW;
              const avgQ2 = accQ2 / sumW;
              const avgPhi2 = accPhi2 / sumW;
              const avgW = accW / sumW;
              const mag = Math.hypot(dx0, dy0);
              if (mag > 0.05) {
                const dotN = dx0 * fnx + dy0 * fny;
                const normal = scalpOn && scalpWeight ? dotN : dotN >= 0 ? mag : -mag;
                const blendN = 0.36 * rootFade * Math.min(HAIR_FLOW, 1.4);
                dx0 = lerp(dx0, normal * fnx, blendN);
                dy0 = lerp(dy0, normal * fny, blendN);
              }
              const curlDrive = clamp((avgPhi2 * 0.90 + avgW * 0.036) * fkap, -0.55, 0.55) * rootFade * HAIR_FLOW;
              if (Math.abs(curlDrive) > 1e-4) {
                const sideS = x < HX ? -1 : 1;
                dx0 += ftx * curlDrive * 42 * S + fnx * Math.abs(curlDrive) * 15 * S * sideS;
                dy0 += fty * curlDrive * 42 * S + fny * Math.abs(curlDrive) * 11 * S;
              }
              const arcP = ((y - topRootY) / Math.max(90 * S, avgLen * 0.45)) * Math.PI;
              const waveFlex = clamp((avgQ2 - avgPhi) * 0.75 + (avgPhi2 - avgQ1) * 0.55, -0.65, 0.65);
              const rip = Math.sin(arcP - avgPhi * 4.2) * fkap * waveFlex * 28 * S * rootFade * HAIR_FLOW;
              dx0 += fnx * rip;
              dy0 += fny * rip * 0.55;
            }
          }
          if (hasNapeGather) {
            const oppW = sstep(-0.12 * R0, 0.52 * R0, (x - HX) * oppSign);
            const napeT = sstep(CHIN_Y - 0.34 * FACE_H, CHIN_Y + 0.30 * FACE_H, y);
            const dNape = 1 - 0.72 * oppW * napeT;
            dx0 *= dNape;
            dy0 *= dNape;
          }
          const sx = x + dx0;
          const sy = y + dy0;
          surfMap(Sh, sx, sy, out);
          if (wrap > 0) {
            const z = wz * tune.depth;
            out[0] = lerp(out[0], sx + wcx * (pose.cosY - 1) + z * pose.sinY + pose.tiltT * (sy - TILT_Y0), wrap);
            out[1] = lerp(out[1], pitchY(sy, z * pose.cosY), wrap);
          }
          clumpPose(sx, sy, out);
          applySideTraction(x, y, sx, sy, out);
          applyNapeGather(x, y, sx, sy, out);
          out[1] -= liftAt(x, y, liftRoot, maxTipY - liftRoot, load);
          if (scalpOn && scalpWeight) pin(x, y, scalpWeight(x, y), out);
          if (contact) attach(x, y, out);
          if (meshCache?.frame === stamp) meshCache.area?.correctPoint(x, y, out);
        },
      };
      CLUMP_DEF[L.name] = part.deform;
      return part;
    }

    const sc = makeStrandCurve(k, L.runtime);
    swayByLayer[L.name] = sc.s;
    let stamp = -1;
    clumpResetters.push(() => { stamp = -1; });
    const part = {
      cell: Math.max(12, Math.round(24 * S)),
      maxDiv: 32,
      clump: sc.s,
      getTipDeg: () => sc.getTipDeg(),
      deform: (x, y, out) => {
        const st = getFrameT();
        if (stamp !== st.time) { stamp = st.time; sc.update(st.time, st.idle); }
        sc.disp(x, y, tmpD);
        const sx = x + tmpD[0], sy = y + tmpD[1];
        surfMap(Sh, sx, sy, out);
        if (wrap > 0) {
          const z = wz * tune.depth;
          out[0] = lerp(out[0], sx + wcx * (pose.cosY - 1) + z * pose.sinY + pose.tiltT * (sy - TILT_Y0), wrap);
          out[1] = lerp(out[1], pitchY(sy, z * pose.cosY), wrap);
        }
        clumpPose(sx, sy, out);
        out[1] -= liftAt(x, y, sc.ry, sc.ty - sc.ry);
      },
    };
    CLUMP_DEF[L.name] = part.deform;
    return part;
  }

  function hairPart(L, grp, Sh, root, len, amp = 1) {
    let s = !SWAY[grp] ? null : grp === 'bangs' ? (swayByLayer['#bangs'] || (swayByLayer['#bangs'] = swayInst(grp))) : swayInst(grp, false, Math.abs(len));
    if (s && L.w > 900 * S && (grp === 'back' || grp === 'tail')) {
      const a = s, b = swayInst(grp, false, Math.abs(len)), m = { phi: 0, w: 0, phi2: 0, w2: 0, by: 0 };
      s = { at(x) { const t = sstep(HX - 300 * S, HX + 300 * S, x); for (const k in m) m[k] = lerp(a[k], b[k], t); return m; } };
    }
    if (s) swayByLayer[L.name] = s;
    const under = scalpOn && Sh === SHELL.clumpBack && model.hairRigid?.includes(L.name);
    const cxL = (L.x + L.w / 2 - HX) / R0;
    const lagL = ((L.runtime?.weight ?? 0.35)-0.35)*0.032 + 0.035 * Math.sin(cxL * 2.3 + L.y * 0.004 / S) + 0.02 * cxL;
    amp *= (1 - (L.runtime?.rigidity ?? 0.18))/0.82;
    const ampL = 1 + 0.18 * Math.sin(cxL * 3.1 + 1.3);
    return {
      cell: Math.max(16, Math.round(40 * S)),
      maxDiv: 28,
      deform: (x, y, out) => {
        const denom = len >= 0 ? Math.max(1, len) : Math.min(-1, len);
        const t = clamp((y - root) / denom, 0, 1);
        let sx = x;
        const sc = s && s.at ? s.at(x) : s;
        if (sc) {
          const phiE = (sc.phi - sc.w * lagL) * ampL;
          const phi2E = (sc.phi2 - sc.w2 * lagL * 1.5) * ampL + (sc.phi2 - 1.7 * sc.phi) * 0.25 * t;
          sx = x + amp * Math.abs(len) * (phiE * 0.7 * Math.pow(t, 1.6) + phi2E * 0.5 * t * t * t);
        }
        surfMap(Sh, sx, y, out);
        hairPose(sx, y, out);
        if (under) pin(x, y, scalp.weight(x, y), out);
        if (sc) out[1] += amp * Math.abs(len) * sc.by * Math.pow(t, 1.3);
        if (sc) out[1] -= amp * liftAt(x, y, root, len);
      },
    };
  }

  function physShift(s, x, y, out) {
    if (s.type === 'rigid') {
      const c = Math.cos(s.phi), sn = Math.sin(s.phi), dx = x - s.px, dy = y - s.py;
      out[0] = s.px + dx * c - dy * sn; out[1] = s.py + dx * sn + dy * c;
      return;
    }
    if (s.type === 'pendulum') {
      const d = y - s.py, l = x - s.px;
      if (d <= 0 || s.stiff) {
        const c0 = Math.cos(s.phi), s0 = Math.sin(s.phi);
        out[0] = s.px + d * s0 + l * c0;
        out[1] = s.py + d * c0 - l * s0;
        return;
      }
      const dd = Math.min(d, s.len), kap = (s.phi2 - s.phi) / s.len, a = s.phi + kap * dd;
      let X, Y;
      if (Math.abs(kap * dd) < 1e-4) { X = dd * Math.sin(s.phi); Y = dd * Math.cos(s.phi); }
      else { X = (Math.cos(s.phi) - Math.cos(a)) / kap; Y = (Math.sin(a) - Math.sin(s.phi)) / kap; }
      const ex = d - dd, ca = Math.cos(a), sa = Math.sin(a);
      out[0] = s.px + X + ex * sa + l * ca; out[1] = s.py + Y + ex * ca - l * sa;
      return;
    }
    if (s.type === 'sprout') {
      const dx = x - s.px, dy = y - s.py;
      const qv = 0.07 * Math.tanh(s.by * s.squash / 0.07);
      const a = s.phi + (s.phi2 - s.phi) * Math.min(Math.hypot(dx, dy) / s.rad, 1);
      const ca = Math.cos(a), sa = Math.sin(a);
      const X = dx * (1 - 0.5 * qv), Y = dy * (1 + qv);
      out[0] = s.px + X * ca - Y * sa; out[1] = s.py + X * sa + Y * ca;
      return;
    }
    if (s.type === 'cloth') {
      const t = clamp((y - s.py) / s.len, 0, 1);
      out[0] = x + s.len * (s.phi * 0.7 * Math.pow(t, 1.6) + s.phi2 * 0.5 * t * t * t);
      out[1] = y + s.len * s.by * s.squash * Math.pow(t, 1.3);
      return;
    }
    const sq = s.by * s.squash - 0.010 * s.pulse * physPulse, u = (x - s.px) / s.hw;
    const baseScale = 1 - 0.20 * sq + 0.012 * s.pulse * physPulse;
    if (y <= s.py) {
      const t = Math.min((s.py - y) / s.up, 1.2);
      out[0] = s.px + (x - s.px) * (baseScale - 0.25 * sq * t - 0.012 * s.pulse * physPulse * t)
        + s.up * (s.phi * 0.35 * Math.pow(t, 1.6) + (s.phi2 - s.phi * s.tip) * 0.10 * Math.sin(Math.PI * Math.min(t, 1)));
      out[1] = s.py - (s.py - y) * (1 + sq * 0.85);
    } else {
      const r = Math.min((y - s.py) / s.len, 1), r2 = r * r;
      out[0] = s.px + (x - s.px) * baseScale + s.len * (s.phi2 * 0.65 * r2) + s.hw * u * (0.04 * r2) * s.pulse * physPulse;
      out[1] = y + s.len * (s.by * s.squash * 1.1 + 0.018 * s.pulse * physPulse) * r2 * (0.6 + 0.4 * u * u);
    }
  }

  const tmpP = [0, 0];
  function physPart(L, s, makeFrame, pinFrame, pinGroup) {
    const chain = [s];
    for (let p = PHYS_BY_ID[s.parent]; p && chain.length < 4; p = PHYS_BY_ID[p.parent]) chain.push(p);
    const att = s.attach || 'hat';
    let fo = null;
    for (const c of chain) if (c.frame) fo = c;
    const fr = fo ? (fo.frameObj || (fo.frameObj = (fo.frame.pin && pinFrame(fo.frame.pin)) || makeFrame(fo.frame, fo.px, fo.py, fo.type === 'sprout'))) : null;
    const hang = !!(s.hang && fr);
    return {
      cell: s.cell || Math.max(8, Math.round((s.type === 'pendulum' || s.type === 'sprout' ? 14 : s.type === 'cloth' ? 24 : 40) * S)),
      phys: s,
      deform: (x, y, out) => {
        if (hang) {
          physShift(s, x, y, tmpP);
          const lx = tmpP[0] - s.px, ly = tmpP[1] - s.py;
          let qx = s.px, qy = s.py;
          for (let i = 1; i < chain.length; i++) { physShift(chain[i], qx, qy, tmpP); qx = tmpP[0]; qy = tmpP[1]; }
          fr.apply(qx, qy, out);
          const a = Math.atan2(pose.sr, pose.cr), ca = Math.cos(a), sa = Math.sin(a);
          out[0] += lx * ca - ly * sa;
          out[1] += lx * sa + ly * ca;
          return;
        }
        tmpP[0] = x; tmpP[1] = y;
        for (const c of chain) physShift(c, tmpP[0], tmpP[1], tmpP);
        const sx = tmpP[0], sy = tmpP[1];
        if (fr) fr.apply(sx, sy, out);
        else if (att === 'body') bodyT(sx, sy, out);
        else if (att === 'skin') { surfMap(SKIN, sx, sy, out); headPose(out); }
        else if (att === 'pin') pinGroup.apply(sx, sy, out);
        else { surfMap(SHELL.hat, sx, sy, out); hairPose(sx, sy, out); }
      },
    };
  }

  function getTelemetry() {
    let maxCurDeg = 0, maxTipPhi2Deg = 0, maxPeakDeg = 0;
    const byGroup = { bangs: 0, side: 0, back: 0 };
    for (const s of SWAY_INST) {
      const a1 = Math.abs(s.phi) / DEG;
      const a2 = Math.abs(s.phi2) / DEG;
      if (a1 > maxCurDeg) maxCurDeg = a1;
      if (a2 > maxTipPhi2Deg) maxTipPhi2Deg = a2;
      if (s.maxPeakDeg > maxPeakDeg) maxPeakDeg = s.maxPeakDeg;
      if (s.grp in byGroup && a2 > byGroup[s.grp]) byGroup[s.grp] = a2;
    }
    return {
      clumpCount: SWAY_INST.length,
      maxPhiDeg: +maxCurDeg.toFixed(2),
      maxPhi2Deg: +maxTipPhi2Deg.toFixed(2),
      maxPeakTipDeg: +maxPeakDeg.toFixed(2),
      byGroup: {
        bangs: +byGroup.bangs.toFixed(2),
        side: +byGroup.side.toFixed(2),
        back: +byGroup.back.toFixed(2),
      },
      bounceY: +(body.bounceY / Math.max(S, 1e-4)).toFixed(2),
      hemDeg: +(body.hemPhi / DEG).toFixed(2),
    };
  }

  function resetPeaks() {
    for (const s of SWAY_INST) s.maxPeakDeg = 0;
  }

  function reset(eyes = null) {
    lift.reset();
    accum = 0;
    simTimeMs = 0;
    windX = 0; windY = 0;
    prevHx = prevHy = prevYawS = prevBx = prevBy = null;
    frameKinPrev = null;
    headVX = headVY = bodyVX = bodyVY = 0;
    physPulse = 0;
    pendingKickX = pendingKickY = 0;
    for (const k in SWAY) {
      const s = SWAY[k];
      s.phi = s.w = s.phi2 = s.w2 = s.q1 = s.w1 = s.q2 = s.w2c = s.q3 = s.w3 = s.by = s.wy = s.by2 = s.wy2 = s.yv = s.ys = 0;
    }
    for (const s of SWAY_INST) {
      s.phi = s.w = s.phi2 = s.w2 = s.q1 = s.w1 = s.q2 = s.w2c = s.q3 = s.w3 = s.by = s.wy = s.by2 = s.wy2 = s.yv = s.ys = 0;
      s.maxPeakDeg = 0;
    }
    for (const s of PHYS) {
      s.phi = s.w = s.phi2 = s.w2 = s.by = s.wy = 0;
      delete s.twT; delete s.twI; delete s.twL;
    }
    for (const fn of clumpResetters) fn();
    if (eyes) {
      for (const key of ['R', 'L']) {
        const e = eyes[key];
        if (!e) continue;
        e.open = 1; e.smile = 0; e.gx = 0; e.gy = 0;
        if (!e.jig) continue;
        const j = e.jig;
        j.jx = j.jy = j.vx = j.vy = j.pgx = j.pgy = j.px = j.py = j.sh = 0;
        j.armed = false; j.t0 = -9;
      }
    }
  }

  return {
    scalp, SWAY, SWAY_INST, swayByLayer, CLUMP_DEF, PHYS, PHYS_BY_LAYER,
    swayInst, clumpPart, hairPart, physPart, step, injectImpulse, getTelemetry, resetPeaks, reset,
    setWind: (vx, vy) => { windX = vx || 0; windY = vy || 0; },
    getWind: () => [windX, windY],
  };
}
