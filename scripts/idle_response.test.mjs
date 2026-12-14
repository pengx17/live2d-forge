import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createActingDirector } from '../stage/k2d/acting_director.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createHairInertiaPhysics } from '../stage/k2d/hair_inertia_k2d.js';
import * as limb from '../stage/k2d/limb_physics_k2d.js';

function rig(model = {}) {
  const curves = {
    face: { cx: 160, y0: 60, R: Array(180).fill(80) },
    eyeR: { xa: 105, xb: 140, iris: [123, 150] }, eyeL: { xa: 180, xb: 215, iris: [197, 150] },
  };
  return createHead3D({ size: [320, 1400], curves, ...model }, [], {
    depth: 1, bodyMove: 1, yawMax: 18, upMax: 12, downMax: 15, rollMax: 10, headTilt: 1,
  });
}

const rad = Math.PI / 180;
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, `${a} != ${b}`);

function portrait(roll, shoulder = 329, extra = {}) {
  return rig({
    neck: { complete: true }, headRestRoll: roll,
    bustCups: { canvas: 640, shoulderY: shoulder * 2 }, ...extra,
  });
}

function drive(h, ms, { yaw = 0, pitch = 0, roll = 0, idle = true, dt = 1 / 30, body = 1 } = {}) {
  h.updateHeadPose(yaw, pitch, roll, idle, ms, dt, {
    roll, bodyX: 0, _actingBreath: Math.cos(ms * 0.002),
  }, body);
  return h.pose;
}

test('a neutral head rolls about the moving clavicle without changing the body drive', () => {
  const head = portrait(0), base = rig();
  const P = [], C = [];
  for (let i = 0; i < 300; i++) {
    const ms = i * 1000 / 30, input = { roll: 3, yaw: 2 };
    const p = drive(head, ms, input), q = drive(base, ms, input);
    assert.deepEqual(head.body, base.body);
    head.bodyT(...head.PIV, P);
    head.bodyT(head.PIV[0], 329, C);
    const a = p.headRollDelta - q.headRollDelta;
    const dx = P[0] - C[0], dy = P[1] - C[1];
    close(p.ox - q.ox, (Math.cos(a) - 1) * dx - Math.sin(a) * dy);
    close(p.oy - q.oy, Math.sin(a) * dx + (Math.cos(a) - 1) * dy);
    if (i === 60) assert.ok(a > 0.5 * rad);
  }
  head.reset();
  assert.deepEqual(head.pose, portrait(0).pose);
});

test('opposite sway mirrors the arc and leaves more room to straighten than to deepen a tilt', () => {
  const a = portrait(-9), b = portrait(9);
  let sum = 0, min = 0, max = 0;
  for (let i = 0; i < 300; i++) {
    const ms = i * 1000 / 30;
    const p = drive(a, ms), q = drive(b, -ms);
    close(p.headRollDelta, -q.headRollDelta);
    close(p.ox, -q.ox);
    close(p.sinY, -q.sinY);
    const angle = p.headRollDelta / rad;
    min = Math.min(min, angle);
    max = Math.max(max, angle);
    sum += angle;
  }
  assert.ok(min >= -1.5 && min < 0 && max > -min);
  assert.ok(Math.abs(sum / 300) <= 0.5);
});

test('short, incomplete, overtilted or uncalibrated necks retain the authored pose', () => {
  for (const [roll, shoulder, extra] of [
    [0, 260], [0, NaN], [0, 200], [0, 329, { neck: {} }], [0, 329, { bustCups: {} }],
    [0, 329, { autoSafeEnvelope: false }], [12], [-12],
  ]) {
    const head = portrait(roll, shoulder, extra);
    const base = rig({ headRestRoll: roll });
    for (const ms of [1500, 6200]) assert.deepEqual(drive(head, ms), drive(base, ms));
  }
});

test('paused, disabled and extreme pointer poses have no residual idle arc', () => {
  const head = portrait(0), base = rig();
  const cases = [{ idle: false }, { dt: 0 }, { body: 0 }];
  for (let i = 0; i < 8; i++) {
    const a = i * Math.PI / 4;
    cases.push({ yaw: 45 * Math.cos(a), pitch: 40 * Math.sin(a), roll: 5 });
  }
  for (const input of cases) {
    drive(head, 1000);
    drive(base, 1000);
    assert.deepEqual(drive(head, 1800, input), drive(base, 1800, input));
    assert.deepEqual(head.getLastClamp(), base.getLastClamp());
  }
});

const shoulders = { canvas: 640, shoulderY: 658, l: [200], r: [440] };
const shoulderRig = (cups = shoulders, waistY = 650) => portrait(0, 329, { bustCups: cups, waistY });
function at(head, x, y) {
  const out = [];
  head.bodyT(x, y, out);
  return out;
}

test('the outer shoulder follows either breath source with a stable physical delay', () => {
  for (const directed of [true, false]) {
    const omega = directed ? 2 * Math.PI / 4.2 : 1.8;
    const runs = [30, 60, 120].map(hz => {
      const head = shoulderRig(), base = portrait(0);
      const samples = [];
      let bx = 0, by = 0, sx = 0, sy = 0;
      for (let i = 0; i < 24 * hz; i++) {
        const t = i / hz, a = t * omega;
        const frame = { roll: 0, bodyX: 0 };
        if (directed) frame._actingBreath = Math.sin(a);
        for (const h of [head, base]) h.updateHeadPose(0, 0, 0, true, t * 1000, 1 / hz, frame, 1);
        const dy = at(head, 280, 329)[1] - at(base, 280, 329)[1];
        if (i % (hz / 30) === 0) samples.push(dy);
        if (a < 2 * Math.PI || a >= 10 * Math.PI) continue;
        const input = head.body.breath - 0.625;
        const follower = input - dy / (0.08 * 60);
        bx += input * Math.cos(a); by += input * Math.sin(a);
        sx += follower * Math.cos(a); sy += follower * Math.sin(a);
      }
      const delay = (Math.atan2(sy, sx) - Math.atan2(by, bx)) / omega;
      assert.ok(delay > 0.23 && delay < 0.27, String(delay));
      return samples;
    });
    for (const run of runs.slice(1)) run.forEach((v, i) => assert.ok(Math.abs(v - runs[0][i]) < 0.002));
  }
});

test('shoulder travel mirrors across the neck, preserving both head pivots and the waist at full yaw', () => {
  const head = shoulderRig(), base = portrait(0);
  let peak = 0;
  for (let i = 0; i < 300; i++) {
    const yaw = i < 150 ? -30 : 30;
    for (const h of [head, base]) drive(h, i * 1000 / 30, { yaw });
    assert.deepEqual(head.pose, base.pose);
    for (const [x, y] of [head.PIV, [160, 329], [190, 329], [280, head.CHIN_Y], [280, 650], [280, 1300]]) {
      assert.deepEqual(at(head, x, y), at(base, x, y));
    }
    const delta = x => {
      const [u, v] = at(head, x, 329), [p, q] = at(base, x, 329);
      assert.equal(u, p);
      return v - q;
    };
    close(delta(40), delta(280));
    peak = Math.max(peak, Math.abs(delta(280)));
  }
  assert.ok(peak > 0.1 && peak < 0.04 * head.FACE_H);
});

test('incomplete shoulder geometry cannot move the outer shoulder', () => {
  for (const head of [rig(), shoulderRig({}), shoulderRig({ ...shoulders, l: [] }),
    shoulderRig({ ...shoulders, r: shoulders.l }), shoulderRig(shoulders, null),
    shoulderRig(shoulders, 329), shoulderRig({ ...shoulders, shoulderY: 320 })]) {
    const base = rig();
    for (const t of [0, 500, 1100]) {
      for (const h of [head, base]) drive(h, t);
      assert.deepEqual(at(head, 280, 329), at(base, 280, 329));
    }
  }
});

test('pause freezes the shoulder follower and disabling or resetting clears its history', () => {
  const head = shoulderRig(), base = portrait(0);
  const diff = (t, opts) => {
    for (const h of [head, base]) drive(h, t, opts);
    return at(head, 280, 329)[1] - at(base, 280, 329)[1];
  };
  for (const opts of [{ idle: false }, { body: 0 }]) {
    assert.equal(diff(0), 0);
    const before = diff(700);
    assert.notEqual(before, 0);
    close(diff(700, { dt: 0 }), before);
    assert.equal(diff(900, opts), 0);
  }
  diff(0);
  diff(700);
  head.reset();
  base.reset();
  assert.deepEqual(at(head, 280, 329), at(base, 280, 329));
  assert.equal(diff(1300), 0);
});

const range = samples => Math.max(...samples) - Math.min(...samples);
const cycles = samples => {
  const mid = (Math.max(...samples) + Math.min(...samples)) / 2;
  return samples.filter((v, i) => v > mid && samples[i - 1] <= mid).length;
};

const far = { name: 'leg_far', x: 25, y: 560, w: 100, h: 770 };
const near = { name: 'leg_near', x: 165, y: 550, w: 130, h: 850 };

test('a pair in perspective plants both feet but preserves raised legs and the hip seam', () => {
  const legs = [near, far];
  const torso = (x, y, p) => { p[0] = x + 10; p[1] = y - 8; };
  for (const layer of legs) {
    const planted = limb.isPlantedLeg(layer, legs, 1400);
    const deform = limb.legTransform(layer, planted, torso, {});
    let last = -Infinity;
    for (let y = layer.y; y <= layer.y + layer.h; y++) {
      const p = [];
      deform(80, y, p);
      if (y === layer.y) assert.deepEqual(p, [90, y - 8]);
      if (y >= layer.y + 0.8 * layer.h) assert.deepEqual(p, [80, y]);
      assert.ok(p[1] > last && (last < 0 || p[1] - last < 1.04));
      last = p[1];
    }
  }
  assert.equal(limb.isPlantedLeg({ ...near, name: 'leg_lifted' }, legs, 1400), false);
  assert.equal(limb.isPlantedLeg({ ...far, h: 430 }, legs, 1400), false);
  assert.equal(limb.isPlantedLeg(far, [far], 1400), false);
});

function idle(step) {
  const director = createActingDirector();
  for (let i = 0; i < 756; i++) {
    const ms = i * 1000 / 60;
    const { breath, rebound } = director.step(1 / 60, ms, { idle: true });
    step(ms, breath, rebound, i >= 252);
  }
}

test('a suspended panel opens twice per breath and follows stance without shearing its seam', () => {
  function run(mirror) {
    const head = rig();
    const legs = [near, far].map(l => mirror ? { ...l, x: 320 - l.x - l.w } : l);
    const limbs = limb.createLimbPhysics({ waistY: 500 }, legs, {}, head, { body: 1 });
    const panel = { x: 10, y: 500, w: 300, h: 380 };
    const widths = [], left = [], right = [];
    idle((ms, breath, rebound, record) => {
      const F = { yaw: 0, roll: 0, bodyX: 0, mouthOpen: 0, _actingBreath: breath, _actingRebound: rebound };
      if (mirror) Object.assign(limbs.limbDrive, { active: true, breathRaw: (1 + breath) / 2, rebound });
      limbs.step(1 / 60, ms, { idle: true, F, dragAccX: 0 });
      if (!record) return;
      const p = [], q = [];
      limbs.lowerLimbDeform(10, 500, p, panel);
      assert.deepEqual(p, [10, 500]);
      limbs.lowerLimbDeform(10, 850, p, panel);
      limbs.lowerLimbDeform(310, 850, q, panel);
      widths.push(q[0] - p[0]);
      left.push(p[0]); right.push(q[0]);
    });
    assert.equal(cycles(widths), 4);
    assert.ok(range(widths) < 30 && range(widths) > 15);
    assert.ok(right.slice(1).every((v, i) => Math.abs(v - right[i]) < 1));
    return range(right) - range(left);
  }
  assert.ok(run(false) > 0 && run(true) < 0);
});

function lock(width, g, length) {
  const hair = createHairInertiaPhysics({}, {}, rig(), { sway: 1, turn: 1, fluff: 0 }, {}, { sway: 1 });
  const frame = { time: 0, idle: true };
  const strand = { g, root: [100, 120], tip: [100, 120 + length] };
  const part = hair.clumpPart({ name: 'lock', x: 100 - width / 2, y: 120, w: width, h: length },
    { g, field: true, strands: [strand] }, () => frame);
  const xs = [], ys = [], mid = [];
  idle((ms, inhale, rebound, record) => {
    frame.time = ms;
    hair.step(1 / 60, { idle: true, eyes: {}, inhale, rebound });
    if (!record) return;
    const p = [];
    part.deform(100, 120 + length, p);
    xs.push(p[0]); ys.push(p[1]);
    part.deform(100, 120 + length * 0.5, p);
    mid.push(p[1]);
  });
  return { xs, lift: range(ys), mid: range(mid) };
}

test('shoulder-length rear strands rebound during a breath with no wind or head turn', () => {
  const { xs } = lock(70, 'back', 380);
  assert.equal(cycles(xs), 4);
  assert.ok(range(xs) > 3 && range(xs) < 25);
});

test('a broad rear bundle resists tip lift while its upper section and narrow braids stay free', () => {
  const fine = lock(70, 'back', 600), broad = lock(300, 'back', 600);
  assert.ok(broad.lift < fine.lift * 0.9 && broad.lift > fine.lift * 0.65);
  assert.equal(broad.mid, fine.mid);
  assert.equal(lock(300, 'side', 600).lift, lock(70, 'side', 600).lift);
});
