import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createActingDirector } from '../stage/k2d/acting_director.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createHairInertiaPhysics } from '../stage/k2d/hair_inertia_k2d.js';
import * as limb from '../stage/k2d/limb_physics_k2d.js';

function rig() {
  const curves = {
    face: { cx: 160, y0: 60, R: Array(180).fill(80) },
    eyeR: { xa: 105, xb: 140, iris: [123, 150] }, eyeL: { xa: 180, xb: 215, iris: [197, 150] },
  };
  return createHead3D({ size: [320, 1400], curves }, [], { depth: 1, bodyMove: 1 });
}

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
