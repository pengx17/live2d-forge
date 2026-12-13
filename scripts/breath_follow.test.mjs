import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createHairInertiaPhysics } from '../stage/k2d/hair_inertia_k2d.js';
import { createLimbPhysics } from '../stage/k2d/limb_physics_k2d.js';

function rig() {
  const curves = {
    face: { cx: 160, y0: 60, R: Array(180).fill(80) },
    eyeR: { xa: 105, xb: 140, iris: [123, 150] }, eyeL: { xa: 180, xb: 215, iris: [197, 150] },
  };
  return createHead3D({ size: [320, 900], curves }, [],
    { depth: 1, bodyMove: 1, yawMax: 14, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.8 });
}

function grid(x, y, width, height) {
  const rest = [], idx = [];
  for (let row = 0; row <= 20; row++) {
    for (let col = 0; col <= 4; col++) {
      const i = rest.length / 2;
      rest.push(x + col * width / 4, y + row * height / 20);
      if (row && col) idx.push(i - 6, i - 5, i, i - 6, i, i - 1);
    }
  }
  return { rest, idx, n: rest.length / 2, pos: rest.slice() };
}

function checkAreas({ pos, idx }) {
  for (let i = 0; i < idx.length; i += 3) {
    const a = 2 * idx[i], b = 2 * idx[i + 1], c = 2 * idx[i + 2];
    assert.ok((pos[b] - pos[a]) * (pos[c + 1] - pos[a + 1]) >
      (pos[c] - pos[a]) * (pos[b + 1] - pos[a + 1]));
  }
}

const peak = samples => samples.indexOf(Math.max(...samples));
const range = samples => Math.max(...samples) - Math.min(...samples);
const pulse = i => Math.sin(Math.PI * Math.min(i / 90, 1)) ** 2;

test('a still head transmits a breath down long locks without moving the root or folding the mesh', () => {
  const head = rig();
  const hair = createHairInertiaPhysics({}, {}, head, { sway: 1, turn: 1, fluff: 0 }, {}, { sway: 1 });
  const frame = { time: 0, idle: true };
  const strand = { g: 'back', root: [100, 120], tip: [100, 660] };
  const part = hair.clumpPart({ name: 'lock', x: 60, y: 120, w: 80, h: 540 },
    { g: 'back', field: true, strands: [strand] }, () => frame);
  const mesh = grid(60, 120, 80, 540);
  const at = i => {
    const p = [];
    part.deform(mesh.rest[i], mesh.rest[i + 1], p);
    assert.ok(Math.hypot(p[0] - mesh.pos[i], p[1] - mesh.pos[i + 1]) < 0.001);
    return p[1];
  };
  part.deformMesh(mesh);
  const root = at(4), mid = at(104), tip = at(204), mids = [], tips = [];
  for (let i = 0; i < 240; i++) {
    frame.time++;
    hair.step(1 / 60, { idle: true, eyes: {}, inhale: pulse(i) });
    part.deformMesh(mesh);
    checkAreas(mesh);
    assert.equal(at(4), root);
    mids.push(mid - at(104));
    tips.push(tip - at(204));
    if (i === 120) {
      hair.reset();
      part.deformMesh(mesh);
      assert.equal(at(204), tip);
    }
  }
  assert.ok(range(mids) > 0.001 * 540 && range(tips) > 2 * range(mids));
  assert.ok(peak(tips) > peak(mids) && peak(mids) > 45);
});

test('a loose cuff trails the free hand while every arm layer shares the wrist and sleeve exit', () => {
  const head = rig();
  const arms = [-1, 1].map(side => ({ side, sh: [160 + side * 110, 280],
    el: [160 + side * 110, 430], tip: [160 + side * 110, 630], handAnchored: false,
    sleeveExit: { s: 0.5, pt: [160 + side * 110, 355] } }));
  const run = on => {
    const l = createLimbPhysics({ limbs: { arms } }, [], {}, head, { body: 1 });
    l.limbDrive.active = true;
    const mesh = grid(210, 355, 120, 275);
    const at = (a, y) => {
      const p = [];
      l.armDeform(a, a.shX, y, p);
      return (p[0] - a.shX) * a.side;
    };
    const samples = [];
    for (let i = 0; i < 150; i++) {
      l.limbDrive.breathRaw = 0.5 + (on ? 0.5 * pulse(i) : 0);
      l.step(1 / 60, i * 1000 / 60, { F: { yaw: 0 }, idle: true, dragAccX: 0 });
      for (const a of l.arms) {
        assert.equal(Math.abs(at(a, 355)), 0);
        assert.ok(Math.abs(at(a, a.wrY - 0.01) - at(a, a.wrY + 0.01)) < 0.01);
      }
      for (let j = 0; j < mesh.rest.length; j += 2) {
        const p = [];
        l.armDeform(l.arms[1], mesh.rest[j], mesh.rest[j + 1], p);
        mesh.pos[j] = p[0]; mesh.pos[j + 1] = p[1];
      }
      checkAreas(mesh);
      samples.push(l.arms.flatMap(a => [at(a, 510), at(a, 630)]));
    }
    l.reset();
    for (const a of l.arms) assert.equal(Math.abs(at(a, 630)), 0);
    return samples;
  };
  const driven = run(true), still = run(false);
  for (const side of [0, 2]) {
    const diff = j => driven.map((row, i) => row[j] - still[i][j]);
    const cuff = diff(side), hand = diff(side + 1);
    assert.ok(range(hand.map((v, i) => v - cuff[i])) > 0.01 * 200);
    assert.ok(peak(cuff) > peak(hand) && peak(hand) > 45);
  }
});

test('separate palm and finger layers stay together at an unrigged sleeve opening', () => {
  const head = rig();
  const layers = [
    { name: 'sleeve', x: 80, y: 220, w: 400, h: 640 },
    { name: 'hand_palm', x: 150, y: 640, w: 100, h: 90 },
    { name: 'hand_fingers', x: 175, y: 675, w: 60, h: 90 },
  ].map(l => ({ ...l, path: '上半身' }));
  const l = createLimbPhysics({}, layers, {}, head, { body: 1 });
  const sleeve = l.wideSleeves[0];
  const at = (x, y) => {
    const p = [];
    l.wideSleeveDeform(sleeve, x, y, p);
    return p;
  };
  l.limbDrive.active = true;
  const heights = [];
  for (let i = 0; i < 120; i++) {
    l.limbDrive.breathRaw = 0.5 + 0.5 * pulse(i);
    l.step(1 / 60, i * 1000 / 60, { F: { yaw: 0 }, idle: true, dragAccX: 0 });
    heights.push(at(220, 685)[1]);
    assert.deepEqual(at(220, 300), [220, 300]);
  }
  assert.ok(range(heights) > 0.005 * head.FACE_H);
  assert.deepEqual(l.looseHands, layers.slice(1));
  const p = [];
  l.palmLift(220, 685, p);
  assert.deepEqual(p, at(220, 685));
  l.reset();
  assert.deepEqual(at(220, 685), [220, 685]);
  const plain = createLimbPhysics({}, layers.slice(0, 1), {}, head, { body: 1 });
  plain.wideSleeveDeform(plain.wideSleeves[0], 220, 685, p);
  assert.deepEqual(p, [220, 685]);
});

test('breath bows the elbow without displacing a supported hand', () => {
  const head = rig();
  const arm = { side: 1, sh: [240, 260], el: [315, 435], tip: [210, 620], handAnchored: true };
  const run = on => {
    const l = createLimbPhysics({ limbs: { arms: [arm] } }, [], {}, head, { body: 1 });
    l.limbDrive.active = true;
    return Array.from({ length: 120 }, (_, i) => {
      l.limbDrive.breathRaw = 0.5 + (on ? 0.5 * pulse(i) : 0);
      l.step(1 / 60, i * 1000 / 60, { F: { yaw: 0 }, idle: true, dragAccX: 0 });
      return [arm.el, arm.tip].map(point => {
        const p = [];
        l.armDeform(l.arms[0], ...point, p);
        return p[0];
      });
    });
  };
  const still = run(false), driven = run(true);
  const dx = j => range(driven.map((row, i) => row[j] - still[i][j]));
  assert.ok(dx(0) > head.FACE_H * 0.01);
  assert.ok(dx(1) < dx(0) * 0.1);
});
