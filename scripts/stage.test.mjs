import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseK2DBundle, applyPose, checkHairOrder, isCollarAccessory } from '../stage/k2d/engine.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createLimbPhysics } from '../stage/k2d/limb_physics_k2d.js';

function bundle(off, len) {
  const meta = Buffer.from(JSON.stringify({ layers: [{ off, len }] }));
  const buf = Buffer.concat([Buffer.from('K2D10000'), meta, Buffer.alloc(6)]);
  buf.writeUInt32LE(meta.length, 4);
  return buf;
}

test('K2D ranges are integral and constrained to the view', () => {
  for (let off = -2; off <= 8; off++) {
    for (const len of [0, 1, 2, 6, 7, 1.5, 2 ** 53]) {
      const input = bundle(off, len);
      if (off >= 0 && len > 0 && Number.isInteger(len) && off + len <= 6) {
        const b = parseK2DBundle(input);
        assert.equal(b.bytes.length - b.payloadBase, 6);
      } else assert.throws(() => parseK2DBundle(input), /texture range/);
    }
  }
  const b = bundle(0, 6);
  for (let i = 0; i < b.length; i++) assert.throws(() => parseK2DBundle(b.subarray(0, i)));
});

test('invalid pose samples leave both targets and springs finite', () => {
  const cur = { yaw: 2 }, dst = { yaw: 7 };
  for (const yaw of [NaN, Infinity, -Infinity, null, '5']) {
    applyPose({ yaw, eyeL: -1 }, dst, cur, true);
    assert.deepEqual(cur, { yaw: 2, eyeL: 0 });
    assert.equal(dst.yaw, 7);
  }
  applyPose({ yaw: 500 }, dst, cur, false);
  assert.equal(dst.yaw, 30);
  assert.equal(cur.yaw, 2);
});

test('hair strata sandwich the face and long bangs stop at the jaw limit', () => {
  const torso = { path: '上半身' }, face = { name: '輪郭ベース' }, mid = { path: '頭/中髪' };
  const front = { path: '頭/前髪', y: 40, h: 78 };
  const reasons = layers => checkHairOrder(layers, 100, 100).map(v => v.reason);
  assert.deepEqual(reasons([torso, mid, face, front]), []);
  for (const bad of [[mid, torso, face, front], [torso, face, mid, front], [torso, mid, front, face]]) {
    assert.deepEqual(reasons(bad), ['mid_hair_zorder_broken']);
  }
  assert.deepEqual(reasons([{ ...front, h: 79 }]), ['front_hair_below_chin_missing_mid_stratum']);
});

test('collar jewelry follows the neck only inside the chest region', () => {
  const follows = (name, x, y) => isCollarAccessory({ name, x, y, w: 10, h: 15, path: '上半身' },
    80, 40, 100, 100, { chestCy: 170 });
  for (const name of ['necklace', 'Choker', '首飾']) {
    assert.ok(follows(name, 75, 95));
    assert.ok(!follows(name, 160, 95) && !follows(name, 75, 230));
  }
  assert.ok(!follows('shirt', 75, 95));
});

function rig() {
  const model = { size: [320, 640], curves: { face: { cx: 160, y0: 60, R: Array(180).fill(80) } } };
  model.curves.eyeR = { xa: 105, xb: 140, iris: [123, 150] };
  model.curves.eyeL = { xa: 180, xb: 215, iris: [197, 150] };
  return createHead3D(model, [], { depth: 1 });
}

test('torso stays grounded at its pivot during sway roll and breathing', () => {
  const h = rig(), out = [];
  Object.assign(h.body, { lean: 1, cr: 1, sr: 0 });
  h.bodyT(h.HX + 100, h.CHIN_Y, out);
  assert.ok(out[0] > h.HX + 100 && out[0] <= h.HX + 102.5);
  for (let i = -10; i <= 10; i++) {
    Object.assign(h.body, { sway: i, lean: i / 10, liftY: i, breath: 1, sr: Math.sin(i), cr: Math.cos(i) });
    h.bodyT(h.HX, h.BODY_BOTTOM, out);
    assert.deepEqual(out, [h.HX, h.BODY_BOTTOM]);
    h.bodyT(h.HX, h.CHIN_Y, out);
    assert.ok(out.every(Number.isFinite));
  }
});

test('free elbows stay within mirrored stops through impulse and reset', () => {
  const h = rig();
  const arms = [-1, 1].map(side => ({ side, sh: [160 + side * 60, 250],
    el: [160 + side * 90, 350], tip: [160 + side * 95, 480], handAnchored: false }));
  const l = createLimbPhysics({ limbs: { arms } }, [], {}, h, { body: 1 });
  assert.equal(l.arms.length, 2);
  l.limbDrive.active = true;
  for (let i = 0; i < 300; i++) {
    const dir = i % 60 < 30 ? 1 : -1;
    h.body.roll = dir * 0.25;
    l.limbDrive.dragNormX = dir;
    l.step(1 / 60, i * 1000 / 60, { F: { yaw: dir * 20 }, idle: false, dragAccX: 0 });
    for (const a of l.arms) {
      assert.ok(a.side * a.theta1 >= -0.012);
      assert.ok(a.side * a.theta2 >= -0.010 && a.side * a.theta2 <= 0.005);
    }
  }
  assert.ok(l.arms.some(a => Math.abs(a.theta1) > 0.0001));
  l.reset();
  for (const a of l.arms) assert.equal(Math.abs(a.theta1) + Math.abs(a.theta2), 0);
});

const shader = readFileSync(new URL('../stage/k2d/webgpu_renderer.js', import.meta.url), 'utf8');
test('G-buffer interpolates premultiplied coverage instead of material IDs', () => {
  assert.match(shader, /isSkinOut\s*=\s*select\(0\.0, 1\.0, matType > 1\.5\)/);
  assert.match(shader, /out\.depth\s*=\s*vec4f\(dVal \* a, ms \* a, isSkinOut \* a, a\)/);
  assert.match(shader, /matEnc\s*=\s*clamp\(gd\.b \/ gd\.a, 0\.0, 1\.0\)/);
});

test('cheek normals return toward the sphere under jewelry occlusion', () => {
  assert.match(shader, /occMask\s*=\s*clamp\(max\(matOcc, nDev\)/);
  const weights = shader.match(/mix\(n, nSphere, mix\(([\d.]+), ([\d.]+), occMask\)\)/);
  assert.ok(weights && +weights[1] < 0.5 && +weights[2] > 0.9 && +weights[2] <= 1);
  assert.match(shader, /mix\(aoOut, 1\.0, occMask \* 0\.90\)/);
});
