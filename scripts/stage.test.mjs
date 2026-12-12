import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { parseK2DBundle, applyPose, checkHairOrder, isCollarAccessory } from '../stage/k2d/engine.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createHairInertiaPhysics } from '../stage/k2d/hair_inertia_k2d.js';
import { createLimbPhysics } from '../stage/k2d/limb_physics_k2d.js';
import { createActingDirector } from '../stage/k2d/acting_director.js';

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

function rig(turn) {
  const model = { size: [320, 640], curves: { face: { cx: 160, y0: 60, R: Array(180).fill(80) } } };
  model.curves.eyeR = { xa: 105, xb: 140, iris: [123, 150] };
  model.curves.eyeL = { xa: 180, xb: 215, iris: [197, 150] };
  if (turn) {
    model.head3dMode = 'true3d';
    model.curves.face.R = model.curves.face.R.map((r, i) => r * (1 - Math.max(0, (i - 90) / 90) ** 2));
  }
  return createHead3D(model, [], { depth: 1, bodyMove: 1, yawMax: turn ? 24 : 14, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.8 }, new URLSearchParams({ turn }));
}

test('turn reveals the near skull symmetrically and preserves the neutral pose', () => {
  const h = rig('wide'), classic = rig('classic');
  function span(head, yaw) {
    const y = head.FACE_TOP + 0.37 * head.FACE_H;
    head.updateHeadPose(yaw, 0, 0, false, 0, 0, { bodyX: 0, roll: 0 }, 0);
    return [-1, 1].map(sign => {
      const p = [];
      head.surfMap(head.SKIN, head.HX + sign * head.R0, y, p);
      return p[0];
    });
  }
  assert.deepEqual(span(h, 0), span(classic, 0));
  const left = span(h, -18), right = span(h, 18);
  assert.ok(Math.abs(left[1] + right[0] - 2 * h.HX) < 1e-6);
  const edge = span(h, 30);
  const ratio = (edge[1] - edge[0]) / (2 * h.R0);
  assert.ok(ratio >= 1 && ratio < 1.04, String(ratio));
  assert.ok(h.getLastClamp().effYawDeg > 18);
  h.reset();
  assert.deepEqual(span(h, 0), span(classic, 0));
});

test('hairline follows the skull while the far-side pin foreshortens', () => {
  const h = rig('wide');
  const sample = (shell, u) => {
    const p = [];
    h.surfMap(shell, h.HX + u * h.R0, h.FACE_TOP, p);
    return p[0];
  };
  const positions = [-30, 0, 30].map(yaw => {
    h.updateHeadPose(yaw, 0, 0, false, 0, 0, { bodyX: 0, roll: 0 }, 0);
    const x = u => sample(h.SHELL.clumpFront, u);
    assert.equal(x(0.5), sample(h.SKIN, 0.5));
    for (let i = -18; i < 18; i++) assert.ok(x(i / 10) < x((i + 1) / 10));
    return [x(0), x(1.55) - x(1.45)];
  });
  const [left, front, right] = positions;
  assert.ok(right[0] - left[0] > 0.44 * h.R0);
  assert.ok(left[1] > front[1] && front[1] > right[1]);
});

test('safe turning checks both pitch directions without modifying the live silhouette', () => {
  const h = rig('wide');
  h.updateHeadPose(22, -5, 0, false, 0, 0, { bodyX: 0, roll: 0 }, 0);
  const point = () => {
    const p = [];
    h.surfMap(h.SKIN, h.HX - h.R0, h.PY, p);
    return p;
  };
  const before = point();
  for (let yaw = -30; yaw <= 30; yaw += 3) {
    for (let pitch = -25; pitch <= 25; pitch += 5) {
      const probe = h.evaluatePoseInvariants(...h.clampPoseToSafeEnvelope(yaw, pitch));
      assert.ok(probe.ok && probe.minJac > 0, JSON.stringify({ yaw, pitch, probe }));
    }
  }
  assert.deepEqual(point(), before);
  assert.ok(!h.evaluatePoseInvariants(60, 0).ok);
});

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

test('earrings hang with gravity, trail roll inertia, stay rigid and C1 across pivot, and hold still without wind', () => {
  const h = rig();
  const earLayer = { name: 'earR', x: 96, y: 150, w: 12, h: 30 };
  const model = {
    physics: [{
      id: 'earring_R_0', type: 'pendulum', stiff: false, layers: ['earR'],
      pivot: [0.5, 0.08], frame: { surf: 'ear', stand: true, anchor: [102, 152.4] },
      gain: 0.72, k: 72, c: 5.2, grav: 1, max: 0.38,
    }],
  };
  const phys = createHairInertiaPhysics(model, { earR: earLayer }, h, { sway: 1, inertia: 1, turn: 1 }, {}, { sway: 1 });
  const s = phys.PHYS[0];
  assert.equal(s.stiff, true);

  // Zero wind + motionless head => strictly zero phantom earring sway.
  const stIdle = { eyes: {}, eyeRest: 1, idle: true, exprName: 'neutral' };
  for (let i = 0; i < 60; i++) phys.step(1 / 60, stIdle);
  assert.equal(Math.abs(s.phi), 0);

  // Sudden CW head roll (head/ear accelerates RIGHT +x) => initial inertial kick trails LEFT (phi < 0).
  h.pose.headRollDelta = 0.20;
  phys.step(1 / 60, stIdle);
  assert.ok(s.w < 0, `expected negative inertial kick on CW roll onset, got w=${s.w}`);

  // Settled CW head roll => gravity restores earring vertically (phi > 0, stiff => phi2 === phi).
  for (let i = 0; i < 240; i++) phys.step(1 / 60, stIdle);
  assert.ok(s.phi > 0.15, `expected settled gravity phi > 0.15, got ${s.phi}`);
  assert.equal(s.phi2, s.phi);

  // C1 continuity across y = s.py (no stud tear between d = -1 and d = +1).
  const idFrame = { apply: (x, y, out) => { out[0] = x; out[1] = y; } };
  const part = phys.physPart(earLayer, s, () => idFrame, () => null, idFrame);
  const pAbove = [0, 0], pBelow = [0, 0];
  part.deform(s.px + 5, s.py - 0.5, pAbove);
  part.deform(s.px + 5, s.py + 0.5, pBelow);
  assert.ok(Math.hypot(pBelow[0] - pAbove[0], pBelow[1] - pAbove[1]) < 1.25);
});

test('hair gravity, upward ahoge sway, dress hem arc lift, and clumpPose body-roll stay physically consistent', () => {
  const h = rig();
  const phys = createHairInertiaPhysics({ physics: [] }, {}, h, { sway: 1, inertia: 1, turn: 1 }, {}, { sway: 1 });
  const ahoge = { name: 'アホ毛', x: 155, y: 20, w: 10, h: 40 };
  const aPart = phys.hairPart(ahoge, 'ahoge', h.SHELL.bun, ahoge.y + ahoge.h, -ahoge.h);
  const st = { eyes: {}, eyeRest: 1, idle: true, exprName: 'neutral' };
  h.pose.headRollDelta = 0.18;
  for (let i = 0; i < 240; i++) phys.step(1 / 60, st);
  assert.ok(phys.SWAY.ahoge.phi > 0.01, `expected gravity-aligned positive hair phi, got ${phys.SWAY.ahoge.phi}`);
  const pTip = [0, 0], pRest = [0, 0];
  h.surfMap(h.SHELL.bun, 160, 22, pRest); h.hairPose(160, 22, pRest);
  aPart.deform(160, 22, pTip);
  assert.ok(Math.abs(pTip[0] - pRest[0]) > 0.1, 'upward ahoge tip should sway instead of freezing at t=0');

  // dressHemT lifts upward (smaller y) when swaying sideways.
  const out0 = [0, 0], out1 = [0, 0];
  h.body.hemPhi = 0; h.dressHemT(h.HX + 60, h.BODY_BOTTOM, out0);
  h.body.hemPhi = 0.3; h.dressHemT(h.HX + 60, h.BODY_BOTTOM, out1);
  assert.ok(out1[1] < out0[1], `expected dress hem to lift up on sway, got ${out1[1]} vs ${out0[1]}`);

  // clumpPose under pure body.roll matches bodyT without double-rotating lower hair.
  h.reset();
  h.updateHeadPose(0, 0, 0, false, 0, 1 / 60, { roll: 0, bodyX: 0, bodyY: 0, bodyZ: 15, bodyLean: 0 }, 1);
  const pBody = [0, 0], pClump = [h.HX + 20, h.CHIN_Y + 0.6 * h.FACE_H];
  h.bodyT(pClump[0], pClump[1], pBody);
  h.clumpPose(pClump[0], pClump[1], pClump);
  assert.ok(Math.hypot(pClump[0] - pBody[0], pClump[1] - pBody[1]) < 1.5,
    `clumpPose diverged from bodyT under pure body roll: ${pClump} vs ${pBody}`);
});

test('limbs hang with gravity under body roll and engine never references undefined pose.sinR', () => {
  const h = rig();
  const arms = [-1, 1].map(side => ({ side, sh: [160 + side * 60, 250],
    el: [160 + side * 90, 350], tip: [160 + side * 95, 480], handAnchored: false }));
  const l = createLimbPhysics({ limbs: { arms } }, [], {}, h, { body: 1 });
  l.limbDrive.active = true;
  h.body.roll = 0.18;
  for (let i = 0; i < 240; i++) l.step(1 / 60, i * 1000 / 60, { F: { yaw: 0, roll: 0, bodyX: 0, mouthOpen: 0 }, idle: false, dragAccX: 0 });
  for (const a of l.arms) {
    assert.ok(a.theta1 > 0.005, `arm side=${a.side} should hang with positive theta1 under CW roll, got ${a.theta1}`);
  }
  const engSrc = readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  assert.doesNotMatch(engSrc, /\bpose\.sinR\b/);
});

test('externalDirector suppresses duplicate look-away saccades and hair G-buffer guards skin occlusion', () => {
  const act = createActingDirector({ seed: 1337 });
  for (let i = 0; i < 1800; i++) {
    const out = act.step(1 / 60, i * 1000 / 60, { idle: true, pointerActive: false, speaking: false, externalDirector: true });
    assert.notEqual(out.activeBeat, 'glance_return');
    assert.ok(Math.abs(out.gazeY) < 1e-6, `unexpected externalDirector gazeY=${out.gazeY}`);
  }
  const wgsl = readFileSync(new URL('../stage/k2d/webgpu_renderer.js', import.meta.url), 'utf8');
  assert.match(wgsl, /let hairOcc = clamp\(max\(smoothstep\(/);
});
