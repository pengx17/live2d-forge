import test from 'node:test';
import assert from 'node:assert/strict';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createNeuralRig, deriveNeuralPoseLimits, sanitizeNeuralPoseLimits, clampNeuralPose } from '../stage/k2d/neural_rig.js';
import { formatPoseLimitsJson } from '../stage/modules/advanced_panel.js';

test('createNeuralRig 3D face Z-parallax preserves 0-deg identity, spherical nose-lead & eye foreshortening, boundary decay, co-variance, and Jacobian', () => {
  const G = 4, GG = G * G, qScale = 0.03125;
  const enc = (arr) => {
    const u8 = new Uint8Array(arr.length * 2);
    for (let i = 0; i < arr.length; i++) {
      const q = Math.max(-32767, Math.min(32767, Math.round(arr[i] / qScale)));
      u8[i * 2] = q & 255; u8[i * 2 + 1] = (q >> 8) & 255;
    }
    return Buffer.from(u8).toString('base64');
  };
  const make5x5 = (fn) => {
    const out = new Float32Array(25 * 2 * GG);
    const ks = [-1, -0.5, 0, 0.5, 1];
    for (let iy = 0; iy < 5; iy++) for (let ix = 0; ix < 5; ix++) {
      const off = (iy * 5 + ix) * 2 * GG;
      for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
        const [dx, dy] = fn(ks[ix], ks[iy]);
        out[off + r * G + c] = dx; out[off + GG + r * G + c] = dy;
      }
    }
    return enc(out);
  };
  const make9 = () => enc(new Float32Array(9 * 2 * GG));
  const FH = 200, R0 = 92, HX = 1024, Y0 = 110;
  const eyeY = Y0 + 0.50 * FH, noseY = Y0 + 0.67 * FH, mouthY = Y0 + 0.81 * FH, chinY = Y0 + FH - 1;
  const R = Array.from({ length: FH }, (_, i) => {
    const v = i / (FH - 1);
    return R0 * Math.max(0.35, Math.sin(Math.PI * Math.min(0.95, 0.2 + 0.78 * v)));
  });
  const model = {
    size: [2048, 2048], headRestRoll: -8,
    curves: {
      face: { cx: HX, y0: Y0, R, RL: R.slice(), RR: R.slice(), chinX: HX },
      eyeR: { xa: HX - 58, xb: HX - 22, U: Array(36).fill(eyeY - 8), L: Array(36).fill(eyeY + 8), iris: [HX - 40, eyeY] },
      eyeL: { xa: HX + 22, xb: HX + 58, U: Array(36).fill(eyeY - 8), L: Array(36).fill(eyeY + 8), iris: [HX + 40, eyeY] },
      browR: [HX - 40, eyeY - 28], browL: [HX + 40, eyeY - 28],
      mouth: { xa: HX - 18, xb: HX + 18, Y: Array(36).fill(mouthY) },
    },
    layers: [],
  };
  const tune = { depth: 1, yawMax: 28, upMax: 22, downMax: 22, rollMax: 20, headTilt: 1 };
  const head = createHead3D(model, [], tune);
  const cfg = {
    version: 1, grid: G, qScale,
    framing: { S: 0.5, TX: -256, TY: 45 }, headBox: [148, 20, 220], waistFade: [720, 910],
    axisScale: { yawDeg: 28, pitchDeg: 22, rollDeg: 20, bodyYawDeg: 16, bodyLeanDeg: 10 },
    headBaseB64: make5x5((hy, hx) => [-hy * 8, -hx * 9]),
    headFgB64: make5x5((hy, hx) => [-hy * 8, -hx * 9]),
    rollBaseB64: make9(), rollFgB64: make9(), bodyB64: make5x5(() => [0, 0]),
  };
  const rig = createNeuralRig(cfg, head, model);
  const w0 = [0, 0], out = [0, 0];

  rig.update(0, 0, 0, 0, 0);
  for (const [x, y] of [[HX, noseY], [HX - 40, eyeY], [HX + 40, eyeY], [HX, Y0 + 48]]) {
    rig.headToWorld(x, y, w0);
    rig.mapHeadBase(x, y, out);
    assert.ok(Math.hypot(out[0] - w0[0], out[1] - w0[1]) < 1e-6, '0-deg base identity');
    rig.mapHead('fg', x, y, out);
    assert.ok(Math.hypot(out[0] - w0[0], out[1] - w0[1]) < 1e-6, '0-deg fg identity');
  }

  rig.update(26, 0, 0, 0, 0);
  const dxOf = (x, y, opt = null) => {
    rig.headToWorld(x, y, w0);
    if (opt) rig.makeGroup(x, y, opt).apply(x, y, out);
    else rig.mapHeadBase(x, y, out);
    return out[0] - w0[0];
  };
  const foreDx = dxOf(HX, Y0 + 0.24 * FH);
  const eyeLDx = dxOf(HX - 40, eyeY, { isEye: true });
  const eyeRDx = dxOf(HX + 40, eyeY, { isEye: true });
  const eyeAvgDx = 0.5 * (eyeLDx + eyeRDx);
  const noseDx = dxOf(HX, noseY, { isNose: true });
  const chinDx = dxOf(HX, chinY);
  assert.ok(noseDx > eyeAvgDx && eyeAvgDx > foreDx && foreDx >= chinDx - 0.1,
    `3D order nose(${noseDx.toFixed(2)}) > eyeAvg(${eyeAvgDx.toFixed(2)}) > fore(${foreDx.toFixed(2)}) >= chin(${chinDx.toFixed(2)})`);
  assert.ok(eyeLDx - eyeRDx > 2.5, `positive inter-eye foreshortening: ${(eyeLDx - eyeRDx).toFixed(2)}`);

  const eyeG = rig.makeGroup(HX - 40, eyeY, { isEye: true });
  const mouthG = rig.makeGroup(HX, mouthY, { mouthPitch: 18 });
  const a = [0, 0], b = [0, 0];
  eyeG.apply(HX - 35, eyeY + 3, a); rig.mapHeadBase(HX - 35, eyeY + 3, b);
  assert.deepEqual(a, b, 'eye group co-varies 100% with face skin');
  mouthG.apply(HX + 10, mouthY + 2, a); rig.mapHeadBase(HX + 10, mouthY + 2, b);
  assert.deepEqual(a, b, 'mouth group co-varies 100% with face skin');

  const rawChin = [0, 0]; rig.headToWorld(HX, chinY, w0); rig.mapBase(w0[0], w0[1], rawChin); rig.mapHeadBase(HX, chinY, out);
  assert.ok(Math.hypot(out[0] - rawChin[0], out[1] - rawChin[1]) < 1e-4, '0 relief drift at chin/neck weld');
  const fgBrow = [0, 0], rawBrow = [0, 0], fgEar = [0, 0], rawEar = [0, 0];
  rig.headToWorld(HX, Y0 + 0.30 * FH, w0); rig.mapFg(w0[0], w0[1], rawBrow); rig.mapHead('fg', HX, Y0 + 0.30 * FH, fgBrow);
  assert.ok(fgBrow[0] - rawBrow[0] > 4, 'front bangs float +Z ahead of forehead');
  rig.headToWorld(HX + 1.05 * R0, eyeY, w0); rig.mapFg(w0[0], w0[1], rawEar); rig.mapHead('fg', HX + 1.05 * R0, eyeY, fgEar);
  assert.ok(Math.hypot(fgEar[0] - rawEar[0], fgEar[1] - rawEar[1]) < 1e-4, '0 fg relief drift at ears');

  for (const [yd, pd] of [[26, 0], [-20, 0], [20, 14], [20, -14]]) {
    rig.update(yd, pd, 0, 0, 0);
    let minDet = Infinity;
    const h = 4, p0 = [0, 0], px = [0, 0], py = [0, 0];
    for (let r = 0; r < 24; r++) {
      const yl = Y0 + r * (FH / 24);
      for (let c = 0; c < 24; c++) {
        const xl = HX - 1.05 * R0 + c * (2.1 * R0 / 24);
        rig.mapHeadBase(xl, yl, p0); rig.mapHeadBase(xl + h, yl, px); rig.mapHeadBase(xl, yl + h, py);
        const det = ((px[0] - p0[0]) * (py[1] - p0[1]) - (py[0] - p0[0]) * (px[1] - p0[1])) / (h * h);
        if (det < minDet) minDet = det;
      }
    }
    assert.ok(minDet >= 0.45, `dense face Jacobian >= 0.45 at (${yd},${pd}): ${minDet.toFixed(3)}`);
  }
});

test('neuralRig poseLimits contract: legacy fallback, bounds clamping, superellipse cornerPower, and live set/reset', () => {
  const G = 4, GG = G * G, qScale = 0.03125;
  const zeroGrid = (n) => Buffer.from(new Uint8Array(n * 2 * GG * 2)).toString('base64');
  const axisScale = { yawDeg: 28, pitchDeg: 22, rollDeg: 20, bodyYawDeg: 16, bodyLeanDeg: 10 };
  const model = {
    headRestRoll: -9,
    curves: {
      face: { R: Array(196).fill(85), RL: Array(20).fill(74), RR: Array(20).fill(97.5) },
      eyeR: { U: [204], L: [220] }, eyeL: { U: [204], L: [220] },
    },
    layers: [{ path: '頭/耳', y: 206, h: 52 }],
  };
  const baseCfg = {
    version: 1, grid: G, qScale,
    framing: { S: 0.5, TX: -256, TY: 45 }, headBox: [148, 20, 220], waistFade: [720, 910],
    axisScale,
    headBaseB64: zeroGrid(25), headFgB64: zeroGrid(25),
    rollBaseB64: zeroGrid(9), rollFgB64: zeroGrid(9), bodyB64: zeroGrid(25),
  };

  const legacyRig = createNeuralRig(baseCfg, null, model);
  const auto = deriveNeuralPoseLimits(model, axisScale);
  assert.equal(auto.cornerPower, 2);
  assert.deepEqual(legacyRig.getPoseLimits(), legacyRig.getAutoLimits());
  assert.equal(legacyRig.limits.yawMin, auto.yawMin);
  assert.equal(legacyRig.limits.yawMax, auto.yawMax);
  assert.equal(legacyRig.limits.cornerPower, 2);

  const customCfg = {
    ...baseCfg,
    poseLimits: { yawMin: -21.5, yawMax: 27, pitchMin: -17, pitchMax: 19.5, rollMin: -12, rollMax: 11, cornerPower: 4.5 },
  };
  const customRig = createNeuralRig(customCfg, null, model);
  assert.deepEqual(customRig.getPoseLimits(), customCfg.poseLimits);
  assert.equal(customRig.getAutoLimits().yawMin, auto.yawMin);
  assert.equal(customRig.getAutoLimits().cornerPower, 2);

  const badRig = createNeuralRig({
    ...baseCfg,
    poseLimits: { yawMin: -99, yawMax: 99, pitchMin: 8, pitchMax: -4, rollMin: -50, rollMax: 50, cornerPower: 99 },
  }, null, model);
  assert.deepEqual(badRig.getPoseLimits(), {
    yawMin: -28, yawMax: 28, pitchMin: 0, pitchMax: 0, rollMin: -20, rollMax: 20, cornerPower: 8,
  });
  const lowCp = sanitizeNeuralPoseLimits({ yawMin: 5, yawMax: -5, cornerPower: 1.1 }, auto, axisScale);
  assert.equal(lowCp.yawMin, 0);
  assert.equal(lowCp.yawMax, 0);
  assert.equal(lowCp.cornerPower, 2);

  const boxLim = { restRollDeg: 0, yawMin: -20, yawMax: 26, pitchMin: -15, pitchMax: 18, rollMin: -9, rollMax: 9, cornerPower: 2 };
  const p2 = clampNeuralPose(boxLim, 26, -15, 0, 2);
  const p4 = clampNeuralPose(boxLim, 26, -15, 0, 4);
  const p6 = clampNeuralPose(boxLim, 26, -15, 0, 6);
  const p8 = clampNeuralPose(boxLim, 26, -15, 0, 8);
  assert.ok(Math.abs(p2.yaw - 26 / Math.SQRT2) < 1e-6 && Math.abs(p2.pitch - (-15 / Math.SQRT2)) < 1e-6);
  assert.ok(p2.yaw < p4.yaw && p4.yaw < p6.yaw && p6.yaw < p8.yaw && p8.yaw <= 26);
  assert.ok(p2.pitch > p4.pitch && p4.pitch > p6.pitch && p6.pitch > p8.pitch && p8.pitch >= -15);
  assert.ok(Math.abs(p6.yaw - 26 * Math.pow(2, -1 / 6)) < 1e-6);
  assert.deepEqual(clampNeuralPose(boxLim, 26, 0, 0, 6), { yaw: 26, pitch: 0, roll: 0 });
  assert.deepEqual(clampNeuralPose(boxLim, 0, -15, 0, 6), { yaw: 0, pitch: -15, roll: 0 });

  const limRef = customRig.limits;
  const updated = customRig.setPoseLimits({ yawMax: 14, cornerPower: 6 });
  assert.equal(customRig.limits, limRef, 'limits object updates in place');
  assert.equal(updated.yawMax, 14);
  assert.equal(updated.yawMin, -21.5);
  assert.equal(updated.cornerPower, 6);
  customRig.stepPose({ yaw: 25, pitch: 0, roll: 0 }, null, 0);
  assert.ok(customRig.lastPose.yaw <= 14 + 1e-6);

  const restored = customRig.resetPoseLimits();
  assert.deepEqual(restored, customRig.getAutoLimits());
  assert.equal(customRig.limits.cornerPower, 2);

  const plDoc = JSON.parse(formatPoseLimitsJson({
    baseYawDeg: -7.8, restRollDeg: -9,
    yawMin: -16.200001, yawMax: 26, pitchMin: -15, pitchMax: 21, rollMin: -4.98, rollMax: 9, cornerPower: 3.6,
  }));
  assert.deepEqual(Object.keys(plDoc), ['poseLimits']);
  assert.deepEqual(plDoc.poseLimits, {
    yawMin: -16.2, yawMax: 26, pitchMin: -15, pitchMax: 21, rollMin: -4.98, rollMax: 9, cornerPower: 3.6,
  });
});
