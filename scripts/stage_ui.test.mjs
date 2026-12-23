import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

import {
  ADV_EXPRS, ADV_VOWELS, parseSlowMo, createAdvState, buildObsUrl, validateLocalK2DBytes,
} from '../stage/modules/advanced_panel.js';
import { usesWindowLight, stageLook, resolveStyle, resolveHairShader, resolveLanternTrack, resolveCharScenes } from '../stage/modules/relight_studio.js';
import { createBust } from '../stage/k2d/engine.js';
import {
  validGuide, fitsModel, loadExpressionGuide, createPaintedExpression,
} from '../stage/k2d/painted_expression.js';
import { RELIGHT_POST_WGSL, relightPostWgsl } from '../stage/k2d/wgsl_relight.js';
import { MATERIALS_WGSL } from '../stage/k2d/wgsl_materials.js';
import { BLOOM_WGSL } from '../stage/k2d/wgsl_bloom.js';
import { bindK2D2Ornaments } from '../stage/k2d/ornament_volume.js';
import { checkSignedAreaFloat32, createSkeletonSolver } from '../stage/k2d/skeleton.js';
import { createBodyMotion } from '../stage/k2d/body_motion.js';
import { validIR, runtimeIR, resolveTextileKind } from '../stage/k2d/layer_ir.js';
import { GBUF_WGSL } from '../stage/k2d/wgsl_gbuffer.js';
import { isMobileTier, mobileDprConfig, mobileGridDims, sampleBindingGrid } from '../stage/k2d/mobile_tier.js';
import { decodeFaceDepthGrid, sampleFaceDepth, buildAnalyticalFaceDepth, resolveFaceDepth } from '../stage/k2d/face_depth.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';

function framed(header, payload = [], magic = 'K2D2') {
  const meta = Buffer.from(header);
  const data = Buffer.concat([Buffer.from(magic), Buffer.alloc(4), meta, Buffer.from(payload)]);
  data.writeUInt32LE(meta.length, 4);
  return data;
}

test('parseSlowMo and createAdvState interpret slow-mo and URL toggles safely', () => {
  assert.equal(parseSlowMo(new URLSearchParams('')), 1);
  assert.equal(parseSlowMo(new URLSearchParams('slow=1')), 0.25);
  assert.equal(parseSlowMo(new URLSearchParams('speed=0.25')), 0.25);
  assert.equal(parseSlowMo(new URLSearchParams('speed=0.5')), 0.5);
  assert.equal(parseSlowMo(new URLSearchParams('speed=0.01')), 0.1);
  assert.equal(parseSlowMo(new URLSearchParams('speed=0')), 1);
  assert.equal(parseSlowMo(new URLSearchParams('speed=2')), 1);
  assert.equal(parseSlowMo(new URLSearchParams('speed=abc')), 1);

  const def = createAdvState(new URLSearchParams(''));
  assert.equal(def.expr, '通常');
  assert.equal(def.vowel, null);
  assert.equal(def.speed, 1);
  assert.equal(def.idle, true);
  assert.equal(def.lean, true);
  assert.equal(def.showHair, true);
  assert.deepEqual(def.pose, {});

  const qs = createAdvState(new URLSearchParams('slow=1&idle=0&hair=0'));
  assert.equal(qs.speed, 0.25);
  assert.equal(qs.idle, false);
  assert.equal(qs.showHair, false);
});

test('buildObsUrl emits clean transparent embed URL without transient params', () => {
  const u1 = buildObsUrl('https://live2d-forge.pages.dev/stage/?advanced=1&slow=1#frag', 'zh', 'oc_celeste', 'oc_celeste');
  assert.equal(u1, 'https://live2d-forge.pages.dev/stage/?embed=1&scene=none&overlay=0&lang=zh');

  const u2 = buildObsUrl('http://127.0.0.1:19511/stage/?half=1170', 'en', 'oc_other', 'oc_celeste');
  assert.equal(u2, 'http://127.0.0.1:19511/stage/?embed=1&scene=none&overlay=0&lang=en&char=oc_other');

  const u3 = buildObsUrl('http://127.0.0.1:19511/stage/', 'zh', 'local', 'oc_celeste');
  assert.equal(u3, 'http://127.0.0.1:19511/stage/?embed=1&scene=none&overlay=0&lang=zh');
});

test('ADV_EXPRS and ADV_VOWELS expose audited expressions and 5 AIUEO vowels', () => {
  const ids = ADV_EXPRS.map((e) => e.id);
  assert.equal(ids[0], '通常');
  assert.ok(ids.includes('ウインク'));
  assert.ok(!ids.includes('にやり'), 'half-lid artifact expression must stay excluded');
  assert.equal(new Set(ids).size, ids.length);
  assert.deepEqual(ADV_VOWELS, ['A', 'I', 'U', 'E', 'O']);
});

test('validateLocalK2DBytes accepts valid K2D1/K2D2 headers and rejects corrupt files', async () => {
  await assert.rejects(() => validateLocalK2DBytes(new Uint8Array(0)), /Empty or truncated/);
  await assert.rejects(() => validateLocalK2DBytes(new TextEncoder().encode('not-a-k2d-bundle')), /Not a valid K2D1\/K2D2/);
  await assert.rejects(() => validateLocalK2DBytes(framed('{bad json', [], 'K2D2')));

  const k1 = framed(JSON.stringify({ size: [512, 512], layers: [] }), [], 'K2D1');
  const parsed1 = await validateLocalK2DBytes(k1);
  assert.deepEqual(parsed1.model.size, [512, 512]);

  const joint = (id, parent, x, y, dx, dy) => ({ id, parent, rest: [x / 400, y / 400], local: [dx / 400, dy / 400, 0] });
  const skeleton = {
    version: 1, canvas: { w: 400, h: 400 },
    bones: [
      joint('pelvis', null, 100, 100, 100, 100), joint('knee', 'pelvis', 200, 100, 100, 0),
      joint('foot', 'knee', 300, 100, 100, 0), joint('toe', 'foot', 310, 100, 10, 0),
      joint('chest', 'pelvis', 100, 60, 0, -40), joint('neck', 'chest', 100, 40, 0, -20),
    ],
    chains: [{ id: 'leg', root: 'pelvis', mid: 'knee', end: 'foot', sigma: 1, foldPole: [0, -1] }],
    contacts: [], slices: ['a'], drawOrder: ['a'],
    bindings: [{ id: 'b', slice: 'a', grid: { nx: 1, ny: 1 }, palette: ['pelvis'], weights: { id: 'w', off: 1, len: 32 } }],
  };
  const payload = Uint8Array.from({ length: 33 }, (_, i) => (i % 8 === 5 ? 255 : 0));
  const k2 = framed(JSON.stringify({
    magic: 'K2D2', skeleton,
    layers: [{ id: 0, slice: 'a', name: 'panel', x: 0, y: 0, w: 10, h: 10, off: 0, len: 1 }],
    payloadSize: payload.length,
  }), payload, 'K2D2');
  const parsed2 = await validateLocalK2DBytes(k2);
  assert.equal(parsed2.version, 2);
  assert.equal(parsed2.layers.length, 1);
});

test('relight_studio optics helpers gate window light and hair shader cleanly', () => {
  assert.equal(resolveStyle('acrylic'), 'acrylic');
  assert.equal(resolveStyle('unknown'), 'off');
  assert.equal(resolveHairShader('oc_celeste', 'silk'), 'silk');
  assert.equal(resolveHairShader('oc_celeste', 'bad'), 'matte');
  assert.deepEqual(stageLook(new URLSearchParams('style=cel&optics=classic')), { style: 'cel', optics: 'classic' });
  const fx = { style: 'off', optics: 'studio', enabled: true, windowLight: true };
  assert.equal(usesWindowLight('conservatory', 'golden', fx), true);
  assert.equal(usesWindowLight('conservatory', 'golden', { ...fx, windowLight: false }), false);
  assert.equal(usesWindowLight('none', 'golden', fx), false);
});

test('resolveLanternTrack ignores resting idle lantern and warm gold shaders avoid cold chrome collapse', () => {
  const resting = { active: true, ptrInside: false, x: 0.5, y: 0.45 };
  const inside = { active: true, ptrInside: true, x: 0.4, y: 0.3 };
  const ext = { active: true, x: 0.5, y: 0.45 };
  assert.equal(resolveLanternTrack(resting, ext, false), null);
  assert.equal(resolveLanternTrack(resting, ext, true), null);
  assert.equal(resolveLanternTrack(inside, ext, false), null);
  assert.equal(resolveLanternTrack(inside, ext, true), inside);
  assert.equal(resolveLanternTrack({ active: false, ptrInside: false }, ext, false), ext);
  assert.equal(resolveLanternTrack(null, ext, false), ext);
  assert.equal(resolveLanternTrack(null, { active: false }, false), null);

  assert.match(RELIGHT_POST_WGSL, /let warmth = clamp\(\(tint\.r - tint\.b\) \* 1\.8, 0\.0, 1\.0\);/);
  assert.match(RELIGHT_POST_WGSL, /let cool = \(1\.0 - smoothstep\(0\.04, 0\.24, warmth\)\)/);
  assert.match(RELIGHT_POST_WGSL, /diffuse \* 0\.62/);
  assert.match(RELIGHT_POST_WGSL, /starEmit = 1\.65 \* polish/);
  assert.match(MATERIALS_WGSL, /0\.165 \* 0\.165/);
  assert.match(BLOOM_WGSL, /for \(var i = 1; i <= 10; i\+\+\)/);
  assert.match(BLOOM_WGSL, /bloom \+= star \* 0\.16;/);
});

test('expression guide rejects coordinate mismatch and matches tracked oc_celeste assets', async () => {
  const guide = JSON.parse(fs.readFileSync(new URL('../stage/expressions/oc_celeste.json', import.meta.url), 'utf8'));
  const png = fs.readFileSync(new URL('../stage/expressions/oc_celeste.png', import.meta.url));
  const manifest = JSON.parse(fs.readFileSync(new URL('../stage/manifest.json', import.meta.url), 'utf8'));
  assert.equal(validGuide(guide), true);
  assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
  assert.equal(png.readUInt32BE(16), guide.cheek.w);
  assert.equal(png.readUInt32BE(20), guide.cheek.h);
  assert.equal(manifest.find((e) => e.id === 'oc_celeste')?.expressionGuide, './expressions/oc_celeste.json?v=2');

  const eyeCurve = (u, l, c, n = 9) => ({
    U: Array.from({ length: n }, () => u),
    L: Array.from({ length: n }, () => l),
    C: Array.from({ length: n }, (_, i) => c[Math.round((i / (n - 1)) * 4)]),
  });
  const fullModel = {
    name: 'oc_celeste', paintedBlink: true, p2lMouth: true,
    layers: [{ name: '輪郭ベース', path: '頭/顔/輪郭', x: 957, y: 70, w: 184, h: 236 }],
    curves: {
      eyeR: eyeCurve(202, 220, [213.0, 214.3, 214.6, 214.0, 212.3]),
      eyeL: eyeCurve(202, 221, [211.5, 214.7, 216.0, 215.7, 213.6]),
    },
  };
  const oldHalfModel = {
    name: 'oc_celeste', paintedBlink: true, p2lMouth: true,
    layers: [{ name: '輪郭ベース', path: '頭/顔/輪郭', x: 903, y: 111, w: 338, h: 435 }],
    curves: {
      eyeR: eyeCurve(362, 390, [380.8, 383.1, 383.4, 381.9, 380.3]),
      eyeL: eyeCurve(361, 390, [376.5, 381.1, 382.9, 381.6, 377.5]),
    },
  };
  const oldHalfGuide = { ...guide, cheek: { x: 890, y: 390, w: 300, h: 86 }, closed: [382, 380, 377, 377, 382] };

  assert.equal(fitsModel(guide, fullModel), true);
  assert.equal(fitsModel(oldHalfGuide, fullModel), false);
  assert.equal(fitsModel(guide, oldHalfModel), false);
  assert.equal(fitsModel(oldHalfGuide, oldHalfModel), true);
  assert.equal(fitsModel({ ...guide, cheek: { x: 890, y: 390, w: 300, h: 86 } }, fullModel), false);

  const origFetch = globalThis.fetch;
  const origWarn = console.warn;
  const warns = [];
  console.warn = (...args) => warns.push(args.join(' '));
  globalThis.fetch = async (url) => ({ ok: true, url: String(url), json: async () => oldHalfGuide });
  try {
    const res = await loadExpressionGuide('https://example.test/stage/expressions/oc_celeste.json?v=1', fullModel);
    assert.equal(res, null);
    assert.ok(warns.some((w) => w.includes('mismatch')));
  } finally {
    globalThis.fetch = origFetch;
    console.warn = origWarn;
  }

  const mkEye = (key, c) => ({
    key, n: c.U.length, H: c.L[0] - c.U[0], xa: 974, visW: 35, cx: 995, cy: 210,
    U: Float32Array.from(c.U), L: Float32Array.from(c.L), Cc: Float32Array.from(c.C),
  });
  const eyesSafe = { R: mkEye('R', fullModel.curves.eyeR), L: mkEye('L', fullModel.curves.eyeL) };
  const badExpr = createPaintedExpression({ ...guide, closed: [382, 380, 377, 377, 382] }, eyesSafe);
  const face = { eyeR: 1, eyeL: 1, eyeSmile: 0, cheek: 0, browY: 0, browAngle: 0, browForm: 0, gazeX: 0, gazeY: 0, mouthOpen: 0, mouthForm: 0 };
  badExpr.step(0.5, { mood: 'smile', weight: 1 }, null, { ...face }, 1, {});
  assert.ok(Math.max(...Array.from(eyesSafe.R.closedShift, Math.abs)) <= 0.19 * 0.5 * eyesSafe.R.H + 1e-6);
  assert.ok(Math.max(...Array.from(eyesSafe.L.closedShift, Math.abs)) <= 0.19 * 0.5 * eyesSafe.L.H + 1e-6);

  const eyesGood = { R: mkEye('R', fullModel.curves.eyeR), L: mkEye('L', fullModel.curves.eyeL) };
  const goodExpr = createPaintedExpression(guide, eyesGood);
  goodExpr.step(0.5, { mood: 'smile', weight: 1 }, null, { ...face }, 1, {});
  assert.ok(Math.max(...Array.from(eyesGood.R.closedShift, Math.abs)) <= 1.0);
  assert.ok(Math.max(...Array.from(eyesGood.L.closedShift, Math.abs)) <= 1.0);
});

function makeK2D2Part({ slice, x, y, w, h, nx = 4, ny = 6, mode = 'fitted', frame = 'body', parent = null, anchor, domain = 'fabric', role = 0, rigidity = 0.15, weight = 0.4, dressHem = false }) {
  const n = (nx + 1) * (ny + 1);
  const rest = new Float64Array(n * 2), pos = new Float32Array(n * 2), idx = new Uint16Array(nx * ny * 6);
  for (let j = 0, k = 0, t = 0; j <= ny; j++) {
    for (let i = 0; i <= nx; i++, k++) {
      const px = x + w * i / nx, py = y + h * j / ny;
      rest[2 * k] = pos[2 * k] = px;
      rest[2 * k + 1] = pos[2 * k + 1] = py;
      if (i < nx && j < ny) { idx.set([k, k + 1, k + nx + 1, k + 1, k + nx + 2, k + nx + 1], t); t += 6; }
    }
  }
  const attach = { frame, mode, ...(parent ? { parent } : {}), ...(anchor ? { anchor } : {}) };
  const ir = { authored: true, domain, role, rigidity, weight, attach };
  const L = { slice, name: slice, x, y, w, h, hidden: false, dressHem, runtime: ir };
  return { L, ir, binding: { slice }, clothRole: role, mesh: { rest, pos, idx, n, columns: nx + 1 } };
}

function shiftMesh(part, dx, dy) {
  const { rest, pos } = part.mesh;
  for (let i = 0; i < pos.length; i += 2) { pos[i] = rest[i] + dx; pos[i + 1] = rest[i + 1] + dy; }
}

test('bindK2D2Ornaments classifies declaratively by IR/geometry and topologically orders chains', () => {
  const body = makeK2D2Part({ slice: 's0', x: 800, y: 400, w: 400, h: 600, mode: 'fitted' });
  const bow = makeK2D2Part({ slice: 's1', x: 960, y: 600, w: 120, h: 180, mode: 'free', parent: 's0', anchor: [1020 / 2048, 630 / 2048], rigidity: 0.08, weight: 0.22 });
  const tasselOnBow = makeK2D2Part({ slice: 's2', x: 1000, y: 740, w: 48, h: 160, mode: 'hinged', role: 1, parent: 's1', anchor: [1024 / 2048, 750 / 2048], rigidity: 0.1, weight: 0.44 });
  const pend = makeK2D2Part({ slice: 's3', x: 1060, y: 760, w: 160, h: 150, mode: 'hinged', role: 0, parent: 's0', anchor: [1140 / 2048, 740 / 2048], rigidity: 0.2, weight: 0.72 });
  const skirt = makeK2D2Part({ slice: 's4', x: 750, y: 700, w: 500, h: 600, mode: 'free', parent: 's0', dressHem: true });
  const fitted = makeK2D2Part({ slice: 's5', x: 920, y: 500, w: 100, h: 80, mode: 'fitted', parent: 's0' });
  const rigid = makeK2D2Part({ slice: 's6', x: 950, y: 500, w: 40, h: 40, mode: 'rigid', parent: 's0', anchor: [970 / 2048, 520 / 2048], rigidity: 0.98 });
  const head = makeK2D2Part({ slice: 's7', x: 950, y: 150, w: 40, h: 80, mode: 'free', frame: 'head', parent: 's0', anchor: [970 / 2048, 160 / 2048] });

  // Place child before parent in input to verify topological sorting.
  const ordered = bindK2D2Ornaments([tasselOnBow, body, bow, pend, skirt, fitted, rigid, head], [2048, 2048]);
  assert.ok(bow.constraint && tasselOnBow.constraint && pend.constraint);
  assert.equal(bow.clothRole, 0);
  assert.equal(tasselOnBow.clothRole, 0);
  assert.equal(pend.clothRole, 0);
  assert.equal(skirt.constraint, undefined);
  assert.equal(fitted.constraint, undefined);
  assert.equal(rigid.constraint, undefined);
  assert.equal(head.constraint, undefined);
  assert.ok(ordered.indexOf(body) < ordered.indexOf(bow));
  assert.ok(ordered.indexOf(bow) < ordered.indexOf(tasselOnBow));
  assert.ok(ordered.indexOf(body) < ordered.indexOf(pend));
});

test('bindK2D2Ornaments keeps shared-anchor composite layers at 0.00 px relative drift', () => {
  const cuff = makeK2D2Part({ slice: 's_cuff', x: 1200, y: 700, w: 200, h: 240, mode: 'rigid', frame: 'arm_r' });
  const anc = [1300 / 2048, 860 / 2048];
  const bag = makeK2D2Part({ slice: 's_bag', x: 1210, y: 980, w: 180, h: 150, mode: 'hinged', frame: 'arm_r', parent: 's_cuff', anchor: anc, domain: 'fabric', role: 0, rigidity: 0.18, weight: 0.72 });
  const strap = makeK2D2Part({ slice: 's_strap', x: 1235, y: 850, w: 130, h: 290, mode: 'hinged', frame: 'arm_r', parent: 's_cuff', anchor: anc, domain: 'metal', role: 0, rigidity: 0.9, weight: 0.95 });
  const gem = makeK2D2Part({ slice: 's_gem', x: 1288, y: 970, w: 24, h: 20, mode: 'hinged', frame: 'arm_r', parent: 's_cuff', anchor: anc, domain: 'dielectric', role: 0, rigidity: 0.95, weight: 0.85 });

  const tAnc = [1250 / 2048, 760 / 2048];
  const tFab = makeK2D2Part({ slice: 's_tf', x: 1225, y: 755, w: 50, h: 190, mode: 'hinged', role: 1, parent: 's_cuff', anchor: tAnc, domain: 'fabric', rigidity: 0.1, weight: 0.4 });
  const tMet = makeK2D2Part({ slice: 's_tm', x: 1225, y: 755, w: 50, h: 190, mode: 'hinged', role: 1, parent: 's_cuff', anchor: tAnc, domain: 'metal', rigidity: 0.85, weight: 0.8 });

  const ordered = bindK2D2Ornaments([cuff, bag, strap, gem, tFab, tMet], [2048, 2048]);
  const dBagStrap0 = Math.hypot(bag.mesh.rest[0] - strap.mesh.rest[0], bag.mesh.rest[1] - strap.mesh.rest[1]);
  const dBagGem0 = Math.hypot(bag.mesh.rest[0] - gem.mesh.rest[0], bag.mesh.rest[1] - gem.mesh.rest[1]);

  let maxSwing = 0, maxPendDrift = 0, maxTasselDrift = 0;
  for (let f = 0; f < 90; f++) {
    const t = f / 60;
    const dx = 95 * Math.sin(t * 7), dy = 35 * Math.cos(t * 5);
    const wind = [8 * Math.sin(t * 4), 2 * Math.cos(t * 3)];
    shiftMesh(cuff, dx, dy);
    for (const p of ordered) {
      if (p !== cuff) shiftMesh(p, dx, dy);
      p.constraint?.(1 / 60, 1, wind);
      assert.equal(checkSignedAreaFloat32(p.mesh.rest, p.mesh.pos, p.mesh.idx, 1), true);
    }
    const swing = Math.abs((bag.mesh.pos[bag.mesh.pos.length - 2] - bag.mesh.rest[bag.mesh.rest.length - 2]) - dx);
    if (swing > maxSwing) maxSwing = swing;
    maxPendDrift = Math.max(
      maxPendDrift,
      Math.abs(Math.hypot(bag.mesh.pos[0] - strap.mesh.pos[0], bag.mesh.pos[1] - strap.mesh.pos[1]) - dBagStrap0),
      Math.abs(Math.hypot(bag.mesh.pos[0] - gem.mesh.pos[0], bag.mesh.pos[1] - gem.mesh.pos[1]) - dBagGem0),
    );
    for (let i = 0; i < tFab.mesh.pos.length; i += 2) {
      maxTasselDrift = Math.max(maxTasselDrift, Math.hypot(tFab.mesh.pos[i] - tMet.mesh.pos[i], tFab.mesh.pos[i + 1] - tMet.mesh.pos[i + 1]));
    }
  }
  assert.ok(maxSwing > 6, `expected active pendulum swing, got ${maxSwing}`);
  assert.ok(maxPendDrift < 1e-3, `expected 0.00 px pendulum relative drift, got ${maxPendDrift}`);
  assert.ok(maxTasselDrift < 1e-4, `expected 0.00 px tassel relative drift, got ${maxTasselDrift}`);
});

test('bindK2D2Ornaments stays bounded with zero triangle inversion under extreme force and breaks cycles', () => {
  const parent = makeK2D2Part({ slice: 'p', x: 700, y: 400, w: 500, h: 600, mode: 'fitted' });
  const wideTassel = makeK2D2Part({ slice: 'wt', x: 860, y: 600, w: 120, h: 140, nx: 6, ny: 8, mode: 'hinged', role: 1, parent: 'p', anchor: [920 / 2048, 604 / 2048], rigidity: 0.05, weight: 0.2 });
  const tallBow = makeK2D2Part({ slice: 'tb', x: 880, y: 580, w: 90, h: 240, nx: 6, ny: 12, mode: 'free', role: 0, parent: 'p', anchor: [925 / 2048, 610 / 2048], rigidity: 0.05, weight: 0.18 });
  const cycA = makeK2D2Part({ slice: 'ca', x: 800, y: 500, w: 60, h: 80, mode: 'free', parent: 'cb', anchor: [830 / 2048, 520 / 2048] });
  const cycB = makeK2D2Part({ slice: 'cb', x: 800, y: 500, w: 60, h: 80, mode: 'free', parent: 'ca', anchor: [830 / 2048, 520 / 2048] });

  const ordered = bindK2D2Ornaments([parent, wideTassel, tallBow, cycA, cycB], [2048, 2048]);
  assert.equal(cycA.constraint, undefined);
  assert.equal(cycB.constraint, undefined);

  for (let f = 0; f < 120; f++) {
    const dx = (f % 2 === 0 ? 1 : -1) * 240, dy = (f % 3 === 0 ? -160 : 140);
    const wind = [f < 60 ? 60 : -60, f % 2 === 0 ? 35 : -35];
    shiftMesh(parent, dx, dy);
    for (const p of ordered) {
      if (p !== parent) shiftMesh(p, dx, dy);
      p.constraint?.(1 / 60, 1, wind);
      assert.equal(checkSignedAreaFloat32(p.mesh.rest, p.mesh.pos, p.mesh.idx, 1), true, `inverted ${p.L.slice} at frame ${f}`);
      for (let i = 0; i < p.mesh.pos.length; i++) {
        assert.ok(Number.isFinite(p.mesh.pos[i]) && Math.abs(p.mesh.pos[i] - p.mesh.rest[i]) < 900);
      }
    }
  }
  wideTassel.constraint.reset();
  tallBow.constraint.reset();
  shiftMesh(parent, 0, 0);
  shiftMesh(wideTassel, 0, 0);
  shiftMesh(tallBow, 0, 0);
  wideTassel.constraint(1 / 60, 1, [0, 0]);
  tallBow.constraint(1 / 60, 1, [0, 0]);
  for (let i = 0; i < wideTassel.mesh.pos.length; i++) {
    assert.ok(Math.abs(wideTassel.mesh.pos[i] - wideTassel.mesh.rest[i]) < 1e-3);
  }
});

test('isMobileTier detects mobile/iPadOS UAs and honors explicit ?mobile query overrides', () => {
  const mac = { userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', maxTouchPoints: 0 };
  const ipadDesktop = { userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', maxTouchPoints: 5 };
  const iphone = { userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)', maxTouchPoints: 5 };
  const android = { userAgent: 'Mozilla/5.0 (Linux; Android 15; Pixel 9) Mobile', maxTouchPoints: 5 };

  assert.equal(isMobileTier(mac, ''), false);
  assert.equal(isMobileTier(ipadDesktop, ''), true);
  assert.equal(isMobileTier(iphone, ''), true);
  assert.equal(isMobileTier(android, ''), true);
  assert.equal(isMobileTier(mac, '?mobile=1'), true);
  assert.equal(isMobileTier(mac, '?mobile=true'), true);
  assert.equal(isMobileTier(iphone, '?mobile=0'), false);
  assert.equal(isMobileTier(ipadDesktop, '?mobile=false'), false);

  assert.deepEqual(mobileDprConfig(true), { cap: 1.5, floor: 1.0, step: 0.25, dropFps: 44 });
  assert.deepEqual(mobileDprConfig(false), { cap: 2, floor: 1.5, step: 0.5, dropFps: 42 });
});

test('mobileGridDims and sampleBindingGrid coarsen oversized K2D2 meshes without inversion or boundary drift', () => {
  assert.deepEqual(mobileGridDims(62, 82, false), { nx: 62, ny: 82, coarsen: false });
  assert.deepEqual(mobileGridDims(16, 20, true), { nx: 16, ny: 20, coarsen: false });
  assert.deepEqual(mobileGridDims(62, 82, true), { nx: 22, ny: 24, coarsen: true });

  const srcNx = 60, srcNy = 80, srcN = (srcNx + 1) * (srcNy + 1);
  const rawWeights = new Uint8Array(srcN * 8);
  for (let j = 0; j <= srcNy; j++) {
    for (let i = 0; i <= srcNx; i++) {
      const k = j * (srcNx + 1) + i;
      rawWeights[8 * k] = i & 3;
      rawWeights[8 * k + 4] = 200;
      rawWeights[8 * k + 1] = (j & 3);
      rawWeights[8 * k + 5] = 55;
    }
  }
  const L = { x: 100, y: 200, w: 600, h: 800 };
  const binding = { grid: { nx: srcNx, ny: srcNy } };
  const reg = [1, 0, 0, 0, 1, 0];

  const desk = sampleBindingGrid(L, binding, rawWeights, reg, false);
  assert.equal(desk.coarsen, false);
  assert.equal(desk.weights, rawWeights);
  assert.equal(desk.n, srcN);

  const mob = sampleBindingGrid(L, binding, rawWeights, reg, true);
  assert.equal(mob.coarsen, true);
  assert.equal(mob.nx, 22);
  assert.equal(mob.ny, 24);
  assert.equal(mob.n, 23 * 25);
  assert.equal(mob.rest[0], L.x);
  assert.equal(mob.rest[1], L.y);
  assert.equal(mob.rest[mob.rest.length - 2], L.x + L.w);
  assert.equal(mob.rest[mob.rest.length - 1], L.y + L.h);
  const pos = new Float32Array(mob.rest);
  assert.equal(checkSignedAreaFloat32(mob.rest, pos, mob.idx, 1), true);
  // Corner weights match exact source nodes (0,0) and (srcNx,srcNy).
  assert.equal(mob.weights[0], rawWeights[0]);
  assert.equal(mob.weights[4], rawWeights[4]);
  const lastMob = (mob.n - 1) * 8, lastSrc = (srcN - 1) * 8;
  assert.deepEqual(Array.from(mob.weights.subarray(lastMob, lastMob + 8)), Array.from(rawWeights.subarray(lastSrc, lastSrc + 8)));
});

test('relightPostWgsl preserves desktop shader and downsamples mobile relight taps cleanly', () => {
  const desk = relightPostWgsl(false);
  const mob = relightPostWgsl(true);
  assert.equal(desk, RELIGHT_POST_WGSL);
  assert.ok(desk.includes('var uTextile: texture_multisampled_2d<f32>;'));
  assert.ok(desk.includes('s <= 56'));
  assert.ok(desk.includes('i < 24'));
  assert.ok(desk.includes('k = k + 1'));

  assert.ok(mob.includes('var uTextile: texture_2d<f32>;'));
  assert.ok(!mob.includes('texture_multisampled_2d'));
  assert.ok(mob.includes('s <= 14'));
  assert.ok(!mob.includes('s <= 56'));
  assert.ok(mob.includes('i < 8'));
  assert.ok(!mob.includes('i < 24'));
  assert.ok(mob.includes('k = k + 2'));

  for (const wgsl of [desk, mob]) {
    assert.ok(wgsl.includes('limbusBand'));
    assert.ok(wgsl.includes('farBias'));
    assert.ok(wgsl.includes('r.cloth.z'));
    assert.ok(wgsl.includes('r.cloth.w'));
    assert.ok(wgsl.includes('smoothstep(0.56, 0.88, r2)'));
    assert.ok(!wgsl.includes('smoothstep(0.42, 0.64, dot(p, p))'));
    assert.ok(wgsl.includes('depthEyes && lowerTear > 0.04 && eyeGate > 0.0'));
  }
});

test('createBust scales proportionally for small cups and honors optional gain/damp without changing default large cups', () => {
  const drive = { active: true, off: false, userBody: 1, breath: 0, bounceY: 0, sway: 0, roll: 0, yaw: 0, pitch: 0, dragAccX: 0, limbDrive: { active: true, isJelly: true, tapW: 1, patW: 0, jellySqVel: 1.5, jellyBend: 0 } };
  const smallDefault = createBust({ size: [2048, 2048], bustCups: { r: [976, 530, 34, 34], l: [1076, 528, 32, 33] } });
  const smallFitted = createBust({ size: [2048, 2048], bustCups: { r: [976, 530, 34, 34], l: [1076, 528, 32, 33], gain: 0.42, damp: 1.65 } });
  const large = createBust({ size: [2048, 2048], bustCups: { r: [992, 533, 59, 68], l: [1125, 540, 53, 66] } });
  let peakSmall = 0, peakFitted = 0, peakLarge = 0;
  for (let i = 0; i < 60; i++) {
    smallDefault.step(1 / 60, drive);
    smallFitted.step(1 / 60, drive);
    large.step(1 / 60, drive);
    peakSmall = Math.max(peakSmall, Math.abs(smallDefault.ry));
    peakFitted = Math.max(peakFitted, Math.abs(smallFitted.ry));
    peakLarge = Math.max(peakLarge, Math.abs(large.ry));
  }
  assert.ok(peakSmall <= 33.5 * 0.24 + 1e-6, `small cup should not be floored up to 11px (got ${peakSmall})`);
  assert.ok(peakFitted <= 33.5 * 0.24 * 0.42 + 1e-6, `fitted gain=0.42 cap exceeded (got ${peakFitted})`);
  assert.ok(peakFitted < peakSmall * 0.5, `fitted garment should dampen bounce (fitted=${peakFitted}, default=${peakSmall})`);
  assert.ok(peakLarge > 11 && peakLarge <= 67 * 0.24 + 1e-6, `large cup default behavior preserved (got ${peakLarge})`);
});

test('resolveCharScenes preserves built-in defaults and supports declarative per-character scenes', () => {
  const def = resolveCharScenes({ id: 'oc_sample' });
  assert.equal(def.defaultScene, 'atelier');
  assert.equal(def.bar.length, 5);

  const custom = resolveCharScenes({
    id: 'demo_char',
    defaultScene: 'courtyard',
    sceneBar: ['courtyard', 'conservatory', 'missing_id'],
    scenes: [{ id: 'courtyard', zh: '庭院', en: 'Courtyard', mood: 'moon', sw: '#5577aa', url: './relight_maps/bg_c.webp', thumb: './relight_maps/t_c.webp' }],
  });
  assert.equal(custom.defaultScene, 'courtyard');
  assert.equal(custom.byId.get('courtyard').mood, 'moon');
  assert.deepEqual(custom.bar.map((s) => s.id), ['courtyard', 'conservatory']);
});

test('decodeFaceDepthGrid validates contract and roundtrips LE int16 bilinear samples', () => {
  const w = 16, h = 16, qScale = 0.000244140625;
  const raw = Buffer.alloc(w * h * 2);
  for (let iy = 0; iy < h; iy++) for (let ix = 0; ix < w; ix++) {
    const val = (ix / (w - 1)) * 0.6 + (iy / (h - 1)) * 0.2;
    raw.writeInt16LE(Math.round(val / qScale), (iy * w + ix) * 2);
  }
  const grid = { version: 1, w, h, bounds: [100, 50, 300, 350], zPivot: -0.38, qScale, source: 'geom', data: raw.toString('base64') };
  const fd = decodeFaceDepthGrid(grid);
  assert.ok(fd);
  assert.equal(fd.zPivot, -0.38);
  assert.ok(Math.abs(sampleFaceDepth(fd, 200, 200) - 0.4) < 1e-3);
  assert.ok(Math.abs(sampleFaceDepth(fd, 0, 0) - 0) < 1e-3);
  assert.ok(Math.abs(sampleFaceDepth(fd, 999, 999) - 0.8) < 1e-3);
  assert.equal(decodeFaceDepthGrid({ ...grid, version: 2 }), null);
  assert.equal(decodeFaceDepthGrid({ ...grid, zPivot: 0.1 }), null);
  assert.equal(decodeFaceDepthGrid({ ...grid, source: 'invalid' }), null);
  assert.equal(decodeFaceDepthGrid({ ...grid, data: 'AAAA' }), null);
});

test('createHead3D 9-axis faceDepthGrid + zPivot keeps rest identity, cervical pivot anchor, and zero flips across 3x3 extremes', () => {
  const R = Array.from({ length: 196 }, (_, i) => {
    const t = i / 195;
    return Math.max(18, 92 * Math.sin(Math.PI * Math.min(1, 0.14 + 0.86 * t)));
  });
  const baseModel = {
    size: [2048, 2048],
    head3dMode: 'true3d',
    noseSpec: { ax: 1030 },
    curves: {
      face: { cx: 1030, y0: 110, R, RL: R, RR: R, chinX: 1030 },
      eyeR: { xa: 974, xb: 1010, iris: [992, 210], U: Array(36).fill(201), L: Array(36).fill(219) },
      eyeL: { xa: 1050, xb: 1086, iris: [1068, 210], U: Array(36).fill(201), L: Array(36).fill(219) },
      browR: [992, 184], browL: [1068, 184],
      mouth: { xa: 1012, xb: 1048, Y: [266, 267, 266] },
    },
  };
  const analytic = buildAnalyticalFaceDepth(baseModel, { HX: 1030, FACE_TOP: 110, FACE_H: 196, CHIN_Y: 305, CHIN_X: 1030, R0: 92, S: 196 / 1056, eyeMidY: 210 });
  assert.ok(analytic);
  assert.ok(sampleFaceDepth(analytic, 1030, 238) > sampleFaceDepth(analytic, 992, 210) + 0.08, 'nose bridge/tip stands proud of eye socket');
  assert.ok(analytic.zPivot <= -0.30 && analytic.zPivot >= -0.50);

  const qScale = 0.000244140625;
  const raw = Buffer.alloc(analytic.w * analytic.h * 2);
  for (let iy = 0; iy < analytic.h; iy++) {
    const py = analytic.y0 + (analytic.y1 - analytic.y0) * iy / (analytic.h - 1);
    for (let ix = 0; ix < analytic.w; ix++) {
      const px = analytic.x0 + (analytic.x1 - analytic.x0) * ix / (analytic.w - 1);
      raw.writeInt16LE(Math.round(sampleFaceDepth(analytic, px, py) / qScale), (iy * analytic.w + ix) * 2);
    }
  }
  const gridModel = {
    ...baseModel,
    faceDepthGrid: { version: 1, w: analytic.w, h: analytic.h, bounds: [analytic.x0, analytic.y0, analytic.x1, analytic.y1], zPivot: -0.38, qScale, source: 'geom', data: raw.toString('base64') },
  };
  const tune = { yawMax: 20, upMax: 11, downMax: 14, rollMax: 11, depth: 0.92, headTilt: 0.8, bodyMove: 0 };
  const head = createHead3D(gridModel, [], tune);
  assert.equal(head.hasFaceDepth, true);
  assert.equal(head.faceDepthSource, 'geom');
  assert.equal(head.zPivot, -0.38);

  const env = head.getSafeEnvelope();
  assert.ok(env.cardinalDeg.right >= 18 && env.cardinalDeg.left <= -18, `expected >= ±18° yaw, got ${JSON.stringify(env.cardinalDeg)}`);
  assert.ok(env.cardinalDeg.up >= 10 && env.cardinalDeg.down <= -12.5, `expected +10°/-12.5° pitch, got ${JSON.stringify(env.cardinalDeg)}`);

  const out = [0, 0], out2 = [0, 0];
  head.updateHeadPose(0, 0, 0, false, 0, 1 / 60, { bodyX: 0, roll: 0 }, 0, { offset: [0, 0], angle: 0 });
  head.surfMap(head.SKIN, 1030, 238, out);
  assert.ok(Math.hypot(out[0] - 1030, out[1] - 238) < 1e-6, 'rest pose is exact identity');

  const noseG = head.makeGroup(1030, 238, 1.0 * head.R0, 0, 0, { isNose: true });
  const eyeRG = head.makeGroup(992, 210, 0.65 * head.R0, 0.55, 0.75 * head.R0, { isEye: true });
  const eyeLG = head.makeGroup(1068, 210, 0.65 * head.R0, 0.55, 0.75 * head.R0, { isEye: true });
  const zP = head.zPivot * head.R0 * tune.depth;
  const zAnchor = zP + 0.40 * (head.faceDepth3D(head.PIV[0], head.PIV[1]) - zP);
  for (const yawDeg of [-18, 0, 18]) {
    for (const pitchDeg of [-12.5, 0, 10]) {
      const yIn = yawDeg * 30 / tune.yawMax;
      const pIn = pitchDeg * 25 / (pitchDeg >= 0 ? tune.upMax : tune.downMax);
      head.updateHeadPose(yIn, pIn, 0, false, 0, 1 / 60, { bodyX: 0, roll: 0 }, 0, { offset: [0, 0], angle: 0 });
      head.project3DPoint(head.PIV[0], head.PIV[1], zAnchor, out);
      assert.ok(Math.hypot(out[0] - head.PIV[0], out[1] - head.PIV[1]) < 1e-5, `neck hinge anchored at (${yawDeg},${pitchDeg})`);
      noseG.update();
      noseG.apply(1030, 238, out);
      head.surfMap(head.SKIN, 1030, 238, out2);
      head.headPose(out2);
      assert.ok(Math.hypot(out[0] - out2[0], out[1] - out2[1]) < 0.14 * head.R0, 'nose stays bounded to face depth surface');
      const cols = 13, rows = 17, pts = [];
      for (let iy = 0; iy < rows; iy++) {
        const y = 110 + 196 * (0.12 + 0.78 * iy / (rows - 1));
        for (let ix = 0; ix < cols; ix++) {
          const x = 1030 + 92 * (-0.84 + 1.68 * ix / (cols - 1));
          const p = [0, 0];
          head.surfMap(head.SKIN, x, y, p);
          pts.push(p);
        }
      }
      for (let iy = 0; iy < rows - 1; iy++) for (let ix = 0; ix < cols - 1; ix++) {
        const p00 = pts[iy * cols + ix], p10 = pts[iy * cols + ix + 1], p01 = pts[(iy + 1) * cols + ix], p11 = pts[(iy + 1) * cols + ix + 1];
        const a1 = (p10[0] - p00[0]) * (p11[1] - p00[1]) - (p10[1] - p00[1]) * (p11[0] - p00[0]);
        const a2 = (p11[0] - p00[0]) * (p01[1] - p00[1]) - (p11[1] - p00[1]) * (p01[0] - p00[0]);
        assert.ok(a1 > 0 && a2 > 0, `face mesh flip at (${yawDeg},${pitchDeg}) cell (${ix},${iy})`);
      }
    }
  }

  // 5-layer volumetric parallax invariants (matching .moc3 direction ground truth)
  const sample5 = (yIn, pIn) => {
    head.updateHeadPose(yIn, pIn, 0, false, 0, 1 / 60, { bodyX: 0, roll: 0 }, 0, { offset: [0, 0], angle: 0 });
    noseG.update(); eyeRG.update(); eyeLG.update();
    const s = (sh, x, y) => { const p = [0, 0]; head.surfMap(sh, x, y, p); head.headPose(p); return p; };
    const ear = (x, y) => { const p = [0, 0]; head.earDeform(x, y, p); return p; };
    const noseP = [0, 0]; noseG.apply(1030, 238, noseP);
    return {
      bangs: s(head.SHELL.clumpFront, 1030, 185), nose: noseP, face: s(head.SKIN, 1030, 210),
      earR: ear(930, 224), earL: ear(1130, 224),
      backTop: s(head.SHELL.clumpBack, 1030, 96), backMid: s(head.SHELL.clumpBack, 1030, 210),
      eyeRsx: eyeRG.sx, eyeLsx: eyeLG.sx,
    };
  };
  const p0 = sample5(0, 0);
  for (const sgn of [-1, 1]) {
    const py = sample5(sgn * 28, 0);
    const fdx = py.face[0] - p0.face[0], ndx = py.nose[0] - p0.nose[0], bdx = py.bangs[0] - p0.bangs[0];
    const btDx = py.backTop[0] - p0.backTop[0], bmDx = py.backMid[0] - p0.backMid[0];
    assert.ok(fdx * sgn > 8, 'face moves along yaw');
    assert.ok(ndx * sgn > fdx * sgn * 1.15, 'nose leads face center on yaw');
    assert.ok(bdx * sgn > fdx * sgn * 1.05, 'front bangs float proud of face on yaw');
    assert.ok(btDx * fdx < 0 && bmDx * fdx < 0, 'back hair (top & mid) moves strictly opposite face on yaw');
    const farSx = sgn > 0 ? py.eyeLsx : py.eyeRsx, nearSx = sgn > 0 ? py.eyeRsx : py.eyeLsx;
    assert.ok(farSx < nearSx && farSx >= 0.72 && nearSx <= 1.16, `far/near eye perspective ratio (${farSx}/${nearSx})`);
  }
  for (const sgn of [-1, 1]) {
    const pp = sample5(0, sgn * 24);
    const fdy = pp.face[1] - p0.face[1];
    const erDy = pp.earR[1] - p0.earR[1], elDy = pp.earL[1] - p0.earL[1];
    const btDy = pp.backTop[1] - p0.backTop[1], bmDy = pp.backMid[1] - p0.backMid[1];
    assert.ok(Math.abs(fdy) > 5, 'face moves vertically on pitch');
    assert.ok(erDy * fdy < 0 && elDy * fdy < 0, 'both ears move strictly opposite face on pitch');
    assert.ok(btDy * fdy < 0 && bmDy * fdy < 0, 'back hair moves strictly opposite face on pitch');
  }
  assert.ok(RELIGHT_POST_WGSL.includes('hTurn > 1e-4') && RELIGHT_POST_WGSL.includes('chinShad'), 'relight shader rotates head normals with zero-angle guard and chin shadow');

  const legacy = createHead3D({ ...baseModel, head3dMode: undefined }, [], { ...tune, yawMax: 14, upMax: 9, downMax: 13 });
  assert.equal(legacy.hasFaceDepth, false);
  assert.equal(resolveFaceDepth({ head3dMode: undefined }, { HX: 1030, FACE_TOP: 110, FACE_H: 196, CHIN_Y: 305, CHIN_X: 1030, R0: 92, S: 196 / 1056, eyeMidY: 210 }), null);
});

test('createBodyMotion drives phased torso/arm cascade with SO(2) equivariance, 0/1/2-leg support, zero anchor error, and clean zero when off', () => {
  function makeRig(angleDeg = 0, legs = 2) {
    const rad = angleDeg * Math.PI / 180, ca = Math.cos(rad), sa = Math.sin(rad);
    const rot = (x, y) => [0.5 + (x - 0.5) * ca - (y - 0.5) * sa, 0.5 + (x - 0.5) * sa + (y - 0.5) * ca];
    const vec = (x, y) => [x * ca - y * sa, x * sa + y * ca];
    const bones = [
      { id: 'pelvis', parent: null, rest: rot(0.5, 0.50), local: [...rot(0.5, 0.50), 0] },
      { id: 'spine', parent: 'pelvis', rest: rot(0.5, 0.36), local: [...vec(0, -0.14), 0] },
      { id: 'chest', parent: 'spine', rest: rot(0.5, 0.24), local: [...vec(0, -0.12), 0] },
      { id: 'neck', parent: 'chest', rest: rot(0.5, 0.16), local: [...vec(0, -0.08), 0] },
      { id: 'head', parent: 'neck', rest: rot(0.5, 0.11), local: [...vec(0, -0.05), 0] },
      { id: 'shoulder_L', parent: 'chest', rest: rot(0.41, 0.24), local: [...vec(-0.09, 0), 0] },
      { id: 'elbow_L', parent: 'shoulder_L', rest: rot(0.39, 0.365), local: [...vec(-0.02, 0.125), 0] },
      { id: 'wrist_L', parent: 'elbow_L', rest: rot(0.37, 0.49), local: [...vec(-0.02, 0.125), 0] },
      { id: 'hand_L', parent: 'wrist_L', rest: rot(0.36, 0.53), local: [...vec(-0.01, 0.04), 0] },
      { id: 'shoulder_R', parent: 'chest', rest: rot(0.59, 0.24), local: [...vec(0.09, 0), 0] },
      { id: 'elbow_R', parent: 'shoulder_R', rest: rot(0.61, 0.365), local: [...vec(0.02, 0.125), 0] },
      { id: 'wrist_R', parent: 'elbow_R', rest: rot(0.63, 0.49), local: [...vec(0.02, 0.125), 0] },
      { id: 'hand_R', parent: 'wrist_R', rest: rot(0.64, 0.53), local: [...vec(0.01, 0.04), 0] },
    ];
    const chains = [
      { id: 'arm_L', root: 'shoulder_L', mid: 'elbow_L', end: 'wrist_L', foldPole: vec(-1, 0), sigma: 1, z0: 0.02 },
      { id: 'arm_R', root: 'shoulder_R', mid: 'elbow_R', end: 'wrist_R', foldPole: vec(-1, 0), sigma: 1, z0: 0.02 },
    ];
    const contacts = [];
    if (legs >= 1) {
      bones.push(
        { id: 'hip_L', parent: 'pelvis', rest: rot(0.45, 0.52), local: [...vec(-0.05, 0.02), 0] },
        { id: 'knee_L', parent: 'hip_L', rest: rot(0.46, 0.71), local: [...vec(0.01, 0.19), 0] },
        { id: 'foot_L', parent: 'knee_L', rest: rot(0.47, 0.90), local: [...vec(0.01, 0.19), 0] },
      );
      chains.push({ id: 'leg_L', root: 'hip_L', mid: 'knee_L', end: 'foot_L', foldPole: vec(-1, 0), sigma: 1, z0: 0.03 });
      contacts.push({ id: 'anchor_L', state: 'anchored', link: 'foot_L', local: [0, 0] });
    }
    if (legs >= 2) {
      bones.push(
        { id: 'hip_R', parent: 'pelvis', rest: rot(0.55, 0.52), local: [...vec(0.05, 0.02), 0] },
        { id: 'knee_R', parent: 'hip_R', rest: rot(0.54, 0.71), local: [...vec(-0.01, 0.19), 0] },
        { id: 'foot_R', parent: 'knee_R', rest: rot(0.53, 0.90), local: [...vec(-0.01, 0.19), 0] },
      );
      chains.push({ id: 'leg_R', root: 'hip_R', mid: 'knee_R', end: 'foot_R', foldPole: vec(-1, 0), sigma: 1, z0: 0.03 });
      contacts.push({ id: 'anchor_R', state: 'anchored', link: 'foot_R', local: [0, 0] });
    }
    return { version: 1, canvas: { w: 1000, h: 1000 }, axes: { u: vec(0, -1), s: vec(1, 0) }, bones, chains, contacts };
  }

  function runRig(angleDeg, legs) {
    const solver = createSkeletonSolver(makeRig(angleDeg, legs), { motion: { speed: 145, acceleration: 1300 } });
    const bm = createBodyMotion(solver.rig);
    let st, drive;
    for (let i = 0; i < 60; i++) {
      const t = i / 60;
      drive = bm.step(1 / 60, t * 1000, {
        idle: true, yaw: 20, pitch: -8, roll: 5, breath: Math.sin(t * 1.5),
        speaking: true, mouthOpen: 0.55, act: { activeBeat: 'curious_tilt', roll: 4 },
        limbDrive: { patW: 0, tapW: 0.3, tapSide: 1, voiceAmp: 0.5 }, userBody: 1, secondary: true,
      });
      st = solver.step(1 / 60, { breath: Math.sin(t * 1.5), w: drive.w, lean: drive.lean, armRad: drive.armRad });
      assert.equal(st.anchorError, 0);
    }
    return { solver, bm, st, drive };
  }

  const r0 = runRig(0, 2);
  const r37 = runRig(37, 2);
  const r90 = runRig(90, 2);
  assert.ok(Math.abs(r0.drive.w) > 0.2 && Math.abs(r0.drive.lean) > 0.01);
  assert.ok(Math.abs(r0.drive.armRad.shoulder_L) <= 0.06 && Math.abs(r0.drive.armRad.elbow_L) <= 0.055);
  assert.equal(r0.drive.armRad.wrist_L, 0);
  assert.equal(r0.drive.armRad.hand_R, 0);
  assert.ok(r0.drive.armRad.elbow_L !== r0.drive.armRad.elbow_R, 'L/R arms carry natural asymmetry');

  // Exact SO(2) rotation equivariance across 0°, 37°, 90°
  for (const [deg, rotRun] of [[37, r37], [90, r90]]) {
    assert.ok(Math.abs(rotRun.drive.w - r0.drive.w) < 1e-9);
    assert.ok(Math.abs(rotRun.drive.lean - r0.drive.lean) < 1e-9);
    for (const k of ['shoulder_L', 'shoulder_R', 'elbow_L', 'elbow_R', 'wrist_L', 'wrist_R', 'hand_L', 'hand_R']) {
      assert.ok(Math.abs(rotRun.drive.armRad[k] - r0.drive.armRad[k]) < 1e-9, `SO(2) armRad ${k} at ${deg}°`);
    }
    const rad = deg * Math.PI / 180, ca = Math.cos(rad), sa = Math.sin(rad);
    for (const id of ['chest', 'elbow_L', 'wrist_R', 'hand_L']) {
      const b0 = r0.st.bones.get(id), br = rotRun.st.bones.get(id);
      const dx0 = b0.p[0] - b0.rest[0], dy0 = b0.p[1] - b0.rest[1];
      const rx = dx0 * ca - dy0 * sa, ry = dx0 * sa + dy0 * ca;
      assert.ok(Math.hypot((br.p[0] - br.rest[0]) - rx, (br.p[1] - br.rest[1]) - ry) < 1e-3, `SO(2) bone ${id} at ${deg}°`);
    }
  }

  // 4s critical-damping convergence & zero-overshoot (< 5%) gate after impulse
  const convSolver = createSkeletonSolver(makeRig(0, 2), { motion: { speed: 145, acceleration: 1300 } });
  const convBm = createBodyMotion(convSolver.rig);
  let peakW = 0, peakSh = 0, peakEl = 0;
  let lastD = null;
  for (let i = 0; i < 60; i++) {
    lastD = convBm.step(1 / 60, i * 1000 / 60, {
      idle: false, yaw: 20, pitch: 8, roll: 5, breath: 1, speaking: true, mouthOpen: 0.85,
      limbDrive: { patW: 1, tapW: 1, tapSide: 1, voiceAmp: 0.9 }, userBody: 1, secondary: true,
    });
    convSolver.step(1 / 60, { breath: 1, w: lastD.w, lean: lastD.lean, armRad: lastD.armRad });
    peakW = Math.max(peakW, Math.abs(lastD.w));
    peakSh = Math.max(peakSh, Math.abs(lastD.armRad.shoulder_L), Math.abs(lastD.armRad.shoulder_R));
    peakEl = Math.max(peakEl, Math.abs(lastD.armRad.elbow_L), Math.abs(lastD.armRad.elbow_R));
  }
  const relW0 = lastD.w, relShL0 = lastD.armRad.shoulder_L, relShR0 = lastD.armRad.shoulder_R, relElL0 = lastD.armRad.elbow_L;
  let maxOverW = 0, maxOverSh = 0, maxOverEl = 0;
  for (let i = 0; i < 240; i++) {
    lastD = convBm.step(1 / 60, (60 + i) * 1000 / 60, {
      idle: false, yaw: 0, pitch: 0, roll: 0, breath: 0, speaking: false, mouthOpen: 0,
      limbDrive: { patW: 0, tapW: 0, voiceAmp: 0 }, userBody: 1, secondary: true,
    });
    const st = convSolver.step(1 / 60, { breath: 0, w: lastD.w, lean: lastD.lean, armRad: lastD.armRad });
    assert.equal(st.anchorError, 0);
    if (relW0 * lastD.w < 0) maxOverW = Math.max(maxOverW, Math.abs(lastD.w));
    if (relShL0 * lastD.armRad.shoulder_L < 0) maxOverSh = Math.max(maxOverSh, Math.abs(lastD.armRad.shoulder_L));
    if (relShR0 * lastD.armRad.shoulder_R < 0) maxOverSh = Math.max(maxOverSh, Math.abs(lastD.armRad.shoulder_R));
    if (relElL0 * lastD.armRad.elbow_L < 0) maxOverEl = Math.max(maxOverEl, Math.abs(lastD.armRad.elbow_L));
  }
  assert.ok(maxOverW / Math.max(peakW, 1e-6) < 0.05, `w overshoot ${(maxOverW / peakW * 100).toFixed(2)}%`);
  assert.ok(maxOverSh / Math.max(peakSh, 1e-6) < 0.05, `shoulder overshoot ${(maxOverSh / peakSh * 100).toFixed(2)}%`);
  assert.ok(maxOverEl / Math.max(peakEl, 1e-6) < 0.05, `elbow overshoot ${(maxOverEl / peakEl * 100).toFixed(2)}%`);
  assert.ok(Math.abs(lastD.w) < 0.01 * peakW && Math.abs(lastD.armRad.shoulder_L) < 0.01 * peakSh && Math.abs(lastD.armRad.elbow_L) < 0.01 * peakEl, 'settled within 4s');

  // Calm idle breathing stays within official .moc3 bounds (shoulder <= 2.2°, elbow <= 1.6°, wrist/hand 0)
  convBm.reset();
  let idleMaxSh = 0, idleMaxEl = 0;
  for (let i = 0; i < 240; i++) {
    const t = i / 60;
    const d = convBm.step(1 / 60, t * 1000, { idle: true, breath: Math.sin(t * 1.5), userBody: 1, secondary: true });
    idleMaxSh = Math.max(idleMaxSh, Math.abs(d.armRad.shoulder_L), Math.abs(d.armRad.shoulder_R));
    idleMaxEl = Math.max(idleMaxEl, Math.abs(d.armRad.elbow_L), Math.abs(d.armRad.elbow_R));
    assert.equal(d.armRad.wrist_L, 0);
    assert.equal(d.armRad.hand_L, 0);
  }
  assert.ok(idleMaxSh <= 2.2 * Math.PI / 180, `idle shoulder ${(idleMaxSh * 180 / Math.PI).toFixed(2)}° <= 2.2°`);
  assert.ok(idleMaxEl <= 1.6 * Math.PI / 180, `idle elbow ${(idleMaxEl * 180 / Math.PI).toFixed(2)}° <= 1.6°`);

  // 0-leg and 1-leg rigs work identically with zero anchor error
  for (const legs of [0, 1]) {
    const rl = runRig(0, legs);
    assert.equal(rl.st.anchorError, 0);
    assert.ok(Math.abs(rl.drive.armRad.shoulder_L) > 0.002);
  }

  // Turning off userBody zeroes all drive outputs cleanly
  const offOut = r0.bm.step(1 / 60, 1000, { yaw: 20, speaking: true, mouthOpen: 0.8, userBody: 0 });
  assert.equal(offOut.w, 0);
  assert.equal(offOut.lean, 0);
  for (const v of Object.values(offOut.armRad)) assert.equal(v, 0);
});

test('eye gaze projection keeps pupil centered, avoids excessive iris shear, and prevents upward eye-roll', async () => {
  const { eyeProjection, inwardTravel } = await import('../stage/k2d/engine.js');
  const eye = { irisPx: [6, -3], lrx: 14, lry: 14, visW: 35, H: 16, group: { sx: 0.82, sy: 1 }, side: 1, open: 1 };
  for (const pose of [{ sinY: 0.34, sinP: -0.22 }, { sinY: -0.34, sinP: 0.18 }, { sinY: 0.34, sinP: 0.18 }]) {
    const lens = eyeProjection(eye, pose, 1.5);
    assert.ok(Math.abs(lens.pupilX) <= 0.045, `pupilX stays centered: ${lens.pupilX}`);
    assert.ok(Math.abs(lens.pupilY) <= 0.035, `pupilY stays centered: ${lens.pupilY}`);
    assert.ok(lens.xx >= 0.90 && lens.yy >= 0.92 && Math.abs(lens.xy) <= 0.06, `iris avoids diagonal squash: xx=${lens.xx} yy=${lens.yy} xy=${lens.xy}`);
  }
  assert.ok(inwardTravel(35, 0, 8.8) <= 4.9, 'tight inner room caps inward shift to avoid white sclera gap');
  const appSrc = fs.readFileSync(new URL('../stage/modules/stage_app.js', import.meta.url), 'utf8');
  assert.match(appSrc, /maxEyeUp\s*=\s*\(override\s*\?\s*0\.46[\s\S]*sm\.pitch\s*\/\s*22/);
  assert.doesNotMatch(RELIGHT_POST_WGSL, /headW\s*\*\s*0\.65/);
});

test('validIR accepts optional rigidity/weight/occluder and resolveTextileKind decouples fabric shading from clothRole', () => {
  const base = { domain: 'fabric', kind: 'pleated', mat: [0.64, 0, 0.48, 0], attach: { frame: 'body', mode: 'free' } };
  assert.equal(validIR(base), true);
  assert.equal(validIR({ ...base, rigidity: 1.5 }), false);
  assert.equal(validIR({ ...base, weight: -0.1 }), false);
  assert.equal(validIR({ ...base, occluder: 'yes' }), false);
  assert.equal(validIR({ ...base, seamGroup: 300 }), false);

  const rtPleat = runtimeIR({ name: 'skirt_front', y: 600, h: 400, ir: { ...base, role: 0 } }, 2048);
  assert.equal(rtPleat.authored, true);
  assert.deepEqual(rtPleat.mat, [0.64, 0, 0.48, 0]);
  assert.equal(rtPleat.occluder, true);
  assert.equal(resolveTextileKind(rtPleat, 0), 3);

  assert.equal(resolveTextileKind({ domain: 'fabric', kind: 'satin', mat: [0.3, 0, 0.85, 0] }, 0), 2);
  assert.equal(resolveTextileKind({ domain: 'fabric', kind: 'silk', mat: [0.3, 0, 0.85, 0] }, 0), 2);
  assert.equal(resolveTextileKind({ domain: 'fabric', kind: 'default', mat: [0.88, 0, 0.65, 0] }, 0), 1);
  assert.equal(resolveTextileKind({ domain: 'fabric', kind: 'velvet', mat: [0.78, 0, 0.82, 0] }, 0), 4);
  assert.equal(resolveTextileKind({ domain: 'fabric', kind: 'matte', mat: [0.8, 0, 0.12, 0] }, 0), 4);
  for (const domain of ['skin', 'hair', 'metal', 'dielectric', 'eye']) {
    assert.equal(resolveTextileKind({ domain, mat: [0.5, 0, 0.5, 0] }, 2), 0);
  }
  assert.match(GBUF_WGSL, /u\.info\.w\s*>\s*0\.5/);
  assert.doesNotMatch(GBUF_WGSL, /microTilt/);
  assert.match(MATERIALS_WGSL, /vNeubelt/);
  assert.doesNotMatch(MATERIALS_WGSL, /twillAxis/);
  assert.ok(relightPostWgsl(true).includes('shadeTint') && relightPostWgsl(false).includes('shadeTint'));
});

test('createNeuralRig decodes 3-plane headBox grids, generic IR planes, asymmetric yaw/roll limits, pure uBody isolation, and Jacobian untangle', async () => {
  const { createNeuralRig, isNeuralFg, isNeuralBack, deriveNeuralPoseLimits, clampNeuralPose, neuralGridMinDet } = await import('../stage/k2d/neural_rig.js');
  assert.equal(isNeuralFg({ path: '頭/前髪', name: 'bangs_a' }), true);
  assert.equal(isNeuralFg({ path: '頭/ピン留め', name: 'pin_a' }), true);
  assert.equal(isNeuralFg({ path: '頭/帽子', name: 'hat_a' }), true);
  assert.equal(isNeuralFg({ path: '', name: 'orn_a', ir: { domain: 'dielectric', attach: { frame: 'head' } } }), true);
  assert.equal(isNeuralFg({ path: '頭/耳', name: 'ear_r' }), true);
  assert.equal(isNeuralFg({ path: '頭/耳飾', name: 'earring_a', ir: { domain: 'dielectric', attach: { frame: 'head' } } }), true);
  assert.equal(isNeuralFg({ path: '頭/中髪', name: 'mid_a' }), false);
  assert.equal(isNeuralFg({ path: '頭/顔/輪郭', name: 'face_a' }), false);
  assert.equal(isNeuralFg({ path: '後ろ髪', name: 'back_a' }), false);
  assert.equal(isNeuralFg({ path: '上半身/リボン', name: 'bow_a' }), false);
  assert.equal(isNeuralBack({ path: '後ろ髪' }), true);
  assert.equal(isNeuralBack({ path: '結び髪' }), true);
  assert.equal(isNeuralBack({ path: '頭/中髪' }), true);
  assert.equal(isNeuralBack({ path: '頭/前髪' }), false);

  const tiltedModel = { headRestRoll: -9.02, curves: { face: { R: Array(196).fill(85), RL: Array(20).fill(74), RR: Array(20).fill(97.5) }, eyeR: { U: [204], L: [220] }, eyeL: { U: [204], L: [220] } }, layers: [{ path: '頭/耳', y: 206, h: 52 }] };
  const limT = deriveNeuralPoseLimits(tiltedModel, { yawDeg: 28, pitchDeg: 22, rollDeg: 20 });
  assert.ok(limT.yawMin > -17 && limT.yawMin < -15.5 && limT.yawMax === 26 && limT.basePitchDeg < -2 && limT.pitchMin > -16 && limT.pitchMax > 20, `3-axis tilted limits: ${JSON.stringify(limT)}`);
  assert.ok(Math.abs(limT.rollMin - (-4.98)) < 0.05 && limT.rollMax === 9, `roll comfort cap: ${JSON.stringify(limT)}`);
  const brClamp = clampNeuralPose(limT, 26, -15, 0), brMax = clampNeuralPose(limT, 28, -22, 0);
  assert.ok(brClamp.yaw < 21 && brClamp.pitch > -12.5 && brMax.yaw < 18 && brMax.pitch > -14, `tilted ellipse tightens bottom-right: ${JSON.stringify({ brClamp, brMax })}`);
  const straightModel = { headRestRoll: -2.9, curves: { face: { R: Array(417).fill(150), RL: Array(20).fill(85), RR: Array(20).fill(94) }, eyeR: { U: [500], L: [533] }, eyeL: { U: [500], L: [533] } }, layers: [{ path: '頭/耳', y: 484, h: 120 }] };
  const limS = deriveNeuralPoseLimits(straightModel, { yawDeg: 28, pitchDeg: 22, rollDeg: 20 });
  assert.ok(limS.yawMin < -20 && limS.yawMax === 26 && limS.basePitchDeg < -5.5 && limS.pitchMin > -13 && limS.rollMin === -9 && limS.rollMax === 9, `char2 3-axis limits: ${JSON.stringify(limS)}`);

  assert.equal(createNeuralRig(null), null);
  assert.equal(createNeuralRig({ version: 2, grid: 4 }), null);

  const G = 4, GG = G * G, qScale = 0.03125;
  const enc = (arr) => {
    const u8 = new Uint8Array(arr.length * 2);
    for (let i = 0; i < arr.length; i++) {
      const q = Math.max(-32767, Math.min(32767, Math.round(arr[i] / qScale)));
      u8[i * 2] = q & 255;
      u8[i * 2 + 1] = (q >> 8) & 255;
    }
    return Buffer.from(u8).toString('base64');
  };
  const make5x5 = (fn) => {
    const out = new Float32Array(25 * 2 * GG);
    for (let iy = 0; iy < 5; iy++) {
      const vy = (iy - 2) * 0.5;
      for (let ix = 0; ix < 5; ix++) {
        const vx = (ix - 2) * 0.5;
        const off = (iy * 5 + ix) * 2 * GG;
        for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
          const [dx, dy] = fn(vx, vy, c, r);
          out[off + r * G + c] = dx;
          out[off + GG + r * G + c] = dy;
        }
      }
    }
    return enc(out);
  };
  const make9 = (fn) => {
    const out = new Float32Array(9 * 2 * GG);
    for (let ir = 0; ir < 9; ir++) {
      const v = (ir - 4) * 0.25, off = ir * 2 * GG;
      for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
        const [dx, dy] = fn(v, c, r);
        out[off + r * G + c] = dx;
        out[off + GG + r * G + c] = dy;
      }
    }
    return enc(out);
  };
  const cfg = {
    version: 1, grid: G, framing: { S: 0.5, TX: -256, TY: 0 }, qScale,
    waistFade: [720, 900],
    axisScale: { yawDeg: 28, pitchDeg: 22, rollDeg: 20, bodyYawDeg: 16, bodyLeanDeg: 10 },
    headBaseB64: make5x5((hy, hx) => [-hy * 12, -hx * 10]),
    headFgB64: make5x5((hy, hx) => [-hy * 18, -hx * 14]),
    rollBaseB64: make9((nz, c, r) => [-nz * (2 - r) * 4, -nz * (c - 1.5) * 4]),
    rollFgB64: make9((nz, c, r) => [-nz * (2 - r) * 5, -nz * (c - 1.5) * 5]),
    bodyB64: make5x5((by, bz) => [-by * 8 - bz * 6, 0]),
  };
  const fakeHead = { PIV: [1024, 300], R0: 90, pose: { restRoll: -9 * Math.PI / 180 } };
  const rig = createNeuralRig(cfg, fakeHead);
  assert.ok(rig);

  rig.update(0, 0, 0, 0, 0);
  const out = [0, 0];
  rig.mapBase(1024, 240, out);
  assert.deepEqual(out, [1024, 240]);
  rig.mapFg(1024, 240, out);
  assert.deepEqual(out, [1024, 240]);

  rig.update(28, 0, 0, 0, 0);
  const bY = [0, 0], fY = [0, 0];
  rig.mapBase(1024, 240, bY);
  rig.mapFg(1024, 240, fY);
  assert.ok(bY[0] > 1024 + 20 && fY[0] > bY[0] + 8, `yaw right + fg parallax: base=${bY[0]} fg=${fY[0]}`);
  const foot = [0, 0];
  rig.sampleDisp(rig.gridBase, 1024, 905, foot);
  assert.deepEqual(foot, [0, 0], 'below waistFade[1] is strictly 0.00 px');

  rig.update(0, 22, 0, 0, 0);
  rig.mapBase(1024, 240, out);
  assert.ok(out[1] < 240 - 15, `pitch up moves face upward (-y): ${out[1]}`);

  rig.update(0, 0, 20, 0, 0);
  rig.mapBase(1024, 128, out);
  assert.ok(out[0] > 1024 + 5, `clockwise right roll moves forehead right (+x): ${out[0]}`);

  rig.update(0, 0, 0, 16, 0);
  rig.mapBase(1024, 500, out);
  assert.ok(out[0] > 1024 + 12, `positive bodyYaw turns torso right (+x): ${out[0]}`);

  rig.stepPose({ yaw: 28, pitch: 22, roll: 0, bodyX: 0, bodyZ: 0 }, { yawMax: 28, upMax: 22, downMax: 22, rollMax: 20 }, 1);
  assert.ok(rig.lastPose.yaw < 20 && rig.lastPose.pitch < 16 && Math.abs(fakeHead.pose.sinY - Math.sin(rig.lastPose.yaw * Math.PI / 180)) < 1e-6 && Math.abs(fakeHead.pose.sinP - Math.sin(rig.lastPose.pitch * Math.PI / 180)) < 1e-6);
  rig.stepPose({ yaw: 24, pitch: 0, roll: 0, bodyX: 0, bodyZ: 0 }, null, 1);
  const bFull = [0, 0];
  rig.sampleDisp(rig.gridBase, 1024, 500, bFull);
  assert.ok(bFull[0] > 18, `full-scale 5-axis body_y + body_z displacement on chest: ${bFull[0]}`);
  const grp = rig.makeGroup(1024, 220);
  grp.update();
  assert.ok(grp.sx >= 0.45 && grp.sx <= 1.35 && grp.sy >= 0.45 && grp.sy <= 1.35);
  const gOut = [0, 0], mOut = [0, 0];
  grp.apply(1010, 215, gOut);
  rig.mapHeadBase(1010, 215, mOut);
  assert.deepEqual(gOut, mOut);

  assert.ok(rig.minDetBase() > 0.20 && rig.minDetFg() > 0.20);
  const foldedCfg = { ...cfg, headBaseB64: make5x5((hy, _hx, c) => [hy < 0 && c === 1 ? 150 : 0, 0]) };
  const foldedRig = createNeuralRig(foldedCfg, fakeHead);
  foldedRig.update(28, 0, 0, 0, 0);
  assert.ok(neuralGridMinDet(foldedRig.gridBase, G) > 0, 'untangle restores positive Jacobian');

  const isoCfg = {
    ...cfg,
    headBox: [144, 48, 224],
    headBaseB64: make5x5((hy) => [-hy * 24, 0]),
    headBackB64: make5x5((hy) => [hy * 6, 0]),
    rollBaseB64: make9((nz) => [-nz * 16, 0]),
    rollBackB64: make9((nz) => [nz * 4, 0]),
    bodyB64: make5x5((by, bz) => [-by * 8, -bz * 20]),
  };
  const isoHead = { PIV: [1024, 300], R0: 90, pose: { restRoll: -9.02 * Math.PI / 180 } };
  const isoRig = createNeuralRig(isoCfg, isoHead, tiltedModel);
  assert.equal(isoRig.hasBack, true);
  isoRig.stepPose({ yaw: -28, pitch: 0, roll: -10, bodyX: 0, bodyZ: 0 }, null, 1);
  assert.ok(Math.abs(Math.asin(isoHead.pose.sinY) * 180 / Math.PI - isoRig.lastPose.yaw) < 0.05 && isoRig.lastPose.yaw >= isoRig.limits.yawMin - 0.01 && isoRig.lastPose.yaw < -15);
  assert.ok(Math.abs(Math.asin(isoHead.pose.neckSr) * 180 / Math.PI - isoRig.limits.rollMin) < 0.05);

  isoRig.stepPose({ yaw: 28, pitch: 0, roll: 0, bodyX: 0, bodyZ: 0 }, null, 1);
  const bodyM = { rest: new Float32Array([1024, 500]), pos: new Float32Array([1024, 500]), n: 1 };
  isoRig.applyBody(bodyM);
  assert.ok(bodyM.pos[0] > 1024 + 12 && Math.abs(bodyM.pos[1] - 500) < 1e-4, `body samples only uBody: dx=${bodyM.pos[0] - 1024}`);
  const facePt = [0, 0], backPt = [0, 0];
  isoRig.mapHead('base', 1024, 240, facePt);
  isoRig.mapHead('back', 1024, 240, backPt);
  assert.ok(facePt[0] > 1024 + 40 && backPt[0] < facePt[0] - 35);
  assert.ok(isoRig.minDetBase() > 0.20 && isoRig.minDetBack() > 0.20);
  isoRig.stepPose({ yaw: 28, pitch: 0, roll: 20, bodyX: 0, bodyZ: 20 }, null, 1);
  const clampM = { rest: new Float32Array([1024, 500]), pos: new Float32Array([1024, 500]), n: 1 };
  isoRig.applyBody(clampM);
  assert.ok(Math.abs(clampM.pos[1] - 500) <= 0.18 * 20 / 0.5 + 0.05,
    `bz must stay strictly bounded <= 0.18 to prevent waist S-kink: dy=${clampM.pos[1] - 500}`);
  isoRig.reset();
  const zeroM = { rest: new Float32Array([1024, 500]), pos: new Float32Array([1024, 500]), n: 1 };
  isoRig.applyBody(zeroM);
  assert.deepEqual([...zeroM.pos], [1024, 500], 'reset clears uBody to zero');

  const { checkSignedAreaFloat32 } = await import('../stage/k2d/skeleton.js');
  const engineSrc = fs.readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  assert.match(engineSrc, /function neckDeform\(x, y, out\) \{\s*bodyT\(x,y,out\);\s*if \(neural\) return;/);
  assert.match(engineSrc, /if \(n === '首'\) \{\s*if \(neural\) return \{ owner: 'neck',[^}]+deform: bodyT, neuralBody: true \};/);
  assert.match(engineSrc, /if \(stage && !path\.startsWith\('頭\/'\) && !path\.startsWith\('表情差分'\) && L\.ir\?\.attach\?\.frame !== 'head'\) return \{ cell:32, deform:bodyT, neuralBody:true \};/);
  assert.match(engineSrc, /if \(neural && \(p\.binding \|\| p\.neuralBody\) && !p\.trimSupport\) \{[\s\S]*neural\.applyNeck\(p\.mesh,/);
  const unboundRig = createNeuralRig(isoCfg, isoHead, straightModel);
  const quad = (x0, y0, w, h) => ({ rest: new Float32Array([x0, y0, x0 + w, y0, x0, y0 + h, x0 + w, y0 + h]), pos: new Float32Array(8), idx: new Uint16Array([0, 1, 2, 1, 3, 2]), n: 4 });
  for (const yaw of [-28, 28]) {
    const neckM = quad(940, 320, 160, 140), torsoM = quad(800, 440, 440, 260);
    let nxTop0 = null, nxBot0 = null, tx0 = null;
    for (let f = 0; f < 30; f++) {
      unboundRig.stepPose({ yaw, pitch: 0, roll: 0, bodyX: 0, bodyZ: 0 }, null, 1);
      neckM.pos.set(neckM.rest); torsoM.pos.set(torsoM.rest);
      unboundRig.applyNeck(neckM, 320, 460); unboundRig.applyBody(torsoM);
      if (f === 0) { nxTop0 = neckM.pos[0]; nxBot0 = neckM.pos[4]; tx0 = torsoM.pos[0]; }
      assert.ok(Math.abs(neckM.pos[0] - nxTop0) < 1e-6 && Math.abs(neckM.pos[4] - nxBot0) < 1e-6 && Math.abs(torsoM.pos[0] - tx0) < 1e-6, `0 drift frame ${f}`);
      assert.equal(checkSignedAreaFloat32(neckM.rest, neckM.pos, neckM.idx, 1), true);
      assert.equal(checkSignedAreaFloat32(torsoM.rest, torsoM.pos, torsoM.idx, 1), true);
    }
    assert.ok(Math.sign(nxTop0 - 940) === Math.sign(yaw) && Math.abs(nxTop0 - 940) > Math.abs(nxBot0 - 940) + 10, 'neck top tracks gridBase while collar locks to uBody');
    assert.ok(Math.sign(nxBot0 - 940) === Math.sign(yaw) && Math.abs(tx0 - 800) > 8 && Math.abs(nxBot0 - 940 - (tx0 - 800)) < 1.5);
    assert.ok(neuralGridMinDet(unboundRig.uBody, G) > 0.20);
  }
});
