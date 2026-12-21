import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

import {
  ADV_EXPRS, ADV_VOWELS, parseSlowMo, createAdvState, buildObsUrl, validateLocalK2DBytes,
} from '../stage/modules/advanced_panel.js';
import { usesWindowLight, stageLook, resolveStyle, resolveHairShader, resolveLanternTrack } from '../stage/modules/relight_studio.js';
import {
  validGuide, fitsModel, loadExpressionGuide, createPaintedExpression,
} from '../stage/k2d/painted_expression.js';
import { RELIGHT_POST_WGSL } from '../stage/k2d/wgsl_relight.js';
import { MATERIALS_WGSL } from '../stage/k2d/wgsl_materials.js';
import { BLOOM_WGSL } from '../stage/k2d/wgsl_bloom.js';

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
