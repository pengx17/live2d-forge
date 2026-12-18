import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  ADV_EXPRS, ADV_VOWELS, parseSlowMo, createAdvState, buildObsUrl, validateLocalK2DBytes,
} from '../stage/modules/advanced_panel.js';
import { usesWindowLight, stageLook, resolveStyle, resolveHairShader } from '../stage/modules/relight_studio.js';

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
