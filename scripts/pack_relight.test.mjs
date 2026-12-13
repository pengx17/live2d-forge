import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decodePng } from './diff_panel.mjs';
import { packDepthMetal } from './pack_relight.mjs';
import { hasPackedMetal } from '../stage/k2d/webgpu_renderer.js';

function map(w, h, gray) {
  return { w, h, data: new Uint8Array(w * h * 4).fill(gray).map((v, i) => i % 4 === 3 ? 255 : v) };
}

test('single-channel PNG preserves the four gray values', () => {
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4AAAACXBIWXMAAAPoAAAD6AG1e1JrAAAADklEQVQImWPQ+M/QwAAABcoBqLsP0s0AAAAASUVORK5CYII=', 'base64');
  assert.deepEqual([...decodePng(png).data], [40,40,40,255, 255,255,255,255, 128,128,128,255, 0,0,0,255]);
});

test('hardware mask keeps depth separate and rejects satin, transparent marks and isolated sparks', () => {
  const d = map(512, 512, 222), m = map(512, 512, 192);
  m.data.fill(255, 4000, 4004);
  for (let i = 0; i < 80; i++) m.data.set([255, 255, 255, 0], 4 * i);
  const packed = packDepthMetal(d, m);
  assert.ok(hasPackedMetal(packed));
  for (let i = 0; i < packed.length; i += 4) {
    assert.equal(packed[i], 222);
    assert.equal(packed[i + 1], 0);
  }
  assert.throws(() => packDepthMetal(d, map(512, 511, 0)), /same canvas/);
});

test('shadowed metal must connect to a bright patch without wrapping scanlines or growing indefinitely', () => {
  const d = map(512, 512, 105), m = map(512, 512, 0);
  const offset = (x, y) => 4 * (y * 512 + x);
  for (let y = 2; y < 6; y++) m.data.fill(255, offset(508, y), offset(512, y));
  for (let x = 450; x < 508; x++) m.data.set([140,140,140,255], offset(x, 3));
  m.data.set([155,155,155,255], offset(0, 4));
  const packed = packDepthMetal(d, m);
  assert.equal(packed[offset(509, 3) + 1], 255);
  assert.equal(packed[offset(500, 3) + 1], 255);
  assert.equal(packed[offset(455, 3) + 1], 0);
  assert.equal(packed[offset(0, 4) + 1], 0);
});
