import test from "node:test";
import assert from "node:assert/strict";
import { analyzeLocalDiff, decodePng, encodePng, renderDiffPanel } from "./diff_panel.mjs";

function canvas(w, h, r, g, b, a = 255) {
  const buf = new Uint8Array(w * h * 4);
  for (let i = 0; i < buf.length; i += 4) {
    buf[i] = r; buf[i + 1] = g; buf[i + 2] = b; buf[i + 3] = a;
  }
  return buf;
}

function paintRect(buf, w, x0, y0, x1, y1, rgba) {
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) buf.set(rgba, 4 * (y * w + x));
  }
}

test("local diff panel catches newly bitten bow and dark armpit regressions while ignoring 1px shift and improvements", () => {
  const w = 160, h = 160;
  const orig = canvas(w, h, 70, 118, 152, 255);
  paintRect(orig, w, 60, 40, 96, 62, [198, 36, 36, 255]);
  paintRect(orig, w, 20, 70, 44, 96, [235, 195, 175, 255]);

  const before = new Uint8Array(orig);
  // Pre-existing mild shift on left vest that after fixes
  paintRect(before, w, 105, 95, 130, 120, [145, 145, 150, 255]);

  // 1px linework shift in after must not false-trigger
  const shifted = canvas(w, h, 70, 118, 152, 255);
  paintRect(shifted, w, 61, 40, 97, 62, [198, 36, 36, 255]);
  paintRect(shifted, w, 20, 70, 44, 96, [235, 195, 175, 255]);
  const cleanRes = analyzeLocalDiff(w, h, before, shifted, orig, { minArea: 30, radius: 1 });
  assert.equal(cleanRes.regressed, false);
  assert.equal(cleanRes.fidelityCount, 0);

  // Bite right half of bow and punch dark armpit hole
  const bad = new Uint8Array(orig);
  paintRect(bad, w, 80, 40, 96, 62, [70, 118, 152, 255]);
  paintRect(bad, w, 24, 74, 42, 92, [18, 16, 20, 255]);
  const regRes = analyzeLocalDiff(w, h, before, bad, orig, { minArea: 30, radius: 1 });
  assert.equal(regRes.regressed, true);
  assert.equal(regRes.regressionCount, 2);
  assert.equal(regRes.topRegions.length, 2);

  const panel = renderDiffPanel(w, h, before, bad, orig, regRes.topRegions, regRes.heatDelta, 12);
  assert.ok(panel && panel.w > 120 && panel.h > 60);
  const decoded = decodePng(panel.png);
  assert.equal(decoded.w, panel.w);
  assert.equal(decoded.h, panel.h);
});

test("PNG codec roundtrips RGBA buffers accurately", () => {
  const w = 17, h = 13;
  const img = new Uint8Array(w * h * 4);
  for (let i = 0; i < img.length; i++) img[i] = (i * 37 + 13) & 255;
  const round = decodePng(encodePng(w, h, img));
  assert.equal(round.w, w);
  assert.equal(round.h, h);
  assert.deepEqual(round.data, img);
});

test('single-channel PNG preserves the four gray values', () => {
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAAAAABX3VL4AAAACXBIWXMAAAPoAAAD6AG1e1JrAAAADklEQVQImWPQ+M/QwAAABcoBqLsP0s0AAAAASUVORK5CYII=', 'base64');
  assert.deepEqual([...decodePng(png).data], [40,40,40,255, 255,255,255,255, 128,128,128,255, 0,0,0,255]);
});
