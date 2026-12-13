import test from 'node:test';
import { beltSupportsTrim } from '../stage/k2d/engine.js';
import assert from 'node:assert/strict';
import { checkFaceGeometry, checkArmOwnership, checkSleeveGarmentDup } from './pose_qa.mjs';

test('rest pose rejects collapsed yaw, misplaced openings and jaw-sized mouths', () => {
  const curves = {
    face: { R: [90, 100, 90] },
    mouth: { xa: 85, xb: 115, Y: [120] },
    mouthOpen: { xa: 84, xb: 116, C0: [124] }
  };
  const check = (overrides = {}, chinAlignOk = true, left = -8, right = 12) =>
    checkFaceGeometry({ ...curves, ...overrides }, { chinAlignOk }, { left, right }, 14);
  assert.deepEqual(check(), []);
  assert.match(check({}, false).join(), /chin/);
  assert.match(check({}, true, -2.8, 2.8).join(), /yaw/);
  assert.match(check({}, true, -8, NaN).join(), /yaw/);
  assert.match(check({ mouth: { xa: 15, xb: 190, Y: [120] } }).join(), /width/);
  assert.match(check({ mouth: null }).join(), /mouth/);
  assert.match(check({ mouthOpen: { xa: 123, xb: 160, C0: [122] } }).join(), /centers/);
  assert.match(check({ mouthOpen: { xa: 84, xb: 116, C0: [155] } }).join(), /centers/);
});

test('two named forearms cannot share one chain', async () => {
  const layers = ['left', 'right'].map(side => ({name: 'forearm_hand_viewer_' + side, limbSide: -1}));
  const model = {layers, limbs: {arms: [{side: -1}]}};
  assert.match((await checkArmOwnership(model)).join(), /misassigned/);
  layers[1].limbSide = 1;
  assert.match((await checkArmOwnership(model)).join(), /Missing/);
  model.limbs.arms.push({side: 1});
  assert.deepEqual(await checkArmOwnership(model), []);
});

test('belt support requires painted overlap without competing arm ink', () => {
  const trim = new Uint8Array(80).fill(255);
  const empty = new Uint8Array(80);
  assert.equal(beltSupportsTrim(trim, trim, empty), true);
  assert.equal(beltSupportsTrim(trim, empty, empty), false);
  assert.equal(beltSupportsTrim(trim, trim, trim), false);
  assert.equal(beltSupportsTrim(empty, trim, empty), false);
});

test('sleeve garment dup catches partial textured placket copied over outerwear_back while ignoring flat overlap', () => {
  const w = 80, h = 60;
  const make = (fn) => {
    const out = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const [r, g, b, a] = fn(x, y);
      out.set([r, g, b, a], 4 * (y * w + x));
    }
    return out;
  };
  const textured = (x, y) => [((x * 19 + y * 11) % 140) + 60, ((x * 7 + y * 23) % 120) + 50, ((x * 13 + y * 5) % 110) + 40, 255];
  const under = make((x, y) => x < 24 ? textured(x, y) : [180, 175, 165, 255]);
  const dupSleeve = make((x, y) => x < 24 ? textured(x, y) : [110, 130, 150, 255]);
  const cleanSleeve = make((x, y) => x < 24 ? [60, 80, 110, 255] : [110, 130, 150, 255]);
  const flatUnder = make(() => [180, 175, 165, 255]);
  const flatSleeve = make(() => [180, 175, 165, 255]);

  const run = (bgBuf, slBuf, front = false) => {
    const model = {
      layers: [
        { name: 'outerwear_back', x: 0, y: 0, w, h, buf: bgBuf },
        { name: 'sleeve_outer_viewer_left', x: 0, y: 0, w, h, buf: slBuf },
      ],
    };
    if (front) {
      model.layers[0].name = 'outerwear_front_plackets';
      model.layers.reverse();
    }
    return checkSleeveGarmentDup(model, (l) => l.buf, undefined, 200);
  };
  assert.equal(run(under, dupSleeve, true)[0].under, 'outerwear_front_plackets');
  assert.deepEqual(run(under, cleanSleeve, true), []);
  const dupHits = run(under, dupSleeve);
  assert.equal(dupHits.length, 1);
  assert.equal(dupHits[0].sleeve, 'sleeve_outer_viewer_left');
  assert.equal(dupHits[0].under, 'outerwear_back');
  assert.ok(dupHits[0].regions[0].area >= 1200);
  assert.deepEqual(run(under, cleanSleeve), []);
  assert.deepEqual(run(flatUnder, flatSleeve), []);
});
