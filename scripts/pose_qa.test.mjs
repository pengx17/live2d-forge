import test from 'node:test';
import { beltSupportsTrim } from '../stage/k2d/engine.js';
import assert from 'node:assert/strict';
import { checkFaceGeometry, checkArmOwnership } from './pose_qa.mjs';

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
