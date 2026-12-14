import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { createHash } from 'node:crypto';
import { admitAssembly, admitMotion } from './admission.mjs';

const visual = { sha256: 'original', strict_pass: true, vlm_skipped: false, inspected: ['ears'], motion_ok: true };
test('only a complete split, admitted paint and the exact PSD can certify a release', t => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'proof-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  function write(file, data = file) {
    const bytes = typeof data === 'string' ? data : JSON.stringify(data);
    const p = path.join(root, file);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, bytes);
    return { file, sha256: createHash('sha256').update(bytes).digest('hex') };
  }
  const slots = { head_base: ['face_complete', 'ears'], back_hair: ['back_hair_core'],
    accessories: ['accessories_all'], torso_foundation: ['neck_chest_skin'] };
  const tasks = Object.entries(slots).map(([id, parts]) => ({ id, layer_specs: parts.map(p => [p, true]) }));
  const plan = { tasks, semantic_pixel_counts: { neck_chest: 900 } };
  const inputs = [write('plan.json', plan), write('stage0/orig_2k.png')];
  const parts = Object.values(slots).flat().map(instance => {
    const slot = instance + '.png';
    const input = write('split_layers/' + slot);
    inputs.push(input);
    return { slot, instance, sha256: input.sha256 };
  });
  const finish = ['plate.png', 'portrait.png', 'prompt.txt', 'square.png'].map(f => write('hair_finish/v1-test/' + f));
  const psd = write('test.psd').sha256;
  const required = ['head_base', 'back_hair', 'accessories', 'torso_foundation'];
  const report = { ...visual, status: 'PASS', visual, tasks: required, reference: 'rgba', plan: inputs[0].sha256,
    views: [{ instance: 'ears' }], inputs: parts };
  const check = (review = {}, changes = {}) => {
    const reports = [write('audit/split/report.json', { ...report, ...review })];
    const receipt = write('test.psd.admission.json', { version: 1, psd, passed: true, reference: 'rgba', inputs,
      required, finish, overrides: [], reports, ...changes }).sha256;
    return admitAssembly({ admission: { receipt, psd } }, path.join(root, 'test.psd'), root, root, 'test');
  };
  assert.equal(check(), inputs[1].sha256);
  assert.throws(() => check({ status: 'SKIPPED' }), /incomplete/);
  assert.throws(() => check({ visual: { ...visual, vlm_skipped: true } }), /incomplete/);
  assert.throws(() => check({ tasks: required.slice(0, 2) }), /unreviewed/);
  assert.throws(() => check({ reference: 'other' }), /mismatch/);
  assert.throws(() => check({ inputs: parts.slice(0, -1) }), /missing split input/);
  assert.throws(() => check({ inputs: [{ ...parts[0], sha256: psd }, ...parts.slice(1)] }), /mismatched split/);
  assert.throws(() => check({ views: [{ instance: 'missing' }] }), /unreviewed view/);
  assert.throws(() => check({}, { finish: [] }), /hair finish/);
  assert.throws(() => check({}, { overrides: [{ instance: 'ear_L', sha256: psd }] }), /unreviewed/);
  for (const file of [inputs[0].file, inputs[2].file, finish[3].file, 'test.psd']) {
    write(file, 'replaced');
    assert.throws(() => check(), /changed/);
    write(file, file === "plan.json" ? plan : file);
  }
});

test('a green motion review cannot excuse a skipped review, changed model or failed probe', () => {
  const report = { sha256: 'original', ok: true, errors: [] };
  admitMotion('original', report, visual);
  assert.throws(() => admitMotion('original', report, { ...visual, sha256: 'stale' }), /review/);
  assert.throws(() => admitMotion('swap', report, visual), /bundle/);
  assert.throws(() => admitMotion('original', { ...report, errors: ['spur'] }, visual), /probe/);
  assert.throws(() => admitMotion('original', report, { ...visual, vlm_skipped: true }), /review/);
});
