import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { createHash } from 'node:crypto';
import { admitAssembly, admitMotion } from './admission.mjs';

const visual = { sha256: 'original', strict_pass: true, vlm_skipped: false, inspected: ['ears'], motion_ok: true };

function assembly(t, blink = false) {
  const project = fs.mkdtempSync(path.join(os.tmpdir(), 'proof-'));
  const root = path.join(project, 'work', 'test', 'nb3_work');
  t.after(() => fs.rmSync(project, { recursive: true, force: true }));
  function write(file, data = file) {
    const bytes = typeof data === 'string' ? data : JSON.stringify(data);
    const p = path.join(root, file);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, bytes);
    return { file, sha256: createHash('sha256').update(bytes).digest('hex') };
  }
  const slots = { head_base: ['face_complete', 'ears'], back_hair: ['back_hair_core'],
    accessories: ['accessories_all'], torso_foundation: ['neck_chest_skin'] };
  if (blink) slots.closed_eyes = ['closed_eyes_guide'];
  const tasks = Object.entries(slots).map(([id, parts]) => ({ id, layer_specs: parts.map(p => [p, true]) }));
  const plan = { tasks, semantic_pixel_counts: { neck_chest: 900 } };
  const inputs = [write('plan.json', plan), write('stage0/orig_2k.png')];
  const stage0 = write('stage0/layer_ir.json');
  const split = write('audit/split_inputs.json');
  const post = write('post_split/manifest.json');
  const rear = write('post_split/back_hair_core.png');
  inputs.push(stage0, split, post, rear);
  const overrides = [];
  const parts = Object.values(slots).flat().map(instance => {
    if (instance === 'closed_eyes_guide') {
      const { sha256 } = write('../overrides/closed_eyes.png', 'blink');
      overrides.push({ instance, sha256 });
      return { instance, slot: 'closed_eyes.png', override: true, sha256 };
    }
    const slot = instance + '.png';
    const input = write('split_layers/' + slot);
    inputs.push(input);
    return { slot, instance, sha256: input.sha256 };
  });
  const finish = ['plate.png', 'portrait.png', 'prompt.txt', 'square.png'].map(f => write('hair_finish/v1-test/' + f));
  const psd = write('test.psd').sha256;
  const required = Object.keys(slots);
  const report = { ...visual, status: 'PASS', visual, tasks: required, reference: 'rgba', plan: inputs[0].sha256,
    finish_nape_sha256: rear.sha256, views: [{ instance: 'ears' }], inputs: parts };
  const admit = receipt => admitAssembly({ admission: { receipt, psd } }, path.join(root, 'test.psd'), root, project, 'test');
  const bind = (review = {}, changes = {}, chain = {}) => {
    const reports = [write('audit/admission.json', { ...report, ...review })];
    const receipts = { orig_sha256: inputs[1].sha256, stage0_ir_sha256: stage0.sha256,
      split_sha256: split.sha256, post_split_sha256: post.sha256, admission_sha256: reports[0].sha256,
      admission_status: 'PASS', assembly_psd_sha256: psd, finish_nape_sha256: rear.sha256, verify_sha256: null, ...chain };
    const ir = write('test.layer_ir.json', { schema_version: 1, receipts });
    const receipt = write('test.psd.admission.json', { version: 1, psd, passed: true, reference: 'rgba', inputs,
      required, finish, overrides, reports, receipts, layer_ir_sha256: ir.sha256, ...changes }).sha256;
    return () => admit(receipt);
  };
  return { root, write, parts, required, inputs, finish, psd, bind, admit, check: (...args) => bind(...args)() };
}

test('only a complete split, admitted paint and the exact PSD can certify a release', t => {
  const { root, check, inputs, required, parts, finish, psd, write } = assembly(t);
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
  for (const file of [inputs[0].file, 'split_layers/' + parts[0].slot, finish[3].file, 'test.psd']) {
    const original = fs.readFileSync(path.join(root, file), 'utf8');
    write(file, 'replaced');
    assert.throws(() => check(), /changed/);
    write(file, original);
  }
});

test('a blink override uses the producer filename even with a conflicting instance alias', t => {
  const { bind, write, inputs } = assembly(t, true);
  const check = bind();
  assert.equal(check(), inputs[1].sha256);
  write('../overrides/closed_eyes_guide.png', 'other');
  assert.equal(check(), inputs[1].sha256);
});

test('a matching alias cannot certify a replaced blink override', t => {
  const { root, bind, write } = assembly(t, true);
  const check = bind();
  write('../overrides/closed_eyes_guide.png', 'blink');
  write('../overrides/closed_eyes.png', 'replaced');
  assert.throws(check, /changed or unbound input closed_eyes.png/);
  fs.unlinkSync(path.join(root, '../overrides/closed_eyes.png'));
  assert.throws(check, /missing override|ENOENT/);
});

test('the PSD-specific IR is mandatory even when the directory copy is intact', t => {
  const { root, bind, write, check } = assembly(t);
  const verify = bind();
  const original = JSON.parse(fs.readFileSync(path.join(root, 'test.layer_ir.json')));
  write('layer_ir.json', original);
  write('test.layer_ir.json', { ...original, layers: ['changed'] });
  assert.throws(verify, /changed or unbound input test.layer_ir.json/);
  fs.unlinkSync(path.join(root, 'test.layer_ir.json'));
  assert.throws(verify, /ENOENT/);
  assert.throws(() => check({}, { layer_ir_sha256: undefined }), /unbound/);
});

test('a newly bound receipt must agree with the IR and the reviewed files', t => {
  const { check } = assembly(t);
  assert.throws(() => check({}, { receipts: undefined }), /receipts/);
  assert.throws(() => check({}, { receipts: { admission_status: 'PASS' } }), /receipts/);
  assert.throws(() => check({ finish_nape_sha256: 'stale' }, {}, { finish_nape_sha256: 'stale' }), /receipts/);
  for (const key of ['orig_sha256', 'stage0_ir_sha256', 'split_sha256', 'post_split_sha256',
    'admission_sha256', 'assembly_psd_sha256', 'admission_status', 'finish_nape_sha256']) {
    assert.throws(() => check({}, {}, { [key]: 'stale' }), /receipts/, key);
  }
});

test('verification binds the report beside the PSD without rewriting the assembly IR', t => {
  const { root, write, inputs, check, admit } = assembly(t);
  check();
  const file = 'test.psd.admission.json';
  const receipt = JSON.parse(fs.readFileSync(path.join(root, file)));
  const verify = digest => {
    receipt.receipts.verify_sha256 = digest;
    return admit(write(file, receipt).sha256);
  };
  const { sha256 } = write('test.psd.verify.json', { ok: true });
  assert.equal(verify(sha256), inputs[1].sha256);
  for (const bad of [undefined, '', 'x'.repeat(64), sha256.slice(1), [sha256]])
    assert.throws(() => verify(bad), /invalid verify_sha256/);
  write('test.psd.verify.json', { ok: false });
  assert.throws(() => verify(sha256), /changed or unbound input test.psd.verify.json/);
  fs.unlinkSync(path.join(root, 'test.psd.verify.json'));
  assert.throws(() => verify(sha256), /ENOENT/);
  write('test.psd.verify.json', { ok: true });
  assert.throws(() => check({}, {}, { verify_sha256: sha256 }), /receipts/);
});

test('a green motion review cannot excuse a skipped review, changed model or failed probe', () => {
  const report = { sha256: 'original', ok: true, errors: [] };
  admitMotion('original', report, visual);
  assert.throws(() => admitMotion('original', report, { ...visual, sha256: 'stale' }), /review/);
  assert.throws(() => admitMotion('swap', report, visual), /bundle/);
  assert.throws(() => admitMotion('original', { ...report, errors: ['spur'] }, visual), /probe/);
  assert.throws(() => admitMotion('original', report, { ...visual, vlm_skipped: true }), /review/);
});
