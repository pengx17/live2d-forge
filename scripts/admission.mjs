import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
function requireProof(ok, message) {
  if (!ok) throw Error(message);
}

function read(file, sha256) {
  const bytes = fs.readFileSync(file);
  requireProof(hash(bytes) === sha256, 'changed or unbound input ' + path.basename(file));
  return bytes;
}

function reviewed(report) {
  return report?.strict_pass === true && report.vlm_skipped === false && report.inspected?.length > 0;
}

function checkLayerIR(psd, receipt, sources) {
  // The directory copy may belong to another PSD.
  const { dir, name } = path.parse(psd);
  const ir = JSON.parse(read(path.join(dir, name + '.layer_ir.json'), receipt.layer_ir_sha256));
  const chain = receipt.receipts;
  // Verification extends the PSD receipt after the IR bytes have been sealed.
  requireProof(ir?.schema_version === 1 && chain && isDeepStrictEqual(ir.receipts, { ...chain, verify_sha256: null }),
    'layer IR receipts mismatch');
  if (chain.verify_sha256 !== null) {
    requireProof(typeof chain.verify_sha256 === 'string' && /^[0-9a-f]{64}$/.test(chain.verify_sha256),
      'invalid verify_sha256');
    read(psd + '.verify.json', chain.verify_sha256);
  }
  const expected = {
    orig_sha256: sources.get('stage0/orig_2k.png'),
    stage0_ir_sha256: sources.get('stage0/layer_ir.json'),
    split_sha256: sources.get('audit/split_inputs.json'),
    post_split_sha256: sources.get('post_split/manifest.json'),
    assembly_psd_sha256: receipt.psd,
  };
  for (const [key, digest] of Object.entries(expected))
    requireProof(digest && chain[key] === digest, 'layer IR receipts mismatch at ' + key);
}

export function admitAssembly(model, psd, work, project, id) {
  const binding = model.admission;
  requireProof(binding?.receipt, 'missing NB3 assembly evidence. Reassemble and rebuild');
  const receipt = JSON.parse(read(psd + '.admission.json', binding.receipt));
  read(psd, binding.psd);
  requireProof(receipt.version === 1 && receipt.psd === binding.psd && receipt.passed === true, 'unapproved PSD');
  const load = ({ file, sha256 }) => {
    requireProof(/^[\w./-]+$/.test(file) && !file.startsWith('/') && !file.includes('..'), 'invalid evidence path');
    return read(path.join(work, file), sha256);
  };
  const sources = new Map();
  let plan;
  for (const input of receipt.inputs) {
    const bytes = load(input);
    if (input.file === 'plan.json') plan = JSON.parse(bytes);
    sources.set(input.file, input.sha256);
  }
  checkLayerIR(psd, receipt, sources);
  const overrides = new Map(receipt.overrides.map(o => [o.instance, o.sha256]));
  const pending = new Set(receipt.required);
  requireProof(pending.has('head_base') && sources.has('plan.json') && sources.has('stage0/orig_2k.png'), 'missing split plan');
  for (const entry of receipt.reports) {
    const r = JSON.parse(load(entry));
    requireProof(r.status === 'PASS' && r.strict_pass === true && r.vlm_skipped === false && reviewed(r.visual),
      'split review incomplete (' + r.status + ')');
    requireProof(receipt.receipts.admission_sha256 === entry.sha256 && receipt.receipts.admission_status === r.status &&
      receipt.receipts.finish_nape_sha256 === r.finish_nape_sha256,
      'layer IR receipts mismatch at admission');
    requireProof(r.plan === sources.get('plan.json') && r.reference === receipt.reference, 'split reference mismatch');
    for (const task of r.tasks) {
      requireProof(pending.delete(task), 'unexpected split review ' + task);
      const recipe = plan.tasks.find(t => t.id === task);
      const parts = recipe.layer_specs.map(([part]) => part);
      if (task === 'head_base') {
        requireProof(parts[1] === 'ears', 'missing ear slot');
        parts.splice(0, parts.length, 'face_complete', 'ears');
      }
      if (task === 'torso_foundation' && plan.semantic_pixel_counts?.neck_chest >= 800)
        requireProof(parts.includes('neck_chest_skin'), 'missing shoulder slot');
      for (const part of parts) {
        requireProof(r.inputs.some(i => i.instance === part), 'missing split input ' + part);
      }
    }
    for (const view of r.views)
      requireProof(r.visual.inspected.includes(view.instance), 'unreviewed view ' + view.instance);
    requireProof(r.inputs.length > 0, 'missing split inputs');
    for (const { instance, slot, override, sha256 } of r.inputs) {
      const actual = override ? overrides.get(instance) : sources.get('split_layers/' + slot);
      requireProof(sha256 && actual === sha256, 'mismatched split ' + instance);
      if (override) {
        const dirs = [work, path.dirname(work), path.join(project, 'work', id)];
        // The blink guide is a reference edit read only from the work parent.
        const file = instance === 'closed_eyes_guide'
          ? path.resolve(work, '..', 'overrides', 'closed_eyes.png')
          : dirs.map(d => path.join(d, 'overrides', instance + '.png')).filter(f => fs.existsSync(f)).at(-1);
        requireProof(file, 'missing override ' + instance);
        read(file, sha256);
        overrides.delete(instance);
      }
    }
  }
  requireProof(!pending.size && !overrides.size, 'unreviewed task or override');
  if (receipt.required.includes('back_hair')) {
    const rear = sources.get('post_split/back_hair_core.png');
    requireProof(rear && receipt.receipts.finish_nape_sha256 === rear, 'layer IR receipts mismatch at hair finish');
    const files = new Set(receipt.finish.map(f => path.basename(f.file)));
    requireProof(files.size === 4 && files.has('plate.png') && files.has('portrait.png') && files.has('prompt.txt') &&
      (files.has('paint.png') || files.has('square.png')) && new Set(receipt.finish.map(f => path.dirname(f.file))).size === 1,
      'missing admitted hair finish');
    receipt.finish.forEach(load);
  }
  return sources.get('stage0/orig_2k.png');
}

export function admitMotion(sha256, report, visual) {
  requireProof(report.sha256 === sha256 && report.ok === true && report.errors?.length === 0,
    'wrong bundle or failed motion probe');
  requireProof(reviewed(visual) && visual.motion_ok === true && visual.sha256 === sha256, 'missing or failed motion review');
}
