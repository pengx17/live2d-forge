import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';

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
  const overrides = new Map(receipt.overrides.map(o => [o.instance, o.sha256]));
  const pending = new Set(receipt.required);
  requireProof(pending.has('head_base') && sources.has('plan.json') && sources.has('stage0/orig_2k.png'), 'missing split plan');
  for (const entry of receipt.reports) {
    const r = JSON.parse(load(entry));
    requireProof(r.status === 'PASS' && r.strict_pass === true && r.vlm_skipped === false && reviewed(r.visual),
      'split review incomplete (' + r.status + ')');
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
        const file = dirs.map(d => path.join(d, 'overrides', instance + '.png')).filter(f => fs.existsSync(f)).at(-1);
        requireProof(file, 'missing override ' + instance);
        read(file, sha256);
        overrides.delete(instance);
      }
    }
  }
  requireProof(!pending.size && !overrides.size, 'unreviewed task or override');
  if (receipt.required.includes('back_hair')) {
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
