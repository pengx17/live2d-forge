import { readFileSync, writeFileSync } from 'node:fs';
import { parseK2DBundle } from '../stage/k2d/engine.js';

const [base, candidate, output] = process.argv.slice(2);
if (!output) throw new Error('Usage: node scripts/refit_hair.mjs current.k2d rebuilt.k2d result.k2d');
const source = parseK2DBundle(readFileSync(base));
const rebuilt = parseK2DBundle(readFileSync(candidate));
const model = source.model;
const next = rebuilt.model;
for (const key of ['name', 'pipeline', 'size', 'headRestRoll', 'head3dMode', 'hairRigid']) {
  if (JSON.stringify(model[key]) !== JSON.stringify(next[key])) throw new Error('Incompatible ' + key);
}
const hair = m => [...Object.keys(m.hairClumps ?? {}), ...(m.hairRigid ?? [])].sort();
if (!model.hairClumps || !next.hairClumps || JSON.stringify(hair(model)) !== JSON.stringify(hair(next))) {
  throw new Error('Hair layout changed. Rebuild the whole rig.');
}
const names = new Set(hair(model));
model.hairClumps = next.hairClumps;
let off = 0;
const textures = model.layers.map(layer => {
  const bundle = names.has(layer.name) ? rebuilt : source;
  const src = bundle === source ? layer : next.layers.find(other => other.name === layer.name && other.path === layer.path);
  if (!src || src.id !== layer.id) throw new Error('Incompatible layer ' + layer.name);
  const start = bundle.payloadBase + src.off;
  const data = bundle.bytes.subarray(start, start + src.len);
  Object.assign(layer, src, { off });
  off += data.length;
  return data;
});
const meta = Buffer.from(JSON.stringify(model));
const header = Buffer.from(source.bytes.subarray(0, 8));
header.writeUInt32LE(meta.length, 4);
writeFileSync(output, Buffer.concat([header, meta, ...textures]), { flag: 'wx' });
