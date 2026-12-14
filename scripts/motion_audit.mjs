#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import { once } from 'node:events';
import { randomUUID, createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { lostLayers, paintIsolated } from './motion_metrics.mjs';
import { launchChromium } from './chromium.mjs';
import { parseK2DBundle } from '../stage/k2d/engine.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const read = file => JSON.parse(fs.readFileSync(file));

export function checkMotionTail(tail, modelHash, receiptHash, previous) {
  if (!modelHash || !receiptHash || tail.k2d_sha256 !== modelHash || tail.receipt_sha256 !== receiptHash)
    throw Error('Model or frozen admission changed');
  if (tail.motion_audit_sha256 === null) return;
  if (!previous || tail.motion_audit_sha256 !== digest(previous)) throw Error('Motion audit digest mismatch');
  const motion = JSON.parse(previous);
  if (
    motion.sha256 !== modelHash ||
    motion.ok !== true ||
    motion.errors?.length !== 0 ||
    motion.metrics?.relight?.ok !== true ||
    motion.receipt_sha256 !== receiptHash
  )
    throw Error('Invalid prior motion audit');
}

function releaseEvidence(file, model, hash, values) {
  const { psd, 'work-dir': work } = values;
  const bin = path.join(root, process.platform === 'win32' ? 'live2d-forge.exe' : 'live2d-forge');
  execFileSync(bin, ['admit-assembly', psd, work, root, path.parse(psd).name, model.admission?.receipt ?? '', model.admission?.psd ?? '']);
  const receipt = read(psd + '.admission.json');
  const r = receipt.receipts;
  if (model.pipeline !== 'nb3' || r.admission_status !== 'PASS' || !r.verify_sha256) throw Error('Unverified assembly');
  const proof = read(psd + '.verify.json');
  if (
    proof.visual?.strict_pass !== true ||
    proof.visual.pass !== true ||
    proof.visual.vlm_skipped ||
    proof.visual.status === 'SKIPPED' ||
    proof.integrity?.ok !== true ||
    proof.assembly_psd_sha256 !== model.admission.psd ||
    proof.layer_ir_sha256 !== receipt.layer_ir_sha256 ||
    proof.admission_sha256 !== r.admission_sha256
  )
    throw Error('Invalid verification');
  if (
    r.admission_sha256 !== digest(fs.readFileSync(path.join(work, 'audit/admission.json'))) ||
    (receipt.finish.length &&
      r.finish_nape_sha256 !== digest(fs.readFileSync(path.join(work, 'post_split/back_hair_core.png'))))
  )
    throw Error('Stale finish or post-split admission');
  const tail = read(file + '.receipts.json');
  const report = path.resolve(values.out, hash, 'report.json');
  checkMotionTail(tail, hash, model.admission.receipt, fs.existsSync(report) && fs.readFileSync(report));
  return tail;
}

function pigmentation() {
  const output = execFileSync('pionc', ['test', '--filter', 'counterfactual'], { cwd: root, encoding: 'utf8' });
  const trials = [...output.matchAll(/^OWNERSHIP (\d+) (\d+) (\d+) (\d+) (\d+)/gm)].map(m => {
    const [gap, response, added, alpha, premul] = m.slice(1).map(Number);
    return { gap, response, added, alpha, premul, ok: paintIsolated(response, added, alpha, premul) };
  });
  if (![0, 6].every(g => trials.some(t => t.gap === g))) throw Error('Missing packing trial');
  return trials;
}

async function evaluate(url) {
  const { ws, close } = await launchChromium(600, 600);
  try {
    let id = 0;
    const send = (method, params) =>
      new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(Error(method + ' timeout')), 90000);
        const onMessage = event => {
          const msg = JSON.parse(event.data);
          if (msg.id !== id) return;
          ws.removeEventListener('message', onMessage);
          clearTimeout(timer);
          const error =
            msg.error?.message ||
            msg.result?.exceptionDetails?.exception?.description ||
            msg.result?.exceptionDetails?.text;
          if (error) reject(Error(error));
          else resolve(msg.result);
        };
        ws.addEventListener('message', onMessage);
        ws.send(JSON.stringify({ id: ++id, method, params }));
      });
    await send('Page.enable');
    const loaded = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Page load timeout')), 15000);
      ws.addEventListener('message', e => {
        if (JSON.parse(e.data).method === 'Page.loadEventFired') {
          clearTimeout(timer);
          resolve();
        }
      });
    });
    await send('Page.navigate', { url });
    await loaded;
    const res = await send('Runtime.evaluate', {
      expression: "import('./motion_probe.mjs').then(m => m.run())",
      awaitPromise: true,
      returnByValue: true,
    });
    return res.result.value;
  } finally {
    ws.close();
    await close();
  }
}

async function audit(file, values) {
  const assets = new Map();
  const prefix = '/' + randomUUID() + '/';
  const add = (name, type, data) => assets.set(prefix + name, [type, data]);
  for (const name of fs.readdirSync(root + 'stage/k2d').filter(n => n.endsWith('.js') || n.endsWith('.wasm')))
    add(name, name.endsWith('.wasm') ? 'application/wasm' : 'text/javascript', fs.readFileSync(root + 'stage/k2d/' + name));
  for (const name of ['motion_probe.mjs', 'motion_metrics.mjs', 'motion_light.mjs'])
    add(name, 'text/javascript', fs.readFileSync(root + 'scripts/' + name));
  const bytes = file && fs.readFileSync(file);
  let guide, model, tail;
  const hash = bytes && digest(bytes);
  if (bytes) {
    add('model', 'application/octet-stream', bytes);
    model = parseK2DBundle(bytes).model;
    if (values.release) tail = releaseEvidence(file, model, hash, values);
    const { name } = model;
    const auto = /^[a-zA-Z0-9_-]+$/.test(name) && root + 'stage/expressions/' + name + '.json';
    if (model.surfaceVersion !== 1) {
      const map = root + 'stage/relight_maps/' + name;
      const base = values.maps || (auto && fs.existsSync(map + '_tripo_normals.webp') ? map + '_tripo' : map);
      for (const key of ['normal', 'depth', 'material']) {
        const file = base + (key === 'normal' ? '_normals' : '_' + key) + '.webp';
        add('map-' + key, 'image/webp', (auto || values.maps) && fs.existsSync(file) ? fs.readFileSync(file) : null);
      }
    }
    guide = values.guide || (auto && fs.existsSync(auto) && auto);
    if (guide) {
      add('guide.json', 'application/json', fs.readFileSync(guide));
      add('guide.png', 'image/png', fs.readFileSync(guide.replace(/\.json$/, '.png')));
    }
  }
  add('', 'text/html', '<!doctype html><title>Motion audit</title>');
  const server = http.createServer((req, res) => {
    const asset = assets.get(req.url.split('?')[0]);
    if (!asset) return res.writeHead(404).end();
    if (!asset[1]) return res.writeHead(204).end();
    res.writeHead(200, { 'content-type': asset[0], 'cache-control': 'no-store' }).end(asset[1]);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const mode = bytes ? (guide ? 'guide' : 'motion') : 'light';
    const report = await evaluate(
      'http://127.0.0.1:' + server.address().port + prefix + '?' + mode + (bytes && values.relight ? '&relight' : ''),
    );
    if (bytes) {
      report.sha256 = hash;
      if (tail) report.receipt_sha256 = tail.receipt_sha256;
      if (values.relight) {
        if (model.surfaceVersion === 1) {
          const start = 8 + bytes.readUInt32LE(4);
          const surface = createHash('sha256');
          for (const { surface: { form, strand } } of model.layers) {
            for (const { off, len } of strand ? [form, strand] : [form])
              surface.update(bytes.subarray(start + off, start + off + len));
          }
          report.maps = { surface: surface.digest('hex') };
        } else report.maps = Object.fromEntries(
          ['normal', 'depth', 'material'].map(key => {
            const bytes = assets.get(prefix + 'map-' + key)[1];
            return [key, bytes ? digest(bytes) : null];
          }),
        );
        report.ok &&= report.metrics?.relight?.ok === true;
      }
      if (values.baseline) {
        const before = parseK2DBundle(fs.readFileSync(values.baseline)).model;
        for (const name of lostLayers(before.layers, model.layers)) report.errors.push('lost layer: ' + name);
        report.ok &&= !report.errors.length;
      }
    } else {
      report.paint = pigmentation();
      report.ok &&= report.paint.every(t => t.ok);
    }
    const dir = path.resolve(values.out, report.sha256 || 'counterfactual');
    fs.mkdirSync(dir, { recursive: true });
    for (const crop of report.crops || []) {
      fs.writeFileSync(path.join(dir, crop.file), Buffer.from(crop.png.split(',')[1], 'base64'));
      delete crop.png;
    }
    const result = JSON.stringify(report, null, 2);
    fs.writeFileSync(path.join(dir, 'report.json'), result);
    if (tail) {
      if (digest(fs.readFileSync(file)) !== hash) throw Error('Model changed during audit');
      const next = { ...tail, motion_audit_sha256: report.ok ? digest(result) : null };
      fs.writeFileSync(file + '.receipts.json', JSON.stringify(next, null, 2) + '\n');
    }
    console.log(JSON.stringify(report));
    if (!report.ok) process.exitCode = 1;
  } finally {
    server.close();
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { positionals: models, values } = parseArgs({
    allowPositionals: true,
    options: {
      release: { type: 'boolean' },
      psd: { type: 'string' },
      'work-dir': { type: 'string' },
      maps: { type: 'string' },
      relight: { type: 'boolean' },
      out: { type: 'string' },
      baseline: { type: 'string' },
      guide: { type: 'string' },
      'audit-counterfactual': { type: 'boolean' },
    },
  });
  const counter = values['audit-counterfactual'];
  if (!values.out || (!counter && !models.length))
    throw Error(
      'Usage: node scripts/motion_audit.mjs --out DIR [--relight] [--maps PREFIX] [--release --psd FILE --work-dir NB3_DIR] [--audit-counterfactual] [--baseline MODEL.k2d] [--guide FILE.json] [MODEL.k2d ...]',
    );
  if (values.release) {
    if (models.length !== 1 || !values.psd || !values['work-dir'] || counter)
      throw Error('Release requires one bundle, --psd and --work-dir');
    values.relight = true;
  }
  if (counter) await audit(null, values);
  for (const file of models) await audit(file, values);
}
