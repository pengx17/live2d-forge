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
const { positionals: models, values } = parseArgs({
  allowPositionals: true,
  options: {
    out: { type: 'string' },
    baseline: { type: 'string' },
    guide: { type: 'string' },
    'audit-counterfactual': { type: 'boolean' },
  },
});
const counter = values['audit-counterfactual'];
if (!values.out || (!counter && !models.length))
  throw Error(
    'Usage: node scripts/motion_audit.mjs --out DIR [--audit-counterfactual] [--baseline MODEL.k2d] [--guide FILE.json] [MODEL.k2d ...]',
  );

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

async function audit(file) {
  const assets = new Map();
  const prefix = '/' + randomUUID() + '/';
  const add = (name, type, data) => assets.set(prefix + name, [type, data]);
  for (const name of fs.readdirSync(root + 'stage/k2d').filter(n => n.endsWith('.js')))
    add(name, 'text/javascript', fs.readFileSync(root + 'stage/k2d/' + name));
  for (const name of ['motion_probe.mjs', 'motion_metrics.mjs', 'motion_light.mjs'])
    add(name, 'text/javascript', fs.readFileSync(root + 'scripts/' + name));
  const bytes = file && fs.readFileSync(file);
  let guide, model;
  if (bytes) {
    add('model', 'application/octet-stream', bytes);
    model = parseK2DBundle(bytes).model;
    const { name } = model;
    const auto = /^[a-zA-Z0-9_-]+$/.test(name) && root + 'stage/expressions/' + name + '.json';
    const map = root + 'stage/relight_maps/' + name;
    const base = fs.existsSync(map + '_tripo_normals.webp') ? map + '_tripo' : map;
    for (const key of ['normal', 'depth', 'material']) {
      const file = base + (key === 'normal' ? '_normals' : '_' + key) + '.webp';
      add('map-' + key, 'image/webp', auto && fs.existsSync(file) ? fs.readFileSync(file) : null);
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
    const report = await evaluate('http://127.0.0.1:' + server.address().port + prefix + '?' + mode);
    if (bytes) {
      report.sha256 = createHash('sha256').update(bytes).digest('hex');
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
    fs.writeFileSync(path.join(dir, 'report.json'), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report));
    if (!report.ok) process.exitCode = 1;
  } finally {
    server.close();
  }
}

if (counter) await audit(null);
for (const file of models) await audit(file);
