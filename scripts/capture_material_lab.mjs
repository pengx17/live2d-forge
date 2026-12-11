#!/usr/bin/env node
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.k2d': 'application/octet-stream',
  '.mp3': 'audio/mpeg',
  '.woff2': 'font/woff2',
};

function findChromium() {
  const roots = [
    path.join(os.homedir(), 'Library/Caches/ms-playwright'),
    path.join(os.homedir(), '.cache/ms-playwright'),
  ];
  const hits = [];
  for (const r of roots) {
    if (!fs.existsSync(r)) continue;
    for (const d of fs.readdirSync(r)) {
      if (!d.startsWith('chromium_headless_shell-')) continue;
      const p1 = path.join(r, d);
      for (const sub of fs.readdirSync(p1)) {
        const bin = path.join(p1, sub, 'chrome-headless-shell');
        if (fs.existsSync(bin)) hits.push(bin);
      }
    }
  }
  if (hits.length) return hits.sort().at(-1);
  for (const cand of ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/chromium']) {
    if (fs.existsSync(cand)) return cand;
  }
  throw new Error('No Chrome/Chromium binary found');
}

class Cdp {
  constructor(ws) {
    this.ws = ws; this.id = 0; this.pending = new Map(); this.errors = [];
    ws.addEventListener('message', (ev) => {
      const m = JSON.parse(String(ev.data));
      if (m.id && this.pending.has(m.id)) {
        const { resolve, reject } = this.pending.get(m.id);
        this.pending.delete(m.id);
        if (m.error) reject(new Error(m.error.message || JSON.stringify(m.error)));
        else resolve(m.result);
      } else if (m.method === 'Runtime.consoleAPICalled' && m.params?.type === 'error') {
        const txt = (m.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        this.errors.push(`[console.error] ${txt}`);
      } else if (m.method === 'Runtime.exceptionThrown') {
        const d = m.params?.exceptionDetails;
        this.errors.push(`[exception] ${d?.exception?.description || d?.text || 'unknown'}`);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evalJs(expr) {
    const res = await this.send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || JSON.stringify(res.exceptionDetails));
    }
    return res.result?.value;
  }
  async waitFor(expr, timeoutMs = 30000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeoutMs) {
      if (await this.evalJs(expr)) return;
      await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error(`Timeout waiting for ${expr}`);
  }
  async shotBuf(format = 'png', quality = 95) {
    const params = format === 'jpeg' ? { format: 'jpeg', quality } : { format: 'png' };
    const r = await this.send('Page.captureScreenshot', params);
    return Buffer.from(r.data, 'base64');
  }
  async shotStable(outPath) {
    let b1 = await this.shotBuf('png');
    for (let k = 0; k < 2; k++) {
      const b2 = await this.shotBuf('png');
      if (Math.abs(b2.length - b1.length) <= 64) { b1 = b2; break; }
      b1 = b2;
    }
    fs.writeFileSync(outPath, b1);
    return b1.length;
  }
  close() { try { this.ws.close(); } catch {} }
}

async function launchBrowser(w, h, dpr = 2) {
  const bin = findChromium();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mat-lab-'));
  const isShell = path.basename(bin).includes('headless-shell');
  const args = [
    ...(isShell ? [] : ['--headless=new']),
    '--remote-debugging-port=0',
    `--user-data-dir=${userDataDir}`,
    '--no-sandbox',
    '--disable-gpu-sandbox',
    '--enable-unsafe-webgpu',
    '--use-angle=metal',
    '--disable-checker-imaging',
    '--run-all-compositor-stages-before-draw',
    '--force-gpu-mem-available-mb=6000',
    `--window-size=${w},${h}`,
    'about:blank',
  ];
  const proc = spawn(bin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  let stderr = '';
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Chrome timeout: ${stderr}`)), 15000);
    proc.stderr.on('data', (c) => {
      stderr += c.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { clearTimeout(timer); resolve(m[1]); }
    });
    proc.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Chrome exited ${code}: ${stderr}`)); });
  });
  const port = new URL(wsUrl).port;
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((t) => t.type === 'page') || targets[0];
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
  const cdp = new Cdp(ws);
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  await cdp.send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: dpr, mobile: false });
  return {
    cdp,
    close: () => {
      cdp.close();
      try { proc.kill('SIGTERM'); } catch {}
      try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
    },
  };
}

function startServer(rootDir) {
  return new Promise((resolve) => {
    const s = http.createServer((req, res) => {
      const u = new URL(req.url, 'http://127.0.0.1').pathname;
      let fp = path.join(rootDir, decodeURIComponent(u));
      if (fs.existsSync(fp) && fs.statSync(fp).isDirectory()) fp = path.join(fp, 'index.html');
      if (!fs.existsSync(fp)) { res.writeHead(404); res.end('404'); return; }
      const ext = path.extname(fp).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Cache-Control': 'no-store' });
      fs.createReadStream(fp).pipe(res);
    });
    s.listen(0, '127.0.0.1', () => resolve(s));
  });
}

async function makeGrid(cdp, items, cols, rows, cellW, cellH, outPath, headerText = '') {
  const payload = items.map((it) => ({
    label: it.label,
    src: 'data:image/png;base64,' + fs.readFileSync(it.file).toString('base64'),
  }));
  const hdrH = headerText ? 54 : 0;
  const dataUrl = await cdp.evalJs(`(async () => {
    const items = ${JSON.stringify(payload)};
    const cols = ${cols}, rows = ${rows}, cw = ${cellW}, ch = ${cellH}, hdrH = ${hdrH};
    const c = document.createElement('canvas');
    c.width = cols * cw; c.height = rows * ch + hdrH;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#0e0d14';
    ctx.fillRect(0, 0, c.width, c.height);
    if (hdrH > 0) {
      ctx.fillStyle = '#171522';
      ctx.fillRect(0, 0, c.width, hdrH);
      ctx.font = '600 22px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#f2e8dc';
      ctx.fillText(${JSON.stringify(headerText)}, 20, 35);
    }
    for (let i = 0; i < items.length; i++) {
      const im = new Image();
      await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = items[i].src; });
      const x = (i % cols) * cw, y = hdrH + Math.floor(i / cols) * ch;
      ctx.drawImage(im, x, y, cw, ch);
      ctx.strokeStyle = 'rgba(255,235,210,0.18)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, cw - 2, ch - 2);
      ctx.font = '600 19px -apple-system, BlinkMacSystemFont, monospace';
      const tw = ctx.measureText(items[i].label).width;
      ctx.fillStyle = 'rgba(10,10,16,0.78)';
      ctx.fillRect(x + 12, y + 12, tw + 22, 34);
      ctx.fillStyle = '#faf6f0';
      ctx.fillText(items[i].label, x + 23, y + 36);
    }
    return c.toDataURL('image/png');
  })()`);
  fs.writeFileSync(outPath, Buffer.from(dataUrl.slice(dataUrl.indexOf(',') + 1), 'base64'));
}

async function renderShot(cdp, outPath, { mood, lantern, matfx, particles = 0, viewX = 0, viewY = 0, zoom = 1.8, pose = {} }) {
  await cdp.evalJs(`(async () => {
    window.__relight.setMatFx({ enabled: ${matfx ? 'true' : 'false'}, particles: ${particles} });
    window.__relight.setMood(${JSON.stringify(mood)});
    ${lantern ? `window.__relight.setLantern(true, ${lantern[0]}, ${lantern[1]});` : 'window.__relight.setLantern(false);'}
    window.__relight.resetParticles();
    const p = window.__p2l;
    window.__reset1999();
    if (p) { p.reset(); p.view.zoom = ${zoom}; p.view.x = ${viewX}; p.view.y = ${viewY}; }
    const ov = Object.assign({ mouse: [0, 0], noBreath: true, breeze: false }, ${JSON.stringify(pose)});
    for (let i = 0; i < 8; i++) window.__step1999(1/60, ov, true);
    await window.__k2d.gpu.device.queue.onSubmittedWorkDone();
  })()`);
  await new Promise((r) => setTimeout(r, 40));
  await cdp.shotStable(outPath);
}

async function benchFrames(cdp, matfx, mood) {
  return await cdp.evalJs(`(async () => {
    window.__relight.setMatFx({ enabled: ${matfx ? 'true' : 'false'}, particles: ${matfx ? 1 : 0} });
    window.__relight.setMood(${JSON.stringify(mood)});
    const p = window.__p2l;
    if (p) { p.view.zoom = 1.0; p.view.x = 0; p.view.y = 18; }
    for (let i = 0; i < 10; i++) window.__step1999(1/60, { mouse: [0, 0], noBreath: true, breeze: true }, true);
    const gpu = window.__k2d.gpu.device;
    const t0 = performance.now();
    const N = 60;
    for (let i = 0; i < N; i++) {
      const a = (i / N) * Math.PI * 2;
      window.__relight.setLantern(true, 0.5 + 0.25 * Math.cos(a), 0.35 + 0.14 * Math.sin(a));
      window.__step1999(1/60, { mouse: [0.3 * Math.sin(a), 0.1 * Math.cos(a)], noBreath: true, breeze: true }, true);
    }
    await gpu.queue.onSubmittedWorkDone();
    const totalMs = performance.now() - t0;
    return { frames: N, avgMsPerFrame: +(totalMs / N).toFixed(3), stats: window.__relight.getFrameStats() };
  })()`);
}

function getChoreography(tSec) {
  const sstep = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  let mood = 'candle';
  let zoom = 1.90, viewX = 0, viewY = 235;
  let lanOn = true;
  let lanX = 0.5, lanY = 0.38;
  let yaw = 0, pitch = 0, roll = 0, eyeOpen = 1.0;
  let breeze = false;

  if (tSec < 3.6) {
    mood = 'candle';
    const u = tSec / 3.6;
    const ang = u * Math.PI * 2.0;
    zoom = 1.92; viewX = 0; viewY = 235;
    lanX = 0.50 + 0.28 * Math.cos(ang - 0.5);
    lanY = 0.36 + 0.15 * Math.sin(ang - 0.5);
    yaw = 14 * Math.sin(ang * 0.85);
    pitch = -3.5 * Math.cos(ang * 0.7);
    roll = 2.0 * Math.sin(ang * 0.6);
    const b1 = Math.abs(tSec - 1.75);
    if (b1 < 0.14) eyeOpen = Math.max(0.05, b1 / 0.14);
  } else if (tSec < 7.2) {
    mood = 'golden';
    breeze = true;
    const u = (tSec - 3.6) / 3.6;
    const ang = u * Math.PI * 1.8;
    zoom = 1.62 + 0.16 * sstep(0.15, 0.85, u);
    viewX = 0;
    viewY = 120 + 60 * sstep(0.15, 0.85, u);
    lanOn = u > 0.20;
    lanX = 0.24 + 0.52 * u;
    lanY = 0.42 - 0.12 * Math.sin(u * Math.PI);
    yaw = -12 * Math.cos(ang);
    pitch = 2.0 * Math.sin(ang * 1.2);
    roll = -2.2 * Math.sin(ang * 0.8);
    const b2 = Math.abs(tSec - 5.4);
    if (b2 < 0.14) eyeOpen = Math.max(0.05, b2 / 0.14);
  } else {
    mood = 'moon';
    const u = (tSec - 7.2) / 3.8;
    const ang = u * Math.PI * 2.0;
    zoom = 2.32; viewX = 0; viewY = 340;
    lanOn = true;
    lanX = 0.50 + 0.26 * Math.sin(ang);
    lanY = 0.33 + 0.13 * Math.cos(ang);
    yaw = 15 * Math.sin(ang * 0.9);
    pitch = -6.5 * Math.sin(u * Math.PI);
    roll = 2.5 * Math.sin(ang * 0.65);
    const b3 = Math.abs(tSec - 9.0);
    if (b3 < 0.16) eyeOpen = Math.max(0.04, b3 / 0.16);
  }
  return { mood, zoom, viewX, viewY, lanOn, lanX, lanY, yaw, pitch, roll, eyeOpen, breeze };
}

async function captureVideoPass(cdp, outDir, matfx, totalSec = 11.0, fps = 60) {
  fs.mkdirSync(outDir, { recursive: true });
  const totalFrames = Math.round(totalSec * fps);
  const dt = 1 / fps;
  await cdp.evalJs(`(() => {
    window.__relight.setMatFx({ enabled: ${matfx ? 'true' : 'false'}, particles: ${matfx ? 1 : 0} });
    window.__relight.resetParticles();
    window.__reset1999();
    if (window.__p2l) window.__p2l.reset();
  })()`);

  let curMood = '';
  let prevLen = 0;
  let badDrops = 0;
  for (let i = 0; i < totalFrames; i++) {
    const tSec = i * dt;
    const ch = getChoreography(tSec);
    const moodSwitch = ch.mood !== curMood;
    curMood = ch.mood;
    await cdp.evalJs(`(async () => {
      ${moodSwitch ? `window.__relight.setMood(${JSON.stringify(ch.mood)});` : ''}
      ${ch.lanOn ? `window.__relight.setLantern(true, ${ch.lanX.toFixed(4)}, ${ch.lanY.toFixed(4)});` : 'window.__relight.setLantern(false);'}
      const p = window.__p2l;
      if (p) { p.view.zoom = ${ch.zoom.toFixed(4)}; p.view.x = ${ch.viewX.toFixed(2)}; p.view.y = ${ch.viewY.toFixed(2)}; }
      const ov = {
        exactYawDeg: ${ch.yaw.toFixed(3)},
        exactPitchDeg: ${ch.pitch.toFixed(3)},
        exactRollDeg: ${ch.roll.toFixed(3)},
        eyeOpen: ${ch.eyeOpen.toFixed(3)},
        mouse: [${(ch.yaw / 30).toFixed(3)}, ${(-ch.pitch / 25).toFixed(3)}],
        noBreath: false,
        breeze: ${ch.breeze ? 'true' : 'false'},
      };
      window.__step1999(${dt}, ov, true);
      await window.__k2d.gpu.device.queue.onSubmittedWorkDone();
    })()`);
    const buf = await cdp.shotBuf('png');
    if (buf.length < 15000) badDrops++;
    if (prevLen > 0 && !moodSwitch && buf.length < prevLen * 0.45) badDrops++;
    prevLen = buf.length;
    const fn = path.join(outDir, `f_${String(i).padStart(4, '0')}.png`);
    fs.writeFileSync(fn, buf);
  }
  return { totalFrames, badDrops };
}

function scanAdjacentPsnr(framesDir, count, cutFrames = []) {
  const cutSet = new Set(cutFrames);
  const r = spawnSync('ffmpeg', [
    '-framerate', '60', '-i', path.join(framesDir, 'f_%04d.png'),
    '-framerate', '60', '-start_number', '1', '-i', path.join(framesDir, 'f_%04d.png'),
    '-filter_complex', `[0:v]trim=end_frame=${count - 1},setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=${count - 1},setpts=PTS-STARTPTS[b];[a][b]psnr=stats_file=-`,
    '-f', 'null', '-',
  ], { encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 });
  if (r.status !== 0) throw new Error('PSNR scan failed: ' + (r.stderr || '').slice(-400));
  let minNonCut = 999;
  let minNonCutFrame = -1;
  const lowFrames = [];
  for (const line of (r.stdout || '').split('\n')) {
    const m = line.match(/n:(\d+).*psnr_avg:([0-9.inf]+)/);
    if (!m) continue;
    const idx = Number(m[1]);
    const psnr = m[2] === 'inf' ? 99 : Number(m[2]);
    if (cutSet.has(idx) || cutSet.has(idx + 1) || cutSet.has(idx - 1)) continue;
    if (psnr < minNonCut) { minNonCut = psnr; minNonCutFrame = idx; }
    if (psnr < 22.0) lowFrames.push({ frame: idx, psnr });
  }
  return { minNonCutPsnr: +minNonCut.toFixed(2), minNonCutFrame, badFrames: lowFrames.length, lowFrames: lowFrames.slice(0, 5) };
}

async function main() {
  const args = process.argv.slice(2);
  let root = process.cwd();
  let outDir = '/tmp/shader_lab_deliverables';
  let withVideo = false;
  let videoOnly = false;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--root' && args[i + 1]) root = path.resolve(args[++i]);
    else if (args[i] === '--out' && args[i + 1]) outDir = path.resolve(args[++i]);
    else if (args[i] === '--video') withVideo = true;
    else if (args[i] === '--video-only') { withVideo = true; videoOnly = true; }
  }
  fs.mkdirSync(outDir, { recursive: true });
  const framesDir = path.join(outDir, 'frames');
  fs.mkdirSync(framesDir, { recursive: true });

  const syncR = spawnSync(process.execPath, [path.join(root, 'scripts', 'site.mjs'), 'sync', '--root', root], { stdio: 'inherit' });
  if (syncR.status !== 0) throw new Error('site sync failed');

  const srv = await startServer(path.join(root, 'pages_dist'));
  const port = srv.address().port;
  const br = await launchBrowser(480, 480, 2);
  const { cdp } = br;

  try {
    const url = `http://127.0.0.1:${port}/stage/index.html?char=oc_celeste&mood=candle&idle=0`;
    await cdp.send('Page.navigate', { url });
    await cdp.waitFor('window.__getStageStatus && window.__getStageStatus().hasPlayer && window.__getStageStatus().loaderHidden', 30000);
    await new Promise((r) => setTimeout(r, 700));
    await cdp.evalJs(`(() => {
      const s = document.createElement('style');
      s.textContent = 'header.topbar, footer.dock, #cinema-bar, #subtitle-pill, #live-drawer, #more-drawer { display: none !important; } body, #stage-wrap { background: #12111a !important; }';
      document.head.appendChild(s);
    })()`);

    const report = {
      outDir,
      mapSrc: await cdp.evalJs('window.__relight.getMapSource()'),
      hasMaps: await cdp.evalJs('window.__p2l.hasRelightMaps()'),
      flowCount: await cdp.evalJs('Object.keys(window.__k2d.getFlowFields()).length'),
    };

    if (!videoOnly) {
      const jewelShots = [
        { id: 'hairpin', title: 'Pearl & Gold Hairpin (Moon)', mood: 'moon', lantern: [0.68, 0.30], zoom: 5.6, viewX: -275, viewY: 960, pose: { exactYawDeg: -10, exactPitchDeg: 2, exactRollDeg: -2, eyeOpen: 1 } },
        { id: 'earring_a', title: 'Sapphire Earring · Angle A', mood: 'candle', lantern: [0.28, 0.36], zoom: 6.4, viewX: -235, viewY: 715, pose: { exactYawDeg: -14, exactPitchDeg: 2, exactRollDeg: 0, eyeOpen: 1 } },
        { id: 'necklace', title: 'Sapphire Pendant · Angle B', mood: 'golden', lantern: [0.66, 0.38], zoom: 6.2, viewX: -35, viewY: 365, pose: { exactYawDeg: 14, exactPitchDeg: -2, exactRollDeg: 0, eyeOpen: 1 } },
        { id: 'bangle', title: 'Brushed Gold Bangle (Candle)', mood: 'candle', lantern: [0.64, 0.50], zoom: 6.0, viewX: -390, viewY: -775, pose: { exactYawDeg: 4, exactPitchDeg: 0, exactRollDeg: 0, eyeOpen: 1 } },
      ];
      const s1Items = [];
      for (const fx of [false, true]) {
        for (const sh of jewelShots) {
          const fp = path.join(framesDir, `s1_${sh.id}_${fx ? 'fx' : 'base'}.png`);
          await renderShot(cdp, fp, { ...sh, matfx: fx, particles: 0 });
          s1Items.push({ file: fp, label: `${fx ? 'Shader-Lab' : 'Baseline'} · ${sh.title}` });
        }
      }
      await makeGrid(cdp, s1Items, 4, 2, 640, 640, path.join(outDir, 'sheet1_jewelry_4x.png'), 'Sheet 1 · Jewelry 4x Macro (Top: Baseline ?matfx=0 | Bottom: Shader-Lab ?matfx=1 · Tripo 2K PBR)');

      const faceMoods = [
        { id: 'golden', label: 'Golden', mood: 'golden', lantern: null, pose: { exactYawDeg: 14, exactPitchDeg: -4, exactRollDeg: 0, eyeOpen: 0.92 } },
        { id: 'candle', label: 'Candle', mood: 'candle', lantern: null, pose: { exactYawDeg: -10, exactPitchDeg: -3, exactRollDeg: 0, eyeOpen: 0.96 } },
        { id: 'moon', label: 'Moon', mood: 'moon', lantern: null, pose: { exactYawDeg: 12, exactPitchDeg: -5, exactRollDeg: 0, eyeOpen: 0.90 } },
        { id: 'lantern', label: 'Lantern', mood: 'candle', lantern: [0.30, 0.34], pose: { exactYawDeg: -14, exactPitchDeg: -2, exactRollDeg: 0, eyeOpen: 1.0 } },
      ];
      const s2Items = [];
      for (const fx of [false, true]) {
        for (const m of faceMoods) {
          const fp = path.join(framesDir, `s2_${m.id}_${fx ? 'fx' : 'base'}.png`);
          await renderShot(cdp, fp, { mood: m.mood, lantern: m.lantern, matfx: fx, particles: 0, zoom: 2.35, viewX: 0, viewY: 345, pose: m.pose });
          s2Items.push({ file: fp, label: `${fx ? 'Shader-Lab' : 'Baseline'} · ${m.label}` });
        }
      }
      await makeGrid(cdp, s2Items, 4, 2, 640, 640, path.join(outDir, 'sheet2_hair_eye_4mood_2x.png'), 'Sheet 2 · Kajiya-Kay Hair + Bangs Cast Shadow + Glass Eyes (Top: Baseline | Bottom: Shader-Lab)');

      const matViews = [
        { id: 'knit_golden', title: 'Knit Cardigan & Silk (Golden)', mood: 'golden', lantern: null, zoom: 2.15, viewX: 15, viewY: 60, pose: { exactYawDeg: 6, exactPitchDeg: 0, exactRollDeg: 0, eyeOpen: 1 } },
        { id: 'knit_candle', title: 'Knit Sleeve & Braid (Candle)', mood: 'candle', lantern: [0.24, 0.45], zoom: 2.35, viewX: 95, viewY: 15, pose: { exactYawDeg: -6, exactPitchDeg: 0, exactRollDeg: 0, eyeOpen: 1 } },
        { id: 'skin_moon', title: 'Collarbone Skin & Silk (Moon)', mood: 'moon', lantern: null, zoom: 2.55, viewX: -15, viewY: 165, pose: { exactYawDeg: 10, exactPitchDeg: 0, exactRollDeg: 0, eyeOpen: 1 } },
        { id: 'full_candle', title: 'Full Silhouette + Embers (Candle)', mood: 'candle', lantern: [0.30, 0.36], zoom: 1.05, viewX: 0, viewY: 18, pose: { exactYawDeg: -8, exactPitchDeg: 2, exactRollDeg: 0, eyeOpen: 1 } },
      ];
      const s3Items = [];
      for (const fx of [false, true]) {
        for (const mv of matViews) {
          const fp = path.join(framesDir, `s3_${mv.id}_${fx ? 'fx' : 'base'}.png`);
          await renderShot(cdp, fp, { ...mv, matfx: fx, particles: fx && mv.id === 'full_candle' ? 1 : 0 });
          s3Items.push({ file: fp, label: `${fx ? 'Shader-Lab' : 'Baseline'} · ${mv.title}` });
        }
      }
      await makeGrid(cdp, s3Items, 4, 2, 640, 640, path.join(outDir, 'sheet3_fabric_impasto_2x.png'), 'Sheet 3 · Knit Wool vs Silk Camisole vs Oil Skin Relief (Top: Baseline | Bottom: Shader-Lab)');

      // Verify ?relightSrc=nb3 switches cleanly without errors
      await cdp.evalJs(`window.__relight.setMapSource('nb3')`);
      await new Promise((r) => setTimeout(r, 400));
      report.nb3SwitchOk = (await cdp.evalJs(`window.__relight.getMapSource()`)) === 'nb3';
      await cdp.evalJs(`window.__relight.setMapSource('tripo')`);
      await new Promise((r) => setTimeout(r, 400));

      report.benchBase = await benchFrames(cdp, false, 'candle');
      report.benchFx = await benchFrames(cdp, true, 'candle');
    }

    if (withVideo) {
      const vidBaseDir = path.join(outDir, 'vid_base');
      const vidFxDir = path.join(outDir, 'vid_fx');
      const rBase = await captureVideoPass(cdp, vidBaseDir, false, 11.0, 60);
      const rFx = await captureVideoPass(cdp, vidFxDir, true, 11.0, 60);
      const cutFrames = [Math.round(3.6 * 60), Math.round(7.2 * 60)];
      const psnrBase = scanAdjacentPsnr(vidBaseDir, rBase.totalFrames, cutFrames);
      const psnrFx = scanAdjacentPsnr(vidFxDir, rFx.totalFrames, cutFrames);

      const overlayPath = path.join(outDir, 'video_overlay.png');
      const overlayUrl = await cdp.evalJs(`(() => {
        const c = document.createElement('canvas');
        c.width = 1920; c.height = 960;
        const ctx = c.getContext('2d');
        ctx.clearRect(0, 0, 1920, 960);
        ctx.fillStyle = 'rgba(255,235,210,0.28)';
        ctx.fillRect(959, 0, 2, 960);
        const drawPill = (x, text, col) => {
          ctx.font = '600 22px -apple-system, BlinkMacSystemFont, monospace';
          const tw = ctx.measureText(text).width;
          ctx.fillStyle = 'rgba(10,10,16,0.74)';
          ctx.fillRect(x, 18, tw + 28, 42);
          ctx.strokeStyle = 'rgba(255,230,200,0.28)';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x + 0.75, 18.75, tw + 26.5, 40.5);
          ctx.fillStyle = col;
          ctx.fillText(text, x + 14, 46);
        };
        drawPill(18, 'Baseline (?matfx=0)', '#e8e4dc');
        drawPill(978, 'Shader-Lab (?matfx=1 · Tripo 2K PBR)', '#ffe6c4');
        return c.toDataURL('image/png');
      })()`);
      fs.writeFileSync(overlayPath, Buffer.from(overlayUrl.slice(overlayUrl.indexOf(',') + 1), 'base64'));

      const mp4Path = path.join(outDir, 'material_lab_ab_60fps_2x.mp4');
      const ff = spawnSync('ffmpeg', [
        '-y',
        '-framerate', '60', '-i', path.join(vidBaseDir, 'f_%04d.png'),
        '-framerate', '60', '-i', path.join(vidFxDir, 'f_%04d.png'),
        '-i', overlayPath,
        '-filter_complex', '[0:v][1:v]hstack=inputs=2[ab];[ab][2:v]overlay=0:0[v]',
        '-map', '[v]',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', '60',
        '-movflags', '+faststart',
        mp4Path,
      ], { encoding: 'utf8' });
      if (ff.status !== 0) throw new Error('ffmpeg encode failed: ' + (ff.stderr || '').slice(-600));
      report.video = {
        mp4Path,
        sizeBytes: fs.statSync(mp4Path).size,
        rBase,
        rFx,
        psnrBase,
        psnrFx,
      };
    }

    report.errors = cdp.errors;
    console.log(JSON.stringify(report, null, 2));
    if (cdp.errors.length) process.exitCode = 1;
  } finally {
    br.close();
    srv.close();
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
