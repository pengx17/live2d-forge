#!/usr/bin/env node
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function findChromium() {
  const roots = [
    path.join(os.homedir(), "Library/Caches/ms-playwright"),
    path.join(os.homedir(), ".cache/ms-playwright"),
  ];
  const hits = [];
  for (const r of roots) {
    if (!fs.existsSync(r)) continue;
    for (const d of fs.readdirSync(r)) {
      if (!d.startsWith("chromium_headless_shell-")) continue;
      const p1 = path.join(r, d);
      for (const sub of fs.readdirSync(p1)) {
        const bin = path.join(p1, sub, "chrome-headless-shell");
        if (fs.existsSync(bin)) hits.push(bin);
      }
    }
  }
  if (hits.length) return hits.sort().at(-1);
  for (const cand of [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
  ]) {
    if (fs.existsSync(cand)) return cand;
  }
  throw new Error("No Chromium or chrome-headless-shell binary found");
}

class CdpSession {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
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
    const res = await this.send("Runtime.evaluate", {
      expression: expr,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || JSON.stringify(res.exceptionDetails));
    }
    return res.result?.value;
  }

  async waitFor(expr, timeoutMs = 30000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (await this.evalJs(expr)) return;
      await new Promise((r) => setTimeout(r, 120));
    }
    throw new Error(`Timeout waiting for: ${expr}`);
  }

  async screenshot(outPath) {
    const res = await this.send("Page.captureScreenshot", { format: "png" });
    fs.writeFileSync(outPath, Buffer.from(res.data, "base64"));
  }

  close() {
    try { this.ws.close(); } catch {}
  }
}

async function launchCdp(width, height, dpr) {
  const bin = findChromium();
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "l2d-cdp-"));
  const isShell = path.basename(bin).includes("headless-shell");
  const args = [
    ...(isShell ? [] : ["--headless=new"]),
    "--remote-debugging-port=0",
    `--user-data-dir=${userDataDir}`,
    "--no-sandbox",
    "--disable-gpu-sandbox",
    "--enable-unsafe-webgpu",
    "--use-angle=metal",
    `--window-size=${width},${height}`,
    "about:blank",
  ];
  const proc = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
  let stderr = "";
  const wsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Chromium start timeout: ${stderr}`)), 15000);
    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chromium exited (${code}): ${stderr}`));
    });
  });

  const port = new URL(wsUrl).port;
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const pageTarget = targets.find((t) => t.type === "page") || targets[0];
  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  const cdp = new CdpSession(ws);
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: dpr,
    mobile: false,
  });
  return {
    cdp,
    close: () => {
      cdp.close();
      try { proc.kill("SIGTERM"); } catch {}
      try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
    },
  };
}

function percentile(arr, q) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const pos = (q / 100) * (s.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(s.length - 1, lo + 1);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function interp1d(xArr, xp, yp) {
  const out = new Array(xArr.length);
  let j = 0;
  for (let i = 0; i < xArr.length; i++) {
    const x = xArr[i];
    if (x <= xp[0]) { out[i] = yp[0]; continue; }
    if (x >= xp[xp.length - 1]) { out[i] = yp[yp.length - 1]; continue; }
    while (j + 1 < xp.length && xp[j + 1] < x) j++;
    const t = (x - xp[j]) / Math.max(1e-12, xp[j + 1] - xp[j]);
    out[i] = yp[j] + t * (yp[j + 1] - yp[j]);
  }
  return out;
}

const PHYSICS_EVAL_FN = `(() => {
  window.__reset1999();
  for (let i = 0; i < 10; i++) window.__step1999(1/60, { mouse: [0, 0], drag: [0, 0], breeze: false, noBreath: true }, false);
  const stRest = window.__getPhysState();
  const restMaxEnergy = Math.max(...stRest.hairSpines.map(s => s.energy));

  window.__reset1999();
  const stepEnergies = [], stepStrandPhis = {}, bustY = [];
  let maxRootDrift = 0, minLenRatio = 1e9, maxLenRatio = 0;
  for (const s of stRest.hairSpines) stepStrandPhis[s.id] = [];
  for (let f = 0; f < 210; f++) {
    const dragX = f < 30 ? 8.0 : 0.0;
    window.__step1999(1/60, { mouse: [0, 0], drag: [dragX, 0], breeze: false, noBreath: true }, false);
    const ps = window.__getPhysState();
    let totE = 0;
    for (const s of ps.hairSpines) {
      totE += s.energy;
      if (s.rootDriftPx > maxRootDrift) maxRootDrift = s.rootDriftPx;
      if (s.lenRatioMin < minLenRatio) minLenRatio = s.lenRatioMin;
      if (s.lenRatioMax > maxLenRatio) maxLenRatio = s.lenRatioMax;
      const meanTip = s.tipPhisDeg.reduce((a, b) => a + b, 0) / Math.max(1, s.tipPhisDeg.length);
      stepStrandPhis[s.id].push(+meanTip.toFixed(3));
    }
    stepEnergies.push(+totE.toFixed(6));
    bustY.push(+ps.bust.y.toFixed(4));
  }

  window.__reset1999();
  const boneTraj = [];
  for (let f = 0; f < 180; f++) {
    const t = f / 60;
    const vx = 7.0 * Math.sin(2 * Math.PI * 1.1 * t);
    window.__step1999(1/60, { mouse: [0, 0], drag: [vx, 0], breeze: false, noBreath: true }, false);
    const ps = window.__getPhysState();
    const frontRig = ps.hairSpines.find(s => s.id === 'ArtMeshFrontHair') || ps.hairSpines[0];
    boneTraj.push(frontRig.bonePhisDeg);
  }

  const hzCurves = {};
  for (const hz of [30, 60, 120, 240]) {
    window.__reset1999();
    const dt = 1 / hz;
    const nSteps = Math.round(1.2 * hz);
    const ts = [0.0], ys = [0.0];
    for (let k = 0; k < nSteps; k++) {
      const t = (k + 1) * dt;
      const dxFrame = (t <= 0.5001 ? 450.0 : 0.0) * dt;
      window.__step1999(dt, { mouse: [0, 0], drag: [dxFrame, 0], breeze: false, noBreath: true }, false);
      const ps = window.__getPhysState();
      const frontRig = ps.hairSpines.find(s => s.id === 'ArtMeshFrontHair') || ps.hairSpines[0];
      ts.push(+t.toFixed(4));
      ys.push(frontRig.bonePhisDeg[frontRig.bonePhisDeg.length - 1]);
    }
    hzCurves[String(hz)] = { t: ts, y: ys };
  }

  window.__reset1999();
  const breezePhis = {};
  for (const s of stRest.hairSpines) breezePhis[s.id] = [];
  for (let f = 0; f < 180; f++) {
    window.__step1999(1/60, { mouse: [0, 0], drag: [0, 0], breeze: true }, false);
    const ps = window.__getPhysState();
    for (const s of ps.hairSpines) breezePhis[s.id].push(s.tipPhisDeg[0]);
  }

  const hairSpineBadJumps = [];
  const cs = Math.max(1, (window.__p2l?.width || 2048) / 1024);
  for (const r of (window.__hairChains ? window.__hairChains() : [])) {
    for (let ci = 0; ci < r.chains.length; ci++) {
      const j = r.chains[ci].j;
      for (let k = 1; k < j.length; k++) {
        if (Math.hypot(j[k][0] - j[k - 1][0], j[k][1] - j[k - 1][1]) > 180 * cs) {
          hairSpineBadJumps.push({ id: r.id, ci, seg: k });
        }
      }
    }
  }
  const hairSpineAirGaps = [];
  for (const r of (window.__hairChains ? window.__hairChains() : [])) {
    for (let ci = 0; ci < r.chains.length; ci++) {
      for (const g of (r.chains[ci].airGapSegs || [])) hairSpineAirGaps.push({ id: r.id, ci, ...g });
    }
  }
  const armJointsOffArm = [];
  const lSt = window.__getLimbState ? window.__getLimbState() : null;
  if (lSt?.arms) {
    for (const a of lSt.arms) {
      if ((a.shOffArmPx || 0) > 16.0 || (a.elOffArmPx || 0) > 16.0) armJointsOffArm.push(a);
    }
  }
  window.__reset1999();
  return {
    rigCount: stRest.hairSpines.length,
    restMaxEnergy,
    maxRootDrift,
    minLenRatio,
    maxLenRatio,
    stepEnergies,
    stepStrandPhis,
    boneTraj,
    hzCurves,
    breezePhis,
    bustPhysicsExpected: window.__rigManifest?.bust_physics !== false,
    bustVerts: stRest.bust?.nVerts ?? 0,
    bustMaxAbsY: bustY.length ? Math.max(...bustY.map(Math.abs)) : 0,
    hairSpineBadJumps,
    hairSpineAirGaps,
    armJointsOffArm,
  };
})()`;

async function runPhysics(baseUrl, chars, outJson) {
  const { cdp, close } = await launchCdp(900, 900, 1);
  const report = {};
  const errors = [];
  try {
    for (const cid of chars) {
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&engine=p2l` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__rigManifest)`);
      await new Promise((r) => setTimeout(r, 200));
      const res = await cdp.evalJs(PHYSICS_EVAL_FN);

      const ePeak = Math.max(...res.stepEnergies, 1e-9);
      const decayRatio = res.stepEnergies.at(-1) / ePeak;
      const frontKey = "ArtMeshFrontHair" in res.stepStrandPhis ? "ArtMeshFrontHair" : Object.keys(res.stepStrandPhis)[0];
      const phiStep = res.stepStrandPhis[frontKey];
      const peakRight = phiStep.slice(20, 30).reduce((a, b) => a + b, 0) / 10;
      const postMax = Math.max(0, ...phiStep.slice(30));
      const initMin = Math.min(...phiStep.slice(0, 32));
      const overshootPct = (postMax / Math.max(Math.abs(initMin), 1e-6)) * 100;

      const bt = res.boneTraj.slice(40);
      const nBones = bt[0].length;
      const bonePeaks = [];
      for (let b = 0; b < nBones; b++) bonePeaks.push(percentile(bt.map((r) => Math.abs(r[b])), 95));
      const monotonicFlex = bonePeaks.every((v, i) => i === 0 || bonePeaks[i - 1] < v);

      const omega = 2 * Math.PI * 1.1;
      const r0Arr = bt.map((r) => r[0]);
      const r0Mean = r0Arr.reduce((a, b) => a + b, 0) / r0Arr.length;
      const tipArr = bt.map((r) => (nBones >= 2 ? r[nBones - 1] - r[nBones - 2] : r[0]));
      const tipMean = tipArr.reduce((a, b) => a + b, 0) / tipArr.length;
      let zrRe = 0, zrIm = 0, ztRe = 0, ztIm = 0;
      for (let k = 0; k < bt.length; k++) {
        const ang = -omega * (k / 60);
        const c = Math.cos(ang), s = Math.sin(ang);
        zrRe += (r0Arr[k] - r0Mean) * c; zrIm += (r0Arr[k] - r0Mean) * s;
        ztRe += (tipArr[k] - tipMean) * c; ztIm += (tipArr[k] - tipMean) * s;
      }
      const prodRe = zrRe * ztRe + zrIm * ztIm;
      const prodIm = zrIm * ztRe - zrRe * ztIm;
      const whipLagMs = +(Math.atan2(prodIm, prodRe) / omega * 1000).toFixed(2);

      const refT = res.hzCurves["240"].t;
      const refY = res.hzCurves["240"].y;
      const refSpan = Math.max(1, ...refY.map(Math.abs));
      let maxHzDevPct = 0;
      for (const hz of ["30", "60", "120"]) {
        const yi = interp1d(refT, res.hzCurves[hz].t, res.hzCurves[hz].y);
        for (let k = 0; k < refY.length; k++) {
          const d = Math.abs(yi[k] - refY[k]) / refSpan * 100;
          if (d > maxHzDevPct) maxHzDevPct = d;
        }
      }

      const bKeys = Object.keys(res.breezePhis).filter((k) => k.includes("FrontHair"));
      const useKeys = bKeys.length >= 2 ? bKeys : Object.keys(res.breezePhis);
      let spreadSum = 0;
      if (useKeys.length >= 2) {
        const len = res.breezePhis[useKeys[0]].length;
        for (let t = 60; t < len; t++) {
          const vals = useKeys.map((k) => res.breezePhis[k][t]);
          const mu = vals.reduce((a, b) => a + b, 0) / vals.length;
          spreadSum += Math.sqrt(vals.reduce((a, b) => a + (b - mu) ** 2, 0) / vals.length);
        }
        spreadSum /= Math.max(1, len - 60);
      }

      const charErrs = [];
      if (res.hairSpineBadJumps.length) charErrs.push(`bad hair jumps: ${res.hairSpineBadJumps.length}`);
      if (res.hairSpineAirGaps.length) charErrs.push(`hair air gaps: ${res.hairSpineAirGaps.length}`);
      if (res.armJointsOffArm.length) charErrs.push(`arm joints off arm: ${res.armJointsOffArm.length}`);
      if (res.maxRootDrift > 1e-4) charErrs.push(`Law1 root drift ${res.maxRootDrift}`);
      if (!(0.955 <= res.minLenRatio && res.maxLenRatio <= 1.0005)) charErrs.push(`Law2 lenRatio [${res.minLenRatio}, ${res.maxLenRatio}]`);
      if (decayRatio > 8e-3 || overshootPct < 6 || overshootPct > 28) charErrs.push(`Law3 decay=${decayRatio.toFixed(5)} overshoot=${overshootPct.toFixed(1)}%`);
      if (!monotonicFlex || whipLagMs <= 0) charErrs.push(`Law4 monotonic=${monotonicFlex} lag=${whipLagMs}ms`);
      if (peakRight >= -1.5 || spreadSum <= 0.02) charErrs.push(`Law5 drag=${peakRight.toFixed(2)} spread=${spreadSum.toFixed(3)}`);
      if (maxHzDevPct > 5.0) charErrs.push(`Law6 dt dev ${maxHzDevPct.toFixed(2)}%`);

      report[cid] = {
        ok: charErrs.length === 0,
        law1_root_drift_px: res.maxRootDrift,
        law2_len_ratio: [+res.minLenRatio.toFixed(5), +res.maxLenRatio.toFixed(5)],
        law3_decay_ratio: +decayRatio.toFixed(7),
        law3_overshoot_pct: +overshootPct.toFixed(2),
        law4_monotonic_flex: monotonicFlex,
        law4_whip_lag_ms: whipLagMs,
        law5_drag_deg: +peakRight.toFixed(2),
        law5_breeze_spread_deg: +spreadSum.toFixed(3),
        law6_dt_dev_pct: +maxHzDevPct.toFixed(2),
        errors: charErrs,
      };
      console.log(`[physics-laws] ${cid}: ${charErrs.length === 0 ? "PASS (6/6)" : "FAIL (" + charErrs.join("; ") + ")"}`);
      if (charErrs.length) errors.push(`${cid}: ${charErrs.join("; ")}`);
    }
  } finally {
    close();
  }
  if (outJson) {
    fs.mkdirSync(path.dirname(outJson), { recursive: true });
    fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n");
  }
  return errors.length === 0 ? 0 : 1;
}

async function runCapture(baseUrl, chars, outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const { cdp, close } = await launchCdp(1000, 1000, 2);
  try {
    for (const cid of chars) {
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&embed=1&mode=all` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)}`);
      await new Promise((r) => setTimeout(r, 250));
      await cdp.evalJs(`(() => { window.__reset1999(); for (let i=0;i<16;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true},i===15); })()`);
      await new Promise((r) => setTimeout(r, 80));
      await cdp.screenshot(path.join(outDir, `${cid}_rest_ov.png`));

      await cdp.evalJs(`(() => { window.__reset1999(); for (let i=0;i<36;i++) window.__step1999(1/60,{mouse:[0.92,0.04],eyeOpen:1,drag:[i<20?2.0:0,0],breeze:false,noBreath:true,limbs:true,head3d:true,persp:true},i===35); })()`);
      await new Promise((r) => setTimeout(r, 80));
      await cdp.screenshot(path.join(outDir, `${cid}_turn_ov.png`));

      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&clean=1` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)}`);
      await new Promise((r) => setTimeout(r, 200));
      await cdp.evalJs(`(() => { document.querySelectorAll('button,.bar,.top,.bottom,.dock,.controls,.tabs,.char-bar,.action-bar,#topBar,#bottomBar,#hud,#toolbar').forEach(el => { if (!el.querySelector('canvas')) el.style.display='none'; }); })()`);
      await cdp.evalJs(`(() => { window.__reset1999(); for (let i=0;i<16;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true},i===15); })()`);
      await new Promise((r) => setTimeout(r, 80));
      await cdp.screenshot(path.join(outDir, `${cid}_rest_clean.png`));

      await cdp.evalJs(`(() => { window.__reset1999(); for (let i=0;i<32;i++) window.__step1999(1/60,{mouse:[0.85,-0.05],eyeOpen:1,drag:[i<22?6.5:-3.5,0],breeze:false,noBreath:true,limbs:true,head3d:true},i===31); })()`);
      await new Promise((r) => setTimeout(r, 80));
      await cdp.screenshot(path.join(outDir, `${cid}_armpit.png`));

      await cdp.evalJs(`(() => { window.__reset1999(); const ms = document.getElementById('mouth') || document.querySelector('input[id*="mouth"]'); if (ms) { ms.value = '0.95'; ms.dispatchEvent(new Event('input', { bubbles: true })); } for (let i=0;i<24;i++) window.__step1999(1/60,{mouse:[0.45,-0.05],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},i===23); if (ms) { ms.value = '0'; ms.dispatchEvent(new Event('input', { bubbles: true })); } })()`);
      await new Promise((r) => setTimeout(r, 80));
      await cdp.screenshot(path.join(outDir, `${cid}_mouth_open.png`));

      console.log(`[capture-qa] Saved WebGPU QA shots -> ${outDir}/${cid}_*.png`);
    }
  } finally {
    close();
  }
  return 0;
}

async function main() {
  const args = process.argv.slice(2);
  const mode = args[0];
  let url = "http://127.0.0.1:8798";
  let outDir = "/tmp/qa_overlay";
  let outJson = "";
  const chars = [];
  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--url" && i + 1 < args.length) url = args[++i].replace(/\/$/, "");
    else if (a === "--out-dir" && i + 1 < args.length) outDir = args[++i];
    else if (a === "--out-json" && i + 1 < args.length) outJson = args[++i];
    else if (a === "--chars") {
      while (i + 1 < args.length && !args[i + 1].startsWith("--")) chars.push(args[++i]);
    } else chars.push(a);
  }
  if (!mode || !chars.length) {
    console.error("Usage: node scripts/capture_qa.mjs <physics|capture> --url <url> --chars <c1> [c2...]");
    process.exit(1);
  }
  const rc = mode === "physics"
    ? await runPhysics(url, chars, outJson)
    : await runCapture(url, chars, outDir);
  process.exit(rc);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
