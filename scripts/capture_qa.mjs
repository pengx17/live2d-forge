#!/usr/bin/env node
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { checkFaceGeometry, checkArmOwnership, checkIrisShift, checkSleeveTrim, checkSleeveGarmentDup, copiedTrim, copiedOverlap } from "./pose_qa.mjs";
import { launchChromium, startStaticServer } from "./chromium.mjs";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

class CdpSession {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.errors = [];
    this.pending = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method === "Runtime.exceptionThrown") {
        this.errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
      } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
        this.errors.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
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
  const browser = await launchChromium(width, height);
  const { ws } = browser;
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
    close: async () => {
      cdp.close();
      await browser.close();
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

      // Law 7 (K2D live engine): topwear sleeve-to-arm seam continuity & anchored akimbo hand stability
      let k2dSeam = null;
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`);
      k2dSeam = await cdp.evalJs(`(() => {
        const k = window.__k2d;
        if (!k || !k.getSleeveSeamDiagnostics) return null;
        k.reset();
        let maxGap = 0, maxAnchoredDrift = 0, maxShoulderDrift = 0;
        for (let f = 0; f < 45; f++) {
          const drag = f < 20 ? 1.0 : -0.6;
          k.stepExternal(1/60, f * (1000/60), {
            immediate: true, idle: true, yaw: 18 * drag, bodyX: 0.7 * drag, roll: 8 * drag,
            limbDrive: { active: true, breathRaw: 0.9, dragNormX: drag, bodyX: 7 * drag, bodyZ: 6 * drag, outYaw: 18 * drag, isJelly: true, jellySqVel: 0.35 * drag, jellyBend: 0.2 * drag, tapW: f < 15 ? 0.9 : 0, tapSide: 1 },
          }, false);
          for (const d of k.getSleeveSeamDiagnostics()) {
            if (d.hasSleeveExit && d.maxSleeveGapPx > maxGap) maxGap = d.maxSleeveGapPx;
            if (d.shoulderTorsoDriftPx > maxShoulderDrift) maxShoulderDrift = d.shoulderTorsoDriftPx;
            if (d.handAnchored && d.handDriftPx > maxAnchoredDrift) maxAnchoredDrift = d.handDriftPx;
          }
        }
        k.reset();
        return { maxGapPx: +maxGap.toFixed(2), maxShoulderDriftPx: +maxShoulderDrift.toFixed(2), maxAnchoredDriftPx: +maxAnchoredDrift.toFixed(2) };
      })()`);
      if (k2dSeam) {
        if (k2dSeam.maxGapPx > 2.5) charErrs.push(`K2D sleeve-arm gap ${k2dSeam.maxGapPx}px > 2.5px`);
        if (k2dSeam.maxShoulderDriftPx > 2.5) charErrs.push(`K2D shoulder-torso drift ${k2dSeam.maxShoulderDriftPx}px > 2.5px`);
        if (k2dSeam.maxAnchoredDriftPx > 20.0) charErrs.push(`K2D anchored hand drift ${k2dSeam.maxAnchoredDriftPx}px > 20px`);
      }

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
        law7_k2d_sleeve_gap_px: k2dSeam ? k2dSeam.maxGapPx : null,
        law7_k2d_shoulder_drift_px: k2dSeam ? k2dSeam.maxShoulderDriftPx : null,
        law7_k2d_anchored_hand_drift_px: k2dSeam ? k2dSeam.maxAnchoredDriftPx : null,
        errors: charErrs,
      };
      console.log(`[physics-laws] ${cid}: ${charErrs.length === 0 ? "PASS (7/7)" : "FAIL (" + charErrs.join("; ") + ")"}`);
      if (charErrs.length) errors.push(`${cid}: ${charErrs.join("; ")}`);
    }
  } finally {
    await close();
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
    await close();
  }
  return 0;
}

async function runEnAudit(baseUrl, outDir) {
  const { cdp, close } = await launchCdp(1280, 900, 2);
  const errors = [];
  const evalFn = async (expr) => {
    const r = await cdp.send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result ? r.result.value : null;
  };
  const waitFor = async (expr, ms = 15000) => {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
      if (await evalFn(expr)) return true;
      await new Promise((r) => setTimeout(r, 150));
    }
    return false;
  };
  try {
    // 1. Audit intro page (?lang=en) DOM text, title, alt, aria-label, and interactive section tabs
    await cdp.send("Page.navigate", { url: `${baseUrl}/?lang=en` });
    await waitFor(`document.readyState === "complete" && document.documentElement.lang === "en" && document.body.innerText.trim().length > 200`);
    await new Promise((r) => setTimeout(r, 900));
    const introAudit = await evalFn(`(() => {
      const cjk = /[\\u4e00-\\u9fff]/;
      const leaks = [];
      const checkText = (ctx, s) => {
        if (!s) return;
        const t = String(s).trim();
        if (!t || t === "中文") return;
        if (cjk.test(t)) leaks.push(ctx + ": " + t.slice(0, 90));
      };
      checkText("title", document.title);
      const walk = (root) => {
        const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let n;
        while ((n = w.nextNode())) {
          const p = n.parentElement;
          if (!p || p.tagName === "SCRIPT" || p.tagName === "STYLE") continue;
          if (p.id === "langBtn" || p.id === "btn-lang") continue;
          const cs = getComputedStyle(p);
          if (cs.display === "none" || cs.visibility === "hidden") continue;
          checkText(p.tagName + (p.id ? "#" + p.id : ""), n.nodeValue);
        }
        for (const el of root.querySelectorAll("[alt],[aria-label],[placeholder],[title]")) {
          if (el.id === "langBtn" || el.id === "btn-lang") continue;
          for (const attr of ["alt", "aria-label", "placeholder", "title"]) {
            checkText(el.tagName + "[" + attr + "]", el.getAttribute(attr));
          }
        }
      };
      walk(document.body);
      for (const btn of document.querySelectorAll("#tabs .tabbtn, .mood-btn")) {
        btn.click();
      }
      walk(document.body);
      return { lang: document.documentElement.lang, leaks: [...new Set(leaks)] };
    })()`);
    console.log(`[en-audit] intro page: ${introAudit.leaks.length === 0 ? "PASS (0 leaks)" : "FAIL (" + introAudit.leaks.length + " leaks)"}`);
    for (const l of introAudit.leaks) errors.push(`intro: ${l}`);

    // 2. Audit embedded stage overlay canvas fillText across ALL 6 modes (?embed=1&lang=en)
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `(() => {
        window.__drawnTexts = [];
        const orig = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function(t, x, y, m) {
          if (typeof t === "string" && t.trim()) window.__drawnTexts.push(t.trim());
          return orig.apply(this, arguments);
        };
      })();`,
    });
    await cdp.send("Page.navigate", { url: `${baseUrl}/stage/index.html?char=oc_celeste&embed=1&mode=hair&lang=en` });
    await waitFor(`window.__loadedCharId === "oc_celeste" && Boolean(window.__k2d)`, 20000);
    const canvasLeaks = [];
    const seenOverlay = new Set();
    for (const m of ["hair", "body", "bust", "persp", "chin", "acc"]) {
      await evalFn(`(() => {
        window.__drawnTexts = [];
        window.postMessage({ type: "p2l_embed_lang", lang: "en" }, "*");
        window.postMessage({ type: "p2l_embed_overlay", on: true }, "*");
        window.postMessage({ type: "p2l_embed_mode", mode: "${m}", style: "jelly" }, "*");
      })()`);
      await new Promise((r) => setTimeout(r, 250));
      const drawn = await evalFn(`Array.from(new Set(window.__drawnTexts || []))`);
      for (const s of drawn) {
        seenOverlay.add(`${m}: ${s}`);
        if (/[\u4e00-\u9fff]/.test(s)) canvasLeaks.push(`embed[${m}] canvas: ${s}`);
      }
      if (outDir && (m === "hair" || m === "bust")) {
        fs.mkdirSync(outDir, { recursive: true });
        const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
        fs.writeFileSync(path.join(outDir, `en_embed_${m}.png`), Buffer.from(shot.data, "base64"));
      }
    }
    console.log(`[en-audit] embed overlay (6 modes, ${seenOverlay.size} labels): ${canvasLeaks.length === 0 ? "PASS (0 leaks)" : "FAIL (" + canvasLeaks.length + " leaks)"}`);
    for (const l of canvasLeaks) errors.push(l);

    // 3. Audit standalone stage UI (?lang=en) including More drawer, Live drawer, options, and debug overlay
    await cdp.send("Page.navigate", { url: `${baseUrl}/stage/index.html?char=oc_celeste&lang=en&debug=1` });
    await waitFor(`window.__loadedCharId === "oc_celeste" && Boolean(window.__k2d)`, 20000);
    await new Promise((r) => setTimeout(r, 300));
    const stageAudit = await evalFn(`(() => {
      const cjk = /[\\u4e00-\\u9fff]/;
      const leaks = [];
      const checkText = (ctx, s) => {
        if (!s) return;
        const t = String(s).trim();
        if (!t || t === "中文") return;
        if (cjk.test(t)) leaks.push(ctx + ": " + t.slice(0, 90));
      };
      document.getElementById("more-drawer")?.classList.add("open");
      document.getElementById("live-drawer")?.classList.add("open");
      checkText("title", document.title);
      const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      let n;
      while ((n = w.nextNode())) {
        const p = n.parentElement;
        if (!p || p.tagName === "SCRIPT" || p.tagName === "STYLE") continue;
        if (p.id === "btn-lang") continue;
        checkText(p.tagName + (p.id ? "#" + p.id : ""), n.nodeValue);
      }
      for (const el of document.querySelectorAll("[placeholder],[title],[aria-label]")) {
        if (el.id === "btn-lang") continue;
        for (const attr of ["placeholder", "title", "aria-label"]) {
          checkText(el.tagName + "[" + attr + "]", el.getAttribute(attr));
        }
      }
      for (const s of new Set(window.__drawnTexts || [])) {
        checkText("stage-canvas", s);
      }
      return { lang: document.documentElement.lang, leaks: [...new Set(leaks)] };
    })()`);
    if (outDir) {
      await evalFn(`(() => {
        document.getElementById("live-drawer")?.classList.remove("open");
        document.getElementById("more-drawer")?.classList.add("open");
      })()`);
      await new Promise((r) => setTimeout(r, 150));
      fs.mkdirSync(outDir, { recursive: true });
      const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
      fs.writeFileSync(path.join(outDir, "en_stage_full.png"), Buffer.from(shot.data, "base64"));
    }
    console.log(`[en-audit] standalone stage: ${stageAudit.leaks.length === 0 ? "PASS (0 leaks)" : "FAIL (" + stageAudit.leaks.length + " leaks)"}`);
    for (const l of stageAudit.leaks) errors.push(`stage: ${l}`);
    console.log(`[en-audit] runtime errors=${cdp.errors.length}`);
    errors.push(...cdp.errors);
  } finally {
    await close();
  }
  if (errors.length) {
    for (const e of errors) console.error("  EN AUDIT:", e);
    return 1;
  }
  return 0;
}

async function runK2dLive(baseUrl, chars, outJson) {
  const { cdp, close } = await launchCdp(1440, 900, 1);
  const report = {};
  const errors = [];
  const runtimeErrs = cdp.errors;
  try {
    for (const cid of chars) {
      runtimeErrs.length = 0;
      const charErrs = [];
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&mood=moon&lantern=1` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`, 25000);
      await new Promise((r) => setTimeout(r, 800));

      const gpu = await cdp.evalJs(`[window.__p2l.adapterInfo.vendor, window.__p2l.adapterInfo.architecture].filter(Boolean).join(" ")`);
      const expressionGuide = await cdp.evalJs(`(async () => {
        const entries = await (await fetch("./manifest.json")).json();
        const entry = entries.find(item => item.id === window.__loadedCharId);
        const k = window.__k2d;
        return { declared: !!entry?.expressionGuide, loaded: !!k.hasExpressionGuide,
          blink: !!k.model.paintedBlink, mouth: !!k.model.p2lMouth };
      })()`);
      if (expressionGuide.declared && !expressionGuide.loaded) {
        charErrs.push(`Declared expression guide failed to load: ${JSON.stringify(expressionGuide)}`);
      }
      const restTel = await cdp.evalJs(`window.__k2d.getTelemetry()`);
      const geometry = await cdp.evalJs(`(() => {
        const {head, model, tune} = window.__k2d;
        const rest = head.evaluatePoseInvariants(0, 0);
        const envelope = head.getSafeEnvelope()?.cardinalDeg;
        const errors = (${checkFaceGeometry})(model.curves, rest, envelope, tune.yawMax);
        return { chinAlignOk: rest.chinAlignOk, envelope, errors };
      })()`);
      charErrs.push(...geometry.errors);
      const {armErrors, trimMatches, sleeveGarmentDup} = await cdp.evalJs(`(async () => {
        const decode = (layer, box) => {
          const canvas = new OffscreenCanvas(box.w, box.h);
          const ctx = canvas.getContext("2d");
          ctx.drawImage(layer.img, layer.x - box.x, layer.y - box.y);
          return ctx.getImageData(0, 0, box.w, box.h).data;
        };
        const model = window.__k2d.model;
        const armErrors = await (${checkArmOwnership})(model, decode);
        const trimMatches = (${checkSleeveTrim})(model, decode, ${copiedTrim}, ${!!outJson});
        const sleeveGarmentDup = (${checkSleeveGarmentDup})(model, decode, ${copiedOverlap});
        return {armErrors, trimMatches, sleeveGarmentDup};
      })()`);
      charErrs.push(...armErrors);
      for (const {trim, sleeve, marks} of trimMatches) {
        const summary = marks.map(({bbox, matched, count}) => ({bbox, matched, count}));
        charErrs.push(`Possible duplicate trim on ${trim} and ${sleeve} (trim-local): ${JSON.stringify(summary)}`);
      }
      if (restTel.armSandwich && restTel.armSandwich.length) {
        charErrs.push(`Law8 arm z-order sandwich: ${JSON.stringify(restTel.armSandwich)}`);
      }
      if (restTel.armCouplingViolations && restTel.armCouplingViolations.length) {
        charErrs.push(`Law12 unrigged arm-coupled layer: ${JSON.stringify(restTel.armCouplingViolations)}`);
      }
      if (restTel.upperLashViolations && restTel.upperLashViolations.length) {
        charErrs.push(`Law13 upper-lash lower-eyelid leak: ${JSON.stringify(restTel.upperLashViolations)}`);
      }
      if (restTel.hairStratumViolations && restTel.hairStratumViolations.length) {
        charErrs.push(`Law15 3-stratum hair violation: ${JSON.stringify(restTel.hairStratumViolations)}`);
      }

      let maxInward1 = 0, maxInward2 = 0;
      const motion = [];
      for (const x of [260, 520, 860, 1180, 920, 420]) {
        await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y: 500, button: "none" });
        await new Promise((r) => setTimeout(r, 240));
        const t = await cdp.evalJs(`window.__k2d.getTelemetry()`);
        if (t.motion && Object.keys(t.motion).length) motion.push(t.motion);
        for (const a of (t.armAngles || [])) {
          if (a.handAnchored) continue;
          const in1 = -a.side * a.theta1;
          const in2 = -a.side * a.theta2;
          if (in1 > maxInward1) maxInward1 = in1;
          if (in2 > maxInward2) maxInward2 = in2;
        }
      }
      if (maxInward1 > 0.025) charErrs.push(`Law8 arm inward theta1 ${maxInward1.toFixed(4)} > 0.025`);
      if (motion.some(m => m.spanError > 0.1)) charErrs.push("Held prop changes length");
      if (motion.some(m => m.leg_support && Math.hypot(...m.leg_support) > 0.5)) charErrs.push("Support foot slides");
      if (motion.length && motion[0].leg_lifted && motion.every(m => Math.hypot(...m.leg_lifted) < 0.1)) {
        charErrs.push("Lifted leg is stationary");
      }
      if (maxInward2 > 0.032) charErrs.push(`Law8 arm inward theta2 ${maxInward2.toFixed(4)} > 0.032`);

      const dirs = [
        ["left", 440, 260], ["top", 720, 80],
        ["right", 1000, 260], ["down", 720, 560],
      ];
      const gazeLog = {};
      for (const [name, x, y] of dirs) {
        await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button: "none" });
        await new Promise((r) => setTimeout(r, 800));
        const st = await cdp.evalJs(`({ tel: window.__k2d.getTelemetry(), lan: window.__relight?.getLanternState?.() || null })`);
        const { irisOffsetPx: iris, eyeSizePx } = st.tel;
        gazeLog[name] = { iris, eyeSizePx, ptrInside: st.lan?.ptrInside };
        if (!st.lan || !st.lan.ptrInside) charErrs.push(`Law9 ${name} (${x},${y}) lost ptrInside`);
        if (!checkIrisShift(name, iris, eyeSizePx)) {
          charErrs.push(`Law9 ${name} weak iris shift ${JSON.stringify({ iris, eyeSizePx })}`);
        }
      }

      for (const m of ["golden", "candle", "moon"]) {
        await cdp.evalJs(`window.__relight && window.__relight.setMood(${JSON.stringify(m)})`);
        await new Promise((r) => setTimeout(r, 250));
      }

      const uiLayout = {};
      for (const [w, h] of [[1440, 900], [900, 1100], [720, 960]]) {
        await cdp.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
        await new Promise((r) => setTimeout(r, 120));
        const box = await cdp.evalJs(`(() => {
          const tb = document.querySelector("header.topbar")?.getBoundingClientRect();
          const ct = document.getElementById("char-tabs")?.getBoundingClientRect();
          return { topbarH: tb ? Math.round(tb.height) : 0, tabsH: ct ? Math.round(ct.height) : 0 };
        })()`);
        uiLayout[`${w}x${h}`] = box;
        if (box.topbarH > 68 || box.tabsH > 48) {
          charErrs.push(`Law11 topbar wrapped at ${w}x${h} (topbarH=${box.topbarH}, tabsH=${box.tabsH})`);
        }
      }
      // Law 14: iPhone 390x844 mobile layout (cinema bar cleanly above dock bar) + touch tap steers BOTH gaze & light!
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
      await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
      await new Promise((r) => setTimeout(r, 180));
      const mobLayout = await cdp.evalJs(`(() => {
        const cb = document.getElementById("cinema-bar")?.getBoundingClientRect();
        const db = document.querySelector(".dock-bar")?.getBoundingClientRect();
        const ct = document.getElementById("char-tabs")?.getBoundingClientRect();
        return {
          cinemaBot: cb ? Math.round(cb.bottom) : 0,
          dockTop: db ? Math.round(db.top) : 0,
          gapPx: (cb && db) ? Math.round(db.top - cb.bottom) : 0,
          tabsW: ct ? Math.round(ct.width) : 0,
          visibleTabs: document.querySelectorAll("#char-tabs button.char-btn").length,
        };
      })()`);
      if (mobLayout.gapPx < 4) charErrs.push(`Law14 mobile cinema-bar overlaps dock-bar (gap=${mobLayout.gapPx})`);
      // Dispatch real touch tap below-right of eyes (x=325, y=460) and verify eye-centered gazeX > 0.25, gazeY < -0.10 & lantern x > 0.62!
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: 325, y: 460, id: 1 }] });
      await new Promise((r) => setTimeout(r, 60));
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      await new Promise((r) => setTimeout(r, 650));
      const mobTouch = await cdp.evalJs(`window.__getTouchState ? window.__getTouchState() : null`);
      if (!mobTouch || mobTouch.gazeX < 0.25 || mobTouch.gazeY > -0.10 || !(mobTouch.relight && mobTouch.relight.x > 0.62)) {
        charErrs.push(`Law14 mobile touch tap did not steer eye-centered gaze & light (${JSON.stringify(mobTouch)})`);
      }
      // Dispatch 1-finger drag to upper-left (x=75, y=100) and verify gaze flips up-left WITHOUT body pan (viewX==0)!
      await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x: 240, y: 340, id: 2 }] });
      await new Promise((r) => setTimeout(r, 50));
      await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: 140, y: 200, id: 2 }] });
      await new Promise((r) => setTimeout(r, 50));
      await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: [{ x: 75, y: 100, id: 2 }] });
      await new Promise((r) => setTimeout(r, 50));
      await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
      await new Promise((r) => setTimeout(r, 650));
      const mobDrag = await cdp.evalJs(`window.__getTouchState ? window.__getTouchState() : null`);
      if (!mobDrag || mobDrag.gazeX > -0.25 || mobDrag.gazeY < 0.10 || Math.abs(mobDrag.viewX) > 2 || !(mobDrag.relight && mobDrag.relight.x < 0.35)) {
        charErrs.push(`Law14 mobile 1-finger drag failed (${JSON.stringify(mobDrag)})`);
      }
      // Female bust physics active + visible amplitude check on oc_celeste
      const bustDyn = await cdp.evalJs(`(() => {
        if (!window.__k2d || !window.__step1999) return null;
        const t0 = window.__k2d.getTelemetry();
        if (!t0 || !t0.bustActive) return { active: false, maxPx: 0 };
        let maxPx = 0;
        for (let i = 0; i < 60; i++) {
          const s = i / 60;
          window.__step1999(1 / 60, { mouse: [Math.sin(s * 6.0), 0.5 * Math.sin(s * 4.0)], eyeOpen: 1, limbs: true, head3d: true }, true);
          const b = window.__k2d.getTelemetry()?.bustDisp;
          if (b) maxPx = Math.max(maxPx, Math.hypot(b.rx, b.ry), Math.hypot(b.lx, b.ly));
        }
        return { active: true, maxPx: +maxPx.toFixed(2) };
      })()`);
      const bustInfo = { active: !!restTel.bustActive, disp: restTel.bustDisp || null, maxPx: bustDyn?.maxPx ?? 0 };
      if (cid === "oc_celeste" && (!restTel.bustActive || (bustDyn && bustDyn.maxPx < 4.0))) {
        charErrs.push(`Law14 oc_celeste bust physics too weak or inactive (${JSON.stringify(bustInfo)})`);
      }
      await cdp.send("Emulation.setTouchEmulationEnabled", { enabled: false });
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
      await new Promise((r) => setTimeout(r, 120));

      if (runtimeErrs.length) charErrs.push(`Law10 runtime errors: ${runtimeErrs.slice(0, 3).join(" | ")}`);
      report[cid] = {
        ok: charErrs.length === 0,
        law8_max_inward_rad: [+maxInward1.toFixed(4), +maxInward2.toFixed(4)],
        geometry,
        expressionGuide,
        law8_arm_sandwich: restTel.armSandwich || [],
        trimMatches,
        sleeveGarmentDup,
        law9_gaze_4dir: gazeLog,
        law10_runtime_errors: runtimeErrs.length,
        law11_topbar_layout: uiLayout,
        law12_arm_coupling: restTel.armCouplingViolations || [],
        law13_upper_lash_leak: restTel.upperLashViolations || [],
        law14_mobile_and_bust: { mobLayout, mobTouch, bustInfo },
        law15_hair_stratum: restTel.hairStratumViolations || [],
        motion,
        errors: charErrs,
      };
      console.log(`[k2d-live] ${cid} (WebGPU ${gpu || "unknown"}, runtime errors=${runtimeErrs.length}): ${charErrs.length === 0 ? "PASS (Laws 8-15)" : "FAIL (" + charErrs.join("; ") + ")"}`);
      if (charErrs.length) errors.push(`${cid}: ${charErrs.join("; ")}`);
    }
  } finally {
    await close();
  }
  if (outJson) {
    fs.mkdirSync(path.dirname(outJson), { recursive: true });
    fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + "\n");
  }
  return errors.length === 0 ? 0 : 1;
}

function runFfmpeg(args) {
  const r = spawnSync("ffmpeg", ["-y", ...args], { encoding: "utf8", windowsHide: true });
  if (r.error) throw r.error;
  if (r.status !== 0) {
    throw new Error(`ffmpeg failed: ${(r.stderr || "").slice(-400)}`);
  }
}

async function captureDetailPlanes(engine, url) {
  const { model, head } = engine;
  if (model.pipeline !== "nb3") return null;
  const [w, h] = model.size;
  const original = await createImageBitmap(await (await fetch(url)).blob());
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(original, 0, 0, w, h);
  original.close();
  const source = ctx.getImageData(0, 0, w, h).data;
  ctx.clearRect(0, 0, w, h);
  const [cx, cy] = head.PIV;
  const seen = new Map(), layers = [];
  for (const layer of model.layers) {
    if (layer.hidden || !layer.opacity || /^(閉じ目|笑い目|顎裏|上まぶた肌)/.test(layer.name)) continue;
    const upright = /^(頭\/|後ろ髪)/.test(layer.path);
    ctx.save();
    if (upright) {
      ctx.translate(cx, cy);
      ctx.rotate(model.headRestRoll * Math.PI / 180);
      ctx.translate(-cx, -cy);
    }
    ctx.globalAlpha = layer.opacity;
    ctx.drawImage(layer.img, layer.x, layer.y);
    ctx.restore();
    const key = [upright, layer.x, layer.y, layer.w, layer.h].join(",");
    seen.set(key, (seen.get(key) || 0) + 1);
    layers.push({key, layer});
  }
  // The player draws mesh lips and the face stroke separately. Keep those
  // differences in the report, but use the live pose sheets to judge them.
  const mask = new OffscreenCanvas(w, h).getContext("2d");
  mask.translate(cx, cy);
  mask.rotate(model.headRestRoll * Math.PI / 180);
  mask.translate(-cx, -cy);
  const { mouth, face } = model.curves;
  mask.lineJoin = mask.lineCap = "round";
  if (model.p2lMouth?.meshes?.length && mouth?.Y?.length) {
    mask.lineWidth = Math.max(4, 0.28 * (mouth.xb - mouth.xa));
    mask.beginPath();
    mouth.Y.forEach((y, i) => mask.lineTo(mouth.xa + i, y));
    mask.stroke();
  }
  if (model.faceOutlineless && face?.R?.length) {
    mask.lineWidth = Math.max(4, face.R.length * 0.035);
    mask.beginPath();
    for (let side of [-1, 1]) {
      const radii = (side === -1 ? face.RL : face.RR) || face.R;
      for (let j = 0; j < radii.length; j++) {
        const i = side === -1 ? j : radii.length - 1 - j;
        mask.lineTo(face.cx + side * radii[i], face.y0 + i);
      }
    }
    mask.stroke();
  }
  const candidates = layers.filter(({key}) => seen.get(key) > 1);
  const ref = new OffscreenCanvas(w, h);
  ref.getContext("2d").putImageData(new ImageData(source, w, h), 0, 0);
  return {
    metadata: { width: w, height: h, candidates: candidates.map(({key,layer}) => ({key, name: layer.name})) },
    async plane(i) {
      let data;
      if (i === 0) data = source;
      else if (i < 3) data = (i === 1 ? ctx : mask).getImageData(0, 0, w, h).data;
      else {
        const {layer} = candidates[i-3];
        const local = new OffscreenCanvas(layer.w, layer.h).getContext("2d");
        local.drawImage(layer.img, 0, 0);
        data = local.getImageData(0, 0, layer.w, layer.h).data;
      }
      const compressed = new Blob([data]).stream().pipeThrough(new CompressionStream("gzip"));
      const blob = await new Response(compressed).blob();
      return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
      });
    },
    preview(rows) {
      const sheet = document.createElement("canvas");
      sheet.width = 640;
      sheet.height = rows.length * 260;
      const pen = sheet.getContext("2d");
      for (const [j, r] of rows.entries()) {
        const rw = r.right - r.left + 1, rh = r.bottom - r.top + 1;
        const scale = Math.min(4, 292 / (rw + 32), 200 / (rh + 32));
        const cx = r.left + rw / 2, cy = r.top + rh / 2;
        for (const [i, img] of [ref, ctx.canvas].entries()) {
          const x = i * 320, y = j * 260;
          pen.fillStyle = "#353541";
          pen.fillRect(x, y, 320, 260);
          pen.drawImage(img, cx - 160 / scale, cy - 110 / scale, 320 / scale, 220 / scale, x, y, 320, 220);
          pen.strokeStyle = r.reason ? "#ff695d" : "#ffdc7a";
          pen.strokeRect(x + 160 - rw * scale / 2 - 3, y + 110 - rh * scale / 2 - 3, rw * scale + 6, rh * scale + 6);
          pen.fillStyle = "#fff";
          pen.font = "15px sans-serif";
          pen.fillText(i ? "Packed   " + r.size + " px" : "Source   " + r.left + ", " + r.top, x + 14, y + 246);
        }
      }
      return rows.length ? sheet.toDataURL("image/png").split(",")[1] : "";
    },
  };
}

async function auditDetails(cdp, baseUrl, original, tmp) {
  const origin = JSON.stringify(new URL(baseUrl).origin);
  const capture = await cdp.send("Runtime.evaluate", {
    expression: `location.origin === ${origin} && (${captureDetailPlanes})(window.__k2d, "data:application/octet-stream;base64,${original}")`,
    awaitPromise: true,
  });
  if (capture.exceptionDetails) throw Error(capture.exceptionDetails.exception?.description || capture.exceptionDetails.text);
  if (capture.result.value === false) throw Error("Stage origin changed during the detail audit");
  const objectId = capture.result.objectId;
  if (!objectId) return null;
  const dir = fs.mkdtempSync(path.join(tmp, "detail-"));
  async function call(functionDeclaration, value) {
    const res = await cdp.send("Runtime.callFunctionOn", { objectId, functionDeclaration, arguments: [{ value }], awaitPromise: true, returnByValue: true });
    if (res.exceptionDetails) throw Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    return res.result.value;
  }
  try {
    const manifest = await call("function(){return this.metadata}", null);
    fs.writeFileSync(path.join(dir, "capture.json"), JSON.stringify(manifest));
    const names = ["source", "packed", "mask", ...manifest.candidates.map((_,i) => "layer-" + i)];
    for (const [i, name] of names.entries()) {
      const bytes = await call("function(i){return this.plane(i)}", i);
      fs.writeFileSync(path.join(dir, name + ".rgba"), gunzipSync(Buffer.from(bytes, "base64")));
    }
    const bin = fileURLToPath(new URL(process.platform === "win32" ? "../live2d-forge.exe" : "../live2d-forge", import.meta.url));
    const result = JSON.parse(execFileSync(bin, ["detail-audit", dir], { encoding: "utf8" }));
    return { ...result, preview: await call("function(rows){return this.preview(rows)}", result.regions.slice(0,6)) };
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
    await cdp.send("Runtime.releaseObject", { objectId });
  }
}

async function runReleaseSheet(baseUrl, chars, outDir, origPath) {
  fs.mkdirSync(outDir, { recursive: true });
  let detailFailures = 0;
  const dpr = 2;
  const { cdp, close } = await launchCdp(900, 1100, dpr);
  try {
    for (const cid of chars) {
      const tmp = path.join(outDir, `_raw_${cid}`);
      fs.mkdirSync(tmp, { recursive: true });
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: 900, height: 1100, deviceScaleFactor: dpr, mobile: false });
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`, 25000);
      await new Promise((r) => setTimeout(r, 900));

      const target = path.join(outDir, cid + "_details");
      for (const ext of [".png", ".json"]) fs.rmSync(target + ext, { force: true });
      const local = ["127.0.0.1", "localhost", "[::1]"].includes(new URL(baseUrl).hostname);
      if (local && origPath && fs.existsSync(origPath)) {
        const image = fs.readFileSync(origPath).toString("base64");
        const report = await auditDetails(cdp, baseUrl, image, tmp);
        if (report) {
          const { preview, ...details } = report;
          if (preview) fs.writeFileSync(target + ".png", Buffer.from(preview, "base64"));
          fs.writeFileSync(target + ".json", JSON.stringify(details, null, 2) + "\n");
          console.log(`[details] ${cid} ${report.ok ? "PASS" : "FAIL"}: ${report.rejected} blocking differences, ${report.duplicates.length} duplicates`);
          if (!report.ok) detailFailures++;
        }
      } else {
        console.warn(`[details] ${cid} skipped, requires a local stage and an aligned source image`);
      }

      const shot = async (name, showHeader = false) => {
        const p = path.join(tmp, `${name}.png`);
        await cdp.evalJs(`(() => {
          for (const el of document.querySelectorAll('header.topbar, footer.dock, #cinema-bar, #face-pip, #char-credit, #stage-loader')) {
            if (${showHeader} && el.matches('header.topbar')) continue;
            // Preserve the topbar inset used by K2DStagePlayer for camera framing.
            el.style.setProperty('transition', 'none', 'important');
            el.style.setProperty('opacity', '0', 'important');
            if (getComputedStyle(el).opacity !== '0') throw new Error('Controls obscure the audit frame');
          }
        })()`);
        await cdp.screenshot(p);
        return p;
      };
      const stepPose = async (name, js) => {
        await cdp.evalJs(js);
        await new Promise((r) => setTimeout(r, 70));
        return shot(name);
      };

      await cdp.evalJs(`(() => { window.__reset1999(); for(let i=0;i<24;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      await new Promise((r) => setTimeout(r, 70));
      const pHeader = await shot("00_topbar", true);
      const pRest = await shot("01_rest");
      const rects = await cdp.evalJs(`window.__k2d.getJointScreenRects ? window.__k2d.getJointScreenRects() : null`);
      const pYawL = await stepPose("02_yaw_l", `(() => { window.__reset1999(); for(let i=0;i<36;i++) window.__step1999(1/60,{mouse:[-1.0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pYawR = await stepPose("03_yaw_r", `(() => { window.__reset1999(); for(let i=0;i<36;i++) window.__step1999(1/60,{mouse:[1.0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pPitU = await stepPose("04_pit_u", `(() => { window.__reset1999(); for(let i=0;i<36;i++) window.__step1999(1/60,{mouse:[0,1.0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pPitD = await stepPose("05_pit_d", `(() => { window.__reset1999(); for(let i=0;i<36;i++) window.__step1999(1/60,{mouse:[0,-1.0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pWhip = await stepPose("06_whip", `(() => { window.__reset1999(); for(let i=0;i<18;i++) window.__step1999(1/60,{mouse:[-1.0,0],drag:[-10,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); for(let i=0;i<10;i++) window.__step1999(1/60,{mouse:[1.0,0],drag:[20,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pWhipL = await stepPose("06b_whip_l", `(() => { window.__reset1999(); for(let i=0;i<18;i++) window.__step1999(1/60,{mouse:[1.0,0],drag:[10,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); for(let i=0;i<10;i++) window.__step1999(1/60,{mouse:[-1.0,0],drag:[-20,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);

      const pBlkH = await stepPose("07_blk_h", `(() => { window.__reset1999(); for(let i=0;i<20;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:0.45,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const pBlkF = await stepPose("08_blk_f", `(() => { window.__reset1999(); for(let i=0;i<20;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:0.0,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
      const mouthShot = (tag, val, mx = 0, my = 0) => stepPose(tag, `(() => { window.__reset1999(); const ms=document.getElementById("mouth"); if(ms){ms.value=${JSON.stringify(String(val))};ms.dispatchEvent(new Event("input",{bubbles:true}));} for(let i=0;i<24;i++) window.__step1999(1/60,{mouse:[${mx},${my}],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); if(ms){ms.value="0";ms.dispatchEvent(new Event("input",{bubbles:true}));} })()`);
      const pM15 = await mouthShot("09_m15", 0.15);
      const pM35 = await mouthShot("10_m35", 0.35);
      const pM70 = await mouthShot("11_m70", 0.70);
      const pM100 = await mouthShot("12_m100", 1.0);
      const pMYaw = await mouthShot("13_myaw", 0.95, -0.9, -0.15);

      const moodShots = {};
      for (const m of ["golden", "candle", "moon"]) {
        await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&mood=${m}` });
        await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`, 25000);
        await new Promise((r) => setTimeout(r, 900));
        await cdp.evalJs(`(() => { window.__reset1999(); for(let i=0;i<24;i++) window.__step1999(1/60,{mouse:[0,0],eyeOpen:1,breeze:false,noBreath:true,limbs:true,head3d:true},true); })()`);
        await new Promise((r) => setTimeout(r, 70));
        moodShots[m] = await shot(`14_mood_${m}`);
      }
      await cdp.send("Page.navigate", { url: `${baseUrl}/?char=${cid}&mood=moon&lantern=1` });
      await cdp.waitFor(`window.__loadedCharId === ${JSON.stringify(cid)} && Boolean(window.__k2d)`, 25000);
      await new Promise((r) => setTimeout(r, 900));
      const lanShots = {};
      for (const [tag, x, y] of [["left", 160, 320], ["top", 450, 80], ["right", 740, 320], ["down", 450, 660]]) {
        await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y, button: "none" });
        await new Promise((r) => setTimeout(r, 700));
        for (let k = 0; k < 8; k++) {
          const ap = await cdp.evalJs(`window.__k2d.getTelemetry().apertR ?? 1`);
          if (ap > 0.85) break;
          await new Promise((r) => setTimeout(r, 100));
        }
        lanShots[tag] = await shot(`15_lan_${tag}`);
      }

      const scR = (r) => {
        const x = Math.max(0, Math.min(900 * dpr - 8, Math.round(r.x * dpr)));
        const y = Math.max(0, Math.min(1100 * dpr - 8, Math.round(r.y * dpr)));
        const w = Math.max(8, Math.min(900 * dpr - x, Math.round(r.w * dpr)));
        const h = Math.max(8, Math.min(1100 * dpr - y, Math.round(r.h * dpr)));
        return { x, y, w, h };
      };
      const fR = scR(rects?.face || { x: 250, y: 60, w: 400, h: 400 });
      const eR = scR(rects?.eyes || { x: 320, y: 150, w: 220, h: 110 });
      const mR = scR(rects?.mouth || { x: 380, y: 230, w: 120, h: 100 });
      const nR = scR(rects?.neckShoulder || { x: 220, y: 200, w: 460, h: 420 });
      const nL = scR({ x: (rects?.neckShoulder?.x ?? 220) - 20, y: (rects?.neckShoulder?.y ?? 200) - 20, w: Math.round((rects?.neckShoulder?.w ?? 460) * 0.56), h: Math.round((rects?.neckShoulder?.h ?? 420) * 0.88) });
      const nRight = scR({ x: (rects?.neckShoulder?.x ?? 220) + Math.round((rects?.neckShoulder?.w ?? 460) * 0.44), y: (rects?.neckShoulder?.y ?? 200) - 20, w: Math.round((rects?.neckShoulder?.w ?? 460) * 0.58), h: Math.round((rects?.neckShoulder?.h ?? 420) * 0.88) });
      const wList = (rects?.wrists && rects.wrists.length) ? rects.wrists : [];
      const wL = scR(wList.find((w) => w.side < 0) || { x: 110, y: 680, w: 300, h: 360 });
      const wR = scR(wList.find((w) => w.side > 0) || { x: 490, y: 680, w: 300, h: 360 });

      const sheet1 = path.join(outDir, `${cid}_orig_vs_rest.png`);
      if (origPath && fs.existsSync(origPath)) {
        runFfmpeg([
          "-f", "lavfi", "-i", "color=c=#141218:s=450x550:d=1",
          "-i", origPath, "-i", pRest, "-i", moodShots.golden, "-i", moodShots.candle, "-i", moodShots.moon, "-i", lanShots.right, "-i", pHeader,
          "-filter_complex",
          "[1:v]scale=450:550:force_original_aspect_ratio=decrease[o0];[0:v][o0]overlay=(W-w)/2:(H-h)/2:shortest=1[p0];" +
          "[2:v]scale=450:550[p1];[3:v]scale=450:550[p2];[4:v]scale=450:550[p3];[5:v]scale=450:550[p4];[6:v]scale=450:550[p5];" +
          "[7:v]crop=iw:ih/4:0:0,scale=1350:-2[header];" +
          "[p0][p1][p2]hstack=inputs=3[r1];[p3][p4][p5]hstack=inputs=3[r2];[r1][r2][header]vstack=inputs=3",
          sheet1,
        ]);
      } else {
        runFfmpeg([
          "-i", pRest, "-i", moodShots.golden, "-i", moodShots.candle, "-i", moodShots.moon, "-i", lanShots.right, "-i", pHeader,
          "-filter_complex",
          "[0:v]scale=360:440[p0];[1:v]scale=360:440[p1];[2:v]scale=360:440[p2];[3:v]scale=360:440[p3];[4:v]scale=360:440[p4];" +
          "[5:v]crop=iw:ih/4:0:0,scale=1800:-2[header];[p0][p1][p2][p3][p4]hstack=inputs=5[row];[row][header]vstack=inputs=2",
          sheet1,
        ]);
      }

      const sheet2 = path.join(outDir, `${cid}_dynamic_stress.png`);
      // Inspect BOTH neck/earring/shoulder junctions (L & R) and BOTH wrists (L & R) under extreme yaw so no severed wrist or shoulder notch can escape QA.
      runFfmpeg([
        "-i", pRest, "-i", pYawL, "-i", pYawR, "-i", pWhip,
        "-i", pPitU, "-i", pPitD,
        "-filter_complex",
        `[0:v]scale=450:550[a];[1:v]scale=450:550[b];[2:v]scale=450:550[c];[3:v]scale=450:550[d];` +
        `[4:v]scale=450:550[e];[5:v]scale=450:550[f];` +
        `[2:v]crop=${nL.w}:${nL.h}:${nL.x}:${nL.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[nl];` +
        `[1:v]crop=${nRight.w}:${nRight.h}:${nRight.x}:${nRight.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[nr];` +
        `[1:v]crop=${nR.w}:${nR.h}:${nR.x}:${nR.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[sl];` +
        `[2:v]crop=${nR.w}:${nR.h}:${nR.x}:${nR.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[sr];` +
        `[nl][nr]hstack=inputs=2[nt];[sl][sr]hstack=inputs=2[nb];[nt][nb]vstack=inputs=2[g];` +
        `[1:v]crop=${wL.w}:${wL.h}:${wL.x}:${wL.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[wll];` +
        `[1:v]crop=${wR.w}:${wR.h}:${wR.x}:${wR.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[wrl];` +
        `[2:v]crop=${wL.w}:${wL.h}:${wL.x}:${wL.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[wlr];` +
        `[2:v]crop=${wR.w}:${wR.h}:${wR.x}:${wR.y},scale=225:275:force_original_aspect_ratio=decrease,pad=225:275:(ow-iw)/2:(oh-ih)/2[wrr];` +
        `[wll][wrl]hstack=inputs=2[wt];[wlr][wrr]hstack=inputs=2[wb];[wt][wb]vstack=inputs=2[h];` +
        `[a][b][c][d]hstack=inputs=4[r1];[e][f][g][h]hstack=inputs=4[r2];[r1][r2]vstack=inputs=2`,
        sheet2,
      ]);

      const sheet3 = path.join(outDir, `${cid}_mouth_blink.png`);
      runFfmpeg([
        "-i", pBlkH, "-i", pBlkF, "-i", pM15, "-i", pM35,
        "-i", pM70, "-i", pM100, "-i", pMYaw,
        "-i", lanShots.left, "-i", lanShots.top, "-i", lanShots.right, "-i", lanShots.down,
        "-filter_complex",
        `[0:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[a];` +
        `[1:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[b];` +
        `[2:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[c];` +
        `[3:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[d];` +
        `[4:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[e];` +
        `[5:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[f];` +
        `[6:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=360:360[g];` +
        `[7:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=180:180[ll];` +
        `[8:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=180:180[lt];` +
        `[9:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=180:180[lr];` +
        `[10:v]crop=${fR.w}:${fR.h}:${fR.x}:${fR.y},scale=180:180[ld];` +
        `[ll][lt]hstack=inputs=2[l1];[lr][ld]hstack=inputs=2[l2];[l1][l2]vstack=inputs=2[h];` +
        `[a][b][c][d]hstack=inputs=4[r1];[e][f][g][h]hstack=inputs=4[r2];[r1][r2]vstack=inputs=2`,
        sheet3,
      ]);

      const sheet4 = path.join(outDir, `${cid}_micro_face.png`);
      runFfmpeg([
        "-i", pBlkF, "-i", pBlkH, "-i", pM35, "-i", pM70, "-i", pM100,
        "-filter_complex",
        `[0:v]crop=${eR.w}:${eR.h}:${eR.x}:${eR.y},scale=600:420:force_original_aspect_ratio=decrease:flags=lanczos,pad=600:420:(ow-iw)/2:(oh-ih)/2:color=#141218[ef];` +
        `[1:v]crop=${eR.w}:${eR.h}:${eR.x}:${eR.y},scale=600:420:force_original_aspect_ratio=decrease:flags=lanczos,pad=600:420:(ow-iw)/2:(oh-ih)/2:color=#141218[eh];` +
        `[2:v]crop=${mR.w}:${mR.h}:${mR.x}:${mR.y},scale=400:420:force_original_aspect_ratio=decrease:flags=lanczos,pad=400:420:(ow-iw)/2:(oh-ih)/2:color=#141218[m1];` +
        `[3:v]crop=${mR.w}:${mR.h}:${mR.x}:${mR.y},scale=400:420:force_original_aspect_ratio=decrease:flags=lanczos,pad=400:420:(ow-iw)/2:(oh-ih)/2:color=#141218[m2];` +
        `[4:v]crop=${mR.w}:${mR.h}:${mR.x}:${mR.y},scale=400:420:force_original_aspect_ratio=decrease:flags=lanczos,pad=400:420:(ow-iw)/2:(oh-ih)/2:color=#141218[m3];` +
        `[ef][eh]hstack=inputs=2[r1];[m1][m2][m3]hstack=inputs=3[r2];[r1][r2]vstack=inputs=2`,
        sheet4,
      ]);

      const sheet5 = path.join(outDir, `${cid}_hair_stress.png`);
      const hR = scR({
        x: Math.max(0, (rects?.face?.x ?? 250) - 90),
        y: Math.max(0, (rects?.face?.y ?? 60) - 35),
        w: Math.min(900, Math.round((rects?.face?.w ?? 400) * 1.48)),
        h: Math.min(1060, Math.round((rects?.face?.h ?? 400) * 1.68)),
      });
      runFfmpeg([
        "-i", pRest, "-i", pYawR, "-i", pYawL, "-i", pPitD, "-i", pWhip, "-i", pWhipL,
        "-filter_complex",
        `[0:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h0];` +
        `[1:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h1];` +
        `[2:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h2];` +
        `[3:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h3];` +
        `[4:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h4];` +
        `[5:v]crop=${hR.w}:${hR.h}:${hR.x}:${hR.y},scale=480:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=480:540:(ow-iw)/2:(oh-ih)/2:color=#141218[h5];` +
        `[h0][h1][h2]hstack=inputs=3[r1];[h3][h4][h5]hstack=inputs=3[r2];[r1][r2]vstack=inputs=2`,
        sheet5,
      ]);

      console.log(`[release-sheet] ${cid}: saved 5 audit sheets -> ${outDir}/${cid}_{orig_vs_rest,dynamic_stress,mouth_blink,micro_face,hair_stress}.png`);
    }
  } finally {
    await close();
  }
  return detailFailures ? 1 : 0;
}

async function main() {
  const args = process.argv.slice(2);
  const mode = args[0];
  let url = "http://127.0.0.1:8798";
  let outDir = path.join(os.tmpdir(), "qa_overlay");
  let outJson = "";
  let origPath = "", siteDir = "", port = 0;
  const chars = [];
  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--url" && i + 1 < args.length) url = args[++i].replace(/\/$/, "");
    else if (a === "--out-dir" && i + 1 < args.length) outDir = args[++i];
    else if (a === "--out-json" && i + 1 < args.length) outJson = args[++i];
    else if (a === "--site-dir" && i + 1 < args.length) siteDir = args[++i];
    else if (a === "--port" && i + 1 < args.length) port = Number(args[++i]);
    else if (a === "--orig" && i + 1 < args.length) origPath = args[++i];
    else if (a === "--chars") {
      while (i + 1 < args.length && !args[i + 1].startsWith("--")) chars.push(args[++i]);
    } else chars.push(a);
  }
  if (mode === "serve" && siteDir) {
    const server = await startStaticServer(siteDir, port);
    console.log(`[site-serve] http://127.0.0.1:${server.address().port}/ -> ${siteDir}`);
    return;
  }
  if (!mode || (mode !== "en-audit" && !chars.length)) {
    console.error("Usage: node scripts/capture_qa.mjs <physics|k2d-live|release-sheet|capture|en-audit> --url <url> [--chars <c1> ...] [--orig <png>]");
    process.exit(1);
  }
  const server = siteDir ? await startStaticServer(siteDir) : null;
  if (server) url = `http://127.0.0.1:${server.address().port}` + (mode === "en-audit" ? "" : "/stage");
  try {
    process.exitCode = mode === "physics"
      ? await runPhysics(url, chars, outJson)
      : mode === "k2d-live"
        ? await runK2dLive(url, chars, outJson)
        : mode === "release-sheet"
          ? await runReleaseSheet(url, chars, outDir, origPath)
          : mode === "en-audit"
            ? await runEnAudit(url, outDir)
            : await runCapture(url, chars, outDir);
  } finally {
    server?.close();
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
