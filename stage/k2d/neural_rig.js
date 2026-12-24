import { clamp, lerp, sstep, DEG } from './head3d_k2d.js';
import { buildAnalyticalFaceDepth, sampleFaceDepth } from './face_depth.js';

export function isNeuralFg(L) {
  const p = L?.path || '';
  if (p.startsWith('頭/前髪') || p.startsWith('頭/ピン留め') || p.startsWith('頭/帽子') || p.startsWith('頭/耳')) return true;
  const ir = L?.runtime || L?.ir;
  return !p.startsWith('頭/顔') && ir?.attach?.frame === 'head'
    && (ir.domain === 'dielectric' || ir.domain === 'metal');
}

export function isNeuralBack(L) {
  const p = L?.path || '';
  return p === '後ろ髪' || p === '結び髪' || p === '頭/中髪';
}

export function neuralPlane(L) {
  return isNeuralFg(L) ? 'fg' : isNeuralBack(L) ? 'back' : 'base';
}

export function deriveNeuralPoseLimits(model, axisScale = {}) {
  const yawDef = axisScale.yawDeg > 0 ? axisScale.yawDeg : 28;
  const pitchDef = axisScale.pitchDeg > 0 ? axisScale.pitchDeg : 22;
  const rollCap = (axisScale.rollDeg > 0 ? axisScale.rollDeg : 20) * 0.45;
  const restRollDeg = Number(model?.headRestRoll || 0);
  const RL = model?.curves?.face?.RL, RR = model?.curves?.face?.RR;
  const n = Array.isArray(RL) && Array.isArray(RR) ? Math.min(RL.length, RR.length) : 0;
  let baseYawDeg = 0, basePitchDeg = 0;
  if (n >= 4) {
    const lo = Math.floor(n * 0.35), hi = Math.min(n, Math.max(lo + 1, Math.floor(n * 0.75)));
    let sl = 0, sr = 0;
    for (let k = lo; k < hi; k++) { sl += RL[k] || 0; sr += RR[k] || 0; }
    if (sl + sr > 1e-6) baseYawDeg = Math.asin(clamp((sl - sr) / (sl + sr), -0.98, 0.98)) * 180 / Math.PI;
  }
  const layers = Array.isArray(model?.layers) ? model.layers : [];
  const ears = layers.filter(l => !l.hidden && l.path === '頭/耳' && l.h > 0);
  const faceH = model?.curves?.face?.R?.length || 0;
  if (ears.length && faceH > 10) {
    const earY = ears.reduce((s, l) => s + l.y + 0.5 * l.h, 0) / ears.length;
    const midY = c => c?.U?.length && c?.L?.length ? 0.5 * (c.U[c.U.length >> 1] + c.L[c.L.length >> 1]) : null;
    const ey = [midY(model?.curves?.eyeR), midY(model?.curves?.eyeL)].filter(v => v != null);
    const es = ey.length ? null : layers.filter(l => !l.hidden && (l.path || '').startsWith('頭/顔/瞳') && l.h > 0);
    const eyeY = ey.length ? ey.reduce((a, b) => a + b, 0) / ey.length : es?.length ? es.reduce((s, l) => s + l.y + 0.5 * l.h, 0) / es.length : null;
    if (eyeY != null) basePitchDeg = clamp(((earY - eyeY) / faceH - 0.13) * 110, -12, 12);
  }
  const r1 = (v, cap) => Math.min(cap, Math.max(8, Math.round(v * 10) / 10));
  return {
    baseYawDeg, basePitchDeg, restRollDeg,
    yawMin: -r1(24 + baseYawDeg, yawDef), yawMax: r1(24 - baseYawDeg, Math.min(26, yawDef)),
    pitchMin: -r1(18 + basePitchDeg, pitchDef), pitchMax: r1(18 - basePitchDeg, pitchDef),
    rollMin: Math.min(0, Math.max(-rollCap, -(14 + restRollDeg))),
    rollMax: Math.max(0, Math.min(rollCap, 14 - restRollDeg)),
    cornerPower: 2,
  };
}

export function sanitizeNeuralPoseLimits(raw, fallback, axisScale = {}) {
  const yCap = axisScale.yawDeg > 0 ? axisScale.yawDeg : 28;
  const pCap = axisScale.pitchDeg > 0 ? axisScale.pitchDeg : 22;
  const rCap = axisScale.rollDeg > 0 ? axisScale.rollDeg : 20;
  const pick = (k, lo, hi, def) => {
    const v = raw && typeof raw === 'object' ? Number(raw[k]) : NaN;
    return Number.isFinite(v) ? clamp(v, lo, hi) : clamp(def, lo, hi);
  };
  return {
    baseYawDeg: fallback.baseYawDeg || 0,
    basePitchDeg: fallback.basePitchDeg || 0,
    restRollDeg: fallback.restRollDeg || 0,
    yawMin: pick('yawMin', -yCap, 0, fallback.yawMin),
    yawMax: pick('yawMax', 0, yCap, fallback.yawMax),
    pitchMin: pick('pitchMin', -pCap, 0, fallback.pitchMin),
    pitchMax: pick('pitchMax', 0, pCap, fallback.pitchMax),
    rollMin: pick('rollMin', -rCap, 0, fallback.rollMin),
    rollMax: pick('rollMax', 0, rCap, fallback.rollMax),
    cornerPower: pick('cornerPower', 2, 8, fallback.cornerPower ?? 2),
  };
}

export function clampNeuralPose(limits, yawDeg = 0, pitchDeg = 0, rollDeg = 0, cornerPower = null) {
  const a = -(limits.restRollDeg || 0) * DEG, ca = Math.cos(a), sa = Math.sin(a);
  let ly = yawDeg * ca - pitchDeg * sa, lp = yawDeg * sa + pitchDeg * ca;
  const ny = ly / Math.max(1, ly < 0 ? -limits.yawMin : limits.yawMax);
  const np = lp / Math.max(1, lp < 0 ? -limits.pitchMin : limits.pitchMax);
  const cp = clamp(Number.isFinite(cornerPower) ? cornerPower : Number(limits.cornerPower || 2), 2, 8);
  const r = cp > 2.01 ? Math.pow(Math.pow(Math.abs(ny), cp) + Math.pow(Math.abs(np), cp), 1 / cp) : Math.hypot(ny, np);
  if (r > 1) { ly /= r; lp /= r; }
  return {
    yaw: clamp(ly * ca + lp * sa, limits.yawMin, limits.yawMax),
    pitch: clamp(-ly * sa + lp * ca, limits.pitchMin, limits.pitchMax),
    roll: clamp(rollDeg, limits.rollMin, limits.rollMax),
  };
}

export function wrapPhysHead(head) {
  const id = (x, y, o) => { o[0] = x; o[1] = y; };
  return { ...head, surfMap: (_s, x, y, o) => id(x, y, o), headPose: () => {}, clumpPose: () => {}, hairPose: () => {}, bodyT: id };
}

export function wrapNeuralHairPart(p, L, neural) {
  const plane = neuralPlane(L);
  if (p.deformMesh) { const rawM = p.deformMesh; p.deformMesh = m => { rawM(m); neural.applyHeadMesh(m, plane); }; }
  if (p.deform) { const rawD = p.deform; p.deform = (x, y, o) => { rawD(x, y, o); neural.mapHead(plane, o[0], o[1], o); }; }
  return p;
}

function decodeI16Grid(b64, expected, qScale) {
  if (typeof b64 !== 'string' || !b64.length) return null;
  const bin = atob(b64);
  if (bin.length !== expected * 2) return null;
  const out = new Float32Array(expected);
  for (let i = 0; i < expected; i++) out[i] = (((bin.charCodeAt(i * 2) | (bin.charCodeAt(i * 2 + 1) << 8)) << 16) >> 16) * qScale;
  return out;
}

function bilerpGrid(grid, G, GG, gx, gy, scale, out) {
  const x0 = Math.min(G - 2, Math.floor(gx)), y0 = Math.min(G - 2, Math.floor(gy));
  const tx = gx - x0, ty = gy - y0, i = y0 * G + x0;
  const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
  out[0] = (w00 * grid[i] + w10 * grid[i + 1] + w01 * grid[i + G] + w11 * grid[i + G + 1]) * scale;
  out[1] = (w00 * grid[GG + i] + w10 * grid[GG + i + 1] + w01 * grid[GG + i + G] + w11 * grid[GG + i + G + 1]) * scale;
}

function cmW(t, w) {
  const t2 = t * t, t3 = t2 * t;
  w[0] = -0.5 * t + t2 - 0.5 * t3; w[1] = 1 - 2.5 * t2 + 1.5 * t3;
  w[2] = 0.5 * t + 2 * t2 - 1.5 * t3; w[3] = -0.5 * t2 + 0.5 * t3;
}
const WX = [0, 0, 0, 0], WY = [0, 0, 0, 0];

function bicubicGrid(grid, G, GG, gx, gy, scale, out) {
  const G1 = G - 1, ix = Math.min(G - 2, Math.floor(gx)), iy = Math.min(G - 2, Math.floor(gy));
  cmW(gx - ix, WX); cmW(gy - iy, WY);
  const c0 = ix > 0 ? ix - 1 : 0, c2 = ix + 1, c3 = ix + 2 < G ? ix + 2 : G1;
  const r0 = (iy > 0 ? iy - 1 : 0) * G, r1 = iy * G, r2 = (iy + 1) * G, r3 = (iy + 2 < G ? iy + 2 : G1) * G;
  const row = (o, r) => WX[0] * grid[o + r + c0] + WX[1] * grid[o + r + ix] + WX[2] * grid[o + r + c2] + WX[3] * grid[o + r + c3];
  out[0] = (WY[0] * row(0, r0) + WY[1] * row(0, r1) + WY[2] * row(0, r2) + WY[3] * row(0, r3)) * scale;
  out[1] = (WY[0] * row(GG, r0) + WY[1] * row(GG, r1) + WY[2] * row(GG, r2) + WY[3] * row(GG, r3)) * scale;
}

export function neuralGridMinDet(grid, G, badMask = null, minDet = 0, boxSpan = 512) {
  const GG = G * G, h = boxSpan / G, invH2 = 1 / (h * h);
  let best = Infinity;
  if (badMask) badMask.fill(0);
  for (let r = 0; r < G - 1; r++) {
    for (let c = 0; c < G - 1; c++) {
      const i = r * G + c, j = i + G, yi = GG + i, yj = GG + j;
      const d = Math.min(
        (h + grid[i + 1] - grid[i]) * (h + grid[yj] - grid[yi]) - (grid[j] - grid[i]) * (grid[yi + 1] - grid[yi]),
        (h + grid[j + 1] - grid[j]) * (h + grid[yj + 1] - grid[yi + 1]) - (grid[j + 1] - grid[i + 1]) * (grid[yj + 1] - grid[yj]),
      ) * invH2;
      if (d < best) best = d;
      if (badMask && d < minDet) badMask[i] = badMask[i + 1] = badMask[j] = badMask[j + 1] = 1;
    }
  }
  return best;
}

export function createNeuralRig(cfg, head = null, model = null) {
  if (!cfg || cfg.version !== 1 || !Number.isInteger(cfg.grid) || cfg.grid < 4 || cfg.grid > 128) return null;
  const fr = cfg.framing;
  if (!fr || !(fr.S > 0) || !Number.isFinite(fr.TX) || !Number.isFinite(fr.TY)) return null;
  const G = cfg.grid, G1 = G - 1, GG = G * G, stride = 2 * GG;
  const qScale = Number.isFinite(cfg.qScale) && cfg.qScale > 0 ? cfg.qScale : 0.03125;
  const headBase = decodeI16Grid(cfg.headBaseB64, 25 * stride, qScale);
  const headFg = decodeI16Grid(cfg.headFgB64, 25 * stride, qScale);
  const rollBase = decodeI16Grid(cfg.rollBaseB64, 9 * stride, qScale);
  const rollFg = decodeI16Grid(cfg.rollFgB64, 9 * stride, qScale);
  const body = decodeI16Grid(cfg.bodyB64, 25 * stride, qScale);
  if (!headBase || !headFg || !rollBase || !rollFg || !body) return null;
  const headBack = cfg.headBackB64 ? decodeI16Grid(cfg.headBackB64, 25 * stride, qScale) : null;
  const rollBack = cfg.rollBackB64 ? decodeI16Grid(cfg.rollBackB64, 9 * stride, qScale) : null;
  const hasBack = Boolean(headBack && rollBack);

  const fullBox = [0, 0, 512];
  const hb = Array.isArray(cfg.headBox) && cfg.headBox.length === 3 && cfg.headBox[2] > 0 && cfg.headBox[2] <= 512 ? cfg.headBox.slice() : fullBox;
  const backBox = hasBack ? fullBox : hb;
  const { S, TX, TY } = fr, invS = 1 / S;
  const wf0 = cfg.waistFade?.[0] ?? 1e9, wf1 = Math.max(wf0 + 1e-3, cfg.waistFade?.[1] ?? wf0 + 1);
  const ax = cfg.axisScale || {};
  const axisScale = {
    yawDeg: ax.yawDeg > 0 ? ax.yawDeg : 28, pitchDeg: ax.pitchDeg > 0 ? ax.pitchDeg : 22,
    rollDeg: ax.rollDeg > 0 ? ax.rollDeg : 20, bodyYawDeg: ax.bodyYawDeg > 0 ? ax.bodyYawDeg : 16,
    bodyLeanDeg: ax.bodyLeanDeg > 0 ? ax.bodyLeanDeg : 10,
  };
  const autoLimits = deriveNeuralPoseLimits(model, axisScale);
  const limits = sanitizeNeuralPoseLimits(cfg.poseLimits, autoLimits, axisScale);
  const packLimits = (l) => ({
    yawMin: l.yawMin, yawMax: l.yawMax, pitchMin: l.pitchMin, pitchMax: l.pitchMax,
    rollMin: l.rollMin, rollMax: l.rollMax, cornerPower: l.cornerPower,
  });
  const getAutoLimits = () => packLimits(autoLimits);
  const getPoseLimits = () => packLimits(limits);
  const setPoseLimits = (next) => { Object.assign(limits, sanitizeNeuralPoseLimits(next, limits, axisScale)); return getPoseLimits(); };
  const resetPoseLimits = () => { Object.assign(limits, autoLimits); return getPoseLimits(); };
  const PIV = head?.PIV || [0, 0], restRoll = head?.pose?.restRoll || 0;
  const hasRestRoll = Math.abs(restRoll) > 1e-6, rCos = Math.cos(restRoll), rSin = Math.sin(restRoll);
  const eps = Math.max(4, (head?.R0 || 90) * 0.08);
  const hasGeom = Boolean(head && head.FACE_H > 8 && head.R0 > 4 && head.SKIN && typeof head.faceDepth3D === 'function');
  const HX = hasGeom ? head.HX : 0, PY = hasGeom ? head.PY : 0;
  const FACE_TOP = hasGeom ? head.FACE_TOP : 0, FACE_H = hasGeom ? head.FACE_H : 1;
  const R0 = hasGeom ? head.R0 : 1, SKIN = hasGeom ? head.SKIN : null, EDGE_BAND = hasGeom ? (head.EDGE_BAND || 0) : 0;
  const depthGrid = hasGeom && !head.hasFaceDepth && model
    ? buildAnalyticalFaceDepth(model, { HX, FACE_TOP, FACE_H, CHIN_Y: head.CHIN_Y, CHIN_X: PIV[0], R0, S: head.S, eyeMidY: PY - 0.04 * FACE_H })
    : null;
  const zNorm = hasGeom
    ? (head.hasFaceDepth ? (x, y) => head.faceDepth3D(x, y) / R0 : depthGrid ? (x, y) => sampleFaceDepth(depthGrid, x, y) : (x, y) => head.faceDepth3D(x, y) / R0)
    : null;

  const uHead = new Float32Array(stride), uRoll = new Float32Array(stride);
  const uBody = new Float32Array(stride), uComp = new Float32Array(stride);
  const gridBase = new Float32Array(stride), gridFg = new Float32Array(stride);
  const gridBack = hasBack ? new Float32Array(stride) : gridBase;
  const badMask = new Uint8Array(GG), blurTmp = new Float32Array(GG);
  const tmpD = [0, 0], tmpW = [0, 0], tmpC = [0, 0], lastPose = { yaw: 0, pitch: 0, roll: 0 };
  let lastKey = '', pSy = 0, pCy = 1, pSp = 0, pCp = 1, pCr = rCos, pSr = rSin, pActive = false;

  function interp2D(src, vx, vy, dst) {
    const fx = clamp((vx + 1) * 2, 0, 4), fy = clamp((vy + 1) * 2, 0, 4);
    const ix0 = Math.min(3, Math.floor(fx)), iy0 = Math.min(3, Math.floor(fy));
    const tx = fx - ix0, ty = fy - iy0, o00 = (iy0 * 5 + ix0) * stride, o01 = o00 + 5 * stride;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    for (let i = 0; i < stride; i++) dst[i] = w00 * src[o00 + i] + w10 * src[o00 + stride + i] + w01 * src[o01 + i] + w11 * src[o01 + stride + i];
  }

  function interp1D(src, v, dst) {
    const f = clamp((v + 1) * 4, 0, 8), i0 = Math.min(7, Math.floor(f)), t = f - i0, o = i0 * stride;
    for (let i = 0; i < stride; i++) dst[i] = lerp(src[o + i], src[o + stride + i], t);
  }

  function composeGrid(uA, boxA, uB, boxB, dst) {
    const hA = boxA[2] / G, invHB = G / boxB[2];
    for (let r = 0, idx = 0; r < G; r++) {
      const vc = boxA[1] + (r + 0.5) * hA;
      for (let c = 0; c < G; c++, idx++) {
        const ax0 = uA[idx], ay0 = uA[GG + idx];
        const gx = clamp((boxA[0] + (c + 0.5) * hA + ax0 - boxB[0]) * invHB - 0.5, 0, G1);
        const gy = clamp((vc + ay0 - boxB[1]) * invHB - 0.5, 0, G1);
        bilerpGrid(uB, G, GG, gx, gy, 1, tmpC);
        dst[idx] = ax0 + tmpC[0]; dst[GG + idx] = ay0 + tmpC[1];
      }
    }
  }

  function untangle(u, boxSpan, minDet = 0.20, maxIters = 4) {
    for (let it = 0; it < maxIters && neuralGridMinDet(u, G, badMask, minDet, boxSpan) < minDet; it++) {
      for (let ch = 0; ch < 2; ch++) {
        const off = ch * GG;
        for (let r = 0, idx = 0; r < G; r++) {
          const ro0 = off + (r > 0 ? r - 1 : 0) * G, ro1 = off + r * G, ro2 = off + (r < G1 ? r + 1 : G1) * G;
          for (let c = 0; c < G; c++, idx++) {
            if (!badMask[idx]) continue;
            const c0 = c > 0 ? c - 1 : 0, c1 = c < G1 ? c + 1 : G1;
            blurTmp[idx] = (u[ro0 + c0] + u[ro0 + c] + u[ro0 + c1] + u[ro1 + c0] + u[ro1 + c] + u[ro1 + c1] + u[ro2 + c0] + u[ro2 + c] + u[ro2 + c1]) / 9;
          }
        }
        for (let idx = 0; idx < GG; idx++) if (badMask[idx]) u[off + idx] = lerp(u[off + idx], blurTmp[idx], 0.35);
      }
    }
  }

  function solvePass(headG, rollG, box, hy, hx, nz, out) {
    interp2D(headG, hy, hx, uHead);
    interp1D(rollG, nz, uRoll);
    composeGrid(uHead, box, uRoll, box, uComp);
    composeGrid(uComp, box, uBody, fullBox, out);
    untangle(out, box[2]);
  }

  function update(yawDeg = 0, pitchDeg = 0, rollDeltaDeg = 0, bodyYawDeg = 0, bodyLeanDeg = 0) {
    const hy = clamp(-yawDeg / axisScale.yawDeg, -1, 1);
    const hx = clamp(pitchDeg / axisScale.pitchDeg, -1, 1);
    const nz = clamp(-rollDeltaDeg / axisScale.rollDeg, -1, 1);
    const by = clamp(-bodyYawDeg / axisScale.bodyYawDeg, -1, 1);
    const bz = clamp(-bodyLeanDeg / axisScale.bodyLeanDeg, -1, 1);
    const key = `${hy.toFixed(5)},${hx.toFixed(5)},${nz.toFixed(5)},${by.toFixed(5)},${bz.toFixed(5)}`;
    if (key === lastKey) return;
    lastKey = key;
    if (Math.max(Math.abs(hy), Math.abs(hx), Math.abs(nz), Math.abs(by), Math.abs(bz)) < 1e-6) {
      gridBase.fill(0); gridFg.fill(0); if (hasBack) gridBack.fill(0); uBody.fill(0);
      pSy = 0; pCy = 1; pSp = 0; pCp = 1; pCr = rCos; pSr = rSin; pActive = false; return;
    }
    const yRad = yawDeg * DEG, pRad = pitchDeg * DEG, rRad = restRoll + rollDeltaDeg * DEG;
    pSy = Math.sin(yRad); pCy = Math.cos(yRad); pSp = Math.sin(pRad); pCp = Math.cos(pRad);
    pCr = Math.cos(rRad); pSr = Math.sin(rRad);
    pActive = hasGeom && (Math.abs(pSy) + Math.abs(pSp) > 1e-5);
    interp2D(body, by, bz, uBody);
    solvePass(headBase, rollBase, hb, hy, hx, nz, gridBase);
    solvePass(headFg, rollFg, hb, hy, hx, nz, gridFg);
    if (hasBack) solvePass(headBack, rollBack, fullBox, hy, hx, nz, gridBack);
  }

  function sampleDisp(grid, xw, yw, out, box = null) {
    const w = 1 - sstep(wf0, wf1, yw);
    if (w <= 0) { out[0] = 0; out[1] = 0; return; }
    const b = box || (grid === gridBase || grid === gridFg ? hb : fullBox);
    const invH = G / b[2];
    bicubicGrid(grid, G, GG, clamp((S * xw + TX - b[0]) * invH - 0.5, 0, G1), clamp((S * yw + TY - b[1]) * invH - 0.5, 0, G1), invS * w, out);
  }

  function headToWorld(xl, yl, out) {
    if (!hasRestRoll) { out[0] = xl; out[1] = yl; return; }
    const rx = xl - PIV[0], ry = yl - PIV[1];
    out[0] = PIV[0] + rx * rCos - ry * rSin;
    out[1] = PIV[1] + rx * rSin + ry * rCos;
  }

  function faceRadius(x0, y) {
    return ((x0 < 0 && SKIN.RL) ? SKIN.RL(y) : (x0 > 0 && SKIN.RR) ? SKIN.RR(y) : SKIN.R(y)) + EDGE_BAND;
  }

  function addFaceRelief(xl, yl, out, extraZ = 0) {
    if (!pActive) return;
    const x0 = xl - HX, y0 = yl - PY;
    const u = x0 / Math.max(faceRadius(x0, yl), 12), v = (yl - FACE_TOP) / FACE_H;
    const env = (1 - sstep(0.45, 1.02, Math.abs(u))) * sstep(0.24, 0.45, v) * (1 - sstep(0.76, 0.99, v));
    if (env <= 1e-5) return;
    const zRel = Math.max(0, zNorm(xl, yl) - 0.22) + extraZ;
    const persp = 1 / Math.max(0.75, 1 + (x0 * pSy) / (5.6 * R0)) - 1;
    const rx = ((0.52 * zRel * R0) * pSy + x0 * (pCy - 1) * 0.72 + x0 * persp * 0.52) * env;
    const ry = ((-0.28 * zRel * R0) * pSp + y0 * (pCp - 1) * 0.48 + y0 * persp * 0.28) * env;
    out[0] += rx * pCr - ry * pSr;
    out[1] += rx * pSr + ry * pCr;
  }

  function addFgRelief(xl, yl, out) {
    if (!pActive) return;
    const x0 = xl - HX;
    const u = x0 / Math.max(faceRadius(x0, yl), 12), v = (yl - FACE_TOP) / FACE_H;
    const env = (1 - sstep(0.45, 0.90, Math.abs(u))) * sstep(0.02, 0.22, v) * (1 - sstep(0.42, 0.66, v));
    if (env <= 1e-5) return;
    const rx = (0.20 * R0 * pSy) * env, ry = (-0.14 * R0 * pSp) * env;
    out[0] += rx * pCr - ry * pSr;
    out[1] += rx * pSr + ry * pCr;
  }

  const mapPlane = (grid, box, xw, yw, o) => { sampleDisp(grid, xw, yw, tmpD, box); o[0] = xw + tmpD[0]; o[1] = yw + tmpD[1]; };
  const mapBase = (xw, yw, o) => mapPlane(gridBase, hb, xw, yw, o);
  const mapFg = (xw, yw, o) => mapPlane(gridFg, hb, xw, yw, o);
  const mapHead = (plane, xl, yl, o, extraZ = 0) => {
    headToWorld(xl, yl, tmpW);
    const fg = plane === true || plane === 'fg', bk = plane === 'back';
    mapPlane(fg ? gridFg : bk ? gridBack : gridBase, bk ? backBox : hb, tmpW[0], tmpW[1], o);
    if (fg) addFgRelief(xl, yl, o);
    else if (!bk) addFaceRelief(xl, yl, o, extraZ);
  };
  const mapHeadBase = (xl, yl, o, extraZ = 0) => mapHead('base', xl, yl, o, extraZ);

  function applyBody(mesh, yTop = 0, yBot = 0) {
    const r = mesh.rest, p = mesh.pos, neck = yBot > yTop;
    for (let k = 0; k < mesh.n; k++) {
      const x = r[k * 2], y = r[k * 2 + 1], w = neck ? 1 - sstep(yTop, yBot, y) : 0;
      sampleDisp(uBody, x, y, tmpD, fullBox);
      if (w > 1e-4) { sampleDisp(gridBase, x, y, tmpW, hb); p[k * 2] += lerp(tmpD[0], tmpW[0], w); p[k * 2 + 1] += lerp(tmpD[1], tmpW[1], w); }
      else { p[k * 2] += tmpD[0]; p[k * 2 + 1] += tmpD[1]; }
    }
  }
  const applyNeck = (mesh, yTop, yBot) => applyBody(mesh, yTop, Math.max(yTop + 8, yBot));

  function applyHeadMesh(mesh, plane) {
    const p = mesh.pos;
    for (let k = 0; k < mesh.n; k++) { mapHead(plane, p[k * 2], p[k * 2 + 1], tmpD); p[k * 2] = tmpD[0]; p[k * 2 + 1] = tmpD[1]; }
  }

  function makeGroup(ax, ay, opt = null) {
    const extraZ = opt?.isNose ? 0.16 : opt?.isBrow ? 0.03 : 0;
    const g = { ax, ay, p: [ax, ay], sx: 1, sy: 1 }, p0 = [0, 0], px = [0, 0], py = [0, 0];
    g.update = () => {
      mapHeadBase(ax, ay, p0, extraZ); mapHeadBase(ax + eps, ay, px, extraZ); mapHeadBase(ax, ay + eps, py, extraZ);
      g.p[0] = p0[0]; g.p[1] = p0[1];
      g.sx = clamp(Math.hypot(px[0] - p0[0], px[1] - p0[1]) / eps, 0.45, 1.35);
      g.sy = clamp(Math.hypot(py[0] - p0[0], py[1] - p0[1]) / eps, 0.45, 1.35);
    };
    g.apply = (x, y, o) => mapHeadBase(x, y, o, extraZ);
    return g;
  }

  const clampPose = (y = 0, p = 0, r = 0, cp = null) => clampNeuralPose(limits, y, p, r, cp);

  function stepPose(F, _tune, userBody = 1) {
    const cp = clampPose(F.yaw || 0, F.pitch || 0, F.roll || 0);
    const yDeg = cp.yaw, pDeg = cp.pitch, rDeg = cp.roll;
    lastPose.yaw = yDeg; lastPose.pitch = pDeg; lastPose.roll = rDeg;
    const bGain = clamp(userBody, 0, 1);
    const byDeg = clamp(((F.bodyX || 0) * 6 + yDeg * 0.50) * bGain, -axisScale.bodyYawDeg * 0.85, axisScale.bodyYawDeg * 0.85);
    const bzDeg = clamp(((F.bodyZ || 0) * 0.9 + rDeg * 0.14) * bGain, -axisScale.bodyLeanDeg * 0.18, axisScale.bodyLeanDeg * 0.18);
    update(yDeg, pDeg, rDeg, byDeg, bzDeg);
    if (head?.pose) {
      const yaw = yDeg * DEG, pitch = pDeg * DEG, dr = rDeg * DEG, roll = head.pose.restRoll + dr;
      Object.assign(head.pose, {
        sinY: Math.sin(yaw), cosY: Math.cos(yaw), sinP: Math.sin(pitch), cosP: Math.cos(pitch),
        headRollDelta: dr, sr: Math.sin(roll), cr: Math.cos(roll), neckSr: Math.sin(dr), neckCr: Math.cos(dr),
        clumpC1: Math.cos(head.pose.restRoll + dr * 0.3), clumpS1: Math.sin(head.pose.restRoll + dr * 0.3),
        hairC1: Math.cos(head.pose.restRoll + dr * 0.2), hairS1: Math.sin(head.pose.restRoll + dr * 0.2),
        down: clamp(-pDeg / Math.max(1, axisScale.pitchDeg), 0, 1), ox: 0, oy: 0, anchorDx: 0, anchorDy: 0,
      });
    }
  }

  function reset() { lastKey = ''; lastPose.yaw = lastPose.pitch = lastPose.roll = 0; pSy = 0; pCy = 1; pSp = 0; pCp = 1; pCr = rCos; pSr = rSin; pActive = false; gridBase.fill(0); gridFg.fill(0); if (hasBack) gridBack.fill(0); uBody.fill(0); }

  return {
    grid: G, headBox: hb, hasBack, axisScale, limits, lastPose, clampPose,
    getAutoLimits, getPoseLimits, setPoseLimits, resetPoseLimits, waistFade: [wf0, wf1], gridBase, gridFg, gridBack, uBody,
    update, stepPose, sampleDisp, mapBase, mapFg, headToWorld, mapHeadBase, mapHead,
    applyBody, applyNeck, applyHeadMesh, makeGroup, reset,
    minDetBase: () => neuralGridMinDet(gridBase, G, null, 0, hb[2]),
    minDetFg: () => neuralGridMinDet(gridFg, G, null, 0, hb[2]),
    minDetBack: () => neuralGridMinDet(gridBack, G, null, 0, backBox[2]),
  };
}
