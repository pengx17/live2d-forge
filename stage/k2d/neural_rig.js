import { clamp, lerp, sstep, DEG } from './head3d_k2d.js';

export function isNeuralFg(L) {
  const p = L?.path || '', n = L?.name || '';
  return p.startsWith('頭/前髪') || p.startsWith('頭/ピン留め') || p.startsWith('頭/耳飾')
    || n === '前髪' || n === 'headwear_base' || n === 'headwear_detail_front';
}

export function wrapPhysHead(head) {
  const id = (x, y, o) => { o[0] = x; o[1] = y; };
  return { ...head, surfMap: (_s, x, y, o) => id(x, y, o), headPose: () => {}, clumpPose: () => {}, hairPose: () => {}, bodyT: id };
}

export function wrapNeuralHairPart(p, L, neural) {
  const fg = isNeuralFg(L);
  if (p.deformMesh) { const rawM = p.deformMesh; p.deformMesh = m => { rawM(m); neural.applyHeadMesh(m, fg); }; }
  if (p.deform) { const rawD = p.deform; p.deform = (x, y, o) => { rawD(x, y, o); neural.mapHead(fg, o[0], o[1], o); }; }
  return p;
}

function decodeI16Grid(b64, expected, qScale) {
  if (typeof b64 !== 'string' || !b64.length) return null;
  const bin = atob(b64);
  if (bin.length !== expected * 2) return null;
  const out = new Float32Array(expected);
  for (let i = 0; i < expected; i++) {
    const raw = bin.charCodeAt(i * 2) | (bin.charCodeAt(i * 2 + 1) << 8);
    out[i] = ((raw << 16) >> 16) * qScale;
  }
  return out;
}

function bilerpGrid(grid, G, GG, gx, gy, scale, out) {
  const x0 = Math.min(G - 2, Math.floor(gx)), y0 = Math.min(G - 2, Math.floor(gy));
  const tx = gx - x0, ty = gy - y0, i = y0 * G + x0;
  const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
  out[0] = (w00 * grid[i] + w10 * grid[i + 1] + w01 * grid[i + G] + w11 * grid[i + G + 1]) * scale;
  out[1] = (w00 * grid[GG + i] + w10 * grid[GG + i + 1] + w01 * grid[GG + i + G] + w11 * grid[GG + i + G + 1]) * scale;
}

export function neuralGridMinDet(grid, G, badMask = null, minDet = 0) {
  const GG = G * G, h = 512 / G, invH2 = 1 / (h * h);
  let best = Infinity;
  if (badMask) badMask.fill(0);
  for (let r = 0; r < G - 1; r++) {
    for (let c = 0; c < G - 1; c++) {
      const i = r * G + c, j = i + G;
      const x00 = c * h + grid[i], y00 = r * h + grid[GG + i];
      const x10 = x00 + h + grid[i + 1] - grid[i], y10 = r * h + grid[GG + i + 1];
      const x01 = c * h + grid[j], y01 = y00 + h + grid[GG + j] - grid[GG + i];
      const x11 = x01 + h + grid[j + 1] - grid[j], y11 = y10 + h + grid[GG + j + 1] - grid[GG + i + 1];
      const d = Math.min(
        (x10 - x00) * (y01 - y00) - (x01 - x00) * (y10 - y00),
        (x11 - x01) * (y11 - y10) - (x11 - x10) * (y11 - y01),
      ) * invH2;
      if (d < best) best = d;
      if (badMask && d < minDet) badMask[i] = badMask[i + 1] = badMask[j] = badMask[j + 1] = 1;
    }
  }
  return best;
}

export function createNeuralRig(cfg, head = null) {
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

  const { S, TX, TY } = fr, invS = 1 / S, invH = G / 512;
  const wf0 = cfg.waistFade?.[0] ?? 1e9, wf1 = Math.max(wf0 + 1e-3, cfg.waistFade?.[1] ?? wf0 + 1);
  const ax = cfg.axisScale || {};
  const axisScale = {
    yawDeg: ax.yawDeg > 0 ? ax.yawDeg : 28, pitchDeg: ax.pitchDeg > 0 ? ax.pitchDeg : 22,
    rollDeg: ax.rollDeg > 0 ? ax.rollDeg : 20, bodyYawDeg: ax.bodyYawDeg > 0 ? ax.bodyYawDeg : 16,
    bodyLeanDeg: ax.bodyLeanDeg > 0 ? ax.bodyLeanDeg : 10,
  };
  const PIV = head?.PIV || [0, 0], restRoll = head?.pose?.restRoll || 0;
  const hasRestRoll = Math.abs(restRoll) > 1e-6, rCos = Math.cos(restRoll), rSin = Math.sin(restRoll);
  const eps = Math.max(4, (head?.R0 || 90) * 0.08);

  const uHead = new Float32Array(stride), uRoll = new Float32Array(stride);
  const uBody = new Float32Array(stride), uComp = new Float32Array(stride);
  const gridBase = new Float32Array(stride), gridFg = new Float32Array(stride);
  const badMask = new Uint8Array(GG), blurTmp = new Float32Array(GG);
  const tmpD = [0, 0], tmpW = [0, 0], tmpC = [0, 0];
  let lastKey = '';

  function interp2D(src, vx, vy, dst) {
    const fx = clamp((vx + 1) * 2, 0, 4), fy = clamp((vy + 1) * 2, 0, 4);
    const ix0 = Math.min(3, Math.floor(fx)), iy0 = Math.min(3, Math.floor(fy));
    const tx = fx - ix0, ty = fy - iy0;
    const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
    const o00 = (iy0 * 5 + ix0) * stride, o01 = o00 + 5 * stride;
    for (let i = 0; i < stride; i++) {
      dst[i] = w00 * src[o00 + i] + w10 * src[o00 + stride + i] + w01 * src[o01 + i] + w11 * src[o01 + stride + i];
    }
  }

  function interp1D(src, v, dst) {
    const f = clamp((v + 1) * 4, 0, 8), i0 = Math.min(7, Math.floor(f)), t = f - i0, o = i0 * stride;
    for (let i = 0; i < stride; i++) dst[i] = lerp(src[o + i], src[o + stride + i], t);
  }

  function compose(uA, uB, dst) {
    for (let r = 0, idx = 0; r < G; r++) {
      for (let c = 0; c < G; c++, idx++) {
        const ax0 = uA[idx], ay0 = uA[GG + idx];
        bilerpGrid(uB, G, GG, clamp(c + ax0 * invH, 0, G1), clamp(r + ay0 * invH, 0, G1), 1, tmpC);
        dst[idx] = ax0 + tmpC[0];
        dst[GG + idx] = ay0 + tmpC[1];
      }
    }
  }

  function untangle(u, minDet = 0.20, maxIters = 4) {
    for (let it = 0; it < maxIters && neuralGridMinDet(u, G, badMask, minDet) < minDet; it++) {
      for (let ch = 0; ch < 2; ch++) {
        const off = ch * GG;
        for (let r = 0, idx = 0; r < G; r++) {
          const r0 = r > 0 ? r - 1 : 0, r1 = r < G1 ? r + 1 : G1;
          for (let c = 0; c < G; c++, idx++) {
            if (!badMask[idx]) continue;
            const c0 = c > 0 ? c - 1 : 0, c1 = c < G1 ? c + 1 : G1;
            let sum = 0;
            for (const rr of [r0, r, r1]) { const ro = off + rr * G; sum += u[ro + c0] + u[ro + c] + u[ro + c1]; }
            blurTmp[idx] = sum / 9;
          }
        }
        for (let idx = 0; idx < GG; idx++) if (badMask[idx]) u[off + idx] = lerp(u[off + idx], blurTmp[idx], 0.35);
      }
    }
  }

  function solvePass(headG, rollG, hy, hx, nz, out) {
    interp2D(headG, hy, hx, uHead);
    interp1D(rollG, nz, uRoll);
    compose(uHead, uRoll, uComp);
    compose(uComp, uBody, out);
    untangle(out);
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
      gridBase.fill(0); gridFg.fill(0); uBody.fill(0); return;
    }
    interp2D(body, by, bz, uBody);
    solvePass(headBase, rollBase, hy, hx, nz, gridBase);
    solvePass(headFg, rollFg, hy, hx, nz, gridFg);
  }

  function sampleDisp(grid, xw, yw, out) {
    const w = 1 - sstep(wf0, wf1, yw);
    if (w <= 0) { out[0] = 0; out[1] = 0; return; }
    bilerpGrid(grid, G, GG, clamp((S * xw + TX) * invH - 0.5, 0, G1), clamp((S * yw + TY) * invH - 0.5, 0, G1), invS * w, out);
  }

  function headToWorld(xl, yl, out) {
    if (!hasRestRoll) { out[0] = xl; out[1] = yl; return; }
    const rx = xl - PIV[0], ry = yl - PIV[1];
    out[0] = PIV[0] + rx * rCos - ry * rSin;
    out[1] = PIV[1] + rx * rSin + ry * rCos;
  }

  const mapBase = (xw, yw, o) => { sampleDisp(gridBase, xw, yw, tmpD); o[0] = xw + tmpD[0]; o[1] = yw + tmpD[1]; };
  const mapFg = (xw, yw, o) => { sampleDisp(gridFg, xw, yw, tmpD); o[0] = xw + tmpD[0]; o[1] = yw + tmpD[1]; };
  const mapHeadBase = (xl, yl, o) => { headToWorld(xl, yl, tmpW); mapBase(tmpW[0], tmpW[1], o); };
  const mapHeadFg = (xl, yl, o) => { headToWorld(xl, yl, tmpW); mapFg(tmpW[0], tmpW[1], o); };
  const mapHead = (fg, xl, yl, o) => (fg ? mapHeadFg : mapHeadBase)(xl, yl, o);

  function applyBody(mesh, isNeck = false) {
    const grid = isNeck ? gridBase : uBody, r = mesh.rest, p = mesh.pos;
    for (let k = 0; k < mesh.n; k++) {
      sampleDisp(grid, r[k * 2], r[k * 2 + 1], tmpD);
      p[k * 2] += tmpD[0]; p[k * 2 + 1] += tmpD[1];
    }
  }

  function applyHeadMesh(mesh, fg) {
    const p = mesh.pos, fn = fg ? mapHeadFg : mapHeadBase;
    for (let k = 0; k < mesh.n; k++) { fn(p[k * 2], p[k * 2 + 1], tmpD); p[k * 2] = tmpD[0]; p[k * 2 + 1] = tmpD[1]; }
  }

  function makeGroup(ax, ay) {
    const g = { ax, ay, p: [ax, ay], sx: 1, sy: 1 }, p0 = [0, 0], px = [0, 0], py = [0, 0];
    g.update = () => {
      mapHeadBase(ax, ay, p0); mapHeadBase(ax + eps, ay, px); mapHeadBase(ax, ay + eps, py);
      g.p[0] = p0[0]; g.p[1] = p0[1];
      g.sx = clamp(Math.hypot(px[0] - p0[0], px[1] - p0[1]) / eps, 0.45, 1.35);
      g.sy = clamp(Math.hypot(py[0] - p0[0], py[1] - p0[1]) / eps, 0.45, 1.35);
    };
    g.apply = (x, y, o) => mapHeadBase(x, y, o);
    return g;
  }

  function stepPose(F, _tune, userBody = 1) {
    const yDeg = clamp(F.yaw || 0, -axisScale.yawDeg, axisScale.yawDeg);
    const pDeg = clamp(F.pitch || 0, -axisScale.pitchDeg, axisScale.pitchDeg);
    const rDeg = clamp(F.roll || 0, -axisScale.rollDeg * 0.45, axisScale.rollDeg * 0.45);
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

  function reset() { lastKey = ''; gridBase.fill(0); gridFg.fill(0); uBody.fill(0); }

  return {
    grid: G, axisScale, waistFade: [wf0, wf1], gridBase, gridFg, uBody,
    update, stepPose, sampleDisp, mapBase, mapFg, headToWorld, mapHeadBase, mapHeadFg, mapHead,
    applyBody, applyHeadMesh, makeGroup, reset,
    minDetBase: () => neuralGridMinDet(gridBase, G),
    minDetFg: () => neuralGridMinDet(gridFg, G),
  };
}
