const GLOSS_V = 228;
const GLOSS_CHROMA = 0.16;
const GLOSS_MIN_FRAC = 0.0004;
const GLOSS_MAX_FRAC = 0.065;
const GLOSS_MIN_PX = 4;
const GLOSS_FILL = 0.34;
const GLOSS_GROW = 0.075;

function medianOf(arr) {
  if (!arr.length) return 0;
  arr.sort((a, b) => a - b);
  return arr[arr.length >> 1];
}

function dilateDisk(mask, w, h, r) {
  const out = new Uint8Array(w * h);
  const r2 = r * r;
  const offs = [];
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      if (dx * dx + dy * dy <= r2) offs.push([dx, dy]);
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      for (let i = 0; i < offs.length; i++) {
        const nx = x + offs[i][0], ny = y + offs[i][1];
        if (nx >= 0 && nx < w && ny >= 0 && ny < h) out[ny * w + nx] = 1;
      }
    }
  }
  return out;
}

function polarInpaintIris(rgba, inner, hole, w, h, cx, cy, rx, ry) {
  const nRad = 18;
  const nAng = 24;
  const radR = new Float32Array(nRad);
  const radG = new Float32Array(nRad);
  const radB = new Float32Array(nRad);
  const radCnt = new Uint32Array(nRad);
  const cellR = new Float32Array(nRad * nAng);
  const cellG = new Float32Array(nRad * nAng);
  const cellB = new Float32Array(nRad * nAng);
  const cellCnt = new Uint32Array(nRad * nAng);
  let allR = 0, allG = 0, allB = 0, allCnt = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!inner[idx] || hole[idx]) continue;
      const dx = (x - cx) / Math.max(1, rx);
      const dy = (y - cy) / Math.max(1, ry);
      const r = Math.min(0.999, Math.hypot(dx, dy));
      const ang = (Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI);
      const rb = Math.min(nRad - 1, Math.floor(r * nRad));
      const ab = Math.min(nAng - 1, Math.floor(ang * nAng));
      const p4 = idx * 4;
      const pr = rgba[p4], pg = rgba[p4 + 1], pb = rgba[p4 + 2];
      radR[rb] += pr; radG[rb] += pg; radB[rb] += pb; radCnt[rb]++;
      const ci = rb * nAng + ab;
      cellR[ci] += pr; cellG[ci] += pg; cellB[ci] += pb; cellCnt[ci]++;
      allR += pr; allG += pg; allB += pb; allCnt++;
    }
  }
  if (!allCnt) return null;
  const defR = allR / allCnt, defG = allG / allCnt, defB = allB / allCnt;
  for (let rb = 0; rb < nRad; rb++) {
    if (radCnt[rb]) {
      radR[rb] /= radCnt[rb]; radG[rb] /= radCnt[rb]; radB[rb] /= radCnt[rb];
    } else {
      radR[rb] = defR; radG[rb] = defG; radB[rb] = defB;
    }
  }

  const base = new Uint8ClampedArray(rgba);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (!hole[idx] || !inner[idx]) continue;
      const dx = (x - cx) / Math.max(1, rx);
      const dy = (y - cy) / Math.max(1, ry);
      const r = Math.min(0.999, Math.hypot(dx, dy));
      const ang = (Math.atan2(dy, dx) + Math.PI) / (2 * Math.PI);
      const rb = Math.min(nRad - 1, Math.floor(r * nRad));
      const ab = Math.min(nAng - 1, Math.floor(ang * nAng));
      let accR = 0, accG = 0, accB = 0, wSum = 0;
      for (let da = -2; da <= 2; da++) {
        const na = (ab + da + nAng) % nAng;
        const ci = rb * nAng + na;
        if (cellCnt[ci]) {
          const wt = 1 / (1 + Math.abs(da));
          accR += (cellR[ci] / cellCnt[ci]) * wt;
          accG += (cellG[ci] / cellCnt[ci]) * wt;
          accB += (cellB[ci] / cellCnt[ci]) * wt;
          wSum += wt;
        }
      }
      const p4 = idx * 4;
      if (wSum > 0) {
        base[p4] = Math.round(0.75 * (accR / wSum) + 0.25 * radR[rb]);
        base[p4 + 1] = Math.round(0.75 * (accG / wSum) + 0.25 * radG[rb]);
        base[p4 + 2] = Math.round(0.75 * (accB / wSum) + 0.25 * radB[rb]);
      } else {
        base[p4] = Math.round(radR[rb]);
        base[p4 + 1] = Math.round(radG[rb]);
        base[p4 + 2] = Math.round(radB[rb]);
      }
    }
  }
  return base;
}

export function extractIrisGlossFromRegion(rgba, w, h) {
  const n = w * h;
  const inner = new Uint8Array(n);
  let area = 0;
  let ix0 = w, ix1 = 0, iy0 = h, iy1 = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (rgba[idx * 4 + 3] > 128) {
        inner[idx] = 1;
        area++;
        if (x < ix0) ix0 = x; if (x > ix1) ix1 = x;
        if (y < iy0) iy0 = y; if (y > iy1) iy1 = y;
      }
    }
  }
  if (area < 64 || ix1 <= ix0 || iy1 <= iy0) return null;

  const irisVs = [];
  for (let i = 0; i < n; i++) {
    if (!inner[i]) continue;
    const p4 = i * 4;
    irisVs.push(Math.max(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]));
  }
  const medV = medianOf(irisVs);

  const runSelect = (vMin, chromaMax) => {
    const bright = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (!inner[i]) continue;
      const p4 = i * 4;
      const r = rgba[p4], g = rgba[p4 + 1], b = rgba[p4 + 2];
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const chroma = (mx - mn) / Math.max(1, mx);
      if (mx >= vMin && chroma <= chromaMax) bright[i] = 1;
    }
    const visited = new Uint8Array(n);
    const keep = new Uint8Array(n);
    const coreR = new Uint8Array(n);
    const coreG = new Uint8Array(n);
    const coreB = new Uint8Array(n);
    const minSz = Math.max(GLOSS_MIN_PX, GLOSS_MIN_FRAC * area);
    const maxSz = GLOSS_MAX_FRAC * area;
    const qx = new Int32Array(n);
    const qy = new Int32Array(n);
    let keepCount = 0;

    for (let sy = iy0; sy <= iy1; sy++) {
      for (let sx = ix0; sx <= ix1; sx++) {
        const sIdx = sy * w + sx;
        if (!bright[sIdx] || visited[sIdx]) continue;
        let head = 0, tail = 0;
        qx[tail] = sx; qy[tail] = sy; tail++;
        visited[sIdx] = 1;
        let bx0 = sx, bx1 = sx, by0 = sy, by1 = sy;
        while (head < tail) {
          const cx = qx[head], cy = qy[head]; head++;
          if (cx < bx0) bx0 = cx; if (cx > bx1) bx1 = cx;
          if (cy < by0) by0 = cy; if (cy > by1) by1 = cy;
          const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];
          for (let d = 0; d < 4; d++) {
            const nx = cx + dirs[d][0], ny = cy + dirs[d][1];
            if (nx < ix0 || nx > ix1 || ny < iy0 || ny > iy1) continue;
            const ni = ny * w + nx;
            if (bright[ni] && !visited[ni]) {
              visited[ni] = 1;
              qx[tail] = nx; qy[tail] = ny; tail++;
            }
          }
        }
        const sz = tail;
        const bw = bx1 - bx0 + 1, bh = by1 - by0 + 1;
        if (sz >= minSz && sz <= maxSz && sz / (bw * bh) >= GLOSS_FILL) {
          const rs = [], gs = [], bs = [];
          for (let k = 0; k < sz; k++) {
            const p4 = (qy[k] * w + qx[k]) * 4;
            rs.push(rgba[p4]); gs.push(rgba[p4 + 1]); bs.push(rgba[p4 + 2]);
          }
          const mr = medianOf(rs), mg = medianOf(gs), mb = medianOf(bs);
          for (let k = 0; k < sz; k++) {
            const idx = qy[k] * w + qx[k];
            keep[idx] = 1;
            coreR[idx] = mr; coreG[idx] = mg; coreB[idx] = mb;
            keepCount++;
          }
        }
      }
    }
    return { keep, coreR, coreG, coreB, keepCount };
  };

  let sel = runSelect(GLOSS_V, GLOSS_CHROMA);
  if (!sel.keepCount) {
    sel = runSelect(Math.max(200, medV + 55), 0.30);
  }
  const { keep, coreR, coreG, coreB, keepCount } = sel;
  if (!keepCount) return null;

  const cx = 0.5 * (ix0 + ix1), cy = 0.5 * (iy0 + iy1);
  const rx = 0.5 * (ix1 - ix0 + 1), ry = 0.5 * (iy1 - iy0 + 1);
  const grow = Math.max(2, Math.round(GLOSS_GROW * Math.min(rx, ry)));
  const hole = dilateDisk(keep, w, h, grow);
  const base = polarInpaintIris(rgba, inner, hole, w, h, cx, cy, rx, ry);
  if (!base) return null;

  const gloss = new Uint8ClampedArray(n * 4);
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const idx = y * w + x;
      if (!hole[idx] || !inner[idx]) continue;
      let bestR = 255, bestG = 255, bestB = 255;
      if (keep[idx]) {
        bestR = coreR[idx]; bestG = coreG[idx]; bestB = coreB[idx];
      } else {
        let bestD = 1e9;
        for (let dy = -grow; dy <= grow; dy++) {
          for (let dx = -grow; dx <= grow; dx++) {
            const nx = x + dx, ny = y + dy;
            if (nx < ix0 || nx > ix1 || ny < iy0 || ny > iy1) continue;
            const ni = ny * w + nx;
            if (keep[ni]) {
              const d = dx * dx + dy * dy;
              if (d < bestD) { bestD = d; bestR = coreR[ni]; bestG = coreG[ni]; bestB = coreB[ni]; }
            }
          }
        }
      }
      const p4 = idx * 4;
      const floorV = Math.max(base[p4], base[p4 + 1], base[p4 + 2]);
      const origV = Math.max(rgba[p4], rgba[p4 + 1], rgba[p4 + 2]);
      const litV = Math.max(bestR, bestG, bestB);
      const share = Math.max(0, Math.min(1, (origV - floorV) / Math.max(1, litV - floorV)));
      if (share > 0.04) {
        gloss[p4] = bestR;
        gloss[p4 + 1] = bestG;
        gloss[p4 + 2] = bestB;
        gloss[p4 + 3] = Math.round(share * 255);
      }
    }
  }
  return { base, gloss, keepCount };
}
