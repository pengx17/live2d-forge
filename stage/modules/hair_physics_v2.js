export function smoothstep01(x) {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

export function advanceSpring(st, start, end, dt, omega, damping) {
  if (!(dt > 1e-9) || !(omega > 1e-6)) {
    st.x = end;
    st.v = 0;
    return;
  }
  const slope = (end - start) / dt;
  const e = st.x - start;
  const u = st.v - slope;
  const a = omega * damping;
  let c, s;
  if (damping < 0.9999) {
    const b = omega * Math.sqrt(Math.max(1e-12, 1 - damping * damping));
    const decay = Math.exp(-a * dt);
    c = decay * Math.cos(b * dt);
    s = decay * Math.sin(b * dt) / b;
  } else if (damping <= 1.0001) {
    const decay = Math.exp(-a * dt);
    c = decay;
    s = dt * decay;
  } else {
    const b = omega * Math.sqrt(damping * damping - 1);
    const slow = Math.exp(-(a - b) * dt);
    const fast = Math.exp(-(a + b) * dt);
    c = 0.5 * (slow + fast);
    s = (slow - fast) / (2 * b);
  }
  st.x = end + c * e + s * (u + a * e);
  st.v = slope + c * u - s * (a * u + omega * omega * e);
}

function medianArr(arr) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return (s.length & 1) ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

class MinHeap {
  constructor(cap) {
    this.keys = new Float64Array(cap);
    this.vals = new Int32Array(cap);
    this.size = 0;
  }
  push(key, val) {
    let i = this.size++;
    if (i >= this.keys.length) {
      const nk = new Float64Array(this.keys.length * 2);
      const nv = new Int32Array(this.vals.length * 2);
      nk.set(this.keys);
      nv.set(this.vals);
      this.keys = nk;
      this.vals = nv;
    }
    this.keys[i] = key;
    this.vals[i] = val;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.keys[p] <= this.keys[i]) break;
      const tk = this.keys[p]; this.keys[p] = this.keys[i]; this.keys[i] = tk;
      const tv = this.vals[p]; this.vals[p] = this.vals[i]; this.vals[i] = tv;
      i = p;
    }
  }
  pop() {
    const val = this.vals[0];
    const key = this.keys[0];
    const n = --this.size;
    if (n > 0) {
      this.keys[0] = this.keys[n];
      this.vals[0] = this.vals[n];
      let i = 0;
      while (true) {
        const l = (i << 1) + 1;
        const r = l + 1;
        let m = i;
        if (l < n && this.keys[l] < this.keys[m]) m = l;
        if (r < n && this.keys[r] < this.keys[m]) m = r;
        if (m === i) break;
        const tk = this.keys[m]; this.keys[m] = this.keys[i]; this.keys[i] = tk;
        const tv = this.vals[m]; this.vals[m] = this.vals[i]; this.vals[i] = tv;
        i = m;
      }
    }
    return [key, val];
  }
}

const NB8_DX = [-1, 0, 1, -1, 1, -1, 0, 1];
const NB8_DY = [-1, -1, -1, 0, 0, 1, 1, 1];
const NB8_DIST = [Math.SQRT2, 1, Math.SQRT2, 1, 1, Math.SQRT2, 1, Math.SQRT2];

function collectHairRoleSet(roles) {
  const byId = new Map();
  if (!roles || typeof roles !== "object") return byId;
  const assign = (val, kind) => {
    if (!val) return;
    const list = Array.isArray(val) ? val : [val];
    for (const id of list) {
      if (typeof id === "string" && id && !byId.has(id)) byId.set(id, kind);
    }
  };
  assign(roles.front_hair, "front");
  assign(roles.bang_hair_l, "front");
  assign(roles.bang_hair_r, "front");
  assign(roles.side_hair_l, "side_lock");
  assign(roles.side_hair_r, "side_lock");
  assign(roles.back_hair_base, "back_base");
  assign(roles.back_hair_l, "back_side");
  assign(roles.back_hair_r, "back_side");
  assign(roles.back_hair_wisp_l, "wisp");
  assign(roles.back_hair_wisp_r, "wisp");
  for (const [k, v] of Object.entries(roles)) {
    if (!/hair|bang|ahoge|wisp|ponytail|twintail/i.test(k)) continue;
    let kind = "back_side";
    if (/front|bang/i.test(k)) kind = "front";
    else if (/side/i.test(k)) kind = "side_lock";
    else if (/base/i.test(k)) kind = "back_base";
    else if (/wisp|ahoge/i.test(k)) kind = "wisp";
    assign(v, kind);
  }
  return byId;
}

function classifyMeshKind(id, roleKinds, x0, x1, y0, y1, faceCx, faceW, faceY0, faceY1) {
  if (roleKinds.has(id)) return roleKinds.get(id);
  if (/front|bang/i.test(id)) return "front";
  if (/side/i.test(id)) return "side_lock";
  if (/wisp|ahoge/i.test(id)) return "wisp";
  if (/base/i.test(id)) return "back_base";
  const w = x1 - x0;
  const cx = 0.5 * (x0 + x1);
  if (Math.abs(cx - faceCx) < 0.35 * faceW && w < 1.15 * faceW && y1 <= faceY1 + 0.55 * (faceY1 - faceY0)) {
    return "back_base";
  }
  return "back_side";
}

function rasterizeMeshPaint(mesh, verts, texPage, x0, x1, y0, y1) {
  const W = Math.max(1, x1 - x0);
  const H = Math.max(1, y1 - y0);
  const MAX_G = 144;
  const cell = Math.max(W, H) / (MAX_G - 4);
  const gw = Math.max(8, Math.min(MAX_G, Math.ceil(W / cell) + 4));
  const gh = Math.max(8, Math.min(MAX_G, Math.ceil(H / cell) + 4));
  const ox = x0 - 2 * cell;
  const oy = y0 - 2 * cell;
  const N = gw * gh;
  const mask = new Uint8Array(N);
  const alphaMap = new Uint8Array(N);
  const lumaMap = new Uint8Array(N);
  lumaMap.fill(160);

  const indices = mesh.indices;
  const uvs = mesh.uvs;
  const hasTex = Boolean(texPage && texPage.alpha && uvs && uvs.length >= verts.length);
  const alphaArr = hasTex ? texPage.alpha : null;
  const lumaArr = hasTex && texPage.luma ? texPage.luma : null;
  const tw = hasTex ? texPage.tw : 0;
  const th = hasTex ? texPage.th : 0;
  const nV = verts.length >> 1;

  if (indices && indices.length >= 3) {
    for (let t = 0; t + 2 < indices.length; t += 3) {
      const ia = indices[t], ib = indices[t + 1], ic = indices[t + 2];
      if (ia >= nV || ib >= nV || ic >= nV) continue;
      const ax = verts[ia * 2], ay = verts[ia * 2 + 1];
      const bx = verts[ib * 2], by = verts[ib * 2 + 1];
      const cx = verts[ic * 2], cy = verts[ic * 2 + 1];
      const denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
      if (Math.abs(denom) < 1e-6) continue;
      const invD = 1 / denom;

      const minX = Math.max(0, Math.floor((Math.min(ax, bx, cx) - ox) / cell));
      const maxX = Math.min(gw - 1, Math.floor((Math.max(ax, bx, cx) - ox) / cell));
      const minY = Math.max(0, Math.floor((Math.min(ay, by, cy) - oy) / cell));
      const maxY = Math.min(gh - 1, Math.floor((Math.max(ay, by, cy) - oy) / cell));

      const ua = hasTex ? uvs[ia * 2] : 0, va = hasTex ? uvs[ia * 2 + 1] : 0;
      const ub = hasTex ? uvs[ib * 2] : 0, vb = hasTex ? uvs[ib * 2 + 1] : 0;
      const uc = hasTex ? uvs[ic * 2] : 0, vc = hasTex ? uvs[ic * 2 + 1] : 0;

      for (let gy = minY; gy <= maxY; gy++) {
        const py = oy + (gy + 0.5) * cell;
        const rowOff = gy * gw;
        for (let gx = minX; gx <= maxX; gx++) {
          const px = ox + (gx + 0.5) * cell;
          const w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * invD;
          if (w0 < -1e-4) continue;
          const w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * invD;
          if (w1 < -1e-4) continue;
          const w2 = 1 - w0 - w1;
          if (w2 < -1e-4) continue;
          const idx = rowOff + gx;
          if (hasTex) {
            const u = w0 * ua + w1 * ub + w2 * uc;
            const v = w0 * va + w1 * vb + w2 * vc;
            const tx = Math.max(0, Math.min(tw - 1, Math.round(u * (tw - 1))));
            const ty = Math.max(0, Math.min(th - 1, Math.round(v * (th - 1))));
            const a = alphaArr[ty * tw + tx];
            if (a >= 140) {
              mask[idx] = 1;
              if (a > alphaMap[idx]) {
                alphaMap[idx] = a;
                if (lumaArr) lumaMap[idx] = lumaArr[ty * tw + tx];
              }
            }
          } else {
            mask[idx] = 1;
            alphaMap[idx] = 255;
          }
        }
      }
    }
  } else {
    for (let i = 0; i < nV; i++) {
      const gx = Math.max(0, Math.min(gw - 1, Math.floor((verts[i * 2] - ox) / cell)));
      const gy = Math.max(0, Math.min(gh - 1, Math.floor((verts[i * 2 + 1] - oy) / cell)));
      mask[gy * gw + gx] = 1;
      alphaMap[gy * gw + gx] = 255;
    }
  }

  let paintedCount = 0;
  for (let i = 0; i < N; i++) paintedCount += mask[i];
  if (paintedCount < 8 && hasTex) {
    for (let i = 0; i < nV; i++) {
      const gx = Math.max(0, Math.min(gw - 1, Math.floor((verts[i * 2] - ox) / cell)));
      const gy = Math.max(0, Math.min(gh - 1, Math.floor((verts[i * 2 + 1] - oy) / cell)));
      mask[gy * gw + gx] = 1;
      alphaMap[gy * gw + gx] = 255;
    }
    paintedCount = 0;
    for (let i = 0; i < N; i++) paintedCount += mask[i];
  }

  return { gw, gh, ox, oy, cell, mask, alphaMap, lumaMap, hasLuma: Boolean(lumaArr), paintedCount };
}

function findPaintedComponents(grid) {
  const { gw, gh, mask, paintedCount } = grid;
  const N = gw * gh;
  const compId = new Int32Array(N);
  compId.fill(-1);
  const queue = new Int32Array(N);
  const comps = [];
  const minArea = Math.max(8, Math.floor(paintedCount * 0.008));

  for (let start = 0; start < N; start++) {
    if (!mask[start] || compId[start] >= 0) continue;
    let head = 0, tail = 0;
    queue[tail++] = start;
    const cid = comps.length;
    compId[start] = cid;
    let gx0 = gw, gx1 = 0, gy0 = gh, gy1 = 0, sx = 0, sy = 0;
    while (head < tail) {
      const cur = queue[head++];
      const gx = cur % gw;
      const gy = (cur - gx) / gw;
      if (gx < gx0) gx0 = gx;
      if (gx > gx1) gx1 = gx;
      if (gy < gy0) gy0 = gy;
      if (gy > gy1) gy1 = gy;
      sx += gx;
      sy += gy;
      for (let d = 0; d < 8; d++) {
        const nx = gx + NB8_DX[d], ny = gy + NB8_DY[d];
        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
        const ni = ny * gw + nx;
        if (mask[ni] && compId[ni] < 0) {
          compId[ni] = cid;
          queue[tail++] = ni;
        }
      }
    }
    const cells = queue.slice(0, tail);
    comps.push({
      id: cid,
      cells,
      gx0, gx1, gy0, gy1,
      meanX: sx / tail,
      meanY: sy / tail,
    });
  }

  const kept = comps.filter(c => c.cells.length >= minArea);
  if (!kept.length && comps.length) {
    comps.sort((a, b) => b.cells.length - a.cells.length);
    kept.push(comps[0]);
  }
  kept.sort((a, b) => a.meanX - b.meanX || a.meanY - b.meanY);
  compId.fill(-1);
  for (let i = 0; i < kept.length; i++) {
    kept[i].id = i;
    const cells = kept[i].cells;
    for (let k = 0; k < cells.length; k++) compId[cells[k]] = i;
  }
  return { comps: kept, compId };
}

function computeDistanceAndCrease(grid, compId, cid) {
  const { gw, gh, lumaMap, hasLuma } = grid;
  const N = gw * gh;
  const dist = new Float32Array(N);
  const INF = 1e6;
  for (let i = 0; i < N; i++) dist[i] = compId[i] === cid ? INF : 0;

  for (let y = 0; y < gh; y++) {
    const row = y * gw;
    for (let x = 0; x < gw; x++) {
      const i = row + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x > 0) d = Math.min(d, dist[i - 1] + 1);
      if (y > 0) {
        d = Math.min(d, dist[i - gw] + 1);
        if (x > 0) d = Math.min(d, dist[i - gw - 1] + Math.SQRT2);
        if (x + 1 < gw) d = Math.min(d, dist[i - gw + 1] + Math.SQRT2);
      }
      dist[i] = d;
    }
  }
  for (let y = gh - 1; y >= 0; y--) {
    const row = y * gw;
    for (let x = gw - 1; x >= 0; x--) {
      const i = row + x;
      let d = dist[i];
      if (d === 0) continue;
      if (x + 1 < gw) d = Math.min(d, dist[i + 1] + 1);
      if (y + 1 < gh) {
        d = Math.min(d, dist[i + gw] + 1);
        if (x > 0) d = Math.min(d, dist[i + gw - 1] + Math.SQRT2);
        if (x + 1 < gw) d = Math.min(d, dist[i + gw + 1] + Math.SQRT2);
      }
      dist[i] = d;
    }
  }

  const crease = new Float32Array(N);
  if (hasLuma) {
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x;
        if (compId[i] !== cid || dist[i] < 1.35) continue;
        let sum = 0, cnt = 0;
        for (let dy = -2; dy <= 2; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= gh) continue;
          for (let dx = -2; dx <= 2; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= gw) continue;
            const ni = ny * gw + nx;
            if (compId[ni] === cid) {
              sum += lumaMap[ni];
              cnt++;
            }
          }
        }
        if (cnt >= 5) {
          const mean = sum / cnt;
          const diff = mean - lumaMap[i];
          if (diff > 6) crease[i] = Math.min(1, (diff - 6) / 34);
        }
      }
    }
  }
  return { dist, crease };
}

function findRootSeeds(grid, comp, compId, dist, kind, faceCx, faceW) {
  const { gw, gh, ox, oy, cell } = grid;
  const cells = comp.cells;
  const cw = comp.gx1 - comp.gx0 + 1;
  const ch = comp.gy1 - comp.gy0 + 1;
  const seeds = [];

  let bestCell = cells[0];
  let bestScore = 1e18;
  for (let k = 0; k < cells.length; k++) {
    const idx = cells[k];
    const gx = idx % gw;
    const gy = (idx - gx) / gw;
    const wx = ox + (gx + 0.5) * cell;
    const sc = (gy - comp.gy0) * cell + 0.42 * Math.abs(wx - faceCx) - 0.25 * dist[idx] * cell;
    if (sc < bestScore) {
      bestScore = sc;
      bestCell = idx;
    }
  }

  if (kind === "front") {
    const topBandY = comp.gy0 + Math.max(2, Math.round(ch * 0.20));
    const visited = new Uint8Array(gw * gh);
    const q = new Int32Array(cells.length);
    let head = 0, tail = 0;
    q[tail++] = bestCell;
    visited[bestCell] = 1;
    while (head < tail) {
      const cur = q[head++];
      const gx = cur % gw;
      const gy = (cur - gx) / gw;
      if (gy <= topBandY) seeds.push(cur);
      for (let d = 0; d < 8; d++) {
        const nx = gx + NB8_DX[d], ny = gy + NB8_DY[d];
        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh || ny > topBandY + 2) continue;
        const ni = ny * gw + nx;
        if (compId[ni] === comp.id && !visited[ni]) {
          visited[ni] = 1;
          q[tail++] = ni;
        }
      }
    }
    const topMost = new Int32Array(gw);
    topMost.fill(gh);
    for (let k = 0; k < seeds.length; k++) {
      const idx = seeds[k];
      const gx = idx % gw, gy = (idx - gx) / gw;
      if (gy < topMost[gx]) topMost[gx] = gy;
    }
    const thinSeeds = [];
    const bandThick = Math.max(1, Math.round(ch * 0.05));
    for (let k = 0; k < seeds.length; k++) {
      const idx = seeds[k];
      const gx = idx % gw, gy = (idx - gx) / gw;
      if (gy <= topMost[gx] + bandThick) thinSeeds.push(idx);
    }
    return thinSeeds.length ? thinSeeds : [bestCell];
  }

  const s0x = bestCell % gw;
  const s0y = (bestCell - s0x) / gw;
  const radCells = Math.max(2.5, Math.min(cw * 0.42, (0.30 * faceW) / cell));
  const maxY = s0y + Math.max(2, Math.round(ch * 0.06));
  const visited = new Uint8Array(gw * gh);
  const q = new Int32Array(cells.length);
  let head = 0, tail = 0;
  q[tail++] = bestCell;
  visited[bestCell] = 1;
  while (head < tail) {
    const cur = q[head++];
    seeds.push(cur);
    const gx = cur % gw, gy = (cur - gx) / gw;
    for (let d = 0; d < 8; d++) {
      const nx = gx + NB8_DX[d], ny = gy + NB8_DY[d];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh || ny > maxY) continue;
      if (Math.hypot(nx - s0x, ny - s0y) > radCells) continue;
      const ni = ny * gw + nx;
      if (compId[ni] === comp.id && !visited[ni]) {
        visited[ni] = 1;
        q[tail++] = ni;
      }
    }
  }
  return seeds.length ? seeds : [bestCell];
}

function runGeodesics(grid, comp, compId, dist, rootSeeds) {
  const { gw, gh } = grid;
  const N = gw * gh;
  const geo = new Float64Array(N);
  geo.fill(Infinity);
  const heap1 = new MinHeap(Math.max(64, comp.cells.length * 2));
  for (const s of rootSeeds) {
    geo[s] = 0;
    heap1.push(0, s);
  }
  while (heap1.size > 0) {
    const [d, cur] = heap1.pop();
    if (d > geo[cur] + 1e-9) continue;
    const gx = cur % gw, gy = (cur - gx) / gw;
    for (let k = 0; k < 8; k++) {
      const nx = gx + NB8_DX[k], ny = gy + NB8_DY[k];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
      const ni = ny * gw + nx;
      if (compId[ni] !== comp.id) continue;
      const nd = d + NB8_DIST[k];
      if (nd < geo[ni]) {
        geo[ni] = nd;
        heap1.push(nd, ni);
      }
    }
  }

  const medCost = new Float64Array(N);
  medCost.fill(Infinity);
  const medParent = new Int32Array(N);
  medParent.fill(-1);
  const heap2 = new MinHeap(Math.max(64, comp.cells.length * 2));
  for (const s of rootSeeds) {
    medCost[s] = 0;
    heap2.push(0, s);
  }
  while (heap2.size > 0) {
    const [d, cur] = heap2.pop();
    if (d > medCost[cur] + 1e-9) continue;
    const gx = cur % gw, gy = (cur - gx) / gw;
    for (let k = 0; k < 8; k++) {
      const nx = gx + NB8_DX[k], ny = gy + NB8_DY[k];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
      const ni = ny * gw + nx;
      if (compId[ni] !== comp.id) continue;
      const step = NB8_DIST[k] * (1.0 + 4.2 / (0.45 + dist[ni]));
      const nd = d + step;
      if (nd < medCost[ni]) {
        medCost[ni] = nd;
        medParent[ni] = cur;
        heap2.push(nd, ni);
      }
    }
  }
  return { geo, medParent };
}

function findBundleTips(grid, comp, compId, dist, crease, geo, medParent, kind, faceW) {
  const { gw, gh, cell } = grid;
  const cells = comp.cells;
  let maxGeo = 0;
  const distVals = [];
  for (let k = 0; k < cells.length; k++) {
    const idx = cells[k];
    if (isFinite(geo[idx]) && geo[idx] > maxGeo) maxGeo = geo[idx];
    if (dist[idx] > 0) distVals.push(dist[idx]);
  }
  if (maxGeo < 3) return [];

  const compW = (comp.gx1 - comp.gx0 + 1) * cell;
  const medHalfWCells = medianArr(distVals);
  const meanWidth = 2 * medHalfWCells * cell;
  const minSpacingWorld = (kind === "front" ? 0.11 : 0.24) * faceW;
  const minSpacingCells = Math.max(3, Math.round(minSpacingWorld / cell));
  const peakRad = Math.max(2, Math.round(minSpacingCells * 0.55));
  const branchClearCells = Math.max(minSpacingCells * 0.68, medHalfWCells * 1.55 + 2.0);

  const traceCells = (tipIdx) => {
    const out = [];
    let cur = tipIdx;
    const guard = cells.length + 4;
    while (cur >= 0 && out.length < guard) {
      out.push(cur);
      cur = medParent[cur];
    }
    return out;
  };

  let maxB = 1;
  if (kind === "front") {
    maxB = Math.max(1, Math.min(6, Math.round(compW / Math.max(16, 0.18 * faceW))));
  } else if (kind === "side_lock") {
    maxB = compW > 0.50 * faceW ? 2 : 1;
  } else if (kind === "back_base") {
    maxB = Math.max(1, Math.min(3, Math.round(compW / Math.max(30, 0.55 * faceW))));
  } else if (kind === "back_side") {
    maxB = Math.max(1, Math.min(4, Math.round(compW / Math.max(30, 0.42 * faceW))));
  }

  const rawPeaks = [];
  const geoFloor = Math.max(4, 0.34 * maxGeo);
  for (let k = 0; k < cells.length; k++) {
    const idx = cells[k];
    const g = geo[idx];
    if (!isFinite(g) || g < geoFloor) continue;
    const gx = idx % gw, gy = (idx - gx) / gw;
    let isMax = true;
    for (let dy = -peakRad; dy <= peakRad && isMax; dy++) {
      const ny = gy + dy;
      if (ny < 0 || ny >= gh) continue;
      for (let dx = -peakRad; dx <= peakRad; dx++) {
        if (dx * dx + dy * dy > peakRad * peakRad) continue;
        const nx = gx + dx;
        if (nx < 0 || nx >= gw) continue;
        const ni = ny * gw + nx;
        if (compId[ni] === comp.id && geo[ni] > g + 1e-6) {
          isMax = false;
          break;
        }
      }
    }
    if (isMax) rawPeaks.push({ idx, gx, gy, g });
  }
  rawPeaks.sort((a, b) => b.g - a.g);

  const tips = [];
  const acceptedPaths = [];
  const acceptedCell = new Uint8Array(gw * gh);
  const minBranchGeo = Math.max(minSpacingCells * 0.90, 0.22 * maxGeo);
  const maxLockRad = Math.max(3, Math.ceil(((kind === "front" ? 0.10 : 0.24) * faceW) / cell));
  const markPath = (pc) => {
    for (let i = 0; i < pc.length; i++) {
      const idx = pc[i];
      const gx = idx % gw, gy = (idx - gx) / gw;
      const r = Math.max(1, Math.min(maxLockRad, Math.ceil(dist[idx] * 1.15)));
      const r2 = r * r;
      for (let dy = -r; dy <= r; dy++) {
        const ny = gy + dy;
        if (ny < 0 || ny >= gh) continue;
        for (let dx = -r; dx <= r; dx++) {
          if (dx * dx + dy * dy > r2) continue;
          const nx = gx + dx;
          if (nx < 0 || nx >= gw) continue;
          acceptedCell[ny * gw + nx] = 1;
        }
      }
    }
  };
  const unsharedBranchLen = (tipIdx) => {
    if (!acceptedPaths.length) return maxGeo;
    let cur = tipIdx;
    let len = 0;
    const guard = cells.length + 4;
    let steps = 0;
    while (cur >= 0 && steps < guard) {
      if (acceptedCell[cur]) break;
      const par = medParent[cur];
      if (par < 0) break;
      const cx = cur % gw, cy = (cur - cx) / gw;
      const px = par % gw, py = (par - px) / gw;
      len += Math.hypot(cx - px, cy - py);
      cur = par;
      steps++;
    }
    return len;
  };
  for (const pk of rawPeaks) {
    let tooClose = false;
    for (const ex of tips) {
      if (Math.hypot(pk.gx - ex.gx, pk.gy - ex.gy) < minSpacingCells) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose && acceptedPaths.length > 0 && unsharedBranchLen(pk.idx) < minBranchGeo) {
      tooClose = true;
    }
    if (!tooClose) {
      tips.push(pk);
      const pc = traceCells(pk.idx);
      acceptedPaths.push(pc);
      markPath(pc);
      if (tips.length >= maxB) break;
    }
  }

  const cw = comp.gx1 - comp.gx0 + 1;
  const ch = comp.gy1 - comp.gy0 + 1;
  const fillRatio = cells.length / Math.max(1, cw * ch);
  const isWideFlatSheet = kind === "front"
    ? (fillRatio >= 0.30 && compW >= 0.34 * faceW)
    : (fillRatio >= 0.50 && meanWidth >= 0.28 * faceW && compW >= 0.65 * faceW);
  const wantMin = kind === "front" ? Math.min(maxB, Math.max(3, Math.round(compW / (0.20 * faceW))))
    : (kind === "back_side" && compW > 0.90 * faceW ? 2 : 1);
  if (isWideFlatSheet && tips.length < wantMin) {
    const nBands = wantMin;
    for (let b = 0; b < nBands; b++) {
      const bx0 = comp.gx0 + Math.floor((b / nBands) * cw);
      const bx1 = comp.gx0 + Math.floor(((b + 1) / nBands) * cw);
      let best = null;
      let bestScore = -1e9;
      for (let k = 0; k < cells.length; k++) {
        const idx = cells[k];
        const gx = idx % gw, gy = (idx - gx) / gw;
        if (gx < bx0 || gx > bx1) continue;
        const g = geo[idx];
        if (!isFinite(g) || g < 0.35 * maxGeo) continue;
        let nearExisting = unsharedBranchLen(idx) < minBranchGeo * (kind === "front" ? 0.42 : 0.70);
        for (const ex of tips) {
          if (Math.hypot(gx - ex.gx, gy - ex.gy) < minSpacingCells * 0.72) {
            nearExisting = true;
            break;
          }
        }
        if (nearExisting) continue;
        const sc = g - 0.16 * crease[idx] * maxGeo;
        if (sc > bestScore) {
          bestScore = sc;
          best = { idx, gx, gy, g };
        }
      }
      if (best) {
        tips.push(best);
        const pc = traceCells(best.idx);
        acceptedPaths.push(pc);
        markPath(pc);
      }
    }
  }

  if (!tips.length) {
    let bestIdx = cells[0], bestG = -1;
    for (let k = 0; k < cells.length; k++) {
      const idx = cells[k];
      if (isFinite(geo[idx]) && geo[idx] > bestG) {
        bestG = geo[idx];
        bestIdx = idx;
      }
    }
    const gx = bestIdx % gw, gy = (bestIdx - gx) / gw;
    tips.push({ idx: bestIdx, gx, gy, g: bestG });
  }
  return tips;
}

function traceAndBuildSpline(grid, comp, compId, dist, geo, medParent, tipIdx, kind, verts, M = 14) {
  const { gw, gh, ox, oy, cell } = grid;
  const rev = [];
  let cur = tipIdx;
  const guard = comp.cells.length + 4;
  while (cur >= 0 && rev.length < guard) {
    rev.push(cur);
    cur = medParent[cur];
  }
  rev.reverse();
  if (rev.length < 3) return null;

  const px = new Float64Array(rev.length);
  const py = new Float64Array(rev.length);
  const pathGeo = new Float64Array(rev.length);
  const dSamples = [];
  for (let i = 0; i < rev.length; i++) {
    const idx = rev[i];
    const gx = idx % gw, gy = (idx - gx) / gw;
    px[i] = gx + 0.5;
    py[i] = gy + 0.5;
    const gVal = isFinite(geo[idx]) ? geo[idx] * cell : (i > 0 ? pathGeo[i - 1] + cell : 0);
    pathGeo[i] = i > 0 ? Math.max(pathGeo[i - 1] + 1e-3, gVal) : gVal;
    if (i >= Math.floor(rev.length * 0.15) && i <= Math.floor(rev.length * 0.85)) {
      dSamples.push(dist[idx]);
    }
  }

  const inComp = (gxF, gyF) => {
    const gx = Math.max(0, Math.min(gw - 1, Math.floor(gxF)));
    const gy = Math.max(0, Math.min(gh - 1, Math.floor(gyF)));
    return compId[gy * gw + gx] === comp.id;
  };
  const cellDist = (gxF, gyF) => {
    const gx = Math.max(0, Math.min(gw - 1, Math.floor(gxF)));
    const gy = Math.max(0, Math.min(gh - 1, Math.floor(gyF)));
    const idx = gy * gw + gx;
    return compId[idx] === comp.id ? dist[idx] : 0;
  };
  for (let pass = 0; pass < 7; pass++) {
    const nx = px.slice();
    const ny = py.slice();
    for (let i = 1; i < rev.length - 1; i++) {
      const tx = 0.25 * px[i - 1] + 0.50 * px[i] + 0.25 * px[i + 1];
      const ty = 0.25 * py[i - 1] + 0.50 * py[i] + 0.25 * py[i + 1];
      const dCur = cellDist(px[i], py[i]);
      const dReq = Math.min(1.15, dCur * 0.85);
      if (cellDist(tx, ty) >= dReq
        && cellDist(0.5 * (px[i - 1] + tx), 0.5 * (py[i - 1] + ty)) >= dReq * 0.8
        && cellDist(0.5 * (px[i + 1] + tx), 0.5 * (py[i + 1] + ty)) >= dReq * 0.8) {
        nx[i] = tx;
        ny[i] = ty;
      }
    }
    px.set(nx);
    py.set(ny);
  }

  const wx = new Float64Array(rev.length);
  const wy = new Float64Array(rev.length);
  const cum = new Float64Array(rev.length);
  for (let i = 0; i < rev.length; i++) {
    wx[i] = ox + px[i] * cell;
    wy[i] = oy + py[i] * cell;
    if (i > 0) cum[i] = cum[i - 1] + Math.hypot(wx[i] - wx[i - 1], wy[i] - wy[i - 1]);
  }
  const totalLen = Math.max(12, cum[rev.length - 1]);

  const sampleAtU = (u) => {
    const target = u * totalLen;
    let k = 0;
    while (k < rev.length - 2 && cum[k + 1] < target) k++;
    const seg = Math.max(1e-6, cum[k + 1] - cum[k]);
    const f = Math.max(0, Math.min(1, (target - cum[k]) / seg));
    let qx = wx[k] + (wx[k + 1] - wx[k]) * f;
    let qy = wy[k] + (wy[k + 1] - wy[k]) * f;
    if (!inComp((qx - ox) / cell, (qy - oy) / cell)) {
      qx = wx[k];
      qy = wy[k];
    }
    const gInterp = pathGeo[k] + (pathGeo[k + 1] - pathGeo[k]) * f;
    return [qx, qy, gInterp];
  };

  const chordClear = (p0, p1) => {
    const len = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
    const nS = Math.max(6, Math.ceil(len / Math.max(1.0, cell * 0.35)));
    const d0 = cellDist((p0[0] - ox) / cell, (p0[1] - oy) / cell);
    const d1 = cellDist((p1[0] - ox) / cell, (p1[1] - oy) / cell);
    const dMin = Math.min(1.25, 0.72 * Math.min(d0, d1));
    for (let s = 1; s < nS; s++) {
      const a = s / nS;
      const gxF = (p0[0] + (p1[0] - p0[0]) * a - ox) / cell;
      const gyF = (p0[1] + (p1[1] - p0[1]) * a - oy) / cell;
      if (!inComp(gxF, gyF) || cellDist(gxF, gyF) < dMin) return false;
    }
    return true;
  };

  const baseM = Math.max(M, Math.min(28, Math.ceil(totalLen / Math.max(22, cell * 4.5))));
  const uList = [];
  for (let m = 0; m <= baseM; m++) uList.push(m / baseM);
  for (let round = 0; round < 6 && uList.length < 64; round++) {
    let added = false;
    const nextU = [uList[0]];
    for (let j = 0; j < uList.length - 1; j++) {
      const u0 = uList[j], u1 = uList[j + 1];
      if (u1 - u0 > 1e-3 && nextU.length + (uList.length - 1 - j) < 64) {
        const p0 = sampleAtU(u0);
        const p1 = sampleAtU(u1);
        if (!chordClear(p0, p1)) {
          nextU.push(0.5 * (u0 + u1));
          added = true;
        }
      }
      nextU.push(u1);
    }
    uList.length = 0;
    for (let j = 0; j < nextU.length; j++) uList.push(nextU[j]);
    if (!added) break;
  }

  const Mf = uList.length - 1;
  const rx = new Float64Array(Mf + 1);
  const ry = new Float64Array(Mf + 1);
  const nodeGeo = new Float64Array(Mf + 1);
  const nodeS = new Float64Array(Mf + 1);
  for (let m = 0; m <= Mf; m++) {
    const [qx, qy, gInterp] = sampleAtU(uList[m]);
    rx[m] = qx;
    ry[m] = qy;
    nodeS[m] = uList[m];
    nodeGeo[m] = m > 0 ? Math.max(nodeGeo[m - 1] + 1e-3, gInterp) : gInterp;
  }

  const ds = new Float64Array(Mf);
  const th0 = new Float64Array(Mf);
  const locX0 = new Float64Array(Mf + 1);
  const locY0 = new Float64Array(Mf + 1);
  for (let m = 0; m < Mf; m++) {
    const dx = rx[m + 1] - rx[m];
    const dy = ry[m + 1] - ry[m];
    ds[m] = Math.max(1e-4, Math.hypot(dx, dy));
    th0[m] = Math.atan2(dx, dy);
    locX0[m + 1] = locX0[m] + ds[m] * Math.sin(th0[m]);
    locY0[m + 1] = locY0[m] + ds[m] * Math.cos(th0[m]);
  }

  let pinStart = 0.06;
  if (kind === "back_side" && rev.length >= 10) {
    let minD = 1e9, minI = -1;
    const iLo = Math.floor(rev.length * 0.06);
    const iHi = Math.floor(rev.length * 0.42);
    for (let i = iLo; i <= iHi; i++) {
      if (dist[rev[i]] < minD) { minD = dist[rev[i]]; minI = i; }
    }
    if (minI > iLo) {
      let maxBefore = 0, maxAfter = 0;
      for (let i = 0; i < minI; i++) if (dist[rev[i]] > maxBefore) maxBefore = dist[rev[i]];
      for (let i = minI + 1; i < rev.length; i++) if (dist[rev[i]] > maxAfter) maxAfter = dist[rev[i]];
      if (maxBefore > minD * 1.25 && maxAfter > minD * 1.35) {
        pinStart = Math.max(0.08, Math.min(0.32, cum[minI] / totalLen));
      }
    }
  }

  const widthPx = Math.max(12, 2 * (dSamples.length ? medianArr(dSamples) : 2.5) * cell);
  const midM = Mf >> 1;
  const restSlope = Math.atan2(rx[Mf] - rx[0], Math.abs(ry[Mf] - ry[0]) > 4 ? (ry[Mf] - ry[0]) : Math.max(8, Math.hypot(rx[Mf] - rx[0], ry[Mf] - ry[0])));

  return {
    M: Mf,
    rx, ry, ds, th0, locX0, locY0, nodeGeo, nodeS,
    totalLen,
    widthPx,
    pinStart,
    restSlope,
    midX: rx[midM],
    midY: ry[midM],
    pathCells: rev,
    pathCum: cum,
    rootVerts: [],
    restRootX: rx[0],
    restRootY: ry[0],
  };
}

function computeRestNormals(sp) {
  const { M, th0 } = sp;
  const nx0 = new Float64Array(M + 1);
  const ny0 = new Float64Array(M + 1);
  for (let m = 0; m <= M; m++) {
    const ang = m === 0 ? th0[0]
      : (m === M ? th0[M - 1]
      : Math.atan2(Math.sin(th0[m - 1]) + Math.sin(th0[m]), Math.cos(th0[m - 1]) + Math.cos(th0[m])));
    nx0[m] = Math.cos(ang);
    ny0[m] = -Math.sin(ang);
  }
  return { nx0, ny0 };
}

function labelComponentBundles(grid, comp, compId, crease, compBundles) {
  const { gw, gh } = grid;
  const N = gw * gh;
  const localLabel = new Int32Array(N);
  localLabel.fill(-1);
  if (compBundles.length === 1) {
    const bIdx = compBundles[0].idx;
    for (let k = 0; k < comp.cells.length; k++) localLabel[comp.cells[k]] = bIdx;
    return { localLabel, seamDist: null, seamOther: null };
  }

  const cost = new Float64Array(N);
  cost.fill(Infinity);
  const heap = new MinHeap(Math.max(64, comp.cells.length * 2));

  const cellOwnerCount = new Map();
  for (const b of compBundles) {
    const pc = b.sp.pathCells;
    const seen = new Set();
    for (let i = 0; i < pc.length; i++) {
      const c = pc[i];
      if (!seen.has(c)) {
        seen.add(c);
        cellOwnerCount.set(c, (cellOwnerCount.get(c) || 0) + 1);
      }
    }
  }

  for (const b of compBundles) {
    const pc = b.sp.pathCells;
    const cum = b.sp.pathCum;
    const tot = b.sp.totalLen;
    let seeded = 0;
    for (let i = 0; i < pc.length; i++) {
      const c = pc[i];
      if ((cellOwnerCount.get(c) || 0) > 1 && cum[i] < tot * 0.45) continue;
      if (cost[c] > 0) {
        cost[c] = 0;
        localLabel[c] = b.idx;
        heap.push(0, c);
        seeded++;
      }
    }
    if (!seeded) {
      const tipC = pc[pc.length - 1];
      cost[tipC] = 0;
      localLabel[tipC] = b.idx;
      heap.push(0, tipC);
    }
  }

  while (heap.size > 0) {
    const [d, cur] = heap.pop();
    if (d > cost[cur] + 1e-9) continue;
    const lbl = localLabel[cur];
    const gx = cur % gw, gy = (cur - gx) / gw;
    for (let k = 0; k < 8; k++) {
      const nx = gx + NB8_DX[k], ny = gy + NB8_DY[k];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
      const ni = ny * gw + nx;
      if (compId[ni] !== comp.id) continue;
      const nd = d + NB8_DIST[k] * (1.0 + 4.5 * crease[ni]);
      if (nd < cost[ni]) {
        cost[ni] = nd;
        localLabel[ni] = lbl;
        heap.push(nd, ni);
      }
    }
  }

  const seamDist = new Float32Array(N);
  seamDist.fill(1e6);
  const seamOther = new Int32Array(N);
  seamOther.fill(-1);
  const sHeap = new MinHeap(Math.max(64, comp.cells.length));

  for (let k = 0; k < comp.cells.length; k++) {
    const idx = comp.cells[k];
    const lbl = localLabel[idx];
    if (lbl < 0) continue;
    const gx = idx % gw, gy = (idx - gx) / gw;
    for (let d = 0; d < 8; d++) {
      const nx = gx + NB8_DX[d], ny = gy + NB8_DY[d];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
      const ni = ny * gw + nx;
      if (compId[ni] === comp.id && localLabel[ni] >= 0 && localLabel[ni] !== lbl) {
        if (seamDist[idx] > 0.5) {
          seamDist[idx] = 0.5;
          seamOther[idx] = localLabel[ni];
          sHeap.push(0.5, idx);
        }
        break;
      }
    }
  }

  while (sHeap.size > 0) {
    const [d, cur] = sHeap.pop();
    if (d > seamDist[cur] + 1e-6) continue;
    if (d > 8.0) continue;
    const lbl = localLabel[cur];
    const oth = seamOther[cur];
    const gx = cur % gw, gy = (cur - gx) / gw;
    for (let k = 0; k < 8; k++) {
      const nx = gx + NB8_DX[k], ny = gy + NB8_DY[k];
      if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
      const ni = ny * gw + nx;
      if (compId[ni] !== comp.id || localLabel[ni] !== lbl) continue;
      const nd = d + NB8_DIST[k];
      if (nd < seamDist[ni]) {
        seamDist[ni] = nd;
        seamOther[ni] = oth;
        sHeap.push(nd, ni);
      }
    }
  }

  return { localLabel, seamDist, seamOther };
}

function projectToSpline(x, y, sp, sHint = -1) {
  const { M, rx, ry, ds, th0, totalLen } = sp;
  let bestScore = 1e18;
  let bestSeg = 0;
  let bestF = 0;
  let bestPerp = 0;
  const hintScale = sHint >= 0 ? (0.38 * totalLen) : 0;
  for (let m = 0; m < M; m++) {
    const ax = rx[m], ay = ry[m];
    const tx = Math.sin(th0[m]), ty = Math.cos(th0[m]);
    const nx = ty, ny = -tx;
    const len = ds[m];
    const vx = x - ax, vy = y - ay;
    const proj = vx * tx + vy * ty;
    const f = Math.max(0, Math.min(1, proj / len));
    const px = ax + tx * len * f;
    const py = ay + ty * len * f;
    const d2 = (x - px) * (x - px) + (y - py) * (y - py);
    const sCand = (m + f) / M;
    const pen = hintScale > 0 ? Math.pow((sCand - sHint) * hintScale, 2) : 0;
    const sc = d2 + pen;
    if (sc < bestScore) {
      bestScore = sc;
      bestSeg = m;
      bestF = f;
      bestPerp = (x - px) * nx + (y - py) * ny;
    }
  }
  const sArc = (bestSeg + bestF) / M;
  return { seg: bestSeg, f: bestF, sArc, dPerp: bestPerp };
}

function geoToSplineS(geoVal, nodeGeo) {
  const M = nodeGeo.length - 1;
  if (geoVal <= nodeGeo[0]) return 0;
  if (geoVal >= nodeGeo[M]) return 1;
  let lo = 0, hi = M;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (nodeGeo[mid] <= geoVal) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-5, nodeGeo[hi] - nodeGeo[lo]);
  return (lo + (geoVal - nodeGeo[lo]) / span) / M;
}

function integrateBundleFromPhi(b) {
  const sp = b.sp;
  const M = sp.M;
  b.defX[0] = 0;
  b.defY[0] = 0;
  b.nodePhi[0] = 0;
  let prevPhi = 0;
  for (let m = 0; m < M; m++) {
    const phi = b.segPhi[m];
    b.lastPhiDeg[m] = phi * (180 / Math.PI);
    const ang = sp.th0[m] + phi;
    b.defX[m + 1] = b.defX[m] + sp.ds[m] * Math.sin(ang);
    b.defY[m + 1] = b.defY[m] + sp.ds[m] * Math.cos(ang);
    b.kappa[m] = (phi - prevPhi) / Math.max(1, sp.ds[m]);
    prevPhi = phi;
  }
  b.kappa[M] = b.kappa[M - 1];
  b.lastTipPhiDeg = b.lastPhiDeg[M - 1];

  b.nodePhi[0] = b.segPhi[0] * 0.5;
  for (let m = 1; m < M; m++) b.nodePhi[m] = 0.5 * (b.segPhi[m - 1] + b.segPhi[m]);
  b.nodePhi[M] = b.segPhi[M - 1];

  for (let m = 0; m <= M; m++) {
    let ang;
    if (m === 0) {
      ang = sp.th0[0] + b.segPhi[0];
    } else if (m === M) {
      ang = sp.th0[M - 1] + b.segPhi[M - 1];
    } else {
      const a0 = sp.th0[m - 1] + b.segPhi[m - 1];
      const a1 = sp.th0[m] + b.segPhi[m];
      ang = Math.atan2(Math.sin(a0) + Math.sin(a1), Math.cos(a0) + Math.cos(a1));
    }
    b.defNx[m] = Math.cos(ang);
    b.defNy[m] = -Math.sin(ang);
  }
}

function reconstructBundleCurve(b, linkAngs, windAngs, drapeAng) {
  const sp = b.sp;
  const M = sp.M;
  const cap = b.maxTotalAng * b.foldAmpScale;
  const inSign = b.cheekInSign || 0;
  const inStrength = b.cheekInStrength || 0;
  const inCap = inSign ? cap * (1.0 - 0.10 * inStrength) : cap;
  for (let m = 0; m < M; m++) {
    const s = sp.nodeS ? 0.5 * (sp.nodeS[m] + sp.nodeS[m + 1]) : ((m + 0.5) / M);
    let rawPhi = drapeAng * Math.pow(s, 1.55);
    for (let li = 0; li < b.links.length; li++) {
      const stop = b.links[li].stop;
      const u = smoothstep01((s - stop) / Math.max(0.14, 1.0 - stop));
      const w = u * Math.pow(u, 0.30);
      rawPhi += (linkAngs[li] + windAngs[li]) * w;
    }
    if (inSign && rawPhi * inSign < 0) {
      rawPhi *= (1.0 - 0.12 * inStrength);
    }
    let phi = cap * Math.tanh(rawPhi / Math.max(1e-4, cap));
    if (inSign && phi * inSign < 0) {
      phi = -inSign * inCap * Math.tanh((-phi * inSign) / Math.max(1e-4, inCap));
    }
    b.segPhi[m] = phi;
  }
  integrateBundleFromPhi(b);
}

function pairMaxSeamDiff(bA, bB, kind) {
  const spA = bA.sp, spB = bB.sp;
  const sep = Math.max(0.35 * (spA.widthPx + spB.widthPx), Math.hypot(spB.midX - spA.midX, spB.midY - spA.midY));
  const lenRef = 0.5 * (spA.totalLen + spB.totalLen);
  if (kind === "front") {
    return Math.max(0.24, Math.min(0.32, 1.35 * sep / Math.max(40, lenRef)));
  }
  return Math.max(0.11, Math.min(0.16, 0.88 * sep / Math.max(40, lenRef)));
}

function applyPairSeamClamp(bundles, connectedPairs, kind) {
  if (!connectedPairs || !connectedPairs.length) return;
  const touched = new Uint8Array(bundles.length);
  const maxSFrac = kind === "front" ? 0.52 : 1.0;
  for (let pass = 0; pass < 2; pass++) {
    for (let pi = 0; pi < connectedPairs.length; pi++) {
      const [ia, ib] = connectedPairs[pi];
      const bA = bundles[ia], bB = bundles[ib];
      const maxDiff = pairMaxSeamDiff(bA, bB, kind);
      const spA = bA.sp, spB = bB.sp;
      const MA = spA.M, MB = spB.M;
      const sharedLen = Math.min(spA.totalLen, spB.totalLen) * maxSFrac;
      const nSteps = Math.max(MA, MB);
      for (let k = 0; k < nSteps; k++) {
        const g = ((k + 0.5) / nSteps) * sharedLen;
        const sA = g / Math.max(1, spA.totalLen);
        const sB = g / Math.max(1, spB.totalLen);
        const mA = Math.min(MA - 1, Math.floor(sA * MA));
        const mB = Math.min(MB - 1, Math.floor(sB * MB));
        const diff = bB.segPhi[mB] - bA.segPhi[mA];
        if (Math.abs(diff) > maxDiff) {
          const corr = (Math.abs(diff) - maxDiff) * Math.sign(diff) * 0.5;
          bA.segPhi[mA] += corr;
          bB.segPhi[mB] -= corr;
          touched[ia] = 1;
          touched[ib] = 1;
        }
      }
    }
  }
  for (let bi = 0; bi < bundles.length; bi++) {
    if (touched[bi]) integrateBundleFromPhi(bundles[bi]);
  }
}

function evalBundleDisplacement(b, seg, f, ox, oy) {
  const sp = b.sp;
  const i0 = seg, i1 = Math.min(sp.M, seg + 1);
  const rx = sp.locX0[i0] + (sp.locX0[i1] - sp.locX0[i0]) * f;
  const ry = sp.locY0[i0] + (sp.locY0[i1] - sp.locY0[i0]) * f;
  const dxS = (b.defX[i0] + (b.defX[i1] - b.defX[i0]) * f) - rx;
  const dyS = (b.defY[i0] + (b.defY[i1] - b.defY[i0]) * f) - ry;
  const phi = b.nodePhi[i0] + (b.nodePhi[i1] - b.nodePhi[i0]) * f;
  if (Math.abs(phi) < 1e-7) return [dxS, dyS];

  const r = Math.hypot(ox, oy);
  if (r < 1e-4) return [dxS, dyS];
  const maxOff = Math.max(18, sp.widthPx * 0.85);
  let effR = maxOff * Math.tanh(r / maxOff);
  const kap = b.kappa[i0] + (b.kappa[i1] - b.kappa[i0]) * f;
  const rnx = b.nx0[i0] + (b.nx0[i1] - b.nx0[i0]) * f;
  const rny = b.ny0[i0] + (b.ny0[i1] - b.ny0[i0]) * f;
  const rLen = Math.hypot(rnx, rny) || 1;
  const dPerp = (ox * rnx + oy * rny) / rLen;
  const prod = Math.abs(dPerp * (effR / r) * kap);
  if (prod > 0.30) {
    effR *= (0.30 + 0.12 * Math.tanh((prod - 0.30) / 0.12)) / prod;
  }
  const sc = effR / r;
  const ex = ox * sc;
  const ey = oy * sc;
  const cp = Math.cos(phi), sn = Math.sin(phi);
  const rotX = ex * cp + ey * sn - ex;
  const rotY = -ex * sn + ey * cp - ey;
  return [dxS + rotX, dyS + rotY];
}

function enforceNoFold(verts, preVerts, paintedTris, lockedVerts) {
  if (!paintedTris || !paintedTris.length) return;
  for (let pass = 0; pass < 24; pass++) {
    let anyBad = false;
    for (let ti = 0; ti < paintedTris.length; ti++) {
      const tri = paintedTris[ti];
      const ia = tri[0], ib = tri[1], ic = tri[2], restArea2 = tri[3];
      const ax = verts[ia * 2], ay = verts[ia * 2 + 1];
      const bx = verts[ib * 2], by = verts[ib * 2 + 1];
      const cx = verts[ic * 2], cy = verts[ic * 2 + 1];
      const dArea2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      const rax = preVerts[ia * 2], ray = preVerts[ia * 2 + 1];
      const rbx = preVerts[ib * 2], rby = preVerts[ib * 2 + 1];
      const rcx = preVerts[ic * 2], rcy = preVerts[ic * 2 + 1];
      const preArea2 = (rbx - rax) * (rcy - ray) - (rby - ray) * (rcx - rax);
      if (Math.abs(restArea2) < 1e-4 || Math.abs(preArea2) < 1e-4) continue;
      const jac = dArea2 / preArea2;
      if (jac >= 0.095) continue;
      anyBad = true;
      const rmx = (rax + rbx + rcx) / 3, rmy = (ray + rby + rcy) / 3;
      const dmx = (ax + bx + cx) / 3, dmy = (ay + by + cy) / 3;
      const p0x = rax - rmx, p0y = ray - rmy;
      const p1x = rbx - rmx, p1y = rby - rmy;
      const p2x = rcx - rmx, p2y = rcy - rmy;
      const q0x = ax - dmx, q0y = ay - dmy;
      const q1x = bx - dmx, q1y = by - dmy;
      const q2x = cx - dmx, q2y = cy - dmy;
      const dot = p0x * q0x + p0y * q0y + p1x * q1x + p1y * q1y + p2x * q2x + p2y * q2y;
      const crs = p0x * q0y - p0y * q0x + p1x * q1y - p1y * q1x + p2x * q2y - p2y * q2x;
      const nrm = Math.hypot(dot, crs);
      const cs = nrm > 1e-6 ? dot / nrm : 1;
      const sn = nrm > 1e-6 ? crs / nrm : 0;
      const maxEdge = Math.max(Math.hypot(rbx - rax, rby - ray), Math.hypot(rcx - rax, rcy - ray), Math.hypot(rcx - rbx, rcy - rby), 2);
      const maxStep = 0.65 * maxEdge;
      const blend = jac <= 0 ? 0.85 : Math.min(0.65, Math.max(0.25, (0.16 - jac) / (1.0 - Math.min(jac, 0.13))));
      const applyV = (vi, px, py, vx, vy) => {
        if (lockedVerts[vi]) return;
        let dx = (dmx + cs * px - sn * py - vx) * blend;
        let dy = (dmy + sn * px + cs * py - vy) * blend;
        const d = Math.hypot(dx, dy);
        if (d > maxStep) { const sc = maxStep / d; dx *= sc; dy *= sc; }
        verts[vi * 2] += dx;
        verts[vi * 2 + 1] += dy;
      };
      applyV(ia, p0x, p0y, ax, ay);
      applyV(ib, p1x, p1y, bx, by);
      applyV(ic, p2x, p2y, cx, cy);
    }
    if (!anyBad) break;
  }
}

function fitAntiFoldCap(verts, indices, uvs, texPage, grid, bundles, bindings, connectedPairs, kind, lockedVerts) {
  if (!indices || indices.length < 3 || !bundles.length || !bindings.length) {
    return { checkedTris: 0, flippedTris: 0, worstMinJac: 1, paintedTris: [] };
  }
  const nV = verts.length >> 1;
  const { gw, gh, ox, oy, cell, mask } = grid;
  const hasTex = Boolean(texPage && texPage.alpha && uvs && uvs.length >= verts.length);
  const alphaAtV = (vi) => {
    if (!hasTex) return 255;
    const tx = Math.max(0, Math.min(texPage.tw - 1, Math.round(uvs[vi * 2] * (texPage.tw - 1))));
    const ty = Math.max(0, Math.min(texPage.th - 1, Math.round(uvs[vi * 2 + 1] * (texPage.th - 1))));
    return texPage.alpha[ty * texPage.tw + tx];
  };
  const paintedTris = [];
  const guardTris = [];
  for (let t = 0; t + 2 < indices.length; t += 3) {
    const ia = indices[t], ib = indices[t + 1], ic = indices[t + 2];
    if (ia >= nV || ib >= nV || ic >= nV) continue;
    const ax = verts[ia * 2], ay = verts[ia * 2 + 1];
    const bx = verts[ib * 2], by = verts[ib * 2 + 1];
    const cx = verts[ic * 2], cy = verts[ic * 2 + 1];
    const area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (Math.abs(area2) < 1e-6) continue;
    if (Math.abs(area2) >= 1e-4) guardTris.push([ia, ib, ic, area2]);
    const gx0 = Math.max(0, Math.min(gw - 1, Math.floor((ax - ox) / cell)));
    const gy0 = Math.max(0, Math.min(gh - 1, Math.floor((ay - oy) / cell)));
    const gx1 = Math.max(0, Math.min(gw - 1, Math.floor((bx - ox) / cell)));
    const gy1 = Math.max(0, Math.min(gh - 1, Math.floor((by - oy) / cell)));
    const gx2 = Math.max(0, Math.min(gw - 1, Math.floor((cx - ox) / cell)));
    const gy2 = Math.max(0, Math.min(gh - 1, Math.floor((cy - oy) / cell)));
    const gxc = Math.max(0, Math.min(gw - 1, Math.floor(((ax + bx + cx) / 3 - ox) / cell)));
    const gyc = Math.max(0, Math.min(gh - 1, Math.floor(((ay + by + cy) / 3 - oy) / cell)));
    const inMask = mask[gyc * gw + gxc] || mask[gy0 * gw + gx0] || mask[gy1 * gw + gx1] || mask[gy2 * gw + gx2];
    const hasAlpha = hasTex ? (Math.max(alphaAtV(ia), alphaAtV(ib), alphaAtV(ic)) >= 20) : true;
    if (inMask || hasAlpha) {
      paintedTris.push([ia, ib, ic, area2]);
    }
  }
  if (!paintedTris.length) return { checkedTris: 0, flippedTris: 0, worstMinJac: 1, paintedTris, guardTris };

  const bindByVi = new Map();
  for (const vb of bindings) bindByVi.set(vb.vi >> 1, vb);

  const testVerts = new Float32Array(verts.length);
  const connectedSet = new Set();
  for (const [a, b] of connectedPairs) { connectedSet.add(a); connectedSet.add(b); }
  const maxSeam = kind === "front" ? 0.24 : 0.26;
  const halfSeam = 0.5 * (maxSeam + 0.02);
  const configs = [
    { fn: (i, cap) => cap, whip: 0 },
    { fn: (i, cap) => -cap, whip: 0 },
    { fn: (i, cap) => (i % 2 === 0 ? 1 : -1) * Math.min(cap * 0.72, connectedSet.has(i) ? halfSeam : cap * 0.72), whip: 0 },
    { fn: (i, cap) => (i % 2 === 0 ? -1 : 1) * Math.min(cap * 0.72, connectedSet.has(i) ? halfSeam : cap * 0.72), whip: 0 },
    { fn: (i, cap) => (i % 2 === 0 ? cap : Math.max(0, cap - maxSeam)), whip: 0 },
    { fn: (i, cap) => (i % 2 === 0 ? -cap : -Math.max(0, cap - maxSeam)), whip: 0 },
    { fn: (i, cap) => cap, whip: 1 },
    { fn: (i, cap) => -cap, whip: 1 },
  ];

  const evalAll = (useGuard) => {
    const bundleOffend = new Int32Array(bundles.length);
    let flipped = 0;
    let worst = 1;
    for (let ci = 0; ci < configs.length; ci++) {
      const cfg = configs[ci];
      for (let bi = 0; bi < bundles.length; bi++) {
        const b = bundles[bi];
        const targetPhi = cfg.fn(bi, b.maxTotalAng * b.foldAmpScale);
        const nL = Math.max(1, b.links.length);
        const perLink = (targetPhi * 1.95) / nL;
        const lAng = new Float64Array(nL);
        for (let l = 0; l < nL; l++) {
          lAng[l] = cfg.whip ? (l === 0 ? -0.35 * perLink : 1.45 * perLink) : perLink;
        }
        const wAng = new Float64Array(nL);
        reconstructBundleCurve(b, lAng, wAng, 0);
      }
      applyPairSeamClamp(bundles, connectedPairs, kind);
      testVerts.set(verts);
      for (let i = 0; i < bindings.length; i++) {
        const vb = bindings[i];
        let dx = 0, dy = 0;
        for (let k = 0; k < vb.influences.length; k++) {
          const inf = vb.influences[k];
          const d = evalBundleDisplacement(bundles[inf.bi], inf.seg, inf.f, inf.ox, inf.oy);
          dx += d[0] * inf.w;
          dy += d[1] * inf.w;
        }
        testVerts[vb.vi] += dx * vb.pinW;
        testVerts[vb.vi + 1] += dy * vb.pinW;
      }
      if (useGuard) enforceNoFold(testVerts, verts, guardTris, lockedVerts);
      for (let ti = 0; ti < paintedTris.length; ti++) {
        const [ia, ib, ic, rArea2] = paintedTris[ti];
        const ax = testVerts[ia * 2], ay = testVerts[ia * 2 + 1];
        const bx = testVerts[ib * 2], by = testVerts[ib * 2 + 1];
        const cx = testVerts[ic * 2], cy = testVerts[ic * 2 + 1];
        const dArea2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        const jac = dArea2 / rArea2;
        if (jac < worst) worst = jac;
        if (jac < 0.08) {
          flipped++;
          for (const vIdx of [ia, ib, ic]) {
            const vb = bindByVi.get(vIdx);
            if (vb) {
              for (let k = 0; k < vb.influences.length; k++) bundleOffend[vb.influences[k].bi]++;
            }
          }
        }
      }
    }
    return { flipped, worst, bundleOffend };
  };

  let res = evalAll(false);
  const offendMin = kind === "front" ? 16 : 6;
  for (let iter = 0; iter < 14 && res.flipped > 0; iter++) {
    let changed = false;
    for (let bi = 0; bi < bundles.length; bi++) {
      if (res.bundleOffend[bi] >= offendMin && bundles[bi].foldAmpScale > 0.32) {
        bundles[bi].foldAmpScale = Math.max(0.32, bundles[bi].foldAmpScale * 0.88);
        changed = true;
      }
    }
    if (!changed) break;
    res = evalAll(false);
  }
  if (kind !== "front") {
    for (let p = 0; p < 2; p++) {
      for (let pi = 0; pi < connectedPairs.length; pi++) {
        const [ia, ib] = connectedPairs[pi];
        const sa = bundles[ia].foldAmpScale, sb = bundles[ib].foldAmpScale;
        if (sa > sb * 1.45) bundles[ia].foldAmpScale = sb * 1.45;
        else if (sb > sa * 1.45) bundles[ib].foldAmpScale = sa * 1.45;
      }
    }
  }
  const finalRes = evalAll(true);

  for (const b of bundles) {
    const z = new Float64Array(b.links.length);
    reconstructBundleCurve(b, z, z, 0);
  }
  return { checkedTris: paintedTris.length, flippedTris: finalRes.flipped, worstMinJac: +finalRes.worst.toFixed(3), paintedTris, guardTris };
}

function buildHeadRef(p, roles) {
  const faceRaw = roles?.face_skin || roles?.face || "ArtMeshFace";
  const faceId = Array.isArray(faceRaw) ? faceRaw[0] : faceRaw;
  let faceMi = p.meshIds.indexOf(faceId);
  if (faceMi < 0) faceMi = p.meshIds.findIndex(id => /^ArtMeshFace/i.test(id));
  let faceCx = (p.width || 1024) * 0.5;
  let faceW = 160 * Math.max(1, (p.width || 1024) / 1024);
  let faceY0 = 180 * Math.max(1, (p.width || 1024) / 1024);
  let faceY1 = 420 * Math.max(1, (p.width || 1024) / 1024);
  let ref = null;
  if (faceMi >= 0) {
    const fv = p.meshVertices(faceMi);
    const nV = fv.length >> 1;
    let fx0 = 1e9, fx1 = -1e9, fy0 = 1e9, fy1 = -1e9;
    for (let k = 0; k < nV; k++) {
      const x = fv[k * 2], y = fv[k * 2 + 1];
      if (x < fx0) fx0 = x; if (x > fx1) fx1 = x;
      if (y < fy0) fy0 = y; if (y > fy1) fy1 = y;
    }
    faceCx = 0.5 * (fx0 + fx1);
    faceW = Math.max(60, fx1 - fx0);
    faceY0 = fy0;
    faceY1 = fy1;
    const step = Math.max(1, Math.floor(nV / 48));
    const idxList = [];
    let cx = 0, cy = 0;
    for (let i = 0; i < nV; i += step) {
      idxList.push(i);
      cx += fv[i * 2];
      cy += fv[i * 2 + 1];
    }
    cx /= Math.max(1, idxList.length);
    cy /= Math.max(1, idxList.length);
    const rx = new Float64Array(idxList.length);
    const ry = new Float64Array(idxList.length);
    for (let i = 0; i < idxList.length; i++) {
      rx[i] = fv[idxList[i] * 2] - cx;
      ry[i] = fv[idxList[i] * 2 + 1] - cy;
    }
    ref = { meshIdx: faceMi, verts: idxList, rx, ry, restCx: cx, restCy: cy };
  }
  return { ref, faceCx, faceW, faceY0, faceY1, faceH: Math.max(60, faceY1 - faceY0) };
}

function fitHeadPose(p, headRef) {
  if (!headRef || headRef.meshIdx < 0 || headRef.meshIdx >= p.meshes.length) {
    return { dx: 0, dy: 0, ang: 0 };
  }
  const fv = p.meshVertices(headRef.meshIdx);
  const rv = headRef.verts;
  const n = rv.length;
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) {
    cx += fv[rv[i] * 2];
    cy += fv[rv[i] * 2 + 1];
  }
  cx /= n;
  cy /= n;
  let numC = 0, numS = 0;
  for (let i = 0; i < n; i++) {
    const ax = headRef.rx[i], ay = headRef.ry[i];
    const bx = fv[rv[i] * 2] - cx, by = fv[rv[i] * 2 + 1] - cy;
    numC += ax * bx + ay * by;
    numS += ax * by - ay * bx;
  }
  const ang = (numC * numC + numS * numS) > 1e-4 ? Math.atan2(numS, numC) : 0;
  return { dx: cx - headRef.restCx, dy: cy - headRef.restCy, ang };
}

export function buildHairRigV2(p, currentRigManifest) {
  const rigs = [];
  if (!p || !p.meshIds) return rigs;
  if (typeof p.update === "function") p.update(0);

  const cs = Math.max(1, (p.width || 1024) / 1024);
  const roles = currentRigManifest?.roles || null;
  const roleKinds = collectHairRoleSet(roles);
  const headInfo = buildHeadRef(p, roles);
  const { ref: headRef, faceCx, faceW, faceY0, faceY1, faceH } = headInfo;

  for (let mi = 0; mi < p.meshIds.length; mi++) {
    const id = p.meshIds[mi];
    if (!roleKinds.has(id) && !/hair|bang|ahoge|wisp|ponytail|twintail/i.test(id)) continue;
    const mesh = p.meshes[mi];
    const verts = p.meshVertices(mi);
    const nV = verts.length >> 1;
    if (nV < 12) continue;

    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let k = 0; k < nV; k++) {
      const x = verts[k * 2], y = verts[k * 2 + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (x1 - x0 < 8 || y1 - y0 < 8) continue;

    const kind = classifyMeshKind(id, roleKinds, x0, x1, y0, y1, faceCx, faceW, faceY0, faceY1);
    const belowChin = (y1 - faceY1) / faceH;
    const shortBack = (kind !== "front" && kind !== "side_lock" && kind !== "wisp")
      ? smoothstep01((0.72 - belowChin) / 0.26)
      : 0;

    const texPage = (p.textureAlphaPages && typeof mesh.texture === "number")
      ? p.textureAlphaPages[mesh.texture]
      : null;

    const grid = rasterizeMeshPaint(mesh, verts, texPage, x0, x1, y0, y1);
    const { comps, compId } = findPaintedComponents(grid);
    if (!comps.length) continue;

    const N = grid.gw * grid.gh;
    const globalLabel = new Int32Array(N);
    globalLabel.fill(-1);
    const globalSeamDist = new Float32Array(N);
    globalSeamDist.fill(1e6);
    const globalSeamOther = new Int32Array(N);
    globalSeamOther.fill(-1);
    const globalGeoWorld = new Float32Array(N);
    globalGeoWorld.fill(-1);

    const bundles = [];

    for (let ci = 0; ci < comps.length; ci++) {
      const comp = comps[ci];
      const { dist, crease } = computeDistanceAndCrease(grid, compId, comp.id);
      const rootSeeds = findRootSeeds(grid, comp, compId, dist, kind, faceCx, faceW);
      const { geo, medParent } = runGeodesics(grid, comp, compId, dist, rootSeeds);
      const tips = findBundleTips(grid, comp, compId, dist, crease, geo, medParent, kind, faceW);
      if (!tips.length) continue;

      for (let k = 0; k < comp.cells.length; k++) {
        const idx = comp.cells[k];
        if (isFinite(geo[idx])) globalGeoWorld[idx] = geo[idx] * grid.cell;
      }

      const compSplines = [];
      for (const tip of tips) {
        const sp = traceAndBuildSpline(grid, comp, compId, dist, geo, medParent, tip.idx, kind, verts, 14);
        if (sp) compSplines.push(sp);
      }
      compSplines.sort((a, b) => a.midX - b.midX || a.midY - b.midY);

      const compDists = compSplines.map(s => Math.abs(s.midX - faceCx));
      const minCD = Math.min(...compDists);
      const maxCD = Math.max(...compDists);
      const spanCD = maxCD - minCD;

      const compBundles = [];
      for (let si = 0; si < compSplines.length; si++) {
        const sp = compSplines[si];
        const { nx0, ny0 } = computeRestNormals(sp);
        const tipX = sp.rx[sp.M], tipY = sp.ry[sp.M];
        const lowerOverFace = Math.abs(tipX - faceCx) <= 0.50 * faceW;
        const aboveLowerCheek = tipY <= faceY0 + 0.82 * faceH;
        const outerFrac = Math.min(1, Math.abs(sp.midX - faceCx) / Math.max(36, faceW * 0.95));
        const relOuter = (compSplines.length > 1 && spanCD > 8)
          ? ((compDists[si] - minCD) / spanCD)
          : outerFrac;

        let section = "back";
        if (kind === "front") {
          section = (lowerOverFace && aboveLowerCheek) ? "fringe" : "side";
        } else if (kind === "side_lock") {
          section = "side";
        } else if (kind === "back_base") {
          section = "back";
        } else {
          section = "back";
        }

        const lenRatio = sp.totalLen / faceW;
        const widthRatio = sp.widthPx / faceW;
        const nLinks = (section === "back" && lenRatio >= 1.25) ? 4 : 3;
        const secPeriodMul = section === "fringe" ? 0.82 : (section === "side" ? 1.00 : 1.08);
        const sideAlpha = section === "back"
          ? (Math.atan2(sp.midX - faceCx, Math.max(40, faceW * 0.85)) / (Math.PI * 0.5)) * (0.55 + 0.65 * relOuter)
          : Math.max(-1.0, Math.min(1.0, (sp.midX - faceCx) / Math.max(36, faceW * 0.72)));
        const slopeGravFactor = 1.0 / Math.sqrt(Math.max(0.45, Math.cos(Math.min(1.15, Math.abs(sp.restSlope)))));
        const thickFactor = 1.20 - 0.42 * Math.min(1.1, widthRatio);
        const period0 = section === "back"
          ? Math.max(0.18, Math.min(0.48,
            (0.19 + 0.105 * Math.log1p(Math.max(0.2, lenRatio))) * slopeGravFactor * thickFactor * (0.64 + 0.66 * relOuter)
          ))
          : Math.max(0.15, Math.min(0.48,
            0.24 * Math.pow(Math.max(0.24, lenRatio), 0.56) * secPeriodMul * slopeGravFactor * thickFactor
          ));
        const baseDamp = section === "back"
          ? Math.max(0.42, Math.min(0.72, 0.44 + 0.16 * (sp.widthPx / (sp.widthPx + 0.26 * faceW)) + (1 - relOuter) * 0.16 + (kind === "back_base" ? 0.12 : 0)))
          : Math.max(0.26, Math.min(0.66, 0.31 + 0.31 * (sp.widthPx / (sp.widthPx + 0.28 * faceW)) - 0.14 * outerFrac));
        const cheekInStrength = (section === "side")
          ? smoothstep01((Math.abs(sideAlpha) - 0.22) / 0.14)
          : 0;
        const cheekInSign = cheekInStrength > 1e-3 ? Math.sign(sideAlpha) : 0;

        const stops = nLinks === 4 ? [0.06, 0.28, 0.52, 0.74] : [0.05, 0.28, 0.56];
        const linkGains = nLinks === 4 ? [0.38, 0.92, 1.36, 1.70]
          : (section === "fringe" ? [0.54, 1.34, 1.98] : [0.44, 1.08, 1.62]);
        const links = [];
        const windLinks = [];
        for (let l = 0; l < nLinks; l++) {
          const along = l / Math.max(1, nLinks - 1);
          const T = period0 * (1.0 + (section === "back" ? 0.44 : 0.64) * along);
          const z = section === "back"
            ? Math.max(0.44, baseDamp - 0.08 * along)
            : Math.max(0.24, baseDamp - 0.11 * along);
          const om = (2 * Math.PI) / T;
          links.push({ x: 0, v: 0, omega: om, zeta: z, stop: stops[l], gain: linkGains[l], curAng: 0 });
          const wZeta = 1.34 - 0.04 * along;
          windLinks.push({ x: 0, v: 0, omega: om * 0.52, zeta: wZeta });
        }

        const maxTotalAng = (section === "fringe" ? 0.46 : (section === "side" ? 0.45 : (kind === "back_base" ? 0.34 : 0.52))) * (1 - 0.88 * shortBack);
        const secAmp = (section === "fringe" ? 1.40 : (section === "side" ? 1.02 : (kind === "back_base" ? 0.65 : (0.72 + 0.50 * relOuter)))) * (1 - 0.84 * shortBack);
        const drapeGain = (section === "fringe" ? 0.16 : (section === "side" ? 0.20 : (kind === "back_base" ? 0.12 : 0.22))) * (1 - 0.88 * shortBack);

        const bundle = {
          idx: bundles.length,
          compIdx: ci,
          section,
          outerFrac,
          relOuter,
          sideAlpha,
          cheekInSign,
          cheekInStrength,
          sp,
          nx0, ny0,
          refLen: Math.max(38, Math.min(sp.totalLen, faceW * 1.15)),
          drapeGain,
          secAmp,
          maxTotalAng: Math.max(0.05, maxTotalAng),
          foldAmpScale: 1.0,
          links,
          windLinks,
          drapeSt: { x: 0, v: 0 },
          accum: 0,
          prevTargetLat: 0,
          prevDrapeTarget: 0,
          prevForceTarget: 0,
          boundaryLat: 0,
          boundaryDrape: 0,
          boundaryForce: 0,
          inited: true,
          defX: new Float64Array(sp.M + 1),
          defY: new Float64Array(sp.M + 1),
          defNx: new Float64Array(sp.M + 1),
          defNy: new Float64Array(sp.M + 1),
          segPhi: new Float64Array(sp.M),
          nodePhi: new Float64Array(sp.M + 1),
          kappa: new Float64Array(sp.M + 1),
          curRootX: sp.restRootX,
          curRootY: sp.restRootY,
          lastPhiDeg: new Float64Array(sp.M),
          lastTipPhiDeg: 0,
          lastLenRatioMin: 1,
          lastLenRatioMax: 1,
          lastRootDrift: 0,
          probeVerts: [],
          probeRestLens: [],
        };
        bundles.push(bundle);
        compBundles.push(bundle);
      }

      const { localLabel, seamDist, seamOther } = labelComponentBundles(grid, comp, compId, crease, compBundles);
      for (let k = 0; k < comp.cells.length; k++) {
        const idx = comp.cells[k];
        globalLabel[idx] = localLabel[idx];
        if (seamDist) {
          globalSeamDist[idx] = seamDist[idx];
          globalSeamOther[idx] = seamOther[idx];
        }
      }
    }

    if (!bundles.length) continue;

    const nearestLabel = globalLabel.slice();
    const nearestGeoWorld = globalGeoWorld.slice();
    const nearestComp = compId.slice();
    const nq = new Int32Array(N);
    let qh = 0, qt = 0;
    for (let i = 0; i < N; i++) {
      if (nearestLabel[i] >= 0) nq[qt++] = i;
    }
    while (qh < qt) {
      const cur = nq[qh++];
      const lbl = nearestLabel[cur];
      const gwv = nearestGeoWorld[cur];
      const cid = nearestComp[cur];
      const gx = cur % grid.gw, gy = (cur - gx) / grid.gw;
      for (let d = 0; d < 8; d++) {
        const nx = gx + NB8_DX[d], ny = gy + NB8_DY[d];
        if (nx < 0 || nx >= grid.gw || ny < 0 || ny >= grid.gh) continue;
        const ni = ny * grid.gw + nx;
        if (nearestLabel[ni] < 0) {
          nearestLabel[ni] = lbl;
          nearestGeoWorld[ni] = gwv;
          nearestComp[ni] = cid;
          nq[qt++] = ni;
        }
      }
    }

    const nB = bundles.length;
    const vertComp = new Int32Array(nV);
    const vertGeo = new Float64Array(nV);
    const vertMask = new Uint8Array(nV);
    const vertW = new Float32Array(nV * nB);
    const pairKeySet = new Set();
    const connectedPairs = [];

    for (let vi = 0; vi < nV; vi++) {
      const vx = verts[vi * 2], vy = verts[vi * 2 + 1];
      const gx = Math.max(0, Math.min(grid.gw - 1, Math.floor((vx - grid.ox) / grid.cell)));
      const gy = Math.max(0, Math.min(grid.gh - 1, Math.floor((vy - grid.oy) / grid.cell)));
      const gIdx = gy * grid.gw + gx;
      const bAIdx = nearestLabel[gIdx];
      const vComp = nearestComp[gIdx];
      vertComp[vi] = vComp;
      vertMask[vi] = grid.mask[gIdx];

      const fx = (vx - grid.ox) / grid.cell - 0.5;
      const fy = (vy - grid.oy) / grid.cell - 0.5;
      const x0 = Math.max(0, Math.min(grid.gw - 1, Math.floor(fx)));
      const x1 = Math.min(grid.gw - 1, x0 + 1);
      const y0 = Math.max(0, Math.min(grid.gh - 1, Math.floor(fy)));
      const y1 = Math.min(grid.gh - 1, y0 + 1);
      const tx = Math.max(0, Math.min(1, fx - x0));
      const ty = Math.max(0, Math.min(1, fy - y0));
      const corners = [
        [y0 * grid.gw + x0, (1 - tx) * (1 - ty)],
        [y0 * grid.gw + x1, tx * (1 - ty)],
        [y1 * grid.gw + x0, (1 - tx) * ty],
        [y1 * grid.gw + x1, tx * ty],
      ];
      let geoNum = 0, geoDen = 0;
      for (let ci = 0; ci < 4; ci++) {
        const cIdx = corners[ci][0], cw = corners[ci][1];
        if (cw <= 0 || nearestComp[cIdx] !== vComp) continue;
        geoNum += Math.max(0, nearestGeoWorld[cIdx]) * cw;
        geoDen += cw;
      }
      vertGeo[vi] = geoDen > 1e-6 ? (geoNum / geoDen) : Math.max(0, nearestGeoWorld[gIdx]);
      if (bAIdx < 0 || bAIdx >= nB) continue;

      let wTot = 0;
      for (let ci = 0; ci < 4; ci++) {
        const cIdx = corners[ci][0], cw = corners[ci][1];
        if (cw <= 0 || nearestComp[cIdx] !== vComp) continue;
        const cLbl = nearestLabel[cIdx];
        if (cLbl < 0 || cLbl >= nB) continue;
        let wA = 1.0, bBIdx = -1, wB = 0.0;
        if (globalLabel[cIdx] === cLbl && globalSeamOther[cIdx] >= 0) {
          const oth = globalSeamOther[cIdx];
          const pk = cLbl < oth ? `${cLbl}:${oth}` : `${oth}:${cLbl}`;
          if (!pairKeySet.has(pk)) {
            pairKeySet.add(pk);
            connectedPairs.push([Math.min(cLbl, oth), Math.max(cLbl, oth)]);
          }
          const lockWCells = Math.max(2, bundles[cLbl].sp.widthPx / grid.cell);
          const seamFrac = kind === "front" ? 0.22 : 0.34;
          const seamHalf = Math.max(1.8, Math.min(6.0, seamFrac * lockWCells));
          const sd = globalSeamDist[cIdx];
          if (sd < seamHalf) {
            bBIdx = oth;
            wB = 0.5 * smoothstep01(1.0 - sd / seamHalf);
            wA = 1.0 - wB;
          }
        }
        vertW[vi * nB + cLbl] += wA * cw;
        if (bBIdx >= 0 && wB > 1e-4) vertW[vi * nB + bBIdx] += wB * cw;
        wTot += cw;
      }
      if (wTot > 1e-6) {
        for (let b = 0; b < nB; b++) vertW[vi * nB + b] /= wTot;
      } else {
        vertW[vi * nB + bAIdx] = 1.0;
      }
    }

    const adj = Array.from({ length: nV }, () => []);
    if (mesh.indices && mesh.indices.length >= 3) {
      const seenE = new Set();
      const addEdge = (u, v) => {
        if (u === v || vertComp[u] !== vertComp[v]) return;
        const k = u < v ? (u * nV + v) : (v * nV + u);
        if (seenE.has(k)) return;
        const ux = verts[u * 2], uy = verts[u * 2 + 1];
        const vx2 = verts[v * 2], vy2 = verts[v * 2 + 1];
        const mx = 0.5 * (ux + vx2), my = 0.5 * (uy + vy2);
        const mgx = Math.max(0, Math.min(grid.gw - 1, Math.floor((mx - grid.ox) / grid.cell)));
        const mgy = Math.max(0, Math.min(grid.gh - 1, Math.floor((my - grid.oy) / grid.cell)));
        if ((vertMask[u] && vertMask[v]) && !grid.mask[mgy * grid.gw + mgx]) return;
        seenE.add(k);
        const ew = 1.0 / Math.max(0.25, Math.hypot(vx2 - ux, vy2 - uy));
        adj[u].push([v, ew]);
        adj[v].push([u, ew]);
      };
      for (let t = 0; t + 2 < mesh.indices.length; t += 3) {
        const ia = mesh.indices[t], ib = mesh.indices[t + 1], ic = mesh.indices[t + 2];
        if (ia >= nV || ib >= nV || ic >= nV) continue;
        addEdge(ia, ib); addEdge(ib, ic); addEdge(ic, ia);
      }
    }

    const selfW = 1.0 / Math.max(4.0, grid.cell);
    const tmpGeo = new Float64Array(nV);
    for (let pass = 0; pass < 3; pass++) {
      for (let vi = 0; vi < nV; vi++) {
        const nb = adj[vi];
        if (!nb.length) { tmpGeo[vi] = vertGeo[vi]; continue; }
        let sum = vertGeo[vi] * selfW;
        let denom = selfW;
        for (let k = 0; k < nb.length; k++) {
          sum += vertGeo[nb[k][0]] * nb[k][1];
          denom += nb[k][1];
        }
        tmpGeo[vi] = sum / denom;
      }
      vertGeo.set(tmpGeo);
    }

    if (nB > 1) {
      const tmpW = new Float32Array(nV * nB);
      const smoothPasses = kind === "front" ? 2 : 4;
      for (let pass = 0; pass < smoothPasses; pass++) {
        for (let vi = 0; vi < nV; vi++) {
          const nb = adj[vi];
          const base = vi * nB;
          if (!nb.length) {
            for (let b = 0; b < nB; b++) tmpW[base + b] = vertW[base + b];
            continue;
          }
          let denom = selfW;
          for (let k = 0; k < nb.length; k++) denom += nb[k][1];
          let sumW = 0;
          for (let b = 0; b < nB; b++) {
            let acc = vertW[base + b] * selfW;
            for (let k = 0; k < nb.length; k++) acc += vertW[nb[k][0] * nB + b] * nb[k][1];
            const val = acc / denom;
            tmpW[base + b] = val;
            sumW += val;
          }
          if (sumW > 1e-6) {
            for (let b = 0; b < nB; b++) tmpW[base + b] /= sumW;
          }
        }
        vertW.set(tmpW);
      }
    }

    const bindings = [];
    const rootVertSets = bundles.map(() => []);

    for (let vi = 0; vi < nV; vi++) {
      const vx = verts[vi * 2], vy = verts[vi * 2 + 1];
      const base = vi * nB;
      const picked = [];
      for (let bi = 0; bi < nB; bi++) {
        const w = vertW[base + bi];
        if (w > 0.015) picked.push({ bi, w });
      }
      if (!picked.length) continue;
      picked.sort((a, c) => c.w - a.w);
      if (picked.length > 3) picked.length = 3;
      let wSum = 0;
      for (let k = 0; k < picked.length; k++) wSum += picked[k].w;
      for (let k = 0; k < picked.length; k++) picked[k].w /= wSum;

      let sEff = 0;
      let pinStart = 0;
      const influences = [];
      for (let k = 0; k < picked.length; k++) {
        const { bi, w } = picked[k];
        const b = bundles[bi];
        const sp = b.sp;
        const sArc = geoToSplineS(vertGeo[vi], sp.nodeGeo);
        const scaled = sArc * sp.M;
        const seg = Math.min(sp.M - 1, Math.max(0, Math.floor(scaled)));
        const f = Math.max(0, Math.min(1, scaled - seg));
        const r0x = sp.rx[seg] + (sp.rx[seg + 1] - sp.rx[seg]) * f;
        const r0y = sp.ry[seg] + (sp.ry[seg + 1] - sp.ry[seg]) * f;
        influences.push({ bi, w, seg, f, ox: vx - r0x, oy: vy - r0y });
        sEff += w * sArc;
        pinStart += w * sp.pinStart;
      }

      if (sEff <= pinStart) {
        if (vertMask[vi]) {
          const mainBi = picked[0].bi;
          const sp0 = bundles[mainBi].sp;
          rootVertSets[mainBi].push({ vi, s: sEff, d: Math.hypot(vx - sp0.rx[0], vy - sp0.ry[0]) });
        }
        continue;
      }

      const pinW = smoothstep01((sEff - pinStart) / 0.14) * (1 - 0.85 * shortBack);
      if (pinW <= 1e-4) continue;
      bindings.push({ vi: vi * 2, pinW, influences });
    }

    const pinnedRootVerts = new Set();
    for (let bi = 0; bi < bundles.length; bi++) {
      const b = bundles[bi];
      const sp = b.sp;
      const cand = rootVertSets[bi];
      cand.sort((a, c) => a.s - c.s || a.d - c.d);
      let rvs = cand.slice(0, 10).map(o => o.vi);
      if (!rvs.length) {
        let bestV = 0, bestD = 1e18;
        for (let vi = 0; vi < nV; vi++) {
          const d = Math.hypot(verts[vi * 2] - sp.rx[0], verts[vi * 2 + 1] - sp.ry[0]);
          if (d < bestD) { bestD = d; bestV = vi; }
        }
        rvs = [bestV];
      }
      sp.rootVerts = rvs;
      for (const vi of rvs) pinnedRootVerts.add(vi * 2);
      let rcx = 0, rcy = 0;
      for (const vi of rvs) { rcx += verts[vi * 2]; rcy += verts[vi * 2 + 1]; }
      sp.restRootX = rcx / rvs.length;
      sp.restRootY = rcy / rvs.length;
      b.curRootX = sp.restRootX;
      b.curRootY = sp.restRootY;

      const probe = [];
      for (let m = 0; m <= sp.M; m += 2) {
        let bv = -1, bd = 1e18;
        for (let vi = 0; vi < nV; vi++) {
          const d = Math.hypot(verts[vi * 2] - sp.rx[m], verts[vi * 2 + 1] - sp.ry[m]);
          if (d < bd) { bd = d; bv = vi; }
        }
        if (bv >= 0) probe.push(bv);
      }
      b.probeVerts = probe;
      b.probeRestLens = [];
      for (let k = 0; k + 1 < probe.length; k++) {
        const a = probe[k] * 2, c = probe[k + 1] * 2;
        b.probeRestLens.push(Math.max(1e-4, Math.hypot(verts[c] - verts[a], verts[c + 1] - verts[a + 1])));
      }
    }

    const activeBindings = bindings.filter(vb => !pinnedRootVerts.has(vb.vi));
    const lockedVerts = new Uint8Array(nV);
    for (const v2 of pinnedRootVerts) lockedVerts[v2 >> 1] = 1;
    const foldRes = fitAntiFoldCap(verts, mesh.indices, mesh.uvs, texPage, grid, bundles, activeBindings, connectedPairs, kind, lockedVerts);

    rigs.push({
      id,
      meshIdx: mi,
      kind,
      cs,
      faceCx,
      faceW,
      shortBack,
      headRef,
      bundles,
      bindings: activeBindings,
      connectedPairs,
      restVerts: Float32Array.from(verts),
      preVerts: new Float32Array(verts.length),
      paintedTris: foldRes.paintedTris,
      guardTris: foldRes.guardTris,
      lockedVerts,
      foldStats: { checkedTris: foldRes.checkedTris, flippedTris: foldRes.flippedTris, worstMinJac: foldRes.worstMinJac },
      activeMaterial: kind === "front" ? "silky_smooth" : "heavy_curl",
    });
  }
  return rigs;
}

export function resetHairRigV2(rigs) {
  for (const rig of rigs) {
    for (const b of rig.bundles) {
      b.accum = 0;
      b.prevTargetLat = 0;
      b.prevDrapeTarget = 0;
      b.prevForceTarget = 0;
      b.boundaryLat = 0;
      b.boundaryDrape = 0;
      b.boundaryForce = 0;
      b.inited = true;
      b.drapeSt.x = 0; b.drapeSt.v = 0;
      b.curRootX = b.sp.restRootX;
      b.curRootY = b.sp.restRootY;
      b.lastTipPhiDeg = 0;
      b.lastLenRatioMin = 1;
      b.lastLenRatioMax = 1;
      b.lastRootDrift = 0;
      b.lastPhiDeg.fill(0);
      for (const l of b.links) { l.x = 0; l.v = 0; l.curAng = 0; }
      for (const wl of b.windLinks) { wl.x = 0; wl.v = 0; }
    }
  }
}

function measureRootCentroid(sp, verts) {
  const rv = sp.rootVerts;
  const n = rv.length;
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) {
    const vi = rv[i] * 2;
    cx += verts[vi];
    cy += verts[vi + 1];
  }
  return { cx: cx / n, cy: cy / n };
}

const FIXED_STEP = 1.0 / 240.0;

function advanceBundleStep(b, t0Lat, t1Lat, t0Drape, t1Drape, t0Force, t1Force, h, globalG, dampMul, linkOut, windOut) {
  advanceSpring(b.drapeSt, t0Drape, t1Drape, h, b.links[0].omega * 0.85, Math.min(0.95, b.links[0].zeta * 1.30));

  let pStart = t0Lat, pEnd = t1Lat;
  let wStart = t0Force, wEnd = t1Force;
  for (let li = 0; li < b.links.length; li++) {
    const l = b.links[li];
    const prevX = l.x;
    advanceSpring(l, pStart, pEnd, h, l.omega, l.zeta * dampMul);
    const lag = l.x - pEnd;
    linkOut[li] = globalG * b.secAmp * l.gain * lag;
    pStart = prevX;
    pEnd = l.x;

    const wl = b.windLinks[li];
    const prevWx = wl.x;
    advanceSpring(wl, wStart, wEnd, h, wl.omega, wl.zeta);
    windOut[li] = wl.x * (0.45 + 0.35 * li);
    wStart = prevWx;
    wEnd = wl.x;
  }
}

export function stepAndApplyHairRigV2(p, rigs, dt, t, env) {
  if (!rigs.length || !p || !p.meshes) return;
  const isJelly = Boolean(env.isJelly);
  const globalG = isJelly ? 2.55 : 1.35;
  const dampMul = isJelly ? 0.92 : 1.12;
  const viewWorldX = env.viewWorldX || 0;
  const viewWorldY = env.viewWorldY || 0;
  const viewVelX = env.viewVelX || 0;
  const viewVelY = env.viewVelY || 0;
  const yawRad = (env.yawDeg || 0) * (Math.PI / 180);
  const bOn = env.breezeOn ? 1 : 0;
  const wakeNx = env.wakeNx || 0;
  const wakeVx = env.wakeVx || 0;
  const activeStep = dt > 1e-9;

  const headPose = fitHeadPose(p, rigs[0].headRef);
  const cosH = Math.cos(headPose.ang);
  const sinH = Math.sin(headPose.ang);

  for (let r = 0; r < rigs.length; r++) {
    const rig = rigs[r];
    if (rig.meshIdx < 0 || rig.meshIdx >= p.meshes.length) continue;
    const verts = p.meshVertices(rig.meshIdx);

    for (let bi = 0; bi < rig.bundles.length; bi++) {
      const b = rig.bundles[bi];
      const sp = b.sp;
      const rootBefore = measureRootCentroid(sp, verts);
      b.curRootX = rootBefore.cx;
      b.curRootY = rootBefore.cy;

      const dxLocal = rootBefore.cx - sp.restRootX;
      const dyLocal = rootBefore.cy - sp.restRootY;
      const hasViewVel = typeof env.viewVelX === "number" || typeof env.viewVelY === "number";
      const dxW = hasViewVel ? dxLocal : (dxLocal + viewWorldX);
      const dyW = hasViewVel ? dyLocal : (dyLocal + viewWorldY);
      const csR = Math.cos(sp.restSlope), snR = Math.sin(sp.restSlope);
      const dispLat = (dxW * csR - dyW * snR) / b.refLen;

      let breeze = 0;
      if (bOn) {
        const phaseX = (sp.midX / Math.max(40, rig.faceW)) * 1.95 + (sp.ry[sp.M] / Math.max(40, rig.faceW)) * 0.35;
        breeze = 0.011 * Math.sin(t * 1.42 - phaseX) + 0.006 * Math.sin(t * 2.52 - phaseX * 1.35 + 0.7);
      }
      let wake = 0;
      if (Math.abs(wakeVx) > 1e-4) {
        const wakeX = (0.5 + wakeNx * 0.45) * (p.width || 2048);
        const dw = (sp.midX - wakeX) / (rig.faceW * 0.9);
        if (Math.abs(dw) < 2.6) wake = Math.exp(-0.5 * dw * dw) * Math.tanh(wakeVx * 0.75) * 0.28;
      }
      const airVelLat = -(viewVelX * csR - viewVelY * snR) / Math.max(220, rig.faceW * 2.6);
      const airDrag = 0.16 * Math.tanh(airVelLat) * (1 - 0.85 * rig.shortBack);

      const alpha3d = (b.sideAlpha || 0) * (b.section === "side" ? 1.38 : 0.95);
      const cylYaw = Math.sin(alpha3d + yawRad) - Math.sin(alpha3d);
      const cylProj = (b.section === "side" && Math.abs(yawRad) > 1e-4)
        ? Math.max(0.08, Math.min(1.12, Math.cos(alpha3d + yawRad) / Math.max(0.32, Math.cos(alpha3d))))
        : 1.0;
      const ro = b.relOuter ?? b.outerFrac ?? 0.5;
      const yawLever = rig.kind === "back_side" ? (0.45 + 0.70 * ro) : 0.78;
      const headLever = rig.kind === "back_side" ? (0.50 + 0.48 * ro) : 0.76;
      const targetLat = (dispLat * 1.65 + headPose.ang * headLever) * cylProj + cylYaw * yawLever;
      const cleanHeadAng = Math.abs(headPose.ang) < 0.002 ? 0 : headPose.ang;
      const drapeTarget = -Math.sin(cleanHeadAng) * b.drapeGain;
      const forceTarget = breeze + wake + airDrag;

      const nL = b.links.length;
      const evalLinkAng = new Float64Array(nL);
      const evalWindAng = new Float64Array(nL);
      let evalDrape = b.drapeSt.x;

      if (!b.inited) {
        b.inited = true;
        b.accum = 0;
        b.prevTargetLat = targetLat;
        b.prevDrapeTarget = drapeTarget;
        b.prevForceTarget = forceTarget;
        b.boundaryLat = targetLat;
        b.boundaryDrape = drapeTarget;
        b.boundaryForce = forceTarget;
        b.drapeSt.x = 0; b.drapeSt.v = 0;
        for (let li = 0; li < nL; li++) {
          b.links[li].x = targetLat; b.links[li].v = 0; b.links[li].curAng = 0;
          b.windLinks[li].x = forceTarget; b.windLinks[li].v = 0;
        }
        evalDrape = 0;
      } else if (activeStep) {
        const oldRem = b.accum;
        const elapsed = oldRem + dt;
        const nSteps = Math.min(64, Math.floor(elapsed / FIXED_STEP));
        const newRem = elapsed - nSteps * FIXED_STEP;
        const interp = (a, c, u) => a + (c - a) * Math.max(0, Math.min(1, u));

        for (let s = 0; s < nSteps; s++) {
          const u1 = ((s + 1) * FIXED_STEP - oldRem) / dt;
          const eLat = interp(b.prevTargetLat, targetLat, u1);
          const eDrape = interp(b.prevDrapeTarget, drapeTarget, u1);
          const eForce = interp(b.prevForceTarget, forceTarget, u1);
          advanceBundleStep(
            b,
            b.boundaryLat, eLat,
            b.boundaryDrape, eDrape,
            b.boundaryForce, eForce,
            FIXED_STEP, globalG, dampMul, evalLinkAng, evalWindAng
          );
          b.boundaryLat = eLat;
          b.boundaryDrape = eDrape;
          b.boundaryForce = eForce;
        }
        b.accum = newRem;

        if (newRem > 1e-7) {
          const tmpDrape = { x: b.drapeSt.x, v: b.drapeSt.v };
          const tmpLinks = b.links.map(l => ({ x: l.x, v: l.v, omega: l.omega, zeta: l.zeta, gain: l.gain }));
          const tmpWinds = b.windLinks.map(w => ({ x: w.x, v: w.v, omega: w.omega, zeta: w.zeta }));
          const bTmp = { drapeSt: tmpDrape, links: tmpLinks, windLinks: tmpWinds, secAmp: b.secAmp };
          advanceBundleStep(
            bTmp,
            b.boundaryLat, targetLat,
            b.boundaryDrape, drapeTarget,
            b.boundaryForce, forceTarget,
            newRem, globalG, dampMul, evalLinkAng, evalWindAng
          );
          evalDrape = tmpDrape.x;
        } else {
          evalDrape = b.drapeSt.x;
          if (nSteps === 0) {
            let pEnd = targetLat;
            for (let li = 0; li < nL; li++) {
              const l = b.links[li];
              evalLinkAng[li] = globalG * b.secAmp * l.gain * (l.x - pEnd);
              pEnd = l.x;
              evalWindAng[li] = b.windLinks[li].x * (0.45 + 0.35 * li);
            }
          }
        }
        for (let li = 0; li < nL; li++) b.links[li].curAng = evalLinkAng[li];
        b.prevTargetLat = targetLat;
        b.prevDrapeTarget = drapeTarget;
        b.prevForceTarget = forceTarget;
      } else {
        for (let li = 0; li < nL; li++) {
          evalLinkAng[li] = b.links[li].curAng;
          evalWindAng[li] = b.windLinks[li].x * (0.45 + 0.35 * li);
        }
      }

      b._evalLinkAng = evalLinkAng;
      b._evalWindAng = evalWindAng;
      b._evalDrape = evalDrape;
    }

    for (let bi = 0; bi < rig.bundles.length; bi++) {
      const b = rig.bundles[bi];
      reconstructBundleCurve(b, b._evalLinkAng, b._evalWindAng, b._evalDrape);
    }
    applyPairSeamClamp(rig.bundles, rig.connectedPairs, rig.kind);

    rig.preVerts.set(verts);
    const binds = rig.bindings;
    for (let i = 0; i < binds.length; i++) {
      const vb = binds[i];
      let dx = 0, dy = 0;
      for (let k = 0; k < vb.influences.length; k++) {
        const inf = vb.influences[k];
        const d = evalBundleDisplacement(rig.bundles[inf.bi], inf.seg, inf.f, inf.ox, inf.oy);
        dx += d[0] * inf.w;
        dy += d[1] * inf.w;
      }
      const rx = (dx * cosH - dy * sinH) * vb.pinW;
      const ry = (dx * sinH + dy * cosH) * vb.pinW;
      verts[vb.vi] += rx;
      verts[vb.vi + 1] += ry;
    }

    enforceNoFold(verts, rig.preVerts, rig.guardTris || rig.paintedTris, rig.lockedVerts);

    for (let bi = 0; bi < rig.bundles.length; bi++) {
      const b = rig.bundles[bi];
      const sp = b.sp;
      const rootAfter = measureRootCentroid(sp, verts);
      b.lastRootDrift = Math.hypot(rootAfter.cx - b.curRootX, rootAfter.cy - b.curRootY);
      let minR = 1e9, maxR = 0;
      for (let m = 0; m < sp.M; m++) {
        const segLen = Math.hypot(b.defX[m + 1] - b.defX[m], b.defY[m + 1] - b.defY[m]);
        const rat = segLen / sp.ds[m];
        if (rat < minR) minR = rat;
        if (rat > maxR) maxR = rat;
      }
      b.lastLenRatioMin = isFinite(minR) && minR < 1e8 ? minR : 1;
      b.lastLenRatioMax = maxR > 0 ? maxR : 1;
    }
  }
}
