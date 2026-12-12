import { clamp, lerp, sstep } from './head3d_k2d.js?v=10.0.50';

// Smooth the opaque silhouette without counting flyaways or transparent padding.
function silhouette(L) {
  const c = document.createElement('canvas');
  c.width = L.w; c.height = L.h;
  const ctx = c.getContext('2d');
  ctx.drawImage(L.img, 0, 0);
  const a = ctx.getImageData(0, 0, L.w, L.h).data;
  const rows = [];
  for (let y = 0; y < L.h; y++) {
    let mass = 0, m1 = 0, m2 = 0;
    for (let x = 0; x < L.w; x++) {
      if (a[4 * (y * L.w + x) + 3] < 208) continue;
      mass++; m1 += x; m2 += x * x;
    }
    rows.push([mass, m1, m2]);
  }
  return (y, r) => {
    let n = 0, a = 0, b = 0;
    for (let j = Math.max(0, y - r); j <= Math.min(L.h - 1, y + r); j++) {
      const w = 1 - Math.abs(j - y) / r;
      n += rows[j][0] * w; a += rows[j][1] * w; b += rows[j][2] * w;
    }
    if (n < 1) return [L.w / 2, 0];
    return [a / n, Math.sqrt(Math.max(0, 3 * (b / n - (a / n) ** 2)))];
  };
}

// gridMesh splits every cell along the top-right to bottom-left diagonal.
// Sample the vertices the GPU actually draws, including seam and cloth motion.
function bind(part, x, y) {
  const { L, mesh: m } = part;
  const stride = m.idx[2], nx = stride - 1, ny = m.n / stride - 1;
  const u = clamp((x - L.x) / L.w, 0, 1) * nx, v = clamp((y - L.y) / L.h, 0, 1) * ny;
  const i = Math.min(nx - 1, Math.floor(u)), j = Math.min(ny - 1, Math.floor(v));
  const lower = u - i + v - j > 1;
  const a = lower ? i + 1 - u : u - i, b = lower ? j + 1 - v : v - j;
  const k = 2 * (j * stride + i + (lower ? stride + 1 : 0)), d = lower ? -2 : 2;
  return axis => {
    const p = m.pos, t = k + axis;
    return p[t] * (1 - a - b) + p[t + d] * a + p[t + d * stride] * b;
  };
}

// The mass carries world velocity. Damping acts relative to the moving attachment.
function spring(omega, damping, limit) {
  let last, offset = 0, velocity = 0;
  return (x, dt) => {
    if (last === undefined || !(dt > 0 && dt <= 0.12)) {
      last = x;
      offset = velocity = 0;
      return 0;
    }
    const speed = (x - last) / dt;
    last = x;
    const steps = Math.ceil(dt * 180), h = dt / steps;
    for (let i = 0; i < steps; i++) {
      velocity -= h * (omega * omega * offset + 2 * damping * omega * (velocity - speed));
      offset += h * (velocity - speed);
    }
    return limit * Math.tanh(offset / limit);
  };
}

export function mountOrnament(kind, L, mesh, support) {
  const bow = kind === 'bow', { w, h } = L;
  const base = support.L;
  if (L.x < base.x || L.y < base.y || L.x + w > base.x + base.w || L.y + h > base.y + base.h) return null;
  let x = w / 2, y = h * 0.16;
  if (!bow) {
    const profile = silhouette(L);
    let width = 0.08 * w;
    for (let j = Math.ceil(h * 0.52); j < h * 0.86; j++) {
      const [cx, r] = profile(j, Math.ceil(0.025 * h));
      if (r > 0 && r < width) { width = r; x = cx; y = j; }
    }
    if (y < h * 0.5) return null;
  }
  const anchor = bind(support, L.x + x, L.y + y);
  const edge = bind(support, L.x + x + 0.2 * w, L.y + y);
  const left = spring(bow ? 10.8 : 15, bow ? 0.36 : 0.52, h * (bow ? 0.145 : 0.034));
  const right = bow && spring(9.1, 0.33, h * 0.16);
  const lift = bow && spring(14, 0.43, h * 0.07);
  const points = [];
  for (let i = 0; i < mesh.rest.length; i += 2) {
    const px = mesh.rest[i], py = mesh.rest[i + 1];
    const dx = px - L.x - x, dy = py - L.y - y;
    const side = sstep(-0.1 * w, 0.1 * w, dx);
    const loose = sstep(0.05 * h, 0.9 * (h - y), dy);
    const span = Math.abs(dx) * 2 / w;
    const loop = sstep(0.12, 0.65, span) * (1 - 0.5 * sstep(0.7, 1, span)) * (1 - sstep(0.12, 0.36, dy / h));
    const drop = sstep(0, h * 0.11, dy) * (1 - sstep(0.065 * w, 0.21 * w, Math.abs(dx)));
    points.push({ dx, dy, side, loose, loop, drop, skin: bow ? null : bind(support, px, py) });
  }
  let fresh = true;
  function update(dt, strength) {
    if (fresh) dt = 0;
    fresh = false;
    const ax = anchor(0), ay = anchor(1);
    const a = Math.atan2(edge(1) - ay, edge(0) - ax);
    const c = Math.cos(a), s = Math.sin(a);
    const l = left(ax, dt) * strength, r = bow ? right(ax, dt) * strength : 0;
    const up = bow ? lift(ay, dt) * strength : 0;
    for (let i = 0; i < points.length; i++) {
      const { dx, dy, side, loose, loop, drop, skin } = points[i];
      let u, v;
      if (bow) {
        const lag = lerp(l, r, side);
        const turn = lag / h * 1.65;
        const z = w * 0.22 * loop;
        const shift = (lag - 0.65 * dy * s) * loose;
        u = ax + c * dx - s * dy + shift + z * Math.sin(turn);
        v = ay + s * dx + c * dy + up * (0.4 * loop + 0.25 * loose) - shift * shift / (2 * h);
      } else {
        const angle = (l / Math.max(1, h - y) + a * 0.72) * drop;
        const ca = Math.cos(angle), sa = Math.sin(angle);
        u = skin(0) + dx * (ca - 1) + dy * sa;
        v = skin(1) + dy * (ca - 1) - dx * sa;
      }
      mesh.pos[2 * i] = u;
      mesh.pos[2 * i + 1] = v;
    }
  }
  update.reset = () => { fresh = true; };
  return update;
}

export function ornamentVolume(kind, L, mesh, head) {
  const { w, h } = L, { pose, R0 } = head;
  const data = new Float32Array(mesh.n * 5);
  const ear = kind === 'ear', braid = kind === 'braid';
  const profile = braid ? silhouette(L) : null;
  let last = -1, centre, radius;
  for (let i = 0; i < mesh.n; i++) {
    const x = mesh.rest[2 * i] - L.x, y = mesh.rest[2 * i + 1] - L.y;
    const u = x / w, v = y / h;
    let dx = x - w / 2, dy = y, z = 0, weight = 1, free = 0;
    if (kind === 'ear') {
      const stud = sstep(0.08, 0.24, v);
      free = sstep(0.30, 0.64, v);
      dy -= 0.08 * h;
      const lobe = Math.exp(-((u - 0.47) ** 2 * 9 + (v - 0.74) ** 2 * 20));
      z = w * stud * (0.19 + 0.05 * free + 0.18 * lobe);
      weight = sstep(0.10, 0.25, v);
    } else {
      const row = Math.round(y);
      if (row !== last) { [centre, radius] = profile(row, Math.ceil(0.045 * h)); last = row; }
      dx = x - centre; dy = 0;
      const q = dx / Math.max(0.07 * w, radius);
      z = Math.min(0.24 * w, radius) * (0.34 + 0.78 * Math.exp(-1.16 * q * q));
      weight = sstep(0.40, 0.58, v) * (1 - 0.45 * sstep(0.64, 0.79, v));
      free = sstep(0.3, 0.8, v);
    }
    data.set([dx, dy, z, weight, free], i * 5);
  }
  return () => {
    // Apply only the projected delta so existing spring motion and seam constraints survive.
    const yaw = ear ? pose.sinY : 0.65 * pose.sinY;
    const pitch = ear ? pose.sinP : 0.24 * pose.sinP;
    if (!yaw && !pitch) return;
    const c = pose.cr, s = pose.sr;
    const f = 8.8 * R0;
    for (let i = 0, j = 0; i < mesh.pos.length; i += 2, j += 5) {
      const dx = data[j], dy = data[j + 1], z = data[j + 2], w = data[j + 3], t = data[j + 4];
      if (!w) continue;
      const ay = yaw * (ear ? 1.2 + 0.62 * t : 1 - 0.19 * t);
      const ap = pitch * (ear ? 1 - 0.65 * t : 1);
      const sy = Math.sin(ay), cy = Math.cos(ay), sp = Math.sin(ap), cp = Math.cos(ap);
      const tx = dx * cy + z * sy, tz = z * cy - dx * sy;
      const ty = dy * cp - tz * sp;
      const k = f / Math.max(f * 0.5, f + z - tz * cp - dy * sp);
      const ax = (tx * k - dx) * w, by = (ty * k - dy) * w;
      mesh.pos[i] += c * ax - s * by;
      mesh.pos[i + 1] += s * ax + c * by;
    }
  };
}
