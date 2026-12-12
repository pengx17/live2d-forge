import { clamp, lerp, sstep } from './head3d_k2d.js?v=10.0.50';

// Follow the opaque mass of the plait, ignoring flyaways and transparent padding.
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

export function ornamentVolume(kind, L, mesh, head) {
  const { w, h } = L, { pose, body, R0 } = head;
  const data = new Float32Array(mesh.n * 5);
  const ear = kind === 'ear', braid = kind === 'braid';
  const profile = braid || kind === 'chain' ? silhouette(L) : null;
  // The drop may sit off centre. Find the narrow link above it in the alpha profile.
  let joinX = w / 2, joinY = 0, width = Infinity;
  if (kind === 'chain') {
    for (let y = Math.ceil(h * 0.52); y < h * 0.86; y++) {
      const [x, r] = profile(y, Math.ceil(0.025 * h));
      if (r > 0 && r < width) { width = r; joinX = x; joinY = y; }
    }
    if (!joinY || width > 0.08 * w) return null;
  }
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
    } else if (kind === 'chain') {
      dx = x - joinX;
      dy = y - joinY;
      free = sstep(0, 0.14 * h, dy);
      const arc = Math.sin(Math.PI * clamp((v - 0.12) / (joinY / h - 0.16), 0, 1));
      const jewel = Math.exp(-((dx / (w * 0.061)) ** 2 + ((v - 0.87) / 0.11) ** 2));
      z = h * (0.081 * arc + free * (0.036 + 0.037 * jewel));
      weight = sstep(0.16, 0.50, v);
    } else if (kind === 'bow') {
      dy = y - h * 0.16;
      const side = Math.abs(2 * u - 1);
      const loop = sstep(0.10, 0.66, side) * (1 - 0.52 * sstep(0.68, 1, side));
      const tail = sstep(0.18, 0.48, v);
      z = w * lerp(0.22 * loop, 0.14 * side + (u - 0.5) * 0.17 * v, tail);
      free = tail;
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
  return (turn, tilt) => {
    // Apply only the projected delta so existing spring motion and seam constraints survive.
    const yaw = ear ? pose.sinY : braid ? 0.60 * turn + 0.65 * pose.sinY : turn;
    const pitch = ear ? pose.sinP : tilt;
    if (!yaw && !pitch) return;
    const c = ear || braid ? pose.cr : body.cr, s = ear || braid ? pose.sr : body.sr;
    const f = 8.8 * R0;
    for (let i = 0, j = 0; i < mesh.pos.length; i += 2, j += 5) {
      const dx = data[j], dy = data[j + 1], z = data[j + 2], w = data[j + 3], t = data[j + 4];
      if (!w) continue;
      const ay = yaw * (ear ? 1.2 + 0.62 * t : braid ? 1 - 0.19 * t : 1 + 0.13 * t);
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
