import { clamp, lerp, sstep } from './head3d_k2d.js';

// Fit the cranium above the jaw. The lower face contour narrows towards
// the chin, which is not the shape of the back of the skull.
export function fitScalp(head, face, pixels, size) {
  const { HX, FACE_H, FACE_TOP, CHIN_Y, R0, PY } = head;
  if (!(R0 > 0 && FACE_H > 0 && face.w > 0 && face.h > 0)) return null;
  const eye = PY - 0.04 * FACE_H;
  const rows = [];
  let top = Infinity;
  for (let j = 0; j < size; j++) {
    const y = face.y + (j + 0.5) * face.h / size;
    if (y > eye) break;
    let left = size, right = -1;
    for (let i = 0; i < size; i++) {
      if (pixels[4 * (j * size + i) + 3] < 192) continue;
      left = Math.min(left, i);
      right = i;
    }
    const width = (right - left + 1) * face.w / size;
    if (width < R0 * 0.25) continue;
    top = Math.min(top, y);
    if (y >= FACE_TOP && width >= R0) rows.push({ x: face.x + (left + right + 1) * face.w / (2 * size), width });
  }
  if (rows.length < 3) return null;
  rows.sort((a, b) => b.width - a.width);
  const broad = rows.slice(0, Math.ceil(rows.length / 2));
  const center = broad.reduce((sum, row) => sum + row.x, 0) / broad.length;
  const cx = clamp(center, HX - R0 * 0.3, HX + R0 * 0.3);
  const rx = clamp(broad[broad.length - 1].width * 0.5, R0, R0 * 1.35);
  const nape = lerp(eye, CHIN_Y, 0.72);
  const cy = (top + nape) * 0.5;
  const ry = (nape - top) * 0.5;
  if (!(ry > 0)) return null;
  function weight(x, y) {
    const u = (x - cx) / rx, v = (y - cy) / ry;
    return 1 - sstep(0.91, 1.48, Math.sqrt(u * u + v * v));
  }
  return { cx, cy, rx, ry, weight };
}

export function scalpForRig(model, layers, head) {
  const face = layers['輪郭ベース'];
  if ((model.pipeline !== 'nb3' && !(model.hairRigid?.includes('後頭部') && layers['後頭部'])) || !head.isTrue3D || !face?.img ||
      !Object.values(model.hairClumps || {}).some(k => k?.g === 'back' && k.field)) return null;
  const size = 80;
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const context = canvas.getContext('2d');
  if (!context) return null;
  context.drawImage(face.img, 0, 0, size, size);
  return fitScalp(head, face, context.getImageData(0, 0, size, size).data, size);
}

// Project violated signed-area constraints without moving scalp vertices.
export function constrainRearMesh(mesh, pins, joins) {
  const { idx, pos, rest } = mesh;
  const nx = idx[2], ny = pins.length / nx;
  const dx = (rest[2 * (nx - 1)] - rest[0]) / (nx - 1);
  const dy = (rest[2 * nx * (ny - 1) + 1] - rest[1]) / (ny - 1);
  const limit = dx * dy * 0.25;
  const before = new Float32Array(pos.length);
  const tmp = new Float32Array(pos.length);
  const free = Float32Array.from(pins, (w, i) => (1 - w) * (1 - (joins?.[i] || 0)));
  // Average opposing pairs only. This damps kinks while preserving affine motion at the rim.
  function relax(src, dst) {
    const row = nx * 2;
    for (let y = 0, v = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, v++) {
        const horizontal = x > 0 && x < nx - 1;
        const vertical = y > 0 && y < ny - 1;
        for (let k = v * 2; k < v * 2 + 2; k++) {
          const dx = horizontal ? src[k - 2] + src[k + 2] - 2 * src[k] : 0;
          const dy = vertical ? src[k - row] + src[k + row] - 2 * src[k] : 0;
          dst[k] = src[k] + 0.205 * free[v] * (dx + dy);
        }
      }
    }
  }
  function project() {
    before.set(pos);
    for (let i = 0; i < 3; i++) {
      relax(pos, tmp);
      relax(tmp, pos);
    }
    for (let iter = 0; iter < 10; iter++) {
      let count = 0;
      for (let t = 0; t < idx.length; t += 3) {
        const a = idx[t] * 2, b = idx[t + 1] * 2, c = idx[t + 2] * 2;
        const abx = pos[b] - pos[a], aby = pos[b + 1] - pos[a + 1];
        const acx = pos[c] - pos[a], acy = pos[c + 1] - pos[a + 1];
        const deficit = limit - (abx * acy - aby * acx);
        if (deficit < 1e-3) continue;
        const ax = aby - acy, ay = acx - abx;
        const wa = free[a / 2], wb = free[b / 2], wc = free[c / 2];
        const norm = wa * (ax * ax + ay * ay) + wb * (acx * acx + acy * acy) + wc * (abx * abx + aby * aby);
        if (norm < 1e-6) continue;
        count++;
        const k = deficit / norm;
        pos[a] += k * wa * ax;
        pos[a + 1] += k * wa * ay;
        pos[b] += k * wb * acy;
        pos[b + 1] -= k * wb * acx;
        pos[c] -= k * wc * aby;
        pos[c + 1] += k * wc * abx;
      }
      if (!count) break;
    }
  }
  function correctPoint(x, y, out) {
    const u = (x - rest[0]) / dx, v = (y - rest[1]) / dy;
    if (u < 0 || v < 0 || u > nx - 1 + 1e-6 || v > ny - 1 + 1e-6) return;
    const i = Math.min(nx - 2, Math.floor(u)), j = Math.min(ny - 2, Math.floor(v));
    const s = u - i, t = v - j, first = s + t <= 1;
    const a = 2 * (j * nx + i), b = a + 2, c = a + nx * 2, d = c + 2;
    for (let ch = 0; ch < 2; ch++) {
      const delta = k => pos[k + ch] - before[k + ch];
      out[ch] += first ? (1 - s - t) * delta(a) + s * delta(b) + t * delta(c)
        : (1 - t) * delta(b) + (1 - s) * delta(c) + (s + t - 1) * delta(d);
    }
  }
  return { project, correctPoint };
}
