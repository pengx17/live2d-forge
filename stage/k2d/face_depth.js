const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const g2 = (dx, dy, sx, sy) => Math.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2));

function decodeBase64(b64) {
  if (typeof b64 !== 'string' || !b64.length) return null;
  if (typeof atob === 'function') {
    const bin = atob(b64), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return typeof Buffer !== 'undefined' ? new Uint8Array(Buffer.from(b64, 'base64')) : null;
}

export function decodeFaceDepthGrid(grid) {
  if (!grid || typeof grid !== 'object') return null;
  const { version, w, h, bounds, zPivot, qScale, source, data } = grid;
  if (version !== 1 || !Number.isInteger(w) || !Number.isInteger(h) || w < 16 || w > 64 || h < 16 || h > 64) return null;
  if (!Array.isArray(bounds) || bounds.length !== 4 || bounds.some(v => !Number.isFinite(v))) return null;
  const [x0, y0, x1, y1] = bounds;
  if (x1 <= x0 || y1 <= y0 || !Number.isFinite(zPivot) || zPivot < -0.65 || zPivot > 0) return null;
  if (!Number.isFinite(qScale) || qScale <= 0 || qScale > 0.1 || (source !== 'geom' && source !== 'external')) return null;
  let raw = null;
  try { raw = decodeBase64(data); } catch (_) { return null; }
  if (!raw || raw.length !== w * h * 2) return null;
  const vals = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const z = (((raw[i * 2] | (raw[i * 2 + 1] << 8)) << 16) >> 16) * qScale;
    if (!Number.isFinite(z) || z < -2 || z > 2) return null;
    vals[i] = z;
  }
  return { w, h, x0, y0, x1, y1, zPivot: clamp(zPivot, -0.6, 0), qScale, source, vals };
}

export function sampleFaceDepth(fd, x, y) {
  if (fd.eval) return fd.eval(x, y);
  const u = clamp((x - fd.x0) / (fd.x1 - fd.x0), 0, 1) * (fd.w - 1);
  const v = clamp((y - fd.y0) / (fd.y1 - fd.y0), 0, 1) * (fd.h - 1);
  const ix = Math.min(fd.w - 2, Math.max(0, Math.floor(u)));
  const iy = Math.min(fd.h - 2, Math.max(0, Math.floor(v)));
  const fx = u - ix, fy = v - iy, r0 = iy * fd.w, r1 = r0 + fd.w;
  const a = fd.vals[r0 + ix] * (1 - fx) + fd.vals[r0 + ix + 1] * fx;
  const b = fd.vals[r1 + ix] * (1 - fx) + fd.vals[r1 + ix + 1] * fx;
  return a * (1 - fy) + b * fy;
}

export function buildAnalyticalFaceDepth(model, { HX, FACE_TOP, FACE_H, CHIN_Y, CHIN_X, R0, S, eyeMidY }) {
  if (!(R0 >= 4) || !(FACE_H >= 8)) return null;
  const c = model.curves || {};
  const er = c.eyeR?.iris || [HX - 0.42 * R0, eyeMidY], el = c.eyeL?.iris || [HX + 0.42 * R0, eyeMidY];
  const mc = c.mouth, mx = mc?.xb > mc?.xa + 1 ? 0.5 * (mc.xa + mc.xb) : HX;
  const my = mc?.Y?.length >= 2 ? mc.Y.reduce((a, b) => a + b, 0) / mc.Y.length : eyeMidY + 0.34 * FACE_H;
  const nx = typeof model.noseSpec?.ax === 'number' && Math.abs(model.noseSpec.ax - HX) <= 0.5 * R0 ? model.noseSpec.ax : HX;
  const nyTip = eyeMidY + 0.52 * (my - eyeMidY), nSpan = Math.max(0.08 * FACE_H, nyTip - eyeMidY);
  const browY = eyeMidY - 0.16 * FACE_H, yMid = eyeMidY + 0.08 * FACE_H, rSkull = Math.max(4, 1.22 * (R0 + 44 * S));
  const lobes = [
    [er[0], er[1], 0.22 * R0, 0.12 * FACE_H, -0.08], [el[0], el[1], 0.22 * R0, 0.12 * FACE_H, -0.08],
    [HX, browY, 0.66 * R0, 0.11 * FACE_H, 0.045],
    [HX - 0.48 * R0, eyeMidY + 0.16 * FACE_H, 0.28 * R0, 0.13 * FACE_H, 0.055],
    [HX + 0.48 * R0, eyeMidY + 0.16 * FACE_H, 0.28 * R0, 0.13 * FACE_H, 0.055],
    [mx, my, 0.24 * R0, 0.06 * FACE_H, 0.045], [CHIN_X, CHIN_Y - 0.07 * FACE_H, 0.22 * R0, 0.065 * FACE_H, 0.035],
  ];
  const evalFn = (x, y) => {
    const u = clamp((x - HX) / rSkull, -1, 1), v = clamp((y - yMid) / Math.max(1, 0.78 * FACE_H), -1, 1);
    let z = 0.62 * Math.cos(Math.PI * 0.5 * u) * (0.72 + 0.28 * Math.cos(Math.PI * 0.5 * v));
    for (const [lx, ly, sx, sy, amp] of lobes) z += amp * g2(x - lx, y - ly, sx, sy);
    const nt = clamp((y - eyeMidY) / nSpan, 0, 1);
    const nv = y < eyeMidY ? g2(0, y - eyeMidY, 1, 0.08 * FACE_H) : y <= nyTip ? 1 : g2(0, y - nyTip, 1, 0.05 * FACE_H);
    return z + (0.055 + 0.085 * nt * nt) * nv * g2(x - nx, 0, 0.18 * R0, 1);
  };
  const zPivot = -clamp(0.45 * clamp(0.75 * FACE_H / (2 * R0), 0.72, 1.05), 0.30, 0.50);
  return { w: 24, h: 32, x0: HX - 1.35 * R0, y0: FACE_TOP - 0.20 * FACE_H, x1: HX + 1.35 * R0, y1: CHIN_Y + 0.10 * FACE_H, zPivot, qScale: 0.000244140625, source: 'analytic', eval: evalFn };
}

export function resolveFaceDepth(model, geom) {
  if (model.faceDepthGrid) {
    const decoded = decodeFaceDepthGrid(model.faceDepthGrid);
    if (decoded) return decoded;
    console.warn('[faceDepth] ignoring invalid stage.faceDepthGrid, falling back');
  }
  return model.head3dMode === 'true3d' ? buildAnalyticalFaceDepth(model, geom) : null;
}
