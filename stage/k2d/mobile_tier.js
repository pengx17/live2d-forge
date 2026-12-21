export function isMobileTier(
  nav = typeof navigator !== 'undefined' ? navigator : null,
  search = typeof location !== 'undefined' ? location.search : '',
) {
  if (search) {
    const q = typeof search === 'string' ? new URLSearchParams(search) : search;
    const v = q.get('mobile');
    if (v === '1' || v === 'true') return true;
    if (v === '0' || v === 'false') return false;
  }
  if (!nav) return false;
  const ua = nav.userAgent || '';
  return /iPhone|iPad|iPod|Android|Mobile/i.test(ua) || (nav.maxTouchPoints > 1 && /Macintosh/i.test(ua));
}

export const IS_MOBILE = isMobileTier();

export function mobileDprConfig(mobile = IS_MOBILE) {
  return mobile
    ? { cap: 1.5, floor: 1.0, step: 0.25, dropFps: 44 }
    : { cap: 2, floor: 1.5, step: 0.5, dropFps: 42 };
}

export function mobileGridDims(srcNx, srcNy, mobile = IS_MOBILE) {
  const coarsen = Boolean(mobile) && (srcNx > 28 || srcNy > 34);
  return coarsen
    ? { nx: Math.min(srcNx, 22), ny: Math.min(srcNy, 24), coarsen: true }
    : { nx: srcNx, ny: srcNy, coarsen: false };
}

export function sampleBindingGrid(L, binding, rawWeights, reg, mobile = IS_MOBILE) {
  const { nx: srcNx, ny: srcNy } = binding.grid;
  if (![srcNx, srcNy].every(n => Number.isSafeInteger(n) && n > 0 && n <= 65535) ||
      srcNx + 1 > Math.floor(65536 / (srcNy + 1))) throw RangeError('Skeleton mesh dimensions');
  const { nx, ny, coarsen } = mobileGridDims(srcNx, srcNy, mobile);
  const [a, b, x, c, d, y] = reg;
  const n = (nx + 1) * (ny + 1);
  const rest = new Float64Array(n * 2), registered = new Float64Array(n * 2);
  const uv = new Float32Array(n * 2), idx = new Uint16Array(nx * ny * 6);
  const weights = coarsen ? new Uint8Array(n * 8) : rawWeights;
  for (let j = 0, k = 0, t = 0; j <= ny; j++) {
    const oj = coarsen ? Math.round(j * srcNy / ny) : j;
    for (let i = 0; i <= nx; i++, k++) {
      const oi = coarsen ? Math.round(i * srcNx / nx) : i;
      const px = L.x + L.w * oi / srcNx, py = L.y + L.h * oj / srcNy;
      rest.set([px, py], 2 * k);
      registered.set([a * px + b * py + x, c * px + d * py + y], 2 * k);
      uv.set([oi / srcNx, oj / srcNy], 2 * k);
      if (coarsen) {
        const srcOff = 8 * (oj * (srcNx + 1) + oi);
        weights.set(rawWeights.subarray(srcOff, srcOff + 8), 8 * k);
      }
      if (i < nx && j < ny) {
        idx.set([k, k + 1, k + nx + 1, k + 1, k + nx + 2, k + nx + 1], t);
        t += 6;
      }
    }
  }
  return { nx, ny, n, rest, registered, uv, idx, weights, coarsen };
}
