function buildSurface(w, h, valid, normals, depth, material, computeAlpha, macroNormals = false) {
  const n = w * h, stride = w + 1;
  const integral = new Int32Array(stride * (h + 1));
  function accumulate(src, channel, mask = valid) {
    for (let y = 0, p = 0; y < h; y++) {
      let sum = 0;
      for (let x = 0; x < w; x++, p++) {
        const i = (y + 1) * stride + x + 1;
        if (mask[p]) sum += src ? src[4 * p + channel] : 1;
        integral[i] = sum + integral[i - stride];
      }
    }
  }
  function box(x, y, r) {
    const l = Math.max(0, x - r), t = Math.max(0, y - r) * stride;
    const b = Math.min(h, y + r + 1) * stride, q = Math.min(w, x + r + 1);
    return integral[b + q] - integral[b + l] - integral[t + q] + integral[t + l];
  }
  const surface = new Uint8ClampedArray(n * 4), response = new Uint8ClampedArray(n * 4);
  const base = Math.max(1, Math.round(Math.min(w, h) / 220));
  accumulate(null, 0);
  // Discard mixed boundary texels before estimating any missing channel.
  const trusted = new Uint8Array(n);
  let trustedCount = 0;
  for (let p = 0; p < n; p++) {
    if (box(p % w, (p / w) | 0, 1) === 9) {
      trusted[p] = 1;
      trustedCount++;
    }
  }
  if (trustedCount < 16) return null;
  valid.set(trusted);
  accumulate(null, 0);
  const radius = new Uint16Array(n), weights = new Float32Array(n);
  let anyFill = false;
  for (let p = 0; p < n; p++) {
    const x = p % w, y = (p / w) | 0;
    const alpha = computeAlpha(p, x, y, base, box);
    surface[4 * p + 3] = alpha;
    // Filter hair in rest space over trusted hair samples only. Coverage
    // still controls completion of depth and material, not normal filtering.
    if (!alpha && !macroNormals) continue;
    anyFill = true;
    let r = base * 2;
    while (r < Math.max(w, h) && box(x, y, r) < Math.max(4, r * r * 0.5)) r *= 2;
    const count = box(x, y, r);
    if (!count) { surface[4 * p + 3] = 0; continue; }
    radius[p] = r;
    weights[p] = 1 / count;
  }
  if (!anyFill) return null;
  const channels = [
    [normals, 0, surface, 0, 128], [normals, 1, surface, 1, 128], [normals, 2, surface, 2, 255],
    [depth, 0, response, 0, 140],
    [material, 0, response, 1, 166], [material, 2, response, 2, 140], [material, 3, response, 3, 255],
  ];
  for (const [src, ch, dst, out, fallback] of channels) {
    if (!src) {
      for (let p = 0; p < n; p++) dst[p * 4 + out] = fallback;
      continue;
    }
    accumulate(src, ch);
    for (let p = 0; p < n; p++) {
      const filter = radius[p] && (dst === surface || surface[p * 4 + 3]);
      dst[p * 4 + out] = filter ? box(p % w, (p / w) | 0, radius[p]) * weights[p] : src[p * 4 + ch];
    }
  }
  // Smooth the transitions between support radii inside the missing region.
  for (const data of [surface, response]) {
    const tmp = data.slice();
    for (let pass = 0; pass < 4; pass++) {
      const src = pass % 2 ? tmp : data, dst = pass % 2 ? data : tmp;
      for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
          const i = (y * w + x) * 4;
          if (!radius[y * w + x] || (data === response && !surface[i + 3])) continue;
          for (let k = i; k < i + (data === surface ? 3 : 4); k++) {
            dst[k] = (src[k - 4] + src[k + 4] + src[k - 4 * w] + src[k + 4 * w] + 2 * src[k]) / 6;
          }
        }
      }
    }
  }
  return { surface, response };
}

// The scene maps describe the topmost object. Only exposed hair can provide
// samples for the surface revealed when that object moves away.
export function hairSurface(w, h, normals, depth, material) {
  const n = w * h;
  const valid = new Uint8Array(n);
  let count = 0;
  for (let p = 0; p < n; p++) {
    const i = p * 4;
    if (material[i + 2] > 160 && material[i + 1] < 48 && material[i + 3] > 0 && normals[i + 3] && depth[i + 3]) {
      valid[p] = 1;
      count++;
    }
  }
  if (count < 16) return null;
  return buildSurface(w, h, valid, normals, depth, material, (p, x, y, base, box) => {
    const coverage = box(x, y, base * 2) / ((base * 4 + 1) ** 2);
    const t = Math.min(1, (1 - coverage) * 2.7);
    return valid[p] ? 255 * t * t * (3 - 2 * t) : 255;
  }, true);
}

// Reconstruct clean cloth normals, depth and material underneath moving front
// ornaments (bows, ribbons, torso accessories) from surrounding exposed cloth.
export function clothSurface(w, h, normals, depth, material, occData, clothData) {
  const n = w * h, stride = w + 1;
  const occ = new Uint8Array(n);
  let overlap = false;
  for (let p = 0; p < n; p++) {
    if (occData[p * 4 + 3] > 16) {
      occ[p] = 1;
      if (clothData[p * 4 + 3]) overlap = true;
    }
  }
  if (!overlap) return null;
  const integral = new Int32Array(stride * (h + 1));
  function buildInt(mask) {
    for (let y = 0, p = 0; y < h; y++) {
      let sum = 0;
      for (let x = 0; x < w; x++, p++) {
        const i = (y + 1) * stride + x + 1;
        sum += mask[p];
        integral[i] = sum + integral[i - stride];
      }
    }
  }
  function box(x, y, r) {
    const l = Math.max(0, x - r), t = Math.max(0, y - r) * stride;
    const b = Math.min(h, y + r + 1) * stride, q = Math.min(w, x + r + 1);
    return integral[b + q] - integral[b + l] - integral[t + q] + integral[t + l];
  }
  const pad = Math.max(2, Math.round(Math.min(w, h) / 170));
  const feather = Math.max(2, Math.round(Math.min(w, h) / 128));
  buildInt(occ);
  const blocked = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    if (box(p % w, (p / w) | 0, pad) > 0) blocked[p] = 1;
  }
  buildInt(blocked);
  const alphaMap = new Uint8Array(n);
  const fArea = (2 * feather + 1) ** 2;
  for (let p = 0; p < n; p++) {
    if (blocked[p]) {
      alphaMap[p] = 255;
    } else {
      const cov = box(p % w, (p / w) | 0, feather) / fArea;
      if (cov > 0) {
        const t = Math.min(1, cov * 2.2);
        alphaMap[p] = Math.round(255 * t * t * (3 - 2 * t));
      }
    }
  }
  const valid = new Uint8Array(n);
  let validCount = 0;
  for (let p = 0; p < n; p++) {
    if (blocked[p] || clothData[p * 4 + 3] <= 180) continue;
    const i = p * 4;
    if (!normals[i + 3] || !depth[i + 3]) continue;
    if (material && (!material[i + 3] || material[i + 1] >= 64)) continue;
    valid[p] = 1;
    validCount++;
  }
  const fill = validCount >= 16 && buildSurface(w, h, valid, normals, depth, material, p => alphaMap[p]);
  if (fill) return fill;
  // No exposed donors: keep neutral cloth instead of the occluder's relief.
  const surface = new Uint8ClampedArray(n * 4), response = new Uint8ClampedArray(n * 4);
  for (let p = 0; p < n; p++) {
    surface.set([128, 128, 255, alphaMap[p]], p * 4);
    response.set([140, 166, 140, 255], p * 4);
  }
  return { surface, response };
}
