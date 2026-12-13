import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { decodePng, encodePng } from './diff_panel.mjs';

export function packDepthMetal(depth, metal) {
  const { w, h, data } = depth;
  if (w !== metal.w || h !== metal.h) throw Error('Depth and metalness must share the same canvas');
  const packed = new Uint8Array(data.length);
  const strength = new Uint8Array(w * h);
  const queue = new Uint32Array(w * h);
  let end = 0;
  for (let p = 0; p < strength.length; p++) {
    const i = p * 4;
    const value = Math.min(metal.data[i], metal.data[i + 1], metal.data[i + 2]);
    strength[p] = Math.round(value * metal.data[i + 3] / 255);
    packed[i] = data[i];
    packed[i + 3] = data[i + 3];
  }
  // NB3 encodes satin through 192. Require a bright patch, not a lone
  // highlight on hair or leather, before following a hardware contour.
  const r = Math.round(Math.min(w, h) / 512);
  for (let p = 0; p < strength.length; p++) {
    if (strength[p] < 230) continue;
    const x = p % w, y = Math.floor(p / w);
    let sum = 0;
    for (let j = Math.max(0, y - r); j <= Math.min(h - 1, y + r); j++) {
      for (let i = Math.max(0, x - r); i <= Math.min(w - 1, x + r); i++) sum += strength[j * w + i];
    }
    if (sum >= 230 * (2 * r + 1) ** 2) {
      packed[p * 4 + 1] = 255;
      queue[end++] = p;
    }
  }
  // Follow connected bevels into shadow, stopping at dark gaps and distant satin.
  const radius = Math.ceil(Math.min(w, h) * 0.05);
  function visit(q, distance) {
    if (packed[q * 4 + 1] || strength[q] < 80) return;
    const edge = Math.min(1, (strength[q] - 79) / 45);
    const falloff = Math.min(1, (radius + 1 - distance) * 4 / radius);
    packed[q * 4 + 1] = Math.max(1, Math.round(255 * edge * falloff));
    queue[end++] = q;
  }
  let head = 0;
  for (let d = 1; d <= radius && head < end; d++) {
    const limit = end;
    while (head < limit) {
      const p = queue[head++];
      if (p % w > 0) visit(p - 1, d);
      if (p % w < w - 1) visit(p + 1, d);
      if (p >= w) visit(p - w, d);
      if (p + w < strength.length) visit(p + w, d);
    }
  }
  return packed;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [dir, out] = process.argv.slice(2);
  if (!dir || !out?.endsWith('_depth.webp')) throw Error('Usage: node scripts/pack_relight.mjs <stage0> <alias>_depth.webp');
  const depth = decodePng(readFileSync(join(dir, 'depth.png')));
  const metal = decodePng(readFileSync(join(dir, 'metalness.png')));
  const input = encodePng(depth.w, depth.h, packDepthMetal(depth, metal));
  const bytes = execFileSync('cwebp', ['-quiet', '-lossless', '-exact', '-o', '-', '--', '-'], { input, maxBuffer: 64 << 20 });
  writeFileSync(out, bytes);
}
