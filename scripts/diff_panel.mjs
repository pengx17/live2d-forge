#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";

const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 4, "ascii");
  data.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

export function encodePng(w, h, rgba) {
  const stride = w * 4;
  const raw = Buffer.alloc((stride + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (stride + 1)] = 0;
    Buffer.from(rgba.buffer, rgba.byteOffset + y * stride, stride).copy(raw, y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", zlib.deflateSync(raw, { level: 6 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

export function decodePng(buf) {
  if (buf.length < 33 || buf[0] !== 137 || buf.toString("ascii", 1, 4) !== "PNG") {
    throw Error("Invalid PNG header");
  }
  let off = 8, w = 0, h = 0, bitDepth = 0, colorType = 0;
  const idat = [];
  while (off + 12 <= buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString("ascii", off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    off += 12 + len;
    if (type === "IHDR") {
      w = data.readUInt32BE(0);
      h = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === "IDAT") {
      idat.push(data);
    } else if (type === "IEND") {
      break;
    }
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[colorType];
  if (bitDepth !== 8 || !bpp) {
    throw Error(`Unsupported PNG format (depth=${bitDepth}, color=${colorType})`);
  }
  const stride = w * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const recon = new Uint8Array(h * stride);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    const rOff = y * (stride + 1) + 1;
    const oOff = y * stride;
    for (let i = 0; i < stride; i++) {
      const x = raw[rOff + i];
      const a = i >= bpp ? recon[oOff + i - bpp] : 0;
      const b = y > 0 ? recon[oOff - stride + i] : 0;
      const c = y > 0 && i >= bpp ? recon[oOff - stride + i - bpp] : 0;
      let v = x;
      if (f === 1) v = (x + a) & 255;
      else if (f === 2) v = (x + b) & 255;
      else if (f === 3) v = (x + ((a + b) >> 1)) & 255;
      else if (f === 4) v = (x + paeth(a, b, c)) & 255;
      recon[oOff + i] = v;
    }
  }
  if (bpp === 4) return { w, h, data: recon };
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0, j = 0; i < recon.length; i += bpp, j += 4) {
    rgba[j] = recon[i];
    rgba[j + 1] = bpp === 3 ? recon[i + 1] : recon[i];
    rgba[j + 2] = bpp === 3 ? recon[i + 2] : recon[i];
    rgba[j + 3] = bpp === 2 ? recon[i + 1] : 255;
  }
  return { w, h, data: rgba };
}

function minRgbDist(src, ref, w, h, x, y, radius, alphaThr) {
  const sp = 4 * (y * w + x);
  const r = src[sp], g = src[sp + 1], b = src[sp + 2];
  let best = 1e9;
  const y0 = Math.max(0, y - radius), y1 = Math.min(h - 1, y + radius);
  const x0 = Math.max(0, x - radius), x1 = Math.min(w - 1, x + radius);
  for (let ny = y0; ny <= y1; ny++) {
    const row = ny * w;
    for (let nx = x0; nx <= x1; nx++) {
      const rp = 4 * (row + nx);
      if (ref[rp + 3] < alphaThr) continue;
      const dr = r - ref[rp], dg = g - ref[rp + 1], db = b - ref[rp + 2];
      const d = Math.hypot(dr, dg, db);
      if (d < best) best = d;
    }
  }
  return best > 1e8 ? 255 : best;
}

function morphOpen3(mask, w, h) {
  const er = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const p = row + x;
      if (mask[p] && mask[p - 1] && mask[p + 1] && mask[p - w] && mask[p + w]) er[p] = 1;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const p = row + x;
      if (er[p] || er[p - 1] || er[p + 1] || er[p - w] || er[p + w]) out[p] = 1;
    }
  }
  return out;
}

function extractRegions(mask, deltaField, w, h, minArea, kind) {
  const opened = morphOpen3(mask, w, h);
  const seen = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const regions = [];
  for (let i = 0; i < w * h; i++) {
    if (!opened[i] || seen[i]) continue;
    let head = 0, tail = 0;
    queue[tail++] = i;
    seen[i] = 1;
    let x0 = w, y0 = h, x1 = 0, y1 = 0, sumDelta = 0, maxDelta = 0;
    while (head < tail) {
      const p = queue[head++];
      const x = p % w, y = (p / w) | 0;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      const d = deltaField[p];
      sumDelta += d;
      if (d > maxDelta) maxDelta = d;
      if (x > 0 && opened[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; queue[tail++] = p - 1; }
      if (x + 1 < w && opened[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; queue[tail++] = p + 1; }
      if (y > 0 && opened[p - w] && !seen[p - w]) { seen[p - w] = 1; queue[tail++] = p - w; }
      if (y + 1 < h && opened[p + w] && !seen[p + w]) { seen[p + w] = 1; queue[tail++] = p + w; }
    }
    if (tail < minArea) continue;
    const meanDelta = +(sumDelta / tail).toFixed(1);
    regions.push({
      kind,
      area: tail,
      bbox: [x0, y0, x1, y1],
      meanDelta,
      maxDelta: +maxDelta.toFixed(1),
      score: +(tail * meanDelta).toFixed(1),
    });
  }
  return regions.sort((a, b) => b.score - a.score);
}

export function analyzeLocalDiff(w, h, before, after, orig = null, opts = {}) {
  const n = w * h;
  if (before.length !== 4 * n || after.length !== 4 * n || (orig && orig.length !== 4 * n)) {
    throw Error("Dimension mismatch across diff images");
  }
  const radius = opts.radius ?? (Math.max(w, h) >= 1536 ? 2 : 1);
  const deltaThr = opts.deltaThr ?? 45;
  const regMargin = opts.regMargin ?? 25;
  const minArea = opts.minArea ?? Math.max(36, Math.round(n / 20000));
  const topN = opts.top ?? 3;
  const border = opts.border ?? 2;

  const regMask = new Uint8Array(n);
  const regDelta = new Float32Array(n);
  const fidMask = new Uint8Array(n);
  const fidDelta = new Float32Array(n);

  for (let y = border; y < h - border; y++) {
    const row = y * w;
    for (let x = border; x < w - border; x++) {
      const p = row + x;
      const k = 4 * p;
      if (orig) {
        const oa = orig[k + 3];
        if (oa < 200 && after[k + 3] < 120) continue;
        const da = after[k + 3] < 120 ? 255 : minRgbDist(after, orig, w, h, x, y, radius, 180);
        if (da > deltaThr) {
          fidMask[p] = 1;
          fidDelta[p] = da;
          const db = before[k + 3] < 120 ? 255 : minRgbDist(before, orig, w, h, x, y, radius, 180);
          if (da >= db + regMargin) {
            regMask[p] = 1;
            regDelta[p] = da - db;
          }
        }
      } else {
        if (before[k + 3] < 120 && after[k + 3] < 120) continue;
        const d = after[k + 3] < 120 || before[k + 3] < 120
          ? 255
          : minRgbDist(after, before, w, h, x, y, radius, 180);
        if (d > deltaThr) {
          regMask[p] = 1;
          regDelta[p] = d;
        }
      }
    }
  }

  const regressions = extractRegions(regMask, regDelta, w, h, minArea, "regression");
  const fidelity = orig ? extractRegions(fidMask, fidDelta, w, h, minArea, "fidelity") : [];
  const combined = [...regressions, ...fidelity.filter(f =>
    !regressions.some(r => !(r.bbox[2] < f.bbox[0] || f.bbox[2] < r.bbox[0] || r.bbox[3] < f.bbox[1] || f.bbox[3] < r.bbox[1]))
  )].slice(0, topN);

  return {
    width: w,
    height: h,
    minArea,
    regressed: regressions.length > 0,
    regressionCount: regressions.length,
    fidelityCount: fidelity.length,
    regressions: regressions.slice(0, topN),
    fidelity: fidelity.slice(0, topN),
    topRegions: combined,
    heatDelta: orig ? fidDelta : regDelta,
  };
}

export function renderDiffPanel(w, h, before, after, orig, regions, heatDelta, pad = 48) {
  const cols = orig ? 4 : 3;
  const rows = regions.length;
  if (!rows) return null;
  const crops = regions.map(r => {
    const cx0 = Math.max(0, r.bbox[0] - pad);
    const cy0 = Math.max(0, r.bbox[1] - pad);
    const cx1 = Math.min(w, r.bbox[2] + 1 + pad);
    const cy1 = Math.min(h, r.bbox[3] + 1 + pad);
    return { r, cx0, cy0, cw: cx1 - cx0, ch: cy1 - cy0 };
  });
  const gap = 8;
  const cellW = Math.max(...crops.map(c => c.cw));
  const outW = cols * cellW + (cols + 1) * gap;
  const outH = crops.reduce((acc, c) => acc + c.ch + gap, gap);
  const out = new Uint8Array(outW * outH * 4);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = 36; out[i + 1] = 38; out[i + 2] = 44; out[i + 3] = 255;
  }

  const blit = (src, cx0, cy0, cw, ch, dx0, dy0, box, isHeat) => {
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const sp = (cy0 + y) * w + (cx0 + x);
        const dp = 4 * ((dy0 + y) * outW + (dx0 + x));
        if (isHeat) {
          const v = Math.min(255, Math.round(heatDelta[sp] * 1.5));
          const bg = src ? src[4 * sp] * 0.25 : 24;
          out[dp] = Math.min(255, bg + v);
          out[dp + 1] = Math.min(255, bg + (v > 120 ? (v - 120) : 0));
          out[dp + 2] = Math.min(255, bg + (v < 60 ? 20 : 0));
          out[dp + 3] = 255;
        } else {
          const sk = 4 * sp;
          const a = src[sk + 3] / 255;
          const bg = (((cx0 + x) >> 3) + ((cy0 + y) >> 3)) & 1 ? 52 : 66;
          out[dp] = Math.round(src[sk] * a + bg * (1 - a));
          out[dp + 1] = Math.round(src[sk + 1] * a + bg * (1 - a));
          out[dp + 2] = Math.round(src[sk + 2] * a + bg * (1 - a));
          out[dp + 3] = 255;
        }
      }
    }
    const bx0 = Math.max(0, box[0] - cx0 - 2), by0 = Math.max(0, box[1] - cy0 - 2);
    const bx1 = Math.min(cw - 1, box[2] - cx0 + 2), by1 = Math.min(ch - 1, box[3] - cy0 + 2);
    const drawPx = (x, y) => {
      const dp = 4 * ((dy0 + y) * outW + (dx0 + x));
      out[dp] = 255; out[dp + 1] = 64; out[dp + 2] = 96; out[dp + 3] = 255;
    };
    for (let x = bx0; x <= bx1; x++) { drawPx(x, by0); drawPx(x, by1); }
    for (let y = by0; y <= by1; y++) { drawPx(bx0, y); drawPx(bx1, y); }
  };

  let curY = gap;
  for (const { r, cx0, cy0, cw, ch } of crops) {
    const sources = orig ? [orig, before, after, null] : [before, after, null];
    for (let ci = 0; ci < sources.length; ci++) {
      const dx0 = gap + ci * (cellW + gap) + Math.floor((cellW - cw) / 2);
      blit(sources[ci] || after, cx0, cy0, cw, ch, dx0, curY, r.bbox, sources[ci] === null);
    }
    curY += ch + gap;
  }
  return { w: outW, h: outH, png: encodePng(outW, outH, out) };
}

function loadK2dComposite(filePath) {
  const buf = fs.readFileSync(filePath);
  const hlen = buf.readUInt32LE(4);
  const hdr = JSON.parse(buf.subarray(8, 8 + hlen).toString("utf8"));
  const blob = buf.subarray(8 + hlen);
  const [w, h] = hdr.size || [2048, 2048];
  const comp = new Uint8Array(w * h * 4);
  const face = hdr.curves?.face;
  const pivX = face ? (typeof face.chinX === "number" ? face.chinX : face.cx) : w / 2;
  const pivY = face ? (face.y0 + face.R.length - 1) - 0.025 * face.R.length : h / 2;
  const roll = (hdr.headRestRoll || 0) * Math.PI / 180;
  const cosR = Math.cos(roll), sinR = Math.sin(roll);
  const hasRoll = Math.abs(roll) > 1e-4;

  const over = (dk, r, g, b, sa) => {
    if (sa <= 0) return;
    const da = comp[dk + 3] / 255;
    const oa = sa + da * (1 - sa);
    if (oa > 0) {
      comp[dk] = Math.round((r * sa + comp[dk] * da * (1 - sa)) / oa);
      comp[dk + 1] = Math.round((g * sa + comp[dk + 1] * da * (1 - sa)) / oa);
      comp[dk + 2] = Math.round((b * sa + comp[dk + 2] * da * (1 - sa)) / oa);
      comp[dk + 3] = Math.round(oa * 255);
    }
  };

  for (const l of hdr.layers) {
    if (l.hidden || (l.opacity ?? 1) <= 0 || /^(閉じ目|笑い目|顎裏|上まぶた肌|口P2L_)/.test(l.name)) continue;
    const raw = execFileSync(
      "ffmpeg",
      ["-v", "error", "-f", "webp_pipe", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"],
      { input: blob.subarray(l.off, l.off + l.len), maxBuffer: 64 << 20 },
    );
    const op = l.opacity ?? 1;
    const upright = hasRoll && /^(頭\/|後ろ髪)/.test(l.path || "");
    if (!upright) {
      for (let ly = 0; ly < l.h; ly++) {
        const gy = l.y + ly;
        if (gy < 0 || gy >= h) continue;
        for (let lx = 0; lx < l.w; lx++) {
          const gx = l.x + lx;
          if (gx < 0 || gx >= w) continue;
          const sk = 4 * (ly * l.w + lx);
          over(4 * (gy * w + gx), raw[sk], raw[sk + 1], raw[sk + 2], (raw[sk + 3] / 255) * op);
        }
      }
    } else {
      const corners = [[l.x, l.y], [l.x + l.w, l.y], [l.x, l.y + l.h], [l.x + l.w, l.y + l.h]];
      let gx0 = w, gy0 = h, gx1 = 0, gy1 = 0;
      for (const [cx, cy] of corners) {
        const dx = cx - pivX, dy = cy - pivY;
        const rx = pivX + dx * cosR - dy * sinR;
        const ry = pivY + dx * sinR + dy * cosR;
        gx0 = Math.min(gx0, Math.floor(rx) - 1);
        gy0 = Math.min(gy0, Math.floor(ry) - 1);
        gx1 = Math.max(gx1, Math.ceil(rx) + 1);
        gy1 = Math.max(gy1, Math.ceil(ry) + 1);
      }
      gx0 = Math.max(0, gx0); gy0 = Math.max(0, gy0);
      gx1 = Math.min(w, gx1); gy1 = Math.min(h, gy1);
      for (let gy = gy0; gy < gy1; gy++) {
        const dy = gy - pivY;
        for (let gx = gx0; gx < gx1; gx++) {
          const dx = gx - pivX;
          const sx = pivX + dx * cosR + dy * sinR - l.x;
          const sy = pivY - dx * sinR + dy * cosR - l.y;
          const ix = Math.floor(sx), iy = Math.floor(sy);
          if (ix < 0 || iy < 0 || ix + 1 >= l.w || iy + 1 >= l.h) continue;
          const fx = sx - ix, fy = sy - iy;
          const k00 = 4 * (iy * l.w + ix), k10 = k00 + 4, k01 = k00 + 4 * l.w, k11 = k01 + 4;
          const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
          const a = raw[k00 + 3] * w00 + raw[k10 + 3] * w10 + raw[k01 + 3] * w01 + raw[k11 + 3] * w11;
          if (a <= 1) continue;
          const r = (raw[k00] * raw[k00 + 3] * w00 + raw[k10] * raw[k10 + 3] * w10 + raw[k01] * raw[k01 + 3] * w01 + raw[k11] * raw[k11 + 3] * w11) / a;
          const g = (raw[k00 + 1] * raw[k00 + 3] * w00 + raw[k10 + 1] * raw[k10 + 3] * w10 + raw[k01 + 1] * raw[k01 + 3] * w01 + raw[k11 + 1] * raw[k11 + 3] * w11) / a;
          const b = (raw[k00 + 2] * raw[k00 + 3] * w00 + raw[k10 + 2] * raw[k10 + 3] * w10 + raw[k01 + 2] * raw[k01 + 3] * w01 + raw[k11 + 2] * raw[k11 + 3] * w11) / a;
          over(4 * (gy * w + gx), r, g, b, (a / 255) * op);
        }
      }
    }
  }
  return { w, h, data: comp };
}

function loadInput(filePath) {
  if (filePath.toLowerCase().endsWith(".k2d")) return loadK2dComposite(filePath);
  return decodePng(fs.readFileSync(filePath));
}

function main(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      before: { type: "string" },
      after: { type: "string" },
      orig: { type: "string" },
      out: { type: "string" },
      "out-json": { type: "string" },
      top: { type: "string" },
      "fail-on-regression": { type: "boolean" },
    },
  });
  if (!values.before || !values.after) {
    throw Error("Usage: node scripts/diff_panel.mjs --before <png|k2d> --after <png|k2d> [--orig <png>] [--out <panel.png>] [--out-json <report.json>] [--top 3] [--fail-on-regression]");
  }
  const before = loadInput(values.before);
  const after = loadInput(values.after);
  const orig = values.orig ? loadInput(values.orig) : null;
  const top = values.top ? Number(values.top) : 3;
  const report = analyzeLocalDiff(before.w, before.h, before.data, after.data, orig?.data ?? null, { top });
  const { heatDelta, ...summary } = report;
  if (values.out && report.topRegions.length) {
    const panel = renderDiffPanel(before.w, before.h, before.data, after.data, orig?.data ?? null, report.topRegions, heatDelta);
    if (panel) {
      fs.mkdirSync(path.dirname(path.resolve(values.out)), { recursive: true });
      fs.writeFileSync(values.out, panel.png);
    }
  }
  if (values["out-json"]) {
    fs.mkdirSync(path.dirname(path.resolve(values["out-json"])), { recursive: true });
    fs.writeFileSync(values["out-json"], JSON.stringify(summary, null, 2) + "\n");
  }
  console.log(JSON.stringify(summary, null, 2));
  if (values["fail-on-regression"] && summary.regressed) process.exitCode = 1;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2));
}
