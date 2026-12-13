// Compare locally in both directions. The background showing through a missing
// detail can be fully opaque, and the whole-frame error can still be tiny.
export function compareDetails(w, h, source, packed, dynamic) {
  const n = w * h;
  if (w < 1 || h < 1 || source.length !== 4 * n || packed.length !== 4 * n) throw Error("Invalid rest image dimensions");
  const radius = Math.max(1, Math.round(Math.max(w, h) / 1024));
  const threshold = Math.max(12, Math.ceil(n / 10000));
  const compactThreshold = Math.max(12, Math.ceil(n / 50000));
  const hasCutout = source.some((v, i) => (i & 3) === 3 && v < 32);
  const flags = new Uint8Array(n);
  function matches(a, b, i, j) {
    return b[j + 3] > 96 && Math.abs(a[i] - b[j]) + Math.abs(a[i + 1] - b[j + 1]) + Math.abs(a[i + 2] - b[j + 2]) <= 165;
  }
  function nearby(a, b, i, x, y) {
    if (a[i + 3] < 192 || matches(a, b, i, i)) return true;
    for (let py = Math.max(0, y - radius); py <= Math.min(h - 1, y + radius); py++) {
      for (let px = Math.max(0, x - radius); px <= Math.min(w - 1, x + radius); px++) {
        if (matches(a, b, i, 4 * (py * w + px))) return true;
      }
    }
    return false;
  }
  for (let p = 0; p < n; p++) {
    const x = p % w, y = Math.floor(p / w);
    if (!hasCutout && packed[4 * p + 3] < 96) continue;
    if (!nearby(source, packed, 4 * p, x, y)) flags[p] |= 1;
    if (!nearby(packed, source, 4 * p, x, y)) flags[p] |= 2;
  }
  const regions = [], stack = [];
  for (let p = 0; p < n; p++) {
    if (!flags[p]) continue;
    let left = w, top = h, right = 0, bottom = 0, missing = 0, extra = 0, deferred = 0, staticMissing = 0, staticExtra = 0;
    let highContrast = 0;
    const visit = q => {
      if (!flags[q]) return;
      if (dynamic?.[4 * q + 3]) deferred++;
      else {
        if (flags[q] & 1) staticMissing++;
        if (flags[q] & 2) staticExtra++;
        const i = 4 * q;
        if ((flags[q] & 1) && source[i + 3] >= 240 && packed[i + 3] >= 240) {
          const delta = Math.abs(source[i] - packed[i]) + Math.abs(source[i + 1] - packed[i + 1]) + Math.abs(source[i + 2] - packed[i + 2]);
          if (delta >= 270) highContrast++;
        }
      }
      if (flags[q] & 1) missing++;
      if (flags[q] & 2) extra++;
      flags[q] = 0;
      stack.push(q);
    };
    visit(p);
    while (stack.length) {
      const q = stack.pop(), x = q % w, y = Math.floor(q / w);
      left = Math.min(left, x); top = Math.min(top, y);
      right = Math.max(right, x); bottom = Math.max(bottom, y);
      if (x) visit(q - 1);
      if (x + 1 < w) visit(q + 1);
      if (y) visit(q - w);
      if (y + 1 < h) visit(q + w);
    }
    const size = Math.max(missing, extra);
    const staticSize = Math.max(staticMissing, staticExtra);
    if (size < 8) continue;
    // A compact missing mark on opaque paint can be much smaller than a
    // silhouette defect. Thin contours and soft alpha edges stay advisory.
    const width = right - left + 1, height = bottom - top + 1;
    const compact = staticMissing >= compactThreshold && highContrast >= 0.8 * staticSize &&
      staticMissing * 2 >= width * height && Math.min(width, height) >= 3 * radius;
    const reason = staticSize >= threshold ? "area" : compact ? "compact" : null;
    regions.push({ size, staticSize, deferred, missing, extra, highContrast, reason, left, top, right, bottom });
  }
  regions.sort((a, b) => Number(!!b.reason) - Number(!!a.reason) || b.staticSize - a.staticSize || b.size - a.size);
  return { threshold, compactThreshold, hasCutout, rejected: regions.filter(r => r.reason).length, regions: regions.slice(0, 20) };
}

export async function auditBundle(engine, url, compare) {
  const { model, head } = engine;
  if (model.pipeline !== "nb3") return null;
  const [w, h] = model.size;
  const original = await createImageBitmap(await (await fetch(url)).blob());
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(original, 0, 0, w, h);
  original.close();
  const source = ctx.getImageData(0, 0, w, h).data;
  ctx.clearRect(0, 0, w, h);
  const [cx, cy] = head.PIV;
  const seen = new Map(), duplicates = [];
  for (const layer of model.layers) {
    if (layer.hidden || !layer.opacity || /^(閉じ目|笑い目|顎裏|上まぶた肌)/.test(layer.name)) continue;
    const upright = /^(頭\/|後ろ髪)/.test(layer.path);
    ctx.save();
    if (upright) {
      ctx.translate(cx, cy);
      ctx.rotate(model.headRestRoll * Math.PI / 180);
      ctx.translate(-cx, -cy);
    }
    ctx.globalAlpha = layer.opacity;
    ctx.drawImage(layer.img, layer.x, layer.y);
    ctx.restore();
    const key = [upright, layer.x, layer.y, layer.w, layer.h].join(",");
    for (const other of seen.get(key) || []) {
      const local = new OffscreenCanvas(layer.w, layer.h).getContext("2d");
      const read = img => {
        local.clearRect(0, 0, layer.w, layer.h);
        local.drawImage(img, 0, 0);
        return local.getImageData(0, 0, layer.w, layer.h).data;
      };
      const a = read(layer.img), b = read(other.img);
      if (a.every((v, i) => v === b[i]) && a.some((v, i) => i % 4 === 3 && v > 96)) duplicates.push([other.name, layer.name]);
    }
    if (!seen.has(key)) seen.set(key, []);
    seen.get(key).push(layer);
  }
  // The player draws mesh lips and the face stroke separately. Keep those
  // differences in the report, but use the live pose sheets to judge them.
  const mask = new OffscreenCanvas(w, h).getContext("2d");
  mask.translate(cx, cy);
  mask.rotate(model.headRestRoll * Math.PI / 180);
  mask.translate(-cx, -cy);
  const { mouth, face } = model.curves;
  mask.lineJoin = mask.lineCap = "round";
  if (model.p2lMouth?.meshes?.length && mouth?.Y?.length) {
    mask.lineWidth = Math.max(4, 0.28 * (mouth.xb - mouth.xa));
    mask.beginPath();
    mouth.Y.forEach((y, i) => mask.lineTo(mouth.xa + i, y));
    mask.stroke();
  }
  if (model.faceOutlineless && face?.R?.length) {
    mask.lineWidth = Math.max(4, face.R.length * 0.035);
    mask.beginPath();
    for (let side of [-1, 1]) {
      const radii = (side === -1 ? face.RL : face.RR) || face.R;
      for (let j = 0; j < radii.length; j++) {
        const i = side === -1 ? j : radii.length - 1 - j;
        mask.lineTo(face.cx + side * radii[i], face.y0 + i);
      }
    }
    mask.stroke();
  }
  const result = compare(w, h, source, ctx.getImageData(0, 0, w, h).data, mask.getImageData(0, 0, w, h).data);
  const ref = new OffscreenCanvas(w, h);
  ref.getContext("2d").putImageData(new ImageData(source, w, h), 0, 0);
  const sheet = document.createElement("canvas");
  const rows = result.regions.slice(0, 6);
  sheet.width = 640;
  sheet.height = rows.length * 260;
  const pen = sheet.getContext("2d");
  for (const [j, r] of rows.entries()) {
    const rw = r.right - r.left + 1, rh = r.bottom - r.top + 1;
    const scale = Math.min(4, 292 / (rw + 32), 200 / (rh + 32));
    const cx = r.left + rw / 2, cy = r.top + rh / 2;
    for (const [i, img] of [ref, ctx.canvas].entries()) {
      const x = i * 320, y = j * 260;
      pen.fillStyle = "#353541";
      pen.fillRect(x, y, 320, 260);
      pen.drawImage(img, cx - 160 / scale, cy - 110 / scale, 320 / scale, 220 / scale, x, y, 320, 220);
      pen.strokeStyle = r.reason ? "#ff695d" : "#ffdc7a";
      pen.strokeRect(x + 160 - rw * scale / 2 - 3, y + 110 - rh * scale / 2 - 3, rw * scale + 6, rh * scale + 6);
      pen.fillStyle = "#fff";
      pen.font = "15px sans-serif";
      pen.fillText(i ? "Packed   " + r.size + " px" : "Source   " + r.left + ", " + r.top, x + 14, y + 246);
    }
  }
  const preview = rows.length ? sheet.toDataURL("image/png").split(",")[1] : "";
  return { ...result, preview, duplicates, width: w, height: h, ok: !result.rejected && !duplicates.length };
}
