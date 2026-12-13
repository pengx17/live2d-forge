export function checkIrisShift(direction, offset, size) {
  if (!offset || !size) return false;
  const { rx, ry, lx, ly } = offset;
  const { rw, rh, lw, lh } = size;
  if (![rx, ry, lx, ly].every(Number.isFinite) ||
      ![rw, rh, lw, lh].every(v => Number.isFinite(v) && v > 0)) return false;

  // Upward travel is shorter than downward travel. Keep a half-pixel noise floor on small rigs.
  const both = (r, l, rightSpan, leftSpan, ratio) =>
    r >= Math.max(0.5, rightSpan * ratio) && l >= Math.max(0.5, leftSpan * ratio);
  switch (direction) {
    case 'left': return both(-rx, -lx, rw, lw, 0.10);
    case 'right': return both(rx, lx, rw, lw, 0.10);
    case 'top': return both(-ry, -ly, rh, lh, 0.085);
    case 'down': return both(ry, ly, rh, lh, 0.16);
    default: return false;
  }
}

export function checkFaceGeometry(curves, rest, envelope, yawMax) {
  const errors = [];
  const f = curves?.face;
  const width = 2 * Math.max(...(f?.R ?? []));
  const measure = (curve, line, min, max) => {
    const ys = curve?.[line];
    const span = curve?.xb - curve?.xa;
    if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(span) ||
        span < width * min || span > width * max ||
        !Array.isArray(ys) || !ys.length || !ys.every(Number.isFinite)) {
      errors.push(`Invalid mouth curve ${line} (width ${span}, face ${width})`);
      return null;
    }
    return [(curve.xa + curve.xb) / 2, ys[Math.floor(ys.length / 2)]];
  };
  const closed = measure(curves?.mouth, 'Y', .045, .50);
  const open = measure(curves?.mouthOpen, 'C0', .035, .52);
  if (closed && open && (Math.abs(closed[0] - open[0]) > width * .075 ||
                        Math.abs(closed[1] - open[1]) > width * .09)) {
    errors.push('Open and closed mouth centers disagree');
  }
  if (rest?.chinAlignOk !== true) errors.push('Rest chin alignment failed');
  const left = -envelope?.left, right = envelope?.right;
  if (![left, right, yawMax].every(Number.isFinite) || yawMax <= 0 ||
      Math.min(left, right) <= Math.max(3, .2 * yawMax + .05)) {
    errors.push(`Unusable safe yaw range (${-left}, ${right})`);
  }
  return errors;
}

export async function checkArmOwnership(model, decode) {
  const errors = [];
  const arms = model.limbs?.arms ?? [];
  const distal = model.layers.filter(l => !l.hidden && /^forearm_hand_viewer_(left|right)$/.test(l.name));
  for (const l of distal) {
    const side = l.name.endsWith('_left') ? -1 : 1;
    if (l.limbSide !== side || arms.filter(a => a.side === side).length !== 1) {
      errors.push(`Missing or misassigned arm chain for ${l.name}`);
    }
  }
  for (const arm of arms) {
    const {side, sh, el, tip} = arm;
    const onSide = prefix => model.layers.filter(l => l.limbSide === side &&
      !l.hidden && (l.opacity ?? 1) > 0 && l.name?.startsWith(prefix));
    const upper = onSide('arm_upper_'), hand = onSide('forearm_hand_');
    if (!upper.length || !hand.length) continue;
    const points = arm.wr === undefined ? [sh,el,tip] : [sh,el,arm.wr,tip];
    if (!points.every(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))) {
      errors.push(`Invalid arm landmarks on side ${side}`);
      continue;
    }
    const length = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
    const radius = Math.min(64, Math.max(2, Math.round(Math.min(length(sh,el),length(el,tip)) * .06)));
    const w = radius*2+1;
    async function coverage(point, layers) {
      const box = {x:Math.round(point[0])-radius,y:Math.round(point[1])-radius,w,h:w};
      const painted = new Uint8Array(w*w);
      for (const l of layers) {
        if (l.x>=box.x+w || l.y>=box.y+w || l.x+l.w<=box.x || l.y+l.h<=box.y) continue;
        const rgba = await decode(l, box);
        for (let i=0; i<painted.length; i++) if (rgba[4*i+3]>=128) painted[i]=1;
      }
      return painted.reduce((a,b)=>a+b,0)/painted.length;
    }
    const sleeve = onSide('sleeve_outer_');
    const tipCoverage = await coverage(tip,hand);
    const joints = [['shoulder',sh,upper,hand], ['fingertip',tip,hand,sleeve]];
    if (arm.wr) joints.push(['wrist',arm.wr,hand,sleeve]);
    for (const [joint, point, expected, competing] of joints) {
      const own = joint==='fingertip' ? tipCoverage : await coverage(point,expected);
      if (own>=.05) continue;
      const other = await coverage(point,competing);
      if (other>=.75) {
        if (joint==='wrist' && tipCoverage<.05) {
          errors.push(`Arm fingertip [${tip}] and wrist [${point}] on side ${side} both miss ${hand.map(l=>l.name).join('+')}, wrist lies on sleeve`);
          continue;
        }
        errors.push(`Arm ${joint} on side ${side} at [${point}] lies on ${competing.map(l=>l.name).join('+')} (${Math.round(other*100)}%), expected ${expected.map(l=>l.name).join('+')} (${Math.round(own*100)}%)`);
      }
    }
  }
  return errors;
}

export function copiedTrim(trim, liner, w, h, collect = false) {
  const stride = w + 2;
  const mask = new Uint8Array(stride * (h + 2));
  const queue = new Int32Array(w * h);
  const offsets = [-stride-1, -stride, -stride+1, -1, 1, stride-1, stride, stride+1];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    mask[(y+1)*stride+x+1] = trim[4*(y*w+x)+3] >= 96;
  }
  const copies = [];
  for (let i = stride; i < mask.length; i++) {
    if (!mask[i]) continue;
    let end = 1, left = w, top = h, right = 0, bottom = 0;
    let count = 0, matched = 0, residual = 0, squares = 0;
    const sum = [0, 0, 0];
    const indices = collect ? [] : null;
    queue[0] = i;
    mask[i] = 0;
    for (let j = 0; j < end; j++) {
      const p = queue[j], x = p % stride - 1, y = Math.floor(p / stride) - 1;
      for (const d of offsets) {
        if (!mask[p+d]) continue;
        mask[p+d] = 0;
        queue[end++] = p+d;
      }
      left = Math.min(left, x);
      top = Math.min(top, y);
      right = Math.max(right, x);
      bottom = Math.max(bottom, y);
      const k = 4*(y*w+x);
      if (trim[k+3] < 200) continue;
      count++;
      if (liner[k+3] < 200) continue;
      let diff = 0;
      for (let c = 0; c < 3; c++) diff += Math.abs(trim[k+c] - liner[k+c]);
      if (diff > 54) continue;
      matched++;
      indices?.push(k/4);
      for (let c = 0; c < 3; c++) {
        const v = trim[k+c];
        sum[c] += v;
        squares += v*v;
        residual += (v-liner[k+c])**2;
      }
    }
    if (end < 32 || matched < 24 || matched < count*.8) continue;
    // A shared flat color provides no evidence of copied linework.
    const variance = squares - sum.reduce((s, v) => s + v*v, 0) / matched;
    if (variance > 3*matched*12**2 && residual < variance/2) {
      copies.push({bbox: [left, top, right, bottom], matched, count,
        ...(indices && {trimLocalIndices: indices.sort((a,b) => a-b)})});
    }
  }
  return copies;
}

export function checkSleeveTrim(model, decode, compare, collect) {
  const hits = [];
  const drawn = l => !l.hidden && (l.opacity ?? 1) > 0;
  for (const [index, trim] of model.layers.entries()) {
    if (!drawn(trim) || !trim.limbSide || !trim.name?.startsWith('accessory_')) continue;
    const sleeve = model.layers.slice(0, index).reverse().find(l => drawn(l) &&
      (l.limbSide == null || l.limbSide === trim.limbSide) && l.name?.startsWith('sleeve_outer_') &&
      l.x < trim.x+trim.w && trim.x < l.x+l.w && l.y < trim.y+trim.h && trim.y < l.y+l.h);
    if (!sleeve) continue;
    const marks = compare(decode(trim, trim), decode(sleeve, trim), trim.w, trim.h, collect);
    if (marks.length) hits.push({trim: trim.name, sleeve: sleeve.name,
      trimBox: [trim.x, trim.y, trim.w, trim.h], marks});
  }
  return hits;
}

export function copiedOverlap(front, under, w, h, minArea = 400) {
  const n = w * h;
  const match = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    const k = 4 * p;
    if (front[k + 3] >= 200 && under[k + 3] >= 200 &&
        Math.abs(front[k] - under[k]) + Math.abs(front[k + 1] - under[k + 1]) + Math.abs(front[k + 2] - under[k + 2]) <= 48) {
      match[p] = 1;
    }
  }
  const seen = new Uint8Array(n);
  const queue = new Int32Array(n);
  const hits = [];
  for (let i = 0; i < n; i++) {
    if (!match[i] || seen[i]) continue;
    let head = 0, tail = 0;
    queue[tail++] = i;
    seen[i] = 1;
    let left = w, top = h, right = 0, bottom = 0, residual = 0, squares = 0;
    const sum = [0, 0, 0];
    while (head < tail) {
      const p = queue[head++];
      const x = p % w, y = (p / w) | 0;
      if (x < left) left = x;
      if (x > right) right = x;
      if (y < top) top = y;
      if (y > bottom) bottom = y;
      const k = 4 * p;
      for (let c = 0; c < 3; c++) {
        const v = front[k + c];
        sum[c] += v;
        squares += v * v;
        residual += (v - under[k + c]) ** 2;
      }
      if (x > 0 && match[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; queue[tail++] = p - 1; }
      if (x + 1 < w && match[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; queue[tail++] = p + 1; }
      if (y > 0 && match[p - w] && !seen[p - w]) { seen[p - w] = 1; queue[tail++] = p - w; }
      if (y + 1 < h && match[p + w] && !seen[p + w]) { seen[p + w] = 1; queue[tail++] = p + w; }
    }
    if (tail < minArea) continue;
    const variance = squares - (sum[0] ** 2 + sum[1] ** 2 + sum[2] ** 2) / tail;
    if (variance > 3 * tail * 14 ** 2 && residual < variance * 0.35) {
      hits.push({
        area: tail,
        bbox: [left, top, right, bottom],
        std: +Math.sqrt(variance / (3 * tail)).toFixed(1),
        rms: +Math.sqrt(residual / (3 * tail)).toFixed(1),
      });
    }
  }
  return hits.sort((a, b) => b.area - a.area);
}

export function checkSleeveGarmentDup(model, decode, compare = copiedOverlap, minArea = 400) {
  const hits = [];
  const drawn = l => !l.hidden && (l.opacity ?? 1) > 0;
  for (const [index, sleeve] of model.layers.entries()) {
    if (!drawn(sleeve) || !sleeve.name?.startsWith('sleeve_outer_')) continue;
    for (let j = 0; j < model.layers.length; j++) {
      const under = model.layers[j];
      if (j >= index && under.name !== "outerwear_front_plackets") continue;
      if (!drawn(under) || !/^(outerwear_back|outerwear_front_plackets|topwear_base|topwear_front_detail)$/.test(under.name ?? '')) continue;
      const x = Math.max(sleeve.x, under.x), y = Math.max(sleeve.y, under.y);
      const x1 = Math.min(sleeve.x + sleeve.w, under.x + under.w);
      const y1 = Math.min(sleeve.y + sleeve.h, under.y + under.h);
      if (x1 - x < 16 || y1 - y < 16) continue;
      const box = { x, y, w: x1 - x, h: y1 - y };
      const regions = compare(decode(sleeve, box), decode(under, box), box.w, box.h, minArea);
      if (regions.length) {
        hits.push({
          sleeve: sleeve.name,
          under: under.name,
          overlapBox: [x, y, box.w, box.h],
          regions: regions.slice(0, 3),
        });
      }
    }
  }
  return hits;
}
