// All distances are in model pixels, independent of the display DPR.
export function matte(l) {
  const c = document.createElement('canvas');
  c.width = l.w;
  c.height = l.h;
  const ctx = c.getContext('2d');
  ctx.drawImage(l.img, 0, 0);
  const data = ctx.getImageData(0, 0, l.w, l.h).data;
  return (x, y) => {
    x = Math.floor(x - l.x);
    y = Math.floor(y - l.y);
    return x < 0 || y < 0 || x >= l.w || y >= l.h ? 0 : data[(x + y * l.w) * 4 + 3];
  };
}

export function jawSteps(l, alpha) {
  const steps = [];
  let last = null;
  for (let x = l.x + Math.ceil(l.w * 0.15); x < l.x + l.w * 0.85; x++) {
    let y = l.y + l.h - 1;
    while (y >= l.y && alpha(x, y) < 128) y--;
    if (last !== null && Math.abs(y - last) > Math.max(4, l.h * 0.01)) steps.push({ x, y, jump: Math.abs(y - last) });
    last = y;
  }
  return steps;
}

// Axis-aligned reentrant corners at the opaque core. A curved void or a
// free end has no pair of perpendicular, sustained inward steps.
export function squareNotch(l, alpha, faceH) {
  const n = Math.max(8, Math.round(0.065 * faceH));
  const solid = (x, y) => alpha(x, y) > 223;
  for (let y = l.y + n; y < l.y + l.h - n; y++) {
    for (let x = l.x + n; x < l.x + l.w - n; x++) {
      if (solid(x, y)) continue;
      const dx = solid(x - 1, y) ? 1 : solid(x + 1, y) ? -1 : 0;
      if (!dx) continue;
      const dy = solid(x, y - 1) ? 1 : solid(x, y + 1) ? -1 : 0;
      if (!dy) continue;
      let hits = 0;
      for (let k = 1; k <= n; k++) {
        const u = x + k * dx,
          v = y + k * dy;
        if (
          solid(u, y - dy) &&
          !solid(u, y + dy) &&
          solid(x - dx * Math.ceil(n / 4), v) &&
          !solid(x + dx, v) &&
          alpha(u, v) < 180
        )
          hits++;
      }
      if (hits >= n * 0.8) return { x, y, n, hits };
    }
  }
  return null;
}

// Scan the bare lock where it crosses the neck. Integrating the soft
// edge recovers fractional heights so a rasterised arc is not a flat cut.
export function napeCut(l, alpha, skin, hx, chin, faceH) {
  const run = [];
  const low = Math.min(l.y + l.h - 1, Math.floor(chin + faceH * 0.55));
  const high = Math.max(l.y, Math.floor(chin - faceH * 0.18));
  for (let x = Math.ceil(hx - faceH * 0.36); x <= hx + faceH * 0.36; x++) {
    let y = low;
    while (y >= high && alpha(x, y) < 128) y--;
    if (y < high || alpha(x, y + 1) >= 128 || skin(x, y) < 200 || alpha(x, y - 5) < 200) {
      run.length = 0;
      continue;
    }
    let h = y - 3;
    for (let i = -3; i <= 3; i++) h += alpha(x, y + i) / 255;
    run.push(h);
    if (run.length > 32) run.shift();
    for (const n of [16, 32]) {
      if (run.length < n) continue;
      const line = run.slice(-n);
      const center = (n - 1) / 2;
      const mean = line.reduce((a, b) => a + b) / n;
      const slope = line.reduce((a, b, i) => a + (i - center) * b, 0) / (n * (n * n - 1) / 12);
      const rms = Math.sqrt(line.reduce((a, b, i) => a + (b - mean - slope * (i - center)) ** 2, 0) / n);
      // A shallow bend can appear straight for 16 columns. Require subpixel
      // precision there, or a sustained ramp across twice the distance.
      const exact = rms < 1.5 / 255 || (line.every(Number.isInteger) && rms < 0.31);
      if (exact || (n === 32 && rms < 0.12 && Math.abs(slope) > 0.1))
        return { x: x - n / 2, y: Math.round(mean), slope, rms, columns: n };
    }
  }
  return null;
}

// In the owner pass red and green stand for the two contacting surfaces.
// Only count bounded gaps, not the outside silhouette or a hole in one owner.
export function contactGap(black, white, w, h, radius, vertical = false) {
  const span = vertical ? h : w,
    lines = vertical ? w : h;
  const at = (x, y) => 4 * (vertical ? x * w + y : y * w + x);
  let samples = 0,
    longest = 0,
    run = 0,
    peak = 0,
    area = 0;
  for (let y = 0; y < lines; y++) {
    let last = -1,
      owner = 0,
      width = 0,
      worst = 0;
    for (let x = 0; x < span; x++) {
      const i = at(x, y);
      const bg = white[i + 2] - black[i + 2];
      if (black[i + 2] > 64) {
        owner = width = 0;
        continue;
      }
      if (bg > 170) {
        width++;
        continue;
      }
      const next = black[i] > 180 ? 1 : black[i + 1] > 180 ? 2 : 0;
      if (!next) continue;
      if (owner && next !== owner && x - last <= radius) {
        samples++;
        worst = Math.max(worst, width);
      }
      owner = next;
      last = x;
      width = 0;
    }
    peak = Math.max(peak, worst);
    area += worst;
    run = worst >= 2 ? run + 1 : 0;
    longest = Math.max(longest, run);
  }
  return { samples, longest, peak, area };
}

export function rigidPanel({ L }) {
  if (L.rigidity !== 'rigid') return false;
  return L.path === '上半身/リボン' ||
    (L.path === '上半身' && (!!L.bustTarget || /^(topwear_|outerwear_front|上衣|外套前襟)/.test(L.name)));
}

export function motionContacts(parts, bodyT, grip, alpha = matte) {
  const jobs = [];
  const rows = [];
  const find = name => parts.find(p => p.L.name === name);
  function pair(part, peer, fixed, points) {
    const row = { owner: part.owner, layer: part.L.name, parent: peer?.L.name ?? 'body', fixed, samples: points.length, slip: 0 };
    rows.push(row);
    jobs.push({ row, a: part.deform, b: peer?.deform ?? bodyT, points });
  }
  for (const part of parts) {
    const { L, owner } = part;
    const frame = L.ir?.attach?.frame;
    const prop = owner === 'prop' || frame === 'prop' || L.path === 'held';
    const bound = frame === 'arm_l' || frame === 'arm_r';
    const arm = L.path === '上半身' && (
      ((owner === 'arm_l' || owner === 'arm_r') && L.rigidity === 'rigid') ||
      (bound && L.ir.attach.edges?.some(e => e.kind === 'fixed'))
    );
    if (!prop && !arm && owner !== 'neck') continue;
    const ink = alpha(L);
    const overlap = peer => {
      const at = alpha(peer.L);
      const pts = [];
      for (let y = L.y; y < L.y + L.h; y += 2)
        for (let x = L.x; x < L.x + L.w; x += 2)
          if (ink(x, y) >= 128 && at(x, y) >= 128) pts.push([x, y]);
      return pts;
    };
    if (prop) {
      pair(part, null, true, grip && owner === 'prop' ? [grip] : []);
      const back = find('held_back');
      if (back && part !== back) {
        const pts = overlap(back);
        pair(part, back, true, pts.length ? pts : [[L.x, L.y], [L.x + L.w, L.y + L.h]]);
      }
    } else if (arm) {
      const peers = parts.filter(p => p !== part && p.owner === owner && (p.L.path === '上半身/腕' || p.L.name.startsWith('sleeve_outer')));
      const targets = bound && L.ir.attach.parent ? peers.filter(p => p.L.name === L.ir.attach.parent) : peers;
      const options = targets.map(p => [p, overlap(p)]).sort((a, b) => b[1].length - a[1].length);
      const [peer, pts] = options[0] ?? [null, []];
      pair(part, peer, true, bound && frame !== owner ? [] : pts);
    } else {
      for (const peer of parts.filter(p => p.L.name === '首' || p.L.bustTarget)) {
        const pts = overlap(peer);
        if (pts.length) pair(part, peer, false, pts);
      }
    }
  }
  const u = [0, 0], v = [0, 0];
  function measure(frame) {
    for (const { row, a, b, points } of jobs) {
      for (const [x, y] of points) {
        a(x, y, u);
        b(x, y, v);
        const e = Math.hypot(u[0] - v[0], u[1] - v[1]);
        if (e > row.slip || !Number.isFinite(e)) Object.assign(row, { slip: e, frame, x, y });
      }
    }
  }
  return { rows, measure };
}

export function failures(m) {
  const errors = [];
  for (const key of ['yaw', 'roll', 'brow', 'blink', 'swing', 'pointer', 'face', 'hair']) {
    if (!(Number.isFinite(m[key]) && m[key] > 0.01)) errors.push('inactive:' + key);
  }
  if (!(m.drawError <= 0.1)) errors.push('offscreen brow mismatch');
  if (
    m.shoulderSamples !== 64 ||
    !(m.lampDelta > 0) ||
    m.sweeps !== 387 ||
    m.samples !== 122 ||
    !['jaw', 'sleeve-1', 'sleeve1'].every(n => m.bands.some(b => b.name === n))
  )
    errors.push('incomplete sampling');
  if (m.notch) errors.push('rear hair notch');
  if (m.napeCut) errors.push('straight nape cut');
  if (m.exposedSpur) errors.push('exposed panel spur');
  if (m.jaw.length >= 3) errors.push('jaw discontinuities');
  if (m.rigid && (!(m.anchors > 0) || !(m.slip <= 0.5))) errors.push('rigid panel slip');
  for (const c of m.contacts ?? []) {
    if (c.fixed && (!(c.samples > 0) || !Number.isFinite(c.slip) || c.slip > 0.5))
      errors.push('attachment slip:' + c.layer + '/' + c.parent);
  }
  for (const band of m.bands) {
    if (!(band.samples > 0) || (band.name !== 'nape' && !(band.contacts > 0))) errors.push('no samples:' + band.name);
    // A cuff that is open at rest is not a newly torn seam.
    const opening = band.name.startsWith('sleeve') ? band.rest : 0;
    if (band.longest - opening >= Math.max(5, m.faceH * 0.03)) errors.push('owner gap:' + band.name);
  }
  return errors;
}

export function requiredLayers(layers) {
  const visible = layers.filter(l => !l.hidden && l.w > 1 && l.h > 1);
  const names = new Set(visible.map(l => l.name));
  const missing = ['輪郭ベース', '首', '眉R', '眉L', '前髪', '白目R', '白目L', '上まつ毛R', '上まつ毛L'].filter(
    n => !names.has(n),
  );
  if (!visible.some(l => l.path === '後ろ髪' && l.name !== '後頭部')) missing.push('rear hair');
  if (!names.has('topwear_base') && !names.has('上衣')) missing.push('torso');
  for (const stem of ['sleeve_outer_viewer_', 'forearm_hand_viewer_']) {
    if (names.has(stem + 'left') !== names.has(stem + 'right')) missing.push(stem + 'pair');
  }
  return missing;
}

export const lightIsolated = (front, exposed) => Number.isFinite(front.peak) && front.peak > 0 && exposed.peak === 0;
export const paintIsolated = (response, added, alpha, premul) =>
  response > 0 && added === 0 && alpha === 0 && premul === 0;

export function hasPaint(l, alpha) {
  for (let y = l.y; y < l.y + l.h; y++) for (let x = l.x; x < l.x + l.w; x++) if (alpha(x, y) > 32) return true;
  return false;
}

// A single input cannot reveal a missing optional layer. A prior bundle
// supplies that inventory including repeated names and rigid attachments.
export function lostLayers(before, after) {
  const inventory = after.filter(l => !l.hidden);
  const missing = [];
  for (const layer of before.filter(l => !l.hidden)) {
    const index = inventory.findIndex(
      l => l.name === layer.name && (layer.rigidity !== 'rigid' || l.rigidity === 'rigid'),
    );
    if (index === -1) missing.push(layer.name);
    else inventory.splice(index, 1);
  }
  return missing;
}

// A lapel alone is not a defect. Look for a narrow inward point with
// skin immediately above and below it but no skin behind the point.
export function shoulderSpur(panel, skin, hx, chin, f, side) {
  const r = Math.max(4, Math.round(f * 0.04));
  for (let y = Math.round(chin); y < chin + f * 0.52; y++) {
    for (let d = r; d < f * 0.65; d++) {
      const x = Math.round(hx) + side * d;
      if (panel(x, y) < 192) continue;
      const u = x + side * r;
      if (
        skin(x - side * 3, y) > 180 &&
        skin(u, y) < 64 &&
        panel(u, y) > 192 &&
        [-r, r].every((dy) => skin(u, y + dy) > 180 && panel(u, y + dy) < 64)
      )
        return { x, y, r, side };
      break;
    }
  }
  return null;
}

export function normalDelta(a, b, mask) {
  let peak = 0,
    changed = 0,
    samples = 0;
  for (let i = 0; i < a.length; i += 4) {
    if (Math.min(a[i + 3], b[i + 3], mask[i + 3]) < 250) continue;
    samples++;
    const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]));
    if (d > 1) changed++;
    peak = Math.max(peak, d);
  }
  return { peak, changed, samples };
}
