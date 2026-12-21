import { clamp, lerp, sstep } from './head3d_k2d.js';

const poses = ['smile', 'curious', 'shy', 'wink', 'sigh'];
const aliases = new Map(Object.entries({
  amused: 'smile', surprised: 'curious', teasing: 'wink',
  curious_tilt: 'curious', serene_sigh: 'sigh', glance_return: 'wink',
  pat: 'smile', cheek: 'shy', shoulder: 'curious',
}));

export function expressionName(mood, acting) {
  const key = mood ?? acting?.activeReaction ?? acting?.mood ?? acting?.activeBeat;
  return poses.includes(key) ? key : aliases.get(key) || null;
}

export function validGuide(guide) {
  const curve = a => Array.isArray(a) && a.length === 5 && a.every(Number.isFinite);
  const scalars = ['brow', 'angle', 'bend', 'gazeX', 'gazeY', 'blush', 'width', 'open', 'form', 'funnel', 'curvature'];
  return curve(guide?.closed) && ['x', 'y', 'w', 'h'].every(k => Number.isFinite(guide.cheek?.[k]))
    && poses.every(name => {
      const p = guide.poses?.[name];
      return scalars.every(k => Number.isFinite(p?.[k]))
        && ['upperR', 'lowerR', 'upperL', 'lowerL', 'lip'].every(k => curve(p[k]));
    });
}

export function fitsModel(guide, model) {
  const f = model?.layers?.find(l => l.name === '輪郭ベース' || l.path === '頭/顔/輪郭');
  if (!f || !(f.w > 0 && f.h > 0)) return false;
  for (const e of [model?.curves?.eyeR, model?.curves?.eyeL]) {
    const n = e?.U?.length;
    if (!n || e.L?.length !== n) return false;
    const h = Math.max(...e.L) - Math.min(...e.U);
    if (!(h > 0)) return false;
    for (let i = 0; i < 5; i++) {
      const k = Math.round(i * (n - 1) / 4);
      const ref = e.C?.length === n ? e.C[k] : lerp(e.U[k], e.L[k], 0.72);
      if (Math.abs(guide.closed[i] - ref) > 0.75 * h) return false;
    }
  }
  const { x, y, w, h } = guide.cheek;
  const ox = Math.min(x + w, f.x + f.w) - Math.max(x, f.x);
  const oy = Math.min(y + h, f.y + f.h) - Math.max(y, f.y);
  return w > 0 && h > 0 && ox > 0.5 * w && oy > 0.5 * h
    && Math.abs(x + w / 2 - f.x - f.w / 2) <= 0.35 * f.w
    && y + h / 2 >= f.y && y + h / 2 <= f.y + f.h
    && w <= 1.5 * f.w && h <= 0.6 * f.h;
}

export async function loadExpressionGuide(url, model, signal) {
  if (!url) return null;
  try {
    const res = await fetch(url, { signal });
    if (!res.ok) throw new Error('Missing expression guide');
    const guide = await res.json();
    if (guide.model !== model.name || !model.paintedBlink || !model.p2lMouth || !validGuide(guide)) return null;
    if (!fitsModel(guide, model)) {
      console.warn('Skipping mismatched expression guide coordinates', url);
      return null;
    }
    const image = new URL(res.url);
    image.pathname = image.pathname.replace(/\.json$/, '.png');
    const texture = await fetch(image, { signal });
    if (!texture.ok) throw new Error('Missing cheek texture');
    const img = await createImageBitmap(await texture.blob());
    if (img.width !== guide.cheek.w || img.height !== guide.cheek.h) {
      img.close();
      return null;
    }
    const layer = { ...guide.cheek, img, name: '染頬', path: '表情差分/染頬', opacity: 1, blend: 'normal' };
    return { guide, layer };
  } catch (err) {
    if (signal?.aborted) return null;
    console.warn('Skipping optional expression guide', err);
    return null;
  }
}

// Sample the five painted landmarks across each lid at its native mesh resolution.
function sample(values, u) {
  const x = 4 * u, i = Math.min(3, Math.floor(x)), t = x - i;
  const a = values[i], b = values[i + 1];
  const m = (b - values[Math.max(0, i - 1)]) / 2, n = (values[Math.min(4, i + 2)] - a) / 2;
  return a + t * (m + t * (3 * (b - a) - 2 * m - n + t * (2 * (a - b) + m + n)));
}

export function createPaintedExpression(guide, eyes) {
  const shapes = poses.map(name => guide.poses[name]);
  const weights = new Float64Array(poses.length), from = weights.slice();
  const left = eyes.L, right = eyes.R;
  const lids = [right, left].map(e => {
    const curve = values => Float64Array.from(e.U, (_, i) => sample(values, i / (e.n - 1)));
    const upper = shapes.map(p => curve(p['upper' + e.key]));
    const lower = shapes.map(p => curve(p['lower' + e.key]));
    const closed = curve(guide.closed);
    const arch = Float64Array.from(e.U, (_, i) => {
      const u = i / (e.n - 1), arc = Math.sin(Math.PI * u) ** 1.04;
      return -e.H * (0.048 + 0.485 * arc + 0.148 * (1 - sstep(0, 0.58, u)) + 0.061 * arc * (1 - 2 * u));
    });
    e.upperShift = new Float64Array(e.n);
    e.lowerShift = new Float64Array(e.n);
    e.squintShift = new Float64Array(e.n);
    e.closedShift = new Float64Array(e.n);
    return { e, upper, lower, closed, arch };
  });

  let name, event, elapsed, ready, pending, guarded, clock, wink, weight, squint;
  let speech, width, amplitude, curvature;
  const lip = new Float64Array(5);
  function reset() {
    name = clock = event = null;
    pending = guarded = false;
    elapsed = ready = weight = wink = squint = 0;
    weights.fill(0);
    from.fill(0);
  }
  reset();

  function advance(dt, target, open, id) {
    if (target !== name) {
      name = target;
      from.set(weights);
      elapsed = ready = 0;
      pending = name === 'wink';
    }
    elapsed += dt;
    const t = sstep(0, 0.39, elapsed);
    weight = 0;
    for (let i = 0; i < poses.length; i++) {
      weights[i] = lerp(from[i], +(poses[i] === name), t);
      weight += weights[i];
    }

    // A blink already in flight finishes first. Once claimed, keep both lids
    // under our control until any overlapping two-eye blink has also finished.
    if (name === 'wink' && id !== event && !guarded) pending = true;
    event = id;
    ready = open ? ready + dt : 0;
    if (pending && ready >= 0.055 && !guarded) {
      pending = false;
      guarded = true;
      clock = 0;
    }
    wink = 0;
    if (guarded) {
      clock += dt;
      wink = sstep(0.18, 0.315, clock) * (1 - sstep(0.405, 0.59, clock));
      if (clock >= 0.68 && open) guarded = false;
    }
  }

  function updateLids(gain) {
    for (const { e, upper, lower, closed, arch } of lids) {
      for (let i = 0; i < e.n; i++) {
        let du = 0, dl = 0;
        for (let j = 0; j < weights.length; j++) {
          du += weights[j] * upper[j][i];
          dl += weights[j] * lower[j][i];
        }
        const dc = clamp(closed[i] - e.Cc[i], -0.5 * e.H, 0.5 * e.H);
        let shift = 0.19 * weights[0] * dc;
        e.squintShift[i] = 0;
        if (e === right && wink > 0) {
          shift = lerp(0.69 * dc, arch[i], sstep(0, 0.24, wink));
          const lift = -e.H * 0.24 * Math.sin(Math.PI * i / (e.n - 1)) * squint;
          const goal = e.Cc[i] + arch[i] - e.L[i] - e.H * 0.018;
          e.squintShift[i] = lerp(lift, Math.min(lift, goal), sstep(0.13, 0.95, wink));
        }
        e.upperShift[i] = gain * du;
        e.lowerShift[i] = gain * dl;
        e.closedShift[i] = gain * shift;
      }
    }
  }

  function step(dt, cue, acting, face, rest, params) {
    const gain = clamp(cue?.weight ?? 1, 0, 1);
    if (!gain) { reset(); return null; }
    advance(dt, expressionName(cue?.mood, acting), Math.min(face.eyeR, face.eyeL) > 0.89 * rest, cue?.event);
    const w = weight * gain;
    if (!w) return null;
    const value = key => shapes.reduce((s, p, i) => s + weights[i] * p[key], 0) / weight;
    if (guarded) {
      face.eyeL = Math.max(face.eyeL, rest * 0.98);
      face.eyeR = Math.max(face.eyeR, rest * 0.98);
    }
    wink *= w;
    squint = sstep(0, 0.9, wink);
    face.eyeR *= 1 - wink;
    face.eyeSmile *= 1 - 0.68 * w;
    face.cheek *= 1 - 0.77 * w;
    face.browY = lerp(face.browY, value('brow'), w * 0.86);
    face.browAngle = lerp(face.browAngle, value('angle'), w * 0.89);
    face.browForm = lerp(face.browForm, value('bend'), w * 0.84);
    face.gazeX = clamp(face.gazeX + w * value('gazeX'), -1, 1);
    face.gazeY = clamp(face.gazeY + w * value('gazeY'), -1, 1);
    updateLids(gain);
    speech = cue?.speech ? 1 : 0;
    const open = params.ParamMouthOpenY ?? face.mouthOpen;
    amplitude = sstep(0.08, 0.85, open);
    curvature = value('curvature');
    width = lerp(value('width'), 1, 0.65 * speech) - 0.11 * speech * amplitude;
    for (let i = 0; i < lip.length; i++) lip[i] = shapes.reduce((s, p, j) => s + weights[j] * p.lip[i], 0);
    const mouth = {
      ParamMouthOpenY: lerp(open, value('open'), w * (1 - speech)),
      ParamMouthForm: lerp(params.ParamMouthForm ?? face.mouthForm, value('form'), w * (1 - 0.41 * speech)),
      ParamMouthFunnel: lerp(params.ParamMouthFunnel || 0, value('funnel'), w * (1 - speech)),
    };
    return { name, weight: w, gain, wink, guarded, mouth, blush: w * value('blush') };
  }

  function lipPoint(x, y, cx, cy, halfWidth, state, out) {
    const v = 2 + 2 * clamp((x - cx) / halfWidth, -1, 1), i = Math.min(3, Math.floor(v));
    out[0] = cx + (x - cx) * lerp(1, width, state.weight);
    out[1] = lerp(y, cy, state.weight * 0.315 * amplitude * speech)
      + state.gain * curvature * (lerp(lip[i], lip[i + 1], v - i) + weight * (v - 2) ** 2) * (1 - 0.6 * speech);
  }

  function cheekLift(x, y) {
    const e = right;
    const dx = (x - e.cx + 0.1 * e.visW) / (0.8 * e.visW), dy = (y - e.cy - 1.16 * e.H) / (1.18 * e.H);
    return -e.H * 0.095 * squint * Math.max(0, 1 - dx * dx - dy * dy) ** 2;
  }

  return { step, reset, lipPoint, cheekLift, lashTip: x =>
    -right.H * 0.133 * sstep(-0.09, 0.17, (right.xa - x) / right.visW) * squint };
}
