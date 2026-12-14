import { runtimeIR } from './layer_ir.js?v=10.3.16';
import { bindSleeveTrim, garmentMotion, sleeveFreedom } from './cloth.js?v=10.3.16';
import { ornamentVolume, mountOrnament } from './ornament_volume.js';
import { createWebGPURenderer, resolveMedium, MEDIUM } from './webgpu_renderer.js?v=10.3.16';
import { clamp, lerp, sstep, TAU, smoother, createHead3D } from './head3d_k2d.js?v=10.0.50';
import { createHairInertiaPhysics } from './hair_inertia_k2d.js?v=10.3.14';
import { createLimbPhysics, hemFreedom, isLegLayer, isPlantedLeg, legTransform } from './limb_physics_k2d.js?v=10.3.16';
import { createActingDirector } from './acting_director.js?v=10.3.3';
import { createPaintedExpression, loadExpressionGuide } from './painted_expression.js';
import { setupKeyShapes } from './keyshape_k2d.js';

const PARAMS = [
  { key: 'yaw', min: -30, max: 30, def: 0, k: 9 },
  { key: 'pitch', min: -25, max: 25, def: 0, k: 9 },
  { key: 'roll', min: -45, max: 45, def: 0, k: 9 },
  { key: 'bodyX', min: -1, max: 1, def: 0, k: 5 },
  { key: 'bodyY', min: -1, max: 1, def: 0, k: 7 },
  { key: 'bodyZ', min: -1, max: 1, def: 0, k: 6 },
  { key: 'bodyLean', min: -1, max: 1, def: 0, k: 5 },
  { key: 'eyeR', min: 0, max: 1.2, def: 1, k: 45 },
  { key: 'eyeL', min: 0, max: 1.2, def: 1, k: 45 },
  { key: 'eyeSmile', min: 0, max: 1, def: 0, k: 18 },
  { key: 'gazeX', min: -1, max: 1, def: 0, k: 24 },
  { key: 'gazeY', min: -1, max: 1, def: 0, k: 24 },
  { key: 'browY', min: -1, max: 1, def: 0, k: 16 },
  { key: 'browAngle', min: -1, max: 1, def: 0, k: 16 },
  { key: 'browShow', min: 0, max: 1, def: 0, k: 12 },
  { key: 'eyeTilt', min: -1, max: 1, def: 0, k: 18 },
  { key: 'eyeJito', min: 0, max: 1, def: 0, k: 18 },
  { key: 'eyeShut', min: 0, max: 1, def: 0, k: 18 },
  { key: 'irisSize', min: -1, max: 1, def: 0, k: 18 },
  { key: 'cheek', min: 0, max: 1, def: 0, k: 10 },
  { key: 'browForm', min: -1, max: 1, def: 0, k: 16 },
  { key: 'mouthOpen', min: 0, max: 1, def: 0, k: 32 },
  { key: 'mouthForm', min: -1, max: 1, def: 0, k: 16 },
  { key: 'mouthWidth', min: 0.4, max: 1.3, def: 1, k: 20 },
  { key: 'mouthRound', min: 0, max: 1, def: 0, k: 22 },
  { key: 'mouthTeeth', min: 0, max: 1, def: 0, k: 22 },
  { key: 'mouthWave', min: 0, max: 1, def: 0, k: 14 },
  { key: 'mouthFang', min: 0, max: 1, def: 0, k: 14 },
  { key: 'mouthTongue', min: 0, max: 1, def: 0, k: 14 },
  { key: 'mouthY', min: -1, max: 1, def: 0, k: 22 },
  { key: 'mouthTop', min: -1, max: 1, def: 0, k: 22 },
  { key: 'mouthPoint', min: 0, max: 1, def: 0, k: 22 },
  { key: 'mouthLift', min: 0, max: 1, def: 0.15, k: 22 },
];

const TUNE_DEF = {
  yawMax: 28, upMax: 16, downMax: 28, rollMax: 25,
  depth: 0.9, sway: 1.8, inertia: 1.0, solid: 1,
  faceFit: 1, mouthFit: 1, mouthDownSize: 0, mouthPitchBend: 0,
  eyeFit: 1, headTilt: 1, faceDown: 0.85, turn: 1.0,
  strand: 1, fluff: 1, exprLive: 1, link: 1,
  browBounce: 1, bodyMove: 1, lash: 0.8,
};

const EYE_TUNE_DEF = { puru: 1, lens: 1, shimmer: 1, gazeBounce: 1 };

const EX_KEYS = [
  'eyeSmile', 'eyeNarrow', 'browY', 'browAngle', 'browShow',
  'mouthOpen', 'mouthForm', 'mouthWave', 'mouthTongue',
  'eyeTilt', 'eyeJito', 'eyeShut', 'irisSize', 'cheek', 'browForm',
];

const EX_DYN = {
  eyeSmile: { t: 0, f: 5, d: 0.9 },
  browShow: { t: 0, f: 5, d: 1 },
  mouthOpen: { t: 0.06, f: 4, d: 0.8 },
  browY: { t: 0.035, f: 4.2, d: 0.5 },
  browAngle: { t: 0.035, f: 4.2, d: 0.55 },
  mouthForm: { t: 0.09, f: 3.6, d: 0.5 },
};

const BASE_EXPR = {
  '通常': {},
  'にこ': { eyeSmile: 1, cheek: 0.35, browY: 0.15, mouth: { closed: 1 } },
  '笑顔': { eyeSmile: 1, eyeMul: 0, cheek: 0.5, browY: 0.3, browForm: 0.3, mouth: { laugh: 1 } },
  'わーい': { eyeMul: 1.15, browY: 0.55, cheek: 0.45, mouth: { tri: 1, laugh: 0.5 } },
  'にやり': { eyeMul: 0.68, eyeTilt: 0.35, browAngle: 0.35, browY: -0.15, cheek: 0.25, mouth: { smug: 1, closed: 0.3 } },
  'ウインク': { eyeMulR: 0, eyeSmile: 1, cheek: 0.4, browY: 0.2, mouth: { grin: 1, laugh: 0.5 } },
  '閉じ目': { eyeMul: 0, mouth: { closed: 1 } },
  'びっくり': { eyeMul: 1.2, irisSize: -0.55, browY: 0.8, mouth: { round: 1, o: 0.5 } },
  'ジト目': { eyeJito: 1, browY: -0.3, browAngle: 0.2, mouth: { pout: 1, closed: 0.3 } },
  '怒り': { eyeTilt: 1, browAngle: 1, browY: -0.45, browShow: 0.9, mouth: { he: 1 } },
  '困り': { eyeTilt: -1, browAngle: -0.9, browY: 0.1, cheek: 0.2, mouth: { wavy: 1, he: 0.4 } },
  '照れ': { diffs: ['赤面'], eyeSmile: 0.7, cheek: 0.75, browAngle: -0.3, mouth: { omega: 1, small: 0.3 } },
  '青ざめ': { diffs: ['青ざめ', '涙'], eyeTilt: -0.8, browAngle: -0.8, mouth: { wavy: 1, he: 0.5 } },
  'ぎゅっ': { eyeMul: 0, eyeShut: 1, browAngle: -0.5, browY: -0.2, mouth: { he: 1 } },
};

const FACE = [1, 0, 0, 0];
const EYE_R = [0, 1, 0, 0];
const EYE_L = [0, 0, 1, 0];
const MOUTH = [0, 0, 0, 1];
const NONE = [0, 0, 0, 0];
const ONE = () => 1;

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load ' + url));
    img.src = url;
  });
}

export function parseK2DBundle(rawBytes) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (bytes.length < 8 || bytes[0] !== 75 || bytes[1] !== 50 || bytes[2] !== 68 || bytes[3] !== 49) {
    throw new Error('Invalid K2D1 bundle header');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLen = dv.getUint32(4, true);
  if (!jsonLen || jsonLen > bytes.length - 8) throw new Error('Invalid K2D1 metadata length');
  const model = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + jsonLen)));
  const payloadBase = 8 + jsonLen;
  const payloadSize = bytes.length - payloadBase;
  if (!Array.isArray(model?.layers)) throw new Error('Missing K2D1 layers');
  for (const { off, len } of model.layers) {
    if (!Number.isSafeInteger(off) || !Number.isSafeInteger(len) || off < 0 || len <= 0 || len > payloadSize - off) {
      throw new Error('Invalid K2D1 texture range');
    }
  }
  if (model.surfaceVersion !== undefined) {
    if (model.surfaceVersion !== 1) throw new Error('Unsupported K2D surface version');
    const ranges = [];
    for (const layer of model.layers) {
      const { form, strand } = layer.surface ?? {};
      const hair = runtimeIR(layer, model.size?.[1] || 2048).domain === 'hair';
      if (!form || hair !== !!strand) throw new Error('Missing or mismatched K2D surface');
      for (const { off, len } of strand ? [layer, form, strand] : [layer, form]) {
        if (!Number.isSafeInteger(off) || !Number.isSafeInteger(len) || off < 0 || len <= 0 || len > payloadSize - off)
          throw new Error('Invalid K2D surface range');
        ranges.push([off, off + len]);
      }
    }
    ranges.sort((a,b) => a[0] - b[0]);
    if (ranges.some(([off], i) => i && off < ranges[i-1][1])) throw new Error('Overlapping K2D surface blocks');
  }
  return { model, bytes, payloadBase };
}

export function checkHairOrder(LAYERS, CHIN_Y, FACE_H) {
  const hairStratumViolations = [];
  const faceIdx = LAYERS.findIndex((L) => L.name === '輪郭ベース');
  let upperBodyMaxIdx = -1;
  for (let li = 0; li < LAYERS.length; li++) {
    const pth = LAYERS[li].path || '';
    if (pth.startsWith('上半身') || pth.startsWith('下装')) upperBodyMaxIdx = li;
  }
  const midHairIdx = LAYERS.findIndex((L) => L.path === '頭/中髪' || L.name === '中髪');
  const frontHairIdx = LAYERS.findIndex((L) => L.path === '頭/前髪');
  for (const L of LAYERS) {
    if (L.path === '頭/前髪' && L.y + L.h > CHIN_Y + 0.18 * FACE_H) {
      hairStratumViolations.push({
        name: L.name,
        reason: 'front_hair_below_chin_missing_mid_stratum',
        y1: L.y + L.h,
        chinLimit: +(CHIN_Y + 0.18 * FACE_H).toFixed(1),
      });
    }
  }
  if (midHairIdx >= 0) {
    if (!(upperBodyMaxIdx < midHairIdx && (faceIdx < 0 || midHairIdx < faceIdx) && (frontHairIdx < 0 || faceIdx < frontHairIdx))) {
      hairStratumViolations.push({
        name: LAYERS[midHairIdx].name,
        reason: 'mid_hair_zorder_broken',
        upperBodyMaxIdx,
        midHairIdx,
        faceIdx,
        frontHairIdx,
      });
    }
  }
  return hairStratumViolations;
}

export function inwardTravel(width, room, partnerTravel) {
  const narrow = 1 - sstep(36, 64, width);
  const minTravel = width * lerp(0.17, 0.20, narrow);
  return Math.min(width * 0.22, Math.max(minTravel, room * 0.62), partnerTravel * lerp(0.86, 0.95, narrow));
}

export function irisOffset(e, partner) {
  const inward = (e.key === 'R' && e.gx > 0) || (e.key === 'L' && e.gx < 0);
  const foreshort = inward ? clamp(partner.group.sx / Math.max(e.group.sx, 0.5), 0.55, 1.0) : 1.0;
  const dx = (e.gx < 0 ? e.gx * e.gxNeg : e.gx * e.gxPos) * foreshort;
  const dy = e.gy * (e.gy < 0 ? e.gyUp : e.gyDown);
  return [dx, dy];
}

// The painted iris often includes a pupil beneath the separate pupil sprite.
// Match both at the corneal apex, using the same Snell ratio and depth as irisUV.
export function irisLens(sinYaw, sinPitch, gazeX, gazeY, aperture) {
  const gate = sstep(0.22, 0.62, aperture);
  const x = clamp(1.32 * sinYaw + 0.32 * gazeX, -0.50, 0.50) * gate;
  const y = clamp(-1.20 * sinPitch + 0.25 * gazeY, -0.36, 0.36) * gate;
  const n2 = 1.38 ** 2;
  const scale = -0.44 / Math.sqrt(n2 + (n2 - 1) * (x*x + y*y));
  return { x, y, gate, pupilX: x * scale, pupilY: y * scale };
}

export function paintedScleraY(y, lid, close, u, height) {
  const inset = sstep(0.60, 1, Math.abs(u)) * height * 0.14;
  return lerp(y, Math.max(y, lid + inset), sstep(0, 0.20, close));
}

export function resolveMotionPath(layer, grip) {
  return grip && (layer.runtime?.attach?.frame === 'prop' || layer.name === 'held_object') ? 'held' : layer.path;
}

export function heldTransform(grip, body, bodyT) {
  const anchor = [0, 0];
  return (x, y, out) => {
    bodyT(grip[0], grip[1], anchor);
    const dx = x - grip[0], dy = y - grip[1];
    out[0] = anchor[0] + dx * body.cr - dy * body.sr;
    out[1] = anchor[1] + dx * body.sr + dy * body.cr;
  };
}

// Crossing arms can enclose a belt ornament in their bounding rectangle
// without touching its ink. Require positive support from the belt itself.
export function beltSupportsTrim(trim, belt, arms) {
  let count = 0, onBelt = 0, onArm = 0;
  for (let i = 3; i < trim.length; i += 4) {
    if (trim[i] < 128) continue;
    count++;
    if (belt[i] >= 128) onBelt++;
    if (arms[i] >= 128) onArm++;
  }
  return count > 0 && onBelt >= .75 * count && onArm < .1 * count;
}

export function isCollarAccessory(L, HX, R0, CHIN_Y, FACE_H, bust) {
  const { path, name: n } = L;
  return path === '上半身'
    && (/accessory|jewel|gem|pendant|necklace|choker|locket|brooch|collar/i.test(n) || /アクセ|首飾|宝石/.test(n))
    && (L.y + L.h * 0.5 >= CHIN_Y - 0.15 * FACE_H)
    && (L.y < (bust ? bust.chestCy + 0.30 * FACE_H : CHIN_Y + 2.5 * FACE_H))
    && (Math.abs((L.x + L.w * 0.5) - HX) < R0 * 1.6);
}

// Use the compositing order of the visible surfaces, including rig-specific
// overrides. Consecutive pieces of one surface must not shadow their seams.
export function shadowOrders(layers) {
  let previous, rank = 0;
  const ranks = layers.map(layer => {
    const { path, name } = layer;
    const group = layer.runtime?.fixedGroup || (/^(後ろ髪|頭\/前髪|頭\/中髪)$/.test(path) ? path
      : /^(hand_wrist_palm|hand_fingers)$/.test(name) ? 'hand'
      : /^(輪郭ベース|顎裏)$/.test(name) ? 'face'
      : layer);
    if (group !== previous) rank++;
    previous = group;
    return rank;
  });
  return ranks.map(value => value / rank);
}

export function isTorsoLayer(L) {
  return /^(首|上衣2?)$/.test(L.name);
}

export function isFrontDetailLayer(L, hasDedicatedBowLayer) {
  return L.path === '上半身/リボン'
    || (!hasDedicatedBowLayer && (/front_detail|ribbon|bow|tie|cravat/i.test(L.name || '') || /リボン|ネクタイ|蝶結/.test(L.name || '')));
}

export function flexibleBow(layer) {
  return layer.path === '上半身/リボン' && layer.rigidity !== 'rigid';
}

function garmentAlpha(layer) {
  const ctx = new OffscreenCanvas(layer.w, layer.h).getContext('2d');
  ctx.drawImage(layer.img, 0, 0);
  return ctx.getImageData(0, 0, layer.w, layer.h).data;
}

export function bindCloth(parts, waistY, bottom, faceHeight, pixels = garmentAlpha) {
  const trims = new Set();
  for (const p of parts) {
    const { L, mesh, owner } = p;
    if (L.hidden || !p.clothRole) continue;
    if (p.clothRole === 1) {
      p.freedom = new Float32Array(mesh.n);
      for (let i = 0; i < mesh.n; i++) {
        p.freedom[i] = hemFreedom(L, mesh.rest[2*i+1], waistY, bottom, faceHeight);
      }
    }
    if (p.clothRole !== 2 || (owner !== 'arm_l' && owner !== 'arm_r')) continue;
    const hand = parts.find(q => q.owner === owner && !q.L.hidden && q.L.name.startsWith('forearm_hand_'));
    if (hand) p.freedom = sleeveFreedom(mesh, L, hand.L, pixels, Math.max(1, Math.round(faceHeight * 0.015)));
    for (const q of parts) {
      const attach = q.ir?.attach;
      if (q.owner !== owner || attach?.frame !== owner || attach.parent !== L.name) continue;
      if (!attach.edges?.some(edge => edge.neighbor === L.name && edge.kind === 'fixed')) continue;
      q.deformMesh = bindSleeveTrim(q.mesh, p);
      trims.add(q);
    }
  }
  return trims.size ? parts.filter(p => !trims.has(p)).concat([...trims]) : parts;
}

// A fitted front and the cloth directly under it must share the skin's
// transform. Test painted overlap at load time, not just the crop bounds.
export function topwearMotion(layer, layers, torso, spring, pixels = garmentAlpha) {
  if (layer.rigidity === 'rigid') return torso;
  if (layer.path !== '上半身' || !/^(topwear_base|topwear_front_detail|上衣|上衣2)$/.test(layer.name)) return spring;
  for (const panel of layers) {
    if (panel.hidden || panel.path !== '上半身/リボン' || panel.rigidity !== 'rigid') continue;
    const x0 = Math.max(layer.x, panel.x), y0 = Math.max(layer.y, panel.y);
    const x1 = Math.min(layer.x + layer.w, panel.x + panel.w);
    const y1 = Math.min(layer.y + layer.h, panel.y + panel.h);
    if (x1 <= x0 || y1 <= y0) continue;
    const a = pixels(layer), b = pixels(panel);
    let contact = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y - layer.y) * layer.w + x - layer.x;
        const j = (y - panel.y) * panel.w + x - panel.x;
        if (a[i * 4 + 3] >= 128 && b[j * 4 + 3] >= 128 && ++contact >= 4) return torso;
      }
    }
  }
  return spring;
}

export function rigidPinGroup(layer, layers, pins) {
  if (layer.rigidity !== 'rigid' || layer.path !== '頭/ピン留め') return false;
  const pin = pins?.[layer.name];
  if (pin?.surf !== 'clumpFront' || !pin.follow || !Array.isArray(pin.anchor) ||
      pin.anchor.length !== 2 || !pin.anchor.every(Number.isFinite)) return false;
  return layers.every(other => {
    const peer = pins[other.name];
    return peer?.anchor?.[0] !== pin.anchor[0] || peer.anchor[1] !== pin.anchor[1] ||
      (peer.follow === pin.follow && peer.surf === pin.surf && other.rigidity === 'rigid' && other.path === layer.path);
  });
}

export function applyPose(input, target, current, immediate) {
  for (const { key, min, max } of PARAMS) {
    if (!Number.isFinite(input[key])) continue;
    target[key] = clamp(input[key], min, max);
    if (immediate) current[key] = target[key];
  }
}

function assignDrive(target, values) {
  for (const k of Object.keys(values)) {
    if (typeof values[k] === 'boolean' || Number.isFinite(values[k])) target[k] = values[k];
  }
}

export async function createK2DEngine(canvas, opts = {}) {
  const q = opts.query || new URLSearchParams(location.search);
  let modelName = (opts.modelName || q.get('model') || 'chiwa').replace(/[^A-Za-z0-9_\-]/g, '');
  let model = null;
  let bundle = null;
  if (opts.bundleBytes) {
    bundle = parseK2DBundle(opts.bundleBytes);
    model = bundle.model;
    if (model.name) modelName = model.name;
  } else if (opts.bundleUrl) {
    const resp = await fetch(opts.bundleUrl);
    if (!resp.ok) throw new Error('HTTP ' + resp.status + ' for ' + opts.bundleUrl);
    bundle = parseK2DBundle(await resp.arrayBuffer());
    model = bundle.model;
    if (model.name) modelName = model.name;
  } else {
    const modelDir = (opts.modelsRoot || 'models') + '/' + modelName;
    model = await (await fetch(modelDir + '/model.json')).json();
    bundle = { modelDir };
  }

  const LAYERS = model.layers;
  for (const layer of LAYERS) {
    layer.runtime = runtimeIR(layer, model.size?.[1] || 2048);
    layer.path = resolveMotionPath(layer, model.heldGrip);
    if (layer.runtime.authored) layer.rigidity = layer.runtime.rigidity >= 0.90 ? 'rigid' : undefined;
  }
  const beltSupport = new WeakMap();
  function mountedOnBelt(layer) {
    if (!layer.name.startsWith('accessory_')) return false;
    if (beltSupport.has(layer)) return beltSupport.get(layer);
    const belt = LAYERS.filter(l => !l.hidden && l.name === 'waist_belt');
    if (!belt.length) return false;
    const canvas = new OffscreenCanvas(layer.w, layer.h);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const pixels = layers => {
      ctx.clearRect(0, 0, layer.w, layer.h);
      for (const l of layers) ctx.drawImage(l.img, l.x - layer.x, l.y - layer.y);
      return ctx.getImageData(0, 0, layer.w, layer.h).data;
    };
    const arms = LAYERS.filter(l => !l.hidden && typeof l.limbSide === 'number');
    const supported = beltSupportsTrim(pixels([layer]), pixels(belt), pixels(arms));
    beltSupport.set(layer, supported);
    return supported;
  }
  const byName = Object.create(null);
  for (const L of LAYERS) byName[L.name] = L;

  const bitmaps = [];
  const [gpu, art] = await Promise.all([
    createWebGPURenderer(canvas),
    loadExpressionGuide(opts.expressionGuide, model, opts.signal),
    Promise.all(LAYERS.map(async (L) => {
      if (bundle.bytes) {
        const start = bundle.payloadBase + L.off;
        const slice = bundle.bytes.subarray(start, start + L.len);
        L.img = await createImageBitmap(new Blob([slice], { type: L.mime || 'image/webp' }));
        bitmaps.push(L.img);
        if (model.surfaceVersion === 1) {
          const decode = async ({ off, len }, scale) => {
            const pos = bundle.payloadBase + off;
            const blob = new Blob([bundle.bytes.subarray(pos, pos + len)], { type: 'image/webp' });
            const map = await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
            if (map.width !== Math.ceil(L.w / scale) || map.height !== Math.ceil(L.h / scale)) {
              map.close();
              throw new Error('K2D surface dimensions do not match layer');
            }
            bitmaps.push(map);
            return map;
          };
          L.form = await decode(L.surface.form, 4);
          if (L.surface.strand) L.strand = await decode(L.surface.strand, 1);
        }
      } else {
        L.img = await loadImage(bundle.modelDir + '/parts/' + L.src);
      }
    })),
  ]);

  if (art) {
    LAYERS.push(art.layer);
    bitmaps.push(art.layer.img);
  }

  function bakeClip(L, base) {
    if (!L || !base) return;
    const c = document.createElement('canvas');
    c.width = L.w; c.height = L.h;
    const x = c.getContext('2d');
    x.drawImage(L.img, 0, 0);
    x.globalCompositeOperation = 'destination-in';
    x.drawImage(base.img, base.x - L.x, base.y - L.y);
    L.img = c;
  }
  bakeClip(byName['カーディガン影R'], byName['シャツ']);
  bakeClip(byName['カーディガン影L'], byName['シャツ']);

  const target = {}, cur = {}, F = {};
  const P_OF = {};
  for (const p of PARAMS) {
    const def = model.params && typeof model.params[p.key] === 'number'
      ? clamp(model.params[p.key], p.min, p.max)
      : p.def;
    P_OF[p.key] = Object.assign({}, p, { def });
    target[p.key] = cur[p.key] = F[p.key] = def;
  }

  const tune = Object.assign({}, TUNE_DEF, model.tune || {});
  if (!model.headMorph && !q.has('fullHead')) {
    tune.yawMax = Math.min(tune.yawMax, 14);
    tune.upMax = Math.min(tune.upMax, 9);
    tune.downMax = Math.min(tune.downMax, 13);
    tune.rollMax = Math.min(tune.rollMax, 10);
  }
  if (q.has('inertia')) tune.inertia = +q.get('inertia');
  if (q.has('swayGain')) tune.sway = +q.get('swayGain');
  const eyeTune = Object.assign({}, EYE_TUNE_DEF, model.eyeTune || {});
  const user = { sway: 1, body: 1, puru: 1 };

  const EXPR = Object.assign({}, BASE_EXPR);
  if (model.expr) Object.assign(EXPR, model.expr);

  const ex = { eyeMul: 1, mouthWidth: 1, eyeMulR: 1, eyeMulL: 1 };
  for (const k of EX_KEYS) ex[k] = 0;
  const exV = {}, exFrom = {};
  const diffW = {};
  let exprName = '通常';
  let exprT0 = -1e9;
  let nowT = 0;

  const head = createHead3D(model, LAYERS, tune, q);
  const { HX, R0, S, PIV, BODY_BOTTOM, FACE_TOP, FACE_H, CHIN_Y, EYE_XZ, FIT_Z, MOUTH_ROUND, MOUTH_LEAD_FIT, SKIN, SHADE, SHELL, pose, body, surfMap, headPose, bodyT, dressHemT, makeGroup, earDeform, hairPose, clumpPose, updateHeadPose } = head;

  const phys = createHairInertiaPhysics(model, byName, head, tune, eyeTune, user, q);
  const { SWAY, CLUMP_DEF, PHYS, PHYS_BY_LAYER, swayByLayer, clumpPart, hairPart, physPart } = phys;

  const limbs = createLimbPhysics(model, LAYERS, byName, head, user);
  const { limbDrive, waistY, armDeform, wideSleeveDeform, lowerLimbDeform, applyTopwearSeamFollow } = limbs;

  const bust = (() => {
    const bc = model.bustCups;
    if (!bc || !Array.isArray(bc.r) || !Array.isArray(bc.l)) return null;
    const sc = ((model.size && model.size[0]) || 2048) / Math.max(256, bc.canvas || 2048);
    const mapCup = (c) => ({
      cx: c[0] * sc, cy: c[1] * sc,
      rx: Math.max(24 * S, c[2] * sc),
      ry: Math.max(24 * S, c[3] * sc),
    });
    return {
      r: mapCup(bc.r),
      l: mapCup(bc.l),
      shoulderY: (typeof bc.shoulderY === 'number' ? bc.shoulderY * sc : CHIN_Y + 0.18 * FACE_H),
      chestCy: (typeof bc.chestCy === 'number' ? bc.chestCy * sc : CHIN_Y + 0.52 * FACE_H),
      rx: 0, ry: 0, rvx: 0, rvy: 0,
      lx: 0, ly: 0, lvx: 0, lvy: 0,
      prevBounceY: 0, prevSway: 0, prevBreath: 0, prevYaw: 0, prevPitch: 0,
    };
  })();

  const hasDedicatedBowLayer = model.layers.some(l => l.path === '上半身/リボン');
  const bowPhys = {
    phiL: 0, vL: 0,
    phiR: 0, vR: 0,
    lift: 0, vLift: 0,
    prevRoll: 0, prevSway: 0, prevBreath: 0, prevYaw: 0,
  };
  const neckPend = { phi: 0, w: 0, prevSway: 0, prevRoll: 0 };

  function stepBow(dt, timeMs) {
    const totalDt = Math.min(Math.max(dt, 0), 0.12);
    if (totalDt <= 1e-6) return;
    const t = timeMs * 0.001;
    const active = user.body > 0.01 && (idle || limbDrive.active || Boolean(activeVoice && activeVoice.playing));
    const kOn = active ? user.body : 0;
    const dRoll = clamp((body.roll - bowPhys.prevRoll) / totalDt, -6, 6);
    const dSway = clamp((body.sway - bowPhys.prevSway) / totalDt, -160, 160);
    const dBreath = clamp((body.breath - bowPhys.prevBreath) / totalDt, -8, 8);
    const dYaw = clamp((F.yaw - bowPhys.prevYaw) / totalDt, -180, 180);
    bowPhys.prevRoll = body.roll;
    bowPhys.prevSway = body.sway;
    bowPhys.prevBreath = body.breath;
    bowPhys.prevYaw = F.yaw;
    const wVec = phys.getWind ? phys.getWind() : [0, 0];
    const wx = wVec[0] || 0;
    const wy = wVec[1] || 0;
    const windMag = idle ? clamp(Math.hypot(wx, wy) / 2.2, 0, 1) : 0;
    const breeze = windMag * kOn;
    const windL = breeze * (0.20 * Math.sin(t * 1.55 + 0.4) + 0.12 * Math.sin(t * 2.85 + 1.1)) + wx * 0.095 * kOn;
    const windR = breeze * (0.20 * Math.sin(t * 1.48 + 0.95) + 0.13 * Math.sin(t * 2.72 + 2.0)) + wx * 0.088 * kOn;
    const driveBase = (body.roll * 2.4 - dRoll * 0.38 - dSway * 0.0085 - dYaw * 0.0042 + (pose.sinY || 0) * 0.34) * kOn;
    const tgtL = clamp(driveBase + windL, -1.75, 1.75);
    const tgtR = clamp(driveBase * 0.94 + windR, -1.75, 1.75);
    const tgtLift = clamp((body.breath * 0.65 + dBreath * 0.24 + Math.abs(dSway) * 0.003 + Math.abs(wx) * 0.055 + Math.abs(windL) * 0.35) * kOn, -1.0, 1.5);
    const dNeckSway = clamp((body.sway - neckPend.prevSway) / totalDt, -160, 160);
    const dNeckRoll = clamp((body.roll - neckPend.prevRoll) / totalDt, -6, 6);
    neckPend.prevSway = body.sway;
    neckPend.prevRoll = body.roll;
    const neckTgt = clamp(((body.roll || 0) * 0.65 + (pose.neckSr || 0) * 0.35 - dNeckSway * 0.0038 - dNeckRoll * 0.16) * kOn, -0.85, 0.85);
    const nS = Math.max(1, Math.ceil(totalDt / 0.008)), hS = totalDt / nS;
    for (let i = 0; i < nS; i++) {
      bowPhys.vL += (108 * (tgtL - bowPhys.phiL) - 7.8 * bowPhys.vL) * hS;
      bowPhys.phiL += bowPhys.vL * hS;
      bowPhys.vR += (94 * (tgtR - bowPhys.phiR) - 7.2 * bowPhys.vR) * hS;
      bowPhys.phiR += bowPhys.vR * hS;
      bowPhys.vLift += (126 * (tgtLift - bowPhys.lift) - 9.4 * bowPhys.vLift) * hS;
      bowPhys.lift += bowPhys.vLift * hS;
      neckPend.w += (96 * (neckTgt - neckPend.phi) - 6.8 * neckPend.w) * hS;
      neckPend.phi += neckPend.w * hS;
    }
    bowPhys.phiL = clamp(bowPhys.phiL, -1.9, 1.9);
    bowPhys.phiR = clamp(bowPhys.phiR, -1.9, 1.9);
    bowPhys.lift = clamp(bowPhys.lift, -1.2, 1.6);
    neckPend.phi = clamp(neckPend.phi, -0.95, 0.95);
  }

  function stepBust(dt) {
    if (!bust) return;
    const totalDt = Math.min(Math.max(dt, 0), 0.12);
    if (totalDt <= 1e-6) return;
    const active = user.body > 0.01 && (idle || limbDrive.active);
    const kOn = active ? user.body : 0;
    const dBounce = (body.bounceY - bust.prevBounceY) / totalDt;
    const dSway = (body.sway - bust.prevSway) / totalDt;
    const dYaw = clamp((F.yaw - bust.prevYaw) / totalDt, -180, 180);
    const dPitch = clamp((F.pitch - bust.prevPitch) / totalDt, -160, 160);
    bust.prevBounceY = body.bounceY;
    bust.prevSway = body.sway;
    bust.prevBreath = body.breath;
    bust.prevYaw = F.yaw;
    bust.prevPitch = F.pitch;
    const isJ = limbDrive.active && limbDrive.isJelly;
    // Scale bust displacement by anatomical cup radius (not faceH/1056) so half-body 2048px rigs remain responsive.
    const cupScale = 0.5 * (bust.r.ry + bust.l.ry);
    const maxPx = clamp(cupScale * (isJ ? 0.24 : 0.16), isJ ? 11.0 : 7.5, isJ ? 26.0 : 18.0);
    const tapImpulse = limbDrive.active ? ((limbDrive.tapW || 0) * 0.10 + (limbDrive.patW || 0) * 0.06) * cupScale : 0;
    const breathY = -body.breath * cupScale * 0.048;
    const bounceDrive = clamp(dBounce * 0.085, -0.10 * cupScale, 0.10 * cupScale);
    const pitchDrive = clamp(-dPitch * 0.0020 * cupScale, -0.07 * cupScale, 0.07 * cupScale);
    const jellyY = isJ ? clamp(limbDrive.jellySqVel * 0.22 * cupScale, -0.18 * cupScale, 0.18 * cupScale) : 0;
    const rollDiffY = clamp(body.roll * cupScale * 0.16, -0.045 * cupScale, 0.045 * cupScale);
    const tgtYR = kOn * clamp(breathY + bounceDrive + pitchDrive + tapImpulse + jellyY + rollDiffY, -maxPx, maxPx);
    const tgtYL = kOn * clamp(breathY + bounceDrive + pitchDrive + tapImpulse + jellyY - rollDiffY, -maxPx, maxPx);
    const dragX = -clamp(dragAccX / 12000, -1, 1) * cupScale * 0.13;
    const yawLagX = clamp(-dYaw * 0.0032 * cupScale, -0.11 * cupScale, 0.11 * cupScale);
    const swayLagX = clamp(-dSway * 0.055, -0.09 * cupScale, 0.09 * cupScale);
    const rollX = body.roll * cupScale * 0.34;
    const jellyX = isJ ? clamp(-limbDrive.jellyBend * 0.18 * cupScale, -0.14 * cupScale, 0.14 * cupScale) : 0;
    const tgtX = kOn * clamp(swayLagX + rollX + yawLagX + dragX + jellyX, -maxPx * 0.78, maxPx * 0.78);
    const nSub = Math.max(1, Math.ceil(totalDt / (1 / 120)));
    const h = totalDt / nSub;
    const wR = TAU * (isJ ? 1.85 : 1.48), zR = isJ ? 0.30 : 0.40;
    const wL = TAU * (isJ ? 1.94 : 1.56), zL = isJ ? 0.32 : 0.42;
    for (let i = 0; i < nSub; i++) {
      bust.rvx += (wR * wR * (tgtX - bust.rx) - 2 * zR * wR * bust.rvx) * h;
      bust.rvy += (wR * wR * (tgtYR - bust.ry) - 2 * zR * wR * bust.rvy) * h;
      bust.rx += bust.rvx * h;
      bust.ry += bust.rvy * h;
      bust.lvx += (wL * wL * (tgtX - bust.lx) - 2 * zL * wL * bust.lvx) * h;
      bust.lvy += (wL * wL * (tgtYL - bust.ly) - 2 * zL * wL * bust.lvy) * h;
      bust.lx += bust.lvx * h;
      bust.ly += bust.lvy * h;
    }
    bust.rx = clamp(bust.rx, -maxPx, maxPx);
    bust.ry = clamp(bust.ry, -maxPx, maxPx);
    bust.lx = clamp(bust.lx, -maxPx, maxPx);
    bust.ly = clamp(bust.ly, -maxPx, maxPx);
  }

  function stepLimbs(dt, timeMs) {
    limbs.step(dt, timeMs, { F, idle, dragAccX });
  }

  function topwearDeform(x, y, out) {
    bodyT(x, y, out);
    if (bust) {
      const colTop = bust.shoulderY + 0.18 * Math.max(20 * S, bust.chestCy - bust.shoulderY);
      const colW = sstep(colTop, bust.chestCy - 0.15 * Math.max(bust.r.ry, bust.l.ry), y);
      if (colW > 1e-4) {
        const drx = (x - bust.r.cx) / (1.35 * bust.r.rx);
        const dry = (y - bust.r.cy) / (1.35 * bust.r.ry);
        const r2R = drx * drx + dry * dry;
        if (r2R < 1) {
          const wR = Math.pow(1 - r2R, 1.5) * colW;
          out[0] += bust.rx * wR;
          out[1] += bust.ry * wR;
        }
        const dlx = (x - bust.l.cx) / (1.35 * bust.l.rx);
        const dly = (y - bust.l.cy) / (1.35 * bust.l.ry);
        const r2L = dlx * dlx + dly * dly;
        if (r2L < 1) {
          const wL = Math.pow(1 - r2L, 1.5) * colW;
          out[0] += bust.lx * wL;
          out[1] += bust.ly * wL;
        }
      }
    }
  }

  const EYE_KEYS = [0.86, 0.68, 0.48, 0.22, 0];
  let expression = null;
  function makeEye(c, key) {
    const n = c.U.length;
    const e = {
      key, xa: c.xa, xb: c.xb, n,
      U: Float32Array.from(c.U), L: Float32Array.from(c.L),
      Ut: new Float32Array(n), Lt: new Float32Array(n),
      Cc: new Float32Array(n), Cs: new Float32Array(n),
      open: 1, smile: 0, gx: 0, gy: 0, lift: 0, ob: 1, cb: 0, nw: 0,
      lowOpen: 1, close: 0,
      fw: new Float32Array(EYE_KEYS.length),
      ke: null,
    };
    const yT = Math.min(...c.U), yB = Math.max(...c.L), H = yB - yT;
    const y0 = (c.U[0] + c.L[0]) / 2, y1 = (c.U[n - 1] + c.L[n - 1]) / 2;
    const bc = byName[key === 'R' ? '閉じ目R' : '閉じ目L'];
    const bs = byName[key === 'R' ? '笑い目R' : '笑い目L'];
    const paintedLid = !!(bc && (c.paintedLid || model.paintedBlink) && Array.isArray(c.C) && c.C.length === n);
    const closedY = (u, smile) => {
      const base = lerp(y0, y1, (u + 1) / 2), arch = 1 - u * u;
      if (paintedLid) {
        const idx = clamp(Math.round((u + 1) * 0.5 * (n - 1)), 0, n - 1);
        const yc = c.C[idx];
        return lerp(yc, yc - H * 0.16 * arch, smile);
      }
      if (bc) {
        const yc = bc.y + bc.h * (0.36 + 0.3 * arch);
        const ys = bs ? bs.y + bs.h * (0.95 - 0.8 * arch) : base + H * (0.28 - 0.26 * arch);
        return lerp(yc, ys, smile);
      }
      const idx = clamp(Math.round((u + 1) * 0.5 * (n - 1)), 0, n - 1);
      const restLow = lerp(c.U[idx], c.L[idx], 0.72);
      return lerp(restLow + H * 0.04 * arch, restLow - H * 0.14 * arch, smile);
    };
    for (let i = 0; i < n; i++) {
      const u = (i / (n - 1)) * 2 - 1;
      e.Cc[i] = (Array.isArray(c.C) && c.C.length === n) ? c.C[i] : closedY(u, 0);
      e.Cs[i] = (Array.isArray(c.C) && c.C.length === n) ? c.C[i] - H * 0.10 * (1 - u * u) : closedY(u, 1);
    }
    const lash = c.lash, xm = (c.xa + c.xb) / 2, xh = Math.max(1, (c.xb - c.xa) / 2);
    e.lineDy = (x) => {
      if (bc || !lash) {
        const xf = clamp(x - e.xa, 0, n - 1);
        const j0 = Math.floor(xf), j1 = Math.min(n - 1, j0 + 1), jf = xf - j0;
        const d0 = lerp(e.Ut[j0] - e.U[j0], e.Ut[j1] - e.U[j1], jf);
        const edgeW = 1 - sstep(0, Math.min(18, n * 0.30), Math.min(xf, n - 1 - xf));
        if (edgeW <= 0.001) return d0;
        const jIn = xf < n * 0.5 ? Math.min(n - 1, Math.round(n * 0.24)) : Math.max(0, Math.round(n * 0.76));
        return lerp(d0, (e.Ut[jIn] - e.U[jIn]) * 0.74 + d0 * 0.26, edgeW);
      }
      const i = clamp(Math.round(x - lash.xa), 0, lash.Y.length - 1);
      return (closedY(clamp((x - xm) / xh, -1.45, 1.45), e.smile) - lash.Y[i]) * (1 - e.open);
    };
    e.H = H;
    e.hasClosed = !!bc;
    e.paintedLid = paintedLid;
    e.hasSmile = !!bs;
    e.hasFrames = e.hasClosed && [2, 3, 4].every((k) => !!byName['目コマ' + k + key]);
    e.hasNarrow = e.hasFrames && !!byName['目コマ6' + key];
    e.group = makeGroup(c.iris[0], c.iris[1], 0.65 * R0, 0.55, 0.75 * R0, { xz: EYE_XZ });
    e.cx = c.iris[0]; e.cy = c.iris[1];
    e.side = c.iris[0] < HX ? -1 : 1;
    e.lashX = (x) => {
      if (!tune.lash) return x;
      const far = clamp(e.side * pose.sinY, 0, 1);
      if (far <= 0) return x;
      const corner = e.side < 0 ? e.xa + 0.12 * n : e.xa + 0.88 * n, d = (x - corner) * e.side;
      if (d <= 0) return x;
      const k = lerp(1, 1 / Math.max(e.group.sx, 0.35), Math.min(tune.lash, 1.5) * sstep(0, 0.25, far));
      return corner + e.side * d * k;
    };
    e.jig = { jx: 0, jy: 0, vx: 0, vy: 0, pgx: 0, pgy: 0, armed: false, t0: -9, px: 0, py: 0, sh: 0 };
    const bIris = byName[key === 'R' ? '瞳ベースR' : '瞳ベースL'];
    e.lrx = (bIris ? bIris.w / 2 : 78 * S) * 1.12;
    e.lry = (bIris ? bIris.h / 2 : 78 * S) * 1.12;
    const irisX0 = bIris ? bIris.x : (e.cx - e.lrx * 0.85);
    const irisX1 = bIris ? (bIris.x + bIris.w) : (e.cx + e.lrx * 0.85);
    const visXa = typeof c.visXa === 'number' ? c.visXa : c.xa;
    const visXb = typeof c.visXb === 'number' ? c.visXb : c.xb;
    e.apertureWidth = visXb - visXa;
    const visW = Math.max(12 * S, e.apertureWidth);
    const roomL = Math.max(0, irisX0 - visXa);
    const roomR = Math.max(0, visXb - irisX1);
    e.visW = visW;
    if (key === 'R') {
      e.gxNeg = Math.min(visW * 0.26, Math.max(visW * 0.20, roomL * 0.72));
      e.inwardRoom = roomR - S;
    } else {
      e.inwardRoom = roomL - S;
      e.gxPos = Math.min(visW * 0.26, Math.max(visW * 0.20, roomR * 0.72));
    }
    e.gyUp = Math.min(e.H * 0.22, Math.max(e.H * 0.16, 4.2 * S));
    e.gyDown = Math.min(e.H * 0.32, Math.max(e.H * 0.24, 5.8 * S));
    e.irisPx = [0, 0];
    e.update = (open, smile, gx, gy) => {
      e.open = open; e.smile = smile; e.gx = gx; e.gy = gy;
      const o1 = Math.min(1, open * 3);
      e.lowOpen = o1;
      e.close = 1 - Math.min(open, 1);
      e.cb = e.hasClosed ? 1 - sstep(0.04, 0.12, open) : 0;
      if (e.hasFrames) {
        const K = EYE_KEYS, o = Math.min(open, 1), W = e.fw;
        W.fill(0);
        if (o >= K[0]) W[0] = 1;
        else if (o <= 0) W[K.length - 1] = 1;
        else for (let i = 0; i < K.length - 1; i++) if (o <= K[i] && o >= K[i + 1]) {
          const t = (K[i] - o) / (K[i] - K[i + 1]);
          W[i] = 1 - sstep(0.5, 0.62, t); W[i + 1] = sstep(0.38, 0.5, t); break;
        }
        e.nw = e.hasNarrow ? clamp(ex.eyeNarrow || 0, 0, 1) * sstep(0.4, 0.6, o) : 0;
        if (e.nw > 0) { const r = 1 - sstep(0.5, 1, e.nw); for (let i = 0; i < W.length; i++) W[i] *= r; }
        e.ob = W[0]; e.cb = W[K.length - 1];
      } else if (e.paintedLid) {
        e.ob = sstep(0.02, 0.16, open);
        if (expression?.wink && key === 'R') e.ob *= 1 - sstep(0.47, 0.685, expression.wink);
      } else if (model.paintedBlink) {
        e.cb = sstep(0.74, 0.92, e.close);
        e.ob = 1 - sstep(0.84, 0.96, e.close);
      } else {
        e.ob = 1 - e.cb;
      }
      for (let i = 0; i < n; i++) {
        const u = (i / (n - 1)) * 2 - 1;
        const C = lerp(e.Cc[i], e.Cs[i], smile);
        e.Ut[i] = C + (e.U[i] - C) * open;
        const raised = e.L[i] - (smile * 0.24 + (e.lift || 0)) * H * Math.pow(Math.max(0, 1 - u * u), 0.8);
        e.Lt[i] = e.paintedLid ? raised : C + (raised - C) * o1;
        if (expression) e.Lt[i] += e.lowerShift[i] * open + e.squintShift[i];
      }
      if (e.ke) {
        e.ke.update(open, smile, F.eyeTilt || 0, F.eyeJito || 0, F.eyeShut || 0);
        e.ob = 1; e.cb = 0;
      }
      e.group.update();
    };
    e.lidDy = (x, y) => {
      const i = clamp(Math.round(x - e.xa), 0, n - 1);
      const Uy = e.U[i], Ly = e.L[i];
      if (e.paintedLid || model.paintedBlink) {
        const t = sstep(0, 1, (y - Uy) / Math.max(Ly - Uy, 24 * S));
        const upper = expression ? e.upperShift[i] * e.open : 0;
        return (e.Lt[i] - Ly) * t + upper * (1 - t);
      }
      const t = e.ke ? clamp((y - Uy) / Math.max(Ly - Uy, 1), 0, 1) : sstep(0, 1, (y - Uy) / Math.max(Ly - Uy, 24 * S));
      return lerp(e.Ut[i] - Uy, e.Lt[i] - Ly, t);
    };
    const curTmp = [0, 0, 0];
    e.curY = (x) => {
      const xf = clamp(x - e.xa, 0, n - 1);
      const j0 = Math.floor(xf), j1 = Math.min(n - 1, j0 + 1), jf = xf - j0;
      const yO = lerp(e.U[j0], e.U[j1], jf);
      const yC = lerp(e.Cc[j0], e.Cc[j1], jf);
      const u = clamp((x - xm) / xh, -1, 1);
      const archKeep = Math.sin(Math.PI * clamp(e.close, 0, 1)) * (1 - u * u) * 3.2 * S;
      curTmp[0] = yO;
      curTmp[1] = yC;
      curTmp[2] = yO + (yC - yO) * clamp(e.close, 0, 1) - archKeep;
      if (expression) {
        curTmp[2] += lerp(e.upperShift[j0], e.upperShift[j1], jf) * e.open
          + lerp(e.closedShift[j0], e.closedShift[j1], jf) * e.close;
      }
      return curTmp;
    };
    return e;
  }

  const eyes = {
    R: makeEye(model.curves.eyeR, 'R'),
    L: makeEye(model.curves.eyeL, 'L'),
  };
  const painted = art && createPaintedExpression(art.guide, eyes);
  let physicsEyes = eyes;
  {
    eyes.L.gxNeg = inwardTravel(eyes.L.visW, eyes.L.inwardRoom, eyes.R.gxNeg);
    eyes.R.gxNeg = Math.min(eyes.R.gxNeg, eyes.L.gxNeg + eyes.R.visW * 0.085);
    eyes.R.gxPos = inwardTravel(eyes.R.visW, eyes.R.inwardRoom, eyes.L.gxPos);
    eyes.L.gxPos = Math.min(eyes.L.gxPos, eyes.R.gxPos + eyes.L.visW * 0.085);
    eyes.R.gyUp = eyes.L.gyUp = Math.min(eyes.R.gyUp, eyes.L.gyUp);
    eyes.R.gyDown = eyes.L.gyDown = Math.min(eyes.R.gyDown, eyes.L.gyDown);
  }
  const brows = {
    R: makeGroup(model.curves.browR[0], model.curves.browR[1], 0.94 * R0, 0.5, 0, { xz: EYE_XZ }),
    L: makeGroup(model.curves.browL[0], model.curves.browL[1], 0.94 * R0, 0.5, 0, { xz: EYE_XZ }),
  };

  const noseL = LAYERS.find((L) => L.path === '頭/顔/鼻');
  const NA_ = model.noseAxis;
  const noseSpec = model.noseSpec || {};
  const noseAx0 = noseL ? clamp(HX, noseL.x, noseL.x + noseL.w) : HX;
  const noseAx = typeof noseSpec.ax === 'number' ? noseSpec.ax : (noseL ? noseL.x + noseL.w * 0.5 : HX);
  const noseAy = noseL ? noseL.y + noseL.h * 0.5 : head.fy(940);
  const nose = makeGroup(noseAx, noseAy, (typeof noseSpec.z === 'number' ? noseSpec.z : 1.25) * R0, 0, 0, {
    isNose: true,
    lead: typeof noseSpec.lead === 'number' ? noseSpec.lead : 0.1,
    asym: typeof noseSpec.asym === 'number' ? noseSpec.asym : 1.85,
    aw: 8 * S, fit: [FIT_Z, FIT_Z],
    px: Array.isArray(NA_) ? NA_[0] : typeof NA_ === 'number' ? NA_ : noseAx0,
    pxR: Array.isArray(NA_) ? NA_[1] : undefined,
  });
  const cheeks = [
    makeGroup(HX - 0.43 * R0, head.fy(952), SKIN, 0.4),
    makeGroup(HX + 0.43 * R0, head.fy(952), SKIN, 0.4),
  ];
  const pinGroup = makeGroup(HX + 0.84 * R0, head.fy(535), SHELL.bangs, 0.5);

  const mouthC = model.curves.mouth;
  const mouthCx = (mouthC.xa + mouthC.xb) / 2;
  const mouthHw0 = Math.max(10 * S, (mouthC.xb - mouthC.xa) / 2);
  const mouthYc0 = (mouthC.Y[0] + mouthC.Y[mouthC.Y.length - 1]) / 2;
  const mouthGroup = makeGroup(mouthCx, mouthYc0, 0.92 * R0, 0, 0, {
    lead: 0.2, leadFit: MOUTH_LEAD_FIT, asym: 1.0, aw: mouthHw0 * 0.5,
    fit: [FIT_Z, FIT_Z], round: MOUTH_ROUND, mouthPitch: mouthHw0,
  });

  const mouthRig = (() => {
    const mo = model.curves.mouthOpen;
    if (!mo || !mo.U0 || !mo.L0 || !mo.C0) return null;
    const N = mo.U0.length;
    const xa = mo.xa, xb = mo.xb, span = Math.max(4, xb - xa), cx = 0.5 * (xa + xb);
    const U0 = Float32Array.from(mo.U0);
    const L0 = Float32Array.from(mo.L0);
    const C0 = Float32Array.from(mo.C0);
    const Ut = new Float32Array(N);
    const Lt = new Float32Array(N);
    const Ct = new Float32Array(N);
    let maxH = 8 * S;
    for (let i = 0; i < N; i++) maxH = Math.max(maxH, L0[i] - U0[i]);
    const st = { N, xa, xb, span, cx, U0, L0, C0, Ut, Lt, Ct, maxH, sx: 1, open: 0, form: 0, round: 0 };
    const sample = (arr, u) => {
      const f = clamp(u, 0, 1) * (N - 1);
      const i0 = Math.min(Math.floor(f), N - 2);
      return lerp(arr[i0], arr[i0 + 1], f - i0);
    };
    st.sample = sample;
    st.mapX = (x) => {
      const dxC = (st.sx - 1) * (0.5 * span);
      if (x >= xa && x <= xb) return cx + (x - cx) * st.sx;
      if (x < xa) {
        const w = 1 - sstep(0, 18 * S, xa - x);
        return x - dxC * w;
      }
      const w = 1 - sstep(0, 18 * S, x - xb);
      return x + dxC * w;
    };
    st.cornerWeight = (x) => {
      if (x >= xa && x <= xb) return 1;
      const dist = x < xa ? xa - x : x - xb;
      return 1 - sstep(0, 16 * S, dist);
    };
    st.update = () => {
      const O = clamp(F.mouthOpen, 0, 1);
      const form = clamp(F.mouthForm || 0, -1, 1);
      const wIn = clamp(F.mouthWidth || 1, 0.78, 1.12);
      const rnd = clamp(F.mouthRound || 0, 0, 1);
      st.open = O; st.form = form; st.round = rnd;
      // Gentle P2L-matched width modulation (NEVER crushes mouth into a sharp bird beak!)
      st.sx = clamp(wIn * (1 + form * 0.04 - rnd * 0.12), 0.76, 1.12);
      // Exact P2L linear-staged opening: upper lip stays calm and straight; lower lip drops cleanly.
      const oU = sstep(0.06, 0.96, O);
      const oL = Math.pow(O, 0.92);
      for (let i = 0; i < N; i++) {
        const u = i / (N - 1);
        const du = u * 2 - 1;
        const u2 = du * du;
        // Subtle smile/frown corner nuance only when opening (rest closed mouth stays 100% true to painting!)
        const formShift = -form * 2.2 * S * (u2 - 0.35) * sstep(0.08, 0.55, O);
        Ct[i] = C0[i] + formShift;
        const hU = Math.max(0, C0[i] - U0[i]);
        const hL = Math.max(0, L0[i] - C0[i]);
        Ut[i] = Ct[i] - hU * oU;
        Lt[i] = Ct[i] + hL * oL;
      }
    };
    st.update();
    return st;
  })();

  const KS = (model.keyEye || model.keyMouth) ? setupKeyShapes({ gpu, model, byName, eyes, S }) : null;
  if (KS && model.keyEye) for (const k of ['R', 'L']) eyes[k].ke = KS.makeKeyEye(k);
  const keyMouth = KS && model.keyMouth ? KS.makeKeyMouth(mouthGroup) : null;
  if (keyMouth && model.keyMouthShapes) keyMouth.shapeMod = model.keyMouthShapes;

  const p2lMouthParams = {};
  const p2lMouth = (() => {
    const pm = model.p2lMouth;
    if (!pm || !pm.meshes || !pm.meshes.length) return null;
    const qScale = pm.qScale || 0.05;
    const decB64 = (b64) => {
      const bin = atob(b64);
      const u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      return u8.buffer;
    };
    const decF32 = (b64) => new Float32Array(decB64(b64));
    const decU16 = (b64) => new Uint16Array(decB64(b64));
    const decI16 = (b64) => new Int16Array(decB64(b64));

    const eval1D = (ks, vals, x) => {
      const n = ks.length;
      if (n === 0) return 0;
      if (x <= ks[0]) return vals[0];
      if (x >= ks[n - 1]) return vals[n - 1];
      for (let i = 0; i < n - 1; i++) {
        if (x <= ks[i + 1]) {
          const t = (x - ks[i]) / Math.max(1e-6, ks[i + 1] - ks[i]);
          return vals[i] + (vals[i + 1] - vals[i]) * t;
        }
      }
      return vals[n - 1];
    };
    const eval1DRgb = (ks, vals, x, outRgb) => {
      const n = ks.length;
      if (x <= ks[0]) { outRgb[0] = vals[0][0]; outRgb[1] = vals[0][1]; outRgb[2] = vals[0][2]; return; }
      if (x >= ks[n - 1]) { const l = vals[n - 1]; outRgb[0] = l[0]; outRgb[1] = l[1]; outRgb[2] = l[2]; return; }
      for (let i = 0; i < n - 1; i++) {
        if (x <= ks[i + 1]) {
          const t = (x - ks[i]) / Math.max(1e-6, ks[i + 1] - ks[i]);
          const a = vals[i], b = vals[i + 1];
          outRgb[0] = a[0] + (b[0] - a[0]) * t;
          outRgb[1] = a[1] + (b[1] - a[1]) * t;
          outRgb[2] = a[2] + (b[2] - a[2]) * t;
          return;
        }
      }
    };
    const bracket = (ks, x) => {
      const n = ks.length;
      if (x <= ks[0]) return [0, 0, 0];
      if (x >= ks[n - 1]) return [n - 1, n - 1, 0];
      for (let i = 0; i < n - 1; i++) {
        if (x <= ks[i + 1]) return [i, i + 1, (x - ks[i]) / Math.max(1e-6, ks[i + 1] - ks[i])];
      }
      return [n - 1, n - 1, 0];
    };

    const items = [];
    for (const ms of pm.meshes) {
      const L = byName[ms.tex];
      if (!L || !L.img) continue;
      const rest = decF32(ms.rest);
      const uv = decF32(ms.uv);
      const idx = decU16(ms.idx);
      const nv = ms.nv;
      const mesh = gpu.makeMesh(new Float32Array(nv * 2), uv, idx);
      const tex = gpu.makeTexture(L.img);
      const work = new Float32Array(nv * 2);
      let grid = null;
      if (ms.grid) {
        const axes = ms.grid.axes;
        const cellMap = new Map();
        for (const c of ms.grid.cells) cellMap.set(c.c.join(','), decI16(c.d));
        grid = { axes, cellMap };
      }
      const bindings = (ms.bindings || []).map((b) => ({
        p: b.p,
        k: b.k,
        n: b.n,
        d: b.d.map((s) => (s ? decI16(s) : null)),
      }));
      items.push({
        id: ms.id, nv, rest, work, mesh, tex, grid, bindings,
        opacity: ms.opacity, opCh: ms.opCh, mulCh: ms.mulCh, mul: ms.mul || [1, 1, 1],
      });
    }
    if (!items.length) return null;

    const getP = (name) => {
      if (expression && typeof expression.mouth[name] === 'number') return expression.mouth[name];
      if (typeof p2lMouthParams[name] === 'number') return p2lMouthParams[name];
      if (name === 'ParamMouthOpenY') return clamp(F.mouthOpen, 0, 1);
      if (name === 'ParamMouthForm') return clamp(F.mouthForm || 0, -1, 1);
      if (name === 'ParamA') return kmVow.a || 0;
      if (name === 'ParamI') return kmVow.i || 0;
      if (name === 'ParamU') return kmVow.u || 0;
      if (name === 'ParamE') return kmVow.e || 0;
      if (name === 'ParamO') return kmVow.o || 0;
      return 0;
    };
    const outPt = [0, 0];
    const tintTmp = [1, 1, 1];
    return {
      draw() {
        for (const it of items) {
          const alpha = it.opCh ? eval1D(it.opCh.k, it.opCh.v, getP(it.opCh.p)) : it.opacity;
          if (alpha <= 0.003) continue;
          const n2 = it.nv * 2;
          const work = it.work;
          const rest = it.rest;
          for (let i = 0; i < n2; i++) work[i] = rest[i];

          if (it.grid) {
            const axes = it.grid.axes;
            if (axes.length === 2) {
              const [a0, a1, t0] = bracket(axes[0].k, getP(axes[0].p));
              const [b0, b1, t1] = bracket(axes[1].k, getP(axes[1].p));
              const w00 = (1 - t0) * (1 - t1), w10 = t0 * (1 - t1), w01 = (1 - t0) * t1, w11 = t0 * t1;
              const d00 = it.grid.cellMap.get(`${a0},${b0}`);
              const d10 = it.grid.cellMap.get(`${a1},${b0}`);
              const d01 = it.grid.cellMap.get(`${a0},${b1}`);
              const d11 = it.grid.cellMap.get(`${a1},${b1}`);
              for (let i = 0; i < n2; i++) {
                let d = 0;
                if (d00 && w00) d += w00 * d00[i];
                if (d10 && w10) d += w10 * d10[i];
                if (d01 && w01) d += w01 * d01[i];
                if (d11 && w11) d += w11 * d11[i];
                work[i] += d * qScale;
              }
            } else if (axes.length === 1) {
              const [a0, a1, t0] = bracket(axes[0].k, getP(axes[0].p));
              const d0 = it.grid.cellMap.get(`${a0}`);
              const d1 = it.grid.cellMap.get(`${a1}`);
              for (let i = 0; i < n2; i++) {
                const v0 = d0 ? d0[i] : 0, v1 = d1 ? d1[i] : 0;
                work[i] += (v0 + (v1 - v0) * t0) * qScale;
              }
            }
          }

          for (const b of it.bindings) {
            const x = getP(b.p);
            const [i0, i1, t] = bracket(b.k, x);
            const d0 = b.d[i0], d1 = b.d[i1];
            if (!d0 && !d1) continue;
            const w0 = 1 - t, w1 = t;
            for (let i = 0; i < n2; i++) {
              work[i] += ((d0 ? w0 * d0[i] : 0) + (d1 ? w1 * d1[i] : 0)) * qScale;
            }
          }

          const pos = it.mesh.pos;
          for (let k = 0; k < it.nv; k++) {
            const x = work[k * 2], y = work[k * 2 + 1];
            if (expression) {
              painted.lipPoint(x, y, mouthCx, mouthYc0, mouthHw0, expression, outPt);
              mouthGroup.apply(outPt[0], outPt[1], outPt);
            } else mouthGroup.apply(x, y, outPt);
            pos[k * 2] = outPt[0];
            pos[k * 2 + 1] = outPt[1];
          }
          gpu.uploadPos(it.mesh);

          let tint = null;
          if (it.mulCh) {
            eval1DRgb(it.mulCh.k, it.mulCh.v, getP(it.mulCh.p), tintTmp);
            tint = tintTmp;
          } else if (it.mul[0] < 0.999 || it.mul[1] < 0.999 || it.mul[2] < 0.999) {
            tint = it.mul;
          }
          gpu.drawMesh(it.mesh, it.tex, alpha, { sel1: FACE, tint });
        }
      },
    };
  })();

  let frameT = 0, poseRevision = 0;
  let idle = q.get('idle') !== '0';
  let showHair = q.get('hair') !== '0';
  let soloGroup = null;
  const SOLO_ACC = /耳飾|ピン留め|リボン|飾|アクセ/;
  const SOLO_HAIR = /髪|アホ毛/;
  const SOLO_FACE = /^頭\/(顔|耳)/;
  function drawGroupOf(d) {
    if (d.keyEye || d.mouth || d.p2lMouth || d.cornealGloss) return 'face';
    const L = d.p && d.p.L;
    if (!L) return 'body';
    const nm = L.name || '', pt = L.path || '';
    if (SOLO_ACC.test(pt) || SOLO_ACC.test(nm) || /^accessory_/.test(nm)) return 'acc';
    if (SOLO_HAIR.test(pt) || SOLO_HAIR.test(nm)) return 'hair';
    if (SOLO_FACE.test(pt)) return 'face';
    return 'body';
  }
  const getFrameState = () => ({ time: frameT, idle });

  const FRAME_H = 12 * S;
  function makeFrame(spec, ax0, ay0, standDef = false) {
    const ax = spec.anchor ? spec.anchor[0] : ax0;
    const ay = spec.anchor ? spec.anchor[1] : ay0;
    const stand = typeof spec.stand === 'boolean' ? spec.stand : standDef;
    const f = { ax, ay, stamp: -1, p: [0, 0], J: [1, 0, 0, 1] };
    const o0 = [0, 0], o1 = [0, 0], o2 = [0, 0];
    let Ffn = null, g = null;
    const resolve = () => {
      if (spec.follow && CLUMP_DEF[spec.follow]) Ffn = CLUMP_DEF[spec.follow];
      else if (spec.surf === 'skin') Ffn = (x, y, o) => { surfMap(SKIN, x, y, o); headPose(o); };
      else if (spec.surf === 'crown') Ffn = (x, y, o) => { surfMap(SHELL.crown, x, y, o); hairPose(x, y, o); };
      else if (spec.surf === 'ear') Ffn = earDeform;
      else if (spec.surf === 'side') {
        g = makeGroup(ax, ay, (typeof spec.z === 'number' ? spec.z : 0.3) * R0, typeof spec.zx === 'number' ? spec.zx : 1, 0);
        Ffn = (x, y, o) => g.apply(x, y, o);
      } else if (model.hairClumps) Ffn = (x, y, o) => { surfMap(SHELL.clumpFront, x, y, o); clumpPose(x, y, o); };
      else Ffn = (x, y, o) => { surfMap(SHELL.bangs, x, y, o); hairPose(x, y, o); };
    };
    f.update = () => {
      if (f.stamp === poseRevision) return;
      f.stamp = poseRevision;
      if (!Ffn) resolve();
      if (g) g.update();
      if (stand) {
        Ffn(ax, ay, o0);
        f.p[0] = o0[0]; f.p[1] = o0[1];
        const a = Math.atan2(pose.sr, pose.cr), ca = Math.cos(a), sa = Math.sin(a);
        const side = ax > HX ? 1 : -1;
        const width = head.hairShell && spec.surf === 'ear' ? pose.cosY - 0.62 * pose.sinY * side : 1;
        f.J[0] = ca * width; f.J[1] = -sa; f.J[2] = sa * width; f.J[3] = ca;
        return;
      }
      Ffn(ax, ay, o0); Ffn(ax + FRAME_H, ay, o1); Ffn(ax, ay + FRAME_H, o2);
      f.p[0] = o0[0]; f.p[1] = o0[1];
      f.J[0] = (o1[0] - o0[0]) / FRAME_H; f.J[1] = (o2[0] - o0[0]) / FRAME_H;
      f.J[2] = (o1[1] - o0[1]) / FRAME_H; f.J[3] = (o2[1] - o0[1]) / FRAME_H;
    };
    f.apply = (x, y, out) => {
      f.update();
      const lx = x - ax, ly = y - ay;
      out[0] = f.p[0] + f.J[0] * lx + f.J[1] * ly;
      out[1] = f.p[1] + f.J[2] * lx + f.J[3] * ly;
    };
    return f;
  }

  const PIN_FRAMES = {};
  function pinFrame(n) {
    const sp = model.rigidPins && model.rigidPins[n], L = byName[n];
    if (!sp || !L) return null;
    return PIN_FRAMES[n] || (PIN_FRAMES[n] = makeFrame(sp, L.x + L.w / 2, L.y + L.h / 2));
  }

  const HAIR_SHELL = {
    '後頭部': SHELL.cap, '後ろ髪2': SHELL.back2, '後ろ髪1R': SHELL.back1, '後ろ髪1L': SHELL.back1,
    '横髪R': SHELL.side, '横髪L': SHELL.side, '下髪': SHELL.bun, 'お団子': SHELL.bun, 'アホ毛': SHELL.bun,
  };
  const NECK_COMPLETE = !!(model.neck && model.neck.complete);
  const BROW_AMP = typeof model.browAmp === 'number' ? model.browAmp : 16 * S;
  const HAT_SWAY = model.hat && typeof model.hat.sway === 'number' ? model.hat.sway : 0.25;
  const CLUMPS = model.hairClumps || null;
  const bangsGroup = (name) => (/前髪[67]|エアインテーク/.test(name) ? 'side' : 'bangs');
  const tmpNeck = [0, 0], tmpNeck2 = [0, 0];

  function eyeFollowPart(sel) {
    const gR = eyes.R.group, gL = eyes.L.group, oa = [0, 0], ob = [0, 0];
    return {
      cell: Math.max(10, Math.round(20 * S)),
      sel1: sel,
      deform: (x, y, out) => {
        const w = sstep(HX - 50 * S, HX + 50 * S, x);
        gR.apply(x, y, oa); gL.apply(x, y, ob);
        out[0] = lerp(oa[0], ob[0], w); out[1] = lerp(oa[1], ob[1], w);
      },
    };
  }

  function eyePart(L, key) {
    const e = eyes[key], sel = key === 'R' ? EYE_R : EYE_L, n = L.name;
    const isIris = /瞳ベース|瞳孔|^ハイライト|ハート|しいたけ|ぐるぐる|闇/.test(n);
    const p = { cell: Math.max(6, Math.round(12 * S)), sel1: FACE, sel2: NONE };
    if (isIris) {
      p.sel2 = sel;
      const hl = /^ハイライト/.test(n) ? 0.8 : 1;
      p.cell = Math.max(5, Math.round(8 * S));
      const isHl = /^ハイライト/.test(n);
      const isPupil = n.startsWith('瞳孔');
      if (n.startsWith('瞳ベース')) p.irisEye = e;
      if (isPupil || isHl) p.innerEye = e;
      p.deform = (x, y, out) => {
        const j = e.jig, k = isHl ? 1.4 : 1;
        const dx = x - e.cx, dy = y - e.cy;
        const r2 = (dx * dx) / (e.lrx * e.lrx) + (dy * dy) / (e.lry * e.lry);
        const m = r2 < 1 ? Math.pow(1 - r2, 2.2) : 0;
        const P = eyeTune.puru * user.puru, Lm = eyeTune.lens * user.puru * m * 4;
        const sx = 1 + P * j.px * (0.15 + Lm * 0.32) + eyeTune.shimmer * user.puru * 4 * m * j.sh;
        const sy = 1 + P * j.py * (0.15 + Lm * 0.28) - eyeTune.shimmer * user.puru * 4 * m * j.sh * 0.45;
        const ik = 1 + 0.2 * (F.irisSize || 0);
        const px = e.cx + dx * sx * ik + j.jx * S * k;
        const py = e.cy + dy * sy * ik + j.jy * S * k;
        let gxPx = e.irisPx[0] * hl, gyPx = e.irisPx[1] * hl;
        const lens = e.lens;
        if (lens && (isPupil || isHl)) {
          const rx = e.lrx * ik / 1.12, ry = e.lry * ik / 1.12;
          gxPx += e.irisPx[0] * (1 - hl) * lens.gate + rx * (isHl ? lens.glintX : lens.pupilX);
          gyPx += e.irisPx[1] * (1 - hl) * lens.gate + ry * (isHl ? lens.glintY : lens.pupilY);
        }
        e.group.apply(px + gxPx, py + gyPx + (e.paintedLid ? 0 : (1 - Math.min(e.open, 1)) * 10 * S), out);
      };
      if (n.startsWith('瞳孔')) {
        p.alpha = () => 1 - Math.max(diffW['ハート'] || 0, diffW['しいたけ'] || 0, diffW['ぐるぐる'] || 0);
      }
      if (isHl) {
        const a0 = p.alpha || ONE;
        p.alpha = () => a0() * (e.ke ? (e.ke.apert <= 0.16 ? 0 : sstep(0.16, 0.32, e.ke.apert)) : (e.open <= 0.14 ? 0 : sstep(0.14, 0.30, e.open)));
      }
    } else if (n.startsWith('目コマ')) {
      const k = +n.charAt(3) - 1;
      p.deform = (x, y, out) => e.group.apply(x, y, out);
      p.alpha = k === 5 ? () => e.nw : () => e.fw[k] || 0;
    } else if (/^(閉じ目|笑い目)/.test(n)) {
      p.lashFree = true;
      const sm = n.startsWith('笑い目');
      if (e.paintedLid && !sm) {
        p.cell = Math.max(3, Math.round(4 * S));
        const rigidBand = Math.max(5, e.H * 0.28);
        const browSpan = Math.max(20, e.H * 0.72);
        const xmE = 0.5 * (e.xa + e.xb), xhE = Math.max(1, 0.5 * (e.xb - e.xa));
        p.deform = (x, y, out) => {
          const cv = e.curY(x);
          const yO = cv[0], yC = cv[1], yCur = cv[2];
          const u = clamp((x - xmE) / xhE, -1, 1);
          const archUp = -clamp(e.smile, 0, 1) * e.H * 0.18 * (1 - u * u) * e.close;
          const yCurS = yCur + archUp + (expression?.wink && key === 'R' ? painted.lashTip(x) : 0);
          const yAnchor = yO - browSpan;
          const closTop = yC - rigidBand;
          const curTop = yCurS - rigidBand;
          let yOut;
          if (y >= closTop) {
            yOut = y + (yCurS - yC);
          } else if (y > yAnchor) {
            const t = (y - yAnchor) / Math.max(1, closTop - yAnchor);
            yOut = yAnchor + t * (curTop - yAnchor);
          } else {
            yOut = y;
          }
          e.group.apply(e.lashX(x), yOut, out);
        };
        p.alpha = () => sstep(0.0, 0.20, e.close);
      } else {
        p.deform = (x, y, out) => e.group.apply(e.lashX(x), y - Math.min(e.open, 0.3) * e.H * 0.5, out);
        p.alpha = () => e.cb * (e.hasSmile ? (sm ? e.smile : 1 - e.smile) : 1);
      }
    } else if (n.startsWith('上まぶた肌')) {
      p.cell = Math.max(3, Math.round(5 * S));
      const lidTop = L.y + L.h * 0.12;
      p.deform = (x, y, out) => {
        const j = clamp(Math.round(x - e.xa), 0, e.n - 1);
        const uY = e.U[j];
        const dyMax = e.Ut[j] - uY;
        const w = sstep(lidTop, uY, y);
        e.group.apply(x, y + dyMax * w, out);
      };
      p.alpha = e.paintedLid ? () => 0 : () => sstep(0.06, 0.28, e.close);
    } else if (n.startsWith('上まつ毛')) {
      p.lashFree = true;
      p.cell = Math.max(2, Math.round(3 * S));
      if (e.paintedLid) {
        p.deform = (x, y, out) => {
          const cv = e.curY(x);
          e.group.apply(e.lashX(x), y + (cv[2] - cv[0]), out);
        };
        p.alpha = () => 1 - sstep(0.06, 0.24, e.close);
      } else {
        const sideSgn = key === 'R' ? -1 : 1;
        const eyeMidX = 0.5 * (e.xa + e.xb);
        const eyeHalfW = Math.max(8 * S, 0.5 * (e.xb - e.xa));
        p.deform = (x, y, out) => {
          const xf = clamp(x - e.xa, 0, e.n - 1);
          const j0 = Math.floor(xf), j1 = Math.min(e.n - 1, j0 + 1), jf = xf - j0;
          const yRef = lerp(e.U[j0], e.U[j1], jf);
          const comp = y > yRef ? (1 - 0.84 * e.close) : (1 - 0.62 * e.close);
          const yFlat = yRef + (y - yRef) * comp;
          const gatherX = eyeMidX + (x - eyeMidX) * (1 - 0.07 * e.close);
          const outerT = sstep(0.55, 1.05, ((x - eyeMidX) * sideSgn) / eyeHalfW);
          const cornerLift = -2.2 * S * outerT * e.close - 1.8 * S * outerT * e.smile;
          e.group.apply(e.lashX(gatherX), yFlat + e.lineDy(x) + cornerLift, out);
        };
      }
    } else if (n.startsWith('下まつ毛')) {
      p.cell = Math.max(4, Math.round(7 * S));
      p.deform = (x, y, out) => {
        const j = clamp(Math.round(x - e.xa), 0, e.n - 1);
        const tuck = e.paintedLid ? 0 : (1 - clamp(e.open, 0, 1)) * 2.5 * S;
        e.group.apply(x, y + (e.Lt[j] - e.L[j]) - tuck, out);
      };
      p.alpha = () => (e.paintedLid ? sstep(0.30, 0.78, e.open) : sstep(0.58, 0.92, e.open));
    } else {
      if (/^(アイライン線|アイラインハイライト|まつげ|二重)/.test(n)) {
        if (!n.startsWith('二重')) p.lashFree = true;
        const follow = n.startsWith('二重') ? 0.62 : 1;
        p.deform = (x, y, out) => e.group.apply(e.lashX(x), y + e.lineDy(x) * follow, out);
      } else {
        p.deform = (x, y, out) => e.group.apply(x, y + e.lidDy(x, y), out);
      }
      if (n.startsWith('白目影')) p.sel2 = sel;
      if (n.startsWith('アイラインハイライト')) p.alpha = () => sstep(0.55, 0.9, e.open);
      if (/下まつげ|くま/.test(n)) p.alpha = () => sstep(0.3, 1, e.lowOpen) * (1 - e.smile * 0.6);
      if (/^まつげ2|^アイライン下/.test(n)) {
        const side = key === 'R' ? -1 : 1;
        p.alpha = () => 1 - sstep(0.25, 0.5, pose.sinY * side) * sstep(0.3, 0.8, e.close);
      }
      if (n.startsWith('白目')) {
        if (e.paintedLid && !e.ke) {
          p.cell = Math.max(2, Math.round(3 * S));
          p.deform = (x, y, out) => {
            const u = 2 * (x - e.xa) / Math.max(1, e.n - 1) - 1;
            const lid = e.curY(x)[2];
            const py = paintedScleraY(y + e.lidDy(x, y), lid, e.close, u, e.H);
            const seal = expression?.wink && key === 'R' ? sstep(0.54, 0.86, expression.wink) : 0;
            e.group.apply(x, seal ? lerp(py, lid, seal) : py, out);
          };
        }
        const a0 = p.alpha || ONE;
        p.alpha = () => a0() * (e.ke ? sstep(0.05, 0.16, e.ke.apert) : sstep(0.01, 0.08, e.open));
      }
      if (e.hasClosed) { const a1 = p.alpha || ONE; p.alpha = () => a1() * e.ob; }
    }
    return p;
  }

  function browPart(L, key) {
    const g = brows[key], side = key === 'R' ? 1 : -1;
    return {
      cell: Math.max(8, Math.round(14 * S)),
      deform: (x, y, out) => {
        const a = F.browAngle * side * 0.3, lx = x - g.ax, ly = y - g.ay;
        const ca = Math.cos(a), sa = Math.sin(a);
        const bend = F.browForm ? -F.browForm * 11 * S * (1 - Math.min(1, (lx / Math.max(1, 0.5 * L.w)) ** 2)) : 0;
        g.apply(g.ax + lx * ca - ly * sa, g.ay + lx * sa + ly * ca - F.browY * BROW_AMP + bend, out);
      },
    };
  }

  function skinPart(sel) {
    const Sh = sel === FACE ? SHADE : SKIN;
    return {
      cell: Math.max(12, Math.round(28 * S)), maxDiv: 32, sel1: sel || NONE,
      deform: (x, y, out) => {
        surfMap(Sh, x, expression?.wink ? y + painted.cheekLift(x, y) : y, out);
        headPose(out);
      },
    };
  }

  const held = model.heldGrip ? heldTransform(model.heldGrip, body, bodyT) : null;
  function classify(L) {
    const n = L.name, path = L.path;
    if (path === 'held' && held) return { owner: 'prop', cell: 64, maxDiv: 8, deform: held };
    if (isLegLayer(L)) {
      const planted = isPlantedLeg(L, LAYERS, BODY_BOTTOM);
      const deform = planted || n === 'leg_lifted' ? legTransform(L, planted, bodyT, limbs.legs) : bodyT;
      return { cell: 10, maxDiv: 52, deform };
    }
    if (PHYS_BY_LAYER[n]) return physPart(L, PHYS_BY_LAYER[n], makeFrame, pinFrame, pinGroup);
    if ((model.eyeAttach || []).includes(n)) return eyeFollowPart(FACE);
    if (model.rigidPins && model.rigidPins[n]) {
      if (rigidPinGroup(L, LAYERS, model.rigidPins)) {
        const frame = makeFrame({ ...model.rigidPins[n], stand: true });
        return { cell: Math.max(14, Math.round(32 * S)), maxDiv: 24, deform: frame.apply };
      }
      const f = pinFrame(n);
      const petals = n === 'headwear_detail_front';
      const curved = head.hairShell && (petals || n === 'headwear_base');
      return {
        cell: Math.max(14, Math.round(32 * S)), maxDiv: 24,
        deform: curved ? (x, y, out) => head.projectPin(f, petals, x, y, out) : (x, y, out) => f.apply(x, y, out),
      };
    }
    if (CLUMPS && CLUMPS[n]) return clumpPart(L, CLUMPS[n], getFrameState);
    if (path === '結び髪') {
      const grp = n === '下髪' ? 'tail' : n === 'アホ毛' ? 'ahoge' : null;
      return hairPart(L, grp, HAIR_SHELL[n] || SHELL.bun, L.y + (n === 'アホ毛' ? L.h : 0), n === 'アホ毛' ? -L.h : L.h);
    }
    if (path === '後ろ髪') {
      const rigid = n === '後頭部' || !!CLUMPS || (model.hairRigid || []).includes(n);
      const rootY = head.fy(560);
      return hairPart(L, rigid ? null : 'back', (CLUMPS && n === '後頭部' ? SHELL.clumpBack : HAIR_SHELL[n]) || SHELL.back2, rootY, Math.max(40 * S, L.y + L.h - rootY));
    }
    if (n === '首') {
      const y985 = head.fy(985), y1130 = head.fy(1130), y1060 = head.fy(1060), y1300 = head.fy(1300), y1045 = head.fy(1045);
      return {
        cell: Math.max(14, Math.round(40 * S)),
        maxDiv: 28,
        deform: (x0, y, out) => {
          const x = NECK_COMPLETE ? x0 : HX + (x0 - HX) * lerp(0.3, 1, sstep(y985, y1130, y));
          bodyT(x, y, out);
          const w = (1 - sstep(y1060, y1300, y)) * 0.55;
          if (w > 0) {
            const ca = pose.neckCr, sa = pose.neckSr;
            const rx = x - PIV[0], ry = y - PIV[1];
            tmpNeck[0] = PIV[0] + rx * ca - ry * sa + pose.ox;
            tmpNeck[1] = PIV[1] + rx * sa + ry * ca + pose.oy;
            out[0] = lerp(out[0], tmpNeck[0], w); out[1] = lerp(out[1], tmpNeck[1], w);
          }
          const hide = NECK_COMPLETE ? 0 : 1 - sstep(y985, y1045, y);
          if (hide > 0) {
            surfMap(SKIN, x, y, tmpNeck2); headPose(tmpNeck2);
            out[0] = lerp(out[0], tmpNeck2[0], hide); out[1] = lerp(out[1], tmpNeck2[1], hide);
          }
        },
      };
    }
    if (L.dressHem || path === '下装' || n === '下装') {
      return { cell: Math.max(14, Math.round(28 * S)), maxDiv: 34, deform: (x, y, out) => lowerLimbDeform(x, y, out, L) };
    }
    if ((path === '上半身/腕' || typeof L.limbSide === 'number') && limbs.bySide[L.limbSide]) {
      const arm = limbs.bySide[L.limbSide];
      return { owner: L.limbSide < 0 ? 'arm_l' : 'arm_r',
        cell: Math.max(12, Math.round(24 * S)), maxDiv: 36, deform: (x, y, out) => armDeform(arm, x, y, out) };
    }
    if (path.startsWith('カーディガン') || path.startsWith('上半身') || path === '体') {
      if (limbs.looseHands.includes(L)) {
        return { cell: Math.max(12, Math.round(24 * S)), maxDiv: 36, deform: limbs.palmLift };
      }
      if (limbs.wideSleeveByLayer[n]) {
        const ws = limbs.wideSleeveByLayer[n];
        return { cell: Math.max(14, Math.round(28 * S)), maxDiv: 34, deform: (x, y, out) => wideSleeveDeform(ws, x, y, out) };
      }
      if (/^リボン[12]/.test(n) || n === 'リボン1 影R' || n === 'リボン1 影L') {
        const s = SWAY.ribbon, root = head.fy(1500), len = 260 * S, isTail = /リボン2/.test(n);
        return {
          cell: Math.max(16, Math.round(40 * S)),
          maxDiv: 24,
          deform: (x, y, out) => {
            const t = clamp((y - root) / len, 0, 1);
            bodyT(x + (isTail ? len * s.phi * 0.5 * t * t : 0), y, out);
          },
        };
      }
      if (path === '上半身/リボン') {
        const sway = flexibleBow(L);
        const hasSeam = Boolean(limbs.topwearSeamMeta[n]);
        const knotX = L.x + L.w * 0.50;
        const knotY = L.y + L.h * 0.16;
        const tailStartY = knotY + L.h * 0.10;
        const tailSpan = Math.max(20 * S, L.y + L.h - tailStartY);
        const earSpanX = Math.max(16 * S, L.w * 0.50);
        const tailAmp = Math.min(28 * S, Math.max(12 * S, tailSpan * 0.24));
        const baseFn = bust && L.bustTarget ? topwearMotion(L, LAYERS, bodyT, topwearDeform) : bodyT;
        return {
          cell: Math.max(6, Math.round(12 * S)),
          maxDiv: 32,
          deform: (x, y, out) => {
            baseFn(x, y, out);
            if (hasSeam) applyTopwearSeamFollow(n, x, y, out);
            if (!sway) return;
            const dxK = x - knotX;
            const earU = clamp(Math.abs(dxK) / earSpanX, 0, 1);
            const earZone = 1 - sstep(knotY + L.h * 0.14, knotY + L.h * 0.34, y);
            if (earZone > 0.001 && earU > 0.05) {
              const earW = earZone * earU * earU;
              const sideSgn = dxK >= 0 ? 1 : -1;
              out[0] += sideSgn * bowPhys.lift * earW * L.w * 0.022 - dxK * Math.abs(pose.sinY || 0) * 0.08 * earW;
              out[1] -= bowPhys.lift * earW * L.h * 0.055;
            }
            const tR = clamp((y - tailStartY) / tailSpan, 0, 1);
            if (tR > 0.001) {
              const sideMix = sstep(-L.w * 0.08, L.w * 0.08, dxK);
              const phi = bowPhys.phiL * (1 - sideMix) + bowPhys.phiR * sideMix;
              const bend = Math.pow(tR, 1.55);
              const swayX = phi * tailAmp * bend;
              out[0] += swayX;
              out[1] += -Math.abs(swayX) * 0.14 - bowPhys.lift * L.h * 0.03 * tR;
            }
          },
        };
      }
      const hasSeam = Boolean(limbs.topwearSeamMeta[n]);
      if (L.bustTarget || n === '上衣' || n === '上衣2' || n === '上衣_後' || n === '外套前襟') {
        if (bust) {
          const baseFn = topwearMotion(L, LAYERS, bodyT, topwearDeform);
          return {
            cell: Math.max(14, Math.round(28 * S)),
            maxDiv: hasSeam ? 34 : 28,
            deform: hasSeam
              ? (x, y, out) => { baseFn(x, y, out); applyTopwearSeamFollow(n, x, y, out); }
              : baseFn,
          };
        }
      }
      if (hasSeam) {
        return {
          cell: Math.max(16, Math.round(32 * S)),
          maxDiv: 30,
          deform: (x, y, out) => { bodyT(x, y, out); applyTopwearSeamFollow(n, x, y, out); },
        };
      }
      if (isCollarAccessory(L, HX, R0, CHIN_Y, FACE_H, bust)) {
        const y1060 = head.fy(1060), y1300 = head.fy(1300);
        const topY = L.y, spanH = Math.max(24 * S, L.h);
        const pendAmp = Math.min(28 * S, Math.max(10 * S, spanH * 0.14));
        return {
          owner: 'neck',
          cell: Math.max(10, Math.round(20 * S)),
          maxDiv: 24,
          deform: (x, y, out) => {
            bodyT(x, y, out);
            const w = (1 - sstep(y1060, y1300, y)) * 0.55;
            if (w > 0) {
              const ca = pose.neckCr, sa = pose.neckSr;
              const rx = x - PIV[0], ry = y - PIV[1];
              tmpNeck[0] = PIV[0] + rx * ca - ry * sa + pose.ox;
              tmpNeck[1] = PIV[1] + rx * sa + ry * ca + pose.oy;
              out[0] = lerp(out[0], tmpNeck[0], w);
              out[1] = lerp(out[1], tmpNeck[1], w);
            }
            const tP = clamp((y - topY) / spanH, 0, 1);
            const t2 = tP * tP;
            const dxPend = (neckPend.phi + (pose.sinY || 0) * 0.16) * pendAmp * t2;
            const dyPend = -Math.abs(dxPend) * 0.08;
            out[0] += dxPend;
            out[1] += dyPend;
          },
        };
      }
      return { cell: Math.max(20, Math.round(52 * S)), maxDiv: 20, deform: bodyT };
    }
    if (path === '頭/耳') return { cell: Math.max(10, Math.round(24 * S)), deform: earDeform };
    if (path === '頭/顔/顎裏' || n === '顎裏') {
      return {
        cell: Math.max(10, Math.round(20 * S)),
        maxDiv: 24,
        deform: head.jawUndersideDeform,
        alpha: () => 0.80 * sstep(0.06, 0.24, pose.sinP),
      };
    }
    if (path === '頭/顔/輪郭/前髪影') {
      const src = byName[n.replace('影', '')] || L, root = src.y, len = src.h;
      let s = SWAY[bangsGroup(n)];
      return {
        cell: Math.max(16, Math.round(40 * S)), sel1: FACE,
        deform: (x, y, out) => {
          s = swayByLayer[src.name] || s;
          const t = clamp((y - root) / Math.max(1, len), 0, 1);
          const sx = x + len * (s.phi * 0.7 * Math.pow(t, 1.6) + s.phi2 * 0.5 * t * t * t);
          surfMap(SHELL.bangs, sx, y, out); headPose(out);
        },
      };
    }
    if (path === '頭/顔/輪郭') {
      const isLine = n === '輪郭線';
      const p = skinPart(n === '輪郭ベース' || isLine ? NONE : FACE);
      p.cell = Math.max(10, Math.round((isLine ? 20 : 24) * S));
      const Sh = n === '頬' ? SHADE : SKIN;
      const isBase = n === '輪郭ベース' || isLine;
      p.deform = (x, y, out) => {
        let yy = y;
        const mOpenJaw = mouthRig ? mouthRig.open : clamp(F.mouthOpen, 0, 1);
        if (isBase && mOpenJaw > 0.005 && y > mouthYc0) {
          const maxJaw = mouthRig ? Math.min(3.6 * S, mouthRig.maxH * 0.12) : 3.6 * S;
          const jawDrop = mOpenJaw * maxJaw;
          const span = Math.max(12 * S, CHIN_Y - mouthYc0);
          yy += jawDrop * ((y - mouthYc0) / span);
        }
        surfMap(Sh, x, expression?.wink ? yy + painted.cheekLift(x, yy) : yy, out);
        headPose(out);
      };
      return p;
    }
    if (path === '頭/顔/鼻') return { cell: Math.max(4, Math.round(6 * S)), deform: (x, y, out) => nose.apply(x, y, out) };
    if (n === 'ほくろ') return { cell: Math.max(10, Math.round(20 * S)), sel1: FACE, deform: (x, y, out) => eyes.L.group.apply(x, y, out) };
    if (n === '頬斜線') return { cell: Math.max(12, Math.round(24 * S)), sel1: FACE, deform: (x, y, out) => cheeks[x < HX ? 0 : 1].apply(x, y, out) };
    if (path === '頭/顔') return skinPart(NONE);
    if (path.startsWith('頭/顔/瞳R')) return eyePart(L, 'R');
    if (path.startsWith('頭/顔/瞳L')) return eyePart(L, 'L');
    if (path === '頭/顔/眉毛') return browPart(L, n.endsWith('R') ? 'R' : 'L');
    if (path.startsWith('頭/顔/口')) {
      const mOpenFn = () => clamp(F.mouthOpen, 0, 1);
      if (mouthRig) {
        const mr = mouthRig;
        if (n === '閉口') {
          return {
            cell: Math.max(3, Math.round(5 * S)),
            sel1: FACE,
            deform: (x, y, out) => {
              mouthGroup.apply(x, y, out);
            },
            alpha: () => 1 - sstep(0.025, 0.06, mOpenFn()),
          };
        }
        if (n === '口腔') {
          return {
            cell: Math.max(3, Math.round(5 * S)),
            sel1: FACE,
            deform: (x, y, out) => {
              const u = clamp((x - mr.xa) / mr.span, 0, 1);
              const u0 = mr.sample(mr.U0, u), l0 = mr.sample(mr.L0, u);
              const ut = mr.sample(mr.Ut, u), lt = mr.sample(mr.Lt, u);
              const h0 = Math.max(2, l0 - u0);
              // Tuck upper-teeth edge gently behind 上唇 at small openings so small speech frames show warm cavity instead of a stark white slit.
              const topTuck = (1 - sstep(0.18, 0.72, mr.open)) * Math.min(4.5 * S, h0 * 0.24);
              const utEff = ut - topTuck;
              let yy;
              if (y < u0) {
                yy = utEff + (y - u0) * 0.35;
              } else if (y > l0) {
                yy = lt + (y - l0) * 0.35;
              } else {
                const v = (y - u0) / h0;
                yy = lerp(utEff, lt, v);
              }
              yy = clamp(yy, utEff - 1.5 * S, lt + 1.5 * S);
              mouthGroup.apply(mr.mapX(x), yy, out);
            },
            alpha: () => sstep(0.025, 0.06, mOpenFn()),
          };
        }
        if (n === '下唇') {
          const yBot = L.y + L.h;
          return {
            cell: Math.max(3, Math.round(5 * S)),
            sel1: FACE,
            deform: (x, y, out) => {
              const u = clamp((x - mr.xa) / mr.span, 0, 1);
              const l0 = mr.sample(mr.L0, u), lt = mr.sample(mr.Lt, u);
              const dL = (lt - l0) * mr.cornerWeight(x);
              const w = 1 - sstep(l0, yBot, y);
              mouthGroup.apply(x, y + dL * w, out);
            },
            alpha: () => sstep(0.025, 0.06, mOpenFn()),
          };
        }
        if (n === '上唇') {
          const yTop = L.y;
          return {
            cell: Math.max(3, Math.round(5 * S)),
            sel1: FACE,
            deform: (x, y, out) => {
              const u = clamp((x - mr.xa) / mr.span, 0, 1);
              const u0 = mr.sample(mr.U0, u), ut = mr.sample(mr.Ut, u);
              const dU = (ut - u0) * mr.cornerWeight(x);
              const w = sstep(yTop, Math.max(yTop + 2, u0), y);
              mouthGroup.apply(x, y + dU * w, out);
            },
            alpha: () => sstep(0.025, 0.06, mOpenFn()),
          };
        }
      }
      if (n === '閉口') {
        return {
          cell: Math.max(4, Math.round(7 * S)),
          sel1: FACE,
          deform: (x, y, out) => mouthGroup.apply(x, y, out),
          alpha: () => 1 - sstep(0.03, 0.14, mOpenFn()),
        };
      }
      if (n === '口腔') {
        const openCx = L.x + L.w * 0.5;
        const dxAlign = Math.abs(openCx - mouthCx) > 10 * S ? (mouthCx - openCx) : 0;
        const openTopY = L.y + L.h * 0.22;
        const anchorY = mouthYc0 - L.h * 0.12;
        return {
          cell: Math.max(4, Math.round(7 * S)),
          sel1: FACE,
          deform: (x, y, out) => {
            const O = clamp(mOpenFn(), 0, 1);
            const sx = clamp(F.mouthWidth || 1, 0.62, 1.18);
            const sy = lerp(0.18, 0.98, O);
            mouthGroup.apply(openCx + dxAlign + (x - openCx) * sx, anchorY + (y - openTopY) * sy, out);
          },
          alpha: () => sstep(0.02, 0.14, mOpenFn()),
        };
      }
      if (n === '上唇' || n === '下唇') return null;
    }
    if (path === '頭/中髪') {
      return hairPart(L, 'side', SHELL.midHair || SHELL.side, L.y, L.h);
    }
    if (path === '頭/前髪') {
      if (n === '頭頂発冠') return hairPart(L, null, SHELL.crown, L.y, L.h);
      return hairPart(L, (model.hairRigid || []).includes(n) ? null : bangsGroup(n), CLUMPS ? SHELL.clumpFront : SHELL.bangs, L.y, L.h);
    }
    if (path === '頭/ピン留め') {
      if (n === '頭飾_後') {
        return { cell: Math.max(12, Math.round(28 * S)), deform: (x, y, out) => { surfMap(SHELL.clumpBack, x, y, out); headPose(out); } };
      }
      return model.pinAttach === 'skin'
        ? { cell: Math.max(12, Math.round(30 * S)), deform: (x, y, out) => { surfMap(SKIN, x, y, out); headPose(out); } }
        : { cell: Math.max(12, Math.round(28 * S)), deform: (x, y, out) => { surfMap(SHELL.accessory || SHELL.clumpFront, x, y, out); headPose(out); } };
    }
    if (path === '頭/帽子') return hairPart(L, 'bangs', SHELL.hat, L.y, L.h, HAT_SWAY);
    if (path.startsWith('表情差分')) {
      const key = n.replace(/[RL]$/, '');
      let p;
      if (/ハート|しいたけ|ぐるぐる|闇/.test(n)) p = eyePart(L, L.x + L.w / 2 < HX ? 'R' : 'L');
      else if ((model.diffAttach || {})[key] === 'eye') p = eyeFollowPart(NONE);
      else p = skinPart(/汗|涙/.test(n) ? NONE : FACE);
      const a0 = p.alpha || ONE;
      p.alpha = key === '赤面' ? () => a0() * Math.max(diffW[key] || 0, F.cheek || 0) : () => a0() * (diffW[key] || 0);
      p.diff = key;
      return p;
    }
    return null;
  }

  const draws = [];
  const parts = [];
  const ornaments = head.hairShell && q.get('ornaments') !== '0';
  const mounts = [];
  function addPart(L) {
    const p = classify(L);
    if (!p) return null;
    p.L = L;
    p.mesh = gpu.gridMesh(L, p.cell, p.maxDiv || 0);
    if (ornaments) {
      const kind = L.path === '頭/耳飾' && p.phys ? 'ear'
        : flexibleBow(L) ? 'bow'
        : p.owner === 'neck' ? 'chain'
        : L.path === '頭/中髪' && L.h > 1.8 * FACE_H ? 'braid' : null;
      if (kind === 'bow' || kind === 'chain') {
        const support = parts.find(part => !part.L.hidden && part.L.name === (kind === 'bow' ? 'topwear_base' : '首'));
        if (support) {
          p.mount = mountOrnament(kind, L, p.mesh, support);
          if (p.mount) {
            mounts.push(p);
          }
        }
      } else if (kind) p.volume = ornamentVolume(kind, L, p.mesh, head);
    }
    p.tex = gpu.makeTexture(L.img);
    p.alpha = p.alpha || ONE;
    p.sel1 = p.sel1 || NONE;
    p.sel2 = p.sel2 || NONE;
    parts.push(p);
    return p;
  }

  const hasNativeBlush = Boolean(byName['頬'] || byName['赤面']);
  const blushTex = (() => {
    if (hasNativeBlush) return null;
    const c = document.createElement('canvas');
    c.width = 64; c.height = 64;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 31);
    g.addColorStop(0.0, 'rgba(232, 104, 102, 0.85)');
    g.addColorStop(0.45, 'rgba(235, 118, 114, 0.48)');
    g.addColorStop(0.78, 'rgba(238, 136, 128, 0.14)');
    g.addColorStop(1.0, 'rgba(238, 136, 128, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 64);
    return gpu.makeTexture(c, false);
  })();
  const blushMeshes = blushTex ? [
    gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2])),
    gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2])),
  ] : null;
  const blushPt = [0, 0];
  function drawProceduralBlush() {
    if (!blushTex || !blushMeshes) return;
    const a = clamp(F.cheek || 0, 0, 1) * 0.44;
    if (a <= 0.005) return;
    const rx = R0 * 0.30, ry = R0 * 0.165;
    const specs = [
      { cx: eyes.R.cx - R0 * 0.04, cy: eyes.R.cy + FACE_H * 0.165, g: cheeks[0], m: blushMeshes[0] },
      { cx: eyes.L.cx + R0 * 0.04, cy: eyes.L.cy + FACE_H * 0.165, g: cheeks[1], m: blushMeshes[1] },
    ];
    for (const s of specs) {
      const pos = s.m.pos;
      const pts = [[s.cx - rx, s.cy - ry], [s.cx + rx, s.cy - ry], [s.cx - rx, s.cy + ry], [s.cx + rx, s.cy + ry]];
      for (let i = 0; i < 4; i++) {
        s.g.apply(pts[i][0], pts[i][1], blushPt);
        pos[i * 2] = blushPt[0];
        pos[i * 2 + 1] = blushPt[1];
      }
      gpu.uploadPos(s.m);
      gpu.drawMesh(s.m, blushTex, a, { sel1: FACE });
    }
  }

  const enableCornealGloss = model.cornealGloss === true || (model.cornealGloss !== false && !byName['ハイライト1R']);
  const glossMeshes = {
    R: [gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2])),
        gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2]))],
    L: [gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2])),
        gpu.makeMesh(new Float32Array(8), new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 1, 3, 2]))],
  };
  let lastGlossDraws = 0;

  function drawCornealGloss(key) {
    if (!enableCornealGloss) return;
    const e = eyes[key];
    const ap = e.ke ? e.ke.apert : e.open;
    if (ap <= 0.16) return;
    const alpha = sstep(0.16, 0.34, ap) * (typeof model.cornealGlossAlpha === 'number' ? model.cornealGlossAlpha : 0.85);
    if (alpha <= 0.005) return;
    const rx = e.lrx * 0.16, ry = e.lry * 0.15;
    const j = e.jig;
    const gx = (e.lens ? e.irisPx[0] + e.lrx * e.lens.glintX : e.gx * 16 * S) + j.jx * 1.35 * S;
    const gy = (e.lens ? e.irisPx[1] + e.lry * e.lens.glintY : e.gy * 10 * S) + j.jy * 1.35 * S + (1 - Math.min(e.open, 1)) * 6 * S;
    const spots = [
      { cx: e.cx - e.lrx * 0.28 + gx, cy: e.cy - e.lry * 0.26 + gy, rx, ry, a: alpha },
      { cx: e.cx + e.lrx * 0.24 + gx * 0.8, cy: e.cy + e.lry * 0.28 + gy * 0.8, rx: rx * 0.52, ry: ry * 0.48, a: alpha * 0.65 },
    ];
    const sel = key === 'R' ? EYE_R : EYE_L;
    const tmp = [0, 0];
    for (let si = 0; si < 2; si++) {
      const sp = spots[si], m = glossMeshes[key][si];
      const corners = [
        [sp.cx - sp.rx, sp.cy - sp.ry],
        [sp.cx + sp.rx, sp.cy - sp.ry],
        [sp.cx - sp.rx, sp.cy + sp.ry],
        [sp.cx + sp.rx, sp.cy + sp.ry],
      ];
      for (let ci = 0; ci < 4; ci++) {
        e.group.apply(corners[ci][0], corners[ci][1], tmp);
        m.pos[ci * 2] = tmp[0];
        m.pos[ci * 2 + 1] = tmp[1];
      }
      gpu.uploadPos(m);
      gpu.drawMesh(m, gpu.GLOSS_TEX, sp.a, { sel1: FACE, sel2: sel, clipIris: !!e.lens });
      lastGlossDraws++;
    }
  }

  {
    const diffs = LAYERS.filter((L) => L.path.startsWith('表情差分')).map(addPart).filter(Boolean);
    const irisDiff = (key) => diffs.filter((p) => p.sel2 !== NONE && (key === 'R' ? p.sel2 === EYE_R : p.sel2 === EYE_L));
    const faceDiff = diffs.filter((p) => p.sel2 === NONE);
    let mouthDone = false, diffDone = false;
    const browParts = [];
    const keyDone = {};
    const glossDone = {};
    for (const L of LAYERS) {
      if (L.path.startsWith('表情差分')) continue;
      if (L.name.startsWith('目キー_')) {
        const k = L.name.endsWith('R') ? 'R' : 'L';
        if (enableCornealGloss && !glossDone[k]) { glossDone[k] = true; draws.push({ cornealGloss: k }); }
        if (eyes[k].ke && !keyDone[k]) { keyDone[k] = true; draws.push({ keyEye: k }); }
        continue;
      }
      if (L.path === '頭/顔/口P2L') {
        if (p2lMouth && !mouthDone) { draws.push({ p2lMouth: true }); mouthDone = true; }
        continue;
      }
      if (L.path.startsWith('頭/顔/口')) {
        if (p2lMouth) continue;
        if (keyMouth) {
          if (!mouthDone) { draws.push({ mouth: true }); mouthDone = true; }
          continue;
        }
      }
      if (L.path === '頭/前髪' && !diffDone) {
        diffDone = true;
        for (const p of faceDiff) draws.push({ p });
      }
      const p = addPart(L);
      if (!p) continue;
      draws.push({ p });
      if (L.name === '瞳ベースR' && enableCornealGloss && !glossDone.R) { glossDone.R = true; draws.push({ cornealGloss: 'R' }); }
      if (L.name === '瞳ベースL' && enableCornealGloss && !glossDone.L) { glossDone.L = true; draws.push({ cornealGloss: 'L' }); }
      if (L.name === 'ハイライト1R') for (const d of irisDiff('R')) draws.push({ p: d });
      if (L.name === 'ハイライト1L') for (const d of irisDiff('L')) draws.push({ p: d });
      if (L.path === '頭/顔/眉毛') browParts.push(p);
    }
    const lashOver = q.has('lashOver') ? +q.get('lashOver') : (model.lashOver || 0);
    if (lashOver > 0) for (const k of ['R', 'L']) if (eyes[k].ke) draws.push({ keyEye: k, over: lashOver });
    for (const p of browParts) {
      draws.push({ p, alpha: () => F.browShow * 0.92, tint: Array.isArray(model.browTint) ? model.browTint : null });
    }
  }

  const pFace = parts.find((p) => p.L.name === '輪郭ベース');
  const pWhiteR = parts.find((p) => p.L.name === '白目R');
  const pWhiteL = parts.find((p) => p.L.name === '白目L');
  const pIrisR = parts.find((p) => p.L.name === '瞳ベースR');
  const pIrisL = parts.find((p) => p.L.name === '瞳ベースL');

  const eyeCovers = parts.filter(p => /^(上まぶた肌|[上下]まつ[毛げ]|閉じ目|笑い目)[RL]$/.test(p.L.name) && !p.L.hidden);

  const MV = model.view || {};
  const VIEW = {
    cx: +(q.get('cx') || MV.cx || HX),
    cy: +(q.get('cy') || MV.cy || (FACE_TOP + FACE_H * 0.85)),
    half: (MV.half || 1060 * S) / +(q.get('zoom') || MV.zoom || 1),
  };
  const VIEW0 = Object.assign({}, VIEW);

  const kmT = {}, exMouth = {};
  const kmVow = { a: 0, i: 0, u: 0, e: 0, o: 0, vol: 0 };
  let kmDirect = null;

  function keyMouthStep(dt) {
    if (!keyMouth) return;
    const km = keyMouth, names = km.names;
    if (kmDirect) { km.step(kmDirect, dt, 60); return; }
    const em = (EXPR[exprName] && EXPR[exprName].mouth) || { closed: 1 };
    const k = dt > 1e-5 ? 1 - Math.exp(-dt * 13) : 1;
    let se = 0;
    for (const nm of names) {
      const c0 = exMouth[nm] ?? (nm === 'closed' ? 1 : 0);
      exMouth[nm] = c0 + ((em[nm] || 0) - c0) * k;
      se += exMouth[nm];
    }
    for (const nm of names) kmT[nm] = exMouth[nm] / (se || 1);
    const neg = km.has('he') ? sstep(0.25, 0.8, -(cur.mouthForm - P_OF.mouthForm.def)) : 0;
    if (neg > 0) { for (const nm of names) kmT[nm] *= 1 - neg; kmT.he = (kmT.he || 0) + neg; }
    const v = clamp(kmVow.vol * 1.2, 0, 1);
    const vs = kmVow.a + kmVow.i + kmVow.u + kmVow.e + kmVow.o;
    if (v > 0.01 && vs > 0.01) {
      for (const nm of names) kmT[nm] *= 1 - v;
      for (const c of ['a', 'i', 'u', 'e', 'o']) if (km.has(c)) kmT[c] = (kmT[c] || 0) + v * kmVow[c] / vs;
    } else if (cur.mouthOpen > 0.01 && !Object.keys(em).some((n) => n !== 'closed' && km.K[n] && km.K[n].open)) {
      const O = clamp(cur.mouthOpen, 0, 1);
      const aKey = km.has('small') ? 'small' : 'a';
      const hl = km.has('laugh');
      const wS = O < 0.4 ? O / 0.4 : O < 0.75 ? 1 - (O - 0.4) / 0.35 : 0;
      const wA = O < 0.4 ? 0 : O < 0.75 ? (O - 0.4) / 0.35 : hl ? 1 - (O - 0.75) / 0.25 : 1;
      const wL = O > 0.75 && hl ? (O - 0.75) / 0.25 : 0;
      const tot = Math.min(wS + wA + wL, 1);
      for (const nm of names) kmT[nm] *= 1 - tot;
      kmT[aKey] = (kmT[aKey] || 0) + wS;
      if (km.has('a')) kmT.a = (kmT.a || 0) + wA;
      if (wL) kmT.laugh = (kmT.laugh || 0) + wL;
    }
    km.step(kmT, dt, dt > 1e-5 ? 30 : 1e9);
  }

  let eyeRest = 1;
  const smileSide = { R: 1, L: 1 };
  const browSp = { x: null, v: 0 };
  const GAZE_SPRING = {
    gazeX: { f: 6.2, d: 0.82, r: 0.2, v: 0, pt: null },
    gazeY: { f: 5.8, d: 0.84, r: 0.16, v: 0, pt: null },
  };
  function gazeStep(g, key, dt) {
    const tg = target[key];
    if (g.pt === null) g.pt = tg;
    const b = eyeTune.gazeBounce * user.puru;
    const d = b <= 1 ? lerp(1, g.d, b) : lerp(g.d, 0.5, b - 1);
    const r = g.r * Math.min(b, 1);
    const n = Math.max(1, Math.ceil(dt / (1 / 120))), h = dt / n;
    const tv = dt > 1e-5 ? (tg - g.pt) / dt : 0;
    const om = TAU * g.f;
    for (let i = 0; i < n; i++) {
      g.v += (om * om * (tg - cur[key]) + 2 * d * om * (r * tv - g.v)) * h;
      cur[key] += g.v * h;
    }
    cur[key] = clamp(cur[key], -1.2, 1.2);
    g.pt = tg;
  }

  const rnd = (a, b) => a + Math.random() * (b - a);
  const blink = { next: 1400, steps: null, i: 0, t0: 0 };
  function blinkSteps() {
    const r = Math.random();
    if (r < 0.18) return [[rnd(62, 86), rnd(32, 56), rnd(108, 146), rnd(86, 142)], [rnd(58, 82), rnd(30, 52), rnd(118, 158), 0]];
    if (r < 0.27) return [[rnd(72, 98), rnd(120, 210), rnd(150, 210), 0]];
    return [[rnd(62, 90), rnd(32, 66), rnd(122, 178), 0]];
  }
  const BLINK_ANT = 18, BLINK_POP = 95;
  function autoBlink(time) {
    if (!blink.steps) {
      if (time < blink.next) return 1;
      blink.steps = blinkSteps(); blink.i = 0; blink.t0 = time;
    }
    const s = blink.steps[blink.i], last = blink.i === blink.steps.length - 1;
    let t = time - blink.t0;
    if (t < s[0]) {
      if (t < BLINK_ANT) return 1 + 0.05 * Math.sin(Math.PI * t / BLINK_ANT);
      const u = (t - BLINK_ANT) / Math.max(1, s[0] - BLINK_ANT);
      return 1 - u * u * u;
    }
    t -= s[0];
    if (t < s[1]) return 0;
    t -= s[1];
    if (t < s[2]) return (1 - Math.pow(1 - t / s[2], 3)) * 1.04;
    t -= s[2];
    const tail = last ? BLINK_POP : s[3];
    if (t < tail) return 1 + 0.04 * (1 - smoother(clamp(t / BLINK_POP, 0, 1)));
    if (last) { blink.steps = null; blink.next = time + (Math.random() < 0.2 ? rnd(850, 1500) : rnd(1900, 4600)); return 1; }
    blink.i++; blink.t0 = time;
    return 1;
  }

  let mode = q.get('mode') || 'mouse';
  const mouse = { x: 0, y: 0 };
  let lastPointerMoveMs = -1e9;
  let dragAccX = 0, dragAccY = 0;
  let activeVoice = null;
  const actingEnabled = q.get('acting') !== '0';
  const dynOutlineEnabled = q.get('dynOutline') !== '0';
  const faceInk = Array.isArray(model.faceInk) && model.faceInk.length >= 3 ? model.faceInk : [0.24, 0.19, 0.18];
  const acting = createActingDirector({ enabled: actingEnabled, seed: 2026, painted: Boolean(painted) });
  let extActingOn = false;

  function setExpr(name, immediate = false) {
    if (!EXPR[name]) return;
    exprName = name;
    exprT0 = nowT;
    for (const k of EX_KEYS) { exFrom[k] = ex[k]; exV[k] = 0; }
    if (immediate) stepExpr(0, true);
  }

  function stepExpr(dt, immediate = false) {
    const E = EXPR[exprName] || {};
    const live = tune.exprLive;
    const kFade = immediate || dt <= 1e-5 ? 1 : 1 - Math.exp(-dt * 14);
    const activeDiffs = new Set(E.diffs || []);
    for (const p of parts) {
      if (!p.diff) continue;
      const tg = activeDiffs.has(p.diff) ? 1 : 0;
      diffW[p.diff] = (diffW[p.diff] || 0) + (tg - (diffW[p.diff] || 0)) * kFade;
    }
    const em = typeof E.eyeMul === 'number' ? E.eyeMul : 1;
    const emR = typeof E.eyeMulR === 'number' ? E.eyeMulR : 1;
    const emL = typeof E.eyeMulL === 'number' ? E.eyeMulL : 1;
    const mw = typeof E.mouthWidth === 'number' ? E.mouthWidth : 1;
    ex.eyeMul += (em - ex.eyeMul) * kFade;
    ex.eyeMulR += (emR - ex.eyeMulR) * kFade;
    ex.eyeMulL += (emL - ex.eyeMulL) * kFade;
    ex.mouthWidth += (mw - ex.mouthWidth) * kFade;

    const elapsed = (nowT - exprT0) / 1000;
    for (const k of EX_KEYS) {
      const tg = typeof E[k] === 'number' ? E[k] : 0;
      if (immediate || dt <= 1e-5 || live <= 0 || !EX_DYN[k]) {
        ex[k] += (tg - ex[k]) * kFade;
        exV[k] = 0;
      } else {
        const dyn = EX_DYN[k];
        if (elapsed < dyn.t) continue;
        const om = TAU * dyn.f;
        const damp = lerp(1, dyn.d, Math.min(live, 1));
        const nS = Math.max(1, Math.ceil(dt / 0.008)), hS = dt / nS;
        for (let i = 0; i < nS; i++) {
          exV[k] = (exV[k] || 0) + (om * om * (tg - ex[k]) - 2 * damp * om * (exV[k] || 0)) * hS;
          ex[k] += exV[k] * hS;
        }
      }
    }
  }

  function sampleVoice(tSec) {
    if (!activeVoice || !activeVoice.data) return false;
    const d = activeVoice.data, tr = d.tracks;
    if (!tr || !d.n_frames) return false;
    const idxF = tSec * (d.fps || 30);
    if (idxF < 0 || idxF >= d.n_frames) {
      kmVow.vol = 0;
      target.mouthOpen = 0;
      return false;
    }
    const i0 = clamp(Math.floor(idxF), 0, d.n_frames - 1);
    const i1 = Math.min(i0 + 1, d.n_frames - 1);
    const fr = idxF - i0;
    const get = (k, def = 0) => tr[k] ? lerp(tr[k][i0], tr[k][i1], fr) : def;
    const open = clamp(get('open', 0), 0, 1);
    kmVow.a = get('A', 0);
    kmVow.i = get('I', 0);
    kmVow.u = get('U', 0);
    kmVow.e = get('E', 0);
    kmVow.o = get('O', 0);
    kmVow.vol = open;
    target.mouthOpen = open;
    target.yaw = clamp(get('yawX', 0) * 18, -30, 30);
    target.pitch = clamp(get('nodY', 0) * 14, -25, 25);
    target.roll = clamp(get('tiltZ', 0) * 12, -25, 25);
    target.browY = clamp(get('browY', 0) * 0.7, -1, 1);
    return true;
  }

  async function playVoice(urlJson, urlAudio) {
    stopVoice();
    const data = await (await fetch(urlJson)).json();
    const audio = new Audio(urlAudio);
    audio.crossOrigin = 'anonymous';
    activeVoice = { data, audio, startTimeMs: nowT, playing: true };
    audio.onended = () => {
      if (activeVoice && activeVoice.audio === audio) {
        activeVoice.playing = false;
        kmVow.vol = 0;
        target.mouthOpen = 0;
      }
    };
    try { await audio.play(); } catch (e) { activeVoice.audioFailed = true; }
    return data;
  }

  function stopVoice() {
    if (activeVoice) {
      try { activeVoice.audio.pause(); } catch (e) {}
      activeVoice = null;
      kmVow.vol = 0;
      target.mouthOpen = 0;
    }
  }

  function stepParams(dt, timeMs) {
    nowT = timeMs;
    if (activeVoice && activeVoice.playing) {
      const tSec = activeVoice.audioFailed ? (timeMs - activeVoice.startTimeMs) / 1000 : activeVoice.audio.currentTime;
      if (!sampleVoice(tSec) && activeVoice.audioFailed && tSec > (activeVoice.data.duration || 8)) {
        activeVoice.playing = false;
      }
    } else if (mode === 'mouse') {
      target.yaw = clamp(mouse.x * 26, -30, 30);
      target.pitch = clamp(-mouse.y * 20, -25, 25);
      target.roll = clamp(mouse.x * 8, -25, 25);
      target.bodyX = clamp(mouse.x * 0.35, -1, 1);
      target.gazeX = clamp(mouse.x * 0.85, -1, 1);
      target.gazeY = clamp(mouse.y * 0.75, -1, 1);
    }

    if (idle && mode !== 'manual') {
      const b = autoBlink(timeMs);
      target.eyeR = b;
      target.eyeL = b;
    }

    stepExpr(dt, false);

    for (const p of PARAMS) {
      if (p.key === 'gazeX' || p.key === 'gazeY') {
        gazeStep(GAZE_SPRING[p.key], p.key, dt);
        continue;
      }
      const alpha = dt > 1e-5 ? 1 - Math.exp(-dt * p.k) : 1;
      cur[p.key] += (target[p.key] - cur[p.key]) * alpha;
    }
  }

  const invCanvasW = 1 / ((model.size && model.size[0]) || 2048);
  const invCanvasH = 1 / ((model.size && model.size[1]) || 2048);
  let relightConfig = null;
  const ZERO_ROT = [0, 0, 0];

  const faceCenterUV = (() => {
    if (Array.isArray(model.faceCenterUV) && model.faceCenterUV.length >= 2) return model.faceCenterUV;
    const fL = byName['輪郭ベース'];
    if (!fL || fL.w <= 1 || fL.h <= 1) return [0.5, 0.65];
    const eyeCx = 0.5 * (eyes.R.cx + eyes.L.cx);
    const eyeCy = 0.5 * (eyes.R.cy + eyes.L.cy);
    const noseL = byName['鼻'];
    const noseCy = noseL ? (noseL.y + noseL.h * 0.5) : (eyeCy + R0 * 0.35);
    return [
      clamp((eyeCx - fL.x) / fL.w, 0.25, 0.75),
      clamp((0.5 * (eyeCy + noseCy) - fL.y) / fL.h, 0.35, 0.80),
    ];
  })();
  const restRollRad = (model.headRestRoll || 0) * Math.PI / 180;
  const headCuvRoll = Math.abs(restRollRad) > 1e-4
    ? [head.PIV[0] * invCanvasW, head.PIV[1] * invCanvasH, Math.cos(restRollRad), Math.sin(restRollRad)]
    : null;
  const canvasAspect = invCanvasH / Math.max(1e-6, invCanvasW);
  const portraitFrame = [HX * invCanvasW, (eyes.R.cy + eyes.L.cy) * 0.5 * invCanvasH, FACE_H * invCanvasH];
  const drape = garmentMotion();
  const gbufDraws = [];
  const splitTorso = model.layers.some(l => /^上衣2?$/.test(l.name));
  for (const d of draws) {
    if (!d.p) continue;
    const p = d.p, L = p.L;
    d.hair = /^(結び髪|後ろ髪|頭\/中髪|頭\/前髪|頭\/帽子|頭\/ピン留め|頭\/顔\/輪郭\/前髪影)/.test(L.path);
    if (L.blend === 'multiply') continue;
    if (/^頭\/顔\//.test(L.path || '') && L.name !== '輪郭ベース' && L.name !== '顎裏') continue;
    L.runtime ??= runtimeIR(L, model.size?.[1] || 2048);
    const isHeadLayer = L.runtime.authored ? L.runtime.attach.frame === 'head' : /^頭\//.test(L.path || '') || /^(前髪|中髪|後ろ髪|結び髪)/.test(L.path || '');
    const isFaceBase = L.name === '輪郭ベース';
    const isNeckSkin = L.name === '首' || L.name === '顎裏' || L.path === '頭/耳';
    const ir = L.runtime;
    const isHairMat = ir.domain === 'hair';
    const isAccessory = ir.domain === 'metal' || ir.domain === 'dielectric';
    const isFrontHair = L.path === '頭/前髪' || L.path === '頭/中髪' || /^(前髪|中髪|横髪|横前髪|中央前髪)/.test(L.name || '');
    const isFrontDetail = isFrontDetailLayer(L, hasDedicatedBowLayer);
    const frontRelief = isFrontHair || isAccessory || isFrontDetail;
    const matType = isFaceBase ? 3 : isNeckSkin ? 2 : isHairMat ? 1 : ir.domain === 'skin' || ir.domain === 'eye' ? 4 : 0;
    if (L.form) gpu.setLayerSurface(p.tex, L.form, L.strand);
    const rect = [L.x * invCanvasW, L.y * invCanvasH, L.w * invCanvasW, L.h * invCanvasH];
    const options = {
      sel2: p.sel2, excludeFace: L.path === '頭/耳飾', matType,
      piping: !ir.authored && L.name === 'topwear_front_detail' && !ir.finish && L.rigidity !== 'rigid',
      ir, clothRole: ir.role,
      torso: splitTorso && isTorsoLayer(L),
      faceCenter: isFaceBase ? faceCenterUV : null,
      portraitFrame, cuvRoll: isHeadLayer ? headCuvRoll : null, canvasAspect, isAccessory, frontRelief,
      layerAspect: L.w / Math.max(1, L.h),
    };
    p.ir = ir;
    p.clothRole = options.clothRole;
    gbufDraws.push({ d, rect, options, isHeadLayer });
  }
  const deformationOrder = bindCloth(parts, waistY, BODY_BOTTOM, FACE_H);
  const orders = shadowOrders(gbufDraws.map(({ d }) => d.p.L));
  gbufDraws.forEach(({ options }, i) => { options.shadowOrder = orders[i]; });

  function deformPart(p, o) {
    const m = p.mesh;
    if (p.deformMesh) {
      p.deformMesh(m);
    } else {
      const r = m.rest, d = m.pos;
      for (let k = 0; k < m.n; k++) {
        p.deform(r[k * 2], r[k * 2 + 1], o);
        d[k * 2] = o[0];
        d[k * 2 + 1] = o[1];
      }
    }
  }

  function renderFrame(timeMs, dt, skipDraw = false, cue = null) {
    frameT = timeMs;
    poseRevision++;
    for (const p of PARAMS) F[p.key] = cur[p.key];
    F._actingBreath = undefined;
    F._actingRebound = undefined;
    let act = null;
    if (actingEnabled && (mode !== 'manual' || extActingOn)) {
      const lanOnNow = Boolean(relightConfig && relightConfig.enabled && relightConfig.lantern && relightConfig.lantern.strength > 0.05);
      const ptrActive = lanOnNow || ((timeMs - lastPointerMoveMs) < 2200 && Math.hypot(mouse.x, mouse.y) > 0.08);
      act = acting.step(dt, timeMs, {
        idle,
        pointerActive: ptrActive,
        speaking: Boolean(activeVoice && activeVoice.playing),
        externalDirector: mode === 'manual',
      });
      F._actingBreath = act.breath;
      F._actingRebound = act.rebound;
      if (!lanOnNow) {
        F.yaw = clamp(F.yaw + act.yaw, -30, 30);
        F.pitch = clamp(F.pitch + act.pitch, -25, 25);
        F.roll = clamp(F.roll + act.roll, -45, 45);
        F.gazeX = clamp(F.gazeX + act.gazeX, -1, 1);
        F.gazeY = clamp(F.gazeY + act.gazeY, -1, 1);
      }
      F.irisSize = clamp(F.irisSize + act.irisSize, -1, 1);
      F.eyeR *= act.eyeMul;
      F.eyeL *= act.eyeMul;
      F.eyeSmile = clamp(F.eyeSmile + act.eyeSmile, 0, 1);
      F.eyeTilt = clamp(F.eyeTilt + act.eyeTilt, -1, 1);
      F.browY = clamp(F.browY + act.browY, -1.2, 1.2);
      F.browAngle = clamp(F.browAngle + act.browAngle, -1.2, 1.2);
      F.cheek = clamp(F.cheek + act.cheek, 0, 1);
      F.mouthForm = clamp(F.mouthForm + act.mouthForm, -1.2, 1.2);
      F.mouthOpen = clamp(F.mouthOpen + act.mouthOpen, 0, 1);
      if (act.blinkTrig && !blink.steps) {
        blink.steps = blinkSteps();
        blink.i = 0;
        blink.t0 = timeMs;
      }
    }
    const lookDown = 1 - 0.05 * clamp((-cur.pitch / 25) * tune.downMax / 31, 0, 1)
      - 0.07 * clamp(cur.gazeY, 0, 1)
      - 0.045 * Math.abs(clamp(cur.gazeX, -1, 1));
    F.eyeR *= ex.eyeMul * ex.eyeMulR * lookDown;
    F.eyeL *= ex.eyeMul * ex.eyeMulL * lookDown;
    eyeRest = ex.eyeMul * lookDown;
    F.eyeSmile = clamp(F.eyeSmile + ex.eyeSmile, 0, 1);

    const eo = (cur.eyeR + cur.eyeL) / 2;
    const eyeLinkT = -0.2 * clamp(1 - eo, 0, 1) + 1.6 * Math.max(eo - 1, 0);
    let eyeLink = eyeLinkT;
    const bb = tune.browBounce;
    if (bb > 0) {
      const tg = eyeLinkT * (1 + 0.5 * Math.min(bb, 1));
      if (browSp.x === null) { browSp.x = tg; browSp.v = 0; }
      if (dt > 1e-5) {
        const om = TAU * 4.6, d = bb <= 1 ? lerp(1, 0.42, bb) : lerp(0.42, 0.28, bb - 1);
        const nS = Math.max(1, Math.ceil(dt / 0.008)), hS = dt / nS;
        for (let i = 0; i < nS; i++) {
          browSp.v += (om * om * (tg - browSp.x) - 2 * d * om * browSp.v) * hS;
          browSp.x += browSp.v * hS;
        }
      }
      eyeLink = browSp.x;
    } else {
      browSp.x = null;
    }
    const browLink = tune.link * (0.22 * Math.max(-F.gazeY, 0) - 0.1 * Math.max(F.gazeY, 0) + eyeLink);
    F.browY = clamp(F.browY + ex.browY + browLink, -1.2, 1.2);
    F.browAngle = clamp(F.browAngle + ex.browAngle, -1.2, 1.2);
    F.browShow = clamp(F.browShow + ex.browShow, 0, 1);
    F.eyeTilt = clamp(F.eyeTilt + ex.eyeTilt, -1, 1);
    F.eyeJito = clamp(F.eyeJito + ex.eyeJito, 0, 1);
    F.eyeShut = clamp(F.eyeShut + ex.eyeShut, 0, 1);
    F.irisSize = clamp(F.irisSize + ex.irisSize, -1, 1);
    F.cheek = clamp(F.cheek + ex.cheek, 0, 1);
    F.browForm = clamp(F.browForm + ex.browForm, -1.2, 1.2);
    F.mouthOpen = clamp(F.mouthOpen + ex.mouthOpen, 0, 1);
    F.mouthForm = clamp(F.mouthForm + ex.mouthForm, -1.2, 1.2);
    F.mouthWidth = F.mouthWidth * ex.mouthWidth;

    updateHeadPose(F.yaw, F.pitch, F.roll, idle, timeMs, dt, F, user.body);
    const inhale = limbDrive.active ? 2 * limbDrive.breathRaw - 1 : F._actingBreath;
    const rebound = limbDrive.active ? limbDrive.rebound : F._actingRebound;
    phys.step(dt, { eyes: physicsEyes, eyeRest, idle, exprName, dragAccX, dragAccY, inhale, rebound });
    stepLimbs(dt, timeMs);
    const drive = F.bodyX + F.bodyZ*0.30 + F.yaw/110 + (limbDrive.active ? (limbDrive.dragNormX || 0)*0.35 : 0);
    drape.step(dt, timeMs, drive, gpu.garmentStrength() * user.body,
      idle || limbDrive.active ? 1 : 0);
    stepBust(dt);
    stepBow(dt, timeMs);
    dragAccX *= Math.exp(-dt * 18);
    dragAccY *= Math.exp(-dt * 18);

    if (painted) {
      // Next frame's pupil springs must see the unmodified gaze and blink.
      const native = key => ({ jig: eyes[key].jig, open: F['eye' + key], gx: F.gazeX, gy: F.gazeY });
      const base = { R: native('R'), L: native('L') };
      expression = painted.step(dt, cue, act, F, eyeRest, p2lMouthParams);
      physicsEyes = expression ? base : eyes;
      diffW[art.layer.name] = expression?.blush ?? 0;
    }
    eyes.R.lift = eyes.L.lift = tune.link * (0.03 * clamp(F.mouthForm, 0, 1) + 0.022 * clamp(F.mouthOpen, 0, 1));
    eyes.R.update(F.eyeR, F.eyeSmile * smileSide.R, F.gazeX, F.gazeY);
    eyes.L.update(F.eyeL, F.eyeSmile * smileSide.L, F.gazeX, F.gazeY);
    eyes.R.irisPx = irisOffset(eyes.R, eyes.L);
    eyes.L.irisPx = irisOffset(eyes.L, eyes.R);
    brows.R.update(); brows.L.update(); nose.update(); pinGroup.update(); cheeks[0].update(); cheeks[1].update();
    mouthGroup.update();
    if (mouthRig) mouthRig.update();
    if (keyMouth) { keyMouthStep(dt); keyMouth.update(); }

    const aspect = Math.max(1, canvas.width) / Math.max(1, canvas.height);
    const view4 = [VIEW.cx, VIEW.cy, 1 / (VIEW.half * aspect), 1 / VIEW.half];
    const useRelight = Boolean(relightConfig && relightConfig.enabled);
    const fx = relightConfig?.matfx;
    const medium = resolveMedium(fx);
    const depthEyes = Boolean(useRelight && medium === MEDIUM.OPTICS && fx?.irisDepth === true &&
      fx.enabled && fx.eye > 0.01 && pIrisR && pIrisL && pWhiteR && pWhiteL);
    if (depthEyes) {
      relightConfig.tick?.(timeMs / 1000, dt);
      const lamp = relightConfig.lantern;
      const pos = [0, 0];
      for (const e of [eyes.R, eyes.L]) {
        const lens = irisLens(pose.sinY, pose.sinP, e.gx, e.gy, e.ke ? e.ke.apert : e.open);
        lens.glintX = 0.38 * lens.x;
        lens.glintY = 0.38 * lens.y;
        if (lamp?.strength > 0) {
          e.group.apply(e.cx + e.irisPx[0], e.cy + e.irisPx[1], pos);
          const dx = (lamp.x - 0.5 - (pos[0] - VIEW.cx) * view4[2] * 0.5) * aspect;
          const dy = lamp.y - 0.5 - (pos[1] - VIEW.cy) * view4[3] * 0.5;
          const tracking = 0.15 * lens.gate * lamp.strength / Math.hypot(dx, dy, 0.20);
          lens.glintX += dx * tracking;
          lens.glintY += dy * tracking;
        }
        e.lens = lens;
      }
      const { R, L } = eyes;
      const view = R.lens.gate >= L.lens.gate ? R.lens : L.lens;
      relightConfig.irisLens = [view.x, view.y, R.lens.gate, L.lens.gate];
    } else {
      eyes.R.lens = eyes.L.lens = null;
      if (relightConfig) relightConfig.irisLens = null;
    }
    if (!skipDraw) gpu.beginFrame(view4, useRelight);

    const o = [0, 0];
    for (const p of deformationOrder) {
      if (p !== pFace && p !== pWhiteR && p !== pWhiteL) {
        if ((p.L.hidden && !p.diff) || (p.diff && p.alpha() <= 0.003)) continue;
      }
      if (p.mount) p.mount(dt, user.body);
      else deformPart(p, o);
      if (p.volume) p.volume();
      if (p.clothRole) drape.apply(p.mesh, p.L, p.clothRole, p.ir, p.freedom);
      if (!skipDraw) gpu.uploadPos(p.mesh);
    }
    if (skipDraw) return;

    gpu.beginMaskPass();
    if (pFace) gpu.drawMask(0, pFace.mesh, pFace.tex, 1);
    if (pWhiteR) gpu.drawMask(1, pWhiteR.mesh, pWhiteR.tex, pWhiteR.alpha());
    if (pWhiteL) gpu.drawMask(2, pWhiteL.mesh, pWhiteL.tex, pWhiteL.alpha());
    if (pIrisR) gpu.drawMask(3, pIrisR.mesh, pIrisR.tex, pIrisR.alpha());
    if (pIrisL) gpu.drawMask(3, pIrisL.mesh, pIrisL.tex, pIrisL.alpha());
    if (depthEyes) {
      for (const p of eyeCovers) gpu.drawMask(4, p.mesh, p.tex, p.alpha() * (p.L.opacity ?? 1));
    }
    gpu.endMaskPass();

    lastGlossDraws = 0;
    for (const d of draws) {
      if (soloGroup) {
        if (d._grp === undefined) d._grp = drawGroupOf(d);
        if (d._grp !== soloGroup) { d.frameAlpha = 0; continue; }
      }
      if (d.cornealGloss) {
        drawCornealGloss(d.cornealGloss);
        continue;
      }
      if (d.p2lMouth) {
        if (p2lMouth) p2lMouth.draw();
        continue;
      }
      if (d.mouth) {
        if (keyMouth) gpu.makeLayer(keyMouth.draw, FACE, NONE, 1);
        continue;
      }
      if (d.keyEye) {
        const ke = eyes[d.keyEye].ke;
        const free = tune.lash > 0 ? NONE : FACE;
        if (d.over) {
          if (showHair) gpu.makeLayer(() => ke.drawLash(0), free, NONE, d.over);
          continue;
        }
        ke.drawUnder(model.eyeLineClip ? FACE : free, NONE);
        if (Array.isArray(model.lidShadow)) {
          gpu.makeLayer(() => ke.drawLash(model.lidShadow[0] * S), d.keyEye === 'R' ? EYE_R : EYE_L, FACE, model.lidShadow[1]);
        }
        gpu.makeLayer(() => ke.drawLash(0), free, NONE, 1);
        continue;
      }
      const p = d.p, L = p.L;
      if (!showHair && d.hair) { d.frameAlpha = 0; continue; }
      const a = (d.alpha ? d.alpha() : p.alpha() * (L.hidden && !p.diff ? 0 : 1)) * (L.opacity ?? 1);
      d.frameAlpha = a;
      if (a <= 0.003) continue;
      gpu.drawMesh(p.mesh, p.tex, a, {
        irisRay: p.irisEye?.lens,
        clipIris: !!p.innerEye?.lens,
        multiply: L.blend === 'multiply',
        sel1: p.lashFree && tune.lash > 0 ? NONE : p.sel1,
        sel2: p.sel2,
        excludeFace: L.path === '頭/耳飾',
        tint: d.tint || null,
      });
      if (L.name === '輪郭ベース') {
        drawProceduralBlush();
      }
      if (dynOutlineEnabled && L.name === '輪郭ベース') {
        const ptEye = [0, 0], ptChin = [0, 0];
        surfMap(SKIN, HX, head.PY, ptEye); headPose(ptEye);
        surfMap(SKIN, HX, CHIN_Y, ptChin); headPose(ptChin);
        const toScrY = (wy) => 0.5 - (-(wy - view4[1]) * view4[3]) * 0.5;
        const scrEyeY = toScrY(ptEye[1]);
        const scrChinY = toScrY(ptChin[1]);
        const jawStart = clamp(scrEyeY + 0.08 * (scrChinY - scrEyeY), 0, 1);
        const jawEnd = clamp(scrEyeY + 0.36 * (scrChinY - scrEyeY), jawStart + 0.01, 1);
        const yawRatio = clamp(Math.abs(pose.sinY) / 0.24, 0, 1);
        const outAlpha = model.faceOutlineless ? (0.28 + 0.26 * yawRatio) : (0.14 + 0.56 * yawRatio);
        const strokePx = Math.max(model.faceOutlineless ? 0.95 : 1.15, (model.faceOutlineless ? 1.15 : 1.50) * (canvas.height / 1080));
        const fPos = p.mesh.pos;
        let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
        for (let i = 0; i < fPos.length; i += 2) {
          const fx = fPos[i], fy = fPos[i + 1];
          if (fx < minX) minX = fx;
          if (fx > maxX) maxX = fx;
          if (fy < minY) minY = fy;
          if (fy > maxY) maxY = fy;
        }
        const padX = (strokePx * 4) / Math.max(2, canvas.width) * 2;
        const padY = (strokePx * 4) / Math.max(2, canvas.height) * 2;
        const x0 = clamp((minX - view4[0]) * view4[2] - padX, -1, 1);
        const x1 = clamp((maxX - view4[0]) * view4[2] + padX, -1, 1);
        const y0 = clamp((minY - view4[1]) * view4[3] - padY, -1, 1);
        const y1 = clamp((maxY - view4[1]) * view4[3] + padY, -1, 1);
        if (x1 > x0 && y1 > y0) {
          gpu.drawFaceOutline(faceInk, outAlpha, strokePx, jawStart, jawEnd, [x0, y0, x1, y1]);
        }
      }
    }

    if (useRelight && gpu.beginGbufPass(medium)) {
      const hYaw = clamp(pose.sinY || 0, -0.5, 0.5) * 0.72;
      const hPitch = clamp(pose.sinP || 0, -0.45, 0.45) * 0.65;
      const hRoll = clamp(pose.neckSr || 0, -0.4, 0.4) * 0.65;
      const headRot = [hYaw, hPitch, hRoll];
      const bodyRot = [hYaw * 0.18, hPitch * 0.12, hRoll * 0.15];
      for (const { d, rect, options, isHeadLayer } of gbufDraws) {
        if (d.frameAlpha <= 0.004) continue;
        const p = d.p;
        options.sel1 = p.lashFree && tune.lash > 0 ? NONE : p.sel1;
        options.opacity = d.frameAlpha;
        gpu.drawGbufMesh(p.mesh, p.tex, rect, isHeadLayer ? headRot : bodyRot, options);
      }
      gpu.endGbufPass();
    }

    if (useRelight) {
      if (!depthEyes && typeof relightConfig.tick === 'function') relightConfig.tick(timeMs / 1000, dt);
      relightConfig.parallaxX = clamp(-(pose.sinY || 0) * 0.024, -0.022, 0.022);
      relightConfig.parallaxY = clamp((pose.sinP || 0) * 0.018, -0.018, 0.018);
      relightConfig.headState = [pose.sinY || 0, pose.sinP || 0, pose.neckSr || 0, 0.5 * (eyes.R.open + eyes.L.open)];
      const curWind = phys.getWind ? phys.getWind() : [0, 0];
      relightConfig.wind = [curWind[0] || 0, curWind[1] || 0];
      const eyeUvBox = (part) => {
        if (!part || !part.mesh || !part.mesh.n) return [0, 0, 0.01, 0.01];
        const pos = part.mesh.pos;
        let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
        for (let k = 0; k < part.mesh.n; k++) {
          const px = pos[k * 2], py = pos[k * 2 + 1];
          if (px < x0) x0 = px; if (px > x1) x1 = px;
          if (py < y0) y0 = py; if (py > y1) y1 = py;
        }
        const cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
        const rx = Math.max(4, 0.5 * (x1 - x0)), ry = Math.max(4, 0.5 * (y1 - y0));
        return [
          0.5 + (cx - view4[0]) * view4[2] * 0.5,
          0.5 + (cy - view4[1]) * view4[3] * 0.5,
          Math.max(0.003, rx * view4[2] * 0.5),
          Math.max(0.003, ry * view4[3] * 0.5),
        ];
      };
      const ebR = eyeUvBox(pIrisR);
      const ebL = eyeUvBox(pIrisL);
      relightConfig.eyeCenters = [ebR[0], ebR[1], ebL[0], ebL[1]];
      relightConfig.eyeRadii = [ebR[2], ebR[3], ebL[2], ebL[3]];
      relightConfig.zoomScale = VIEW0.half / Math.max(1, VIEW.half);
      relightConfig.dtSec = dt || 0;
      gpu.endFrame(relightConfig);
    } else {
      gpu.endFrame();
    }
  }

  let rafId = 0, lastRaf = 0, running = false;
  function loop(t) {
    if (!running) return;
    const dt = lastRaf ? Math.min((t - lastRaf) / 1000, 0.05) : 1 / 60;
    lastRaf = t;
    stepParams(dt, t);
    renderFrame(t, dt, false);
    rafId = requestAnimationFrame(loop);
  }

  function start() {
    if (running) return;
    running = true;
    lastRaf = 0;
    rafId = requestAnimationFrame(loop);
  }

  function stop() {
    running = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
  }

  function setPointer(nx, ny) {
    if (!Number.isFinite(nx) || !Number.isFinite(ny)) return;
    if (Math.hypot(nx - mouse.x, ny - mouse.y) > 0.004) lastPointerMoveMs = nowT;
    mouse.x = clamp(nx, -1, 1);
    mouse.y = clamp(ny, -1, 1);
  }

  function triggerActing(zone, side = 1) {
    acting.triggerReaction(zone, nowT, side);
    if (zone === 'pat') phys.injectImpulse(0, -140, 190);
    else if (zone === 'cheek') phys.injectImpulse(-side * 160, -60, 90);
    else if (zone === 'shoulder') phys.injectImpulse(side * 220, -180, 260);
  }

  function triggerBounce(strength = 1.0) {
    phys.injectImpulse((Math.random() - 0.5) * 180 * strength, -340 * strength, 420 * strength);
  }

  function applyDragDelta(dxPx, dyPx, dtSec = 1 / 60) {
    if (!Number.isFinite(dxPx) || !Number.isFinite(dyPx) || !Number.isFinite(dtSec)) return;
    const scale = 12 / Math.max(dtSec, 0.008);
    dragAccX = clamp(dxPx * scale, -16000, 16000);
    dragAccY = clamp(dyPx * scale, -12000, 12000);
    phys.injectImpulse(dxPx * 18, dyPx * 14, 0);
  }

  function setPoseImmediate(p = {}) {
    mode = 'manual';
    if (typeof p.idle === 'boolean') idle = p.idle;
    if (typeof p.expr === 'string') setExpr(p.expr, true);
    applyPose(p, target, cur, true);
    if (p.mouthKey && keyMouth) {
      kmDirect = typeof p.mouthKey === 'string' ? { [p.mouthKey]: 1 } : p.mouthKey;
    } else if (p.mouthKey === null) {
      kmDirect = null;
    }
    stepExpr(0, true);
    renderFrame(nowT, 0, false);
  }

  function simulateSteps(totalSec, fps = 60, fn = null) {
    stop();
    const dt = 1 / fps;
    const steps = Math.max(1, Math.round(totalSec * fps));
    for (let i = 0; i < steps; i++) {
      nowT += dt * 1000;
      if (fn) fn(i * dt, i, steps);
      stepParams(dt, nowT);
      renderFrame(nowT, dt, i < steps - 1);
    }
    return phys.getTelemetry();
  }

  function stepExternal(dt, timeMs, ext = {}, doDraw = true) {
    if (!Number.isFinite(dt) || dt < 0 || !Number.isFinite(timeMs)) return;
    nowT = timeMs;
    mode = 'manual';
    extActingOn = !!ext.acting;
    if (typeof ext.idle === 'boolean') idle = ext.idle;
    if (ext.p2lMouthParams) assignDrive(p2lMouthParams, ext.p2lMouthParams);
    limbDrive.rebound = undefined;
    if (ext.limbDrive) assignDrive(limbDrive, ext.limbDrive);
    applyPose(ext, target, cur, ext.immediate);
    if (!ext.immediate) {
      for (const pr of PARAMS) {
        if (pr.key === 'gazeX' || pr.key === 'gazeY') {
          gazeStep(GAZE_SPRING[pr.key], pr.key, dt);
          continue;
        }
        const alpha = dt > 1e-5 ? 1 - Math.exp(-dt * pr.k) : 1;
        cur[pr.key] += (target[pr.key] - cur[pr.key]) * alpha;
      }
    } else {
      cur.gazeX = target.gazeX;
      cur.gazeY = target.gazeY;
    }
    stepExpr(dt, !!ext.immediate);
    renderFrame(timeMs, dt, !doDraw, ext.expression);
  }

  function reset() {
    nowT = 0;
    frameT = 0;
    lastRaf = 0;
    exprName = '通常';
    exprT0 = -1e9;
    ex.eyeMul = 1; ex.mouthWidth = 1; ex.eyeMulR = 1; ex.eyeMulL = 1;
    for (const k of EX_KEYS) { ex[k] = 0; exV[k] = 0; exFrom[k] = 0; }
    for (const k in diffW) diffW[k] = 0;
    for (const p of PARAMS) target[p.key] = cur[p.key] = F[p.key] = P_OF[p.key].def;
    eyeRest = 1;
    browSp.x = null; browSp.v = 0;
    GAZE_SPRING.gazeX.v = 0; GAZE_SPRING.gazeX.pt = null;
    GAZE_SPRING.gazeY.v = 0; GAZE_SPRING.gazeY.pt = null;
    blink.next = 1400; blink.steps = null; blink.i = 0; blink.t0 = 0;
    mouse.x = 0; mouse.y = 0;
    dragAccX = 0; dragAccY = 0;
    limbs.reset();
    drape.reset();
    if (bust) {
      bust.rx = bust.ry = bust.rvx = bust.rvy = 0;
      bust.lx = bust.ly = bust.lvx = bust.lvy = 0;
      bust.prevBounceY = bust.prevSway = bust.prevBreath = bust.prevYaw = bust.prevPitch = 0;
    }
    bowPhys.phiL = bowPhys.vL = bowPhys.phiR = bowPhys.vR = bowPhys.lift = bowPhys.vLift = 0;
    bowPhys.prevRoll = bowPhys.prevSway = bowPhys.prevBreath = bowPhys.prevYaw = 0;
    neckPend.phi = neckPend.w = neckPend.prevSway = neckPend.prevRoll = 0;
    kmVow.a = kmVow.i = kmVow.u = kmVow.e = kmVow.o = kmVow.vol = 0;
    kmDirect = null;
    for (const k in exMouth) delete exMouth[k];
    for (const k in p2lMouthParams) p2lMouthParams[k] = 0;
    for (const p of mounts) p.mount.reset();
    head.reset();
    phys.reset(eyes);
    acting.reset();
    painted?.reset();
    expression = null;
    physicsEyes = eyes;
    extActingOn = false;
    if (gpu.resetParticles) gpu.resetParticles();
  }

  function dispose() {
    stop();
    stopVoice();
    for (const bmp of bitmaps) { try { bmp.close(); } catch (_) {} }
    bitmaps.length = 0;
    gpu.dispose();
  }

  const physPartsById = {};
  for (const p of parts) {
    if (p.phys && p.phys.id) physPartsById[p.phys.id] = p;
  }

  function getSkeletonOverlay() {
    const pt = [0, 0];
    const evalBody = (x, y) => { bodyT(x, y, pt); return [pt[0], pt[1]]; };
    const evalHead = (x, y) => { surfMap(SKIN, x, y, pt); headPose(pt); return [pt[0], pt[1]]; };

    const collarY = CHIN_Y + 0.24 * FACE_H;
    const chestY = lerp(collarY, waistY, 0.48);
    const pelvisY = Math.min(BODY_BOTTOM - 28 * S, waistY + 0.28 * (BODY_BOTTOM - waistY));
    const spine = [
      evalBody(HX, collarY),
      evalBody(HX, chestY),
      evalBody(HX, waistY),
      evalBody(HX, pelvisY),
    ];

    const headRig = {
      piv: [PIV[0] + pose.ox, PIV[1] + pose.oy],
      collar: spine[0],
      chin: evalHead(HX, CHIN_Y),
      center: evalHead(HX, FACE_TOP + 0.52 * FACE_H),
      crown: evalHead(HX, FACE_TOP + 0.04 * FACE_H),
      sideL: evalHead(HX - R0 * 0.92, FACE_TOP + 0.50 * FACE_H),
      sideR: evalHead(HX + R0 * 0.92, FACE_TOP + 0.50 * FACE_H),
    };

    const armBones = limbs.arms.map((a) => {
      const pSh = [0, 0], pEl = [0, 0], pWr = [0, 0], pTip = [0, 0];
      armDeform(a, a.shX, a.shY, pSh);
      armDeform(a, a.elX, a.elY, pEl);
      armDeform(a, a.wrX, a.wrY, pWr);
      armDeform(a, a.tipX, a.tipY, pTip);
      const restTip = [0, 0], restEl = [0, 0];
      bodyT(a.tipX, a.tipY, restTip);
      bodyT(a.elX, a.elY, restEl);
      a.lastWristDx = +(pTip[0] - restTip[0]).toFixed(2);
      a.lastWristDy = +(pTip[1] - restTip[1]).toFixed(2);
      return {
        side: a.side,
        joints: [pSh, pEl, pWr, pTip],
        theta1Deg: +(a.theta1 * 180 / Math.PI).toFixed(2),
        theta2Deg: +(a.theta2 * 180 / Math.PI).toFixed(2),
        theta3Deg: +(a.theta3 * 180 / Math.PI).toFixed(2),
        elbowDispPx: +Math.hypot(pEl[0] - restEl[0], pEl[1] - restEl[1]).toFixed(2),
        wristDx: a.lastWristDx,
        wristDy: a.lastWristDy,
      };
    });
    const wideSleeveBones = limbs.wideSleeves.map((ws) => {
      const p0 = [0, 0], p1 = [0, 0], p2 = [0, 0];
      const midX = ws.pivX + ws.side * 0.55 * R0;
      const tipX = ws.side < 0 ? ws.x0 + 0.16 * ws.w : ws.x0 + 0.84 * ws.w;
      wideSleeveDeform(ws, ws.pivX, ws.pivY, p0);
      wideSleeveDeform(ws, midX, ws.y0 + 0.52 * ws.h, p1);
      wideSleeveDeform(ws, tipX, ws.y0 + 0.88 * ws.h, p2);
      return {
        side: ws.side,
        name: ws.name,
        joints: [p0, p1, p2],
        phi1Deg: +(ws.phi1 * 180 / Math.PI).toFixed(2),
        phi2Deg: +(ws.phi2 * 180 / Math.PI).toFixed(2),
      };
    });

    const hairBones = [];
    if (CLUMPS) {
      for (const [nm, info] of Object.entries(CLUMPS)) {
        const fn = CLUMP_DEF[nm];
        if (!fn) continue;
        const sts = info.field && Array.isArray(info.strands) ? info.strands : [info];
        for (let si = 0; si < sts.length; si++) {
          const st = sts[si];
          if (!st.root || !st.tip) continue;
          const r = st.root, tp = st.tip;
          const joints = [];
          for (let k = 0; k <= 4; k++) {
            const u = k / 4;
            const p = [0, 0];
            fn(lerp(r[0], tp[0], u), lerp(r[1], tp[1], u), p);
            joints.push(p);
          }
          hairBones.push({ name: `${nm}_${si}`, grp: st.g || info.g || 'front', joints });
        }
      }
    }

    const pendulums = [];
    for (const s of PHYS) {
      const pp = physPartsById[s.id];
      if (!pp) continue;
      const p0 = [0, 0], p1 = [0, 0];
      pp.deform(s.px, s.py, p0);
      pp.deform(s.px, s.py + s.len * (s.type === 'sprout' ? -1 : 1), p1);
      pendulums.push({ id: s.id, label: s.label || s.id, root: p0, tip: p1 });
    }

    const env = head.getSafeEnvelope();
    const cd = env && env.cardinalDeg;
    const safeEnv = cd ? {
      yawMinDeg: cd.left,
      yawMaxDeg: cd.right,
      pitchMinDeg: cd.down,
      pitchMaxDeg: cd.up,
    } : null;

    const bustOverlay = bust ? (() => {
      const pR = [0, 0], pL = [0, 0], pClavL = [0, 0], pClavR = [0, 0];
      topwearDeform(bust.r.cx, bust.r.cy, pR);
      topwearDeform(bust.l.cx, bust.l.cy, pL);
      bodyT(bust.r.cx - bust.r.rx * 1.4, bust.shoulderY, pClavL);
      bodyT(bust.l.cx + bust.l.rx * 1.4, bust.shoulderY, pClavR);
      return {
        clavL: pClavL,
        clavR: pClavR,
        r: [pR[0], pR[1], bust.r.rx, bust.r.ry],
        l: [pL[0], pL[1], bust.l.rx, bust.l.ry],
      };
    })() : null;

    return {
      spine,
      headRig,
      faceBounds: { hx: HX, r0: R0, top: FACE_TOP, chin: CHIN_Y, h: FACE_H },
      arms: armBones,
      wideSleeves: wideSleeveBones,
      hair: hairBones,
      pendulums,
      bustOverlay,
      legs: {
        thetaDeg: +(limbs.legs.theta * 180 / Math.PI).toFixed(2),
        hemThetaDeg: +(limbs.legs.hemTheta * 180 / Math.PI).toFixed(2),
        waistY,
      },
      safeEnv,
      clumpCount: phys.getTelemetry().clumpCount,
    };
  }

  function getSleeveSeamDiagnostics() {
    const pTw = parts.find((p) => p.L.name === '上衣' || p.L.bustTarget || (p.L.path === '上半身' && p.L.name !== '首'));
    const outA = [0, 0], outB = [0, 0], outC = [0, 0];
    const items = [];
    for (const a of limbs.arms) {
      let maxSleeveGapPx = 0;
      let shoulderTorsoDriftPx = 0;
      if (pTw) {
        pTw.deform(a.shX, a.shY, outA);
        bodyT(a.shX, a.shY, outC);
        shoulderTorsoDriftPx = Math.hypot(outA[0] - outC[0], outA[1] - outC[1]);
        if (a.sleeveExitS > 0) {
          const pts = [
            [lerp(a.shX, a.pivX, 0.5), lerp(a.shY, a.pivY, 0.5)],
            [a.pivX, a.pivY],
          ];
          for (const [px, py] of pts) {
            bodyT(px, py, outA);
            armDeform(a, px, py, outB);
            const g = Math.hypot(outA[0] - outB[0], outA[1] - outB[1]);
            if (g > maxSleeveGapPx) maxSleeveGapPx = g;
          }
        }
      }
      armDeform(a, a.tipX, a.tipY, outA);
      bodyT(a.tipX, a.tipY, outC);
      const handDriftPx = Math.hypot(outA[0] - outC[0], outA[1] - outC[1]);
      items.push({
        side: a.side,
        handAnchored: a.handAnchored,
        hasSleeveExit: a.sleeveExitS > 0,
        maxSleeveGapPx: +maxSleeveGapPx.toFixed(2),
        shoulderTorsoDriftPx: +shoulderTorsoDriftPx.toFixed(2),
        handDriftPx: +handDriftPx.toFixed(2),
      });
    }
    return items;
  }

  return {
    model,
    modelName,
    gpu,
    head,
    phys,
    limbs,
    eyes,
    keyMouth,
    VIEW,
    VIEW0,
    tune,
    eyeTune,
    user,
    target,
    cur,
    EXPR,
    start,
    stop,
    setMode: (m) => { mode = m; },
    getMode: () => mode,
    setIdle: (v) => { idle = !!v; },
    setShowHair: (v) => { showHair = !!v; },
    setLayerSolo: (g) => { soloGroup = ['hair', 'face', 'body', 'acc'].includes(g) ? g : null; },
    getLayerSolo: () => soloGroup,
    setExpr,
    getExpr: () => exprName,
    setPointer,
    triggerBounce,
    triggerActing,
    getActingState: () => acting.getState(),
    getExpressionState: () => expression,
    hasExpressionGuide: Boolean(painted),
    getFlowFields: () => {
      const out = {};
      if (CLUMPS) {
        for (const [nm, info] of Object.entries(CLUMPS)) {
          if (info && info.flow) out[nm] = info.flow;
        }
      }
      return out;
    },
    applyDragDelta,
    setPoseImmediate,
    stepExternal,
    simulateSteps,
    reset,
    playVoice,
    stopVoice,
    dispose,
    setRelightConfig: (cfg) => { relightConfig = cfg || null; },
    getRelightLantern: () => {
      const l = relightConfig && relightConfig.enabled && relightConfig.lantern;
      return l && l.strength > 0.05 ? { active: true, x: l.x, y: l.y, strength: l.strength } : null;
    },
    getEyeModelCenter: () => [0.5 * (eyes.R.cx + eyes.L.cx), 0.5 * (eyes.R.cy + eyes.L.cy)],
    setRelightBg: (bg) => { gpu.setRelightBg(bg); },
    hasRelightMaps: () => gpu.hasRelightMaps(),
    resetRelightParticles: () => { if (gpu.resetParticles) gpu.resetParticles(); },
    getFrameStats: () => (gpu.getFrameStats ? gpu.getFrameStats() : null),
    renderNow: () => renderFrame(nowT, 0, false),
    getClosedEyeGlossDraws: () => lastGlossDraws,
    getSkeletonOverlay,
    getSleeveSeamDiagnostics,
    getMotionParts: () => parts,
    getTelemetry: () => {
      const [rx, ry] = eyes.R.irisPx.map(v => +v.toFixed(2));
      const [lx, ly] = eyes.L.irisPx.map(v => +v.toFixed(2));
      let maxSkirtIdx = -1, minTopIdx = 1e9;
      for (let i = 0; i < LAYERS.length; i++) {
        const Lp = LAYERS[i].path || '';
        if (Lp === '下装' || LAYERS[i].dressHem) maxSkirtIdx = Math.max(maxSkirtIdx, i);
        if (Lp === '上半身') minTopIdx = Math.min(minTopIdx, i);
      }
      const armSandwich = [];
      const armBboxBySide = {};
      for (let i = 0; i < LAYERS.length; i++) {
        const L = LAYERS[i];
        if (L.path === '上半身/腕' && typeof L.limbSide === 'number') {
          const arm = limbs.bySide[L.limbSide];
          if (arm && !arm.handAnchored && maxSkirtIdx >= 0 && minTopIdx < 1e9 && i > maxSkirtIdx && i < minTopIdx) {
            armSandwich.push({ name: L.name, idx: i, maxSkirtIdx, minTopIdx });
          }
          const b = armBboxBySide[L.limbSide] || [1e9, 1e9, -1e9, -1e9];
          b[0] = Math.min(b[0], L.x);
          b[1] = Math.min(b[1], L.y);
          b[2] = Math.max(b[2], L.x + L.w);
          b[3] = Math.max(b[3], L.y + L.h);
          armBboxBySide[L.limbSide] = b;
        }
      }
      const armCouplingViolations = [];
      for (const a of limbs.arms) {
        const ab = armBboxBySide[a.side];
        if (!ab) continue;
        const aArea = Math.max(1, (ab[2] - ab[0]) * (ab[3] - ab[1]));
        for (let i = 0; i < LAYERS.length; i++) {
          const L = LAYERS[i];
          if (L.hidden || L.path !== '上半身' || typeof L.limbSide === 'number' || L.name === '首' || L.bustTarget) continue;
          const straddlesCenter = L.x < HX - R0 * 0.25 && (L.x + L.w) > HX + R0 * 0.25;
          if (straddlesCenter) continue;
          const moveY = (a.handAnchored || a.sleeveExitS >= 0.40)
            ? (a.elY + 0.35 * Math.max(80, a.tipY - a.elY))
            : Math.max(a.elY, a.pivY || a.shY);
          if ((L.y + L.h) <= moveY + 24) continue;
          const ox0 = Math.max(L.x, ab[0]), oy0 = Math.max(L.y, ab[1]);
          const ox1 = Math.min(L.x + L.w, ab[2]), oy1 = Math.min(L.y + L.h, ab[3]);
          if (ox1 <= ox0 || oy1 <= oy0) continue;
          const ovArea = (ox1 - ox0) * (oy1 - oy0);
          const lArea = Math.max(1, L.w * L.h);
          const selfRatio = ovArea / lArea;
          const armRatio = ovArea / aArea;
          const isSleeve = L.name.toLowerCase().includes('sleeve');
          if (selfRatio >= 0.35 || isSleeve || armRatio >= 0.20) {
            if (!isSleeve && mountedOnBelt(L)) continue;
            armCouplingViolations.push({
              name: L.name,
              side: a.side,
              reason: selfRatio >= 0.35 ? 'arm_accessory_unrigged' : 'sleeve_unrigged_over_arm',
              overlapSelf: +selfRatio.toFixed(3),
              overlapArm: +armRatio.toFixed(3),
            });
          }
        }
      }
      const upperLashViolations = [];
      for (const side of ['R', 'L']) {
        const ec = model.curves && model.curves['eye' + side];
        const ul = byName['上まつ毛' + side];
        if (!ec || !ul || !Array.isArray(ec.L) || !ec.L.length) continue;
        let lMax = -1e9;
        for (let k = 0; k < ec.L.length; k++) if (ec.L[k] > lMax) lMax = ec.L[k];
        const ulBot = ul.y + ul.h;
        if (ulBot > lMax + 0.5) {
          upperLashViolations.push({
            side,
            ulBot,
            lowerMax: +lMax.toFixed(1),
            overhangPx: +(ulBot - lMax).toFixed(1),
          });
        }
      }
      const hairStratumViolations = model.pipeline === 'nb3' ? checkHairOrder(LAYERS, CHIN_Y, FACE_H) : [];
      const faceL = byName['輪郭ベース'];
      const eRot = [0, 0], mRot = [0, 0], cRot = [0, 0];
      surfMap(SKIN, 0.5 * (eyes.R.cx + eyes.L.cx), 0.5 * (eyes.R.cy + eyes.L.cy), eRot);
      headPose(eRot);
      surfMap(SKIN, mouthCx, mouthYc0, mRot);
      headPose(mRot);
      surfMap(SKIN, HX, CHIN_Y, cRot);
      headPose(cRot);
      const jointModelPts = {
        size: [model.size[0], model.size[1]],
        hx: +cRot[0].toFixed(1),
        r0: +R0.toFixed(1),
        eyeCenter: [+eRot[0].toFixed(1), +eRot[1].toFixed(1)],
        mouthCenter: [+mRot[0].toFixed(1), +mRot[1].toFixed(1)],
        chinY: +cRot[1].toFixed(1),
        faceBox: faceL ? [faceL.x, faceL.y, faceL.w, faceL.h] : null,
        arms: limbs.arms.map((a) => ({
          side: a.side,
          sh: [+a.shX.toFixed(1), +a.shY.toFixed(1)],
          el: [+a.elX.toFixed(1), +a.elY.toFixed(1)],
          tip: [+a.tipX.toFixed(1), +a.tipY.toFixed(1)],
          box: armBboxBySide[a.side] || null,
        })),
      };
      const motion = {};
      const probe = (name, x, y) => {
        const p = parts.find(p => p.L.name === name);
        const xy = [x, y];
        p.deform(x, y, xy);
        return xy;
      };
      if (held && byName.held_back && byName.held_grip) {
        const a = byName.held_back, b = byName.held_grip;
        const top = probe(a.name, a.x, a.y);
        const tip = probe(b.name, b.x, b.y + b.h);
        const dist = Math.hypot(a.x - b.x, a.y - b.y - b.h);
        motion.spanError = Math.abs(Math.hypot(top[0] - tip[0], top[1] - tip[1]) - dist);
        motion.grip = probe(b.name, ...model.heldGrip);
      }
      for (const name of ['leg_support', 'leg_lifted']) {
        const L = byName[name];
        if (L) {
          const x = L.x + L.w * 0.5, y = L.y + L.h * 0.95;
          const [tx, ty] = probe(name, x, y);
          motion[name] = [tx - x, ty - y];
        }
      }
      return Object.assign(phys.getTelemetry(), {
        motion,
        model: modelName,
        expr: exprName,
        apertR: +(eyes.R.ke ? eyes.R.ke.apert : eyes.R.open).toFixed(3),
        apertL: +(eyes.L.ke ? eyes.L.ke.apert : eyes.L.open).toFixed(3),
        irisOffsetPx: { rx, ry, lx, ly },
        eyeSizePx: { rw: eyes.R.apertureWidth, rh: eyes.R.H, lw: eyes.L.apertureWidth, lh: eyes.L.H },
        armAngles: limbs.arms.map((a) => ({
          side: a.side,
          handAnchored: !!a.handAnchored,
          theta1: +a.theta1.toFixed(4),
          theta2: +a.theta2.toFixed(4),
          theta3: +a.theta3.toFixed(4),
        })),
        wideSleeveAngles: limbs.wideSleeves.map((ws) => ({
          name: ws.name,
          side: ws.side,
          phi1: +ws.phi1.toFixed(4),
          phi2: +ws.phi2.toFixed(4),
        })),
        legAngles: {
          theta: +limbs.legs.theta.toFixed(4),
          hemTheta: +limbs.legs.hemTheta.toFixed(4),
        },
        armSandwich,
        armCouplingViolations,
        upperLashViolations,
        hairStratumViolations,
        jointModelPts,
        glossDraws: lastGlossDraws,
        layers: parts.length,
        armCount: limbs.arms.length,
        bustActive: !!bust,
        bustDisp: bust ? {
          rx: +bust.rx.toFixed(3), ry: +bust.ry.toFixed(3),
          lx: +bust.lx.toFixed(3), ly: +bust.ly.toFixed(3),
        } : null,
        clamp: head.getLastClamp(),
        safeEnv: head.getSafeEnvelope(),
      });
    },
  };
}
