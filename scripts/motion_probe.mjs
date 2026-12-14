import { createK2DEngine } from './engine.js';
import * as metrics from './motion_metrics.mjs';

export async function run() {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter || adapter.info.isFallbackAdapter) throw Error('Hardware WebGPU required');
  const { vendor, architecture } = adapter.info;
  return {
    vendor,
    architecture,
    ...(await (location.search === '?light' ? (await import('./motion_light.mjs')).lightTrial() : motion())),
  };
}

function surface(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c.getContext('2d', { willReadFrequently: true });
}

function ownerBand(k, canvas, name, a, b, x, y, w, h, covers = []) {
  const gpu = k.gpu;
  const masks = [];
  for (const part of [...(name === 'nape' ? [...a, ...b] : [...b, ...a]), ...covers]) {
    const l = part.L;
    const ctx = surface(l.w, l.h);
    ctx.drawImage(l.img, 0, 0);
    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = covers.includes(part) ? '#00f' : a.includes(part) ? '#f00' : '#0f0';
    ctx.fillRect(0, 0, l.w, l.h);
    masks.push({ part, tex: gpu.makeTexture(ctx.canvas) });
  }
  const ctx = surface(w, h);
  const read = color => {
    ctx.fillStyle = color;
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(canvas, (w - canvas.width) / 2, (h - canvas.height) / 2);
    return ctx.getImageData(0, 0, w, h).data;
  };
  const stats = { name, samples: 0, contacts: 0, longest: 0, peak: 0, area: 0 };
  return {
    stats,
    x,
    y,
    sample(frame) {
      const pos = [];
      k.head.bodyT(x, y, pos);
      gpu.beginFrame([...pos, 2 / canvas.width, 2 / canvas.height]);
      for (const { part, tex } of masks) {
        gpu.uploadPos(part.mesh);
        gpu.drawMesh(part.mesh, tex, 1);
      }
      gpu.endFrame();
      const black = read('black'),
        white = read('white');
      let red = 0,
        green = 0;
      for (let j = 0; j < black.length; j += 4) {
        if (black[j] > 180) red++;
        if (black[j + 1] > 180) green++;
      }
      if (red && green) stats.samples++;
      if (!frame) stats.rest = 0;
      const gaps = [false, true].map(v => metrics.contactGap(black, white, w, h, Math.round(k.head.FACE_H * 0.13), v));
      for (const g of gaps) {
        stats.contacts += g.samples;
        if (!frame) stats.rest = Math.max(stats.rest || 0, g.longest);
        if (stats.frame == null || g.longest > stats.longest || (g.longest === stats.longest && g.area > stats.area)) {
          Object.assign(stats, { frame, longest: g.longest, peak: g.peak, area: g.area });
        }
      }
    },
  };
}

// Measure actual uncovered area on the moving meshes, including drag
// inertia. Red = suspect tip, green = shoulder, blue = overlying lock.
function shoulderExposure(k, canvas, parts, neck, panel, spurs) {
  const { HX, CHIN_Y, FACE_H: f } = k.head;
  const owners = [];
  for (const p of parts) {
    const l = p.L;
    if (p !== panel && p !== neck && !/^頭\/(前髪|中髪)/.test(l.path)) continue;
    const ctx = surface(l.w, l.h);
    ctx.drawImage(l.img, 0, 0);
    ctx.globalCompositeOperation = 'source-in';
    ctx.fillStyle = p === neck ? '#0f0' : '#00f';
    ctx.fillRect(0, 0, l.w, l.h);
    if (p === panel) {
      ctx.globalCompositeOperation = 'source-atop';
      ctx.fillStyle = '#f00';
      for (const { x, y, r } of spurs) ctx.fillRect(x - l.x - r, y - l.y - r, 2 * r, 2 * r);
    }
    owners.push({ p, tex: k.gpu.makeTexture(ctx.canvas) });
  }
  const w = Math.min(canvas.width, 2 * Math.round(f * 0.65));
  const h = Math.min(canvas.height, 2 * Math.round(f * 0.29));
  const ctx = surface(w, h);
  const pos = [];
  const best = [-1, 1].map((side) => ({ side, area: -1, tip: 0 }));
  function sample(frame) {
    k.head.bodyT(HX, CHIN_Y + f * 0.26, pos);
    k.gpu.beginFrame([...pos, 2 / canvas.width, 2 / canvas.height]);
    for (const { p, tex } of owners) {
      k.gpu.uploadPos(p.mesh);
      k.gpu.drawMesh(p.mesh, tex, 1);
    }
    k.gpu.endFrame();
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(canvas, (w - canvas.width) / 2, (h - canvas.height) / 2);
    const data = ctx.getImageData(0, 0, w, h).data;
    for (const row of best) {
      let area = 0,
        tip = 0;
      for (let y = 0; y < h; y++)
        for (let d = Math.floor(w / 8); d < w / 2; d++) {
          const i = 4 * (y * w + (row.side < 0 ? w / 2 - 1 - d : w / 2 + d));
          if (data[i] > 180) tip++;
          if (data[i + 1] > 180) area++;
        }
      if (tip > row.tip || (tip === row.tip && area > row.area)) Object.assign(row, { area, tip, frame });
    }
  }
  return { sample, best };
}

function contactPoint(part, support, hint) {
  const l = part.L,
    front = metrics.matte(l),
    below = support.map(p => metrics.matte(p.L));
  let score = Infinity,
    point = null;
  const [cx, cy] = hint || [l.x + l.w / 2, l.y];
  for (let y = l.y; y < l.y + l.h; y += 3) {
    for (let x = l.x; x < l.x + l.w; x += 3) {
      if (front(x, y) < 180) continue;
      for (const [u, v] of [
        [x - 6, y],
        [x + 6, y],
        [x, y - 6],
        [x, y + 6],
      ]) {
        if (front(u, v) > 64 || !below.some(a => a(u, v) > 128)) continue;
        const d = (cx - x) ** 2 + (cy - y) ** 2;
        if (d < score) {
          point = [x, y];
          score = d;
        }
      }
    }
  }
  return point || [cx, cy];
}

function anchors(parts) {
  const panels = parts.filter(metrics.rigidPanel);
  const collars = parts.filter(p => p.owner === 'neck' && p.L.rigidity === 'rigid' && !metrics.rigidPanel(p));
  const result = [];
  for (const panel of [...panels, ...collars]) {
    const at = metrics.matte(panel.L);
    for (const p of parts.filter(p => p === panel || (p.L.bustTarget && p.L.path === '上半身'))) {
      const l = p.L,
        alpha = metrics.matte(l);
      for (let y = l.y; y < l.y + l.h; y += 6) {
        for (let x = l.x; x < l.x + l.w; x += 6) {
          if (
            alpha(x, y) > 127 &&
            at(x, y) > 127 &&
            [at(x + 6, y), at(x - 6, y), at(x, y + 6), at(x, y - 6)].some(v => v < 128)
          )
            result.push({ p, x, y, collar: collars.includes(panel) });
        }
      }
    }
  }
  return { rigid: panels.length > 0, result };
}

function range() {
  let lo = Infinity,
    hi = -Infinity;
  return {
    add(v) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    },
    get span() {
      return hi - lo;
    },
  };
}

async function motion() {
  let seed = 102;
  Math.random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 640;
  const guide = new URLSearchParams(location.search).has('guide');
  const k = await createK2DEngine(canvas, { bundleUrl: 'model', expressionGuide: guide ? 'guide.json' : null });
  try {
    k.stop();
    k.reset();
    if (guide && !k.hasExpressionGuide) throw Error('Expression guide rejected');
    const { HX, CHIN_Y, FACE_H: f, bodyT } = k.head;
    const parts = k.getMotionParts().filter(p => !p.L.hidden);
    const find = n => parts.find(p => p.L.name === n);
    const face = find('輪郭ベース'),
      neck = find('首'),
      brows = [find('眉R'), find('眉L')];
    const hair = parts.filter(p => p.L.path === '後ろ髪' && p.L.name !== '後頭部');
    const sleeves = parts.filter(p => /^(sleeve_outer|腕)/.test(p.L.name));
    const required = metrics.requiredLayers(parts.map(p => p.L));
    if (required.length) throw Error('Missing layers: ' + required.join(', '));
    for (const p of [face, neck, ...brows, find('前髪'), ...hair, ...sleeves]) {
      if (!p || p.L.w < 2 || p.L.h < 2) throw Error('Invalid motion layer');
      if (!metrics.hasPaint(p.L, metrics.matte(p.L))) throw Error('Empty layer: ' + p.L.name);
    }
    const { rigid, result: pins } = anchors(parts);
    const contacts = metrics.motionContacts(parts, bodyT, k.model.heldGrip);
    const mounts = metrics.motionMounts(parts);
    const panelCount = pins.filter(pin => !pin.collar).length;
    const skin = metrics.matte(neck.L);
    const m = {
      faceH: f,
      rigid,
      anchors: panelCount,
      contacts: contacts.rows,
      mounts: mounts.rows,
      foundationHole: null,
      armBridges: [],
      collarSlip: 0,
      slip: 0,
      samples: 0,
      sweeps: 0,
      guide,
      jaw: metrics.jawSteps(face.L, metrics.matte(face.L)),
      napeCut: hair.map(p => metrics.napeCut(p.L, metrics.matte(p.L), skin, HX, CHIN_Y, f)).find(Boolean) || null,
      notch: hair.map(p => metrics.squareNotch(p.L, metrics.matte(p.L), f)).find(Boolean) || null,
    };
    const cloth = parts.filter(p => /^(topwear|上衣|accessory_|outerwear_front|cardigan_front)/.test(p.L.name));
    const foundationParts = [
      face,
      neck,
      ...parts.filter(p => /^(topwear|上衣|outerwear_|cardigan_)/.test(p.L.name) || p.L.bustTarget),
      ...sleeves,
    ].filter((p, i, a) => p && a.indexOf(p) === i);
    const nonHairParts = parts.filter(
      p => !/^(後ろ髪|結び髪|頭\/(前髪|中髪|耳飾|ピン留め))/.test(p.L.path || '') && p.L.name !== '後頭部',
    );
    const whiteMask = list =>
      list.map(part => {
        const l = part.L;
        const ctx = surface(l.w, l.h);
        ctx.drawImage(l.img, 0, 0);
        ctx.globalCompositeOperation = 'source-in';
        ctx.fillStyle = '#fff';
        ctx.fillRect(0, 0, l.w, l.h);
        return { part, tex: k.gpu.makeTexture(ctx.canvas) };
      });
    const foundationMasks = whiteMask(foundationParts);
    const nonHairMasks = whiteMask(nonHairParts);
    const fw = Math.min(canvas.width, 2 * Math.round(f * 0.85));
    const fh = Math.min(canvas.height, 2 * Math.round(f * 0.55));
    const fctx = surface(fw, fh);
    const bridgeCtx = surface(canvas.width, canvas.height);
    function sampleFoundation(frame) {
      const pos = [];
      bodyT(HX, CHIN_Y + f * 0.45, pos);
      k.gpu.beginFrame([...pos, 2 / canvas.width, 2 / canvas.height]);
      for (const { part, tex } of foundationMasks) {
        k.gpu.uploadPos(part.mesh);
        k.gpu.drawMesh(part.mesh, tex, 1);
      }
      k.gpu.endFrame();
      fctx.clearRect(0, 0, fw, fh);
      fctx.drawImage(canvas, (fw - canvas.width) / 2, (fh - canvas.height) / 2);
      const hole = metrics.enclosedHole(fctx.getImageData(0, 0, fw, fh).data, fw, fh, pos[0], pos[1]);
      if (hole && (!m.foundationHole || hole.area > m.foundationHole.area)) m.foundationHole = { frame, ...hole };
    }
    function sampleBridges() {
      const halfBand = Math.max(8, Math.round(f * 0.04));
      for (const arm of k.model.limbs.arms) {
        if (!arm.sh || !arm.el) continue;
        const cx = (arm.sh[0] + arm.el[0]) / 2,
          cy = (arm.sh[1] + arm.el[1]) / 2;
        k.gpu.beginFrame([cx, cy, 2 / canvas.width, 2 / canvas.height]);
        for (const { part, tex } of nonHairMasks) {
          k.gpu.uploadPos(part.mesh);
          k.gpu.drawMesh(part.mesh, tex, 1);
        }
        k.gpu.endFrame();
        bridgeCtx.clearRect(0, 0, canvas.width, canvas.height);
        bridgeCtx.drawImage(canvas, 0, 0);
        const data = bridgeCtx.getImageData(0, 0, canvas.width, canvas.height).data;
        const at = (x, y) => {
          const px = Math.round(x - cx + canvas.width / 2),
            py = Math.round(y - cy + canvas.height / 2);
          return px < 0 || py < 0 || px >= canvas.width || py >= canvas.height ? 0 : data[(py * canvas.width + px) * 4 + 3];
        };
        const gap = metrics.armBridgeGap(at, arm.sh, arm.el, halfBand);
        if (gap) m.armBridges.push({ side: arm.side, ...gap });
      }
    }
    const longHair = hair.some(p => p.L.y + p.L.h > CHIN_Y + 0.07 * f);
    const bands = [
      ownerBand(k, canvas, 'jaw', [face], [neck], HX, CHIN_Y, 2 * Math.round(0.18 * f), 2 * Math.round(0.12 * f)),
    ];
    if (longHair)
      bands.push(
        ownerBand(
          k,
          canvas,
          'nape',
          hair,
          [neck],
          HX,
          CHIN_Y + 0.07 * f,
          Math.min(640, 2 * Math.round(0.45 * f)),
          2 * Math.round(0.11 * f),
          cloth,
        ),
      );
    for (const side of [-1, 1]) {
      const sleeve =
        sleeves.find(p => p.L.name.endsWith(side < 0 ? 'viewer_left' : 'viewer_right')) ||
        sleeves.find(p => p.L.limbSide === side);
      const hand = parts.find(p => p.L.name.startsWith('forearm_hand') && p.L.limbSide === side);
      if (!sleeve) throw Error('Missing bilateral sleeve/arm');
      const arm = k.model.limbs.arms.find(a => a.side === side);
      const support = hand ? [hand] : [neck, ...cloth, ...sleeves.filter(p => p !== sleeve && p.L.limbSide == null)];
      const [x, y] = contactPoint(sleeve, support, hand ? arm?.wr : arm?.sh);
      const size = 2 * Math.round(f * 0.16);
      bands.push(ownerBand(k, canvas, 'sleeve' + side, [sleeve], support, x, y, size, size));
    }
    const movers = parts
      .filter(p => sleeves.includes(p) || p.L.name.startsWith('forearm_hand'))
      .map(p => {
        const a = metrics.matte(p.L);
        const ink = [];
        for (let j = 0; j < p.mesh.rest.length; j += 2) if (a(p.mesh.rest[j], p.mesh.rest[j + 1]) > 128) ink.push(j);
        return { mesh: p.mesh, ink };
      });
    const browSpan = brows.map(range);
    const spans = Object.fromEntries(
      ['yaw', 'roll', 'blink', 'swing', 'face', 'hair', 'pointer'].map(n => [n, range()]),
    );
    const crops = new Map();
    const out = [],
      torso = [];
    const center = p => 2 * Math.floor(p.mesh.n / 2);
    function record(frame) {
      const h = k.head;
      spans.yaw.add(h.getLastClamp().effYawDeg);
      spans.roll.add((Math.asin(h.pose.sr) * 180) / Math.PI);
      spans.face.add(face.mesh.pos[center(face)]);
      spans.hair.add(hair[0].mesh.pos[center(hair[0])]);
      if (frame < 49) {
        brows.forEach((p, i) => browSpan[i].add(p.mesh.pos[center(p) + 1] - face.mesh.pos[center(face) + 1]));
      }
      if (frame < 80) {
        spans.blink.add(k.eyes.R.open);
      }
      let swing = 0;
      for (const p of movers) {
        const { rest, pos } = p.mesh;
        for (const j of p.ink) {
          bodyT(rest[j], rest[j + 1], torso);
          swing = Math.max(swing, Math.hypot(pos[j] - torso[0], pos[j + 1] - torso[1]));
        }
      }
      spans.swing.add(swing);
    }
    function panelSlip(frame) {
      let slip = 0;
      contacts.measure(frame);
      mounts.measure(frame);
      for (const { p, x, y, collar } of pins) {
        bodyT(x, y, torso);
        p.deform(x, y, out);
        const delta = Math.hypot(out[0] - torso[0], out[1] - torso[1]);
        if (collar) m.collarSlip = Math.max(m.collarSlip, delta);
        else slip = Math.max(slip, delta);
      }
      if (slip > m.slip) {
        m.slip = slip;
        m.slipFrame = frame;
      }
    }
    function crop(file, frame, x, y) {
      const ctx = surface(canvas.width, canvas.height);
      ctx.drawImage(canvas, 0, 0);
      crops.set(file, { file: file + '.png', frame, x, y, png: ctx.canvas.toDataURL() });
    }
    function pose(i) {
      const t = i < 80 ? 0 : Math.sin(((i - 80) * Math.PI) / 60);
      const drive = i < 80 ? 0 : i < 116 ? 1 : i < 145 ? -1 : 0;
      const eye = i >= 58 && i < 66 ? 0 : 1;
      const lift = i >= 8 && i < 49;
      return {
        immediate: true,
        idle: false,
        yaw: 27 * t,
        roll: 15 * t,
        bodyX: drive * 0.7,
        eyeL: eye,
        eyeR: eye,
        browY: lift && !guide ? 0.85 : 0,
        expression: lift ? { mood: 'curious', weight: 1 } : null,
        limbDrive: {
          active: true,
          dragNormX: drive,
          bodyX: 7 * drive,
          bodyZ: 6 * drive,
          outYaw: 27 * t,
          breathRaw: 0.5,
        },
      };
    }
    for (let i = 0; i <= 200; i++) {
      k.stepExternal(1 / 60, (i * 1000) / 60, pose(i), false);
      record(i);
      mounts.measure(i);
      if (i === 0) sampleBridges();
      if (i === 0 || i === 110 || i === 170) sampleFoundation(i);
      if (i === 40) {
        m.expression = k.getExpressionState()?.name;
        m.browY = brows[0].mesh.pos[center(brows[0]) + 1];
      }
      if (i === 0 || i >= 80) {
        for (const band of bands) band.sample(i);
        m.samples++;
      }
    }
    m.brow = Math.min(...browSpan.map(r => r.span));
    const shots = [
      ...bands.map(b => [b.stats.name, b.stats.frame, b.x, b.y]),
      ['curious', 40, HX, CHIN_Y - f * 0.45],
      ['blink', 62, HX, CHIN_Y - f * 0.45],
      ['left', 170, HX, CHIN_Y],
      ['right', 110, HX, CHIN_Y],
    ];
    // Replaying keeps readback and extra zero-dt renders out of the measured path.
    for (const [name, frame, x, y] of shots) {
      k.reset();
      Object.assign(k.VIEW, { cx: x, cy: y, half: canvas.height / 2 });
      for (let i = 0; i <= frame; i++) k.stepExternal(1 / 60, (i * 1000) / 60, pose(i), i === frame);
      if (name === 'curious') m.drawError = Math.abs(m.browY - brows[0].mesh.pos[center(brows[0]) + 1]);
      crop(name, frame, x, y);
    }
    const resetSweep = () => {
      k.reset();
      k.setMode('mouse');
      k.setIdle(true);
      k.limbs.limbDrive.active = false;
    };
    resetSweep();
    const pointer = i => k.setPointer(-0.88 * Math.cos((i * 2 * Math.PI) / 63), -0.22);
    function sweep(i) {
      m.sweeps++;
      spans.pointer.add(k.head.getLastClamp().effYawDeg);
      panelSlip(201 + i);
    }
    k.simulateSteps(387 / 60, 60, (_, i) => {
      if (i) sweep(i - 1);
      pointer(i);
    });
    sweep(386);
    for (const [key, r] of Object.entries(spans)) m[key] = r.span;
    if (rigid && panelCount) {
      const count = Math.max(1, (m.slipFrame ?? 260) - 200);
      resetSweep();
      Object.assign(k.VIEW, { cx: HX, cy: k.model.bustCups?.chestCy || CHIN_Y + f, half: canvas.height / 2 });
      k.simulateSteps(count / 60, 60, (_, i) => pointer(i));
      crop('panel', count + 200, HX, k.model.bustCups?.chestCy || CHIN_Y + f);
    }
    const panel = find('outerwear_front_plackets');
    const front = panel && metrics.matte(panel.L);
    const spurs = front ? [-1, 1].map((s) => metrics.shoulderSpur(front, skin, HX, CHIN_Y, f, s)).filter(Boolean) : [];
    m.shoulderSamples = 0;
    const exposure = shoulderExposure(k, canvas, parts, neck, panel, spurs);
    function drag(i, draw) {
      const side = i < 32 ? 1 : -1;
      if (i % 32 >= 14 && i % 32 < 24) k.applyDragDelta(side * 30, 0);
      k.stepExternal(1 / 60, (i * 1000) / 60, pose(0), draw);
    }
    k.reset();
    for (let i = 0; i < 64; i++) {
      drag(i, false);
      exposure.sample(i);
      m.shoulderSamples++;
    }
    m.shoulders = exposure.best;
    for (const { frame, side, tip } of exposure.best) {
      if (tip > Math.max(4, f * 0.02)) m.exposedSpur = { side, frame, tip };
      const x = HX + side * f * 0.31,
        y = CHIN_Y + f * 0.23;
      for (const show of [true, false]) {
        k.reset();
        k.setShowHair(show);
        Object.assign(k.VIEW, { cx: x, cy: y, half: canvas.height / 2 });
        for (let i = 0; i <= frame; i++) drag(i, i === frame);
        crop((show ? 'shoulder' : 'uncovered') + side, 'drag-' + frame, x, y);
      }
      k.setShowHair(true);
    }
    const baked = k.model.surfaceVersion === 1;
    const maps = baked ? [] : await Promise.all(
      ['normal', 'depth', 'material'].map(async (key) => {
        const res = await fetch('map-' + key);
        return res.status === 204 ? null : createImageBitmap(await res.blob());
      }),
    );
    m.lightSource = baked ? 'embedded' : 'sprite';
    const y = CHIN_Y + f * 0.14;
    const lamps = [];
    const light = surface(canvas.width, canvas.height);
    for (const side of [0, -1, 1]) {
      k.reset();
      k.setLayerSolo('hair');
      Object.assign(k.VIEW, { cx: HX, cy: y, half: canvas.height / 2 });
      if (side)
        k.setRelightConfig({
          enabled: true,
          bgMode: 'darkWarm',
          lantern: {
            x: 0.5 + side * 0.28,
            y: 0.39,
            strength: 0.94,
            color: [1.4, 1.05, 0.65],
          },
        });
      k.stepExternal(1 / 60, 0, pose(0), true);
      if (side) crop('lamp' + side, 0, HX, y);
      light.clearRect(0, 0, canvas.width, canvas.height);
      light.drawImage(canvas, 0, 0);
      lamps.push(light.getImageData(0, 0, canvas.width, canvas.height).data);
    }
    m.lampDelta = 0;
    for (let i = 0; i < lamps[0].length; i += 4) {
      if (lamps[0][i + 3] > 240 && Math.abs(lamps[1][i] - lamps[2][i]) > 4) m.lampDelta++;
    }
    {
      const { x, y } = m.notch || m.napeCut || { x: HX, y: CHIN_Y };
      const ctx = surface(640, 640);
      for (const { L } of hair) ctx.drawImage(L.img, L.x - x + 320, L.y - y + 320);
      crops.set('rear', { file: 'rear.png', x, y, png: ctx.canvas.toDataURL() });
    }
    if (new URLSearchParams(location.search).has('relight'))
      m.relight = (await import('./motion_light.mjs')).rearTrial(k, canvas, parts, maps, pose, crop);
    m.bands = bands.map(b => b.stats);
    const errors = metrics.failures(m);
    if (m.relight && !m.relight.ok) errors.push('relight:rear');
    if (guide && m.expression !== 'curious') errors.push('inactive:curious');
    return { ok: !errors.length, errors, metrics: m, crops: [...crops.values()] };
  } finally {
    k.dispose();
  }
}
