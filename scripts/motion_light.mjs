import { lightIsolated, normalDelta } from './motion_metrics.mjs';
import { isFrontDetailLayer, isTorsoLayer, shadowOrders } from './engine.js';
import { createWebGPURenderer, MEDIUM } from './webgpu_renderer.js';

function tile(w, h, color) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, h);
  return ctx;
}

export async function lightTrial() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const gpu = await createWebGPURenderer(canvas);
  const backing = { x: 0, y: 0, w: size, h: size };
  const panel = { x: 48, y: 16, w: 32, h: 96 };
  for (const l of [backing, panel]) {
    l.img = tile(l.w, l.h, l === panel ? '#806040' : '#908070').canvas;
    l.tex = gpu.makeTexture(l.img);
    l.mesh = gpu.gridMesh(l, 16);
    l.rect = [l.x, l.y, l.w, l.h].map(v => v / size);
  }
  const ctx = tile(size, size, '#000');
  const cfg = {
    skyAmb: [0, 0, 0],
    gndAmb: [0, 0, 0],
    rimStrength: 0,
    rayStrength: 0,
    aoStrength: 0,
    sssStrength: 0,
    selfShadowStrength: 0,
    keyDir: [0.85, 0, 0.52],
    keyCol: [1, 1, 1],
  };
  const orders = shadowOrders([backing, panel]);
  function draw(swung, detail, rank = orders[1], opacity = 1) {
    gpu.beginFrame([64, 64, 1 / 64, 1 / 64], true);
    for (const l of [backing, panel]) {
      const m = l.mesh;
      m.pos.set(m.rest);
      if (swung && l === panel) {
        for (let i = 0; i < m.pos.length; i += 2) {
          const x = m.rest[i] - 64,
            y = m.rest[i + 1] - panel.y;
          m.pos[i] = 64 + 0.6 * x + 0.8 * y;
          m.pos[i + 1] = panel.y - 0.8 * x + 0.6 * y;
        }
      }
      gpu.uploadPos(m);
      gpu.drawMesh(m, l.tex, l === panel ? opacity : 1);
    }
    if (!gpu.beginGbufPass(MEDIUM.OPTICS)) throw Error('Missing lighting pass');
    for (const l of [backing, panel])
      gpu.drawGbufMesh(l.mesh, l.tex, l.rect, [0, 0, 0], {
        ...l.material,
        frontRelief: detail && l === panel,
        shadowOrder: l === panel ? rank : orders[0],
        opacity: l === panel ? opacity : 1,
      });
    gpu.endGbufPass();
    gpu.endFrame(cfg);
    ctx.drawImage(canvas, 0, 0);
    return ctx.getImageData(54, 66, 20, 24).data;
  }
  try {
    const trials = [];
    for (const role of ['topwear_front_detail', 'outerwear_front_plackets', 'sleeve_outer_viewer_right']) {
      const detail = isFrontDetailLayer({ name: role, path: '上半身' }, false);
      const runs = [];
      for (const flip of [0, 1]) {
        const normal = tile(size, size, '#8080ff');
        for (let y = panel.y; y < panel.y + panel.h; y += 8) {
          normal.fillStyle = (y / 8 + flip) % 2 ? '#df80d4' : '#2080d4';
          normal.fillRect(panel.x, y, panel.w, 8);
        }
        const local = tile(panel.w, panel.h, 'transparent');
        local.drawImage(normal.canvas, -panel.x, -panel.y);
        gpu.setLayerSurface(panel.tex, local.canvas);
        runs.push([draw(false, detail), draw(true, detail)]);
      }
      const delta = j => {
        const rgb = runs[0][j].map((v, i) => Math.abs(v - runs[1][j][i])).filter((_, i) => i % 4 !== 3);
        return { peak: Math.max(...rgb), mean: rgb.reduce((a, b) => a + b) / rgb.length };
      };
      const front = delta(0),
        exposed = delta(1);
      trials.push({ role, detail, front, exposed, ok: lightIsolated(front, exposed) });
    }
    // On the same flat backing, reversing the light must swap the shadowed
    // edge. Changing only the order must not darken the opposite side.
    cfg.matfx = { enabled: true, bloom: 0, particles: 0 };
    cfg.zoomScale = 3;
    const shadow = [];
    function edges(rank, opacity) {
      draw(false, false, rank, opacity);
      return [panel.x - 2, panel.x + panel.w + 1].map(x => ctx.getImageData(x, 64, 1, 1).data[1]);
    }
    for (const sign of [-1, 1]) {
      cfg.keyDir[0] = 0.85 * sign;
      const delta = (rank, opacity) => {
        const flat = edges(orders[0], opacity);
        return edges(rank, opacity).map((v, i) => flat[i] - v);
      };
      const cast = delta(orders[1], 1);
      const below = delta(0, 1);
      const hidden = delta(orders[1], 0);
      const side = sign > 0 ? 0 : 1;
      const ok = cast[side] > 4 && Math.abs(cast[1 - side]) <= 1
        && below.every(v => Math.abs(v) <= 1) && hidden.every(v => Math.abs(v) <= 1);
      shadow.push({ sign, cast, below, hidden, ok });
    }
    // Hold the silhouette fixed. Matching skin or cloth across a split
    // should lose its cast. A fabric edge on the neck must keep it.
    const seams = [];
    const skin = '#f2bdab';
    function surface(l, name, matType, color) {
      l.material = { matType, torso: isTorsoLayer({ name }) };
      l.tex = gpu.makeTexture(tile(l.w, l.h, color).canvas);
    }
    const cloth = '#eef3ff';
    for (const [role, name, matType, color, continuous, shirt] of [
      ['chest', '上衣', 5, skin, true],
      ['chest2', '上衣2', 5, skin, true],
      ['collar', '上衣', 5, cloth, false],
      ['jaw', '輪郭ベース', 3, skin, false],
      ['arm', '腕R', 5, skin, false],
      ['shirt patch', '上衣2', 5, cloth, true, true],
      ['sleeve', '腕L', 5, cloth, false, true],
    ]) {
      if (shirt) surface(backing, '上衣', 5, cloth);
      else surface(backing, '首', 2, skin);
      surface(panel, name, matType, color);
      const flat = edges(orders[0], 1);
      const [drop, opposite] = edges(orders[1], 1).map((v, i) => flat[i] - v);
      const ok = (continuous ? Math.abs(drop) <= 1 : drop > 4) && Math.abs(opposite) <= 1;
      seams.push({ role, drop, opposite, ok });
    }
    return { light: trials, shadow, seams, ok: [...trials, ...shadow, ...seams].every(t => t.ok) };
  } finally {
    gpu.dispose();
  }
}

// Invert only the normals of opaque foreground locks over the actual rear
// sheet. Hold the registration stack fixed even when exposing the sheet.
export function rearTrial(k, canvas, parts, maps, pose, crop) {
  const solo = k.getLayerSolo(), hair = k.getShowHair(), config = k.getRelightConfig();
  const view = { ...k.VIEW };
  try {
    k.setShowHair(true);
    k.setLayerSolo('hair');
    return measureRear(k, canvas, parts, maps, pose, crop);
  } finally {
    k.setLayerSolo(solo);
    k.setShowHair(hair);
    k.setRelightConfig(config);
    Object.assign(k.VIEW, view);
  }
}

function measureRear(k, canvas, parts, maps, pose, crop) {
  const [w, h] = k.model.size;
  const baked = k.model.surfaceVersion === 1;
  if (!baked && !maps[0]) throw Error('Baked forms or registered normals required');
  const rear = parts.filter(p => p.L.path === '後ろ髪' && p.L.name !== '後頭部');
  const front = parts.filter(p => /^頭\/(前髪|中髪)/.test(p.L.path));
  function mask(group) {
    const c = tile(w, h, 'transparent');
    for (const { L } of group) c.drawImage(L.img, L.x, L.y, L.w, L.h);
    return c.getImageData(0, 0, w, h).data;
  }
  const a = mask(front),
    b = mask(rear);
  const indices = [];
  for (let i = 3; i < a.length; i += 4) if (a[i] > 250 && b[i] > 250) indices.push(i - 3);
  if (!indices.length) throw Error('No opaque front/rear hair overlap');
  const { HX, CHIN_Y, FACE_H } = k.head;
  const cy = CHIN_Y - FACE_H * 0.26;
  const out = tile(canvas.width, canvas.height, 'transparent');
  const opacity = parts.map(p => p.L.opacity);
  function render(expose, flip) {
    k.reset();
    Object.assign(k.VIEW, { cx: HX, cy, half: FACE_H * 0.95 });
    k.setRelightConfig(
      flip === null
        ? null
        : {
            enabled: true,
            bgMode: 'darkWarm',
            matfx: { enabled: true, bloom: 0, particles: 0 },
            lantern: { x: 0.78, y: 0.39, strength: 0.94, color: [1.4, 1.05, 0.65] },
          },
    );
    for (const p of parts) if (!(expose ? rear : front).includes(p)) p.L.opacity = 0;
    try {
      k.stepExternal(1 / 60, 0, pose(0), true);
      if (expose && flip !== null) crop('rear-stripe-' + flip, 0, HX, cy);
      out.clearRect(0, 0, canvas.width, canvas.height);
      out.drawImage(canvas, 0, 0);
      return out.getImageData(0, 0, canvas.width, canvas.height).data;
    } finally {
      parts.forEach((p, i) => (p.L.opacity = opacity[i]));
    }
  }
  const frontMask = render(false, null);
  const rearMask = render(true, null);
  const runs = [];
  // Repeat the first map as a noise control before flipping stripe phase.
  for (const flip of [0, 0, 1]) {
    for (const { L, tex } of front) {
      const fw = baked ? L.form.width : L.w, fh = baked ? L.form.height : L.h;
      const local = tile(fw, fh, 'transparent');
      if (baked) local.drawImage(L.form, 0, 0);
      else local.drawImage(maps[0], -L.x, -L.y, w, h);
      const img = local.getImageData(0, 0, fw, fh);
      for (let y = 0; y < fh; y++) for (let x = 0; x < fw; x++) {
        const px = Math.floor(L.x + (x + 0.5) * L.w / fw), py = Math.floor(L.y + (y + 0.5) * L.h / fh);
        if (px < 0 || py < 0 || px >= w || py >= h) continue;
        const i = (py * w + px) * 4 + 3;
        if (a[i] <= 250 || b[i] <= 250) continue;
        const j = (y * fw + x) * 4;
        img.data[j] = ((px + py) >> 3) % 2 === flip ? 223 : 32;
        img.data[j+1] = 128;
      }
      local.putImageData(img, 0, 0);
      k.gpu.setLayerSurface(tex, local.canvas);
    }
    runs.push([render(false, flip), render(true, flip)]);
  }
  const control = normalDelta(runs[0][1], runs[1][1], rearMask);
  const caster = normalDelta(runs[1][0], runs[2][0], frontMask);
  const exposed = normalDelta(runs[1][1], runs[2][1], rearMask);
  return {
    overlap: indices.length,
    control,
    caster,
    exposed,
    ok: control.peak === 0 && caster.changed > 0 && exposed.samples > 0 && lightIsolated(caster, exposed),
  };
}
