import { lightIsolated } from './motion_metrics.mjs';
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
  const depth = tile(size, size, '#808080').canvas;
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
        // Keep the cloth completion pass live in both trials. The small
        // accessory at the far corner does not overlap the measurement.
        const occluders = [{ x: 0, y: 0, w: 8, h: 8, img: panel.img }];
        const backings = [backing];
        (detail ? occluders : backings).push(panel);
        gpu.setRelightMaps(normal.canvas, depth, null, { cw: size, ch: size, occluders, backings });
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
