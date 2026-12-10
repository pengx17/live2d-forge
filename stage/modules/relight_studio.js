const SWATCHES = [
  { id: 'white',  hex: '#fff4e8', rgb: [1.0, 0.96, 0.91] },
  { id: 'pink',   hex: '#ff5c96', rgb: [1.0, 0.36, 0.59] },
  { id: 'cyan',   hex: '#5ce0ff', rgb: [0.36, 0.88, 1.0] },
  { id: 'amber',  hex: '#ffaa44', rgb: [1.0, 0.67, 0.27] },
  { id: 'violet', hex: '#8b7dff', rgb: [0.55, 0.49, 1.0] },
];

const NB3_MAP_ALIAS = {
  r1999_malachite_nb3: 'r1999_malachite_nb3',
  r1999_malachite: 'r1999_malachite_nb3',
  guofeng_qinglan_nb3: 'guofeng_qinglan_nb3',
  guofeng_qinglan: 'guofeng_qinglan_nb3',
  vocaloid_miku_nb3: 'vocaloid_miku_nb3',
  vocaloid_miku: 'vocaloid_miku_nb3',
};

const BG_URLS = {
  balcony: './relight_maps/bg_balcony.webp',
  atelier: './relight_maps/bg_atelier.webp',
};

function hexToRgb(hex) {
  const h = String(hex || '#ffffff').replace('#', '');
  if (h.length !== 6) return [1, 1, 1];
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
}

function rgbToHex(rgb) {
  const f = (v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, '0');
  return '#' + f(rgb[0]) + f(rgb[1]) + f(rgb[2]);
}

function loadImg(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('load failed: ' + url));
    im.src = url;
  });
}

function defaultState() {
  return {
    enabled: false,
    viewMode: 'color', // 'color' | 'depth' | 'normals'
    bgMode: 'atelier', // 'atelier' | 'balcony' | 'dark' | 'none'
    relightStrength: 0.22,
    ambient: 0.00,
    sunIntensity: 0.65,
    specular: 0.00,
    rimIntensity: 0.45,
    rimThreshold: 0.80,
    lightThreshold: 0.09,
    dirEnabled: true,
    dirIntensity: 0.52,
    dirX: -0.78,
    dirY: 0.72,
    dirZ: -0.65,
    dirColor: [1.0, 0.93, 0.79],
    godRayStrength: 1.05,
    godRayShadow: 0.36,
    followCursor: false,
    showHandles: true,
    selectedOrb: 0,
    orbs: [
      { id: 1, x: 0.35, y: 0.35, z: 0.85, intensity: 1.35, color: [1.0, 0.67, 0.27], enabled: true },
    ],
  };
}

function injectStyles() {
  if (document.getElementById('relight-studio-css')) return;
  const s = document.createElement('style');
  s.id = 'relight-studio-css';
  s.textContent = `
    #relight-panel {
      position: absolute; top: 108px; right: 14px; bottom: 82px; z-index: 18;
      width: min(300px, calc(100vw - 24px));
      display: none; flex-direction: column; gap: 8px;
      background: rgba(14, 13, 19, 0.88);
      border: 1px solid rgba(255, 198, 165, 0.22);
      border-radius: 14px; padding: 11px 12px;
      backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
      box-shadow: 0 14px 40px rgba(0, 0, 0, 0.58);
      color: #f3ece4; overflow-y: auto; scrollbar-width: thin;
      pointer-events: auto;
    }
    #relight-panel.open { display: flex; }
    body.embed-mode #relight-panel,
    body.embed-mode #relight-orb-layer,
    body.embed-mode #relight-gizmo { display: none !important; }
    .rl-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding-bottom: 4px; border-bottom: 1px solid rgba(255,255,255,0.08); }
    .rl-title { font-size: 12.5px; font-weight: 700; color: #f6d5b0; display: flex; align-items: center; gap: 6px; }
    .rl-badge { font-size: 10px; font-weight: 600; padding: 1px 6px; border-radius: 99px; background: rgba(110,231,183,0.16); color: #86efac; border: 1px solid rgba(110,231,183,0.32); }
    .rl-badge.fallback { background: rgba(251,191,36,0.14); color: #fde68a; border-color: rgba(251,191,36,0.32); }
    .rl-seg { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; background: rgba(255,255,255,0.05); padding: 3px; border-radius: 9px; }
    .rl-seg button { background: transparent; border: none; color: #bfb4ad; font-size: 11.5px; font-weight: 600; padding: 5px 4px; border-radius: 7px; cursor: pointer; transition: background .15s, color .15s; }
    .rl-seg button.active { background: linear-gradient(135deg, #ea5a87, #dfa56e); color: #fff; box-shadow: 0 2px 10px rgba(234,90,135,0.35); }
    .rl-bg-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }
    .rl-bg-row button { background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10); color: #d8cdc5; font-size: 11px; padding: 4px 3px; border-radius: 7px; cursor: pointer; }
    .rl-bg-row button.active { background: rgba(234, 90, 135, 0.28); border-color: rgba(234, 90, 135, 0.72); color: #fff; }
    .rl-swatches { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 2px 2px; }
    .rl-sw-dots { display: flex; align-items: center; gap: 7px; }
    .rl-dot { width: 20px; height: 20px; border-radius: 50%; border: 2px solid rgba(255,255,255,0.22); cursor: pointer; transition: transform .12s, border-color .12s; }
    .rl-dot:hover { transform: scale(1.12); }
    .rl-dot.active { border-color: #fff; box-shadow: 0 0 10px rgba(255,255,255,0.65); transform: scale(1.14); }
    .rl-sec { font-size: 10.5px; font-weight: 700; letter-spacing: 0.04em; color: #c9b5a6; text-transform: uppercase; margin-top: 2px; display: flex; align-items: center; justify-content: space-between; gap: 6px; }
    .rl-row { display: grid; grid-template-columns: 92px 1fr 38px; align-items: center; gap: 6px; font-size: 11.5px; color: #dcd2ca; }
    .rl-row input[type=range] { width: 100%; accent-color: #ea5a87; cursor: pointer; height: 4px; }
    .rl-val { font-size: 11px; color: #b7aaa2; text-align: right; font-variant-numeric: tabular-nums; }
    .rl-orb-list { display: flex; flex-direction: column; gap: 6px; }
    .rl-orb-card {
      background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.10);
      border-radius: 9px; padding: 7px 8px; display: flex; flex-direction: column; gap: 5px;
      cursor: pointer; transition: border-color .15s, background .15s;
    }
    .rl-orb-card.selected { border-color: rgba(234,90,135,0.75); background: rgba(234,90,135,0.10); }
    .rl-orb-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11.5px; font-weight: 600; }
    .rl-orb-chip { width: 11px; height: 11px; border-radius: 3px; display: inline-block; border: 1px solid rgba(255,255,255,0.45); vertical-align: middle; margin-right: 5px; }
    .rl-mini-btn { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.14); color: #efe7df; font-size: 10.5px; padding: 2px 7px; border-radius: 6px; cursor: pointer; }
    .rl-mini-btn:hover { background: rgba(255,255,255,0.16); }
    .rl-mini-btn.active { background: rgba(234,90,135,0.34); border-color: rgba(234,90,135,0.8); color: #fff; }
    #relight-orb-layer {
      position: absolute; inset: 0; z-index: 6; pointer-events: none; overflow: hidden;
      display: none;
    }
    #relight-orb-layer.open { display: block; }
    .rl-orb-handle {
      position: absolute; width: 34px; height: 34px; margin: -17px 0 0 -17px;
      border-radius: 50%; pointer-events: auto; cursor: grab; touch-action: none;
      border: 1.8px solid rgba(255,255,255,0.85);
      box-shadow: 0 0 18px var(--orb-glow, rgba(255,180,90,0.85)), inset 0 0 8px rgba(255,255,255,0.65);
      background: radial-gradient(circle, rgba(255,255,255,0.92) 0%, var(--orb-core, rgba(255,170,68,0.65)) 42%, rgba(255,255,255,0.08) 76%, transparent 100%);
      transition: transform 0.08s ease;
    }
    .rl-orb-handle:hover { transform: scale(1.12); }
    .rl-orb-handle.dragging { cursor: grabbing; transform: scale(1.18); }
    .rl-orb-handle.selected::after {
      content: ""; position: absolute; inset: -5px; border-radius: 50%;
      border: 1px dashed rgba(255,255,255,0.72);
    }
    .rl-orb-handle span {
      position: absolute; left: 50%; top: -16px; transform: translateX(-50%);
      font-size: 9.5px; font-weight: 700; color: #fff; text-shadow: 0 1px 3px rgba(0,0,0,0.9);
      white-space: nowrap; pointer-events: none;
    }
    #relight-gizmo {
      position: absolute; left: 16px; bottom: 84px; z-index: 15;
      width: 112px; padding: 6px; border-radius: 12px;
      background: rgba(12, 12, 18, 0.80); border: 1px solid rgba(255,255,255,0.14);
      backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
      display: none; flex-direction: column; align-items: center; gap: 2px;
      pointer-events: auto; cursor: grab; touch-action: none;
    }
    #relight-gizmo.open { display: flex; }
    #relight-gizmo canvas { width: 96px; height: 84px; display: block; }
    #relight-gizmo .rl-g-txt { font-size: 9.5px; color: #cfc3bb; font-variant-numeric: tabular-nums; text-align: center; }
    button.btn.btn-relight {
      border-color: rgba(234, 90, 135, 0.48);
      background: rgba(130, 32, 68, 0.34);
      color: #ffdce8;
      font-weight: 600;
    }
    button.btn.btn-relight.active {
      background: linear-gradient(135deg, rgba(234,90,135,0.62), rgba(223,165,110,0.58));
      border-color: rgba(255, 198, 175, 0.9);
      color: #fff;
      box-shadow: 0 0 14px rgba(234, 90, 135, 0.35);
    }
    @media (max-width: 720px) {
      #relight-panel { top: auto; bottom: 82px; left: 10px; right: 10px; width: auto; max-height: 46dvh; }
      #relight-gizmo { display: none !important; }
    }
  `;
  document.head.appendChild(s);
}

export function mountRelightStudio(opts) {
  injectStyles();
  const { stageWrap, toggleBtn, getPlayer, getLang, isEmbed } = opts;
  const state = defaultState();
  const mapCache = new Map();
  const bgCache = new Map();
  let currentCharId = null;
  let mapLoadSeq = 0;
  let bgLoadSeq = 0;

  const t = (zh, en) => (getLang() === 'en' ? en : zh);

  const panel = document.createElement('aside');
  panel.id = 'relight-panel';
  stageWrap.appendChild(panel);

  const orbLayer = document.createElement('div');
  orbLayer.id = 'relight-orb-layer';
  stageWrap.appendChild(orbLayer);

  const gizmo = document.createElement('div');
  gizmo.id = 'relight-gizmo';
  gizmo.innerHTML = '<canvas width="192" height="168"></canvas><div class="rl-g-txt"></div>';
  stageWrap.appendChild(gizmo);
  const gizmoCanvas = gizmo.querySelector('canvas');
  const gizmoCtx = gizmoCanvas.getContext('2d');
  const gizmoTxt = gizmo.querySelector('.rl-g-txt');

  function syncPlayerConfig() {
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightConfig) return;
    p.setRelightConfig(state.enabled ? state : null);
  }

  async function ensureCharMaps(charId) {
    currentCharId = charId;
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightMaps) return;
    const alias = NB3_MAP_ALIAS[charId];
    if (!alias) {
      p.setRelightMaps(null, null);
      updateBadge();
      return;
    }
    const seq = ++mapLoadSeq;
    if (mapCache.has(alias)) {
      const { n, d } = mapCache.get(alias);
      p.setRelightMaps(n, d);
      updateBadge();
      return;
    }
    try {
      const [n, d] = await Promise.all([
        loadImg(`./relight_maps/${alias}_normals.webp?v=10.0.23`),
        loadImg(`./relight_maps/${alias}_depth.webp?v=10.0.23`),
      ]);
      mapCache.set(alias, { n, d });
      if (seq !== mapLoadSeq) return;
      const pNow = getPlayer();
      if (pNow && pNow.isK2D && pNow.setRelightMaps) {
        pNow.setRelightMaps(n, d);
        updateBadge();
      }
    } catch (_) {
      if (seq === mapLoadSeq) {
        p.setRelightMaps(null, null);
        updateBadge();
      }
    }
  }

  async function ensureBg(mode) {
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightBg) return;
    const url = BG_URLS[mode];
    if (!url) {
      p.setRelightBg(null);
      return;
    }
    const seq = ++bgLoadSeq;
    if (bgCache.has(mode)) {
      p.setRelightBg(bgCache.get(mode));
      return;
    }
    try {
      const img = await loadImg(url + '?v=10.0.23');
      bgCache.set(mode, img);
      if (seq !== bgLoadSeq) return;
      const pNow = getPlayer();
      if (pNow && pNow.isK2D && pNow.setRelightBg) pNow.setRelightBg(img);
    } catch (_) {}
  }

  function updateBadge() {
    const b = panel.querySelector('#rl-map-badge');
    if (!b) return;
    const p = getPlayer();
    const real = Boolean(p && p.hasRelightMaps && p.hasRelightMaps());
    b.className = real ? 'rl-badge' : 'rl-badge fallback';
    b.textContent = real ? t('NB3 法线/深度', 'NB3 Normals/Depth') : t('实时轮廓法线', 'Live Edge Normals');
  }

  function drawGizmo() {
    const ctx = gizmoCtx;
    const w = gizmoCanvas.width, h = gizmoCanvas.height;
    ctx.clearRect(0, 0, w, h);
    const cx = w * 0.5, cy = h * 0.54, sc = 50;
    const proj = (x, y, z) => [cx + (x * 0.88 + z * 0.42) * sc, cy - (y * 0.88 - z * 0.28) * sc];
    const o = proj(0, 0, 0);
    const axes = [
      { v: [1, 0, 0], c: '#ef4444', l: '+X' },
      { v: [0, 1, 0], c: '#22c55e', l: '+Y' },
      { v: [0, 0, 1], c: '#38bdf8', l: '+Z' },
    ];
    ctx.lineWidth = 2;
    for (const ax of axes) {
      const e = proj(ax.v[0], ax.v[1], ax.v[2]);
      ctx.strokeStyle = ax.c;
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(e[0], e[1]); ctx.stroke();
      ctx.fillStyle = ax.c;
      ctx.font = 'bold 16px -apple-system, sans-serif';
      ctx.fillText(ax.l, e[0] + 3, e[1] + 4);
    }
    const len = Math.max(0.001, Math.hypot(state.dirX, state.dirY, state.dirZ));
    const nx = state.dirX / len, ny = state.dirY / len, nz = state.dirZ / len;
    const lp = proj(nx, ny, nz);
    ctx.strokeStyle = '#fff5d6';
    ctx.lineWidth = 3.5;
    ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(lp[0], lp[1]); ctx.stroke();
    const grad = ctx.createRadialGradient(lp[0], lp[1], 1, lp[0], lp[1], 14);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.5, '#ffdf9e');
    grad.addColorStop(1, 'rgba(255,210,120,0)');
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(lp[0], lp[1], 14, 0, Math.PI * 2); ctx.fill();
    const side = nz < -0.15 ? t('逆光·窗外', 'Backlight') : (nz > 0.15 ? t('顺光·正面', 'Front') : t('侧光', 'Side'));
    gizmoTxt.textContent = `X:${nx.toFixed(2)} Y:${ny.toFixed(2)} Z:${nz.toFixed(2)} (${side})`;
  }

  let gizmoDrag = null;
  gizmo.onpointerdown = (e) => {
    e.stopPropagation();
    gizmo.setPointerCapture(e.pointerId);
    gizmoDrag = { id: e.pointerId, x: e.clientX, y: e.clientY, dx0: state.dirX, dy0: state.dirY };
  };
  gizmo.onpointermove = (e) => {
    if (!gizmoDrag || e.pointerId !== gizmoDrag.id) return;
    e.stopPropagation();
    state.dirX = Math.max(-1.0, Math.min(1.0, gizmoDrag.dx0 + (e.clientX - gizmoDrag.x) * 0.015));
    state.dirY = Math.max(-1.0, Math.min(1.0, gizmoDrag.dy0 - (e.clientY - gizmoDrag.y) * 0.015));
    syncSlidersFromState();
    drawGizmo();
  };
  gizmo.onpointerup = gizmo.onpointercancel = (e) => {
    if (gizmoDrag && e.pointerId === gizmoDrag.id) gizmoDrag = null;
  };

  function renderOrbHandles() {
    orbLayer.innerHTML = '';
    const show = state.enabled && state.viewMode === 'color' && state.showHandles;
    orbLayer.classList.toggle('open', show);
    if (!show) return;
    state.orbs.forEach((orb, idx) => {
      if (!orb.enabled) return;
      const el = document.createElement('div');
      el.className = 'rl-orb-handle' + (idx === state.selectedOrb ? ' selected' : '');
      const hex = rgbToHex(orb.color);
      el.style.left = (orb.x * 100).toFixed(2) + '%';
      el.style.top = (orb.y * 100).toFixed(2) + '%';
      el.style.setProperty('--orb-core', hex);
      el.style.setProperty('--orb-glow', hex);
      el.innerHTML = `<span>#${idx + 1}</span>`;
      el.onpointerdown = (e) => {
        e.stopPropagation();
        e.preventDefault();
        state.selectedOrb = idx;
        renderPanel();
        el.classList.add('dragging');
        el.setPointerCapture(e.pointerId);
        const move = (ev) => {
          ev.stopPropagation();
          const rect = stageWrap.getBoundingClientRect();
          orb.x = Math.max(0.04, Math.min(0.96, (ev.clientX - rect.left) / Math.max(1, rect.width)));
          orb.y = Math.max(0.04, Math.min(0.96, (ev.clientY - rect.top) / Math.max(1, rect.height)));
          el.style.left = (orb.x * 100).toFixed(2) + '%';
          el.style.top = (orb.y * 100).toFixed(2) + '%';
        };
        const up = (ev) => {
          ev.stopPropagation();
          el.classList.remove('dragging');
          el.removeEventListener('pointermove', move);
          el.removeEventListener('pointerup', up);
          el.removeEventListener('pointercancel', up);
        };
        el.addEventListener('pointermove', move);
        el.addEventListener('pointerup', up);
        el.addEventListener('pointercancel', up);
      };
      orbLayer.appendChild(el);
    });
  }

  stageWrap.addEventListener('pointermove', (e) => {
    if (!state.enabled || !state.followCursor || state.viewMode !== 'color') return;
    const orb = state.orbs[state.selectedOrb];
    if (!orb || !orb.enabled) return;
    const rect = stageWrap.getBoundingClientRect();
    orb.x = Math.max(0.05, Math.min(0.95, (e.clientX - rect.left) / Math.max(1, rect.width)));
    orb.y = Math.max(0.05, Math.min(0.95, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const h = orbLayer.children[state.selectedOrb];
    if (h) {
      h.style.left = (orb.x * 100).toFixed(2) + '%';
      h.style.top = (orb.y * 100).toFixed(2) + '%';
    }
  }, { passive: true });

  function makeSliderRow(key, label, min, max, step, onChange) {
    const val = state[key];
    const row = document.createElement('label');
    row.className = 'rl-row';
    row.innerHTML = `<span>${label}</span><input data-rl-key="${key}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"><span class="rl-val">${Number(val).toFixed(2)}</span>`;
    const inp = row.querySelector('input');
    const sp = row.querySelector('.rl-val');
    inp.oninput = () => {
      state[key] = parseFloat(inp.value);
      sp.textContent = state[key].toFixed(2);
      if (onChange) onChange();
    };
    return row;
  }

  function syncSlidersFromState() {
    panel.querySelectorAll('input[data-rl-key]').forEach((inp) => {
      const k = inp.dataset.rlKey;
      if (typeof state[k] === 'number') {
        inp.value = String(state[k]);
        const sp = inp.nextElementSibling;
        if (sp) sp.textContent = state[k].toFixed(2);
      }
    });
  }

  function renderPanel() {
    panel.innerHTML = '';

    // Header
    const head = document.createElement('div');
    head.className = 'rl-head';
    head.innerHTML = `
      <div class="rl-title"><span>✨ ${t('2D 光影实验室', '2D Relight Lab')}</span><span id="rl-map-badge" class="rl-badge"></span></div>
      <div style="display:flex;gap:4px;">
        <button class="rl-mini-btn" id="rl-btn-reset">${t('重置', 'Reset')}</button>
        <button class="rl-mini-btn" id="rl-btn-close">×</button>
      </div>`;
    panel.appendChild(head);
    head.querySelector('#rl-btn-reset').onclick = () => {
      const curBg = state.bgMode;
      Object.assign(state, defaultState(), { enabled: true, bgMode: curBg });
      syncPlayerConfig();
      renderPanel();
      renderOrbHandles();
      drawGizmo();
    };
    head.querySelector('#rl-btn-close').onclick = () => setOpen(false);
    updateBadge();

    // View mode tabs: Color / Depth / Normals
    const seg = document.createElement('div');
    seg.className = 'rl-seg';
    for (const [m, lbl] of [['color', 'Color'], ['depth', 'Depth'], ['normals', 'Normals']]) {
      const b = document.createElement('button');
      b.textContent = lbl;
      b.className = state.viewMode === m ? 'active' : '';
      b.onclick = () => { state.viewMode = m; renderPanel(); renderOrbHandles(); };
      seg.appendChild(b);
    }
    panel.appendChild(seg);

    // Background selector
    const bgSec = document.createElement('div');
    bgSec.className = 'rl-sec';
    bgSec.textContent = t('场景背景', 'Scene Backdrop');
    panel.appendChild(bgSec);
    const bgRow = document.createElement('div');
    bgRow.className = 'rl-bg-row';
    const bgs = [
      ['atelier', t('复古画室', 'Atelier')],
      ['balcony', t('暮光窗台', 'Balcony')],
      ['dark', t('暗棚', 'Dark')],
      ['none', t('原舞台', 'Stage')],
    ];
    for (const [m, lbl] of bgs) {
      const b = document.createElement('button');
      b.textContent = lbl;
      b.className = state.bgMode === m ? 'active' : '';
      b.onclick = () => { state.bgMode = m; ensureBg(m); renderPanel(); };
      bgRow.appendChild(b);
    }
    panel.appendChild(bgRow);

    // Swatches for active orb + Follow Cursor toggle
    const swRow = document.createElement('div');
    swRow.className = 'rl-swatches';
    const dots = document.createElement('div');
    dots.className = 'rl-sw-dots';
    const selOrb = state.orbs[state.selectedOrb];
    const selHex = selOrb ? rgbToHex(selOrb.color) : '';
    for (const sw of SWATCHES) {
      const d = document.createElement('button');
      d.className = 'rl-dot' + (selHex === sw.hex ? ' active' : '');
      d.style.background = sw.hex;
      d.title = sw.id;
      d.onclick = () => {
        const o = state.orbs[state.selectedOrb];
        if (o) { o.color = sw.rgb.slice(); o.enabled = true; }
        renderPanel();
        renderOrbHandles();
      };
      dots.appendChild(d);
    }
    swRow.appendChild(dots);
    const followBtn = document.createElement('button');
    followBtn.className = 'rl-mini-btn' + (state.followCursor ? ' active' : '');
    followBtn.textContent = t('光球追鼠标', 'Follow');
    followBtn.onclick = () => { state.followCursor = !state.followCursor; renderPanel(); };
    swRow.appendChild(followBtn);
    panel.appendChild(swRow);

    // 2D-Safe Relight parameters
    const s1 = document.createElement('div');
    s1.className = 'rl-sec';
    s1.textContent = t('2D 阈值光影（防蜡像）', '2D Cel Relight');
    panel.appendChild(s1);
    panel.appendChild(makeSliderRow('relightStrength', t('Relight 强度', 'Relight'), 0, 0.85, 0.01));
    panel.appendChild(makeSliderRow('ambient', t('环境光', 'Ambient'), -0.25, 0.35, 0.01));
    panel.appendChild(makeSliderRow('sunIntensity', t('太阳光', 'Sun'), 0, 1.5, 0.01));
    panel.appendChild(makeSliderRow('specular', t('光泽 Specular', 'Specular'), 0, 1.0, 0.01));
    panel.appendChild(makeSliderRow('rimIntensity', t('边缘光 Rim', 'Rim Light'), 0, 1.4, 0.01));
    panel.appendChild(makeSliderRow('rimThreshold', t('边缘阈值', 'Rim Thresh'), 0.35, 0.96, 0.01));
    panel.appendChild(makeSliderRow('lightThreshold', t('光照阈值', 'Light Thresh'), -0.4, 0.65, 0.01));

    // Directional Light & Volumetric God Rays
    const s2 = document.createElement('div');
    s2.className = 'rl-sec';
    s2.innerHTML = `<span>${t('窗外方向光 · 丁达尔光束', 'Window Dir Light & God Rays')}</span>`;
    const dirBtns = document.createElement('div');
    dirBtns.style.display = 'flex';
    dirBtns.style.gap = '4px';
    const dirTog = document.createElement('button');
    dirTog.className = 'rl-mini-btn' + (state.dirEnabled ? ' active' : '');
    dirTog.textContent = state.dirEnabled ? 'ON' : 'OFF';
    dirTog.onclick = () => { state.dirEnabled = !state.dirEnabled; renderPanel(); };
    const colInp = document.createElement('input');
    colInp.type = 'color';
    colInp.value = rgbToHex(state.dirColor);
    colInp.style.cssText = 'width:22px;height:18px;border:none;background:none;cursor:pointer;padding:0;';
    colInp.oninput = () => { state.dirColor = hexToRgb(colInp.value); };
    dirBtns.appendChild(colInp);
    dirBtns.appendChild(dirTog);
    s2.appendChild(dirBtns);
    panel.appendChild(s2);

    panel.appendChild(makeSliderRow('dirIntensity', t('外光强度', 'Dir Strength'), 0, 1.4, 0.01));
    panel.appendChild(makeSliderRow('dirX', t('外光 X (左右)', 'Dir X'), -1, 1, 0.01, drawGizmo));
    panel.appendChild(makeSliderRow('dirY', t('外光 Y (上下)', 'Dir Y'), -1, 1, 0.01, drawGizmo));
    panel.appendChild(makeSliderRow('dirZ', t('外光 Z (前后)', 'Dir Z'), -1, 1, 0.01, drawGizmo));
    panel.appendChild(makeSliderRow('godRayStrength', t('丁达尔强度', 'God Rays'), 0, 2.0, 0.01));
    panel.appendChild(makeSliderRow('godRayShadow', t('光束影浓', 'Ray Shadow'), 0, 1.0, 0.01));

    // Draggable Point Light Orbs
    const s3 = document.createElement('div');
    s3.className = 'rl-sec';
    s3.innerHTML = `<span>${t('3D 光球（画布可拖）', 'Point Orbs (Draggable)')}</span>`;
    const orbAct = document.createElement('div');
    orbAct.style.display = 'flex';
    orbAct.style.gap = '4px';
    const hBtn = document.createElement('button');
    hBtn.className = 'rl-mini-btn' + (state.showHandles ? ' active' : '');
    hBtn.textContent = state.showHandles ? t('显球', 'Orbs') : t('隐球', 'Hide');
    hBtn.onclick = () => { state.showHandles = !state.showHandles; renderPanel(); renderOrbHandles(); };
    const addBtn = document.createElement('button');
    addBtn.className = 'rl-mini-btn';
    addBtn.textContent = t('+ 光源', '+ Add');
    addBtn.disabled = state.orbs.length >= 4;
    addBtn.onclick = () => {
      if (state.orbs.length >= 4) return;
      const sw = SWATCHES[(state.orbs.length + 1) % SWATCHES.length];
      state.orbs.push({
        id: Date.now(),
        x: 0.62 - state.orbs.length * 0.06,
        y: 0.42 + state.orbs.length * 0.05,
        z: 0.82,
        intensity: 1.75,
        color: sw.rgb.slice(),
        enabled: true,
      });
      state.selectedOrb = state.orbs.length - 1;
      renderPanel();
      renderOrbHandles();
    };
    orbAct.appendChild(hBtn);
    orbAct.appendChild(addBtn);
    s3.appendChild(orbAct);
    panel.appendChild(s3);

    const list = document.createElement('div');
    list.className = 'rl-orb-list';
    state.orbs.forEach((orb, idx) => {
      const card = document.createElement('div');
      card.className = 'rl-orb-card' + (idx === state.selectedOrb ? ' selected' : '');
      card.onclick = () => {
        if (state.selectedOrb !== idx) { state.selectedOrb = idx; renderPanel(); renderOrbHandles(); }
      };
      const top = document.createElement('div');
      top.className = 'rl-orb-top';
      const hex = rgbToHex(orb.color);
      top.innerHTML = `<span><i class="rl-orb-chip" style="background:${hex}"></i>${t(`光球 #${idx + 1}`, `Light #${idx + 1}`)}</span>`;
      const ctrls = document.createElement('div');
      ctrls.style.display = 'flex';
      ctrls.style.gap = '4px';
      const tog = document.createElement('button');
      tog.className = 'rl-mini-btn' + (orb.enabled ? ' active' : '');
      tog.textContent = orb.enabled ? 'ON' : 'OFF';
      tog.onclick = (e) => { e.stopPropagation(); orb.enabled = !orb.enabled; renderPanel(); renderOrbHandles(); };
      ctrls.appendChild(tog);
      if (state.orbs.length > 1) {
        const del = document.createElement('button');
        del.className = 'rl-mini-btn';
        del.textContent = '×';
        del.onclick = (e) => {
          e.stopPropagation();
          state.orbs.splice(idx, 1);
          state.selectedOrb = Math.min(state.selectedOrb, state.orbs.length - 1);
          renderPanel();
          renderOrbHandles();
        };
        ctrls.appendChild(del);
      }
      top.appendChild(ctrls);
      card.appendChild(top);

      const mkOrbRow = (lbl, field, min, max, step) => {
        const r = document.createElement('label');
        r.className = 'rl-row';
        r.innerHTML = `<span>${lbl}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${orb[field]}"><span class="rl-val">${orb[field].toFixed(2)}</span>`;
        const inp = r.querySelector('input');
        const sp = r.querySelector('.rl-val');
        inp.onclick = (e) => e.stopPropagation();
        inp.oninput = (e) => {
          e.stopPropagation();
          orb[field] = parseFloat(inp.value);
          sp.textContent = orb[field].toFixed(2);
        };
        return r;
      };
      card.appendChild(mkOrbRow(t('强度', 'Intensity'), 'intensity', 0, 3.5, 0.05));
      card.appendChild(mkOrbRow(t('深度 Z', 'Depth Z'), 'z', 0.0, 1.35, 0.02));
      list.appendChild(card);
    });
    panel.appendChild(list);
  }

  function syncPanelTop() {
    const hdr = document.querySelector('header.topbar');
    if (hdr && window.innerWidth > 720) {
      const b = Math.ceil(hdr.getBoundingClientRect().bottom);
      panel.style.top = Math.max(64, b + 8) + 'px';
    } else {
      panel.style.top = '';
    }
  }
  window.addEventListener('resize', syncPanelTop, { passive: true });

  function setOpen(open) {
    if (isEmbed) return;
    state.enabled = Boolean(open);
    syncPanelTop();
    panel.classList.toggle('open', state.enabled);
    gizmo.classList.toggle('open', state.enabled);
    if (toggleBtn) toggleBtn.classList.toggle('active', state.enabled);
    syncPlayerConfig();
    if (state.enabled) {
      if (currentCharId) ensureCharMaps(currentCharId);
      ensureBg(state.bgMode);
      renderPanel();
      renderOrbHandles();
      drawGizmo();
    } else {
      orbLayer.classList.remove('open');
    }
  }

  if (toggleBtn) {
    toggleBtn.onclick = () => setOpen(!state.enabled);
  }

  function onCharacterLoaded(charId) {
    currentCharId = charId;
    if (!state._bgTouchedByUser) {
      state.bgMode = /^r1999_|^obsidian_/.test(charId) ? 'atelier' : 'balcony';
    }
    syncPlayerConfig();
    if (state.enabled) {
      ensureCharMaps(charId);
      ensureBg(state.bgMode);
      renderPanel();
      renderOrbHandles();
      drawGizmo();
    }
  }

  function setLang() {
    if (toggleBtn) toggleBtn.textContent = t('✨ 光影室', '✨ Relight');
    if (state.enabled) {
      renderPanel();
      drawGizmo();
    }
  }

  // URL parameter activation for instant demo & QA
  const qs = new URLSearchParams(location.search);
  if (qs.get('relightBg') && ['atelier', 'balcony', 'dark', 'none'].includes(qs.get('relightBg'))) {
    state.bgMode = qs.get('relightBg');
    state._bgTouchedByUser = true;
  }
  if (qs.get('relightView') && ['color', 'depth', 'normals'].includes(qs.get('relightView'))) {
    state.viewMode = qs.get('relightView');
  }
  if (qs.get('relight') === '1' && !isEmbed) {
    state.enabled = true;
  }

  const api = {
    open: () => setOpen(true),
    close: () => setOpen(false),
    isOpen: () => state.enabled,
    onCharacterLoaded,
    setLang,
    getState: () => state,
    setState: (patch) => {
      if (!patch) return;
      if (patch.bgMode) state._bgTouchedByUser = true;
      Object.assign(state, patch);
      if (typeof patch.enabled === 'boolean') {
        setOpen(patch.enabled);
      } else if (state.enabled) {
        if (patch.bgMode) ensureBg(state.bgMode);
        syncPlayerConfig();
        renderPanel();
        renderOrbHandles();
        drawGizmo();
      }
    },
    setPanelVisible: (v) => {
      panel.style.display = v && state.enabled ? 'flex' : 'none';
      gizmo.style.display = v && state.enabled ? 'flex' : 'none';
    },
  };
  window.__relight = api;
  return api;
}
