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

const MOODS = {
  off: null,
  golden: {
    bgMode: 'img',
    shadowTint: [0.80, 0.79, 0.87],
    litTint: [1.04, 0.99, 0.92],
    celThresh: 0.06,
    dirX: -0.48,
    dirY: 0.92,
    dirZ: -0.52,
    rimStrength: 0.74,
    rimCol: [1.0, 0.85, 0.52],
    rimThresh: 0.74,
    rayStrength: 1.08,
    rayShadow: 0.82,
    metalGain: 1.15,
    silkGain: 0.24,
    bgExposure: 0.68,
    lanternColor: [1.0, 0.84, 0.60],
    flicker: 0.0,
  },
  candle: {
    bgMode: 'darkWarm',
    shadowTint: [0.60, 0.56, 0.68],
    litTint: [1.07, 0.96, 0.84],
    celThresh: -0.02,
    dirX: -0.68,
    dirY: -0.24,
    dirZ: 0.62,
    rimStrength: 0.42,
    rimCol: [1.0, 0.74, 0.42],
    rimThresh: 0.76,
    rayStrength: 0.0,
    rayShadow: 0.0,
    metalGain: 1.40,
    silkGain: 0.20,
    bgExposure: 0.72,
    lanternColor: [1.0, 0.74, 0.44],
    flicker: 1.0,
  },
  moon: {
    bgMode: 'darkCool',
    shadowTint: [0.58, 0.65, 0.84],
    litTint: [0.95, 0.99, 1.06],
    celThresh: 0.04,
    dirX: 0.38,
    dirY: 0.94,
    dirZ: -0.56,
    rimStrength: 0.82,
    rimCol: [0.68, 0.86, 1.0],
    rimThresh: 0.72,
    rayStrength: 0.96,
    rayShadow: 0.80,
    metalGain: 1.28,
    silkGain: 0.22,
    bgExposure: 0.72,
    lanternColor: [0.76, 0.90, 1.0],
    flicker: 0.0,
  },
};

function loadImg(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('load failed: ' + url));
    im.src = url;
  });
}

function injectStyles() {
  if (document.getElementById('cinema-mood-css')) return;
  const s = document.createElement('style');
  s.id = 'cinema-mood-css';
  s.textContent = `
    #cinema-bar {
      position: absolute; bottom: 72px; left: 50%; transform: translateX(-50%);
      z-index: 18; display: none; align-items: center; gap: 5px;
      padding: 5px 8px; border-radius: 999px;
      background: rgba(15, 13, 20, 0.82);
      border: 1px solid rgba(255, 224, 194, 0.22);
      backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.46);
      pointer-events: auto; white-space: nowrap;
    }
    #cinema-bar.open { display: flex; }
    body.embed-mode #cinema-bar { display: none !important; }
    #cinema-bar button {
      background: transparent; border: 1px solid transparent;
      color: #d6cbc3; font-size: 12px; font-weight: 500;
      padding: 5px 11px; border-radius: 999px; cursor: pointer;
      transition: background .16s, color .16s, border-color .16s;
    }
    #cinema-bar button:hover { background: rgba(255,255,255,0.10); color: #fff; }
    #cinema-bar button.active {
      background: rgba(223, 165, 110, 0.26);
      border-color: rgba(235, 186, 136, 0.72);
      color: #fff6ec; font-weight: 600;
    }
    #cinema-bar .cm-sep {
      width: 1px; height: 14px; background: rgba(255,255,255,0.16); margin: 0 2px;
    }
    button.btn.btn-relight {
      border-color: rgba(223, 165, 110, 0.42);
      background: rgba(223, 165, 110, 0.14);
      color: #f7dfc6; font-weight: 600;
    }
    button.btn.btn-relight.active {
      background: rgba(223, 165, 110, 0.34);
      border-color: rgba(242, 198, 152, 0.85);
      color: #fff;
    }
    @media (max-width: 720px) {
      #cinema-bar { bottom: 76px; max-width: calc(100vw - 16px); overflow-x: auto; scrollbar-width: none; }
      #cinema-bar::-webkit-scrollbar { display: none; }
      #cinema-bar button { padding: 5px 9px; font-size: 11.5px; }
    }
  `;
  document.head.appendChild(s);
}

export function mountRelightStudio(opts) {
  injectStyles();
  const { stageWrap, toggleBtn, getPlayer, getLang, isEmbed } = opts;
  const mapCache = new Map();
  const bgCache = new Map();
  let currentCharId = null;
  let mapSeq = 0;
  let bgSeq = 0;

  let barOpen = false;
  let mood = 'off'; // 'off' | 'golden' | 'candle' | 'moon'
  let lanternOn = false;
  let ptrX = 0.5, ptrY = 0.45;
  let smX = 0.38, smY = 0.38;
  let viewX = 0.5, viewY = 0.45;
  let ptrInside = false;
  let lanternFade = 0;

  const t = (zh, en) => (getLang() === 'en' ? en : zh);

  const bar = document.createElement('div');
  bar.id = 'cinema-bar';
  stageWrap.appendChild(bar);

  const liveCfg = {
    enabled: false,
    bgMode: 'img',
    shadowTint: [0.80, 0.79, 0.87],
    litTint: [1.04, 0.99, 0.92],
    celThresh: 0.06,
    dirX: -0.78,
    dirY: 0.68,
    dirZ: -0.48,
    rimStrength: 0.54,
    rimCol: [1.0, 0.88, 0.66],
    rimThresh: 0.76,
    rayStrength: 0.72,
    rayShadow: 0.34,
    metalGain: 1.05,
    silkGain: 0.28,
    bgExposure: 0.76,
    parallaxX: 0,
    parallaxY: 0,
    timeSec: 0,
    lantern: { x: 0.38, y: 0.38, z: 0.76, strength: 0, color: [1.0, 0.84, 0.60], falloffK: 17.5 },
    tick(timeSec, dt) {
      liveCfg.timeSec = timeSec || 0;
      const m = MOODS[mood];
      if (!m) return;
      const step = Math.min(0.1, Math.max(0.001, dt || 1 / 60));
      const vxTarget = ptrInside ? ptrX : 0.5;
      const vyTarget = ptrInside ? ptrY : 0.45;
      viewX += (vxTarget - viewX) * (1 - Math.exp(-step * 4.5));
      viewY += (vyTarget - viewY) * (1 - Math.exp(-step * 4.5));
      liveCfg.parallaxX = -(viewX - 0.5) * 0.026;
      liveCfg.parallaxY = -(viewY - 0.45) * 0.018;

      if (m.flicker > 0) {
        const pulse = 1.0 + 0.028 * Math.sin(timeSec * 3.4) + 0.015 * Math.sin(timeSec * 6.1 + 1.2);
        liveCfg.litTint = [m.litTint[0] * pulse, m.litTint[1] * pulse, m.litTint[2]];
        liveCfg.dirX = m.dirX + 0.045 * Math.sin(timeSec * 1.9);
        liveCfg.dirY = m.dirY + 0.03 * Math.cos(timeSec * 2.3);
      } else {
        liveCfg.litTint = m.litTint;
        const pScale = lanternOn ? 0.0 : 1.0;
        const driftX = 0.035 * Math.sin(timeSec * 0.55) - (viewX - 0.5) * 0.24 * pScale;
        const driftY = 0.022 * Math.cos(timeSec * 0.42) + (viewY - 0.45) * 0.14 * pScale;
        liveCfg.dirX = Math.max(-0.92, Math.min(0.92, m.dirX + driftX));
        liveCfg.dirY = Math.max(-0.90, Math.min(0.92, m.dirY + driftY));
      }
      // Smooth handheld lantern inertia (invisible cursor light — no ugly orb UI)
      const targetFade = lanternOn ? (ptrInside ? 1.0 : 0.72) : 0.0;
      lanternFade += (targetFade - lanternFade) * (1 - Math.exp(-step * 7.5));
      const tx = ptrInside ? ptrX : (0.42 + 0.14 * Math.sin(timeSec * 0.75));
      const ty = ptrInside ? ptrY : (0.38 + 0.08 * Math.cos(timeSec * 0.55));
      smX += (tx - smX) * (1 - Math.exp(-step * 10.0));
      smY += (ty - smY) * (1 - Math.exp(-step * 10.0));
      liveCfg.lantern.x = smX;
      liveCfg.lantern.y = smY;
      liveCfg.lantern.strength = lanternFade * 1.15;
      liveCfg.lantern.color = m.lanternColor;
    },
  };

  stageWrap.addEventListener('pointermove', (e) => {
    const r = stageWrap.getBoundingClientRect();
    ptrX = Math.max(0.05, Math.min(0.95, (e.clientX - r.left) / Math.max(1, r.width)));
    ptrY = Math.max(0.05, Math.min(0.95, (e.clientY - r.top) / Math.max(1, r.height)));
    ptrInside = true;
  }, { passive: true });
  stageWrap.addEventListener('pointerleave', () => { ptrInside = false; }, { passive: true });

  function applyMoodPreset() {
    const m = MOODS[mood];
    liveCfg.enabled = Boolean(m);
    if (m) {
      liveCfg.bgMode = m.bgMode;
      liveCfg.shadowTint = m.shadowTint.slice();
      liveCfg.litTint = m.litTint.slice();
      liveCfg.celThresh = m.celThresh;
      liveCfg.dirX = m.dirX;
      liveCfg.dirY = m.dirY;
      liveCfg.dirZ = m.dirZ;
      liveCfg.rimStrength = m.rimStrength;
      liveCfg.rimCol = m.rimCol.slice();
      liveCfg.rimThresh = m.rimThresh;
      liveCfg.rayStrength = m.rayStrength;
      liveCfg.rayShadow = m.rayShadow;
      liveCfg.metalGain = m.metalGain;
      liveCfg.silkGain = m.silkGain;
      liveCfg.bgExposure = m.bgExposure;
      liveCfg.lantern.color = m.lanternColor.slice();
    }
    const p = getPlayer();
    if (p && p.isK2D && p.setRelightConfig) {
      p.setRelightConfig(liveCfg.enabled ? liveCfg : null);
    }
    if (toggleBtn) toggleBtn.classList.toggle('active', barOpen || mood !== 'off');
  }

  async function ensureCharMaps(charId) {
    currentCharId = charId;
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightMaps) return;
    const alias = NB3_MAP_ALIAS[charId];
    if (!alias) { p.setRelightMaps(null, null); return; }
    const seq = ++mapSeq;
    if (mapCache.has(alias)) {
      const { n, d } = mapCache.get(alias);
      p.setRelightMaps(n, d);
      return;
    }
    try {
      const [n, d] = await Promise.all([
        loadImg(`./relight_maps/${alias}_normals.webp?v=10.0.24`),
        loadImg(`./relight_maps/${alias}_depth.webp?v=10.0.24`),
      ]);
      mapCache.set(alias, { n, d });
      if (seq !== mapSeq) return;
      const pNow = getPlayer();
      if (pNow && pNow.isK2D && pNow.setRelightMaps) pNow.setRelightMaps(n, d);
    } catch (_) {
      if (seq === mapSeq) p.setRelightMaps(null, null);
    }
  }

  async function ensureCharBg(charId) {
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightBg) return;
    const key = /^r1999_|^obsidian_|^guofeng_/.test(charId || '') ? 'atelier' : 'balcony';
    const seq = ++bgSeq;
    if (bgCache.has(key)) { p.setRelightBg(bgCache.get(key)); return; }
    try {
      const im = await loadImg(BG_URLS[key] + '?v=10.0.24');
      bgCache.set(key, im);
      if (seq !== bgSeq) return;
      const pNow = getPlayer();
      if (pNow && pNow.isK2D && pNow.setRelightBg) pNow.setRelightBg(im);
    } catch (_) {}
  }

  function renderBar() {
    bar.innerHTML = '';
    const items = [
      ['off',    t('原画', 'Pure 2D')],
      ['golden', t('暮光', 'Golden')],
      ['candle', t('烛火', 'Candle')],
      ['moon',   t('月夜', 'Moon')],
    ];
    for (const [id, lbl] of items) {
      const b = document.createElement('button');
      b.textContent = lbl;
      b.className = mood === id ? 'active' : '';
      b.onclick = () => setMood(id);
      bar.appendChild(b);
    }
    const sep = document.createElement('span');
    sep.className = 'cm-sep';
    bar.appendChild(sep);
    const lb = document.createElement('button');
    lb.textContent = t('🏮 提灯', '🏮 Lantern');
    lb.className = lanternOn ? 'active' : '';
    lb.onclick = () => {
      lanternOn = !lanternOn;
      if (lanternOn && mood === 'off') setMood('candle');
      else renderBar();
    };
    bar.appendChild(lb);
  }

  function setMood(nextMood) {
    if (isEmbed) return;
    mood = MOODS[nextMood] !== undefined ? nextMood : 'off';
    if (mood === 'off') lanternOn = false;
    applyMoodPreset();
    if (mood !== 'off' && currentCharId) {
      ensureCharMaps(currentCharId);
      ensureCharBg(currentCharId);
    }
    renderBar();
  }

  function setBarOpen(open) {
    if (isEmbed) return;
    barOpen = Boolean(open);
    bar.classList.toggle('open', barOpen);
    if (barOpen && mood === 'off') {
      setMood('golden');
    } else {
      if (toggleBtn) toggleBtn.classList.toggle('active', barOpen || mood !== 'off');
      renderBar();
    }
  }

  if (toggleBtn) {
    toggleBtn.onclick = () => setBarOpen(!barOpen);
  }

  function onCharacterLoaded(charId) {
    currentCharId = charId;
    applyMoodPreset();
    if (mood !== 'off') {
      ensureCharMaps(charId);
      ensureCharBg(charId);
    }
  }

  function setLang() {
    if (toggleBtn) toggleBtn.textContent = t('✨ 氛围', '✨ Mood');
    renderBar();
  }

  const qs = new URLSearchParams(location.search);
  const qMood = qs.get('mood') || (qs.get('relight') === '1' ? 'golden' : '');
  if (qMood && MOODS[qMood] !== undefined && !isEmbed) {
    mood = qMood;
    barOpen = true;
    bar.classList.add('open');
  }
  if (qs.get('lantern') === '1' && !isEmbed) {
    lanternOn = true;
    if (mood === 'off') { mood = 'candle'; barOpen = true; bar.classList.add('open'); }
  }

  const api = {
    open: () => setBarOpen(true),
    close: () => { barOpen = false; bar.classList.remove('open'); setMood('off'); },
    isOpen: () => barOpen,
    setMood,
    setLantern: (on, x, y) => {
      lanternOn = Boolean(on);
      if (typeof x === 'number' && typeof y === 'number') {
        ptrX = smX = x; ptrY = smY = y; ptrInside = true;
        lanternFade = lanternOn ? 1.0 : 0.0;
      }
      if (lanternOn && mood === 'off') setMood('candle');
      else renderBar();
    },
    getMood: () => mood,
    onCharacterLoaded,
    setLang,
  };
  window.__relight = api;
  window.__cinema = api;
  renderBar();
  return api;
}
