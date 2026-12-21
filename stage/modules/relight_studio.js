const HAIR_SHADERS = new Set(['classic', 'matte', 'silk', 'band']);

export const STYLES = [
  { id: 'off', zh: '清透', en: 'Clean', sw: '#d9d4cc' },
  { id: 'acrylic', zh: '丙烯笔触', en: 'Acrylic', sw: '#ce8196' },
  { id: 'gold', zh: '岩彩金箔', en: 'Gold Leaf', sw: '#ddb842' },
  { id: 'comic', zh: '网点漫画', en: 'Comic', sw: '#ea4464' },
  { id: 'holo', zh: '全息镭射', en: 'Holo Foil', sw: '#80dfcf' },
  { id: 'cel', zh: '赛璐璐', en: 'Cel', sw: '#7caef0' },
  { id: 'wash', zh: '水彩', en: 'Watercolor', sw: '#94b6ce' },
];

export function resolveStyle(requested) {
  const id = String(requested).toLowerCase();
  return STYLES.some(st => st.id === id) ? id : 'off';
}

export function usesWindowLight(scene, mood, fx) {
  return scene === 'conservatory' && mood === 'golden' && fx.style === 'off' &&
    fx.optics === 'studio' && fx.enabled && fx.windowLight;
}

export function stageLook(query) {
  return {
    style: resolveStyle(query.get('style')),
    optics: query.get('optics') === 'classic' ? 'classic' : 'studio',
  };
}

export function resolveHairShader(charId, requested) {
  if (HAIR_SHADERS.has(requested)) return requested;
  return 'matte';
}

export function resolveLanternTrack(lanStudio, lanExt, interactive) {
  return lanStudio?.active ? (lanStudio.ptrInside && interactive ? lanStudio : null) : (lanExt?.active ? lanExt : null);
}

const SCENES = [
  ['atelier', '画室', 'Atelier', 'golden'],
  ['rain_study', '雨夜书房', 'Rainy Study', 'candle'],
  ['observatory', '观星台', 'Observatory', 'moon'],
  ['conservatory', '花房', 'Greenhouse', 'golden'],
  ['balcony', '露台', 'Balcony', 'golden'],
].map(([id, zh, en, mood]) => ({ id, zh, en, mood, url: `./relight_maps/bg_${id}.webp`, thumb: `./relight_maps/thumb_${id}.webp` }));
// The three plain stages live in the same row as the painted ones: "what is behind her" is one choice.
const PLAINS = [
  { id: 'studio', zh: '暖酒馆', en: 'Tavern', tone: 'linear-gradient(160deg, #3a2730, #0b0a0e)' },
  { id: 'slate',  zh: '深灰棚', en: 'Slate',  tone: 'linear-gradient(160deg, #2b3340, #0b0e14)' },
  { id: 'paper',  zh: '宣纸光', en: 'Paper',  tone: 'linear-gradient(160deg, #fbf7ee, #d8cdb9)' },
];
const LAYER_GROUPS = [
  { id: 'all',  zh: '整体', en: 'Whole' },
  { id: 'hair', zh: '头发', en: 'Hair' },
  { id: 'face', zh: '脸',   en: 'Face' },
  { id: 'body', zh: '身体', en: 'Body' },
  { id: 'acc',  zh: '饰品', en: 'Trinkets' },
];
const SCENE_NONE = 'none';
const autoSceneId = (charId) => (/^oc_|^obsidian_|^guofeng_/.test(charId || '') ? 'atelier' : 'balcony');

export function resolveCharScenes(entry, base = SCENES) {
  const byId = new Map(base.map((s) => [s.id, s]));
  if (Array.isArray(entry?.scenes)) {
    for (const sc of entry.scenes) if (sc?.id && sc.url) byId.set(sc.id, sc);
  }
  const bar = Array.isArray(entry?.sceneBar) ? entry.sceneBar.map((id) => byId.get(id)).filter(Boolean) : [];
  const defaultScene = entry?.defaultScene && byId.has(entry.defaultScene) ? entry.defaultScene : autoSceneId(entry?.id);
  return { byId, bar: bar.length ? bar : base, defaultScene };
}

const MOODS = {
  off: null,
  golden: {
    bgMode: 'img',
    skyAmb: [0.28, 0.32, 0.44],
    gndAmb: [0.24, 0.23, 0.27],
    aoStrength: 0.56,
    sssStrength: 0.76,
    keyDir: [-0.82, 0.44, 0.36],
    keyCol: [1.34, 1.24, 1.08],
    keyWrap: 0.24,
    selfShadowStrength: 0.74,
    rimDir: [-0.48, 0.92, -0.52],
    rimStrength: 1.35,
    rimCol: [1.0, 0.94, 0.80],
    rimPower: 2.5,
    rayStrength: 1.06,
    rayShadow: 0.82,
    metalGain: 1.35,
    hairGain: 0.74,
    bgExposure: 0.80,
    lanternColor: [1.28, 1.12, 0.94],
    flicker: 0.0,
  },
  candle: {
    bgMode: 'darkWarm',
    skyAmb: [0.26, 0.28, 0.36],
    gndAmb: [0.22, 0.22, 0.27],
    aoStrength: 0.70,
    sssStrength: 0.74,
    keyDir: [0.28, 0.36, 1.02],
    keyCol: [1.36, 1.33, 1.27],
    keyWrap: 0.24,
    selfShadowStrength: 0.76,
    rimDir: [0.72, 0.55, -0.45],
    rimStrength: 1.15,
    rimCol: [0.78, 0.86, 1.0],
    rimPower: 2.6,
    rayStrength: 0.0,
    rayShadow: 0.0,
    metalGain: 1.55,
    hairGain: 0.70,
    bgExposure: 0.72,
    lanternColor: [1.42, 1.37, 1.29],
    flicker: 0.55,
  },
  moon: {
    bgMode: 'darkCool',
    skyAmb: [0.23, 0.26, 0.38],
    gndAmb: [0.19, 0.20, 0.28],
    aoStrength: 0.64,
    sssStrength: 0.74,
    keyDir: [0.76, 0.44, 0.48],
    keyCol: [1.26, 1.28, 1.40],
    keyWrap: 0.24,
    selfShadowStrength: 0.72,
    rimDir: [0.68, 0.72, -0.52],
    rimStrength: 1.35,
    rimCol: [0.80, 0.89, 1.0],
    rimPower: 2.5,
    rayStrength: 0.92,
    rayShadow: 0.72,
    metalGain: 1.40,
    hairGain: 0.68,
    bgExposure: 0.72,
    lanternColor: [1.34, 1.24, 1.12],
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

function norm3(x, y, z) {
  const n = Math.hypot(x, y, z) || 1;
  return [x / n, y / n, z / n];
}

export function mountRelightStudio(opts) {
  const { stageWrap, toggleBtn, getPlayer, getLang, isEmbed, onBarOpen, getBreeze, toggleBreeze, onLayerSolo, getBackdrop, setBackdrop } = opts;
  const bgCache = new Map();
  let currentCharId = null, charScenes = resolveCharScenes(null);
  let bgSeq = 0;
  let loadedScene = null;

  let barOpen = false;
  let mood = 'off';
  let sceneSel = 'auto';
  let layerSolo = 'all';
  const initQs = new URLSearchParams(location.search);
  const parseFxNum = (key, defVal) => {
    if (!initQs.has(key)) return defVal;
    const v = Number(initQs.get(key));
    return Number.isFinite(v) ? Math.max(0, Math.min(2, v)) : defVal;
  };
  const matfxDefault = initQs.get('matfx') === '0' ? false : true;
  const requestedHairShader = initQs.get('hairShader');
  const matfxState = {
    hairShader: resolveHairShader(currentCharId, requestedHairShader),
    enabled: matfxDefault,
    windowLight: initQs.get('window') !== '0',
    ...Object.fromEntries(['jewel', 'hairShadow', 'hairAniso', 'eye', 'impasto', 'bloom'].map(
      (k) => [k, parseFxNum(`matfx${k[0].toUpperCase()}${k.slice(1)}`, 1)]
    )),
    particles: initQs.has('particles') ? parseFxNum('particles', 1) : (matfxDefault ? 1 : 0),
    ...stageLook(initQs),
  };
  let lanternOn = false;
  let ptrX = 0.5, ptrY = 0.45;
  let smX = 0.38, smY = 0.38;
  let lanVx = 0, lanVy = 0;
  let viewX = 0.5, viewY = 0.45;
  let ptrInside = false;
  let touchLightLocked = false;
  let lanternFade = 0;

  const t = (zh, en) => (getLang() === 'en' ? en : zh);

  const bar = document.createElement('div');
  bar.id = 'cinema-bar';
  const dockEl = document.querySelector('footer.dock');
  const dockBar = dockEl ? dockEl.querySelector('.dock-bar') : null;
  if (dockEl && dockBar) {
    dockEl.insertBefore(bar, dockBar);
  } else {
    bar.classList.add('floating');
    stageWrap.appendChild(bar);
  }

  const liveCfg = {
    ...MOODS.golden,
    enabled: false,
    parallaxX: 0,
    parallaxY: 0,
    timeSec: 0,
    dtSec: 0,
    matfx: matfxState,
    lantern: { x: 0.38, y: 0.42, z: 1.18, vx: 0, vy: 0, strength: 0, color: [1.45, 1.06, 0.62], falloffK: 2.2 },
    tick(timeSec, dt) {
      liveCfg.timeSec = timeSec || 0;
      const m = MOODS[mood];
      if (!m) return;
      liveCfg.windowLight = usesWindowLight(loadedScene, mood, matfxState);
      const step = Math.min(0.1, Math.max(0.001, dt || 1 / 60));
      const hasPtr = ptrInside || touchLightLocked;
      const vxTarget = hasPtr ? ptrX : 0.5;
      const vyTarget = hasPtr ? ptrY : 0.45;
      const trackRate = touchLightLocked ? 20.0 : 8.5;
      viewX += (vxTarget - viewX) * (1 - Math.exp(-step * trackRate));
      viewY += (vyTarget - viewY) * (1 - Math.exp(-step * trackRate));
      liveCfg.parallaxX = -(viewX - 0.5) * 0.026;
      liveCfg.parallaxY = -(viewY - 0.45) * 0.018;

      if (m.flicker > 0) {
        const pulse = 1.0 + 0.055 * Math.sin(timeSec * 3.8) + 0.028 * Math.sin(timeSec * 7.1 + 1.2);
        liveCfg.keyCol = [m.keyCol[0] * pulse, m.keyCol[1] * pulse, m.keyCol[2] * (0.97 + 0.03 * pulse)];
        const baseU = hasPtr ? Math.max(0.08, Math.min(0.92, viewX)) : m.keyDir[0];
        const baseV = hasPtr ? Math.max(0.14, Math.min(0.76, viewY)) : m.keyDir[1];
        liveCfg.keyDir = [
          baseU + 0.012 * Math.sin(timeSec * 2.1),
          baseV + 0.010 * Math.cos(timeSec * 2.7),
          hasPtr ? 1.04 : m.keyDir[2],
        ];
        liveCfg.rimDir = m.rimDir;
      } else {
        liveCfg.keyCol = m.keyCol;
        liveCfg.rimDir = m.rimDir;
        if (touchLightLocked && !lanternOn && !liveCfg.windowLight) {
          liveCfg.keyDir = norm3(
            (viewX - 0.5) * 2.1,
            (0.42 - viewY) * 1.65,
            0.72
          );
        } else {
          liveCfg.keyDir = m.keyDir;
        }
      }
      const targetFade = lanternOn ? (hasPtr ? 1.0 : 0.85) : 0.0;
      lanternFade += (targetFade - lanternFade) * (1 - Math.exp(-step * 8.0));
      const tx = hasPtr ? ptrX : (0.47 + 0.24 * Math.cos(timeSec * 0.72));
      const ty = hasPtr ? ptrY : (0.28 + 0.14 * Math.sin(timeSec * 0.72));
      const prevX = smX, prevY = smY;
      smX += (tx - smX) * (1 - Math.exp(-step * 18.0));
      smY += (ty - smY) * (1 - Math.exp(-step * 18.0));
      const vAlpha = 1 - Math.exp(-step * 9.0);
      lanVx += (((smX - prevX) / step) - lanVx) * vAlpha;
      lanVy += (((smY - prevY) / step) - lanVy) * vAlpha;
      Object.assign(liveCfg.lantern, {
        x: smX, y: smY, vx: lanVx, vy: lanVy, z: 1.18, strength: lanternFade * 0.94, color: m.lanternColor,
      });
    },
  };

  function isUiTarget(target) {
    return Boolean(target && target.closest && target.closest('header.topbar, footer.dock, #cinema-bar, #live-drawer, #more-drawer'));
  }

  function updateFromPointer(e, isDown) {
    if (isDown && isUiTarget(e.target)) return;
    if (!isDown && e.pointerType === 'touch' && isUiTarget(e.target)) return;
    const r = stageWrap.getBoundingClientRect();
    if (!r.width || !r.height) return;
    ptrX = Math.max(0.03, Math.min(0.97, (e.clientX - r.left) / r.width));
    ptrY = Math.max(0.03, Math.min(0.97, (e.clientY - r.top) / r.height));
    ptrInside = true;
    if (e.pointerType === 'touch') touchLightLocked = true;
  }

  window.addEventListener('pointerdown', (e) => updateFromPointer(e, true), { passive: true });
  window.addEventListener('pointermove', (e) => updateFromPointer(e, false), { passive: true });
  document.addEventListener('pointerleave', (e) => {
    if (e && e.pointerType === 'touch') return;
    ptrInside = false;
  }, { passive: true });

  function applyMoodPreset() {
    const m = MOODS[mood];
    liveCfg.enabled = Boolean(m);
    if (m) {
      const { lanternColor, flicker, ...rest } = m;
      Object.assign(liveCfg, rest, {
        bgMode: sceneActive() ? 'img' : (effSceneId() === SCENE_NONE ? 'trans' : m.bgMode),
        skyAmb: m.skyAmb.slice(), gndAmb: m.gndAmb.slice(), keyDir: m.keyDir.slice(),
        keyCol: m.keyCol.slice(), rimDir: m.rimDir.slice(), rimCol: m.rimCol.slice(),
      });
      liveCfg.rayStrength = liveCfg.bgMode === 'trans' ? 0 : m.rayStrength;
      liveCfg.lantern.color = lanternColor.slice();
    }
    const p = getPlayer();
    if (p && p.isK2D && p.setRelightConfig) {
      p.setRelightConfig(liveCfg.enabled ? liveCfg : null);
    }
    if (toggleBtn) toggleBtn.classList.toggle('active', mood !== 'off');
    document.body.classList.toggle('relit', liveCfg.enabled && liveCfg.bgMode !== 'trans');
    document.body.classList.toggle('obs-trans', Boolean(isEmbed && effSceneId() === SCENE_NONE));
  }

  function effSceneId() {
    if (sceneSel === SCENE_NONE) return SCENE_NONE;
    const id = sceneSel === 'auto' ? charScenes.defaultScene : sceneSel;
    return charScenes.byId.has(id) ? id : charScenes.defaultScene;
  }
  const sceneActive = () => mood !== 'off' && effSceneId() !== SCENE_NONE;

  async function ensureCharBg(charId) {
    const p = getPlayer();
    if (!p || !p.isK2D || !p.setRelightBg) return;
    const key = effSceneId();
    const seq = ++bgSeq;
    // Do not project the greenhouse windows onto a previous or pending plate.
    loadedScene = null;
    if (key === SCENE_NONE) return;
    try {
      const im = bgCache.get(key) || await loadImg(charScenes.byId.get(key).url);
      bgCache.set(key, im);
      if (seq !== bgSeq) return;
      const pNow = getPlayer();
      if (pNow && pNow.isK2D && pNow.setRelightBg) {
        pNow.setRelightBg(im);
        loadedScene = key;
      }
    } catch (_) {}
  }

  function renderBar() {
    document.body.classList.toggle('acrylic', mood !== 'off' && matfxState.style === 'acrylic');
    bar.innerHTML = '';
    bar.setAttribute('role', 'group');
    bar.setAttribute('aria-label', t('环境、画风与氛围', 'Place, style and mood'));
    const lit = mood !== 'off';

    const el = (tag, cls, parent) => {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (parent) parent.appendChild(n);
      return n;
    };
    const addRow = (cls) => el('div', `cm-row ${cls}`, bar);
    const addGroup = (parent, labelZh, labelEn, cls, showLabel = true) => {
      const grp = el('div', `cm-grp ${cls}`, parent);
      grp.setAttribute('role', 'group');
      grp.setAttribute('aria-label', t(labelZh, labelEn));
      if (showLabel) el('span', 'cm-lbl', grp).textContent = t(labelZh, labelEn);
      return el('div', 'cm-items', grp);
    };
    const addBtn = (parent, { kind, label, title, on, off, swatch, data, id, onClick }) => {
      const b = el('button', `cm-${kind}${on ? ' active' : ''}`, parent);
      b.type = 'button';
      if (id) b.id = id;
      if (data) Object.assign(b.dataset, data);
      el('span', 'cm-t', b).textContent = label;
      if (title) b.title = title;
      if (swatch) b.style.setProperty('--sw', swatch);
      b.setAttribute(kind === 'switch' ? 'aria-pressed' : 'aria-checked', on ? 'true' : 'false');
      if (kind !== 'switch') b.setAttribute('role', 'radio');
      if (off) { b.disabled = true; b.setAttribute('aria-disabled', 'true'); }
      else b.onclick = onClick;
      return b;
    };

    const sceneRow = addGroup(addRow('cm-cards'), '环境', 'Place', 'cm-strip', false);
    const activeScene = effSceneId();
    const addCard = ({ label, thumb, tone, light, plain, on, title, onClick, data }) => {
      const b = el('button', `cm-card${plain ? ' cm-plain' : ''}${light ? ' cm-light' : ''}${on ? ' active' : ''}`, sceneRow);
      b.type = 'button';
      b.setAttribute('role', 'radio');
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      if (title) b.title = title;
      if (data) Object.assign(b.dataset, data);
      const im = el('span', 'cm-thumb', b);
      if (thumb) im.style.backgroundImage = `url("${thumb}")`;
      if (tone) im.style.background = tone;
      el('span', 'cm-t', b).textContent = label;
      b.onclick = onClick;
      return b;
    };
    for (const sc of charScenes.bar) {
      addCard({
        label: getLang() === 'en' ? sc.en : sc.zh,
        thumb: sc.thumb,
        data: { scene: sc.id },
        on: lit && activeScene === sc.id,
        title: sc.id === 'conservatory'
          ? t('花房 · 清透画风下呈现窗边的午后侧光', 'Greenhouse · Afternoon window light with the Clean style')
          : t('把角色放进这个环境，并用它该有的光', 'Place the character in this environment under its own light'),
        onClick: () => setScene(sc.id),
      });
    }
    const plainNow = typeof getBackdrop === 'function' ? getBackdrop() : 'studio';
    const sep = document.createElement('span');
    sep.className = 'cm-sep';
    sep.setAttribute('aria-hidden', 'true');
    sceneRow.appendChild(sep);
    for (const pl of PLAINS) {
      addCard({
        label: getLang() === 'en' ? pl.en : pl.zh,
        tone: pl.tone,
        plain: true,
        light: pl.id === 'paper',
        data: { scene: SCENE_NONE, bg: pl.id },
        on: activeScene === SCENE_NONE && plainNow === pl.id,
        title: t('不放场景图，只留这块纯色舞台', 'No painted environment, just this plain stage'),
        onClick: () => {
          if (typeof setBackdrop === 'function') setBackdrop(pl.id);
          if (mood === 'off') mood = 'golden';
          setScene(SCENE_NONE);
        },
      });
    }

    const ctlRow = addRow('cm-ctl');
    const styleRow = addGroup(ctlRow, '画风', 'Style', 'cm-seg');
    for (const st of STYLES) {
      addBtn(styleRow, {
        kind: 'pick', label: getLang() === 'en' ? st.en : st.zh, swatch: st.sw, data: { style: st.id },
        on: lit && st.id === matfxState.style, off: !lit,
        title: t('切换实时 WebGPU 着色风格，光线与场景不变', 'Switch real-time WebGPU shader style, keeping light and scene'),
        onClick: () => selectStyle(st.id),
      });
    }

    const fxRow = addGroup(ctlRow, '氛围', 'Mood', 'cm-fx');
    addBtn(fxRow, {
      kind: 'switch', label: t('提灯', 'Lantern'), data: { fx: 'lantern' }, on: lanternOn, off: !lit,
      title: t('光源跟随指针，像提着一盏灯', 'The light follows your pointer like a hand-held lantern'),
      onClick: () => { lanternOn = !lanternOn; renderBar(); },
    });
    if (typeof getBreeze === 'function' && typeof toggleBreeze === 'function') {
      addBtn(fxRow, {
        kind: 'switch', label: t('微风', 'Breeze'), data: { fx: 'breeze' }, on: Boolean(getBreeze()),
        title: t('开启或关闭环境微风与浮尘流动', 'Toggle ambient breeze and drifting dust motes'),
        onClick: () => { toggleBreeze(); renderBar(); },
      });
    }
  }

  function setLayerSolo(id) {
    layerSolo = LAYER_GROUPS.some((g) => g.id === id) ? id : 'all';
    const p = getPlayer();
    if (p && p.setLayerSolo) p.setLayerSolo(layerSolo === 'all' ? null : layerSolo);
    if (typeof onLayerSolo === 'function') onLayerSolo(layerSolo);
  }

  function selectStyle(mode) {
    matfxState.style = resolveStyle(mode);
    if (matfxState.style !== 'off' && mood === 'off') {
      setMood('golden');
      return;
    }
    renderBar();
  }

  function setScene(id) {
    sceneSel = (id === SCENE_NONE || charScenes.byId.has(id)) ? id : 'auto';
    const sc = charScenes.byId.get(sceneSel);
    if (sc && mood !== sc.mood) { setMood(sc.mood); return; }
    applyMoodPreset();
    if (currentCharId) ensureCharBg(currentCharId);
    renderBar();
  }

  function setMood(nextMood) {
    mood = MOODS[nextMood] !== undefined ? nextMood : 'off';
    if (mood === 'off') lanternOn = false;
    applyMoodPreset();
    if (mood !== 'off' && currentCharId) {
      ensureCharBg(currentCharId);
    }
    renderBar();
  }

  function syncToggleExpanded() {
    if (toggleBtn) toggleBtn.setAttribute('aria-expanded', barOpen ? 'true' : 'false');
  }

  function setBarOpen(open) {
    if (isEmbed) return;
    barOpen = Boolean(open);
    bar.classList.toggle('open', barOpen);
    syncToggleExpanded();
    if (barOpen && onBarOpen) onBarOpen();
    if (barOpen && mood === 'off') {
      setMood('candle');
    } else {
      if (toggleBtn) toggleBtn.classList.toggle('active', mood !== 'off');
      renderBar();
    }
  }

  if (toggleBtn) {
    toggleBtn.onclick = () => setBarOpen(!barOpen);
  }

  function onCharacterLoaded(charId, entry) {
    if (currentCharId !== charId) {
      matfxState.hairShader = resolveHairShader(charId, requestedHairShader);
    }
    currentCharId = charId;
    charScenes = resolveCharScenes(entry || { id: charId });
    if (sceneSel !== SCENE_NONE && sceneSel !== 'auto' && !charScenes.byId.has(sceneSel)) sceneSel = 'auto';
    if (qScene && sceneSel === 'auto' && charScenes.byId.has(qScene)) {
      sceneSel = qScene;
      if (mood === 'off' && !qMood) mood = charScenes.byId.get(qScene)?.mood || 'golden';
    }
    const sc = charScenes.byId.get(effSceneId());
    if (mood !== 'off' && !qMood && sc?.mood && (sceneSel === 'auto' || sceneSel === qScene)) mood = sc.mood;
    const pNew = getPlayer();
    if (pNew && pNew.setLayerSolo) pNew.setLayerSolo(layerSolo === 'all' ? null : layerSolo);
    applyMoodPreset();
    if (mood !== 'off') {
      ensureCharBg(charId);
    }
    renderBar();
  }

  function setLang() {
    if (toggleBtn) toggleBtn.textContent = t('场景', 'Scene');
    renderBar();
  }

  const openBarIfDesk = () => { if (!isEmbed) { barOpen = true; bar.classList.add('open'); } };
  const qMood = initQs.get('mood') || (initQs.get('relight') === '1' ? 'golden' : '');
  if (qMood && MOODS[qMood] !== undefined) {
    mood = qMood;
    if (mood !== 'off') openBarIfDesk();
  } else if (!isEmbed) {
    mood = 'golden';
    openBarIfDesk();
  }
  const qScene = initQs.get('scene');
  if (qScene && (qScene === SCENE_NONE || charScenes.byId.has(qScene))) {
    sceneSel = qScene;
    if (mood === 'off' && (qScene !== SCENE_NONE || (isEmbed && !qMood))) {
      mood = charScenes.byId.get(qScene)?.mood || 'golden';
      openBarIfDesk();
    }
  }
  const qLantern = initQs.get('lantern');
  if (qLantern === '1') {
    lanternOn = true;
    if (mood === 'off') { mood = 'candle'; openBarIfDesk(); }
  } else if (qLantern === '0') {
    lanternOn = false;
  } else if (!isEmbed && mood !== 'off') {
    lanternOn = true;
  }

  const api = {
    open: () => setBarOpen(true),
    close: () => { barOpen = false; bar.classList.remove('open'); syncToggleExpanded(); setMood('off'); },
    setBarOpen,
    isOpen: () => barOpen,
    setMood,
    setScene,
    getScene: () => effSceneId(),
    setLayerSolo,
    getLayerSolo: () => layerSolo,
    refresh: () => renderBar(),
    getBgMode: () => (liveCfg.enabled ? liveCfg.bgMode : 'off'),
    listScenes: () => charScenes.bar.map((sc) => sc.id),
    listLayerGroups: () => LAYER_GROUPS.map((g) => ({ id: g.id, zh: g.zh, en: g.en })),
    getMapSource: () => getPlayer()?.hasRelightMaps?.() ? 'embedded' : 'geometry',
    setMatFx: (val) => {
      if (typeof val === 'boolean' || typeof val === 'number') {
        matfxState.enabled = Boolean(val);
        matfxState.particles = matfxState.enabled ? 1 : 0;
      } else if (val && typeof val === 'object') {
        if (typeof val.enabled === 'boolean') matfxState.enabled = val.enabled;
        const eyes = getPlayer()?.k2d?.eyeTune;
        if (eyes && typeof val.irisDepth === 'boolean') eyes.irisDepth = val.irisDepth;
        if (val.optics === 'studio' || val.optics === 'classic') matfxState.optics = val.optics;
        if (typeof val.windowLight === 'boolean') matfxState.windowLight = val.windowLight;
        if (HAIR_SHADERS.has(val.hairShader)) matfxState.hairShader = val.hairShader;
        for (const k of ['jewel', 'hairShadow', 'hairAniso', 'eye', 'impasto', 'bloom', 'particles']) {
          if (typeof val[k] === 'number' || typeof val[k] === 'boolean') {
            matfxState[k] = Number(val[k]);
          }
        }
        renderBar();
      }
    },
    setStyle: (mode) => selectStyle(mode),
    getStyle: () => matfxState.style,
    getMatFx: () => ({ ...matfxState, irisDepth: getPlayer()?.k2d?.eyeTune?.irisDepth }),
    resetParticles: () => {
      const p = getPlayer();
      if (p && p.resetRelightParticles) p.resetRelightParticles();
    },
    getFrameStats: () => {
      const p = getPlayer();
      return (p && p.getFrameStats) ? p.getFrameStats() : null;
    },
    setLantern: (on, x, y) => {
      lanternOn = Boolean(on);
      if (!lanternOn) {
        lanternFade = 0;
        ptrInside = false;
        touchLightLocked = false;
        viewX = 0.5;
        viewY = 0.45;
      }
      if (typeof x === 'number' && typeof y === 'number') {
        ptrX = smX = x; ptrY = smY = y; ptrInside = true; touchLightLocked = true;
        viewX = x; viewY = y;
        lanternFade = lanternOn ? 1.0 : 0.0;
      }
      if (lanternOn && mood === 'off') setMood('candle');
      else renderBar();
    },
    setPointerUV: (u, v, lock = true) => {
      ptrX = Math.max(0.03, Math.min(0.97, u));
      ptrY = Math.max(0.03, Math.min(0.97, v));
      ptrInside = true;
      if (lock) touchLightLocked = true;
    },
    getMood: () => mood,
    getLanternState: () => ({
      active: Boolean(liveCfg.enabled && (lanternOn || liveCfg.lantern.strength > 0.05)),
      x: liveCfg.lantern.x,
      y: liveCfg.lantern.y,
      vx: lanVx,
      vy: lanVy,
      strength: liveCfg.lantern.strength,
      ptrInside: ptrInside || touchLightLocked,
      keyDir: liveCfg.keyDir.slice(),
    }),
    onCharacterLoaded,
    setLang,
    syncBreeze: () => renderBar(),
  };
  window.__relight = api;
  window.__cinema = api;
  document.body.classList.toggle('obs-trans', Boolean(isEmbed && effSceneId() === SCENE_NONE));
  syncToggleExpanded();
  renderBar();
  return api;
}
