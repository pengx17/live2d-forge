import { createK2DEngine } from './engine.js?v=10.3.12';
import { clamp } from './head3d_k2d.js?v=10.0.50';

export class K2DStagePlayer {
  constructor(canvas, k2d, opts = {}) {
    this.isK2D = true;
    this.canvas = canvas;
    this.k2d = k2d;
    this.gpu = k2d.gpu;
    this.adapterInfo = k2d.gpu.adapterInfo || {};
    this.width = (k2d.model.size && k2d.model.size[0]) || 2048;
    this.height = (k2d.model.size && k2d.model.size[1]) || 2048;
    this.maxDpr = opts.maxDpr || 2;
    this.baseOffsetY = typeof opts.baseOffsetY === 'number' ? opts.baseOffsetY : 18;
    this.view = { x: 0, y: this.baseOffsetY, zoom: 1.0 };
    this.expressions = [];
    this.hideExprUI = Boolean(k2d.model.hideExprUI);
    this.advancedFeatures = 1;
    this.meshes = [];
    this.meshIds = [];
    this._params = {};
    this._limbDrive = null;
    this._baseSway = k2d.tune.sway;
    this._baseInertia = k2d.tune.inertia;
    this._baseFluff = k2d.tune.fluff;
    this._pendingDt = 0;
    this._timeMs = 0;
    this._advOn = true;
    this._actingOn = true;
    this._disposed = false;
    this._cssW = 800;
    this._cssH = 600;
    this._topInset = 0;
    this._layoutDirty = true;
    this._topEl = document.querySelector('header.topbar');
    this._onResize = () => { this._layoutDirty = true; };
    window.addEventListener('resize', this._onResize, { passive: true });
    this._ro = typeof ResizeObserver === 'function' ? new ResizeObserver(this._onResize) : null;
    if (this._ro) {
      this._ro.observe(canvas);
      if (this._topEl) this._ro.observe(this._topEl);
    }
    k2d.stop();
    k2d.setMode('manual');
  }

  static async fromBytes(canvas, bundleBytes, opts = {}) {
    const k2d = await createK2DEngine(canvas, { bundleBytes, query: opts.query, expressionGuide: opts.expressionGuide, signal: opts.signal });
    return new K2DStagePlayer(canvas, k2d, opts);
  }

  behaviors() {}
  play() {}
  expression(cue) { this._expression = cue; }
  wind(vx, vy) {
    if (!this._disposed && this.k2d.phys && this.k2d.phys.setWind) {
      this.k2d.phys.setWind(vx, vy);
    }
  }
  meshVertices() { return []; }
  _refreshLayout() {
    const rect = this.canvas.getBoundingClientRect();
    this._cssW = Math.max(2, rect.width || window.innerWidth || 800);
    this._cssH = Math.max(2, rect.height || window.innerHeight || 600);
    const topEl = this._topEl || (this._topEl = document.querySelector('header.topbar'));
    this._topInset = (topEl && getComputedStyle(topEl).display !== 'none') ? Math.min(120, topEl.getBoundingClientRect().height || 0) : 0;
    this._layoutDirty = false;
  }
  layout() {
    this._refreshLayout();
    const cssW = this._cssW, cssH = this._cssH;
    const halfY = this.k2d.VIEW.half || 1000;
    const scale = cssH / (2 * halfY);
    const left = cssW * 0.5 - this.k2d.VIEW.cx * scale;
    const top = cssH * 0.5 - this.k2d.VIEW.cy * scale;
    return { scale, left, top };
  }
  setPhysicsStyle(style) {
    if (this._disposed) return;
    if (style === 'jelly') {
      this.k2d.tune.sway = this._baseSway * 1.28;
      this.k2d.tune.inertia = this._baseInertia * 1.32;
    } else {
      this.k2d.tune.sway = this._baseSway;
      this.k2d.tune.inertia = this._baseInertia;
    }
  }
  setHairMaterial(mode) {
    if (this._disposed) return;
    if (mode === 'silky_smooth') this.k2d.tune.fluff = this._baseFluff * 1.25;
    else if (mode === 'heavy_curl') this.k2d.tune.fluff = this._baseFluff * 0.78;
    else this.k2d.tune.fluff = this._baseFluff;
  }
  setAdvanced(v) {
    this._advOn = Boolean(v);
    this.k2d.user.sway = this._advOn ? 1 : 0;
    this.k2d.user.body = this._advOn ? 1 : 0;
    this.k2d.user.puru = this._advOn ? 1 : 0;
  }

  setActingEnabled(v) {
    this._actingOn = Boolean(v);
  }

  setRelightConfig(cfg) {
    if (!this._disposed && this.k2d.setRelightConfig) this.k2d.setRelightConfig(cfg);
  }

  getRelightLantern() {
    return (!this._disposed && this.k2d.getRelightLantern) ? this.k2d.getRelightLantern() : null;
  }

  getEyeScreenUV() {
    if (this._disposed || !this.k2d.getEyeModelCenter) return [0.5, 0.30];
    const [ex, ey] = this.k2d.getEyeModelCenter();
    const lay = this.layout();
    const u = (lay.left + ex * lay.scale) / Math.max(1, this._cssW);
    const v = (lay.top + ey * lay.scale) / Math.max(1, this._cssH);
    return [u, v, this._cssW, this._cssH];
  }

  getJointScreenRects() {
    if (this._disposed) return null;
    const tel = this.k2d.getTelemetry();
    const jp = tel && tel.jointModelPts;
    if (!jp) return null;
    const lay = this.layout();
    const toScr = (mx, my) => [lay.left + mx * lay.scale, lay.top + my * lay.scale];
    const clampRect = (cx, cy, halfW, halfH) => {
      const w = Math.min(this._cssW, Math.max(64, Math.round(halfW * 2)));
      const h = Math.min(this._cssH, Math.max(64, Math.round(halfH * 2)));
      const x = Math.max(0, Math.min(this._cssW - w, Math.round(cx - w * 0.5)));
      const y = Math.max(0, Math.min(this._cssH - h, Math.round(cy - h * 0.5)));
      return { x, y, w, h };
    };
    const [ex, ey] = toScr(jp.eyeCenter[0], jp.eyeCenter[1]);
    const rScr = jp.r0 * lay.scale;
    const face = clampRect(ex, ey + rScr * 0.14, rScr * 1.65, rScr * 1.65);
    const eyes = clampRect(ex, ey + rScr * 0.04, rScr * 1.06, rScr * 0.52);
    const mc = jp.mouthCenter || [jp.hx, jp.chinY - jp.r0 * 0.42];
    const [mx, my] = toScr(mc[0], mc[1]);
    const mouth = clampRect(mx, my + rScr * 0.10, rScr * 0.62, rScr * 0.50);
    const [nx, ny] = toScr(jp.hx, jp.chinY + jp.r0 * 0.55);
    const neckShoulder = clampRect(nx, ny, rScr * 2.1, rScr * 1.85);
    const wrists = (jp.arms || []).map((a) => {
      const wx = a.el[0] * 0.35 + a.tip[0] * 0.65;
      const wy = a.el[1] * 0.35 + a.tip[1] * 0.65;
      const [sx, sy] = toScr(wx, wy);
      return Object.assign({ side: a.side }, clampRect(sx, sy, rScr * 1.35, rScr * 1.55));
    });
    return { cssW: this._cssW, cssH: this._cssH, face, eyes, mouth, neckShoulder, wrists };
  }

  setRelightMaps(normSource, depthSource, matSource = null) {
    if (!this._disposed && this.k2d.setRelightMaps) this.k2d.setRelightMaps(normSource, depthSource, matSource);
  }

  setLayerSolo(group) {
    if (!this._disposed && this.k2d.setLayerSolo) this.k2d.setLayerSolo(group);
  }

  setRelightBg(bgSource) {
    if (!this._disposed && this.k2d.setRelightBg) this.k2d.setRelightBg(bgSource);
  }

  hasRelightMaps() {
    return Boolean(!this._disposed && this.k2d.hasRelightMaps && this.k2d.hasRelightMaps());
  }

  resetRelightParticles() {
    if (!this._disposed && this.k2d.resetRelightParticles) this.k2d.resetRelightParticles();
  }

  getFrameStats() {
    return (!this._disposed && this.k2d.getFrameStats) ? this.k2d.getFrameStats() : null;
  }

  setParameter(id, val) {
    this._params[id] = val;
  }

  setLimbDrive(drive) {
    this._limbDrive = drive || null;
  }

  getSkeletonOverlay() {
    return this.k2d.getSkeletonOverlay ? this.k2d.getSkeletonOverlay() : null;
  }

  triggerBounce(strength = 1.0) {
    if (!this._disposed) this.k2d.triggerBounce(strength);
  }

  applyDrag(dxPx, dyPx, dtSec = 1 / 60) {
    if (!this._disposed) this.k2d.applyDragDelta(dxPx, dyPx, dtSec);
  }

  reset() {
    if (this._disposed) return;
    this._params = {};
    this._limbDrive = null;
    this._pendingDt = 0;
    this._timeMs = 0;
    this._expression = null;
    if (this.k2d && this.k2d.reset) this.k2d.reset();
  }

  update(dt) {
    if (this._disposed) return;
    const step = Math.max(0, Math.min(dt || 0, 0.05));
    this._pendingDt += step;
    this._timeMs += step * 1000;
  }

  _syncCanvasAndView() {
    if (this._layoutDirty) this._refreshLayout();
    const cssW = this._cssW;
    const cssH = this._cssH;
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxDpr);
    const bw = Math.max(2, Math.round(cssW * dpr));
    const bh = Math.max(2, Math.round(cssH * dpr));
    if (this.canvas.width !== bw || this.canvas.height !== bh) {
      this.canvas.width = bw;
      this.canvas.height = bh;
    }
    const z = Math.max(0.25, this.view.zoom || 1.0);
    const half = (this.k2d.VIEW0.half * 1.14) / z;
    const upp = (2 * half) / cssH;
    const shiftY = ((this.view.y || 0) - this.baseOffsetY) + this._topInset * 0.65;
    this.k2d.VIEW.half = half;
    this.k2d.VIEW.cx = this.k2d.VIEW0.cx - (this.view.x || 0) * upp;
    this.k2d.VIEW.cy = this.k2d.VIEW0.cy - shiftY * upp;
  }

  draw() {
    if (this._disposed) return;
    this._syncCanvasAndView();
    const p = this._params;
    const dt = this._pendingDt;
    this._pendingDt = 0;

    const rawYaw = typeof p.ParamAngleX === 'number' ? clamp(p.ParamAngleX * 1.45, -30, 30) : 0;
    const rawPitch = typeof p.ParamAngleY === 'number' ? clamp(p.ParamAngleY * 1.85, -25, 25) : 0;
    const rawRoll = typeof p.ParamAngleZ === 'number' ? clamp(p.ParamAngleZ * 1.15, -25, 25) : 0;
    const bodyX = typeof p.ParamBodyAngleX === 'number' ? clamp(p.ParamBodyAngleX / 11, -1, 1) : 0;
    const bodyY = typeof p.ParamBodyAngleY === 'number' ? clamp(p.ParamBodyAngleY / 7, -1, 1) : 0;
    const bodyZ = typeof p.ParamBodyAngleZ === 'number' ? clamp(p.ParamBodyAngleZ / 8, -1, 1) : 0;
    const bodyLean = typeof p.ParamBodyLean === 'number' ? clamp(p.ParamBodyLean, -1, 1) : 0;
    const normEye = (v) => (typeof v === 'number' ? (v >= 0.88 ? 1.0 : clamp(v / 0.88, 0, 1)) : 1.0);
    const eyeL = normEye(p.ParamEyeLOpen);
    const eyeR = normEye(p.ParamEyeROpen);
    const rawEyeSmile = 0.5 * ((typeof p.ParamEyeLSmile === 'number' ? p.ParamEyeLSmile : 0) + (typeof p.ParamEyeRSmile === 'number' ? p.ParamEyeRSmile : 0));
    const eyeSmile = rawEyeSmile > 0.14 ? clamp((rawEyeSmile - 0.14) / 0.86, 0, 1) : 0;
    const gazeX = typeof p.ParamEyeBallX === 'number' ? clamp(p.ParamEyeBallX, -1, 1) : 0;
    // Stage convention: +ParamEyeBallY looks UP; K2D engine convention: -gazeY looks UP.
    const gazeY = typeof p.ParamEyeBallY === 'number' ? clamp(-p.ParamEyeBallY, -1, 1) : 0;
    const browL = typeof p.ParamBrowLY === 'number' ? p.ParamBrowLY : 0;
    const browR = typeof p.ParamBrowRY === 'number' ? p.ParamBrowRY : 0;
    const browY = clamp(0.5 * (browL + browR), -1, 1);
    const browAngle = clamp(0.5 * ((typeof p.ParamBrowLAngle === 'number' ? p.ParamBrowLAngle : 0) + (typeof p.ParamBrowRAngle === 'number' ? p.ParamBrowRAngle : 0)), -1, 1);
    const browForm = clamp(0.5 * ((typeof p.ParamBrowLForm === 'number' ? p.ParamBrowLForm : 0) + (typeof p.ParamBrowRForm === 'number' ? p.ParamBrowRForm : 0)), -1, 1);
    const cheek = typeof p.ParamCheek === 'number' ? clamp(p.ParamCheek, 0, 1) : 0;
    const mouthOpen = typeof p.ParamMouthOpenY === 'number' ? clamp(p.ParamMouthOpenY, 0, 1) : 0;
    const mouthForm = typeof p.ParamMouthForm === 'number' ? clamp(p.ParamMouthForm, -1, 1) : 0;
    const vI = typeof p.ParamI === 'number' ? p.ParamI : 0;
    const vE = typeof p.ParamE === 'number' ? p.ParamE : 0;
    const vU = typeof p.ParamU === 'number' ? p.ParamU : 0;
    const vO = typeof p.ParamO === 'number' ? p.ParamO : 0;
    const funnel = typeof p.ParamMouthFunnel === 'number' ? p.ParamMouthFunnel : 0;
    const pucker = typeof p.ParamMouthPuckerWiden === 'number' ? p.ParamMouthPuckerWiden : 0;
    const mouthRound = clamp((vO * 0.45 + vU * 0.55 + funnel * 0.55) * clamp(mouthOpen * 1.4, 0, 1), 0, 1);
    const mouthWidth = clamp(1.0 + (vI * 0.10 + vE * 0.06 - vU * 0.14 - vO * 0.10 - funnel * 0.12) * clamp(mouthOpen * 1.2, 0, 1), 0.80, 1.12);

    const p2lMouthParams = {
      ParamMouthOpenY: mouthOpen,
      ParamMouthForm: mouthForm,
      ParamA: typeof p.ParamA === 'number' ? p.ParamA : 0,
      ParamI: vI,
      ParamU: vU,
      ParamE: vE,
      ParamO: vO,
      ParamMouthFunnel: funnel,
      ParamMouthPuckerWiden: pucker,
      ParamMouthX: typeof p.ParamMouthX === 'number' ? p.ParamMouthX : 0,
      ParamMouthPressLipOpen: typeof p.ParamMouthPressLipOpen === 'number' ? p.ParamMouthPressLipOpen : 0,
      ParamJawOpen: typeof p.ParamJawOpen === 'number' ? p.ParamJawOpen : 0,
    };

    this.k2d.stepExternal(dt, this._timeMs, {
      immediate: true,
      idle: this._advOn,
      acting: this._advOn && this._actingOn,
      yaw: rawYaw,
      pitch: rawPitch,
      roll: rawRoll,
      bodyX,
      bodyY,
      bodyZ,
      bodyLean,
      eyeL,
      eyeR,
      eyeSmile,
      gazeX,
      gazeY,
      browY,
      browAngle,
      browForm,
      cheek,
      mouthOpen,
      mouthForm,
      mouthWidth,
      mouthRound,
      p2lMouthParams,
      expression: this._expression,
      limbDrive: this._limbDrive,
    }, true);
  }

  getTelemetry() {
    return this.k2d.getTelemetry();
  }

  getSafeEnvelope() {
    return this.k2d.head.getSafeEnvelope();
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    window.removeEventListener('resize', this._onResize);
    if (this._ro) { try { this._ro.disconnect(); } catch (_) {} this._ro = null; }
    this.k2d.dispose();
  }
}
