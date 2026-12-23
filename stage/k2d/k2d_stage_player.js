import { createK2DEngine } from './engine.js';
import { clamp } from './head3d_k2d.js';

export { sampleVoiceFrame } from './engine.js';

export class K2DStagePlayer {
  constructor(canvas, k2d, opts = {}) {
    const [width = 2048, height = 2048] = k2d.model.size || [];
    const baseOffsetY = typeof opts.baseOffsetY === 'number' ? opts.baseOffsetY : 18;
    const topEl = document.querySelector('header.topbar');
    Object.assign(this, {
      isK2D: true, canvas, k2d, gpu: k2d.gpu, adapterInfo: k2d.gpu.adapterInfo || {},
      width, height, maxDpr: opts.maxDpr || 2, baseOffsetY, view: { x: 0, y: baseOffsetY, zoom: 1 },
      _params: {}, _limbDrive: null, _baseSway: k2d.tune.sway, _baseInertia: k2d.tune.inertia,
      _pendingDt: 0, _timeMs: 0, _advOn: true, _actingOn: true, _disposed: false,
      _cssW: 800, _cssH: 600, _topInset: 0, _layoutDirty: true, _topEl: topEl,
      _onResize: () => { this._layoutDirty = true; },
    });
    window.addEventListener('resize', this._onResize, { passive: true });
    this._ro = typeof ResizeObserver === 'function' ? new ResizeObserver(this._onResize) : null;
    if (this._ro) {
      this._ro.observe(canvas);
      if (topEl) this._ro.observe(topEl);
    }
  }

  static async fromBytes(canvas, bundleBytes, opts = {}) {
    const k2d = await createK2DEngine(canvas, { bundleBytes, query: opts.query, expressionGuide: opts.expressionGuide, signal: opts.signal });
    return new K2DStagePlayer(canvas, k2d, opts);
  }

  expression(cue) { this._expression = cue; }
  setExpr(name, immediate = false) { if (!this._disposed) this.k2d.setExpr?.(name, immediate); }
  wind(vx, vy) { if (!this._disposed) this.k2d.phys?.setWind?.(vx, vy); }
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
    const { half, cx, cy } = this.k2d.VIEW;
    const scale = this._cssH / (2 * (half || 1000));
    return { scale, left: this._cssW * 0.5 - cx * scale, top: this._cssH * 0.5 - cy * scale };
  }
  setPhysicsStyle(style) {
    if (this._disposed) return;
    const j = style === 'jelly';
    this.k2d.tune.sway = this._baseSway * (j ? 1.28 : 1);
    this.k2d.tune.inertia = this._baseInertia * (j ? 1.32 : 1);
  }
  setAdvanced(v) {
    this.k2d.user.sway = this.k2d.user.body = this.k2d.user.puru = (this._advOn = Boolean(v)) ? 1 : 0;
  }
  setActingEnabled(v) { this._actingOn = Boolean(v); }

  setRelightConfig(cfg) { if (!this._disposed) this.k2d.setRelightConfig?.(cfg); }
  getRelightLantern() { return this._disposed ? null : this.k2d.getRelightLantern?.() ?? null; }
  getEyeScreenUV() {
    if (this._disposed || !this.k2d.getEyeModelCenter) return [0.5, 0.30];
    const [ex, ey] = this.k2d.getEyeModelCenter(), lay = this.layout();
    return [(lay.left + ex * lay.scale) / Math.max(1, this._cssW), (lay.top + ey * lay.scale) / Math.max(1, this._cssH), this._cssW, this._cssH];
  }

  getJointScreenRects() {
    if (this._disposed) return null;
    const jp = this.k2d.getTelemetry()?.jointModelPts;
    if (!jp) return null;
    const lay = this.layout();
    const toScr = (mx, my) => [lay.left + mx * lay.scale, lay.top + my * lay.scale];
    const clampRect = (cx, cy, halfW, halfH) => {
      const w = clamp(Math.round(halfW * 2), 64, this._cssW);
      const h = clamp(Math.round(halfH * 2), 64, this._cssH);
      return { x: clamp(Math.round(cx - w * 0.5), 0, this._cssW - w), y: clamp(Math.round(cy - h * 0.5), 0, this._cssH - h), w, h };
    };
    const [ex, ey] = toScr(jp.eyeCenter[0], jp.eyeCenter[1]), rScr = jp.r0 * lay.scale;
    const face = clampRect(ex, ey + rScr * 0.14, rScr * 1.65, rScr * 1.65);
    const eyes = clampRect(ex, ey + rScr * 0.04, rScr * 1.06, rScr * 0.52);
    const mc = jp.mouthCenter || [jp.hx, jp.chinY - jp.r0 * 0.42];
    const [mx, my] = toScr(mc[0], mc[1]);
    const mouth = clampRect(mx, my + rScr * 0.10, rScr * 0.62, rScr * 0.50);
    const [nx, ny] = toScr(jp.hx, jp.chinY + jp.r0 * 0.55);
    const neckShoulder = clampRect(nx, ny, rScr * 2.1, rScr * 1.85);
    const wrists = jp.wrists ? jp.wrists.map(({ side, point }) => ({ side, ...clampRect(...toScr(...point), rScr * 1.35, rScr * 1.55) })) : (jp.arms || []).map((a) => ({
      side: a.side, ...clampRect(...toScr(a.el[0] * 0.35 + a.tip[0] * 0.65, a.el[1] * 0.35 + a.tip[1] * 0.65), rScr * 1.35, rScr * 1.55),
    }));
    return { cssW: this._cssW, cssH: this._cssH, face, eyes, mouth, neckShoulder, wrists };
  }

  setLayerSolo(group) { if (!this._disposed) this.k2d.setLayerSolo?.(group); }
  setRelightBg(bgSource) { if (!this._disposed) this.k2d.setRelightBg?.(bgSource); }
  hasRelightMaps() { return !this._disposed && Boolean(this.k2d.hasRelightMaps?.()); }
  resetRelightParticles() { if (!this._disposed) this.k2d.resetRelightParticles?.(); }
  getFrameStats() { return this._disposed ? null : this.k2d.getFrameStats?.() ?? null; }
  setParameter(id, val) { this._params[id] = val; }
  setLimbDrive(drive) { this._limbDrive = drive || null; }
  getSkeletonOverlay() { return this.k2d.getSkeletonOverlay?.() ?? null; }
  applyDrag(dxPx, dyPx, dtSec = 1 / 60) { if (!this._disposed) this.k2d.applyDragDelta(dxPx, dyPx, dtSec); }

  reset() {
    if (this._disposed) return;
    this._params = {};
    this._limbDrive = this._expression = null;
    this._pendingDt = this._timeMs = 0;
    this.k2d?.reset?.();
  }

  update(dt) {
    if (this._disposed) return;
    const step = clamp(dt || 0, 0, 0.05);
    if (this.k2d.getSkeletonDebug && this._pendingDt) this.draw(false);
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

  draw(doDraw = true) {
    if (this._disposed) return;
    this._syncCanvasAndView();
    const p = this._params, dt = this._pendingDt;
    this._pendingDt = 0;

    const num = (v) => (typeof v === 'number' ? v : 0);
    const normEye = (v) => (typeof v === 'number' ? (v >= 0.88 ? 1 : clamp(v / 0.88, 0, 1)) : 1);
    const rawEyeSmile = 0.5 * (num(p.ParamEyeLSmile) + num(p.ParamEyeRSmile));
    const mouthOpen = clamp(num(p.ParamMouthOpenY), 0, 1);
    const mouthForm = clamp(num(p.ParamMouthForm), -1, 1);
    const p2lMouthParams = {
      ParamMouthOpenY: mouthOpen, ParamMouthForm: mouthForm,
      ParamA: num(p.ParamA), ParamI: p.ParamI ?? 0, ParamE: p.ParamE ?? 0, ParamU: p.ParamU ?? 0, ParamO: p.ParamO ?? 0,
      ParamMouthFunnel: p.ParamMouthFunnel ?? 0, ParamMouthPuckerWiden: p.ParamMouthPuckerWiden ?? 0,
      ParamMouthSeal: p.ParamMouthSeal ?? 0, ParamMouthBite: p.ParamMouthBite ?? 0,
      ParamMouthX: num(p.ParamMouthX), ParamMouthPressLipOpen: num(p.ParamMouthPressLipOpen), ParamJawOpen: num(p.ParamJawOpen),
    };

    const t = this.k2d.tune, nr = this.k2d.hasNeuralRig, f9 = this.k2d.head?.hasFaceDepth;
    const yawIn = num(p.ParamAngleX), pitchIn = num(p.ParamAngleY), rollIn = num(p.ParamAngleZ);
    this.k2d.stepExternal(dt, this._timeMs, {
      immediate: true,
      idle: this._advOn,
      acting: this._advOn && this._actingOn,
      yaw: clamp(nr ? yawIn : f9 ? yawIn * 30 / Math.max(1, t.yawMax) : yawIn * 1.45, -30, 30),
      pitch: clamp(nr ? pitchIn : f9 ? pitchIn * 25 / Math.max(1, pitchIn >= 0 ? t.upMax : t.downMax) : pitchIn * 1.85, -25, 25),
      roll: clamp(nr ? rollIn : f9 ? rollIn * 25 / Math.max(1, t.rollMax) : rollIn * 1.15, -25, 25),
      bodyX: clamp(num(p.ParamBodyAngleX) / 11, -1, 1),
      bodyY: clamp(num(p.ParamBodyAngleY) / 7, -1, 1),
      bodyZ: clamp(num(p.ParamBodyAngleZ) / 8, -1, 1),
      bodyLean: clamp(num(p.ParamBodyLean), -1, 1),
      eyeL: normEye(p.ParamEyeLOpen),
      eyeR: normEye(p.ParamEyeROpen),
      eyeSmile: rawEyeSmile > 0.14 ? clamp((rawEyeSmile - 0.14) / 0.86, 0, 1) : 0,
      gazeX: clamp(num(p.ParamEyeBallX), -1, 1),
      // Stage convention: +ParamEyeBallY looks UP; K2D engine convention: -gazeY looks UP.
      gazeY: clamp(-num(p.ParamEyeBallY), -1, 1),
      browY: clamp(0.5 * (num(p.ParamBrowLY) + num(p.ParamBrowRY)), -1, 1),
      browAngle: clamp(0.5 * (num(p.ParamBrowLAngle) + num(p.ParamBrowRAngle)), -1, 1),
      browForm: clamp(0.5 * (num(p.ParamBrowLForm) + num(p.ParamBrowRForm)), -1, 1),
      cheek: clamp(num(p.ParamCheek), 0, 1),
      mouthOpen, mouthForm, mouthWidth: 1, mouthRound: 0,
      p2lMouthParams,
      expression: this._expression,
      limbDrive: this._limbDrive,
      skeleton: this._limbDrive?.skeleton,
    }, doDraw);
    if (this.k2d.getSkeletonDebug) this._limbDrive = null;
  }

  getTelemetry() { return this.k2d.getTelemetry(); }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    window.removeEventListener('resize', this._onResize);
    if (this._ro) { try { this._ro.disconnect(); } catch (_) {} this._ro = null; }
    this.k2d.dispose();
  }
}
