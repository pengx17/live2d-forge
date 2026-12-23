import { resolveFaceDepth, sampleFaceDepth } from './face_depth.js';

export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const sstep = (a, b, v) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
export const DEG = Math.PI / 180;
export const TAU = Math.PI * 2;
export const smoother = (t) => t * t * t * (t * (t * 6 - 15) + 10);

export function createHead3D(model, layers, tune, q = new URLSearchParams()) {
  const FACE_ROWS = model.curves.face;
  const HX = FACE_ROWS.cx;
  const FACE_TOP = FACE_ROWS.y0;
  const FACE_H = FACE_ROWS.R.length;
  const CHIN_Y = FACE_TOP + FACE_H - 1;
  const R0 = Math.max(...FACE_ROWS.R);
  const S = FACE_H / 1056;

  const fy = (refY) => FACE_TOP + ((refY - 111) / 1056) * FACE_H;
  const eyeMidY = model.curves.eyeR && model.curves.eyeL
    ? 0.5 * (model.curves.eyeR.iris[1] + model.curves.eyeL.iris[1])
    : fy(778);
  const PY = eyeMidY + 0.04 * FACE_H;
  const CHIN_X = typeof FACE_ROWS.chinX === 'number' ? FACE_ROWS.chinX : HX;
  const PIV = [CHIN_X, CHIN_Y - 0.025 * FACE_H];
  const cups = model.bustCups;
  const cupScale = model.size?.[0] / Math.max(256, cups?.canvas || 2048);
  const clavicleY = Number.isFinite(cups?.shoulderY) ? cups.shoulderY * cupScale : NaN;
  const neckLength = (clavicleY - CHIN_Y) / FACE_H;
  const neckWeight = model.neck?.complete && neckLength > 0 && neckLength < 1 && clavicleY < model.size[1]
    ? sstep(0.18, 0.5, neckLength) : 0;
  const clavicle = [0, 0];
  const BODY_BOTTOM = model.yMax || (model.size ? model.size[1] : CHIN_Y + 1.2 * FACE_H);
  const BODY_SPAN = Math.max(200 * S, BODY_BOTTOM - CHIN_Y);
  const EDGE_BAND = 44 * S;

  const initCr = Math.cos((model.headRestRoll || 0) * DEG);
  const initSr = Math.sin((model.headRestRoll || 0) * DEG);
  const pose = {
    sinY: 0, cosY: 1, sinP: 0, cosP: 1, sr: initSr, cr: initCr,
    clumpC1: initCr, clumpS1: initSr, hairC1: initCr, hairS1: initSr, neckCr: 1, neckSr: 0,
    ox: 0, oy: 0, down: 0, tiltT: 0, restRoll: (model.headRestRoll || 0) * DEG, headRollDelta: 0, anchorDx: 0, anchorDy: 0,
  };
  const body = {
    breath: 0, sway: 0, roll: 0, cr: 1, sr: 0, act: 0, sh: 0,
    sv: 0, sx: null, rv: 0, rx: null, hb: 0,
    liftY: 0, liftV: 0, lean: 0, leanV: 0, turnX: 0, turnY: 0,
    bounceY: 0, bounceV: 0, hemPhi: 0, hemW: 0,
  };

  const knots = (pts) => (y) => {
    if (y <= pts[0][0]) return pts[0][1];
    for (let i = 1; i < pts.length; i++) {
      if (y <= pts[i][0]) return lerp(pts[i - 1][1], pts[i][1], sstep(pts[i - 1][0], pts[i][0], y));
    }
    return pts[pts.length - 1][1];
  };

  const MP = model.pitch || {};
  const PITCH = {
    top: q.has('pTop') ? +q.get('pTop') : (typeof MP.top === 'number' ? MP.top : 0.0),
    upK: q.has('pUpK') ? +q.get('pUpK') : (typeof MP.upK === 'number' ? MP.upK : 1.3),
    downK: q.has('pDownK') ? +q.get('pDownK') : (typeof MP.downK === 'number' ? MP.downK : 1.35),
    chinUp: q.has('pChin') ? +q.get('pChin') : (typeof MP.chinUp === 'number' ? MP.chinUp : 0.35),
    jawUpZ: typeof MP.jawUpZ === 'number' ? MP.jawUpZ : -0.75,
    cheekUpZ: typeof MP.cheekUpZ === 'number' ? MP.cheekUpZ : -0.6,
  };
  const FD = {
    a: q.has('fdA') ? +q.get('fdA') : 0.5,
    b: q.has('fdB') ? +q.get('fdB') : 0.72,
    k: q.has('fdK') ? +q.get('fdK') : 0.8,
    g: q.has('fdG') ? +q.get('fdG') : 0.14,
    s: q.has('fdS') ? +q.get('fdS') : 0.25,
  };
  const TILT_K = q.has('tiltK') ? +q.get('tiltK') : 0.6;
  const TILT_Y0 = CHIN_Y;

  let z0pFn = null;
  const sampleRow = (arr, y) => {
    const f = clamp(y - FACE_ROWS.y0, 0, arr.length - 1);
    const i = Math.min(Math.floor(f), arr.length - 2);
    return Math.max(lerp(arr[i], arr[i + 1], f - i) - EDGE_BAND, 6 * S);
  };
  const hasAsymR = Array.isArray(FACE_ROWS.RL) && Array.isArray(FACE_ROWS.RR);
  const y880 = fy(880), y1167 = CHIN_Y, y600 = fy(600), y760 = fy(760), y980 = fy(980), y1120 = fy(1120), y960 = fy(960);
  const SKIN = {
    R: (y) => sampleRow(FACE_ROWS.R, y),
    RL: hasAsymR ? (y) => sampleRow(FACE_ROWS.RL, y) : null,
    RR: hasAsymR ? (y) => sampleRow(FACE_ROWS.RR, y) : null,
    R_side: hasAsymR
      ? (y, dx) => lerp(sampleRow(FACE_ROWS.RL, y), sampleRow(FACE_ROWS.RR, y), sstep(-0.35 * R0, 0.35 * R0, dx))
      : null,
    Zc: knots([
      [FACE_TOP, 0],
      [fy(300), 0.8 * R0],
      [fy(582), 1.02 * R0],
      [fy(820), 0.98 * R0],
      [fy(945), 1.15 * R0],
      [fy(1020), 1.0 * R0],
      [CHIN_Y, 0.8 * R0],
    ]),
    Z0: (y) => 0.8 * R0 * Math.pow(clamp((y - y880) / Math.max(1, y1167 - y880), 0, 1), 1.3),
    Z0P: (y) => (z0pFn || (z0pFn = knots([
      [fy(586), 0],
      [fy(745), PITCH.cheekUpZ * R0],
      [fy(871), PITCH.jawUpZ * R0],
      [fy(1019), 0],
      [CHIN_Y, PITCH.chinUp * R0],
    ])))(y),
    Z0D: knots([[fy(745), 0], [y880, 0.1 * R0], [y980, 0.85 * R0], [CHIN_Y, 0.95 * R0]]),
    Z0D2: knots([[y600, 0], [fy(745), FD.a * R0], [y880, FD.b * R0], [y980, 0.85 * R0], [CHIN_Y, 0.95 * R0]]),
    crown: true,
    band: EDGE_BAND,
    k: 1,
    bulge: (y) => (typeof model.cheekBulge === 'number' ? model.cheekBulge : 1) * (0.17 + 0.1 * Math.exp(-(((y - y960) / (170 * S)) ** 2))),
  };
  const SHADE = Object.assign({}, SKIN, { Z0P: (y) => 0.85 * SKIN.Zc(y), Z0D: null });

  const crown = (r) => (y) => {
    const y300 = fy(300), span = 262 * S;
    return y < y300 ? r * Math.sqrt(Math.max(0.04, 1 - ((y300 - y) / span) ** 2)) : r;
  };
  const zero = () => 0;
  const shell = (rMul, zc, k) => ({
    R: crown(rMul * R0),
    Zc: (y) => zc * R0 * sstep(fy(40), fy(420), y),
    Z0: zero,
    band: 0,
    k,
    bulge: () => 0.1,
  });

  const HAT_L = (() => {
    const a = layers.filter((L) => L.path === '頭/帽子');
    if (!Array.isArray(model.hatParts) || a.length < 2) return a[0];
    const b = a.filter((L) => L.name === '帽子' || model.hatParts.includes(L.name));
    if (b.length < 2) return a[0];
    const y0 = Math.min(...b.map((L) => L.y)), y1 = Math.max(...b.map((L) => L.y + L.h));
    return { y: y0, h: y1 - y0 };
  })();
  const HD = (() => {
    const d = q.has('hatDome') ? (+q.get('hatDome') ? {} : null) : model.hatDome === true ? {} : (model.hatDome || null);
    if (!d || !HAT_L) return null;
    const num = (k, def) => (q.has('hd_' + k) ? +q.get('hd_' + k) : typeof d[k] === 'number' ? d[k] : def);
    const o = {
      top: num('top', 0.12), brim: num('brim', 1.0),
      upTop: num('upTop', 0.6), upBrim: num('upBrim', 0.95),
      yawTop: num('yawTop', 0.3), yawBrim: num('yawBrim', 0.78),
      p: num('p', 1.8),
    };
    o.y0 = HAT_L.y;
    o.h = Math.max(1, HAT_L.h * num('at', 0.75));
    o.f = (y) => 1 - Math.pow(1 - clamp((y - o.y0) / o.h, 0, 1), o.p);
    return o;
  })();

  const y40 = fy(40), y620 = fy(620);
  const backZ = Array.isArray(model.backShellZ) ? model.backShellZ : [-0.22, -0.46];
  const SHELL = {
    bangs: shell(1.091, 1.1, 1),
    side: shell(1.26, 1.1, 0.2),
    sideL: shell(1.30, 0.95, 0.25),
    sideR: shell(1.30, 0.95, 0.25),
    crown: shell(1.24, 0.42, 0.65),
    cap: shell(1.26, -0.1, 1),
    back1: shell(1.26, -0.3, 1),
    back2: shell(1.26, -0.5, 1),
    bun: shell(1.26, -0.25, 1),
    clumpFront: { R: () => 1.587 * R0, Zc: (y) => lerp(0.55, 0.90, sstep(y40, y620, y)) * R0, Z0: zero, band: 0, k: 1, bulge: () => 0.08 },
    midHair: { R: () => 1.587 * R0, Zc: (y) => lerp(0.45, 0.65, sstep(y40, y620, y)) * R0, Z0: zero, band: 0, k: 1, bulge: () => 0.06 },
    clumpBack: { R: () => 1.686 * R0, Zc: (y) => lerp(backZ[0], backZ[1], sstep(y40, y620, y)) * R0, Z0: zero, band: 0, k: 1, bulge: () => 0.08 },
    accessory: { R: () => 1.62 * R0, Zc: (y) => lerp(0.70, 1.05, sstep(y40, y620, y)) * R0, Z0: zero, band: 0, k: 1, bulge: () => 0.08 },
    hat: HD
      ? {
          R: () => 2.38 * R0,
          Zc: (y) => lerp(HD.yawTop, HD.yawBrim, HD.f(y)) * R0,
          Z0: zero,
          band: 0,
          k: 1,
          bulge: () => 0.05,
          ZP: (y) => {
            const f = HD.f(y);
            return lerp(lerp(HD.top, HD.brim, f), lerp(HD.upTop, HD.upBrim, f), sstep(-0.07, 0.07, pose.sinP)) * R0;
          },
        }
      : { R: () => 2.38 * R0, Zc: () => 0.50 * R0, Z0: zero, band: 0, k: 1, bulge: () => 0.05 },
  };

  function pitchY(y, z1) {
    if (pose.down > 0 && z1 < 0) z1 = 0;
    const topDrop = pose.down * PITCH.top * FACE_H * (1 - sstep(FACE_TOP, FACE_TOP + 0.3 * FACE_H, y));
    return PY + (y - PY) * pose.cosP - z1 * pose.sinP + topDrop;
  }

  const faceDepth = resolveFaceDepth(model, { HX, FACE_TOP, FACE_H, CHIN_Y, CHIN_X, R0, S, eyeMidY });
  const hasDepthGrid = Boolean(faceDepth);
  const zPivotNorm = hasDepthGrid ? clamp(faceDepth.zPivot, -0.60, 0) : 0;
  const isTrue3D = model.head3dMode === 'true3d' || hasDepthGrid;
  const yMid3D = eyeMidY + 0.08 * FACE_H;
  const fLens = 8.8 * R0;
  const zMaxFace = 0.62 * R0;
  const zPivotPx = () => zPivotNorm * R0 * tune.depth;
  const zAnchorPx = () => lerp(zPivotPx(), faceDepth3D(PIV[0], PIV[1]), 0.40);
  const vEyeNorm = clamp((eyeMidY - FACE_TOP) / Math.max(FACE_H, 1), 0.32, 0.68);
  const jawRound = clamp(((SKIN.R(lerp(eyeMidY, CHIN_Y, 0.72)) + EDGE_BAND) / Math.max(R0 + EDGE_BAND, 1) - 0.52) / 0.34, 0, 1);
  const faceL = (layers || []).find((l) => l.name === '輪郭ベース');
  let earOvL = 0.22 * R0, earOvR = 0.22 * R0;
  if (faceL) for (const l of layers || []) {
    if (!l.path || !/^頭\/耳($|\/)/.test(l.path)) continue;
    if (l.x + l.w * 0.5 < HX) earOvR = clamp((l.x + l.w) - faceL.x, 0.08 * R0, 0.55 * R0);
    else earOvL = clamp((faceL.x + faceL.w) - l.x, 0.08 * R0, 0.55 * R0);
  }

  function faceDepth3D(x, y) {
    if (hasDepthGrid) return sampleFaceDepth(faceDepth, x, y) * R0 * tune.depth;
    const u = clamp((x - HX) / Math.max(1.22 * (R0 + EDGE_BAND), 8 * S), -1, 1);
    const v = clamp((y - yMid3D) / Math.max(1, 0.78 * FACE_H), -1, 1);
    return zMaxFace * tune.depth * Math.cos(Math.PI * 0.5 * u) * (0.72 + 0.28 * Math.cos(Math.PI * 0.5 * v));
  }

  function project3DPoint(x, y, z0, out, zPitch = z0) {
    const x0 = x - HX, y0 = y - PY, zP = zPivotPx(), dzX = z0 - zP, dzP = zPitch - zP;
    const x1 = x0 * pose.cosY + dzX * pose.sinY;
    const z1 = -x0 * pose.sinY + dzP * pose.cosY;
    const y2 = y0 * pose.cosP - z1 * pose.sinP;
    const z2 = y0 * pose.sinP + z1 * pose.cosP;
    const persp = fLens / Math.max(fLens * 0.4, fLens - (z2 - dzP));
    out[0] = HX + x1 * persp - pose.anchorDx;
    out[1] = PY + y2 * persp - pose.anchorDy;
  }

  const stem = model.rigidPins?.headwear_base, flower = model.rigidPins?.headwear_detail_front;
  const hairShell = Boolean(isTrue3D && q.get('hairShell') !== '0' && R0 > 0 && eyeMidY > FACE_TOP
    && stem?.surf === 'clumpFront' && flower?.surf === 'clumpFront' && stem.follow === flower.follow
    && model.hairClumps?.[stem.follow] && stem.anchor?.[0] > HX + R0 && stem.anchor[1] < eyeMidY
    && stem.anchor[0] === flower.anchor?.[0] && stem.anchor[1] === flower.anchor?.[1]);
  // Fit in local units of the reference dome (face radius 138). Both
  // painted crown layers must share the same outer rim.
  const unit = R0 / 138;
  function crownDepth(x, y) {
    const u = ((x - HX) / unit + 8.55) / 236;
    const v = sstep(-135, 45, (y - FACE_TOP) / unit);
    return unit * ((44 + 121 * v) * (1 - 0.78 * Math.min(1.32, u * u)) + 9 * u);
  }

  function projectPin(frame, petals, x, y, out) {
    frame.apply(x, y, out);
    const turn = sstep(0, 0.075, Math.hypot(pose.sinY, pose.sinP));
    if (!turn) return;
    const dx = x - frame.ax, dy = y - frame.ay;
    // Keep the hanging pearl round while the stem curves around the far temple.
    const u = dx / unit, v = dy / unit;
    const drop = sstep(47, 83, v);
    const arc = u - drop * 18 * Math.tanh((u - 17) / 18);
    const curl = Math.max(0, arc - 13);
    const relief = petals ? 25 * Math.exp(-0.5 * ((u / 38) ** 2 + (v / 30) ** 2)) : 0;
    const near = 1 - sstep(-0.21, 0, pose.sinY);
    const z = unit * (28 - 1.31 * arc - 0.009 * curl * curl + relief) * (1 - 0.39 * near);
    const tx = dx * pose.cosY + z * pose.sinY;
    const tz = z * pose.cosY - dx * pose.sinY;
    const ty = dy * pose.cosP - tz * pose.sinP;
    const k = fLens / (fLens + z - tz * pose.cosP - dy * pose.sinP);
    out[0] = lerp(out[0], frame.p[0] + k * (tx * pose.cr - ty * pose.sr), turn);
    out[1] = lerp(out[1], frame.p[1] + k * (tx * pose.sr + ty * pose.cr), turn);
  }

  function surfMap(Sh, x, y, out) {
    if (isTrue3D) {
      let z0, px = x, py = y;
      const zP = zPivotPx();
      if (Sh === SKIN || Sh === SHADE) {
        z0 = faceDepth3D(x, y);
        const ay = Math.abs(pose.sinY), v = clamp((y - FACE_TOP) / Math.max(FACE_H, 1), -0.3, 1.2);
        if (ay > 1e-4) {
          const sg = pose.sinY < 0 ? -1 : 1, amp = clamp(ay / 0.35, 0, 1.2);
          const rSide = ((x < HX && SKIN.RL) ? SKIN.RL(y) : (x > HX && SKIN.RR) ? SKIN.RR(y) : SKIN.R(y)) + EDGE_BAND;
          const farU = clamp((x - HX) / Math.max(rSide, 6), -1.35, 1.35) * sg;
          const farW = sstep(0.30, 0.96, farU), nearW = sstep(0.36, 0.98, -farU);
          if (farW > 1e-4) {
            const gT = Math.exp(-(((v - vEyeNorm) / 0.115) ** 2));
            const gC = Math.exp(-(((v - (vEyeNorm + 0.17)) / 0.135) ** 2));
            px += sg * (-0.048 * gT + 0.036 * lerp(1, 0.72, jawRound) * gC) * R0 * amp * farW;
          }
          if (nearW > 1e-4) {
            const gN = sstep(vEyeNorm + 0.10, 0.84, v) * (1 - sstep(0.88, 1.04, v));
            px -= sg * 0.024 * R0 * amp * nearW * gN;
          }
        }
        if (pose.down > 1e-4) {
          const topW = 1 - sstep(0.02, vEyeNorm * 0.90, v);
          if (topW > 1e-4) py -= 0.053 * FACE_H * pose.down * topW * tune.depth;
        }
      } else if (Sh === SHELL.clumpBack || Sh === SHELL.back1 || Sh === SHELL.back2 || Sh === SHELL.cap || Sh === SHELL.bun) {
        const dx = x - HX, u = clamp(dx / (1.85 * R0), -1, 1);
        const skullW = 1 - sstep(CHIN_Y - 0.14 * FACE_H, CHIN_Y + 0.48 * FACE_H, y);
        const crownW = 1 - sstep(FACE_TOP - 0.18 * FACE_H, eyeMidY, y);
        const zSkull = zP - (0.06 + 0.12 * Math.cos(Math.PI * 0.5 * u)) * R0 * tune.depth;
        const zDrape = zP - (0.02 + 0.08 * Math.cos(Math.PI * 0.5 * u)) * R0 * tune.depth;
        z0 = lerp(zDrape, zSkull, skullW);
        if (pose.down > 0.001 && crownW > 0.001) {
          const dLift = crownW * pose.down * tune.depth;
          py -= 0.053 * FACE_H * dLift;
          px = HX + dx * (1 + 0.022 * dLift);
        }
      } else if (Sh === SHELL.crown) {
        const dx = x - HX, u = clamp(dx / (1.58 * R0), -1, 1);
        const topW = 1 - sstep(FACE_TOP - 0.28 * FACE_H, eyeMidY, y);
        z0 = lerp(faceDepth3D(x, y) - 0.04 * R0 * tune.depth, zP + 0.18 * R0 * tune.depth * Math.cos(Math.PI * 0.5 * u), topW);
        if (pose.down > 0.001 && topW > 0.001) {
          const dLift = topW * pose.down * tune.depth;
          py -= 0.058 * FACE_H * dLift;
          px = HX + dx * (1 + 0.026 * dLift);
          z0 -= 0.14 * R0 * dLift;
        }
      } else if (Sh === SHELL.midHair) {
        const dx = x - HX, absDx = Math.abs(dx), fz = faceDepth3D(x, y);
        const u = clamp(dx / (1.68 * R0), -1, 1), v = clamp((y - yMid3D) / Math.max(1, 0.78 * FACE_H), -1, 1);
        const headVertW = 1 - sstep(CHIN_Y - 0.04 * FACE_H, CHIN_Y + 0.56 * FACE_H, y);
        const outerZ = lerp(zP + (0.20 + 0.16 * Math.cos(Math.PI * 0.5 * u)) * R0 * tune.depth,
          (0.10 + 0.34 * Math.cos(Math.PI * 0.5 * u) * (0.45 + 0.55 * Math.cos(Math.PI * 0.5 * v))) * R0 * tune.depth, headVertW);
        const innerW = 1 - sstep(0.72 * R0, 1.34 * R0, absDx);
        const belowCheekW = sstep(eyeMidY + 0.08 * FACE_H, CHIN_Y - 0.06 * FACE_H, y);
        z0 = lerp(outerZ, lerp(fz + 0.12 * R0 * tune.depth, fz - 0.08 * R0 * tune.depth, belowCheekW), innerW);
        const sideFrac = sstep(0.48 * R0, 1.12 * R0, absDx);
        if (sideFrac > 0.001 && Math.abs(pose.sinY) > 1e-4) {
          const prod = (dx * pose.sinY) / Math.max(R0, 1);
          if (prod > 0) {
            const farAmt = clamp(prod, 0, 1) * sideFrac * headVertW;
            px -= Math.sign(dx) * 0.08 * R0 * farAmt;
            z0 -= 0.10 * R0 * tune.depth * farAmt;
          } else {
            z0 += 0.08 * R0 * tune.depth * clamp(-prod, 0, 1) * sideFrac * lerp(0.55, 1.0, headVertW);
          }
        }
      } else {
        const dx = x - HX, absDx = Math.abs(dx), fz = faceDepth3D(x, y);
        const u = clamp(dx / (1.68 * R0), -1, 1), v = clamp((y - yMid3D) / Math.max(1, 0.78 * FACE_H), -1, 1);
        const headVertW = 1 - sstep(CHIN_Y - 0.04 * FACE_H, CHIN_Y + 0.56 * FACE_H, y);
        const bangsReliefW = sstep(FACE_TOP - 0.16 * FACE_H, eyeMidY, y);
        const topCrownW = 1 - sstep(FACE_TOP - 0.22 * FACE_H, FACE_TOP + 0.22 * FACE_H, y);
        const outerZ = lerp((0.18 + 0.18 * Math.cos(Math.PI * 0.5 * u)) * R0 * tune.depth,
          (0.14 + 0.36 * Math.cos(Math.PI * 0.5 * u) * (0.45 + 0.55 * Math.cos(Math.PI * 0.5 * v))) * R0 * tune.depth, headVertW);
        const innerW = 1 - sstep(0.72 * R0, 1.34 * R0, absDx);
        const frontFaceZ = fz + lerp(0.08, Sh === SHELL.bangs ? 0.24 : 0.22, bangsReliefW) * R0 * tune.depth;
        z0 = lerp(outerZ, frontFaceZ, innerW);
        const sideFrac = sstep(0.48 * R0, 1.12 * R0, absDx);
        let farAmt = 0;
        if (sideFrac > 0.001 && Math.abs(pose.sinY) > 1e-4) {
          const prod = (dx * pose.sinY) / Math.max(R0, 1);
          const sideBoost = (Sh === SHELL.sideL || Sh === SHELL.sideR) ? 1.22 : 1.0;
          if (prod > 0) {
            farAmt = clamp(prod, 0, 1) * sideFrac * headVertW;
            px -= Math.sign(dx) * 0.095 * sideBoost * R0 * farAmt;
            z0 -= 0.12 * sideBoost * R0 * tune.depth * farAmt;
          } else {
            z0 += 0.10 * sideBoost * R0 * tune.depth * clamp(-prod, 0, 1) * sideFrac * lerp(0.55, 1.0, headVertW);
          }
        }
        if (Sh === SHELL.accessory) z0 += 0.075 * R0 * tune.depth * (1 - 0.85 * farAmt);
        if (pose.down > 0.001 && topCrownW > 0.001) {
          const dLift = topCrownW * pose.down * tune.depth;
          py -= 0.048 * R0 * dLift;
          z0 -= 0.14 * R0 * dLift;
        }
      }
      if (hairShell && Sh === SHELL.clumpFront) {
        const weight = 1 - sstep(26, 226, (y - FACE_TOP) / unit);
        const sidePin = sstep(0.52, 1.05, Math.abs(x - HX) / R0);
        z0 = lerp(z0, Math.max(z0, crownDepth(x, y)), weight * sidePin);
        px = lerp(px, x, weight * sidePin);
        py = lerp(py, y, weight * sidePin);
      }
      project3DPoint(px, py, z0, out);
      return;
    }
    const dx = x - HX;
    const R = Sh.R_side ? Sh.R_side(y, dx) : Sh.R(y);
    const u = clamp(dx / R, -1, 1), over = dx - u * R;
    const sY = pose.sinY, as = Math.abs(sY), sg = sY < 0 ? -1 : 1, us = u * sg;
    const z0 = Sh.Z0(y) * Sh.k * tune.depth;
    let A = (Sh.Zc(y) - Sh.Z0(y)) * Sh.k * tune.depth;
    const lim = Math.min((0.8 * R) / (1.5 * Math.max(as, 1e-4)), 1.2 * R);
    if (A > lim) A = lim;
    else if (A < -lim) A = -lim;
    const bell = 1 - Math.pow(Math.abs(u), 1.5);
    const z = z0 + A * bell;
    const near = Math.pow((1 - us) / 2, 1.5), far = ((1 + us) / 2) ** 2;
    let zP = z, fdG = 0;
    if (Sh.Z0P) {
      let e = pose.down > 0 && Sh.Z0D ? Sh.Z0D(y) : Sh.Z0P(y);
      if (tune.faceDown > 0 && pose.down > 0 && Sh.Z0D && Sh.Z0D2) {
        const fw = sstep(y600, y760, y) * (1 - sstep(y980, y1120, y)) * far;
        const asF = 0.5 * Math.tanh(as / FD.s) / Math.tanh(0.5 / FD.s);
        e = lerp(e, Sh.Z0D2(y), Math.min(tune.faceDown, 1)) + tune.faceDown * FD.k * R0 * asF * fw;
        fdG = tune.faceDown * FD.g * -pose.sinP * fw * asF;
      }
      e *= tune.depth;
      const Ap = clamp(Sh.Zc(y) * tune.depth - e, -1.2 * R, Math.max(1.2 * R, A));
      zP = e + Ap * bell;
    }
    if (Sh.ZP) zP = Sh.ZP(y) * Sh.k * tune.depth * bell;
    const topW = Sh.crown ? 1 - sstep(FACE_TOP + 0.06 * FACE_H, FACE_TOP + 0.41 * FACE_H, y) : 0;
    const crownX = sg * as * R0 * topW * 0.2;
    out[0] = HX + u * R + over + z * sY + sg * (R + Sh.band) * ((1 - pose.cosY) * near + Sh.bulge(y) * as * far * (1 - topW) + fdG * (1 - topW)) + crownX + pose.tiltT * (y - TILT_Y0);
    out[1] = pitchY(y, zP * pose.cosY);
  }

  function rotMap(x, y, z, out) {
    const dx = x - HX;
    out[0] = HX + dx * pose.cosY + z * pose.sinY + pose.tiltT * (y - TILT_Y0);
    out[1] = pitchY(y, z * pose.cosY * (pose.sinP > 0 ? PITCH.upK : PITCH.downK));
  }

  function headPose(out) {
    const rx = out[0] - PIV[0], ry = out[1] - PIV[1];
    out[0] = PIV[0] + rx * pose.cr - ry * pose.sr + pose.ox;
    out[1] = PIV[1] + rx * pose.sr + ry * pose.cr + pose.oy;
  }

  const waistY = model.waistY || (CHIN_Y + 0.45 * BODY_SPAN);
  const cupSpan = Number.isFinite(cups?.l?.[0]) && Number.isFinite(cups?.r?.[0])
    ? Math.abs(cups.l[0] - cups.r[0]) * cupScale : 0;
  const shoulderTravel = CHIN_Y < clavicleY && clavicleY < model.waistY && waistY < BODY_BOTTOM
    ? 0.08 * Math.min(clavicleY - CHIN_Y, waistY - clavicleY, cupSpan / 2) : 0;
  let previousBreath = null, shoulderLag = 0;
  let localFrame = false;
  function bodyT(x, y, out) {
    if (localFrame) { out[0] = x; out[1] = y; return; }
    const k = clamp((BODY_BOTTOM - y) / Math.max(1, BODY_SPAN), 0, 1.3);
    const k1 = Math.min(k, 1);
    const leanSc = 1 + body.lean * 0.022 * k1;
    const dx = (x - HX) * leanSc, dy = (y - BODY_BOTTOM) * leanSc;
    const cr = body.cr, sr = body.sr;
    const sx = body.sway * 0.22 * S * k1;
    const bounceLift = (body.bounceY + body.liftY) * k1;
    const breathLift = body.breath * 6 * S * k;
    out[0] = HX + dx * cr - dy * sr + sx + dx * 0.003 * body.breath * k;
    out[1] = BODY_BOTTOM + dx * sr + dy * cr - breathLift - body.act * S * k1 - bounceLift - body.sh * S * Math.min(Math.abs(dx) / (600 * S), 1.0) * k1 * 0.5;
    if (shoulderLag && y > CHIN_Y && y < waistY) {
      const r = Math.abs(x - PIV[0]) / cupSpan;
      const outer = sstep(0.45, 1, r) * (1 - sstep(1.4, 2.2, r));
      const band = sstep(CHIN_Y, clavicleY, y) * (1 - sstep(clavicleY, waistY, y));
      out[1] += shoulderLag * shoulderTravel * outer * band;
    }
    if (Math.abs(body.turnX) + Math.abs(body.turnY) > 1e-4) {
      const span = Math.max(48, waistY - CHIN_Y), tY = (waistY - y) / span, cylR = Math.max(28, 1.85 * R0);
      const vEnv = sstep(-0.78, 0.14, tY) * (1 - sstep(0.92, 1.24, tY));
      if (vEnv > 1e-4) {
        const xRel = x - HX, u = xRel / cylR, gauss = Math.exp(-0.5 * (u / 0.56) ** 2);
        const arc = 0.18 * (1 - sstep(0.95, 1.85, Math.abs(u))) + 0.82 * gauss, shBand = sstep(0.20, 0.72, tY) * (1 - sstep(1.12, 1.38, tY));
        out[0] += (0.20 * cylR * body.turnX * arc - 0.07 * body.turnX * body.turnX * xRel * (1 - sstep(1.15, 2.1, Math.abs(u)))) * vEnv;
        out[1] += (0.055 * cylR * body.turnX * Math.tanh(xRel / (0.88 * cylR)) * shBand) - 0.062 * cylR * body.turnY * (0.45 + 0.55 * gauss) * vEnv;
      }
    }
  }

  function dressHemT(x, y, out, root = waistY, span = Math.max(1, BODY_BOTTOM - root), phi = body.hemPhi) {
    bodyT(x, y, out);
    const hemT = clamp((y - root) / span, 0, 1);
    if (hemT > 0.001) {
      const w2 = hemT * hemT;
      const sideU = clamp((x - HX) / Math.max(1, 1.6 * R0), -1.5, 1.5);
      out[0] += phi * span * 0.14 * w2;
      out[1] -= Math.abs(phi) * span * 0.018 * w2 * Math.abs(sideU);
    }
  }

  const FIT_Z = 0.75 * R0;
  const MOUTH_ROUND = (q.has('mRound') ? +q.get('mRound') : 0.75) * R0;
  const EYE_XZ = (q.has('eyeXz') ? +q.get('eyeXz') : 0.154) * R0;
  const MOUTH_LEAD_FIT = q.has('mLead') ? +q.get('mLead') : 0.077;

  function makeGroup(ax, ay, z, zx, zPitch, opt) {
    if (isTrue3D) {
      const zRel = typeof z === 'number' ? clamp(z / Math.max(R0, 1), 0.3, 1.3) : 1.0;
      const g = { ax, ay, p: [0, 0], J: [1, 0, 0, 1], sx: 1, sy: 1 };
      const p0 = [0, 0], px1 = [0, 0], py1 = [0, 0];
      const eps = 6 * S;
      const sampleZ = (x, y) => faceDepth3D(x, y) + (opt && opt.isNose ? 0.145 * R0 * tune.depth
        : opt && opt.isBrow ? 0.060 * R0 * tune.depth
        : (hasDepthGrid ? 0.015 : 0.03 * clamp(zRel - 0.65, -0.2, 0.35)) * R0 * tune.depth);
      const side = ax < HX - 0.15 * R0 ? -1 : ax > HX + 0.15 * R0 ? 1 : 0;
      g.update = () => {
        const zc = sampleZ(ax, ay);
        project3DPoint(ax, ay, zc, p0);
        project3DPoint(ax + eps, ay, sampleZ(ax + eps, ay), px1);
        project3DPoint(ax, ay + eps, sampleZ(ax, ay + eps), py1);
        g.p[0] = p0[0]; g.p[1] = p0[1];
        let j00 = (px1[0] - p0[0]) / eps;
        const j10 = (px1[1] - p0[1]) / eps, j01 = (py1[0] - p0[0]) / eps, j11 = (py1[1] - p0[1]) / eps;
        if (side && opt && (opt.isEye || opt.isBrow)) {
          j00 *= 1 - 0.08 * clamp(side * pose.sinY, 0, 1) + 0.04 * clamp(-side * pose.sinY, 0, 1);
        }
        g.J[0] = clamp(j00, hasDepthGrid ? 0.50 : 0.55, hasDepthGrid ? 1.24 : 1.25);
        g.J[1] = j01 * (hasDepthGrid ? 0.55 : 0.45);
        g.J[2] = j10 * (hasDepthGrid ? 0.55 : 0.45);
        g.J[3] = clamp(j11, hasDepthGrid ? 0.55 : 0.65, hasDepthGrid ? 1.24 : 1.2);
        g.sx = g.J[0]; g.sy = g.J[3];
      };
      g.apply = (x, y, out) => {
        const lx = x - ax, ly = y - ay;
        out[0] = g.p[0] + g.J[0] * lx + g.J[1] * ly;
        out[1] = g.p[1] + g.J[2] * lx + g.J[3] * ly;
        headPose(out);
      };
      return g;
    }
    const g = {
      ax, ay, p: [0, 0], sx: 1, sy: 1, sh: 0, A: 0, Q: 0, qk: 0, ql: 0, mb: 0,
      aw: (opt && opt.aw) || 1,
      px: opt && typeof opt.px === 'number' ? opt.px : ax,
    };
    const side = ax < HX - 20 * S ? -1 : ax > HX + 20 * S ? 1 : 0;
    g.update = () => {
      if (typeof z === 'number') {
        rotMap(ax, ay, z * tune.depth, g.p);
        if (opt && opt.lead) {
          g.p[0] += z * tune.depth * (typeof opt.leadFit === 'number' ? lerp(opt.lead, opt.leadFit, clamp(tune.mouthFit, 0, 1)) : opt.lead) * tune.solid * pose.sinY;
        }
        if (opt && opt.xz && tune.eyeFit > 0) g.p[0] += opt.xz * tune.eyeFit * tune.depth * pose.sinY;
      } else {
        surfMap(z, ax, ay, g.p);
      }
      if (zPitch) g.p[1] = pitchY(ay, zPitch * tune.depth * pose.cosY * (pose.sinP > 0 ? 1 : PITCH.downK));
      if (opt && opt.fit && tune.faceFit > 0) {
        g.p[1] = lerp(g.p[1], pitchY(ay, opt.fit[pose.sinP > 0 ? 0 : 1] * tune.depth * pose.cosY * (pose.sinP > 0 ? 1 : PITCH.downK)), Math.min(tune.faceFit, 1));
      }
      g.sx = Math.max(0.35, pose.cosY - zx * side * pose.sinY);
      g.sy = pose.cosP;
      if (opt && opt.mouthPitch) {
        const ms = Math.max(0.5, 1 - tune.mouthDownSize * Math.max(0, -pose.sinP));
        g.sx *= ms;
        g.sy *= ms;
        g.mb = tune.mouthPitchBend * pose.sinP * opt.mouthPitch;
      }
      g.sh = 0.25 * pose.sinY * pose.sinP;
      g.A = opt && opt.asym ? clamp(opt.asym * tune.solid * pose.sinY, -0.7 * g.sx, 0.7 * g.sx) : 0;
      if (opt && typeof opt.pxR === 'number') g.px = pose.sinY > 0 ? opt.pxR : opt.px;
      g.qk = opt && opt.round ? clamp(tune.mouthFit, 0, 1) : 0;
      g.Q = g.qk > 0 ? tune.solid * pose.sinY / (2 * opt.round) : 0;
      g.ql = 0.3 * g.sx / Math.max(Math.abs(g.Q), 1e-9);
    };
    g.apply = (x, y, out) => {
      const lx = x - ax, ly = y - ay;
      let bx = 0;
      if (g.A) {
        const la = x - g.px;
        bx = g.A * la * la / Math.sqrt(la * la + g.aw * g.aw);
      }
      if (g.qk > 0) {
        const la = Math.abs(x - g.px), l2 = Math.min(la, g.ql);
        bx = lerp(bx, g.Q * l2 * (2 * la - l2), g.qk);
      }
      out[0] = g.p[0] + g.sx * lx - bx + pose.tiltT * ly;
      out[1] = g.p[1] + g.sh * lx + g.sy * ly;
      if (g.mb) {
        const u = lx / opt.mouthPitch;
        out[1] += g.mb * u * u;
      }
      headPose(out);
    };
    return g;
  }

  const tmpEar = [0, 0];
  function earDeform(x, y, out) {
    if (isTrue3D) {
      const sgn = x < HX ? -1 : 1, zP = zPivotPx();
      const Rf = (sgn < 0 && SKIN.RL ? SKIN.RL(y) : sgn > 0 && SKIN.RR ? SKIN.RR(y) : SKIN.R(y)) + EDGE_BAND;
      const xe = HX + sgn * Rf, zCheek = faceDepth3D(xe, y);
      const pinnaT = clamp((Math.abs(x - HX) - Rf) / Math.max(24 * S, 0.42 * R0), 0, 1);
      const tuck = sstep(0, 0.34, sgn * pose.sinY), expose = sstep(0, 0.34, -sgn * pose.sinY);
      let px = x;
      if (tuck > 0.001 && pinnaT > 0.001) px = lerp(x, xe + (x - xe) * 0.64, tuck * pinnaT);
      else if (expose > 0.001 && pinnaT > 0.001) px = x + sgn * Math.min(0.036 * R0, 0.30 * (sgn < 0 ? earOvR : earOvL)) * expose * pinnaT;
      const zBack = zP - (0.01 + 0.10 * pinnaT) * R0 * tune.depth;
      const zYaw = sgn * pose.sinY > 0
        ? zCheek - (0.18 + 0.16 * pinnaT) * R0 * tune.depth * tuck
        : zCheek - (0.09 + 0.08 * pinnaT) * R0 * tune.depth * expose;
      project3DPoint(px, y, zYaw, out, zBack);
      headPose(out);
      return;
    }
    const sgn = x < HX ? -1 : 1;
    const Rf = (sgn < 0 && SKIN.RL ? SKIN.RL(y) : sgn > 0 && SKIN.RR ? SKIN.RR(y) : SKIN.R(y)) + EDGE_BAND;
    const xe = HX + sgn * Rf;
    surfMap(SKIN, xe, y, tmpEar);
    const tl = pose.tiltT * (y - TILT_Y0);
    const D = tmpEar[0] - xe - tl, as = Math.abs(pose.sinY);
    if (sgn * pose.sinY > 0) out[0] = x + D - sgn * 150 * S * clamp(as / 0.42, 0, 1) + tl;
    else out[0] = x + D * lerp(1, 0.25, clamp((Math.abs(x - HX) - Rf) / (80 * S), 0, 1)) + tl;
    out[1] = pitchY(y, -0.79 * R0 * pose.cosY);
    headPose(out);
  }

  const tmpPose = [0, 0];
  const hairPoseY0 = CHIN_Y - 0.11 * FACE_H, hairPoseY1 = CHIN_Y + 0.41 * FACE_H;
  const clumpPoseY0 = CHIN_Y + 0.09 * FACE_H, clumpPoseY1 = CHIN_Y + 0.55 * FACE_H;
  function restWorldXY(x, y, out) {
    if (Math.abs(pose.restRoll) <= 1e-4) { out[0] = x; out[1] = y; return; }
    const rx = x - PIV[0], ry = y - PIV[1];
    out[0] = PIV[0] + rx * initCr - ry * initSr;
    out[1] = PIV[1] + rx * initSr + ry * initCr;
  }
  const tmpRestW = [0, 0];
  function hairPose(x, y, out) {
    const h = sstep(hairPoseY0, hairPoseY1, y) * 0.8;
    const dynRoll = pose.headRollDelta + body.roll;
    let ca, sa;
    if (y <= hairPoseY0 || Math.abs(dynRoll) < 1e-4) {
      ca = pose.cr; sa = pose.sr;
    } else if (y >= hairPoseY1) {
      ca = pose.hairC1; sa = pose.hairS1;
    } else {
      const a = pose.restRoll + dynRoll * (1 - h);
      ca = Math.cos(a); sa = Math.sin(a);
    }
    const rx = out[0] - PIV[0], ry = out[1] - PIV[1];
    restWorldXY(x, y, tmpRestW);
    bodyT(tmpRestW[0], tmpRestW[1], tmpPose);
    out[0] = PIV[0] + rx * ca - ry * sa + lerp(pose.ox, tmpPose[0] - tmpRestW[0], h);
    out[1] = PIV[1] + rx * sa + ry * ca + lerp(pose.oy, tmpPose[1] - tmpRestW[1], h);
  }

  function clumpPose(x, y, out) {
    const h = sstep(clumpPoseY0, clumpPoseY1, y) * 0.7;
    const dynRoll = pose.headRollDelta + body.roll;
    let ca, sa;
    if (y <= clumpPoseY0 || Math.abs(dynRoll) < 1e-4) {
      ca = pose.cr; sa = pose.sr;
    } else if (y >= clumpPoseY1) {
      ca = pose.clumpC1; sa = pose.clumpS1;
    } else {
      const a = pose.restRoll + dynRoll * (1 - h);
      ca = Math.cos(a); sa = Math.sin(a);
    }
    const rx = out[0] - PIV[0], ry = out[1] - PIV[1];
    restWorldXY(x, y, tmpRestW);
    bodyT(tmpRestW[0], tmpRestW[1], tmpPose);
    out[0] = PIV[0] + rx * ca - ry * sa + lerp(pose.ox, tmpPose[0] - tmpRestW[0], h);
    out[1] = PIV[1] + rx * sa + ry * ca + lerp(pose.oy, tmpPose[1] - tmpRestW[1], h);
  }

  const SAFE_N = 36;
  const safeEnv = new Float32Array(SAFE_N).fill(1.0);
  let safeEnvReport = null;
  const lastClamp = { rawYaw: 0, rawPitch: 0, safeYaw: 0, safePitch: 0, effYawDeg: 0, effPitchDeg: 0, clamped: false };

  function evaluatePoseInvariants(yawDeg, pitchDeg) {
    const yaw = (yawDeg / 30) * tune.yawMax * DEG;
    const pitch = (pitchDeg / 25) * (pitchDeg > 0 ? tune.upMax : tune.downMax) * DEG;
    const saved = {
      sinY: pose.sinY, cosY: pose.cosY, sinP: pose.sinP, cosP: pose.cosP,
      tiltT: pose.tiltT, down: pose.down, anchorDx: pose.anchorDx, anchorDy: pose.anchorDy,
    };
    pose.sinY = Math.sin(yaw); pose.cosY = Math.cos(yaw);
    pose.sinP = Math.sin(pitch); pose.cosP = Math.cos(pitch);
    pose.tiltT = tune.headTilt * TILT_K * pose.sinP * pose.sinY;
    pose.down = clamp((-pitchDeg / 25) * tune.downMax / 31, 0, 1);
    pose.anchorDx = 0; pose.anchorDy = 0;
    if (isTrue3D) {
      const zN = hasDepthGrid ? zAnchorPx() : faceDepth3D(PIV[0], PIV[1]) * 0.45;
      const aMul = hasDepthGrid ? 1 : 0.42;
      project3DPoint(PIV[0], PIV[1], zN, tmpPose);
      pose.anchorDx = (tmpPose[0] - PIV[0]) * aMul;
      pose.anchorDy = (tmpPose[1] - PIV[1]) * aMul;
    }

    const pA = [0, 0], pB = [0, 0], pMid = [0, 0];
    const mapSkin = (x, y, o) => surfMap(SKIN, x, y, o);
    const mapFeat = (x, y, zMul, o, isNose = false) => {
      if (isTrue3D) {
        const extra = isNose ? 0.145 : hasDepthGrid ? 0.015 : 0.02;
        project3DPoint(x, y, faceDepth3D(x, y) + extra * R0 * tune.depth, o);
      } else {
        rotMap(x, y, zMul * R0 * tune.depth, o);
      }
    };

    const eR = model.curves.eyeR, eL = model.curves.eyeL, mC = model.curves.mouth;
    const eyeY = 0.5 * (eR.iris[1] + eL.iris[1]);
    const rlEye = (SKIN.RL ? SKIN.RL(eyeY) : SKIN.R(eyeY)) + EDGE_BAND;
    const rrEye = (SKIN.RR ? SKIN.RR(eyeY) : SKIN.R(eyeY)) + EDGE_BAND;
    const restMarginL = eR.xa - (HX - rlEye);
    const restMarginR = (HX + rrEye) - eL.xb;
    const restEyeRW = Math.max(1, eR.xb - eR.xa);
    const restEyeLW = Math.max(1, eL.xb - eL.xa);

    mapSkin(HX - rlEye, eyeY, pA);
    mapSkin(HX + rrEye, eyeY, pB);
    mapSkin(HX, eyeY, pMid);
    const eyeROut = [0, 0], eyeLOut = [0, 0], eyeRIn = [0, 0], eyeLIn = [0, 0];
    const mapEyeCorner = (ec, side, xCorner, out) => {
      const ax = ec.iris[0], ay = ec.iris[1];
      if (isTrue3D) {
        const eOff = (hasDepthGrid ? 0.015 : 0.0075) * R0 * tune.depth;
        const p0 = [0, 0], px1 = [0, 0], h = 6 * S;
        project3DPoint(ax, ay, faceDepth3D(ax, ay) + eOff, p0);
        project3DPoint(ax + h, ay, faceDepth3D(ax + h, ay) + eOff, px1);
        const j00 = clamp((px1[0] - p0[0]) / h, hasDepthGrid ? 0.45 : 0.55, hasDepthGrid ? 1.28 : 1.25);
        const j10 = ((px1[1] - p0[1]) / h) * (hasDepthGrid ? 0.55 : 0.45);
        out[0] = p0[0] + j00 * (xCorner - ax); out[1] = p0[1] + j10 * (xCorner - ax);
      } else {
        const p0 = [0, 0];
        rotMap(ax, ay, 0.90 * R0 * tune.depth, p0);
        if (tune.eyeFit > 0) p0[0] += EYE_XZ * tune.eyeFit * tune.depth * pose.sinY;
        const sx = Math.max(0.35, pose.cosY - 0.5 * side * pose.sinY);
        out[0] = p0[0] + sx * (xCorner - ax);
        out[1] = p0[1] + 0.25 * pose.sinY * pose.sinP * (xCorner - ax);
      }
    };
    mapEyeCorner(eR, -1, eR.xa, eyeROut);
    mapEyeCorner(eR, -1, eR.xb, eyeRIn);
    mapEyeCorner(eL, 1, eL.xa, eyeLIn);
    mapEyeCorner(eL, 1, eL.xb, eyeLOut);
    const irisR = [0, 0], irisL = [0, 0];
    mapEyeCorner(eR, -1, eR.iris[0], irisR);
    mapEyeCorner(eL, 1, eL.iris[0], irisL);

    const curMarginL = eyeROut[0] - pA[0];
    const curMarginR = pB[0] - eyeLOut[0];
    const eyeRW = (eyeRIn[0] - eyeROut[0]) / restEyeRW;
    const eyeLW = (eyeLOut[0] - eyeLIn[0]) / restEyeLW;
    const eyeWMinRatio = Math.min(eyeRW, eyeLW);
    const eyeWMaxRatio = Math.max(eyeRW, eyeLW);
    const eyeMarginOk = hasDepthGrid
      ? (curMarginL >= -0.04 * R0 && curMarginR >= -0.04 * R0 && eyeWMinRatio >= 0.45 && eyeWMaxRatio <= 1.28)
      : isTrue3D
      ? (curMarginL >= Math.max(restMarginL * 0.56, 0.040 * R0) && curMarginR >= Math.max(restMarginR * 0.56, 0.040 * R0) && eyeWMinRatio >= 0.76 && eyeWMaxRatio <= 1.15)
      : ((irisR[0] - pA[0]) >= 0.14 * R0 && (pB[0] - irisL[0]) >= 0.14 * R0 && eyeWMinRatio >= 0.52);

    const noseX = model.noseSpec && typeof model.noseSpec.ax === 'number' ? model.noseSpec.ax : HX;
    const noseY = eyeY + 0.14 * FACE_H;
    const mouthX = mC ? 0.5 * (mC.xa + mC.xb) : HX;
    const mouthY = mC ? 0.5 * (mC.Y[0] + mC.Y[mC.Y.length - 1]) : eyeY + 0.28 * FACE_H;
    const pNose = [0, 0], pMouth = [0, 0], pMouthL = [0, 0], pMouthR = [0, 0], pChin = [0, 0], pJawL = [0, 0], pJawR = [0, 0];
    mapFeat(noseX, noseY, 1.0, pNose, true);
    mapFeat(mouthX, mouthY, 0.9, pMouth);
    mapFeat(mC ? mC.xa : HX - 0.18 * R0, mouthY, 0.9, pMouthL);
    mapFeat(mC ? mC.xb : HX + 0.18 * R0, mouthY, 0.9, pMouthR);
    mapSkin(CHIN_X, CHIN_Y, pChin);
    const jawY = lerp(mouthY, CHIN_Y, 0.35);
    const rlMouth = (SKIN.RL ? SKIN.RL(mouthY) : SKIN.R(mouthY)) + EDGE_BAND;
    const rrMouth = (SKIN.RR ? SKIN.RR(mouthY) : SKIN.R(mouthY)) + EDGE_BAND;
    const pCheekML = [0, 0], pCheekMR = [0, 0];
    mapSkin(HX - rlMouth, mouthY, pCheekML);
    mapSkin(HX + rrMouth, mouthY, pCheekMR);
    const rlJaw = (SKIN.RL ? SKIN.RL(jawY) : SKIN.R(jawY)) + EDGE_BAND;
    const rrJaw = (SKIN.RR ? SKIN.RR(jawY) : SKIN.R(jawY)) + EDGE_BAND;
    mapSkin(HX - rlJaw, jawY, pJawL);
    mapSkin(HX + rrJaw, jawY, pJawR);

    const noseOk = pNose[0] > pA[0] + 0.20 * R0 && pNose[0] < pB[0] - 0.20 * R0
      && pNose[0] > eyeROut[0] + 0.06 * R0 && pNose[0] < eyeLOut[0] - 0.06 * R0;

    const restEyeMouth = Math.max(1, mouthY - eyeY);
    const restMouthChin = Math.max(1, CHIN_Y - mouthY);
    const curEyeY = 0.5 * (eyeRIn[1] + eyeLIn[1]);
    const eyeMouthRatio = (pMouth[1] - curEyeY) / restEyeMouth;
    const mouthChinRatio = (pChin[1] - pMouth[1]) / restMouthChin;
    const spacingOk = hasDepthGrid
      ? (eyeMouthRatio >= 0.62 && eyeMouthRatio <= 1.35 && mouthChinRatio >= 0.52)
      : (eyeMouthRatio >= 0.78 && eyeMouthRatio <= 1.22 && mouthChinRatio >= 0.72);

    const restChinDrop = Math.max(1, CHIN_Y - jawY);
    const curChinDrop = pChin[1] - Math.max(pJawL[1], pJawR[1]);
    const restJawW = rlJaw + rrJaw;
    const restFaceH = Math.max(1, CHIN_Y - eyeY);
    const curJawW = pJawR[0] - pJawL[0];
    const curFaceH = Math.max(1, pChin[1] - curEyeY);
    const aspectRatio = (curJawW / curFaceH) / (restJawW / restFaceH);
    const restMcAng = Math.atan2(CHIN_X - mouthX, Math.max(1, CHIN_Y - mouthY));
    const curMcAng = Math.atan2(pChin[0] - pMouth[0], Math.max(1, pChin[1] - pMouth[1]));
    const chinSkewDeg = Math.abs(curMcAng - restMcAng) / DEG;
    const restMouthMarginL = (mC ? mC.xa : HX - 0.18 * R0) - (HX - rlMouth);
    const restMouthMarginR = (HX + rrMouth) - (mC ? mC.xb : HX + 0.18 * R0);
    const mouthMarginOk = !isTrue3D || hasDepthGrid
      ? (!hasDepthGrid || ((pMouthL[0] - pCheekML[0]) >= 0 && (pCheekMR[0] - pMouthR[0]) >= 0))
      : ((pMouthL[0] - pCheekML[0]) >= Math.max(restMouthMarginL * 0.66, 0.08 * R0) && (pCheekMR[0] - pMouthR[0]) >= Math.max(restMouthMarginR * 0.66, 0.08 * R0));
    const restChinPos = (CHIN_X - (HX - rlJaw)) / Math.max(1, restJawW);
    const curChinPos = (pChin[0] - pJawL[0]) / Math.max(1, curJawW);
    const chinAlignOk = !isTrue3D || (chinSkewDeg <= (hasDepthGrid ? 14 : 5.2) && Math.abs(curChinPos - restChinPos) <= (hasDepthGrid ? 0.18 : 0.080) && mouthMarginOk);
    const chinOk = (curChinDrop / restChinDrop) >= (hasDepthGrid ? 0.42 : isTrue3D ? 0.60 : 0.45)
      && aspectRatio >= (hasDepthGrid ? 0.72 : 0.82) && aspectRatio <= (hasDepthGrid ? 1.28 : isTrue3D ? 1.16 : 1.22) && chinAlignOk;

    const restSym = rlEye / Math.max(rrEye, 1);
    const curSym = Math.max(1, pMid[0] - pA[0]) / Math.max(1, pB[0] - pMid[0]);
    const symRatio = curSym / Math.max(0.25, restSym);
    const symOk = hasDepthGrid
      ? (curSym >= 0.24 && curSym <= 4.1 && symRatio >= 0.30 && symRatio <= 3.3)
      : isTrue3D
      ? (curSym >= 0.48 && curSym <= 2.08 && symRatio >= 0.66 && symRatio <= 1.72)
      : (curSym >= 0.34 && curSym <= 2.95 && symRatio >= 0.40 && symRatio <= 2.50);

    let minJac = 1e9, maxKappa = 1.0, maxSigma = 1.0, minSigma = 1e9;
    const eps = 6 * S;
    const p0 = [0, 0], px = [0, 0], py = [0, 0];
    for (let iy = 0; iy < 6; iy++) {
      const y = lerp(FACE_TOP + 0.22 * FACE_H, CHIN_Y - 0.08 * FACE_H, iy / 5);
      const rL = SKIN.RL ? SKIN.RL(y) : SKIN.R(y);
      const rR = SKIN.RR ? SKIN.RR(y) : SKIN.R(y);
      for (let ix = 0; ix < 7; ix++) {
        const u = -0.88 + 1.76 * (ix / 6);
        const x = HX + u * (u < 0 ? rL : rR);
        mapSkin(x, y, p0); mapSkin(x + eps, y, px); mapSkin(x, y + eps, py);
        const j00 = (px[0] - p0[0]) / eps, j10 = (px[1] - p0[1]) / eps;
        const j01 = (py[0] - p0[0]) / eps, j11 = (py[1] - p0[1]) / eps;
        const det = j00 * j11 - j01 * j10;
        if (det < minJac) minJac = det;
        const frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
        const sPlus = Math.sqrt(Math.max(0, frob2 + 2 * det));
        const sMinus = Math.sqrt(Math.max(0, frob2 - 2 * det));
        const sMax = 0.5 * (sPlus + sMinus);
        const sMin = Math.max(1e-4, 0.5 * (sPlus - sMinus));
        if (sMax > maxSigma) maxSigma = sMax;
        if (sMin < minSigma) minSigma = sMin;
        if (Math.abs(u) <= 0.62) {
          const kappa = sMax / sMin;
          if (kappa > maxKappa) maxKappa = kappa;
        }
      }
    }
    const minJacLim = hasDepthGrid ? 0.14 : isTrue3D ? 0.62 : 0.34;
    const maxKappaLim = hasDepthGrid ? 2.65 : isTrue3D ? 1.38 : 1.95;
    const jacOk = hasDepthGrid
      ? (minJac >= minJacLim && maxKappa <= maxKappaLim && maxSigma <= 1.42 && minSigma >= 0.30)
      : isTrue3D
      ? (minJac >= minJacLim && maxKappa <= maxKappaLim && maxSigma <= 1.19 && minSigma >= 0.72)
      : (minJac >= minJacLim && maxKappa <= maxKappaLim);

    const baseYawEst = Math.atan2(rlEye - rrEye, rlEye + rrEye) / DEG * 1.45;
    const dYaw = yaw / DEG, effYaw = baseYawEst + dYaw, effPitch = pitch / DEG;
    const budgetOk = !isTrue3D || (hasDepthGrid
      ? (Math.abs(dYaw) <= 21.0 && Math.abs(effYaw) <= 32.0 && effPitch >= -14.5 && effPitch <= 11.5)
      : (Math.hypot(effYaw / 26.5, effPitch / (effPitch < 0 ? 19.5 : 13.5)) <= 1.0 && Math.hypot(dYaw / 17.5, effPitch / (effPitch < 0 ? 19.5 : 13.5)) <= 1.0));

    Object.assign(pose, saved);
    return {
      ok: eyeMarginOk && noseOk && spacingOk && chinOk && symOk && jacOk && budgetOk,
      eyeMarginOk, noseOk, spacingOk, chinOk, chinAlignOk, symOk, jacOk, budgetOk,
      minJac: +minJac.toFixed(3), maxKappa: +maxKappa.toFixed(3),
      maxSigma: +maxSigma.toFixed(3), minSigma: +minSigma.toFixed(3),
      eyeWMax: +eyeWMaxRatio.toFixed(3), aspectRatio: +aspectRatio.toFixed(3),
      chinSkewDeg: +chinSkewDeg.toFixed(2), curSym: +curSym.toFixed(3), symRatio: +symRatio.toFixed(3),
      baseYawEst: +baseYawEst.toFixed(1),
    };
  }

  function solveSafeEnvelope() {
    if (model.autoSafeEnvelope === false) {
      safeEnv.fill(1.0);
      safeEnvReport = { enabled: false };
      return;
    }
    const raw = new Float32Array(SAFE_N);
    for (let i = 0; i < SAFE_N; i++) {
      const ang = (i / SAFE_N) * TAU;
      const dx = Math.cos(ang), dy = Math.sin(ang);
      const rBox = Math.min(1.0 / Math.max(Math.abs(dx), 1e-4), 1.0 / Math.max(Math.abs(dy), 1e-4));
      let lo = 0.0, hi = rBox;
      for (let it = 0; it < 13; it++) {
        const mid = 0.5 * (lo + hi);
        const res = evaluatePoseInvariants(dx * mid * 30, dy * mid * 25);
        if (res.ok) lo = mid;
        else hi = mid;
      }
      raw[i] = clamp(lo * 0.95, 0.20, rBox);
    }
    for (let i = 0; i < SAFE_N; i++) {
      const a = raw[(i - 2 + SAFE_N) % SAFE_N];
      const b = raw[(i - 1 + SAFE_N) % SAFE_N];
      const c = raw[i];
      const d = raw[(i + 1) % SAFE_N];
      const e = raw[(i + 2) % SAFE_N];
      safeEnv[i] = Math.min(c, 0.12 * a + 0.22 * b + 0.32 * c + 0.22 * d + 0.12 * e);
    }
    const at = deg => safeRadius(Math.cos(deg * DEG), Math.sin(deg * DEG));
    const diagR = Math.SQRT1_2;
    const probe0 = evaluatePoseInvariants(0, 0);
    safeEnvReport = {
      enabled: true,
      mode: isTrue3D ? 'true3d' : 'surfMap',
      detectedBaseYawDeg: probe0.baseYawEst,
      cardinalDeg: {
        left: +(-at(180) * tune.yawMax).toFixed(1),
        right: +(at(0) * tune.yawMax).toFixed(1),
        up: +(at(90) * tune.upMax).toFixed(1),
        down: +(-at(270) * tune.downMax).toFixed(1),
      },
      cornersDeg: {
        UL: [+(-at(135) * diagR * tune.yawMax).toFixed(1), +(at(135) * diagR * tune.upMax).toFixed(1)],
        UR: [+(at(45) * diagR * tune.yawMax).toFixed(1), +(at(45) * diagR * tune.upMax).toFixed(1)],
        DL: [+(-at(225) * diagR * tune.yawMax).toFixed(1), +(-at(225) * diagR * tune.downMax).toFixed(1)],
        DR: [+(at(315) * diagR * tune.yawMax).toFixed(1), +(-at(315) * diagR * tune.downMax).toFixed(1)],
      },
      polar: Array.from(safeEnv, (v) => +v.toFixed(3)),
    };
  }

  function safeRadius(nx, ny) {
    const ang = ((Math.atan2(ny, nx) % TAU) + TAU) % TAU;
    const f = (ang / TAU) * SAFE_N;
    const i0 = Math.floor(f) % SAFE_N, i1 = (i0 + 1) % SAFE_N;
    return lerp(safeEnv[i0], safeEnv[i1], f - Math.floor(f));
  }

  const kneeRatio = 0.78;
  function clampPoseToSafeEnvelope(yawDeg, pitchDeg) {
    if (model.autoSafeEnvelope === false) return [yawDeg, pitchDeg];
    const nx = yawDeg / 30, ny = pitchDeg / 25;
    const r = Math.hypot(nx, ny);
    if (r < 1e-4) return [yawDeg, pitchDeg];
    const rMax = safeRadius(nx, ny);
    const knee = rMax * kneeRatio;
    const rSafe = r <= knee ? r : knee + (rMax - knee) * Math.tanh((r - knee) / Math.max(0.05, rMax - knee));
    const sc = rSafe / r;
    return [yawDeg * sc, pitchDeg * sc];
  }

  solveSafeEnvelope();

  function neckSway(yaw, pitch, margin, slow, breath) {
    const nx = yaw / 30, ny = pitch / 25;
    const rho = Math.hypot(nx, ny) / safeRadius(nx, ny);
    const freedom = sstep(0, 2 * DEG, margin) * (1 - sstep(0.4, kneeRatio, rho));
    return neckWeight * freedom * slow * (1 + 0.15 * breath);
  }

  function updateBody(idle, timeMs, dt, F, userBody, safeYawDeg, bm, bm1) {
    const bp = timeMs * 0.0018;
    const breath = idle
      ? (typeof F._actingBreath === 'number' ? F._actingBreath : Math.sin(bp + 0.45 * bm1 * Math.sin(bp)))
      : 0;
    body.breath = (breath * 0.5 + 0.5) * (1 + 0.25 * bm1) * userBody;
    body.sh = idle ? (breath * 0.5 + 0.5) * 3.2 * bm : 0;
    body.hb = idle ? Math.sin(bp - 0.5 * bm1 + 0.45 * bm1 * Math.sin(bp - 0.5 * bm1)) * userBody : 0;

    const slow = idle ? Math.sin(timeMs * 0.0007) : 0;
    const swayT = F.bodyX * 20 + safeYawDeg * 0.32 + slow * 2.0 * userBody;
    const rollT = F.roll * DEG * 0.055 + F.bodyX * 0.008 + (F.bodyZ || 0) * 0.018;
    const liftT = (F.bodyY || 0) * 12 * S;
    const leanT = clamp(F.bodyLean || 0, -1, 1);

    if (!idle || bm <= 0 || !shoulderTravel) {
      previousBreath = null;
      shoulderLag = 0;
    } else if (dt > 1e-5) {
      // Exact input-minus-follower for a linear breath ramp over this step.
      const h = dt / 0.265, blend = -Math.expm1(-h);
      const change = body.breath - (previousBreath ?? body.breath);
      shoulderLag += blend * (change / h - shoulderLag);
      previousBreath = body.breath;
    }
    if (body.sx === null || bm <= 0) {
      body.sx = swayT; body.rx = rollT;
      body.liftY = liftT; body.lean = leanT;
      body.sv = body.rv = body.liftV = body.leanV = 0;
    } else if (dt > 1e-5) {
      const om = TAU * 1.65, d = 0.62;
      const nS = Math.max(1, Math.ceil(dt / (1 / 240))), hS = dt / nS;
      for (let i = 0; i < nS; i++) {
        body.sv += (om * om * (swayT - body.sx) - 2 * d * om * body.sv) * hS;
        body.sx += body.sv * hS;
        body.rv += (om * om * (rollT - body.rx) - 2 * d * om * body.rv) * hS;
        body.rx += body.rv * hS;
        body.liftV += (om * om * (liftT - body.liftY) - 2 * 0.58 * om * body.liftV) * hS;
        body.liftY += body.liftV * hS;
        body.leanV += (om * om * (leanT - body.lean) - 2 * 0.72 * om * body.leanV) * hS;
        body.lean += body.leanV * hS;
      }
    }
    body.sway = lerp(swayT, body.sx, bm1); body.roll = lerp(rollT, body.rx, bm1);
    body.turnX = clamp((F.bodyX || 0) + safeYawDeg / 36, -1, 1) * bm1;
    body.turnY = clamp((F.bodyY || 0) + (F.pitch || 0) / 28, -1, 1) * bm1;
    body.cr = Math.cos(body.roll); body.sr = Math.sin(body.roll);

    return { slow, breath };
  }

  function updateHeadPose(yawDeg, pitchDeg, rollDeg, idle, timeMs, dt, F, userBody, frame) {
    let [safeYawDeg, safePitchDeg] = clampPoseToSafeEnvelope(yawDeg, pitchDeg);
    const yawScale = Math.abs(yawDeg) > 1e-3 ? Math.abs(safeYawDeg / yawDeg) : 1;
    localFrame = !!frame;
    const bm = frame ? 0 : tune.bodyMove * userBody, bm1 = Math.min(bm, 1);
    const motion = !frame && updateBody(idle, timeMs, dt, F, userBody, safeYawDeg, bm, bm1);
    if (frame) body.sway = body.roll = body.breath = body.sh = body.hb = body.liftY = body.lean = body.turnX = body.turnY = 0;
    const rollLimit = 10.5 * DEG;
    const margin = rollLimit - Math.abs(pose.restRoll);
    const swing = idle && dt > 0 && bm > 0 && neckWeight > 0 && margin > 0 && model.autoSafeEnvelope !== false
      ? bm1 * neckSway(yawDeg, pitchDeg, margin, motion.slow, motion.breath) : 0;
    if (swing !== 0) {
      yawDeg += 1.65 * swing;
      [safeYawDeg, safePitchDeg] = clampPoseToSafeEnvelope(yawDeg, pitchDeg);
    }
    const yawMaxSide = safeYawDeg < 0
      ? (typeof tune.yawLeftMax === 'number' ? tune.yawLeftMax : tune.yawMax)
      : (typeof tune.yawRightMax === 'number' ? tune.yawRightMax : tune.yawMax);
    const yaw = (safeYawDeg / 30) * yawMaxSide * DEG;
    const pitch = (safePitchDeg / 25) * (safePitchDeg > 0 ? tune.upMax : tune.downMax) * DEG;
    lastClamp.rawYaw = +(yawDeg / 30 * tune.yawMax).toFixed(1); lastClamp.rawPitch = +(pitchDeg / 25 * (pitchDeg > 0 ? tune.upMax : tune.downMax)).toFixed(1);
    lastClamp.safeYaw = +safeYawDeg.toFixed(1); lastClamp.safePitch = +safePitchDeg.toFixed(1);
    lastClamp.effYawDeg = +(yaw / DEG).toFixed(1); lastClamp.effPitchDeg = +(pitch / DEG).toFixed(1);
    lastClamp.clamped = Math.hypot(yawDeg - safeYawDeg, pitchDeg - safePitchDeg) > 0.6;
    let headRollDelta = (rollDeg * clamp(yawScale, 0.45, 1) / 25) * tune.rollMax * DEG;
    if (Math.abs(pose.restRoll) > 0.02 && headRollDelta * pose.restRoll > 0) {
      const maxSameRoll = Math.max(0.02, margin), sgn = headRollDelta < 0 ? -1 : 1;
      headRollDelta = sgn * maxSameRoll * Math.tanh(Math.abs(headRollDelta) / Math.max(0.03, maxSameRoll));
    }
    let arc = swing * 0.115 * tune.rollMax * DEG;
    if (arc !== 0) {
      const direction = Math.sign(arc), room = rollLimit - direction * pose.restRoll - Math.max(0, direction * (headRollDelta + body.roll));
      arc = room > 0 ? room * Math.tanh(arc / room) : 0; headRollDelta += arc;
    }
    if (frame) headRollDelta += frame.angle;
    const roll = pose.restRoll + headRollDelta + body.roll;
    pose.headRollDelta = headRollDelta; pose.sinY = Math.sin(yaw); pose.cosY = Math.cos(yaw);
    pose.sinP = Math.sin(pitch); pose.cosP = Math.cos(pitch); pose.tiltT = tune.headTilt * TILT_K * pose.sinP * pose.sinY;
    pose.sr = Math.sin(roll); pose.cr = Math.cos(roll);
    const dynRoll = headRollDelta + body.roll, clumpRoll1 = pose.restRoll + dynRoll * 0.3, hairRoll1 = pose.restRoll + dynRoll * 0.2;
    pose.clumpC1 = Math.cos(clumpRoll1); pose.clumpS1 = Math.sin(clumpRoll1);
    pose.hairC1 = Math.cos(hairRoll1); pose.hairS1 = Math.sin(hairRoll1);
    pose.neckCr = Math.cos(dynRoll); pose.neckSr = Math.sin(dynRoll);
    pose.down = clamp((-safePitchDeg / 25) * tune.downMax / 31, 0, 1);

    pose.anchorDx = 0; pose.anchorDy = 0;
    if (isTrue3D && hasDepthGrid) {
      project3DPoint(PIV[0], PIV[1], zAnchorPx(), tmpPose);
      pose.anchorDx = tmpPose[0] - PIV[0]; pose.anchorDy = tmpPose[1] - PIV[1];
    }
    if (frame) {
      if (isTrue3D && !hasDepthGrid) project3DPoint(PIV[0], PIV[1], faceDepth3D(...PIV) * 0.45, tmpPose);
      else if (isTrue3D) { tmpPose[0] = PIV[0]; tmpPose[1] = PIV[1]; }
      else rotMap(PIV[0], PIV[1], 0, tmpPose);
      const x = tmpPose[0] - PIV[0], y = tmpPose[1] - PIV[1];
      pose.ox = frame.offset[0] - pose.cr * x + pose.sr * y;
      pose.oy = frame.offset[1] - pose.sr * x - pose.cr * y;
      return;
    }
    if (isTrue3D && !hasDepthGrid) {
      project3DPoint(PIV[0], PIV[1], faceDepth3D(PIV[0], PIV[1]) * 0.45, tmpPose);
      pose.anchorDx = (tmpPose[0] - PIV[0]) * 0.42; pose.anchorDy = (tmpPose[1] - PIV[1]) * 0.42;
    }

    bodyT(PIV[0], PIV[1], tmpPose);
    pose.ox = tmpPose[0] - PIV[0];
    pose.oy = tmpPose[1] - PIV[1] + (idle ? body.hb * 1.5 * S : 0);
    if (arc !== 0) {
      // Shift the chin pivot by the same rotation about the moving collar.
      bodyT(PIV[0], clavicleY, clavicle);
      const dx = tmpPose[0] - clavicle[0], dy = tmpPose[1] - clavicle[1];
      const c = Math.cos(arc) - 1, s = Math.sin(arc);
      pose.ox += c * dx - s * dy;
      pose.oy += s * dx + c * dy;
    }
  }

  function reset() {
    previousBreath = null;
    shoulderLag = 0;
    pose.sinY = 0; pose.cosY = 1;
    pose.sinP = 0; pose.cosP = 1;
    pose.sr = Math.sin(pose.restRoll); pose.cr = Math.cos(pose.restRoll);
    pose.clumpC1 = pose.cr; pose.clumpS1 = pose.sr;
    pose.hairC1 = pose.cr; pose.hairS1 = pose.sr;
    pose.neckCr = 1; pose.neckSr = 0;
    pose.ox = 0; pose.oy = 0; pose.down = 0; pose.tiltT = 0;
    pose.headRollDelta = 0; pose.anchorDx = 0; pose.anchorDy = 0;
    body.breath = 0; body.sway = 0; body.roll = 0; body.cr = 1; body.sr = 0; body.act = 0; body.sh = 0;
    body.sv = 0; body.sx = null; body.rv = 0; body.rx = null; body.hb = 0; body.turnX = 0; body.turnY = 0;
    body.liftY = 0; body.liftV = 0; body.lean = 0; body.leanV = 0;
    body.bounceY = 0; body.bounceV = 0; body.hemPhi = 0; body.hemW = 0;
  }

  function dropChin(x, y, lip, drop, out) {
    if (!drop) return;
    out[1] += drop * sstep(lip, CHIN_Y, y) * (1 - sstep(CHIN_Y, CHIN_Y + 0.18 * FACE_H, y))
      * (1 - sstep(0.25, 0.95, Math.abs(x - HX) / R0));
  }

  const chinRef = [0, 0];
  function jawUndersideDeform(x, y, out, lip, drop) {
    const underSpan = Math.max(14 * S, 0.16 * FACE_H);
    const v = clamp((y - (CHIN_Y - 8 * S)) / underSpan, 0, 1);
    const upReveal = clamp(pose.sinP / 0.28, 0, 1);
    const rim = Math.min(y, CHIN_Y);
    const px = HX + (x - HX) * lerp(0.92, 0.68, v);
    if (isTrue3D) {
      const zRim = faceDepth3D(x, rim);
      const zUnder = zRim - 0.56 * R0 * tune.depth * v;
      const py = rim + v * underSpan * (0.16 + 0.68 * upReveal);
      project3DPoint(px, py, zUnder, out);
      if (drop) project3DPoint(HX, CHIN_Y, faceDepth3D(HX, CHIN_Y), chinRef);
    } else {
      surfMap(SKIN, px, rim + v * underSpan * (0.16 + 0.84 * upReveal), out);
      if (drop) surfMap(SKIN, HX, CHIN_Y, chinRef);
    }
    if (drop) dropChin(out[0] - chinRef[0] + HX, rim, lip, drop, out);
    headPose(out);
  }

  return {
    HX, PY, FACE_TOP, FACE_H, CHIN_Y, R0, S, PIV, BODY_BOTTOM, EDGE_BAND, TILT_Y0, isTrue3D,
    hasFaceDepth: hasDepthGrid, zPivot: zPivotNorm, faceDepthSource: faceDepth?.source || null,
    FIT_Z, MOUTH_ROUND, EYE_XZ, MOUTH_LEAD_FIT, fy,
    SKIN, SHADE, SHELL, pose, body, hairShell, projectPin, faceDepth3D, project3DPoint,
    surfMap, pitchY, rotMap, headPose, bodyT, dressHemT, makeGroup, earDeform, dropChin, jawUndersideDeform, hairPose, clumpPose, updateHeadPose,
    reset,
    solveSafeEnvelope, clampPoseToSafeEnvelope, evaluatePoseInvariants,
    getSafeEnvelope: () => safeEnvReport,
    getLastClamp: () => lastClamp,
  };
}
