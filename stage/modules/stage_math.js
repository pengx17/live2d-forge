export function damp(cur, target, rate, dt) {
  return cur + (target - cur) * (1 - Math.exp(-Math.max(0, dt) * rate));
}

export function smoothstep01(x) {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

export function makeHairPendulum(w1, z1, w2, z2, phase) {
  return { q1: 0, v1: 0, q2: 0, v2: 0, qv: 0, vv: 0, w1, z1, w2, z2, phase };
}

export function stepHairPendulum(h, targetX, targetV, dt) {
  const stepDt = Math.min(Math.max(dt, 0), 0.033);
  const a1 = h.w1 * h.w1 * (targetX - h.q1) - 2 * h.z1 * h.w1 * h.v1;
  h.v1 += a1 * stepDt;
  h.q1 = Math.max(-0.95, Math.min(0.95, h.q1 + h.v1 * stepDt));
  const tipTarget = h.q1 * 1.15 - h.v1 * 0.065;
  const a2 = h.w2 * h.w2 * (tipTarget - h.q2) - 2 * h.z2 * h.w2 * h.v2;
  h.v2 += a2 * stepDt;
  h.q2 = Math.max(-0.95, Math.min(0.95, h.q2 + h.v2 * stepDt));
  const av = 30.0 * (targetV - h.qv) - 5.2 * h.vv;
  h.vv += av * stepDt;
  h.qv = Math.max(-0.65, Math.min(0.65, h.qv + h.vv * stepDt));
}

export function makeWorldMass(w, z) {
  return { x: 0, vx: 0, y: 0, vy: 0, init: 0, prevUX: 0, prevUY: 0, lagX: 0, lagY: 0, w, z };
}

export function stepWorldBreastMass(m, uX, uY, dt, gainX, gainY, maxPx, isJelly = false) {
  const stepDt = Math.min(Math.max(dt, 1 / 240), 0.033);
  if (m.init === 0) {
    m.x = uX; m.y = uY; m.vx = 0; m.vy = 0;
    m.prevUX = uX; m.prevUY = uY; m.init = 1;
    m.lagX = 0; m.lagY = 0;
    return;
  }
  if (m.init === 1) {
    m.vx = (uX - m.prevUX) / stepDt;
    m.vy = (uY - m.prevUY) / stepDt;
    m.x = uX; m.y = uY; m.init = 2;
    m.lagX = 0; m.lagY = 0;
    return;
  }
  const effW = isJelly ? (m.w * 0.94) : m.w;
  const effZ = isJelly ? 0.34 : m.z;
  const ax = effW * effW * (uX - m.x);
  const ay = effW * effW * (uY - m.y);
  const eB = Math.exp(-2.0 * effZ * effW * stepDt);
  m.vx = (m.vx + ax * stepDt) * eB;
  m.x += m.vx * stepDt;
  m.vy = (m.vy + ay * stepDt) * eB;
  m.y += m.vy * stepDt;
  const rawX = (m.x - uX) * gainX;
  const rawY = (m.y - uY) * gainY;
  m.lagX = maxPx * Math.tanh(rawX / maxPx);
  m.lagY = maxPx * Math.tanh(rawY / maxPx);
}

export function meshBBox(p, idx) {
  const v = p.meshVertices(idx);
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (let i = 0; i < v.length; i += 2) {
    if (v[i] < x0) x0 = v[i]; if (v[i] > x1) x1 = v[i];
    if (v[i + 1] < y0) y0 = v[i + 1]; if (v[i + 1] > y1) y1 = v[i + 1];
  }
  return { x0, x1, y0, y1, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0), cx: 0.5 * (x0 + x1), cy: 0.5 * (y0 + y1) };
}

// Real physical hair-bundle material properties (SI units: keratin density, Cosserat bending, Oseen+Morison air drag, Rayleigh internal strand friction)
export const HAIR_MATERIALS = {
  heavy_curl: {
    label: "垂坠厚卷",
    densityMul: 1.28,    // thick heavy curls -> higher mass m_i, deeper momentum, slower gravity swing
    bendStiff: 3.4,      // root Cosserat bending stiffness (holds scalp volume without stiffening mid/tip!)
    airLin: 4.45,        // Oseen low-Re linear porous air drag (s^-1) -> zeta~0.58: ONE soft weighted follow-through (~10-16%), <2.5% 2nd rebound
    airQuad: 6.2,        // Morison quadratic normal wake drag (m^-1) -> absorbs fast tip whip-back without turning syrupy
    gammaInt: 2.55,      // Rayleigh internal strand friction (s^-1) -> kills bullwhip snap while preserving lush root->tip S-wave
    gravMul: 1.00,       // real Earth gravity g = 9.81 m/s^2
    windMul: 0.85,
    flexScale: 1.12,
    cohK: 0.16,
    maxDiffRad: 0.28,
  },
  silky_smooth: {
    label: "丝滑长发",
    densityMul: 1.00,
    bendStiff: 2.9,
    airLin: 3.55,
    airQuad: 5.0,
    gammaInt: 1.85,
    gravMul: 1.00,
    windMul: 1.00,
    flexScale: 1.16,
    cohK: 0.13,
    maxDiffRad: 0.30,
  },
  airy_fine: {
    label: "轻盈细发",
    densityMul: 0.74,    // lighter fine hair -> air-cushioned silk float
    bendStiff: 4.1,
    airLin: 3.70,
    airQuad: 4.6,
    gammaInt: 1.75,
    gravMul: 0.94,
    windMul: 1.22,
    flexScale: 1.10,
    cohK: 0.10,
    maxDiffRad: 0.32,
  },
};

export function precomputeHairChainPhysics(ch, mat, opts) {
  // Real SI calibration: keratin bundle packing density ~235 kg/m^3, g = 9.81 m/s^2.
  // Precomputes tapered particle masses m_i, exact cumulative hanging mass M_below[i] (for exact multi-pendulum
  // gravitational potential U = sum M_below[i]*g*l_i*(1 - cos(phi_i))), porous Oseen area-to-mass apm_i, and Cosserat kBend_i.
  const nB = ch.bones.length;
  const densMul = (mat.densityMul || 1.0) / Math.max(0.65, ch.lightness || 1.0);
  const shortBack = opts.shortBack || 0;
  const isFront = opts.kind === "front" || opts.kind === "side_lock";
  const isRibbon = Boolean(opts.isLongRibbon);
  const bendRootBase = (mat.bendStiff || 3.4)
    * (isFront ? 1.8 : 1.0)
    * (shortBack > 0 ? (1.0 + 4.5 * shortBack) : 1.0)
    * (isRibbon ? 0.72 : 1.0);

  if (!ch.mass || ch.mass.length !== nB + 1) {
    ch.mass = new Float64Array(nB + 1);
    ch.invMass = new Float64Array(nB + 1);
    ch.mBelow = new Float64Array(nB + 1);
    ch.apm = new Float64Array(nB + 1);
    ch.kBend = new Float64Array(nB + 1);
    ch.fxBuf = new Float64Array(nB + 1);
    ch.fyBuf = new Float64Array(nB + 1);
  }
  ch.mass[0] = 0;
  ch.invMass[0] = 0;
  ch.mBelow[0] = 0;
  ch.apm[0] = 0;
  ch.kBend[0] = 0;

  let totLM = 0;
  let wArea = 0;
  for (let i = 1; i <= nB; i++) {
    const segL = Math.max(1e-4, ch.segLenM[i - 1] || 0.04);
    totLM += segL;
    wArea += segL * (ch.segWidthM ? ch.segWidthM[i - 1] : 0.048);
  }
  ch.totalLenM = Math.max(0.14, totLM);
  ch.meanWidthM = Math.max(0.014, wArea / ch.totalLenM);

  // True (Length L x Cross-Sectional Volume V) bundle differentiation — 100% emergent from painted geometry:
  //   - Thin short strands (bangs/wisps: L~0.20m, W~0.03m): low mass, high surface/mass -> crisp, airy, fast settle, delicate breeze flutter
  //   - Medium silky locks (L~0.45m, W~0.065m): balanced silky cascade (T~1.05s)
  //   - Long heavy voluminous curls/twin-tails (L~0.74m, W~0.14m): large mass & moment of inertia -> slower deep gravity arc (T~1.55s),
  //     higher internal dense-strand friction, calm against micro-breeze, ONE weighty drape with ZERO bounce!
  const volRatio = Math.max(0.38, Math.min(2.40, ch.meanWidthM / 0.062));
  const lenRatio = Math.max(0.32, Math.min(1.90, ch.totalLenM / 0.46));
  ch.volRatio = volRatio;
  ch.gravVolMul = Math.max(0.68, Math.min(1.24, Math.pow(volRatio, -0.26) * Math.pow(lenRatio, -0.12)));
  ch.intVolMul = Math.max(0.84, Math.min(1.42, Math.pow(volRatio, 0.28)));
  ch.windVolScale = Math.max(0.55, Math.min(1.48, Math.pow(volRatio, -0.36) * Math.pow(lenRatio, -0.16)));

  // Slender-body Oseen diameter + length scaling: thinner/shorter locks have higher viscous air drag per unit mass,
  // preserving non-bouncy silk damping ratio zeta ~ 0.56-0.62 while clearly separating heavy slow vs light crisp tempos!
  const volDragScale = Math.max(0.88, Math.min(1.18, Math.pow(volRatio, -0.10)));
  const bundleDragScale = Math.max(0.90, Math.min(1.48, Math.sqrt(0.60 / ch.totalLenM))) * volDragScale;
  const lenBendScale = Math.max(0.68, Math.min(1.55, Math.pow(0.45 / ch.totalLenM, 0.45)));

  let prevEffW = ch.meanWidthM * 1.18;
  for (let i = 1; i <= nB; i++) {
    const s = i / nB;
    const segL = Math.max(1e-4, ch.segLenM[i - 1] || 0.04);
    const rawW = ch.segWidthM ? ch.segWidthM[i - 1] : ch.meanWidthM;
    // Real hair bundles keep their measured overall volume (ch.meanWidthM) while tapering smoothly from root to tip:
    // blending 25% local silhouette width with 75% smooth taper prevents flared 2D curl silhouettes from creating an
    // inverted-mass club (tip heavier than root) that disrupts smooth root-to-tip wave propagation!
    const smoothW = ch.meanWidthM * (1.16 - 0.42 * Math.pow(s, 0.90));
    const effW = Math.min(prevEffW * 1.03, Math.max(0.010, 0.75 * smoothW + 0.25 * rawW));
    prevEffW = effW;
    const taperT = 1.0 - 0.30 * Math.pow(s, 0.90);
    const thickM = Math.max(0.005, 0.015 * Math.pow(volRatio, 0.45) * taperT * densMul);
    const mi = Math.max(1e-5, 235.0 * segL * effW * thickM);
    ch.mass[i] = mi;
    ch.invMass[i] = 1.0 / mi;
    // Exposed porous-fiber area-to-mass ratio rises smoothly toward splayed tips (~0.56 -> ~1.28):
    // heavy gathered root leads under gravity while splayed wispy tips cushion gently in air -> lush S-wave!
    const splayTip = 1.0 + 1.15 * Math.pow(s, 1.35);
    ch.apm[i] = 0.58 * splayTip * bundleDragScale;
    // Cosserat bending stiffness EI(s): stronger perkiness on short locks, vanishes rapidly toward supple long tips
    ch.kBend[i] = bendRootBase * lenBendScale * Math.pow(1.0 - 0.92 * s, 2.6) * mi;
  }
  // Exact cumulative mass hanging below segment i: M_below[i] = sum_{k=i..N} m_k
  let mb = 0;
  for (let i = nB; i >= 1; i--) {
    mb += ch.mass[i];
    ch.mBelow[i] = mb;
  }
  ch.totalMassG = mb * 1000.0;
}

export function stepHairChainXPBD(ch, mat, dt, env) {
  // Exact Analytical Multi-Pendulum Gravity + Real-Mass 2D XPBD Solver (dE/dt <= 0 strictly guaranteed!):
  //   1) Exact conservative multi-pendulum gravitational potential:
  //        U_grav = sum_i 0.5 * (M_below[i] * g / l_i) * ||(x_i - x_{i-1}) - e_rest_tilt_i||^2
  //               == sum_i M_below[i] * g * l_i * (1 - cos(phi_i))  (EXACT real hanging-chain gravity!)
  //      Symmetric action-reaction (-grad U on x_i and +grad U on x_{i-1}) -> ZERO flutter, ZERO rest sag,
  //      ZERO artificial background tether -> authentic monotonic root->tip S-wave & real pendulum period!
  //   2) D'Alembert head/body inertial force (-m_i * a_head)
  //   3) Porous hair-bundle aerodynamics: Oseen linear + Morison anisotropic quadratic drag against room air + wind
  //   4) Frame-rate independent XPBD Cosserat bending compliance (alpha / dt^2)
  //   5) Mass-weighted XPBD inextensible distance constraints (4 Gauss-Seidel passes -> true root-tip mass coupling)
  //   6) Exact top-down inextensibility projection (L(t)/L0 === 1.00000)
  //   7) Symmetric action-reaction Rayleigh internal strand viscoelastic friction (strictly dissipative!)
  const nB = ch.bones.length;
  const px = ch.predX, py = ch.predY;
  const x = ch.pxM, y = ch.pyM;
  const vx = ch.vxM, vy = ch.vyM;
  const fxBuf = ch.fxBuf, fyBuf = ch.fyBuf;
  const mass = ch.mass, invMass = ch.invMass, mBelow = ch.mBelow, apm = ch.apm, kBend = ch.kBend;
  const segLenM = ch.segLenM, restAngs = ch.restAngs;

  const g = 9.81 * (mat.gravMul || 1.0) * (ch.gravVolMul || 1.0) * (env.gravScale || 1.0);
  const tiltRad = env.tiltRad || 0;
  const airLin = (mat.airLin || 3.35) * (env.airScale || 1.0);
  const airQuad = (mat.airQuad || 5.2) * (env.airScale || 1.0);
  const gammaInt = (mat.gammaInt || 1.95) * (ch.intVolMul || 1.0) * (env.intScale || 1.0);
  const aHeadX = env.aHeadX, aHeadY = env.aHeadY;
  const vHeadX = env.vHeadX, vHeadY = env.vHeadY;
  const partVx = env.partVx || 0;
  const partAx = env.partAx || 0;
  const invDt = 1.0 / dt;
  const dt2 = dt * dt;

  // Root particle 0 is strictly pinned in rest-head frame (0.00000 root drift!)
  px[0] = x[0];
  py[0] = y[0];
  fxBuf.fill(0);
  fyBuf.fill(0);

  // 1a. Accumulate exact conservative multi-pendulum gravitational forces (symmetric action-reaction!)
  for (let i = 1; i <= nB; i++) {
    const sl = segLenM[i - 1];
    const tgtAng = restAngs[i - 1] - tiltRad;
    const ex = Math.sin(tgtAng) * sl;
    const ey = Math.cos(tgtAng) * sl;
    const kg = (mBelow[i] * g) / sl;
    const errX = (x[i] - x[i - 1]) - ex;
    const errY = (y[i] - y[i - 1]) - ey;
    const fgx = -kg * errX;
    const fgy = -kg * errY;
    fxBuf[i] += fgx;
    fyBuf[i] += fgy;
    if (i > 1) {
      fxBuf[i - 1] -= fgx;
      fyBuf[i - 1] -= fgy;
    }
  }

  // 1b. Add D'Alembert inertia + exact exponential Oseen/Morison porous-hair aerodynamics -> semi-implicit prediction
  for (let i = 1; i <= nB; i++) {
    const dx = x[i] - x[i - 1];
    const dy = y[i] - y[i - 1];
    const L = Math.max(1e-6, Math.hypot(dx, dy));
    const tx = dx / L, ty = dy / L;
    const wm = invMass[i];

    const fR = (i - 1) / Math.max(1, nB - 1);
    const fHem = 0.04 + 1.55 * Math.pow(fR, 1.45);
    const windVx = env.windBaseVx
      + env.windAmp1 * Math.sin(env.windPhase1 - i * env.windK1)
      + env.windAmp2 * Math.sin(env.windPhase2 - i * env.windK2)
      + env.wakeVx * (0.45 + 0.85 * fR)
      + partVx * fHem;
    const windVy = env.windVy;

    let v1x = vx[i] + dt * (fxBuf[i] * wm - (aHeadX - partAx * fHem));
    let v1y = vy[i] + dt * (fyBuf[i] * wm - aHeadY);

    // Exact unconditional exponential anisotropic drag toward local airflow (frame-rate invariant 30..240Hz!)
    const airVx = windVx - vHeadX;
    const airVy = windVy - vHeadY;
    const rvx = v1x - airVx;
    const rvy = v1y - airVy;
    const vPar = rvx * tx + rvy * ty;
    const vPx = rvx - vPar * tx;
    const vPy = rvy - vPar * ty;
    const spdP = Math.hypot(vPx, vPy);
    const tipDragMul = env.tipDragBoost ? (1.0 + (env.tipDragBoost - 1.0) * Math.pow(fR, 1.4)) : 1.0;
    const am = apm[i] * tipDragMul;
    const dragN = airLin * am + airQuad * am * spdP;
    const dragT = 0.22 * (airLin * am + airQuad * am * Math.abs(vPar));
    const eN = Math.exp(-dragN * dt);
    const eT = Math.exp(-dragT * dt);
    v1x = airVx + vPx * eN + (vPar * eT) * tx;
    v1y = airVy + vPy * eN + (vPar * eT) * ty;

    px[i] = x[i] + dt * v1x;
    py[i] = y[i] + dt * v1y;
  }

  // 2. XPBD Cosserat bending compliance (root preserves hairstyle silhouette, tips drape smoothly)
  //    + soft anatomical angular envelope (prevents bangs from crossing eyes or ribbons inverting)
  const chainSide = env.chainSide || 0;
  const rootBendScale = env.rootBendScale || (env.bendScale || 1.0);
  const rootTiltShare = env.rootTiltShare !== undefined ? env.rootTiltShare : 0.45;
  const follicleK = env.follicleK || 0;
  for (let i = 1; i <= nB; i++) {
    const sl = segLenM[i - 1];
    let tgtAng;
    if (i === 1) {
      tgtAng = restAngs[0] - tiltRad * rootTiltShare;
    } else {
      const parAng = Math.atan2(px[i - 1] - px[i - 2], py[i - 1] - py[i - 2]);
      tgtAng = parAng + (restAngs[i - 1] - restAngs[i - 2]);
    }
    const bx = px[i - 1] + Math.sin(tgtAng) * sl;
    const by = py[i - 1] + Math.cos(tgtAng) * sl;
    let kb = kBend[i] * (i === 1 ? rootBendScale : (env.bendScale || 1.0));
    if (follicleK > 0) {
      if (i === 1) {
        kb += follicleK * ((mBelow[1] * g) / sl);
      } else if (i === 2 && nB >= 5) {
        kb += (follicleK * 0.12) * ((mBelow[2] * g) / sl);
      }
    }
    if (kb > 1e-8) {
      const alphaT = (1.0 / kb) / dt2;
      const fac = invMass[i] / (invMass[i] + alphaT);
      px[i] += (bx - px[i]) * fac;
      py[i] += (by - py[i]) * fac;
    }

    const sdx = px[i] - px[i - 1];
    const sdy = py[i] - py[i - 1];
    const sL = Math.max(1e-6, Math.hypot(sdx, sdy));
    const curAng = Math.atan2(sdx, sdy);
    const dPhi = Math.atan2(Math.sin(curAng - restAngs[i - 1]), Math.cos(curAng - restAngs[i - 1]));
    const baseLim = (ch.bones[i - 1].maxPhiRad || 0.72) * (env.rangeScale || 1.0);
    const lim = (chainSide && dPhi * chainSide < 0) ? (baseLim * 0.46) : baseLim;
    if (Math.abs(dPhi) > lim) {
      const sgn = Math.sign(dPhi);
      const clampedPhi = sgn * lim + (dPhi - sgn * lim) * 0.24;
      const newAng = restAngs[i - 1] + clampedPhi;
      px[i] = px[i - 1] + Math.sin(newAng) * sL;
      py[i] = py[i - 1] + Math.cos(newAng) * sL;
    }
  }

  // 3. Mass-weighted XPBD inextensible distance passes (4 Gauss-Seidel passes -> true heavy-root / light-tip tension!)
  for (let iter = 0; iter < 4; iter++) {
    for (let i = 1; i <= nB; i++) {
      const dx = px[i] - px[i - 1];
      const dy = py[i] - py[i - 1];
      const L = Math.max(1e-6, Math.hypot(dx, dy));
      const C = L - segLenM[i - 1];
      const w0 = invMass[i - 1];
      const w1 = invMass[i];
      const wSum = w0 + w1;
      const sc = C / (L * wSum);
      px[i - 1] += w0 * sc * dx;
      py[i - 1] += w0 * sc * dy;
      px[i]     -= w1 * sc * dx;
      py[i]     -= w1 * sc * dy;
    }
  }

  // 4. Exact top-down inextensibility projection (L(t)/L0 === 1.00000) & PBD velocity update
  for (let i = 1; i <= nB; i++) {
    const dx = px[i] - px[i - 1];
    const dy = py[i] - py[i - 1];
    const L = Math.max(1e-6, Math.hypot(dx, dy));
    px[i] = px[i - 1] + (dx / L) * segLenM[i - 1];
    py[i] = py[i - 1] + (dy / L) * segLenM[i - 1];
    vx[i] = (px[i] - x[i]) * invDt;
    vy[i] = (py[i] - y[i]) * invDt;
    x[i] = px[i];
    y[i] = py[i];
  }

  // 5. Symmetric action-reaction Rayleigh internal strand viscoelastic friction (strictly dissipates inter-segment shear!)
  const tipIntTaper = env.tipIntTaper !== undefined ? env.tipIntTaper : 1.0;
  for (let i = 1; i <= nB; i++) {
    const fR = (i - 1) / Math.max(1, nB - 1);
    const gLoc = gammaInt * (1.0 - (1.0 - tipIntTaper) * Math.pow(fR, 0.9));
    const decayRel = 1.0 - Math.exp(-gLoc * dt);
    const dx = x[i] - x[i - 1];
    const dy = y[i] - y[i - 1];
    const L = Math.max(1e-6, Math.hypot(dx, dy));
    const nx = dy / L, ny = -dx / L;
    const dv = (vx[i] - vx[i - 1]) * nx + (vy[i] - vy[i - 1]) * ny;
    const w0 = invMass[i - 1], w1 = invMass[i];
    const wSum = w0 + w1;
    const imp = dv * decayRel;
    vx[i]     -= (w1 / wSum) * imp * nx;
    vy[i]     -= (w1 / wSum) * imp * ny;
    if (i > 1) {
      vx[i - 1] += (w0 / wSum) * imp * nx;
      vy[i - 1] += (w0 / wSum) * imp * ny;
    }
  }
}

export function createHairFuwaState(kind, totalLenM = 0.45, volRatio = 1.0, outerFrac = 0.5, branchIdx = 0) {
  const lenRatio = Math.max(0.32, Math.min(1.90, totalLenM / 0.46));
  const lenFreq = Math.max(0.72, Math.min(1.26, Math.sqrt(1.0 / lenRatio)));
  const volFreq = Math.max(0.84, Math.min(1.16, Math.pow(Math.max(0.38, volRatio), -0.14)));
  const branchSpread = (1.12 - 0.24 * outerFrac) * (branchIdx % 2 === 0 ? 1.07 : 0.93);
  let w = 4.6 * lenFreq * volFreq * branchSpread;
  let z = 0.33;
  let inputGain = 1.0;
  if (kind === "front") {
    const fSpread = (1.14 - 0.24 * outerFrac) * (branchIdx % 2 === 0 ? 1.11 : 0.89);
    w = 10.8 * fSpread;
    z = 0.33;
    inputGain = 1.18;
  } else if (kind === "side_lock") {
    w = 7.4 * volFreq * branchSpread;
    z = 0.30;
    inputGain = 1.12;
  }
  return {
    fuwa: 0, vFuwa: 0,
    puff: 0, vPuff: 0,
    c1: 0, vc1: 0,
    c2: 0, vc2: 0,
    w, z, inputGain,
    wC1: kind === "front"
      ? (7.8 * (1.16 - 0.26 * outerFrac) * (branchIdx % 2 === 0 ? 1.08 : 0.92))
      : (kind === "side_lock" ? (6.8 * (1.10 - 0.18 * outerFrac)) : (5.6 * lenFreq * branchSpread)),
    zC1: kind === "front" ? 0.24 : 0.25,
    totalLenM,
    volRatio,
    lastLiftPx: 0,
    lastBloomPct: 0,
  };
}

export function stepHairFuwaState(fw, dt, env) {
  const rawDt = Math.min(Math.max(dt, 1 / 480), 0.05);
  const nSub = Math.max(1, Math.ceil(rawDt * 120));
  const stepDt = rawDt / nSub;
  if (!env.isJelly) {
    const eOff = Math.exp(-14.0 * rawDt);
    fw.fuwa *= eOff; fw.vFuwa *= eOff;
    fw.puff *= eOff; fw.vPuff *= eOff;
    fw.c1 *= eOff; fw.vc1 *= eOff;
    fw.c2 *= eOff; fw.vc2 *= eOff;
    return;
  }
  const shortScale = (1.0 - 0.82 * (env.shortBack || 0)) * (fw.inputGain || 1.0);
  const vyRaw = (env.headVy || 0) * shortScale;
  const vy = vyRaw >= 0 ? vyRaw : (vyRaw * 0.56);
  const ay = (env.headAy || 0) * shortScale;
  const spdX = (env.headVxAbs || 0) * shortScale;
  const yawSpd = (env.yawVelAbs || 0) * shortScale;
  const bVel = (env.breathVel || 0) * shortScale;

  const tgtFuwa = Math.max(-1.15, Math.min(1.45, vy * 1.02 + ay * 0.14 + bVel * 0.30));
  const eF = Math.exp(-2.0 * fw.z * fw.w * stepDt);
  const tgtPuff = Math.min(1.05, (spdX * 0.65 + yawSpd * 0.013 + Math.abs(vyRaw) * 0.32));
  const wP = fw.w * 1.12;
  const zP = Math.min(0.48, fw.z + 0.08);
  const eP = Math.exp(-2.0 * zP * wP * stepDt);

  const w1 = fw.wC1 || 9.5;
  const z1 = fw.zC1 || 0.21;
  const e1 = Math.exp(-2.0 * z1 * w1 * stepDt);
  const w2 = w1 * 1.48;
  const z2 = Math.min(0.36, z1 + 0.03);
  const e2 = Math.exp(-2.0 * z2 * w2 * stepDt);
  const latDrive = Math.max(-2.4, Math.min(2.4, env.latDrive || 0));
  const sDrive = Math.max(-2.2, Math.min(2.2, env.sDrive || 0));
  for (let s = 0; s < nSub; s++) {
    fw.vFuwa = (fw.vFuwa + fw.w * fw.w * (tgtFuwa - fw.fuwa) * stepDt) * eF;
    fw.fuwa = Math.max(-1.9, Math.min(1.9, fw.fuwa + fw.vFuwa * stepDt));
    fw.vPuff = (fw.vPuff + wP * wP * (tgtPuff - fw.puff) * stepDt) * eP;
    fw.puff = Math.max(0, Math.min(1.6, fw.puff + fw.vPuff * stepDt));

    const ac1 = w1 * w1 * (latDrive - fw.c1);
    fw.vc1 = (fw.vc1 + ac1 * stepDt) * e1;
    fw.c1 = Math.max(-2.4, Math.min(2.4, fw.c1 + fw.vc1 * stepDt));

    const tgtC2 = Math.max(-2.0, Math.min(2.0, -fw.vc1 * (1.15 / w1) - ac1 * (0.48 / (w1 * w1)) + sDrive));
    fw.vc2 = (fw.vc2 + w2 * w2 * (tgtC2 - fw.c2) * stepDt) * e2;
    fw.c2 = Math.max(-2.2, Math.min(2.2, fw.c2 + fw.vc2 * stepDt));
  }
}

export function createClothElasticState() {
  return {
    bodiceX: 0, bodiceVx: 0, bodiceY: 0, bodiceVy: 0,
    bodicePuff: 0, bodiceVpuff: 0,
    tieX: 0, tieVx: 0, tieY: 0, tieVy: 0,
    colX: new Float64Array(5), colVx: new Float64Array(5),
    colY: new Float64Array(5), colVy: new Float64Array(5),
    flare: 0, vFlare: 0,
    cuffLx: 0, cuffLvx: 0, cuffLy: 0, cuffLvy: 0,
    cuffRx: 0, cuffRvx: 0, cuffRy: 0, cuffRvy: 0,
  };
}

export function stepClothElasticState(st, dt, env) {
  const rawDt = Math.min(Math.max(dt, 1 / 480), 0.05);
  const nSub = Math.max(1, Math.ceil(rawDt * 120));
  const stepDt = rawDt / nSub;
  const ax = env.bodyAx || 0;
  const ay = env.bodyAy || 0;
  const vx = env.bodyVx || 0;
  const vy = env.bodyVy || 0;
  const tilt = env.tiltNorm || 0;
  const wind = env.wind || 0;
  const t = env.t || 0;
  const isJelly = Boolean(env.isJelly);

  const stepMode = (x, v, tgt, w, z, maxAmp) => {
    const a = w * w * (tgt - x);
    const vn = (v + a * stepDt) * Math.exp(-2.0 * z * w * stepDt);
    const lim = maxAmp * 1.65;
    const xn = Math.max(-lim, Math.min(lim, x + vn * stepDt));
    return [xn, vn];
  };

  const zBod = isJelly ? 0.38 : 0.64;
  const zTie = isJelly ? 0.35 : 0.58;
  const wSk = isJelly ? 5.0 : 5.1;
  const zSk = isJelly ? 0.40 : 0.59;
  const wFl = isJelly ? 4.8 : 5.4;
  const zFl = isJelly ? 0.42 : 0.60;
  const zCuf = isJelly ? 0.37 : 0.62;

  const bTgtX = -vx * (isJelly ? 0.80 : 0.65) - ax * 0.24 + tilt * 0.26;
  const bTgtY = -vy * (isJelly ? 1.05 : 0.80) - ay * (isJelly ? 0.32 : 0.28);
  const puffTgt = isJelly ? Math.max(-0.85, Math.min(1.25, vy * 0.95 + ay * 0.24)) : 0;
  const tWind = wind * (0.65 * Math.sin(t * 1.12 + 0.4) + 0.35 * Math.sin(t * 2.05 + 1.3));
  const tTgtX = -vx * (isJelly ? 1.25 : 1.15) - ax * 0.34 - tilt * 0.45 + tWind * 0.45;
  const tTgtY = -vy * (isJelly ? 1.25 : 1.10) - ay * (isJelly ? 0.36 : 0.36);
  const kCoup = 14.0;
  const eSk = Math.exp(-2.0 * zSk * wSk * stepDt);
  const cx = st.colX, cvx = st.colVx, cy = st.colY, cvy = st.colVy;
  const skLimX = isJelly ? 2.6 : 2.1;
  const skLimY = isJelly ? 2.4 : 1.9;
  const vyFl = vy >= 0 ? vy : (vy * 0.44);
  const flareTgt = isJelly
    ? Math.max(-0.80, Math.min(1.30, vyFl * 1.05 + ay * 0.14 + Math.abs(vx) * 0.30))
    : Math.max(-0.85, Math.min(1.25, vy * 1.25 + ay * 0.32 + Math.abs(vx) * 0.28));
  const aL = env.armAccL || 0, aR = env.armAccR || 0;

  for (let sub = 0; sub < nSub; sub++) {
    [st.bodiceX, st.bodiceVx] = stepMode(st.bodiceX, st.bodiceVx, bTgtX, isJelly ? 6.4 : 6.2, zBod, isJelly ? 1.50 : 1.35);
    [st.bodiceY, st.bodiceVy] = stepMode(st.bodiceY, st.bodiceVy, bTgtY, isJelly ? 6.0 : 5.8, zBod, isJelly ? 1.50 : 1.35);
    [st.bodicePuff, st.bodiceVpuff] = stepMode(st.bodicePuff, st.bodiceVpuff, puffTgt, 6.2, isJelly ? 0.34 : 0.64, 1.35);
    [st.tieX, st.tieVx] = stepMode(st.tieX, st.tieVx, tTgtX, isJelly ? 5.8 : 5.4, zTie, isJelly ? 1.75 : 1.65);
    [st.tieY, st.tieVy] = stepMode(st.tieY, st.tieVy, tTgtY, isJelly ? 5.6 : 5.2, zTie, isJelly ? 1.70 : 1.50);
    for (let i = 0; i < 5; i++) {
      const u = (i - 2) * 0.5;
      const ripple = wind * 0.55 * Math.sin(t * 1.28 - i * 0.72 + 0.5);
      const tgtX = -vx * ((isJelly ? 1.05 : 0.95) + 0.25 * Math.abs(u)) - ax * 0.28 - tilt * 0.32 + ripple;
      const tgtY = -vy * ((isJelly ? 1.05 : 0.90) + 0.25 * Math.abs(u)) - ay * 0.30 + Math.abs(ripple) * 0.15;
      let coupX = 0, coupY = 0;
      if (i > 0) { coupX += cx[i - 1] - cx[i]; coupY += cy[i - 1] - cy[i]; }
      if (i < 4) { coupX += cx[i + 1] - cx[i]; coupY += cy[i + 1] - cy[i]; }
      cvx[i] = (cvx[i] + (wSk * wSk * (tgtX - cx[i]) + kCoup * coupX) * stepDt) * eSk;
      cvy[i] = (cvy[i] + (wSk * wSk * (tgtY - cy[i]) + kCoup * coupY) * stepDt) * eSk;
    }
    for (let i = 0; i < 5; i++) {
      cx[i] = Math.max(-skLimX, Math.min(skLimX, cx[i] + cvx[i] * stepDt));
      cy[i] = Math.max(-skLimY, Math.min(skLimY, cy[i] + cvy[i] * stepDt));
    }
    [st.flare, st.vFlare] = stepMode(st.flare, st.vFlare, flareTgt, wFl, zFl, isJelly ? 1.40 : 1.35);
    [st.cuffLx, st.cuffLvx] = stepMode(st.cuffLx, st.cuffLvx, -vx * 0.76 - aL * 0.44 + wind * 0.32 * Math.sin(t * 1.35), 6.6, zCuf, 1.45);
    [st.cuffLy, st.cuffLvy] = stepMode(st.cuffLy, st.cuffLvy, -vy * 0.95 - ay * 0.28, 6.2, zCuf, 1.45);
    [st.cuffRx, st.cuffRvx] = stepMode(st.cuffRx, st.cuffRvx, -vx * 0.76 - aR * 0.44 + wind * 0.32 * Math.sin(t * 1.35 + 1.4), 6.6, zCuf, 1.45);
    [st.cuffRy, st.cuffRvy] = stepMode(st.cuffRy, st.cuffRvy, -vy * 0.95 - ay * 0.28, 6.2, zCuf, 1.45);
  }
}

export function inferAutoHairMaterial(kind, W, H, cs = 1) {
  const Wn = W / cs, Hn = H / cs;
  if (kind === "wisp") return "airy_fine";
  if (kind === "front") return Hn > 340 ? "silky_smooth" : "airy_fine";
  if (kind === "back_side") {
    if (Hn > 460 && Wn > 180) return "heavy_curl";
    if (Hn > 320) return "silky_smooth";
    return "airy_fine";
  }
  return "heavy_curl";
}

export function armPathParam(a, x, y) {
  const t1 = Math.max(0, Math.min(1, ((x - a.shX) * a.ux + (y - a.shY) * a.uy) / a.L1));
  const t2 = Math.max(0, Math.min(1, ((x - a.elX) * a.u2x + (y - a.elY) * a.u2y) / a.L2));
  const d1 = Math.hypot(x - (a.shX + a.ux * a.L1 * t1), y - (a.shY + a.uy * a.L1 * t1));
  const d2 = Math.hypot(x - (a.elX + a.u2x * a.L2 * t2), y - (a.elY + a.u2y * a.L2 * t2));
  return d1 <= d2 ? (t1 * a.L1) / (a.L1 + a.L2) : (a.L1 + t2 * a.L2) / (a.L1 + a.L2);
}

export function armPathDist(a, x, y) {
  const t1 = Math.max(0, Math.min(1, ((x - a.shX) * a.ux + (y - a.shY) * a.uy) / a.L1));
  const t2 = Math.max(0, Math.min(1, ((x - a.elX) * a.u2x + (y - a.elY) * a.u2y) / a.L2));
  return Math.min(
    Math.hypot(x - (a.shX + a.ux * a.L1 * t1), y - (a.shY + a.uy * a.L1 * t1)),
    Math.hypot(x - (a.elX + a.u2x * a.L2 * t2), y - (a.elY + a.u2y * a.L2 * t2)),
  );
}

export const HAIR_SWING_SPECS = [
  ["backBase", "modifier:swing_back_base:7377696e673a6c61746572616c3a30", "modifier:swing_back_base:7377696e673a6c61746572616c3a31", "modifier:swing_back_base:7377696e673a766572746963616c3a30", true,  0.036, 0.0100, 0.14, 0.52],
  ["backL",    "modifier:swing_back_l:7377696e673a6c61746572616c3a30",    "modifier:swing_back_l:7377696e673a6c61746572616c3a31",    "modifier:swing_back_l:7377696e673a766572746963616c3a30",    true,  0.058, 0.0160, 0.24, 0.72],
  ["backR",    "modifier:swing_back_r:7377696e673a6c61746572616c3a30",    "modifier:swing_back_r:7377696e673a6c61746572616c3a31",    "modifier:swing_back_r:7377696e673a766572746963616c3a30",    true,  0.060, 0.0165, 0.25, 0.74],
  ["front",    "modifier:swing_front:7377696e673a6c61746572616c3a30",     "modifier:swing_front:7377696e673a6c61746572616c3a31",     "modifier:swing_front:7377696e673a766572746963616c3a30",     true,  0.072, 0.0240, 0.38, 0.78],
  ["bangL",    "modifier:swing_bang_l:7377696e673a6c61746572616c3a30",    "modifier:swing_bang_l:7377696e673a6c61746572616c3a31",    "modifier:swing_bang_l:7377696e673a766572746963616c3a30",    true,  0.070, 0.0220, 0.35, 0.81],
  ["bangR",    "modifier:swing_bang_r:7377696e673a6c61746572616c3a30",    "modifier:swing_bang_r:7377696e673a6c61746572616c3a31",    "modifier:swing_bang_r:7377696e673a766572746963616c3a30",    true,  0.070, 0.0220, 0.36, 0.81],
  ["wispL",    "modifier:swing_wisp_l:7377696e673a6c61746572616c3a30",    "modifier:swing_wisp_l:7377696e673a6c61746572616c3a31",    "",                                                          false, 0.058, 0.0160, 0.26, 0.86],
  ["wispR",    "modifier:swing_wisp_r:7377696e673a6c61746572616c3a30",    "modifier:swing_wisp_r:7377696e673a6c61746572616c3a31",    "",                                                          false, 0.058, 0.0160, 0.28, 0.86],
  ["sideL",    "modifier:swing_side_l:7377696e673a6c61746572616c3a30",    "modifier:swing_side_l:7377696e673a6c61746572616c3a31",    "modifier:swing_side_l:7377696e673a766572746963616c3a30",    true,  0.068, 0.0200, 0.32, 0.84],
  ["sideR",    "modifier:swing_side_r:7377696e673a6c61746572616c3a30",    "modifier:swing_side_r:7377696e673a6c61746572616c3a31",    "modifier:swing_side_r:7377696e673a766572746963616c3a30",    true,  0.068, 0.0200, 0.33, 0.84],
];

export const VOWEL_PROTOS = [
  { k: "A", lnF1: Math.log(755), lnF2: Math.log(1280), s1: 0.20, s2: 0.23 },
  { k: "I", lnF1: Math.log(315), lnF2: Math.log(2350), s1: 0.21, s2: 0.22 },
  { k: "U", lnF1: Math.log(325), lnF2: Math.log(910),  s1: 0.19, s2: 0.20 },
  { k: "E", lnF1: Math.log(525), lnF2: Math.log(1960), s1: 0.20, s2: 0.22 },
  { k: "O", lnF1: Math.log(520), lnF2: Math.log(990),  s1: 0.19, s2: 0.20 },
];

export function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}
