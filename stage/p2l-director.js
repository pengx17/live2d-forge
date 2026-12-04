/**
 * P2LDirector v8.0 — Zero-Dependency Live2D WebGL Physics & Acting SDK
 *
 * Modular subsystems shared by `route_b/stage/index.html` and embeddable in any web/desktop app:
 *  1. 2.5D True Perspective Turn (near/far trapezoidal foreshortening + Z-plane parallax)
 *  2. Soft Jaw/Chin Micro-Drop on wide open vowels (strictly zero upper-face drift)
 *  3. Independent Small Accessory / Earring / Neckwear / Headwear / Tail Pendulums (0.00px root pin)
 *  4. Pelvis-Anchored C2 Elastic Squash-and-Stretch + Spine S-Arc (NariYume-calibrated ~0.85Hz)
 *  5. Clause-Level Semantic Emotion Acting (curious / surprised / amused / teasing / shy / serious)
 *  6. Standalone `P2LDirector` class for 5-line third-party integration
 */

import { applyGroundedBodyV2 } from "./modules/body_cloth_v2.js";

export const DIRECTOR_VERSION = "v9.4.0 · UnifiedHairClothV2";

export const EMOTION_LABELS = {
  neutral: "自然",
  curious: "好奇",
  surprised: "微惊",
  amused: "浅笑",
  teasing: "调侃",
  shy: "微羞",
  serious: "沉稳",
};

export function smoothstep01(x) {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

export function damp(cur, target, rate, dt) {
  return cur + (target - cur) * (1 - Math.exp(-Math.max(0, dt) * rate));
}

function meshBBox(p, idx) {
  const v = p.meshVertices(idx);
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (let i = 0; i < v.length; i += 2) {
    if (v[i] < x0) x0 = v[i];
    if (v[i] > x1) x1 = v[i];
    if (v[i + 1] < y0) y0 = v[i + 1];
    if (v[i + 1] > y1) y1 = v[i + 1];
  }
  return { x0, x1, y0, y1, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0), cx: 0.5 * (x0 + x1), cy: 0.5 * (y0 + y1) };
}

// ============================================================================
// 1. 2.5D True Perspective Turn (Trapezoidal Foreshortening + Z-Plane Parallax)
// ============================================================================
export function initPerspective25DRig(p, rigManifest = null, bustProf = null, elasticRig = null) {
  if (!p || !p.meshIds || !p.meshes || !p.meshes.length) return null;
  const cs = Math.max(1, (p.width || 1024) / 1024);
  const roles = rigManifest?.roles || {};
  const backSet = new Set([
    roles.back_hair_base, roles.back_hair_l, roles.back_hair_r,
    roles.back_hair_wisp_l, roles.back_hair_wisp_r, roles.back_cape, roles.coat_back, roles.tail,
  ].filter(Boolean));
  const frontGarmentSet = new Set([roles.coat_front].filter(Boolean));
  const frontAccSet = new Set([roles.chest_bow_ribbon, roles.waist_bow_ribbon].filter(Boolean));
  const frontHairSet = new Set([
    roles.front_hair, roles.bang_hair_l, roles.bang_hair_r, roles.side_hair_l, roles.side_hair_r,
    roles.headwear, roles.headwear_l, roles.headwear_r, roles.earwear_l, roles.earwear_r,
  ].filter(Boolean));
  const featSet = new Set([
    roles.mouth_close, roles.mouth_cavity, roles.mouth_upper_lip, roles.mouth_lower_lip,
    roles.eye_highlight_l, roles.eye_highlight_r,
  ].filter(Boolean));
  const neckAccSet = new Set([roles.neckwear, roles.jabot].filter(Boolean));
  const faceSet = new Set([roles.face_skin, roles.blush].filter(Boolean));

  const zPlanes = new Float32Array(p.meshIds.length);
  const zPinTopY = new Float32Array(p.meshIds.length);
  const zPinSpan = new Float32Array(p.meshIds.length);
  for (let mi = 0; mi < p.meshIds.length; mi++) {
    const id = p.meshIds[mi];
    // Multi-plane 2.5D Z-parallax: garments sewn to shoulders (`coat_back` / `coat_front`) stay 0.00px
    // locked at the shoulders and ONLY parallax gently along the free-hanging lower hem (ZERO shoulder tear!).
    if (id === roles.coat_back) {
      const b = meshBBox(p, mi);
      zPlanes[mi] = -0.10;
      zPinTopY[mi] = b.y0 + b.h * 0.44;
      zPinSpan[mi] = Math.max(40 * cs, b.h * 0.40);
    } else if (backSet.has(id) || /^ArtMeshBackHair/i.test(id) || /^ArtMeshTail/i.test(id)) {
      zPlanes[mi] = -0.15;
    } else if (frontAccSet.has(id)) {
      zPlanes[mi] = +0.12;
    } else if (frontGarmentSet.has(id)) {
      const b = meshBBox(p, mi);
      zPlanes[mi] = +0.06;
      zPinTopY[mi] = b.y0 + b.h * 0.52;
      zPinSpan[mi] = Math.max(30 * cs, b.h * 0.36);
    } else {
      zPlanes[mi] = 0.0;
    }
  }

  const cx = elasticRig?.cx ?? bustProf?.chestCx ?? ((p.width || 1024) * 0.5);
  const yRef = elasticRig?.chestCy ?? bustProf?.chestCy ?? ((p.height || 1024) * 0.48);
  const spanH = elasticRig?.spanH ?? ((p.height || 1024) * 0.85);
  const halfW = Math.max(175 * cs, (bustProf?.ribW || 210 * cs) * 1.38);
  return { cs, cx, yRef, spanH, halfW, zPlanes, zPinTopY, zPinSpan, lastTurn: 0, lastPitch: 0 };
}

export function applyPerspective25DToVertices(p, rig, turnNorm, pitchNorm) {
  if (!rig || !p || !p.meshes) return;
  const t = Math.max(-1.15, Math.min(1.15, turnNorm));
  const pt = Math.max(-1.0, Math.min(1.0, pitchNorm));
  rig.lastTurn = t;
  rig.lastPitch = pt;
  if (Math.abs(t) < 1e-4 && Math.abs(pt) < 1e-4) return;

  const { cs, cx, yRef, spanH, halfW, zPlanes, zPinTopY, zPinSpan } = rig;
  const invW = 1.0 / halfW;
  const invH = 1.0 / spanH;
  const t2 = t * t;
  const zGain = 5.4 * cs;

  for (let mi = 0; mi < p.meshes.length; mi++) {
    const verts = p.meshVertices(mi);
    const zP = zPlanes[mi] || 0;
    const pinY = zPinTopY ? zPinTopY[mi] : 0;
    const pinS = zPinSpan ? zPinSpan[mi] : 0;
    const dxZBase = t * zP * zGain;
    const dyZBase = pt * zP * (2.2 * cs);
    for (let k = 0; k < verts.length; k += 2) {
      const x0 = verts[k];
      const y0 = verts[k + 1];
      const zW = pinS > 0 ? smoothstep01((y0 - pinY) / pinS) : 1.0;
      const dx = x0 - cx;
      const dy = y0 - yRef;
      const nx = Math.max(-1.35, Math.min(1.35, dx * invW));
      const ny = Math.max(-1.15, Math.min(1.15, dy * invH));
      const pScaleY = 1.0 - nx * t * 0.036 + ny * pt * 0.015;
      const pScaleX = 1.0 - 0.013 * t2 - 0.020 * nx * t;
      verts[k] = cx + dx * pScaleX + dxZBase * zW;
      verts[k + 1] = yRef + dy * pScaleY + dyZBase * zW;
    }
  }
}

// ============================================================================
// 1B. True 3D Ellipsoidal Head Turn + Clipped Iris Eye-Contact Amplifier
//     Gives genuine 3D nose/eye/mouth/brow/front-hair protrusion, near/far eye
//     perspective foreshortening, cheek 3/4 contour curve, and true ear/back-hair
//     counter-parallax — zero neck shear, zero eye-clip misalignment!
// ============================================================================
function meshCenterLive(p, idx) {
  const v = p.meshVertices(idx);
  let sx = 0, sy = 0;
  const n = v.length >> 1;
  if (!n) return { cx: 0, cy: 0 };
  for (let i = 0; i < v.length; i += 2) { sx += v[i]; sy += v[i + 1]; }
  return { cx: sx / n, cy: sy / n };
}

export function initHeadTurn3DRig(p, rigManifest = null) {
  if (!p || !p.meshIds || !p.meshes || !p.meshes.length) return null;
  p.update(0);
  const roles = rigManifest?.roles || {};
  const ids = p.meshIds;
  const idxOf = (id) => (id ? ids.indexOf(id) : -1);

  let faceMi = idxOf(roles.face_skin);
  if (faceMi < 0) {
    let bestA = 0;
    for (let i = 0; i < ids.length; i++) {
      if (/^ArtMeshFace\d*$/i.test(ids[i])) {
        const b = meshBBox(p, i);
        if (b.w * b.h > bestA) { bestA = b.w * b.h; faceMi = i; }
      }
    }
  }
  if (faceMi < 0) return null;

  const faceBox = meshBBox(p, faceMi);
  const faceSet = [];
  const noseSet = [];
  const mouthSet = [];
  const frontHairSet = [];
  const headwearSet = [];
  const backHairSet = [];
  const neckSet = [];
  const eyeL = { side: -1, whiteMi: -1, all: [], iris: [], brow: [] };
  const eyeR = { side: +1, whiteMi: -1, all: [], iris: [], brow: [] };
  const earL = { side: -1, all: [] };
  const earR = { side: +1, all: [] };

  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (/^ArtMeshFace\d*$/i.test(id)) { faceSet.push(i); continue; }
    if (/^ArtMeshNose\d*$/i.test(id)) { noseSet.push(i); continue; }
    if (/^ArtMeshMouth/i.test(id)) { mouthSet.push(i); continue; }
    if (/^ArtMeshFrontHair/i.test(id)) { frontHairSet.push(i); continue; }
    if (/^ArtMeshHeadwear/i.test(id)) { headwearSet.push(i); continue; }
    if (/^ArtMeshBackHair/i.test(id)) { backHairSet.push(i); continue; }
    if (/^ArtMeshNeck$/i.test(id)) { neckSet.push(i); continue; }
    if (/^ArtMesh(Eyewhite|Irides|Eyelash|Eyebrow)L\d*$/i.test(id)) {
      eyeL.all.push(i);
      if (/^ArtMeshEyewhiteL/i.test(id) && eyeL.whiteMi < 0) eyeL.whiteMi = i;
      if (/^ArtMeshIridesL/i.test(id)) eyeL.iris.push(i);
      if (/^ArtMeshEyebrowL/i.test(id)) eyeL.brow.push(i);
      continue;
    }
    if (/^ArtMesh(Eyewhite|Irides|Eyelash|Eyebrow)R\d*$/i.test(id)) {
      eyeR.all.push(i);
      if (/^ArtMeshEyewhiteR/i.test(id) && eyeR.whiteMi < 0) eyeR.whiteMi = i;
      if (/^ArtMeshIridesR/i.test(id)) eyeR.iris.push(i);
      if (/^ArtMeshEyebrowR/i.test(id)) eyeR.brow.push(i);
      continue;
    }
    if (/^ArtMesh(Ears|Earwear)L\d*$/i.test(id)) { earL.all.push(i); continue; }
    if (/^ArtMesh(Ears|Earwear)R\d*$/i.test(id)) { earR.all.push(i); continue; }
  }

  // Determine actual screen-side (-1 = screen left, +1 = screen right) from live rest geometry!
  for (const grp of [eyeL, eyeR]) {
    const refMi = grp.whiteMi >= 0 ? grp.whiteMi : (grp.all[0] ?? -1);
    if (refMi >= 0) {
      const eb = meshBBox(p, refMi);
      grp.side = eb.cx < faceBox.cx ? -1 : +1;
      grp.w = eb.w;
      grp.h = eb.h;
    } else {
      grp.w = faceBox.w * 0.22;
      grp.h = faceBox.h * 0.14;
    }
  }
  for (const grp of [earL, earR]) {
    if (grp.all.length) {
      const eb = meshBBox(p, grp.all[0]);
      grp.side = eb.cx < faceBox.cx ? -1 : +1;
    }
  }
  const neckBox = neckSet.length ? meshBBox(p, neckSet[0]) : null;
  const mouthRefMi = mouthSet.length ? mouthSet[0] : -1;

  // Automatically measure 6-DOF rest pose of BOTH head AND body directly from live rest geometry
  // (ZERO per-character hardcoding!): head roll/yaw/pitch + torso shoulder roll/3-4 yaw + relative cervical bend.
  let restYawBias = 0.0;
  let restRollDeg = 0.0;
  let restPitchBias = 0.0;
  let restBodyRollDeg = 0.0;
  let restBodyYawBias = 0.0;
  const eyeBoxes = [];
  for (const grp of [eyeL, eyeR]) {
    const refMi = grp.whiteMi >= 0 ? grp.whiteMi : (grp.all[0] ?? -1);
    if (refMi >= 0) eyeBoxes.push(meshBBox(p, refMi));
  }
  const eyeMidX = eyeBoxes.length === 2 ? 0.5 * (eyeBoxes[0].cx + eyeBoxes[1].cx) : faceBox.cx;
  const eyeMidY = eyeBoxes.length === 2 ? 0.5 * (eyeBoxes[0].cy + eyeBoxes[1].cy) : (faceBox.y0 + faceBox.h * 0.5);
  if (eyeBoxes.length === 2) {
    const sortedEyes = eyeBoxes[0].cx <= eyeBoxes[1].cx ? [eyeBoxes[0], eyeBoxes[1]] : [eyeBoxes[1], eyeBoxes[0]];
    const dEx = Math.max(12, sortedEyes[1].cx - sortedEyes[0].cx);
    const dEy = sortedEyes[1].cy - sortedEyes[0].cy;
    restRollDeg = Math.max(-22.0, Math.min(22.0, Math.atan2(dEy, dEx) * 180 / Math.PI));
  }
  const noseCx = noseSet.length ? meshBBox(p, noseSet[0]).cx : eyeMidX;
  const neckCx = neckBox ? neckBox.cx : faceBox.cx;
  const featShift = (eyeMidX - faceBox.cx) * 0.65 + (noseCx - faceBox.cx) * 0.35 + (faceBox.cx - neckCx) * 0.45;
  restYawBias = Math.max(-0.72, Math.min(0.72, featShift / Math.max(24, faceBox.w * 0.22)));
  restPitchBias = Math.max(-0.60, Math.min(0.60, (0.50 - (eyeMidY - faceBox.y0) / Math.max(20, faceBox.h)) * 3.0));

  // Measure torso rest shoulder slope (`restBodyRollDeg`) & 3/4 torso turn (`restBodyYawBias`) from upper topwear
  let topMi = idxOf(roles.topwear);
  if (topMi < 0) topMi = ids.findIndex((id) => /^ArtMeshTopwear2?$/i.test(id));
  if (topMi >= 0 && neckBox) {
    const tb = meshBBox(p, topMi);
    const tv = p.meshVertices(topMi);
    const yCut = tb.y0 + tb.h * 0.42;
    const lPts = [], rPts = [];
    for (let k = 0; k < tv.length; k += 2) {
      const x = tv[k], y = tv[k + 1];
      if (y > yCut) continue;
      if (x < neckBox.cx - neckBox.w * 0.35) lPts.push([x, y]);
      else if (x > neckBox.cx + neckBox.w * 0.35) rPts.push([x, y]);
    }
    if (lPts.length >= 6 && rPts.length >= 6) {
      lPts.sort((a, b) => a[1] - b[1]);
      rPts.sort((a, b) => a[1] - b[1]);
      const ly = lPts[Math.floor(lPts.length * 0.20)][1];
      const ry = rPts[Math.floor(rPts.length * 0.20)][1];
      let lxMin = 1e9, rxMax = -1e9;
      for (const q of lPts) if (q[0] < lxMin) lxMin = q[0];
      for (const q of rPts) if (q[0] > rxMax) rxMax = q[0];
      const lSpan = Math.max(10, neckBox.cx - lxMin);
      const rSpan = Math.max(10, rxMax - neckBox.cx);
      const shW = Math.max(40, rxMax - lxMin);
      restBodyRollDeg = Math.max(-15.0, Math.min(15.0, Math.atan2(ry - ly, shW * 0.72) * 180 / Math.PI));
      restBodyYawBias = Math.max(-0.75, Math.min(0.75, ((lSpan - rSpan) / (lSpan + rSpan)) * 2.4));
    }
  }
  const restNeckRelRollDeg = restRollDeg - restBodyRollDeg;
  // Intersect world-roll [-18,+18], torso-relative cervical bend [-18,+18], and 2D painted delta [-12,+12]
  const safeMinRollDeg = Math.min(-3.5, Math.max(-12.0, -18.0 - restRollDeg, -18.0 - restNeckRelRollDeg));
  const safeMaxRollDeg = Math.max( 3.5, Math.min( 12.0,  18.0 - restRollDeg,  18.0 - restNeckRelRollDeg));

  return {
    faceMi,
    fw: Math.max(80, faceBox.w),
    fh: Math.max(90, faceBox.h),
    restYawBias,
    restRollDeg,
    restPitchBias,
    restBodyRollDeg,
    restBodyYawBias,
    restNeckRelRollDeg,
    safeMinRollDeg,
    safeMaxRollDeg,
    restFaceCenter: meshCenterLive(p, faceMi),
    restFaceBox: faceBox,
    faceSet,
    noseSet,
    mouthSet,
    mouthRefMi,
    frontHairSet,
    headwearSet,
    backHairSet,
    neckSet,
    neckY0: neckBox ? neckBox.y0 : faceBox.y1 - faceBox.h * 0.08,
    neckY1: neckBox ? neckBox.y1 : faceBox.y1 + faceBox.h * 0.35,
    eyes: [eyeL, eyeR].filter((g) => g.all.length > 0),
    ears: [earL, earR].filter((g) => g.all.length > 0),
    lastYaw: 0,
    lastPitch: 0,
  };
}

export function applyHeadTurn3DToVertices(p, rig, yawNorm, pitchNorm, eyeBoostX = 0, eyeBoostY = 0) {
  if (!rig || !p || !p.meshes) return;
  const rawYaw = Math.max(-1.0, Math.min(1.0, yawNorm));
  // Secondary asymmetric safety dampening on top of ParamAngleX's restYawBias limit
  const bias = rig.restYawBias || 0;
  const sameDir = rawYaw * bias > 0;
  const yaw = sameDir ? rawYaw * (1.0 - 0.30 * Math.abs(bias)) : rawYaw;
  const pitch = Math.max(-0.85, Math.min(0.60, pitchNorm));
  const ex = Math.max(-1.0, Math.min(1.0, eyeBoostX));
  const ey = Math.max(-0.90, Math.min(0.90, eyeBoostY));
  rig.lastYaw = yaw;
  rig.lastPitch = pitch;
  if (Math.abs(yaw) < 1e-4 && Math.abs(pitch) < 1e-4 && Math.abs(ex) < 1e-4 && Math.abs(ey) < 1e-4) return;

  const { fw, fh } = rig;
  const liveFace = meshCenterLive(p, rig.faceMi);
  const fcx = liveFace.cx;
  const fcy = liveFace.cy;
  const invRx = 1.0 / (fw * 0.52);
  const invRy = 1.0 / (fh * 0.52);
  const ay = Math.abs(yaw);
  const ap = Math.abs(pitch);

  // 1. Interior 3D Face Dome (strictly pinned `zDome = 0` at jawline, chin & temples -> ZERO neck or ear detachment!)
  for (let fi = 0; fi < rig.faceSet.length; fi++) {
    const verts = p.meshVertices(rig.faceSet[fi]);
    for (let k = 0; k < verts.length; k += 2) {
      const x0 = verts[k], y0 = verts[k + 1];
      const dx = x0 - fcx, dy = y0 - fcy;
      const nx = Math.max(-1.25, Math.min(1.25, dx * invRx));
      const ny = Math.max(-1.25, Math.min(1.25, dy * invRy));
      const r2 = Math.min(1.0, nx * nx + ny * ny);
      const zDome = Math.pow(Math.max(0.0, 1.0 - r2), 1.35);
      const scaleX = 1.0 - 0.018 * yaw * nx * zDome;
      const scaleY = 1.0 + 0.014 * pitch * ny * zDome;
      verts[k] = fcx + dx * scaleX + yaw * (fw * 0.018) * zDome;
      verts[k + 1] = fcy + dy * scaleY - pitch * (fh * 0.016) * zDome;
    }
  }

  // 2. Nose (subtle frontal 3D polish complementing ParamAngleX — never collides with cheek edge!)
  for (let ni = 0; ni < rig.noseSet.length; ni++) {
    const mi = rig.noseSet[ni];
    const nc = meshCenterLive(p, mi);
    const verts = p.meshVertices(mi);
    const dxN = yaw * (fw * 0.030);
    const dyN = -pitch * (fh * 0.026) + ay * (fh * 0.003);
    const sxN = 1.0 - 0.032 * ay;
    for (let k = 0; k < verts.length; k += 2) {
      verts[k] = nc.cx + (verts[k] - nc.cx) * sxN + dxN;
      verts[k + 1] = verts[k + 1] + dyN;
    }
  }

  // 3. Mouth Group (locked to shared center, cleanly aligned under nose, ZERO crooked shear!)
  if (rig.mouthSet.length) {
    const mc = meshCenterLive(p, rig.mouthRefMi);
    const dxM = yaw * (fw * 0.022);
    const dyM = -pitch * (fh * 0.022) + yaw * yaw * (fh * 0.002);
    const sxM = 1.0 - 0.036 * ay;
    for (let msi = 0; msi < rig.mouthSet.length; msi++) {
      const verts = p.meshVertices(rig.mouthSet[msi]);
      for (let k = 0; k < verts.length; k += 2) {
        const ox = verts[k] - mc.cx;
        verts[k] = mc.cx + ox * sxM + dxM;
        verts[k + 1] = verts[k + 1] + dyM;
      }
    }
  }

  // 4. Eye Groups (strictly level anatomical eyeline — NO vertical far/near eye skew! Clean iris lead & brow clearance!)
  for (let ei = 0; ei < rig.eyes.length; ei++) {
    const grp = rig.eyes[ei];
    const refMi = grp.whiteMi >= 0 ? grp.whiteMi : grp.all[0];
    const ec = meshCenterLive(p, refMi);
    const farness = grp.side * yaw; // >0 = far eye, <0 = near eye
    const dxE = yaw * (fw * 0.018) - grp.side * Math.max(0, farness) * (fw * 0.006);
    const dyE = -pitch * (fh * 0.022);
    const sxE = 1.0 - farness * 0.045 - 0.010 * yaw * yaw;
    const syE = 1.0 - 0.014 * ap + pitch * 0.008;
    const irisSet = new Set(grp.iris);
    const browSet = new Set(grp.brow);
    const irisDx = Math.tanh(ex * 0.95) * (grp.w * 0.135) * sxE;
    const irisDy = -Math.tanh(ey * 0.95) * (grp.h * 0.110) * syE;
    // Brows lift softly when looking up — NEVER push down onto upper eyelash!
    const browDyExtra = -Math.max(0, pitch) * (fh * 0.008) - Math.max(0, ey) * (grp.h * 0.045);
    for (let j = 0; j < grp.all.length; j++) {
      const mi = grp.all[j];
      const verts = p.meshVertices(mi);
      const exAdd = irisSet.has(mi) ? irisDx : 0;
      const eyAdd = irisSet.has(mi) ? irisDy : (browSet.has(mi) ? browDyExtra : 0);
      for (let k = 0; k < verts.length; k += 2) {
        verts[k] = ec.cx + (verts[k] - ec.cx) * sxE + dxE + exAdd;
        verts[k + 1] = ec.cy + (verts[k + 1] - ec.cy) * syE + dyE + eyAdd;
      }
    }
  }

  // 5. Front Hair & Headwear (moves harmoniously with forehead — attenuated on upward pitch to prevent hair-crown cone stretch!)
  const yFadeStart = fcy + fh * 0.36;
  const yFadeSpan = Math.max(60, fh * 1.10);
  const pitchHair = pitch > 0 ? (pitch * 0.42) : (pitch * 0.85);
  for (const list of [rig.frontHairSet, rig.headwearSet]) {
    for (let hi = 0; hi < list.length; hi++) {
      const verts = p.meshVertices(list[hi]);
      for (let k = 0; k < verts.length; k += 2) {
        const x0 = verts[k], y0 = verts[k + 1];
        const wHead = 1.0 - smoothstep01((y0 - yFadeStart) / yFadeSpan);
        if (wHead <= 1e-4) continue;
        const dx = x0 - fcx;
        const nx = Math.max(-1.4, Math.min(1.4, dx * invRx));
        const sxH = 1.0 - 0.014 * yaw * nx * wHead;
        verts[k] = fcx + dx * sxH + yaw * (fw * 0.018) * wHead;
        verts[k + 1] = y0 - pitchHair * (fh * 0.020) * wHead;
      }
    }
  }

  // 6. Ears & Earwear (ROOT PINNED strictly to inner temple edge -> foreshortens cleanly WITHOUT detaching from cheek!)
  for (let ei = 0; ei < rig.ears.length; ei++) {
    const grp = rig.ears[ei];
    const farness = grp.side * yaw;
    const sxEar = 1.0 - 0.14 * Math.max(0, farness);
    const tuckX = -grp.side * Math.max(0, farness) * (fw * 0.010);
    const dyEar = pitch * (fh * 0.014);
    for (let j = 0; j < grp.all.length; j++) {
      const mi = grp.all[j];
      const eb = meshBBox(p, mi);
      const anchorX = grp.side > 0 ? eb.x0 : eb.x1;
      const verts = p.meshVertices(mi);
      for (let k = 0; k < verts.length; k += 2) {
        verts[k] = anchorX + (verts[k] - anchorX) * sxEar + tuckX;
        verts[k + 1] = verts[k + 1] + dyEar;
      }
    }
  }

  // 7. Back Hair (subtle skull-height counter-parallax only -> never swings waist-length hair off shoulders!)
  const yBackStart = fcy + fh * 0.25;
  const yBackSpan = Math.max(90, fh * 1.05);
  for (let bi = 0; bi < rig.backHairSet.length; bi++) {
    const verts = p.meshVertices(rig.backHairSet[bi]);
    for (let k = 0; k < verts.length; k += 2) {
      const y0 = verts[k + 1];
      const wHead = 1.0 - smoothstep01((y0 - yBackStart) / yBackSpan);
      if (wHead <= 1e-4) continue;
      verts[k] += -yaw * (fw * 0.034) * wHead;
      verts[k + 1] += pitchHair * (fh * 0.022) * wHead;
    }
  }

  // 8. Hidden upper-neck dome yaw tuck only (live 3D chin-to-collar neck binding is handled authoritatively
  //    in applyNeckFollowToVertices across AngleX/Y/Z + BodyAngleX/Y/Z so neck never double-shifts or shears).
  if (rig.neckSet.length && ay > 0.02) {
    const plugCutY = rig.restFaceBox.y1 - fh * 0.02;
    const plugSpan = Math.max(18, fh * 0.22);
    for (let ni = 0; ni < rig.neckSet.length; ni++) {
      const verts = p.meshVertices(rig.neckSet[ni]);
      for (let k = 0; k < verts.length; k += 2) {
        const x0 = verts[k], y0 = verts[k + 1];
        const wPlug = smoothstep01((plugCutY - y0) / plugSpan);
        if (wPlug <= 1e-4) continue;
        const ox = x0 - fcx;
        const isTrailing = (ox * yaw) < 0;
        const narrow = isTrailing ? (1.0 - 0.14 * ay * wPlug) : (1.0 - 0.05 * ay * wPlug);
        verts[k] = fcx + ox * narrow;
      }
    }
  }
}

// ============================================================================
// 2. Soft Jaw / Chin Micro-Drop on Wide Open Mouth (0.00px on eyes/nose/cheeks)
// ============================================================================
export function initSoftChinRig(p, rigManifest = null) {
  if (!p || !p.meshIds || !p.meshes) return null;
  p.update(0);
  const roles = rigManifest?.roles || {};
  let faceMi = roles.face_skin ? p.meshIds.indexOf(roles.face_skin) : -1;
  if (faceMi < 0) {
    let bestA = 0;
    for (let i = 0; i < p.meshIds.length; i++) {
      if (/^ArtMeshFace\d*$/i.test(p.meshIds[i])) {
        const b = meshBBox(p, i);
        if (b.w * b.h > bestA) { bestA = b.w * b.h; faceMi = i; }
      }
    }
  }
  if (faceMi < 0) return null;

  let mouthMi = roles.mouth_close ? p.meshIds.indexOf(roles.mouth_close) : -1;
  if (mouthMi < 0 && roles.mouth_cavity) mouthMi = p.meshIds.indexOf(roles.mouth_cavity);
  if (mouthMi < 0) mouthMi = p.meshIds.findIndex(id => /^ArtMeshMouth/i.test(id));

  const cs = Math.max(1, (p.width || 1024) / 1024);
  const fBox = meshBBox(p, faceMi);
  const mBox = mouthMi >= 0 ? meshBBox(p, mouthMi) : {
    cx: fBox.cx,
    cy: fBox.y0 + fBox.h * 0.74,
    y1: fBox.y0 + fBox.h * 0.78,
  };
  const yStart = mBox.cy + 5.0 * cs;
  const ySpan = Math.max(14.0 * cs, fBox.y1 - yStart);
  const sigX = Math.max(20.0 * cs, fBox.w * 0.34);

  const verts = p.meshVertices(faceMi);
  const items = [];
  for (let vi = 0; vi < verts.length; vi += 2) {
    const x = verts[vi], y = verts[vi + 1];
    if (y <= yStart) continue;
    const wy = smoothstep01((y - yStart) / ySpan);
    const dx = (x - mBox.cx) / sigX;
    if (Math.abs(dx) > 2.6) continue;
    const wx = Math.exp(-0.5 * dx * dx);
    const w = wy * wx;
    if (w < 0.025) continue;
    items.push({ vi, w, dxNorm: (mBox.cx - x) });
  }
  if (!items.length) return null;
  return { faceMi, cs, items, lastDropPx: 0 };
}

export function applySoftChinDropToVertices(p, chinRig, mouthOpen) {
  if (!chinRig || !p || !p.meshes || chinRig.faceMi < 0 || chinRig.faceMi >= p.meshes.length) return;
  const drive = Math.max(0, Math.min(1, (mouthOpen - 0.22) / 0.72));
  const dropPx = drive * drive * (3.6 * chinRig.cs);
  chinRig.lastDropPx = dropPx;
  if (dropPx < 0.02) return;
  const verts = p.meshVertices(chinRig.faceMi);
  const narrow = drive * 0.015;
  for (let i = 0; i < chinRig.items.length; i++) {
    const it = chinRig.items[i];
    verts[it.vi] += it.dxNorm * it.w * narrow;
    verts[it.vi + 1] += it.w * dropPx;
  }
}

// ============================================================================
// 3. Independent Small Pendant / Earring / Neckwear / Headwear / Tail Pendulums
// ============================================================================
export function initAccessoryPendulumRig(p, rigManifest = null, coatMeshIdx = -1) {
  if (!p || !p.meshIds || !p.meshes) return [];
  p.update(0);
  const cs = Math.max(1, (p.width || 1024) / 1024);
  const roles = rigManifest?.roles || {};
  const added = new Set();
  const rigs = [];

  const addAcc = (mi, kind, cfg) => {
    if (mi < 0 || mi >= p.meshes.length || added.has(mi) || mi === coatMeshIdx) return;
    const verts = p.meshVertices(mi);
    const nV = verts.length >> 1;
    if (nV < 8) return;
    const box = meshBBox(p, mi);
    if (box.h < cfg.minH * cs) return;
    // Physical geometry guard for neckwear: wide chokers & collarbone necklaces (`w/h >= 1.22`) wrap around the
    // neck/shoulders and MUST NOT swing sideways as a pendulum; V-chain pendants (`0.95 <= w/h < 1.22`) lock the
    // upper 62% chain and gently sway only the hanging tip!
    let effPinTop = cfg.pinTop;
    let effPinRamp = cfg.pinRamp;
    let effMaxDeg = cfg.maxDeg;
    if (kind === "neck_pendant") {
      const aspect = box.w / Math.max(1, box.h);
      if (aspect >= 1.22) return;
      if (aspect >= 0.95) {
        effPinTop = Math.max(effPinTop, 0.62);
        effPinRamp = Math.min(effPinRamp, 0.28);
        effMaxDeg = Math.min(effMaxDeg, 3.5);
      }
    }

    const pinYCut = box.y0 + box.h * effPinTop;
    const rampH = Math.max(8 * cs, box.h * effPinRamp);
    const anchorVis = [];
    const bindings = [];
    for (let i = 0; i < nV; i++) {
      const vi = i * 2;
      const y = verts[vi + 1];
      const pinW = smoothstep01((y - pinYCut) / rampH);
      if (pinW <= 0.04) anchorVis.push(vi);
      if (pinW > 1e-4) {
        bindings.push({ vi, pinW, sY: Math.max(0, Math.min(1, (y - box.y0) / box.h)) });
      }
    }
    if (!anchorVis.length) {
      // Fall back to topmost 3 vertices as pin anchor
      const order = Array.from({ length: nV }, (_, i) => i).sort((a, b) => verts[a * 2 + 1] - verts[b * 2 + 1]);
      for (let k = 0; k < Math.min(4, order.length); k++) anchorVis.push(order[k] * 2);
    }
    if (!bindings.length) return;
    added.add(mi);
    rigs.push({
      id: p.meshIds[mi],
      meshIdx: mi,
      kind,
      cs,
      anchorVis,
      bindings,
      w: cfg.w,
      z: cfg.z,
      maxRad: effMaxDeg * Math.PI / 180,
      headGain: cfg.headGain,
      bodyGain: cfg.bodyGain,
      phase: rigs.length * 1.17 + 0.3,
      theta: 0,
      omega: 0,
      liftY: 0,
      vLift: 0,
      lastTipDeg: 0,
    });
  };

  const tryByRoleOrRegex = (roleKeys, regex, kind, cfg) => {
    for (const rk of roleKeys) {
      const id = roles[rk];
      if (id) addAcc(p.meshIds.indexOf(id), kind, cfg);
    }
    for (let mi = 0; mi < p.meshIds.length; mi++) {
      if (regex.test(p.meshIds[mi])) addAcc(mi, kind, cfg);
    }
  };

  tryByRoleOrRegex(["earwear_l", "earwear_r"], /^ArtMeshEarwear/i, "earring", {
    minH: 14, pinTop: 0.08, pinRamp: 0.28, w: 7.4, z: 0.56, maxDeg: 9.5, headGain: 0.0044, bodyGain: 1.2,
  });
  tryByRoleOrRegex(["neckwear", "jabot", "chest_bow_ribbon"], /^ArtMesh(Neckwear|Jabot|ChestBow|Ribbon)/i, "neck_pendant", {
    minH: 22, pinTop: 0.14, pinRamp: 0.32, w: 6.2, z: 0.58, maxDeg: 9.5, headGain: 0.0028, bodyGain: 1.9,
  });
  tryByRoleOrRegex(["waist_bow_ribbon"], /^ArtMeshWaist/i, "waist_tassel", {
    minH: 20, pinTop: 0.08, pinRamp: 0.28, w: 5.6, z: 0.56, maxDeg: 11.0, headGain: 0.0020, bodyGain: 2.3,
  });
  // Coats/capes sewn to shoulders MUST keep top 46-58% strictly pinned 0.00px to torso (ONLY free-hanging lower hem sways!)
  tryByRoleOrRegex(["coat_front"], /^ArtMeshCoatFront/i, "coat_front", {
    minH: 40, pinTop: 0.58, pinRamp: 0.34, w: 5.2, z: 0.60, maxDeg: 2.8, headGain: 0.0010, bodyGain: 1.1,
  });
  tryByRoleOrRegex(["coat_back"], /^ArtMeshCoatBack/i, "coat_back", {
    minH: 80, pinTop: 0.46, pinRamp: 0.40, w: 4.5, z: 0.58, maxDeg: 4.5, headGain: 0.0012, bodyGain: 1.4,
  });
  tryByRoleOrRegex(["headwear", "headwear_l", "headwear_r"], /^ArtMeshHeadwear/i, "head_ornament", {
    minH: 48, pinTop: 0.46, pinRamp: 0.36, w: 6.8, z: 0.60, maxDeg: 4.5, headGain: 0.0028, bodyGain: 0.9,
  });
  tryByRoleOrRegex(["tail"], /^ArtMeshTail/i, "tail", {
    minH: 80, pinTop: 0.18, pinRamp: 0.35, w: 4.5, z: 0.56, maxDeg: 8.5, headGain: 0.0018, bodyGain: 2.2,
  });

  return rigs;
}

export function stepAccessoryPendulums(rigs, dt, t, velYaw, velTilt, headTiltDeg, dragNormX, breezeOn, isJelly = false, jellySqVel = 0, jellyBendVel = 0) {
  if (!rigs || !rigs.length) return;
  const stepDt = Math.min(Math.max(dt, 1 / 240), 0.033);
  const bOn = breezeOn ? 1.0 : 0.0;
  const jScale = isJelly ? 1.38 : 1.0;

  for (let i = 0; i < rigs.length; i++) {
    const r = rigs[i];
    const wind = bOn * 0.018 * (0.65 * Math.sin(t * 1.15 + r.phase) + 0.35 * Math.sin(t * 2.1 + r.phase * 1.6));
    const grav = -headTiltDeg * 0.0068;
    const inert = (-velYaw * r.headGain - velTilt * r.headGain * 1.35) * jScale;
    const spine = isJelly ? (-jellyBendVel * 0.42 * r.bodyGain) : 0;
    const drag = -dragNormX * 0.11;
    const rawTgt = grav + inert + spine + drag + wind;
    const maxR = r.maxRad * (isJelly ? 1.25 : 1.0);
    const tgt = maxR * Math.tanh(rawTgt / maxR);

    const effW = isJelly ? r.w * 0.94 : r.w;
    const effZ = isJelly ? Math.max(0.28, r.z * 0.56) : Math.min(0.62, r.z * 1.15);
    const eA = Math.exp(-2.0 * effZ * effW * stepDt);
    r.omega = (r.omega + effW * effW * (tgt - r.theta) * stepDt) * eA;
    r.theta += r.omega * stepDt;
    r.lastTipDeg = +(r.theta * 180 / Math.PI).toFixed(2);

    const tgtLift = isJelly ? Math.max(-7.5 * r.cs, Math.min(7.5 * r.cs, -jellySqVel * 28.0 * r.cs)) : 0;
    const wL = 6.2, zL = isJelly ? 0.34 : 0.52;
    const eL = Math.exp(-2.0 * zL * wL * stepDt);
    r.vLift = (r.vLift + wL * wL * (tgtLift - r.liftY) * stepDt) * eL;
    r.liftY += r.vLift * stepDt;
  }
}

export function applyAccessoryPendulumsToVertices(p, rigs) {
  if (!rigs || !rigs.length || !p || !p.meshes) return;
  for (let i = 0; i < rigs.length; i++) {
    const r = rigs[i];
    if (r.meshIdx < 0 || r.meshIdx >= p.meshes.length) continue;
    if (Math.abs(r.theta) < 1e-5 && Math.abs(r.liftY) < 1e-3) continue;
    const verts = p.meshVertices(r.meshIdx);
    let ax = 0, ay = 0;
    for (let k = 0; k < r.anchorVis.length; k++) {
      const vi = r.anchorVis[k];
      ax += verts[vi];
      ay += verts[vi + 1];
    }
    ax /= r.anchorVis.length;
    ay /= r.anchorVis.length;
    const ca = Math.cos(r.theta), sa = Math.sin(r.theta);
    for (let k = 0; k < r.bindings.length; k++) {
      const b = r.bindings[k];
      const vx = verts[b.vi], vy = verts[b.vi + 1];
      const ox = vx - ax, oy = vy - ay;
      const tx = ax + (ox * ca + oy * sa);
      const ty = ay + (-ox * sa + oy * ca) + r.liftY * b.sY;
      verts[b.vi] = vx + (tx - vx) * b.pinW;
      verts[b.vi + 1] = vy + (ty - vy) * b.pinW;
    }
  }
}

// ============================================================================
// 4. Clause-Level Semantic Emotion Acting Helper
// ============================================================================
export function sampleVoiceEmotion(voiceData, tSec) {
  const emos = voiceData?.emotions;
  if (!Array.isArray(emos) || !emos.length || tSec === null || tSec === undefined) return null;
  for (let i = 0; i < emos.length; i++) {
    const e = emos[i];
    if (tSec >= e.t0 && tSec < e.t1) return { idx: i, ...e };
  }
  return null;
}

export function applyEmotionPoseBeat(jellyBody, mood, intensity = 1.0, sign = 1) {
  if (!jellyBody) return;
  const s = Math.max(0.35, Math.min(1.15, intensity));
  // Unified same-sign head+spine acting cues (never counter-twist head against torso!)
  if (mood === "surprised") {
    jellyBody.vsq -= 0.045 * s;
    jellyBody.poseBend = sign * 0.008 * s;
    jellyBody.poseTilt = sign * 1.8 * s;
    jellyBody.poseYaw = sign * 1.0 * s;
    jellyBody.posePitch = 1.6 * s;
    jellyBody.poseClock = 1.50;
  } else if (mood === "amused") {
    jellyBody.vsq += 0.045 * s;
    jellyBody.poseBend = sign * 0.010 * s;
    jellyBody.poseTilt = sign * 2.2 * s;
    jellyBody.poseYaw = sign * 1.4 * s;
    jellyBody.posePitch = 0.8 * s;
    jellyBody.happySmileHold = 0.65;
    jellyBody.poseClock = 1.65;
  } else if (mood === "curious") {
    jellyBody.vsq += 0.025 * s;
    jellyBody.poseBend = sign * 0.011 * s;
    jellyBody.poseTilt = sign * 2.8 * s;
    jellyBody.poseYaw = sign * 2.0 * s;
    jellyBody.posePitch = 1.0 * s;
    jellyBody.poseClock = 1.65;
  } else if (mood === "teasing") {
    jellyBody.vsq += 0.03 * s;
    jellyBody.poseBend = sign * 0.010 * s;
    jellyBody.poseTilt = sign * 2.4 * s;
    jellyBody.poseYaw = sign * 1.8 * s;
    jellyBody.posePitch = 0.6 * s;
    jellyBody.poseClock = 1.55;
  } else if (mood === "shy") {
    jellyBody.vsq += 0.04 * s;
    jellyBody.poseBend = sign * 0.009 * s;
    jellyBody.poseTilt = sign * 2.2 * s;
    jellyBody.poseYaw = sign * 1.2 * s;
    jellyBody.posePitch = -1.6 * s;
    jellyBody.happySmileHold = 0.55;
    jellyBody.poseClock = 1.65;
  } else if (mood === "serious" || mood === "solemn") {
    jellyBody.poseBend = sign * 0.005 * s;
    jellyBody.poseTilt = sign * 1.0 * s;
    jellyBody.poseYaw = sign * 0.8 * s;
    jellyBody.posePitch = -0.9 * s;
    jellyBody.poseClock = 1.50;
  }
}

// ============================================================================
// 5. Standalone Embeddable `P2LDirector` SDK Class (5-line integration!)
// ============================================================================
export class P2LDirector {
  constructor(player, options = {}) {
    this.player = player;
    this.rigManifest = options.rigManifest || null;
    this.physicsStyle = options.physicsStyle === "jelly" ? "jelly" : "elegant";
    this.enablePerspective25D = options.enablePerspective25D !== false;
    this.enableSoftChinDrop = options.enableSoftChinDrop !== false;
    this.enableAccessories = options.enableAccessories !== false;
    this.breezeOn = options.breezeOn !== false;
    this.time = 0;
    this.gaze = { x: 0, y: 0, tx: 0, ty: 0 };
    this.pose = { yaw: 0, pitch: 0, tilt: 0, bodyX: 0, bodyY: 0, bodyZ: 0, mouthOpen: 0 };
    this.prevYaw = 0;
    this.prevTilt = 0;
    this.blinkClock = 2.6;
    this.blinkPhase = -1;
    this.jellyBody = {
      sq: 0, vsq: 0, bend: 0, vbend: 0,
      poseTilt: 0, poseYaw: 0, posePitch: 0, poseBend: 0,
      curTilt: 0, vTilt: 0, curYaw: 0, vYaw: 0, curPitch: 0, vPitch: 0,
      poseClock: 0, happySmileHold: 0, beatSign: 1,
    };

    player.stop();
    player.behaviors(0);
    player.play(null);
    this.elasticRig = this._initElastic(player);
    this.perspRig = initPerspective25DRig(player, this.rigManifest, null, this.elasticRig);
    this.chinRig = initSoftChinRig(player, this.rigManifest);
    this.accRigs = initAccessoryPendulumRig(player, this.rigManifest, -1);
  }

  _initElastic(p) {
    if (!p || !p.meshes || !p.meshes.length) return null;
    p.update(0);
    const cs = Math.max(1, (p.width || 1024) / 1024);
    let yTop = 1e9, yBot = -1e9;
    for (let mi = 0; mi < p.meshes.length; mi++) {
      const verts = p.meshVertices(mi);
      for (let k = 1; k < verts.length; k += 2) {
        if (verts[k] < yTop) yTop = verts[k];
        if (verts[k] > yBot) yBot = verts[k];
      }
    }
    if (!isFinite(yTop) || yBot - yTop < 200 * cs) return null;
    return {
      cs,
      cx: (p.width || 1024) * 0.5,
      yTop,
      yBot,
      spanH: Math.max(250 * cs, yBot - yTop),
      chestCy: yTop + (yBot - yTop) * 0.48,
    };
  }

  setPhysicsStyle(style) {
    this.physicsStyle = style === "jelly" ? "jelly" : "elegant";
  }

  setGaze(nx, ny) {
    this.gaze.tx = Math.max(-1, Math.min(1, nx));
    this.gaze.ty = Math.max(-1, Math.min(1, ny));
  }

  setMouthOpen(v) {
    this.pose.mouthOpen = Math.max(0, Math.min(1, v));
  }

  triggerBounce(strength = 1.0, side = 0) {
    const dir = side === 0 ? (this.jellyBody.beatSign = -this.jellyBody.beatSign) : Math.sign(side);
    this.jellyBody.vsq += 0.14 * strength;
    this.jellyBody.poseBend = dir * 0.020 * strength;
    this.jellyBody.poseTilt = dir * 3.8 * strength;
    this.jellyBody.poseYaw = dir * 3.2 * strength;
    this.jellyBody.poseClock = 1.35;
    this.jellyBody.happySmileHold = 0.55;
    if (this.blinkPhase < 0) this.blinkPhase = 0;
  }

  triggerEmotion(mood, intensity = 1.0) {
    this.jellyBody.beatSign = -this.jellyBody.beatSign;
    applyEmotionPoseBeat(this.jellyBody, mood, intensity, this.jellyBody.beatSign);
  }

  step(dt, doDraw = true) {
    const p = this.player;
    if (!p) return;
    const stepDt = Math.min(Math.max(dt, 1 / 240), 0.05);
    this.time += stepDt;
    const t = this.time;
    const isJelly = this.physicsStyle === "jelly";
    const jb = this.jellyBody;

    this.gaze.x = damp(this.gaze.x, this.gaze.tx, 8.0, stepDt);
    this.gaze.y = damp(this.gaze.y, this.gaze.ty, 8.0, stepDt);

    const breathRaw = 0.5 + 0.5 * Math.sin(t * (2 * Math.PI / 4.8));
    if (jb.poseClock > 0) {
      jb.poseClock = Math.max(0, jb.poseClock - stepDt);
      if (jb.poseClock === 0) { jb.poseBend = 0; jb.poseTilt = 0; jb.poseYaw = 0; jb.posePitch = 0; }
    }
    if (jb.happySmileHold > 0) jb.happySmileHold = Math.max(0, jb.happySmileHold - stepDt);

    if (isJelly) {
      const tgtSq = 0.0042 * Math.sin(t * (2 * Math.PI / 4.8));
      const tgtBend = 0.0075 * Math.sin(t * (2 * Math.PI / 6.8)) + jb.poseBend;
      const wSq = 4.0, zSq = 0.68, wB = 3.2, zB = 0.78, wP = 3.2, zP = 0.86;
      jb.vsq += (wSq * wSq * (tgtSq - jb.sq) - 2 * zSq * wSq * jb.vsq) * stepDt;
      jb.sq = 0.022 * Math.tanh((jb.sq + jb.vsq * stepDt) / 0.022);
      jb.vbend += (wB * wB * (tgtBend - jb.bend) - 2 * zB * wB * jb.vbend) * stepDt;
      jb.bend = 0.032 * Math.tanh((jb.bend + jb.vbend * stepDt) / 0.032);
      jb.vTilt += (wP * wP * (jb.poseTilt - jb.curTilt) - 2 * zP * wP * jb.vTilt) * stepDt;
      jb.curTilt += jb.vTilt * stepDt;
      jb.vYaw += (wP * wP * (jb.poseYaw - jb.curYaw) - 2 * zP * wP * jb.vYaw) * stepDt;
      jb.curYaw += jb.vYaw * stepDt;
      jb.vPitch += (wP * wP * (jb.posePitch - jb.curPitch) - 2 * zP * wP * jb.vPitch) * stepDt;
      jb.curPitch += jb.vPitch * stepDt;
    } else {
      jb.sq = damp(jb.sq, 0, 12, stepDt); jb.vsq *= Math.exp(-12 * stepDt);
      jb.bend = damp(jb.bend, 0, 12, stepDt); jb.vbend *= Math.exp(-12 * stepDt);
      jb.curTilt = damp(jb.curTilt, 0, 12, stepDt);
      jb.curYaw = damp(jb.curYaw, 0, 12, stepDt);
      jb.curPitch = damp(jb.curPitch, 0, 12, stepDt);
    }

    this.pose.yaw = damp(this.pose.yaw, this.gaze.x * 11.0 + 1.6 * Math.sin(t * (2 * Math.PI / 6.8)), 5.5, stepDt);
    this.pose.pitch = damp(this.pose.pitch, this.gaze.y * 7.5 + 1.0 * (breathRaw - 0.5), 5.5, stepDt);
    this.pose.tilt = damp(this.pose.tilt, this.gaze.x * 2.6 + 1.1 * Math.sin(t * (2 * Math.PI / 6.8) - 0.18), 5.5, stepDt);
    this.pose.bodyX = damp(this.pose.bodyX, this.gaze.x * 3.2 + (isJelly ? jb.bend * 26 : 0), 4.8, stepDt);
    this.pose.bodyY = damp(this.pose.bodyY, 0.5 * (breathRaw - 0.5) + (isJelly ? -jb.sq * 45 : 0), 4.8, stepDt);
    this.pose.bodyZ = damp(this.pose.bodyZ, this.gaze.x * 1.8 + (isJelly ? jb.bend * 32 : 0), 4.8, stepDt);

    if (this.blinkPhase < 0) {
      this.blinkClock -= stepDt;
      if (this.blinkClock <= 0) { this.blinkPhase = 0; this.blinkClock = 3.2 + Math.random() * 2.4; }
    }
    let eyeOpen = 0.96;
    if (this.blinkPhase >= 0) {
      this.blinkPhase += stepDt;
      const bp = this.blinkPhase;
      eyeOpen = bp < 0.058 ? Math.max(0, 1 - Math.pow(bp / 0.058, 1.55)) : (bp < 0.082 ? 0 : Math.min(1, Math.pow((bp - 0.082) / 0.106, 0.72)));
      if (bp >= 0.21) this.blinkPhase = -1;
    }

    const yawOut = this.pose.yaw + (isJelly ? jb.curYaw : 0);
    const pitchOut = this.pose.pitch + (isJelly ? (jb.curPitch - jb.sq * 36) : 0);
    const tiltOut = this.pose.tilt + (isJelly ? (jb.curTilt + jb.bend * 18) : 0);
    const velYaw = (yawOut - this.prevYaw) / stepDt;
    const velTilt = (tiltOut - this.prevTilt) / stepDt;
    this.prevYaw = yawOut;
    this.prevTilt = tiltOut;

    p.setParameter("ParamAngleX", Math.max(-24, Math.min(24, yawOut)));
    p.setParameter("ParamAngleY", Math.max(-20, Math.min(20, pitchOut)));
    p.setParameter("ParamAngleZ", Math.max(-16, Math.min(16, tiltOut)));
    p.setParameter("ParamBodyAngleX", Math.max(-11, Math.min(11, this.pose.bodyX)));
    p.setParameter("ParamBodyAngleY", Math.max(-10, Math.min(10, this.pose.bodyY)));
    p.setParameter("ParamBodyAngleZ", Math.max(-11, Math.min(11, this.pose.bodyZ)));
    p.setParameter("ParamBreath", 0.16 + 0.34 * breathRaw);
    p.setParameter("ParamEyeBallX", this.gaze.x * 0.75);
    p.setParameter("ParamEyeBallY", this.gaze.y * 0.55);
    p.setParameter("ParamEyeLOpen", eyeOpen);
    p.setParameter("ParamEyeROpen", eyeOpen);
    const smileBoost = isJelly && jb.happySmileHold > 0 ? 0.55 : 0.20;
    p.setParameter("ParamEyeLSmile", Math.min(1, 0.10 + (1 - eyeOpen) * (0.28 + smileBoost)));
    p.setParameter("ParamEyeRSmile", Math.min(1, 0.10 + (1 - eyeOpen) * (0.28 + smileBoost)));
    p.setParameter("ParamMouthOpenY", this.pose.mouthOpen);

    p.update(stepDt);

    if (this.enableAccessories) {
      stepAccessoryPendulums(this.accRigs, stepDt, t, velYaw, velTilt, tiltOut, 0, this.breezeOn, isJelly, jb.vsq, jb.vbend);
      applyAccessoryPendulumsToVertices(p, this.accRigs);
    }
    if (this.enableSoftChinDrop && this.chinRig) {
      applySoftChinDropToVertices(p, this.chinRig, this.pose.mouthOpen);
    }
    if (this.enablePerspective25D && this.perspRig) {
      const turnNorm = (yawOut * 0.45 + this.pose.bodyX * 0.85 + (isJelly ? jb.bend * 115 : 0)) / 22.0;
      const pitchNorm = (pitchOut * 0.55 + this.pose.bodyY * 0.70) / 18.0;
      applyPerspective25DToVertices(p, this.perspRig, turnNorm, pitchNorm);
    }
    if (isJelly && this.elasticRig) {
      applyGroundedBodyV2(p, this.elasticRig, jb.sq, jb.bend);
    }
    if (doDraw) p.draw();
  }
}
