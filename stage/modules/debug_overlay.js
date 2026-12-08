import { meshBBox } from "./stage_math.js";
import { computeTopMeshRaster, traceVisibleStrands } from "./top_raster.js";

function anchorPoint(v, a) {
  let x = a.ox, y = a.oy;
  for (let q = 0; q < a.vis.length; q++) {
    x += a.wts[q] * v[a.vis[q]];
    y += a.wts[q] * v[a.vis[q] + 1];
  }
  return [x, y];
}

function anchorTo(v, x, y) {
  const near = [];
  for (let k = 0; k < v.length; k += 2) {
    const d = Math.hypot(v[k] - x, v[k + 1] - y);
    if (near.length < 3 || d < near[near.length - 1].d) {
      near.push({ vi: k, d });
      near.sort((p, q) => p.d - q.d);
      if (near.length > 3) near.pop();
    }
  }
  let ws = 0, ax = 0, ay = 0;
  const vis = [], wts = [];
  for (const n of near) {
    const w = 1 / Math.max(1, n.d);
    vis.push(n.vi); wts.push(w); ws += w;
    ax += w * v[n.vi]; ay += w * v[n.vi + 1];
  }
  for (let q = 0; q < wts.length; q++) wts[q] /= ws;
  return { vis, wts, ox: x - ax / ws, oy: y - ay / ws };
}

export function mountDebugOverlay(api) {
  const { IS_EMBED, qs } = api;
  let embedOverlayOn = IS_EMBED || qs.get("debug") === "1";
  let embedMode = IS_EMBED ? (api.getEmbedMode() || "hair") : "all";
  let embedLang = ((api.getLang && api.getLang()) || qs.get("lang") || "").toLowerCase() === "en" ? "en" : "zh";
  const ovT = (zh, en) => (embedLang === "en" ? en : zh);
  if (api.onLangChange) api.onLangChange((l) => { embedLang = l === "en" ? "en" : "zh"; drawEmbedOverlay(); });
  api.setEmbedMode(embedMode);

  const showsMode = (m) =>
    embedMode === m || (embedMode === "all" && (m === "hair" || m === "body" || m === "bust" || m === "acc"));

  const ovCanvas = document.createElement("canvas");
  ovCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:3;";
  (document.getElementById("stage-wrap") || document.body).appendChild(ovCanvas);
  const octx = ovCanvas.getContext("2d");

  let embedSpineChain = null;
  let embedHeadNeckRig = null;
  let embedAccEndpoints = [];
  let embedFaceMi = -1, embedTopMi = -1;
  let embedHairStrands = [];
  let embedHairBones = [];
  let embedArmBones = [];

  const initEmbedRigSamples = () => {
    embedSpineChain = null;
    embedHeadNeckRig = null;
    embedAccEndpoints = [];
    embedFaceMi = -1; embedTopMi = -1;
    const player = api.getPlayer();
    if (!player || !player.meshIds) return;
    const roles = api.getRigManifest()?.roles || {};
    const byRole = (key, re) => {
      const i = roles[key] ? player.meshIds.indexOf(roles[key]) : -1;
      return i >= 0 ? i : player.meshIds.findIndex(id => re.test(id || ""));
    };
    embedFaceMi = byRole("face_skin", /^ArtMeshFace2?$/i);
    embedTopMi = byRole("topwear", /^ArtMeshTopwear/i);
    const neckMi = byRole("neck", /^ArtMeshNeck$/i);
    const botMi = byRole("bottomwear", /^ArtMeshBottomwear/i);
    const neckFollowRig = api.getNeckFollowRig();
    const bustRig = api.getBustRig();

    let collarJoint = null;
    if (neckMi >= 0) {
      const nb = meshBBox(player, neckMi);
      const cxN = neckFollowRig ? neckFollowRig.neckBotCx : nb.cx;
      const cyN = neckFollowRig ? neckFollowRig.yBot : (nb.y0 + nb.h * 0.78);
      collarJoint = { mi: neckMi, a: anchorTo(player.meshVertices(neckMi), cxN, cyN) };
    }
    if (embedTopMi >= 0) {
      const tb = meshBBox(player, embedTopMi);
      const cx = bustRig?.prof?.chestCx ?? tb.cx;
      const joints = [];
      if (collarJoint) joints.push(collarJoint);
      joints.push({ mi: embedTopMi, a: anchorTo(player.meshVertices(embedTopMi), cx, bustRig?.prof?.chestCy ?? tb.cy) });
      if (botMi >= 0) {
        const bb = meshBBox(player, botMi);
        joints.push({ mi: botMi, a: anchorTo(player.meshVertices(botMi), cx, bb.y0 + bb.h * 0.06) });
      } else {
        joints.push({ mi: embedTopMi, a: anchorTo(player.meshVertices(embedTopMi), cx, tb.y1) });
      }
      embedSpineChain = joints;
    }
    if (embedFaceMi >= 0 && collarJoint) {
      const fb = meshBBox(player, embedFaceMi);
      const fv = player.meshVertices(embedFaceMi);
      const chinX = neckFollowRig ? neckFollowRig.chinX : fb.cx;
      const chinY = neckFollowRig ? neckFollowRig.chinY : fb.y1;
      const eyeY = fb.y0 + fb.h * 0.44;
      embedHeadNeckRig = {
        collar: collarJoint,
        chin: { mi: embedFaceMi, a: anchorTo(fv, chinX, chinY) },
        headCenter: { mi: embedFaceMi, a: anchorTo(fv, fb.cx, eyeY) },
        headCrown: { mi: embedFaceMi, a: anchorTo(fv, fb.cx, fb.y0 + fb.h * 0.14) },
        headL: { mi: embedFaceMi, a: anchorTo(fv, fb.cx - fb.w * 0.28, eyeY) },
        headR: { mi: embedFaceMi, a: anchorTo(fv, fb.cx + fb.w * 0.28, eyeY) },
      };
    }
    for (const r of api.getAccPendulumRigs() || []) {
      const v = player.meshVertices(r.meshIdx);
      if (!v || v.length < 6 || !r.anchorVis?.length) continue;
      let viBot = 0, yMax = -1e9;
      for (let i = 0; i < v.length; i += 2) {
        if (v[i + 1] > yMax) { yMax = v[i + 1]; viBot = i; }
      }
      embedAccEndpoints.push({ r, viBot });
    }
  };

  const traceHairStrands = () => {
    embedHairStrands = [];
    const player = api.getPlayer();
    if (!player || !player.rt) return;
    const hairSpineRig = api.getHairSpineRig();
    const { G, cell, top } = computeTopMeshRaster(player);
    for (const rig of hairSpineRig) {
      if (rig.kind === "back_base") continue;
      const mi = rig.meshIdx;
      const strands = traceVisibleStrands({ G, cell, top }, mi).map(pts => ({ pts }));
      const v = player.meshVertices(mi);
      strands
        .filter(st => st.pts.length >= 2)
        .sort((p, q) => q.pts.length - p.pts.length)
        .slice(0, 3)
        .forEach(st => {
          const k = Math.min(7, st.pts.length);
          const joints = [];
          for (let j = 0; j < k; j++) {
            const [x, y] = st.pts[Math.round((j * (st.pts.length - 1)) / (k - 1))];
            joints.push(anchorTo(v, x, y));
          }
          embedHairStrands.push({ mi, joints });
        });
    }
    embedHairBones = [];
    for (const rig of hairSpineRig) {
      if (rig.kind === "back_base") continue;
      if (rig.chains) {
        for (const ch of rig.chains) {
          if (ch.overlay) embedHairBones.push({ mi: rig.meshIdx, joints: ch.overlay });
        }
      } else if (rig.bundles) {
        const v = player.meshVertices(rig.meshIdx);
        for (const b of rig.bundles) {
          const joints = [];
          for (let m = 0; m <= b.sp.M; m += 2) {
            joints.push({ a: anchorTo(v, b.sp.rx[m], b.sp.ry[m]), onHair: true, segOnHair: true });
          }
          if (joints.length >= 2) embedHairBones.push({ mi: rig.meshIdx, joints });
        }
      }
    }
    embedArmBones = [];
    const limbRig = api.getLimbRig();
    if (limbRig && limbRig.armMi >= 0) {
      const v = player.meshVertices(limbRig.armMi);
      for (const a of limbRig.arms) {
        const pts = [[a.shX, a.shY], [a.elX, a.elY], [a.tipX, a.tipY]];
        embedArmBones.push({ mi: limbRig.armMi, joints: pts.map(([x, y]) => anchorTo(v, x, y)) });
      }
    }
  };

  let hairStrandsTraced = false;
  initEmbedRigSamples();

  const drawOvLabel = (x, y, tx, col = "#d9d4c6") => {
    octx.save();
    octx.font = '600 11px "PingFang SC","Microsoft YaHei UI",sans-serif';
    const w = octx.measureText(tx).width;
    const cw = ovCanvas.clientWidth || 500;
    const lx = Math.max(8, Math.min(cw - w - 14, x));
    octx.fillStyle = "rgba(13,14,19,.80)";
    octx.fillRect(lx - 5, y - 12, w + 10, 17);
    octx.fillStyle = col;
    octx.fillText(tx, lx, y);
    octx.restore();
  };

  const drawEmbedOverlay = () => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = ovCanvas.clientWidth || window.innerWidth || 1;
    const ch = ovCanvas.clientHeight || window.innerHeight || 1;
    const rw = Math.round(cw * dpr), rh = Math.round(ch * dpr);
    if (ovCanvas.width !== rw || ovCanvas.height !== rh) {
      ovCanvas.width = rw; ovCanvas.height = rh;
    }
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, cw, ch);
    const player = api.getPlayer();
    if (!embedOverlayOn || !player || !player.layout) return;
    if (player.isK2D && player.k2d) {
      const k2d = player.k2d;
      const sk = k2d.getSkeletonOverlay ? k2d.getSkeletonOverlay() : null;
      const cr = player.canvas.getBoundingClientRect();
      const aspect = Math.max(0.1, cr.width / Math.max(1, cr.height));
      const halfY = k2d.VIEW.half, halfX = halfY * aspect;
      const toK2D = (mx, my) => [
        cr.left + ((mx - k2d.VIEW.cx) / (2 * halfX) + 0.5) * cr.width,
        cr.top + ((my - k2d.VIEW.cy) / (2 * halfY) + 0.5) * cr.height,
      ];
      if (!sk) return;

      // 1. Live hair physics chains (skip back-hair nodes occluded behind the face & central torso!)
      if (showsMode("hair")) {
        let topRoot = null;
        const fb = sk.faceBounds || { hx: sk.headRig.center[0], r0: 150, top: sk.headRig.crown[1], chin: sk.headRig.chin[1], h: 300 };
        const isOccludedBack = (mx, my) => {
          const dx = Math.abs(mx - fb.hx);
          if (my >= fb.top + 0.12 * fb.h && my <= fb.chin + 0.15 * fb.h && dx < fb.r0 * 1.05) return true;
          if (my > fb.chin + 0.15 * fb.h && dx < fb.r0 * 1.50) return true;
          return false;
        };
        for (const bone of sk.hair) {
          const isBack = bone.grp === "back";
          const mPts = bone.joints;
          const vis = mPts.map(([mx, my]) => !isBack || !isOccludedBack(mx, my));
          const pts = mPts.map(([x, y]) => toK2D(x, y));
          if (pts.length < 2) continue;
          const hasSeg = new Uint8Array(pts.length);
          octx.save();
          octx.strokeStyle = isBack ? "rgba(229,85,62,.68)" : "rgba(229,85,62,.92)";
          octx.lineWidth = isBack ? 1.5 : 1.9;
          for (let k = 1; k < pts.length; k++) {
            if (!vis[k - 1] || !vis[k]) continue;
            hasSeg[k - 1] = 1; hasSeg[k] = 1;
            octx.beginPath(); octx.moveTo(pts[k - 1][0], pts[k - 1][1]); octx.lineTo(pts[k][0], pts[k][1]); octx.stroke();
          }
          pts.forEach((pt, idx) => {
            if (!hasSeg[idx]) return;
            octx.beginPath();
            octx.arc(pt[0], pt[1], idx === 0 ? 4.2 : 2.3, 0, Math.PI * 2);
            octx.fillStyle = idx === 0 ? "#f2efe7" : "#e5553e";
            octx.fill();
            if (idx === 0) {
              octx.strokeStyle = "#e5553e"; octx.lineWidth = 1.5; octx.stroke();
              if (!topRoot || pt[1] < topRoot[1]) topRoot = pt;
            }
          });
          octx.restore();
        }
        if (topRoot) drawOvLabel(topRoot[0] + 10, topRoot[1] - 8, ovT("发根固定 · 实时摆动链", "Pinned roots · Live sway chains"));
      }

      // 2. Live 2-bone FK arms (shoulder -> elbow -> wrist)
      if (showsMode("body") || (showsMode("hair") && embedMode === "all")) {
        let armLabel = null;
        for (const arm of sk.arms) {
          const pts = arm.joints.map(([x, y]) => toK2D(x, y));
          octx.save();
          octx.strokeStyle = "rgba(120,200,255,.95)"; octx.lineWidth = 3.0;
          octx.beginPath();
          pts.forEach((pt, i) => (i ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1])));
          octx.stroke();
          pts.forEach((pt, i) => {
            octx.beginPath();
            octx.arc(pt[0], pt[1], i === 0 ? 5.0 : 4.0, 0, Math.PI * 2);
            octx.fillStyle = i === 0 ? "#f2efe7" : "#78c8ff"; octx.fill();
            octx.strokeStyle = "#2a6f99"; octx.lineWidth = 1.2; octx.stroke();
          });
          octx.restore();
          if (!armLabel || pts[1][0] > armLabel[0]) armLabel = pts[1];
        }
        if (armLabel) drawOvLabel(armLabel[0] + 10, armLabel[1] + 4, ovT("手臂双骨（肩·肘·腕）", "2-Bone FK Arms"), "#78c8ff");
      }

      // 3. Torso spine + pelvis anchor + clavicles + 3D neck-head rig
      if (showsMode("body")) {
        const spPts = sk.spine.map(([x, y]) => toK2D(x, y));
        const collarPt = spPts[0];
        if (sk.arms.length && collarPt) {
          octx.save();
          octx.strokeStyle = "rgba(180,224,255,.72)"; octx.lineWidth = 2.0; octx.setLineDash([5, 3]);
          for (const arm of sk.arms) {
            const sp = toK2D(arm.joints[0][0], arm.joints[0][1]);
            octx.beginPath(); octx.moveTo(collarPt[0], collarPt[1]); octx.lineTo(sp[0], sp[1]); octx.stroke();
          }
          octx.restore();
        }
        octx.save();
        octx.strokeStyle = "#f2efe7"; octx.lineWidth = 2.4;
        octx.beginPath();
        spPts.forEach((pt, idx) => (idx ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1])));
        octx.stroke();
        spPts.forEach((pt, idx) => {
          octx.beginPath(); octx.arc(pt[0], pt[1], idx === spPts.length - 1 ? 4.5 : 3.6, 0, Math.PI * 2);
          octx.fillStyle = idx === spPts.length - 1 ? "#e5553e" : "#f2efe7"; octx.fill();
        });
        const pelv = spPts[spPts.length - 1], midPt = spPts[1] || spPts[0];
        octx.fillStyle = "#e5553e";
        octx.fillRect(pelv[0] - 46, pelv[1] - 1.5, 92, 3);
        octx.restore();
        drawOvLabel(pelv[0] + 52, pelv[1] + 4, ovT("腰胯固定支点", "Waist pivot"), "#e5553e");
        drawOvLabel(midPt[0] - 122, Math.max(midPt[1] + 44, pelv[1] - 32), ovT("上身脊柱·弹性呼吸", "Spine · Breathing"));

        const hr = sk.headRig;
        const pCollar = toK2D(hr.collar[0], hr.collar[1]);
        const pChin = toK2D(hr.chin[0], hr.chin[1]);
        const pCenter = toK2D(hr.center[0], hr.center[1]);
        const pCrown = toK2D(hr.crown[0], hr.crown[1]);
        const pL = toK2D(hr.sideL[0], hr.sideL[1]);
        const pR = toK2D(hr.sideR[0], hr.sideR[1]);
        const pPiv = toK2D(hr.piv[0], hr.piv[1]);
        octx.save();
        octx.strokeStyle = "#6ee7c8"; octx.lineWidth = 2.8;
        octx.beginPath(); octx.moveTo(pCollar[0], pCollar[1]); octx.lineTo(pChin[0], pChin[1]); octx.stroke();
        octx.strokeStyle = "rgba(110,231,200,.86)"; octx.lineWidth = 2.2;
        octx.beginPath(); octx.moveTo(pChin[0], pChin[1]); octx.lineTo(pCenter[0], pCenter[1]); octx.lineTo(pCrown[0], pCrown[1]); octx.stroke();
        octx.strokeStyle = "rgba(110,231,200,.55)"; octx.lineWidth = 1.4; octx.setLineDash([4, 3]);
        octx.beginPath(); octx.moveTo(pL[0], pL[1]); octx.lineTo(pR[0], pR[1]); octx.stroke();
        octx.setLineDash([]);
        for (const [pt, r, fill] of [[pCollar, 4.2, "#f2efe7"], [pChin, 4.6, "#6ee7c8"], [pCenter, 3.4, "#6ee7c8"], [pCrown, 2.8, "#f2efe7"]]) {
          octx.beginPath(); octx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
          octx.fillStyle = fill; octx.fill();
          octx.strokeStyle = "#145245"; octx.lineWidth = 1.2; octx.stroke();
        }
        octx.strokeStyle = "#f2a65a"; octx.lineWidth = 2;
        octx.beginPath(); octx.arc(pPiv[0], pPiv[1], 6, 0, Math.PI * 2); octx.stroke();
        octx.restore();
        drawOvLabel(pChin[0] + 14, pChin[1] + 5, ovT("颈椎联动（3D 头颅枢轴）", "Cervical neck · 3D head pivot"), "#6ee7c8");
      }

      // 3b. K2D volumetric bust overlay
      if (showsMode("bust") && sk.bustOverlay) {
        const bo = sk.bustOverlay;
        const pCL = toK2D(bo.clavL[0], bo.clavL[1]);
        const pCR = toK2D(bo.clavR[0], bo.clavR[1]);
        const pxScale = cr.height / Math.max(1, 2 * halfY);
        octx.save();
        octx.strokeStyle = "rgba(143,224,168,.92)"; octx.setLineDash([5, 4]); octx.lineWidth = 1.6;
        octx.beginPath(); octx.moveTo(pCL[0], pCL[1]); octx.lineTo(pCR[0], pCR[1]); octx.stroke();
        octx.restore();
        drawOvLabel(pCL[0], pCL[1] - 8, ovT("锁骨 0 位移锚定线", "Clavicle zero-drift anchor"), "#8fe0a8");
        const kCups = [
          { pt: toK2D(bo.r[0], bo.r[1]), rx: bo.r[2] * pxScale, ry: bo.r[3] * pxScale, rot: -0.14 },
          { pt: toK2D(bo.l[0], bo.l[1]), rx: bo.l[2] * pxScale, ry: bo.l[3] * pxScale, rot: 0.14 },
        ];
        for (const cup of kCups) {
          octx.save();
          octx.beginPath(); octx.ellipse(cup.pt[0], cup.pt[1], cup.rx, cup.ry, cup.rot, 0, Math.PI * 2);
          octx.strokeStyle = "rgba(255,214,122,.92)"; octx.lineWidth = 1.7; octx.stroke();
          octx.beginPath(); octx.ellipse(cup.pt[0], cup.pt[1], cup.rx * 0.55, cup.ry * 0.55, cup.rot, 0, Math.PI * 2);
          octx.setLineDash([3, 3]); octx.strokeStyle = "rgba(255,112,166,.92)"; octx.lineWidth = 1.3; octx.stroke();
          octx.setLineDash([]);
          octx.beginPath(); octx.arc(cup.pt[0], cup.pt[1], 3.0, 0, Math.PI * 2); octx.fillStyle = "#ff5c7c"; octx.fill();
          octx.restore();
        }
        drawOvLabel(kCups[1].pt[0] + kCups[1].rx + 8, kCups[1].pt[1], ovT("双杯体块协同", "Dual-cup cohesive spring"), "#ffd67a");
      }

      // 4. Earring / accessory pendulums
      if (showsMode("acc")) {
        let firstPiv = null;
        for (const pd of sk.pendulums) {
          const p0 = toK2D(pd.root[0], pd.root[1]);
          const p1 = toK2D(pd.tip[0], pd.tip[1]);
          octx.save();
          octx.strokeStyle = "#f08fc0"; octx.lineWidth = 2.2;
          octx.beginPath(); octx.moveTo(p0[0], p0[1]); octx.lineTo(p1[0], p1[1]); octx.stroke();
          octx.beginPath(); octx.arc(p0[0], p0[1], 4.2, 0, Math.PI * 2);
          octx.fillStyle = "#f2efe7"; octx.fill();
          octx.strokeStyle = "#f08fc0"; octx.lineWidth = 1.6; octx.stroke();
          octx.beginPath(); octx.arc(p1[0], p1[1], 3.2, 0, Math.PI * 2);
          octx.fillStyle = "#f08fc0"; octx.fill();
          octx.restore();
          if (!firstPiv) firstPiv = p0;
        }
        if (firstPiv) {
          const headCx = toK2D(sk.headRig.center[0], sk.headRig.center[1])[0];
          const lx = firstPiv[0] < headCx ? firstPiv[0] - 134 : firstPiv[0] + 10;
          drawOvLabel(lx, firstPiv[1] - 8, ovT("饰品支点（实时摆动）", "Accessory pendulums"), "#f08fc0");
        }
      }

      // 5. Fixed Safe Envelope readout (from cardinalDeg — zero undefined!)
      if (sk.safeEnv) {
        const e = sk.safeEnv;
        drawOvLabel(
          16,
          cr.height - 76,
          ovT(
            `安全包络 Yaw [${e.yawMinDeg}°, +${e.yawMaxDeg}°] Pitch [${e.pitchMinDeg}°, +${e.pitchMaxDeg}°] · ${sk.clumpCount} 束发丝 · ${sk.arms.length} 条臂骨`,
            `Safe envelope Yaw [${e.yawMinDeg}°, +${e.yawMaxDeg}°] Pitch [${e.pitchMinDeg}°, +${e.pitchMaxDeg}°] · ${sk.clumpCount} hair clumps · ${sk.arms.length} arm bones`
          ),
          "#7dd3fc"
        );
      }
      return;
    }
    const { scale, left, top } = player.layout();
    const cr = player.canvas.getBoundingClientRect();
    const toS = (mx, my) => [mx * scale + left + cr.left, my * scale + top + cr.top];
    const bustRig = api.getBustRig();
    const { bustR, bustL } = api.getBustMasses();
    const sm = api.getSm();
    const softChinRig = api.getSoftChinRig();

    if (showsMode("hair")) {
      let topRoot = null;
      // Compute crisp live visibility raster (320x320, ~4ms) with 4-direction interior margin so red hair
      // chains NEVER dip into dark background gaps or straddle a dark collar/neck boundary!
      const liveRaster = computeTopMeshRaster(player, 320);
      const { G: rG, cell: rCell, top: rTop } = liveRaster;
      const liveOnVis = (mi, mx, my) => {
        const gx = Math.max(0, Math.min(rG - 1, Math.floor(mx / rCell)));
        const gy = Math.max(0, Math.min(rG - 1, Math.floor(my / rCell)));
        const gxL = Math.max(0, gx - 1), gxR = Math.min(rG - 1, gx + 1);
        const gyU = Math.max(0, gy - 1), gyD = Math.min(rG - 1, gy + 1);
        return (
          rTop[gy * rG + gx] === mi &&
          rTop[gy * rG + gxL] === mi &&
          rTop[gy * rG + gxR] === mi &&
          rTop[gyU * rG + gx] === mi &&
          rTop[gyD * rG + gx] === mi
        );
      };
      const liveSegOnVis = (mi, ax, ay, bx, by) => {
        const len = Math.hypot(bx - ax, by - ay);
        const steps = Math.max(10, Math.ceil(len / (rCell * 0.45)));
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          if (!liveOnVis(mi, ax + (bx - ax) * t, ay + (by - ay) * t)) return false;
        }
        return true;
      };
      for (const bone of embedHairBones) {
        const v = player.meshVertices(bone.mi);
        if (!v) continue;
        const mPts = bone.joints.map(j => anchorPoint(v, j.a));
        const pts = mPts.map(([x, y]) => toS(x, y));
        const hasSeg = new Uint8Array(pts.length);
        for (let k = 1; k < pts.length; k++) {
          if (!bone.joints[k - 1].onHair || !bone.joints[k].onHair || bone.joints[k].segOnHair === false) continue;
          if (!liveSegOnVis(bone.mi, mPts[k - 1][0], mPts[k - 1][1], mPts[k][0], mPts[k][1])) continue;
          hasSeg[k - 1] = 1; hasSeg[k] = 1;
          octx.save();
          octx.strokeStyle = "rgba(229,85,62,.92)";
          octx.lineWidth = 1.8;
          octx.beginPath(); octx.moveTo(pts[k - 1][0], pts[k - 1][1]); octx.lineTo(pts[k][0], pts[k][1]); octx.stroke();
          octx.restore();
        }
        pts.forEach((pt, idx) => {
          if (!hasSeg[idx]) return;
          if (!liveOnVis(bone.mi, mPts[idx][0], mPts[idx][1])) return;
          octx.beginPath();
          octx.arc(pt[0], pt[1], idx === 0 ? 4.4 : 2.4, 0, Math.PI * 2);
          octx.fillStyle = idx === 0 ? "#f2efe7" : "#e5553e";
          octx.fill();
          if (idx === 0) {
            octx.strokeStyle = "#e5553e"; octx.lineWidth = 1.5; octx.stroke();
            if (!topRoot || pt[1] < topRoot[1]) topRoot = pt;
          }
        });
      }
      if (topRoot) drawOvLabel(topRoot[0] + 10, topRoot[1] - 8, ovT("发根固定", "Pinned roots"));
    }
    if (showsMode("body") || (showsMode("hair") && embedMode === "all")) {
      let armLabel = null;
      for (const bone of embedArmBones) {
        const v = player.meshVertices(bone.mi);
        if (!v) continue;
        const pts = bone.joints.map(a => { const [x, y] = anchorPoint(v, a); return toS(x, y); });
        octx.strokeStyle = "rgba(120,200,255,.95)"; octx.lineWidth = 3;
        octx.beginPath(); pts.forEach((pt, i) => i ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1])); octx.stroke();
        pts.forEach((pt, i) => {
          octx.beginPath(); octx.arc(pt[0], pt[1], i === 0 ? 5 : 4, 0, Math.PI * 2);
          octx.fillStyle = i === 0 ? "#f2efe7" : "#78c8ff"; octx.fill();
          octx.strokeStyle = "#2a6f99"; octx.lineWidth = 1.2; octx.stroke();
        });
        if (!armLabel || pts[1][0] > armLabel[0]) armLabel = pts[1];
      }
      if (armLabel) drawOvLabel(armLabel[0] + 10, armLabel[1] + 4, ovT("手臂双骨（肩·肘·腕）", "2-Bone FK Arms"), "#78c8ff");
    }
    if (showsMode("body")) {
      let collarPt = null;
      if (embedSpineChain) {
        const pts = embedSpineChain.map(j => { const [x, y] = anchorPoint(player.meshVertices(j.mi), j.a); return toS(x, y); });
        collarPt = pts[0];
        if (embedArmBones.length) {
          octx.save();
          octx.strokeStyle = "rgba(180,224,255,.72)"; octx.lineWidth = 2.0; octx.setLineDash([5, 3]);
          for (const bone of embedArmBones) {
            const v = player.meshVertices(bone.mi);
            if (!v || !bone.joints.length) continue;
            const [sx, sy] = anchorPoint(v, bone.joints[0]);
            const sp = toS(sx, sy);
            octx.beginPath(); octx.moveTo(collarPt[0], collarPt[1]); octx.lineTo(sp[0], sp[1]); octx.stroke();
          }
          octx.restore();
        }
        octx.strokeStyle = "#f2efe7"; octx.lineWidth = 2.4;
        octx.beginPath();
        pts.forEach((pt, idx) => idx ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1]));
        octx.stroke();
        pts.forEach((pt, idx) => {
          octx.beginPath(); octx.arc(pt[0], pt[1], idx === pts.length - 1 ? 4.5 : 3.6, 0, Math.PI * 2);
          octx.fillStyle = idx === pts.length - 1 ? "#e5553e" : "#f2efe7"; octx.fill();
        });
        const pelv = pts[pts.length - 1], midPt = pts.length > 2 ? pts[1] : pts[0];
        octx.fillStyle = "#e5553e";
        octx.fillRect(pelv[0] - 46, pelv[1] - 1.5, 92, 3);
        drawOvLabel(pelv[0] + 52, pelv[1] + 4, ovT("腰胯固定支点", "Waist pivot"), "#e5553e");
        drawOvLabel(midPt[0] - 122, Math.max(midPt[1] + 48, pelv[1] - 28), ovT("上身脊柱·弹性呼吸", "Spine · Breathing"));
      }
      if (embedHeadNeckRig) {
        const sampleJ = (j) => { const [x, y] = anchorPoint(player.meshVertices(j.mi), j.a); return toS(x, y); };
        const pCollar = collarPt || sampleJ(embedHeadNeckRig.collar);
        const pChin = sampleJ(embedHeadNeckRig.chin);
        const pHead = sampleJ(embedHeadNeckRig.headCenter);
        const pCrown = sampleJ(embedHeadNeckRig.headCrown);
        const pL = sampleJ(embedHeadNeckRig.headL);
        const pR = sampleJ(embedHeadNeckRig.headR);
        octx.save();
        octx.strokeStyle = "#6ee7c8"; octx.lineWidth = 2.8;
        octx.beginPath(); octx.moveTo(pCollar[0], pCollar[1]); octx.lineTo(pChin[0], pChin[1]); octx.stroke();
        octx.strokeStyle = "rgba(110,231,200,.86)"; octx.lineWidth = 2.2;
        octx.beginPath(); octx.moveTo(pChin[0], pChin[1]); octx.lineTo(pHead[0], pHead[1]); octx.lineTo(pCrown[0], pCrown[1]); octx.stroke();
        octx.strokeStyle = "rgba(110,231,200,.55)"; octx.lineWidth = 1.4; octx.setLineDash([4, 3]);
        octx.beginPath(); octx.moveTo(pL[0], pL[1]); octx.lineTo(pR[0], pR[1]); octx.stroke();
        octx.setLineDash([]);
        for (const [pt, r, fill] of [[pCollar, 4.2, "#f2efe7"], [pChin, 4.6, "#6ee7c8"], [pHead, 3.4, "#6ee7c8"], [pCrown, 2.8, "#f2efe7"]]) {
          octx.beginPath(); octx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
          octx.fillStyle = fill; octx.fill();
          octx.strokeStyle = "#145245"; octx.lineWidth = 1.2; octx.stroke();
        }
        octx.restore();
        drawOvLabel(pChin[0] + 14, pChin[1] + 5, ovT("颈椎联动（身·颈·头）", "Cervical neck rig"), "#6ee7c8");
      }
      if (bustRig) {
        const vR = player.meshVertices(bustRig.anchorMiR), vL = player.meshVertices(bustRig.anchorMiL);
        const pR = toS(vR[bustRig.viR], vR[bustRig.viR + 1]);
        const pL = toS(vL[bustRig.viL], vL[bustRig.viL + 1]);
        [pR, pL].forEach(pt => {
          octx.beginPath(); octx.arc(pt[0], pt[1], 11, 0, Math.PI * 2);
          octx.strokeStyle = "#f1c26a"; octx.lineWidth = 1.6; octx.stroke();
          octx.beginPath(); octx.arc(pt[0], pt[1], 2.5, 0, Math.PI * 2);
          octx.fillStyle = "#f1c26a"; octx.fill();
        });
        if (!showsMode("bust")) drawOvLabel(pL[0] + 16, pL[1] + 4, ovT("胸口缓冲", "Bust cushion"), "#f1c26a");
      }
    }
    if (showsMode("bust") && bustRig && bustRig.prof) {
      const pr = bustRig.prof;
      const vR = player.meshVertices(bustRig.anchorMiR), vL = player.meshVertices(bustRig.anchorMiL);
      const [clavX0, clavY] = toS(pr.r[0] - pr.r[2] * 1.4, pr.shoulderY);
      const [clavX1] = toS(pr.l[0] + pr.l[2] * 1.4, pr.shoulderY);
      octx.save();
      octx.strokeStyle = "rgba(143,224,168,.92)"; octx.setLineDash([5, 4]); octx.lineWidth = 1.6;
      octx.beginPath(); octx.moveTo(clavX0, clavY); octx.lineTo(clavX1, clavY); octx.stroke();
      octx.restore();
      drawOvLabel(clavX0, clavY - 8, ovT("锁骨 0 位移锚定线", "Clavicle zero-drift anchor"), "#8fe0a8");
      const cups = [
        { c: pr.r, cur: toS(vR[bustRig.viR], vR[bustRig.viR + 1]), lag: [bustR.lagX * scale, bustR.lagY * scale], rot: -0.14 },
        { c: pr.l, cur: toS(vL[bustRig.viL], vL[bustRig.viL + 1]), lag: [bustL.lagX * scale, bustL.lagY * scale], rot: 0.14 },
      ];
      for (const cup of cups) {
        const [cx, cy] = cup.cur;
        const rx = cup.c[2] * scale, ry = cup.c[3] * scale;
        octx.save();
        octx.beginPath(); octx.ellipse(cx, cy, rx, ry, cup.rot, 0, Math.PI * 2);
        octx.strokeStyle = "rgba(255,214,122,.92)"; octx.lineWidth = 1.7; octx.stroke();
        octx.beginPath(); octx.ellipse(cx, cy, rx * 0.55, ry * 0.55, cup.rot, 0, Math.PI * 2);
        octx.setLineDash([3, 3]); octx.strokeStyle = "rgba(255,112,166,.92)"; octx.lineWidth = 1.3; octx.stroke();
        octx.setLineDash([]);
        octx.beginPath(); octx.arc(cx, cy, 3.0, 0, Math.PI * 2); octx.fillStyle = "#ff5c7c"; octx.fill();
        octx.restore();
      }
      drawOvLabel(cups[1].cur[0] + cups[1].c[2] * scale + 8, cups[1].cur[1], ovT("双杯体块协同", "Dual-cup cohesive spring"), "#ffd67a");
    }
    if (showsMode("persp") && embedFaceMi >= 0) {
      const fb = meshBBox(player, embedFaceMi);
      const tb = embedTopMi >= 0 ? meshBBox(player, embedTopMi) : fb;
      const x0 = Math.min(fb.x0, tb.x0 + tb.w * 0.15), x1 = Math.max(fb.x1, tb.x1 - tb.w * 0.15);
      const y0 = fb.y0 - fb.h * 0.15, y1 = tb.y0 + tb.h * 0.65;
      const yawN = Math.max(-1, Math.min(1, (sm.yaw || 0) / 22));
      const [bx0, by0] = toS(x0 - 55 - yawN * 28, y0 + 18);
      const [bx1, by1] = toS(x1 + 55 - yawN * 28, y1 - 24);
      octx.save();
      octx.setLineDash([4, 5]); octx.strokeStyle = "rgba(139,156,255,.78)"; octx.lineWidth = 1.3;
      octx.strokeRect(bx0, by0, bx1 - bx0, by1 - by0);
      octx.restore();
      drawOvLabel(bx0 + 4, by0 + 16, ovT("后发纵深层", "Back-hair depth plane"), "#8b9cff");
      const k = 0.09 * yawN;
      const mapP = (u, v) => {
        const sy = 1 + k * (u - 0.5) * 2;
        const mx = 0.5 * (x0 + x1) + (u - 0.5) * (x1 - x0) * (1 - k * 0.5 * (v - 0.5));
        const my = 0.5 * (y0 + y1) + (v - 0.5) * (y1 - y0) * sy;
        return toS(mx, my);
      };
      octx.strokeStyle = "rgba(242,239,231,.24)"; octx.lineWidth = 0.8;
      for (let i = 0; i <= 6; i++) {
        octx.beginPath();
        for (let j = 0; j <= 8; j++) { const pt = mapP(i / 6, j / 8); j ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1]); }
        octx.stroke();
      }
      for (let j = 0; j <= 8; j++) {
        octx.beginPath();
        for (let i = 0; i <= 6; i++) { const pt = mapP(i / 6, j / 8); i ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1]); }
        octx.stroke();
      }
      octx.strokeStyle = "#f1c26a"; octx.lineWidth = 1.8;
      octx.beginPath();
      [[0,0],[1,0],[1,1],[0,1],[0,0]].forEach((q, idx) => { const pt = mapP(q[0], q[1]); idx ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1]); });
      octx.stroke();
      const tr = mapP(1, 0);
      drawOvLabel(tr[0] - 115, tr[1] - 8, ovT("脸与上身同步透视", "Face & torso 2.5D projection"), "#f1c26a");
    }
    if (showsMode("chin") && softChinRig) {
      const v = player.meshVertices(softChinRig.faceMi);
      let minY = 1e9;
      const pts = [];
      for (const it of softChinRig.items) {
        const [sx, sy] = toS(v[it.vi], v[it.vi + 1]);
        if (sy < minY) minY = sy;
        pts.push([sx, sy, it.w]);
      }
      if (pts.length) {
        octx.fillStyle = "rgba(40,51,110,.15)";
        octx.fillRect(0, 0, cw, minY);
        octx.save();
        octx.strokeStyle = "#f2efe7"; octx.setLineDash([5, 5]); octx.lineWidth = 1.2;
        octx.beginPath(); octx.moveTo(0, minY); octx.lineTo(cw, minY); octx.stroke();
        octx.restore();
        drawOvLabel(14, minY - 10, ovT("嘴线以上完全固定", "Locked above mouth line"));
        for (const [sx, sy, w] of pts) {
          octx.beginPath(); octx.arc(sx, sy, 1.8 + w * 2.8, 0, Math.PI * 2);
          octx.fillStyle = `rgba(229,85,62,${0.4 + w * 0.58})`;
          octx.fill();
        }
      }
    }
    if (showsMode("acc")) {
      let firstPiv = null;
      for (const ep of embedAccEndpoints) {
        const v = player.meshVertices(ep.r.meshIdx);
        if (!v) continue;
        let ax = 0, ay = 0;
        for (const vi of ep.r.anchorVis) { ax += v[vi]; ay += v[vi + 1]; }
        ax /= ep.r.anchorVis.length; ay /= ep.r.anchorVis.length;
        const p0 = toS(ax, ay);
        const p1 = toS(v[ep.viBot], v[ep.viBot + 1]);
        octx.save();
        octx.strokeStyle = "#f08fc0"; octx.lineWidth = 2.0;
        octx.beginPath(); octx.moveTo(p0[0], p0[1]); octx.lineTo(p1[0], p1[1]); octx.stroke();
        octx.beginPath(); octx.arc(p0[0], p0[1], 4.2, 0, Math.PI * 2);
        octx.fillStyle = "#f2efe7"; octx.fill();
        octx.strokeStyle = "#f08fc0"; octx.lineWidth = 1.6; octx.stroke();
        octx.beginPath(); octx.arc(p1[0], p1[1], 3.2, 0, Math.PI * 2);
        octx.fillStyle = "#f08fc0"; octx.fill();
        octx.restore();
        if (!firstPiv) firstPiv = p0;
      }
      if (firstPiv) drawOvLabel(firstPiv[0] + 10, firstPiv[1] - 10, ovT("饰品支点（实时摆动）", "Accessory pendulums"), "#f08fc0");
    }
  };

  let embedWhipX = 0, embedWhipVx = 0, embedPerspT = 0, embedPaused = false;
  const applyEmbedMode = (m, st) => {
    embedMode = m || "hair";
    api.setEmbedMode(embedMode);
    if (embedMode === "hair") hairStrandsTraced = false;
    if (st === "jelly" || st === "elegant") api.setPhysicsStyle(st);
    api.setTalking(embedMode === "chin");
    const player = api.getPlayer();
    if (player) {
      const cur = api.getCurrentEntry();
      if (embedMode === "chin") {
        api.setBaseUserZoom(1.92);
        player.view.zoom = 1.92;
        player.view.x = 0;
        player.view.y = 260;
      } else {
        const z = cur?.zoom ?? 1.16;
        api.setBaseUserZoom(z);
        player.view.zoom = z;
        player.view.x = 0;
        player.view.y = cur?.offsetY ?? 62;
      }
      embedWhipX = 0; embedWhipVx = 0;
      api.syncDragAnchor();
    }
    if (embedMode !== "persp") {
      api.resetPointer();
    }
  };

  const embedStepLoop = () => {
    const player = api.getPlayer();
    if (!embedPaused && player && api.isDirectorRunning()) {
      const dtE = 1 / 60;
      if (Math.abs(embedWhipX) > 0.05 || Math.abs(embedWhipVx) > 0.1) {
        const ax = -95.0 * embedWhipX - 12.5 * embedWhipVx;
        embedWhipVx += ax * dtE;
        embedWhipX = Math.max(-72, Math.min(72, embedWhipX + embedWhipVx * dtE));
        player.view.x = embedWhipX;
      }
      if (embedMode === "persp") {
        embedPerspT += dtE;
        api.setPerspGaze(Math.sin(embedPerspT * 1.65) * 0.88, 0.06 * Math.cos(embedPerspT * 0.9));
      }
    }
    requestAnimationFrame(embedStepLoop);
  };
  if (IS_EMBED) requestAnimationFrame(embedStepLoop);

  let overlayPlayer = api.getPlayer();
  api.setAfterDrawHook(() => {
    const player = api.getPlayer();
    if (overlayPlayer !== player) {
      overlayPlayer = player;
      initEmbedRigSamples();
      hairStrandsTraced = false;
    }
    if (!embedOverlayOn) {
      if (ovCanvas.width) { ovCanvas.width = 0; ovCanvas.height = 0; }
      return;
    }
    if (!hairStrandsTraced && showsMode("hair")) { hairStrandsTraced = true; traceHairStrands(); }
    drawEmbedOverlay();
  });

  const dbgBtn = document.getElementById("btn-debug-rig");
  if (dbgBtn) {
    dbgBtn.classList.toggle("active", embedOverlayOn);
    dbgBtn.onclick = () => {
      embedOverlayOn = !embedOverlayOn;
      dbgBtn.classList.toggle("active", embedOverlayOn);
    };
  }

  if (IS_EMBED) {
    window.addEventListener("message", (ev) => {
      const msg = ev.data;
      if (!msg || typeof msg !== "object") return;
      const player = api.getPlayer();
      if (msg.type === "p2l_embed_mode") {
        applyEmbedMode(msg.mode, msg.style);
      } else if (msg.type === "p2l_embed_lang") {
        embedLang = String(msg.lang || "").toLowerCase() === "en" ? "en" : "zh";
        drawEmbedOverlay();
      } else if (msg.type === "p2l_embed_overlay") {
        embedOverlayOn = Boolean(msg.on);
        drawEmbedOverlay();
      } else if (msg.type === "p2l_embed_whip" && player) {
        const dx = Math.max(-45, Math.min(45, Number(msg.dx) || 0));
        embedWhipVx = Math.max(-780, Math.min(780, embedWhipVx + dx * 28.0));
        if (embedMode === "bust" && Math.abs(dx) > 3.5) {
          api.triggerJellyBounce(Math.min(0.95, 0.35 + Math.abs(dx) * 0.03), dx > 0 ? 0.5 : -0.5);
        }
      } else if (msg.type === "p2l_embed_tap" && player) {
        const rx = Number(msg.rx ?? 0.5), ry = Number(msg.ry ?? 0.5);
        if (embedMode === "bust") {
          api.triggerJellyBounce(0.95, (rx - 0.5) * 1.2);
        } else if (embedMode === "hair" || embedMode === "acc") {
          embedWhipVx += (rx < 0.5 ? 1 : -1) * 460;
        } else {
          if (ry < 0.44) api.triggerGesture("pat", 1.8, rx);
          else api.triggerGesture("tap", 1.5, rx);
        }
      } else if (msg.type === "p2l_embed_pause") {
        embedPaused = Boolean(msg.paused);
        api.setEmbedPaused(embedPaused);
      }
    });
    applyEmbedMode(embedMode, qs.get("style") || "jelly");
    try { window.parent.postMessage({ type: "p2l_embed_ready", charId: api.getCurrentId() }, "*"); } catch (_) {}
  }
}
