export function mountDebugOverlay(api) {
  const { IS_EMBED, qs } = api;
  let embedOverlayOn = (IS_EMBED && qs.get("overlay") !== "0") || qs.get("debug") === "1";
  let axesOn = qs.get("axes") === "1";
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
    if ((!embedOverlayOn && !axesOn) || !player || !player.isK2D || !player.k2d) return;
    const k2d = player.k2d;
    const sk = k2d.getSkeletonOverlay ? k2d.getSkeletonOverlay() : null;
    if (!sk) return;

    const cr = player.canvas.getBoundingClientRect();
    const aspect = Math.max(0.1, cr.width / Math.max(1, cr.height));
    const halfY = k2d.VIEW.half, halfX = halfY * aspect;
    const toK2D = (mx, my) => [
      cr.left + ((mx - k2d.VIEW.cx) / (2 * halfX) + 0.5) * cr.width,
      cr.top + ((my - k2d.VIEW.cy) / (2 * halfY) + 0.5) * cr.height,
    ];

    if (embedOverlayOn && showsMode("hair")) {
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
      if (topRoot) drawOvLabel(topRoot[0] + 10, topRoot[1] - 8, ovT("发根固定 · 4 节行波链", "Pinned roots · 4-node S-wave"));
    }

    if (embedOverlayOn && (showsMode("body") || (showsMode("hair") && embedMode === "all"))) {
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
          octx.arc(pt[0], pt[1], i === 0 ? 5.0 : (i === 2 ? 3.4 : 4.0), 0, Math.PI * 2);
          octx.fillStyle = i === 0 ? "#f2efe7" : (i === 2 ? "#bae6fd" : "#78c8ff"); octx.fill();
          octx.strokeStyle = "#2a6f99"; octx.lineWidth = 1.2; octx.stroke();
        });
        octx.restore();
        if (!armLabel || pts[1][0] > armLabel[0]) armLabel = pts[1];
      }
      if (armLabel) drawOvLabel(armLabel[0] + 10, armLabel[1] + 4, ovT("手臂三段链（肩·肘·腕）", "3-Stage Arm Chain"), "#78c8ff");
    }

    if (embedOverlayOn && showsMode("body")) {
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
      drawOvLabel(pChin[0] + 14, pChin[1] + 5, ovT("颈椎联动（3D 球颅枢轴）", "Cervical neck · 3D spherical pivot"), "#6ee7c8");
    }

    if (embedOverlayOn && showsMode("bust") && sk.bustOverlay) {
      const [pCL, pCR] = sk.bustOverlay.clavicle.map((p) => toK2D(...p));
      const trace = (pts, width, color) => {
        octx.beginPath();
        pts.forEach((pt, i) => (i ? octx.lineTo(...pt) : octx.moveTo(...pt)));
        octx.lineWidth = width + 2; octx.strokeStyle = "rgba(13,14,19,.5)"; octx.stroke();
        octx.lineWidth = width; octx.strokeStyle = color; octx.stroke();
      };
      octx.save();
      octx.lineCap = octx.lineJoin = "round";
      octx.setLineDash([5, 4]);
      trace([pCL, pCR], 1.6, "rgba(143,224,168,.92)");
      octx.setLineDash([]);
      let wire;
      for (const cup of sk.bustOverlay.cups) {
        const rim = cup.rim.map((p) => toK2D(...p));
        trace(rim, 0.8, "rgba(255,214,122,.7)");
        trace(rim.slice(0, 13), 2.2, "#ffd67a");
        octx.beginPath(); octx.arc(...toK2D(...cup.center), 3, 0, Math.PI * 2); octx.fillStyle = "#ff5c7c"; octx.fill();
        wire = rim[0];
      }
      octx.restore();
      drawOvLabel(pCL[0], pCL[1] - 8, ovT("锁骨 0 位移锚定线", "Clavicle zero-drift anchor"), "#8fe0a8");
      drawOvLabel(wire[0] + 8, wire[1], ovT("双杯钢圈 · 弹簧位移", "Cup underwires · spring offset"), "#ffd67a");
    }

    if (embedOverlayOn && showsMode("acc")) {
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

    if ((axesOn || embedOverlayOn) && sk.safeEnv && sk.headRig) {
      const se = sk.safeEnv, hr = sk.headRig, d2r = Math.PI / 180;
      const bY = Number(se.baseYawDeg || 0), bP = Number(se.basePitchDeg || 0), rR = Number(se.restRollDeg || 0);
      const dY = Number(se.liveYaw || 0), dP = Number(se.livePitch || 0);
      const [cx, cy] = toK2D(hr.center[0], hr.center[1]);
      const pTop = toK2D(hr.crown[0], hr.crown[1]), pBot = toK2D(hr.chin[0], hr.chin[1]);
      const fLen = Math.max(36, Math.min(140, Math.hypot(pBot[0] - pTop[0], pBot[1] - pTop[1]) * 0.52));
      const a = -rR * d2r, ca = Math.cos(a), sa = Math.sin(a), vLen = fLen * 1.35;
      const arrow = (x1, y1, col, lw, dash = []) => {
        octx.strokeStyle = col; octx.fillStyle = col; octx.lineWidth = lw; octx.setLineDash(dash);
        octx.beginPath(); octx.moveTo(cx, cy); octx.lineTo(x1, y1); octx.stroke(); octx.setLineDash([]);
        const len = Math.hypot(x1 - cx, y1 - cy);
        if (len > 4) {
          const ux = (x1 - cx) / len, uy = (y1 - cy) / len, hs = 6.5;
          octx.beginPath(); octx.moveTo(x1, y1);
          octx.lineTo(x1 - ux * hs - uy * hs * 0.55, y1 - uy * hs + ux * hs * 0.55);
          octx.lineTo(x1 - ux * hs + uy * hs * 0.55, y1 - uy * hs - ux * hs * 0.55);
          octx.closePath(); octx.fill();
        }
      };
      octx.save();
      octx.strokeStyle = "rgba(245,158,11,.78)"; octx.lineWidth = 1.4; octx.setLineDash([5, 4]);
      octx.beginPath();
      octx.moveTo(cx - sa * fLen * 1.15, cy + ca * fLen * 1.15); octx.lineTo(cx + sa * fLen * 1.15, cy - ca * fLen * 1.15);
      octx.moveTo(cx - ca * fLen * 0.85, cy - sa * fLen * 0.85); octx.lineTo(cx + ca * fLen * 0.85, cy + sa * fLen * 0.85);
      octx.stroke();
      arrow(cx + Math.sin(bY * d2r) * vLen, cy - Math.sin(bP * d2r) * vLen, "rgba(245,158,11,.92)", 2, [4, 3]);
      arrow(cx + Math.sin((bY + dY) * d2r) * vLen, cy - Math.sin((bP + dP) * d2r) * vLen, "rgba(56,189,248,.96)", 2.3);
      octx.beginPath(); octx.arc(cx, cy, 3.2, 0, Math.PI * 2); octx.fillStyle = "#f59e0b"; octx.fill();

      const rw = 188, rh = 192, ry = 62;
      const advEl = document.getElementById("adv-panel");
      const advRect = advEl?.classList.contains("open") ? advEl.getBoundingClientRect() : null;
      const shiftR = advRect && advRect.width > 0 && advRect.left > cw * 0.45 ? (cw - advRect.left + 12) : 14;
      const rx = Math.max(10, cw - rw - shiftR);
      const yMin = Number(se.yawMin ?? se.cardinalDeg?.left ?? -16), yMax = Number(se.yawMax ?? se.cardinalDeg?.right ?? 16);
      const pMin = Number(se.pitchMin ?? se.cardinalDeg?.down ?? -14), pMax = Number(se.pitchMax ?? se.cardinalDeg?.up ?? 12);
      const cp = Math.max(2, Math.min(8, Number(se.cornerPower || 2)));
      const pCx = rx + rw * 0.5, pCy = ry + 78, rad = 58;
      const maxDeg = Math.max(32, Math.abs(bY) + Math.max(-yMin, yMax) + 4, Math.abs(bP) + Math.max(-pMin, pMax) + 4);
      const pt = (yaw, pitch) => [pCx + (yaw / maxDeg) * rad, pCy - (pitch / maxDeg) * rad];
      octx.fillStyle = "rgba(13,16,23,.80)"; octx.strokeStyle = "rgba(255,255,255,.14)"; octx.lineWidth = 1;
      octx.beginPath(); octx.roundRect(rx, ry, rw, rh, 10); octx.fill(); octx.stroke();
      octx.fillStyle = "#e2e8f0"; octx.font = '600 10.5px "PingFang SC","Microsoft YaHei UI",sans-serif';
      octx.fillText(ovT("默认角度 · 安全椭圆雷达", "Rest Axes · Safe Cone"), rx + 10, ry + 15);
      octx.strokeStyle = "rgba(148,163,184,.30)"; octx.setLineDash([3, 3]);
      octx.beginPath(); octx.moveTo(pCx - rad, pCy); octx.lineTo(pCx + rad, pCy); octx.moveTo(pCx, pCy - rad); octx.lineTo(pCx, pCy + rad); octx.stroke();
      octx.setLineDash([]);
      octx.beginPath();
      for (let i = 0; i <= 72; i++) {
        const th = (i / 72) * Math.PI * 2, c = Math.cos(th), s = Math.sin(th);
        const sc = cp > 2.01 ? 1 / Math.pow(Math.pow(Math.abs(c), cp) + Math.pow(Math.abs(s), cp), 1 / cp) : 1;
        const ly = c * sc * (c < 0 ? -yMin : yMax), lp = s * sc * (s < 0 ? -pMin : pMax);
        const [px, py] = pt(bY + ly * ca + lp * sa, bP - ly * sa + lp * ca);
        i ? octx.lineTo(px, py) : octx.moveTo(px, py);
      }
      octx.closePath(); octx.fillStyle = "rgba(56,189,248,.10)"; octx.fill();
      octx.strokeStyle = "rgba(56,189,248,.78)"; octx.lineWidth = 1.5; octx.stroke();
      const [ax, ay] = pt(bY, bP), [lx, ly2] = pt(bY + dY, bP + dP);
      octx.strokeStyle = "rgba(56,189,248,.55)"; octx.lineWidth = 1.2;
      octx.beginPath(); octx.moveTo(ax, ay); octx.lineTo(lx, ly2); octx.stroke();
      octx.beginPath(); octx.arc(ax, ay, 3.6, 0, Math.PI * 2); octx.fillStyle = "#f59e0b"; octx.fill();
      octx.beginPath(); octx.arc(lx, ly2, 4.2, 0, Math.PI * 2); octx.fillStyle = "#38bdf8"; octx.fill();
      octx.strokeStyle = "#0b1120"; octx.lineWidth = 1.2; octx.stroke();
      const fmt = v => (v >= 0 ? "+" : "") + v.toFixed(1) + "°";
      const tag = cp > 2.01 ? `p=${cp.toFixed(1)}` : ovT("椭圆", "Cone");
      octx.font = '600 10px "PingFang SC","Microsoft YaHei UI",monospace';
      octx.fillStyle = "#fbbf24";
      octx.fillText(ovT(`默认 Y${fmt(bY)} P${fmt(bP)} R${fmt(rR)}`, `Rest Y${fmt(bY)} P${fmt(bP)} R${fmt(rR)}`), rx + 10, ry + 158);
      octx.fillStyle = "#38bdf8";
      octx.fillText(ovT(`当前 ΔY${fmt(dY)} ΔP${fmt(dP)} (${tag})`, `Live ΔY${fmt(dY)} ΔP${fmt(dP)} (${tag})`), rx + 10, ry + 176);
      octx.restore();
    } else if (embedOverlayOn && sk.safeEnv && sk.safeEnv.cardinalDeg) {
      const cd = sk.safeEnv.cardinalDeg;
      const yMin = Math.round(cd.left ?? -16), yMax = Math.round(cd.right ?? 16);
      const pMin = Math.round(cd.down ?? -14), pMax = Math.round(cd.up ?? 12);
      drawOvLabel(
        10, ch - 68,
        ovT(`安全包络 Yaw [${yMin}°, +${yMax}°] Pitch [${pMin}°, +${pMax}°]`, `Safe envelope Yaw [${yMin}°, +${yMax}°] Pitch [${pMin}°, +${pMax}°]`),
        "#a8d5ba"
      );
    }
  };

  let embedWhipX = 0, embedWhipVx = 0, embedPerspT = 0, embedPaused = false;
  const applyEmbedMode = (m, st) => {
    embedMode = m || "hair";
    api.setEmbedMode(embedMode);
    if (st === "jelly" || st === "elegant") api.setPhysicsStyle(st);
    api.setTalking(embedMode === "chin");
    const player = api.getPlayer();
    if (player) {
      const cur = api.getCurrentEntry();
      if (embedMode === "chin") {
        api.setBaseUserZoom(1.85);
        player.view.zoom = 1.85;
        player.view.x = 0;
        player.view.y = 240;
      } else {
        const z = cur?.zoom ?? 1.12;
        api.setBaseUserZoom(z);
        player.view.zoom = z;
        player.view.x = 0;
        player.view.y = cur?.offsetY ?? 44;
      }
      embedWhipX = 0; embedWhipVx = 0;
      api.syncDragAnchor();
    }
    if (embedMode !== "persp") api.resetPointer();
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

  api.setAfterDrawHook(() => {
    if (!embedOverlayOn && !axesOn) {
      if (ovCanvas.width) { ovCanvas.width = 0; ovCanvas.height = 0; }
      return;
    }
    drawEmbedOverlay();
  });

  const dbgBtn = document.getElementById("btn-debug-rig");
  const syncDbgBtn = () => { if (dbgBtn) dbgBtn.classList.toggle("active", embedOverlayOn); };
  window.__debugRig = {
    get: () => embedOverlayOn,
    set: (v) => {
      embedOverlayOn = Boolean(v);
      syncDbgBtn();
      drawEmbedOverlay();
    },
  };
  window.__debugAxes = {
    get: () => axesOn,
    set: (v) => {
      axesOn = Boolean(v);
      drawEmbedOverlay();
    },
  };
  syncDbgBtn();
  if (dbgBtn) dbgBtn.onclick = () => window.__debugRig.set(!embedOverlayOn);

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
      } else if (msg.type === "p2l_embed_relight" && window.__relight) {
        if (typeof msg.mood === "string") window.__relight.setMood(msg.mood);
        if (typeof msg.lantern === "boolean") window.__relight.setLantern(msg.lantern);
      } else if (msg.type === "p2l_embed_voice" && api.controlVoice) {
        api.controlVoice(msg.lang);
      } else if (msg.type === "p2l_embed_whip" && player) {
        const dx = Math.max(-45, Math.min(45, Number(msg.dx) || 0));
        embedWhipVx = Math.max(-780, Math.min(780, embedWhipVx + dx * 28.0));
      } else if (msg.type === "p2l_embed_tap" && player) {
        const rx = Number(msg.rx ?? 0.5), ry = Number(msg.ry ?? 0.5);
        if (embedMode === "hair" || embedMode === "acc") {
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
