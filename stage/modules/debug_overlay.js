export function mountDebugOverlay(api) {
  const { IS_EMBED, qs } = api;
  let embedOverlayOn = (IS_EMBED && qs.get("overlay") !== "0") || qs.get("debug") === "1";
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
    if (!embedOverlayOn || !player || !player.isK2D || !player.k2d) return;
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
      if (topRoot) drawOvLabel(topRoot[0] + 10, topRoot[1] - 8, ovT("发根固定 · 4 节行波链", "Pinned roots · 4-node S-wave chains"));
    }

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
          octx.arc(pt[0], pt[1], i === 0 ? 5.0 : (i === 2 ? 3.4 : 4.0), 0, Math.PI * 2);
          octx.fillStyle = i === 0 ? "#f2efe7" : (i === 2 ? "#bae6fd" : "#78c8ff"); octx.fill();
          octx.strokeStyle = "#2a6f99"; octx.lineWidth = 1.2; octx.stroke();
        });
        octx.restore();
        if (!armLabel || pts[1][0] > armLabel[0]) armLabel = pts[1];
      }
      if (armLabel) drawOvLabel(armLabel[0] + 10, armLabel[1] + 4, ovT("手臂三段链（肩·肘·腕）", "3-Stage Arm Chain"), "#78c8ff");
      const wsList = sk.wideSleeves || [];
      let wsLabel = null;
      for (const ws of wsList) {
        const pts = ws.joints.map(([x, y]) => toK2D(x, y));
        octx.save();
        octx.strokeStyle = "rgba(94,234,212,.92)"; octx.lineWidth = 2.6; octx.setLineDash([6, 3]);
        octx.beginPath();
        pts.forEach((pt, i) => (i ? octx.lineTo(pt[0], pt[1]) : octx.moveTo(pt[0], pt[1])));
        octx.stroke();
        octx.setLineDash([]);
        pts.forEach((pt, i) => {
          octx.beginPath();
          octx.arc(pt[0], pt[1], i === 0 ? 4.6 : 3.6, 0, Math.PI * 2);
          octx.fillStyle = i === 0 ? "#f2efe7" : "#5eead4"; octx.fill();
          octx.strokeStyle = "#0f766e"; octx.lineWidth = 1.2; octx.stroke();
        });
        octx.restore();
        if (!wsLabel || pts[1][0] > wsLabel[0]) wsLabel = pts[1];
      }
      if (wsLabel) drawOvLabel(wsLabel[0] + 10, wsLabel[1] + 4, ovT("广袖垂坠链（胸襟锚定）", "Wide-sleeve drape chain"), "#5eead4");
    }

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
      drawOvLabel(pChin[0] + 14, pChin[1] + 5, ovT("颈椎联动（3D 球颅枢轴）", "Cervical neck · 3D spherical pivot"), "#6ee7c8");
    }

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

    if (sk.safeEnv && sk.safeEnv.cardinalDeg) {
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
    if (!embedOverlayOn) {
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
      if (!embedOverlayOn) drawEmbedOverlay();
    },
  };
  syncDbgBtn();
  if (dbgBtn) dbgBtn.onclick = () => window.__debugRig.set(!embedOverlayOn);
  if (api.onRigReady) api.onRigReady();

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
