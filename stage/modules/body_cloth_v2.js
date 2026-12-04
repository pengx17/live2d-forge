export function smoothstep01(x) {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

export function applyGroundedBodyV2(p, rig, sqRaw, bendRaw) {
  if (!rig || !p || !p.meshes) return;
  const sq = 0.024 * Math.tanh(sqRaw / 0.024);
  const bend = 0.028 * Math.tanh(bendRaw / 0.028);
  if (Math.abs(sq) < 1e-5 && Math.abs(bend) < 1e-5) return;

  const { cx, yBot, spanH } = rig;
  const invH = 1 / Math.max(1, spanH);
  const uPelvis = rig.uPelvis ?? 0.34;
  const uNeckLo = rig.uNeckLo ?? 0.64;
  const uNeckHi = rig.uNeckHi ?? 0.72;
  const torsoShare = 0.30;

  const dyHead = spanH * sq * 0.92;
  const dyTorso = dyHead * torsoShare;
  const dyNeckSpan = spanH * uNeckHi;
  const angHead = bend * Math.pow(uNeckHi, 1.35);
  const cN = Math.cos(angHead), sN = Math.sin(angHead);
  const yNeckPos = yBot - dyNeckSpan + dyHead;
  const pivX = cx - (yNeckPos - yBot) * sN;
  const pivY = yBot + (yNeckPos - yBot) * cN;

  for (let mi = 0; mi < p.meshes.length; mi++) {
    const verts = p.meshVertices(mi);
    for (let k = 0; k < verts.length; k += 2) {
      const x0 = verts[k];
      const y0 = verts[k + 1];
      const dyBot = yBot - y0;
      if (dyBot <= 0) continue;
      const u = Math.min(1.15, dyBot * invH);

      if (u >= uNeckHi) {
        const dxH = x0 - cx;
        const dyH = y0 - (yBot - dyNeckSpan);
        verts[k] = pivX + dxH * cN - dyH * sN;
        verts[k + 1] = pivY + dxH * sN + dyH * cN;
        continue;
      }

      let dy;
      if (u < uPelvis) {
        dy = dyTorso * smoothstep01(u / Math.max(0.05, uPelvis));
      } else if (u <= uNeckLo) {
        dy = dyTorso;
      } else {
        const tn = smoothstep01((u - uNeckLo) / Math.max(0.02, uNeckHi - uNeckLo));
        dy = dyTorso + (dyHead - dyTorso) * tn;
      }

      const x1 = x0;
      const y1 = y0 + dy;
      if (Math.abs(bend) > 1e-5) {
        const bendU = u < uPelvis * 0.25 ? 0 : Math.pow(u, 1.35);
        const ang = bend * bendU;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const ox = x1 - cx, oy = y1 - yBot;
        verts[k] = cx + ox * ca - oy * sa;
        verts[k + 1] = yBot + ox * sa + oy * ca;
      } else {
        verts[k] = x1;
        verts[k + 1] = y1;
      }
    }
  }
}

export function createSkirtWaveState() {
  return {
    midX: new Float64Array(5), midVx: new Float64Array(5),
    midY: new Float64Array(5), midVy: new Float64Array(5),
    hemX: new Float64Array(5), hemVx: new Float64Array(5),
    hemY: new Float64Array(5), hemVy: new Float64Array(5),
    flareMid: 0, vFlareMid: 0,
    flareHem: 0, vFlareHem: 0,
  };
}

export function stepSkirtWaveState(st, dt, env) {
  if (!(dt > 1e-9)) return;
  const nSub = Math.max(1, Math.ceil(dt * 120));
  const stepDt = dt / nSub;
  const isJelly = Boolean(env.isJelly);
  const vx = env.bodyVx || 0, vy = env.bodyVy || 0;
  const ax = env.bodyAx || 0, ay = env.bodyAy || 0;
  const tilt = env.tiltNorm || 0, wind = env.wind || 0, t = env.t || 0;

  const wMid = isJelly ? 6.4 : 6.2;
  const zMid = isJelly ? 0.42 : 0.62;
  const wHem = isJelly ? 4.4 : 4.6;
  const zHem = isJelly ? 0.34 : 0.56;
  const kCoup = 11.0;
  const eMid = Math.exp(-2 * zMid * wMid * stepDt);
  const eHem = Math.exp(-2 * zHem * wHem * stepDt);
  const limX = isJelly ? 2.5 : 1.9;
  const limY = isJelly ? 2.2 : 1.7;

  const vyFl = vy >= 0 ? vy : vy * 0.48;
  const flareTgt = Math.max(-0.8, Math.min(1.35, vyFl * 1.10 + ay * 0.16 + Math.abs(vx) * 0.32));

  for (let sub = 0; sub < nSub; sub++) {
    for (let i = 0; i < 5; i++) {
      const u = (i - 2) * 0.5;
      const rip = wind * 0.48 * Math.sin(t * 1.32 - i * 0.72 + 0.5);
      const tx = -vx * (0.95 + 0.24 * Math.abs(u)) - ax * 0.24 - tilt * 0.28 + rip;
      const ty = -vy * (0.92 + 0.22 * Math.abs(u)) - ay * 0.26 + Math.abs(rip) * 0.12;
      let cmx = 0, cmy = 0, chx = 0, chy = 0;
      if (i > 0) {
        cmx += st.midX[i - 1] - st.midX[i]; cmy += st.midY[i - 1] - st.midY[i];
        chx += st.hemX[i - 1] - st.hemX[i]; chy += st.hemY[i - 1] - st.hemY[i];
      }
      if (i < 4) {
        cmx += st.midX[i + 1] - st.midX[i]; cmy += st.midY[i + 1] - st.midY[i];
        chx += st.hemX[i + 1] - st.hemX[i]; chy += st.hemY[i + 1] - st.hemY[i];
      }
      st.midVx[i] = (st.midVx[i] + (wMid * wMid * (tx - st.midX[i]) + kCoup * cmx) * stepDt) * eMid;
      st.midVy[i] = (st.midVy[i] + (wMid * wMid * (ty - st.midY[i]) + kCoup * cmy) * stepDt) * eMid;
      st.hemVx[i] = (st.hemVx[i] + (wHem * wHem * (st.midX[i] * 1.28 - st.hemX[i]) + kCoup * 0.85 * chx) * stepDt) * eHem;
      st.hemVy[i] = (st.hemVy[i] + (wHem * wHem * (st.midY[i] * 1.22 - st.hemY[i]) + kCoup * 0.85 * chy) * stepDt) * eHem;
    }
    for (let i = 0; i < 5; i++) {
      st.midX[i] = Math.max(-limX, Math.min(limX, st.midX[i] + st.midVx[i] * stepDt));
      st.midY[i] = Math.max(-limY, Math.min(limY, st.midY[i] + st.midVy[i] * stepDt));
      st.hemX[i] = Math.max(-limX * 1.25, Math.min(limX * 1.25, st.hemX[i] + st.hemVx[i] * stepDt));
      st.hemY[i] = Math.max(-limY * 1.25, Math.min(limY * 1.25, st.hemY[i] + st.hemVy[i] * stepDt));
    }
    const eFm = Math.exp(-2 * zMid * wMid * stepDt);
    const eFh = Math.exp(-2 * zHem * wHem * stepDt);
    st.vFlareMid = (st.vFlareMid + wMid * wMid * (flareTgt - st.flareMid) * stepDt) * eFm;
    st.flareMid = Math.max(-1.4, Math.min(1.6, st.flareMid + st.vFlareMid * stepDt));
    st.vFlareHem = (st.vFlareHem + wHem * wHem * (st.flareMid * 1.22 - st.flareHem) * stepDt) * eFh;
    st.flareHem = Math.max(-1.6, Math.min(1.9, st.flareHem + st.vFlareHem * stepDt));
  }
}
