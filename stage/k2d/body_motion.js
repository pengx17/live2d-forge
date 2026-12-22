const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

function stepSpring(s, target, omega, zeta, dt) {
  const h = Math.min(dt, 0.05);
  if (!(h > 0)) return s.x;
  const n = h > 0.012 ? 2 : 1, d = h / n;
  for (let i = 0; i < n; i++) {
    s.v += (omega * omega * (target - s.x) - 2 * zeta * omega * s.v) * d;
    s.x += s.v * d;
  }
  return s.x;
}

function discoverArmChains(rig) {
  const { order, rest, S } = rig, chest = rest.get('chest') ?? rest.get('pelvis') ?? order[0];
  const byParent = new Map();
  for (const b of order) if (b.parent) (byParent.get(b.parent) ?? byParent.set(b.parent, []).get(b.parent)).push(b);
  const chains = [];
  for (const b of order) {
    if (!b.chain) continue;
    const root = rest.get(b.parent);
    if (!root || root.chain || root.tip || root.id.replace(/_[LR]$/, '') !== 'shoulder') continue;
    const proj = (root.p[0] - chest.p[0]) * S[0] + (root.p[1] - chest.p[1]) * S[1];
    const side = Math.abs(proj) > 1e-4 ? (proj > 0 ? 1 : -1) : (root.id.endsWith('_R') ? 1 : -1);
    const phi = b.chain.phi ?? 0.35, tip = b.chain.tip;
    const hand = (byParent.get(tip.id) || []).find(c => !c.chain && !c.tip) || null;
    chains.push({
      side, shoulderId: root.id, elbowId: b.id, wristId: tip.id, handId: hand?.id || null,
      roomFlex: clamp((2.35 - phi) / 1.4, 0.18, 1), roomExt: clamp((phi - 0.12) / 0.55, 0.18, 1),
      sh: { x: 0, v: 0 }, el: { x: 0, v: 0 }, wr: { x: 0, v: 0 }, hd: { x: 0, v: 0 },
    });
  }
  return chains.sort((a, b) => a.side - b.side);
}

export function createBodyMotion(rig) {
  const arms = discoverArmChains(rig);
  const st = { breathLag: { x: 0, v: 0 }, voiceEnv: { x: 0, v: 0 }, w: { x: 0, v: 0 }, lean: { x: 0, v: 0 }, talkPhase: 0 };

  function reset() {
    for (const k of ['breathLag', 'voiceEnv', 'w', 'lean']) st[k].x = st[k].v = 0;
    st.talkPhase = 0;
    for (const a of arms) a.sh.x = a.sh.v = a.el.x = a.el.v = a.wr.x = a.wr.v = a.hd.x = a.hd.v = 0;
  }

  function step(dt, timeMs, ctx = {}) {
    const h = clamp(Number.isFinite(dt) ? dt : 0, 0, 0.05);
    const gain = (ctx.userBody ?? 1) > 0.01 && ctx.secondary !== false ? clamp(ctx.userBody ?? 1, 0, 1.2) : 0;
    const armRad = {};
    if (gain <= 0) {
      for (const a of arms) {
        armRad[a.shoulderId] = armRad[a.elbowId] = armRad[a.wristId] = 0;
        if (a.handId) armRad[a.handId] = 0;
      }
      return { w: 0, lean: 0, armRad };
    }

    const t = (timeMs || 0) * 0.001, idleOn = ctx.idle !== false ? 1 : 0;
    const br = clamp(Number.isFinite(ctx.breath) ? ctx.breath : 0, -1, 1);
    const yawN = clamp((ctx.yaw || 0) / 30, -1, 1), pitchN = clamp((ctx.pitch || 0) / 25, -1, 1), rollN = clamp((ctx.roll || 0) / 25, -1, 1);
    const ld = ctx.limbDrive || {}, act = ctx.act || null;

    const brLag = stepSpring(st.breathLag, br, 4.6, 0.82, h);
    const rawVoice = clamp((ctx.speaking ? 0.44 : 0) + (ctx.mouthOpen || 0) * 0.95 + (ld.voiceAmp || 0) * 0.65, 0, 1);
    const voiceEnv = stepSpring(st.voiceEnv, rawVoice, rawVoice > st.voiceEnv.x ? 9.5 : 4.2, 0.85, h);
    st.talkPhase += h * (2.6 + 2.5 * voiceEnv);

    const beat = act?.activeBeat || 'calm', rx = act?.activeReaction || null;
    const patW = clamp((ld.patW || 0) + (rx === 'pat' ? 0.85 : 0), 0, 1);
    const cheekW = rx === 'cheek' ? 1 : 0;
    const shW = clamp((ld.tapW || 0) + (rx === 'shoulder' ? 0.9 : 0), 0, 1);
    const tapSide = ld.tapSide || (act?.yaw ? Math.sign(act.yaw) : 1) || 1;
    const tiltCue = beat === 'curious_tilt' ? clamp((act?.roll || 0) / 6, -1, 1) : 0;
    const sighCue = beat === 'serene_sigh' ? clamp(-(act?.pitch || 0) / 4.5, -1, 1) : 0;

    const idleSway = idleOn * (0.62 * Math.sin(t * 0.92) + 0.38 * Math.sin(t * 0.57 + 1.15));
    const wTarget = clamp(
      (ctx.idleWave !== undefined ? ctx.idleWave * 0.65 : idleSway * 0.88)
      + yawN * 1.15 + rollN * 0.34 + voiceEnv * 0.56 * Math.sin(st.talkPhase * 0.85)
      + tiltCue * 0.62 - cheekW * tapSide * 0.68 + shW * tapSide * 0.58,
      -1.85, 1.85
    );
    const w = stepSpring(st.w, wTarget, 4.4, 0.74, h);

    const leanTarget = (ld.leanOn !== false ? 1 : 0) * clamp(
      idleSway * 0.026 + yawN * 0.056 + rollN * 0.034 + pitchN * 0.018
      + tiltCue * 0.042 - cheekW * tapSide * 0.048 + shW * tapSide * 0.036 - patW * 0.022 * Math.sin(t * 2.2)
      + voiceEnv * 0.026 * Math.sin(st.talkPhase * 0.7 + 0.4),
      -0.105, 0.105
    );
    const lean = stepSpring(st.lean, leanTarget, 5.0, 0.76, h);

    for (const a of arms) {
      const s = a.side, asym = s > 0 ? 1.0 : 0.84, ph = s > 0 ? 0 : 0.62;
      const talkWave = Math.sin(st.talkPhase + ph), talkLift = 0.5 + 0.5 * Math.sin(st.talkPhase * 0.78 + ph * 1.4);
      const idleMicro = idleOn * (0.55 * Math.sin(t * 0.88 + ph) + 0.45 * Math.sin(t * 1.42 + ph * 2.1));
      const sameTap = shW * (s * tapSide > 0 ? 1 : 0.30), sameCheek = cheekW * (s * tapSide > 0 ? 1 : 0.25);

      // Keep outward shoulder abduction gentle (<= 0.048 rad) so open-front garments never gap at the axilla.
      const outSh = clamp(
        (0.026 * brLag + 0.016 * idleMicro + 0.020 * sighCue) * asym
        + (-s * yawN * 0.038 + 0.010 * Math.abs(yawN) + s * tiltCue * 0.032)
        + voiceEnv * (0.032 * talkLift + 0.022 * talkWave) * asym
        - 0.060 * patW - 0.082 * sameCheek - 0.026 * sameTap,
        -0.115, 0.048
      );
      const shAng = stepSpring(a.sh, clamp(-s * outSh + lean * 0.22, -0.12, 0.12), 6.2, 0.70, h);

      const elRaw = (0.095 * (brLag * 0.5 + 0.5) + 0.058 * idleMicro + 0.072 * Math.max(0, sighCue)) * asym
        + (s * yawN > 0 ? 0.165 : 0.055) * Math.abs(yawN) + Math.abs(tiltCue) * 0.135
        + voiceEnv * (0.265 * talkLift + 0.165 * Math.max(0, talkWave)) * asym
        + 0.22 * patW + 0.26 * sameCheek + 0.30 * sameTap + 0.28 * (-s * shAng);
      const elAng = stepSpring(a.el, clamp(elRaw * (elRaw >= 0 ? a.roomFlex : a.roomExt), -0.22 * a.roomExt, 0.42 * a.roomFlex), 7.4, 0.60, h);

      const wrTgt = clamp(
        s * (0.090 * idleMicro + 0.110 * brLag * 0.5 + 0.185 * voiceEnv * talkWave + 0.17 * sameTap - 0.12 * sameCheek)
        - yawN * 0.105 + 0.018 * a.el.v,
        -0.25, 0.25
      );
      const wrAng = stepSpring(a.wr, wrTgt, 8.6, 0.56, h);

      const hdTgt = clamp(
        -s * (0.105 * idleMicro + 0.095 * brLag + 0.24 * voiceEnv * Math.sin(st.talkPhase + ph - 0.45)
          + 0.21 * patW + 0.23 * sameCheek + 0.28 * sameTap + 0.14 * tiltCue)
        - 0.05 * a.sh.v,
        -0.32, 0.32
      );
      const hdAng = stepSpring(a.hd, hdTgt, 9.4, 0.54, h);

      armRad[a.shoulderId] = shAng * gain;
      armRad[a.elbowId] = elAng * gain;
      armRad[a.wristId] = wrAng * gain;
      if (a.handId) armRad[a.handId] = hdAng * gain;
    }

    return { w: w * gain, lean: lean * gain, armRad };
  }

  return { arms, step, reset };
}
