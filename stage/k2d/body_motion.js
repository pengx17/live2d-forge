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
    const tip = b.chain.tip, hand = (byParent.get(tip.id) || []).find(c => !c.chain && !c.tip);
    chains.push({
      side, shoulderId: root.id, elbowId: b.id, wristId: tip.id, handId: hand?.id || null,
      roomFlex: clamp((2.35 - (b.chain.phi ?? 0.35)) / 1.4, 0.25, 1),
      sh: { x: 0, v: 0 }, el: { x: 0, v: 0 },
    });
  }
  return chains.sort((a, b) => a.side - b.side);
}

export function createBodyMotion(rig) {
  const arms = discoverArmChains(rig);
  const st = { breathLag: { x: 0, v: 0 }, voiceEnv: { x: 0, v: 0 }, w: { x: 0, v: 0 }, lean: { x: 0, v: 0 } };
  const reset = () => {
    for (const s of Object.values(st)) s.x = s.v = 0;
    for (const a of arms) a.sh.x = a.sh.v = a.el.x = a.el.v = 0;
  };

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

    const t = (timeMs || 0) * 0.001, idleSway = ctx.idle !== false ? Math.sin(t * 0.55) : 0;
    const yawN = clamp((ctx.yaw || 0) / 20, -1, 1), pitchN = clamp((ctx.pitch || 0) / 14, -1, 1), rollN = clamp((ctx.roll || 0) / 16, -1, 1);
    const ld = ctx.limbDrive || {}, act = ctx.act;
    const brLag = stepSpring(st.breathLag, clamp(Number.isFinite(ctx.breath) ? ctx.breath : 0, -1, 1), 3.6, 0.98, h);
    const rawVoice = clamp((ctx.speaking ? 0.35 : 0) + (ctx.mouthOpen || 0) * 0.75 + (ld.voiceAmp || 0) * 0.55, 0, 1);
    const voiceEnv = stepSpring(st.voiceEnv, rawVoice, rawVoice > st.voiceEnv.x ? 6.5 : 3.8, 0.96, h);

    const beat = act?.activeBeat, rx = act?.activeReaction;
    const patW = clamp((ld.patW || 0) + (rx === 'pat' ? 0.85 : 0), 0, 1);
    const cheekW = rx === 'cheek' ? 1 : 0;
    const shW = clamp((ld.tapW || 0) + (rx === 'shoulder' ? 0.9 : 0), 0, 1);
    const tapSide = ld.tapSide || (act?.yaw ? Math.sign(act.yaw) : 1) || 1;
    const tiltCue = beat === 'curious_tilt' ? clamp((act?.roll || 0) / 6, -1, 1) : 0;
    const sighCue = beat === 'serene_sigh' ? clamp(-(act?.pitch || 0) / 4.5, -1, 1) : 0;

    const react = (shW * 0.38 - cheekW * 0.45) * tapSide;
    const w = stepSpring(st.w, clamp((ctx.idleWave ?? idleSway) * 0.24 + yawN * 0.68 + rollN * 0.22 + tiltCue * 0.38 + react, -1.35, 1.35), 3.8, 0.98, h);
    const lean = stepSpring(st.lean, ld.leanOn !== false ? clamp(idleSway * 0.010 + yawN * 0.034 + rollN * 0.022 + pitchN * 0.010 + tiltCue * 0.026 + react * 0.065 + voiceEnv * 0.008 * brLag, -0.072, 0.072) : 0, 4.2, 0.98, h);

    for (const a of arms) {
      const s = a.side, asym = s > 0 ? 1 : 0.88, sideHit = s * tapSide > 0 ? 1 : 0.22;
      const brIn = clamp(Number.isFinite(ctx.breath) ? ctx.breath : 0, -1, 1);
      const outSh = clamp((0.016 * brIn + 0.010 * sighCue + 0.010 * rawVoice) * asym + s * (tiltCue - yawN) * 0.014 - 0.026 * patW - (0.032 * cheekW + 0.018 * shW) * sideHit, -0.055, 0.032);
      const elTgt = ((0.014 * Math.max(0, brIn) + 0.012 * Math.max(0, sighCue) + 0.022 * rawVoice) * asym + 0.016 * Math.abs(yawN) + 0.026 * patW + (0.030 * cheekW + 0.032 * shW) * sideHit) * a.roomFlex;
      armRad[a.shoulderId] = stepSpring(a.sh, clamp(-s * outSh + lean * 0.10, -0.06, 0.06), 3.6, 1.0, h) * gain;
      armRad[a.elbowId] = stepSpring(a.el, clamp(elTgt, 0, 0.052 * a.roomFlex), 3.8, 1.0, h) * gain;
      armRad[a.wristId] = 0;
      if (a.handId) armRad[a.handId] = 0;
    }

    return { w: w * gain, lean: lean * gain, armRad };
  }

  return { arms, step, reset };
}
