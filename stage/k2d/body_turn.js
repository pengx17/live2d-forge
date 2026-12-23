const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const sstep = (a, b, v) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

function stepOsc(s, target, omega, zeta, dt) {
  const h = Math.min(dt, 0.05);
  if (!(h > 0)) return s.x;
  const n = h > 0.012 ? 2 : 1, d = h / n;
  for (let i = 0; i < n; i++) {
    s.v += (omega * omega * (target - s.x) - 2 * zeta * omega * s.v) * d;
    s.x += s.v * d;
  }
  return s.x;
}

export function createBodyTurn(rig) {
  const { rest, S, U, order } = rig;
  const chest = rest.get('chest') ?? rest.get('pelvis') ?? order[0];
  const pelvis = rest.get('pelvis') ?? chest;
  const neck = rest.get('neck') ?? chest;
  const shL = rest.get('shoulder_L'), shR = rest.get('shoulder_R');
  const cx = chest.p[0], cy = chest.p[1];
  const dotS = (x, y) => (x - cx) * S[0] + (y - cy) * S[1];
  const dotU = (x, y) => (x - cx) * U[0] + (y - cy) * U[1];
  const neckH = Math.max(24, dotU(neck.p[0], neck.p[1]));
  const waistH = Math.min(-32, dotU(pelvis.p[0], pelvis.p[1]));
  const torsoSpan = Math.max(48, neckH - waistH);
  const shHalf = shL && shR
    ? Math.max(24, 0.5 * Math.abs(dotS(shR.p[0], shR.p[1]) - dotS(shL.p[0], shL.p[1])))
    : 0.42 * torsoSpan;
  const cylR = Math.max(28, shHalf * 1.12);

  const st = {
    turn: 0, pitch: 0, breath: 0, gain: 0, prevTurn: 0, prevPitch: 0,
    lagX: { x: 0, v: 0 }, lagY: { x: 0, v: 0 },
  };

  function reset() {
    st.turn = st.pitch = st.breath = st.gain = st.prevTurn = st.prevPitch = 0;
    st.lagX.x = st.lagX.v = st.lagY.x = st.lagY.v = 0;
  }

  function step(dt, { turn = 0, pitch = 0, breath = 0, gain = 1 } = {}) {
    const g = clamp(Number.isFinite(gain) ? gain : 1, 0, 1.2);
    const tx = clamp(Number.isFinite(turn) ? turn : 0, -1, 1) * g;
    const ty = clamp(Number.isFinite(pitch) ? pitch : 0, -1, 1) * g;
    const br = clamp(Number.isFinite(breath) ? breath : 0, -1, 1) * g;
    if (g <= 0.001) {
      reset();
      return st;
    }
    const h = clamp(Number.isFinite(dt) ? dt : 0, 0, 0.05);
    if (h > 1e-4) {
      const vt = clamp((tx - st.prevTurn) / h, -6, 6);
      const vp = clamp((ty - st.prevPitch) / h, -6, 6);
      stepOsc(st.lagX, clamp(-vt * 0.14, -0.45, 0.45), 7.5, 0.85, h);
      stepOsc(st.lagY, clamp(-vp * 0.12, -0.35, 0.35), 7.5, 0.85, h);
    }
    st.prevTurn = st.turn = tx;
    st.prevPitch = st.pitch = ty;
    st.breath = br;
    st.gain = g;
    return st;
  }

  function evalLocal(xRest, yRest, out) {
    const tx = st.turn, ty = st.pitch, br = st.breath, lx = st.lagX.x, ly = st.lagY.x;
    if (Math.abs(tx) + Math.abs(ty) + Math.abs(br) + Math.abs(lx) + Math.abs(ly) < 1e-6) {
      out[0] = 0; out[1] = 0;
      return;
    }
    const xRel = dotS(xRest, yRest), h = dotU(xRest, yRest);
    const tY = (h - waistH) / torsoSpan;
    const waistFade = sstep(-0.78, 0.14, tY);
    const neckLock = 1 - sstep(0.90, 1.06, tY);
    const vEnv = waistFade * neckLock;
    if (vEnv < 1e-5) { out[0] = 0; out[1] = 0; return; }

    const u = xRel / cylR, au = Math.abs(u);
    const gauss = Math.exp(-0.5 * (u / 0.52) ** 2);
    const edgeFade = 1 - sstep(0.95, 1.85, au);
    const arcProfile = 0.12 * edgeFade + 0.88 * gauss;
    const chestBell = Math.exp(-(((tY - 0.58) / 0.44) ** 2));
    const freeCloth = sstep(0.10, 0.38, tY) * (1 - sstep(0.68, 0.88, tY)) * Math.exp(-0.5 * (u / 0.64) ** 2);
    const shBand = sstep(0.20, 0.72, tY) * (1 - sstep(1.06, 1.28, tY));

    const perspW = 1 - sstep(1.15, 2.10, au);
    const dxArc = 0.125 * cylR * tx * arcProfile;
    const dxPersp = (-0.068 * tx * tx - 0.048 * tx * Math.tanh(u)) * xRel * perspW;
    const dxBreath = 0.014 * br * xRel * chestBell * (1 - sstep(1.05, 1.75, au));
    const duS = (dxArc + dxPersp + dxBreath) * vEnv + 0.026 * cylR * lx * freeCloth;

    const dySh = -0.044 * cylR * tx * Math.tanh(xRel / shHalf) * shBand;
    const dyPitch = (0.056 * cylR * ty * (0.45 + 0.55 * gauss) + 0.016 * cylR * br * chestBell) * vEnv;
    const duU = dySh + dyPitch + 0.020 * cylR * ly * freeCloth;

    out[0] = duS;
    out[1] = duU;
  }

  const tmp = [0, 0];
  function applyMesh(pos, registered, state, mask) {
    if (Math.abs(st.turn) + Math.abs(st.pitch) + Math.abs(st.breath) + Math.abs(st.lagX.x) + Math.abs(st.lagY.x) < 1e-6) return;
    const liveChest = state.bones.get('chest') ?? state.bones.get('pelvis') ?? state.bones.values().next().value;
    const ca = Math.cos(liveChest.angle), sa = Math.sin(liveChest.angle);
    const sx = S[0] * ca - S[1] * sa, sy = S[0] * sa + S[1] * ca;
    const ux = U[0] * ca - U[1] * sa, uy = U[0] * sa + U[1] * ca;
    for (let k = 0, n = pos.length >>> 1; k < n; k++) {
      const m = mask ? mask[k] : 1;
      if (m <= 1e-4) continue;
      evalLocal(registered[2 * k], registered[2 * k + 1], tmp);
      const ds = tmp[0] * m, du = tmp[1] * m;
      pos[2 * k] += ds * sx + du * ux;
      pos[2 * k + 1] += ds * sy + du * uy;
    }
  }

  function makeMask(weights, palette, contacts) {
    const anchored = new Set((contacts || []).filter(c => c.link !== order[0].id).map(c => c.link));
    const n = weights.length >>> 3;
    const mask = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      let locked = 0;
      for (let j = 8 * k; j < 8 * k + 4; j++) {
        const id = palette[weights[j]];
        if (anchored.has(id) || /^(foot|sole)_/.test(id)) locked += weights[j + 4];
      }
      mask[k] = Math.max(0, 1 - locked / 255);
    }
    return mask;
  }

  return { cylR, shHalf, torsoSpan, neckH, waistH, step, evalLocal, applyMesh, makeMask, reset, get state() { return st; } };
}
