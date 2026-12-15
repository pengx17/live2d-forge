import { clamp, lerp, sstep, TAU, smoother } from './head3d_k2d.js?v=10.3.20';

// Narrative micro-expression director: replaces mechanical sine-wave idle with physiological breathing,
// natural micro-saccades + pupil focus pulse, periodic narrative beats, and zone-aware tactile reactions.
export function createActingDirector(opts = {}) {
  const enabled = opts.enabled !== false;
  let rngState = (opts.seed || 1337) >>> 0;
  function rand() {
    rngState = (rngState * 1664525 + 1013904223) >>> 0;
    return rngState / 4294967296;
  }
  const rnd = (a, b) => a + rand() * (b - a);

  let saccNextMs = 1350;
  let saccTargetX = 0;
  let saccTargetY = 0;
  let saccX = 0;
  let saccY = 0;
  let pupilPulse = 0;
  let pupilVel = 0;

  let beatNextMs = 3600;
  let beat = null;

  let reaction = null;

  const out = {
    yaw: 0,
    pitch: 0,
    roll: 0,
    gazeX: 0,
    gazeY: 0,
    irisSize: 0,
    eyeMul: 1,
    eyeSmile: 0,
    eyeTilt: 0,
    browY: 0,
    browAngle: 0,
    cheek: 0,
    mouthForm: 0,
    mouthOpen: 0,
    breath: 0,
    blinkTrig: false,
    activeBeat: 'calm',
    activeReaction: null,
  };

  // Physiological 4.2s breath wave: 32% smooth inhale -> 10% calm hold -> 46% relaxed exhale -> 12% quiet pause.
  function breathWave(u) {
    if (u < 0.32) return smoother(u / 0.32) * 2 - 1;
    if (u < 0.42) return 1 - 0.04 * ((u - 0.32) / 0.10);
    if (u < 0.88) return lerp(0.96, -1.0, smoother((u - 0.42) / 0.46));
    return -1.0;
  }

  function startBeat(timeMs, kind = null, externalDirector = false) {
    let pick = kind, mood = null;
    if (!pick) {
      const r = rand();
      if (externalDirector) {
        pick = r < 0.62 ? 'curious_tilt' : 'serene_sigh';
        // Reuse the beat draw so enabling painted lids never advances the motion RNG.
        if (opts.painted) {
          if (r < 0.08) mood = 'wink';
          else if (r < 0.30) mood = 'smile';
          else if (r > 0.86) mood = 'shy';
        }
      } else {
        pick = r < 0.50 ? 'curious_tilt' : (r < 0.85 ? 'serene_sigh' : 'glance_return');
      }
    }
    const dur = pick === 'curious_tilt' ? 3200 : pick === 'glance_return' ? 2800 : 3000;
    const side = rand() < 0.5 ? -1 : 1;
    beat = { kind: pick, mood, t0: timeMs, dur, side, blinked: false };
    beatNextMs = timeMs + dur + rnd(5200, 9200);
  }

  function triggerReaction(zone, timeMs, side = 1) {
    if (zone === 'pat') {
      reaction = { kind: 'pat', t0: timeMs, dur: 2200, side };
    } else if (zone === 'cheek') {
      reaction = { kind: 'cheek', t0: timeMs, dur: 2500, side: side || 1 };
    } else if (zone === 'shoulder') {
      reaction = { kind: 'shoulder', t0: timeMs, dur: 1700, side: side || 1 };
    } else if (zone === 'curious_tilt' || zone === 'glance_return' || zone === 'serene_sigh') {
      startBeat(timeMs, zone);
    }
  }

  function step(dt, timeMs, ctx = {}) {
    out.yaw = 0; out.pitch = 0; out.roll = 0;
    out.gazeX = 0; out.gazeY = 0; out.irisSize = 0;
    out.eyeMul = 1; out.eyeSmile = 0; out.eyeTilt = 0;
    out.browY = 0; out.browAngle = 0; out.cheek = 0;
    out.mouthForm = 0; out.mouthOpen = 0;
    out.blinkTrig = false;
    out.activeBeat = 'calm';
    out.mood = null;
    out.activeReaction = null;

    const phase = ((timeMs / 4200) % 1 + 1) % 1;
    const br = ctx.breath === undefined ? breathWave(phase) : Number(ctx.breath);
    out.breath = br;
    out.rebound = ctx.breath === undefined ? -Math.cos(2 * TAU * phase) : 0;
    if (!enabled) return out;

    const isIdle = ctx.idle !== false;
    const pointerActive = !!ctx.pointerActive;
    const speaking = !!ctx.speaking;
    const externalDirector = !!ctx.externalDirector;
    const h = Math.min(Math.max(dt || 1 / 60, 0), 0.05);

    if (isIdle && !speaking) {
      out.pitch += br * 0.95;
      out.browY += Math.max(0, br) * 0.04;
    }

    if (isIdle && timeMs >= saccNextMs) {
      if (externalDirector) {
        saccTargetX = 0;
        saccTargetY = 0;
      } else {
        const mag = pointerActive ? 0.06 : 0.10;
        saccTargetX = (rand() < 0.72 ? 0 : rnd(-mag, mag));
        saccTargetY = (rand() < 0.78 ? 0 : rnd(-mag * 0.45, mag * 0.45));
      }
      pupilVel += rnd(-0.35, 0.45);
      saccNextMs = timeMs + rnd(1800, 4000);
    }
    const kSacc = h > 1e-5 ? 1 - Math.exp(-h * 26) : 1;
    saccX += (saccTargetX - saccX) * kSacc;
    saccY += (saccTargetY - saccY) * kSacc;
    pupilVel += (-38 * pupilPulse - 7.5 * pupilVel) * h;
    pupilPulse = clamp(pupilPulse + pupilVel * h, -0.14, 0.14);

    if (!externalDirector) {
      out.gazeX += saccX;
      out.gazeY += saccY;
    }
    out.irisSize += pupilPulse;
    out.browY += clamp(-saccY * 0.22, -0.06, 0.08);

    if (isIdle && !speaking && !pointerActive && !beat && !reaction && timeMs >= beatNextMs) {
      startBeat(timeMs, null, externalDirector);
    }
    if (beat) {
      const u = (timeMs - beat.t0) / beat.dur;
      if (u >= 1) {
        beat = null;
      } else {
        out.activeBeat = beat.kind;
        out.mood = beat.mood;
        const env = Math.sin(Math.PI * clamp(u, 0, 1));
        const softEnv = Math.pow(env, 0.72);
        if (beat.kind === 'curious_tilt') {
          out.roll += beat.side * 5.2 * softEnv;
          out.yaw += beat.side * 3.2 * softEnv;
          out.pitch += 1.6 * softEnv;
          out.gazeX += -beat.side * 0.18 * softEnv;
          out.browY += 0.14 * softEnv;
          if (!beat.mood) out.eyeSmile += 0.16 * softEnv;
          out.mouthForm += 0.20 * softEnv;
          out.irisSize += 0.05 * softEnv;
        } else if (beat.kind === 'glance_return') {
          if (u < 0.48) {
            const gEnv = smoother(clamp(u / 0.20, 0, 1)) * (1 - smoother(clamp((u - 0.34) / 0.14, 0, 1)));
            out.yaw += beat.side * 4.2 * gEnv;
            out.pitch += -1.8 * gEnv;
            out.gazeX += beat.side * 0.22 * gEnv;
            out.gazeY += 0.08 * gEnv;
            out.browY += -0.05 * gEnv;
          } else {
            if (!beat.blinked) { beat.blinked = true; out.blinkTrig = true; }
            const rEnv = Math.sin(Math.PI * clamp((u - 0.48) / 0.52, 0, 1));
            out.pitch += 1.2 * rEnv;
            out.irisSize += 0.09 * rEnv;
            out.browY += 0.16 * rEnv;
            out.eyeSmile += 0.18 * rEnv;
            out.mouthForm += 0.20 * rEnv;
          }
        } else if (beat.kind === 'serene_sigh') {
          const inhale = smoother(clamp(u / 0.35, 0, 1));
          const exhale = smoother(clamp((u - 0.35) / 0.65, 0, 1));
          out.pitch += (2.8 * inhale - 4.4 * exhale) * (1 - 0.4 * exhale);
          if (!beat.mood) out.eyeMul = lerp(1.0, 0.84, Math.sin(Math.PI * clamp(u, 0, 1)));
          out.browY += 0.14 * inhale - 0.18 * exhale;
          out.mouthOpen += 0.10 * Math.sin(Math.PI * clamp((u - 0.32) / 0.42, 0, 1));
        }
      }
    }

    // 3. Zone-aware tactile reactions (override/layer cleanly on top).
    if (reaction) {
      const u = (timeMs - reaction.t0) / reaction.dur;
      if (u >= 1) {
        reaction = null;
      } else {
        out.activeReaction = reaction.kind;
        const atk = smoother(clamp(u / 0.16, 0, 1));
        const rel = 1 - smoother(clamp((u - 0.62) / 0.38, 0, 1));
        const env = atk * rel;
        if (reaction.kind === 'pat') {
          out.eyeSmile += 0.78 * env;
          out.eyeMul = lerp(out.eyeMul, 0.72, env);
          out.pitch += -4.5 * env;
          out.roll += reaction.side * 5.2 * env;
          out.mouthForm += 0.38 * env;
          out.cheek += 0.42 * env;
          out.browY += 0.12 * env;
        } else if (reaction.kind === 'cheek') {
          const avert = smoother(clamp(u / 0.18, 0, 1)) * (1 - smoother(clamp((u - 0.58) / 0.28, 0, 1)));
          const peek = smoother(clamp((u - 0.55) / 0.20, 0, 1)) * rel;
          out.cheek += 0.75 * env;
          out.yaw += -reaction.side * 10.5 * avert;
          out.roll += -reaction.side * 7.5 * env;
          out.gazeX += -reaction.side * 0.55 * avert + reaction.side * 0.28 * peek;
          out.gazeY += 0.16 * avert;
          out.eyeTilt += -0.25 * env;
          out.browY += 0.20 * avert;
          out.browAngle += -0.24 * env;
          out.mouthForm += -0.14 * avert + 0.18 * peek;
          out.irisSize += 0.08 * peek;
        } else if (reaction.kind === 'shoulder') {
          const pop = Math.sin(Math.PI * clamp(u / 0.45, 0, 1));
          out.yaw += reaction.side * 8.5 * env;
          out.pitch += 3.2 * pop;
          out.gazeX += reaction.side * 0.48 * env;
          out.browY += 0.28 * pop;
          out.irisSize += -0.10 * pop;
          out.mouthOpen += 0.16 * pop;
        }
      }
    }

    return out;
  }

  function reset() {
    rngState = (opts.seed || 1337) >>> 0;
    saccNextMs = 1350;
    saccTargetX = saccTargetY = saccX = saccY = 0;
    pupilPulse = pupilVel = 0;
    beatNextMs = 3600;
    beat = null;
    reaction = null;
  }

  return { step, triggerReaction, reset, getState: () => out };
}
