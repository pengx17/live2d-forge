import { stT } from "./stage_i18n.js?v=1";

const smoothstep01 = (x) => { const t = Math.max(0, Math.min(1, x)); return t * t * (3 - 2 * t); };
const VOWEL_PROTOS = [
  { k: "A", lnF1: Math.log(760), lnF2: Math.log(1260), s1: 0.24, s2: 0.28 },
  { k: "I", lnF1: Math.log(310), lnF2: Math.log(2320), s1: 0.24, s2: 0.24 },
  { k: "U", lnF1: Math.log(330), lnF2: Math.log(900),  s1: 0.24, s2: 0.26 },
  { k: "E", lnF1: Math.log(520), lnF2: Math.log(1960), s1: 0.24, s2: 0.26 },
  { k: "O", lnF1: Math.log(520), lnF2: Math.log(990),  s1: 0.24, s2: 0.26 },
];
function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

export function mountLiveVoice({ hasExpressionGuide, getPersonaConfig, triggerGesture, showSubtitle, stopSpeech, closeOtherSheets, damp }) {
  const liveDrawerEl = document.getElementById("live-drawer");
  const liveToggleBtn = document.getElementById("btn-live-toggle");
  const liveCloseBtn = document.getElementById("btn-live-close");
  const liveProviderEl = document.getElementById("live-provider");
  const liveModelRow = document.getElementById("live-model-row");
  const liveModelEl = document.getElementById("live-model");
  const liveVoiceRow = document.getElementById("live-voice-row");
  const liveVoiceEl = document.getElementById("live-voice");
  const liveKeyRow = document.getElementById("live-key-row");
  const liveKeyEl = document.getElementById("live-key");
  const liveMicChk = document.getElementById("chk-live-mic");
  const liveConnectBtn = document.getElementById("btn-live-connect");
  const liveDemoBtn = document.getElementById("btn-live-demo");
  const liveTextRow = document.getElementById("live-text-row");
  const liveTextInp = document.getElementById("live-text-inp");
  const liveSendBtn = document.getElementById("btn-live-send");
  const liveDotEl = document.getElementById("live-dot");
  const liveNoteEl = document.getElementById("live-state-note");
  const vBars = { A: document.getElementById("vb-A"), I: document.getElementById("vb-I"), U: document.getElementById("vb-U"), E: document.getElementById("vb-E"), O: document.getElementById("vb-O") };

  const liveState = {
    ctx: null, analyser: null, inputBus: null, freqBuf: null, timeBuf: null,
    connected: false, demoActive: false, provider: "gemini",
    pc: null, dc: null, ws: null, micStream: null, micProc: null,
    remoteAudioEl: null, remoteStreamNode: null, synthNodes: null, demoTimer: null,
    geminiPlayHead: 0, geminiSources: [], transcriptBuf: "", emotionCheekHold: 0, emotion: null, emotionTime: 0, emotionEvent: 0,
    lastOut: {
      active: false, speaking: false, rms: 0, f1Hz: 500, f2Hz: 1500,
      open: 0, vA: 0, vI: 0, vU: 0, vE: 0, vO: 0,
      funnel: 0, pucker: 0, jaw: 0, form: 0,
      nodY: 0, tiltZ: 0, bodyZ: 0, lean: 0, browY: 0, squint: 0, cheek: 0, presence: 0,
    },
    envFast: 0, envSlow: 0, f1Sm: 520, f2Sm: 1480,
  };

  function setLiveNote(msg) { if (liveNoteEl) liveNoteEl.textContent = msg; }
  function syncLiveUI() {
    const prov = liveProviderEl ? liveProviderEl.value : "gemini";
    const isMic = prov === "mic";
    const isOai = prov === "openai";
    if (liveDrawerEl) liveDrawerEl.dataset.prov = prov;
    if (liveModelRow) liveModelRow.style.display = isMic ? "none" : "flex";
    if (liveVoiceRow) liveVoiceRow.style.display = isOai ? "flex" : "none";
    if (liveKeyRow) liveKeyRow.style.display = isMic ? "none" : "flex";
    if (liveTextRow) liveTextRow.style.display = isMic ? "none" : "flex";
    if (liveModelEl && !liveState.connected) {
      if (isOai && /gemini/i.test(liveModelEl.value)) liveModelEl.value = "gpt-realtime";
      if (prov === "gemini" && !/gemini/i.test(liveModelEl.value)) liveModelEl.value = "models/gemini-4-live";
    }
    if (liveKeyEl && !isMic) {
      const saved = sessionStorage.getItem(`l2d_live_key_${prov}`) || "";
      if (saved && !liveKeyEl.value) liveKeyEl.value = saved;
    }
    const active = liveState.connected || liveState.demoActive;
    if (liveDotEl) liveDotEl.classList.toggle("on", active);
    if (liveToggleBtn) liveToggleBtn.classList.toggle("connected", active);
    if (liveConnectBtn) {
      liveConnectBtn.textContent = liveState.connected
        ? stT("断开连接", "Disconnect")
        : (isMic ? stT("开启麦克风口型", "Start Mic Lip-Sync") : stT("连接实时对话", "Connect Live Chat"));
      liveConnectBtn.classList.toggle("connected", liveState.connected);
    }
    if (liveDemoBtn) {
      liveDemoBtn.textContent = liveState.demoActive ? stT("停止试听", "Stop Demo") : stT("试听共振峰", "Formant Demo");
      liveDemoBtn.classList.toggle("active", liveState.demoActive);
    }
  }

  function ensureLiveAudioGraph() {
    if (!liveState.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      liveState.ctx = new AC();
      liveState.analyser = liveState.ctx.createAnalyser();
      liveState.analyser.fftSize = 2048;
      liveState.analyser.smoothingTimeConstant = 0.42;
      liveState.analyser.minDecibels = -85;
      liveState.analyser.maxDecibels = -12;
      liveState.inputBus = liveState.ctx.createGain();
      liveState.inputBus.gain.value = 1.0;
      liveState.inputBus.connect(liveState.analyser);
      liveState.freqBuf = new Uint8Array(liveState.analyser.frequencyBinCount);
      liveState.timeBuf = new Float32Array(liveState.analyser.fftSize);
    }
    if (liveState.ctx.state === "suspended") liveState.ctx.resume().catch(() => {});
    return liveState.ctx;
  }

  function liveEmotions() {
    const names = ["neutral", "smile", "shy", "surprised"];
    if (hasExpressionGuide()) names.push("curious", "wink", "sigh");
    return names;
  }

  function applyCharacterEmotionTool(args) {
    if (!args || typeof args !== "object") return;
    const emo = String(args.emotion || "").toLowerCase();
    const gest = String(args.gesture || "").toLowerCase();
    if (hasExpressionGuide() && liveEmotions().includes(emo)) {
      liveState.emotion = emo;
      liveState.emotionEvent++;
      liveState.emotionTime = 3.2;
      liveState.emotionCheekHold = 0;
    } else if (emo === "shy" || emo === "smile") liveState.emotionCheekHold = 3.2;
    if (gest === "nod" || gest === "tilt" || gest === "pat" || gest === "tap") triggerGesture(gest, gest === "pat" ? 2.1 : 1.75, 0.5);
    else if (emo === "shy") triggerGesture("pat", 2.0, 0.5);
    else if (emo === "smile") triggerGesture("nod", 1.5, 0.5);
  }

  function stepLiveFormantBridge(dt, t) {
    const out = liveState.lastOut;
    const active = Boolean((liveState.connected || liveState.demoActive || liveState.synthNodes) && liveState.analyser);
    out.active = active;
    if (liveState.emotionCheekHold > 0) liveState.emotionCheekHold = Math.max(0, liveState.emotionCheekHold - dt);
    if (!active) {
      out.speaking = false;
      out.open = out.vA = out.vI = out.vU = out.vE = out.vO = 0;
      out.funnel = out.pucker = out.jaw = out.form = 0;
      out.nodY = out.tiltZ = out.bodyZ = out.lean = out.browY = out.squint = out.presence = 0;
      out.cheek = liveState.emotionCheekHold > 0 ? 0.55 : 0;
      return out;
    }
    const an = liveState.analyser, sr = liveState.ctx.sampleRate || 48000, binHz = sr / an.fftSize;
    an.getFloatTimeDomainData(liveState.timeBuf);
    an.getByteFrequencyData(liveState.freqBuf);
    let sumSq = 0;
    for (let i = 0; i < liveState.timeBuf.length; i++) sumSq += liveState.timeBuf[i] * liveState.timeBuf[i];
    const rms = Math.sqrt(sumSq / liveState.timeBuf.length);
    const fb = liveState.freqBuf;
    const iF1a = Math.max(1, Math.floor(250 / binHz)), iF1b = Math.min(fb.length - 1, Math.floor(835 / binHz));
    const iF2a = Math.max(iF1b + 1, Math.ceil(845 / binHz)), iF2b = Math.min(fb.length - 1, Math.ceil(2800 / binHz));
    const iSa = Math.max(iF2b + 1, Math.floor(3000 / binHz)), iSb = Math.min(fb.length - 1, Math.floor(6500 / binHz));

    let f1W = 0, f1F = 0, f1Max = 0, f1PeakHz = 500, f1Pow = 0;
    for (let i = iF1a; i <= iF1b; i++) {
      const hz = i * binHz;
      const lin = fb[i] > 4 ? Math.pow(10, ((fb[i] / 255) * 73 - 73) / 20) * Math.pow(hz / 450, 0.55) : 0;
      const p2 = lin * lin, p4 = p2 * p2;
      f1Pow += p2; f1W += p4; f1F += p4 * hz;
      if (p4 > f1Max) { f1Max = p4; f1PeakHz = hz; }
    }
    let f2W = 0, f2F = 0, f2Max = 0, f2PeakHz = 1500, f2Pow = 0;
    for (let i = iF2a; i <= iF2b; i++) {
      const hz = i * binHz;
      const lin = fb[i] > 4 ? Math.pow(10, ((fb[i] / 255) * 73 - 73) / 20) * (hz / 900) : 0;
      const p2 = lin * lin, p4 = p2 * p2;
      f2Pow += p2; f2W += p4; f2F += p4 * hz;
      if (p4 > f2Max) { f2Max = p4; f2PeakHz = hz; }
    }
    let sibW = 0;
    for (let i = iSa; i <= iSb; i++) {
      const lin = fb[i] > 4 ? Math.pow(10, ((fb[i] / 255) * 73 - 73) / 20) : 0;
      sibW += lin * lin;
    }
    const effLoud = Math.max(rms * 3.8, Math.sqrt(f1Pow + f2Pow) * 16.0);
    liveState.envFast = damp(liveState.envFast, effLoud, effLoud > liveState.envFast ? 1 / 0.018 : 1 / 0.042, dt);
    liveState.envSlow = damp(liveState.envSlow, effLoud, 3.2, dt);
    const level = smoothstep01((liveState.envFast - 0.022) / 0.14);
    out.speaking = level > 0.06;
    const gate = out.speaking ? level : 0;
    out.rms = +rms.toFixed(4);
    if (gate > 0.04 && (f1Pow + f2Pow) > 1e-10) {
      const rawF1 = f1W > 1e-16 ? (0.65 * f1PeakHz + 0.35 * (f1F / f1W)) : 500;
      const rawF2 = f2W > 1e-16 ? (0.65 * f2PeakHz + 0.35 * (f2F / f2W)) : 1450;
      liveState.f1Sm = damp(liveState.f1Sm, Math.max(255, Math.min(835, rawF1)), 24.0, dt);
      liveState.f2Sm = damp(liveState.f2Sm, Math.max(850, Math.min(2750, rawF2)), 24.0, dt);
    }
    const lnF1 = Math.log(Math.max(250, liveState.f1Sm)), lnF2 = Math.log(Math.max(780, liveState.f2Sm));
    const scores = { A: 0, I: 0, U: 0, E: 0, O: 0 };
    let sSum = 1e-6;
    for (const vp of VOWEL_PROTOS) {
      const d1 = (lnF1 - vp.lnF1) / vp.s1, d2 = (lnF2 - vp.lnF2) / vp.s2;
      const sc = Math.pow(Math.exp(-0.5 * (d1 * d1 + d2 * d2)), 1.75);
      scores[vp.k] = sc; sSum += sc;
    }
    const sibRatio = Math.min(1.0, sibW / Math.max(1e-9, (f1Pow + f2Pow) * 1.4));
    const vowelEnv = Math.min(1.0, gate * 1.08) * (1.0 - 0.50 * sibRatio);
    const f1Open = 0.46 + 0.50 * Math.max(0, Math.min(1, (liveState.f1Sm - 290) / 500));
    out.open = Math.min(0.86, gate * f1Open * (1.0 - 0.38 * sibRatio) * 0.96);
    out.vA = (scores.A / sSum) * vowelEnv; out.vI = (scores.I / sSum) * vowelEnv;
    out.vU = (scores.U / sSum) * vowelEnv; out.vE = (scores.E / sSum) * vowelEnv; out.vO = (scores.O / sSum) * vowelEnv;
    out.funnel = Math.min(0.75, out.vU * 0.72 + out.vO * 0.62);
    out.pucker = out.vI * 0.35 + out.vE * 0.20 - out.vU * 0.55 - out.vO * 0.28;
    out.jaw = out.open * 0.44;
    out.form = Math.max(-0.18, Math.min(0.55, out.vI * 0.42 + out.vE * 0.28 - out.vU * 0.16));
    const stress = Math.max(0, liveState.envFast - liveState.envSlow * 0.82);
    const spkEnv = Math.min(1.0, liveState.envSlow * 2.2);
    out.nodY = -stress * 6.2 + Math.sin(t * 2.3) * 1.35 * spkEnv;
    out.tiltZ = Math.sin(t * 1.35 + 0.4) * 2.4 * spkEnv;
    out.bodyZ = Math.sin(t * 1.15 + 0.2) * 1.35 * spkEnv;
    out.lean = 0.14 * spkEnv + 0.10 * stress;
    out.browY = Math.min(0.42, stress * 0.85 + spkEnv * 0.12);
    out.squint = spkEnv * 0.16;
    out.cheek = Math.max(liveState.emotionCheekHold > 0 ? 0.62 : 0, spkEnv * 0.18);
    out.presence = spkEnv;
    if (liveDrawerEl && liveDrawerEl.classList.contains("open")) {
      for (const k of ["A", "I", "U", "E", "O"]) {
        if (vBars[k]) vBars[k].style.height = `${Math.round(Math.min(1, out["v" + k] * 1.25) * 100)}%`;
      }
    }
    return out;
  }

  function stopSynthNodes() {
    if (liveState.demoTimer) { clearInterval(liveState.demoTimer); liveState.demoTimer = null; }
    if (liveState.synthNodes) {
      try { liveState.synthNodes.osc1.stop(); liveState.synthNodes.osc2.stop(); } catch (_) {}
      try { liveState.synthNodes.master.disconnect(); } catch (_) {}
      liveState.synthNodes = null;
    }
    liveState.demoActive = false;
    syncLiveUI();
  }
  function setTestFormantTone(f1Hz, f2Hz, gain = 0.26, connectSpeaker = false) {
    stopSpeech();
    const ctx = ensureLiveAudioGraph();
    if (gain <= 0.0001) { stopSynthNodes(); return; }
    if (!liveState.synthNodes) {
      const osc1 = ctx.createOscillator(), osc2 = ctx.createOscillator();
      osc1.type = osc2.type = "sawtooth"; osc1.frequency.value = 160; osc2.frequency.value = 161.2;
      const bp1 = ctx.createBiquadFilter(), bp2 = ctx.createBiquadFilter();
      bp1.type = bp2.type = "bandpass"; bp1.Q.value = 8.5; bp2.Q.value = 10.5;
      const g1 = ctx.createGain(), g2 = ctx.createGain(), master = ctx.createGain();
      g1.gain.value = 1.0; g2.gain.value = 1.15; master.gain.value = gain;
      osc1.connect(bp1); osc2.connect(bp1); osc1.connect(bp2); osc2.connect(bp2);
      bp1.connect(g1); bp2.connect(g2); g1.connect(master); g2.connect(master);
      master.connect(liveState.inputBus);
      if (connectSpeaker) master.connect(ctx.destination);
      osc1.start(); osc2.start();
      liveState.synthNodes = { osc1, osc2, bp1, bp2, master };
    }
    const now = ctx.currentTime;
    liveState.synthNodes.bp1.frequency.setTargetAtTime(f1Hz, now, 0.018);
    liveState.synthNodes.bp2.frequency.setTargetAtTime(f2Hz, now, 0.018);
    liveState.synthNodes.master.gain.setTargetAtTime(gain, now, 0.020);
  }
  function startFormantDemo() {
    if (liveState.demoActive) { stopSynthNodes(); showSubtitle("", ""); setLiveNote(stT("已停止共振峰试听。", "Formant demo stopped.")); return; }
    disconnectLiveSession(false);
    liveState.demoActive = true;
    syncLiveUI();
    const seq = [
      { label: stT("/a/ (F1=755Hz, F2=1280Hz · 舒展张口)", "/a/ (F1=755Hz, F2=1280Hz · Open)"), f1: 755, f2: 1280, f0: 190, g: 0.24 },
      { label: stT("/i/ (F1=315Hz, F2=2350Hz · 横向浅笑)", "/i/ (F1=315Hz, F2=2350Hz · Wide)"), f1: 315, f2: 2350, f0: 210, g: 0.22 },
      { label: stT("/u/ (F1=325Hz, F2=910Hz · 拢唇圆音)", "/u/ (F1=325Hz, F2=910Hz · Round)"), f1: 325, f2: 910, f0: 182, g: 0.22 },
      { label: stT("/e/ (F1=525Hz, F2=1960Hz · 柔和半开)", "/e/ (F1=525Hz, F2=1960Hz · Mid)"), f1: 525, f2: 1960, f0: 202, g: 0.23 },
      { label: stT("/o/ (F1=520Hz, F2=990Hz · 圆润饱满)", "/o/ (F1=520Hz, F2=990Hz · Full)"), f1: 520, f2: 990, f0: 186, g: 0.24 },
    ];
    let idx = 0;
    const applyStep = () => {
      if (!liveState.demoActive) return;
      if (idx >= seq.length) {
        stopSynthNodes(); showSubtitle("", "");
        setLiveNote(stT("共振峰 A-I-U-E-O 试听完成。", "A-I-U-E-O formant demo complete."));
        return;
      }
      const st = seq[idx++];
      setTestFormantTone(st.f1, st.f2, st.g, true);
      if (liveState.synthNodes) {
        liveState.synthNodes.osc1.frequency.setTargetAtTime(st.f0, liveState.ctx.currentTime, 0.04);
        liveState.synthNodes.osc2.frequency.setTargetAtTime(st.f0 * 2, liveState.ctx.currentTime, 0.04);
      }
      if (idx === 1) triggerGesture("nod", 1.2, 0.5);
      showSubtitle(stT("WebAudio 实时共振峰解算演示", "WebAudio Live Formant Demo"), st.label);
      setLiveNote(st.label);
    };
    applyStep();
    liveState.demoTimer = setInterval(applyStep, 920);
  }
  function disconnectLiveSession(resetNote = true) {
    stopSynthNodes();
    liveState.emotionTime = 0;
    for (const s of liveState.geminiSources) { try { s.stop(); } catch (_) {} }
    liveState.geminiSources = [];
    if (liveState.micProc) { try { liveState.micProc.disconnect(); } catch (_) {} liveState.micProc = null; }
    if (liveState.remoteStreamNode) { try { liveState.remoteStreamNode.disconnect(); } catch (_) {} liveState.remoteStreamNode = null; }
    if (liveState.remoteAudioEl) { try { liveState.remoteAudioEl.pause(); liveState.remoteAudioEl.srcObject = null; } catch (_) {} liveState.remoteAudioEl = null; }
    if (liveState.dc) { try { liveState.dc.close(); } catch (_) {} liveState.dc = null; }
    if (liveState.pc) { try { liveState.pc.close(); } catch (_) {} liveState.pc = null; }
    if (liveState.ws) { try { liveState.ws.close(); } catch (_) {} liveState.ws = null; }
    if (liveState.micStream) { for (const tr of liveState.micStream.getTracks()) tr.stop(); liveState.micStream = null; }
    liveState.envFast = liveState.envSlow = 0;
    liveState.connected = false; liveState.transcriptBuf = "";
    for (const k of ["A", "I", "U", "E", "O"]) { if (vBars[k]) vBars[k].style.height = "0%"; }
    syncLiveUI();
    if (resetNote) { showSubtitle("", ""); setLiveNote(stT("实时语音已断开。", "Live session disconnected.")); }
  }
  async function connectLocalMicOnly() {
    const ctx = ensureLiveAudioGraph();
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    liveState.micStream = stream;
    liveState.remoteStreamNode = ctx.createMediaStreamSource(stream);
    liveState.remoteStreamNode.connect(liveState.inputBus);
    liveState.connected = true; syncLiveUI();
    showSubtitle(stT("本地麦克风直驱", "Local Microphone Active"), stT("对着麦克风说话，实时共振峰正在驱动口型…", "Speak into your microphone for live formant lip-sync…"));
    setLiveNote(stT("本地麦克风已连接。", "Local microphone connected."));
  }
  async function connectOpenAIRealtime(apiKey, model, voice, wantMic) {
    const ctx = ensureLiveAudioGraph(), persona = getPersonaConfig();
    let bearerToken = apiKey;
    if (apiKey.startsWith("sk-")) {
      try {
        const sesRes = await fetch("https://api.openai.com/v1/realtime/sessions", {
          method: "POST", headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
          body: JSON.stringify({ model, voice }),
        });
        if (sesRes.ok) { const j = await sesRes.json(); if (j?.client_secret?.value) bearerToken = j.client_secret.value; }
      } catch (_) {}
    }
    const pc = new RTCPeerConnection(); liveState.pc = pc;
    const audioEl = document.createElement("audio"); audioEl.autoplay = true; audioEl.playsInline = true; liveState.remoteAudioEl = audioEl;
    pc.ontrack = (ev) => {
      const rs = ev.streams[0]; audioEl.srcObject = rs; audioEl.play().catch(() => {});
      if (liveState.remoteStreamNode) { try { liveState.remoteStreamNode.disconnect(); } catch (_) {} }
      liveState.remoteStreamNode = ctx.createMediaStreamSource(rs);
      liveState.remoteStreamNode.connect(liveState.inputBus);
    };
    if (wantMic && navigator.mediaDevices?.getUserMedia) {
      try {
        const ms = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
        liveState.micStream = ms; for (const tr of ms.getAudioTracks()) pc.addTrack(tr, ms);
      } catch (_) { pc.addTransceiver("audio", { direction: "recvonly" }); }
    } else { pc.addTransceiver("audio", { direction: "recvonly" }); }
    const dc = pc.createDataChannel("oai-events"); liveState.dc = dc;
    dc.onopen = () => {
      dc.send(JSON.stringify({
        type: "session.update",
        session: {
          instructions: persona.prompt, voice, modalities: ["audio", "text"],
          input_audio_transcription: { model: "gpt-4o-mini-transcribe" },
          turn_detection: { type: "server_vad", threshold: 0.5, prefix_padding_ms: 280, silence_duration_ms: 520 },
          tools: [{
            type: "function", name: "set_character_emotion", description: "切换角色表情与微动作",
            parameters: { type: "object", properties: { emotion: { type: "string", enum: liveEmotions() }, gesture: { type: "string", enum: ["none", "nod", "tilt", "pat"] } }, required: ["emotion"] },
          }], tool_choice: "auto",
        },
      }));
      dc.send(JSON.stringify({ type: "response.create", response: { modalities: ["audio", "text"], instructions: "用一句简短温柔的话打个招呼，并调用 set_character_emotion(smile, nod)。" } }));
    };
    dc.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "response.audio_transcript.delta" || msg.type === "response.output_audio_transcript.delta") {
          liveState.transcriptBuf += msg.delta || ""; showSubtitle(persona.speaker, liveState.transcriptBuf);
        } else if (msg.type === "response.created") liveState.transcriptBuf = "";
        else if (msg.type === "response.function_call_arguments.done" && msg.name === "set_character_emotion") {
          applyCharacterEmotionTool(JSON.parse(msg.arguments || "{}"));
          dc.send(JSON.stringify({ type: "conversation.item.create", item: { type: "function_call_output", call_id: msg.call_id, output: '{"ok":true}' } }));
        }
      } catch (_) {}
    };
    const offer = await pc.createOffer(); await pc.setLocalDescription(offer);
    const sdpResp = await fetch(`https://api.openai.com/v1/realtime?model=${encodeURIComponent(model)}`, {
      method: "POST", body: offer.sdp, headers: { Authorization: `Bearer ${bearerToken}`, "Content-Type": "application/sdp", "OpenAI-Beta": "realtime=v1" },
    });
    if (!sdpResp.ok) throw new Error(`OpenAI Realtime (${sdpResp.status})`);
    await pc.setRemoteDescription({ type: "answer", sdp: await sdpResp.text() });
    liveState.connected = true; syncLiveUI();
    setLiveNote(stT(`已连接 OpenAI ${model}`, `Connected to OpenAI ${model}`));
  }
  function queueGeminiPcm24k(base64Pcm) {
    const ctx = ensureLiveAudioGraph(), bin = atob(base64Pcm), n = Math.floor(bin.length / 2);
    if (n <= 0) return;
    const f32 = new Float32Array(n);
    for (let i = 0; i < n; i++) { let s = bin.charCodeAt(i * 2) | (bin.charCodeAt(i * 2 + 1) << 8); if (s >= 0x8000) s -= 0x10000; f32[i] = s / 32768; }
    const ab = ctx.createBuffer(1, n, 24000); ab.getChannelData(0).set(f32);
    const src = ctx.createBufferSource(); src.buffer = ab; src.connect(liveState.inputBus); src.connect(ctx.destination);
    const startAt = Math.max(ctx.currentTime + 0.015, liveState.geminiPlayHead);
    src.start(startAt); liveState.geminiPlayHead = startAt + ab.duration; liveState.geminiSources.push(src);
    src.onended = () => { const ix = liveState.geminiSources.indexOf(src); if (ix >= 0) liveState.geminiSources.splice(ix, 1); };
  }
  async function connectGeminiLive(apiKey, rawModel, wantMic) {
    const ctx = ensureLiveAudioGraph(), persona = getPersonaConfig();
    const model = rawModel.startsWith("models/") ? rawModel : `models/${rawModel}`;
    const url = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${encodeURIComponent(apiKey)}`;
    await new Promise((resolve, reject) => {
      const ws = new WebSocket(url); liveState.ws = ws; let settled = false;
      ws.onopen = () => ws.send(JSON.stringify({
        setup: {
          model, generationConfig: { responseModalities: ["AUDIO"] }, outputAudioTranscription: {},
          systemInstruction: { parts: [{ text: persona.prompt }] },
          tools: [{ functionDeclarations: [{ name: "set_character_emotion", description: "切换表情与微动作", parameters: { type: "OBJECT", properties: { emotion: { type: "STRING", enum: liveEmotions() }, gesture: { type: "STRING", enum: ["none", "nod", "tilt", "pat"] } }, required: ["emotion"] } }] }],
        },
      }));
      ws.onmessage = async (ev) => {
        try {
          const msg = JSON.parse(ev.data instanceof Blob ? await ev.data.text() : ev.data);
          if (msg.setupComplete !== undefined && !settled) {
            settled = true; resolve();
            ws.send(JSON.stringify({ clientContent: { turns: [{ role: "user", parts: [{ text: "请用一句简短温柔的角色口吻向我打个招呼。" }] }], turnComplete: true } }));
            return;
          }
          if (msg.serverContent?.interrupted) {
            for (const s of liveState.geminiSources) { try { s.stop(); } catch (_) {} }
            liveState.geminiSources = []; liveState.geminiPlayHead = ctx.currentTime; liveState.transcriptBuf = "";
          }
          const outTr = msg.serverContent?.outputTranscription?.text;
          if (outTr) { liveState.transcriptBuf += outTr; showSubtitle(persona.speaker, liveState.transcriptBuf); }
          for (const pt of (msg.serverContent?.modelTurn?.parts || [])) {
            if (pt.inlineData?.data && /audio\/pcm/i.test(pt.inlineData.mimeType || "")) queueGeminiPcm24k(pt.inlineData.data);
            if (pt.text && !outTr) { liveState.transcriptBuf += pt.text; showSubtitle(persona.speaker, liveState.transcriptBuf); }
          }
          if (msg.serverContent?.turnComplete) liveState.transcriptBuf = "";
          const fcs = msg.toolCall?.functionCalls || [];
          if (fcs.length) {
            const resps = fcs.map((fc) => { if (fc.name === "set_character_emotion") applyCharacterEmotionTool(fc.args || {}); return { id: fc.id, name: fc.name, response: { result: { ok: true } } }; });
            ws.send(JSON.stringify({ toolResponse: { functionResponses: resps } }));
          }
        } catch (_) {}
      };
      ws.onerror = () => { if (!settled) { settled = true; reject(new Error("Gemini Live WebSocket failed")); } };
      ws.onclose = (ev) => { if (!settled) { settled = true; reject(new Error(`Gemini Live closed (${ev.code})`)); } else if (liveState.connected) disconnectLiveSession(true); };
    });
    if (wantMic && navigator.mediaDevices?.getUserMedia) {
      try {
        const ms = await navigator.mediaDevices.getUserMedia({ audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true, noiseSuppression: true } });
        liveState.micStream = ms;
        const src = ctx.createMediaStreamSource(ms), proc = ctx.createScriptProcessor(4096, 1, 1);
        liveState.micProc = proc;
        const ratio = (ctx.sampleRate || 48000) / 16000;
        proc.onaudioprocess = (e) => {
          if (!liveState.ws || liveState.ws.readyState !== WebSocket.OPEN) return;
          const inp = e.inputBuffer.getChannelData(0), outLen = Math.floor(inp.length / ratio), pcm16 = new Int16Array(outLen);
          for (let i = 0; i < outLen; i++) { const s = Math.max(-1, Math.min(1, inp[Math.floor(i * ratio)])); pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff; }
          liveState.ws.send(JSON.stringify({ realtimeInput: { mediaChunks: [{ mimeType: "audio/pcm;rate=16000", data: arrayBufferToBase64(pcm16.buffer) }] } }));
        };
        const mute = ctx.createGain(); mute.gain.value = 0; src.connect(proc); proc.connect(mute); mute.connect(ctx.destination);
      } catch (_) {}
    }
    liveState.connected = true; syncLiveUI();
    setLiveNote(stT("已连接 Gemini Live", "Connected to Gemini Live"));
  }
  function sendLiveTextPrompt() {
    const txt = (liveTextInp?.value || "").trim();
    if (!txt || !liveState.connected) return;
    liveTextInp.value = ""; liveState.transcriptBuf = "";
    if (liveState.dc && liveState.dc.readyState === "open") {
      liveState.dc.send(JSON.stringify({ type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text: txt }] } }));
      liveState.dc.send(JSON.stringify({ type: "response.create", response: { modalities: ["audio", "text"] } }));
    } else if (liveState.ws && liveState.ws.readyState === WebSocket.OPEN) {
      liveState.ws.send(JSON.stringify({ clientContent: { turns: [{ role: "user", parts: [{ text: txt }] }], turnComplete: true } }));
    }
  }
  function setLiveDrawerOpen(open) {
    liveDrawerEl.classList.toggle("open", open);
    if (liveToggleBtn) { liveToggleBtn.classList.toggle("active", open); liveToggleBtn.setAttribute("aria-expanded", open ? "true" : "false"); }
    if (open) closeOtherSheets("live");
    syncLiveUI();
  }
  if (liveToggleBtn) liveToggleBtn.onclick = () => setLiveDrawerOpen(!liveDrawerEl.classList.contains("open"));
  if (liveCloseBtn) liveCloseBtn.onclick = () => setLiveDrawerOpen(false);
  if (liveProviderEl) liveProviderEl.onchange = () => syncLiveUI();
  if (liveDemoBtn) liveDemoBtn.onclick = () => startFormantDemo();
  if (liveSendBtn) liveSendBtn.onclick = () => sendLiveTextPrompt();
  if (liveTextInp) liveTextInp.addEventListener("keydown", (e) => { if (e.key === "Enter") sendLiveTextPrompt(); });
  if (liveConnectBtn) {
    liveConnectBtn.onclick = async () => {
      if (liveState.connected) { disconnectLiveSession(true); return; }
      stopSpeech(); stopSynthNodes();
      const prov = liveProviderEl.value; liveState.provider = prov;
      try {
        setLiveNote(stT("正在连接实时音频流…", "Connecting live audio stream…"));
        if (prov === "mic") await connectLocalMicOnly();
        else {
          const key = (liveKeyEl.value || "").trim();
          if (!key) { setLiveNote(stT("请先填写 API Key，或切换本地麦克风 / 试听共振峰。", "Enter an API Key, or pick Local Mic / Formant Demo.")); liveKeyEl.focus(); return; }
          sessionStorage.setItem(`l2d_live_key_${prov}`, key);
          const model = (liveModelEl.value || "").trim(), wantMic = Boolean(liveMicChk?.checked);
          if (prov === "openai") await connectOpenAIRealtime(key, model || "gpt-realtime", liveVoiceEl.value || "shimmer", wantMic);
          else await connectGeminiLive(key, model || "models/gemini-4-live", wantMic);
        }
      } catch (err) { disconnectLiveSession(false); setLiveNote(stT("连接失败：", "Connection failed: ") + (err?.message || String(err))); }
    };
  }
  return { liveState, syncLiveUI, stepLiveFormantBridge, setLiveDrawerOpen,
    setSpeechAvailable: (on) => { if (liveToggleBtn) liveToggleBtn.style.display = on ? "" : "none"; },
  };
}
