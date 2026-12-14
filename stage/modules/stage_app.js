import { K2DStagePlayer } from "../k2d/k2d_stage_player.js?v=10.3.18";
import { CHAR_PERSONAS } from "./char_personas.js?v=10.0.50";
import { mountDebugOverlay } from "./debug_overlay.js?v=10.0.40";
import { mountRelightStudio } from "./relight_studio.js?v=10.3.18";
import { createGyroGaze, gyroSupported, gyroNeedsPermission } from "./gyro_gaze.js?v=10.1.0";

import { stageLang, stT, charLabel, EMOTION_LABELS, updateCharCredit, translateStage } from "./stage_i18n.js?v=1";
import { drawMotes } from "./stage_motes.js?v=1";
import { mountLiveVoice } from "./live_voice.js?v=1";

const damp = (cur, tgt, rate, dt) => cur + (tgt - cur) * (1 - Math.exp(-rate * Math.max(0, dt)));
function sampleVoiceEmotion(vData, tSec) {
  const arr = vData?.emotions;
  if (!Array.isArray(arr) || !arr.length) return null;
  for (let i = 0; i < arr.length; i++) {
    const e = arr[i];
    if (tSec >= (e.t0 ?? e.start ?? 0) && tSec < (arr[i + 1]?.t0 ?? arr[i + 1]?.start ?? Infinity)) return { idx: i, mood: e.mood || "calm", intensity: e.intensity ?? 1, clause: typeof e.clause === "string" ? e.clause.trim() : "" };
  }
  return null;
}

const appRootEl = document.getElementById("app");
function syncAppViewportHeight() {
  if (!appRootEl) return;
  const h = Math.round(window.visualViewport?.height || window.innerHeight || 0);
  if (h > 120) appRootEl.style.height = h + "px";
}
syncAppViewportHeight();
window.addEventListener("resize", syncAppViewportHeight, { passive: true });
window.addEventListener("orientationchange", () => setTimeout(syncAppViewportHeight, 120), { passive: true });
if (window.visualViewport) {
  window.visualViewport.addEventListener("resize", syncAppViewportHeight, { passive: true });
  window.visualViewport.addEventListener("scroll", syncAppViewportHeight, { passive: true });
}

const ASSET_VER = "10.0.43";
const INIT_QS = new URLSearchParams(location.search);
const EMBED_PAGE = INIT_QS.get("embed") === "1";
const EMBED_VOICE = INIT_QS.get("voice") === "1";
const IS_MOBILE = typeof navigator !== "undefined" && /iPhone|iPad|iPod|Android|Mobile/i.test(navigator.userAgent || "");

const canvas = document.getElementById("stage");
const tabsEl = document.getElementById("char-tabs");
const mouthEl = document.getElementById("mouth");
const advChk = document.getElementById("chk-adv");
const voiceBtn = document.getElementById("btn-voice");
const voiceEnBtn = document.getElementById("btn-voice-en");
const nodBtn = document.getElementById("btn-nod");
const tiltBtn = document.getElementById("btn-tilt");
const blinkBtn = document.getElementById("btn-blink");
const breezeBtn = document.getElementById("btn-breeze");
const statusEl = document.getElementById("status");
const errEl = document.getElementById("error");
const loaderEl = document.getElementById("stage-loader");
const loaderTitleEl = document.getElementById("loader-title");
const loaderSubEl = document.getElementById("loader-sub");
const loaderBarEl = document.getElementById("loader-bar");
const loaderFillEl = document.getElementById("loader-fill");
const loaderPctEl = document.getElementById("loader-pct");
const subEl = document.getElementById("subtitle");
const subSpeakerEl = subEl.querySelector(".sub-speaker");
const subLineEl = subEl.querySelector(".sub-line");

let manifest = [];
let player = null;
let currentId = "";
let relightStudio = null;
let stageOverlayLangCb = null;
let afterDrawHook = null;
let loadSeq = 0;
let activeLoadCtrl = null;
const charBytesCache = new Map();

let physicsStyle = "jelly";
let breezeOn = true;
let talking = false;
let manualMouth = 0;
let baseUserZoom = 1.12;
let perfStatusPrefix = "";
let perfRendererTag = " [WebGPU]";
let perfClumps = -1, perfSoftGl = false;
let perfFrames = 0, perfCpuSum = 0, perfLastReport = performance.now();
const DPR_FLOOR = 1.5;
const DPR_PINNED = (() => {
  const v = Number(INIT_QS.get("dpr"));
  return Number.isFinite(v) && v >= 0.5 && v <= 4 ? v : 0;
})();
let dprCap = DPR_PINNED || Math.min(window.devicePixelRatio || 1, 2);
let dprGoodSec = 0;

let voiceData = null, voiceAudio = null;
let voiceDataZh = null, voiceAudioZh = null;
let voiceDataEn = null, voiceAudioEn = null;
let voicePlaying = false, voiceAudioStarted = false, voiceClock = 0, voiceLangActive = "zh";
let lastVoiceEmoIdx = -1;

let pointerActive = false, targetNx = 0, targetNy = 0, touchGazeClock = 0, mouseIdleClock = 0;
let curNx = 0, curNy = 0, headLagX = 0, headLagY = 0, mouseGainCur = 0;
let saccCx = 0, saccCy = 0, saccTx = 0, saccTy = 0, saccClock = 4.2, idleFixMode = "viewer";
let idleHeadCx = 0, idleHeadCy = 0, idleHeadTx = 0, idleHeadTy = 0, idleHeadClock = 4.0;
let eyeContactWeight = 0.90;
let blinkPhase = -1, blinkClock = 2.6, blinkPendingDouble = false;
let lastTapSide = 1;
let drag = null, pinch = null;
let faceTrack = null;
let gyroLastT = 0;

const gHold = { pat: 0, tap: 0, nod: 0, tilt: 0 };
const gW = { pat: 0, tap: 0, nod: 0, tilt: 0 };
const sm = {
  headYaw: 0, headPitch: 0, headTilt: 0, yaw: 0, pitch: 0, tilt: 0,
  bodyX: 0, bodyY: 0, bodyZ: 0, lean: 0, depthZ: 0,
  armSwing: 0, handLX: 0, handLY: 0, handRX: 0, handRY: 0,
  gazeX: 0, gazeY: 0, browY: 0, browAng: 0, browForm: 0,
  eyeSmile: 0, squint: 0, cheek: 0,
  mouthOpen: 0, mouthForm: 0, vA: 0, vI: 0, vU: 0, vE: 0, vO: 0,
  mFunnel: 0, mPucker: 0, mPress: 0, mJaw: 0,
};
const dragPhys = {
  init: false, prevVX: 0, prevVY: 0, frameDx: 0, frameDy: 0, useFrameDelta: false,
  vx: 0, vy: 0, lagX: 0, lagVx: 0, lagY: 0, lagVy: 0,
  ptrVx: 0, ptrVy: 0, glideVx: 0, glideVy: 0,
};
let prevYaw = 0, smVelYaw = 0;
const jellyBody = { sq: 0, vsq: 0, bend: 0, vbend: 0, happySmileHold: 0 };

function applyStageLang(lang, persist = false) {
  translateStage(lang, persist, { faceTrack, liveState, gyroRunning: gyroGaze?.isRunning() });
  renderLayerButtons();
  for (const b of tabsEl.querySelectorAll("button.char-btn")) {
    const entry = manifest.find(m => m.id === b.dataset.id);
    if (entry) b.textContent = charLabel(entry);
  }
  const curEntry = manifest.find(m => m.id === currentId);
  if (curEntry) updateCharCredit(curEntry);
  refreshPerfStatus();
  syncLiveUI();
  if (relightStudio) relightStudio.setLang(stageLang);
  if (stageOverlayLangCb) stageOverlayLangCb(stageLang);
}

let loaderDelayTimer = null;
function setLoaderPct(pct) {
  if (loaderPctEl) loaderPctEl.textContent = pct == null ? "··" : String(Math.round(Math.max(0, Math.min(100, pct)))).padStart(2, "0");
}
function showStageLoader(title, sub, pct = null, delayMs = 0) {
  if (loaderDelayTimer) { clearTimeout(loaderDelayTimer); loaderDelayTimer = null; }
  const apply = () => {
    if (loaderTitleEl && title) loaderTitleEl.textContent = title;
    if (loaderSubEl && sub !== undefined) loaderSubEl.textContent = sub;
    if (loaderBarEl && loaderFillEl) {
      if (pct == null) { loaderBarEl.classList.add("indet"); loaderFillEl.style.width = "38%"; }
      else { loaderBarEl.classList.remove("indet"); loaderFillEl.style.width = `${Math.max(4, Math.min(100, pct))}%`; }
    }
    setLoaderPct(pct);
    if (loaderEl) loaderEl.classList.remove("hidden");
  };
  if (delayMs > 0) loaderDelayTimer = setTimeout(apply, delayMs);
  else apply();
}
function updateStageLoader(sub, pct = null) {
  if (loaderSubEl && sub !== undefined) loaderSubEl.textContent = sub;
  if (loaderBarEl && loaderFillEl && pct != null) {
    loaderBarEl.classList.remove("indet");
    loaderFillEl.style.width = `${Math.max(4, Math.min(100, pct))}%`;
    setLoaderPct(pct);
  }
}
function hideStageLoader() {
  if (loaderDelayTimer) { clearTimeout(loaderDelayTimer); loaderDelayTimer = null; }
  if (loaderEl) loaderEl.classList.add("hidden");
}
function showSubtitle(speaker, line) {
  subSpeakerEl.textContent = speaker || "";
  const prevLine = subLineEl.textContent;
  if (line && (!prevLine || !line.startsWith(prevLine))) {
    subLineEl.classList.remove("swap"); void subLineEl.offsetWidth; subLineEl.classList.add("swap");
  }
  subLineEl.textContent = line || "";
  subEl.classList.toggle("show", Boolean(line));
}
function showError(msg) {
  errEl.style.display = msg ? "block" : "none";
  errEl.textContent = msg || "";
}
function setStatus(msg) { if (statusEl) statusEl.textContent = msg; }
function refreshPerfStatus() {
  const entry = manifest.find(m => m.id === currentId);
  if (!entry || perfClumps < 0) return;
  perfRendererTag = perfSoftGl ? stT(" [WebGPU 软渲染]", " [WebGPU SW]") : " [WebGPU]";
  perfStatusPrefix = `${charLabel(entry)} · ${stageLang === "en" ? `${perfClumps} hair chains` : `${perfClumps} 束发丝`}`;
  if (!voicePlaying) setStatus(`${perfStatusPrefix}${perfRendererTag}`);
}
function triggerBlink() { if (blinkPhase < 0) blinkPhase = 0; }
function syncDragAnchor() {
  dragPhys.init = false;
  dragPhys.vx = dragPhys.vy = dragPhys.lagX = dragPhys.lagVx = dragPhys.lagY = dragPhys.lagVy = 0;
  dragPhys.glideVx = dragPhys.glideVy = 0;
}
function resetPhysicsState() {
  syncDragAnchor();
  Object.keys(sm).forEach((k) => { sm[k] = 0; });
  delete sm._gxInit; delete sm._prevInit; delete sm._prevLanX; sm._lanVxSm = 0;
  Object.keys(gHold).forEach((k) => { gHold[k] = 0; gW[k] = 0; });
  curNx = curNy = headLagX = headLagY = mouseGainCur = prevYaw = smVelYaw = 0;
  jellyBody.sq = jellyBody.vsq = jellyBody.bend = jellyBody.vbend = jellyBody.happySmileHold = 0;
  blinkPhase = -1; blinkClock = 2.6;
  liveState.emotionTime = 0;
}
function triggerGesture(kind, holdSec = 1.35, tapX = 0.5) {
  lastTapSide = tapX < 0.5 ? -1 : 1;
  if (kind in gHold) gHold[kind] = Math.max(gHold[kind], holdSec);
  if (kind === "pat" || kind === "nod") jellyBody.happySmileHold = Math.max(jellyBody.happySmileHold, holdSec + 0.6);
}
function setPhysicsStyle(style) {
  physicsStyle = style === "elegant" ? "elegant" : "jelly";
  if (player && player.setPhysicsStyle) player.setPhysicsStyle(physicsStyle);
}
function stopVoiceActing() {
  voicePlaying = false;
  voiceAudioStarted = false;
  voiceClock = 0;
  if (voiceBtn) voiceBtn.classList.remove("active");
  if (voiceEnBtn) voiceEnBtn.classList.remove("active");
  if (voiceAudioZh) { voiceAudioZh.pause(); voiceAudioZh.currentTime = 0; }
  if (voiceAudioEn) { voiceAudioEn.pause(); voiceAudioEn.currentTime = 0; }
  if (!liveState.connected && !liveState.demoActive) showSubtitle("", "");
}

function getPersonaConfig() {
  const entry = manifest.find(m => m.id === currentId);
  return CHAR_PERSONAS[currentId] || (entry?.voiceId && CHAR_PERSONAS[entry.voiceId]) || CHAR_PERSONAS.oc_celeste;
}
function closeOtherSheets(keep) {
  if (keep !== "more") setMoreDrawerOpen(false);
  if (keep !== "live") setLiveDrawerOpen(false);
  if (keep !== "light" && relightStudio) relightStudio.setBarOpen(false);
}

const { liveState, syncLiveUI, stepLiveFormantBridge, setLiveDrawerOpen, setSpeechAvailable } = mountLiveVoice({
  hasExpressionGuide: () => player?.k2d.hasExpressionGuide,
  getPersonaConfig, triggerGesture, showSubtitle, closeOtherSheets, damp,
  stopSpeech: () => { stopVoiceActing(); talking = false; },
});

function paintMotes(dt, t, forceDraw) {
  const gpuParticlesOn = Boolean(relightStudio && relightStudio.getMood && relightStudio.getMood() !== "off");
  drawMotes(dt, t, forceDraw, breezeOn && !gpuParticlesOn);
}

async function fetchK2DBytes(entry, onProgress, signal) {
  const url = `${entry.k2d}?v=${entry.k2dHash || ASSET_VER}`;
  if (charBytesCache.has(url)) {
    const bytes = charBytesCache.get(url);
    if (onProgress) onProgress(bytes.length, bytes.length, true);
    return { bytes, cached: true };
  }
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} (${url})`);
  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const bytes = new Uint8Array(await resp.arrayBuffer());
    charBytesCache.set(url, bytes);
    return { bytes, cached: false };
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total, false);
  }
  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { bytes.set(c, off); off += c.byteLength; }
  charBytesCache.set(url, bytes);
  return { bytes, cached: false };
}

async function loadCharacter(entry) {
  const mySeq = ++loadSeq;
  if (activeLoadCtrl) { try { activeLoadCtrl.abort(); } catch (_) {} }
  const ctrl = new AbortController();
  activeLoadCtrl = ctrl;
  const tLoad0 = performance.now();
  const isInitialLoad = !player;
  showError("");
  stopVoiceActing();
  resetPhysicsState();
  voiceData = null;
  perfClumps = -1;
  setStatus(stT(`载入 ${charLabel(entry)}…`, `Loading ${charLabel(entry)}…`));
  showStageLoader(
    stT(`正在载入 ${charLabel(entry)}`, `Loading ${charLabel(entry)}`),
    stT("下载角色模型与贴图…", "Downloading character bundle…"),
    10,
    isInitialLoad ? 0 : 80
  );
  if (player) { player.dispose(); player = null; }
  currentId = entry.id;
  updateCharCredit(entry);
  const modelDl = document.getElementById("model-dl");
  if (modelDl) { modelDl.href = entry.k2d || `./${entry.id}.k2d`; modelDl.setAttribute("download", `${entry.id}.k2d`); }
  for (const b of tabsEl.querySelectorAll("button.char-btn")) b.classList.toggle("active", b.dataset.id === entry.id);

  try {
    const rigRes = await fetchK2DBytes(entry, (loaded, total, cached) => {
      if (mySeq !== loadSeq || cached) return;
      const mb = (loaded / 1048576).toFixed(2);
      if (total > 0) updateStageLoader(stT(`下载模型 · ${mb} / ${(total / 1048576).toFixed(2)} MB`, `Downloading · ${mb} / ${(total / 1048576).toFixed(2)} MB`), Math.round((loaded / total) * 78) + 8);
      else updateStageLoader(stT(`下载模型 · ${mb} MB`, `Downloading · ${mb} MB`), null);
    }, ctrl.signal);
    if (mySeq !== loadSeq) return;
    updateStageLoader(stT("上传 WebGPU 贴图与初始化物理…", "Uploading WebGPU textures & physics…"), 90);
    const nextPlayer = await K2DStagePlayer.fromBytes(canvas, rigRes.bytes, {
      expressionGuide: entry.expressionGuide, signal: ctrl.signal,
      maxDpr: dprCap,
      baseOffsetY: entry.offsetY ?? 18,
    });
    if (mySeq !== loadSeq) { nextPlayer.dispose(); return; }

    baseUserZoom = entry.zoom ?? 1.10;
    nextPlayer.view.zoom = baseUserZoom;
    nextPlayer.view.x = 0;
    nextPlayer.view.y = entry.offsetY ?? 18;
    nextPlayer.setAdvanced(advChk.checked ? 1 : 0);
    const gpuDesc = String(nextPlayer.adapterInfo?.description || nextPlayer.adapterInfo?.architecture || "");
    const isSoftGl = Boolean(nextPlayer.gpu?.adapter?.isFallbackAdapter) || /swiftshader|llvmpipe|basic render|software/i.test(gpuDesc);
    if (isSoftGl) { dprCap = 1.5; nextPlayer.maxDpr = 1.5; }

    player = nextPlayer;
    window.__k2d = player.k2d;
    if (player.getJointScreenRects) window.__k2d.getJointScreenRects = () => player.getJointScreenRects();
    window.__p2l = player;
    window.__stageEngine = "k2d";
    if (player.setPhysicsStyle) player.setPhysicsStyle(physicsStyle);
    if (relightStudio) relightStudio.onCharacterLoaded(entry.id);
    syncDragAnchor();
    if (!document.hidden && !rafId) { lastNow = performance.now(); rafId = requestAnimationFrame(rafLoop); }

    updateStageLoader(stT("准备就绪", "Ready"), 100);
    requestAnimationFrame(() => { if (mySeq === loadSeq) hideStageLoader(); });

    voiceDataZh = voiceAudioZh = voiceDataEn = voiceAudioEn = null;
    setVoiceBtns(entry.voiceZh, entry.voiceEn);
    setSpeechAvailable(!entry.noSpeech);
    if (entry.noSpeech) setLiveDrawerOpen(false);
    const voiceId = entry.voiceId || entry.id;
    const loadVoices = !EMBED_PAGE || EMBED_VOICE;
    const voiceTasks = [];
    if (entry.voiceZh && loadVoices) {
      voiceTasks.push(
        fetch(`./voice_${voiceId}.json?v=${ASSET_VER}`).then(r => r.ok ? r.json() : null).then((d) => {
          if (!d || mySeq !== loadSeq) return;
          voiceDataZh = d; voiceAudioZh = new Audio(`${d.audio}?v=${ASSET_VER}`); voiceAudioZh.preload = "auto";
          voiceData = voiceDataZh; voiceAudio = voiceAudioZh; window.__voiceData = voiceDataZh;
        }).catch(() => {})
      );
    }
    if (entry.voiceEn && loadVoices) {
      voiceTasks.push(
        fetch(`./voice_${voiceId}_en.json?v=${ASSET_VER}`).then(r => r.ok ? r.json() : null).then((d) => {
          if (!d || mySeq !== loadSeq) return;
          voiceDataEn = d; voiceAudioEn = new Audio(`${d.audio}?v=${ASSET_VER}`); voiceAudioEn.preload = "metadata";
        }).catch(() => {})
      );
    }
    await Promise.all(voiceTasks);
    if (mySeq !== loadSeq) return;
    setVoiceBtns(voiceDataZh, voiceDataEn);

    const loadMs = Math.round(performance.now() - tLoad0);
    perfClumps = player.k2d.phys.getTelemetry().clumpCount;
    perfSoftGl = isSoftGl;
    refreshPerfStatus();
    window.__loadedCharId = entry.id;
    window.__lastLoadStats = { id: entry.id, engine: "k2d", loadMs, cached: rigRes.cached, bytes: rigRes.bytes.length, maxDpr: player.maxDpr };
  } catch (e) {
    if (e && e.name === "AbortError") return;
    if (mySeq !== loadSeq) return;
    hideStageLoader();
    showError(stT("加载失败: ", "Load failed: ") + e);
    setStatus(stT("加载失败", "Load failed"));
  }
}

const layerCtl = document.getElementById("layer-ctl");
function syncLayerButtons(active) {
  if (!layerCtl) return;
  for (const b of layerCtl.querySelectorAll("button")) b.classList.toggle("active", b.dataset.layer === active);
}
function renderLayerButtons() {
  if (!layerCtl || !relightStudio) return;
  const groups = relightStudio.listLayerGroups();
  const active = relightStudio.getLayerSolo();
  layerCtl.innerHTML = "";
  for (const g of groups) {
    const b = document.createElement("button");
    b.className = "btn";
    b.type = "button";
    b.dataset.layer = g.id;
    b.textContent = stageLang === "en" ? g.en : g.zh;
    b.title = stT("只显示这一层，看清自动拆层的结果", "Show this layer alone, to see what the auto-decomposition produced");
    b.onclick = () => relightStudio.setLayerSolo(g.id);
    layerCtl.appendChild(b);
  }
  syncLayerButtons(active);
}
function setVoiceBtns(zhOn, enOn) {
  if (voiceBtn) voiceBtn.style.display = zhOn ? "" : "none";
  if (voiceEnBtn) voiceEnBtn.style.display = enOn ? "" : "none";
  const grp = document.getElementById("grp-voice");
  if (grp) grp.style.display = zhOn || enOn ? "" : "none";
}
function startVoiceLang(lang) {
  if (lang === "stop") { stopVoiceActing(); return; }
  const targetData = lang === "en" ? voiceDataEn : voiceDataZh;
  const targetAudio = lang === "en" ? voiceAudioEn : voiceAudioZh;
  if (!targetData) return;
  if (voicePlaying && voiceLangActive === lang) { stopVoiceActing(); setStatus(stT("已停止配音", "Voice stopped")); return; }
  stopVoiceActing();
  talking = false; manualMouth = 0;
  voiceLangActive = lang; voiceData = targetData; voiceAudio = targetAudio;
  voicePlaying = true; voiceClock = targetData.lead_in || 0; voiceAudioStarted = false; lastVoiceEmoIdx = -1;
  if (targetAudio) {
    targetAudio.currentTime = 0; voiceAudioStarted = true;
    const p = targetAudio.play();
    if (p && typeof p.catch === "function") p.catch(() => { voiceAudioStarted = false; });
  }
  (lang === "en" ? voiceEnBtn : voiceBtn)?.classList.add("active");
  showSubtitle(targetData.voice, targetData.emotions?.[0]?.clause?.trim() || targetData.text);
  setStatus(`${targetData.voice}：${targetData.text.slice(0, 22)}…`);
}
mouthEl.oninput = (e) => { talking = false; stopVoiceActing(); manualMouth = Number(e.target.value); };
advChk.onchange = () => { if (player) player.setAdvanced(advChk.checked ? 1 : 0); };
voiceBtn.onclick = () => startVoiceLang("zh");
if (voiceEnBtn) voiceEnBtn.onclick = () => startVoiceLang("en");
nodBtn.onclick = () => { triggerGesture("nod", 1.7); setStatus(stT("点头微笑", "Nod & smile")); };
tiltBtn.onclick = () => { triggerGesture("tilt", 2.1); setStatus(stT("歪头倾听", "Head tilt")); };
blinkBtn.onclick = () => triggerBlink();
function setBreeze(next) {
  breezeOn = Boolean(next);
  if (breezeBtn) breezeBtn.classList.toggle("active", breezeOn);
  if (relightStudio && relightStudio.syncBreeze) relightStudio.syncBreeze();
}
if (breezeBtn) breezeBtn.onclick = () => setBreeze(!breezeOn);

let simTime = 0, directorRunning = true;
function stepDirector(dt, override = null, doDraw = true) {
  if (!player) return;
  simTime += dt;
  const t = simTime;
  const isJelly = override ? Boolean(override.jelly) : (physicsStyle === "jelly");
  const noBStep = Boolean(override && override.noBreath);
  const breathAngle = t * (2 * Math.PI / 4.8);
  const breathRaw = noBStep ? 0.5 : (0.5 + 0.5 * Math.sin(breathAngle));
  const effBreezeOn = (override && typeof override.breeze === "boolean") ? override.breeze : breezeOn;
  const breathSoft = noBStep ? 0.0 : (0.16 + 0.34 * breathRaw);
  const breathLag = noBStep ? 0.0 : Math.sin((t - 0.38) * (2 * Math.PI / 4.8));
  const armLag = noBStep ? 0.0 : Math.sin((t - 0.28) * (2 * Math.PI / 4.8));

  if (touchGazeClock > 0) {
    touchGazeClock = Math.max(0, touchGazeClock - dt);
    if (touchGazeClock === 0 && !drag) pointerActive = false;
  }
  if (mouseIdleClock > 0) {
    mouseIdleClock = Math.max(0, mouseIdleClock - dt);
    if (mouseIdleClock === 0 && touchGazeClock === 0 && !drag) {
      pointerActive = false;
      idleFixMode = "viewer";
      saccTx = 0; saccTy = 0; saccClock = 3.2;
    }
  }
  const speakingPreview = Boolean(voicePlaying || talking || liveState.connected || liveState.demoActive);
  const lanStudio = relightStudio?.getLanternState ? relightStudio.getLanternState() : null;
  const lanExt = player.getRelightLantern ? player.getRelightLantern() : null;
  const lanTrack = !override && ((lanExt && lanExt.active) ? lanExt : (lanStudio && lanStudio.active ? lanStudio : null));
  let lanWindX = 0;
  if (lanTrack) {
    const safeDtLan = Math.max(0.004, Math.min(0.05, dt || 1 / 60));
    const vxRaw = typeof lanTrack.vx === "number" ? lanTrack.vx : (typeof sm._prevLanX === "number" ? (lanTrack.x - sm._prevLanX) / safeDtLan : 0);
    sm._prevLanX = lanTrack.x;
    sm._lanVxSm = damp(sm._lanVxSm || 0, vxRaw, 8.0, safeDtLan);
    lanWindX = Math.max(-5.5, Math.min(5.5, sm._lanVxSm * 3.2));
  } else {
    sm._prevLanX = undefined;
    sm._lanVxSm = damp(sm._lanVxSm || 0, 0, 6.0, Math.max(0.004, Math.min(0.05, dt || 1 / 60)));
  }

  let gxTarget = targetNx, gyTarget = targetNy, desiredEyeContact = 0.0;
  if (lanTrack) {
    saccCx = curNx; saccCy = curNy; saccTx = curNx; saccTy = curNy;
    const eyeUV = player.getEyeScreenUV ? player.getEyeScreenUV() : [0.5, 0.30, canvas.clientWidth || 720, canvas.clientHeight || 960];
    const cssW = Math.max(1, eyeUV[2] || canvas.clientWidth || 720), cssH = Math.max(1, eyeUV[3] || canvas.clientHeight || 960);
    const refX = Math.max(60, Math.min(cssW * 0.34, cssH * 0.22)), upRefY = Math.max(50, eyeUV[1] * cssH * 0.65), downRefY = Math.max(70, Math.min(cssW * 0.48, cssH * 0.24));
    const dxPx = (lanTrack.x - eyeUV[0]) * cssW, dyPx = (eyeUV[1] - lanTrack.y) * cssH;
    gxTarget = Math.max(-1, Math.min(1, dxPx / refX));
    gyTarget = Math.max(-1, Math.min(1, dyPx / (dyPx > 0 ? upRefY : downRefY)));
    desiredEyeContact = 0.0;
  } else if (pointerActive && !override) {
    saccCx = curNx; saccCy = curNy; saccTx = curNx; saccTy = curNy;
    desiredEyeContact = touchGazeClock > 0 ? 0.0 : Math.max(0.15, Math.min(0.88, 1.0 - Math.hypot(targetNx, targetNy) * 0.65));
  } else if (!pointerActive && !override) {
    idleHeadClock -= dt;
    if (idleHeadClock <= 0) {
      idleHeadClock = 3.8 + Math.random() * 2.8;
      const ampX = speakingPreview ? 0.22 : 0.30, ampY = speakingPreview ? 0.09 : 0.12;
      idleHeadTx = (Math.random() - 0.5) * 2.0 * ampX;
      idleHeadTy = (Math.random() - 0.5) * 2.0 * ampY;
    }
    idleHeadCx = damp(idleHeadCx, idleHeadTx, 1.35, dt);
    idleHeadCy = damp(idleHeadCy, idleHeadTy, 1.35, dt);
    saccClock -= dt;
    if (saccClock <= 0) {
      if (Math.random() < (speakingPreview ? 0.95 : 0.92)) {
        idleFixMode = "viewer"; saccClock = 3.6 + Math.random() * 3.0;
        saccTx = (Math.random() - 0.5) * 0.07; saccTy = (Math.random() - 0.5) * 0.05;
      } else {
        idleFixMode = "glance"; saccClock = 0.75 + Math.random() * 0.45;
        saccTx = (Math.random() < 0.5 ? -1 : 1) * (0.16 + Math.random() * 0.14);
        saccTy = (Math.random() - 0.5) * 0.12;
      }
    }
    const sDamp = Math.min(1, dt * 16.0);
    saccCx += (saccTx - saccCx) * sDamp; saccCy += (saccTy - saccCy) * sDamp;
    gxTarget = saccCx; gyTarget = saccCy;
    desiredEyeContact = idleFixMode === "viewer" ? (speakingPreview ? 0.96 : 0.94) : 0.30;
  }
  if (override && override.mouse) {
    gxTarget = override.mouse[0]; gyTarget = override.mouse[1];
    desiredEyeContact = typeof override.eyeContact === "number" ? override.eyeContact : 0.0;
  }
  eyeContactWeight = override ? desiredEyeContact : damp(eyeContactWeight, desiredEyeContact, 4.2, dt);

  const poseSub = Math.max(1, Math.ceil(dt * 240)), poseDt = dt / poseSub;
  const eyeRate = override ? 35.87 : 14.0, headRate = override ? 19.71 : 5.2;
  const runLiveGestures = !override || Boolean(override.liveGestures);
  const hasOverrideMouse = Boolean(override && override.mouse);
  const mouseTarget = hasOverrideMouse ? (override.mouseGain ?? 1.0) : ((pointerActive || lanTrack) ? 1.0 : 0.0);
  if (!sm._gxInit) { sm._gxInit = true; sm._prevGx = gxTarget; sm._prevGy = gyTarget; }
  const gx0 = sm._prevGx, gy0 = sm._prevGy;
  for (let ps = 0; ps < poseSub; ps++) {
    const u = (ps + 1) / poseSub;
    curNx = damp(curNx, gx0 + (gxTarget - gx0) * u, eyeRate, poseDt);
    curNy = damp(curNy, gy0 + (gyTarget - gy0) * u, eyeRate, poseDt);
    const hgX = (!pointerActive && !lanTrack && !override && idleFixMode === "viewer") ? (idleHeadCx * 0.75 + curNx * 0.25) : curNx;
    const hgY = (!pointerActive && !lanTrack && !override && idleFixMode === "viewer") ? (idleHeadCy * 0.75 + curNy * 0.25) : curNy;
    headLagX = damp(headLagX, hgX, headRate, poseDt);
    headLagY = damp(headLagY, hgY, headRate, poseDt);
    mouseGainCur = (override && !hasOverrideMouse) ? 0.0 : damp(mouseGainCur, mouseTarget, 4.2, poseDt);
    if (runLiveGestures) {
      for (const k of Object.keys(gHold)) {
        if (gHold[k] > 0) gHold[k] = Math.max(0, gHold[k] - poseDt);
        const tgt = gHold[k] > 0 ? 1.0 : 0.0;
        gW[k] = damp(gW[k], tgt, tgt > gW[k] ? 4.8 : 2.6, poseDt);
      }
    }
  }
  sm._prevGx = gxTarget; sm._prevGy = gyTarget;
  if (jellyBody.happySmileHold > 0) jellyBody.happySmileHold = Math.max(0, jellyBody.happySmileHold - dt);

  const rad = Math.hypot(headLagX, headLagY);
  const cScale = rad > 1e-4 ? Math.tanh(rad * 1.12) / (Math.tanh(1.12) * rad) : 1.0;
  const sx = headLagX * cScale, sy = headLagY * cScale;
  const wp = runLiveGestures ? gW.pat : 0, wt = runLiveGestures ? gW.tap : 0;
  const wn = runLiveGestures ? gW.nod : 0, wl = runLiveGestures ? gW.tilt : 0;
  const curEntry = manifest.find(m => m.id === currentId) || null;
  const isStoic = curEntry?.mouthMood === "stoic" || curEntry?.mouthMood === "cool";
  const isMale = curEntry?.gender === "male";
  const tapDir = lastTapSide || 1;

  const gYaw = 2.8 * wp + tapDir * 4.4 * wt + 3.6 * wl;
  const gPitch = -3.4 * wp + 2.2 * wt - 4.8 * wn + 1.5 * wl;
  const gTilt = 4.6 * wp + tapDir * 3.4 * wt + 2.2 * wn - 4.8 * wl;
  const gBodyX = 0.8 * wp + tapDir * 1.4 * wt;
  const gBodyY = -1.2 * wp + 1.0 * wt - 2.0 * wn - 0.6 * wl;
  const gBodyZ = 1.4 * wp + tapDir * 1.2 * wt - 2.0 * wl;
  const gLean = 0.14 * wp - 0.08 * wt + 0.16 * wn + 0.12 * wl;
  const gBrowY = 0.22 * wp + 0.34 * wt + 0.22 * wn + 0.28 * wl;
  const gBrowAng = 0.24 * wp + 0.16 * wt + 0.12 * wn + 0.18 * wl;
  const gSmile = isMale ? (isStoic ? 0 : (0.24 * wp + 0.12 * wt + 0.20 * wn + 0.12 * wl)) : (0.65 * wp + 0.32 * wt + 0.58 * wn + 0.32 * wl);
  const gCheek = isMale ? 0 : (0.68 * wp + 0.28 * wt + 0.28 * wn + 0.20 * wl);
  const gHandLX = -0.30 * wp + 0.28 * wt + 0.32 * wn + 0.42 * wl;
  const gHandLY = -0.36 * wp - 0.18 * wt - 0.32 * wn - 0.18 * wl;
  const gHandRX = 0.24 * wp - 0.24 * wt - 0.26 * wn - 0.18 * wl;
  const gHandRY = -0.30 * wp - 0.16 * wt - 0.28 * wn + 0.12 * wl;

  const idleAlive = !override ? 1.0 : 0.0;
  const idleSpeakAtten = speakingPreview ? 0.22 : 1.0;
  const idleGazeGain = idleAlive * (1.0 - mouseGainCur) * (speakingPreview ? 0.42 : 0.78);
  const swayWaveHead = Math.sin(t * (2 * Math.PI / 6.8));
  const swayWaveBody = Math.sin(t * (2 * Math.PI / 6.8) - 0.18);
  const angX = sx * (16.5 * mouseGainCur + 12.5 * idleGazeGain) + idleAlive * idleSpeakAtten * (1.8 * swayWaveHead);
  const angY = (sy >= 0 ? sy * (6.2 * mouseGainCur + 4.8 * idleGazeGain) : sy * (10.5 * mouseGainCur + 7.5 * idleGazeGain)) + breathLag * 0.10 + idleAlive * idleSpeakAtten * (breathRaw - 0.5);
  const angZ = sx * (2.6 * mouseGainCur + 1.8 * idleGazeGain) + idleAlive * idleSpeakAtten * (1.15 * swayWaveHead);

  const use25d = !override || typeof override.voiceTime === "number";
  const bodyX = use25d ? (sx * (5.2 * mouseGainCur + 3.6 * idleGazeGain) + idleSpeakAtten * 0.95 * swayWaveBody) : 0.0;
  const bodyY = use25d ? (sy * (2.2 * mouseGainCur + 1.2 * idleGazeGain) + 0.55 * (breathRaw - 0.5)) : 0.0;
  const bodyZ = use25d ? (sx * (2.6 * mouseGainCur + 1.8 * idleGazeGain) + idleSpeakAtten * 0.75 * swayWaveBody) : 0.0;
  const bodyLean = use25d ? (-sy * 0.22 * mouseGainCur + 0.09 * (breathRaw - 0.5)) : 0.0;
  const armSwing = armLag * (use25d ? 0.075 : 0.03);
  const poiseInward = use25d ? (0.14 * Math.abs(sx) * mouseGainCur + 0.07 * (breathRaw - 0.5)) : 0.0;
  const idleHandLX = 0.07 * swayWaveBody - poiseInward, idleHandLY = -0.12 * (breathRaw - 0.5);
  const idleHandRX = -0.06 * swayWaveBody + poiseInward * 0.85, idleHandRY = -0.10 * (breathRaw - 0.5);
  const idleBrowY = idleAlive * (0.08 * (breathRaw - 0.5) + sy * 0.22 * (mouseGainCur + idleGazeGain));

  const vorX = -Math.max(-1, Math.min(1, sm.yaw / 20.0)) * 0.78 * eyeContactWeight;
  const vorY = -Math.max(-1, Math.min(1, sm.pitch / 16.0)) * 0.56 * eyeContactWeight;
  const eyeGainX = (override || lanTrack || touchGazeClock > 0) ? 0.92 : (pointerActive ? 0.90 : 0.72);
  const eyeGainY = (override || lanTrack || touchGazeClock > 0) ? 0.86 : (pointerActive ? 0.86 : 0.56);
  const maxEyeUp = override ? 0.94 : (pointerActive || lanTrack ? 0.94 : 0.44);
  const maxEyeDn = override ? 0.94 : (pointerActive || lanTrack ? 0.94 : 0.64);
  let eyeX = Math.max(-1, Math.min(1, curNx * eyeGainX + vorX + (idleAlive ? 0.022 * Math.sin(t * 1.7 + 0.4) * eyeContactWeight : 0)));
  let eyeY = Math.max(-maxEyeDn, Math.min(maxEyeUp, curNy * eyeGainY + vorY + (idleAlive ? 0.014 * Math.cos(t * 1.3) * eyeContactWeight : 0)));

  const lidGazeDelta = eyeY < 0 ? eyeY * 0.11 : eyeY * 0.045;
  const idleLidBase = idleAlive ? Math.max(0.92, Math.min(1.0, 0.99 + 0.01 * Math.sin(t * 0.55) + lidGazeDelta * 0.55)) : 1.0;
  let eyeL = idleLidBase, eyeR = idleLidBase;
  if (override && typeof override.eyeOpen === "number") { eyeL = eyeR = override.eyeOpen; }
  else {
    if (blinkPhase < 0) {
      blinkClock -= dt;
      if (blinkClock <= 0) { blinkPhase = 0; blinkPendingDouble = Math.random() < 0.25; blinkClock = 2.4 + Math.random() * 1.9; }
    }
    if (blinkPhase >= 0) {
      blinkPhase += dt;
      const evalBlink = (p) => p <= 0 ? 1 : p < 0.085 ? Math.max(0, 1 - Math.pow(p / 0.085, 1.45)) : p < 0.160 ? 0 : p < 0.315 ? Math.min(1, Math.pow((p - 0.160) / 0.155, 0.78)) : 1;
      eyeL = idleLidBase * evalBlink(blinkPhase);
      eyeR = idleLidBase * evalBlink(blinkPhase - 0.008);
      if (blinkPhase >= 0.34) {
        if (blinkPendingDouble) { blinkPendingDouble = false; blinkPhase = -0.16; blinkClock = 0.16; }
        else blinkPhase = -1;
      }
    }
  }

  const isRestrained = isStoic || isMale;
  const voiceMouthScale = typeof curEntry?.mouthScale === "number" ? curEntry.mouthScale : (isStoic ? 0.58 : (isMale ? 0.62 : 0.84));
  const voiceVowelScale = isRestrained ? 0.72 : 1.0;
  let mouthOpen = manualMouth, mouthForm = isStoic ? -0.10 : 0.0;
  let vA = 0, vI = 0, vU = 0, vE = 0, vO = 0, mFunnel = 0, mPucker = 0, mPress = 0, mJaw = 0;
  let actNodY = 0, actTiltZ = 0, actYawX = 0, actBodyX = 0, actBodyY = 0, actBodyZ = 0, actLean = 0;
  let actGazeX = 0, actGazeY = 0, actBrowY = 0, actBrowAng = 0, actBrowForm = 0, actSquint = 0, actCheek = 0;
  let actHandLX = 0, actHandLY = 0, actHandRX = 0, actHandRY = 0;
  let eyeSmile = isStoic ? 0.0 : (0.08 + 0.05 * breathRaw);

  const sampleTrack = (arr, tSec, fps) => {
    const fi = tSec * fps, i0 = Math.max(0, Math.min(arr.length - 1, Math.floor(fi))), i1 = Math.min(arr.length - 1, i0 + 1);
    const u = fi - Math.floor(fi);
    return arr[i0] * (1 - u) + arr[i1] * u;
  };
  let useVoiceTime = null, voiceEmotion = null;
  if (override && typeof override.voiceTime === "number" && voiceData) useVoiceTime = override.voiceTime;
  else if (voicePlaying && voiceData) {
    if (voiceAudio && voiceAudioStarted) {
      if (voiceAudio.ended) { stopVoiceActing(); setStatus(stT("有声演出完成", "Voice line finished")); }
      else if (!voiceAudio.paused && voiceAudio.currentTime > 0) { voiceClock = (voiceData.lead_in || 0) + voiceAudio.currentTime; useVoiceTime = Math.min(voiceData.duration, voiceClock); }
      else useVoiceTime = voiceData.lead_in || 0;
    } else {
      voiceClock += dt;
      if (voiceClock >= voiceData.duration) { stopVoiceActing(); setStatus(stT("有声演出完成", "Voice line finished")); }
      else useVoiceTime = voiceClock;
    }
  }
  const liveOut = override ? null : stepLiveFormantBridge(dt, t);
  if (liveOut && liveOut.active && useVoiceTime === null) {
    mouthOpen = liveOut.open; vA = liveOut.vA; vI = liveOut.vI; vU = liveOut.vU; vE = liveOut.vE; vO = liveOut.vO;
    mFunnel = liveOut.funnel; mPucker = liveOut.pucker; mJaw = liveOut.jaw; mouthForm = liveOut.form;
    actNodY = liveOut.nodY; actTiltZ = liveOut.tiltZ; actBodyZ = liveOut.bodyZ; actLean = liveOut.lean;
    actBrowY = liveOut.browY; actSquint = liveOut.squint; actCheek = liveOut.cheek;
    actHandLX = -0.14 * liveOut.presence; actHandRX = 0.12 * liveOut.presence;
    eyeSmile = isStoic ? (actSquint * 0.22) : (0.08 + actSquint * 0.55 + Math.max(0, mouthForm) * 0.35);
    mouthEl.value = mouthOpen.toFixed(2);
  } else if (useVoiceTime !== null && voiceData) {
    const tr = voiceData.tracks, vfps = voiceData.fps;
    const rawVoiceOpen = Math.max(0, Math.min(1, sampleTrack(tr.open, useVoiceTime, vfps)));
    mouthOpen = Math.pow(rawVoiceOpen, 1.06) * voiceMouthScale;
    if (isRestrained) mouthOpen = Math.min(0.48, mouthOpen);
    vA = sampleTrack(tr.A, useVoiceTime, vfps) * voiceVowelScale;
    vI = sampleTrack(tr.I, useVoiceTime, vfps) * voiceVowelScale;
    vU = sampleTrack(tr.U, useVoiceTime, vfps) * voiceVowelScale;
    vE = sampleTrack(tr.E, useVoiceTime, vfps) * voiceVowelScale;
    vO = sampleTrack(tr.O, useVoiceTime, vfps) * voiceVowelScale;
    mFunnel = sampleTrack(tr.funnel, useVoiceTime, vfps) * voiceVowelScale;
    mPucker = sampleTrack(tr.pucker, useVoiceTime, vfps) * voiceVowelScale;
    mPress = sampleTrack(tr.press, useVoiceTime, vfps);
    mJaw = sampleTrack(tr.jaw, useVoiceTime, vfps) * voiceMouthScale;
    mouthForm = sampleTrack(tr.form, useVoiceTime, vfps);
    actNodY = sampleTrack(tr.nodY, useVoiceTime, vfps) * 0.85;
    actTiltZ = sampleTrack(tr.tiltZ, useVoiceTime, vfps) * 0.82;
    actYawX = sampleTrack(tr.yawX, useVoiceTime, vfps) * 0.85;
    if (tr.bodyX) actBodyX = sampleTrack(tr.bodyX, useVoiceTime, vfps) * 0.95;
    if (tr.bodyY) actBodyY = sampleTrack(tr.bodyY, useVoiceTime, vfps) * 1.0;
    if (tr.bodyZ) actBodyZ = sampleTrack(tr.bodyZ, useVoiceTime, vfps) * 0.95;
    if (tr.bodyLean) actLean = sampleTrack(tr.bodyLean, useVoiceTime, vfps) * 1.0;
    if (tr.gazeX) actGazeX = sampleTrack(tr.gazeX, useVoiceTime, vfps) * 0.85;
    if (tr.gazeY) actGazeY = sampleTrack(tr.gazeY, useVoiceTime, vfps) * 0.85;
    actBrowY = sampleTrack(tr.browY, useVoiceTime, vfps);
    if (tr.browAngle) actBrowAng = sampleTrack(tr.browAngle, useVoiceTime, vfps);
    actBrowForm = sampleTrack(tr.browForm, useVoiceTime, vfps);
    actSquint = sampleTrack(tr.squint, useVoiceTime, vfps);
    if (tr.cheek) actCheek = sampleTrack(tr.cheek, useVoiceTime, vfps);
    if (tr.handLX) actHandLX = sampleTrack(tr.handLX, useVoiceTime, vfps);
    if (tr.handLY) actHandLY = sampleTrack(tr.handLY, useVoiceTime, vfps);
    if (tr.handRX) actHandRX = sampleTrack(tr.handRX, useVoiceTime, vfps);
    if (tr.handRY) actHandRY = sampleTrack(tr.handRY, useVoiceTime, vfps);
    if (!(override && typeof override.eyeOpen === "number")) {
      eyeL = sampleTrack(tr.eyeOpen, useVoiceTime, vfps);
      eyeR = sampleTrack(tr.eyeOpen, Math.max(0, useVoiceTime - 0.006), vfps);
    }
    const voSmile = tr.smile ? sampleTrack(tr.smile, useVoiceTime, vfps) : 0;
    eyeSmile = isStoic ? (actSquint * 0.25 + voSmile * 0.25) : (0.08 + actSquint * 0.55 + voSmile * 0.65);
    mouthEl.value = mouthOpen.toFixed(2);
    const em = sampleVoiceEmotion(voiceData, useVoiceTime);
    voiceEmotion = em?.mood ?? "neutral";
    if (em && em.idx !== lastVoiceEmoIdx) {
      lastVoiceEmoIdx = em.idx;
      if (!override && voicePlaying) showSubtitle(`${voiceData.voice} · ${stageLang === "en" ? em.mood : (EMOTION_LABELS[em.mood] || em.mood)}`, em.clause || voiceData.text);
    }
  } else if (manualMouth > 0.01) {
    mouthOpen = manualMouth; mJaw = manualMouth * 0.45;
  }

  if (!override && faceTrack && faceTrack.seen && !voicePlaying) {
    mouthOpen = faceTrack.mouth; mJaw = faceTrack.mouth * 0.35; mouthForm = faceTrack.smile;
    vA = vI = vU = vE = vO = 0; mFunnel = faceTrack.funnel; mPucker = faceTrack.pucker;
  }

  const safeDt0 = Math.max(dt, 1e-6);
  if (!dragPhys.init) { dragPhys.prevVX = player.view.x; dragPhys.prevVY = player.view.y; dragPhys.init = true; }
  let glideDx = 0, glideDy = 0;
  if (!drag && !pinch && (Math.abs(dragPhys.glideVx) > 2 || Math.abs(dragPhys.glideVy) > 2)) {
    const px = player.view.x, py = player.view.y;
    const cg = clampStageView(px + dragPhys.glideVx * safeDt0, py + dragPhys.glideVy * safeDt0);
    glideDx = cg.x - px; glideDy = cg.y - py;
    player.view.x = cg.x; player.view.y = cg.y;
    dragPhys.prevVX = player.view.x; dragPhys.prevVY = player.view.y;
    const gd = Math.exp(-16.0 * safeDt0);
    dragPhys.glideVx *= gd; dragPhys.glideVy *= gd;
    if (Math.hypot(dragPhys.glideVx, dragPhys.glideVy) < 2.5) dragPhys.glideVx = dragPhys.glideVy = 0;
  }
  if (override && Array.isArray(override.drag)) {
    player.view.x += Number(override.drag[0] || 0);
    player.view.y += Number(override.drag[1] || 0);
  }
  const viewScale = Math.max(0.25, player.layout ? player.layout().scale : (player.view.zoom || 1));
  const rawDxRig = (dragPhys.useFrameDelta ? (dragPhys.frameDx + glideDx) : (player.view.x - dragPhys.prevVX + glideDx)) / viewScale;
  const rawDyRig = (dragPhys.useFrameDelta ? (dragPhys.frameDy + glideDy) : (player.view.y - dragPhys.prevVY + glideDy)) / viewScale;
  if (!dragPhys.useFrameDelta) { dragPhys.prevVX = player.view.x; dragPhys.prevVY = player.view.y; }
  const rigScale = Math.max(1, (player.width || 1024) / 1024);
  const maxStepRig = Math.max(55 * rigScale, 3600 * rigScale * safeDt0);
  const instVx = Math.max(-maxStepRig, Math.min(maxStepRig, rawDxRig)) / safeDt0;
  const instVy = Math.max(-maxStepRig, Math.min(maxStepRig, rawDyRig)) / safeDt0;
  const dSub = Math.max(1, Math.ceil(safeDt0 * 240)), dDt = safeDt0 / dSub;
  const dAlpha = 1 - Math.exp(-dDt * 14.0), dw = 12.0, dz = 0.98;
  for (let ds = 0; ds < dSub; ds++) {
    dragPhys.vx += (instVx - dragPhys.vx) * dAlpha; dragPhys.vy += (instVy - dragPhys.vy) * dAlpha;
    dragPhys.lagVx += (dw * dw * (Math.tanh(dragPhys.vx / (240 * rigScale)) - dragPhys.lagX) - 2 * dz * dw * dragPhys.lagVx) * dDt;
    dragPhys.lagX = Math.max(-1.1, Math.min(1.1, dragPhys.lagX + dragPhys.lagVx * dDt));
    dragPhys.lagVy += (dw * dw * (Math.tanh(dragPhys.vy / (240 * rigScale)) - dragPhys.lagY) - 2 * dz * dw * dragPhys.lagVy) * dDt;
    dragPhys.lagY = Math.max(-1.1, Math.min(1.1, dragPhys.lagY + dragPhys.lagVy * dDt));
  }
  const dragNormX = dragPhys.lagX, dragNormY = dragPhys.lagY, dragMag = Math.min(1, Math.hypot(dragNormX, dragNormY));
  const gustEnv = Math.pow(0.5 + 0.5 * Math.sin(t * 0.48) * Math.cos(t * 0.29 + 0.65), 1.9);
  const breezeWave = 2.6 + 11.8 * gustEnv * (0.68 + 0.32 * Math.sin(t * 0.96 + 0.4)) + 3.2 * Math.sin(t * 1.42 + 1.2);
  const breeze = ((effBreezeOn ? breezeWave : 0) * (1 - 0.65 * dragMag) - dragNormX * 26.0 + lanWindX) * 0.45;
  const windY = ((effBreezeOn ? (-2.4 * Math.sin(t * 0.78 + 0.4) - 2.0 * gustEnv) : 0) * (1 - 0.65 * dragMag) + dragNormY * 18.0) * 0.45;
  player.wind(breeze, windY);

  const smoothOverride = Boolean(override && override.smooth);
  const ratePose = (override && !smoothOverride) ? 60.0 : (7.8 + 6.5 * dragMag);
  const rateHand = (override && !smoothOverride) ? 60.0 : (5.6 + 4.5 * dragMag);
  const rateExpr = (override && !smoothOverride) ? 60.0 : 6.5;
  const rateMouth = (override && !smoothOverride) ? 60.0 : 18.0;
  const ft = (!override && faceTrack && faceTrack.seen) ? faceTrack : null;
  const tgtHY = ft ? ft.yaw : (angX + actYawX + gYaw);
  const tgtHP = ft ? ft.pitch : (angY + actNodY + gPitch);
  const tgtHT = ft ? ft.roll : (angZ + actTiltZ + gTilt);
  const tgtBX = ft ? ft.yaw * 0.28 : (bodyX + actBodyX + actYawX * 0.18 + gBodyX - dragNormX * 0.22);
  const tgtBY = bodyY + actBodyY + actNodY * 0.18 + gBodyY;
  const tgtBZ = ft ? ft.roll * 0.35 : (bodyZ + actBodyZ + actTiltZ * 0.22 + gBodyZ - dragNormX * 0.16);
  const tgtLn = Math.max(-1, Math.min(1, bodyLean + actLean + gLean - dragNormY * 0.12));
  if (!sm._prevInit) { sm._prevInit = true; sm._pHY = tgtHY; sm._pHP = tgtHP; sm._pHT = tgtHT; sm._pBX = tgtBX; sm._pBY = tgtBY; sm._pBZ = tgtBZ; sm._pLn = tgtLn; }
  for (let ps = 0; ps < poseSub; ps++) {
    const u = (ps + 1) / poseSub;
    sm.headYaw = damp(sm.headYaw, sm._pHY + (tgtHY - sm._pHY) * u, ratePose, poseDt);
    sm.headPitch = damp(sm.headPitch, sm._pHP + (tgtHP - sm._pHP) * u, ratePose, poseDt);
    sm.headTilt = damp(sm.headTilt, sm._pHT + (tgtHT - sm._pHT) * u, ratePose, poseDt);
    sm.bodyX = damp(sm.bodyX, sm._pBX + (tgtBX - sm._pBX) * u, ratePose * 0.85, poseDt);
    sm.bodyY = damp(sm.bodyY, sm._pBY + (tgtBY - sm._pBY) * u, ratePose * 0.85, poseDt);
    sm.bodyZ = damp(sm.bodyZ, sm._pBZ + (tgtBZ - sm._pBZ) * u, ratePose * 0.85, poseDt);
    sm.lean = damp(sm.lean, sm._pLn + (tgtLn - sm._pLn) * u, ratePose * 0.85, poseDt);
  }
  sm._pHY = tgtHY; sm._pHP = tgtHP; sm._pHT = tgtHT; sm._pBX = tgtBX; sm._pBY = tgtBY; sm._pBZ = tgtBZ; sm._pLn = tgtLn;
  sm.yaw = sm.headYaw - dragNormX * 0.20;
  sm.pitch = sm.headPitch + dragNormY * 3.8;
  sm.tilt = sm.headTilt - dragNormX * 0.15;
  sm.handLX = damp(sm.handLX, Math.max(-1, Math.min(1, idleHandLX + actHandLX + gHandLX - dragNormX * 0.28)), rateHand, dt);
  sm.handLY = damp(sm.handLY, Math.max(-1, Math.min(1, idleHandLY + actHandLY + gHandLY - dragNormY * 0.22)), rateHand, dt);
  sm.handRX = damp(sm.handRX, Math.max(-1, Math.min(1, idleHandRX + actHandRX + gHandRX - dragNormX * 0.28)), rateHand, dt);
  sm.handRY = damp(sm.handRY, Math.max(-1, Math.min(1, idleHandRY + actHandRY + gHandRY - dragNormY * 0.22)), rateHand, dt);
  sm.armSwing = damp(sm.armSwing, Math.max(-1, Math.min(1, armSwing)), rateHand, dt);
  sm.gazeX = damp(sm.gazeX, Math.max(-1, Math.min(1, ft ? ft.gazeX : eyeX + (lanTrack ? 0 : actGazeX))), override ? 60.0 : (lanTrack || touchGazeClock > 0 ? 18.0 : 12.0), dt);
  sm.gazeY = damp(sm.gazeY, Math.max(-0.95, Math.min(0.95, ft ? ft.gazeY : eyeY + (lanTrack ? 0 : actGazeY))), override ? 60.0 : (lanTrack || touchGazeClock > 0 ? 18.0 : 12.0), dt);
  sm.browY = damp(sm.browY, ft ? ft.brow : (idleBrowY + actBrowY + gBrowY), rateExpr, dt);
  sm.browAng = damp(sm.browAng, actBrowAng + gBrowAng, rateExpr, dt);
  sm.browForm = damp(sm.browForm, actBrowForm, rateExpr, dt);
  sm.eyeSmile = damp(sm.eyeSmile, Math.min(1, eyeSmile + gSmile), rateExpr, dt);
  sm.squint = damp(sm.squint, Math.min(1, actSquint + gSmile * 0.25), rateExpr, dt);
  sm.cheek = damp(sm.cheek, Math.min(1, Math.max(0, (isMale ? 0 : actCheek) + gCheek + ((isStoic || isMale) ? 0 : 0.05 * breathRaw))), rateExpr * 0.7, dt);
  sm.mouthOpen = damp(sm.mouthOpen, mouthOpen, rateMouth, dt);
  sm.mouthForm = damp(sm.mouthForm, Math.max(-1, Math.min(1, mouthForm + gSmile * 0.45)), rateExpr, dt);
  sm.vA = damp(sm.vA, vA, rateMouth, dt); sm.vI = damp(sm.vI, vI, rateMouth, dt);
  sm.vU = damp(sm.vU, vU, rateMouth, dt); sm.vE = damp(sm.vE, vE, rateMouth, dt); sm.vO = damp(sm.vO, vO, rateMouth, dt);
  sm.mFunnel = damp(sm.mFunnel, mFunnel, rateMouth, dt); sm.mPucker = damp(sm.mPucker, mPucker, rateMouth, dt);
  sm.mPress = damp(sm.mPress, mPress, rateMouth, dt); sm.mJaw = damp(sm.mJaw, mJaw, rateMouth, dt);

  smVelYaw = damp(smVelYaw, Math.max(-55, Math.min(55, (sm.headYaw - prevYaw) / safeDt0)), 15.0, dt);
  prevYaw = sm.headYaw;

  const outYaw = Math.max(-19.5, Math.min(19.5, sm.yaw));
  const outPitch = Math.max(-13.0, Math.min(8.2, sm.pitch));
  const outTilt = Math.max(-9.5, Math.min(9.5, sm.tilt));
  const outBodyX = Math.max(-9, Math.min(9, sm.bodyX));
  const outBodyY = Math.max(-7, Math.min(7, sm.bodyY));
  const outBodyZ = Math.max(-8, Math.min(8, sm.bodyZ));

  player.setParameter("ParamAngleX", outYaw);
  player.setParameter("ParamAngleY", outPitch);
  player.setParameter("ParamAngleZ", outTilt);
  player.setParameter("ParamBodyAngleX", outBodyX);
  player.setParameter("ParamBodyAngleY", outBodyY);
  player.setParameter("ParamBodyAngleZ", outBodyZ);
  player.setParameter("ParamBodyLean", Math.max(-1, Math.min(1, sm.lean)));
  player.setParameter("ParamBreath", breathSoft);
  player.setParameter("ParamEyeBallX", sm.gazeX);
  player.setParameter("ParamEyeBallY", sm.gazeY);
  if (!override && faceTrack && faceTrack.seen) { eyeL = faceTrack.eyeL; eyeR = faceTrack.eyeR; }
  const blinkBoost = isJelly && jellyBody.happySmileHold > 0 ? 0.52 : (isJelly ? 0.22 : 0.0);
  player.setParameter("ParamEyeLOpen", eyeL);
  player.setParameter("ParamEyeROpen", eyeR);
  player.setParameter("ParamEyeLSmile", Math.min(1, sm.eyeSmile + Math.max(0, 1 - eyeL) * (0.28 + blinkBoost)));
  player.setParameter("ParamEyeRSmile", Math.min(1, sm.eyeSmile + Math.max(0, 1 - eyeR) * (0.28 + blinkBoost)));
  player.setParameter("ParamEyeLSquint", sm.squint);
  player.setParameter("ParamEyeRSquint", sm.squint);
  player.setParameter("ParamBrowLY", Math.max(-1, Math.min(1, sm.browY)));
  player.setParameter("ParamBrowRY", Math.max(-1, Math.min(1, sm.browY)));
  player.setParameter("ParamBrowLAngle", sm.browAng);
  player.setParameter("ParamBrowRAngle", sm.browAng);
  player.setParameter("ParamBrowLForm", sm.browForm);
  player.setParameter("ParamBrowRForm", sm.browForm);
  player.setParameter("ParamCheek", sm.cheek);
  const rawOpen = Math.max(0, Math.min(1, sm.mouthOpen));
  const vOnset = Math.min(1, Math.max(0, (rawOpen - 0.035) / 0.185));
  const vGate = vOnset * vOnset * (3 - 2 * vOnset);
  const roundAmt = Math.min(1, sm.vO * 0.55 + sm.vU * 0.50) * vGate;
  player.setParameter("ParamMouthOpenY", rawOpen);
  player.setParameter("ParamMouthForm", Math.max(isStoic ? -0.24 : -0.08, sm.mouthForm));
  player.setParameter("ParamA", sm.vA * 0.86 * vGate);
  player.setParameter("ParamI", sm.vI * 0.80 * vGate);
  player.setParameter("ParamU", sm.vU * 0.76 * vGate);
  player.setParameter("ParamE", sm.vE * 0.82 * vGate);
  player.setParameter("ParamO", sm.vO * 0.78 * vGate);
  player.setParameter("ParamMouthFunnel", Math.min(0.36, sm.mFunnel * 0.45 * vGate + roundAmt * 0.22));
  player.setParameter("ParamMouthPuckerWiden", Math.max(-0.22, Math.min(0.35, sm.mPucker * 0.45 * vGate - roundAmt * 0.12)));
  player.setParameter("ParamMouthPressLipOpen", sm.mPress * 0.65);
  player.setParameter("ParamJawOpen", Math.min(0.35, sm.mJaw * 0.40 * vGate));

  const speakPres = (liveOut && liveOut.active) ? liveOut.presence : (useVoiceTime !== null ? Math.min(1, sm.mouthOpen * 1.1) : 0);
  const depthTarget = use25d ? Math.max(-0.022, Math.min(0.036, 0.028 * wp + 0.020 * wn - 0.018 * wt + 0.014 * sm.lean + 0.012 * speakPres - sy * 0.012 * mouseGainCur)) : 0;
  sm.depthZ = override ? 0 : damp(sm.depthZ, depthTarget, 4.0, dt);
  if (!override && baseUserZoom > 0) player.view.zoom = baseUserZoom * (1.0 + sm.depthZ);

  player.update(dt);
  if (player.setLimbDrive) {
    player.setLimbDrive({
      active: advChk.checked && (!override || Boolean(override.limbs) || isJelly),
      rebound: noBStep ? 0 : -Math.cos(2 * breathAngle),
      breathRaw, dragNormX, velYaw: smVelYaw, bodyX: outBodyX, bodyZ: outBodyZ,
      headTilt: outTilt, mouthOpen: sm.mouthOpen,
      handLX: sm.handLX + (override?.armL || 0), handLY: sm.handLY,
      handRX: sm.handRX + (override?.armR || 0), handRY: sm.handRY,
      isJelly, jellySqVel: jellyBody.vsq, jellyBend: jellyBody.bend,
      tapW: wt, patW: wp, tapSide: lastTapSide, outYaw,
    });
  }
  if (player.k2d.hasExpressionGuide) {
    liveState.emotionTime = Math.max(0, liveState.emotionTime - dt);
    const liveMood = !override && liveState.emotionTime > 0 ? liveState.emotion : null;
    const speech = useVoiceTime !== null || liveOut?.active || manualMouth > 0.01;
    player.expression({
      mood: voiceEmotion ?? liveMood,
      event: voiceEmotion ? lastVoiceEmoIdx : liveState.emotionEvent,
      speech,
      weight: ft || (override && !override.acting && useVoiceTime === null) ? 0 : 1,
    });
  }
  if (player.setActingEnabled) player.setActingEnabled(!override || Boolean(override.acting));
  if (doDraw) { player.draw(); paintMotes(dt, t, true); }
}

const TARGET_FPS = INIT_QS.has("fps") ? Math.max(0, Number(INIT_QS.get("fps")) || 0) : 60;
const MIN_FRAME_MS = TARGET_FPS > 0 ? Math.max(0, 1000 / TARGET_FPS - 1.5) : 0;
let embedPaused = false, lastNow = 0, rafId = 0;
function rafLoop(now) {
  rafId = 0;
  if (document.hidden || embedPaused) return;
  if (MIN_FRAME_MS > 0 && lastNow > 0 && (now - lastNow) < MIN_FRAME_MS) { rafId = requestAnimationFrame(rafLoop); return; }
  try {
    if (directorRunning && player) {
      const tCpu0 = performance.now();
      const rawDt = lastNow > 0 ? Math.min(Math.max((now - lastNow) / 1000, 1 / 300), 0.05) : (1 / 60);
      lastNow = now;
      if (!dragPhys.init) { dragPhys.prevVX = player.view.x; dragPhys.prevVY = player.view.y; dragPhys.init = true; }
      dragPhys.frameDx = player.view.x - dragPhys.prevVX;
      dragPhys.frameDy = player.view.y - dragPhys.prevVY;
      dragPhys.prevVX = player.view.x; dragPhys.prevVY = player.view.y;
      dragPhys.useFrameDelta = true;
      stepDirector(rawDt, null, false);
      dragPhys.useFrameDelta = false;
      player.draw();
      paintMotes(rawDt, simTime, false);
      if (afterDrawHook) afterDrawHook();
      perfCpuSum += performance.now() - tCpu0; perfFrames++;
      if (now - perfLastReport >= 1000) {
        const fps = Math.round((perfFrames * 1000) / Math.max(1, now - perfLastReport));
        const cpuMs = (perfCpuSum / Math.max(1, perfFrames)).toFixed(2);
        if (player && !DPR_PINNED) {
          const want = player.maxDpr;
          if (fps < 42 && want > DPR_FLOOR) { player.maxDpr = DPR_FLOOR; dprGoodSec = 0; }
          else if (fps >= 56 && want < dprCap) {
            if (++dprGoodSec >= 3) { player.maxDpr = Math.min(dprCap, want + 0.5); dprGoodSec = 0; }
          } else dprGoodSec = 0;
        }
        const dprTag = player ? ` ${Math.min(window.devicePixelRatio || 1, player.maxDpr).toFixed(2)}x` : "";
        if (perfStatusPrefix && !voicePlaying) setStatus(`${perfStatusPrefix} · ${fps}fps (${cpuMs}ms)${dprTag}${perfRendererTag}`);
        perfFrames = 0; perfCpuSum = 0; perfLastReport = now;
      }
    }
  } catch (err) { console.error("[stage] rafLoop error:", err); }
  finally { if (!document.hidden && !embedPaused && !rafId) rafId = requestAnimationFrame(rafLoop); }
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { if (rafId) { cancelAnimationFrame(rafId); rafId = 0; } }
  else if (!rafId && !embedPaused) { lastNow = 0; perfFrames = 0; perfCpuSum = 0; perfLastReport = performance.now(); rafId = requestAnimationFrame(rafLoop); }
});
if (!document.hidden) rafId = requestAnimationFrame(rafLoop);

window.__step1999 = (dt, override, doDraw = true) => { directorRunning = false; stepDirector(dt, override, doDraw); };
window.__reset1999 = () => {
  directorRunning = false; simTime = 0; resetPhysicsState();
  if (player) {
    const cur = manifest.find(m => m.id === currentId);
    baseUserZoom = cur?.zoom ?? 1.10;
    player.view.zoom = baseUserZoom; player.view.x = 0; player.view.y = cur?.offsetY ?? 18;
    if (player.k2d && player.k2d.resetPhysics) player.k2d.resetPhysics();
  }
  pointerActive = false; targetNx = 0; targetNy = 0; touchGazeClock = 0; mouseIdleClock = 0;
};
window.__getStageStatus = () => ({
  currentId, hasPlayer: Boolean(player), rafActive: Boolean(rafId),
  loaderHidden: loaderEl ? loaderEl.classList.contains("hidden") : true,
  isMobile: IS_MOBILE, engine: "k2d",
});

const activePointers = new Map();
let lastTapInfo = { t: 0, x: 0, y: 0 };
function clampStageView(vx, vy) {
  const r = canvas.getBoundingClientRect();
  const vw = r.width || window.innerWidth || 390, vh = r.height || window.innerHeight || 844;
  const cur = manifest.find(m => m.id === currentId);
  const baseY = cur?.offsetY ?? 18, zf = Math.max(0.9, baseUserZoom || 1.0);
  const maxX = Math.max(120, vw * 0.42 * zf), maxUp = Math.max(130, vh * 0.36 * zf), maxDn = Math.max(130, vh * 0.40 * zf);
  return { x: Math.max(-maxX, Math.min(maxX, vx)), y: Math.max(baseY - maxUp, Math.min(baseY + maxDn, vy)) };
}
function resetStageView(msg = null) {
  if (!player) return;
  const cur = manifest.find(m => m.id === currentId);
  baseUserZoom = cur?.zoom ?? 1.10;
  player.view.zoom = baseUserZoom; player.view.x = 0; player.view.y = cur?.offsetY ?? 18;
  syncDragAnchor();
  pointerActive = false; targetNx = 0; targetNy = 0; touchGazeClock = 0; mouseIdleClock = 0;
  if (msg) setStatus(msg);
}
function startPinchFromPointers() {
  if (!player || activePointers.size < 2) return;
  const [p0, p1] = [...activePointers.values()];
  drag = null; dragPhys.glideVx = dragPhys.glideVy = 0;
  pinch = { dist0: Math.max(16, Math.hypot(p1.x - p0.x, p1.y - p0.y)), midX0: 0.5 * (p0.x + p1.x), midY0: 0.5 * (p0.y + p1.y), zoom0: baseUserZoom, vx0: player.view.x, vy0: player.view.y };
  for (const p of activePointers.values()) p.wasPinch = true;
}
function updatePointerGaze(e, isTouchHold = false) {
  const r = canvas.getBoundingClientRect();
  if (!r.width || !r.height) return;
  const u = Math.max(0.02, Math.min(0.98, (e.clientX - r.left) / r.width));
  const v = Math.max(0.02, Math.min(0.98, (e.clientY - r.top) / r.height));
  pointerActive = true;
  const eyeUV = player?.getEyeScreenUV ? player.getEyeScreenUV() : [0.5, 0.28, r.width, r.height];
  const cssW = Math.max(1, eyeUV[2] || r.width), cssH = Math.max(1, eyeUV[3] || r.height);
  const refX = Math.max(60, Math.min(cssW * 0.36, cssH * 0.24));
  const upRefY = Math.max(50, eyeUV[1] * cssH * 0.72);
  const downRefY = Math.max(80, Math.min(cssW * 0.56, cssH * 0.30));
  const dxPx = (u - eyeUV[0]) * cssW;
  const dyPx = (eyeUV[1] - v) * cssH;
  targetNx = Math.max(-1, Math.min(1, dxPx / refX));
  targetNy = Math.max(-1, Math.min(1, dyPx / (dyPx > 0 ? upRefY : downRefY)));
  if (isTouchHold || e.pointerType === "touch") {
    touchGazeClock = 7.5;
    if (relightStudio && relightStudio.setPointerUV) relightStudio.setPointerUV(u, v, true);
  } else {
    mouseIdleClock = 1.6;
  }
}

canvas.addEventListener("touchstart", (e) => { if (e.cancelable) e.preventDefault(); }, { passive: false });
canvas.addEventListener("touchmove", (e) => { if (e.cancelable) e.preventDefault(); }, { passive: false });
canvas.addEventListener("gesturestart", (e) => e.preventDefault(), { passive: false });
canvas.addEventListener("gesturechange", (e) => e.preventDefault(), { passive: false });
canvas.onpointerdown = (e) => {
  if (!player) return;
  if (e.pointerType === "mouse" && e.button !== 0) return;
  const nowT = performance.now();
  try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
  activePointers.set(e.pointerId, { id: e.pointerId, x: e.clientX, y: e.clientY, startX: e.clientX, startY: e.clientY, startT: nowT, pointerType: e.pointerType || "mouse", wasPinch: false });
  dragPhys.glideVx = dragPhys.glideVy = dragPhys.ptrVx = dragPhys.ptrVy = 0;
  if (activePointers.size >= 2) { startPinchFromPointers(); return; }
  updatePointerGaze(e, e.pointerType === "touch");
  drag = { x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, lastT: nowT, vx: player.view.x, vy: player.view.y, moved: false, wasPinch: false, pointerId: e.pointerId, pointerType: e.pointerType || "mouse" };
};
canvas.onpointermove = (e) => {
  if (!player) return;
  const rec = activePointers.get(e.pointerId);
  if (rec) { rec.x = e.clientX; rec.y = e.clientY; }
  if (pinch && activePointers.size >= 2) {
    const [p0, p1] = [...activePointers.values()];
    const dist = Math.max(16, Math.hypot(p1.x - p0.x, p1.y - p0.y));
    const midX = 0.5 * (p0.x + p1.x), midY = 0.5 * (p0.y + p1.y);
    const nextZoom = Math.max(0.55, Math.min(3.2, pinch.zoom0 * (dist / pinch.dist0)));
    const sr = nextZoom / Math.max(0.01, pinch.zoom0);
    const r = canvas.getBoundingClientRect();
    const clamped = clampStageView(pinch.vx0 * sr + (midX - pinch.midX0) + (pinch.midX0 - (r.left + r.width * 0.5)) * (1 - sr) * 0.45, pinch.vy0 * sr + (midY - pinch.midY0) + (pinch.midY0 - (r.top + r.height * 0.5)) * (1 - sr) * 0.45);
    baseUserZoom = nextZoom; player.view.zoom = baseUserZoom * (1 + (sm.depthZ || 0));
    player.view.x = clamped.x; player.view.y = clamped.y;
    touchGazeClock = Math.max(touchGazeClock, 1.8);
    return;
  }
  if (drag && e.pointerId === drag.pointerId) {
    const isTouch = drag.pointerType === "touch";
    const deadzone = isTouch ? 8 : 5;
    if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > deadzone) {
      drag.moved = true; drag.x = e.clientX; drag.y = e.clientY;
      drag.vx = player.view.x; drag.vy = player.view.y;
      drag.lastX = e.clientX; drag.lastY = e.clientY; drag.lastT = performance.now();
    }
    if (drag.moved) {
      const nowT = performance.now();
      const dtPtr = Math.max(0.004, Math.min(0.08, (nowT - drag.lastT) / 1000));
      const dxPtr = e.clientX - drag.lastX, dyPtr = e.clientY - drag.lastY;
      dragPhys.ptrVx = dragPhys.ptrVx * 0.45 + (dxPtr / dtPtr) * 0.55;
      dragPhys.ptrVy = dragPhys.ptrVy * 0.45 + (dyPtr / dtPtr) * 0.55;
      drag.lastX = e.clientX; drag.lastY = e.clientY; drag.lastT = nowT;
      if (!isTouch) {
        const clamped = clampStageView(drag.vx + (e.clientX - drag.x), drag.vy + (e.clientY - drag.y));
        player.view.x = clamped.x; player.view.y = clamped.y;
        if (player.applyDrag) player.applyDrag(dxPtr, dyPtr, dtPtr);
      }
    }
    updatePointerGaze(e, isTouch);
    return;
  }
  if (e.pointerType !== "touch") updatePointerGaze(e, false);
};
function endPointer(e, canceled = false) {
  const pid = e?.pointerId, rec = pid != null ? activePointers.get(pid) : null;
  if (pid != null) { activePointers.delete(pid); try { canvas.releasePointerCapture(pid); } catch (_) {} }
  if (pinch) {
    if (activePointers.size >= 2) { startPinchFromPointers(); return; }
    pinch = null;
    if (activePointers.size === 1 && player) {
      const rem = [...activePointers.values()][0];
      drag = { x: rem.x, y: rem.y, lastX: rem.x, lastY: rem.y, lastT: performance.now(), vx: player.view.x, vy: player.view.y, moved: true, wasPinch: true, pointerId: rem.id, pointerType: rem.pointerType };
    }
    return;
  }
  if (!drag || (pid != null && drag.pointerId !== pid)) return;
  const d = drag; drag = null;
  if (canceled) return;
  if (d.moved && player) {
    if (d.pointerType !== "touch" && (performance.now() - d.lastT) < 95 && !d.wasPinch) {
      dragPhys.glideVx = Math.max(-340, Math.min(340, dragPhys.ptrVx * 0.28));
      dragPhys.glideVy = Math.max(-340, Math.min(340, dragPhys.ptrVy * 0.28));
    }
  } else if (!d.moved && !d.wasPinch && !(rec?.wasPinch) && player && e) {
    const nowT = performance.now();
    if ((nowT - lastTapInfo.t < 300) && (Math.hypot(e.clientX - lastTapInfo.x, e.clientY - lastTapInfo.y) < 34)) {
      lastTapInfo = { t: 0, x: 0, y: 0 };
      resetStageView(stT("双击已重置视角", "View reset (double-tap)"));
      return;
    }
    lastTapInfo = { t: nowT, x: e.clientX, y: e.clientY };
    updatePointerGaze(e, d.pointerType === "touch");
    if (d.pointerType !== "touch") {
      const r = canvas.getBoundingClientRect();
      const rx = (e.clientX - r.left) / r.width, ry = (e.clientY - r.top) / r.height;
      const onFaceCenter = Math.abs(rx - 0.5) < 0.14 && ry > 0.12 && ry < 0.36;
      if (onFaceCenter) {
        const sideS = rx < 0.5 ? -1 : 1;
        triggerGesture("pat", 1.6, rx);
        if (player.k2d?.triggerActing) player.k2d.triggerActing(ry < 0.24 ? "pat" : "cheek", sideS);
      }
    }
  }
}
window.addEventListener("pointerup", (e) => endPointer(e, false));
window.addEventListener("pointercancel", (e) => endPointer(e, true));
canvas.onpointerleave = (e) => {
  if ((e && e.pointerType === "touch") || touchGazeClock > 0) return;
  pointerActive = false; targetNx = 0; targetNy = 0; mouseIdleClock = 0;
  idleFixMode = "viewer"; saccTx = 0; saccTy = 0;
};
canvas.onwheel = (e) => {
  if (!player) return;
  e.preventDefault();
  baseUserZoom = Math.max(0.55, Math.min(3.6, baseUserZoom * Math.exp(-e.deltaY * 0.0012)));
  player.view.zoom = baseUserZoom * (1 + (sm.depthZ || 0));
  const c = clampStageView(player.view.x, player.view.y);
  player.view.x = c.x; player.view.y = c.y;
};

window.__getTouchState = () => ({
  activeCount: activePointers.size, hasPinch: Boolean(pinch), hasDrag: Boolean(drag),
  baseUserZoom: +(baseUserZoom || 0).toFixed(3),
  viewX: player ? +player.view.x.toFixed(2) : 0, viewY: player ? +player.view.y.toFixed(2) : 0,
  pointerActive, touchGazeClock: +touchGazeClock.toFixed(2),
  targetNx: +targetNx.toFixed(3), targetNy: +targetNy.toFixed(3),
  gazeX: +sm.gazeX.toFixed(3), gazeY: +sm.gazeY.toFixed(3),
  relight: relightStudio?.getLanternState?.() || null,
});

document.getElementById("btn-reset").onclick = () => resetStageView(stT("已重置视角", "View reset"));
const langBtn = document.getElementById("btn-lang");
if (langBtn) langBtn.onclick = () => applyStageLang(stageLang === "en" ? "zh" : "en", true);
let backdropId = "studio";
function setBackdrop(id) {
  backdropId = ["studio", "slate", "paper"].includes(id) ? id : "studio";
  document.body.classList.remove("bg-slate", "bg-paper");
  if (backdropId === "slate") document.body.classList.add("bg-slate");
  if (backdropId === "paper") document.body.classList.add("bg-paper");
}

const faceBtn = document.getElementById("btn-face"), facePip = document.getElementById("face-pip"), facePipSt = document.getElementById("face-pip-st");
let faceStop = null;
const ftClamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const ftEyeOpen = (blink) => 1 - ftClamp((blink - 0.28) / 0.34, 0, 1);
function onFaceFrame(f) {
  const st = faceTrack; if (!st) return;
  if (!f) { if (++st.missing > 12) { st.seen = false; facePipSt.textContent = stT("没看到脸", "No face detected"); } return; }
  if (!st.seen) facePipSt.textContent = stT("面捕中 · 点画面重校准", "Tracking · Tap to recalibrate");
  st.missing = 0; st.raw = f;
  if (st.calib < 30) {
    const n = st.neutral, k = 1 / (st.calib + 1);
    n.yaw += (f.yaw - n.yaw) * k; n.pitch += (f.pitch - n.pitch) * k; n.roll += (f.roll - n.roll) * k; n.brow += (f.browUp - n.brow) * k;
    st.calib++; facePipSt.textContent = stT("保持正脸，校准中…", "Hold neutral, calibrating…"); return;
  }
  const n = st.neutral;
  const tgt = {
    yaw: ftClamp(-(f.yaw - n.yaw) * 1.1, -24, 24), pitch: ftClamp(-(f.pitch - n.pitch) * 0.9, -11, 8), roll: ftClamp(-(f.roll - n.roll), -10, 10),
    eyeL: ftEyeOpen(f.blinkUserR), eyeR: ftEyeOpen(f.blinkUserL),
    mouth: ftClamp((f.jaw - 0.05) * 2.3, 0, 1), smile: ftClamp(f.smile * 1.3 - 0.1, -0.3, 1),
    funnel: ftClamp(f.funnel * 1.4, 0, 1), pucker: ftClamp(f.pucker * 1.4, 0, 1),
    gazeX: ftClamp(-f.lookX * 1.4, -0.9, 0.9), gazeY: ftClamp(f.lookY * 1.3, -0.7, 0.7), brow: ftClamp((f.browUp - n.brow) * 1.6, -0.5, 0.8),
  };
  for (const [k, v] of Object.entries(tgt)) {
    const rate = k.startsWith("eye") ? 0.75 : (k === "mouth" ? 0.6 : 0.45);
    st[k] = st.seen ? st[k] + (v - st[k]) * rate : v;
  }
  if (typeof f.cx === "number" && !drag && !pinch && touchGazeClock <= 0) {
    const vx = Math.max(-1, Math.min(1, (0.5 - f.cx) * 3.0));
    const vy = Math.max(-1, Math.min(1, (0.46 - f.cy) * 2.6));
    st.lookNx = st.seen ? st.lookNx + (vx - st.lookNx) * 0.35 : vx;
    st.lookNy = st.seen ? st.lookNy + (vy - st.lookNy) * 0.35 : vy;
    pointerActive = true;
    targetNx = st.lookNx;
    targetNy = st.lookNy;
  }
  st.seen = true; facePipSt.textContent = stT("面捕中 · 点画面重校准", "Tracking · Tap to recalibrate");
}
async function toggleFaceTrack() {
  if (faceStop) { faceStop(); faceStop = null; faceTrack = null; facePip.classList.remove("on"); faceBtn.classList.remove("active"); return; }
  faceTrack = { seen: false, missing: 0, calib: 0, lookNx: 0, lookNy: 0, neutral: { yaw: 0, pitch: 0, roll: 0, brow: 0 } };
  facePip.classList.add("on"); faceBtn.classList.add("active");
  facePipSt.textContent = stT("准备面捕模型…", "Preparing face model…");
  const mb = (n) => (n / 1048576).toFixed(1);
  const onFaceProgress = (loaded, total) => {
    if (!faceTrack) return;
    facePipSt.textContent = total > 0
      ? stT(`下载面捕模型 ${mb(loaded)} / ${mb(total)} MB`, `Face model ${mb(loaded)} / ${mb(total)} MB`)
      : stT(`下载面捕模型 ${mb(loaded)} MB`, `Face model ${mb(loaded)} MB`);
  };
  try { faceStop = await (await import("../face-track.js?v=10.1.0")).startFaceTrack(facePip.querySelector("video"), onFaceFrame, onFaceProgress); }
  catch (err) {
    const camDenied = err && (err.cause === "camera" || /denied|notallowed|notfound|permission/i.test(String(err && (err.name || err.message))));
    facePipSt.textContent = camDenied
      ? stT("摄像头被拒绝或不可用", "Camera denied or unavailable")
      : stT("面捕模型加载失败", "Face model failed to load");
    setStatus(stT("面捕启动失败：", "Face tracking failed: ") + (err && err.message ? err.message : err));
    faceTrack = null; faceBtn.classList.remove("active"); setTimeout(() => facePip.classList.remove("on"), 3200);
  }
}
if (faceBtn) faceBtn.onclick = toggleFaceTrack;

const gyroBtn = document.getElementById("btn-gyro");
let gyroGaze = null;
let gyroNx = 0, gyroNy = 0;
function applyGyroGaze(nx, ny, degVx = 0, degVy = 0) {
  gyroNx = nx; gyroNy = ny;
  if (gyroBtn && gyroBtn.textContent !== stT("跟随手机", "Following")) syncGyroBtn();
  if (touchGazeClock > 0 || drag || pinch) return;
  pointerActive = true;
  targetNx = nx;
  targetNy = ny;
  if (relightStudio && relightStudio.setPointerUV) {
    relightStudio.setPointerUV(0.5 + nx * 0.34, 0.42 - ny * 0.22, true);
  }
  if (!player) return;
  const now = performance.now();
  const dt = gyroLastT ? Math.max(0.004, Math.min(0.08, (now - gyroLastT) / 1000)) : 1 / 60;
  gyroLastT = now;
  if (player.applyDrag && (Math.abs(degVx) > 6 || Math.abs(degVy) > 6)) {
    player.applyDrag(degVx * 0.14, degVy * 0.06, dt);
  }
}
function syncGyroBtn() {
  if (!gyroBtn) return;
  const on = Boolean(gyroGaze && gyroGaze.isRunning());
  const live = on && gyroGaze.hasReadings();
  gyroBtn.classList.toggle("active", on);
  gyroBtn.textContent = on
    ? (live ? stT("跟随手机", "Following") : stT("等待传感器", "Waiting…"))
    : stT("陀螺仪", "Gyro");
}
function ensureGyro() {
  if (!gyroGaze) {
    gyroGaze = createGyroGaze({
      onGaze: applyGyroGaze,
      onLost: () => { setStatus(stT("没读到陀螺仪数据", "No gyroscope readings")); },
    });
  }
  return gyroGaze;
}
const gyroWanted = () => { try { return localStorage.getItem("l2d_gyro") !== "0"; } catch (_) { return true; } };
const setGyroWanted = (on) => { try { localStorage.setItem("l2d_gyro", on ? "1" : "0"); } catch (_) {} };
async function autoStartGyro() {
  if (!IS_MOBILE || !gyroSupported() || EMBED_PAGE || !gyroWanted()) return;
  ensureGyro();
  if (gyroNeedsPermission()) {
    const arm = async () => {
      document.removeEventListener("pointerup", arm);
      if (!gyroWanted() || gyroGaze.isRunning()) return;
      await gyroGaze.start();
      syncGyroBtn();
    };
    document.addEventListener("pointerup", arm, { once: true });
    return;
  }
  await gyroGaze.start();
  syncGyroBtn();
}
async function toggleGyro() {
  ensureGyro();
  if (gyroGaze.isRunning()) {
    gyroGaze.stop();
    pointerActive = false; targetNx = 0; targetNy = 0;
    setGyroWanted(false);
    syncGyroBtn();
    return;
  }
  setGyroWanted(true);
  const ok = await gyroGaze.start();
  syncGyroBtn();
  if (!ok) {
    showError(stT("陀螺仪没拿到权限：iOS 在「设置 → Safari → 动作与方向访问」里打开后再试",
                  "Motion access was declined: turn on Settings → Safari → Motion & Orientation Access, then try again"));
    setTimeout(() => showError(""), 6000);
    return;
  }
  setStatus(stT("举着手机转一转，她会跟着看你", "Tilt the phone and she follows you"));
  setMoreDrawerOpen(false);
  setTimeout(() => {
    if (gyroGaze && gyroGaze.isRunning() && !gyroGaze.hasReadings()) {
      showError(stT("没收到陀螺仪数据：这台设备或浏览器可能不提供方向传感器",
                    "No motion readings: this device or browser is not reporting orientation"));
      setTimeout(() => showError(""), 6000);
    }
  }, 2500);
}
if (gyroBtn && gyroSupported() && IS_MOBILE) {
  gyroBtn.hidden = false;
  gyroBtn.onclick = toggleGyro;
}
autoStartGyro();
facePip.onclick = () => { if (faceTrack) { faceTrack.calib = 0; faceTrack.neutral = { yaw: 0, pitch: 0, roll: 0, brow: 0 }; } };

const moreDrawer = document.getElementById("more-drawer"), moreBtn = document.getElementById("btn-more-toggle");
function setMoreDrawerOpen(open) {
  if (!moreBtn || !moreDrawer) return;
  moreDrawer.classList.toggle("open", open);
  moreBtn.classList.toggle("active", open);
  moreBtn.setAttribute("aria-expanded", open ? "true" : "false");
  moreBtn.textContent = open ? stT("收起", "Less") : stT("更多", "More");
  if (open) closeOtherSheets("more");
}
if (moreBtn && moreDrawer) {
  moreBtn.onclick = () => setMoreDrawerOpen(!moreDrawer.classList.contains("open"));
  canvas.addEventListener("pointerdown", () => { if (moreDrawer.classList.contains("open")) setMoreDrawerOpen(false); });
}

applyStageLang(stageLang, false);

try {
  const res = await fetch("./manifest.json?v=" + Date.now());
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  manifest = await res.json();
  const visibleEntries = manifest.filter((e) => !e.hidden);
  for (const entry of visibleEntries) {
    const b = document.createElement("button");
    b.className = "btn char-btn";
    b.dataset.id = entry.id;
    b.textContent = charLabel(entry);
    b.onclick = () => loadCharacter(entry);
    tabsEl.appendChild(b);
  }
  const IS_EMBED = EMBED_PAGE;
  let embedMode = INIT_QS.get("mode") || "hair";
  if (IS_EMBED) { document.body.classList.add("embed-mode"); breezeOn = true; }
  setPhysicsStyle(INIT_QS.get("style") === "elegant" || INIT_QS.get("jelly") === "0" ? "elegant" : "jelly");

  relightStudio = mountRelightStudio({
    stageWrap: document.getElementById("stage-wrap"),
    toggleBtn: document.getElementById("btn-relight"),
    getPlayer: () => player,
    getLang: () => stageLang,
    isEmbed: EMBED_PAGE,
    onBarOpen: () => closeOtherSheets("light"),
    onLayerSolo: (id) => syncLayerButtons(id),
    getBackdrop: () => backdropId,
    setBackdrop,
    getBreeze: () => breezeOn,
    toggleBreeze: () => setBreeze(!breezeOn),
  });
  relightStudio.setLang(stageLang);
  renderLayerButtons();

  const reqChar = INIT_QS.get("char");
  const init = (reqChar && manifest.find(m => m.id === reqChar)) || visibleEntries[0] || manifest[0];
  if (init) await loadCharacter(init);
  else hideStageLoader();

  mountDebugOverlay({
    IS_EMBED, qs: INIT_QS,
    getLang: () => stageLang,
    onLangChange: (cb) => { stageOverlayLangCb = cb; },
    getEmbedMode: () => embedMode, setEmbedMode: (m) => { embedMode = m; },
    getPlayer: () => player,
    setPhysicsStyle,
    setTalking: (v) => { talking = v; },
    getCurrentEntry: () => manifest.find(x => x.id === currentId),
    getCurrentId: () => currentId,
    setBaseUserZoom: (z) => { baseUserZoom = z; },
    syncDragAnchor,
    resetPointer: () => { pointerActive = false; targetNx = 0; targetNy = 0; touchGazeClock = 0; },
    isDirectorRunning: () => directorRunning,
    setPerspGaze: (nx, ny) => { pointerActive = true; touchGazeClock = 4.0; targetNx = nx; targetNy = ny; },
    setAfterDrawHook: (fn) => { afterDrawHook = fn; },
    triggerGesture,
    controlVoice: (lang) => startVoiceLang(lang),
    onRigReady: () => {},
    setEmbedPaused: (paused) => {
      embedPaused = paused;
      if (embedPaused) { if (rafId) { cancelAnimationFrame(rafId); rafId = 0; } }
      else if (!rafId && !document.hidden) { lastNow = 0; rafId = requestAnimationFrame(rafLoop); }
    },
  });
} catch (err) {
  hideStageLoader();
  showError(stT("舞台清单加载失败: ", "Failed to load manifest: ") + err);
  setStatus(stT("加载失败", "Load failed"));
}
