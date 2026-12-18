const EMOTION_LABELS = {
  calm: "从容", warm: "温柔", smile: "浅笑", playful: "轻俏",
  shy: "害羞", curious: "好奇", emphasis: "笃定", poetic: "诗意",
  amused: "莞尔", teasing: "打趣", serious: "认真",
};
const TXT = [
  ["btn-relight", "场景", "Scene"], ["btn-lang", "EN", "中文"],
  ["loader-title", "正在唤醒 Live2D 角色…", "Waking Live2D character…"],
  ["loader-sub", "准备 WebGPU 与物理引擎", "Preparing WebGPU & physics engine"],
  ["drop-title", "松开载入本地 .k2d 模型", "Drop a local .k2d bundle"],
  ["drop-sub", "纯浏览器本地解码，不会上传", "Decoded locally in browser, never uploaded"],
  ["live-title-txt", "实时语音对话 · 共振峰口型桥", "Voice Chat · Formant Lip-Sync Bridge"],
  ["btn-live-close", "收起", "Close"], ["lbl-live-provider", "通道", "Mode"],
  ["lbl-live-model", "模型", "Model"], ["lbl-live-voice", "声线", "Voice"],
  ["lbl-live-mic", "开启麦克风对讲", "Enable microphone"], ["btn-live-send", "发送", "Send"],
  ["lbl-act", "交互", "Actions"], ["btn-reset", "重置视角", "Reset View"],
  ["btn-nod", "点头", "Nod"], ["btn-tilt", "歪头", "Tilt"], ["btn-blink", "眨眼", "Blink"],
  ["lbl-layer", "分层", "Layers"], ["lbl-debug", "调试", "Debug"],
  ["btn-debug-rig", "骨骼线", "Rig"], ["btn-advanced", "高级控制台", "Advanced"],
  ["lbl-mouth", "口型", "Mouth"], ["lbl-export", "导出", "Export"],
  ["model-dl", "下载 .k2d 模型", "Download .k2d model"], ["lbl-adv", "物理", "Physics"],
  ["lbl-voice", "配音", "Voice"], ["btn-voice", "中文", "ZH"], ["btn-voice-en", "英文", "EN"],
  ["lbl-rt", "实时", "Live"], ["btn-live-toggle", "语音对话", "Voice Chat"],
  ["btn-face", "面部捕捉", "Face Capture"],
];
const TITLES = [
  ["btn-back-wf", "返回工作流介绍页", "Back to the workflow overview"],
  ["btn-relight", "挑选环境、画风与氛围", "Pick the environment, the style and the mood"],
  ["btn-live-demo", "无需麦克风与 API Key，直接合成 A-I-U-E-O 共振峰音频驱动实时口型", "No mic or API key required: synthesize A-I-U-E-O formants to drive live lip-sync"],
  ["btn-debug-rig", "显示 21 骨骨架、4 节发丝行波链、3D 球颅枢轴、双杯钢圈与饰品支点", "Show the 21-bone skeleton, 4-node hair chains, 3D head pivot, cup underwires and accessory pendulums"],
  ["btn-advanced", "展开高级调试与直播控制台（表情、光学、物理、姿态、本地 .k2d 与 OBS）", "Open Advanced console (expressions, optics, physics, pose, local .k2d & OBS)"],
  ["btn-voice", "播放中文配音台词", "Play the Chinese voice line"],
  ["btn-voice-en", "播放英文配音台词", "Play the English voice line"],
  ["btn-live-toggle", "打开 Live 实时语音对话面板", "Open the live voice chat panel"],
  ["btn-gyro", "手机倾斜时角色跟着看向你，像隔着一扇窗", "Tilt the phone and she keeps looking at you, as if through a window"],
  ["btn-face", "摄像头让她看着你：跟随你的位置、转头、眨眼和张嘴。首次约 13MB 模型，点了才下载，视频只在本机处理", "The webcam keeps her looking at you: your position, head turns, blinks and mouth. ~13MB model on first use, fetched only when you ask, video stays on your machine"],
];
const VOICES = [
  ["shimmer (柔和女声)", "shimmer (soft female)"], ["coral (温暖灵动)", "coral (warm lively)"],
  ["sage (沉静知性)", "sage (calm poised)"], ["alloy (中性清澈)", "alloy (clear neutral)"],
];
let stageLang = (() => {
  const ul = (new URLSearchParams(location.search).get("lang") || "").toLowerCase();
  if (ul === "en" || ul === "zh") return ul;
  try {
    const sv = localStorage.getItem("l2d_lang");
    if (sv === "en" || sv === "zh") return sv;
  } catch (_) {}
  return "zh";
})();
const stT = (zh, en) => (stageLang === "en" ? en : zh);
const charLabel = (entry) => (!entry ? "" : stageLang === "en" ? (entry.labelEn || entry.id) : entry.label.replace(/\s*\(.*?\)/g, ""));
function updateCharCredit(entry) {
  const el = document.getElementById("char-credit");
  if (!el) return;
  const txt = entry ? (stageLang === "en" ? (entry.creditEn || "") : (entry.creditZh || "")) : "";
  el.textContent = txt;
  el.classList.toggle("on", Boolean(txt));
}

function translateStage(lang, persist, { faceTrack, liveState, gyroRunning }) {
  stageLang = lang === "en" ? "en" : "zh";
  if (persist) { try { localStorage.setItem("l2d_lang", stageLang); } catch (_) {} }
  const en = stageLang === "en", $ = (id) => document.getElementById(id);
  document.documentElement.lang = en ? "en" : "zh-CN";
  document.title = stT("Live2D Forge · 实时 WebGPU 互动舞台", "Live2D Forge · Live WebGPU Stage");
  const bwf = $("btn-back-wf");
  if (bwf) bwf.href = en ? "../?lang=en" : "../";
  for (const [id, zh, enT] of TXT) { const n = $(id); if (n) n.textContent = en ? enT : zh; }
  for (const [id, zh, enT] of TITLES) { const n = $(id); if (n) n.title = en ? enT : zh; }
  if (!faceTrack) { const n = $("face-pip-st"); if (n) n.textContent = stT("面捕启动中…", "Starting face tracking…"); }
  const lk = $("live-key");
  if (lk) lk.placeholder = stT("AIza... 或 sk-... (仅存本机浏览器会话)", "AIza... or sk-... (browser session only)");
  const lt = $("live-text-inp");
  if (lt) lt.placeholder = stT("连接后也可打字发送，角色实时语音回答…", "Type a message once connected for a live voice reply…");
  if (!liveState.connected && !liveState.demoActive) {
    const n = $("live-state-note");
    if (n) n.textContent = stT("就绪：可点「试听共振峰」或选「本地麦克风」免 Key 体验；填 Key 即可与当前角色全双工语音对话。", "Ready: try Formant Demo or Local Mic without a key, or enter an API key for full-duplex chat.");
  }
  const provSel = $("live-provider");
  if (provSel?.options.length >= 3) provSel.options[2].textContent = stT("本地麦克风直驱 · 免 Key", "Local Microphone · No Key");
  const vSel = $("live-voice");
  if (vSel?.options.length >= 4) VOICES.forEach(([zh, enT], i) => { vSel.options[i].textContent = en ? enT : zh; });
  const gb = $("btn-gyro");
  if (gb) gb.textContent = gyroRunning ? stT("跟随手机", "Following") : stT("陀螺仪", "Gyro");
  const mOpen = $("more-drawer")?.classList.contains("open");
  const mb = $("btn-more-toggle");
  if (mb) mb.textContent = mOpen ? stT("收起", "Less") : stT("更多", "More");
}

export { stageLang, stT, charLabel, EMOTION_LABELS, updateCharCredit, translateStage };
