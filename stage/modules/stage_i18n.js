const EMOTION_LABELS = {
  calm: "从容", warm: "温柔", smile: "浅笑", playful: "轻俏",
  shy: "害羞", curious: "好奇", emphasis: "笃定", poetic: "诗意",
  amused: "莞尔", teasing: "打趣", serious: "认真",
};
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
const charLabel = (entry) => {
  if (!entry) return "";
  return stageLang === "en" ? (entry.labelEn || entry.id) : entry.label.replace(/\s*\(.*?\)/g, "");
};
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
  const en = stageLang === "en";
  document.documentElement.lang = en ? "en" : "zh-CN";
  document.title = stT("Live2D Forge · 实时 WebGPU 互动舞台", "Live2D Forge · Live WebGPU Stage");
  const setTxt = (id, zh, enT) => { const n = document.getElementById(id); if (n) n.textContent = en ? enT : zh; };
  const setTitle = (id, zh, enT) => { const n = document.getElementById(id); if (n) n.title = en ? enT : zh; };
  const setPh = (id, zh, enT) => { const n = document.getElementById(id); if (n) n.placeholder = en ? enT : zh; };

  setTitle("btn-back-wf", "返回工作流介绍页", "Back to the workflow overview");
  const bwf = document.getElementById("btn-back-wf");
  if (bwf) bwf.href = en ? "../?lang=en" : "../";
  setTxt("btn-relight", "场景", "Scene");
  setTitle("btn-relight", "挑选环境、画风与氛围", "Pick the environment, the style and the mood");
  setTxt("btn-lang", "EN", "中文");
  setTxt("loader-title", "正在唤醒 Live2D 角色…", "Waking Live2D character…");
  setTxt("loader-sub", "准备 WebGPU 与物理引擎", "Preparing WebGPU & physics engine");
  if (!faceTrack) setTxt("face-pip-st", "面捕启动中…", "Starting face tracking…");
  setTxt("live-title-txt", "实时语音对话 · 共振峰口型桥", "Voice Chat · Formant Lip-Sync Bridge");
  setTxt("btn-live-close", "收起", "Close");
  setTxt("lbl-live-provider", "通道", "Mode");
  setTxt("lbl-live-model", "模型", "Model");
  setTxt("lbl-live-voice", "声线", "Voice");
  setTxt("lbl-live-mic", "开启麦克风对讲", "Enable microphone");
  setPh("live-key", "AIza... 或 sk-... (仅存本机浏览器会话)", "AIza... or sk-... (browser session only)");
  setPh("live-text-inp", "连接后也可打字发送，角色实时语音回答…", "Type a message once connected for a live voice reply…");
  setTxt("btn-live-send", "发送", "Send");
  setTitle("btn-live-demo", "无需麦克风与 API Key，直接合成 A-I-U-E-O 共振峰音频驱动实时口型", "No mic or API key required: synthesize A-I-U-E-O formants to drive live lip-sync");
  if (!liveState.connected && !liveState.demoActive) {
    setTxt("live-state-note", "就绪：可点「试听共振峰」或选「本地麦克风」免 Key 体验；填 Key 即可与当前角色全双工语音对话。", "Ready: try Formant Demo or Local Mic without a key, or enter an API key for full-duplex chat.");
  }
  const provSel = document.getElementById("live-provider");
  if (provSel && provSel.options.length >= 3) {
    provSel.options[2].textContent = en ? "Local Microphone · No Key" : "本地麦克风直驱 · 免 Key";
  }
  const vSel = document.getElementById("live-voice");
  if (vSel && vSel.options.length >= 4) {
    vSel.options[0].textContent = en ? "shimmer (soft female)" : "shimmer (柔和女声)";
    vSel.options[1].textContent = en ? "coral (warm lively)" : "coral (温暖灵动)";
    vSel.options[2].textContent = en ? "sage (calm poised)" : "sage (沉静知性)";
    vSel.options[3].textContent = en ? "alloy (clear neutral)" : "alloy (中性清澈)";
  }
  setTxt("lbl-act", "交互", "Actions");
  setTxt("btn-reset", "重置视角", "Reset View");
  setTxt("btn-nod", "点头", "Nod");
  setTxt("btn-tilt", "歪头", "Tilt");
  setTxt("btn-blink", "眨眼", "Blink");
  setTxt("lbl-layer", "分层", "Layers");
  setTxt("lbl-debug", "调试", "Debug");
  setTxt("btn-debug-rig", "骨骼线", "Rig");
  setTitle("btn-debug-rig", "显示 21 骨骨架、4 节发丝行波链、3D 球颅枢轴、双杯钢圈与饰品支点", "Show the 21-bone skeleton, 4-node hair chains, 3D head pivot, cup underwires and accessory pendulums");
  setTxt("lbl-mouth", "口型", "Mouth");
  setTxt("lbl-export", "导出", "Export");
  setTxt("model-dl", "下载 .k2d 模型", "Download .k2d model");
  setTxt("lbl-adv", "物理", "Physics");
  setTxt("lbl-voice", "配音", "Voice");
  setTxt("btn-voice", "中文", "ZH");
  setTitle("btn-voice", "播放中文配音台词", "Play the Chinese voice line");
  setTxt("btn-voice-en", "英文", "EN");
  setTitle("btn-voice-en", "播放英文配音台词", "Play the English voice line");
  setTxt("lbl-rt", "实时", "Live");
  setTxt("btn-live-toggle", "语音对话", "Voice Chat");
  setTitle("btn-live-toggle", "打开 Live 实时语音对话面板", "Open the live voice chat panel");
  setTxt("btn-face", "面部捕捉", "Face Capture");
  setTxt("btn-gyro", gyroRunning ? "跟随手机" : "陀螺仪", gyroRunning ? "Following" : "Gyro");
  setTitle("btn-gyro", "手机倾斜时角色跟着看向你，像隔着一扇窗", "Tilt the phone and she keeps looking at you, as if through a window");
  setTitle("btn-face", "摄像头让她看着你：跟随你的位置、转头、眨眼和张嘴。首次约 13MB 模型，点了才下载，视频只在本机处理", "The webcam keeps her looking at you: your position, head turns, blinks and mouth. ~13MB model on first use, fetched only when you ask, video stays on your machine");
  const mOpen = document.getElementById("more-drawer")?.classList.contains("open");
  setTxt("btn-more-toggle", mOpen ? "收起" : "更多", mOpen ? "Less" : "More");
}

export { stageLang, stT, charLabel, EMOTION_LABELS, updateCharCredit, translateStage };
