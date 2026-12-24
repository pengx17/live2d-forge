import { parseK2DBundle, parseK2D2Bundle } from "../k2d/engine.js";

export const ADV_EXPRS = [
  { id: "通常", zh: "默认", en: "Neutral" },
  { id: "にこ", zh: "微笑", en: "Smile", mouth: { form: 0.36 } },
  { id: "笑顔", zh: "开心", en: "Happy", mouth: { form: 0.55, open: 0.22 } },
  { id: "ウインク", zh: "Wink", en: "Wink", mouth: { form: 0.40 } },
  { id: "びっくり", zh: "惊讶", en: "Surprised", mouth: { open: 0.24, O: 0.55 } },
  { id: "照れ", zh: "害羞", en: "Shy", mouth: { form: 0.12 } },
  { id: "怒り", zh: "生气", en: "Angry", mouth: { form: -0.45 } },
  { id: "困り", zh: "困恼", en: "Worried", mouth: { form: -0.30 } },
];

export const ADV_VOWELS = ["A", "I", "U", "E", "O"];

const POSE_SPECS = [
  ["yaw", "偏航", "Yaw", -19.5, 19.5, 0.5, 0],
  ["pitch", "俯仰", "Pitch", -13, 8.2, 0.2, 0],
  ["roll", "歪头", "Roll", -9.5, 9.5, 0.2, 0],
  ["gazeX", "视线 X", "Gaze X", -1, 1, 0.02, 0],
  ["gazeY", "视线 Y", "Gaze Y", -1, 1, 0.02, 0],
  ["eyeL", "左眼", "Eye L", 0, 1, 0.02, 1],
  ["eyeR", "右眼", "Eye R", 0, 1, 0.02, 1],
  ["mouthOpen", "张嘴", "Mouth", 0, 1, 0.02, 0],
  ["mouthForm", "嘴角", "Smile", -1, 1, 0.02, 0],
  ["browY", "眉高", "Brow Y", -1, 1, 0.02, 0],
  ["browAng", "眉角", "Brow Ang", -1, 1, 0.02, 0],
  ["cheek", "腮红", "Cheek", 0, 1, 0.02, 0],
];

const MAT_CHIPS = [
  ["windowLight", "窗光", "Window", 1],
  ["hairShadow", "前髪影", "Hair Shadow", 0],
  ["hairAniso", "发丝高光", "Hair Spec", 0],
  ["irisDepth", "眼球折射", "Iris Depth", 1],
  ["eye", "眼部光学", "Eye Optics", 0],
  ["jewel", "宝石火彩", "Jewels", 0],
  ["impasto", "表面笔触", "Impasto", 0],
  ["bloom", "辉光", "Bloom", 0],
  ["particles", "尘埃粒子", "Particles", 0],
];

export function parseSlowMo(qs) {
  if (!qs) return 1;
  if (qs.get("slow") === "1") return 0.25;
  const v = Number(qs.get("speed"));
  return Number.isFinite(v) && v > 0 && v < 1 ? Math.max(0.1, Math.min(1, v)) : 1;
}

export function createAdvState(qs) {
  return {
    expr: "通常",
    vowel: null,
    speed: parseSlowMo(qs),
    idle: qs?.get("idle") !== "0",
    lean: true,
    showHair: qs?.get("hair") !== "0",
    pose: {},
  };
}

export function buildObsUrl(href, lang = "zh", charId = "", defaultCharId = "oc_celeste") {
  const u = new URL(href);
  u.hash = "";
  const out = new URLSearchParams({ embed: "1", scene: "none", overlay: "0", lang: lang === "en" ? "en" : "zh" });
  if (charId && charId !== defaultCharId && charId !== "local") out.set("char", charId);
  u.search = out.toString();
  return u.toString();
}

export function formatPoseLimitsJson(pl) {
  const r = (v) => Math.round(Number(v || 0) * 100) / 100;
  return JSON.stringify({
    poseLimits: {
      yawMin: r(pl.yawMin), yawMax: r(pl.yawMax),
      pitchMin: r(pl.pitchMin), pitchMax: r(pl.pitchMax),
      rollMin: r(pl.rollMin), rollMax: r(pl.rollMax),
      cornerPower: r(pl.cornerPower ?? 2),
    },
  }, null, 2);
}

export async function validateLocalK2DBytes(raw) {
  const b = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (b.length < 8) throw new Error("Empty or truncated .k2d file");
  const isV2 = b[0] === 75 && b[1] === 50 && b[2] === 68 && b[3] === 50;
  const isV1 = b[0] === 75 && b[1] === 50 && b[2] === 68 && b[3] === 49;
  if (!isV1 && !isV2) throw new Error("Not a valid K2D1/K2D2 bundle");
  return isV2 ? await parseK2D2Bundle(b) : parseK2DBundle(b);
}

async function copyText(text) {
  if (navigator.clipboard?.writeText) {
    try { await navigator.clipboard.writeText(text); return true; } catch (_) {}
  }
  const ta = Object.assign(document.createElement("textarea"), { value: text });
  ta.style.cssText = "position:fixed;opacity:0;pointer-events:none;";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch (_) {}
  ta.remove();
  return ok;
}

export function mountAdvancedPanel(api) {
  const { adv } = api;
  const t = (zh, en) => (api.getLang() === "en" ? en : zh);
  const el = (tag, cls, txt) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined) n.textContent = txt;
    return n;
  };
  const panel = el("aside");
  panel.id = "adv-panel";
  const fileInp = Object.assign(el("input"), { type: "file", accept: ".k2d", hidden: true });
  fileInp.onchange = async () => {
    const f = fileInp.files?.[0];
    fileInp.value = "";
    if (f) await api.loadLocal(f.name, await f.arrayBuffer());
  };
  document.body.append(panel, fileInp);

  if (!api.isEmbed) {
    const hint = document.getElementById("drop-hint");
    let depth = 0;
    const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
    window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); if (++depth === 1 && hint) hint.hidden = false; });
    window.addEventListener("dragover", (e) => { if (!hasFiles(e)) return; e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "copy"; });
    window.addEventListener("dragleave", () => { if (depth > 0 && --depth === 0 && hint) hint.hidden = true; });
    window.addEventListener("drop", async (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault(); depth = 0; if (hint) hint.hidden = true;
      const f = e.dataTransfer?.files?.[0];
      if (f) await api.loadLocal(f.name, await f.arrayBuffer());
    });
  }

  const toggleBtn = document.getElementById("btn-advanced");
  let open = false, copiedTimer = 0, copied = false, limCopiedTimer = 0, limCopied = false, limitsOpen = false, lastMood = "golden";

  function setOpen(next) {
    if (api.isEmbed) return;
    open = Boolean(next);
    panel.classList.toggle("open", open);
    if (toggleBtn) {
      toggleBtn.classList.toggle("active", open);
      toggleBtn.setAttribute("aria-expanded", String(open));
    }
    if (open) { api.onOpen?.(); render(); }
  }
  if (toggleBtn) toggleBtn.onclick = () => setOpen(!open);

  const addSec = (body, zh, en, action) => {
    const sec = el("section", "adv-sec"), h = el("div", "adv-sec-h");
    h.append(el("span", "", t(zh, en)));
    if (action) h.append(action);
    sec.append(h);
    body.append(sec);
    return sec;
  };
  const addRange = (parent, zh, en, min, max, step, val, active, onInput, extraCls = "", dataKey = "") => {
    const row = el("label", `adv-rng ctrl${extraCls ? ` ${extraCls}` : ""}${active ? " ov" : ""}`);
    const inp = Object.assign(el("input"), { type: "range", min, max, step, value: String(val) });
    if (dataKey) inp.dataset.limitKey = dataKey;
    const prec = step >= 0.1 ? 1 : 2;
    const out = el("span", "adv-val", Number(val).toFixed(prec));
    inp.oninput = () => {
      const v = Number(inp.value);
      out.textContent = v.toFixed(prec);
      row.classList.add("ov");
      onInput(v, row);
    };
    row.append(el("span", "", t(zh, en)), inp, out);
    parent.append(row);
    return row;
  };
  const addChip = (parent, zh, en, active, onClick, id) => {
    const b = el("button", `btn${active ? " active" : ""}`, t(zh, en));
    b.type = "button";
    if (id) b.id = id;
    b.onclick = () => { onClick(); render(); };
    parent.append(b);
    return b;
  };

  function resetAll() {
    for (const k of Object.keys(adv.pose)) delete adv.pose[k];
    adv.expr = "通常"; adv.vowel = null; adv.speed = 1; adv.idle = true; adv.lean = true; adv.showHair = true;
    const rl = api.getRelight();
    rl?.setLayerSolo?.("all");
    rl?.setMatFx?.({
      enabled: true, hairShader: "matte", windowLight: true,
      hairShadow: 1, hairAniso: 1, irisDepth: true, eye: 1, jewel: 1, impasto: 1, bloom: 1, particles: 1,
    });
    if (rl?.getMood?.() === "off") rl.setMood(lastMood);
    window.__debugRig?.set?.(false);
    window.__debugAxes?.set?.(false);
    api.getPlayer()?.k2d?.neural?.resetPoseLimits?.();
    api.onResetAll();
  }

  function render() {
    if (!open) return;
    panel.innerHTML = "";
    const head = el("div", "adv-head");
    head.append(el("span", "adv-cap", t("高级控制台", "ADVANCED")));
    const mkHeadBtn = (zh, en, fn) => { const b = el("button", "btn btn-quiet", t(zh, en)); b.type = "button"; b.onclick = fn; return b; };
    head.append(mkHeadBtn("全部重置", "Reset All", () => { resetAll(); render(); }), mkHeadBtn("收起", "Close", () => setOpen(false)));
    const body = el("div", "adv-body");
    panel.append(head, body);

    const p = api.getPlayer(), k2d = p?.k2d, rl = api.getRelight();
    const mfx = rl?.getMatFx?.() || {}, mood = rl?.getMood?.() || "off";
    if (mood !== "off") lastMood = mood;

    const sExpr = addSec(body, "表情与元音", "Expressions & AIUEO");
    const eGrid = el("div", "adv-grid");
    for (const ex of ADV_EXPRS) {
      const b = addChip(eGrid, ex.zh, ex.en, adv.expr === ex.id, () => {
        adv.expr = adv.expr === ex.id && ex.id !== "通常" ? "通常" : ex.id;
        p?.setExpr(adv.expr, false);
      });
      b.dataset.expr = ex.id;
    }
    const vGrid = el("div", "adv-grid adv-grid-5");
    for (const v of ADV_VOWELS) {
      const b = addChip(vGrid, v, v, adv.vowel === v, () => {
        if (adv.vowel !== v) api.stopVoice();
        adv.vowel = adv.vowel === v ? null : v;
      });
      b.dataset.vowel = v;
    }
    sExpr.append(eGrid, vGrid);

    const sOpt = addSec(body, "光学与透眉", "Optics & Through-Hair");
    addRange(sOpt, "透眉", "Brow", 0, 1, 0.01, k2d?.getBrowShow?.() ?? 0.25, false, (v) => k2d?.setBrowShow?.(v));
    addRange(sOpt, "透眼", "Lash", 0, 1, 0.01, k2d?.getLashOver?.() ?? 0, false, (v) => k2d?.setLashOver?.(v));
    const oChips = el("div", "adv-chips");
    oChips.style.marginTop = "8px";
    addChip(oChips, "打光", "Relight", mood !== "off", () => rl?.setMood?.(mood === "off" ? lastMood : "off"));
    addChip(oChips, "丝光发", "Silk Hair", mfx.hairShader === "silk", () => rl?.setMatFx?.({ hairShader: mfx.hairShader === "silk" ? "matte" : "silk" }));
    for (const [key, zh, en, bool] of MAT_CHIPS) {
      const on = bool ? mfx[key] !== false : Number(mfx[key] ?? 1) > 0.01;
      addChip(oChips, zh, en, on, () => rl?.setMatFx?.({ [key]: bool ? !on : (on ? 0 : 1) }));
    }
    sOpt.append(oChips);

    const sPhy = addSec(body, "物理与播放", "Physics & Playback");
    const pChips = el("div", "adv-chips");
    addChip(pChips, "0.25× 慢放", "0.25× Slow", adv.speed < 1, () => { adv.speed = adv.speed < 1 ? 1 : 0.25; }, "adv-slow");
    addChip(pChips, "果冻物理", "Jelly", api.getPhysicsStyle() === "jelly", () => api.setPhysicsStyle(api.getPhysicsStyle() === "jelly" ? "elegant" : "jelly"));
    addChip(pChips, "微风", "Breeze", api.getBreeze(), () => api.setBreeze(!api.getBreeze()));
    addChip(pChips, "物理总控", "Physics", api.getAdv(), () => api.setAdv(!api.getAdv()));
    addChip(pChips, "胸部物理", "Bust", (k2d?.user?.bust ?? 1) > 0.01, () => { if (k2d) k2d.user.bust = k2d.user.bust > 0.01 ? 0 : 1; });
    addChip(pChips, "自动待机", "Auto Idle", adv.idle, () => { adv.idle = !adv.idle; k2d?.setIdle(adv.idle); });
    addChip(pChips, "自动探身", "Auto Lean", adv.lean, () => { adv.lean = !adv.lean; });
    addChip(pChips, "骨骼线", "Rig", Boolean(window.__debugRig?.get?.()), () => window.__debugRig?.set?.(!window.__debugRig?.get?.()));
    addChip(pChips, "显示头发", "Show Hair", adv.showHair, () => { adv.showHair = !adv.showHair; k2d?.setShowHair(adv.showHair); });
    sPhy.append(pChips);
    const soloRow = el("div", "adv-grid adv-grid-5");
    const curSolo = rl?.getLayerSolo?.() || "all";
    for (const g of rl?.listLayerGroups?.() || []) addChip(soloRow, g.zh, g.en, curSolo === g.id, () => rl.setLayerSolo(g.id));
    sPhy.append(soloRow);

    const sPose = addSec(body, "姿态手测", "Pose Overrides", mkHeadBtn("重置姿态", "Reset", () => { for (const k of Object.keys(adv.pose)) delete adv.pose[k]; render(); }));
    const lim = k2d?.neural?.limits, f9 = Boolean(k2d?.head?.hasFaceDepth);
    const rng = lim ? { yaw: [Math.round(lim.yawMin), Math.round(lim.yawMax)], pitch: [Math.round(lim.pitchMin), Math.round(lim.pitchMax)], roll: [Math.round(lim.rollMin), Math.round(lim.rollMax)] }
      : f9 ? { yaw: [-20, 20], pitch: [-13.5, 10.5], roll: [-11, 11] } : null;
    for (const [k, zh, en, min0, max0, step, def] of POSE_SPECS) {
      const [min, max] = rng?.[k] || [min0, max0];
      addRange(sPose, zh, en, min, max, step, k in adv.pose ? adv.pose[k] : def, k in adv.pose, (v) => { adv.pose[k] = v; });
    }

    const nr = k2d?.neural;
    if (nr?.getPoseLimits) {
      const det = Object.assign(el("details", "adv-sec adv-det"), { id: "adv-pose-limits", open: limitsOpen });
      det.ontoggle = () => { limitsOpen = det.open; };
      det.append(el("summary", "", t("安全范围", "Pose Limits")));
      const curL = nr.getPoseLimits(), autoL = nr.getAutoLimits(), ax = nr.axisScale || {};
      const yCap = Math.round((ax.yawDeg || 28) * 10) / 10;
      const pCap = Math.round((ax.pitchDeg || 22) * 10) / 10;
      const rCap = Math.round((ax.rollDeg || 20) * 10) / 10;
      const cpMax = curL.cornerPower > 6 ? 8 : 6;
      for (const [k, zh, en, min, max] of [
        ["yawMin", "左转 YawMin", "Yaw Min", -yCap, 0],
        ["yawMax", "右转 YawMax", "Yaw Max", 0, yCap],
        ["pitchMin", "低头 PitchMin", "Pitch Min", -pCap, 0],
        ["pitchMax", "抬头 PitchMax", "Pitch Max", 0, pCap],
        ["rollMin", "左倾 RollMin", "Roll Min", -rCap, 0],
        ["rollMax", "右倾 RollMax", "Roll Max", 0, rCap],
        ["cornerPower", "对角饱满度", "Corner", 2, cpMax],
      ]) {
        addRange(det, zh, en, min, max, 0.1, curL[k], Math.abs(curL[k] - autoL[k]) > 0.05, (v, row) => {
          nr.setPoseLimits({ [k]: v });
          row.classList.toggle("ov", Math.abs(v - autoL[k]) > 0.05);
          if (window.__debugAxes?.get?.()) window.__debugAxes.set(true);
        }, "adv-lim-rng", k);
      }
      const lChips = el("div", "adv-chips");
      lChips.style.marginTop = "8px";
      addChip(lChips, "显示安全框雷达", "Safe Cone Radar", Boolean(window.__debugAxes?.get?.()), () => window.__debugAxes?.set?.(!window.__debugAxes?.get?.()), "adv-limits-radar");
      const cpBtn = el("button", `btn${limCopied ? " active" : ""}`, limCopied ? t("已复制 ✓", "Copied ✓") : t("复制 JSON", "Copy JSON"));
      cpBtn.type = "button"; cpBtn.id = "adv-copy-limits";
      cpBtn.onclick = async () => {
        await copyText(formatPoseLimitsJson(nr.getPoseLimits()));
        limCopied = true; clearTimeout(limCopiedTimer);
        limCopiedTimer = setTimeout(() => { limCopied = false; render(); }, 2000);
        render();
      };
      lChips.append(cpBtn);
      addChip(lChips, "恢复自动", "Restore Auto", false, () => {
        nr.resetPoseLimits();
        if (window.__debugAxes?.get?.()) window.__debugAxes.set(true);
      }, "adv-reset-limits");
      det.append(lChips);
      body.append(det);
    }

    const sMod = addSec(body, "模型与直播", "Model & Stream");
    const mChips = el("div", "adv-chips");
    addChip(mChips, "打开本地 .k2d", "Open .k2d", false, () => fileInp.click(), "adv-open-k2d");
    if (api.isLocalModel()) addChip(mChips, "切回塞莱斯特", "Back to Celeste", true, () => api.restoreDefault(), "adv-restore-default");
    const obsBtn = el("button", `btn${copied ? " active" : ""}`, copied ? t("已复制 ✓", "Copied ✓") : t("复制 OBS 透明链接", "Copy OBS URL"));
    obsBtn.type = "button"; obsBtn.id = "adv-copy-obs";
    obsBtn.onclick = async () => {
      await copyText(buildObsUrl(location.href, api.getLang(), api.isLocalModel() ? "" : api.getCurrentId(), api.getDefaultId()));
      copied = true; clearTimeout(copiedTimer);
      copiedTimer = setTimeout(() => { copied = false; render(); }, 2000);
      render();
    };
    const dl = document.getElementById("model-dl"), dlA = el("a", "btn", t("下载 .k2d", "Download .k2d"));
    if (dl) { dlA.href = dl.href; dlA.setAttribute("download", dl.getAttribute("download") || "model.k2d"); }
    mChips.append(obsBtn, dlA);
    sMod.append(mChips, Object.assign(el("div", "adv-meta", `${api.getStatusText()} · map=${rl?.getMapSource?.() || "-"} · bg=${rl?.getBgMode?.() || "-"}`), { id: "adv-meta" }));
  }

  window.__advanced = {
    open: (v = true) => setOpen(v),
    setExpr: (id, imm = false) => { adv.expr = id || "通常"; api.getPlayer()?.setExpr(adv.expr, imm); render(); },
    setVowel: (v) => { adv.vowel = v || null; render(); },
    setSlowMo: (v) => { adv.speed = v ? (typeof v === "number" && v > 0 && v < 1 ? v : 0.25) : 1; render(); },
    getSlowMo: () => adv.speed < 1,
    getSpeed: () => adv.speed,
    loadLocalBytes: (name, bytes) => api.loadLocal(name, bytes),
    buildObsUrl: () => buildObsUrl(location.href, api.getLang(), api.isLocalModel() ? "" : api.getCurrentId(), api.getDefaultId()),
    getPoseLimits: () => api.getPlayer()?.k2d?.neural?.getPoseLimits?.() ?? null,
    setPoseLimits: (next) => { const out = api.getPlayer()?.k2d?.neural?.setPoseLimits?.(next) ?? null; if (window.__debugAxes?.get?.()) window.__debugAxes.set(true); render(); return out; },
    resetPoseLimits: () => { const out = api.getPlayer()?.k2d?.neural?.resetPoseLimits?.() ?? null; if (window.__debugAxes?.get?.()) window.__debugAxes.set(true); render(); return out; },
    formatPoseLimitsJson: () => { const pl = api.getPlayer()?.k2d?.neural?.getPoseLimits?.(); return pl ? formatPoseLimitsJson(pl) : ""; },
  };

  return {
    setOpen,
    sync: () => render(),
    syncMeta: (txt) => {
      const m = document.getElementById("adv-meta"), rl = api.getRelight();
      if (m) m.textContent = `${txt} · map=${rl?.getMapSource?.() || "-"} · bg=${rl?.getBgMode?.() || "-"}`;
    },
  };
}
