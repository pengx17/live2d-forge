#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function usage() {
  console.log(`Optional showcase voice & lip-sync track generator (external to core live2d-forge CLI)

Usage:
  node tools/voice/gen_voice.mjs --char-id <id> --label "<name>" [--mood warm|stoic|cheerful] [--out-dir stage] [--zh-text "..."] [--en-text "..."]

Requires: edge-tts and ffmpeg on PATH.`);
}

const PRESETS = {
  stoic: {
    zh: ["zh-CN-XiaoyiNeural", "-10%", "-4Hz", "风起之时，不必急着落子。先把眼前的局势看清，再决定下一步落在何处……既然你来了，就随我一起静观片刻吧。"],
    en: ["en-GB-SoniaNeural", "-10%", "-4Hz", "When the wind rises, there is no need to rush your move. Read the board with a calm eye first... Since you are here, stay beside me and watch how the night unfolds."],
  },
  cheerful: {
    zh: ["zh-CN-XiaoxiaoNeural", "+0%", "+4Hz", "嘿，你终于来啦！我刚才一直在等你呢。今天天气这么好，别光站在那儿发呆啦，快过来跟我一起开启新的冒险吧！"],
    en: ["en-US-AnaNeural", "+0%", "+2Hz", "Hey, you're finally here! I was just waiting for you. The weather is way too good to just stand around—come on, let's dive right into today's adventure together!"],
  },
  warm: {
    zh: ["zh-CN-XiaoxiaoNeural", "-8%", "-2Hz", "晚安，外面的雨声刚好衬得灯火更暖。别急着离开……如果今天让你有些疲惫，就留在这里歇一会儿，把剩下的故事听完吧。"],
    en: ["en-GB-LibbyNeural", "-8%", "-2Hz", "Good evening. The rain outside makes the lamplight feel all the warmer. Don't rush away just yet... stay a while, catch your breath, and let me finish the rest of tonight's story."],
  },
};

function synthTrack(charId, lang, stem, voice, rate, pitch, label, text, outDir) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "l2d-voice-"));
  try {
    const mp3 = path.join(outDir, `${stem}.mp3`);
    const pcm = path.join(tmpDir, "audio.pcm");
    execFileSync("edge-tts", ["--voice", voice, `--rate=${rate}`, `--pitch=${pitch}`, "--text", text, "--write-media", mp3], { stdio: "inherit" });
    execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", "16000", "-f", "s16le", pcm]);
    const buf = fs.readFileSync(pcm);
    const nSamples = buf.length >> 1;
    const fps = 30;
    const spf = Math.round(16000 / fps);
    const nFrames = Math.max(1, Math.ceil(nSamples / spf));
    const open = [];
    let peak = 1e-4;
    const rms = [];
    for (let f = 0; f < nFrames; f++) {
      let sum = 0, cnt = 0;
      const s0 = f * spf, s1 = Math.min(nSamples, s0 + spf);
      for (let i = s0; i < s1; i++) {
        const v = buf.readInt16LE(i * 2) / 32768;
        sum += v * v;
        cnt++;
      }
      const r = Math.sqrt(sum / Math.max(1, cnt));
      rms.push(r);
      if (r > peak) peak = r;
    }
    let sm = 0;
    for (const r of rms) {
      const target = Math.min(1, Math.pow(r / peak, 0.72) * 1.15);
      sm = sm * 0.45 + target * 0.55;
      open.push(+(sm < 0.04 ? 0 : sm).toFixed(3));
    }
    const dur = +(nSamples / 16000).toFixed(3);
    const outJson = {
      character: charId,
      lang,
      label,
      text,
      fps,
      duration: dur,
      tracks: { open, A: open.map((v) => +(v * 0.55).toFixed(3)), form: open.map(() => 0.05) },
    };
    fs.writeFileSync(path.join(outDir, `${stem}.json`), JSON.stringify(outJson));
    console.log(`[voice] Built ${stem}.mp3 + ${stem}.json (${dur}s)`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function main() {
  const args = process.argv.slice(2);
  if (!args.length || args.includes("-h") || args.includes("--help")) { usage(); process.exit(0); }
  let charId = "", label = "", mood = "warm", zhText = "", enText = "", outDir = "stage";
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--char-id" && args[i + 1]) charId = args[++i];
    else if (a === "--label" && args[i + 1]) label = args[++i];
    else if (a === "--mood" && args[i + 1]) mood = args[++i];
    else if (a === "--zh-text" && args[i + 1]) zhText = args[++i];
    else if (a === "--en-text" && args[i + 1]) enText = args[++i];
    else if (a === "--out-dir" && args[i + 1]) outDir = args[++i];
  }
  if (!charId || !label) { usage(); process.exit(1); }
  fs.mkdirSync(outDir, { recursive: true });
  const p = PRESETS[mood] || PRESETS.warm;
  synthTrack(charId, "zh", `voice_${charId}`, p.zh[0], p.zh[1], p.zh[2], `${label} · 中文配音`, zhText || p.zh[3], outDir);
  synthTrack(charId, "en", `voice_${charId}_en`, p.en[0], p.en[1], p.en[2], `${label} · EN`, enText || p.en[3], outDir);
}

main();
