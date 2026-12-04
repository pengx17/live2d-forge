#!/usr/bin/env python3
"""
Generalized single-character ZH + EN voice & 60fps acoustic/phoneme/acting track generator (`route_b/tools/gen_voice.py`).

Writes `route_b/stage/voice_<cid>.mp3/.json` and `route_b/stage/voice_<cid>_en.mp3/.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import edge_tts
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROUTE_B = Path(__file__).resolve().parent.parent
STAGE_DIR = ROUTE_B / "stage"

EMOTION_PROFILES: Dict[str, Dict[str, float]] = {
    "neutral":   {"yawX":  0.5, "nodY":  0.0, "tiltZ":  0.8, "bodyX":  0.3, "bodyZ":  0.3, "lean":  0.02, "gazeX":  0.00, "gazeY":  0.00, "browY":  0.05, "browAng":  0.00, "browForm":  0.00, "smile": 0.16, "cheek": 0.08, "squint": 0.08, "eyeCap": 1.00, "form":  0.04},
    "curious":   {"yawX":  4.6, "nodY":  1.6, "tiltZ":  6.8, "bodyX":  1.4, "bodyZ":  1.8, "lean":  0.14, "gazeX":  0.18, "gazeY":  0.12, "browY":  0.44, "browAng":  0.18, "browForm":  0.22, "smile": 0.26, "cheek": 0.16, "squint": 0.10, "eyeCap": 1.00, "form":  0.06},
    "surprised": {"yawX": -2.4, "nodY":  3.2, "tiltZ": -4.2, "bodyX": -1.2, "bodyZ": -1.4, "lean": -0.10, "gazeX": -0.06, "gazeY":  0.16, "browY":  0.64, "browAng":  0.24, "browForm":  0.35, "smile": 0.12, "cheek": 0.22, "squint": 0.00, "eyeCap": 1.00, "form": -0.04},
    "amused":    {"yawX":  2.8, "nodY": -1.2, "tiltZ": -5.6, "bodyX":  1.2, "bodyZ": -1.6, "lean":  0.12, "gazeX":  0.08, "gazeY":  0.04, "browY":  0.32, "browAng":  0.26, "browForm":  0.18, "smile": 0.74, "cheek": 0.48, "squint": 0.34, "eyeCap": 0.96, "form":  0.28},
    "teasing":   {"yawX": -5.8, "nodY":  1.2, "tiltZ":  5.8, "bodyX": -1.6, "bodyZ":  1.6, "lean":  0.08, "gazeX": -0.32, "gazeY":  0.06, "browY": -0.08, "browAng": -0.22, "browForm": -0.14, "smile": 0.42, "cheek": 0.24, "squint": 0.42, "eyeCap": 0.84, "form":  0.20},
    "shy":       {"yawX":  3.6, "nodY": -2.8, "tiltZ":  5.4, "bodyX":  1.0, "bodyZ":  1.4, "lean":  0.15, "gazeX":  0.30, "gazeY": -0.14, "browY":  0.18, "browAng":  0.30, "browForm":  0.26, "smile": 0.52, "cheek": 0.68, "squint": 0.22, "eyeCap": 0.92, "form":  0.18},
    "serious":   {"yawX": -4.2, "nodY": -1.8, "tiltZ": -2.8, "bodyX": -1.1, "bodyZ": -1.0, "lean":  0.04, "gazeX": -0.12, "gazeY":  0.02, "browY": -0.18, "browAng": -0.18, "browForm": -0.18, "smile": 0.04, "cheek": 0.00, "squint": 0.16, "eyeCap": 0.92, "form": -0.08},
}


def classify_clause_emotion(clause: str, persona_mood: str, prev_emo: str, idx: int) -> str:
    c = clause.strip()
    cl = c.lower()
    m_tag = re.search(r"\[(curious|surprised|amused|teasing|shy|serious|neutral)\]", cl)
    if m_tag:
        return m_tag.group(1)
    if "?" in c or "？" in c or any(w in cl for w in ("吗", "呢", "为什么", "怎么", "何处", "what", "why", "how", "wonder", "really")):
        return "curious"
    if any(w in cl for w in ("哼", "加钱", "自己跑", "嘘", "繁忙", "稍后", "摸鱼", "发呆", "别光", "算了", "玩笑", "不讲道理", "慢半拍", "secret", "busy", "lazy", "trick", "stand around", "decode", "tease", "hush", "shh")):
        return "teasing"
    if "!" in c or "！" in c or any(w in cl for w in ("终于", "竟然", "哇", "嘿", "快过来", "哎呀", "hey", "finally", "minutes", "wait", "adventure")):
        return "surprised" if (prev_emo != "surprised" and idx <= 1) else "amused"
    if any(w in cl for w in ("笑", "开心", "故事", "灯火", "好啦", "香槟", "圆舞曲", "慷慨", "夜曲", "喝口茶", "story", "smile", "warm", "stars", "fun", "good", "waltz", "tea", "generous")):
        return "amused"
    if any(w in cl for w in ("风起", "落子", "局势", "静观", "命运", "冷静", "不必多礼", "玄墨", "本心", "交给我", "board", "calm", "wind", "watch", "destiny", "leave it to me")):
        return "serious"
    if any(w in cl for w in ("留在这里", "歇一会", "陪", "身边", "离我近", "一个人听", "别急着离开", "疲惫", "stay", "breath", "beside", "close", "together", "just for you")):
        return "shy" if persona_mood != "stoic" else "serious"
    if any(w in cl for w in ("晚安", "失礼", "good evening", "good night")):
        return "amused" if persona_mood != "stoic" else "serious"
    if "…" in c or "..." in c:
        return "shy" if (persona_mood != "stoic" and prev_emo != "shy") else "teasing"
    if persona_mood == "stoic":
        arc = ["serious", "curious", "serious", "teasing", "amused"]
    elif persona_mood == "cheerful":
        arc = ["surprised", "amused", "teasing", "curious", "amused"]
    else:
        arc = ["amused", "curious", "shy", "teasing", "amused"]
    pick = arc[idx % len(arc)]
    if pick == prev_emo:
        pick = arc[(idx + 1) % len(arc)]
    return pick


def build_semantic_acting_tracks(
    text: str,
    mood: str,
    amp: np.ndarray,
    t_arr: np.ndarray,
    lead_in: float,
    speech_dur: float,
    pause_times: List[float],
) -> Tuple[Dict[str, np.ndarray], List[Dict]]:
    n_frames = len(t_arr)
    total_dur = float(t_arr[-1]) if n_frames else 0.0
    raw_clauses = [s.strip() for s in re.split(r"(?<=[。！？!?…—，,;.])", text) if s.strip()]
    clauses: List[str] = []
    for s in raw_clauses:
        if clauses and len(s) <= 4 and len(clauses[-1]) < 24:
            clauses[-1] += s
        else:
            clauses.append(s)
    if not clauses:
        clauses = [text or ""]

    weights = [max(4, len(re.sub(r"\s+", "", c))) for c in clauses]
    w_tot = float(sum(weights))
    emotions_meta: List[Dict] = []
    t_cur = lead_in
    prev_emo = ""
    mood_scale = 0.52 if mood == "stoic" else (1.12 if mood == "cheerful" else 0.92)
    cheek_scale = 0.08 if mood == "stoic" else (1.05 if mood == "cheerful" else 0.92)

    for idx, (cl, wt) in enumerate(zip(clauses, weights)):
        dt_c = speech_dur * (wt / w_tot)
        t0 = t_cur
        t1 = lead_in + speech_dur + 0.25 if idx == len(clauses) - 1 else (t_cur + dt_c)
        t_cur = t1
        emo = classify_clause_emotion(cl, mood, prev_emo, idx)
        prev_emo = emo
        emotions_meta.append({
            "t0": round(t0, 3),
            "t1": round(t1, 3),
            "mood": emo,
            "intensity": round(mood_scale, 2),
            "clause": cl[:42],
        })

    def eval_channel(ch: str, trans_sec: float, scale: float = 1.0, default_val: float = 0.0) -> np.ndarray:
        kfs = []
        for idx, em in enumerate(emotions_meta):
            prof = EMOTION_PROFILES[em["mood"]]
            sign = 1.0 if (idx % 2 == 0) else -1.0
            v = float(prof[ch]) * scale
            if ch in ("yawX", "tiltZ", "bodyX", "bodyZ", "gazeX") and idx > 0 and em["mood"] in ("amused", "curious", "neutral"):
                v *= sign
            kfs.append((em["t0"], em["t1"], v))
        segs = [(0.0, kfs[0][0], default_val)] + kfs + [(kfs[-1][1], total_dur + 1.0, default_val)]
        out = np.full(n_frames, default_val, dtype=np.float32)
        for i, t in enumerate(t_arr):
            val = default_val
            for idx, (s0, s1, v) in enumerate(segs):
                if s0 <= t < s1 or idx == len(segs) - 1:
                    val = v
                    if idx > 0 and (t - s0) < trans_sec:
                        u = max(0.0, min(1.0, (t - s0) / trans_sec))
                        w = u * u * (3.0 - 2.0 * u)
                        val = segs[idx - 1][2] * (1.0 - w) + v * w
                    break
            out[i] = val
        return out

    amp_slow = gaussian_filter1d(amp, sigma=10.0)
    amp_fast = gaussian_filter1d(amp, sigma=3.5)
    stress_sm = gaussian_filter1d(np.clip((amp_fast - amp_slow * 0.65) * 1.8, 0.0, 1.0), sigma=6.0)
    speaking_mask = gaussian_filter1d((amp > 0.05).astype(np.float32), sigma=12.0)

    eye_cap = eval_channel("eyeCap", 0.35, 1.0, 1.0)
    eye_open = eye_cap.copy()
    for bt in pause_times:
        for i in range(n_frames):
            dt_b = float(t_arr[i]) - bt
            if 0.0 <= dt_b <= 0.19:
                if dt_b < 0.058:
                    v = max(0.0, 1.0 - (dt_b / 0.058) ** 1.55)
                elif dt_b < 0.080:
                    v = 0.0
                else:
                    v = min(1.0, ((dt_b - 0.080) / 0.105) ** 0.72)
                eye_open[i] = min(eye_open[i], eye_cap[i] * v)

    acting = {
        "nodY": -0.9 * stress_sm + eval_channel("nodY", 0.46, mood_scale),
        "tiltZ": eval_channel("tiltZ", 0.52, mood_scale),
        "yawX": eval_channel("yawX", 0.52, mood_scale),
        "bodyX": eval_channel("bodyX", 0.60, mood_scale),
        "bodyZ": eval_channel("bodyZ", 0.60, mood_scale),
        "bodyLean": eval_channel("lean", 0.56, mood_scale),
        "gazeX": eval_channel("gazeX", 0.28, mood_scale),
        "gazeY": eval_channel("gazeY", 0.28, mood_scale),
        "browY": 0.24 * stress_sm + eval_channel("browY", 0.38, mood_scale),
        "browAngle": eval_channel("browAng", 0.38, mood_scale),
        "browForm": 0.14 * stress_sm + eval_channel("browForm", 0.38, mood_scale),
        "smile": np.clip(eval_channel("smile", 0.42, mood_scale), 0.0, 1.0),
        "cheek": np.clip(eval_channel("cheek", 0.58, cheek_scale), 0.0, 1.0),
        "squint": np.clip(0.16 * speaking_mask + 0.08 * stress_sm + eval_channel("squint", 0.40, mood_scale), 0.0, 1.0),
        "eyeOpen": np.clip(eye_open, 0.0, 1.0),
        "formBias": eval_channel("form", 0.42, mood_scale),
    }
    return acting, emotions_meta

VOWEL_PROFILES: Dict[str, Dict[str, float]] = {
    "A": {"open": 0.86, "A": 0.48, "I": 0.0,  "U": 0.0,  "E": 0.06, "O": 0.0,  "funnel": 0.0,  "pucker": 0.0,   "jaw": 0.0, "form": 0.04},
    "O": {"open": 0.66, "A": 0.0,  "I": 0.0,  "U": 0.10, "E": 0.0,  "O": 0.62, "funnel": 0.20, "pucker": -0.24, "jaw": 0.0, "form": -0.04},
    "U": {"open": 0.48, "A": 0.0,  "I": 0.0,  "U": 0.58, "E": 0.0,  "O": 0.10, "funnel": 0.22, "pucker": -0.26, "jaw": 0.0, "form": -0.05},
    "E": {"open": 0.60, "A": 0.06, "I": 0.10, "U": 0.0,  "E": 0.50, "O": 0.0,  "funnel": 0.0,  "pucker": 0.10,  "jaw": 0.0, "form": 0.06},
    "I": {"open": 0.42, "A": 0.0,  "I": 0.52, "U": 0.0,  "E": 0.08, "O": 0.0,  "funnel": 0.0,  "pucker": 0.14,  "jaw": 0.0, "form": 0.08},
}

MOOD_PRESETS: Dict[str, Dict[str, str]] = {
    "stoic": {
        "zh_voice": "zh-CN-XiaoyiNeural",
        "zh_rate": "-10%",
        "zh_pitch": "-4Hz",
        "zh_text": "风起之时，不必急着落子。先把眼前的局势看清，再决定下一步落在何处……既然你来了，就随我一起静观片刻吧。",
        "en_voice": "en-GB-SoniaNeural",
        "en_rate": "-10%",
        "en_pitch": "-4Hz",
        "en_text": "When the wind rises, there is no need to rush your move. Read the board with a calm eye first... Since you are here, stay beside me and watch how the night unfolds.",
    },
    "warm": {
        "zh_voice": "zh-CN-XiaoxiaoNeural",
        "zh_rate": "-8%",
        "zh_pitch": "-2Hz",
        "zh_text": "晚安，外面的雨声刚好衬得灯火更暖。别急着离开……如果今天让你有些疲惫，就留在这里歇一会儿，把剩下的故事听完吧。",
        "en_voice": "en-GB-LibbyNeural",
        "en_rate": "-8%",
        "en_pitch": "-2Hz",
        "en_text": "Good evening. The rain outside makes the lamplight feel all the warmer. Don't rush away just yet... stay a while, catch your breath, and let me finish the rest of tonight's story.",
    },
    "cheerful": {
        "zh_voice": "zh-CN-XiaoxiaoNeural",
        "zh_rate": "+0%",
        "zh_pitch": "+4Hz",
        "zh_text": "嘿，你终于来啦！我刚才一直在等你呢。今天天气这么好，别光站在那儿发呆啦，快过来跟我一起开启新的冒险吧！",
        "en_voice": "en-US-AnaNeural",
        "en_rate": "+0%",
        "en_pitch": "+2Hz",
        "en_text": "Hey, you're finally here! I was just waiting for you. The weather is way too good to just stand around—come on, let's dive right into today's adventure together!",
    },
}


def classify_token(tok: str, lang: str) -> Tuple[str, str]:
    t = tok.strip().lower()
    if not t:
        return "open", "E"
    if lang == "en":
        onset = "bilabial" if t[0] in "bpm" else ("fricative" if t[0] in "fvsz" else "open")
        for v_ch, v_cls in (("a", "A"), ("o", "O"), ("u", "U"), ("w", "U"), ("e", "E"), ("i", "I"), ("y", "I")):
            if v_ch in t:
                return onset, v_cls
        return onset, "E"
    h = sum(ord(c) for c in t)
    v = ("A", "O", "E", "I", "U")[h % 5]
    onset = "bilabial" if (h % 7 == 0) else "open"
    return onset, v


def master_audio(raw_mp3: Path, dst_mp3: Path) -> np.ndarray:
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp3),
            "-af", "highpass=f=85,equalizer=f=3200:t=q:w=1.5:g=1.4,loudnorm=I=-16:TP=-1.5:LRA=9",
            "-c:a", "libmp3lame", "-b:a", "192k", str(dst_mp3),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    wav_p = dst_mp3.with_suffix(".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(dst_mp3), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_p)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    with wave.open(str(wav_p), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    wav_p.unlink(missing_ok=True)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


async def synth_track(spec: Dict[str, str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_mp3 = out_dir / f".tmp_{spec['out_stem']}.mp3"
    dst_mp3 = out_dir / f"{spec['out_stem']}.mp3"
    dst_json = out_dir / f"{spec['out_stem']}.json"

    comm = edge_tts.Communicate(
        spec["text"],
        voice=spec["voice"],
        rate=spec["rate"],
        pitch=spec["pitch"],
        boundary="WordBoundary",
    )
    word_bounds: List[Dict] = []
    with open(raw_mp3, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                word_bounds.append({
                    "text": chunk["text"],
                    "t0": chunk["offset"] / 1e7,
                    "t1": (chunk["offset"] + chunk["duration"]) / 1e7,
                })

    wav = master_audio(raw_mp3, dst_mp3)
    raw_mp3.unlink(missing_ok=True)

    sr, fps = 16000, 60
    speech_dur = len(wav) / sr
    lead_in, lead_out = 0.50, 0.80
    total_dur = lead_in + speech_dur + lead_out
    n_frames = int(math.ceil(total_dur * fps))
    t_arr = np.arange(n_frames, dtype=np.float32) / fps

    win = int(sr * 0.032)
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    low_m = (freqs >= 150) & (freqs < 650)
    mid_m = (freqs >= 650) & (freqs < 2000)
    hi_m = (freqs >= 2000) & (freqs < 5500)
    rms = np.zeros(n_frames, dtype=np.float32)
    b_low = np.zeros(n_frames, dtype=np.float32)
    b_mid = np.zeros(n_frames, dtype=np.float32)
    b_hi = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        ts = (i / fps) - lead_in
        if 0.0 <= ts < speech_dur:
            c = int(ts * sr)
            s0 = max(0, c - win // 2)
            s1 = min(len(wav), s0 + win)
            seg = np.zeros(win, dtype=np.float32)
            seg[: s1 - s0] = wav[s0:s1]
            rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-10))
            mag = np.abs(np.fft.rfft(seg * hann))
            tot = float(mag.sum()) + 1e-6
            b_low[i] = float(mag[low_m].sum()) / tot
            b_mid[i] = float(mag[mid_m].sum()) / tot
            b_hi[i] = float(mag[hi_m].sum()) / tot

    active_rms = rms[rms > 0.008]
    ref_rms = float(np.percentile(active_rms, 90)) if len(active_rms) > 10 else 0.12
    amp_raw = np.clip(((rms - 0.009) / max(ref_rms - 0.009, 0.02)), 0.0, 1.15)
    amp_raw = np.clip(amp_raw ** 0.78, 0.0, 1.0)
    amp = np.zeros_like(amp_raw)
    cur = 0.0
    for i in range(n_frames):
        alpha = 0.55 if amp_raw[i] > cur else 0.24
        cur = cur + (amp_raw[i] - cur) * alpha
        amp[i] = cur

    syl_events: List[Dict] = []
    for wb in word_bounds:
        onset, vowel = classify_token(wb["text"], spec["lang"])
        t0 = wb["t0"] + lead_in
        t1 = max(t0 + 0.06, wb["t1"] + lead_in)
        syl_events.append({"onset": onset, "vowel": vowel, "t0": t0, "t1": t1})

    pause_times: List[float] = []
    for k in range(len(syl_events) - 1):
        gap = syl_events[k + 1]["t0"] - syl_events[k]["t1"]
        if gap >= 0.24:
            pause_times.append(0.5 * (syl_events[k]["t1"] + syl_events[k + 1]["t0"]))
    if not pause_times:
        pause_times = [lead_in + speech_dur * 0.35, lead_in + speech_dur * 0.72]
    pause_times.append(lead_in + speech_dur + 0.22)

    keys = ["open", "A", "I", "U", "E", "O", "funnel", "pucker", "press", "jaw", "form"]
    raw_tracks = {k: np.zeros(n_frames, dtype=np.float32) for k in keys}
    for ev in syl_events:
        f0 = max(0, int(round(ev["t0"] * fps)))
        f1 = min(n_frames, int(round(ev["t1"] * fps)))
        if f1 <= f0:
            continue
        prof = VOWEL_PROFILES[ev["vowel"]]
        bilab_end = f0 + max(1, min(3, int((f1 - f0) * 0.22))) if ev["onset"] == "bilabial" else f0
        for f in range(f0, f1):
            a = float(amp[f]) * 0.90
            if ev["onset"] == "bilabial" and f < bilab_end:
                raw_tracks["open"][f] = 0.0
                raw_tracks["press"][f] = -0.35
                raw_tracks["pucker"][f] = -0.14
            else:
                e_drive = max(0.0, min(1.0, a * 1.05))
                spec_round = np.clip((b_low[f] - b_hi[f]) * 0.24, -0.08, 0.10)
                raw_tracks["open"][f] = prof["open"] * e_drive
                raw_tracks["A"][f] = (prof["A"] * 0.7 + b_mid[f] * 0.35) * e_drive
                raw_tracks["I"][f] = (prof["I"] * 0.7 + b_hi[f] * 0.35) * e_drive
                raw_tracks["U"][f] = np.clip((prof["U"] + max(0.0, spec_round)) * e_drive, 0.0, 1.0)
                raw_tracks["E"][f] = prof["E"] * e_drive
                raw_tracks["O"][f] = np.clip((prof["O"] + max(0.0, spec_round)) * e_drive, 0.0, 1.0)
                raw_tracks["funnel"][f] = prof["funnel"] * e_drive
                raw_tracks["pucker"][f] = prof["pucker"] * e_drive
                raw_tracks["form"][f] = prof["form"] * e_drive

    for f in range(n_frames):
        if amp[f] > 0.14 and raw_tracks["open"][f] == 0.0 and raw_tracks["press"][f] == 0.0:
            raw_tracks["open"][f] = float(amp[f]) * 0.68
            raw_tracks["A"][f] = float(amp[f]) * (0.25 + 0.45 * b_mid[f])
            raw_tracks["I"][f] = float(amp[f]) * (0.45 * b_hi[f])
            raw_tracks["O"][f] = float(amp[f]) * (0.45 * b_low[f])

    tracks: Dict[str, np.ndarray] = {}
    for k, arr in raw_tracks.items():
        sig = 1.2 if k in ("open", "press") else 1.8
        sm = gaussian_filter1d(arr, sigma=sig)
        if k != "form":
            sm = np.where((amp < 0.03) & (raw_tracks["press"] == 0.0), sm * np.clip(amp / 0.03, 0.0, 1.0), sm)
        if k == "open":
            sm = np.where(sm < 0.025, 0.0, sm)
        tracks[k] = sm

    acting, emotions_meta = build_semantic_acting_tracks(
        text=spec["text"],
        mood=spec["mood"],
        amp=amp,
        t_arr=t_arr,
        lead_in=lead_in,
        speech_dur=speech_dur,
        pause_times=pause_times,
    )

    def q(a: np.ndarray, nd: int = 3) -> List[float]:
        return [round(float(x), nd) for x in a]

    out_data = {
        "char_id": spec["char_id"],
        "text": spec["text"],
        "voice": spec["label"],
        "audio": f"./{dst_mp3.name}",
        "fps": fps,
        "lead_in": lead_in,
        "duration": round(total_dur, 3),
        "n_frames": n_frames,
        "emotions": emotions_meta,
        "tracks": {
            "open": q(tracks["open"]),
            "A": q(tracks["A"]),
            "I": q(tracks["I"]),
            "U": q(tracks["U"]),
            "E": q(tracks["E"]),
            "O": q(tracks["O"]),
            "funnel": q(tracks["funnel"]),
            "pucker": q(tracks["pucker"]),
            "press": q(tracks["press"]),
            "jaw": q(tracks["jaw"]),
            "form": q(np.clip(tracks["form"] + acting["formBias"], -0.45, 0.75)),
            "nodY": q(acting["nodY"], 2),
            "tiltZ": q(acting["tiltZ"], 2),
            "yawX": q(acting["yawX"], 2),
            "bodyX": q(acting["bodyX"], 2),
            "bodyZ": q(acting["bodyZ"], 2),
            "bodyLean": q(acting["bodyLean"]),
            "gazeX": q(acting["gazeX"]),
            "gazeY": q(acting["gazeY"]),
            "browY": q(acting["browY"]),
            "browAngle": q(acting["browAngle"]),
            "browForm": q(acting["browForm"]),
            "smile": q(acting["smile"]),
            "cheek": q(acting["cheek"]),
            "squint": q(acting["squint"]),
            "eyeOpen": q(acting["eyeOpen"]),
        },
    }
    dst_json.write_text(json.dumps(out_data, ensure_ascii=False), encoding="utf-8")
    print(f"[voice] Built {dst_mp3.name} + {dst_json.name} ({total_dur:.2f}s, {len(word_bounds)} words, {len(emotions_meta)} emotion clauses, {len(pause_times)} blinks)", flush=True)


def enrich_existing_voice_json(json_path: Path, mood: str) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    tr = data.get("tracks") or {}
    fps = int(data.get("fps") or 60)
    n_frames = int(data.get("n_frames") or len(tr.get("open") or []))
    if n_frames <= 0:
        return
    t_arr = np.arange(n_frames, dtype=np.float32) / fps
    lead_in = float(data.get("lead_in") or 0.5)
    total_dur = float(data.get("duration") or (n_frames / fps))
    open_arr = np.asarray(tr.get("open") or np.zeros(n_frames), dtype=np.float32)
    amp = np.clip(open_arr / max(float(np.percentile(open_arr[open_arr > 0.05], 90)) if np.any(open_arr > 0.05) else 0.7, 0.25), 0.0, 1.0)
    nz = np.where(open_arr > 0.04)[0]
    speech_dur = float((nz[-1] - nz[0]) / fps) if len(nz) > 10 else max(1.0, total_dur - lead_in - 0.8)
    lead_eff = float(nz[0] / fps) if len(nz) > 10 else lead_in
    # Extract existing blink timestamps from eyeOpen valleys or quiet gaps
    eye_old = np.asarray(tr.get("eyeOpen") or np.ones(n_frames), dtype=np.float32)
    pause_times: List[float] = []
    in_b = False
    for i in range(n_frames):
        if eye_old[i] < 0.25 and not in_b:
            pause_times.append(max(0.0, float(t_arr[i]) - 0.06))
            in_b = True
        elif eye_old[i] > 0.7:
            in_b = False
    if not pause_times:
        pause_times = [lead_eff + speech_dur * 0.32, lead_eff + speech_dur * 0.68, lead_eff + speech_dur + 0.18]

    acting, emotions_meta = build_semantic_acting_tracks(
        text=str(data.get("text") or ""),
        mood=mood,
        amp=amp,
        t_arr=t_arr,
        lead_in=lead_eff,
        speech_dur=speech_dur,
        pause_times=pause_times,
    )

    def q(a: np.ndarray, nd: int = 3) -> List[float]:
        return [round(float(x), nd) for x in a]

    tr["nodY"] = q(acting["nodY"], 2)
    tr["tiltZ"] = q(acting["tiltZ"], 2)
    tr["yawX"] = q(acting["yawX"], 2)
    tr["bodyX"] = q(acting["bodyX"], 2)
    tr["bodyZ"] = q(acting["bodyZ"], 2)
    tr["bodyLean"] = q(acting["bodyLean"])
    tr["gazeX"] = q(acting["gazeX"])
    tr["gazeY"] = q(acting["gazeY"])
    tr["browY"] = q(acting["browY"])
    tr["browAngle"] = q(acting["browAngle"])
    tr["browForm"] = q(acting["browForm"])
    tr["smile"] = q(acting["smile"])
    tr["cheek"] = q(acting["cheek"])
    tr["squint"] = q(acting["squint"])
    tr["eyeOpen"] = q(acting["eyeOpen"])
    base_form = np.asarray(tr.get("form") or np.zeros(n_frames), dtype=np.float32)
    tr["form"] = q(np.clip(base_form * 0.55 + acting["formBias"], -0.45, 0.75))
    data["emotions"] = emotions_meta
    data["tracks"] = tr
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"[voice] Enriched {json_path.name} (mood={mood}, {len(emotions_meta)} clauses: {[e['mood'] for e in emotions_meta]})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate or enrich ZH + EN voice & semantic acting tracks for Route B")
    ap.add_argument("--char-id", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--mood", choices=["stoic", "warm", "cheerful"], default="warm")
    ap.add_argument("--zh-text", default=None)
    ap.add_argument("--en-text", default=None)
    ap.add_argument("--out-dir", type=Path, default=STAGE_DIR)
    ap.add_argument("--enrich-all", action="store_true", help="Enrich all registered stage voice JSONs with semantic emotion acting (keeps existing MP3 audio intact)")
    args = ap.parse_args()

    if args.enrich_all:
        reg = json.loads((ROUTE_B / "characters.json").read_text(encoding="utf-8"))
        for ch in reg.get("characters") or []:
            cid = ch["id"]
            mood = ch.get("mouth_mood") or "warm"
            for stem in (f"voice_{cid}.json", f"voice_{cid}_en.json"):
                jp = args.out_dir / stem
                if jp.exists():
                    enrich_existing_voice_json(jp, mood)
        return

    if not args.char_id or not args.label:
        ap.error("--char-id and --label are required unless --enrich-all is set")

    preset = MOOD_PRESETS[args.mood]
    specs = [
        {
            "char_id": args.char_id,
            "lang": "zh",
            "mood": args.mood,
            "out_stem": f"voice_{args.char_id}",
            "voice": preset["zh_voice"],
            "rate": preset["zh_rate"],
            "pitch": preset["zh_pitch"],
            "label": f"{args.label} · 中文配音",
            "text": args.zh_text or preset["zh_text"],
        },
        {
            "char_id": args.char_id,
            "lang": "en",
            "mood": args.mood,
            "out_stem": f"voice_{args.char_id}_en",
            "voice": preset["en_voice"],
            "rate": preset["en_rate"],
            "pitch": preset["en_pitch"],
            "label": f"{args.label} · EN",
            "text": args.en_text or preset["en_text"],
        },
    ]

    async def _run():
        await asyncio.gather(*(synth_track(s, args.out_dir) for s in specs))

    asyncio.run(_run())


if __name__ == "__main__":
    main()
