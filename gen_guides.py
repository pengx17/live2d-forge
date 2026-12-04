#!/usr/bin/env python3
"""
Automated Generative Fill / Image-Edit guide generator for Route B Live2D characters.

Generates 1:1 pixel-aligned guides directly from See-through layers + original portrait:
  1. `back_hair`  -> `assets/guides/<cid>_backhair_clean.jpg` (occluded hair strands on #FFFFFF)
  2. `open_mouth` -> `assets/guides/<cid>_open_mouth.jpg`     (dainty open smile on #FFFFFF)

Supports pluggable backends (`--provider auto|codex|gemini|openai`):
  - `gemini`: Gemini Image Edit REST API (`GEMINI_API_KEY`, default `gemini-2.5-flash-image`)
  - `openai`: OpenAI Images Edit REST API (`OPENAI_API_KEY`, `gpt-image-1`, with explicit occlusion mask)
  - `codex`:  Local logged-in `codex exec` CLI image-edit tool (zero extra API key on logged-in stations)

Every generated candidate is quantitatively scored (1:1 silhouette overlap, crown alignment,
anti-slime high-frequency strand detail ratio, and outside-ROI drift) before selection and
automatic registration into `route_b/characters.json`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROUTE_B = Path(__file__).resolve().parent

CAPE_COVER_FILES = (
    "topwear.png",
    "bottomwear.png",
    "legwear.png",
    "handwear.png",
    "arm_L.png",
    "arm_R.png",
    "back hair.png",
    "front hair.png",
    "face.png",
    "neck.png",
    "jabot.png",
    "neckwear.png",
    "headwear.png",
    "ears.png",
    "earwear.png",
    "tail.png",
    "objects.png",
)

OCCLUDER_FILES = (
    "face.png",
    "head.png",
    "front hair.png",
    "neck.png",
    "topwear.png",
    "bottomwear.png",
    "body.png",
    "handwear.png",
    "neckwear.png",
    "ears.png",
    "jabot.png",
    "arm_L.png",
    "arm_R.png",
)


def resolve_provider(provider: str) -> str:
    if provider != "auto":
        return provider
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if shutil.which("codex"):
        return "codex"
    raise SystemExit(
        "No Generative Fill provider available: set GEMINI_API_KEY or OPENAI_API_KEY, "
        "or install/log in to the `codex` CLI."
    )


def _rgba_on_white(rgba: np.ndarray) -> np.ndarray:
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32)
    return np.clip(255.0 * (1.0 - a) + rgb * a, 0.0, 255.0).astype(np.uint8)


def _load_rgba_1024(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    if im.size != (1024, 1024):
        im = im.resize((1024, 1024), Image.Resampling.LANCZOS)
    return np.array(im, dtype=np.uint8)


def _build_fg_occluder_mask(seethrough_dir: Path) -> np.ndarray:
    occ = np.zeros((1024, 1024), dtype=bool)
    for fn in OCCLUDER_FILES:
        p = seethrough_dir / fn
        if p.exists():
            occ |= _load_rgba_1024(p)[:, :, 3] > 20
    return occ


def _extract_white_bg_mask(rgb: np.ndarray) -> np.ndarray:
    H, W = rgb.shape[:2]
    minc = rgb.min(axis=-1)
    sat = rgb.max(axis=-1) - minc
    is_near_white = (minc >= 234) & (sat <= 14)
    ff_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
    work = is_near_white.astype(np.uint8) * 255
    for sx, sy in (
        (0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1),
        (W // 2, 0), (W // 2, H - 1), (0, H // 2), (W - 1, H // 2),
    ):
        if work[sy, sx] == 255:
            cv2.floodFill(work, ff_mask, (sx, sy), 128)
    return work == 128


def detect_unclaimed_back_cape(seethrough_dir: Path, orig_path: Path) -> Tuple[np.ndarray, int]:
    orig = _load_rgba_1024(orig_path)
    if int((orig[:, :, 3] < 245).sum()) < 1000:
        return np.zeros((1024, 1024), dtype=bool), 0
    covered = np.zeros((1024, 1024), dtype=bool)
    bh_raw = None
    for fn in CAPE_COVER_FILES:
        p = seethrough_dir / fn
        if not p.exists():
            continue
        arr = _load_rgba_1024(p)
        if fn == "back hair.png":
            bh_raw = arr
        else:
            covered |= arr[:, :, 3] > 25

    if bh_raw is not None:
        bh_m = bh_raw[:, :, 3] > 25
        bh_vis = bh_m & (~covered) & (orig[:, :, 3] > 60)
        if int(bh_vis.sum()) > 300:
            bh_f = bh_raw[:, :, :3].astype(np.float32)
            orig_f = orig[:, :, :3].astype(np.float32)
            bh_lum_med = float(np.median(bh_f[bh_vis].mean(axis=-1)))
            if bh_lum_med < 165.0:
                orig_lum = orig_f.mean(axis=-1)
                orig_sat = orig_f.max(axis=-1) - orig_f.min(axis=-1)
                d_bh = np.linalg.norm(orig_f - bh_f, axis=-1)
                foreign = bh_vis & (d_bh > 72.0) & (orig_lum > bh_lum_med + 65.0) & (orig_lum > 185.0) & (orig_sat < 42.0)
                if int(foreign.sum()) >= 120:
                    fc = cv2.morphologyEx(foreign.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                    bh_m = bh_m & (~fc)
        covered |= bh_m

    eye_p = seethrough_dir / "eyelash.png"
    eye_y = 350.0
    if eye_p.exists():
        eys = np.where(_load_rgba_1024(eye_p)[:, :, 3] > 25)[0]
        if len(eys) > 10:
            eye_y = float(eys.mean())
    y_cut = int(eye_y + 0.16 * 1024)
    uncl = (orig[:, :, 3] > 60) & (~covered)
    uncl[:y_cut, :] = False
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(uncl.astype(np.uint8), 8)
    cape_m = np.zeros((1024, 1024), dtype=bool)
    for k in range(1, n_cc):
        if int(st[k, cv2.CC_STAT_AREA]) >= 1500:
            cape_m |= lbl == k
    return cape_m, int(cape_m.sum())


def _backhair_prompt(feedback: str = "") -> str:
    extra = f"\n\nMANDATORY CORRECTION FROM PREVIOUS ATTEMPT:\n{feedback.strip()}" if feedback.strip() else ""
    return (
        "Edit the first attached 1024x1024 image (`bh_input.png`, a character's isolated back hair on pure white #FFFFFF) "
        "using the second attached image (`orig_ref.png`) strictly as a brush/lineart/shading style reference.\n\n"
        "CRITICAL REQUIREMENTS (Live2D under-layer — EXACT 1:1 PIXEL ALIGNMENT):\n"
        "1. STRICT 1:1 ALIGNMENT: Keep the EXACT 1024x1024 framing, crown position, outer hair silhouette, outer curls, "
        "and overall hemline of `bh_input.png`. Do NOT zoom, shift, crop, rotate, or widen the outer contour.\n"
        "2. SOLID CONTINUOUS INTERIOR BEHIND FACE, NECK & BODY (ZERO HOLLOW CUTOUTS): The center region of `bh_input.png` "
        "behind where the character's face, ears, neck, and shoulders/torso were removed is blurry or flat. Repaint that "
        "ENTIRE interior SOLIDLY with CRISP, LAYERED, HAND-PAINTED HAIR STRANDS & CURLS connecting the left and right sides "
        "seamlessly from crown through nape and down to the hemline, matching the EXACT lineart weight, brush texture, color "
        "gradient, highlights, and shadow depth of the visible outer hair in `orig_ref.png`. NEVER leave a white face-shaped "
        "cutout, hollow arch, or vertical white gap down the middle! End the rear nape/bottom hemline with natural wispy "
        "tapered hair tips (NEVER a flat ruler-straight horizontal cutoff line).\n"
        "3. NO SLIME OR CLOTHING BLEED: Zero flat blurred fills, zero grey fog, zero clothing/cape/collar/earring/tassel/skin/neck/shoulder ghosting.\n"
        "4. PURE SOLID WHITE `#FFFFFF` BACKGROUND ONLY outside the hair silhouette: No face, no ears, no body, no clothes, no drop shadow, no text."
        + extra
    )


def _backcape_prompt(feedback: str = "") -> str:
    extra = f"\n\nMANDATORY CORRECTION FROM PREVIOUS ATTEMPT:\n{feedback.strip()}" if feedback.strip() else ""
    return (
        "Edit the first attached 1024x1024 image (`cape_input.png`, a character's visible outer back-cape / haori / cloak / "
        "flowing coat-tails isolated on pure white `#FFFFFF`) using the second attached image (`orig_ref.png`) strictly as "
        "a fabric/lineart/shading style reference.\n\n"
        "CRITICAL REQUIREMENTS (Live2D rear-most garment under-layer — EXACT 1:1 PIXEL ALIGNMENT):\n"
        "1. STRICT 1:1 ALIGNMENT: Keep every visible pixel, outer hem, trim, and silhouette of `cape_input.png` at the EXACT "
        "same 1024x1024 pixel coordinates. Do NOT shift, zoom, crop, or shrink the visible cape wings/tails.\n"
        "2. SEAMLESSLY COMPLETE THE OCCLUDED BEHIND-BODY CAPE INTERIOR: Where the character's hair, arms, torso, and skirt "
        "occluded the cape in `orig_ref.png`, paint clean, continuous, natural interior cape fabric & lining connecting the "
        "left and right visible panels smoothly behind the torso/shoulders/hair (so swinging hair and arms reveal clean continuous "
        "fabric with ZERO jagged cutouts, notches, or white gaps!).\n"
        "3. ZERO FOREGROUND OBJECTS: Do NOT draw any hair strands, head, face, arms, hands, skirt pleats, or drop shadows. "
        "Draw ONLY the rear cape/haori/coat-tail fabric itself.\n"
        "4. PURE SOLID WHITE `#FFFFFF` BACKGROUND ONLY outside the cape silhouette."
        + extra
    )


def _open_mouth_prompt(mood: str = "warm", feedback: str = "") -> str:
    extra = f"\n\nMANDATORY CORRECTION FROM PREVIOUS ATTEMPT:\n{feedback.strip()}" if feedback.strip() else ""
    m = (mood or "warm").strip().lower()
    if m in ("stoic", "cool", "calm", "aloof", "serious"):
        mouth_desc = (
            "2. ONLY OPEN THE MOUTH — COMPOSED, DIGNIFIED STOIC SPEAKING MOUTH MATCHING `orig_ref.png`'S EXACT ART STYLE: "
            "Edit ONLY the closed mouth into a calm, composed, poised neutral speaking mouth ('ah' syllable, speaking "
            "quietly with total composure — NOT a wide grin and NOT a tiny flat 3px slit!).\n"
            "   - EXACT STYLE & NATURAL LIP FIDELITY: Match `orig_ref.png`'s exact rendering style and lip palette "
            "(if semi-realistic / painterly, preserve the soft sculpted pale natural lip shading and gentle chin light "
            "from `orig_ref.png`; if 2D cel-shaded anime, match the crisp thin dark-brown lineart). NEVER draw heavy "
            "dark burgundy/red lipstick or a toothless pitch-black cartoon hole!\n"
            "   - PROPORTIONAL ALMOND SHAPE WITH SUBTLE NATURAL UPPER TEETH: Keep the left and right mouth corners at the "
            "same composed horizontal width as `orig_ref.png` tapering cleanly to pointed corners (center opening height "
            "~26-34% of mouth width, graceful and restrained). Always include a clean, subtle thin white upper-teeth edge "
            "tucked naturally under the upper lip, soft shadowed inner depth, and a muted pale natural tongue tint at the "
            "bottom. Keep eyes, eyebrows, nose, cheeks, and chin 100% pixel-identical to `orig_ref.png`."
        )
    elif m in ("cheerful", "bright", "playful"):
        mouth_desc = (
            "2. ONLY OPEN THE MOUTH — LIVELY ANIME SPEAKING SMILE: Edit ONLY the closed mouth into a clean, lively "
            "anime open speaking smile ('ah' vowel shape) matching the character's energetic art style — crisp thin lip "
            "contours, a subtle hint of upper teeth, and a clean warm pink-red mouth interior without jaw or chin distortion."
        )
    else:
        mouth_desc = (
            "2. ONLY OPEN THE MOUTH — GRACEFUL PROPORTIONAL SPEAKING SMILE: Edit ONLY the closed mouth into a delicate, "
            "natural poised open speaking smile ('ah' vowel shape) matching the EXACT art style and lineart weight of `orig_ref.png`.\n"
            "   - MATCH CLOSED-SMILE WIDTH & DAINTY HEIGHT (NEVER A NARROW TALL GAPING HOLE!): Keep the left and right mouth "
            "corners at the EXACT SAME horizontal width and gentle smile position as the closed mouth in `orig_ref.png` "
            "(tapered pointed corners, NOT pinched narrower). Open moderately and gracefully (center height ~28-36% of mouth "
            "width, NEVER a tall wide-open shouting D-shape!).\n"
            "   - CLEAN ART-FAITHFUL RENDERING: If `orig_ref.png` is 2D cel-shaded anime, draw crisp thin dark-brown ink "
            "contours matching the eyelash lineart, flat clean skin right up to the ink rim (NO heavy 3D lipstick or blurry "
            "extra chin shadows), a delicate thin white upper-teeth edge tucked neatly under the upper lip, and a clean flat "
            "cel-shaded warm coral-pink interior. Keep eyes, nose, cheeks, chin, and jawline 100% pixel-identical to `orig_ref.png`."
        )
    return (
        "Edit the attached 1024x1024 character portrait (`orig_ref.png`) on a pure solid white `#FFFFFF` background.\n\n"
        "CRITICAL REQUIREMENTS (Live2D PaintedMorph open-mouth frame — EXACT 1:1 PIXEL ALIGNMENT):\n"
        "1. PIXEL-IDENTICAL EVERYWHERE EXCEPT THE MOUTH: Keep the framing, pose, eyes, eyebrows, nose, jawline, hair, "
        "clothing, lighting, and `#FFFFFF` background 100% IDENTICAL to `orig_ref.png`. Zero zoom, shift, or redraw.\n"
        + mouth_desc
        + extra
    )


def _call_codex(prompt: str, input_paths: List[Path], workdir: Path, tag: str, keep_alpha: bool = False) -> Optional[Image.Image]:
    out_file = workdir / f"{tag}_out.png"
    log_md = workdir / f"{tag}_codex.md"
    task = (
        f"Call `tools.image_gen__imagegen` ONCE with `num_last_images_to_include: {len(input_paths)}` "
        "to EDIT the attached 1024x1024 image(s). "
        if input_paths else
        "Call `tools.image_gen__imagegen` ONCE to GENERATE a new 1024x1024 image from the description below. "
    )
    full_prompt = (
        task + "Do NOT run shell scripts or write source code. "
        "Return the generated image with `generatedImage(result)` and reply: done.\n\n"
        + prompt
    )
    cmd = [
        "codex",
        "exec",
        "--sandbox",
        "workspace-write",
        "--skip-git-repo-check",
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "model_reasoning_effort=low",
    ]
    model = os.environ.get("CODEX_IMAGE_MODEL")
    if model:
        cmd.extend(["-m", model])
    for p in input_paths:
        cmd.extend(["-i", str(p)])
    cmd.extend(["--cd", str(workdir), "-o", str(log_md), full_prompt])

    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if out_file.exists() and out_file.stat().st_size > 10_000:
        return Image.open(out_file).convert("RGBA" if keep_alpha else "RGB")
    m = re.search(r"session id:\s*(\S+)", combined)
    if not m:
        print(f"  [codex/{tag}] missing session id (rc={proc.returncode})", flush=True)
        return None
    gen_dir = Path.home() / ".codex" / "generated_images" / m.group(1)
    imgs = sorted(
        [p for p in gen_dir.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")],
        key=lambda p: p.stat().st_mtime,
    ) if gen_dir.exists() else []
    if not imgs:
        print(f"  [codex/{tag}] no generated image found in {gen_dir}", flush=True)
        return None
    return Image.open(imgs[-1]).convert("RGBA" if keep_alpha else "RGB")


def _call_gemini(prompt: str, input_paths: List[Path]) -> Optional[Image.Image]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    model = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: List[dict] = [{"text": prompt}]
    for p in input_paths:
        parts.append({
            "inlineData": {
                "mimeType": "image/png",
                "data": base64.b64encode(p.read_bytes()).decode("ascii"),
            }
        })
    body = json.dumps({
        "contents": [{"parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="ignore")[:300]
        print(f"  [gemini] HTTP {e.code}: {err_txt}", flush=True)
        return None
    for cand in data.get("candidates") or []:
        for part in (cand.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return Image.open(io.BytesIO(base64.b64decode(inline["data"]))).convert("RGB")
    print("  [gemini] response contained no image part", flush=True)
    return None


def _encode_multipart(fields: List[Tuple[str, str]], files: List[Tuple[str, str, bytes, str]]) -> Tuple[bytes, str]:
    boundary = f"----route-b-{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for k, v in fields:
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    for field_name, filename, data, content_type in files:
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        )
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _call_openai(prompt: str, input_paths: List[Path], mask_path: Optional[Path] = None) -> Optional[Image.Image]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-1")
    fields = [
        ("model", model),
        ("prompt", prompt),
        ("size", "1024x1024"),
        ("quality", "high"),
    ]
    files: List[Tuple[str, str, bytes, str]] = []
    field_key = "image[]" if len(input_paths) > 1 else "image"
    for p in input_paths:
        files.append((field_key, p.name, p.read_bytes(), "image/png"))
    if mask_path is not None and mask_path.exists():
        files.append(("mask", mask_path.name, mask_path.read_bytes(), "image/png"))
    body, ctype = _encode_multipart(fields, files)
    req = urllib.request.Request(
        "https://api.openai.com/v1/images/edits",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": ctype},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="ignore")[:300]
        print(f"  [openai] HTTP {e.code}: {err_txt}", flush=True)
        return None
    item = (data.get("data") or [{}])[0]
    if item.get("b64_json"):
        return Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert("RGB")
    if item.get("url"):
        with urllib.request.urlopen(item["url"], timeout=60) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    return None


def _run_provider(
    provider: str,
    prompt: str,
    input_paths: List[Path],
    workdir: Path,
    tag: str,
    mask_path: Optional[Path] = None,
) -> Optional[Image.Image]:
    if provider == "codex":
        im = _call_codex(prompt, input_paths, workdir, tag)
    elif provider == "gemini":
        im = _call_gemini(prompt, input_paths)
    elif provider == "openai":
        im = _call_openai(prompt, input_paths, mask_path=mask_path)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    if im is None:
        return None
    if im.size != (1024, 1024):
        im = im.resize((1024, 1024), Image.Resampling.LANCZOS)
    return im


def _compute_backhair_cavities(
    bh_raw: np.ndarray,
    seethrough_dir: Path,
    fg_occ: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    bh_a = bh_raw[:, :, 3] > 30
    H, W = bh_a.shape
    fc_p = seethrough_dir / "face.png"
    nk_p = seethrough_dir / "neck.png"
    fc = (_load_rgba_1024(fc_p)[:, :, 3] > 40) if fc_p.exists() else np.zeros((H, W), dtype=bool)
    nk = (_load_rgba_1024(nk_p)[:, :, 3] > 40) if nk_p.exists() else np.zeros((H, W), dtype=bool)
    head_occ = fc.copy()
    nk_ys = np.where(nk.any(axis=1))[0]
    if len(nk_ys):
        y_nape_hi = min(H, int(nk_ys.min() + 0.40 * (nk_ys.max() - nk_ys.min())))
        head_occ[:y_nape_hi] |= nk[:y_nape_hi]
    fc_xs = np.where(fc)[1]
    fcx = int(np.median(fc_xs)) if len(fc_xs) > 20 else W // 2
    span = np.zeros((H, W), dtype=bool)
    for y in range(H):
        bxs = np.where(bh_a[y])[0]
        if len(bxs) < 4:
            continue
        if bxs.min() < fcx - 12 and bxs.max() > fcx + 12:
            span[y, int(bxs.min()) : int(bxs.max()) + 1] = True
    # Smooth vertical continuity so tiny 1-row breaks at jawline don't interrupt interior fill
    span = cv2.morphologyEx(span.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 7), np.uint8)) > 128
    interior_cavity = span & fg_occ & (~bh_a)
    head_cavity = span & head_occ
    return interior_cavity, head_cavity


def score_backhair_candidate(
    cand_rgb: np.ndarray,
    bh_raw: np.ndarray,
    fg_occ: np.ndarray,
    interior_cavity: Optional[np.ndarray] = None,
    head_cavity: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    bg_m = _extract_white_bg_mask(cand_rgb)
    cln_m = ~bg_m
    vis_m = (bh_raw[:, :, 3] > 40) & (~fg_occ)
    occ_m = (bh_raw[:, :, 3] > 30) & fg_occ

    vis_cov = float((vis_m & cln_m).sum()) / max(int(vis_m.sum()), 1)
    occ_cov = float((occ_m & cln_m).sum()) / max(int(occ_m.sum()), 1)
    head_cav_cov = 1.0
    if head_cavity is not None and int(head_cavity.sum()) >= 300:
        head_cav_cov = float((head_cavity & cln_m).sum()) / float(head_cavity.sum())
    int_cav_cov = 1.0
    if interior_cavity is not None and int(interior_cavity.sum()) >= 400:
        int_cav_cov = float((interior_cavity & cln_m).sum()) / float(interior_cavity.sum())

    c_ys = np.where(cln_m)[0]
    o_ys = np.where(bh_raw[:, :, 3] > 30)[0]
    crown_dy = abs(float(np.percentile(c_ys, 0.5)) - float(np.percentile(o_ys, 0.5))) if (len(c_ys) > 300 and len(o_ys) > 300) else 999.0

    lum_c = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf_c = np.abs(lum_c - cv2.GaussianBlur(lum_c, (0, 0), 2.2))
    lum_v = cv2.cvtColor(bh_raw[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf_v = np.abs(lum_v - cv2.GaussianBlur(lum_v, (0, 0), 2.2))
    occ_core = cv2.erode((occ_m & cln_m).astype(np.uint8) * 255, np.ones((7, 7), np.uint8), iterations=1) > 128
    vis_core = cv2.erode(vis_m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8), iterations=1) > 128
    occ_hf = float(hf_c[occ_core].mean()) if occ_core.any() else 0.0
    vis_hf = float(hf_v[vis_core].mean()) if vis_core.any() else 1.0
    detail_ratio = occ_hf / max(vis_hf, 1e-3)

    foreign_bleed_frac = 0.0
    if vis_core.any() and occ_core.any():
        vis_lum_med = float(np.median(lum_v[vis_core]))
        if vis_lum_med < 165.0:
            c_f = cand_rgb.astype(np.float32)
            c_sat = c_f.max(axis=-1) - c_f.min(axis=-1)
            bleed = occ_core & (lum_c > vis_lum_med + 72.0) & (lum_c > 192.0) & (c_sat < 38.0)
            foreign_bleed_frac = float(bleed.sum()) / max(int(occ_core.sum()), 1)

    corners = np.concatenate([
        cand_rgb[:12, :12].reshape(-1, 3),
        cand_rgb[:12, -12:].reshape(-1, 3),
        cand_rgb[-12:, :12].reshape(-1, 3),
        cand_rgb[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    bg_white_min = float(np.percentile(corners.min(axis=-1), 5))

    reasons: List[str] = []
    if vis_cov < 0.85:
        reasons.append(f"visible hair contour shrank (vis_cov={vis_cov:.2f} < 0.85) — keep exact 1:1 outer silhouette")
    if occ_cov < 0.88:
        reasons.append(f"behind-body hair left empty gaps (occ_cov={occ_cov:.2f} < 0.88) — fill occluded torso area completely with hair strands")
    if head_cav_cov < 0.90:
        reasons.append(
            f"center behind face/nape left a hollow white cutout (head_cav_cov={head_cav_cov:.2f} < 0.90) — "
            "paint SOLID continuous hair filling the entire interior behind the face, ears, and upper neck"
        )
    if int_cav_cov < 0.82:
        reasons.append(
            f"center gap between left/right hair flanks left white (int_cav_cov={int_cav_cov:.2f} < 0.82) — "
            "fill the entire interior between left and right hair sides with continuous hair strands"
        )
    if crown_dy > 22.0:
        reasons.append(f"crown shifted vertically by {crown_dy:.1f}px — do not zoom or shift framing")
    if detail_ratio < 0.42:
        reasons.append(f"occluded interior too blurry/flat (detail_ratio={detail_ratio:.2f} < 0.42) — paint crisp layered hair strands")
    if foreign_bleed_frac > 0.08:
        reasons.append(f"bright clothing/cape color leaked into hair ({foreign_bleed_frac*100:.1f}%) — paint ONLY hair pigment, zero white fabric")
    if bg_white_min < 235.0:
        reasons.append(f"background is not pure #FFFFFF (min={bg_white_min:.0f})")

    passed = len(reasons) == 0
    score = (
        100.0 * vis_cov
        + 100.0 * occ_cov
        + 90.0 * head_cav_cov
        + 60.0 * int_cav_cov
        + 35.0 * min(detail_ratio, 1.35)
        - 1.2 * crown_dy
        - 120.0 * foreign_bleed_frac
        - (40.0 if not passed else 0.0)
    )
    return {
        "vis_cov": round(vis_cov, 4),
        "occ_cov": round(occ_cov, 4),
        "head_cav_cov": round(head_cav_cov, 4),
        "int_cav_cov": round(int_cav_cov, 4),
        "crown_dy": round(crown_dy, 1),
        "detail_ratio": round(detail_ratio, 3),
        "foreign_bleed_frac": round(foreign_bleed_frac, 4),
        "bg_white_min": round(bg_white_min, 1),
        "passed": bool(passed),
        "score": round(score, 2),
        "failure_reasons": reasons,
    }


def score_backcape_candidate(
    cand_rgb: np.ndarray,
    cape_vis_mask: np.ndarray,
    fg_occ: np.ndarray,
) -> Dict[str, object]:
    bg_m = _extract_white_bg_mask(cand_rgb)
    cln_m = ~bg_m
    vis_px = max(int(cape_vis_mask.sum()), 1)
    vis_cov = float((cape_vis_mask & cln_m).sum()) / vis_px
    cys, cxs = np.where(cape_vis_mask)
    cy0, cy1 = (int(cys.min()), int(cys.max())) if len(cys) else (300, 1023)
    cx0, cx1 = (int(cxs.min()), int(cxs.max())) if len(cxs) else (100, 924)

    bridge_box = np.zeros((1024, 1024), dtype=bool)
    bridge_box[max(0, cy0 - 60) : min(1024, cy1 + 20), max(0, cx0) : min(1024, cx1 + 1)] = True
    occ_fill_px = int((cln_m & fg_occ & bridge_box & (~cape_vis_mask)).sum())
    occ_fill_ratio = float(occ_fill_px) / vis_px

    head_zone_leak = int((cln_m[: max(0, cy0 - 95), :]).sum())
    corners = np.concatenate([
        cand_rgb[:12, :12].reshape(-1, 3),
        cand_rgb[:12, -12:].reshape(-1, 3),
        cand_rgb[-12:, :12].reshape(-1, 3),
        cand_rgb[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    bg_white_min = float(np.percentile(corners.min(axis=-1), 5))

    reasons: List[str] = []
    if vis_cov < 0.84:
        reasons.append(f"visible cape panels shifted/shrunk (vis_cov={vis_cov:.2f} < 0.84) — preserve exact 1:1 outer wings")
    if occ_fill_ratio < 0.12:
        reasons.append(f"behind-body cape interior not completed (occ_fill_ratio={occ_fill_ratio:.2f}) — connect left/right cape smoothly behind torso and hair")
    if head_zone_leak > 1800:
        reasons.append(f"foreground head/hair bled into cape layer ({head_zone_leak}px above shoulders) — draw ONLY the rear cape fabric")
    if bg_white_min < 235.0:
        reasons.append(f"background is not pure #FFFFFF (min={bg_white_min:.0f})")

    passed = len(reasons) == 0
    score = (
        120.0 * vis_cov
        + 40.0 * min(occ_fill_ratio, 1.2)
        - 0.008 * max(0, head_zone_leak - 400)
        - (40.0 if not passed else 0.0)
    )
    return {
        "vis_cov": round(vis_cov, 4),
        "occ_fill_px": occ_fill_px,
        "occ_fill_ratio": round(occ_fill_ratio, 3),
        "head_zone_leak_px": head_zone_leak,
        "bg_white_min": round(bg_white_min, 1),
        "passed": bool(passed),
        "score": round(score, 2),
        "failure_reasons": reasons,
    }


def _clean_mouth_bbox(seethrough_dir: Path) -> Tuple[np.ndarray, float, float, float, Tuple[int, int, int, int]]:
    mouth_p = seethrough_dir / "mouth.png"
    mouth_roi = np.zeros((1024, 1024), dtype=bool)
    mw_c, mcx, mcy = 40.0, 512.0, 380.0
    box = (420, 200, 604, 550)
    if mouth_p.exists():
        ma = _load_rgba_1024(mouth_p)[:, :, 3] > 20
        ma[:24, :] = False
        ma[-24:, :] = False
        ma[:, :24] = False
        ma[:, -24:] = False
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(ma.astype(np.uint8), 8)
        if n_cc > 1:
            best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            ma = (lbl == best)
        ys, xs = np.where(ma)
        if len(ys) > 10:
            mw_c = max(12.0, float(xs.max() - xs.min()))
            mcx = 0.5 * float(xs.min() + xs.max())
            mcy = 0.5 * float(ys.min() + ys.max())
            y0, y1 = max(0, int(ys.min()) - 28), min(1024, int(ys.max()) + 34)
            x0, x1 = max(0, int(xs.min()) - 28), min(1024, int(xs.max()) + 28)
            mouth_roi[y0:y1, x0:x1] = True
            box = (x0, y0, x1, y1)
    if not mouth_roi.any():
        mouth_roi[200:550, 420:604] = True
    return mouth_roi, mw_c, mcx, mcy, box


def _clean_mouth_mask(seethrough_dir: Path) -> np.ndarray:
    return _clean_mouth_bbox(seethrough_dir)[0]


def score_open_mouth_candidate(
    cand_rgb: np.ndarray,
    orig_white: np.ndarray,
    seethrough_dir: Path,
    mood: str = "warm",
) -> Dict[str, object]:
    mouth_roi, mw_c, mcx, mcy, (mx0, my0, mx1, my1) = _clean_mouth_bbox(seethrough_dir)

    diff = np.abs(cand_rgb.astype(np.float32) - orig_white.astype(np.float32)).mean(axis=-1)
    fg_nonwhite = (orig_white.min(axis=-1) < 245) & (~mouth_roi)
    if fg_nonwhite.any():
        outside_mae = float(diff[fg_nonwhite].mean())
    elif (~mouth_roi).any():
        outside_mae = float(diff[~mouth_roi].mean())
    else:
        outside_mae = 0.0
    mouth_delta = float(np.percentile(diff[mouth_roi], 95))

    chin_y0, chin_y1 = min(1024, my1), min(1024, my1 + 26)
    chin_mae = float(diff[chin_y0:chin_y1, mx0:mx1].mean()) if chin_y1 > chin_y0 else 0.0

    cav_w, cav_h, dx_frac = 0.0, 0.0, 1.0
    face_p = seethrough_dir / "face.png"
    if face_p.exists():
        face = _load_rgba_1024(face_p)
        rx0 = max(0, int(round(mcx - max(mw_c * 1.45, 58))))
        rx1 = min(1024, int(round(mcx + max(mw_c * 1.45, 58))))
        ry0 = max(0, int(round(mcy - max(mw_c * 0.90, 33))))
        ry1 = min(1024, int(round(mcy + max(mw_c * 1.35, 53))))
        fa_roi = (face[ry0:ry1, rx0:rx1, 3] > 180).astype(np.uint8)
        face_in = cv2.erode(fa_roi * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        open_roi = cand_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
        rh, rw = open_roi.shape[:2]
        nose_cut = max(0, int(round((mcy - 0.52 * mw_c) - ry0)))
        search = face_in.copy()
        search[:nose_cut, :] = False
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        mcx_r, mcy_r = mcx - rx0, mcy - ry0
        dist_c = np.hypot((xx - mcx_r) / max(0.85 * mw_c, 20.0), (yy - (mcy_r + 0.08 * mw_c)) / max(0.65 * mw_c, 18.0))
        skin_ring = face_in & (dist_c >= 0.85) & (dist_c <= 1.55)
        skin_ring[:nose_cut, :] = False
        olum = open_roi.mean(axis=-1)
        org = open_roi[:, :, 0] - open_roi[:, :, 1]
        if int(skin_ring.sum()) >= 30:
            slum = float(np.median(olum[skin_ring]))
            srg = float(np.median(org[skin_ring]))
            ld = slum - olum
            rgb_b = org - srg
            inner = search & (dist_c <= 0.95)
            p99 = float(np.percentile(ld[inner], 99.2)) if inner.any() else 100.0
            dthr = float(np.clip(p99 * 0.58, 72.0, 88.0))
            dark = inner & ((ld > dthr) | ((ld > 42.0) & (rgb_b > 40.0)))
            dc = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))) > 128
            cf = ndimage.binary_fill_holes(dc)
            nc, lc, sc, cc = cv2.connectedComponentsWithStats(cf.astype(np.uint8), 8)
            best_c, best_s = 0, -1.0
            for k in range(1, nc):
                area = float(sc[k, cv2.CC_STAT_AREA])
                if area < 24:
                    continue
                d = float(np.hypot(cc[k][0] - mcx_r, cc[k][1] - (mcy_r + 3.0)))
                s = area / (1.0 + (d / 22.0) ** 2)
                if s > best_s:
                    best_s, best_c = s, k
            if best_c > 0:
                cys, cxs = np.where(lc == best_c)
                cav_w = float(cxs.max() - cxs.min())
                cav_h = float(cys.max() - cys.min())
                dx_frac = abs((rx0 + 0.5 * (cxs.min() + cxs.max())) - mcx) / mw_c

    w_rat = cav_w / max(mw_c, 1.0)
    asp = cav_h / max(cav_w, 1.0)
    m = (mood or "warm").strip().lower()
    w_lo = 0.48 if m in ("stoic", "cool", "calm", "aloof", "serious") else 0.58
    asp_hi = 0.68 if m in ("cheerful", "bright", "playful") else 0.52
    target_w = 0.72 if m in ("stoic", "cool", "calm", "aloof", "serious") else 0.88
    target_asp = 0.46 if m in ("cheerful", "bright", "playful") else 0.34

    reasons: List[str] = []
    if outside_mae > 13.5:
        reasons.append(f"non-mouth face/hair drifted (outside_mae={outside_mae:.1f} > 13.5) — keep everything outside mouth pixel-identical")
    if chin_mae > 15.0:
        reasons.append(f"chin below mouth changed (chin_mae={chin_mae:.1f} > 15.0) — do NOT repaint or darken chin")
    if mouth_delta < 12.0 or cav_w < 10.0 or cav_h < 4.0:
        reasons.append(f"mouth barely opened (cav={cav_w:.1f}x{cav_h:.1f}px) — paint a clear natural open speaking mouth")
    else:
        if w_rat < w_lo:
            reasons.append(f"open mouth too pinched/narrow (width_ratio={w_rat:.2f} < {w_lo}) — match the closed mouth corner width")
        if w_rat > 1.25:
            reasons.append(f"open mouth stretched too wide (width_ratio={w_rat:.2f} > 1.25)")
        if asp < 0.18:
            reasons.append(f"open mouth too thin a slit (aspect={asp:.2f} < 0.18) — open slightly taller (~30-38% of width)")
        if asp > asp_hi:
            reasons.append(f"open mouth too tall/gaping D-hole (aspect={asp:.2f} > {asp_hi}) — keep height dainty around 28-38% of width")
        if dx_frac > 0.22:
            reasons.append(f"mouth center shifted sideways (dx={dx_frac:.2f}) — keep corners centered on closed mouth")

    passed = len(reasons) == 0
    score = (
        100.0
        - 3.8 * outside_mae
        - 1.0 * max(0.0, chin_mae - 5.0)
        + 0.35 * min(mouth_delta, 80.0)
        - 30.0 * abs(w_rat - target_w)
        - 40.0 * abs(asp - target_asp)
        - 35.0 * dx_frac
        - (50.0 if not passed else 0.0)
    )
    return {
        "outside_mae": round(outside_mae, 2),
        "chin_mae": round(chin_mae, 2),
        "mouth_delta_p95": round(mouth_delta, 2),
        "cav_w": round(cav_w, 1),
        "cav_h": round(cav_h, 1),
        "width_ratio": round(w_rat, 3),
        "aspect": round(asp, 3),
        "dx_frac": round(dx_frac, 3),
        "passed": bool(passed),
        "score": round(score, 2),
        "failure_reasons": reasons,
    }


def generate_backhair_guide(
    cid: str,
    seethrough_dir: Path,
    orig_path: Path,
    out_jpg: Path,
    provider: str,
    n_candidates: int,
    max_rounds: int = 2,
    feedback: str = "",
) -> Dict[str, object]:
    bh_raw = _load_rgba_1024(seethrough_dir / "back hair.png")
    orig_rgba = _load_rgba_1024(orig_path)
    fg_occ = _build_fg_occluder_mask(seethrough_dir)
    interior_cavity, head_cavity = _compute_backhair_cavities(bh_raw, seethrough_dir, fg_occ)

    bh_for_input = bh_raw.copy()
    if int(interior_cavity.sum()) >= 100:
        from scipy import ndimage as _ndi
        bh_solid = bh_raw[:, :, 3] > 140
        if bh_solid.any():
            _, nn_i = _ndi.distance_transform_edt(~bh_solid, return_indices=True)
            fill_rgb = bh_raw[nn_i[0], nn_i[1], :3].astype(np.float32)
            fill_rgb = cv2.GaussianBlur(fill_rgb, (0, 0), 18.0) * 0.88
            cav_pad = (cv2.dilate(interior_cavity.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 128) & fg_occ & (bh_raw[:, :, 3] < 200)
            cav_ys = np.where(cav_pad.any(axis=1))[0]
            if len(cav_ys) > 25 and int(cav_ys.max()) < 960:
                y_bot_cav = int(cav_ys.max())
                yy_c, xx_c = np.mgrid[0:1024, 0:1024].astype(np.float32)
                cx_cav = float(np.median(np.where(cav_pad)[1]))
                hw_cav = max(24.0, float(np.percentile(np.abs(np.where(cav_pad)[1] - cx_cav), 90)))
                arch_y = y_bot_cav - 18.0 * (1.0 - np.clip(np.abs(xx_c - cx_cav) / hw_cav, 0.0, 1.0) ** 1.4)
                cav_pad = cav_pad & (yy_c <= arch_y)
            for c in range(3):
                bh_for_input[:, :, c] = np.where(cav_pad, np.clip(fill_rgb[:, :, c], 0, 255).astype(np.uint8), bh_for_input[:, :, c])
            bh_for_input[:, :, 3] = np.where(cav_pad, 255, bh_for_input[:, :, 3])

    with tempfile.TemporaryDirectory(prefix=f"rb_bh_{cid}_") as td:
        workdir = Path(td)
        bh_input_p = workdir / "bh_input.png"
        orig_ref_p = workdir / "orig_ref.png"
        Image.fromarray(_rgba_on_white(bh_for_input)).save(bh_input_p)
        Image.fromarray(_rgba_on_white(orig_rgba)).save(orig_ref_p)

        mask_p = workdir / "occ_mask.png"
        edit_zone = cv2.dilate(
            (fg_occ & ((bh_raw[:, :, 3] > 10) | interior_cavity)).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            iterations=1,
        ) > 128
        mask_rgba = np.full((1024, 1024, 4), 255, dtype=np.uint8)
        mask_rgba[edit_zone, 3] = 0
        Image.fromarray(mask_rgba).save(mask_p)

        all_results: List[Tuple[dict, Image.Image]] = []
        cur_feedback = feedback
        for rnd in range(1, max(1, max_rounds) + 1):
            prompt = _backhair_prompt(cur_feedback)
            round_res: List[Tuple[dict, Image.Image]] = []
            with cf.ThreadPoolExecutor(max_workers=min(n_candidates, 3)) as ex:
                futs = [
                    ex.submit(_run_provider, provider, prompt, [bh_input_p, orig_ref_p], workdir, f"bh_r{rnd}_c{i}", mask_p)
                    for i in range(n_candidates)
                ]
                for i, fut in enumerate(futs):
                    im = fut.result()
                    if im is None:
                        continue
                    metrics = score_backhair_candidate(
                        np.array(im, dtype=np.uint8), bh_raw, fg_occ, interior_cavity=interior_cavity, head_cavity=head_cavity
                    )
                    metrics["round"] = rnd
                    print(f"  [guides/{cid}/back_hair] r{rnd} cand {i}: {metrics}", flush=True)
                    round_res.append((metrics, im))
                    all_results.append((metrics, im))
            if round_res:
                round_res.sort(key=lambda x: x[0]["score"], reverse=True)
                if round_res[0][0]["passed"]:
                    break
                cur_feedback = "; ".join(round_res[0][0].get("failure_reasons") or [])
                if rnd < max_rounds:
                    print(f"  [guides/{cid}/back_hair] r{rnd} failed quality gate ({cur_feedback}); auto-retrying round {rnd + 1}...", flush=True)

        if not all_results:
            raise RuntimeError(f"All back_hair candidates failed for {cid} (provider={provider})")

        all_results.sort(key=lambda x: x[0]["score"], reverse=True)
        best_metrics, best_im = all_results[0]
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        best_im.save(out_jpg, format="JPEG", quality=94, subsampling=0)
        print(f"  [guides/{cid}/back_hair] saved best -> {out_jpg} ({best_metrics})", flush=True)
        return best_metrics


def generate_backcape_guide(
    cid: str,
    seethrough_dir: Path,
    orig_path: Path,
    out_jpg: Path,
    provider: str,
    n_candidates: int,
    max_rounds: int = 2,
    feedback: str = "",
) -> Dict[str, object]:
    cape_vis_mask, cape_area = detect_unclaimed_back_cape(seethrough_dir, orig_path)
    if cape_area < 1500:
        return {"status": "not_needed", "unclaimed_area_px": cape_area, "passed": True, "score": 100.0}

    orig_rgba = _load_rgba_1024(orig_path)
    fg_occ = _build_fg_occluder_mask(seethrough_dir) | (_load_rgba_1024(seethrough_dir / "back hair.png")[:, :, 3] > 25)
    cape_rgba = np.zeros_like(orig_rgba)
    cape_rgba[cape_vis_mask] = orig_rgba[cape_vis_mask]

    with tempfile.TemporaryDirectory(prefix=f"rb_bc_{cid}_") as td:
        workdir = Path(td)
        cape_in_p = workdir / "cape_input.png"
        orig_ref_p = workdir / "orig_ref.png"
        Image.fromarray(_rgba_on_white(cape_rgba)).save(cape_in_p)
        Image.fromarray(_rgba_on_white(orig_rgba)).save(orig_ref_p)

        mask_p = workdir / "cape_occ_mask.png"
        cys, cxs = np.where(cape_vis_mask)
        edit_zone = np.zeros((1024, 1024), dtype=bool)
        edit_zone[max(0, int(cys.min()) - 60) : min(1024, int(cys.max()) + 16), max(0, int(cxs.min())) : min(1024, int(cxs.max()) + 1)] = True
        edit_zone &= fg_occ & (~cape_vis_mask)
        mask_rgba = np.full((1024, 1024, 4), 255, dtype=np.uint8)
        mask_rgba[edit_zone, 3] = 0
        Image.fromarray(mask_rgba).save(mask_p)

        all_results: List[Tuple[dict, Image.Image]] = []
        cur_feedback = feedback
        for rnd in range(1, max(1, max_rounds) + 1):
            prompt = _backcape_prompt(cur_feedback)
            round_res: List[Tuple[dict, Image.Image]] = []
            with cf.ThreadPoolExecutor(max_workers=min(n_candidates, 3)) as ex:
                futs = [
                    ex.submit(_run_provider, provider, prompt, [cape_in_p, orig_ref_p], workdir, f"bc_r{rnd}_c{i}", mask_p)
                    for i in range(n_candidates)
                ]
                for i, fut in enumerate(futs):
                    im = fut.result()
                    if im is None:
                        continue
                    metrics = score_backcape_candidate(np.array(im, dtype=np.uint8), cape_vis_mask, fg_occ)
                    metrics["round"] = rnd
                    metrics["unclaimed_area_px"] = cape_area
                    print(f"  [guides/{cid}/back_cape] r{rnd} cand {i}: {metrics}", flush=True)
                    round_res.append((metrics, im))
                    all_results.append((metrics, im))
            if round_res:
                round_res.sort(key=lambda x: x[0]["score"], reverse=True)
                if round_res[0][0]["passed"]:
                    break
                cur_feedback = "; ".join(round_res[0][0].get("failure_reasons") or [])
                if rnd < max_rounds:
                    print(f"  [guides/{cid}/back_cape] r{rnd} failed quality gate ({cur_feedback}); auto-retrying round {rnd + 1}...", flush=True)

        if not all_results:
            raise RuntimeError(f"All back_cape candidates failed for {cid} (provider={provider})")

        all_results.sort(key=lambda x: x[0]["score"], reverse=True)
        best_metrics, best_im = all_results[0]
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        best_im.save(out_jpg, format="JPEG", quality=94, subsampling=0)
        print(f"  [guides/{cid}/back_cape] saved best -> {out_jpg} ({best_metrics})", flush=True)
        return best_metrics


def generate_open_mouth_guide(
    cid: str,
    seethrough_dir: Path,
    orig_path: Path,
    out_jpg: Path,
    provider: str,
    n_candidates: int,
    mouth_mood: str = "warm",
    max_rounds: int = 2,
    feedback: str = "",
) -> Dict[str, object]:
    orig_rgba = _load_rgba_1024(orig_path)
    orig_white = _rgba_on_white(orig_rgba)

    with tempfile.TemporaryDirectory(prefix=f"rb_om_{cid}_") as td:
        workdir = Path(td)
        orig_ref_p = workdir / "orig_ref.png"
        Image.fromarray(orig_white).save(orig_ref_p)

        mask_p: Optional[Path] = None
        mouth_roi = _clean_mouth_mask(seethrough_dir)
        if mouth_roi.any():
            mask_rgba = np.full((1024, 1024, 4), 255, dtype=np.uint8)
            mask_rgba[mouth_roi, 3] = 0
            mask_p = workdir / "mouth_mask.png"
            Image.fromarray(mask_rgba).save(mask_p)

        all_results: List[Tuple[dict, Image.Image]] = []
        cur_feedback = feedback
        for rnd in range(1, max(1, max_rounds) + 1):
            prompt = _open_mouth_prompt(mouth_mood, cur_feedback)
            round_res: List[Tuple[dict, Image.Image]] = []
            with cf.ThreadPoolExecutor(max_workers=min(n_candidates, 3)) as ex:
                futs = [
                    ex.submit(_run_provider, provider, prompt, [orig_ref_p], workdir, f"om_r{rnd}_c{i}", mask_p)
                    for i in range(n_candidates)
                ]
                for i, fut in enumerate(futs):
                    im = fut.result()
                    if im is None:
                        continue
                    metrics = score_open_mouth_candidate(np.array(im, dtype=np.uint8), orig_white, seethrough_dir, mood=mouth_mood)
                    metrics["round"] = rnd
                    print(f"  [guides/{cid}/open_mouth] r{rnd} cand {i} (mood={mouth_mood}): {metrics}", flush=True)
                    round_res.append((metrics, im))
                    all_results.append((metrics, im))
            if round_res:
                round_res.sort(key=lambda x: x[0]["score"], reverse=True)
                if round_res[0][0]["passed"]:
                    break
                cur_feedback = "; ".join(round_res[0][0].get("failure_reasons") or [])
                if rnd < max_rounds:
                    print(f"  [guides/{cid}/open_mouth] r{rnd} failed quality gate ({cur_feedback}); auto-retrying round {rnd + 1}...", flush=True)

        if not all_results:
            raise RuntimeError(f"All open_mouth candidates failed for {cid} (provider={provider})")

        all_results.sort(key=lambda x: x[0]["score"], reverse=True)
        best_metrics, best_im = all_results[0]
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        best_im.save(out_jpg, format="JPEG", quality=94, subsampling=0)
        print(f"  [guides/{cid}/open_mouth] saved best -> {out_jpg} ({best_metrics})", flush=True)
        return best_metrics


def ensure_character_guides(
    chars: List[dict],
    kinds: List[str],
    provider: str = "auto",
    n_candidates: int = 2,
    force: bool = False,
    dry_run: bool = False,
    out_dir_override: Optional[Path] = None,
    register: bool = True,
    mouth_mood_override: Optional[str] = None,
    max_rounds: int = 2,
    feedback: str = "",
) -> Dict[str, Dict[str, object]]:
    t_all = time.perf_counter()
    reg_path = ROUTE_B / "characters.json"
    reg_data = json.loads(reg_path.read_text("utf-8"))
    reg_by_id = {c["id"]: c for c in reg_data.get("characters") or []}
    reg_dirty = False
    summary: Dict[str, Dict[str, object]] = {}

    resolved_provider: Optional[str] = None
    tasks: List[Tuple[dict, str, Path, str, Path, Path, str]] = []
    for ch in chars:
        cid = ch["id"]
        st_dir = ROUTE_B / ch["seethrough_dir"]
        orig_p = ROUTE_B / ch["orig"]
        mood = mouth_mood_override or ch.get("mouth_mood") or "warm"
        summary[cid] = {}

        eff_kinds: List[str] = []
        for k in kinds:
            if k == "auto_cape":
                if ch.get("tail_png"):
                    continue
                _, area = detect_unclaimed_back_cape(st_dir, orig_p)
                if area >= 1500:
                    print(f"[guides] {cid}/auto_cape: detected {area}px unclaimed outer cape -> scheduling back_cape Generative Fill", flush=True)
                    eff_kinds.append("back_cape")
                else:
                    summary[cid]["back_cape"] = {"status": "not_needed", "unclaimed_area_px": area}
            else:
                eff_kinds.append(k)

        for kind in eff_kinds:
            if kind == "back_hair":
                rel_default = f"assets/guides/{cid}_backhair_clean.jpg"
                reg_key = "back_hair_clean_png"
            elif kind == "open_mouth":
                rel_default = f"assets/guides/{cid}_open_mouth.jpg"
                reg_key = "open_mouth_png"
            elif kind == "back_cape":
                rel_default = f"assets/guides/{cid}_backcape_clean.jpg"
                reg_key = "back_cape_clean_png"
            else:
                raise SystemExit(f"Unknown guide kind: {kind}")

            if out_dir_override is not None:
                target_path = out_dir_override / Path(rel_default).name
            else:
                target_path = ROUTE_B / (ch.get(reg_key) or rel_default)

            if target_path.exists() and not force:
                print(f"[guides] {cid}/{kind}: up-to-date ({target_path.name}, skip; pass --force to regenerate)", flush=True)
                summary[cid][kind] = {"status": "skipped", "path": str(target_path)}
                continue

            if dry_run:
                p_name = provider if provider != "auto" else ("gemini" if os.environ.get("GEMINI_API_KEY") else ("openai" if os.environ.get("OPENAI_API_KEY") else "codex"))
                print(f"[guides] {cid}/{kind}: WOULD generate -> {target_path} (provider={p_name}, candidates={n_candidates}, mood={mood})", flush=True)
                summary[cid][kind] = {"status": "dry_run", "path": str(target_path), "provider": p_name}
                continue

            if resolved_provider is None:
                resolved_provider = resolve_provider(provider)
            tasks.append((ch, kind, target_path, reg_key, st_dir, orig_p, mood))

    if tasks:
        def _run_one(item: Tuple[dict, str, Path, str, Path, Path, str]) -> Tuple[dict, str, Path, str, Dict[str, object], float]:
            ch, kind, target_path, reg_key, st_dir, orig_p, mood = item
            cid = ch["id"]
            t0 = time.perf_counter()
            print(f"=== [guides] {cid}/{kind} (provider={resolved_provider}, candidates={n_candidates}, mood={mood}, max_rounds={max_rounds}) ===", flush=True)
            if kind == "back_hair":
                metrics = generate_backhair_guide(cid, st_dir, orig_p, target_path, str(resolved_provider), n_candidates, max_rounds=max_rounds, feedback=feedback)
            elif kind == "back_cape":
                metrics = generate_backcape_guide(cid, st_dir, orig_p, target_path, str(resolved_provider), n_candidates, max_rounds=max_rounds, feedback=feedback)
            else:
                metrics = generate_open_mouth_guide(cid, st_dir, orig_p, target_path, str(resolved_provider), n_candidates, mouth_mood=mood, max_rounds=max_rounds, feedback=feedback)
            return ch, kind, target_path, reg_key, metrics, time.perf_counter() - t0

        with cf.ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as ex:
            for ch, kind, target_path, reg_key, metrics, dt_s in ex.map(_run_one, tasks):
                cid = ch["id"]
                print(f"  [guides/{cid}/{kind}] finished in {dt_s:.1f}s", flush=True)
                if metrics.get("status") == "not_needed":
                    summary[cid][kind] = metrics
                    continue
                summary[cid][kind] = {"status": "generated", "path": str(target_path), "metrics": metrics, "elapsed_s": round(dt_s, 2)}
                if register and out_dir_override is None and cid in reg_by_id:
                    rel_saved = str(target_path.relative_to(ROUTE_B))
                    if reg_by_id[cid].get(reg_key) != rel_saved:
                        reg_by_id[cid][reg_key] = rel_saved
                        ch[reg_key] = rel_saved
                        reg_dirty = True
        print(f"[guides] All {len(tasks)} guide job(s) completed in {time.perf_counter() - t_all:.1f}s", flush=True)

    if reg_dirty:
        tmp = reg_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(reg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, reg_path)
        print(f"[guides] Updated {reg_path} with newly generated guide paths.", flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated Generative Fill guide generator for Route B")
    ap.add_argument("--chars", nargs="+", default=None)
    ap.add_argument("--kinds", nargs="+", choices=["back_hair", "open_mouth", "back_cape", "auto_cape"], default=["back_hair", "open_mouth", "auto_cape"])
    ap.add_argument("--provider", choices=["auto", "codex", "gemini", "openai"], default="auto")
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--feedback", default="", help="Targeted defect feedback injected into prompt when auto-healing")
    ap.add_argument("--mouth-mood", default=None, help="Override mouth mood (stoic/cool/warm/cheerful)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None, help="Write outputs here instead of route_b/assets/guides (does not edit characters.json)")
    args = ap.parse_args()

    data = json.loads((ROUTE_B / "characters.json").read_text("utf-8"))
    chars = data.get("characters") or []
    if args.chars:
        by_id = {c["id"]: c for c in chars}
        missing = [cid for cid in args.chars if cid not in by_id]
        if missing:
            raise SystemExit(f"Unknown character IDs: {missing}")
        chars = [by_id[cid] for cid in args.chars]

    ensure_character_guides(
        chars=chars,
        kinds=args.kinds,
        provider=args.provider,
        n_candidates=args.candidates,
        force=args.force,
        dry_run=args.dry_run,
        out_dir_override=args.out_dir,
        register=(args.out_dir is None),
        mouth_mood_override=args.mouth_mood,
        max_rounds=args.max_rounds,
        feedback=args.feedback,
    )


if __name__ == "__main__":
    main()
