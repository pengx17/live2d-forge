#!/usr/bin/env python3
"""
Pre-flight RGBA Cutout Preparation & Input Artwork Quality Gate (`route_b/tools/prep_rgba.py`).

1. Converts any portrait (white-bg RGB or RGBA) to 1024x1024 RGBA: with `--matte` (BiRefNet-HR, preferred) the learned
   alpha plus white un-mixing; without it the white-background rules below (fallback when no GPU is available).
2. Automatically punches out enclosed pure-white studio pockets trapped between hair strands / arms / torso.
3. Estimates clean stage camera framing (`zoom`, `offsetY`) from foreground silhouette bbox.
4. Runs `visual_critic.audit_input_artwork()` before cloud GPU spend (auto-detects `mouth_mood` & blocks stiff A-pose/low-craft art).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image

ROUTE_B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROUTE_B))
from psd_pipeline.edge_pigment import clean_fringe_bleed
import visual_critic


def _fit_1024_rgba(im: Image.Image) -> np.ndarray:
    im = im.convert("RGBA")
    w, h = im.size
    if w == 1024 and h == 1024:
        return np.array(im, dtype=np.uint8)
    scale = min(1024.0 / w, 1024.0 / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    corners = np.array(im.convert("RGB"))
    bg_is_white = float(np.median([corners[0, 0].min(), corners[0, -1].min(), corners[-1, 0].min(), corners[-1, -1].min()])) >= 235
    fill = (255, 255, 255, 255) if (bg_is_white and np.array(im)[:, :, 3].min() > 245) else (0, 0, 0, 0)
    canvas = Image.new("RGBA", (1024, 1024), fill)
    canvas.paste(rs, ((1024 - nw) // 2, 1024 - nh))
    return np.array(canvas, dtype=np.uint8)


def cutout_and_punch_white(rgba: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    H, W = rgba.shape[:2]
    out = rgba.copy()
    has_existing_alpha = int((out[:, :, 3] < 20).sum()) > 5000
    rgb = out[:, :, :3]
    minc = rgb.min(axis=-1)
    sat = rgb.max(axis=-1) - minc
    is_white = (minc >= 238) & (sat <= 12)

    if not has_existing_alpha:
        work = is_white.astype(np.uint8) * 255
        ff = np.zeros((H + 2, W + 2), dtype=np.uint8)
        for sx, sy in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1), (W // 2, 0), (0, H // 2), (W - 1, H // 2)]:
            if work[sy, sx] == 255:
                cv2.floodFill(work, ff, (sx, sy), 128)
        bg = work == 128
    else:
        bg = out[:, :, 3] < 16

    # Punch enclosed pure-white studio pockets between hair strands, arms, and body (protects white garments via border-contrast + high white purity)
    enc_cand = is_white & (~bg) & (minc >= 242) & (sat <= 10)
    punched_holes = 0
    punched_px = 0
    if enc_cand.any():
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(enc_cand.astype(np.uint8), 8)
        ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        for k in range(1, n_cc):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < 18 or area > 45000:
                continue
            m = lbl == k
            if int(minc[m].max()) < 252 or float(sat[m].mean()) > 8.2:
                continue
            mu = m.astype(np.uint8) * 255
            # Sample the surrounding foreground 2..7px away (past the 1-2px JPEG white anti-aliasing halo)
            ring = (cv2.dilate(mu, ring_out, iterations=1) > 128) & (~(cv2.dilate(mu, ring_in, iterations=1) > 128)) & (~bg)
            if not ring.any():
                ring = (cv2.dilate(mu, ring_in, iterations=1) > 128) & (~m)
            if not ring.any():
                continue
            ring_lum_arr = rgb[ring].mean(axis=-1)
            ring_sat_arr = rgb[ring].max(axis=-1) - rgb[ring].min(axis=-1)
            ring_lum = float(ring_lum_arr.mean())
            ring_dark_frac = float((ring_lum_arr < 185.0).mean())
            ring_bright_cloth_frac = float(((ring_lum_arr >= 205.0) & (ring_sat_arr <= 20.0)).mean())
            ring_sat = float(ring_sat_arr.mean())
            pure_core_frac = float(((minc[m] >= 252) & (sat[m] <= 5)).mean())
            # Guard against specular highlights on white silk shirts / collars / cuffs next to dark jackets:
            # true studio background pockets are surrounded by dark/colored edges, NOT adjacent to bright white cloth!
            if ring_bright_cloth_frac >= 0.25:
                continue
            if (ring_lum < 178.0 and ring_dark_frac >= 0.48 and pure_core_frac >= 0.35) or (pure_core_frac >= 0.45 and (ring_sat >= 22.0 or ring_lum < 188.0)):
                bg[m] = True
                punched_holes += 1
                punched_px += area

    if not has_existing_alpha or punched_holes > 0:
        dist_bg = cv2.distanceTransform((~bg).astype(np.uint8), cv2.DIST_L2, 5)
        darkness = (255.0 - minc.astype(np.float32)) / 255.0
        a_edge = np.clip(darkness * 5.0, 0.0, 1.0)
        new_a = np.where(bg, 0.0, np.where(dist_bg >= 2.2, 1.0, np.clip(dist_bg / 2.2, a_edge, 1.0)))
        if has_existing_alpha:
            base_a = out[:, :, 3].astype(np.float32) / 255.0
            final_a = np.minimum(base_a, new_a)
        else:
            final_a = new_a
        out[:, :, 3] = np.clip(final_a * 255.0, 0, 255).astype(np.uint8)
        out[out[:, :, 3] < 8] = 0
        out = clean_fringe_bleed(out, alpha_cut=8, core_alpha=230)

    return out, {"existing_alpha": int(has_existing_alpha), "punched_holes": punched_holes, "punched_px": punched_px}


def cutout_from_matte(rgba: np.ndarray, matte: np.ndarray, bg_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Cut out with a learned alpha matte (BiRefNet-HR) instead of the white-background rules.

    The matte keeps flyaway hair and sheer fabric that the rules either drop or punch full of holes. Semi-transparent
    pixels still carry the background mixed into their color, so un-mix it: with I = a*F + (1-a)*B,
    F = (I - (1-a)*B) / a. Where alpha is too small to un-mix reliably, borrow the color of the nearest solid pixel.

    On a white background the matte cannot tell white or pale cloth and hair from transparency (2026-12-01: Yixuan's
    white coat lining and Lyra's pale hair came out half transparent). Where the background is light, light pixels
    inside the region the white-background rules consider solid keep the rules' full opacity.
    """
    out = rgba.copy()
    a = matte.astype(np.float32) / 255.0
    a[a < 0.02] = 0.0
    rgb = rgba[:, :, :3].astype(np.float32)
    guarded = 0
    if float(bg_rgb.min()) >= 200:
        rule, _ = cutout_and_punch_white(np.dstack([rgba[:, :, :3], np.full(rgba.shape[:2], 255, np.uint8)]))
        solid = cv2.erode((rule[:, :, 3] >= 250).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
        solid = cv2.GaussianBlur(solid, (0, 0), 2.0)
        light = np.clip((rgba[:, :, :3].min(axis=-1).astype(np.float32) - 130.0) / 60.0, 0.0, 1.0)
        light = cv2.GaussianBlur(light, (0, 0), 2.0)
        keep = solid * light
        guarded = int(((keep > 0.5) & (a < 0.98)).sum())
        a = np.maximum(a, keep)
    safe = a >= 0.15
    bg = bg_rgb.astype(np.float32)[None, None, :]
    fg = np.where(safe[..., None], (rgb - (1.0 - a[..., None]) * bg) / np.maximum(a[..., None], 1e-3), 0.0)
    fg = np.clip(fg, 0, 255)
    if (~safe).any() and safe.any():
        from scipy import ndimage
        _, idx = ndimage.distance_transform_edt(~safe, return_indices=True)
        fg = np.where(safe[..., None], fg, fg[idx[0], idx[1]])
    out[:, :, :3] = fg.astype(np.uint8)
    out[:, :, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] == 0] = 0
    return out, {"matte": 1, "semi_px": int(((a > 0.02) & (a < 0.98)).sum()), "light_guarded_px": guarded}


def estimate_stage_framing(rgba: np.ndarray) -> Tuple[float, int]:
    ys, xs = np.where(rgba[:, :, 3] > 32)
    if len(ys) < 1000:
        return 1.08, 42
    y0, y1 = int(ys.min()), int(ys.max())
    span_h = max(100, y1 - y0)
    # Taller full/3-4 portraits use slightly lower zoom; compact busts use higher zoom
    if span_h >= 900:
        zoom = 1.08
        offset_y = 42
    elif span_h >= 780:
        zoom = 1.12
        offset_y = 48
    else:
        zoom = 1.00
        offset_y = 12
    return zoom, offset_y


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare clean 1024x1024 RGBA and run pre-flight art quality audit")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-rgba", type=Path, required=True)
    ap.add_argument("--preview-dark", type=Path, default=None)
    ap.add_argument("--audit-art", choices=["auto", "codex", "gemini", "openai", "off"], default="auto")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--matte", type=Path, default=None,
                    help="Alpha matte from tools/birefnet_matte.py (same image size). Without it, the white-background rules cut out.")
    args = ap.parse_args()

    src = Image.open(args.input)
    if args.matte is not None:
        flat = src.convert("RGBA")
        flat = Image.alpha_composite(Image.new("RGBA", flat.size, (255, 255, 255, 255)), flat)
        mat = Image.open(args.matte).convert("L")
        if mat.size != flat.size:
            raise SystemExit(f"[prep_rgba] matte {mat.size} does not match input {flat.size}")
        # The background color, from the image border where the matte says background.
        arr = np.asarray(flat.convert("RGB"))
        border = np.zeros(arr.shape[:2], bool)
        border[:8, :] = border[-8:, :] = True
        border[:, :8] = border[:, -8:] = True
        border &= np.asarray(mat) < 10
        bg_rgb = np.median(arr[border], axis=0) if border.any() else np.array([255, 255, 255])
        flat.putalpha(mat)
        fitted = _fit_1024_rgba(flat)
        filled = fitted.copy()
        filled[:, :, :3] = np.where(fitted[:, :, 3:4] > 0, fitted[:, :, :3], bg_rgb.astype(np.uint8))
        clean, stats = cutout_from_matte(filled, fitted[:, :, 3], bg_rgb)
        stats["bg_rgb"] = [int(v) for v in bg_rgb]
    else:
        raw = _fit_1024_rgba(src)
        clean, stats = cutout_and_punch_white(raw)
    args.out_rgba.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(clean, "RGBA").save(args.out_rgba)

    prev_p = args.preview_dark or Path(f"/tmp/prep_rgba_{args.out_rgba.stem}_dark.jpg")
    bg = Image.new("RGBA", (1024, 1024), (24, 21, 24, 255))
    Image.alpha_composite(bg, Image.fromarray(clean, "RGBA")).convert("RGB").save(prev_p, quality=94)

    zoom, offset_y = estimate_stage_framing(clean)
    result: Dict[str, object] = {
        "out_rgba": str(args.out_rgba.resolve()),
        "preview_dark": str(prev_p.resolve()),
        "cutout": stats,
        "recommended_zoom": zoom,
        "recommended_offsetY": offset_y,
    }
    if args.audit_art != "off":
        audit = visual_critic.audit_input_artwork(prev_p, provider=args.audit_art)
        result["art_audit"] = audit
    else:
        result["art_audit"] = {"strict_pass": True, "recommended_mouth_mood": "warm", "skipped": True}

    txt = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt, flush=True)
    if not result["art_audit"].get("strict_pass"):
        sys.exit(2)


if __name__ == "__main__":
    main()
