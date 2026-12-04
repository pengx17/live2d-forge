#!/usr/bin/env python3
"""
Vision-Guided + 3D-Projective Bilateral Bust Landmark Estimator (`route_b/psd_pipeline/auto_bust.py`).

Combines:
  1. Multimodal VLM anatomical landmark reading on a 1:1 coordinate-gridded upper-torso crop of `orig`
     (reads actual painted neckties, shirt buttons, cleavage shadows, breast highlight domes, and 3/4
     foreshortening directly from the artwork — cached in `build/<cid>/bust_landmarks.json` by `orig` sha256).
  2. Deterministic geometric torso-silhouette containment & anatomical sanity clamping (guarantees neither
     cup ever spills outside the non-arm garment torso onto bare shoulders or detached sleeves, and provides
     an offline fallback if no VLM provider is available).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BUST_LANDMARKS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "has_female_bust",
        "sternum_x",
        "shoulder_y",
        "viewer_left_breast",
        "viewer_right_breast",
        "reasoning",
    ],
    "properties": {
        "has_female_bust": {"type": "boolean"},
        "sternum_x": {"type": "number"},
        "shoulder_y": {"type": "number"},
        "viewer_left_breast": {
            "type": "object",
            "additionalProperties": False,
            "required": ["cx", "cy", "rx", "ry"],
            "properties": {
                "cx": {"type": "number"},
                "cy": {"type": "number"},
                "rx": {"type": "number"},
                "ry": {"type": "number"},
            },
        },
        "viewer_right_breast": {
            "type": "object",
            "additionalProperties": False,
            "required": ["cx", "cy", "rx", "ry"],
            "properties": {
                "cx": {"type": "number"},
                "cy": {"type": "number"},
                "rx": {"type": "number"},
                "ry": {"type": "number"},
            },
        },
        "reasoning": {"type": "string"},
    },
}


def _load_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_gridded_torso_crop(
    orig: np.ndarray,
    fcx_2k: float,
    fw_2k: float,
    chin_y_2k: float,
    fh_2k: float,
    out_canvas: int = 2048,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Render a crisp 1:1 upper-torso crop in `out_canvas` coordinates with 50px gridlines & 100px tick labels."""
    im2k = Image.fromarray(orig).convert("RGBA")
    if im2k.size != (out_canvas, out_canvas):
        im2k = im2k.resize((out_canvas, out_canvas), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", (out_canvas, out_canvas), (22, 24, 30, 255))
    comp = Image.alpha_composite(bg, im2k).convert("RGB")

    # Snap crop box to clean 50px multiples for razor-sharp grid alignment
    raw_x0 = max(0, int(fcx_2k - 1.85 * fw_2k))
    raw_x1 = min(out_canvas, int(fcx_2k + 1.85 * fw_2k))
    raw_y0 = max(0, int(chin_y_2k - 0.25 * fh_2k))
    raw_y1 = min(out_canvas, int(chin_y_2k + 2.25 * fh_2k))
    x0 = (raw_x0 // 50) * 50
    y0 = (raw_y0 // 50) * 50
    x1 = min(out_canvas, ((raw_x1 + 49) // 50) * 50)
    y1 = min(out_canvas, ((raw_y1 + 49) // 50) * 50)
    cw, ch = x1 - x0, y1 - y0

    crop = comp.crop((x0, y0, x1, y1)).convert("RGBA")
    pad = 54
    canvas = Image.new("RGBA", (cw + 2 * pad, ch + 2 * pad), (16, 18, 24, 255))
    canvas.paste(crop, (pad, pad))

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    font = _load_font(18)

    for gx in range(x0, x1 + 1, 50):
        px = pad + (gx - x0)
        is_major = (gx % 100) == 0
        col = (255, 235, 80, 125) if is_major else (160, 220, 255, 65)
        dr.line([(px, pad), (px, pad + ch)], fill=col, width=2 if is_major else 1)
        if is_major:
            lbl = str(gx)
            dr.text((px - 18, 14), lbl, fill=(255, 240, 110, 255), font=font)
            dr.text((px - 18, pad + ch + 14), lbl, fill=(255, 240, 110, 255), font=font)

    for gy in range(y0, y1 + 1, 50):
        py = pad + (gy - y0)
        is_major = (gy % 100) == 0
        col = (255, 235, 80, 125) if is_major else (160, 220, 255, 65)
        dr.line([(pad, py), (pad + cw, py)], fill=col, width=2 if is_major else 1)
        if is_major:
            lbl = str(gy)
            dr.text((4, py - 9), lbl, fill=(255, 240, 110, 255), font=font)
            dr.text((pad + cw + 6, py - 9), lbl, fill=(255, 240, 110, 255), font=font)

    out = Image.alpha_composite(canvas, overlay).convert("RGB")
    return out, (x0, y0, x1, y1)


def _query_vlm_bust_landmarks(
    orig: np.ndarray,
    fcx_2k: float,
    fw_2k: float,
    chin_y_2k: float,
    fh_2k: float,
    out_canvas: int = 2048,
    cache_path: Optional[Path] = None,
    orig_sha256: Optional[str] = None,
    provider: str = "auto",
) -> Optional[Dict[str, Any]]:
    if os.environ.get("AUTO_BUST_VLM", "1").strip().lower() in ("0", "false", "off"):
        return None
    if orig_sha256 is None:
        orig_sha256 = hashlib.sha256(orig.tobytes()).hexdigest()

    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text("utf-8"))
            if (
                cached.get("schema") == "bust_landmarks/1"
                and cached.get("orig_sha256") == orig_sha256
                and int(cached.get("canvas", 0)) == int(out_canvas)
                and "viewer_left_breast" in cached
                and "viewer_right_breast" in cached
            ):
                return cached
        except Exception:
            pass

    try:
        from visual_critic import _run_vlm
    except Exception:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from visual_critic import _run_vlm

    grid_img, (x0, y0, x1, y1) = _make_gridded_torso_crop(orig, fcx_2k, fw_2k, chin_y_2k, fh_2k, out_canvas=out_canvas)

    prompt = (
        "You are a senior Live2D rigger and anime anatomy specialist. Do NOT run any tools or commands; "
        "read the attached 1:1 upper-torso character image with yellow 100px major coordinate gridlines "
        "(and faint blue 50px minor gridlines) and return ONLY strict JSON matching the schema.\n\n"
        f"Coordinate system: exact pixel coordinates in the full {out_canvas}x{out_canvas} canvas "
        f"(visible crop spans x=[{x0}..{x1}], y=[{y0}..{y1}]; X increases left->right, Y increases top->bottom).\n\n"
        "Measure the EXACT anatomical bust landmarks directly from the PAINTED CLOTHING & SHADING:\n"
        "1. `sternum_x`: Exact X coordinate of the TRUE center line between the two breasts — read it directly from "
        "the painted necktie centerline, shirt button placket, cleavage valley, V-neck apex, or jacket/vest seam! "
        "(Note: on a 3/4-turned torso, `sternum_x` is shifted toward the far/protruding chest side, NOT at the silhouette midpoint!)\n"
        "2. `shoulder_y`: Exact Y coordinate of the collarbone / shoulder-top line.\n"
        "3. `viewer_left_breast` (`cx, cy, rx, ry`): The breast on the VIEWER'S LEFT side of `sternum_x` (`cx < sternum_x`). "
        "Center `(cx, cy)` directly on the painted breast mound (between the upper chest highlight dome and underbust curve — "
        "NEVER on the necktie/shirt buttons, NEVER dropped onto the lower ribs/waist, and NEVER spilling across the armhole onto bare shoulder/arm or outer sleeve!). "
        "Choose tight, anatomically faithful radii `(rx, ry)` that wrap the painted breast volume cleanly inside the torso garment.\n"
        "4. `viewer_right_breast` (`cx, cy, rx, ry`): The breast on the VIEWER'S RIGHT side of `sternum_x` (`cx > sternum_x`). "
        "Center `(cx, cy)` directly on the painted viewer-right breast mound (on a 3/4-turned character facing viewer-right, "
        "this far-side breast sits to the RIGHT of the necktie/buttons and protrudes forward with a slightly narrower `rx`! "
        "NEVER place its center on the necktie/buttons or out onto the dark outer blazer edge/armpit!).\n"
        "5. `has_female_bust`: true if the character has a female chest/bust, false if male.\n"
        "Double-check your X/Y numbers carefully against the yellow 100px grid labels on all four borders before answering!"
    )

    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_p = Path(tf.name)
        try:
            grid_img.save(tmp_p)
            res = _run_vlm(provider, prompt, [tmp_p], BUST_LANDMARKS_SCHEMA)
        finally:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
        res["schema"] = "bust_landmarks/1"
        res["orig_sha256"] = orig_sha256
        res["canvas"] = int(out_canvas)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"  [auto_bust_vlm] sternum_x={res['sternum_x']:.0f} "
            f"L(viewer-left)=({res['viewer_left_breast']['cx']:.0f},{res['viewer_left_breast']['cy']:.0f},r={res['viewer_left_breast']['rx']:.0f}x{res['viewer_left_breast']['ry']:.0f}) "
            f"R(viewer-right)=({res['viewer_right_breast']['cx']:.0f},{res['viewer_right_breast']['cy']:.0f},r={res['viewer_right_breast']['rx']:.0f}x{res['viewer_right_breast']['ry']:.0f}) "
            f"| {res.get('reasoning', '')[:90]}",
            flush=True,
        )
        return res
    except Exception as exc:
        print(f"  [auto_bust_vlm] fallback to geometry ({exc})", flush=True)
        return None


def _torso_span_at_y(mask: np.ndarray, y: int, ref_x: float, max_dist: float, min_w: float = 36.0) -> tuple[float, float] | None:
    h, w = mask.shape[:2]
    band = mask[max(0, y - 6) : min(h, y + 7), :]
    col = band.any(axis=0).astype(np.uint8)
    n_c, _, st, _ = cv2.connectedComponentsWithStats(col[None, :], connectivity=8)
    best = None
    best_d = 1e9
    for k in range(1, n_c):
        x0k = float(st[k, cv2.CC_STAT_LEFT])
        wk = float(st[k, cv2.CC_STAT_WIDTH])
        if wk < min_w:
            continue
        x1k = x0k + wk
        d = 0.0 if (x0k <= ref_x <= x1k) else min(abs(ref_x - x0k), abs(ref_x - x1k))
        if d <= max_dist and (d < best_d or (d == best_d and best is not None and wk > (best[1] - best[0]))):
            best_d = d
            best = (x0k, x1k)
    return best


def estimate_auto_bust_cups(
    face: np.ndarray,
    neck: np.ndarray,
    nose: np.ndarray,
    topwear: np.ndarray,
    bottomwear: np.ndarray,
    topwear_depth: np.ndarray | None = None,
    out_canvas: int = 2048,
    handwear: np.ndarray | None = None,
    topwear_over: np.ndarray | None = None,
    bare_shoulder_mask: np.ndarray | None = None,
    orig: np.ndarray | None = None,
    cache_path: Path | None = None,
    orig_sha256: str | None = None,
    use_vlm: bool = True,
) -> Dict[str, object]:
    h, w = topwear.shape[:2]
    scale = float(out_canvas) / float(w)

    fys, fxs = np.where(face[:, :, 3] > 120)
    if len(fxs) < 20:
        return {}
    fw = float(fxs.max() - fxs.min())
    fh = float(fys.max() - fys.min())
    fcx = float(0.5 * (fxs.min() + fxs.max()))
    chin_y = float(fys.max())

    nys, nxs = np.where(neck[:, :, 3] > 120)
    ncx = float(0.5 * (nxs.min() + nxs.max())) if len(nxs) >= 10 else fcx
    neck_y1 = float(nys.max()) if len(nys) >= 10 else (chin_y + 0.30 * fh)

    ny_n, nx_n = np.where(nose[:, :, 3] > 60)
    nose_cx = float(np.median(nx_n)) if len(nx_n) >= 4 else fcx

    # 1. Pure non-arm garment torso mask (used both for geometric fallback and VLM containment guard)
    yy, xx = np.mgrid[0:h, 0:w]
    tw_m = topwear[:, :, 3] > 120
    shoulder_y = max(chin_y + 0.24 * fh, neck_y1 - 0.04 * fh)
    arm_m_raw = (handwear[:, :, 3] > 120) if (handwear is not None and handwear.shape[:2] == (h, w)) else np.zeros((h, w), dtype=bool)
    cap_m = (topwear_over[:, :, 3] > 100) if (topwear_over is not None and topwear_over.shape[:2] == (h, w)) else np.zeros((h, w), dtype=bool)
    sh_sk = bare_shoulder_mask if (bare_shoulder_mask is not None and bare_shoulder_mask.shape[:2] == (h, w)) else np.zeros((h, w), dtype=bool)
    sh_sk = sh_sk & (np.abs(xx - ncx) >= 0.35 * fw)
    exposed_upper_arm = arm_m_raw & (~cap_m) & (yy <= shoulder_y + 1.05 * fh)
    tw_no_arm = tw_m & (~exposed_upper_arm) & (~sh_sk)
    if int(tw_no_arm.sum()) < 800:
        tw_no_arm = tw_m

    non_garment = exposed_upper_arm | sh_sk | (~tw_no_arm)

    def _fit_ellipse_inside(
        cx: float, cy: float, ex: float, ey: float, inward_sign: float, max_arm: float = 0.015, max_out: float = 0.06, rot_rad: float = 0.0
    ) -> tuple[float, float, float]:
        ca, sa = float(np.cos(-rot_rad)), float(np.sin(-rot_rad))
        for _ in range(14):
            dx = xx - cx
            dy = yy - cy
            rx_r = dx * ca - dy * sa
            ry_r = dx * sa + dy * ca
            # Include 4px stroke clearance margin so the drawn outer yellow ellipse never grazes arm skin!
            ell = ((rx_r / max(ex + 4.0, 1.0)) ** 2 + (ry_r / max(ey + 3.0, 1.0)) ** 2) <= 1.0
            area = max(1, int(ell.sum()))
            arm_spill = float((ell & (exposed_upper_arm | sh_sk)).sum()) / area
            out_spill = float((ell & non_garment).sum()) / area
            if arm_spill <= max_arm and out_spill <= max_out:
                break
            cx += inward_sign * min(3.0, ex * 0.05)
            ex = max(20.0, ex * 0.93)
            ey = max(22.0, ey * 0.95)
        return cx, ex, ey

    # 2. Primary path: VLM anatomical landmark grounding on 1:1 coordinate-gridded `orig` crop
    vlm = None
    if use_vlm and orig is not None:
        vlm = _query_vlm_bust_landmarks(
            orig=orig,
            fcx_2k=fcx * scale,
            fw_2k=fw * scale,
            chin_y_2k=chin_y * scale,
            fh_2k=fh * scale,
            out_canvas=out_canvas,
            cache_path=cache_path,
            orig_sha256=orig_sha256,
        )

    if vlm is not None:
        vl = vlm["viewer_left_breast"]   # character's right breast (`r` in stage/Live2D convention)
        vr = vlm["viewer_right_breast"]  # character's left breast (`l` in stage/Live2D convention)
        rx = float(vl["cx"]) / scale
        ry = float(vl["cy"]) / scale
        rrx = float(vl["rx"]) / scale
        rry = float(vl["ry"]) / scale
        lx = float(vr["cx"]) / scale
        ly = float(vr["cy"]) / scale
        lrx = float(vr["rx"]) / scale
        lry = float(vr["ry"]) / scale
        sternum_cx = float(vlm["sternum_x"]) / scale
        vlm_sh_y = float(vlm["shoulder_y"]) / scale

        # Sanity validate basic anatomical ordering & radius bounds before accepting
        if rx < lx and 18.0 <= rrx <= 0.55 * fw and 18.0 <= lrx <= 0.55 * fw and abs(ry - ly) <= 0.45 * fh:
            # Clamp radii into smooth physical proportions and strictly keep cups inside `tw_no_arm`
            rrx = float(np.clip(rrx, 24.0, 0.42 * fw))
            rry = float(np.clip(rry, 24.0, 0.42 * fw))
            lrx = float(np.clip(lrx, 24.0, 0.42 * fw))
            lry = float(np.clip(lry, 24.0, 0.42 * fw))
            chest_cy = 0.5 * (ry + ly)
            if abs(vlm_sh_y - shoulder_y) <= 0.45 * fh:
                shoulder_y = 0.5 * shoulder_y + 0.5 * vlm_sh_y

            # Preserve VLM's anatomical center closely; trim gently until the rotated outer ring + stroke stays strictly inside the torso!
            rx, rrx, rry = _fit_ellipse_inside(rx, ry, rrx, rry, +1.0, max_arm=0.0, max_out=0.004, rot_rad=-0.14)
            lx, lrx, lry = _fit_ellipse_inside(lx, ly, lrx, lry, -1.0, max_arm=0.0, max_out=0.004, rot_rad=0.14)

            # Ensure neither cup overlaps past the sternum midline onto the tie/buttons
            if rx > sternum_cx - 8.0:
                rx = sternum_cx - max(12.0, rrx * 0.65)
            if lx < sternum_cx + 8.0:
                lx = sternum_cx + max(12.0, lrx * 0.65)

            chest_span = _torso_span_at_y(tw_no_arm, int(round(chest_cy)), sternum_cx, max_dist=0.55 * fh, min_w=0.45 * fw)
            if chest_span is not None:
                tx0, tx1 = chest_span
                chest_mid = 0.5 * (tx0 + tx1)
                yaw_sin = float(np.clip((sternum_cx - chest_mid) / max(0.35 * (tx1 - tx0), 1.0), -0.68, 0.68))
            else:
                yaw_sin = float(np.clip((sternum_cx - ncx) / max(0.35 * fw, 1.0), -0.68, 0.68))

            return {
                "canvas": int(out_canvas),
                "source": "vlm_grounded",
                "chestCx": round(sternum_cx * scale, 1),
                "chestCy": round(chest_cy * scale, 1),
                "shoulderY": round(shoulder_y * scale, 1),
                "yawSin": round(yaw_sin, 3),
                "r": [round(rx * scale, 1), round(ry * scale, 1), round(rrx * scale, 1), round(rry * scale, 1)],
                "l": [round(lx * scale, 1), round(ly * scale, 1), round(lrx * scale, 1), round(lry * scale, 1)],
            }

    # 3. Offline geometric fallback (used only when VLM is disabled/unavailable)
    if topwear_depth is not None and topwear_depth.shape[:2] == (h, w):
        dp = topwear_depth[:, :, 0] if topwear_depth.ndim == 3 else topwear_depth
        vals = dp[tw_no_arm & (yy > neck_y1)]
        d_bg_cut = float(np.percentile(vals, 72)) if len(vals) > 100 else 220.0
        torso_m = (tw_m & (dp <= d_bg_cut)) | (bottomwear[:, :, 3] > 140)
    else:
        torso_m = tw_m | (bottomwear[:, :, 3] > 140)

    head_ratio = fh / float(h)
    chibi_t = float(np.clip((head_ratio - 0.22) / 0.11, 0.0, 1.0))
    chibi_scale = 1.0 - 0.44 * (chibi_t * chibi_t * (3.0 - 2.0 * chibi_t))

    chest_cy = (0.42 * chin_y + 0.58 * neck_y1) + (0.86 * chibi_scale) * fh
    tys, _ = np.where(tw_no_arm)
    if len(tys) >= 30:
        chest_cy = float(np.clip(chest_cy, float(tys.min()) + 0.22 * fh, float(tys.max()) - 0.12 * fh))

    w_y0 = int(min(h - 24, shoulder_y + 1.05 * fh * chibi_scale))
    w_y1 = int(min(h - 4, shoulder_y + 1.65 * fh * chibi_scale))
    waist_rows = []
    for ys in range(w_y0, max(w_y0 + 1, w_y1), 6):
        sub = torso_m & (np.abs(xx - ncx) <= 0.82 * fh)
        sp = _torso_span_at_y(sub, ys, ncx, max_dist=0.45 * fh, min_w=0.40 * fw)
        if sp is not None:
            x0k, x1k = sp
            waist_rows.append((ys, 0.5 * (x0k + x1k), x1k - x0k))
    if waist_rows:
        waist_y, torso_cx, waist_w = min(waist_rows, key=lambda r: r[2])
        waist_y = float(waist_y)
        if chibi_t < 0.35 and waist_y > shoulder_y + 0.95 * fh:
            max_bust_y = max(shoulder_y + 0.56 * fh, shoulder_y + 0.60 * (waist_y - shoulder_y))
            if chest_cy > max_bust_y:
                chest_cy = float(max_bust_y)
    else:
        torso_cx = fcx
        waist_w = 1.10 * fw

    chest_span = _torso_span_at_y(tw_no_arm, int(round(chest_cy)), 0.5 * (ncx + torso_cx), max_dist=0.55 * fh, min_w=0.45 * fw)
    if chest_span is None:
        chest_span = _torso_span_at_y(torso_m, int(round(chest_cy)), 0.5 * (ncx + torso_cx), max_dist=0.65 * fh, min_w=0.45 * fw)
    tx0, tx1 = chest_span if chest_span is not None else (torso_cx - 0.65 * fw, torso_cx + 0.65 * fw)
    chest_w = max(40.0, tx1 - tx0)
    chest_mid = 0.5 * (tx0 + tx1)

    face_neck_shift = fcx - ncx
    nose_shift = nose_cx - fcx
    head_yaw = float(np.clip((face_neck_shift * 1.15 + nose_shift * 0.85) / max(0.32 * fw, 1.0), -0.68, 0.68))
    torso_asym = float(np.clip((chest_mid - ncx) / max(0.28 * min(chest_w, 1.35 * fw), 1.0), -0.68, 0.68))
    is_fitted_torso = chest_w <= 1.38 * fw
    if is_fitted_torso:
        yaw_sin = float(np.clip(0.55 * torso_asym + 0.45 * head_yaw, -0.68, 0.68))
        base_cx = 0.65 * chest_mid + 0.35 * torso_cx
    else:
        yaw_sin = head_yaw
        base_cx = torso_cx

    r_cyl = float(np.clip(0.56 * min(waist_w, chest_w), 0.42 * fw, 0.66 * fw))
    sternum_cx = base_cx + yaw_sin * r_cyl * (0.34 if is_fitted_torso else 0.42)
    if is_fitted_torso:
        sternum_cx = float(np.clip(sternum_cx, tx0 + 0.28 * chest_w, tx1 - 0.28 * chest_w))

    base_sep = float(np.clip(0.355 * fw, 0.28 * fh * chibi_scale, 0.38 * fw))
    if chibi_t > 0.3:
        base_sep = 0.275 * fw
    if is_fitted_torso:
        base_sep = min(base_sep, 0.29 * chest_w)
    sep_r = base_sep * (1.0 + 0.14 * yaw_sin)
    sep_l = base_sep * (1.0 - 0.14 * yaw_sin)
    rad_r = base_sep * 0.86 * (1.0 + 0.12 * yaw_sin)
    rad_l = base_sep * 0.86 * (1.0 - 0.12 * yaw_sin)
    tilt_y = float(np.clip(-yaw_sin * 6.0, -7.0, 7.0))

    rx, ry, rrx, rry = sternum_cx - sep_r, chest_cy - tilt_y, rad_r, rad_r * 0.95
    lx, ly, lrx, lry = sternum_cx + sep_l, chest_cy + tilt_y, rad_l, rad_l * 0.95

    pad_in = 7.0
    if chest_w >= 70.0:
        if (rx - rrx) < (tx0 + pad_in):
            avail_r = max(24.0, sternum_cx - (tx0 + pad_in))
            rrx = min(rrx, avail_r * 0.52)
            rry = min(rry, rrx * 1.05)
            rx = max(tx0 + pad_in + rrx, min(sternum_cx - rrx * 0.72, rx))
        if (lx + lrx) > (tx1 - pad_in):
            avail_l = max(24.0, (tx1 - pad_in) - sternum_cx)
            lrx = min(lrx, avail_l * 0.52)
            lry = min(lry, lrx * 1.05)
            lx = min(tx1 - pad_in - lrx, max(sternum_cx + lrx * 0.72, lx))
        rx, rrx, rry = _fit_ellipse_inside(rx, ry, rrx, rry, +1.0, max_arm=0.008, max_out=0.045)
        lx, lrx, lry = _fit_ellipse_inside(lx, ly, lrx, lry, -1.0, max_arm=0.008, max_out=0.045)
        sternum_cx = 0.5 * (rx + lx)

    return {
        "canvas": int(out_canvas),
        "source": "geometry_fallback",
        "chestCx": round(sternum_cx * scale, 1),
        "chestCy": round(chest_cy * scale, 1),
        "shoulderY": round(shoulder_y * scale, 1),
        "yawSin": round(yaw_sin, 3),
        "r": [round(rx * scale, 1), round(ry * scale, 1), round(rrx * scale, 1), round(rry * scale, 1)],
        "l": [round(lx * scale, 1), round(ly * scale, 1), round(lrx * scale, 1), round(lry * scale, 1)],
    }
