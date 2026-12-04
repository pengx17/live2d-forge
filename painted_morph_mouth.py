from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from mouth_seam import (
    SeamGeometry,
    _build_grid_tris,
    _check_positive_areas,
    _seam_eval,
    detect_lip_seam,
    load_native_mouth_sources,
)
from p2lrt_codec import (
    append_png_texture,
    canvas_to_deformer_rest,
    deformer_to_canvas_rest,
    load_p2lrt,
    make_f32_arr,
    make_u16_arr,
    save_p2lrt,
)


@dataclass
class OpenMouthGeometry:
    open_rgb_2048: np.ndarray  # aligned & skin-harmonized 2048x2048 RGB uint8
    xL_o: float
    xR_o: float
    yL_o: float
    yR_o: float
    mw_o: float
    oh_o: float
    t_grid: np.ndarray  # (N_m,) in [0, 1]
    x_o: np.ndarray  # (N_m,) canvas x across [xL_o, xR_o]
    y_up_o: np.ndarray  # (N_m,) canvas upper opening rim y (strictly above painted upper teeth!)
    y_lo_o: np.ndarray  # (N_m,) canvas lower opening rim y


def _extract_aligned_open_mouth(
    orig_rgb: np.ndarray,
    face_rgb: np.ndarray,
    face_alpha: np.ndarray,
    open_path: Path,
    c_geom: SeamGeometry,
    n_mouth: int = 25,
) -> OpenMouthGeometry:
    """
    100% general v6.1-grade open-mouth extraction & mouth-centered alignment:
    - Segments the artist-painted oral opening while strictly preserving bright white painted upper teeth.
    - Aligns the open mouth cleanly to the closed mouth center (isotropic scale preserving natural speaking width
      in [0.76*mw_c, 0.96*mw_c], zero squashed triangles, zero corner shift).
    - Smoothly harmonizes surrounding skin pixels to `ArtMeshFace2` (`face_rgb`) while preserving 100% of
      painted lips, teeth, and oral shading untouched!
    """
    open_raw = np.array(
        Image.open(open_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    cx_c = 0.5 * (c_geom.xL + c_geom.xR)
    cy_c = float(np.median(c_geom.seam_y_cut))
    mw_c = c_geom.mw

    # Generous search window centered on closed mouth (stays strictly inside face_in & below nose)
    rx0 = max(0, int(round(cx_c - max(mw_c * 1.45, 115))))
    rx1 = min(2048, int(round(cx_c + max(mw_c * 1.45, 115))))
    ry0 = max(0, int(round(cy_c - max(mw_c * 0.90, 65))))
    ry1 = min(2048, int(round(cy_c + max(mw_c * 1.35, 105))))

    fa_roi = (face_alpha[ry0:ry1, rx0:rx1] > 180).astype(np.uint8)
    face_in_roi = cv2.erode(fa_roi * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 128

    open_roi = open_raw[ry0:ry1, rx0:rx1].astype(np.float32)
    orig_roi = orig_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    face_roi = face_rgb[ry0:ry1, rx0:rx1].astype(np.float32)
    rh, rw = open_roi.shape[:2]

    # Exclude upper nose zone (> 0.52*mw_c above cy_c) so nostril shadows never interfere
    nose_cut = max(0, int(round((cy_c - 0.52 * mw_c) - ry0)))
    search = face_in_roi.copy()
    search[:nose_cut, :] = False

    # Estimate clean cheek skin tone in `open_roi` from outer border pixels inside `face_in_roi`
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    mcx_r = cx_c - rx0
    mcy_r = cy_c - ry0
    dist_c = np.hypot((xx - mcx_r) / max(0.85 * mw_c, 40.0), (yy - (mcy_r + 0.08 * mw_c)) / max(0.65 * mw_c, 35.0))
    skin_ring = face_in_roi & (dist_c >= 0.85) & (dist_c <= 1.55)
    skin_ring[:nose_cut, :] = False

    open_lum = open_roi.mean(axis=-1)
    open_rg = open_roi[:, :, 0] - open_roi[:, :, 1]
    if int(skin_ring.sum()) >= 50:
        skin_rgb_o = np.median(open_roi[skin_ring], axis=0)
        skin_lum_o = float(np.median(open_lum[skin_ring]))
        skin_rg_o = float(np.median(open_rg[skin_ring]))
    else:
        skin_rgb_o = c_geom.skin_rgb.copy()
        skin_lum_o = float(skin_rgb_o.mean())
        skin_rg_o = float(skin_rgb_o[0] - skin_rgb_o[1])

    # Segment TRUE inner oral opening (strictly excluding outer painted lip flesh AND under-lip chin shadow):
    # - Oil/sculpted-lip inner cavity & dark inner lip rim have high luminance drop (`lum_drop > dark_thr`, ~76-86),
    #   whereas outer lip flesh (`ld ~ 35-75`) and neutral chin shadow (`ld ~ 55-80`, low `rg_boost`) stay below.
    # - 2D cel anime pink tongue interior has moderate `lum_drop > 42` combined with vivid chroma (`rg_boost > 40`),
    #   far above any oil-painted outer lip (`rg_boost <= 33`).
    # - Tight (5, 9) vertical close bridges 3-6px bright white upper teeth WITHOUT ever crossing a lower lip to chin shadow.
    lum_drop = skin_lum_o - open_lum
    rg_boost = open_rg - skin_rg_o
    inner_search = search & (dist_c <= 0.95)
    p99_drop = float(np.percentile(lum_drop[inner_search], 99.2)) if np.any(inner_search) else 100.0
    dark_thr = float(np.clip(p99_drop * 0.58, 76.0, 88.0))
    dark_oral = inner_search & ((lum_drop > dark_thr) | ((lum_drop > 42.0) & (rg_boost > 40.0)))
    dark_closed = cv2.morphologyEx(
        dark_oral.astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 9)),
    ) > 128
    cav_filled = ndimage.binary_fill_holes(dark_closed)
    # Trim thin 2px corner whiskers without erasing thin upper-lip arches over bright teeth
    cav_filled = cv2.morphologyEx(
        cav_filled.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    ) > 128

    n_c, lbl_c, st_c, cen_c = cv2.connectedComponentsWithStats(cav_filled.astype(np.uint8), connectivity=8)
    if n_c <= 1:
        raise ValueError(f"Open-mouth oral cavity not detected in {open_path}")
    best_c = 1
    best_score = -1.0
    for k in range(1, n_c):
        area = float(st_c[k, cv2.CC_STAT_AREA])
        if area < 120:
            continue
        d = float(np.hypot(cen_c[k][0] - mcx_r, cen_c[k][1] - (mcy_r + 6.0)))
        sc = area / (1.0 + (d / 45.0) ** 2)
        if sc > best_score:
            best_score = sc
            best_c = k
    cav_core = lbl_c == best_c
    cys, cxs = np.where(cav_core)
    raw_x0, raw_x1 = int(cxs.min()), int(cxs.max())

    y_top_raw = np.full(rw, np.nan, dtype=np.float32)
    y_bot_raw = np.full(rw, np.nan, dtype=np.float32)
    col_h = np.zeros(rw, dtype=np.float32)
    for x in range(raw_x0, raw_x1 + 1):
        col = np.where(cav_core[:, x])[0]
        if len(col) > 0:
            y_top_raw[x] = float(col.min())
            y_bot_raw[x] = float(col.max())
            col_h[x] = float(col.max() - col.min())

    # Trim ultra-thin < 18% horizontal whisker tails so corners sit right at true open-mouth corners
    valid_x = np.where(~np.isnan(y_top_raw))[0]
    h_peak = float(np.percentile(col_h[valid_x], 90)) if len(valid_x) > 0 else 20.0
    thick_x = np.where(col_h >= max(4.0, h_peak * 0.18))[0]
    if len(thick_x) >= 16:
        segs = np.split(thick_x, np.where(np.diff(thick_x) > 3)[0] + 1)
        best_seg = max(segs, key=len)
        ox_l = max(raw_x0, int(best_seg[0]) - 2)
        ox_r = min(raw_x1, int(best_seg[-1]) + 2)
    else:
        ox_l, ox_r = raw_x0, raw_x1

    ow_raw = max(float(ox_r - ox_l), 24.0)
    xs_span = np.arange(ox_l, ox_r + 1, dtype=np.float32)
    y_top_s = ndimage.gaussian_filter1d(np.interp(xs_span, valid_x, y_top_raw[valid_x]), sigma=max(2.2, ow_raw * 0.05))
    y_bot_s = ndimage.gaussian_filter1d(np.interp(xs_span, valid_x, y_bot_raw[valid_x]), sigma=max(2.8, ow_raw * 0.068))

    # Join corners cleanly with a true anatomical almond/lens corner taper so outer corners converge to crisp
    # pointed lip corners rather than blunt rectangular vertical sidewalls!
    ym_l = 0.5 * float(y_top_s[0] + y_bot_s[0])
    ym_r = 0.5 * float(y_top_s[-1] + y_bot_s[-1])
    t_s = np.linspace(0.0, 1.0, len(xs_span), dtype=np.float32)
    end_w = np.clip(np.minimum(t_s, 1.0 - t_s) / 0.24, 0.0, 1.0)
    end_w = end_w * end_w * (3.0 - 2.0 * end_w)
    y_chord_s = ym_l * (1.0 - t_s) + ym_r * t_s
    # Cap outer corner vertical thickness smoothly to an almond envelope (`sin(pi*t)^0.68`) while preserving peak center height
    almond_env = np.maximum(np.sin(np.pi * t_s), 0.0) ** 0.68
    h_raw_s = np.maximum(y_bot_s - y_top_s, 0.0)
    h_peak_s = max(float(np.max(h_raw_s)), 1.0)
    h_cap = np.minimum(h_raw_s, h_peak_s * (0.04 + 0.98 * almond_env)) * end_w
    scale_h_s = np.where(h_raw_s > 1e-4, h_cap / np.maximum(h_raw_s, 1e-4), 0.0)
    # Keep upper lip anchor slightly calmer (32% shift) and let lower lip taper gracefully up into corners (68%)
    y_mid_s = 0.34 * y_top_s + 0.66 * y_bot_s
    y_mid_s = y_chord_s + (y_mid_s - y_chord_s) * end_w
    y_top_s = y_mid_s - (y_mid_s - y_top_s) * scale_h_s
    y_bot_s = y_mid_s + (y_bot_s - y_mid_s) * scale_h_s
    # Ensure non-negative opening height everywhere
    y_bot_s = np.maximum(y_bot_s, y_top_s + 0.5 * end_w)

    # Compute mouth-centered near-isotropic alignment from `open_raw` -> `orig_rgb` (2048 canvas)
    # Target open speaking width: natural poised [0.74 * mw_c, 0.90 * mw_c] (dainty 1999/anime speaking width!)
    oh_raw = max(float(np.max(y_bot_s - y_top_s)), 10.0)
    target_w = float(np.clip(ow_raw, mw_c * 0.74, mw_c * 0.88))
    scale_x = target_w / ow_raw
    scale_y = float(np.clip(scale_x, 0.78, 1.15))
    oh_scaled = oh_raw * scale_y
    if oh_scaled > target_w * 0.58:
        scale_y = (target_w * 0.58) / oh_raw
    elif oh_scaled < target_w * 0.24:
        scale_y = (target_w * 0.24) / oh_raw

    cav_cx_raw = rx0 + 0.5 * (ox_l + ox_r)
    mid_slice = slice(len(xs_span) // 3, max(len(xs_span) // 3 + 1, 2 * len(xs_span) // 3 + 1))
    # Align upper-third of opening right at closed lip seam (realistic human jaw drop: upper lip moves 25%, lower 75%)
    y_open_anchor_raw = ry0 + (0.72 * float(np.median(y_top_s[mid_slice])) + 0.28 * float(np.median(y_bot_s[mid_slice])))

    M = np.array(
        [
            [scale_x, 0.0, cx_c - scale_x * cav_cx_raw],
            [0.0, scale_y, cy_c - scale_y * y_open_anchor_raw],
        ],
        dtype=np.float32,
    )
    open_al = cv2.warpAffine(
        open_raw,
        M,
        (2048, 2048),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Smooth local skin-tone harmonization ONLY from clean surrounding skin ring -> `face_rgb`
    # so `open_al`'s outer skirt dissolves invisibly into `ArtMeshFace2` with ZERO visible boundary!
    x0_g, y0_g, span_g = c_geom.x0, c_geom.y0, c_geom.span
    op_crop = open_al[y0_g : y0_g + span_g, x0_g : x0_g + span_g].astype(np.float32)
    fa_crop = face_rgb[y0_g : y0_g + span_g, x0_g : x0_g + span_g].astype(np.float32)
    fi_crop = cv2.erode(
        (face_alpha[y0_g : y0_g + span_g, x0_g : x0_g + span_g] > 180).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
    ) > 128

    # Transform rim coordinates into 2048 canvas space
    x_can = M[0, 0] * (rx0 + xs_span) + M[0, 2]
    y_up_can = M[1, 1] * (ry0 + y_top_s) + M[1, 2]
    y_lo_can = M[1, 1] * (ry0 + y_bot_s) + M[1, 2]

    # Sample uniformly onto `n_mouth` stations
    t_grid = np.linspace(0.0, 1.0, n_mouth, dtype=np.float32)
    x_o = np.interp(t_grid, t_s, x_can).astype(np.float32)
    y_up_o = np.interp(t_grid, t_s, y_up_can).astype(np.float32)
    y_lo_o = np.interp(t_grid, t_s, y_lo_can).astype(np.float32)

    # Build clean cheek ring strictly outside the open mouth + painted lips for smooth tone match
    yy_g, xx_g = np.mgrid[0:span_g, 0:span_g].astype(np.float32)
    cx_g = 0.5 * (float(x_o[0]) + float(x_o[-1])) - x0_g
    cy_g = 0.5 * (float(np.median(y_up_o)) + float(np.median(y_lo_o))) - y0_g
    mw_o = float(x_o[-1] - x_o[0])
    oh_o = float(np.max(y_lo_o - y_up_o))
    el_r = np.hypot((xx_g - cx_g) / max(0.72 * mw_o, 28.0), (yy_g - cy_g) / max(0.85 * oh_o + 14.0, 24.0))
    ring_g = fi_crop & (el_r >= 1.15) & (el_r <= 2.15)
    # Exclude nose above
    ring_g[: max(0, int(round((cy_c - 0.45 * mw_c) - y0_g))), :] = False
    if int(ring_g.sum()) >= 60:
        sr = ring_g.astype(np.float32)
        den = np.maximum(cv2.GaussianBlur(sr, (41, 41), 12.0), 1e-4)
        delta_rgb = np.zeros_like(op_crop)
        for ch in range(3):
            num = cv2.GaussianBlur((fa_crop[:, :, ch] - op_crop[:, :, ch]) * sr, (41, 41), 12.0)
            delta_rgb[:, :, ch] = np.clip(num / den, -22.0, 22.0)
        # Apply full tone match on surrounding skin, gentle 45% inside oral cavity so teeth/lips stay rich & true
        in_oral_g = el_r < 0.85
        w_harm = np.where(in_oral_g, 0.45, 1.0).astype(np.float32)
        w_harm = cv2.GaussianBlur(w_harm, (15, 15), 4.0)
        op_crop_h = np.clip(op_crop + delta_rgb * w_harm[:, :, None], 0.0, 255.0)
        open_al = open_al.copy()
        open_al[y0_g : y0_g + span_g, x0_g : x0_g + span_g] = np.clip(op_crop_h + 0.5, 0, 255).astype(np.uint8)

    return OpenMouthGeometry(
        open_rgb_2048=open_al,
        xL_o=float(x_o[0]),
        xR_o=float(x_o[-1]),
        yL_o=float(0.5 * (y_up_o[0] + y_lo_o[0])),
        yR_o=float(0.5 * (y_up_o[-1] + y_lo_o[-1])),
        mw_o=mw_o,
        oh_o=oh_o,
        t_grid=t_grid,
        x_o=x_o,
        y_up_o=y_up_o,
        y_lo_o=y_lo_o,
    )


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_std_lab(rgb_f32: np.ndarray) -> np.ndarray:
    """Convert float32 RGB [0..255] to TRUE standard CIE Lab (L in [0..100], a/b in [-128..127])."""
    u8 = np.clip(rgb_f32 + 0.5, 0.0, 255.0).astype(np.uint8)
    raw = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(raw)
    out[:, :, 0] = raw[:, :, 0] * (100.0 / 255.0)
    out[:, :, 1] = raw[:, :, 1] - 128.0
    out[:, :, 2] = raw[:, :, 2] - 128.0
    return out


def _std_lab_to_rgb(lab_std: np.ndarray) -> np.ndarray:
    """Convert TRUE standard CIE Lab (L in [0..100], a/b in [-128..127]) back to float32 RGB [0..255]."""
    raw = np.empty_like(lab_std)
    raw[:, :, 0] = np.clip(lab_std[:, :, 0] * (255.0 / 100.0), 0.0, 255.0)
    raw[:, :, 1] = np.clip(lab_std[:, :, 1] + 128.0, 0.0, 255.0)
    raw[:, :, 2] = np.clip(lab_std[:, :, 2] + 128.0, 0.0, 255.0)
    return cv2.cvtColor(np.clip(raw + 0.5, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def _match_open_lips_to_idle_color(
    c_hi: np.ndarray,
    o_hi: np.ndarray,
    fa_hi: np.ndarray,
    xs_c: np.ndarray,
    yy: np.ndarray,
    y0: int,
    scale: float,
    seam_c_xs: np.ndarray,
    open_up_xs: np.ndarray,
    open_lo_xs: np.ndarray,
    c_geom: SeamGeometry,
    o_geom: OpenMouthGeometry,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    100% general signed CIE Lab (L in [0..100], signed a/b) idle-to-open outer lip color transfer:
    Extracts each character's exact idle outer upper/lower lip tone relative to local cheek skin (`c_hi`)
    — faithfully supporting cool cyan/slate/ash (`da <= 0`), nude, dry-rose, crimson, or cel-anime lips —
    and transfers its signed hue `(a*, b*)` across the ENTIRE outer lip + lip rim and its lightness depth `L*`
    onto outer lip flesh while strictly preserving:
      - dark ink outline contrast (`L*` protected for `dL < -32` in true [0..100] Lab)
      - 3D painted lip curvature, oil brushstrokes, and specular highlights (`dL > 0`)
      - surrounding cheek skin (`t_lip ~ 0`)
      - `oral` interior tile (untouched — caller uses raw `o_hi` for Tile 4).
    """
    c_lab = _rgb_to_std_lab(c_hi)
    o_lab = _rgb_to_std_lab(o_hi)

    ys_can = y0 + (yy[:, 0] + 0.5) / scale
    xx_can = np.broadcast_to(xs_c[None, :], yy.shape)
    yy_can = np.broadcast_to(ys_can[:, None], yy.shape)

    cx_c = 0.5 * (c_geom.xL + c_geom.xR)
    cy_c = float(np.median(c_geom.seam_y_cut))
    el_r = np.hypot(
        (xx_can - cx_c) / max(0.76 * c_geom.mw, 32.0),
        (yy_can - cy_c) / max(0.85 * o_geom.oh_o + 18.0, 26.0),
    )
    cheek_ring = (fa_hi > 0.85) & (el_r >= 1.08) & (el_r <= 1.85) & (yy_can > cy_c - 0.45 * c_geom.mw)
    if int(cheek_ring.sum()) < 80:
        return o_hi.copy(), o_hi.copy(), False

    skin_c = np.median(c_lab[cheek_ring], axis=0)
    skin_o = np.median(o_lab[cheek_ring], axis=0)
    d_c = c_lab - skin_c[None, None, :]
    d_o = o_lab - skin_o[None, None, :]

    sd_c = yy_can - seam_c_xs[None, :]
    sd_up_o = yy_can - open_up_xs[None, :]
    sd_lo_o = yy_can - open_lo_xs[None, :]

    mid_c = (xx_can >= c_geom.xL + 0.16 * c_geom.mw) & (xx_can <= c_geom.xR - 0.16 * c_geom.mw)
    mid_o = (xx_can >= o_geom.xL_o + 0.16 * o_geom.mw_o) & (xx_can <= o_geom.xR_o - 0.16 * o_geom.mw_o)

    def _lip_stats(d_lab: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
        pts = d_lab[mask]
        if len(pts) < 20:
            return 0.0, 0.0, 0.0, 0.0
        # Keep genuine lip-pigment pixels (darker than cheek by > 2.0 L*, excluding extreme black slit ink < -42 L*)
        lip = pts[(pts[:, 0] < -2.0) & (pts[:, 0] > -42.0)]
        lip_frac = float(len(lip)) / max(len(pts), 1)
        if len(lip) < 15:
            lip = pts[pts[:, 0] > -42.0]
        if len(lip) < 10:
            lip = pts
        # Signed median for (a*, b*) preserves cool/cyan/ash lips without red bias
        dL = min(0.0, float(np.median(lip[:, 0])))
        da = float(np.median(lip[:, 1]))
        db = float(np.median(lip[:, 2]))
        return dL, da, db, lip_frac

    def _transfer_side(is_upper: bool) -> tuple[np.ndarray, float]:
        if is_upper:
            # Start 3.5px above closed slit so the black closed-mouth ink line never inflates idle upper-lip darkness;
            # on open mouth, sample the true upper-lip band [-7.5..-0.5] so heavy dark upper lipstick is measured accurately.
            c_m = mid_c & (sd_c >= -11.5) & (sd_c <= -3.5)
            o_m = mid_o & (sd_up_o >= -7.5) & (sd_up_o <= -0.5)
            out_dist = -sd_up_o
        else:
            c_m = mid_c & (sd_c >= 2.5) & (sd_c <= 13.5)
            o_m = mid_o & (sd_lo_o >= 2.0) & (sd_lo_o <= 13.5)
            out_dist = sd_lo_o

        idle_dL, idle_da, idle_db, idle_frac = _lip_stats(d_c, c_m)
        open_dL, open_da, open_db, _ = _lip_stats(d_o, o_m)

        # Keep transfer envelope tight to true lip height so philtrum & chin stay 100% smudge-free;
        # extend `v_in` slightly past the inner rim (-5..-1.5px) so Gaussian smoothing never weakens transfer on the lip rim!
        dx_out = np.maximum(0.0, np.maximum(o_geom.xL_o - xx_can, xx_can - o_geom.xR_o))
        h_w = 1.0 - _smoothstep(0.0, 0.14 * o_geom.mw_o, dx_out)
        v_in = _smoothstep(-5.0, -1.5, out_dist)
        v_end = 0.22 * o_geom.mw_o if is_upper else 0.32 * o_geom.mw_o
        v_out = 1.0 - _smoothstep(v_end * 0.58, v_end, out_dist)
        v_w = v_in * v_out

        dL_o = d_o[:, :, 0]
        da_o = d_o[:, :, 1]
        db_o = d_o[:, :, 2]

        open_mag = math.hypot(open_da, open_db) + 0.45 * abs(open_dL)
        pix_mag = np.hypot(da_o, db_o) + 0.45 * np.maximum(0.0, -dL_o)
        w_pig = _smoothstep(1.5, 5.5, pix_mag)
        t_lip = np.clip(pix_mag / max(open_mag, 3.5), 0.0, 1.30)

        # On 2D cel-shaded anime mouths (`idle_frac < 0.35`, flat cel skin right up to a thin dark-brown ink line),
        # STRICTLY protect the razor-sharp dark-brown ink outline right at the rim (`out_dist <= 3.0px`, `dL_o < -22`)
        # from being bleached into pale beige plastic, while dissolving any unwanted outer AI lipstick halo into clean skin!
        is_cel_side = idle_frac < 0.45
        if is_cel_side:
            near_rim = 1.0 - _smoothstep(1.6, 3.6, out_dist)
            is_cel_ink = (1.0 - _smoothstep(-32.0, -18.0, dL_o)) * near_rim
            w_non_ink_L = np.minimum(_smoothstep(-56.0, -38.0, dL_o), 1.0 - is_cel_ink)
            w_C = cv2.GaussianBlur((h_w * v_w * w_pig * (1.0 - 0.92 * is_cel_ink)).astype(np.float32), (0, 0), 0.65 * scale)
            sig_L = 0.60 * scale
        else:
            w_C = cv2.GaussianBlur((h_w * v_w * w_pig).astype(np.float32), (0, 0), 1.0 * scale)
            w_non_ink_L = _smoothstep(-56.0, -38.0, dL_o)
            sig_L = (0.9 if is_upper else 1.1) * scale
        w_L = cv2.GaussianBlur((h_w * v_w * w_pig * w_non_ink_L).astype(np.float32), (0, 0), sig_L)

        lab_out = o_lab.copy()
        if open_mag > 2.0:
            da_tgt = idle_da * t_lip
            db_tgt = idle_db * t_lip
            a_tgt = skin_c[1] + da_tgt
            b_tgt = skin_c[2] + db_tgt
            lab_out[:, :, 1] = o_lab[:, :, 1] + (a_tgt - o_lab[:, :, 1]) * (0.90 * w_C)
            lab_out[:, :, 2] = o_lab[:, :, 2] + (b_tgt - o_lab[:, :, 2]) * (0.85 * w_C)

        if open_dL < -3.5:
            # On characters whose idle upper lip is nearly pure skin (`idle_frac < 0.45`), lift heavy dark
            # AI-painted upper-lip shadow cleanly so speaking never shows a dark brown "mustache" band above the teeth!
            if is_upper and idle_frac < 0.45:
                eff_idle_dL = idle_dL * float(np.clip(idle_frac / 0.70, 0.22, 0.58))
                rim_keep = _smoothstep(0.0, 1.0, out_dist)
                w_L_eff = w_L * (0.65 + 0.35 * rim_keep)
            else:
                eff_idle_dL = idle_dL
                w_L_eff = w_L
            tgt_dL = min(eff_idle_dL * 1.00 - 0.3, -1.8)
            s_L = float(np.clip(tgt_dL / min(open_dL, -3.5), 0.20, 1.18))
            dL_new = np.where(dL_o < 0.0, dL_o * s_L, dL_o)
            lab_out[:, :, 0] = skin_o[0] + dL_o + (dL_new - dL_o) * (0.90 * w_L_eff)

        return _std_lab_to_rgb(lab_out), idle_frac

    up_rgb, up_frac = _transfer_side(is_upper=True)
    lo_rgb, lo_frac = _transfer_side(is_upper=False)
    is_cel_lineart = (up_frac < 0.42) and (lo_frac < 0.52)
    return up_rgb, lo_rgb, is_cel_lineart


def build_painted_morph_atlas(
    orig_rgb: np.ndarray,
    face_rgb: np.ndarray,
    face_alpha: np.ndarray,
    c_geom: SeamGeometry,
    o_geom: OpenMouthGeometry,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]], bool]:
    """
    Build a lossless 2048x1024 RGBA texture atlas with 5 completely isolated 512x512 tiles
    (ZERO fake procedural gradients — 100% real artist-painted closed AND open pixels!):
      - Tile 0 (0..512, 0..512):     closed_upper_tex (exact C_closed above y_seam_c + downward guard)
      - Tile 1 (512..1024, 0..512):  closed_lower_tex (exact C_closed below y_seam_c + upward guard)
      - Tile 2 (1024..1536, 0..512): open_upper_tex   (exact C_open above y_up_o + downward guard)
      - Tile 3 (1536..2048, 0..512): open_lower_tex   (exact C_open below y_lo_o + upward guard)
      - Tile 4 (0..512, 512..1024):  oral_painted_tex (exact C_open interior [y_up_o..y_lo_o] + outward guard)
    """
    T = 512
    atlas = np.zeros((1024, 2048, 4), dtype=np.uint8)
    x0, y0, span = c_geom.x0, c_geom.y0, c_geom.span
    scale = T / float(span)

    c_hi = cv2.resize(orig_rgb[y0 : y0 + span, x0 : x0 + span].astype(np.float32), (T, T), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)
    o_hi = cv2.resize(o_geom.open_rgb_2048[y0 : y0 + span, x0 : x0 + span].astype(np.float32), (T, T), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)
    b_hi = cv2.resize(face_rgb[y0 : y0 + span, x0 : x0 + span].astype(np.float32), (T, T), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)
    fa_hi = cv2.resize((face_alpha[y0 : y0 + span, x0 : x0 + span] > 180).astype(np.uint8) * 255, (T, T), interpolation=cv2.INTER_LINEAR) / 255.0

    xs_c = x0 + (np.arange(T, dtype=np.float32) + 0.5) / scale
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)

    def _make_lip_pair(
        src_hi: np.ndarray,
        xL: float,
        xR: float,
        seam_up_c: np.ndarray,
        seam_lo_c: np.ndarray,
        mw: float,
        inner_feather_up_px: float = 0.0,
        inner_feather_lo_px: float = 0.0,
        rim_inset_up_px: float = 0.0,
        rim_inset_lo_px: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        up_row = (seam_up_c - y0) * scale - 0.5
        lo_row = (seam_lo_c - y0) * scale - 0.5
        sd_up = (yy - up_row[None, :]) / scale
        sd_lo = (yy - lo_row[None, :]) / scale

        dx_out = np.maximum(0.0, np.maximum(xL - xs_c, xs_c - xR))
        is_open_tile = (inner_feather_up_px > 0.0) or (inner_feather_lo_px > 0.0)
        if is_open_tile:
            # Tight outer envelope on open tiles eliminates blurry AI philtrum mustache haze, blurry chin
            # goatee clouds, and detached dark horizontal corner whiskers past `xL`/`xR`!
            h_env = np.clip(1.0 - (dx_out - 0.01 * mw) / (0.09 * mw), 0.0, 1.0)
            h_env = (h_env * h_env * (3.0 - 2.0 * h_env))[None, :]
        else:
            h_env = np.clip(1.0 - (dx_out - 0.06 * mw) / (0.16 * mw), 0.0, 1.0)
            h_env = (h_env * h_env * (3.0 - 2.0 * h_env))[None, :]

        up_dist = np.maximum(0.0, -sd_up)
        if inner_feather_up_px > 0.0:
            v_up = np.clip(1.0 - (up_dist - 0.045 * mw) / max(0.095 * mw, 3.5), 0.0, 1.0)
        else:
            v_up = np.clip(1.0 - (up_dist - 0.14 * mw) / (0.20 * mw), 0.0, 1.0)
        v_up = v_up * v_up * (3.0 - 2.0 * v_up)
        if inner_feather_up_px > 0.0:
            in_m = (1.0 - _smoothstep(0.0, 0.06 * mw, dx_out))[None, :]
            f_in_u = _smoothstep(0.0, inner_feather_up_px, -sd_up)
            v_up = v_up * (1.0 - in_m * (1.0 - f_in_u))
            guard_u = (1.0 - in_m) * (1.0 - _smoothstep(0.4, 2.0, sd_up))
            a_up = np.where(sd_up <= 0.0, h_env * v_up, h_env * guard_u) * np.clip(fa_hi * 1.4, 0.0, 1.0)
        else:
            a_up = np.where(sd_up <= 0.0, h_env * v_up, h_env) * np.clip(fa_hi * 1.4, 0.0, 1.0)

        max_lo = max(0.30 * mw, min(0.50 * mw, c_geom.chin_y - float(np.median(seam_lo_c)) - 4.0))
        lo_dist = np.maximum(0.0, sd_lo)
        if inner_feather_lo_px > 0.0:
            v_lo = np.clip(1.0 - (lo_dist - 0.095 * mw) / max(0.145 * mw, 5.5), 0.0, 1.0)
        else:
            v_lo = np.clip(1.0 - (lo_dist - 0.36 * max_lo) / max(0.56 * max_lo, 8.0), 0.0, 1.0)
        v_lo = v_lo * v_lo * (3.0 - 2.0 * v_lo)
        if inner_feather_lo_px > 0.0:
            in_m = (1.0 - _smoothstep(0.0, 0.06 * mw, dx_out))[None, :]
            f_in_l = _smoothstep(0.0, inner_feather_lo_px, sd_lo)
            v_lo = v_lo * (1.0 - in_m * (1.0 - f_in_l))
            guard_l = (1.0 - in_m) * (1.0 - _smoothstep(0.4, 2.0, -sd_lo))
            a_lo = np.where(sd_lo >= 0.0, h_env * v_lo, h_env * guard_l) * np.clip(fa_hi * 1.4, 0.0, 1.0)
        else:
            a_lo = np.where(sd_lo >= 0.0, h_env * v_lo, h_env) * np.clip(fa_hi * 1.4, 0.0, 1.0)

        up_rgb = src_hi.copy()
        lo_rgb = src_hi.copy()
        rim_u = np.clip((0.78 - a_up) / 0.78, 0.0, 1.0)[:, :, None] * 0.85
        rim_l = np.clip((0.78 - a_lo) / 0.78, 0.0, 1.0)[:, :, None] * 0.85
        if inner_feather_up_px > 0.0:
            rim_u = np.where(up_dist[:, :, None] < inner_feather_up_px * 2.2, 0.0, rim_u)
            # Dissolve any detached dark corner whisker tails outside [xL..xR] cleanly into face skin!
            corner_fade = _smoothstep(0.0, 0.055 * mw, dx_out)[None, :, None]
            rim_u = np.maximum(rim_u, corner_fade * 0.96)
        if inner_feather_lo_px > 0.0:
            rim_l = np.where(lo_dist[:, :, None] < inner_feather_lo_px * 2.2, 0.0, rim_l)
            corner_fade = _smoothstep(0.0, 0.055 * mw, dx_out)[None, :, None]
            rim_l = np.maximum(rim_l, corner_fade * 0.96)
        up_rgb = up_rgb * (1.0 - rim_u) + b_hi * rim_u
        lo_rgb = lo_rgb * (1.0 - rim_l) + b_hi * rim_l

        # Edge-replicate guard bands strictly inside the mouth opening (taper inset to 0 at corners and keep
        # outer cheek skirt clean so dark corner ink NEVER smears vertically onto cheek skin during U/O/Form!).
        off_u_max = rim_inset_up_px * scale
        off_l_max = rim_inset_lo_px * scale
        for col in range(T):
            xc = float(xs_c[col])
            in_span = min(xc - xL, xR - xc)
            w_in = float(np.clip(in_span / max(0.08 * mw, 4.0), 0.0, 1.0))
            ru = int(np.clip(math.floor(up_row[col] - off_u_max * w_in), 0, T - 1))
            rl = int(np.clip(math.ceil(lo_row[col] + 0.5 + off_l_max * w_in), 0, T - 1))
            if xc >= xL - 1.0 and xc <= xR + 1.0:
                if ru + 1 < T:
                    up_rgb[ru + 1 :, col, :] = up_rgb[ru, col, :]
                    if inner_feather_up_px <= 0.0:
                        a_up[ru + 1 :, col] = a_up[ru, col]
                if rl > 0:
                    lo_rgb[:rl, col, :] = lo_rgb[rl, col, :]
                    if inner_feather_lo_px <= 0.0:
                        a_lo[:rl, col] = a_lo[rl, col]
            else:
                if ru + 1 < T:
                    up_rgb[ru + 1 :, col, :] = b_hi[ru + 1 :, col, :]
                    if inner_feather_up_px <= 0.0:
                        a_up[ru + 1 :, col] = a_up[ru, col]
                if rl > 0:
                    lo_rgb[:rl, col, :] = b_hi[:rl, col, :]
                    if inner_feather_lo_px <= 0.0:
                        a_lo[:rl, col] = a_lo[rl, col]

        tu = np.zeros((T, T, 4), dtype=np.uint8)
        tu[:, :, :3] = np.clip(up_rgb + 0.5, 0, 255).astype(np.uint8)
        tu[:, :, 3] = np.clip(a_up * 255.0 + 0.5, 0, 255).astype(np.uint8)

        tl = np.zeros((T, T, 4), dtype=np.uint8)
        tl[:, :, :3] = np.clip(lo_rgb + 0.5, 0, 255).astype(np.uint8)
        tl[:, :, 3] = np.clip(a_lo * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return tu, tl

    # Closed lip tiles (Q0 & Q1): zero inner feather so OpenY=0.00 closes with 0.000px gap!
    seam_c_xs = _seam_eval(c_geom, xs_c)
    t_cu, t_cl = _make_lip_pair(c_hi, c_geom.xL, c_geom.xR, seam_c_xs, seam_c_xs, c_geom.mw)

    # Open lip tiles (Q2 & Q3): split cleanly at C_open's upper & lower opening rims!
    open_up_xs = np.interp(xs_c, o_geom.x_o, o_geom.y_up_o)
    open_lo_xs = np.interp(xs_c, o_geom.x_o, o_geom.y_lo_o)

    # Transfer exact IDLE outer lip color (signed standard CIE Lab) from `c_hi` -> `o_hi`
    o_hi_up, o_hi_lo, is_cel_lineart = _match_open_lips_to_idle_color(
        c_hi, o_hi, fa_hi, xs_c, yy, y0, scale, seam_c_xs, open_up_xs, open_lo_xs, c_geom, o_geom
    )
    # On 2D cel-shaded anime mouths (`is_cel_lineart`), keep razor-sharp ink rims instead of soft oil-lip feathering;
    # on oil-painted 3D lips (`r1999_*`), keep soft sub-pixel rim feathering + outward flesh inset.
    if is_cel_lineart:
        f_up, r_up, f_lo, r_lo = 0.28, 0.10, 0.32, 0.20
    else:
        f_up, r_up, f_lo, r_lo = 0.65, 0.55, 0.70, 1.10
    t_ou, _ = _make_lip_pair(
        o_hi_up, o_geom.xL_o, o_geom.xR_o, open_up_xs, open_lo_xs, o_geom.mw_o,
        inner_feather_up_px=f_up, rim_inset_up_px=r_up,
    )
    _, t_ol = _make_lip_pair(
        o_hi_lo, o_geom.xL_o, o_geom.xR_o, open_up_xs, open_lo_xs, o_geom.mw_o,
        inner_feather_lo_px=f_lo, rim_inset_lo_px=r_lo,
    )

    # Oral painted interior tile (Q4): exact 1:1 artist-painted pixels inside [open_up_xs, open_lo_xs]
    # with generous outward edge replication so WebGL bilinear sampling NEVER pulls cheek skin into the cavity!
    oral_rgb = o_hi.copy()
    up_r_o = (open_up_xs - y0) * scale - 0.5
    lo_r_o = (open_lo_xs - y0) * scale - 0.5
    xL_hi = int(np.clip(round((o_geom.xL_o - x0) * scale), 1, T - 2))
    xR_hi = int(np.clip(round((o_geom.xR_o - x0) * scale), xL_hi + 1, T - 2))

    # Replicate interior cavity colors vertically outward beyond upper & lower rims
    for col in range(xL_hi, xR_hi + 1):
        rt = int(np.clip(math.ceil(up_r_o[col] + 0.5), 0, T - 1))
        rb = int(np.clip(math.floor(lo_r_o[col] - 0.5), rt, T - 1))
        if rt > 0:
            oral_rgb[:rt, col, :] = oral_rgb[rt, col, :]
        if rb + 1 < T:
            oral_rgb[rb + 1 :, col, :] = oral_rgb[rb, col, :]
    # Replicate horizontally outward beyond corners
    if xL_hi > 0:
        oral_rgb[:, :xL_hi, :] = oral_rgb[:, xL_hi : xL_hi + 1, :]
    if xR_hi + 1 < T:
        oral_rgb[:, xR_hi + 1 :, :] = oral_rgb[:, xR_hi : xR_hi + 1, :]

    t_or = np.zeros((T, T, 4), dtype=np.uint8)
    t_or[:, :, :3] = np.clip(oral_rgb + 0.5, 0, 255).astype(np.uint8)
    t_or[:, :, 3] = 255

    atlas[0:T, 0:T] = t_cu
    atlas[0:T, T : 2 * T] = t_cl
    atlas[0:T, 2 * T : 3 * T] = t_ou
    atlas[0:T, 3 * T : 4 * T] = t_ol
    atlas[T : 2 * T, 0:T] = t_or

    tiles = {
        "closed_upper": (0, 0, T, T),
        "closed_lower": (T, 0, 2 * T, T),
        "open_upper": (2 * T, 0, 3 * T, T),
        "open_lower": (3 * T, 0, 4 * T, T),
        "oral": (0, T, T, 2 * T),
    }
    return atlas, tiles, is_cel_lineart


def build_painted_morph_rig_geometry(
    c_geom: SeamGeometry,
    o_geom: OpenMouthGeometry,
    tiles: dict[str, tuple[int, int, int, int]],
    atlas_w: int = 2048,
    atlas_h: int = 1024,
) -> dict[str, Any]:
    """
    Build the exact co-registered optical-morphing mesh rig:
      - `closed_morph` (ArtMeshMouthClose, TOP): 2 disconnected sub-meshes (upper + lower C_closed) in 1 mesh
      - `open_upper`   (ArtMeshMouth):           100% real painted 3D upper lip from C_open
      - `open_lower`   (ArtMeshMouth2):          100% real painted 3D lower lip from C_open
      - `oral`         (ArtMeshMouth3, BOTTOM):  100% real painted oral cavity + painted upper teeth from C_open
    ALL outer lip meshes follow the EXACT SAME vertex coordinates at every pose -> ZERO ghosting & ZERO double line!
    """
    n_skirt = 4
    n_mouth = len(o_geom.t_grid)  # 25
    n_cols = n_mouth + 2 * n_skirt  # 33
    n_rows = 6
    ring_frac = np.array([0.0, 0.12, 0.28, 0.50, 0.74, 1.0], dtype=np.float32)
    ring_fall = np.array([1.0, 0.85, 0.64, 0.38, 0.15, 0.0], dtype=np.float32)

    mw_c = c_geom.mw
    mw_o = o_geom.mw_o
    skirt_w_c = 0.22 * mw_c
    skirt_w_o = 0.22 * mw_o

    def _make_col_x(xL: float, xR: float, sw: float) -> np.ndarray:
        l_sk = np.linspace(xL - sw, xL, n_skirt + 1, dtype=np.float32)[:-1]
        mid = np.linspace(xL, xR, n_mouth, dtype=np.float32)
        r_sk = np.linspace(xR, xR + sw, n_skirt + 1, dtype=np.float32)[1:]
        return np.concatenate([l_sk, mid, r_sk])

    col_x_c = _make_col_x(c_geom.xL, c_geom.xR, skirt_w_c)
    col_y_c = _seam_eval(c_geom, col_x_c)

    col_x_o = _make_col_x(o_geom.xL_o, o_geom.xR_o, skirt_w_o)
    col_yup_o = np.interp(col_x_o, o_geom.x_o, o_geom.y_up_o).astype(np.float32)
    col_ylo_o = np.interp(col_x_o, o_geom.x_o, o_geom.y_lo_o).astype(np.float32)

    up_peak_o = max(0.0, float(np.max(col_y_c - col_yup_o)))
    lo_peak_o = max(0.0, float(np.max(col_ylo_o - col_y_c)))
    chin_room = max(0.32 * mw_c, c_geom.chin_y - float(np.median(col_y_c)) - 3.0)
    up_h = max(0.38 * mw_c, up_peak_o + 0.28 * mw_c)
    lo_h = min(chin_room, max(0.46 * mw_c, lo_peak_o + 0.34 * mw_c))

    # Outer pinned boundary (r=5) stays at CLOSED canvas reference so outer skirt NEVER slides on face_skin!
    up_outer_x = col_x_c.copy()
    up_outer_y = col_y_c - up_h
    lo_outer_x = col_x_c.copy()
    lo_outer_y = col_y_c + lo_h

    def _flap_grid(seam_x: np.ndarray, seam_y: np.ndarray, outer_x: np.ndarray, outer_y: np.ndarray, is_upper: bool) -> np.ndarray:
        pts = np.zeros((n_rows, n_cols, 2), dtype=np.float32)
        # Keep seam safely inside outer boundary so all 5 rings keep healthy vertical thickness (zero folded quads!)
        min_gap = 6.0
        if is_upper:
            sy_safe = np.maximum(seam_y, outer_y + min_gap)
        else:
            sy_safe = np.minimum(seam_y, outer_y - min_gap)
        for r in range(n_rows):
            f = ring_frac[r]
            pts[r, :, 0] = seam_x * (1.0 - f) + outer_x * f
            pts[r, :, 1] = sy_safe * (1.0 - f) + outer_y * f
        # Guarantee strict horizontal & vertical monotonicity across every ring
        for r in range(n_rows):
            for c in range(1, n_cols):
                if pts[r, c, 0] < pts[r, c - 1, 0] + 0.5:
                    pts[r, c, 0] = pts[r, c - 1, 0] + 0.5
        for r in range(1, n_rows):
            if is_upper:
                pts[r, :, 1] = np.minimum(pts[r, :, 1], pts[r - 1, :, 1] - 0.5)
            else:
                pts[r, :, 1] = np.maximum(pts[r, :, 1], pts[r - 1, :, 1] + 0.5)
        return pts

    # Reference UV-anchor geometries:
    # - `closed_upper` / `closed_lower` UVs are anchored at C_closed's exact undistorted pose!
    # - `open_upper` / `open_lower` UVs are anchored at C_open's exact undistorted pose (at OpenY = 0.62)!
    cu_ref = _flap_grid(col_x_c, col_y_c, up_outer_x, up_outer_y, is_upper=True)
    cl_ref = _flap_grid(col_x_c, col_y_c, lo_outer_x, lo_outer_y, is_upper=False)
    ou_ref = _flap_grid(col_x_o, col_yup_o, up_outer_x, up_outer_y, is_upper=True)
    ol_ref = _flap_grid(col_x_o, col_ylo_o, lo_outer_x, lo_outer_y, is_upper=False)

    # Oral reference grid (25 x 7) anchored at C_open's EXACT undistorted [y_up_o .. y_lo_o] opening!
    n_orows = 7
    v_frac = np.linspace(0.0, 1.0, n_orows, dtype=np.float32)
    oral_ref = np.zeros((n_orows, n_mouth, 2), dtype=np.float32)
    for r in range(n_orows):
        vf = v_frac[r]
        oral_ref[r, :, 0] = o_geom.x_o
        oral_ref[r, :, 1] = o_geom.y_up_o * (1.0 - vf) + o_geom.y_lo_o * vf

    def crop_uv(pts_xy: np.ndarray, tile_rect: tuple[int, int, int, int]) -> np.ndarray:
        tx0, ty0, tx1, ty1 = tile_rect
        tw = float(tx1 - tx0)
        th = float(ty1 - ty0)
        u_l = np.clip((pts_xy[:, 0] - c_geom.x0) / float(c_geom.span), 0.002, 0.998)
        v_l = np.clip((pts_xy[:, 1] - c_geom.y0) / float(c_geom.span), 0.002, 0.998)
        return np.stack([(tx0 + u_l * tw) / float(atlas_w), (ty0 + v_l * th) / float(atlas_h)], axis=-1).astype(np.float32)

    cu_uv = crop_uv(cu_ref.reshape(-1, 2), tiles["closed_upper"])
    cl_uv = crop_uv(cl_ref.reshape(-1, 2), tiles["closed_lower"])
    ou_uv = crop_uv(ou_ref.reshape(-1, 2), tiles["open_upper"])
    ol_uv = crop_uv(ol_ref.reshape(-1, 2), tiles["open_lower"])
    oral_uv = crop_uv(oral_ref.reshape(-1, 2), tiles["oral"])

    # Reference open pose is OpenY = 0.62 (where C_open's painted lips & teeth render 1:1 UNDISTORTED!)
    OPEN_REF = 0.62
    in_mouth = (np.arange(n_cols) >= n_skirt) & (np.arange(n_cols) < n_skirt + n_mouth)
    col_t = np.clip((np.arange(n_cols, dtype=np.float32) - n_skirt) / max(n_mouth - 1, 1), 0.0, 1.0)
    sin_col = np.maximum(np.sin(np.pi * col_t), 0.0)
    # Power 1.22 keeps center arched and corners smoothly tapered (never a boxy trapezoid/rectangle!)
    arch = np.where(in_mouth, sin_col ** 1.22, 0.0).astype(np.float32)
    form_arch = np.where(in_mouth, sin_col ** 0.92, 0.0).astype(np.float32)
    sk_x_env = np.clip(1.0 - np.maximum(0.0, np.maximum(n_skirt - np.arange(n_cols), np.arange(n_cols) - (n_skirt + n_mouth - 1))) / float(n_skirt), 0.0, 1.0)
    sk_x_env = (sk_x_env * sk_x_env * (3.0 - 2.0 * sk_x_env)).astype(np.float32)
    cx_o = 0.5 * (o_geom.xL_o + o_geom.xR_o)

    def eval_morph_pose(
        open_y: float = 0.0,
        form: float = 0.0,
        a_v: float = 0.0,
        i_v: float = 0.0,
        u_v: float = 0.0,
        e_v: float = 0.0,
        o_v: float = 0.0,
        funnel: float = 0.0,
        pucker_widen: float = 0.0,
        mouth_x: float = 0.0,
        press_open: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate exact canvas positions `(up_pts, lo_pts, closed_combined_pts, oral_pts)` for any pose.
        - `closed_combined_pts` = concat(up_pts, lo_pts) -> 100% co-registered with `open_upper` & `open_lower`!
        - At rest (all 0.0), `up_pts == cu_ref` and `lo_pts == cl_ref` BIT-EXACTLY (0.000px closed error!).
        - At OpenY == OPEN_REF (0.62, neutral vowels/form), `up_pts == ou_ref`, `lo_pts == ol_ref`, `oral_pts == oral_ref`
          -> 1:1 UNDISTORTED v6.1 ARTIST-PAINTED OPEN MOUTH!
        """
        eff_open = float(np.clip(open_y + 0.08 * a_v + 0.03 * e_v + 0.04 * o_v - 0.05 * i_v + 0.08 * max(press_open, 0.0), 0.0, 1.20))

        # Smooth geometric morph progress s_w (width/corners) & s_h (vertical opening) from C_closed (0) -> C_open (OPEN_REF)
        u_prog = eff_open / OPEN_REF
        if u_prog <= 1.0:
            # Smooth natural curve from closed -> painted open (no sudden shrink jump at 0.08!)
            s_w = float(u_prog * u_prog * (3.0 - 2.0 * u_prog))  # smoothstep: gentle width contraction at onset!
            s_h = float(u_prog ** 0.96) if u_prog > 0.0 else 0.0
            extra_open = 0.0
        else:
            s_w = 1.0
            s_h = 1.0
            extra_open = float(u_prog - 1.0)

        # Base morphed seam from C_closed -> C_open
        seam_x = col_x_c * (1.0 - s_w) + col_x_o * s_w
        seam_yup = col_y_c * (1.0 - s_h) + col_yup_o * s_h
        seam_ylo = col_y_c * (1.0 - s_h) + col_ylo_o * s_h

        # Extra vertical opening beyond OPEN_REF (0.62 -> 1.00): upper lifts slightly, lower drops gracefully
        # scaled to remaining chin cushion so deep anime mouths never hit the lower boundary
        if extra_open > 0.0:
            rem_lo = max(6.0, lo_h - lo_peak_o - 8.0)
            drop_extra = min(0.18 * mw_o, rem_lo * 0.78) * extra_open
            seam_yup = seam_yup - (0.040 * mw_o * extra_open) * arch
            seam_ylo = seam_ylo + drop_extra * arch

        # Vowels & Form expressive modulation: natural A / I / U / E / O silhouettes without cartoonish fish-dot pinching
        sx = (
            1.0
            + 0.070 * form
            + 0.120 * i_v
            + 0.055 * e_v
            - 0.240 * u_v
            - 0.200 * o_v
            - 0.100 * funnel
            + 0.090 * pucker_widen
        )
        sx = float(np.clip(sx, 0.64, 1.22))

        # Horizontal vowel scale & MouthX shift (tapered smoothly on skirt)
        cur_cx = 0.5 * (seam_x[n_skirt] + seam_x[n_skirt + n_mouth - 1])
        seam_x = seam_x + ((sx - 1.0) * (seam_x - cur_cx) + 0.08 * mw_c * mouth_x) * sk_x_env

        # Gentle vertical oval rounding on O/U and crisp narrow I
        ov_shape = float(np.clip(o_v * 0.85 + u_v * 0.70 + funnel * 0.40, 0.0, 1.0))
        if ov_shape > 0.0 and eff_open > 0.04:
            ov_gate = min(eff_open / 0.35, 1.0)
            ov_arch = np.where(in_mouth, sin_col ** 1.50, 0.0).astype(np.float32)
            corner_pinch = np.where(in_mouth, (1.0 - sin_col ** 0.90) * sin_col, 0.0).astype(np.float32)
            seam_yup = seam_yup - (0.020 * mw_o * ov_shape * ov_gate) * ov_arch + (0.018 * mw_o * ov_shape * ov_gate) * corner_pinch
            seam_ylo = seam_ylo + (0.062 * mw_o * ov_shape * ov_gate) * ov_arch - (0.022 * mw_o * ov_shape * ov_gate) * corner_pinch
        if i_v > 0.0 and eff_open > 0.05:
            i_gate = min(eff_open / 0.40, 1.0)
            i_arch = np.where(in_mouth, sin_col ** 1.05, 0.0).astype(np.float32)
            seam_ylo = seam_ylo - (0.048 * mw_o * i_v * i_gate) * i_arch

        # Smile / frown corner lift (moves BOTH upper & lower identically -> corners NEVER split!)
        if abs(form) > 1e-4:
            dy_form = (-0.055 * mw_c * form * (1.0 - form_arch) * np.where(in_mouth, 1.0, sk_x_env)) + (0.020 * mw_c * form * form_arch)
            seam_yup = seam_yup + dy_form
            seam_ylo = seam_ylo + dy_form

        # Guarantee non-negative gap
        seam_ylo = np.maximum(seam_ylo, seam_yup)

        up_grid = _flap_grid(seam_x, seam_yup, up_outer_x, up_outer_y, is_upper=True)
        lo_grid = _flap_grid(seam_x, seam_ylo, lo_outer_x, lo_outer_y, is_upper=False)

        # Oral mesh (25 x 7): sits behind opaque flaps!
        # Keep painted upper teeth UNSQUASHED near upper lip! When eff_open < OPEN_REF, let the lower flaps act like
        # a curtain revealing the natural-scale painted oral interior rather than squashing teeth into a 2px sliver!
        ux_m = up_grid[0, n_skirt : n_skirt + n_mouth, 0]
        uy_m = up_grid[0, n_skirt : n_skirt + n_mouth, 1]
        lx_m = lo_grid[0, n_skirt : n_skirt + n_mouth, 0]
        ly_m = lo_grid[0, n_skirt : n_skirt + n_mouth, 1]

        # At OpenY=0, collapse strictly to seam (plus oral opacity=0 at OpenY=0 -> 0 visible px);
        # once open > 0.01, tuck generously behind both inner lip edges so soft inner-rim feathering NEVER exposes background!
        tuck = float(np.clip(eff_open / 0.05, 0.0, 1.0)) * 1.65
        m_arch = np.maximum(np.sin(np.pi * o_geom.t_grid), 0.0) ** 0.45
        o_x = 0.5 * (ux_m + lx_m)
        o_top = uy_m - tuck * m_arch
        # Natural un-squashed cavity bottom (clamped so it stays well inside lower_flap's opaque area!)
        nat_h = np.maximum(o_geom.y_lo_o - o_geom.y_up_o, 1.0)
        # Blend gently from 55% natural height at tiny opening -> 100% natural height at OPEN_REF -> follows jaw above OPEN_REF
        curtain_h = nat_h * (0.55 + 0.45 * min(u_prog, 1.0))
        max_safe_bot = ly_m + 0.22 * lo_h * m_arch
        o_bot_raw = np.maximum(ly_m + tuck * m_arch, np.minimum(uy_m + curtain_h, max_safe_bot))
        o_bot = o_top if eff_open <= 1e-4 else np.maximum(o_bot_raw, o_top + 0.5)

        oral_grid = np.zeros((n_orows, n_mouth, 2), dtype=np.float32)
        for r in range(n_orows):
            vf = v_frac[r]
            oral_grid[r, :, 0] = o_x
            oral_grid[r, :, 1] = o_top * (1.0 - vf) + o_bot * vf

        up_flat = up_grid.reshape(-1, 2)
        lo_flat = lo_grid.reshape(-1, 2)
        closed_comb = np.concatenate([up_flat, lo_flat], axis=0)
        return up_flat, lo_flat, closed_comb, oral_grid.reshape(-1, 2)

    up_tris = _build_grid_tris(n_cols, n_rows, flip_winding=True)
    lo_tris = _build_grid_tris(n_cols, n_rows, flip_winding=False)
    n_flap_v = n_cols * n_rows
    closed_tris = np.concatenate([up_tris, (lo_tris.astype(np.uint32) + n_flap_v).astype(np.uint16)])
    closed_uv = np.concatenate([cu_uv, cl_uv], axis=0)
    oral_tris = _build_grid_tris(n_mouth, n_orows, flip_winding=False)

    rest_up, rest_lo, rest_closed, rest_oral = eval_morph_pose()

    return dict(
        eval_pose=eval_morph_pose,
        open_upper=dict(rest=rest_up, uv=ou_uv, tris=up_tris),
        open_lower=dict(rest=rest_lo, uv=ol_uv, tris=lo_tris),
        closed_morph=dict(rest=rest_closed, uv=closed_uv, tris=closed_tris),
        oral=dict(rest=rest_oral, uv=oral_uv, tris=oral_tris),
    )


def inject_painted_morph_p2lrt(
    in_p2lrt: Path,
    out_p2lrt: Path,
    orig_path: Path,
    psd_path: Path,
    open_mouth_path: Path,
    seethrough_head_dir: Path | None = None,
    seethrough_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Replaces the 4 existing mouth meshes in-place inside a PSD2Live `.p2lrt` v2 rig with
    `PaintedMorph` (v6.1 real artist-painted 3D open mouth + co-registered optical morph from original closed mouth):
      - `ArtMeshMouth3` (base+0):  100% real painted oral cavity + painted upper teeth from `open_mouth_path`
      - `ArtMeshMouth2` (base+10): 100% real painted 3D lower lip from `open_mouth_path`
      - `ArtMeshMouth`  (base+20): 100% real painted 3D upper lip from `open_mouth_path`
      - `ArtMeshMouthClose` (base+30, TOP): exact original closed mouth (dual split flap) co-registered
        vertex-for-vertex with `open_upper` & `open_lower`, smoothly morphing & dissolving 1.0 -> 0.0 over 0.00..0.34!
    """
    pf = load_p2lrt(in_p2lrt)
    orig_rgb, face_rgb, face_alpha, mouth_hint = load_native_mouth_sources(
        orig_path, psd_path, seethrough_head_dir, seethrough_dir
    )
    c_geom = detect_lip_seam(orig_rgb, face_rgb, face_alpha, mouth_hint)
    o_geom = _extract_aligned_open_mouth(orig_rgb, face_rgb, face_alpha, open_mouth_path, c_geom)
    atlas, tiles, is_cel_lineart = build_painted_morph_atlas(orig_rgb, face_rgb, face_alpha, c_geom, o_geom)
    rig = build_painted_morph_rig_geometry(c_geom, o_geom, tiles, atlas.shape[1], atlas.shape[0])

    idx_close = pf.mesh_index("ArtMeshMouthClose")
    idx_upper = pf.mesh_index("ArtMeshMouth")
    idx_lower = pf.mesh_index("ArtMeshMouth2")
    idx_oral = pf.mesh_index("ArtMeshMouth3")

    tex_page = append_png_texture(pf, atlas, reuse_for_meshes=[idx_close, idx_upper, idx_lower, idx_oral])

    parent_defm = pf.meshes[idx_upper].parent
    assert pf.meshes[idx_lower].parent == parent_defm
    assert pf.meshes[idx_oral].parent == parent_defm
    assert pf.meshes[idx_close].parent == parent_defm

    def to_local(canvas_xy: np.ndarray) -> np.ndarray:
        return canvas_to_deformer_rest(pf, parent_defm, canvas_xy)

    rest_local = {
        "open_upper": to_local(rig["open_upper"]["rest"]),
        "open_lower": to_local(rig["open_lower"]["rest"]),
        "closed_morph": to_local(rig["closed_morph"]["rest"]),
        "oral": to_local(rig["oral"]["rest"]),
    }
    max_rt_err = float(
        np.max(np.abs(deformer_to_canvas_rest(pf, parent_defm, rest_local["open_upper"]) - rig["open_upper"]["rest"]))
    )

    p_open = pf.param_index["ParamMouthOpenY"]
    p_form = pf.param_index["ParamMouthForm"]
    # Dense onset keys resolve smoothstep width contraction & optical crossfade cleanly!
    open_keys = (0.0, 0.05, 0.12, 0.24, 0.42, 0.62, 1.0)
    form_keys = (-1.0, 0.0, 1.0)

    eval_pose = rig["eval_pose"]
    grid_cells: dict[str, list[Any]] = {k: [] for k in rest_local}
    tri_ok_all = True
    min_tri_area = 1e9

    for io_k, ov in enumerate(open_keys):
        for if_k, fv in enumerate(form_keys):
            up_c, lo_c, cl_c, or_c = eval_pose(open_y=ov, form=fv)
            for kn, pts_c in (("open_upper", up_c), ("open_lower", lo_c)):
                ok, ma = _check_positive_areas(pts_c, rig[kn]["tris"])
                tri_ok_all = tri_ok_all and ok
                min_tri_area = min(min_tri_area, ma)
            for kn, pts_c in (("open_upper", up_c), ("open_lower", lo_c), ("closed_morph", cl_c), ("oral", or_c)):
                if ov == 0.0 and fv == 0.0:
                    delta = np.zeros_like(rest_local[kn], dtype="<f4")
                else:
                    delta = (to_local(pts_c) - rest_local[kn]).astype("<f4")
                grid_cells[kn].append(([io_k, if_k], make_f32_arr(delta)))

    grid_axes = [(p_open, open_keys), (p_form, form_keys)]

    # Smooth optical-morph opacity & AO channels on ParamMouthOpenY:
    # - On 2D cel-lineart mouths (`is_cel_lineart`), hand off crisply over 0.025..0.17 to avoid double-lip ghosting
    #   and muddy grey crevice darkening during narrow speaking frames.
    # - On oil-painted 3D lips (`r1999_*`), keep gentle 0.04..0.38 optical dissolve.
    if is_cel_lineart:
        cl_op_keys = (0.0, 0.025, 0.06, 0.11, 0.17, 1.0)
        cl_op_vals = (1.0, 1.00, 0.62, 0.22, 0.00, 0.00)
        or_mul_keys = (0.0, 0.05, 0.11, 0.18, 1.0)
        or_mul_vals = (
            (0.56, 0.52, 0.54),
            (0.76, 0.73, 0.75),
            (0.94, 0.93, 0.94),
            (1.00, 1.00, 1.00),
            (1.00, 1.00, 1.00),
        )
    else:
        cl_op_keys = (0.0, 0.04, 0.10, 0.18, 0.28, 0.38, 1.0)
        cl_op_vals = (1.0, 1.00, 0.80, 0.44, 0.14, 0.00, 0.00)
        or_mul_keys = (0.0, 0.08, 0.16, 0.28, 1.0)
        or_mul_vals = (
            (0.36, 0.33, 0.34),
            (0.50, 0.47, 0.49),
            (0.76, 0.73, 0.75),
            (1.00, 1.00, 1.00),
            (1.00, 1.00, 1.00),
        )
    closed_channels = [
        (1, 0, ([(p_open, cl_op_keys)], [([i], float(v)) for i, v in enumerate(cl_op_vals)]))
    ]

    op_lip_keys = (0.0, 0.025 if is_cel_lineart else 0.04, 1.0)
    op_lip_vals = (0.0, 1.0, 1.0)
    open_lip_channels = [
        (1, 0, ([(p_open, op_lip_keys)], [([i], float(v)) for i, v in enumerate(op_lip_vals)]))
    ]

    or_op_keys = (0.0, 0.020 if is_cel_lineart else 0.025, 1.0)
    or_op_vals = (0.0, 1.0, 1.0)
    oral_channels = [
        (1, 0, ([(p_open, or_op_keys)], [([i], float(v)) for i, v in enumerate(or_op_vals)])),
        (2, 1, ([(p_open, or_mul_keys)], [([i], c) for i, c in enumerate(or_mul_vals)])),
    ]

    base_do = min(pf.meshes[idx_oral].draw_order, pf.meshes[idx_lower].draw_order, pf.meshes[idx_upper].draw_order)
    # (mesh_idx, drawOrder, channels, static_op, bs_op_neutral, bs_mul_neutral)
    slot_meta = {
        "oral": (idx_oral, base_do + 0.0, oral_channels, 1.0, 0.0, or_mul_vals[0]),
        "open_lower": (idx_lower, base_do + 10.0, open_lip_channels, 1.0, 0.0, (1.0, 1.0, 1.0)),
        "open_upper": (idx_upper, base_do + 20.0, open_lip_channels, 1.0, 0.0, (1.0, 1.0, 1.0)),
        "closed_morph": (idx_close, base_do + 30.0, closed_channels, 1.0, 1.0, (1.0, 1.0, 1.0)),
    }

    bs_specs = [
        ("ParamA", (0.0, 1.0), 0, lambda v: dict(a_v=v)),
        ("ParamI", (0.0, 1.0), 0, lambda v: dict(i_v=v)),
        ("ParamU", (0.0, 1.0), 0, lambda v: dict(u_v=v)),
        ("ParamE", (0.0, 1.0), 0, lambda v: dict(e_v=v)),
        ("ParamO", (0.0, 1.0), 0, lambda v: dict(o_v=v)),
        ("ParamMouthFunnel", (0.0, 1.0), 0, lambda v: dict(funnel=v)),
        ("ParamMouthPuckerWiden", (-1.0, 0.0, 1.0), 1, lambda v: dict(pucker_widen=v)),
        ("ParamMouthX", (-1.0, 0.0, 1.0), 1, lambda v: dict(mouth_x=v)),
        ("ParamMouthPressLipOpen", (-1.0, 0.0, 1.0), 1, lambda v: dict(press_open=v)),
    ]

    # Evaluate additive vowel/shape blendshapes strictly as pure deltas around OPEN_REF (0.62),
    # NEVER around open_y=0.0 (where oral jumps from 0 -> 0.55*nat_h and would stack onto ParamMouthOpenY!)
    base_up_o, base_lo_o, base_cl_o, base_or_o = eval_pose(open_y=0.62)
    base_open_local = {
        "open_upper": to_local(base_up_o),
        "open_lower": to_local(base_lo_o),
        "closed_morph": to_local(base_cl_o),
        "oral": to_local(base_or_o),
    }

    mesh_bindings: dict[str, list[Any]] = {k: [] for k in rest_local}
    for pname, keys, neutral_idx, kw_fn in bs_specs:
        if pname not in pf.param_index:
            continue
        pidx = pf.param_index[pname]
        per_mesh_vals: dict[str, list[Any]] = {k: [] for k in rest_local}
        for ki, kv in enumerate(keys):
            if ki == neutral_idx:
                for kn in per_mesh_vals:
                    per_mesh_vals[kn].append(None)
            else:
                up_c, lo_c, cl_c, or_c = eval_pose(open_y=0.62, **kw_fn(kv))
                for kn, pts_c in (("open_upper", up_c), ("open_lower", lo_c), ("closed_morph", cl_c), ("oral", or_c)):
                    delta = (to_local(pts_c) - base_open_local[kn]).astype("<f4")
                    _mi, do_t, _ch, _sop, bs_op, bs_mul = slot_meta[kn]
                    per_mesh_vals[kn].append((make_f32_arr(delta), float(do_t), float(bs_op), bs_mul, (0.0, 0.0, 0.0)))
        for kn in mesh_bindings:
            mesh_bindings[kn].append((pidx, keys, neutral_idx, per_mesh_vals[kn], []))

    for kn, (m_idx, do_val, chs, op_val, _bop, _bmul) in slot_meta.items():
        m = pf.meshes[m_idx]
        m.blend = 0
        m.alpha_blend = 0
        m.masks = []
        m.flags = 4 | 8
        m.texture_page = tex_page
        m.positions = make_f32_arr(rest_local[kn])
        m.uvs = make_f32_arr(rig[kn]["uv"])
        m.indices = make_u16_arr(rig[kn]["tris"])
        m.grid = (grid_axes, grid_cells[kn])
        m.channels = chs
        m.draw_order = float(do_val)
        m.opacity = float(op_val)
        m.multiply = (1.0, 1.0, 1.0)
        m.screen = (0.0, 0.0, 0.0)
        m.bindings = mesh_bindings[kn]

    out_p2lrt.parent.mkdir(parents=True, exist_ok=True)
    save_p2lrt(pf, out_p2lrt)
    return dict(
        closed_mw=round(c_geom.mw, 1),
        open_mw=round(o_geom.mw_o, 1),
        open_oh=round(o_geom.oh_o, 1),
        is_cel_lineart=bool(is_cel_lineart),
        max_rt_err_px=round(max_rt_err, 5),
        tri_ok_all=tri_ok_all,
        min_tri_area=round(min_tri_area, 4),
        tex_page=tex_page,
    )
