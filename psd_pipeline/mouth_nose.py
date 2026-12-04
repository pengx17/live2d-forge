from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from .edge_pigment import clean_fringe_bleed


def build_seamless_nose(orig: np.ndarray, face: np.ndarray, nose_raw: np.ndarray) -> np.ndarray:
    """
    Replace See-through's visible diamond-ring nose sticker with seamless original nose pixels.
    Only pixels inside `nose_raw` where `orig` differs from `face` (nose shadow, nostril line, bridge highlight)
    get alpha, smoothly feathered to 0 at the patch boundary -> ZERO grey diamond border!
    """
    h, w = orig.shape[:2]
    m = nose_raw[:, :, 3] > 20
    if not np.any(m):
        return np.zeros((h, w, 4), dtype=np.uint8)

    # Erode nose mask slightly so we stay strictly inside the grey border ring See-through drew
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = cv2.erode(m.astype(np.uint8) * 255, kernel, iterations=1)
    if inner.sum() < 40:
        inner = m.astype(np.uint8) * 255
    soft_env = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (9, 9), 2.5)

    # Compute pixel difference between original portrait and clean face skin
    diff = np.linalg.norm(orig[:, :, :3].astype(np.float32) - face[:, :, :3].astype(np.float32), axis=-1)
    # Smoothly ramp alpha from 0 (at diff <= 4) to 1 (at diff >= 22)
    diff_alpha = np.clip((diff - 3.5) / 16.0, 0.0, 1.0)
    diff_alpha = cv2.GaussianBlur(diff_alpha, (3, 3), 0.7)
    alpha = np.clip(soft_env * diff_alpha * 1.35, 0.0, 1.0)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = orig[:, :, :3]
    out[:, :, 3] = (alpha * 255.0).astype(np.uint8)
    out[out[:, :, 3] < 4] = 0
    return out




def build_painted_mouth_layers(
    orig: np.ndarray,
    face: np.ndarray,
    mouth_raw: np.ndarray,
    open_img: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Extract a 100% artist-painted, style-matched layered mouth stack directly from an aligned
    open-mouth portrait edit (`open_img`), with ZERO procedural PIL.ImageDraw vector polygons:
      - `閉口`: 1:1 original artist closed mouth from `orig` vs `face` (guarantees 100% original persona at Open=0).
      - `口腔`: Exact artist-painted open oral interior (including real painted teeth, tongue, inner crease & shading!).
      - `上唇`: Exact artist-painted upper lip flesh + soft face-harmonized skin ring cut cleanly above `口腔`.
      - `下唇`: Exact artist-painted lower lip flesh + specular gloss + soft face-harmonized skin ring cut cleanly below `口腔`.
    """
    h, w = orig.shape[:2]
    # Restrict strictly inside face interior (eroded 6px from chin/jawline contour so neither chin line nor 1x off-face dust can hijack mouth bbox!)
    face_in = cv2.erode((face[:, :, 3] > 200).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
    m = (mouth_raw[:, :, 3] > 20) & face_in
    if not np.any(m):
        m = mouth_raw[:, :, 3] > 20
    if not np.any(m):
        return {}

    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return {}
    best_cc = 1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA]))
    m_main = (lbl_cc == best_cc).astype(np.uint8) * 255
    iys, ixs = np.where(m_main > 128)
    mx0, mx1 = int(ixs.min()), int(ixs.max())
    my0, my1 = int(iys.min()), int(iys.max())
    mcx = 0.5 * (mx0 + mx1)
    mcy = 0.5 * (my0 + my1)

    orig_f = orig[:, :, :3].astype(np.float32)
    face_f = face[:, :, :3].astype(np.float32)
    open_f = open_img[:, :, :3].astype(np.float32)
    orig_lum = orig_f.mean(axis=-1)
    face_lum = face_f.mean(axis=-1)
    open_lum = open_f.mean(axis=-1)
    dark_diff_c = np.clip(face_lum - orig_lum, 0.0, 255.0)
    lip_chroma_c = np.clip((orig_f[:, :, 0] - orig_f[:, :, 1]) - (face_f[:, :, 0] - face_f[:, :, 1]), 0.0, 255.0)

    # Restrict strictly inside face interior (eroded 6px from chin/jawline contour so chin line never contaminates!)
    face_in = cv2.erode((face[:, :, 3] > 200).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128

    # 1. Exact 1:1 original closed mouth (`閉口`) — expand envelope cleanly around tight 2.1x `mouth_raw`
    #    and gate strictly on DARKER/ROSY lip pigment (NEVER brighter chin highlights or paper grain!)
    env_closed = np.zeros((h, w), dtype=np.uint8)
    env_closed[max(0, my0 - 5) : min(h, my1 + 14), max(0, mx0 - 6) : min(w, mx1 + 7)] = 255
    env_closed &= (face_in.astype(np.uint8) * 255)
    soft_env = cv2.GaussianBlur(env_closed.astype(np.float32) / 255.0, (9, 9), 2.5)
    ring_c = (env_closed > 128) & (dark_diff_c < 10.0) & (lip_chroma_c < 9.0)
    skin_delta_c = np.clip(np.median(face_f[ring_c] - orig_f[ring_c], axis=0), -12.0, 12.0) if ring_c.sum() >= 30 else np.zeros(3, dtype=np.float32)
    orig_c_aligned = np.clip(orig_f + skin_delta_c[None, None, :], 0.0, 255.0)
    aligned_dark_c = np.clip(face_lum - orig_c_aligned.mean(axis=-1), 0.0, 255.0)
    aligned_chroma_c = np.clip((orig_c_aligned[:, :, 0] - orig_c_aligned[:, :, 1]) - (face_f[:, :, 0] - face_f[:, :, 1]), 0.0, 255.0)
    closed_sig = np.maximum(aligned_dark_c * 1.45, aligned_chroma_c * 1.75)
    closed_a = np.clip((closed_sig - 7.5) / 11.5, 0.0, 1.0)
    closed_a = cv2.GaussianBlur(closed_a, (3, 3), 0.55)
    closed_a = np.clip(soft_env * closed_a * 1.35, 0.0, 1.0)
    # Strip tiny isolated <6px paper-grain specks AND any disconnected upper blob above the mouth (e.g. nose-tip shadow)
    ca_u8 = (closed_a > 0.06).astype(np.uint8)
    n_ca, ca_lbl, ca_st, ca_cent = cv2.connectedComponentsWithStats(ca_u8, connectivity=8)
    for k in range(1, n_ca):
        area_k = int(ca_st[k, cv2.CC_STAT_AREA])
        bot_k = int(ca_st[k, cv2.CC_STAT_TOP]) + int(ca_st[k, cv2.CC_STAT_HEIGHT])
        if area_k < 6 or (bot_k < my0 + 2 and float(ca_cent[k][1]) < mcy - 5.0):
            closed_a[ca_lbl == k] = 0.0
    closed_mouth = np.zeros((h, w, 4), dtype=np.uint8)
    closed_mouth[:, :, :3] = orig[:, :, :3]
    closed_mouth[:, :, 3] = (closed_a * 255.0).astype(np.uint8)
    closed_mouth[closed_mouth[:, :, 3] < 4] = 0

    # 2. Define mouth search ROI around `mouth_raw` (generous downward room for open jaw/lower lip, staying strictly above chin edge!)
    roi_x0 = max(0, int(mcx - max((mx1 - mx0) * 0.95, 58)))
    roi_x1 = min(w, int(mcx + max((mx1 - mx0) * 0.95, 58)))
    roi_y0 = max(0, int(mcy - 34))
    roi_y1 = min(h, int(mcy + 56))
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[roi_y0:roi_y1, roi_x0:roi_x1] = True
    roi_mask &= face_in

    # Smooth local 2D skin alignment between `open_f` and FINAL restored `face_f` (ZERO rectangular box when open!)
    open_vs_orig = np.linalg.norm(open_f - orig_f, axis=-1)
    skin_ring = roi_mask & (open_vs_orig < 14.0) & (closed_sig < 12.0)
    if skin_ring.sum() >= 50:
        skin_delta = np.clip(np.median(face_f[skin_ring] - open_f[skin_ring], axis=0), -18.0, 18.0)
        sr_f = skin_ring.astype(np.float32)
        sr_den = np.maximum(cv2.GaussianBlur(sr_f, (29, 29), 8.0), 1e-3)
        local_delta_o = np.zeros((h, w, 3), dtype=np.float32)
        for c in range(3):
            num_c = cv2.GaussianBlur((face_f[:, :, c] - open_f[:, :, c]) * sr_f, (29, 29), 8.0)
            local_delta_o[:, :, c] = np.clip(num_c / sr_den, -18.0, 18.0)
    else:
        skin_delta = np.zeros(3, dtype=np.float32)
        local_delta_o = np.zeros((h, w, 3), dtype=np.float32)

    # Local skin luminance baseline for cavity segmentation
    skin_lum_med = float(np.median(open_lum[skin_ring])) if skin_ring.sum() >= 30 else 225.0

    # 3. Segment exact artist-painted oral opening (`cav_mask`) from `open_f`!
    # The painted dark inner lip line + oral interior is significantly darker than cheek skin (`skin_lum_med - open_lum > 46`).
    # Closing (5x5) bridges any bright upper-teeth highlights touching the inner upper-lip rim before hole-filling!
    dark_oral = roi_mask & ((skin_lum_med - open_lum) > 46.0)
    dark_closed = cv2.morphologyEx(dark_oral.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
    cav_filled = ndimage.binary_fill_holes(dark_closed)
    # Shave off thin hanging lower-lip cast-shadow nubs & corner whiskers
    cav_filled = cv2.morphologyEx(cav_filled.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
    n_c, lbl_c, st_c, cen_c = cv2.connectedComponentsWithStats(cav_filled.astype(np.uint8), connectivity=8)
    if n_c <= 1:
        raise ValueError("Painted open-mouth cavity not detected in open_mouth_png (refusing silent fallback to synthetic mouth)")
    best_c = 1
    best_score = -1.0
    for lbl in range(1, n_c):
        area = float(st_c[lbl, cv2.CC_STAT_AREA])
        dist = float(np.hypot(cen_c[lbl][0] - mcx, cen_c[lbl][1] - (mcy + 4.0)))
        sc = area / (1.0 + (dist / 18.0) ** 2)
        if sc > best_score:
            best_score = sc
            best_c = lbl
    cav_core = (lbl_c == best_c)
    if int(cav_core.sum()) < 80:
        raise ValueError("Painted open-mouth cavity not detected in open_mouth_png (refusing silent fallback to synthetic mouth)")

    cys, cxs = np.where(cav_core)
    raw_x0, raw_x1 = int(cxs.min()), int(cxs.max())
    y_top_raw = np.full(w, np.nan, dtype=np.float32)
    y_bot_raw = np.full(w, np.nan, dtype=np.float32)
    col_h = np.zeros(w, dtype=np.float32)
    for x in range(raw_x0, raw_x1 + 1):
        col = np.where(cav_core[:, x])[0]
        if len(col) > 0:
            y_top_raw[x] = float(col.min())
            y_bot_raw[x] = float(col.max())
            col_h[x] = float(col.max() - col.min())

    # Trim thin horizontal dark smile-corner tails (< 28% peak height) so `ox_left..ox_right` spans ONLY the true rounded
    # oral opening (eliminates protruding flat dark corner hooks that buckle into wavy `~^~` waves under ParamO/U/Form!).
    valid_x = np.where(~np.isnan(y_top_raw))[0]
    h_peak = float(np.percentile(col_h[valid_x], 90)) if len(valid_x) > 0 else 14.0
    h_thr = max(3.5, h_peak * 0.28)
    thick_x = np.where(col_h >= h_thr)[0]
    if len(thick_x) >= 12:
        segs_t = np.split(thick_x, np.where(np.diff(thick_x) > 2)[0] + 1)
        best_seg_t = max(segs_t, key=len)
        ox_left = max(raw_x0, int(best_seg_t[0]) - 2)
        ox_right = min(raw_x1, int(best_seg_t[-1]) + 2)
    else:
        ox_left, ox_right = raw_x0, raw_x1
    ow = max(ox_right - ox_left, 20)

    xs_span = np.arange(ox_left, ox_right + 1, dtype=np.float32)
    y_top_s0 = ndimage.gaussian_filter1d(np.interp(xs_span, valid_x, y_top_raw[valid_x]), sigma=max(1.8, ow * 0.055))
    y_bot_s0 = ndimage.gaussian_filter1d(np.interp(xs_span, valid_x, y_bot_raw[valid_x]), sigma=max(1.8, ow * 0.055))

    # Enforce graceful convex-arch upper lip (`⌒`, NEVER concave smirk dip) and smooth rounded lower cup (`◡`, NEVER pointy V shadow spike!)
    # This matches real Reverse:1999 & arcanist mouth geometry so ParamO/ParamU/Funnel ALWAYS round cleanly into a dainty 'o'!
    u_span = np.linspace(-1.0, 1.0, len(xs_span), dtype=np.float32)
    y_mid_l = 0.5 * float(y_top_s0[0] + y_bot_s0[0])
    y_mid_r = 0.5 * float(y_top_s0[-1] + y_bot_s0[-1])
    y_chord = 0.5 * (1.0 - u_span) * y_mid_l + 0.5 * (1.0 + u_span) * y_mid_r

    h_up_obs = float(np.percentile(np.maximum(0.0, y_chord - y_top_s0), 82))
    h_dn_obs = float(np.percentile(np.maximum(0.0, y_bot_s0 - y_chord), 78))
    h_dn = max(5.5, h_dn_obs)
    h_up = float(np.clip(max(3.5, h_up_obs), 0.30 * h_dn, 0.58 * h_dn))
    dom_u = np.clip(1.0 - u_span * u_span, 0.0, 1.0)
    arch_up = y_chord - h_up * np.power(dom_u, 0.72)
    arch_dn = y_chord + h_dn * np.power(dom_u, 0.78)

    y_top_blend = 0.40 * y_top_s0 + 0.60 * arch_up
    # Guarantee upper edge stays cleanly convex (never dips concave below 65% of the arch in the middle)
    y_top_span = np.minimum(y_top_blend, y_chord - 0.65 * h_up * np.power(dom_u, 0.74))
    # Guarantee lower edge stays cleanly rounded (clips pointy V cast-shadow spikes below smooth cup)
    y_bot_span = np.minimum(0.45 * y_bot_s0 + 0.55 * arch_dn, arch_dn + 1.2)
    y_top_span = ndimage.gaussian_filter1d(y_top_span, sigma=1.1)
    y_bot_span = ndimage.gaussian_filter1d(y_bot_span, sigma=1.1)
    y_top_span[0] = y_bot_span[0] = y_mid_l
    y_top_span[-1] = y_bot_span[-1] = y_mid_r

    y_top_full = np.full(w, y_mid_l, dtype=np.float32)
    y_bot_full = np.full(w, y_mid_l, dtype=np.float32)
    y_top_full[ox_left : ox_right + 1] = y_top_span
    y_bot_full[ox_left : ox_right + 1] = y_bot_span
    y_top_full[ox_right + 1 :] = y_mid_r
    y_bot_full[ox_right + 1 :] = y_mid_r

    # 4. Build `口腔` strictly inside our smooth convex aperture (+1.4px soft bleed behind lips so ZERO gap!)
    yy_all = np.arange(h, dtype=np.float32)[:, None]
    xx_all = np.arange(w, dtype=np.float32)[None, :]
    in_x = (xx_all >= ox_left) & (xx_all <= ox_right)
    cav_clean = in_x & (yy_all >= y_top_full[None, :] - 0.3) & (yy_all <= y_bot_full[None, :] + 0.3)
    cav_bleed = cv2.dilate(cav_clean.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    cav_alpha = cv2.GaussianBlur(cav_bleed.astype(np.float32) / 255.0, (3, 3), 0.75)
    cav_alpha = np.clip(cav_alpha * 1.18, 0.0, 1.0)

    # Gentle Reverse:1999 watercolor oral tone floor: lift overly harsh dead-charcoal blacks inside `口腔`
    # toward muted warm rose-plum while preserving 100% of real painted teeth & tongue highlights!
    open_oral = open_f.copy()
    if int(cav_clean.sum()) >= 20:
        oral_lums = open_lum[cav_clean]
        p20_lum = float(np.percentile(oral_lums, 20))
        if p20_lum < 64.0 and skin_lum_med > 175.0:
            lift_target = np.array([96.0, 68.0, 70.0], dtype=np.float32)
            # Soft shadow lift concentrated only on pixels darker than luminance 82
            dark_w = np.clip((82.0 - open_lum) / 52.0, 0.0, 1.0) * 0.42
            open_oral = np.clip(open_f * (1.0 - dark_w[:, :, None]) + lift_target[None, None, :] * dark_w[:, :, None], 0.0, 255.0)
    oral = np.zeros((h, w, 4), dtype=np.uint8)
    oral[:, :, :3] = np.clip(open_oral, 0, 255).astype(np.uint8)
    oral[:, :, 3] = (cav_alpha * 255.0).astype(np.uint8)
    oral[oral[:, :, 3] < 4] = 0

    # 5. Build `上唇` & `下唇` directly from `open_img` (ZERO inverse warp! 100% genuine artist-painted lip flesh & gloss!)
    # Locally align `open_f` to FINAL restored `face_f`, blend bare outer skin 100% into `face_f`,
    # AND cleanly dissolve any protruding dark corner tails outside `[ox_left, ox_right]` into `face_f`!
    open_aligned = np.clip(open_f + local_delta_o, 0.0, 255.0)
    open_diff_face = np.linalg.norm(open_aligned - face_f, axis=-1)
    open_chroma = np.clip((open_aligned[:, :, 0] - open_aligned[:, :, 1]) - (face_f[:, :, 0] - face_f[:, :, 1]), 0.0, 255.0)
    lip_protect = np.clip((np.maximum(open_diff_face, open_chroma * 1.6) - 8.0) / 14.0, 0.0, 1.0)
    # Taper lip pigment protection smoothly to 0 within 2.5px outside `[ox_left, ox_right]` (zero floating dark corner horns!)
    dx_ext_all = np.maximum(0.0, np.maximum(ox_left - xx_all, xx_all - ox_right))
    ext_keep = np.clip(1.0 - dx_ext_all / 2.6, 0.0, 1.0)
    ext_keep = ext_keep * ext_keep * (3.0 - 2.0 * ext_keep)
    lip_protect = cv2.GaussianBlur(lip_protect * ext_keep, (5, 5), 1.3)
    harm_w = 1.0 - lip_protect
    open_harm = np.clip(open_aligned * (1.0 - harm_w[:, :, None]) + face_f * harm_w[:, :, None], 0.0, 255.0).astype(np.float32)

    def cut_painted_lip(is_upper: bool) -> np.ndarray:
        pad_x = 8.5
        pad_v = 8.5 if is_upper else 12.0
        bx0 = max(0, int(ox_left - pad_x - 4))
        bx1 = min(w, int(ox_right + pad_x + 5))
        if is_upper:
            by0 = max(0, int(y_top_span.min() - pad_v - 4))
            by1 = min(h, int(max(y_mid_l, y_mid_r) + 5))
        else:
            by0 = max(0, int(min(y_mid_l, y_mid_r) - 5))
            by1 = min(h, int(y_bot_span.max() + pad_v + 5))

        rh, rw = by1 - by0, bx1 - bx0
        us = 2
        su_h, su_w = rh * us, rw * us
        yy_s = (np.arange(su_h, dtype=np.float32)[:, None] + 0.5) / us + by0 - 0.5
        xx_s = (np.arange(su_w, dtype=np.float32)[None, :] + 0.5) / us + bx0 - 0.5

        ye_s = np.interp(xx_s, np.arange(w, dtype=np.float32), y_top_full if is_upper else y_bot_full)
        # Keep ~0.85px of the artist's thin upper-lip outline across the center arch, tapering smoothly to 0.0 at corners!
        if is_upper:
            u_loc = np.abs((xx_s - 0.5 * (ox_left + ox_right)) / max(0.5 * ow, 1.0))
            center_rim = np.clip(1.0 - np.maximum(0.0, u_loc - 0.55) / 0.45, 0.0, 1.0)
            ye_s = ye_s + 0.85 * center_rim
        dist_out = (ye_s - yy_s) if is_upper else (yy_s - ye_s)

        # Sample `open_harm` at 2x grid directly (no geometric warp!)
        map_y = np.broadcast_to(np.clip(yy_s, 0.0, h - 1.0), (su_h, su_w)).astype(np.float32)
        map_x = np.broadcast_to(np.clip(xx_s, 0.0, w - 1.0), (su_h, su_w)).astype(np.float32)
        rgb_s = cv2.remap(open_harm, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # Crisp silky inner edge sitting strictly AT the painted cavity rim (`dist_out >= -0.30`, smooth 1.45px AA)
        inner_a = np.clip((dist_out + 0.30) / 1.50, 0.0, 1.0)
        inner_a = inner_a * inner_a * (3.0 - 2.0 * inner_a)

        # Smooth outer skin-ring feathering onto `face` (plus clean horizontal taper outside corners!)
        dx_span = np.maximum(0.0, np.maximum(ox_left - xx_s, xx_s - ox_right))
        outer_h = np.clip(1.0 - dx_span / pad_x, 0.0, 1.0)
        outer_h = outer_h * outer_h * (3.0 - 2.0 * outer_h)
        eff_pad_v = pad_v * (0.35 + 0.65 * np.exp(-((dx_span / (pad_x * 0.65)) ** 2)))
        outer_v = np.clip(1.0 - np.maximum(dist_out - 5.0, 0.0) / np.maximum(eff_pad_v - 5.0, 4.0), 0.0, 1.0)
        outer_v = outer_v * outer_v * (3.0 - 2.0 * outer_v)

        alpha_s = inner_a * outer_v * outer_h
        rgba_s = np.zeros((su_h, su_w, 4), dtype=np.uint8)
        rgba_s[:, :, :3] = np.clip(rgb_s, 0, 255).astype(np.uint8)
        rgba_s[:, :, 3] = np.clip(alpha_s * 255.0, 0, 255).astype(np.uint8)
        rgba_dn = np.array(Image.fromarray(rgba_s, "RGBA").resize((rw, rh), Image.Resampling.LANCZOS), dtype=np.uint8)
        # Keep strictly inside face contour (never spill past chin!)
        face_m = face_in[by0:by1, bx0:bx1].astype(np.float32)
        face_m = cv2.GaussianBlur(face_m, (5, 5), 1.2)
        rgba_dn[:, :, 3] = np.clip(rgba_dn[:, :, 3].astype(np.float32) * face_m, 0, 255).astype(np.uint8)
        rgba_dn[rgba_dn[:, :, 3] < 3] = 0

        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[by0:by1, bx0:bx1] = rgba_dn
        return out

    upper_lip = cut_painted_lip(is_upper=True)
    lower_lip = cut_painted_lip(is_upper=False)

    # Measure exact visible closed lip-crease width (`closed_w`) & center (`closed_cx`, `y_closed_crease`)
    crease_score_c = dark_diff_c + 0.35 * lip_chroma_c
    c_half = max(6, int((mx1 - mx0) * 0.22))
    cx_i = int(round(mcx))
    row_sc = [
        float(np.percentile(crease_score_c[y, max(mx0, cx_i - c_half) : min(mx1 + 1, cx_i + c_half + 1)], 75))
        for y in range(my0, my1 + 1)
    ]
    y_closed_crease = float(my0 + int(np.argmax(row_sc))) if row_sc else mcy
    peak_c = max(row_sc) if row_sc else 30.0
    col_pk = np.array(
        [crease_score_c[max(0, int(y_closed_crease) - 6) : min(h, int(y_closed_crease) + 7), x].max() for x in range(mx0, mx1 + 1)]
    )
    act_c = (col_pk >= max(16.0, peak_c * 0.28)).astype(np.uint8)
    act_c = cv2.morphologyEx(act_c[None, :], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0]
    axs_c = np.where(act_c > 0)[0] + mx0
    if len(axs_c) >= 16:
        segs_c = np.split(axs_c, np.where(np.diff(axs_c) > 1)[0] + 1)
        best_seg_c = max(segs_c, key=len)
        closed_w = float(best_seg_c[-1] - best_seg_c[0])
        closed_cx = 0.5 * float(best_seg_c[0] + best_seg_c[-1])
    else:
        closed_w = max(44.0, float(mx1 - mx0) * 0.72)
        closed_cx = mcx

    oh = max(float(y_bot_span.max() - y_top_span.min()), 8.0)
    cav_cx = 0.5 * float(ox_left + ox_right)
    y_top_mid = float(np.median(y_top_span[len(y_top_span) // 3 : 2 * len(y_top_span) // 3 + 1]))
    y_bot_mid = float(np.median(y_bot_span[len(y_bot_span) // 3 : 2 * len(y_bot_span) // 3 + 1]))
    y_open_seam = 0.62 * y_top_mid + 0.38 * y_bot_mid

    # Proportional width & graceful Reverse:1999 almond aspect lock (`h/w` in [0.46, 0.64], matching arcanist's 39x25!)
    target_w = float(np.clip(closed_w * 0.88, 32.0, 44.0))
    sx = min(1.0, target_w / max(float(ow), 1.0))
    ow_final = float(ow) * sx
    target_h = float(np.clip(oh * sx, ow_final * 0.48, ow_final * 0.64))
    sy = min(1.05, target_h / max(oh, 1.0))
    sy = float(np.clip(sy, sx * 0.82, sx * 1.15))

    M = np.array(
        [
            [sx, 0.0, closed_cx - sx * cav_cx],
            [0.0, sy, y_closed_crease - sy * y_open_seam],
        ],
        dtype=np.float32,
    )

    def warp_premul(arr: np.ndarray) -> np.ndarray:
        af = arr[:, :, 3:4].astype(np.float32) / 255.0
        premul = np.concatenate([arr[:, :, :3].astype(np.float32) * af, arr[:, :, 3:4].astype(np.float32)], axis=-1)
        interp = cv2.INTER_AREA if (sx < 0.98 or sy < 0.98) else cv2.INTER_CUBIC
        warped = cv2.warpAffine(premul, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
        safe_a = np.maximum(wa / 255.0, 1e-4)
        rgb = np.where(wa > 2.0, np.clip(warped[:, :, :3] / safe_a, 0.0, 255.0), 0.0)
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = rgb.astype(np.uint8)
        out[:, :, 3] = wa[:, :, 0].astype(np.uint8)
        out[out[:, :, 3] < 4] = 0
        return out

    oral = warp_premul(oral)
    upper_lip = warp_premul(upper_lip)
    lower_lip = warp_premul(lower_lip)
    print(
        f"  [painted_mouth] raw_cav=({ow:.0f}x{oh:.0f}) closed_w={closed_w:.0f} -> scale=({sx:.2f},{sy:.2f}) "
        f"final=({ow*sx:.1f}x{oh*sy:.1f}) cx={closed_cx:.1f} y={y_closed_crease:.1f} skin_delta={skin_delta.round(1).tolist()}"
    )

    return {
        "閉口": closed_mouth,
        "上唇": upper_lip,
        "下唇": lower_lip,
        "口腔": oral,
    }


