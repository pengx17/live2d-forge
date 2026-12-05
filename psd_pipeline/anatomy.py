from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from .edge_pigment import clean_fringe_bleed
from .io_utils import opaque_count


def split_bilateral(arr: np.ndarray, face_cx: float, min_px: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split a bilateral layer into anatomical (left_arr, right_arr):
      - `left_arr`  (`左`): character's LEFT  = SCREEN RIGHT (x >= face_cx)
      - `right_arr` (`右`): character's RIGHT = SCREEN LEFT  (x < face_cx)
    Uses connected components so stray pixels near the center stay attached to their component.
    """
    h, w = arr.shape[:2]
    left_arr = np.zeros_like(arr)
    right_arr = np.zeros_like(arr)
    mask = (arr[:, :, 3] > 12).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for lbl in range(1, n):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 8:
            continue
        cx = float(centroids[lbl][0])
        x0, y0, bw, bh = stats[lbl, :4]
        # If a single giant component spans across face_cx by >30px on both sides, split by x
        if x0 < face_cx - 20 and (x0 + bw) > face_cx + 20:
            comp = labels == lbl
            left_arr[comp & (np.arange(w)[None, :] >= face_cx)] = arr[comp & (np.arange(w)[None, :] >= face_cx)]
            right_arr[comp & (np.arange(w)[None, :] < face_cx)] = arr[comp & (np.arange(w)[None, :] < face_cx)]
        elif cx >= face_cx:
            left_arr[labels == lbl] = arr[labels == lbl]
        else:
            right_arr[labels == lbl] = arr[labels == lbl]
    if opaque_count(left_arr) < min_px:
        left_arr[:] = 0
    if opaque_count(right_arr) < min_px:
        right_arr[:] = 0
    return left_arr, right_arr


def split_eyelash_upper_lower(
    lash: np.ndarray,
    iris: np.ndarray,
    sclera: Optional[np.ndarray] = None,
    face: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a single eye's eyelash layer cleanly into (upper_lash, lower_lash, crease_to_face):
    - Moves any floating double-eyelid crease line (`二重線`) sitting above a vertical gap on top of the
      main upper lash into `crease_to_face` (composited onto `face`) so PSD2Live's blink deformer NEVER
      squishes the double-eyelid crease into a detached double-bar during half-blink!
    - Keeps `upper_lash` strictly above `mid_y + 2` (even at outer corners) so tall side-walls never
      stretch the upper-lash bbox and crumple into spikes during blink.
    """
    mask = lash[:, :, 3] > 15
    empty = np.zeros_like(lash)
    if not np.any(mask):
        return lash.copy(), empty, empty.copy()

    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())

    # Reference eye center y from iris (or sclera, or lash bbox)
    ref_mask = (iris[:, :, 3] > 20) if opaque_count(iris, 20) > 30 else (
        (sclera[:, :, 3] > 20) if sclera is not None and opaque_count(sclera, 20) > 30 else mask
    )
    rys, rxs = np.where(ref_mask)
    mid_y = float(np.percentile(rys, 56))
    iris_cy = float(np.mean(rys))

    # Also compute sclera top edge per column (to detect floating double-eyelid crease above the upper lash!)
    h, w = lash.shape[:2]
    scl_mask = (sclera[:, :, 3] > 20) if sclera is not None and opaque_count(sclera, 20) > 30 else ref_mask
    scl_ys, scl_xs = np.where(scl_mask)
    scl_top_med = float(np.percentile(scl_ys, 10)) if len(scl_ys) else iris_cy - 14.0

    # Compute smooth per-column sclera midline `scl_mid_full[x]` so inner tear-duct curves and outer
    # wings stay cleanly on `upper_mask` instead of being guillotined by a flat horizontal line!
    scl_mid_full = np.full(w, mid_y + 1.5, dtype=np.float32)
    if len(scl_xs) >= 12:
        sx_min, sx_max = int(scl_xs.min()), int(scl_xs.max())
        col_xs, col_mids = [], []
        for x in range(sx_min, sx_max + 1):
            sy_c = np.where(scl_mask[:, x])[0]
            if len(sy_c) >= 2:
                col_xs.append(float(x))
                col_mids.append(0.38 * float(sy_c.min()) + 0.62 * float(sy_c.max()))
        if len(col_xs) >= 4:
            interp_mid = np.interp(np.arange(w, dtype=np.float32), np.array(col_xs, dtype=np.float32), np.array(col_mids, dtype=np.float32))
            scl_mid_full = ndimage.gaussian_filter1d(interp_mid, sigma=1.5)

    upper = np.zeros_like(lash)
    lower = np.zeros_like(lash)
    crease = np.zeros_like(lash)

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    lower_mask = np.zeros((h, w), dtype=bool)
    upper_mask = np.zeros((h, w), dtype=bool)
    crease_mask = np.zeros((h, w), dtype=bool)

    for lbl in range(1, n):
        comp = labels == lbl
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cys, cxs = np.where(comp)
        cy = float(cys.mean())
        c_top, c_bot = int(cys.min()), int(cys.max())
        # Drop tiny isolated dust specks (< 10px)
        if area < 10:
            continue
        # Separate disconnected double-eyelid crease island sitting clearly above the sclera top
        if c_bot <= scl_top_med - 2.0 and area < 220:
            crease_mask |= comp
        elif c_top >= iris_cy - 1 and cy > mid_y:
            lower_mask |= comp
        elif c_bot <= float(np.max(scl_mid_full[cxs])) + 1.0:
            upper_mask |= comp
        else:
            # Component wraps both upper & lower: split cleanly along the sclera-following midline
            # (or the vertical gap between upper & lower lashes ONLY when the lower segment actually lies
            #  below the sclera midline — NEVER mistake a crease-to-upper-lash gap above the eye for the split!).
            eye_w = max(x1 - x0, 1)
            for x in range(int(cxs.min()), int(cxs.max()) + 1):
                col_ys = np.where(comp[:, x])[0]
                if len(col_ys) == 0:
                    continue
                rel_x = (x - x0) / eye_w
                mid_x = float(scl_mid_full[x])
                y_cut = mid_x + 1.5
                if 0.08 <= rel_x <= 0.92 and len(col_ys) >= 2:
                    diffs = np.diff(col_ys)
                    big_gaps = [
                        g for g in np.where(diffs >= 4)[0]
                        if float(col_ys[g + 1]) >= mid_x - 0.5 and float(col_ys[g]) <= mid_x + 2.5
                    ]
                    if big_gaps:
                        gap_mids = [(col_ys[g] + col_ys[g + 1]) * 0.5 for g in big_gaps]
                        best = int(np.argmin([abs(gm - mid_x) for gm in gap_mids]))
                        y_cut = min(gap_mids[best], mid_x + 3.0)
                if rel_x < 0.14 or rel_x > 0.86:
                    # Corner tips: if no pixel sits clearly below sclera midline, the entire tip belongs to upper arch!
                    if float(col_ys.max()) <= mid_x + 3.5:
                        y_cut = float(col_ys.max()) + 0.5
                upper_mask[col_ys[col_ys <= y_cut], x] = True
                lower_mask[col_ys[col_ys > y_cut], x] = True

    # Keep ONLY the crisp main dark eyelash stroke (+smooth AA fringe) on `upper_mask`,
    # stripping pale white eyelid skin flaps & floating/attached double-eyelid creases above it!
    # Uses gap-safe closing & horizontal wing continuity so sharp outer lash wings NEVER get sliced!
    skin_lum = 225.0
    if face is not None and opaque_count(face, 180) > 200:
        skin_lum = float(np.percentile(face[face[:, :, 3] > 180, :3].astype(np.float32).mean(axis=-1), 60))
    lash_lum = lash[:, :, :3].astype(np.float32).mean(axis=-1)
    dark_thresh = min(138.0, skin_lum * 0.60)
    dark_core = upper_mask & (lash_lum < dark_thresh) & (lash[:, :, 3] > 65)
    # Close tiny 1-2px AA transitions along the lash stroke before CC extraction so wings stay connected!
    dark_core_closed = (
        cv2.morphologyEx(dark_core.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
    ) & upper_mask
    if int(dark_core_closed.sum()) >= 35:
        dn, dlbl, dst, _ = cv2.connectedComponentsWithStats(dark_core_closed.astype(np.uint8), connectivity=8)
        main_d = 1 + int(np.argmax(dst[1:, cv2.CC_STAT_AREA]))
        main_dark = (dlbl == main_d)
        main_ys = np.where(main_dark)[0]
        main_y_med = float(np.median(main_ys))
        main_horiz_reach = cv2.dilate(main_dark.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 5)), iterations=1) > 128
        kept_dark = main_dark.copy()
        for k in range(1, dn):
            if k == main_d:
                continue
            comp = (dlbl == k)
            area_k = int(dst[k, cv2.CC_STAT_AREA])
            cy_k = float(np.where(comp)[0].mean())
            # Keep genuine dark lash segments/wings horizontally adjacent to main lash OR at the same eye-arc level
            if (area_k >= 5 and np.any(comp & main_horiz_reach) and cy_k >= main_y_med - 4.5) or (
                area_k >= 10 and cy_k >= main_y_med - 3.5
            ):
                kept_dark |= comp
        # Dilate by 2px strictly inside `upper_mask` + close 1px horizontal slits along the lash arch,
        # and feather the cut boundary smoothly so upper lashes never develop a 1-bit pixel staircase!
        keep_u = (cv2.dilate(kept_dark.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128) & upper_mask
        keep_u = (cv2.morphologyEx(keep_u.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)) > 128) & upper_mask
        crease_mask |= (upper_mask & (~keep_u))
        upper_mask = keep_u

    # Per-column sclera-anchored double-eyelid crease & diffuse eyeshadow stripping:
    # Even when the double-eyelid crease or upper eyeshadow connects to the outer lash wing,
    # scan upward from the sclera top edge per column and move everything above the bright eyelid-skin
    # valley (or higher than ~38% of sclera height above the sclera top) cleanly onto `crease_mask` (face).
    # Likewise strip diffuse under-eye eyeshadow wash from `lower_mask` onto `crease_mask` so blink never
    # stacks thick parallel bars (`===`).
    if len(scl_xs) >= 12 and np.any(upper_mask):
        sx_min, sx_max = int(scl_xs.min()), int(scl_xs.max())
        scl_h = max(8.0, float(scl_ys.max() - scl_ys.min() + 1))
        top_xs, top_ys, bot_xs, bot_ys = [], [], [], []
        for x in range(sx_min, sx_max + 1):
            sy_c = np.where(scl_mask[:, x])[0]
            if len(sy_c) >= 2:
                top_xs.append(float(x)); top_ys.append(float(sy_c.min()))
                bot_xs.append(float(x)); bot_ys.append(float(sy_c.max()))
        if len(top_xs) >= 4:
            all_x = np.arange(w, dtype=np.float32)
            scl_top_col = ndimage.gaussian_filter1d(np.interp(all_x, top_xs, top_ys), sigma=1.5)
            scl_bot_col = ndimage.gaussian_filter1d(np.interp(all_x, bot_xs, bot_ys), sigma=1.5)
            op_u = upper_mask & (lash[:, :, 3] > 90)
            core_lum = float(np.percentile(lash_lum[op_u], 20)) if np.any(op_u) else 35.0
            max_above_scl = max(4.5, 0.36 * scl_h)
            max_below_scl = max(3.5, 0.28 * scl_h)
            u_ys_all, u_xs_all = np.where(upper_mask)
            for x in range(int(u_xs_all.min()), int(u_xs_all.max()) + 1):
                cys = np.where(upper_mask[:, x])[0]
                if len(cys) < 3:
                    continue
                st_x = float(scl_top_col[x])
                # Find the dark lash core band closest to the sclera top edge
                near_scl = cys[cys >= st_x - max_above_scl * 0.9]
                if len(near_scl) == 0:
                    # Entire column sits floating above the lash arch -> crease!
                    if float(cys.max()) < st_x - 2.5:
                        crease_mask[cys, x] = True
                        upper_mask[cys, x] = False
                    continue
                min_l = float(lash_lum[near_scl, x].min())
                valley_lum = min(core_lum + 44.0, min_l + 30.0)
                y_start = int(near_scl[int(np.argmin(lash_lum[near_scl, x]))])
                # Walk upward from darkest lash core pixel; stop at first bright skin/eyeshadow valley or height cap
                y_cap = int(round(st_x - max_above_scl))
                y_cut = y_cap
                for y in range(y_start - 1, max(int(cys.min()) - 1, y_cap - 1), -1):
                    if (not upper_mask[y, x]) or (lash[y, x, 3] < 75) or (lash_lum[y, x] > valley_lum):
                        y_cut = y + 1
                        break
                above = cys[cys < y_cut]
                if len(above):
                    crease_mask[above, x] = True
                    upper_mask[above, x] = False
            if np.any(lower_mask):
                l_ys_all, l_xs_all = np.where(lower_mask)
                for x in range(int(l_xs_all.min()), int(l_xs_all.max()) + 1):
                    cys = np.where(lower_mask[:, x])[0]
                    if len(cys) == 0:
                        continue
                    sb_x = float(scl_bot_col[x])
                    wash = cys[(cys > sb_x + max_below_scl) | ((lash_lum[cys, x] > core_lum + 82.0) & (cys > sb_x + 1.5))]
                    if len(wash):
                        crease_mask[wash, x] = True
                        lower_mask[wash, x] = False

    # Remove tiny leftover detached fragments from upper_mask (< 25px) & lower_mask (< 18px)
    un, ulbl, ust, _ = cv2.connectedComponentsWithStats(upper_mask.astype(np.uint8), connectivity=8)
    if un > 2:
        main_u = 1 + int(np.argmax(ust[1:, cv2.CC_STAT_AREA]))
        for k in range(1, un):
            if k != main_u and ust[k, cv2.CC_STAT_AREA] < 25:
                kys = np.where(ulbl == k)[0]
                if float(kys.mean()) < scl_top_med + 2.0:
                    crease_mask |= (ulbl == k)
                upper_mask[ulbl == k] = False

    ln, llbl, lst, _ = cv2.connectedComponentsWithStats(lower_mask.astype(np.uint8), connectivity=8)
    if ln > 2:
        for k in range(1, ln):
            if lst[k, cv2.CC_STAT_AREA] < 18:
                lower_mask[llbl == k] = False

    upper[upper_mask] = lash[upper_mask]
    lower[lower_mask] = lash[lower_mask]
    crease[crease_mask] = lash[crease_mask]
    if opaque_count(lower, 15) < 40:
        return upper, np.zeros_like(lash), crease
    return upper, lower, crease


def synthesize_sclera_for_eye(
    orig: np.ndarray,
    lash: np.ndarray,
    iris: np.ndarray,
    face: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct a clean, pixel-exact sclera (`左白目`/`右白目`) for one eye when
    See-through's `eyewhite` is missing/sparse (common in narrow painterly/oil eyes).
    Fills the exact cavity between upper and lower eyelashes + around the iris,
    shaded with real sclera color sampled from `orig` (with subtle upper-lid shadow gradient).
    """
    h, w = orig.shape[:2]
    lash_m = lash[:, :, 3] > 28
    iris_m = iris[:, :, 3] > 25
    if not np.any(lash_m) or not np.any(iris_m):
        return np.zeros((h, w, 4), dtype=np.uint8)

    iys, ixs = np.where(iris_m)
    iy_min, iy_max = int(iys.min()), int(iys.max())
    ix_min, ix_max = int(ixs.min()), int(ixs.max())
    icy = float(iys.mean())
    ih = max(iy_max - iy_min, 10)

    lys, lxs = np.where(lash_m)
    lx_min, lx_max = int(lxs.min()), int(lxs.max())

    # Build upper & lower boundary curves per column across the eye span
    cavity = np.zeros((h, w), dtype=np.uint8)
    # Use convex hull of iris + inner lash rim, bounded per column by upper-lash bottom and lower-lash top
    # First find columns where lash exists BOTH above and below iris center
    upper_y = np.full(w, np.nan, dtype=np.float32)
    lower_y = np.full(w, np.nan, dtype=np.float32)
    for x in range(lx_min, lx_max + 1):
        col = np.where(lash_m[:, x])[0]
        if len(col) == 0:
            continue
        above = col[col <= icy + 2]
        below = col[col >= icy - 2]
        if len(above) > 0:
            # Take the lowest pixel of the upper lash (inner upper eyelid edge)
            # Exclude eyebrow/upper fold separated by >6px gap from the bottom of upper band
            u_sorted = np.sort(above)
            gaps = np.where(np.diff(u_sorted) >= 5)[0]
            u_low_band = u_sorted[gaps[-1] + 1 :] if len(gaps) > 0 else u_sorted
            upper_y[x] = float(u_low_band.max()) - 2.0  # Tuck 2px under upper lash
        if len(below) > 0:
            b_sorted = np.sort(below)
            gaps = np.where(np.diff(b_sorted) >= 5)[0]
            b_high_band = b_sorted[: gaps[0] + 1] if len(gaps) > 0 else b_sorted
            lower_y[x] = float(b_high_band.min()) + 2.0  # Tuck 2px behind lower lash

    valid = np.where(~np.isnan(upper_y) & ~np.isnan(lower_y) & (lower_y > upper_y + 2))[0]
    if len(valid) < 8:
        # Fallback: ellipse around iris extended horizontally by 1.65x
        cx, cy = float(ixs.mean()), icy
        rx = max(int((ix_max - ix_min) * 0.95), 18)
        ry = max(int(ih * 0.56), 10)
        cv2.ellipse(cavity, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 255, -1)
    else:
        vx0, vx1 = int(valid.min()), int(valid.max())
        # Smooth upper and lower curves slightly
        xs_full = np.arange(vx0, vx1 + 1)
        u_interp = np.interp(xs_full, valid, upper_y[valid])
        l_interp = np.interp(xs_full, valid, lower_y[valid])
        u_interp = ndimage.gaussian_filter1d(u_interp, sigma=2.2)
        l_interp = ndimage.gaussian_filter1d(l_interp, sigma=2.2)
        # Ensure cavity fully covers iris vertically
        for idx, x in enumerate(xs_full):
            ya = int(np.floor(u_interp[idx]))
            yb = int(np.ceil(l_interp[idx]))
            if yb > ya:
                cavity[max(0, ya) : min(h, yb + 1), x] = 255
        # Union with iris dilated 1px so iris is never clipped at top/bottom edge
        cavity[ndimage.binary_dilation(iris_m, iterations=1)] = 255
        # Keep largest component + smooth morphological closing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cavity = cv2.morphologyEx(cavity, cv2.MORPH_CLOSE, kernel)

    # Sample authentic sclera color from `orig` inside cavity where NOT iris and NOT lash
    sclera_sample_m = (cavity > 128) & (~ndimage.binary_dilation(iris_m, iterations=2)) & (~ndimage.binary_dilation(lash_m, iterations=1))
    if sclera_sample_m.sum() >= 25:
        pix = orig[sclera_sample_m, :3].astype(np.float32)
        # Take bright 75th percentile as clean sclera base (avoid lash shadow pollution)
        base_col = np.percentile(pix, 75, axis=0)
        shad_col = np.percentile(pix, 35, axis=0)
    else:
        base_col = np.array([238.0, 232.0, 228.0], dtype=np.float32)
        shad_col = np.array([196.0, 184.0, 182.0], dtype=np.float32)

    # Ensure sclera is realistically bright/ivory (not accidentally dark lash color)
    if base_col.mean() < 185:
        base_col = np.clip(base_col * (228.0 / max(base_col.mean(), 1.0)), 180, 248)
    shad_col = np.minimum(shad_col, base_col * 0.86)

    # Fill sclera with smooth vertical eyelid-shadow gradient (darker near top lid, clean ivory below)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    cys, cxs = np.where(cavity > 0)
    if len(cys) == 0:
        return out
    cy0, cy1 = int(cys.min()), int(cys.max())
    grad = np.clip((np.arange(h, dtype=np.float32) - cy0) / max(cy1 - cy0, 1), 0.0, 1.0)
    # Top 32% softly shaded by upper eyelash cast shadow
    sh_w = np.clip(1.0 - grad / 0.38, 0.0, 1.0) ** 1.6
    for c in range(3):
        col_row = base_col[c] * (1.0 - sh_w) + shad_col[c] * sh_w
        out[:, :, c] = np.clip(col_row[:, None], 0, 255).astype(np.uint8)

    # Softly anti-alias sclera alpha edge (1.2px)
    alpha_f = cv2.GaussianBlur(cavity.astype(np.float32), (3, 3), 0.8)
    out[:, :, 3] = np.clip(alpha_f, 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 4] = 0
    return out




def split_front_hair_clusters(
    front_hair: np.ndarray,
    face: np.ndarray,
    eye_y: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Separate ONLY genuinely disconnected cheek side-lock components from `front hair`,
    NEVER slicing horizontally across solid opaque temple/bang curls (a horizontal cut at eye_y
    rips open an ugly razor seam across the forehead/temples whenever bangs & side-locks sway differently!).
    Connected bangs + cheek locks stay as one seamless `前髪` mesh driven by parallel multi-spine bone chains.
    """
    h, w = front_hair.shape[:2]
    m = (front_hair[:, :, 3] > 12).astype(np.uint8)
    if not np.any(m):
        return front_hair.copy(), np.zeros_like(front_hair), np.zeros_like(front_hair)

    fys, fxs = np.where(face[:, :, 3] > 20)
    fx0, fx1 = (int(fxs.min()), int(fxs.max())) if len(fxs) else (int(w * 0.35), int(w * 0.65))
    fcx = 0.5 * (fx0 + fx1)
    fw = max(fx1 - fx0, 80)

    n_cc, lbl, st, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    bangs = np.zeros_like(front_hair)
    side_L = np.zeros_like(front_hair)
    side_R = np.zeros_like(front_hair)
    if n_cc <= 1:
        return front_hair.copy(), side_L, side_R

    main_cc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    for k in range(1, n_cc):
        area = int(st[k, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        comp = lbl == k
        cx, cy = float(cent[k][0]), float(cent[k][1])
        # Only route truly separate lower side-lock islands (NOT the main connected canopy!) to 左横髪/右横髪
        if k != main_cc and area >= 350 and cy > eye_y + 0.08 * fw and abs(cx - fcx) > 0.24 * fw:
            if cx > fcx:
                side_L[comp] = front_hair[comp]
            else:
                side_R[comp] = front_hair[comp]
        else:
            bangs[comp] = front_hair[comp]

    return bangs, side_L, side_R




def soften_face_eye_ghosts(
    face: np.ndarray,
    eye_boxes: List[Tuple[int, int, int, int]],
    sclera_mask: Optional[np.ndarray] = None,
    upper_lash_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Heal dark grey eyelash/pupil ghost smudges baked into See-through's `face.png`
    inside each eyeball opening (`sclera_mask` when given, else central eye cavity) using surrounding
    clean skin, while preserving authentic upper double-eyelid creases (`二重線`) & subtle eye-socket depth!
    """
    out = face.copy()
    h, w = out.shape[:2]
    face_solid = out[:, :, 3] > 200
    for (x0, y0, x1, y1) in eye_boxes:
        bw, bh = max(16, x1 - x0), max(12, y1 - y0)
        sy0, sy1 = min(h, y1 + 4), min(h, y1 + max(14, int(bh * 0.9)))
        sx0, sx1 = max(0, x0), min(w, x1)
        cheek_m = face_solid[sy0:sy1, sx0:sx1]
        if np.any(cheek_m):
            clean_skin = np.percentile(out[sy0:sy1, sx0:sx1, :3][cheek_m].astype(np.float32), 65, axis=0)
        else:
            clean_skin = np.median(out[face_solid, :3].astype(np.float32), axis=0) if np.any(face_solid) else np.array([235.0, 224.0, 215.0])
        clean_lum = float(clean_skin.mean())

        pad_x = max(16, int(bw * 0.28))
        pad_y_top = max(20, int(bh * 0.55))
        pad_y_bot = max(14, int(bh * 0.25))
        rx0, ry0 = max(0, x0 - pad_x), max(0, y0 - pad_y_top)
        rx1, ry1 = min(w, x1 + pad_x), min(h, y1 + pad_y_bot)
        roi = out[ry0:ry1, rx0:rx1, :3].astype(np.float32)
        if roi.size == 0:
            continue
        blurred = cv2.bilateralFilter(roi.astype(np.uint8), d=11, sigmaColor=30, sigmaSpace=14).astype(np.float32)
        rh, rw = ry1 - ry0, rx1 - rx0
        yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
        b_fade = np.minimum(
            np.minimum(np.clip(xx_r / 8.0, 0.0, 1.0), np.clip((rw - 1.0 - xx_r) / 8.0, 0.0, 1.0)),
            np.minimum(np.clip(yy_r / 8.0, 0.0, 1.0), np.clip((rh - 1.0 - yy_r) / 8.0, 0.0, 1.0)),
        )
        if sclera_mask is not None and np.any(sclera_mask[ry0:ry1, rx0:rx1]):
            sm_roi = sclera_mask[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
            sm_dil = cv2.dilate(sm_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)), iterations=1)
            ell = np.clip(cv2.GaussianBlur(sm_dil.astype(np.float32) / 255.0, (9, 9), 2.4) * 1.15, 0.0, 1.0)
        else:
            dist = ((xx_r - rw * 0.5) / max(rw * 0.42, 1.0)) ** 2 + ((yy_r - rh * 0.52) / max(rh * 0.40, 1.0)) ** 2
            ell = np.clip(1.0 - dist, 0.0, 1.0) ** 1.25
        roi_lum = roi.mean(axis=-1)
        f_sub_b = out[ry0:ry1, rx0:rx1, 3] > 160
        ul_mask_r = (
            cv2.dilate(upper_lash_mask[ry0:ry1, rx0:rx1].astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
            if (upper_lash_mask is not None and np.any(upper_lash_mask[ry0:ry1, rx0:rx1]))
            else np.zeros((rh, rw), dtype=bool)
        )
        sc_mask_r = (
            cv2.dilate(sclera_mask[ry0:ry1, rx0:rx1].astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7))) > 128
            if (sclera_mask is not None and np.any(sclera_mask[ry0:ry1, rx0:rx1]))
            else np.zeros((rh, rw), dtype=bool)
        )
        clean_src = f_sub_b & (~sc_mask_r) & (~ul_mask_r) & (roi_lum >= clean_lum - 72.0)
        src_w = clean_src.astype(np.float32)
        den_loc = cv2.GaussianBlur(src_w, (0, 0), 14.0) + 1e-3
        local_skin = np.empty_like(roi)
        for ch in range(3):
            local_skin[:, :, ch] = (cv2.GaussianBlur(roi[:, :, ch] * src_w, (0, 0), 14.0) + clean_skin[ch] * 1e-3) / den_loc
        local_lum = local_skin.mean(axis=-1)
        target_skin = local_skin * (1.0 - 0.55 * ell[:, :, None]) + clean_skin[None, None, :] * (0.55 * ell[:, :, None])
        if np.any(ul_mask_r):
            ul_soft = np.clip(cv2.GaussianBlur(ul_mask_r.astype(np.float32), (9, 9), 2.4) * 1.15, 0.0, 1.0)
            dark_ul = np.clip((local_lum - 18.0 - roi_lum) / 26.0, 0.0, 1.0)
            ell = np.maximum(ell, ul_soft * dark_ul)
        ell = ell * b_fade
        darkness = np.clip((local_lum - 8.0 - roi_lum) / 26.0, 0.0, 1.0)
        w_skin = ell * np.clip(0.35 + 0.62 * darkness, 0.0, 0.94)
        blended = blurred * (1.0 - w_skin[:, :, None]) + target_skin * w_skin[:, :, None]
        f_sub = (out[ry0:ry1, rx0:rx1, 3] > 120).astype(np.float32)
        w_tot = ell * f_sub
        out[ry0:ry1, rx0:rx1, :3] = np.clip(
            roi * (1.0 - w_tot[:, :, None]) + blended * w_tot[:, :, None],
            0,
            255,
        ).astype(np.uint8)

        # Heal tiny isolated dark eyelash-spike flecks left baked on upper-eyelid skin inside the face
        # interior (strictly away from face contour outlines & softer elongated double-eyelid creases).
        face_inner = cv2.erode(face_solid.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        ey0 = max(0, y0 - max(12, int(bh * 0.45)))
        ey1 = min(h, y1 + max(6, int(bh * 0.15)))
        ex0 = max(0, x0 - max(10, int(bw * 0.18)))
        ex1 = min(w, x1 + max(10, int(bw * 0.18)))
        er_roi = out[ey0:ey1, ex0:ex1, :3].astype(np.float32)
        er_in = face_inner[ey0:ey1, ex0:ex1]
        if er_roi.size > 0 and np.any(er_in):
            er_lum = er_roi.mean(axis=-1)
            dark_flecks = er_in & (er_lum < clean_lum - 46.0)
            n_df, lbl_df, st_df, _ = cv2.connectedComponentsWithStats(dark_flecks.astype(np.uint8), connectivity=8)
            max_fleck_area = max(28, int(bw * bh * 0.05))
            heal_m = np.zeros_like(dark_flecks, dtype=np.uint8)
            for k_df in range(1, n_df):
                area_k = int(st_df[k_df, cv2.CC_STAT_AREA])
                wk = int(st_df[k_df, cv2.CC_STAT_WIDTH])
                hk = int(st_df[k_df, cv2.CC_STAT_HEIGHT])
                if area_k <= max_fleck_area and max(wk, hk) <= max(12, int(bw * 0.24)):
                    heal_m[lbl_df == k_df] = 255
            if np.any(heal_m):
                heal_d = cv2.dilate(heal_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                inpainted = cv2.inpaint(out[ey0:ey1, ex0:ex1, :3], heal_d, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
                w_hf = cv2.GaussianBlur((heal_d > 0).astype(np.float32), (5, 5), 1.0)
                out[ey0:ey1, ex0:ex1, :3] = np.clip(
                    er_roi * (1.0 - w_hf[:, :, None]) + inpainted.astype(np.float32) * w_hf[:, :, None],
                    0,
                    255,
                ).astype(np.uint8)
    return out


def refine_eyelash_clean(
    lash: np.ndarray,
    face: np.ndarray,
    is_lower: bool = False,
    orig: Optional[np.ndarray] = None,
    front_hair: Optional[np.ndarray] = None,
    sclera: Optional[np.ndarray] = None,
    shared_ink_rgb: Optional[np.ndarray] = None,
    return_eyeshadow: bool = False,
):
    """Strip pinkish-red eyeshadow & blurry VAE alpha haze from eyelashes into crisp dark ink;
    optionally returns `(clean_lash, eyeshadow_for_face)` so rest eye makeup stays intact on `face`."""
    h, w = lash.shape[:2]
    empty_es = np.zeros((h, w, 4), dtype=np.uint8)
    if opaque_count(lash, 12) < 15:
        return (lash, empty_es) if return_eyeshadow else lash

    out = lash.copy()
    face_solid = face[:, :, 3] > 200
    skin_rgb = np.median(face[face_solid, :3].astype(np.float32), axis=0) if np.any(face_solid) else np.array([232.0, 220.0, 210.0], dtype=np.float32)
    skin_lum = float(skin_rgb.mean())

    ys_l, xs_l = np.where(out[:, :, 3] > 10)
    if len(xs_l) < 12:
        return (out, empty_es) if return_eyeshadow else out
    rx0, ry0 = max(0, int(xs_l.min()) - 8), max(0, int(ys_l.min()) - 8)
    rx1, ry1 = min(w, int(xs_l.max()) + 9), min(h, int(ys_l.max()) + 9)

    sub = out[ry0:ry1, rx0:rx1].copy()
    rgb = sub[:, :, :3].astype(np.float32)
    a = sub[:, :, 3].astype(np.float32)
    lum = rgb.mean(axis=-1)
    rb = rgb[:, :, 0] - rgb[:, :, 2]

    has_orig = orig is not None
    if has_orig:
        orig_sub = orig[ry0:ry1, rx0:rx1]
        orig_f = orig_sub[:, :, :3].astype(np.float32)
        orig_lum = orig_f.mean(axis=-1)
        orig_rb = orig_f[:, :, 0] - orig_f[:, :, 2]
        fh_a = front_hair[ry0:ry1, rx0:rx1, 3] if front_hair is not None else np.zeros(a.shape, dtype=np.uint8)
        fh_excl = cv2.dilate((fh_a > 22).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
        vis_m = (~fh_excl) & (orig_sub[:, :, 3] > 200)
        vis_w = cv2.GaussianBlur(vis_m.astype(np.float32), (3, 3), 0.7)
    else:
        orig_f = rgb
        orig_lum = lum
        orig_rb = rb
        vis_m = np.zeros(a.shape, dtype=bool)
        vis_w = np.zeros(a.shape, dtype=np.float32)

    # Estimate authentic dark neutral lash ink RGB
    if shared_ink_rgb is not None:
        ink_rgb = shared_ink_rgb.astype(np.float32).copy()
    else:
        core_vis = (a > 70.0) & vis_m & (orig_lum < min(95.0, skin_lum * 0.45))
        core_l = (a > 70.0) & (lum < min(95.0, skin_lum * 0.45))
        if int(core_vis.sum()) >= 12:
            ink_rgb = np.percentile(orig_f[core_vis], 25, axis=0)
        elif int(core_l.sum()) >= 12:
            ink_rgb = np.percentile(rgb[core_l], 25, axis=0)
        else:
            ink_rgb = np.array([28.0, 22.0, 24.0], dtype=np.float32)
    # Keep ink rich dark charcoal/espresso (never rusty pink!)
    ink_rgb[0] = min(float(ink_rgb[0]), float(ink_rgb[2]) + 16.0)
    ink_rgb = np.clip(ink_rgb, 6.0, 72.0)
    ink_lum = float(ink_rgb.mean())

    # Separate reddish-pink eyeshadow/makeup pixels from dark lash ink
    eff_lum = vis_w * orig_lum + (1.0 - vis_w) * lum
    eff_rb = np.maximum(rb, vis_w * orig_rb)
    rb_cut = 18.0 if is_lower else 22.0
    lum_cut = 44.0 if is_lower else 54.0
    w_rb = np.clip((eff_rb - rb_cut) / 16.0, 0.0, 1.0)
    w_lum = np.clip((eff_lum - lum_cut) / 24.0, 0.0, 1.0)
    shadow_w = w_rb * w_lum

    # Keep ONLY a very soft diffused warm blush glow on `face` (never a crisp dark line that reads as a second eyelid during blink!)
    if return_eyeshadow:
        es_sub = np.zeros_like(sub)
        scl_m = (sclera[ry0:ry1, rx0:rx1, 3] > 20) if sclera is not None else np.zeros(a.shape, dtype=bool)
        scl_excl = cv2.dilate(scl_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
        fc_in = face[ry0:ry1, rx0:rx1, 3] > 160
        es_a_raw = np.where(fc_in & (~scl_excl), a * shadow_w * 0.28, 0.0).astype(np.float32)
        es_a = cv2.GaussianBlur(es_a_raw, (0, 0), 2.2) * (fc_in & (~scl_m)).astype(np.float32)
        es_rgb = np.where(vis_m[:, :, None], orig_f, rgb)
        es_sub[:, :, :3] = np.clip(es_rgb, 0, 255).astype(np.uint8)
        es_sub[:, :, 3] = np.clip(es_a, 0, 255).astype(np.uint8)
        es_sub[es_sub[:, :, 3] < 6] = 0
        empty_es[ry0:ry1, rx0:rx1] = es_sub

    a_clean = a * (1.0 - shadow_w * (0.94 if is_lower else 0.88))

    # Strip bright skin/sclera waterline fringe
    d_skin = np.linalg.norm(rgb - skin_rgb[None, None, :], axis=-1)
    if is_lower:
        bright_cut = min(132.0, skin_lum * 0.62)
        t_b = np.clip((eff_lum - bright_cut * 0.82) / max(skin_lum * 0.20, 12.0), 0.0, 1.0)
        a_clean = np.where(eff_lum > bright_cut * 0.85, a_clean * (1.0 - 0.94 * (t_b ** 0.75)), a_clean)
    else:
        pale_fringe = (a_clean > 0.0) & (a_clean < 225.0) & (lum > skin_lum * 0.68) & ((d_skin < 48.0) | (lum > skin_lum * 0.82))
        t_p = np.clip((lum - skin_lum * 0.64) / max(skin_lum * 0.22, 12.0), 0.0, 1.0)
        a_clean = np.where(pale_fringe, a_clean * (1.0 - 0.88 * t_p), a_clean)

    # Tighten blurry VAE alpha into crisp studio lineart + restore high-frequency 2048px ink from `orig`
    hi_cut = 138.0 if not is_lower else 128.0
    occ_a = (np.clip((a_clean - 18.0) / max(hi_cut - 18.0, 35.0), 0.0, 1.0) ** 0.56) * 252.0
    if has_orig:
        local_bg = max(skin_lum * 0.90, 185.0)
        contrast = max(42.0, local_bg - ink_lum)
        d_dark = np.clip(local_bg - orig_lum, 0.0, None)
        dark_bias = 36.0 if is_lower else 24.0
        unmix_a = np.clip((d_dark - dark_bias) / max(contrast * (0.48 if is_lower else 0.54), 26.0), 0.0, 1.0) * 255.0
        unmix_a = unmix_a * (1.0 - shadow_w * 0.92)
        supp = cv2.GaussianBlur((a_clean > 14.0).astype(np.float32), (3, 3), 0.75)
        unmix_a = unmix_a * np.clip(supp * 1.45, 0.0, 1.0)
        a_new = vis_w * np.maximum(unmix_a, occ_a * (0.55 if not is_lower else 0.45)) + (1.0 - vis_w) * occ_a
    else:
        a_new = occ_a

    # Smooth S-curve ink tightening: crisp studio lineart with 1-2px AA edge (zero wispy VAE haze or under-opaque lower lash)
    if not is_lower:
        t_s = np.clip((a_new - 24.0) / 168.0, 0.0, 1.0)
        a_sharp = (t_s * t_s * (3.0 - 2.0 * t_s)) * 255.0
        a_new = 0.35 * a_new + 0.65 * a_sharp
    else:
        m_lo = a_new > 15.0
        if int(m_lo.sum()) >= 20:
            p85_lo = float(np.percentile(a_new[m_lo], 85))
            if 60.0 <= p85_lo < 200.0:
                a_new = np.clip(a_new * min(1.85, 205.0 / p85_lo), 0.0, 255.0)

    # On upper eyelashes, fit a robust quadratic eye-arch envelope and prune localized hair-tip lumps protruding above it
    if not is_lower:
        m_hi = (a_new > 80.0).astype(np.uint8)
        if int(m_hi.sum()) >= 40:
            sh_l, sw_l = m_hi.shape
            top_y = np.full(sw_l, sh_l, dtype=np.float32)
            has_col = np.zeros(sw_l, dtype=bool)
            for xx in range(sw_l):
                ys_c = np.where(m_hi[:, xx] > 0)[0]
                if len(ys_c):
                    top_y[xx] = float(ys_c.min())
                    has_col[xx] = True
            valid_xs = np.where(has_col)[0]
            if len(valid_xs) >= 12:
                # 2-pass IRLS quadratic fit on the upper lash contour: outliers sticking UP (top_y << arch) get downweighted!
                xs_f = valid_xs.astype(np.float32)
                ys_f = top_y[valid_xs]
                w_fit = np.ones_like(xs_f)
                arch_fn = None
                for _ in range(3):
                    arch_fn = np.poly1d(np.polyfit(xs_f, ys_f, deg=2, w=w_fit))
                    res = ys_f - arch_fn(xs_f)  # negative => sticks UP above arch!
                    w_fit = np.where(res < -1.5, 0.08, 1.0)
                if arch_fn is not None:
                    for xx in valid_xs:
                        arch_y = float(arch_fn(float(xx)))
                        cut_y = int(np.floor(arch_y - 2.2))
                        if cut_y > 0 and top_y[xx] < cut_y:
                            # Smooth 2px taper cut so no stair-step edge remains
                            a_new[: max(0, cut_y - 1), xx] = 0.0
                            if cut_y - 1 >= 0:
                                a_new[cut_y - 1, xx] *= 0.35

    # Purify RGB: crisp dark ink inside core, zero pinkish/pale halo on anti-aliased fringe
    core_w = np.clip((a_new - 150.0) / 100.0, 0.0, 1.0)
    src_rgb = vis_w[:, :, None] * orig_f + (1.0 - vis_w[:, :, None]) * rgb
    # Neutralize warm red-pink bleed inside eyelash RGB so blinking never glows pink
    src_clean = src_rgb.copy()
    max_r = src_clean[:, :, 2] + (14.0 if is_lower else 18.0)
    excess_r = np.clip(src_clean[:, :, 0] - max_r, 0.0, None)
    src_clean[:, :, 0] -= excess_r * 0.85
    src_clean[:, :, 1] -= excess_r * 0.25
    # Darken overly bright midtone pixels inside lash support toward ink_rgb
    too_light = np.clip((src_clean.mean(axis=-1) - (ink_lum + 38.0)) / 50.0, 0.0, 1.0)
    ink_mix = np.clip((1.0 - core_w * 0.55) + too_light * 0.65, 0.0, 1.0)
    rgb_new = src_clean * (1.0 - ink_mix[:, :, None]) + ink_rgb[None, None, :] * ink_mix[:, :, None]

    sub[:, :, :3] = np.clip(rgb_new, 0, 255).astype(np.uint8)
    sub[:, :, 3] = np.clip(a_new, 0, 255).astype(np.uint8)
    sub[sub[:, :, 3] < 12] = 0

    # Drop tiny isolated dust fragments (< 8px)
    m_bin = (sub[:, :, 3] > 12).astype(np.uint8)
    n_cc, lbl, st_cc, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    if n_cc > 2:
        for k in range(1, n_cc):
            if int(st_cc[k, cv2.CC_STAT_AREA]) < 8:
                sub[lbl == k] = 0

    out[ry0:ry1, rx0:rx1] = sub
    out = clean_fringe_bleed(out, alpha_cut=10, core_alpha=205)
    return (out, empty_es) if return_eyeshadow else out


def refine_sclera_clean(sclera: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Smooth polygonal sclera alpha into a clean anti-aliased almond silhouette and purify rim ivory RGB."""
    if opaque_count(sclera, 15) < 40:
        return sclera
    h, w = sclera.shape[:2]
    ys, xs = np.where(sclera[:, :, 3] > 8)
    if len(xs) < 20:
        return sclera
    pad = 10
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    sub = sclera[y0:y1, x0:x1].copy()
    sh, sw = sub.shape[:2]

    # 3x supersampled silhouette smoothing removes jagged polygonal stair-steps completely
    a3 = cv2.resize(sub[:, :, 3].astype(np.float32) / 255.0, (sw * 3, sh * 3), interpolation=cv2.INTER_CUBIC)
    m3 = (a3 > 0.38).astype(np.uint8) * 255
    m3 = cv2.morphologyEx(m3, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    a3_s = cv2.GaussianBlur(m3.astype(np.float32) / 255.0, (11, 11), 2.4)
    a3_s = np.clip((a3_s - 0.18) / 0.64, 0.0, 1.0)
    a_new = cv2.resize(a3_s, (sw, sh), interpolation=cv2.INTER_AREA)

    # Purify outer rim RGB toward clean bright interior ivory so lash/skin corner bleed vanishes
    solid_in = sub[:, :, 3] > 210
    if int(solid_in.sum()) >= 20:
        in_rgb = sub[solid_in, :3].astype(np.float32)
        ivory = np.percentile(in_rgb, 75, axis=0)
        ero = cv2.erode((a_new > 0.85).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
        core = ero & (sub[:, :, 3] > 180)
        if np.any(core):
            _, nidx = ndimage.distance_transform_edt(~core, return_indices=True)
            bled = sub[nidx[0], nidx[1], :3].astype(np.float32)
            rim = (a_new > 0.03) & (~core)
            for c in range(3):
                sub[:, :, c] = np.where(rim, np.clip(bled[:, :, c] * 0.65 + ivory[c] * 0.35, 0, 255), sub[:, :, c]).astype(np.uint8)

    sub[:, :, 3] = np.clip(a_new * 255.0, 0, 255).astype(np.uint8)
    sub[sub[:, :, 3] < 6] = 0
    out = sclera.copy()
    out[y0:y1, x0:x1] = sub
    return out


def refine_brow_clean(brow: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Gently strip pale skin-toned outer fringe around eyebrows while preserving soft stroke tips."""
    if opaque_count(brow, 12) < 15:
        return brow
    out = brow.copy()
    face_solid = face[:, :, 3] > 200
    skin_rgb = np.median(face[face_solid, :3].astype(np.float32), axis=0) if np.any(face_solid) else np.array([232.0, 220.0, 210.0], dtype=np.float32)
    skin_lum = float(skin_rgb.mean())
    rgb = out[:, :, :3].astype(np.float32)
    a = out[:, :, 3].astype(np.float32)
    lum = rgb.mean(axis=-1)
    d_skin = np.linalg.norm(rgb - skin_rgb[None, None, :], axis=-1)
    pale = (a > 0.0) & (a < 195.0) & (lum > skin_lum * 0.80) & (d_skin < 34.0)
    t = np.clip((lum - skin_lum * 0.76) / max(skin_lum * 0.20, 10.0), 0.0, 1.0)
    out[:, :, 3] = np.clip(np.where(pale, a * (1.0 - 0.75 * t), a), 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 8] = 0
    return clean_fringe_bleed(out, alpha_cut=8, core_alpha=215)


def smooth_occluded_face_forehead(
    face: np.ndarray,
    front_hair: np.ndarray,
    eye_boxes: List[Tuple[int, int, int, int]],
    feature_protect: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Replace blocky See-through inpaint patches & hair-stroke ghosts strictly under hair-occluded
    forehead/temple/cheek regions with a seamless low-pass skin gradient anchored to clean visible skin."""
    out = face.copy()
    h, w = out.shape[:2]
    face_solid = out[:, :, 3] > 180
    if not np.any(face_solid):
        return out
    fh_strict = cv2.erode((front_hair[:, :, 3] > 155).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
    protect = np.zeros((h, w), dtype=bool)
    for (ex0, ey0, ex1, ey1) in eye_boxes:
        protect[max(0, ey0 - 8) : min(h, ey1 + 8), max(0, ex0 - 8) : min(w, ex1 + 8)] = True
    if feature_protect is not None:
        protect |= feature_protect
    hair_occ = face_solid & fh_strict & (~protect)
    if int(hair_occ.sum()) < 40:
        return out

    rgb_f = out[:, :, :3].astype(np.float32)
    fh_any = cv2.dilate((front_hair[:, :, 3] > 20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
    face_in = cv2.erode(face_solid.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
    clean_vis_skin = face_in & (~fh_any) & (~protect)
    if int(clean_vis_skin.sum()) < 80:
        clean_vis_skin = face_solid & (~fh_strict) & (~protect)

    # Also catch stark white/dark See-through inpaint scars right along the hair/temple rim inside face_solid
    skin_med = np.median(rgb_f[clean_vis_skin], axis=0) if np.any(clean_vis_skin) else np.array([235.0, 224.0, 215.0], dtype=np.float32)
    skin_lum_p92 = float(np.percentile(rgb_f[clean_vis_skin].mean(axis=-1), 92)) if np.any(clean_vis_skin) else 245.0
    near_hair = cv2.dilate((front_hair[:, :, 3] > 60).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
    rim_scar = (
        face_solid
        & near_hair
        & (~protect)
        & ((front_hair[:, :, 3] > 90) | (rgb_f.mean(axis=-1) > skin_lum_p92 + 6.5) | (np.linalg.norm(rgb_f - skin_med[None, None, :], axis=-1) > 24.0))
    )
    target_occ = (hair_occ | (rim_scar & (front_hair[:, :, 3] > 80))) & (~clean_vis_skin)

    w_src = np.where(clean_vis_skin, 1.0, np.where(face_solid & (~target_occ) & (~protect), 0.15, 0.02)).astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(w_src, (0, 0), 12.0), 1e-4)
    smooth_skin = np.empty_like(rgb_f)
    for c in range(3):
        smooth_skin[:, :, c] = cv2.GaussianBlur(rgb_f[:, :, c] * w_src, (0, 0), 12.0) / den

    not_prot_soft = cv2.GaussianBlur((~protect).astype(np.float32), (17, 17), 5.0)
    allow_mask = ((front_hair[:, :, 3] >= 125) | ((front_hair[:, :, 3] >= 35) & (rgb_f.mean(axis=-1) > skin_lum_p92 + 7.5))).astype(np.float32) * face_solid.astype(np.float32) * not_prot_soft
    w_fh = cv2.GaussianBlur(target_occ.astype(np.float32), (11, 11), 3.0) * allow_mask
    # Also clean dark hair-shadow rim along upper forehead edge where front_hair completely covers face_a > 20
    if eye_boxes:
        top_eye_y = min(b[1] for b in eye_boxes)
    else:
        top_eye_y = int(h * 0.42)
    yy_f = np.arange(h)[:, None]
    upper_rim = (yy_f < top_eye_y) & (out[:, :, 3] > 20) & (front_hair[:, :, 3] > 75) & (~protect)
    if np.any(upper_rim):
        rim_dark = upper_rim & ((rgb_f.mean(axis=-1) < float(skin_med.mean()) - 10.0) | (np.linalg.norm(rgb_f - skin_med[None, None, :], axis=-1) > 16.0))
        if np.any(rim_dark):
            w_rim = cv2.GaussianBlur(rim_dark.astype(np.float32), (9, 9), 2.5) * (upper_rim.astype(np.float32))
            w_fh = np.maximum(w_fh, w_rim * 0.96)
    for c in range(3):
        out[:, :, c] = np.clip(
            rgb_f[:, :, c] * (1.0 - w_fh * 0.95) + smooth_skin[:, :, c] * (w_fh * 0.95),
            0,
            255,
        ).astype(np.uint8)
    return out


def heal_face_brow_ghosts(
    face: np.ndarray,
    brow_L: np.ndarray,
    brow_R: np.ndarray,
) -> np.ndarray:
    """Erase faint grey eyebrow shadows baked into See-through's `face.png` beneath each eyebrow
    so raising/frowning eyebrows never leaves a ghost brow behind on the forehead."""
    out = face.copy()
    h, w = out.shape[:2]
    face_solid = out[:, :, 3] > 180
    if not np.any(face_solid):
        return out
    rgb_f = out[:, :, :3].astype(np.float32)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    for brow in (brow_L, brow_R):
        bm = brow[:, :, 3] > 18
        if int(bm.sum()) < 12:
            continue
        ys, xs = np.where(bm)
        rx0, ry0 = max(0, int(xs.min()) - 18), max(0, int(ys.min()) - 16)
        rx1, ry1 = min(w, int(xs.max()) + 19), min(h, int(ys.max()) + 17)
        b_sub = bm[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
        f_sub = face_solid[ry0:ry1, rx0:rx1]
        b_dil = cv2.dilate(b_sub, k_dil, iterations=1) > 128
        ring = (cv2.dilate(b_sub, k_ring, iterations=1) > 128) & (~b_dil) & f_sub
        if int(ring.sum()) < 20:
            continue
        roi = rgb_f[ry0:ry1, rx0:rx1]
        clean_skin = np.percentile(roi[ring], 68, axis=0)
        clean_lum = float(clean_skin.mean())
        roi_lum = roi.mean(axis=-1)
        darkness = np.clip((clean_lum - 3.0 - roi_lum) / 14.0, 0.0, 1.0)
        soft_m = cv2.GaussianBlur(b_dil.astype(np.float32), (9, 9), 2.5) * f_sub.astype(np.float32)
        w_lift = np.clip(soft_m * (0.45 + 0.55 * darkness), 0.0, 0.96)
        for c in range(3):
            out[ry0:ry1, rx0:rx1, c] = np.clip(
                roi[:, :, c] * (1.0 - w_lift) + clean_skin[c] * w_lift,
                0,
                255,
            ).astype(np.uint8)
    return out


def _purify_single_brow(
    brow: np.ndarray,
    face: np.ndarray,
    front_hair: np.ndarray,
    orig: np.ndarray,
    shared_ink_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Purify an eyebrow layer into razor-sharp artist ink + smooth curve-guided occluded overpaint:
      1. Drop tiny detached dust islands.
      2. On hair-unoccluded pixels, extract true high-frequency brow ink directly from `orig` via
         local skin unmixing (eliminates blurry TransparentVAE cotton-wool!).
      3. On bangs-occluded pixels, tighten alpha cleanly and smoothly extrapolate/taper the brow's
         own fitted quadratic arch slightly behind `front_hair` (zero forked mirrors on tilted/3-4 faces!).
    """
    if opaque_count(brow, 10) < 12:
        return brow
    out = brow.copy()
    h, w = out.shape[:2]

    # 1. Drop tiny detached dust islands
    m_bin = (out[:, :, 3] > 12).astype(np.uint8)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    if n_cc > 2:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        best_area = int(st[best, cv2.CC_STAT_AREA])
        keep = lbl == best
        for k in range(1, n_cc):
            if k != best and int(st[k, cv2.CC_STAT_AREA]) >= max(16, int(best_area * 0.14)):
                keep |= lbl == k
        out[~keep] = 0

    ys_b, xs_b = np.where(out[:, :, 3] > 12)
    if len(xs_b) < 12:
        return out
    rx0, ry0 = max(0, int(xs_b.min()) - 14), max(0, int(ys_b.min()) - 14)
    rx1, ry1 = min(w, int(xs_b.max()) + 15), min(h, int(ys_b.max()) + 15)

    face_sub = face[ry0:ry1, rx0:rx1]
    fh_sub = front_hair[ry0:ry1, rx0:rx1]
    orig_sub = orig[ry0:ry1, rx0:rx1]
    b_sub = out[ry0:ry1, rx0:rx1].copy()

    b_mask = b_sub[:, :, 3] > 12
    b_dil = cv2.dilate(b_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
    skin_ring = (cv2.dilate(b_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)), iterations=1) > 128) & (~b_dil) & (face_sub[:, :, 3] > 180) & (fh_sub[:, :, 3] < 25)
    if int(skin_ring.sum()) >= 16:
        skin_rgb = np.median(orig_sub[skin_ring, :3].astype(np.float32), axis=0)
    else:
        face_solid = face[:, :, 3] > 180
        skin_rgb = np.median(face[face_solid, :3].astype(np.float32), axis=0) if np.any(face_solid) else np.array([232.0, 220.0, 210.0], dtype=np.float32)
    skin_lum = float(skin_rgb.mean())

    rgb = b_sub[:, :, :3].astype(np.float32)
    a = b_sub[:, :, 3].astype(np.float32)
    orig_f = orig_sub[:, :, :3].astype(np.float32)
    orig_lum = orig_f.mean(axis=-1)

    # Estimate authentic artist brow ink RGB
    vis_zone = (a > 24.0) & (fh_sub[:, :, 3] < 30) & (orig_sub[:, :, 3] > 200)
    vis_ink = vis_zone & (orig_lum < skin_lum - 14.0)
    if int(vis_ink.sum()) >= 8:
        ink_rgb = np.percentile(orig_f[vis_ink], 25, axis=0)
    elif shared_ink_rgb is not None:
        ink_rgb = shared_ink_rgb.copy()
    else:
        core_m = a > 50.0
        ink_rgb = np.percentile(rgb[core_m], 25, axis=0) if np.any(core_m) else np.array([86.0, 76.0, 68.0], dtype=np.float32)
    ink_lum = float(ink_rgb.mean())
    contrast = max(24.0, skin_lum - ink_lum)

    # 2. On visible brow pixels: extract crisp original ink coverage via skin-background unmixing!
    #    `(skin - orig) / (skin - ink)` recovers razor-sharp subpixel artist strokes instead of blurry VAE mush!
    d_orig_skin = np.clip(skin_lum - orig_lum, 0.0, None)
    unmix_a = np.clip((d_orig_skin - 5.0) / max(contrast * 0.72, 18.0), 0.0, 1.0) * 255.0
    # Gate strictly by dilated See-through brow support so eyelashes/hair never bleed in
    supp = cv2.GaussianBlur((a > 14.0).astype(np.float32), (5, 5), 1.0)
    unmix_a = unmix_a * np.clip(supp * 1.4, 0.0, 1.0)

    # Smooth visibility weight (1 where completely clear of front_hair, 0 where hair occludes)
    vis_w = cv2.GaussianBlur(((fh_sub[:, :, 3] < 25) & (orig_sub[:, :, 3] > 200)).astype(np.float32), (5, 5), 1.1)

    # 3. For hair-occluded part of the brow, tighten blurry VAE alpha cleanly to crisp ink density
    a_p95 = float(np.percentile(a[a > 14.0], 95)) if np.any(a > 14.0) else 190.0
    hi_cut = max(125.0, min(180.0, a_p95 * 0.85))
    occ_a = (np.clip((a - 16.0) / max(hi_cut - 16.0, 35.0), 0.0, 1.0) ** 0.68) * 244.0

    # Blend visible skin-unmixed crisp alpha with tightened occluded alpha, then bridge patchy hair-strand scratches
    a_new = vis_w * np.maximum(unmix_a, occ_a * 0.35) + (1.0 - vis_w) * occ_a
    a_closed_h = cv2.morphologyEx(a_new, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 5)))
    scratch_fill = np.clip(a_closed_h - a_new, 0.0, 255.0)
    a_new = np.clip(a_new + scratch_fill * 0.92, 0.0, 255.0)
    # Consolidate patchy semi-transparent interior into smooth solid brow ink while keeping soft feathered tips/rim
    solid_boost = np.clip((a_closed_h - 85.0) * 2.1, 0.0, 250.0)
    a_new = np.maximum(a_new, solid_boost * 0.94)
    a_new = cv2.GaussianBlur(a_new, (3, 3), 0.55)
    # Pure ink RGB (eliminate pale skin/grey fringe & vertical VAE streaks — alpha carries soft anti-aliasing!)
    core_w = np.clip((a_new - 95.0) / 130.0, 0.0, 1.0) * vis_w * (scratch_fill < 18.0).astype(np.float32)
    rgb_new = np.empty_like(rgb)
    for c in range(3):
        a_f = np.clip(a_new / 255.0, 0.08, 1.0)
        est_fg = np.clip((orig_f[:, :, c] - skin_rgb[c] * (1.0 - a_f)) / a_f, 0.0, 255.0)
        vis_col = est_fg * 0.25 + ink_rgb[c] * 0.75
        occ_col = ink_rgb[c]
        rgb_new[:, :, c] = vis_w * (core_w * (orig_f[:, :, c] * 0.55 + ink_rgb[c] * 0.45) + (1.0 - core_w) * vis_col) + (1.0 - vis_w) * occ_col
    # Clamp any lingering bright/pale mud streaks inside brow support smoothly toward rich ink_rgb
    cur_lum_b = rgb_new.mean(axis=-1)
    pale_b = np.clip((cur_lum_b - (ink_lum + 22.0)) / 36.0, 0.0, 1.0)
    for c in range(3):
        rgb_new[:, :, c] = rgb_new[:, :, c] * (1.0 - 0.85 * pale_b) + ink_rgb[c] * (0.85 * pale_b)

    # 4. Curve-guided smooth occluded-tip taper extension behind `front_hair`:
    #    Start 4px inside the visible brow stroke so the stitch has ZERO notch/pinch!
    sh, sw = a_new.shape
    cols_x, cols_y, cols_r, cols_w = [], [], [], []
    for x in range(sw):
        col = a_new[:, x]
        m = col > 45.0
        if int(m.sum()) >= 1:
            ys_c = np.where(m)[0].astype(np.float32)
            ws_c = col[m]
            yc = float(np.sum(ys_c * ws_c) / np.maximum(np.sum(ws_c), 1e-5))
            rc = max(1.0, 0.5 * float(ys_c.max() - ys_c.min() + 1.0))
            cols_x.append(float(x))
            cols_y.append(yc)
            cols_r.append(rc)
            cols_w.append(float(np.max(ws_c)))
    if len(cols_x) >= 12:
        cx_arr = np.array(cols_x, dtype=np.float32)
        cy_arr = np.array(cols_y, dtype=np.float32)
        cw_arr = np.array(cols_w, dtype=np.float32)
        cr_med = float(np.median(cols_r))
        span_w = float(cx_arr.max() - cx_arr.min() + 1.0)
        deg = 2 if len(cols_x) >= 16 else 1
        poly = np.poly1d(np.polyfit(cx_arr, cy_arr, deg=deg, w=np.sqrt(cw_arr)))
        ext_len = max(4, min(14, int(round(span_w * 0.22))))
        fh_m = fh_sub[:, :, 3] > 30
        face_m = face_sub[:, :, 3] > 60
        for side_dir, end_x in ((-1, int(cx_arr.min())), (+1, int(cx_arr.max()))):
            chk_xs = [end_x + side_dir * k for k in range(1, min(7, ext_len + 1)) if 0 <= end_x + side_dir * k < sw]
            if not chk_xs:
                continue
            occ_hits = sum(1 for xk in chk_xs if 0 <= int(round(poly(xk))) < sh and fh_m[int(round(poly(xk))), xk])
            if occ_hits < max(2, len(chk_xs) // 2):
                continue
            # Overlap 4px backward into the existing stroke for a C1-smooth notch-free bridge
            for step in range(-4, ext_len + 1):
                xk = end_x + side_dir * step
                if xk < 0 or xk >= sw:
                    break
                yk = float(poly(xk))
                yi = int(round(yk))
                if yi < 1 or yi >= sh - 1 or not face_m[yi, xk]:
                    break
                if step > 0 and not fh_m[yi, xk]:
                    break
                t_tap = 1.0 if step <= 0 else (1.0 - (step / float(ext_len + 1)))
                rad = max(0.85, cr_med * (0.35 + 0.65 * t_tap))
                peak_a = 225.0 * (t_tap ** 0.72)
                y_lo = max(0, int(np.floor(yk - rad - 1.5)))
                y_hi = min(sh, int(np.ceil(yk + rad + 2.0)))
                for yy in range(y_lo, y_hi):
                    if step > 0 and not fh_m[yy, xk]:
                        continue
                    d = abs(yy - yk)
                    av = peak_a * float(np.clip(1.0 - max(0.0, d - rad * 0.45) / max(rad * 0.85, 0.8), 0.0, 1.0))
                    if av > a_new[yy, xk]:
                        w_new = av / max(av + a_new[yy, xk], 1e-4)
                        a_new[yy, xk] = av
                        rgb_new[yy, xk] = rgb_new[yy, xk] * (1.0 - w_new) + ink_rgb * w_new

    b_sub[:, :, :3] = np.clip(rgb_new, 0, 255).astype(np.uint8)
    b_sub[:, :, 3] = np.clip(a_new, 0, 255).astype(np.uint8)
    b_sub[b_sub[:, :, 3] < 8] = 0
    out[ry0:ry1, rx0:rx1] = b_sub
    return clean_fringe_bleed(out, alpha_cut=8, core_alpha=205)


def purify_and_complete_brows(
    brow_L: np.ndarray,
    brow_R: np.ndarray,
    face: np.ndarray,
    front_hair: np.ndarray,
    orig: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Purify both eyebrows via original-art skin-unmixed ink extraction + smooth curve-guided
    occluded-tip overpaint strictly behind `front_hair`.
    """
    orig_f = orig[:, :, :3].astype(np.float32)
    face_solid = face[:, :, 3] > 180
    skin_lum = float(np.median(face[face_solid, :3].mean(axis=-1))) if np.any(face_solid) else 222.0
    vis_all = (
        ((brow_L[:, :, 3] > 35) | (brow_R[:, :, 3] > 35))
        & (front_hair[:, :, 3] < 35)
        & (orig[:, :, 3] > 200)
        & (orig_f.mean(axis=-1) < skin_lum - 14.0)
    )
    shared_ink = np.percentile(orig_f[vis_all], 25, axis=0) if int(vis_all.sum()) >= 12 else None

    bL = _purify_single_brow(brow_L, face, front_hair, orig, shared_ink_rgb=shared_ink)
    bR = _purify_single_brow(brow_R, face, front_hair, orig, shared_ink_rgb=shared_ink)
    return bL, bR, {"mode": "skin_unmix_and_curve_overpaint"}


def purify_fine_accessory(acc: np.ndarray, is_chain: bool = False) -> np.ndarray:
    """Clean isolated micro-dust and tighten wispy TransparentVAE alpha on delicate jewelry & chains."""
    if opaque_count(acc, 8) < 20:
        return acc
    out = acc.copy()
    m_bin = (out[:, :, 3] > 8).astype(np.uint8)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    if n_cc > 2:
        best_area = int(st[1:, cv2.CC_STAT_AREA].max())
        min_keep = 12 if is_chain else max(14, int(best_area * 0.008))
        keep = np.zeros_like(m_bin, dtype=bool)
        for k in range(1, n_cc):
            if int(st[k, cv2.CC_STAT_AREA]) >= min_keep:
                keep |= lbl == k
        out[~keep] = 0
    a = out[:, :, 3].astype(np.float32)
    hi = 185.0 if is_chain else 210.0
    lo = 8.0 if is_chain else 12.0
    a_crisp = (np.clip((a - lo) / max(hi - lo, 40.0), 0.0, 1.0) ** (0.76 if is_chain else 0.88)) * 255.0
    out[:, :, 3] = np.clip(a_crisp, 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 8] = 0
    return clean_fringe_bleed(out, alpha_cut=8, core_alpha=205)




