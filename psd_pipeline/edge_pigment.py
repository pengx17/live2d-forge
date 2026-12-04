from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from .io_utils import opaque_count


def clean_fringe_bleed(arr: np.ndarray, alpha_cut: int = 12, core_alpha: int = 232, radius: int = 3) -> np.ndarray:
    """
    Eliminate white/grey premultiplied edge halos from TransparentVAE & white-matte cutouts
    WITHOUT crossing crisp 1px dark ink outlines:
    - Uses a precise 3x3 (1px) eroded interior core so fine 1-2px ink linework is NEVER overwritten
      by pale interior skin/hair pigment!
    - Replaces RGB of semi-transparent fringe (`alpha < 215`) and gently decontaminates bright
      white-matte outer 1px rim pixels (`lum > core_lum + 14`) while preserving smooth sub-pixel AA.
    """
    out = arr.copy()
    a = out[:, :, 3]
    out[a < alpha_cut] = 0
    solid = (a >= core_alpha).astype(np.uint8)
    eroded = cv2.erode(solid * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
    # Fallback for ultra-thin features (straps, chains, lashes) where 3x3 erosion removes the stroke
    thin_solid = (a >= 210) & (~(cv2.dilate(eroded.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128))
    core = eroded | thin_solid
    if not np.any(core):
        core = a >= 180
    rim = (a >= alpha_cut) & (~core)
    if not np.any(core) or not np.any(rim):
        return out
    _, nearest_idx = ndimage.distance_transform_edt(~core, return_indices=True)
    bled_rgb = out[nearest_idx[0], nearest_idx[1], :3].astype(np.float32)
    orig_rgb = out[:, :, :3].astype(np.float32)

    # 1. Semi-transparent fringe (`alpha < 215`): ONLY pull down bright white-matte halo pixels
    #    (`lum_orig > lum_bled + 2.0`), NEVER overwrite crisp dark ink contours with paler interior skin/hair!
    lum_orig = orig_rgb.mean(axis=-1)
    lum_bled = bled_rgb.mean(axis=-1)
    semi = (a >= alpha_cut) & (a < 215) & (~core) & (lum_orig > lum_bled + 2.0)
    t_semi = np.clip((215.0 - a.astype(np.float32)) / max(215.0 - alpha_cut, 1.0), 0.0, 1.0)
    w_semi = np.where(semi, 0.45 + 0.52 * (t_semi ** 0.70), 0.0)

    # 2. Outer 1px rim (`alpha >= 215`, not in eroded core): ONLY pull down bright white-matte halo
    #    where rim pixel is noticeably brighter than interior (NEVER alters dark ink outlines!)
    outer_op = (a >= 215) & (~core)
    white_halo = outer_op & ((lum_orig - lum_bled) > 14.0)
    w_halo = np.where(white_halo, np.clip((lum_orig - lum_bled - 12.0) / 30.0, 0.0, 0.88), 0.0)

    w_eff = np.maximum(w_semi, w_halo)
    for c in range(3):
        out[:, :, c] = np.clip(orig_rgb[:, :, c] * (1.0 - w_eff) + bled_rgb[:, :, c] * w_eff, 0, 255).astype(np.uint8)
    return out


def guided_filter_alpha(guide_rgb: np.ndarray, alpha_f: np.ndarray, radius: int = 3, eps: float = 2.5e-3) -> np.ndarray:
    """
    100% general edge-aware Color Guided Filter (He et al. ECCV 2010):
    Snaps blurry/sawtooth See-through alpha transitions cleanly onto the exact sub-pixel
    brushstroke & ink edges of the original painting (`guide_rgb`), with smooth anti-aliasing!
    """
    I = guide_rgb.astype(np.float32) / 255.0
    p = alpha_f.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_Ir = cv2.boxFilter(I[:, :, 0], -1, ksize)
    mean_Ig = cv2.boxFilter(I[:, :, 1], -1, ksize)
    mean_Ib = cv2.boxFilter(I[:, :, 2], -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)

    cov_Irp = cv2.boxFilter(I[:, :, 0] * p, -1, ksize) - mean_Ir * mean_p
    cov_Igp = cv2.boxFilter(I[:, :, 1] * p, -1, ksize) - mean_Ig * mean_p
    cov_Ibp = cv2.boxFilter(I[:, :, 2] * p, -1, ksize) - mean_Ib * mean_p

    var_rr = cv2.boxFilter(I[:, :, 0] * I[:, :, 0], -1, ksize) - mean_Ir * mean_Ir + eps
    var_rg = cv2.boxFilter(I[:, :, 0] * I[:, :, 1], -1, ksize) - mean_Ir * mean_Ig
    var_rb = cv2.boxFilter(I[:, :, 0] * I[:, :, 2], -1, ksize) - mean_Ir * mean_Ib
    var_gg = cv2.boxFilter(I[:, :, 1] * I[:, :, 1], -1, ksize) - mean_Ig * mean_Ig + eps
    var_gb = cv2.boxFilter(I[:, :, 1] * I[:, :, 2], -1, ksize) - mean_Ig * mean_Ib
    var_bb = cv2.boxFilter(I[:, :, 2] * I[:, :, 2], -1, ksize) - mean_Ib * mean_Ib + eps

    # Analytic 3x3 symmetric covariance inverse per pixel
    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rg * var_rb - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg
    det = np.maximum(var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb, 1e-10)

    a_r = (inv_rr * cov_Irp + inv_rg * cov_Igp + inv_rb * cov_Ibp) / det
    a_g = (inv_rg * cov_Irp + inv_gg * cov_Igp + inv_gb * cov_Ibp) / det
    a_b = (inv_rb * cov_Irp + inv_gb * cov_Igp + inv_bb * cov_Ibp) / det
    b = mean_p - a_r * mean_Ir - a_g * mean_Ig - a_b * mean_Ib

    q = (
        cv2.boxFilter(a_r, -1, ksize) * I[:, :, 0]
        + cv2.boxFilter(a_g, -1, ksize) * I[:, :, 1]
        + cv2.boxFilter(a_b, -1, ksize) * I[:, :, 2]
        + cv2.boxFilter(b, -1, ksize)
    )
    return np.clip(q, 0.0, 1.0)


def refine_layer_edges_with_orig(
    layer: np.ndarray,
    orig_arr: np.ndarray,
    front_occ: Optional[np.ndarray] = None,
    radius: int = 3,
    eps: float = 2.2e-3,
    band_px: int = 4,
) -> np.ndarray:
    """
    Refine ONLY the unoccluded boundary band of `layer` using `orig_arr`'s crisp oil-painted RGB
    via edge-aware Guided Filter: turns fuzzy/sawtooth See-through cuts into razor-crisp,
    sub-pixel anti-aliased layer borders without touching occluded tucked interior!
    """
    if opaque_count(layer) < 120:
        return layer
    a_f = layer[:, :, 3].astype(np.float32) / 255.0
    # Compute boundary band strictly around the layer's actual alpha transition
    m_bin = (a_f > 0.08).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    dil = cv2.dilate(m_bin, k, iterations=1) > 128
    ero = cv2.erode(m_bin, k, iterations=1) > 128
    band = dil & (~ero) & (orig_arr[:, :, 3] > 20)
    if front_occ is not None:
        occ_pad = cv2.dilate(front_occ.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
        band &= ~occ_pad
    if int(band.sum()) < 40:
        return layer
    q = guided_filter_alpha(orig_arr[:, :, :3], a_f, radius=radius, eps=eps)
    # Gently sharpen only the fuzzy mid-transition (`0.12..0.88`) without aliasing
    q_clean = np.clip((q - 0.05) / 0.90, 0.0, 1.0)
    w_band = cv2.GaussianBlur(band.astype(np.float32), (5, 5), 1.1)
    # Never create pixels completely outside the dilated source band
    w_band *= dil.astype(np.float32)
    a_new = a_f * (1.0 - w_band * 0.85) + q_clean * (w_band * 0.85)
    # Never resurrect already-transparent (`a_f < 0.08`) ghost pixels outside the source layer,
    # whose stale RGB often holds occluding hair or adjacent garments!
    a_new = np.where(a_f < 0.08, np.minimum(a_new, a_f), a_new)
    # Never let the 7x7 guided filter dilute thin 2-4px wispy strands that exist in BOTH `layer` and `orig`!
    orig_a_f = orig_arr[:, :, 3].astype(np.float32) / 255.0
    a_new = np.where((a_f > 0.20) & (orig_a_f > 0.15), np.maximum(a_new, np.minimum(a_f, np.clip(orig_a_f * 1.45, 0.0, 1.0))), a_new)
    out = layer.copy()
    out[:, :, 3] = np.clip(a_new * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 8] = 0
    return out




def resolve_overlap_by_orig(
    front: np.ndarray,
    back: np.ndarray,
    orig_arr: np.ndarray,
    margin: float = 10.0,
    tuck_erode: int = 2,
    extra_occluder: Optional[np.ndarray] = None,
    propagate_occluder: Optional[np.ndarray] = None,
    strip_thin_inside: bool = False,
) -> np.ndarray:
    """
    Where `front` sits above `back` in painter's order, erase occluded/fog pixels from `front`
    where `back` clearly matches `orig_arr` better than `front` (e.g. See-through's grey-fog legs
    on `topwear` covering `bottomwear`, or bare upper-arm skin on `handwear` covering off-shoulder sleeves).
    Positive `tuck_erode` keeps a small margin on `front`; negative `tuck_erode` dilates the erase mask
    inside `back` so zero thin 2px cut-outline sliver remains. `propagate_occluder` (e.g. front/side hair
    covering `orig`) resolves occluded overlap pixels via nearest-evidence Voronoi propagation from
    adjacent unoccluded `back_wins` vs `front_wins` regions.
    """
    if opaque_count(front) < 100 or opaque_count(back) < 100:
        return front
    ov_all = (front[:, :, 3] > 25) & (back[:, :, 3] > 100)
    ov = ov_all & (orig_arr[:, :, 3] > 120)
    if extra_occluder is not None:
        ov &= ~extra_occluder
    if propagate_occluder is not None:
        ov &= ~propagate_occluder
    if int(ov.sum()) < 80:
        return front
    orig_f3 = orig_arr[:, :, :3].astype(np.float32)
    d_front = np.linalg.norm(orig_f3 - front[:, :, :3].astype(np.float32), axis=-1)
    d_back = np.linalg.norm(orig_f3 - back[:, :, :3].astype(np.float32), axis=-1)
    # Also catch semi-transparent fog on `front` sitting over opaque `back`
    back_wins = ov & (((d_back + margin) < d_front) | ((front[:, :, 3] < 210) & (d_back < d_front + 6.0)))
    front_wins = ov & ((d_front + margin) < d_back) & (front[:, :, 3] >= 210)
    bw_core = cv2.morphologyEx(
        back_wins.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    ) > 128
    if int(back_wins.sum()) < 120 or (int(bw_core.sum()) < 160 and int(front_wins.sum()) > int(back_wins.sum()) * 6):
        return front
    # Voronoi nearest-evidence propagation across hair/foreground-occluded overlap pixels:
    # prevents ragged leftover skin islands underneath swaying side-locks (`右横髪`/`左横髪`),
    # while requiring a deep solid interior `bw_deep` (e.g. a real tucked-over corset/skirt, NOT a 3px vest-hem shadow)
    # so resting fingers over a pointed vest hem NEVER carve rectangular bites into `topwear`!
    if propagate_occluder is not None:
        occ_ov = ov_all & propagate_occluder
        bw_deep = (
            cv2.erode(bw_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        )
        if np.any(occ_ov) and int(bw_deep.sum()) >= 120:
            dist_b = ndimage.distance_transform_edt(~bw_core)
            if np.any(front_wins):
                dist_f = ndimage.distance_transform_edt(~front_wins)
                back_wins |= occ_ov & ((dist_b + 3.0) < dist_f)
            else:
                back_wins |= occ_ov & (dist_b <= 64.0)
    bw_u8 = back_wins.astype(np.uint8) * 255
    bw_u8 = cv2.morphologyEx(bw_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Drop tiny scattered outline-matching specks (<120px) BEFORE morphological closing/dilation so
    # 2px dark finger contours resting on a dark corset never get bridged into sawtooth teeth!
    n_bwc, bwc_lbl, bwc_st, _ = cv2.connectedComponentsWithStats(bw_u8, connectivity=8)
    if n_bwc > 1:
        bw_filt = np.zeros_like(bw_u8)
        for kb in range(1, n_bwc):
            if int(bwc_st[kb, cv2.CC_STAT_AREA]) >= 120:
                bw_filt[bwc_lbl == kb] = 255
        bw_u8 = bw_filt
    bw_u8 = cv2.morphologyEx(bw_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    # Also sweep any residual `front` pixels inside `extra_occluder` that sit below the top of the winning back region
    if extra_occluder is not None and np.any(bw_u8 > 128):
        bys_w = np.where(bw_u8 > 128)[0]
        y_win_top = int(np.percentile(bys_w, 8))
        below_hand = extra_occluder & (back[:, :, 3] > 100) & (np.arange(front.shape[0])[:, None] >= y_win_top)
        bw_u8[below_hand] = 255
        bw_u8 = cv2.morphologyEx(bw_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    # Fill small interior holes inside the winning back region (e.g. bright highlight fold matching front's grey),
    # while strictly NEVER biting into crisp unoccluded `front_wins` garment hems (e.g. pointed V-cut vest tips)!
    bw_u8 = (ndimage.binary_fill_holes(bw_u8 > 128).astype(np.uint8) * 255) & ((back[:, :, 3] > 80).astype(np.uint8) * 255)
    fw_pad = cv2.dilate(front_wins.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
    bw_u8[fw_pad] = 0
    if tuck_erode > 0:
        bw_u8 = cv2.erode(bw_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tuck_erode + 1, 2 * tuck_erode + 1)), iterations=1)
    elif tuck_erode < 0:
        d_rad = -tuck_erode
        bw_u8 = cv2.dilate(bw_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_rad + 1, 2 * d_rad + 1)), iterations=1)
        # Clamp dilation strictly inside opaque `back` (never bite into outer exposed arm silhouette!)
        bw_u8 &= ((back[:, :, 3] > 60).astype(np.uint8) * 255)
    bw_soft = cv2.GaussianBlur(bw_u8.astype(np.float32) / 255.0, (5, 5), 1.2)
    bw_soft = np.where(front_wins, 0.0, bw_soft)
    out = front.copy()
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * (1.0 - bw_soft), 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 6] = 0
    if strip_thin_inside:
        # Strip leftover thin outline slivers/islands of `front` stranded completely inside solid `back`,
        # while strictly protecting crisp unoccluded `front_wins` thin accessories (e.g. hanging gold waist chains!).
        rem_in = (out[:, :, 3] > 10) & (back[:, :, 3] > 130)
        if np.any(rem_in):
            # Morphological opening removes <=5px-wide hairline slivers & hollow 2px cut-rings while preserving solid sleeves/hands
            k_sliver = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            thick_in = cv2.morphologyEx(rem_in.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_sliver) > 128
            # Keep pixels connected to outside-of-back solid arm/sleeve, thick interior regions, OR confirmed `front_wins`!
            outside_solid = (out[:, :, 3] > 30) & (back[:, :, 3] <= 130)
            keep_seed = outside_solid | thick_in | fw_pad
            # Only drop thin slivers that are NOT part of a thick interior region and sit adjacent to erased zone
            thin_sliver = rem_in & (~thick_in)
            if np.any(thin_sliver):
                erased_near = cv2.dilate((bw_u8 > 128).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1) > 128
                drop_m = thin_sliver & erased_near
                # Also drop isolated disconnected islands wholly inside `back` that are small (<300px) OR redundant
                # where `back` already renders `orig` seamlessly (e.g. detached bare-shoulder skin caps on `handwear`!)
                n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats((out[:, :, 3] > 10).astype(np.uint8), connectivity=8)
                for lbl in range(1, n_cc):
                    area_c = int(cc_st[lbl, cv2.CC_STAT_AREA])
                    comp = cc_lbl == lbl
                    in_back_frac = float((comp & (back[:, :, 3] > 100)).sum()) / max(area_c, 1)
                    if area_c < 300 and in_back_frac > 0.75:
                        drop_m |= comp
                    elif area_c < 8000 and in_back_frac > 0.80:
                        unocc_c = comp & (back[:, :, 3] > 100) & (orig_arr[:, :, 3] > 120)
                        if propagate_occluder is not None:
                            unocc_c &= ~propagate_occluder
                        if int(unocc_c.sum()) > 30 and float(np.median(d_back[unocc_c])) < 24.0:
                            drop_m |= comp
                if np.any(drop_m):
                    drop_dil = cv2.dilate(drop_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                    drop_w = cv2.GaussianBlur(drop_dil.astype(np.float32) / 255.0, (5, 5), 1.0)
                    # Only fade inside `back`
                    drop_w *= (back[:, :, 3] > 80).astype(np.float32)
                    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * (1.0 - drop_w), 0, 255).astype(np.uint8)
                    out[out[:, :, 3] < 6] = 0
    return out

def restore_orig_pigment(
    layer: np.ndarray,
    orig_arr: np.ndarray,
    occluder_mask: np.ndarray,
    direct_blend: float = 0.82,
    lab_shift: bool = True,
    occ_k: int = 5,
    solid_alpha: int = 120,
    reject_interior_foreign: bool = False,
    harmonize_occluded: bool = False,
) -> np.ndarray:
    """
    Restore authentic original painting pigment & crisp brushwork onto layers where See-through's
    LayerDiff slightly shifted hue/saturation, while keeping inpainted pixels intact under occluders.
    When `reject_interior_foreign=True` (used on `topwear` where hair/jewelry drape over bare skin),
    rejects ONLY large low-frequency foreign patches strictly in the eroded interior (area>=20px,
    dist_from_edge>=4px) and locally tone-matches the bare skin so ZERO outer ink outlines are ever
    blunted and ZERO grey ring forms on bare shoulders!
    When `harmonize_occluded=True` (used on `face`), propagates the smooth 2D local color/luminance
    offset from visible cheek/chin skin into occluded mouth/eye regions so ZERO pale blotch remains!
    """
    if opaque_count(layer) < 40:
        return layer
    out = layer.copy()
    solid = (out[:, :, 3] >= solid_alpha) & (orig_arr[:, :, 3] >= 180)
    if occ_k > 0:
        occ_dil = cv2.dilate(occluder_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (occ_k, occ_k)), iterations=1) > 128
    else:
        occ_dil = occluder_mask
    vis = solid & (~occ_dil)
    if int(vis.sum()) < 25:
        return out
    rgb_f = out[:, :, :3].astype(np.float32)
    orig_f3 = orig_arr[:, :, :3].astype(np.float32)
    if lab_shift:
        lab_l = cv2.cvtColor(out[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_o = cv2.cvtColor(orig_arr[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        for ch in (1, 2):
            delta = float(np.median(lab_o[vis, ch] - lab_l[vis, ch]))
            lab_l[:, :, ch] = np.clip(lab_l[:, :, ch] + delta * 0.90, 0.0, 255.0)
        dL = float(np.median(lab_o[vis, 0] - lab_l[vis, 0]))
        lab_l[:, :, 0] = np.clip(lab_l[:, :, 0] + dL * (0.85 if harmonize_occluded else 0.40), 0.0, 255.0)
        rgb_f = cv2.cvtColor(lab_l.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    if harmonize_occluded:
        vis_f = vis.astype(np.float32)
        w_den = np.maximum(cv2.GaussianBlur(vis_f, (41, 41), 12.0), 1e-3)
        for ch in range(3):
            diff_ch = (orig_f3[:, :, ch] - rgb_f[:, :, ch]) * vis_f
            loc_off = np.clip(cv2.GaussianBlur(diff_ch, (41, 41), 12.0) / w_den, -28.0, 28.0)
            rgb_f[:, :, ch] = np.clip(rgb_f[:, :, ch] + loc_off * 0.92, 0.0, 255.0)

    foreign_w = np.zeros((out.shape[0], out.shape[1]), dtype=np.float32)
    if reject_interior_foreign:
        dist_in = cv2.distanceTransform((out[:, :, 3] > 60).astype(np.uint8), cv2.DIST_L2, 5)
        interior = vis & (dist_in >= 4.0)
        rgb_blur = cv2.GaussianBlur(rgb_f, (11, 11), 3.0)
        orig_blur = cv2.GaussianBlur(orig_f3, (11, 11), 3.0)
        blur_diff = np.linalg.norm(rgb_blur - orig_blur, axis=-1)
        surf_diff = np.linalg.norm(rgb_f - orig_f3, axis=-1)
        # Only guard interior foreign leaks closely adjacent to an actual occluder OR on low-chroma bare skin
        # (never mistake saturated yellow/gold cloth for bare skin or block restoring crisp garment details!)
        near_occ = cv2.dilate(occ_dil.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
        lum_l = rgb_f.mean(axis=-1)
        rb_diff = rgb_f[:, :, 0] - rgb_f[:, :, 2]
        gb_diff = rgb_f[:, :, 1] - rgb_f[:, :, 2]
        is_bare_skin = (lum_l > 160.0) & (rb_diff >= 6.0) & (rb_diff <= 60.0) & (gb_diff <= 30.0) & ((rgb_f[:, :, 0] - rgb_f[:, :, 1]) >= 2.0)
        cand = interior & (near_occ | is_bare_skin) & (blur_diff > 26.0) & (surf_diff > 24.0)
        if np.any(cand):
            n_fc, fc_lbl, fc_st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
            big_f = np.zeros((out.shape[0], out.shape[1]), dtype=bool)
            for k in range(1, n_fc):
                if int(fc_st[k, cv2.CC_STAT_AREA]) >= 20:
                    big_f |= (fc_lbl == k)
            if np.any(big_f):
                f_u8 = cv2.morphologyEx(big_f.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                f_u8 = cv2.dilate(f_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
                ring = (cv2.dilate(f_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)), iterations=1) > 128) & (~(f_u8 > 128)) & interior & (surf_diff < 22.0)
                if int(ring.sum()) >= 60:
                    loc_delta = np.clip(np.median(orig_f3[ring] - rgb_f[ring], axis=0), -24.0, 24.0)
                    rgb_f = np.clip(rgb_f + loc_delta[None, None, :] * (cv2.GaussianBlur(f_u8.astype(np.float32) / 255.0, (15, 15), 4.0)[:, :, None]), 0.0, 255.0)
                foreign_w = cv2.GaussianBlur(f_u8.astype(np.float32) / 255.0, (9, 9), 2.2)

    vis_blur_k = (11, 11) if harmonize_occluded else (3, 3)
    vis_blur_s = 3.0 if harmonize_occluded else 0.7
    vis_w = (
        cv2.GaussianBlur(vis.astype(np.float32), vis_blur_k, vis_blur_s)
        * (out[:, :, 3] >= max(30, solid_alpha - 20)).astype(np.float32)
        * np.clip(1.0 - foreign_w * 1.15, 0.0, 1.0)
        * direct_blend
    )
    for c in range(3):
        out[:, :, c] = np.clip(rgb_f[:, :, c] * (1.0 - vis_w) + orig_f3[:, :, c] * vis_w, 0, 255).astype(np.uint8)
    return out



def ensure_contact_underlap(
    upper: np.ndarray,
    lower: np.ndarray,
    tuck_px: int = 10,
    erode_contact_px: int = 2,
    blend_upper_rgb: float = 0.0,
    downward_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    pre_lm = lower[:, :, 3] > 140
    if opaque_count(upper) < 80 or int(pre_lm.sum()) < 40:
        return lower, pre_lm, 1.0
    um = upper[:, :, 3] > 60
    um_solid = upper[:, :, 3] > 180
    pre_occ_frac = float((pre_lm & um_solid).sum()) / max(int(pre_lm.sum()), 1)
    k_touch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    contact_seed = pre_lm & (cv2.dilate(um.astype(np.uint8) * 255, k_touch, iterations=1) > 128)
    if int(contact_seed.sum()) < 15:
        return lower, pre_lm, pre_occ_frac
    # Sample strictly from clean non-ink interior pixels near `upper` so dark 2-3px painted contours
    # are NEVER nearest-neighbor extruded into black stripes/dots underneath `upper`!
    src_er = max(erode_contact_px + 2, 4)
    near_u = cv2.dilate(um.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * src_er + 5, 2 * src_er + 5)), iterations=1) > 128
    lm_er = cv2.erode(pre_lm.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * src_er + 1, 2 * src_er + 1)), iterations=1) > 128
    lower_f3 = lower[:, :, :3].astype(np.float32)
    lower_lum = lower_f3.mean(axis=-1)
    # Local luminance baseline inside `pre_lm` to reject dark 1-3px ink contours along the contact rim
    lm_f = pre_lm.astype(np.float32)
    den_l = np.maximum(cv2.GaussianBlur(lm_f, (17, 17), 5.0), 1e-4)
    loc_lum = cv2.GaussianBlur(lower_lum * lm_f, (17, 17), 5.0) / den_l
    not_dark_ink = (loc_lum - lower_lum) < 22.0
    lower_src = pre_lm & ((~near_u) | (lm_er & not_dark_ink))
    if int(lower_src.sum()) < 20:
        lower_src = pre_lm & ((~near_u) | lm_er)
    if int(lower_src.sum()) < 20:
        lower_src = pre_lm

    dist_src, nn_idx = ndimage.distance_transform_edt(~lower_src, return_indices=True)
    dist_pre = ndimage.distance_transform_edt(~pre_lm)
    contact_reach = cv2.dilate(contact_seed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tuck_px + 3, 2 * tuck_px + 3)), iterations=1) > 128
    # Grow underlap STRICTLY underneath opaque `upper` (`um_inner`) and bridge the 2px contact trench
    # (`seam_bridge`) right along `pre_lm` under `um` so `lower` NEVER has a 2px transparent crack
    # between `pre_lm` and `grow_zone` when `dissolve_internal_skin_seam` softens `upper`'s edge!
    um_inner = cv2.erode(um_solid.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
    seam_bridge = (dist_pre <= 3.5) & contact_reach & um
    grow_raw = (((dist_pre <= float(tuck_px)) & contact_reach & um_inner) | seam_bridge) & (~pre_lm)
    if downward_only:
        csum = np.cumsum(pre_lm.astype(np.int32), axis=0)
        h_l = pre_lm.shape[0]
        if h_l > tuck_px + 1:
            shifted = np.vstack([np.zeros((tuck_px + 1, pre_lm.shape[1]), dtype=np.int32), csum[: -(tuck_px + 1)]])
        else:
            shifted = np.zeros_like(csum)
        down_reach = (csum - shifted) > 0
        grow_raw = grow_raw & down_reach
        grow_u8 = cv2.morphologyEx(grow_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
        grow_zone = (grow_u8 > 128) & (~pre_lm) & um & down_reach
    else:
        grow_u8 = cv2.morphologyEx(grow_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        grow_zone = (grow_u8 > 128) & (~pre_lm) & um
    # Also smoothly soften any dark cut-rim strictly HIDDEN deep inside `um_inner` (never exposed!)
    hidden_rim = pre_lm & (~lower_src) & um_inner
    if int(grow_zone.sum()) < 10 and int(hidden_rim.sum()) < 10:
        return lower, pre_lm, pre_occ_frac

    ext_rgb = lower[nn_idx[0], nn_idx[1], :3].astype(np.float32)
    ext_rgb = cv2.GaussianBlur(ext_rgb, (5, 5), 1.1)
    if blend_upper_rgb > 0.0:
        t_u = np.clip((dist_pre - 2.0) / max(float(tuck_px) - 2.0, 3.0), 0.0, 1.0) * um_solid.astype(np.float32)
        ext_rgb = ext_rgb * (1.0 - blend_upper_rgb * t_u[:, :, None]) + upper[:, :, :3].astype(np.float32) * (blend_upper_rgb * t_u[:, :, None])
    tuck_a = np.clip(1.0 - np.maximum(dist_pre - max(float(tuck_px) - 3.0, 2.0), 0.0) / 3.2, 0.0, 1.0)
    # Keep `pre_lm` at 1.0 during GaussianBlur so blurring NEVER dips alpha to 0.5 along the
    # `pre_lm` <-> `grow_zone` seam (which otherwise creates a 1px dark hairline crack on dark bg!).
    tuck_a_src = np.where(pre_lm, 1.0, np.where(grow_zone, tuck_a, 0.0)).astype(np.float32)
    tuck_a = cv2.GaussianBlur(tuck_a_src, (3, 3), 0.7)
    seam_seal = pre_lm & (cv2.dilate(grow_zone.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128)
    out_l = lower.copy()
    write_rgb = grow_zone | hidden_rim
    for c in range(3):
        out_l[:, :, c] = np.where(write_rgb, np.clip(ext_rgb[:, :, c], 0, 255).astype(np.uint8), out_l[:, :, c])
    out_l[:, :, 3] = np.where(grow_zone | seam_seal, np.maximum(out_l[:, :, 3], np.clip(tuck_a * 255.0, 0, 255).astype(np.uint8)), out_l[:, :, 3])
    return out_l, pre_lm, pre_occ_frac

def dissolve_internal_skin_seam(
    upper: np.ndarray,
    lower: np.ndarray,
    pre_lm: np.ndarray,
    pre_occ_frac: float,
    orig_arr: np.ndarray,
    occ_mask: np.ndarray,
    band_px: int = 5,
    blur_k: int = 5,
) -> np.ndarray:
    if pre_occ_frac >= 0.55 or opaque_count(upper) < 100 or opaque_count(lower) < 40:
        return upper
    fm = (upper[:, :, 3] > 20).astype(np.uint8)
    dist_edge = cv2.distanceTransform(fm, cv2.DIST_L2, 5)
    # Restrict strictly to the ORIGINAL contact segment where `pre_lm` met `upper` (never spills past jawline/temple!)
    pre_contact = cv2.dilate(pre_lm.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
    edge_band = (fm > 0) & (dist_edge <= float(band_px)) & (lower[:, :, 3] > 175) & pre_contact
    if int(edge_band.sum()) < 16:
        return upper
    # Verify BOTH `lower` AND `upper`'s nearby interior are matching warm bare skin AND `orig_arr` has NO real
    # artist-painted dark ink contour or crisp fabric fold right at the seam (never melts cream/ivory sleeves over blouses!).
    lower_f3 = lower[:, :, :3].astype(np.float32)
    lower_lum = lower_f3.mean(axis=-1)
    lower_skin = (lower_f3[:, :, 0] >= lower_f3[:, :, 2] - 4.0) & (lower_lum >= 140.0)
    up_inner = (fm > 0) & (dist_edge >= 3.0) & (dist_edge <= float(band_px) + 5.0)
    if int(up_inner.sum()) < 20:
        return upper
    _, nn_up = ndimage.distance_transform_edt(~up_inner, return_indices=True)
    up_near_rgb = upper[nn_up[0], nn_up[1], :3].astype(np.float32)
    up_near_lum = up_near_rgb.mean(axis=-1)
    up_skin = (up_near_rgb[:, :, 0] >= up_near_rgb[:, :, 2] - 4.0) & (up_near_lum >= 140.0) & (np.abs(up_near_lum - lower_lum) < 52.0)

    orig_f3 = orig_arr[:, :, :3].astype(np.float32)
    orig_lum = orig_f3.mean(axis=-1)
    orig_gray = cv2.cvtColor(orig_arr[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    orig_loc = cv2.GaussianBlur(orig_gray, (15, 15), 4.0)
    gx = cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1, ksize=3)
    orig_contour = (((orig_loc - orig_gray) > 16.0) | (np.hypot(gx, gy) > 45.0)) & (~occ_mask) & (orig_arr[:, :, 3] > 120)
    painted_seam_guard = cv2.dilate(orig_contour.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128

    orig_ok = ((orig_lum >= 135.0) & (~painted_seam_guard)) | occ_mask
    skin_seam = edge_band & lower_skin & up_skin & orig_ok
    if int(skin_seam.sum()) < 12:
        return upper
    seam_dil = cv2.dilate(skin_seam.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
    seam_w = cv2.GaussianBlur(seam_dil.astype(np.float32), (blur_k, blur_k), blur_k * 0.28)
    # Never bleed dissolve weight back onto a real painted garment edge
    seam_w *= (~painted_seam_guard).astype(np.float32)
    ramp = np.clip((dist_edge - 1.6) / max(float(band_px) - 1.6, 1.8), 0.0, 1.0)
    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    eff_mult = 1.0 - seam_w * (1.0 - ramp)
    out_u = upper.copy()
    out_u[:, :, 3] = np.clip(out_u[:, :, 3].astype(np.float32) * eff_mult, 0, 255).astype(np.uint8)
    out_u[out_u[:, :, 3] < 4] = 0
    return out_u

