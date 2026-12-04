from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from scipy import ndimage

from .edge_pigment import clean_fringe_bleed
from .io_utils import opaque_count


def _skin_mask(arr: np.ndarray, sk_ab: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2HSV)
    rgb = arr[:, :, :3].astype(np.float32)
    return (
        (arr[:, :, 3] > 20)
        & (np.linalg.norm(lab[:, :, 1:3] - sk_ab[None, None, :], axis=-1) < 18.0)
        & (rgb[:, :, 0] > rgb[:, :, 1] + 4.0)
        & (rgb[:, :, 0] > rgb[:, :, 2] + 8.0)
        & (lab[:, :, 0] > 105.0)
        & (hsv[:, :, 1] < 92)
    )


def resolve_sleeveless_shoulders(
    L: Dict[str, np.ndarray],
    orig: np.ndarray,
    hygiene: Dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Single-Owner Visible Pixel + Motion-Envelope Underlap pass for sleeveless bare shoulders.

    When See-through paints an isolated lateral bare-shoulder / armpit lobe onto stationary `topwear`
    outside a non-skin garment armhole strap while also painting the bare arm onto moving `handwear`,
    leaving both intact causes a mid-shoulder alpha seam and a stationary armpit flap during arm swing.

    This pass:
      1. Detects strictly lateral bare-shoulder skin lobes on `topwear` that overlap `handwear` bare skin
         and are isolated from the central sternum/neck by solid non-skin garment fabric (never touching
         halter/strapless collarbones or cream sleeved blouses).
      2. Transfers 100% of each lobe (including enclosed armpit shadow/crease pixels) plus a smooth 14px
         medial underlap tuck behind the armhole strap onto `handwear` (`腕`), making the shoulder+arm
         one continuous skin surface.
      3. Erases the exposed lateral bare-shoulder lobe completely from stationary `topwear` (`上衣`),
         preserving the garment's crisp armhole strap and outer ink line untouched.
    """
    H, W = orig.shape[:2]
    empty = np.zeros((H, W), dtype=bool)
    if opaque_count(L["topwear"]) < 300 or opaque_count(L["handwear"]) < 300 or opaque_count(L["face"]) < 200:
        return empty, empty

    tw = L["topwear"]
    hw = L["handwear"]
    fc = L["face"]
    nk = L["neck"]

    fc_solid = fc[:, :, 3] > 180
    fys, fxs = np.where(fc_solid)
    if len(fxs) < 20:
        return empty, empty
    fw = float(fxs.max() - fxs.min())
    fcx = 0.5 * float(fxs.min() + fxs.max())
    nys, nxs = np.where(nk[:, :, 3] > 120)
    ncx = 0.5 * float(nxs.min() + nxs.max()) if len(nxs) >= 20 else fcx

    fc_lab = cv2.cvtColor(fc[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    sk_ab = np.median(fc_lab[fc_solid, 1:3], axis=0)

    tw_sk = _skin_mask(tw, sk_ab)
    hw_sk = _skin_mask(hw, sk_ab)
    tw_nonsk = (tw[:, :, 3] > 140) & (~tw_sk)
    if int(tw_sk.sum()) < 150 or int(tw_nonsk.sum()) < 800:
        return empty, empty

    ov_sk = (
        tw_sk
        & hw_sk
        & (hw[:, :, 3] > 30)
        & (np.linalg.norm(tw[:, :, :3].astype(np.float32) - hw[:, :, :3].astype(np.float32), axis=-1) < 46.0)
    )
    if int(ov_sk.sum()) < 60:
        return empty, empty

    nk_dil = (
        cv2.dilate((nk[:, :, 3] > 120).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        > 128
    )

    n_c, lbl, st_c, _ = cv2.connectedComponentsWithStats(tw_sk.astype(np.uint8), connectivity=8)
    raw_lobes = np.zeros((H, W), dtype=bool)
    for k in range(1, n_c):
        area = int(st_c[k, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        comp = lbl == k
        ov_px = int((comp & ov_sk).sum())
        if ov_px < 60 or (float(ov_px) / float(area)) < 0.22:
            continue
        ys, xs = np.where(comp)
        if float(np.min(np.abs(xs - ncx))) < 0.18 * fw:
            continue
        if int((comp & nk_dil).sum()) >= 20:
            continue
        # Verify a genuine solid non-skin garment collar/strap separates this lobe's upper 35% from the midline
        # (cleanly distinguishes sleeveless armhole vests from halter/strapless bare collarbones with thin chains!)
        y_top0 = int(ys.min())
        y_top1 = int(ys.min() + max(12, 0.35 * (ys.max() - ys.min())))
        is_left = float(xs.mean()) < ncx
        x_in = int(xs.max()) if is_left else int(xs.min())
        x_a, x_b = (x_in, int(ncx)) if is_left else (int(ncx), x_in)
        if x_b <= x_a + 6:
            continue
        row_garment_w = tw_nonsk[y_top0 : y_top1 + 1, x_a : x_b + 1].sum(axis=1)
        barrier_frac = float((row_garment_w >= 14).mean()) if len(row_garment_w) else 0.0
        if barrier_frac < 0.70:
            continue
        comp_d = (
            cv2.dilate(comp.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        )
        if int((comp_d & tw_nonsk).sum()) < 100:
            continue
        raw_lobes |= comp

    if not np.any(raw_lobes):
        return empty, empty

    # Absorb both warm shadowed armpit-crease skin (`tw`) AND pixels where `orig` itself is unambiguously bright
    # bare armpit skin (`orig_lum >= 180, R > B + 6`) even if See-through shifted piping RGB 2px into the armpit!
    tw_f_cr = tw[:, :, :3].astype(np.float32)
    tw_hsv_cr = cv2.cvtColor(tw[:, :, :3], cv2.COLOR_RGB2HSV)
    orig_f_cr = orig[:, :, :3].astype(np.float32)
    orig_lum_cr = orig_f_cr.mean(axis=-1)
    orig_hsv_cr = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2HSV)
    raw_cr_dil = cv2.dilate(raw_lobes.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
    armpit_crease = (
        raw_cr_dil
        & (~raw_lobes)
        & (tw[:, :, 3] > 20)
        & (
            (
                ((tw_f_cr[:, :, 0] - tw_f_cr[:, :, 2]) >= 12.0)
                & (tw_f_cr[:, :, 0] >= tw_f_cr[:, :, 1] + 4.0)
                & (tw_hsv_cr[:, :, 0] <= 26)
            )
            | (
                (orig[:, :, 3] > 180)
                & (orig_lum_cr >= 175.0)
                & ((orig_f_cr[:, :, 0] - orig_f_cr[:, :, 2]) >= 5.0)
                & (orig_f_cr[:, :, 0] >= orig_f_cr[:, :, 1])
                & (orig_hsv_cr[:, :, 0] <= 26)
                & (orig_hsv_cr[:, :, 1] <= 95)
            )
        )
    )
    if np.any(armpit_crease):
        raw_lobes = raw_lobes | armpit_crease

    # Absorb enclosed armpit shadow / crease pixels and outer semi-transparent skin fringes detached from main garment
    tw_present = tw[:, :, 3] > 16
    rem_tw = tw_present & (~raw_lobes)
    n_rem, rem_lbl, rem_st, _ = cv2.connectedComponentsWithStats(rem_tw.astype(np.uint8), connectivity=8)
    if n_rem <= 1:
        return empty, empty
    main_garment_id = 1 + int(np.argmax(rem_st[1:, cv2.CC_STAT_AREA]))
    main_garment = rem_lbl == main_garment_id

    # Absorb free-standing thin bare-shoulder top/outer rim-light outlines (e.g. cyan bounce-light highlight along
    # the top of the bare shoulder that failed warm-skin thresholds and hung off the collar strap as a thin whisker),
    # while NEVER biting into solid dark ink outlines or saturated garment armhole straps matching `orig`!
    garment_core = (
        cv2.morphologyEx(main_garment.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        > 128
    )
    orig_f3 = orig[:, :, :3].astype(np.float32)
    tw_f3 = tw[:, :, :3].astype(np.float32)
    orig_lum = orig_f3.mean(axis=-1)
    orig_hsv = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2HSV)
    if np.any(garment_core):
        dist_core = ndimage.distance_transform_edt(~garment_core)
        raw_near = (
            cv2.dilate(raw_lobes.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
        )
        # Protect genuine garment piping/straps that closely match `orig` (dark ink or vivid trim inside garment)
        d_tw_orig = np.linalg.norm(tw_f3 - orig_f3, axis=-1)
        is_orig_strap = (orig[:, :, 3] > 180) & (d_tw_orig < 26.0) & ((orig_lum < 140.0) | (orig_hsv[:, :, 1] >= 90))
        thin_whisker = main_garment & (dist_core > 4.5) & raw_near & (~is_orig_strap)
        if np.any(thin_whisker):
            main_garment = main_garment & (~thin_whisker)
            n_r2, r2_lbl, r2_st, _ = cv2.connectedComponentsWithStats(main_garment.astype(np.uint8), connectivity=8)
            if n_r2 > 1:
                main_garment = r2_lbl == (1 + int(np.argmax(r2_st[1:, cv2.CC_STAT_AREA])))

    # Protect `main_garment`'s crisp 1-2px dark/grey ink contour facing bare shoulder skin (e.g. curved bust outline &
    # armhole piping outer ink line) so erasing `lobe` from `topwear` NEVER shaves off the anime lineart!
    main_dil_ink = (
        cv2.dilate(main_garment.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
    )
    skin_lum_ref = float(np.median(orig_lum[raw_lobes & (orig[:, :, 3] > 180)])) if np.any(raw_lobes & (orig[:, :, 3] > 180)) else 215.0
    tw_dark_ink = (
        main_dil_ink
        & (~main_garment)
        & (tw[:, :, 3] > 35)
        & (orig[:, :, 3] > 160)
        & (orig_lum < min(188.0, skin_lum_ref - 16.0))
        & ((orig_f3[:, :, 0] - orig_f3[:, :, 2]) < 10.0)
        & ((tw_f3[:, :, 0] - tw_f3[:, :, 2]) < 12.0)
    )
    main_garment = main_garment | tw_dark_ink

    lobe = (tw_present & (~main_garment)).copy()
    # Keep only lobe components connected to confirmed raw_lobes (never drop unrelated lower garment tabs)
    lobe_seed = cv2.dilate(raw_lobes.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
    n_lb, lb_lbl, _, _ = cv2.connectedComponentsWithStats(lobe.astype(np.uint8), connectivity=8)
    lobe_clean = np.zeros((H, W), dtype=bool)
    for k in range(1, n_lb):
        c_k = lb_lbl == k
        if np.any(c_k & lobe_seed):
            lobe_clean |= c_k
    lobe = lobe_clean
    if int(lobe.sum()) < 150:
        return empty, empty

    # Build tight 12px medial underlap tuck strictly inside solid `main_garment` behind the crisp armhole strap,
    # staying at least 5px inward from empty background and outer vest edges and strictly above the armpit V-tip
    # so swinging arms NEVER expose a hanging fleshy armpit nub below the armhole!
    lobe_dil_tuck = (
        cv2.dilate(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 128
    )
    bg_empty = (tw[:, :, 3] < 20) & (hw[:, :, 3] < 20)
    near_bg = cv2.dilate(bg_empty.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
    main_inward = cv2.erode(main_garment.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
    main_contact = cv2.dilate(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
    tuck_m = lobe_dil_tuck & main_garment & (~lobe) & (~near_bg) & (main_inward | main_contact)
    # Keep `tuck_m` strictly inside `main_garment` AND never below `y_vtip` (so swinging arms NEVER expose
    # a peach lip below the piping), while bridging the entire medial skin-to-piping junction (`y <= y_vtip`)
    # behind the piping so outward arm swings NEVER open a dark wedge at the lower armhole bend!
    n_lt, lt_lbl, _, _ = cv2.connectedComponentsWithStats(lobe.astype(np.uint8), connectivity=8)
    for k in range(1, n_lt):
        c_k = lt_lbl == k
        ys_k, xs_k = np.where(c_k)
        if len(ys_k) < 30:
            continue
        y_vtip = int(ys_k.max())
        x0_k, x1_k = max(0, int(xs_k.min()) - 28), min(W, int(xs_k.max()) + 28)
        tuck_m[max(0, y_vtip + 1) : min(H, y_vtip + 42), x0_k:x1_k] = False
        # Close any narrow slot between `lobe` and `tuck_m` right behind the lower armhole piping (`y <= y_vtip`)
        apex_bridge = (
            (cv2.morphologyEx((lobe | tuck_m).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 128)
            & main_garment
            & (~lobe)
            & (~near_bg)
        )
        apex_bridge[max(0, y_vtip + 1) :, :] = False
        tuck_m |= apex_bridge
    # Final interior seam seal strictly inside `main_garment & (~near_bg)` above `y_vtip`
    lt_closed = cv2.morphologyEx((lobe | tuck_m).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
    tuck_m |= lt_closed & main_garment & (~lobe) & (~near_bg) & main_inward

    # Clean interior bare-skin source (eroded away from dark armhole lineart & outer edge) for medial tuck fill
    lobe_er = (
        cv2.erode(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
    )
    skin_src = lobe_er & tw_sk & (tw[:, :, 3] > 180)
    if int(skin_src.sum()) < 60:
        skin_src = lobe & tw_sk & (tw[:, :, 3] > 120)
    if int(skin_src.sum()) < 30:
        skin_src = lobe

    # Build unoccluded authentic skin RGB over `lobe`: use `orig` where no front hair/accessories cover it
    fg_over_sh = np.zeros((H, W), dtype=bool)
    for fk in ("bangs", "side_L", "side_R", "front_hair", "headwear", "headwear_L", "headwear_R", "earwear", "face"):
        if fk in L and L[fk].shape[:2] == (H, W):
            fg_over_sh |= L[fk][:, :, 3] > 20
    fg_over_sh = (
        cv2.dilate(fg_over_sh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
    )
    use_orig = lobe & (~fg_over_sh) & (orig[:, :, 3] > 180)
    lobe_rgb = tw[:, :, :3].astype(np.float32).copy()
    lobe_rgb[use_orig] = orig[use_orig, :3].astype(np.float32)

    # Smooth nearest-neighbor skin extrapolation into `tuck_m` (zero armhole piping or black ink bleed!)
    _, nn_idx = ndimage.distance_transform_edt(~skin_src, return_indices=True)
    tuck_rgb_raw = lobe_rgb[nn_idx[0], nn_idx[1]]
    tuck_rgb_sm = cv2.GaussianBlur(tuck_rgb_raw, (11, 11), 3.0)
    # Feather ONLY the inner contact rim of `lobe` touching `main_garment` (strictly away from outer silhouette
    # `near_bg` so the crisp outer dark anime ink line along the bare armpit is NEVER erased into a pale spur!)
    dist_to_garment = ndimage.distance_transform_edt(~main_garment)
    rim_w = np.where(lobe & (~near_bg) & (dist_to_garment <= 5.0), np.clip((5.0 - dist_to_garment) / 4.0, 0.0, 1.0), 0.0)
    lobe_rgb = lobe_rgb * (1.0 - rim_w[:, :, None]) + tuck_rgb_sm * rim_w[:, :, None]

    # Distance-ramped tuck alpha: 1.0 up to 6px behind armhole strap, feathering cleanly to 0 at 12px
    dist_from_lobe = ndimage.distance_transform_edt(~lobe)
    t = np.clip((dist_from_lobe - 6.0) / 6.0, 0.0, 1.0)
    tuck_a = (1.0 - t * t * (3.0 - 2.0 * t)) * tuck_m.astype(np.float32)

    # Fuse `(lobe | tuck_m)` cleanly into `L["handwear"]` (`腕`) with zero seam where shoulder meets lower arm
    hw_out = hw.copy()
    hw_a = hw[:, :, 3].astype(np.float32) / 255.0
    hw_rgb = hw[:, :, :3].astype(np.float32)
    lobe_a = np.where(lobe, tw[:, :, 3].astype(np.float32) / 255.0, 0.0)

    # Smoothly crossfade RGB over the lower rim where `lobe` meets continuing lower-arm `handwear`
    dist_inside_lobe = ndimage.distance_transform_edt(lobe)
    w_lobe_rgb = np.where(
        lobe & (hw_a > 0.25),
        np.clip(dist_inside_lobe / 6.0, 0.0, 1.0),
        np.where(lobe, 1.0, 0.0),
    )
    # Inside `lobe`, take max alpha so no hollow spots remain; blend RGB seamlessly into continuing arm
    new_a = np.where(lobe, np.maximum(hw_a, lobe_a), hw_a)
    new_rgb = hw_rgb * (1.0 - w_lobe_rgb[:, :, None]) + lobe_rgb * w_lobe_rgb[:, :, None]

    # Inside `tuck_m`, add tucked skin behind the armhole piping (keeping existing solid `hw` where already present)
    tuck_fill_w = np.where(tuck_m, np.clip((tuck_a - hw_a * 0.5) / 0.5, 0.0, 1.0), 0.0)
    # Strip ANY dark piping/garment ink outline baked onto `hw` (`腕`) inside `tuck_m` or right along the armhole contact rim:
    # if a pixel on `hw` near `main_garment` is much darker or farther from local skin, replace 100% with clean `tuck_rgb_sm`
    # inside `tuck_m | lobe`, and erase any dark piping remnant poking below `y_vtip` inside `main_garment`!
    skin_med_rgb = np.median(lobe_rgb[skin_src], axis=0).astype(np.float32)
    skin_med_lum = float(0.299 * skin_med_rgb[0] + 0.587 * skin_med_rgb[1] + 0.114 * skin_med_rgb[2])
    hw_lum = 0.299 * new_rgb[:, :, 0] + 0.587 * new_rgb[:, :, 1] + 0.114 * new_rgb[:, :, 2]
    hw_skin_d = np.linalg.norm(new_rgb - skin_med_rgb[None, None, :], axis=-1)
    is_dark_piping = (hw_lum < skin_med_lum - 30.0) | (hw_skin_d > 58.0)

    tuck_blend = np.where(tuck_m, np.where(is_dark_piping, 1.0, np.maximum(tuck_fill_w, 0.72 * tuck_a)), 0.0)
    new_a = np.where(tuck_m, np.maximum(new_a, tuck_a), new_a)
    new_rgb = np.where(
        tuck_m[:, :, None],
        new_rgb * (1.0 - tuck_blend[:, :, None]) + tuck_rgb_sm * tuck_blend[:, :, None],
        new_rgb,
    )
    # Scrub dark piping/outline pixels strictly along the inner armhole rim AWAY from empty sky (`~near_bg`)
    # so the outer dark anime ink contour of the bare armpit stays razor-crisp like `orig`!
    armhole_zone = cv2.dilate(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 128
    rim_dark = armhole_zone & (dist_to_garment <= 5.5) & (lobe | tuck_m) & (~near_bg) & is_dark_piping
    if np.any(rim_dark):
        new_rgb = np.where(rim_dark[:, :, None], tuck_rgb_sm, new_rgb)
    # Only erase isolated dark garment-ink specks sticking strictly OUTSIDE `lobe | tuck_m` deep inside `main_garment`
    remnant_piping = (
        armhole_zone
        & main_garment
        & (~lobe)
        & (~tuck_m)
        & (dist_from_lobe > 4.0)
        & (new_a > 0.04)
        & is_dark_piping
    )
    if np.any(remnant_piping):
        new_a = np.where(remnant_piping, 0.0, new_a)

    # Clip exposed `lobe` strictly to `orig`'s silhouette outside `main_garment` so zero pale skin spur ever
    # protrudes past the original smooth armpit contour into dark empty background!
    if int((orig[:, :, 3] < 20).sum()) > 1000:
        orig_a_sl = orig[:, :, 3].astype(np.float32) / 255.0
        exp_lobe = lobe & (~main_garment)
        new_a = np.where(exp_lobe, np.minimum(new_a, orig_a_sl), new_a)

    hw_out[:, :, :3] = np.clip(new_rgb, 0, 255).astype(np.uint8)
    hw_out[:, :, 3] = np.clip(new_a * 255.0, 0, 255).astype(np.uint8)
    hw_out[hw_out[:, :, 3] < 6] = 0
    L["handwear"] = clean_fringe_bleed(hw_out)

    # Erase exposed bare-shoulder lobe from stationary `L["topwear"]` (`上衣`), keeping 100% of `main_garment`
    # (`~lobe`, including the crisp turquoise armhole piping + outer dark ink line!) completely intact!
    tw_out = tw.copy()
    lobe_soft = cv2.GaussianBlur(lobe.astype(np.float32), (3, 3), 0.65)
    lobe_er1 = cv2.erode(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
    erase_w = np.where(lobe_er1, 1.0, np.where(lobe, np.clip(lobe_soft * 1.15, 0.0, 1.0), 0.0))
    tw_out[:, :, 3] = np.clip(tw_out[:, :, 3].astype(np.float32) * (1.0 - erase_w), 0, 255).astype(np.uint8)
    tw_out[tw_out[:, :, 3] < 6] = 0
    # Restore authentic `orig` piping/garment RGB along the narrow 5px exposed armhole rim (`main_garment` next to `lobe`)
    # so 1-2px See-through piping-color misalignment never leaves a dark muddy grey nick at the bottom V-corner!
    rim_piping = (
        (cv2.dilate(lobe.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128)
        & (~lobe)
        & (~fg_over_sh)
        & (tw_out[:, :, 3] > 25)
        & (orig[:, :, 3] > 180)
    )
    if np.any(rim_piping):
        tw_out[rim_piping, :3] = orig[rim_piping, :3]
    # Drop only truly disconnected tiny specks (never MORPH_OPEN pointed armhole V-corner piping tips!)
    n_twc, twc_lbl, twc_st, _ = cv2.connectedComponentsWithStats((tw_out[:, :, 3] > 20).astype(np.uint8), connectivity=8)
    if n_twc > 2:
        main_twc = 1 + int(np.argmax(twc_st[1:, cv2.CC_STAT_AREA]))
        for ks in range(1, n_twc):
            if ks != main_twc and int(twc_st[ks, cv2.CC_STAT_AREA]) <= 40:
                tw_out[twc_lbl == ks] = 0
    L["topwear"] = clean_fringe_bleed(tw_out)

    hygiene["sleeveless_shoulder_transferred_px"] = int(lobe.sum())
    hygiene["sleeveless_shoulder_tuck_px"] = int(tuck_m.sum())
    print(
        f"  [sleeveless] transferred {int(lobe.sum())}px lateral bare-shoulder skin (+{int(tuck_m.sum())}px medial tuck) "
        f"topwear -> handwear (single-owner, zero armpit flap)"
    )
    return lobe, tuck_m
