from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from .edge_pigment import clean_fringe_bleed
from .io_utils import opaque_count


def remediate_backhair_fog(
    back_hair: np.ndarray,
    occluders_mask: np.ndarray,
) -> np.ndarray:
    """
    Replace pale grey See-through fog inside occluded `back hair` regions with the smooth LOCAL
    surrounding visible hair color (propagated via normalized Gaussian diffusion + subtle ambient
    occlusion, NEVER a flat global near-black shadow and NEVER a hard binary `occ_hair` cut!).
    """
    out = back_hair.copy()
    bh_m = out[:, :, 3] > 20
    vis_hair = bh_m & (~occluders_mask)
    occ_hair = bh_m & occluders_mask
    if vis_hair.sum() < 500 or occ_hair.sum() < 200:
        return out

    rgb_f = out[:, :, :3].astype(np.float32)
    vis_f = vis_hair.astype(np.float32)
    vis_rgb = rgb_f[vis_hair]
    vis_sat_med = float(np.median(vis_rgb.max(axis=-1) - vis_rgb.min(axis=-1)))

    # Diffuse LOCAL visible hair color smoothly into behind-body region so warm lower curls stay warm
    # and dark upper crown stays dark (100% faithful to adjacent surrounding hair color!).
    den_loc = np.maximum(cv2.GaussianBlur(vis_f, (0, 0), 28.0), 1e-5)
    den_far = np.maximum(cv2.GaussianBlur(vis_f, (0, 0), 85.0), 1e-5)
    w_loc = np.clip(den_loc * 3.5, 0.0, 1.0)
    local_col = np.empty_like(rgb_f)
    for c in range(3):
        c_loc = cv2.GaussianBlur(rgb_f[:, :, c] * vis_f, (0, 0), 28.0) / den_loc
        c_far = cv2.GaussianBlur(rgb_f[:, :, c] * vis_f, (0, 0), 85.0) / den_far
        local_col[:, :, c] = c_loc * w_loc + c_far * (1.0 - w_loc)

    # Very gentle depth ambient darkening (only 8% deep behind torso, 0% near the occluder edge!)
    dist_occ = cv2.distanceTransform(occluders_mask.astype(np.uint8), cv2.DIST_L2, 5)
    ao_mul = 1.0 - 0.08 * np.clip((dist_occ - 10.0) / 55.0, 0.0, 1.0)
    target_col = local_col * ao_mul[:, :, None]

    sat = rgb_f.max(axis=-1) - rgb_f.min(axis=-1)
    loc_lum = local_col.mean(axis=-1)
    is_fog = occ_hair & ((sat < vis_sat_med * 0.55) | (rgb_f.mean(axis=-1) > loc_lum * 1.15))
    if not np.any(is_fog):
        return out

    # Strictly C1-smooth ramp starting at 0.0 on the occluder edge (ZERO 1px binary staircase seam!)
    occ_ramp = np.clip((dist_occ - 2.0) / 16.0, 0.0, 1.0)
    occ_ramp = occ_ramp * occ_ramp * (3.0 - 2.0 * occ_ramp) * bh_m.astype(np.float32)
    fog_w = cv2.GaussianBlur(is_fog.astype(np.float32), (31, 31), 9.0) * occ_ramp
    fog_w = np.clip(fog_w * 1.15, 0.0, 0.90)
    for c in range(3):
        out[:, :, c] = np.clip(rgb_f[:, :, c] * (1.0 - fog_w) + target_col[:, :, c] * fog_w, 0, 255).astype(np.uint8)
    return out




def integrate_clean_backhair(
    back_hair_vis: np.ndarray,
    clean_rgb_path: Path,
    fg_occ: np.ndarray,
) -> np.ndarray:
    """
    100% general workflow integration of an AI-completed back-hair under-layer (`clean_rgb_path` on white #FFFFFF):
    1. Extracts crisp RGBA via corner flood-fill + soft white-matte un-premultiplication (safe for pale blonde & dark hair alike).
    2. Auto-aligns sub-pixel/small shifts against `back_hair_vis` visible strands via OpenCV phase correlation.
    3. LAB color-matches the AI-painted strands to the visible hair border so the transition is 100% invisible.
    4. Keeps 100% of ORIGINAL visible back-hair pixels (`~fg_occ`) untouched while replacing ONLY the muddy
       occluded behind-body interior (`fg_occ`) with crisp, studio-painted shadowed hair strands!
    """
    H, W = back_hair_vis.shape[:2]
    im = Image.open(clean_rgb_path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.uint8)

    # 1. Extract exterior white background via border flood-fill PLUS enclosed white studio gaps between curls
    #    (handles JPEG compression tinting around dark/colored curls while preserving pale blonde/silver highlights).
    minc = rgb.min(axis=-1)
    sat = rgb.max(axis=-1) - minc
    is_near_white = (minc >= 224) & (sat <= 20)
    ff_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
    work = is_near_white.astype(np.uint8) * 255
    for sx, sy in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1), (W // 2, 0), (W // 2, H - 1), (0, H // 2), (W - 1, H // 2)]:
        if work[sy, sx] == 255:
            cv2.floodFill(work, ff_mask, (sx, sy), 128)
    bg_mask = (work == 128)
    enc_cand = is_near_white & (~bg_mask)
    if enc_cand.any():
        # Only truly VISIBLE outside-occluder hair protects against punching holes; occluded behind-arm studio-white
        # gaps inside `fg_occ` MUST be cleared so zero pure-white background triangles survive behind bent sleeves!
        vis_hair_solid = (back_hair_vis[:, :, 3] > 140) & (~fg_occ)
        n_enc, enc_lbl, enc_stats, _ = cv2.connectedComponentsWithStats(enc_cand.astype(np.uint8), 8)
        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        for i in range(1, n_enc):
            area_i = int(enc_stats[i, cv2.CC_STAT_AREA])
            if area_i < 1:
                continue
            m = (enc_lbl == i)
            # Require genuine near-pure studio white background (never silver/white hair highlights!),
            # also catching 1-12px JPEG-compressed white gaps ringed by dark ink outlines (`ring_lum < 140`).
            is_tiny_ringed = area_i <= 12 and int(minc[m].max()) >= 215 and float(sat[m].mean()) <= 18.0
            if not is_tiny_ringed and not (int(minc[m].max()) >= 244 and float(minc[m].mean()) >= 234.0 and float(sat[m].mean()) <= 12.0):
                continue
            # Never punch a hole through pixels where See-through visible back hair is already solid hair!
            if float((m & vis_hair_solid).sum()) / max(area_i, 1) >= 0.20:
                continue
            # Distinguish true studio background gaps between curls from bright specular highlights on silver/white hair
            ring = (cv2.dilate(m.astype(np.uint8) * 255, ring_k, iterations=1) > 128) & (~m)
            if not np.any(ring):
                continue
            ring_lum = float(rgb[ring].mean())
            ring_minc = float(minc[ring].mean())
            ring_sat = float(sat[ring].mean())
            if (is_tiny_ringed and ring_lum < 145.0) or (not is_tiny_ringed and (ring_lum < 155.0 or ring_minc < 170.0 or ring_sat >= 22.0 or (area_i <= 40 and int(minc[m].max()) >= 248))):
                bg_mask[m] = True
    # Soft anti-aliased alpha along both exterior and enclosed-loop boundaries + RGB white-matte decontamination!
    dist_bg = cv2.distanceTransform((~bg_mask).astype(np.uint8), cv2.DIST_L2, 5)
    darkness = (255.0 - minc.astype(np.float32)) / 255.0
    a_edge = np.clip(darkness * 4.2, 0.0, 1.0)
    alpha_f = np.where(bg_mask, 0.0, np.where(dist_bg >= 2.8, 1.0, np.clip((dist_bg - 0.6) / 2.2, a_edge * 0.85, 1.0)))
    # Smooth any 1px staircase teeth along cutout borders without blurring interior hair
    alpha_sm = cv2.GaussianBlur(alpha_f, (5, 5), 1.0)
    alpha_f = np.where((dist_bg > 0.0) & (dist_bg < 3.5), alpha_sm, alpha_f)
    # Replace white-matted edge RGB (dist_bg < 3.0) with nearest solid interior hair RGB -> ZERO white speckles on dark stage!
    solid_core_bg = dist_bg >= 3.0
    rgb_decontam = rgb.copy()
    if np.any(solid_core_bg):
        _, nn_bg = ndimage.distance_transform_edt(~solid_core_bg, return_indices=True)
        edge_zone = (~bg_mask) & (~solid_core_bg)
        rgb_decontam[edge_zone] = rgb[nn_bg[0][edge_zone], nn_bg[1][edge_zone]]
    clean_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    clean_rgba[:, :, :3] = rgb_decontam
    clean_rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    clean_rgba = clean_fringe_bleed(clean_rgba)

    # 2. Smart non-destructive alignment:
    #    Studio-painted `clean_rgb_path` images are normally already 1:1 pixel-aligned with `orig` (98%+ visible
    #    overlap and 99%+ occluded coverage), only extending slightly longer below the waist hemline.
    #    NEVER squash a 1:1 aligned sheet vertically (`sy < 0.96`) just because its lower curls hang past `oy1` —
    #    doing so rips painted curls UP away from behind the waist and falls back to blurry See-through fog!
    #    Only rescale when `clean_rgba` genuinely fails to cover the visible/occluded hair silhouette.
    c_m_init = clean_rgba[:, :, 3] > 30
    c_ys, c_xs = np.where(c_m_init)
    vis_m_init = (back_hair_vis[:, :, 3] > 40) & (~fg_occ)
    occ_m_init = (back_hair_vis[:, :, 3] > 30) & fg_occ
    o_ys, o_xs = np.where(back_hair_vis[:, :, 3] > 30)
    v_ys, v_xs = np.where(vis_m_init)
    raw_vis_cov = float((vis_m_init & c_m_init).sum()) / max(int(vis_m_init.sum()), 1)
    raw_occ_cov = float((occ_m_init & c_m_init).sum()) / max(int(occ_m_init.sum()), 1)
    if len(c_ys) > 500 and len(o_ys) > 500:
        cy0, cy1 = float(np.percentile(c_ys, 0.5)), float(c_ys.max())
        oy0 = float(np.percentile(o_ys, 0.5))
        oy1_vis = (float(np.percentile(v_ys, 99.6)) + 14.0) if len(v_ys) > 500 else float(o_ys.max())
        oy1_all = float(o_ys.max()) + 4.0
        oy1 = max(oy1_vis, oy1_all)
        ch_span = max(40.0, cy1 - cy0)
        oh_target = max(40.0, oy1 - oy0)
        sy = oh_target / ch_span
        needs_fit = (raw_vis_cov < 0.88) or (raw_occ_cov < 0.90) or (sy > 1.06) or (abs(cy0 - oy0) > 18.0)
        if needs_fit:
            ocx = 0.5 * (float(o_xs.min()) + float(o_xs.max()))
            ccx = 0.5 * (float(c_xs.min()) + float(c_xs.max()))
            cw_span = max(40.0, float(c_xs.max()) - float(c_xs.min()))
            ow_span = max(40.0, float(o_xs.max()) - float(o_xs.min()))
            sx = float(np.clip(ow_span / cw_span, 0.85, 1.15)) if abs(ow_span / cw_span - 1.0) > 0.12 else 1.0
            sy_eff = max(1.0, sy) if (raw_vis_cov >= 0.88 and raw_occ_cov >= 0.90) else sy
            M_fit = np.float32([
                [sx, 0.0, ocx - sx * ccx],
                [0.0, sy_eff, oy0 - sy_eff * cy0],
            ])
            af_c = clean_rgba[:, :, 3:4].astype(np.float32) / 255.0
            pre_c = np.concatenate([clean_rgba[:, :, :3].astype(np.float32) * af_c, clean_rgba[:, :, 3:4].astype(np.float32)], axis=-1)
            wp_c = cv2.warpAffine(pre_c, M_fit, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            wa_c = np.clip(wp_c[:, :, 3:4], 0.0, 255.0)
            rgb_w = np.where(wa_c > 2.0, np.clip(wp_c[:, :, :3] / np.maximum(wa_c / 255.0, 1e-4), 0.0, 255.0), 0.0)
            clean_rgba = np.zeros((H, W, 4), dtype=np.uint8)
            clean_rgba[:, :, :3] = rgb_w.astype(np.uint8)
            clean_rgba[:, :, 3] = wa_c[:, :, 0].astype(np.uint8)
            clean_rgba = clean_fringe_bleed(clean_rgba)
            print(f"  [back_hair_clean] auto-fitted scale=({sx:.3f}, {sy_eff:.3f}) crown_y={cy0:.0f}->{oy0:.0f} bot_y={cy1:.0f}->{oy1:.0f}")
        else:
            print(f"  [back_hair_clean] kept 1:1 native alignment (vis_cov={raw_vis_cov:.3f}, occ_cov={raw_occ_cov:.3f}, crown_dy={oy0 - cy0:+.1f}px)")

    vis_m = (back_hair_vis[:, :, 3] > 40) & (~fg_occ)
    if int(vis_m.sum()) > 500:
        g_ref = cv2.cvtColor(back_hair_vis[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) * (back_hair_vis[:, :, 3].astype(np.float32) / 255.0) * (~fg_occ).astype(np.float32)
        g_mov = cv2.cvtColor(clean_rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) * (clean_rgba[:, :, 3].astype(np.float32) / 255.0) * (~fg_occ).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(g_mov, g_ref)
        if resp > 0.12 and abs(dx) <= 18.0 and abs(dy) <= 18.0 and (abs(dx) > 0.35 or abs(dy) > 0.35):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            clean_rgba = cv2.warpAffine(clean_rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            print(f"  [back_hair_clean] auto-aligned shift=({dx:+.2f}, {dy:+.2f}) resp={resp:.2f}")

    # 3. Studio Frequency-Separation 2D LAB Harmonization (`occ_cln` -> `vis_m`):
    #    a) Global distribution match computed directly on the AI-inpainted interior `occ_cln` against real visible hair `vis_m`
    #       (fixes darker/flat Malachite behind-head, washed-out Quicksilver middle, and warm-orange Bohemian center!).
    #    b) Multi-scale 2D spatial low-frequency replacement: replaces uneven AI patch illumination/chroma (`C_low`) with the
    #       true spatial color gradient propagated inward from real visible hair (`T_lab`), while preserving 100% of crisp
    #       high-frequency painted hair strands & curl shading (`H_strand = lab_cln - C_low`)!
    occ_cln = fg_occ & (clean_rgba[:, :, 3] > 140)
    cln_all = clean_rgba[:, :, 3] > 140
    vis_solid = (back_hair_vis[:, :, 3] > 140) & (~fg_occ)
    if int(vis_solid.sum()) > 300 and int(occ_cln.sum()) > 300:
        # Bleed solid interior RGB into low-alpha cutout borders BEFORE Lab harmonization so zero black (0,0,0)
        # border pixels ever enter `h_strand = lab_cln - c_low` and create dark dotted arcs on solid hair!
        cln_core = cv2.erode((clean_rgba[:, :, 3] > 200).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
        if not np.any(cln_core):
            cln_core = cln_all
        _, nn_cln = ndimage.distance_transform_edt(~cln_core, return_indices=True)
        cln_rgb_bled = np.where(cln_core[:, :, None], clean_rgba[:, :, :3], clean_rgba[nn_cln[0], nn_cln[1], :3])

        lab_orig = cv2.cvtColor(back_hair_vis[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cln = cv2.cvtColor(cln_rgb_bled, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Stage 3A: Direct OCC-to-VIS median & contrast alignment
        for ch, s_lo, s_hi in ((0, 0.72, 1.38), (1, 0.72, 1.25), (2, 0.72, 1.25)):
            mo = float(np.median(lab_orig[vis_solid, ch]))
            mc = float(np.median(lab_cln[occ_cln, ch]))
            so = float(np.std(lab_orig[vis_solid, ch]))
            sc = float(np.std(lab_cln[occ_cln, ch]))
            scale_c = float(np.clip(so / max(sc, 1.0), s_lo, s_hi))
            lab_cln[:, :, ch] = np.clip(mo + (lab_cln[:, :, ch] - mc) * scale_c, 0.0, 255.0)

        # Stage 3B: Local-first frequency-separation spatial color & brightness harmonization:
        # Keeps occluded hair right behind the waist/shoulders 100% matched to its IMMEDIATE adjacent
        # visible hair color (sigma=26px local field!) instead of pulling warm lower curls toward dark crown hair.
        vis_f = vis_solid.astype(np.float32)
        cln_f = cln_all.astype(np.float32)
        raw_coarse = cv2.GaussianBlur(vis_f, (0, 0), 82.0)
        raw_local = cv2.GaussianBlur(vis_f, (0, 0), 26.0)
        w_local = np.clip(raw_local * 4.0, 0.0, 1.0) * 0.82
        dist_occ = cv2.distanceTransform(fg_occ.astype(np.uint8), cv2.DIST_L2, 5)
        w_deep = np.clip((dist_occ - 52.0) / 90.0, 0.0, 1.0) * 0.18

        raw_cln_l = cv2.GaussianBlur(cln_f, (0, 0), 24.0)
        raw_cln_ab = cv2.GaussianBlur(cln_f, (0, 0), 16.0)

        for ch, lf_replace, sig_c, raw_c in (
            (0, 0.92, 24.0, raw_cln_l),
            (1, 0.98, 16.0, raw_cln_ab),
            (2, 0.98, 16.0, raw_cln_ab),
        ):
            mo_ch = float(np.median(lab_orig[vis_solid, ch]))
            mc_ch = float(np.median(lab_cln[cln_all, ch]))
            # Bayesian prior toward median hair LAB prevents 0/1e-5 collapse to LAB=(0,0,0) (electric blue) far behind tall headwear.
            t_coarse = (cv2.GaussianBlur(lab_orig[:, :, ch] * vis_f, (0, 0), 82.0) + mo_ch * 1e-3) / (raw_coarse + 1e-3)
            t_local = (cv2.GaussianBlur(lab_orig[:, :, ch] * vis_f, (0, 0), 26.0) + mo_ch * 1e-3) / (raw_local + 1e-3)
            t_field = t_local * w_local + t_coarse * (1.0 - w_local)
            t_field = t_field * (1.0 - w_deep) + mo_ch * w_deep
            c_low = (cv2.GaussianBlur(lab_cln[:, :, ch] * cln_f, (0, 0), sig_c) + mc_ch * 1e-3) / (raw_c + 1e-3)
            h_strand = lab_cln[:, :, ch] - c_low
            new_low = c_low * (1.0 - lf_replace) + t_field * lf_replace
            lab_cln[:, :, ch] = np.clip(new_low + h_strand, 0.0, 255.0)

        clean_rgba[:, :, :3] = cv2.cvtColor(lab_cln.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # 4. Strictly-interior premultiplied-alpha C1 crossfade (ZERO See-through slime fallback, ZERO `air_mult` holes!):
    #    - Outside `fg_occ` (`dist <= 0.5px`): 100% untouched original visible back hair (`back_hair_vis`).
    #    - Inside `fg_occ` (`dist >= 5.0px`): 100% studio-painted `clean_rgba` (BOTH RGB AND ALPHA), so natural gaps
    #      between curls NEVER fall back to blurry See-through slime and sleeves NEVER get carved by `air_mult` bays.
    #    - Bottom hemline taper applies ONLY when `clean_rgba` genuinely overshoots far below the real visible hair
    #      (e.g. >145px past `vy_bot_global` behind a long skirt), paired with connected-component cleanup so no
    #      detached forearm fragments float in air.
    cln_a_f = clean_rgba[:, :, 3].astype(np.float32) / 255.0
    vis_bh_m = (back_hair_vis[:, :, 3] > 28) & (~fg_occ)
    # Guard open-back / twin-tail / updo hairstyles: if See-through `back_hair_vis` has NO hair behind the torso
    # while the AI guide hallucinated a full central hair wall (`occ_extra` > 35% of `occ_cln`), strictly constrain
    # `clean_rgba` to a smooth envelope around `back_hair_vis` so fake hair never peeks out behind bare shoulders/waist!
    bh_src_m = back_hair_vis[:, :, 3] > 28
    bh_env_check = cv2.dilate(
        bh_src_m.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
        iterations=1,
    ) > 128
    occ_cln_m = fg_occ & (cln_a_f > 0.15)
    occ_extra_m = occ_cln_m & (~bh_env_check)
    if int(occ_cln_m.sum()) > 500 and (int(occ_extra_m.sum()) / max(int(occ_cln_m.sum()), 1)) > 0.35:
        # Strictly constrain to See-through's TRUE silhouette (zero outward dilation!) so hallucinated middle hair
        # NEVER leaks past the silhouette as a blunt cyan/hair shard beside a swinging elbow!
        env_soft = cv2.GaussianBlur(bh_src_m.astype(np.float32), (5, 5), 1.2) * bh_src_m.astype(np.float32)
        cln_a_f = cln_a_f * env_soft
        print(
            f"  [back_hair_clean] constrained open-back/twin-tail guide to strict See-through silhouette "
            f"(hallucinated_extra={int(occ_extra_m.sum())}/{int(occ_cln_m.sum())}px)"
        )
    trimmed_runaway = False
    if int(vis_bh_m.sum()) > 400 and np.any(cln_a_f > 0.15):
        vys_all, vxs_all = np.where(vis_bh_m)
        vy_bot_global = float(np.percentile(vys_all, 99.6))
        cys_all = np.where(cln_a_f > 0.15)[0]
        cy1 = float(cys_all.max())
        if cy1 > vy_bot_global + 145.0:
            trimmed_runaway = True
            vx_mid = 0.5 * (float(vxs_all.min()) + float(vxs_all.max()))
            xx = np.arange(W, dtype=np.float32)[None, :]
            yy = np.arange(H, dtype=np.float32)[:, None]
            v_arch = 100.0 * np.exp(-0.5 * ((xx - vx_mid) / 145.0) ** 2)
            y_cap = vy_bot_global - 40.0 + v_arch
            hem_fade = 1.0 - np.clip((yy - y_cap) / 36.0, 0.0, 1.0)
            hem_fade = hem_fade * hem_fade * (3.0 - 2.0 * hem_fade)
            cln_a_f = cln_a_f * hem_fade

    dist_in_fg = cv2.distanceTransform(fg_occ.astype(np.uint8), cv2.DIST_L2, 5)
    t_in = np.clip((dist_in_fg - 3.0) / 14.0, 0.0, 1.0)
    t_in = t_in * t_in * (3.0 - 2.0 * t_in)
    # Strictly trust studio-painted `clean_rgba` deep inside `fg_occ` where `clean_rgba` actually paints solid strands,
    # while NEVER letting misaligned guide-cutout valleys or their dark ink border rings carve stepped notches / dark
    # cross-cuts into already-solid continuous curls behind sleeves (`dilate(11,11)` covers border ring + removes 0.5 cliff!).
    vis_fallback = remediate_backhair_fog(back_hair_vis, fg_occ)
    a_vis_raw = vis_fallback[:, :, 3].astype(np.float32) / 255.0
    cln_gap_in_solid = (cln_a_f < 0.80) & (a_vis_raw > 0.62) & (dist_in_fg <= 120.0)
    cln_gap_dil = cv2.dilate(
        cln_gap_in_solid.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=1,
    )
    gap_decay = 1.0 - np.clip((dist_in_fg - 75.0) / 45.0, 0.0, 1.0)
    gap_decay = gap_decay * gap_decay * (3.0 - 2.0 * gap_decay)
    gap_keep = cv2.GaussianBlur(cln_gap_dil.astype(np.float32) / 255.0, (15, 15), 3.5) * gap_decay
    t_eff = t_in * np.clip(1.0 - gap_keep, 0.0, 1.0)

    a_vis = vis_fallback[:, :, 3].astype(np.float32) / 255.0
    pre_vis = vis_fallback[:, :, :3].astype(np.float32) * a_vis[:, :, None]
    pre_cln = clean_rgba[:, :, :3].astype(np.float32) * cln_a_f[:, :, None]

    out_a = a_vis * (1.0 - t_eff) + cln_a_f * t_eff
    out_pre = pre_vis * (1.0 - t_eff[:, :, None]) + pre_cln * t_eff[:, :, None]
    out_rgb = np.where(
        out_a[:, :, None] > 1e-3,
        np.clip(out_pre / np.maximum(out_a[:, :, None], 1e-3), 0.0, 255.0),
        0.0,
    )

    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[:, :, :3] = out_rgb.astype(np.uint8)
    out[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 10] = 0

    # Unconditionally prune detached purely-occluded hair islands (e.g. stray guide slivers behind an arm/shoulder
    # with zero visible hair connection in `vis_bh_m`), plus any runaway hem islands when trimmed.
    solid = (out[:, :, 3] > 18).astype(np.uint8)
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    if n_cc > 2:
        areas = cc_stats[1:, cv2.CC_STAT_AREA]
        main_id = int(np.argmax(areas)) + 1
        pruned_px = 0
        for cid_cc in range(1, n_cc):
            if cid_cc == main_id:
                continue
            comp_m = cc_lbl == cid_cc
            area_c = int(cc_stats[cid_cc, cv2.CC_STAT_AREA])
            vis_ov = int((comp_m & vis_bh_m).sum())
            if (trimmed_runaway and vis_ov == 0) or (area_c < 1800 and (float(vis_ov) / max(area_c, 1)) < 0.08):
                out[comp_m] = 0
                pruned_px += area_c
        if pruned_px > 0:
            print(f"  [back_hair_clean] pruned {pruned_px}px of detached occluded back-hair slivers")

    return clean_fringe_bleed(out)


def integrate_clean_backcape(
    orig: np.ndarray,
    cape_vis_mask: np.ndarray,
    clean_rgb_path: Path,
    fg_occ: np.ndarray,
) -> np.ndarray:
    H, W = orig.shape[:2]
    im = Image.open(clean_rgb_path).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.uint8)

    minc = rgb.min(axis=-1)
    sat = rgb.max(axis=-1) - minc
    is_near_white = (minc >= 236) & (sat <= 12)
    # Protect known visible cape pixels (even white haori fabric!) from border flood-fill leakage
    work = (is_near_white & (~cape_vis_mask)).astype(np.uint8) * 255
    ff_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1), (W // 2, 0), (W // 2, H - 1), (0, H // 2), (W - 1, H // 2)]:
        if work[sy, sx] == 255:
            cv2.floodFill(work, ff_mask, (sx, sy), 128)
    bg_mask = work == 128
    dist_bg = cv2.distanceTransform((~bg_mask).astype(np.uint8), cv2.DIST_L2, 5)
    darkness = (255.0 - minc.astype(np.float32)) / 255.0
    a_edge = np.clip(darkness * 5.2, 0.0, 1.0)
    alpha_f = np.where(bg_mask, 0.0, np.where(dist_bg >= 2.0, 1.0, np.clip(dist_bg / 2.0, a_edge, 1.0)))

    clean_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    clean_rgba[:, :, :3] = rgb
    clean_rgba[:, :, 3] = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    clean_rgba = clean_fringe_bleed(clean_rgba)

    # Sub-pixel / small-shift alignment on visible cape panels
    if int(cape_vis_mask.sum()) > 500:
        vis_w = cape_vis_mask.astype(np.float32)
        g_ref = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) * vis_w
        g_mov = cv2.cvtColor(clean_rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) * vis_w
        (dx, dy), resp = cv2.phaseCorrelate(g_mov, g_ref)
        if resp > 0.10 and abs(dx) <= 12.0 and abs(dy) <= 12.0 and (abs(dx) > 0.35 or abs(dy) > 0.35):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            clean_rgba = cv2.warpAffine(clean_rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            print(f"  [back_cape_clean] auto-aligned shift=({dx:+.2f}, {dy:+.2f}) resp={resp:.2f}")

    # Outside foreground occluders keep 100% original visible cape pixels; behind hair/arms/torso use AI-completed fabric
    orig_cape = np.zeros((H, W, 4), dtype=np.uint8)
    orig_cape[cape_vis_mask] = orig[cape_vis_mask]

    dist_in_fg = cv2.distanceTransform(fg_occ.astype(np.uint8), cv2.DIST_L2, 5)
    t_in = np.clip((dist_in_fg - 0.5) / 4.0, 0.0, 1.0)
    t_in = t_in * t_in * (3.0 - 2.0 * t_in)

    # Strictly keep behind-body AI fill inside `orig` overall silhouette so nothing pokes out into empty air
    orig_in = (orig[:, :, 3] > 25) | cape_vis_mask
    cln_a_f = (clean_rgba[:, :, 3].astype(np.float32) / 255.0) * orig_in.astype(np.float32)
    a_vis = orig_cape[:, :, 3].astype(np.float32) / 255.0
    pre_vis = orig_cape[:, :, :3].astype(np.float32) * a_vis[:, :, None]
    pre_cln = clean_rgba[:, :, :3].astype(np.float32) * cln_a_f[:, :, None]

    out_a = a_vis * (1.0 - t_in) + cln_a_f * t_in
    out_pre = pre_vis * (1.0 - t_in[:, :, None]) + pre_cln * t_in[:, :, None]
    out_rgb = np.where(out_a[:, :, None] > 1e-3, np.clip(out_pre / np.maximum(out_a[:, :, None], 1e-3), 0.0, 255.0), 0.0)

    out = np.zeros((H, W, 4), dtype=np.uint8)
    out[:, :, :3] = out_rgb.astype(np.uint8)
    out[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 8] = 0

    # Drop any disconnected stray fragments that don't touch the visible cape panels
    n_cc, cc_lbl, _, _ = cv2.connectedComponentsWithStats((out[:, :, 3] > 16).astype(np.uint8), 8)
    for k in range(1, n_cc):
        comp = cc_lbl == k
        if not np.any(comp & cape_vis_mask):
            out[comp] = 0

    return clean_fringe_bleed(out)



