from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from pytoshop import enums
from pytoshop.user import nested_layers
from scipy import ndimage

from .anatomy import (
    heal_face_brow_ghosts,
    purify_and_complete_brows,
    purify_fine_accessory,
    refine_brow_clean,
    refine_eyelash_clean,
    refine_sclera_clean,
    smooth_occluded_face_forehead,
    soften_face_eye_ghosts,
    split_bilateral,
    split_eyelash_upper_lower,
    split_front_hair_clusters,
    synthesize_sclera_for_eye,
)
from .back_hair import integrate_clean_backcape, integrate_clean_backhair, remediate_backhair_fog
from .edge_pigment import (
    clean_fringe_bleed,
    dissolve_internal_skin_seam,
    ensure_contact_underlap,
    refine_layer_edges_with_orig,
    resolve_overlap_by_orig,
    restore_orig_pigment,
)
from .io_utils import (
    _sha256_array,
    _sha256_file,
    get_unicode_layer_name,
    load_rgba,
    opaque_count,
    rgba_to_psd_layer,
    strip_corner_artifacts,
)
from .mouth_nose import build_painted_mouth_layers, build_seamless_nose
from .sleeveless import resolve_sleeveless_shoulders


def _clip_outer_to_orig(
    layer: np.ndarray,
    orig_a_cap: np.ndarray,
    front_occ: Optional[np.ndarray] = None,
) -> np.ndarray:
    if opaque_count(layer) < 50:
        return layer
    out = layer.copy()
    unocc = np.ones(orig_a_cap.shape, dtype=bool) if front_occ is None else (~front_occ)
    cur_a = out[:, :, 3].astype(np.float32) / 255.0
    clipped_a = np.minimum(cur_a, orig_a_cap)
    # Softly anti-alias clipped silhouette transitions so sleeve-crease clips never leave harsh 1px staircase teeth
    was_clipped = unocc & (cur_a > orig_a_cap + 0.20)
    if np.any(was_clipped):
        clip_rim = cv2.dilate(was_clipped.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
        clipped_sm = cv2.GaussianBlur(clipped_a, (5, 5), 1.0)
        clipped_a = np.where(clip_rim, np.minimum(clipped_a, clipped_sm), clipped_a)
    out[:, :, 3] = np.where(unocc, np.clip(clipped_a * 255.0, 0, 255), out[:, :, 3]).astype(np.uint8)
    out[out[:, :, 3] < 8] = 0
    return clean_fringe_bleed(out)


def _union_alpha(layers: List[np.ndarray], thresh: int = 25) -> np.ndarray:
    h, w = layers[0].shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for arr in layers:
        mask |= arr[:, :, 3] > thresh
    return mask


@dataclass
class BuildState:
    seethrough_dir: Path
    orig_png: Path
    out_psd: Path
    open_mouth_png: Optional[Path] = None
    mouth_mode: str = "painted"
    preview_dir: Optional[Path] = None
    studio_parts_dir: Optional[Path] = None
    back_hair_clean_png: Optional[Path] = None
    back_cape_clean_png: Optional[Path] = None
    seethrough_head_dir: Optional[Path] = None
    tail_png: Optional[Path] = None
    single_headwear: bool = False
    bust_physics: bool = True
    t0: float = field(default_factory=time.perf_counter)

    W: int = 0
    H: int = 0
    orig_im: Optional[Image.Image] = None
    orig: Optional[np.ndarray] = None
    orig_has_alpha: bool = False
    orig_a_cap: Optional[np.ndarray] = None

    layers: Dict[str, np.ndarray] = field(default_factory=dict)
    fh_depth: Optional[np.ndarray] = None
    ears_depth: Optional[np.ndarray] = None
    face_depth: Optional[np.ndarray] = None

    dual_scale_bh_vis: Optional[np.ndarray] = None
    dual_scale_upgraded: List[str] = field(default_factory=list)
    head_box: Optional[Tuple[int, int, int, int]] = None
    ew_solid_mask: Optional[np.ndarray] = None
    ew_erased_from_fh: Optional[np.ndarray] = None
    fg_hair_promoted_mask: Optional[np.ndarray] = None
    transferred_bh_vis: Optional[np.ndarray] = None
    exposed_ear_mask: Optional[np.ndarray] = None
    tw_sleeve_cap_mask: Optional[np.ndarray] = None
    hw_front_mask: Optional[np.ndarray] = None
    topwear_above_handwear: bool = False
    sleeveless_lobe_mask: Optional[np.ndarray] = None
    sleeveless_tuck_mask: Optional[np.ndarray] = None
    handwear_pre_carve: Optional[np.ndarray] = None

    fys: Optional[np.ndarray] = None
    fxs: Optional[np.ndarray] = None
    face_cx: float = 512.0
    eye_y: float = 400.0
    eye_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    synth_sclera: List[str] = field(default_factory=list)

    face_rgb_snapshot_at_mouth: Optional[np.ndarray] = None
    mouth_layers: Dict[str, np.ndarray] = field(default_factory=dict)
    has_clean_bh: bool = False
    hygiene: Dict[str, object] = field(default_factory=dict)


def stage1_load_dualscale(st: BuildState) -> None:
    if not st.orig_png.exists():
        raise FileNotFoundError(f"Missing required --orig image: {st.orig_png}")
    if not st.seethrough_dir.is_dir():
        raise FileNotFoundError(f"Missing required --seethrough-dir: {st.seethrough_dir}")
    if st.open_mouth_png is None or not st.open_mouth_png.exists():
        raise FileNotFoundError(f"Painted mouth requires an existing --open-mouth-png (got {st.open_mouth_png})")
    if st.back_hair_clean_png is not None and not st.back_hair_clean_png.exists():
        raise FileNotFoundError(f"Specified --back-hair-clean does not exist: {st.back_hair_clean_png}")
    if st.seethrough_head_dir is not None and not (st.seethrough_head_dir / "head_crop_meta.json").exists():
        raise FileNotFoundError(
            f"Specified --seethrough-head-dir lacks head_crop_meta.json: {st.seethrough_head_dir} (refusing silent 1x fallback!)"
        )

    st.orig_im = Image.open(st.orig_png).convert("RGBA")
    st.W, st.H = st.orig_im.size
    st.orig = np.array(st.orig_im, dtype=np.uint8)
    W, H = st.W, st.H

    def get(name: str, bleed: bool = True) -> np.ndarray:
        arr = load_rgba(st.seethrough_dir / f"{name}.png", (W, H))
        if opaque_count(arr) < 120:
            return np.zeros((H, W, 4), dtype=np.uint8)
        return clean_fringe_bleed(arr) if bleed else arr

    def get_depth(name: str) -> Optional[np.ndarray]:
        p = st.seethrough_dir / f"{name}_depth.png"
        if not p.exists():
            return None
        im = Image.open(p).convert("L")
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.BILINEAR)
        return np.array(im, dtype=np.float32)

    L = st.layers
    L["back_hair"] = get("back hair")
    L["front_hair"] = get("front hair")
    L["front_hair_1x_raw"] = L["front_hair"].copy()
    L["merged_shoulder_skin_mask"] = np.zeros((H, W), dtype=bool)
    L["headwear"] = get("headwear")
    L["face"] = get("face")
    L["ears"] = get("ears")
    L["earwear"] = get("earwear")
    st.fh_depth = get_depth("front hair")
    st.ears_depth = get_depth("ears")
    st.face_depth = get_depth("face")
    L["eyebrow"] = get("eyebrow")
    L["eyelash"] = get("eyelash")
    L["irides"] = get("irides")
    L["eyewhite"] = get("eyewhite")
    L["eyewear"] = get("eyewear")
    L["nose_raw"] = get("nose", bleed=False)
    L["mouth_raw"] = get("mouth", bleed=False)
    L["neck"] = get("neck")
    L["neckwear"] = get("neckwear", bleed=False)
    if opaque_count(L["neckwear"], 4) > 20:
        L["neckwear"][L["neckwear"][:, :, 3] < 4] = 0
    L["topwear"] = get("topwear")
    L["bottomwear"] = get("bottomwear")
    L["legwear"] = get("legwear")
    L["footwear"] = get("footwear")
    L["handwear"] = get("handwear")
    L["objects"] = get("objects")
    L["handwear_raw"] = L["handwear"].copy()
    L["objects_raw"] = L["objects"].copy()

    st.dual_scale_bh_vis = np.zeros((H, W), dtype=bool)
    if st.seethrough_head_dir is not None:
        hmeta = json.loads((st.seethrough_head_dir / "head_crop_meta.json").read_text(encoding="utf-8"))
        hx0, hy0, hx1, hy1 = [int(v) for v in hmeta["box"]]
        st.head_box = (hx0, hy0, hx1, hy1)
        hw_box, hh_box = hx1 - hx0, hy1 - hy0

        def get_head(name: str, bleed: bool = True, min_px: int = 40) -> Optional[np.ndarray]:
            p = st.seethrough_head_dir / f"{name}.png"
            if not p.exists():
                return None
            im = Image.open(p).convert("RGBA").resize((hw_box, hh_box), Image.Resampling.LANCZOS)
            sub = np.array(im, dtype=np.uint8)
            sub = strip_corner_artifacts(sub, corner_margin=max(24, int(min(hw_box, hh_box) * 0.08)), max_corner_area=200)
            sub[sub[:, :, 3] < 14] = 0
            m_sub = (sub[:, :, 3] >= 14).astype(np.uint8)
            n_sc, sc_lbl, sc_st, _ = cv2.connectedComponentsWithStats(m_sub, connectivity=8)
            for k in range(1, n_sc):
                if int(sc_st[k, cv2.CC_STAT_AREA]) <= 24 and int(sub[:, :, 3][sc_lbl == k].max()) < 40:
                    sub[sc_lbl == k] = 0
            canvas = np.zeros((H, W, 4), dtype=np.uint8)
            canvas[hy0:hy1, hx0:hx1] = sub
            if opaque_count(canvas) < min_px:
                return None
            return clean_fringe_bleed(canvas) if bleed else canvas

        def get_head_depth(name: str, base_d: Optional[np.ndarray]) -> Optional[np.ndarray]:
            p = st.seethrough_head_dir / f"{name}_depth.png"
            if not p.exists():
                return base_d
            im = Image.open(p).convert("L").resize((hw_box, hh_box), Image.Resampling.BILINEAR)
            out_d = base_d.copy() if base_d is not None else np.zeros((H, W), dtype=np.float32)
            out_d[hy0:hy1, hx0:hx1] = np.array(im, dtype=np.float32)
            return out_d

        for lname, state_k, do_bleed, mpx in [
            ("ears", "ears", True, 40),
            ("earwear", "earwear", True, 30),
            ("eyebrow", "eyebrow", True, 30),
            ("eyelash", "eyelash", True, 40),
            ("irides", "irides", True, 30),
            ("eyewhite", "eyewhite", True, 30),
            ("eyewear", "eyewear", True, 30),
            ("nose", "nose_raw", False, 15),
            ("mouth", "mouth_raw", False, 15),
        ]:
            ha = get_head(lname, bleed=do_bleed, min_px=mpx)
            if ha is not None:
                if lname in ("earwear", "eyewear") and opaque_count(L[state_k]) < mpx:
                    ha_m = (ha[:, :, 3] > 60) & (st.orig[:, :, 3] > 120)
                    if int(ha_m.sum()) < mpx:
                        continue
                    d_ha = np.linalg.norm(st.orig[ha_m, :3].astype(np.float32) - ha[ha_m, :3].astype(np.float32), axis=-1)
                    if float(np.median(d_ha)) > 42.0:
                        print(f"  [dual_scale] rejected hallucinated 2x {lname} ({int(ha_m.sum())}px, orig_med_d={float(np.median(d_ha)):.1f})")
                        continue
                L[state_k] = ha
                if lname == "ears":
                    st.ears_depth = get_head_depth("ears", st.ears_depth)
                st.dual_scale_upgraded.append(lname)

        # Rescue disconnected cranial headwear components (bonnets, hats, horns, veils) that 1x See-through
        # misclassified into `topwear.png` strictly above the face chin while the real garment sits below the neck.
        if opaque_count(L["topwear"]) > 800 and opaque_count(L["face"]) > 500:
            f_ys_hw = np.where(L["face"][:, :, 3] > 60)[0]
            if len(f_ys_hw) > 100:
                f_y0_hw, f_y1_hw = int(f_ys_hw.min()), int(f_ys_hw.max())
                f_cy_hw = 0.5 * (f_y0_hw + f_y1_hw)
                tw_m_hw = (L["topwear"][:, :, 3] > 20).astype(np.uint8)
                n_tw_c, tw_lbl, tw_st, tw_cen = cv2.connectedComponentsWithStats(tw_m_hw, connectivity=8)
                has_torso_comp = any(
                    int(tw_st[k, cv2.CC_STAT_AREA]) >= 600 and float(tw_cen[k, 1]) > f_y1_hw
                    for k in range(1, n_tw_c)
                )
                if has_torso_comp:
                    rescued_m = np.zeros((H, W), dtype=bool)
                    for k in range(1, n_tw_c):
                        area_k = int(tw_st[k, cv2.CC_STAT_AREA])
                        y0_k = int(tw_st[k, cv2.CC_STAT_TOP])
                        y1_k = y0_k + int(tw_st[k, cv2.CC_STAT_HEIGHT])
                        cy_k = float(tw_cen[k, 1])
                        if area_k >= 400 and y1_k < f_y1_hw and cy_k < f_cy_hw:
                            rescued_m |= (tw_lbl == k)
                    if int(rescued_m.sum()) >= 400:
                        resc_dil = cv2.dilate(rescued_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                        take_m = resc_dil & (L["topwear"][:, :, 3] > 0)
                        src_hw = L["topwear"][take_m]
                        dst_hw = L["headwear"][take_m]
                        keep_src = src_hw[:, 3] > dst_hw[:, 3]
                        dst_hw[keep_src] = src_hw[keep_src]
                        L["headwear"][take_m] = dst_hw
                        L["topwear"][take_m] = 0
                        st.hygiene["topwear_to_headwear_rescued_px"] = int(take_m.sum())
                        print(f"  [headwear_rescue] moved {int(take_m.sum())}px disconnected cranial headwear component topwear -> headwear")

        h_hw = get_head("headwear", bleed=True, min_px=80)
        if h_hw is not None and opaque_count(L["headwear"]) >= 80:
            hw_m1 = L["headwear"][:, :, 3] > 30
            hw_m2 = h_hw[:, :, 3] > 30
            in_box_m = np.zeros((H, W), dtype=bool)
            in_box_m[max(0, hy0) : min(H, hy1), max(0, hx0) : min(W, hx1)] = True
            hw_iou = float((hw_m1 & hw_m2).sum()) / max(int((hw_m1 | hw_m2).sum()), 1)
            hw_ok = float((hw_m1 & in_box_m).sum()) / max(int(hw_m1.sum()), 1) >= 0.95 and hw_iou >= 0.45
            if hw_ok and int((hw_m2 & (st.orig[:, :, 3] > 120)).sum()) >= 80:
                vis1 = hw_m1 & (st.orig[:, :, 3] > 120)
                vis2 = hw_m2 & (st.orig[:, :, 3] > 120)
                d1 = float(np.median(np.linalg.norm(L["headwear"][vis1, :3].astype(np.float32) - st.orig[vis1, :3].astype(np.float32), axis=-1))) if np.any(vis1) else 999.0
                d2 = float(np.median(np.linalg.norm(h_hw[vis2, :3].astype(np.float32) - st.orig[vis2, :3].astype(np.float32), axis=-1)))
                if d2 > d1 + 14.0:
                    hw_ok = False
            if hw_ok:
                L["headwear"] = h_hw
                st.dual_scale_upgraded.append("headwear")
            else:
                print(f"  [dual_scale] rejected hallucinated 2x headwear (iou={hw_iou:.2f}, 1x_px={int(hw_m1.sum())}, 2x_px={int(hw_m2.sum())})")

        h_fh = get_head("front hair", bleed=True, min_px=200)
        if h_fh is not None:
            yy_ds = np.arange(H)[:, None]
            bot_seed = (h_fh[:, :, 3] > 35) & (yy_ds >= hy1 - 24) & (yy_ds < hy1)
            # Also detect long chest-draping 1x front side-locks that 2x head crop truncated at chin level!
            h_fh_ys = np.where(h_fh[:, :, 3] > 35)[0]
            h_fh_y1 = int(h_fh_ys.max()) if len(h_fh_ys) else hy1
            h_fh_dil = cv2.dilate((h_fh[:, :, 3] > 25).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1) > 128
            extra_1x = (L["front_hair"][:, :, 3] > 25) & (h_fh[:, :, 3] < 25) & (yy_ds >= max(0, h_fh_y1 - 80))
            n_ex, ex_lbl, ex_st, _ = cv2.connectedComponentsWithStats(extra_1x.astype(np.uint8), connectivity=8)
            attached_1x = np.zeros((H, W), dtype=bool)
            for k in range(1, n_ex):
                if int(ex_st[k, cv2.CC_STAT_AREA]) >= 220:
                    comp = ex_lbl == k
                    if np.any(comp & h_fh_dil):
                        attached_1x |= comp
            if int(bot_seed.sum()) < 40 and not np.any(attached_1x):
                L["front_hair"] = h_fh
            elif int(bot_seed.sum()) < 40 and np.any(attached_1x):
                # Keep 2x head bangs/temples sharp while seamlessly preserving connected 1x chest side-locks!
                ext_dil = cv2.dilate(attached_1x.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
                a_ext = (L["front_hair"][:, :, 3].astype(np.float32) / 255.0) * cv2.GaussianBlur(ext_dil.astype(np.float32), (9, 9), 2.2)
                a_h = h_fh[:, :, 3].astype(np.float32) / 255.0
                a_tot = np.clip(a_h + a_ext * (1.0 - a_h), 0.0, 1.0)
                safe_t = np.maximum(a_tot, 1e-4)
                out_fh = np.zeros((H, W, 4), dtype=np.uint8)
                for c in range(3):
                    out_fh[:, :, c] = np.clip(
                        (h_fh[:, :, c].astype(np.float32) * a_h + L["front_hair"][:, :, c].astype(np.float32) * a_ext * (1.0 - a_h)) / safe_t,
                        0,
                        255,
                    ).astype(np.uint8)
                out_fh[:, :, 3] = np.clip(a_tot * 255.0, 0, 255).astype(np.uint8)
                L["front_hair"] = clean_fringe_bleed(out_fh)
                st.hygiene["front_hair_1x_preserved_px"] = int(attached_1x.sum())
                print(f"  [dual_scale] preserved {int(attached_1x.sum())}px of 1x lower front side-locks below 2x head front_hair")
            else:
                seed_dil = cv2.dilate(bot_seed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
                lower_1x_m = (L["front_hair"][:, :, 3] > 20) & (yy_ds >= hy1 - 36)
                n_lc, lc_lbl, _, _ = cv2.connectedComponentsWithStats(lower_1x_m.astype(np.uint8), connectivity=8)
                keep_lower = np.zeros((H, W), dtype=bool)
                for k in range(1, n_lc):
                    comp = lc_lbl == k
                    if np.any(comp & seed_dil):
                        keep_lower |= comp
                w_head = np.clip((float(hy1 - 12) - yy_ds.astype(np.float32)) / 24.0, 0.0, 1.0)
                w_head = np.broadcast_to(w_head, (H, W)).copy()
                w_head[~keep_lower & (yy_ds >= hy1 - 36)] = 1.0
                fh_1x_keep = L["front_hair"].copy()
                fh_1x_keep[~keep_lower & (yy_ds >= hy1 - 36)] = 0
                out_fh = np.zeros((H, W, 4), dtype=np.uint8)
                a1 = (h_fh[:, :, 3].astype(np.float32) / 255.0) * w_head
                a0 = (fh_1x_keep[:, :, 3].astype(np.float32) / 255.0) * (1.0 - w_head)
                at = np.clip(a1 + a0, 0.0, 1.0)
                safe_at = np.maximum(at, 1e-4)
                for c in range(3):
                    out_fh[:, :, c] = np.clip(
                        (h_fh[:, :, c].astype(np.float32) * a1 + fh_1x_keep[:, :, c].astype(np.float32) * a0) / safe_at,
                        0,
                        255,
                    ).astype(np.uint8)
                out_fh[:, :, 3] = np.clip(at * 255.0, 0, 255).astype(np.uint8)
                L["front_hair"] = clean_fringe_bleed(out_fh)
            if hy0 > 0 and np.any(L["front_hair_1x_raw"][:hy0, :, 3] > 20):
                top_1x = L["front_hair_1x_raw"]
                w_top = np.clip((float(hy0 + 10) - yy_ds.astype(np.float32)) / 14.0, 0.0, 1.0)
                w_top = np.broadcast_to(w_top, (H, W))
                a_top = (top_1x[:, :, 3].astype(np.float32) / 255.0) * w_top
                a_cur = L["front_hair"][:, :, 3].astype(np.float32) / 255.0
                a_out = np.clip(a_top + a_cur * (1.0 - a_top), 0.0, 1.0)
                safe_o = np.maximum(a_out, 1e-4)
                for c in range(3):
                    L["front_hair"][:, :, c] = np.clip(
                        (top_1x[:, :, c].astype(np.float32) * a_top + L["front_hair"][:, :, c].astype(np.float32) * a_cur * (1.0 - a_top)) / safe_o,
                        0,
                        255,
                    ).astype(np.uint8)
                L["front_hair"][:, :, 3] = np.clip(a_out * 255.0, 0, 255).astype(np.uint8)
                L["front_hair"] = clean_fringe_bleed(L["front_hair"])
            st.fh_depth = get_head_depth("front hair", st.fh_depth)
            st.dual_scale_upgraded.append("front_hair")

        h_bh = get_head("back hair", bleed=True, min_px=300)
        if h_bh is not None and opaque_count(L["back_hair"]) > 200:
            yy_b, xx_b = np.mgrid[0:H, 0:W].astype(np.float32)
            wx = np.minimum(np.clip((xx_b - hx0) / 36.0, 0.0, 1.0), np.clip((hx1 - 1 - xx_b) / 36.0, 0.0, 1.0))
            wy_top = np.clip((yy_b - hy0) / 14.0, 0.0, 1.0) if hy0 > 0 else np.ones((H, W), dtype=np.float32)
            wy_bot = np.clip((hy1 - 1 - yy_b) / 48.0, 0.0, 1.0)
            w_in = wx * wy_top * wy_bot
            w_in = w_in * w_in * (3.0 - 2.0 * w_in)
            not_hw = L["headwear"][:, :, 3] < 35
            bh_ok = (h_bh[:, :, 3] > 35) & (w_in > 0.01) & not_hw
            bh_ov = bh_ok & (L["back_hair"][:, :, 3] > 180) & (h_bh[:, :, 3] > 180)
            h_bh_rgb = h_bh[:, :, :3].copy()
            if int(bh_ov.sum()) > 200:
                lab_1x = cv2.cvtColor(L["back_hair"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                lab_2x = cv2.cvtColor(h_bh_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                for ch in range(3):
                    d_med = float(np.median(lab_1x[bh_ov, ch]) - np.median(lab_2x[bh_ov, ch]))
                    lab_2x[:, :, ch] = np.clip(lab_2x[:, :, ch] + np.clip(d_med, -22.0, 22.0), 0.0, 255.0)
                h_bh_rgb = cv2.cvtColor(lab_2x.astype(np.uint8), cv2.COLOR_LAB2RGB)
            w_eff = np.where(bh_ok, w_in * (h_bh[:, :, 3].astype(np.float32) / 255.0), 0.0)
            for c in range(3):
                L["back_hair"][:, :, c] = np.clip(
                    L["back_hair"][:, :, c].astype(np.float32) * (1.0 - w_eff) + h_bh_rgb[:, :, c].astype(np.float32) * w_eff,
                    0,
                    255,
                ).astype(np.uint8)
            add_a = np.where(not_hw, np.clip(h_bh[:, :, 3].astype(np.float32) * w_in, 0, 255), 0).astype(np.uint8)
            L["back_hair"][:, :, 3] = np.maximum(L["back_hair"][:, :, 3], add_a)
            fg_head_m = _union_alpha([L["face"], L["neck"], L["front_hair"], L["ears"], L["earwear"], L["topwear"]], thresh=30)
            st.dual_scale_bh_vis = (w_in > 0.60) & (h_bh[:, :, 3] > 180) & (st.orig[:, :, 3] > 180) & (~fg_head_m)
            st.dual_scale_upgraded.append("back_hair_head")

        print(f"  [dual_scale] fused {hmeta.get('scale', 0):.2f}x head crop box=({hx0},{hy0},{hx1},{hy1}) -> {st.dual_scale_upgraded}")

    for k in ("chest_bow_ribbon", "waist_bow_ribbon", "hair_tassel_pendant", "arm_L", "arm_R", "coat_back", "coat_front"):
        L[k] = np.zeros((H, W, 4), dtype=np.uint8)
    if st.studio_parts_dir is not None and st.studio_parts_dir.exists():
        def load_sp(fn: str) -> Optional[np.ndarray]:
            p = st.studio_parts_dir / fn
            return load_rgba(p, (W, H)) if p.exists() else None

        if (sp := load_sp("topwear_clean.png")) is not None:
            L["topwear"] = sp
        if (sp := load_sp("headwear_clean.png")) is not None:
            L["headwear"] = sp
        if (sp := load_sp("chest_bow_ribbon.png")) is not None:
            L["chest_bow_ribbon"] = sp
        if (sp := load_sp("waist_bow_ribbon.png")) is not None:
            L["waist_bow_ribbon"] = sp
        if (sp := load_sp("coat_back.png")) is not None:
            L["coat_back"] = sp
        if (sp := load_sp("coat_front.png")) is not None:
            L["coat_front"] = sp
        if (sp := load_sp("hair_tassel_pendant.png")) is not None:
            L["hair_tassel_pendant"] = sp
        if (sp := load_sp("arm_L.png")) is not None and (sp_r := load_sp("arm_R.png")) is not None:
            L["arm_L"], L["arm_R"] = sp, sp_r
            L["handwear"] = np.zeros((H, W, 4), dtype=np.uint8)
        for k in ("chest_bow_ribbon", "waist_bow_ribbon"):
            L[k] = drop_underlay_leak(L[k], L["topwear"], k)


def drop_underlay_leak(acc: np.ndarray, under: np.ndarray, name: str, max_dist: float = 25.0, min_area: int = 24) -> np.ndarray:
    """Remove patches of an accessory layer that are just the cloth or skin drawn under it.

    A pendant cut from the topwear often carries a strip of the skin or fabric between its parts; that strip
    then swings with the pendant. Where the accessory's color matches the opaque layer beneath it, the pixel
    belongs to the layer beneath. Only connected patches are removed, so matching specks inside the ornament stay.
    """
    if opaque_count(acc, 25) < 50 or opaque_count(under, 25) < 50:
        return acc
    dist = np.linalg.norm(acc[:, :, :3].astype(np.float32) - under[:, :, :3].astype(np.float32), axis=-1)
    match = (acc[:, :, 3] > 40) & (under[:, :, 3] > 200) & (dist < max_dist)
    match = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    n_lb, lbl, stats, _ = cv2.connectedComponentsWithStats(match.astype(np.uint8), connectivity=8)
    drop = np.zeros_like(match)
    for k in range(1, n_lb):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            drop |= lbl == k
    if not np.any(drop):
        return acc
    # The patch's own anti-aliased rim and the ink line it was cut along go with it.
    drop = cv2.dilate(drop.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    drop &= (acc[:, :, 3] > 0) & (dist < max_dist * 2.4)
    out = acc.copy()
    out[drop] = 0
    # Slivers the cut leaves behind (bits of the ink line beside the removed patch) are no longer attached to the ornament.
    n_lb, lbl, stats, _ = cv2.connectedComponentsWithStats((out[:, :, 3] > 40).astype(np.uint8), connectivity=8)
    if n_lb > 2:
        biggest = int(stats[1:, cv2.CC_STAT_AREA].max())
        for k in range(1, n_lb):
            if stats[k, cv2.CC_STAT_AREA] < 0.02 * biggest:
                out[lbl == k] = 0
    out[out[:, :, 3] <= 40] = 0
    print(f"  [{name}] dropped {int(drop.sum())}px that match the layer underneath (skin/cloth leaked into the accessory)")
    return out


def stage2_split_anatomy(st: BuildState) -> None:
    L, orig, W, H = st.layers, st.orig, st.W, st.H
    fys, fxs = np.where(L["face"][:, :, 3] > 20)
    st.fys, st.fxs = fys, fxs
    st.face_cx = float(np.mean(fxs)) if len(fxs) else W * 0.5
    iys, _ = np.where(L["irides"][:, :, 3] > 20)
    st.eye_y = float(np.mean(iys)) if len(iys) else (float(np.percentile(fys, 45)) if len(fys) else H * 0.40)

    # Earring gemstone solidification + deduplicating hollow earring leaks from front_hair
    st.ew_solid_mask = np.zeros((H, W), dtype=bool)
    st.ew_erased_from_fh = np.zeros((H, W), dtype=bool)
    if opaque_count(L["earwear"]) > 40:
        ew = L["earwear"]
        ew_hull = ndimage.binary_fill_holes(ew[:, :, 3] > 65)
        orig_f3_ew = orig[:, :, :3].astype(np.float32)
        bh_f3_ew = L["back_hair"][:, :, :3].astype(np.float32)
        d_orig_bh = np.linalg.norm(orig_f3_ew - bh_f3_ew, axis=-1)
        bh_vis_px = (L["back_hair"][:, :, 3] > 200) & (ew[:, :, 3] < 10) & (L["face"][:, :, 3] < 20)
        hair_med_ew = np.median(orig_f3_ew[bh_vis_px], axis=0) if np.any(bh_vis_px) else np.array([128.0, 128.0, 128.0])
        d_orig_hmed = np.linalg.norm(orig_f3_ew - hair_med_ew, axis=-1)
        is_bg_through_hoop = (
            ew_hull
            & (ew[:, :, 3] < 195)
            & ((orig[:, :, 3] < 40) | ((L["back_hair"][:, :, 3] > 100) & ((d_orig_bh < 32.0) | (d_orig_hmed < 34.0))))
        )
        ew_jewel_fill = ew_hull & (~is_bg_through_hoop) & (ew[:, :, 3] >= 18) & (ew[:, :, 3] < 245) & (orig[:, :, 3] > 180)
        if np.any(ew_jewel_fill):
            ew[:, :, 3] = np.where(ew_jewel_fill, 255, ew[:, :, 3]).astype(np.uint8)
        if np.any(is_bg_through_hoop):
            ew[is_bg_through_hoop] = 0
        ew = refine_layer_edges_with_orig(ew, orig, front_occ=(L["face"][:, :, 3] > 210), radius=2, eps=1.5e-3, band_px=3)
        L["earwear"] = clean_fringe_bleed(ew)
        st.ew_solid_mask = L["earwear"][:, :, 3] > 35

        if opaque_count(L["front_hair"]) > 200 and np.any(st.ew_solid_mask):
            ew_comp_hull = ndimage.binary_fill_holes(st.ew_solid_mask) | st.ew_solid_mask
            n_ewc, ewc_lbl, ewc_st, _ = cv2.connectedComponentsWithStats(ew_comp_hull.astype(np.uint8), connectivity=8)
            erase_fh = np.zeros((H, W), dtype=bool)
            for k in range(1, n_ewc):
                area_k = int(ewc_st[k, cv2.CC_STAT_AREA])
                if area_k < 40:
                    continue
                comp = ewc_lbl == k
                ov_fh_cnt = int((comp & (L["front_hair"][:, :, 3] > 15)).sum())
                hole_in_fh_cnt = int((comp & (L["front_hair"][:, :, 3] < 140)).sum())
                if ov_fh_cnt > int(area_k * 0.15) and hole_in_fh_cnt > int(area_k * 0.12):
                    erase_fh |= comp & st.ew_solid_mask
            if np.any(erase_fh):
                st.ew_erased_from_fh = erase_fh.copy()
                er_dil = cv2.dilate(erase_fh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                er_soft = cv2.GaussianBlur(er_dil.astype(np.float32) / 255.0, (3, 3), 0.7)
                L["front_hair"][:, :, 3] = np.clip(L["front_hair"][:, :, 3].astype(np.float32) * (1.0 - er_soft), 0, 255).astype(np.uint8)
                L["front_hair"][L["front_hair"][:, :, 3] < 6] = 0

    # Depth-guided hair Z-routing (front_hair behind ear/face plane -> back_hair)
    st.transferred_bh_vis = np.zeros((H, W), dtype=bool)
    if st.fh_depth is not None and opaque_count(L["front_hair"]) > 200:
        ear_solid_d = L["ears"][:, :, 3] > 128
        face_solid_d = L["face"][:, :, 3] > 128
        plane_d: Optional[float] = None
        if st.ears_depth is not None and int(ear_solid_d.sum()) >= 80:
            plane_d = float(np.median(st.ears_depth[ear_solid_d]))
        elif st.face_depth is not None and int(face_solid_d.sum()) >= 200:
            plane_d = float(np.median(st.face_depth[face_solid_d]))
        if plane_d is not None:
            ear_ys_d = np.where(ear_solid_d)[0]
            ear_top_ref = int(ear_ys_d.min()) if len(ear_ys_d) >= 40 else (int(fys.min() + (fys.max() - fys.min()) * 0.35) if len(fys) else int(H * 0.2))
            fh_m_d = L["front_hair"][:, :, 3] > 20
            deep_raw = fh_m_d & (st.fh_depth > plane_d + 4.0)
            n_dc, dc_lbl, dc_st, _ = cv2.connectedComponentsWithStats(deep_raw.astype(np.uint8), connectivity=8)
            deep_keep = np.zeros((H, W), dtype=bool)
            for k in range(1, n_dc):
                area_k = int(dc_st[k, cv2.CC_STAT_AREA])
                if area_k < 500:
                    continue
                comp = dc_lbl == k
                if int(dc_st[k, cv2.CC_STAT_TOP] + dc_st[k, cv2.CC_STAT_HEIGHT]) < ear_top_ref:
                    continue
                if float((comp & (L["face"][:, :, 3] > 40)).sum()) / area_k >= 0.25:
                    continue
                if float((comp & (L["headwear"][:, :, 3] > 40)).sum()) / area_k >= 0.25:
                    continue
                # Never route front chest-draping hair locks to back_hair when `orig` clearly shows them IN FRONT OF `topwear`!
                ov_tw = comp & (L["topwear"][:, :, 3] > 40) & (orig[:, :, 3] > 80)
                if int(ov_tw.sum()) >= 40:
                    d_fh_o = np.linalg.norm(orig[ov_tw, :3].astype(np.float32) - L["front_hair"][ov_tw, :3].astype(np.float32), axis=-1)
                    d_tw_o = np.linalg.norm(orig[ov_tw, :3].astype(np.float32) - L["topwear"][ov_tw, :3].astype(np.float32), axis=-1)
                    if float((d_fh_o < d_tw_o + 12.0).mean()) >= 0.45:
                        continue
                deep_keep |= comp
            if int(deep_keep.sum()) >= 500:
                dk_u8 = cv2.morphologyEx(deep_keep.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                dk_u8 &= (fh_m_d.astype(np.uint8) * 255)
                dk_soft = cv2.GaussianBlur(dk_u8.astype(np.float32) / 255.0, (3, 3), 0.75)
                shallow_core = cv2.erode((fh_m_d & (~(dk_u8 > 128))).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
                dk_rm_u8 = cv2.dilate(dk_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
                dk_rm_u8[shallow_core] = 0
                dk_rm_soft = np.maximum(dk_soft, cv2.GaussianBlur(dk_rm_u8.astype(np.float32) / 255.0, (3, 3), 0.6))
                ear_ew_face_pad = cv2.dilate(
                    ((L["ears"][:, :, 3] > 20) | st.ew_solid_mask | (L["earwear"][:, :, 3] > 20) | (L["face"][:, :, 3] > 20)).astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                    iterations=1,
                ) > 128
                t_alpha = np.where(~ear_ew_face_pad, (L["front_hair"][:, :, 3].astype(np.float32) / 255.0) * dk_soft, 0.0)
                if float(t_alpha.max()) > 0.1:
                    st.transferred_bh_vis |= (t_alpha > 0.50) & (orig[:, :, 3] > 180)
                    dst_a = L["back_hair"][:, :, 3].astype(np.float32) / 255.0
                    out_a = t_alpha + dst_a * (1.0 - t_alpha)
                    safe_oa = np.maximum(out_a, 1e-4)
                    for c in range(3):
                        out_c = (L["front_hair"][:, :, c].astype(np.float32) * t_alpha + L["back_hair"][:, :, c].astype(np.float32) * dst_a * (1.0 - t_alpha)) / safe_oa
                        L["back_hair"][:, :, c] = np.clip(out_c, 0, 255).astype(np.uint8)
                    L["back_hair"][:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
                    L["back_hair"] = clean_fringe_bleed(L["back_hair"])
                L["front_hair"][:, :, 3] = np.clip(L["front_hair"][:, :, 3].astype(np.float32) * (1.0 - dk_rm_soft), 0, 255).astype(np.uint8)
                L["front_hair"][L["front_hair"][:, :, 3] < 16] = 0
                n_fc, fc_lbl, fc_st, _ = cv2.connectedComponentsWithStats((L["front_hair"][:, :, 3] > 16).astype(np.uint8), connectivity=8)
                for k in range(1, n_fc):
                    if int(fc_st[k, cv2.CC_STAT_AREA]) < 60:
                        L["front_hair"][fc_lbl == k] = 0
                L["front_hair"] = clean_fringe_bleed(L["front_hair"])
                print(f"  [depth_hair_route] routed {int((dk_u8 > 128).sum())}px behind-plane hair (depth>{plane_d + 4.0:.1f}) front_hair -> back_hair")

    L["brow_L"], L["brow_R"] = split_bilateral(L["eyebrow"], st.face_cx)
    L["lash_L"], L["lash_R"] = split_bilateral(L["eyelash"], st.face_cx)
    L["iris_L"], L["iris_R"] = split_bilateral(L["irides"], st.face_cx)
    L["white_L"], L["white_R"] = split_bilateral(L["eyewhite"], st.face_cx)
    L["ear_L"], L["ear_R"] = split_bilateral(L["ears"], st.face_cx)
    L["earwear_L"], L["earwear_R"] = split_bilateral(L["earwear"], st.face_cx)
    hw_single_center = st.single_headwear
    if not hw_single_center and opaque_count(L["headwear"], 20) >= 50:
        n_hwc, _, hw_st, _ = cv2.connectedComponentsWithStats((L["headwear"][:, :, 3] > 12).astype(np.uint8), connectivity=8)
        for k_hw in range(1, n_hwc):
            if int(hw_st[k_hw, cv2.CC_STAT_AREA]) < 120:
                continue
            hx0_c, _, hbw_c, _ = hw_st[k_hw, :4]
            if hx0_c < st.face_cx - 12 and (hx0_c + hbw_c) > st.face_cx + 12:
                hw_single_center = True
                break
    if hw_single_center:
        L["headwear_L"] = np.zeros_like(L["headwear"])
        L["headwear_R"] = np.zeros_like(L["headwear"])
    else:
        L["headwear_L"], L["headwear_R"] = split_bilateral(L["headwear"], st.face_cx, min_px=250)

    if opaque_count(L["white_L"]) < 140 and opaque_count(L["lash_L"]) > 100 and opaque_count(L["iris_L"]) > 50:
        L["white_L"] = synthesize_sclera_for_eye(orig, L["lash_L"], L["iris_L"], L["face"])
        st.synth_sclera.append("L")
    if opaque_count(L["white_R"]) < 140 and opaque_count(L["lash_R"]) > 100 and opaque_count(L["iris_R"]) > 50:
        L["white_R"] = synthesize_sclera_for_eye(orig, L["lash_R"], L["iris_R"], L["face"])
        st.synth_sclera.append("R")

    L["white_L"] = refine_sclera_clean(L["white_L"], L["face"])
    L["white_R"] = refine_sclera_clean(L["white_R"], L["face"])

    L["lash_u_L"], L["lash_d_L"], _ = split_eyelash_upper_lower(L["lash_L"], L["iris_L"], L["white_L"], face=L["face"])
    L["lash_u_R"], L["lash_d_R"], _ = split_eyelash_upper_lower(L["lash_R"], L["iris_R"], L["white_R"], face=L["face"])
    L["lash_u_L"], es_u_L = refine_eyelash_clean(L["lash_u_L"], L["face"], is_lower=False, orig=orig, front_hair=L["front_hair"], sclera=L["white_L"], return_eyeshadow=True)
    L["lash_u_R"], es_u_R = refine_eyelash_clean(L["lash_u_R"], L["face"], is_lower=False, orig=orig, front_hair=L["front_hair"], sclera=L["white_R"], return_eyeshadow=True)
    def _upper_ink(arr):
        m = arr[:, :, 3] > 140
        return np.percentile(arr[m, :3].astype(np.float32), 25, axis=0) if int(m.sum()) >= 12 else None
    L["lash_d_L"], es_d_L = refine_eyelash_clean(L["lash_d_L"], L["face"], is_lower=True, orig=orig, front_hair=L["front_hair"], sclera=L["white_L"], shared_ink_rgb=_upper_ink(L["lash_u_L"]), return_eyeshadow=True)
    L["lash_d_R"], es_d_R = refine_eyelash_clean(L["lash_d_R"], L["face"], is_lower=True, orig=orig, front_hair=L["front_hair"], sclera=L["white_R"], shared_ink_rgb=_upper_ink(L["lash_u_R"]), return_eyeshadow=True)
    L["brow_L"] = refine_brow_clean(L["brow_L"], L["face"])
    L["brow_R"] = refine_brow_clean(L["brow_R"], L["face"])

    for lm in (L["lash_L"], L["lash_R"]):
        ys, xs = np.where(lm[:, :, 3] > 20)
        if len(xs) > 20:
            st.eye_boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    sclera_eye_m = _union_alpha([L["white_L"], L["white_R"]], 20)
    upper_lash_m = _union_alpha([L["lash_u_L"], L["lash_u_R"]], 60)
    L["face"] = soften_face_eye_ghosts(L["face"], st.eye_boxes, sclera_mask=sclera_eye_m, upper_lash_mask=upper_lash_m)
    for es in (es_u_L, es_u_R, es_d_L, es_d_R):
        if opaque_count(es, 6) > 8:
            ea = es[:, :, 3:4].astype(np.float32) / 255.0
            fa = L["face"][:, :, 3:4].astype(np.float32) / 255.0
            L["face"][:, :, :3] = np.clip(es[:, :, :3].astype(np.float32) * ea + L["face"][:, :, :3].astype(np.float32) * (1.0 - ea), 0, 255).astype(np.uint8)
            L["face"][:, :, 3:4] = np.clip(np.maximum(fa, ea) * 255.0, 0, 255).astype(np.uint8)

    # Promote foreground over-body/over-face hair locks misclassified by See-through into `back_hair` -> `front_hair`
    if opaque_count(L["back_hair"]) > 300 and (opaque_count(L["topwear"]) > 300 or opaque_count(L["face"]) > 300) and len(fys) > 20:
        chin_y_p = int(fys.max())
        face_h_p = max(60, int(fys.max() - fys.min()))
        yy_p = np.arange(H)[:, None]
        zone_y_p = (yy_p >= max(0, int(fys.min()) - 25)) & (yy_p <= min(H, chin_y_p + int(face_h_p * 2.8)))
        facial_guard_p = _union_alpha([L["eyelash"], L["eyewhite"], L["irides"], L["eyebrow"], L["mouth_raw"], L["nose_raw"], L["ears"], L["earwear"], L["headwear"], L["neck"]], 20)
        # Composite continuous body foreground (bottomwear -> topwear -> handwear) so chest strands never clip at a cape/sleeve/waist seam
        body_comp_p = np.zeros((H, W, 4), dtype=np.float32)
        for bk_p in ("bottomwear", "topwear", "handwear"):
            b_arr = L.get(bk_p)
            if b_arr is None or opaque_count(b_arr) < 100:
                continue
            sa = b_arr[:, :, 3:4].astype(np.float32) / 255.0
            da = body_comp_p[:, :, 3:4]
            oa = sa + da * (1.0 - sa)
            body_comp_p[:, :, :3] = np.where(oa > 1e-5, (b_arr[:, :, :3].astype(np.float32) * sa + body_comp_p[:, :, :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-5), 0.0)
            body_comp_p[:, :, 3:4] = oa
        body_a_p = (body_comp_p[:, :, 3] * 255.0).astype(np.uint8)
        ov_bh_tw = (
            zone_y_p
            & (L["back_hair"][:, :, 3] > 100)
            & (body_a_p > 100)
            & (L["front_hair"][:, :, 3] < 40)
            & (L["face"][:, :, 3] < 40)
            & (~facial_guard_p)
            & (orig[:, :, 3] > 150)
        )
        ov_bh_fc = (
            zone_y_p
            & (L["back_hair"][:, :, 3] > 45)
            & (L["face"][:, :, 3] > 100)
            & (L["front_hair"][:, :, 3] < 40)
            & (~facial_guard_p)
            & (orig[:, :, 3] > 150)
        )
        if int(ov_bh_tw.sum()) >= 100 or int(ov_bh_fc.sum()) >= 70:
            of_p = orig[:, :, :3].astype(np.float32)
            dbh_p = np.linalg.norm(of_p - L["back_hair"][:, :, :3].astype(np.float32), axis=-1)
            dtw_p = np.linalg.norm(of_p - body_comp_p[:, :, :3], axis=-1)
            dfc_p = np.linalg.norm(of_p - L["face"][:, :, :3].astype(np.float32), axis=-1)
            # Multi-tone hair-palette guard (supports ombre/two-tone hair like navy->silver on Lyra):
            # sample up to 3 reference hair colors: front_hair median + upper & lower visible unoccluded back_hair medians
            hair_refs = []
            fh_ref_m = (L["front_hair"][:, :, 3] > 180) & (orig[:, :, 3] > 180)
            if int(fh_ref_m.sum()) > 200:
                hair_refs.append(np.median(of_p[fh_ref_m], axis=0))
            bh_vis_ref = (L["back_hair"][:, :, 3] > 180) & (body_a_p < 20) & (L["face"][:, :, 3] < 20) & (orig[:, :, 3] > 180)
            if int(bh_vis_ref.sum()) > 300:
                bh_ys = np.where(bh_vis_ref)[0]
                bh_mid_y = int(np.median(bh_ys))
                for sub_ref in (bh_vis_ref & (yy_p <= bh_mid_y), bh_vis_ref & (yy_p > bh_mid_y)):
                    if int(sub_ref.sum()) > 150:
                        hair_refs.append(np.median(of_p[sub_ref], axis=0))
            def _hair_dist(rgb_arr):
                if not hair_refs:
                    return np.zeros(rgb_arr.shape[:-1], dtype=np.float32)
                return np.minimum.reduce([np.linalg.norm(rgb_arr - ref, axis=-1) for ref in hair_refs])

            hair_dist_map = _hair_dist(of_p)
            hair_px_ok_all = hair_dist_map <= 95.0
            bh_win_tw = ov_bh_tw & ((dbh_p + 24.0) < dtw_p) & (dbh_p < dtw_p * 0.62) & (dbh_p < 65.0)
            bh_win_fc = ov_bh_fc & ((dbh_p + 26.0) < dfc_p) & (dbh_p < dfc_p * 0.65) & (dbh_p < 85.0)
            bh_win_p = bh_win_tw | bh_win_fc
            bh_open_p = cv2.morphologyEx(bh_win_p.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
            n_bp, bp_lbl, bp_st, _ = cv2.connectedComponentsWithStats(bh_open_p.astype(np.uint8), connectivity=8)
            promo_w = np.zeros((H, W), dtype=np.float32)
            promo_px = 0
            # Visible-hair domain for organic row-by-row upward strand tracing (never crosses bare skin/blouse/corset!)
            vis_strand_base = (
                (L["back_hair"][:, :, 3] > 40)
                & (orig[:, :, 3] > 120)
                & (~facial_guard_p)
                & hair_px_ok_all
                & ((body_a_p < 35) | ((dbh_p + 14.0) < dtw_p))
            )
            head_reach_y = chin_y_p + int(face_h_p * 0.65)
            for k in range(1, n_bp):
                area_k = int(bp_st[k, cv2.CC_STAT_AREA])
                comp = bp_lbl == k
                is_fc_lock = bool(np.any(comp & bh_win_fc))
                min_area_k = 70 if is_fc_lock else 450
                if area_k < min_area_k:
                    continue
                if hair_refs:
                    comp_med = np.median(of_p[comp], axis=0)
                    min_ref_d = min(float(np.linalg.norm(comp_med - ref)) for ref in hair_refs)
                    # Allow slightly wider tolerance only when orig overwhelmingly matches back_hair over topwear (ombre tips)
                    med_dbh = float(np.median(dbh_p[comp]))
                    med_dtw = float(np.median(dtw_p[comp]))
                    if min_ref_d > 85.0 and not (med_dbh < 38.0 and med_dtw > 120.0):
                        continue
                bx0 = int(bp_st[k, cv2.CC_STAT_LEFT])
                by0 = int(bp_st[k, cv2.CC_STAT_TOP])
                comp_dil = cv2.dilate(comp.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
                if is_fc_lock:
                    lock_core = (comp | (comp_dil & (L["back_hair"][:, :, 3] > 45) & (dbh_p + 12.0 < dfc_p))) & (~facial_guard_p)
                else:
                    non_skin_p = (L["face"][:, :, 3] < 35) & (~facial_guard_p)
                    # Local component palette tolerance handles ombre silver tips cleanly without pulling dark jacket/corset
                    comp_med_loc = np.median(of_p[comp], axis=0)
                    loc_ok = hair_px_ok_all | (np.linalg.norm(of_p - comp_med_loc[None, None, :], axis=-1) <= 75.0)
                    lock_core = (comp | (comp_dil & loc_ok & (L["back_hair"][:, :, 3] > 35) & ((dbh_p + 12.0 < dtw_p) | (body_a_p < 30)))) & non_skin_p
                    lock_closed = cv2.morphologyEx(lock_core.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))) > 128
                    lock_core = (lock_core | (lock_closed & loc_ok & (L["back_hair"][:, :, 3] > 45) & ((dbh_p + 10.0 < dtw_p) | (body_a_p < 30)))) & non_skin_p
                # Organic row-by-row upward strand tracer: follows ONLY actual contiguous visible hair pixels up to temple/bangs!
                # Zero vertical column rectangles, zero skin/blouse/corset promotion!
                y_up0 = max(max(0, int(fys.min()) + int(face_h_p * 0.20)), by0 - int(face_h_p * 1.35))
                traced = np.zeros((H, W), dtype=bool)
                top_reached = by0
                if y_up0 < by0:
                    sub_guard = (~facial_guard_p) if is_fc_lock else ((L["face"][:, :, 3] < 35) & (~facial_guard_p))
                    comp_med_loc = np.median(of_p[comp], axis=0)
                    strand_dom = (vis_strand_base | ((L["back_hair"][:, :, 3] > 40) & (np.linalg.norm(of_p - comp_med_loc[None, None, :], axis=-1) <= 80.0) & ((body_a_p < 35) | ((dbh_p + 14.0) < dtw_p)))) & sub_guard
                    # Seed from top 6 rows of lock_core
                    active_row = np.any(lock_core[by0 : min(H, by0 + 6), :], axis=0)
                    # Adaptive lateral envelope (±22px around lock's upper x-span) so curved shoulder locks aren't flat-chopped
                    seed_xs = np.where(active_row)[0]
                    x_lo = max(0, int(seed_xs.min()) - 22) if len(seed_xs) else 0
                    x_hi = min(W, int(seed_xs.max()) + 23) if len(seed_xs) else W
                    kern_1d = np.ones((1, 7), dtype=np.uint8)
                    gap_rows = 0
                    for y_cur in range(by0 - 1, y_up0 - 1, -1):
                        dil_row = cv2.dilate(active_row.astype(np.uint8)[None, :], kern_1d, iterations=1)[0] > 0
                        cur_row = dil_row & strand_dom[y_cur]
                        cur_row[:x_lo] = False
                        cur_row[x_hi:] = False
                        if np.any(cur_row):
                            traced[y_cur] = cur_row
                            active_row = cur_row
                            top_reached = y_cur
                            gap_rows = 0
                        else:
                            gap_rows += 1
                            if gap_rows >= 6:
                                break
                # Reject disconnected lower clothing/corset/lace blobs that NEVER connect back up to head/collar hair!
                if not is_fc_lock:
                    fh_near = cv2.dilate((L["front_hair"][:, :, 3] > 40).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1) > 128
                    touches_fh = bool(np.any((lock_core | traced) & fh_near))
                    if top_reached > head_reach_y and not touches_fh:
                        continue
                full_lock = lock_core | traced
                # Bridge any narrow horizontal rim-light/shoulder-top slit where `lock_core` meets upward `traced`
                # so dual-tone silver shoulder locks NEVER get sliced horizontally in half!
                bridge_guard = (~facial_guard_p) if is_fc_lock else ((L["face"][:, :, 3] < 35) & (~facial_guard_p))
                fl_closed = cv2.morphologyEx(full_lock.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 17))) > 128
                fl_closed = ndimage.binary_fill_holes(fl_closed)
                full_lock = (full_lock | (fl_closed & (L["back_hair"][:, :, 3] > 30))) & bridge_guard
                w_k = cv2.GaussianBlur(full_lock.astype(np.float32), (3, 3), 0.75)
                # Feather only the top 18px of the upward trace so root blends invisibly behind bangs/side-hair
                if top_reached < by0:
                    fade_h = min(20.0, max(8.0, float(by0 - top_reached) * 0.25))
                    yy_fade = np.arange(top_reached, min(by0, top_reached + int(fade_h) + 1), dtype=np.float32)
                    ramp = np.clip((yy_fade - top_reached) / fade_h, 0.0, 1.0)
                    ramp = ramp * ramp * (3.0 - 2.0 * ramp)
                    w_k[top_reached : top_reached + len(yy_fade), :] *= ramp[:, None]
                promo_w = np.maximum(promo_w, w_k)
                promo_px += int(full_lock.sum())
            # Also absorb any thin adjacent foreground hair wisps (e.g. a narrow curled silver tip right next to a
            # promoted shoulder lock that was pinched below min_area_k by MORPH_OPEN) so thin tips never stay behind
            # the jacket on `back_hair` and pop out as angular fragments during head turns!
            if promo_px >= 70:
                promo_near = cv2.dilate((promo_w > 0.15).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (53, 35))) > 128
                adj_wisp_raw = bh_win_tw & promo_near & (promo_w < 0.20) & (yy_p <= head_reach_y + int(face_h_p * 0.35))
                if int(adj_wisp_raw.sum()) >= 20:
                    n_aw, aw_lbl, aw_st, _ = cv2.connectedComponentsWithStats(adj_wisp_raw.astype(np.uint8), connectivity=8)
                    for ka in range(1, n_aw):
                        if int(aw_st[ka, cv2.CC_STAT_AREA]) < 20:
                            continue
                        comp_a = aw_lbl == ka
                        c_dil = cv2.dilate(comp_a.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                        c_loc = (comp_a | (c_dil & (L["back_hair"][:, :, 3] > 35) & ((dbh_p + 12.0 < dtw_p) | (body_a_p < 30)))) & (L["face"][:, :, 3] < 35) & (~facial_guard_p)
                        # Trace up cleanly into `promo_w` / `front_hair`
                        ay0 = int(aw_st[ka, cv2.CC_STAT_TOP])
                        ax0 = max(0, int(aw_st[ka, cv2.CC_STAT_LEFT]) - 14)
                        ax1 = min(W, int(aw_st[ka, cv2.CC_STAT_LEFT] + aw_st[ka, cv2.CC_STAT_WIDTH]) + 14)
                        y_a_top = max(max(0, int(fys.min()) + int(face_h_p * 0.20)), ay0 - int(face_h_p * 0.85))
                        act_r = np.any(c_loc[ay0 : min(H, ay0 + 6), :], axis=0)
                        tr_a = np.zeros((H, W), dtype=bool)
                        k1d = np.ones((1, 7), dtype=np.uint8)
                        g_r = 0
                        for yc in range(ay0 - 1, y_a_top - 1, -1):
                            dr_a = cv2.dilate(act_r.astype(np.uint8)[None, :], k1d, iterations=1)[0] > 0
                            cr_a = dr_a & (L["back_hair"][:, :, 3][yc] > 35) & ((body_a_p[yc] < 35) | (dbh_p[yc] + 12.0 < dtw_p[yc])) & (~facial_guard_p[yc])
                            cr_a[:ax0] = False
                            cr_a[ax1:] = False
                            if np.any(cr_a):
                                tr_a[yc] = cr_a
                                act_r = cr_a
                                g_r = 0
                            else:
                                g_r += 1
                                if g_r >= 5:
                                    break
                        fl_a = c_loc | tr_a
                        w_a = cv2.GaussianBlur(fl_a.astype(np.float32), (3, 3), 0.7)
                        promo_w = np.maximum(promo_w, w_a)
                        promo_px += int(fl_a.sum())
                src_a = (L["back_hair"][:, :, 3].astype(np.float32) / 255.0) * promo_w
                dst_a = L["front_hair"][:, :, 3].astype(np.float32) / 255.0
                out_a = np.clip(src_a + dst_a * (1.0 - src_a), 0.0, 1.0)
                safe_a = np.maximum(out_a, 1e-4)
                for c in range(3):
                    out_c = (L["back_hair"][:, :, c].astype(np.float32) * src_a + L["front_hair"][:, :, c].astype(np.float32) * dst_a * (1.0 - src_a)) / safe_a
                    L["front_hair"][:, :, c] = np.clip(out_c, 0, 255).astype(np.uint8)
                L["front_hair"][:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
                L["front_hair"] = clean_fringe_bleed(L["front_hair"])
                st.fg_hair_promoted_mask = promo_w > 0.15
                # On any side (viewer-left or viewer-right) that has NO substantial long visible back-hair tail
                # below the shoulder (e.g. asymmetric hair where the promoted lock IS the only lower hair on that side),
                # erase the promoted foreground lock from `back_hair` so no duplicate squared-off silver/pale fragments
                # peek out behind the front shoulder lock during head turns or arm swings!
                face_cx_p = int(0.5 * (int(fxs.min()) + int(fxs.max()))) if len(fxs) > 10 else (W // 2)
                xx_p = np.arange(W)[None, :]
                shoulder_low_y = min(H, chin_y_p + int(face_h_p * 0.45))
                erase_bh_m = np.zeros((H, W), dtype=bool)
                for side_m in (xx_p < face_cx_p, xx_p >= face_cx_p):
                    promo_side = (promo_w > 0.08) & side_m & (yy_p >= chin_y_p - int(face_h_p * 0.05))
                    if int(promo_side.sum()) < 80:
                        continue
                    vis_long_side = (
                        (L["back_hair"][:, :, 3] > 60)
                        & (body_a_p < 30)
                        & (L["face"][:, :, 3] < 30)
                        & (L["front_hair"][:, :, 3] < 30)
                        & (yy_p > shoulder_low_y)
                        & side_m
                    )
                    if int(vis_long_side.sum()) < 600:
                        erase_bh_m |= promo_side
                if np.any(erase_bh_m):
                    er_dil = cv2.dilate(erase_bh_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
                    er_w = cv2.GaussianBlur(er_dil.astype(np.float32) / 255.0, (9, 9), 2.0)
                    L["back_hair"][:, :, 3] = np.clip(L["back_hair"][:, :, 3].astype(np.float32) * (1.0 - er_w), 0, 255).astype(np.uint8)
                    L["back_hair"][L["back_hair"][:, :, 3] < 6] = 0
                st.hygiene["front_hair_promoted_from_back_px"] = int(promo_px)
                print(f"  [fg_hair_promote] promoted {promo_px}px of over-collar/face foreground hair locks back_hair -> front_hair (erased_dup_side={int(erase_bh_m.sum())}px)")

    L["bangs"], L["side_L"], L["side_R"] = split_front_hair_clusters(L["front_hair"], L["face"], st.eye_y)

    # Erase back-collar pixels from topwear where orig clearly shows neck (RGB + Lab-chroma aware for shadowed skin vs tan collar lining)
    if opaque_count(L["neck"]) > 100 and opaque_count(L["topwear"]) > 200:
        fh_occ_nt = L["front_hair"][:, :, 3] > 25
        ew_occ_nt = L["earwear"][:, :, 3] > 25
        tw_f_bc = L["topwear"][:, :, :3].astype(np.float32)
        tw_lum_bc = tw_f_bc.mean(axis=-1)
        ov_nt = (L["neck"][:, :, 3] > 120) & (L["topwear"][:, :, 3] > 100) & (L["face"][:, :, 3] < 30) & (~fh_occ_nt) & (~ew_occ_nt) & (orig[:, :, 3] > 150)
        if ov_nt.sum() > 50:
            orig_f3 = orig[:, :, :3].astype(np.float32)
            d_neck = np.linalg.norm(orig_f3 - L["neck"][:, :, :3].astype(np.float32), axis=-1)
            d_top = np.linalg.norm(orig_f3 - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
            orig_lab = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            nk_lab = cv2.cvtColor(L["neck"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            tw_lab = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            d_nk_ab = np.linalg.norm(orig_lab[:, :, 1:] - nk_lab[:, :, 1:], axis=-1)
            d_tw_ab = np.linalg.norm(orig_lab[:, :, 1:] - tw_lab[:, :, 1:], axis=-1)
            d_tw_nk = np.linalg.norm(L["topwear"][:, :, :3].astype(np.float32) - L["neck"][:, :, :3].astype(np.float32), axis=-1)
            d_tw_nk_ab = np.linalg.norm(tw_lab[:, :, 1:] - nk_lab[:, :, 1:], axis=-1)
            is_cloth_tw = (d_tw_nk_ab > 5.5) | (d_tw_nk > 45.0)
            orig_is_neck_chroma = (
                (orig_lab[:, :, 0] > 80.0)
                & (d_nk_ab < 8.5)
                & ((d_nk_ab + 3.0) < d_tw_ab)
                & (d_tw_nk_ab > 5.5)
                & (d_neck < 75.0)
                & (d_top > 20.0)
                & (d_neck < (d_top + 4.0))
            )
            orig_clearly_neck = ov_nt & is_cloth_tw & (
                (((d_neck + 16.0) < d_top) & ((d_top > 36.0) | ((d_top > 24.0) & (d_tw_nk > 48.0))))
                | orig_is_neck_chroma
            )
            # Only guard thick dark standing collar walls that orig actually confirms as visible front cloth (or under front_hair),
            # never dark back-collar linings hidden behind the exposed neck or chin.
            orig_confirms_dark_tw = (orig[:, :, 3] > 150) & (L["face"][:, :, 3] < 30) & (~fh_occ_nt) & (~ew_occ_nt) & (orig_f3.mean(axis=-1) < 125.0) & ((d_top + 10.0) < d_neck)
            dark_collar_wall = (L["topwear"][:, :, 3] > 100) & (tw_lum_bc < 95.0) & (orig_confirms_dark_tw | fh_occ_nt)
            dark_collar_solid = cv2.morphologyEx(dark_collar_wall.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            dark_collar_trim = (cv2.dilate(dark_collar_solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128) & (~orig_clearly_neck)
            standing_collar_guard = (L["topwear"][:, :, 3] > 100) & (fh_occ_nt | dark_collar_trim)
            top_owns = (ov_nt & (~orig_is_neck_chroma) & (((d_top + 10.0) < d_neck) | (d_top < 20.0))) | standing_collar_guard
            back_collar = orig_clearly_neck & (~top_owns)
            if back_collar.sum() > 80:
                bc_u8 = back_collar.astype(np.uint8) * 255
                bc_u8 = cv2.morphologyEx(bc_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                bc_u8 = cv2.morphologyEx(bc_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                neck_in = (L["neck"][:, :, 3] > 120) & (~top_owns)
                bys, bxs = np.where(bc_u8 > 128)
                if len(bxs) > 0:
                    y_bot_by_x: Dict[int, int] = {}
                    for x in range(int(bxs.min()), int(bxs.max()) + 1):
                        col_bc = np.where(bc_u8[:, x] > 128)[0]
                        if len(col_bc) > 0:
                            y_bot = int(col_bc.max())
                            y_bot_by_x[x] = y_bot
                            top_block = np.where(top_owns[: y_bot + 1, x])[0]
                            y_top_lim = int(top_block.max()) + 1 if len(top_block) else 0
                            if y_top_lim <= y_bot:
                                bc_u8[y_top_lim : y_bot + 1, x] = np.where(
                                    neck_in[y_top_lim : y_bot + 1, x], 255, bc_u8[y_top_lim : y_bot + 1, x]
                                )
                    if np.any(ew_occ_nt) and y_bot_by_x:
                        known_xs = np.array(sorted(y_bot_by_x.keys()), dtype=np.int32)
                        ew_cols = np.where(np.any(ew_occ_nt & neck_in & (L["topwear"][:, :, 3] > 100) & is_cloth_tw, axis=0))[0]
                        for x in ew_cols:
                            if int(x) in y_bot_by_x:
                                continue
                            idx_near = int(np.argmin(np.abs(known_xs - int(x))))
                            if abs(int(known_xs[idx_near]) - int(x)) <= 22:
                                y_bot_e = y_bot_by_x[int(known_xs[idx_near])]
                                top_block = np.where(top_owns[: y_bot_e + 1, x])[0]
                                y_top_lim = int(top_block.max()) + 1 if len(top_block) else 0
                                if y_top_lim <= y_bot_e:
                                    bc_u8[y_top_lim : y_bot_e + 1, x] = np.where(
                                        (ew_occ_nt & neck_in & is_cloth_tw)[y_top_lim : y_bot_e + 1, x],
                                        255,
                                        bc_u8[y_top_lim : y_bot_e + 1, x],
                                    )
                bc_u8[top_owns] = 0
                bc_soft = cv2.GaussianBlur(bc_u8.astype(np.float32) / 255.0, (3, 3), 0.75)
                bc_soft = np.where(top_owns, 0.0, bc_soft)
                L["topwear"][:, :, 3] = np.clip(L["topwear"][:, :, 3].astype(np.float32) * (1.0 - bc_soft), 0, 255).astype(np.uint8)
                L["topwear"][L["topwear"][:, :, 3] < 4] = 0
        else:
            top_owns = np.zeros(L["neck"].shape[:2], dtype=bool)
            is_cloth_tw = np.ones(L["neck"].shape[:2], dtype=bool)
        # Smooth any jagged dark-fringe SKIN boundary where topwear's exposed bare upper chest meets neck (`首`)
        # Strictly skip cloth/cream/colored shirt collars (`is_cloth_tw`) and their crisp dark ink necklines!
        tw_a_m = L["topwear"][:, :, 3] > 20
        nk_a_m = L["neck"][:, :, 3] > 160
        f_ys_sk = np.where(L["face"][:, :, 3] > 180)[0]
        if len(f_ys_sk) > 40:
            fy0_sk, fy1_sk = int(f_ys_sk.min()), int(f_ys_sk.max())
            chin_sk = (L["face"][:, :, 3] > 200) & (np.arange(H)[:, None] >= int(fy0_sk + 0.65 * (fy1_sk - fy0_sk))) & (np.arange(H)[:, None] <= int(fy1_sk - 4))
            face_skin_ref = np.percentile(L["face"][chin_sk, :3].astype(np.float32), 60, axis=0) if int(chin_sk.sum()) >= 40 else np.median(L["face"][L["face"][:, :, 3] > 200, :3].astype(np.float32), axis=0)
        else:
            face_skin_ref = None
        ov_skin = tw_a_m & nk_a_m & (L["face"][:, :, 3] < 30) & (~top_owns) & (~is_cloth_tw)
        if face_skin_ref is not None and np.any(ov_skin):
            d_tw_fskin = np.linalg.norm(L["topwear"][:, :, :3].astype(np.float32) - face_skin_ref[None, None, :], axis=-1)
            d_tw_orig_sk = np.linalg.norm(orig[:, :, :3].astype(np.float32) - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
            ov_skin &= (d_tw_fskin < 34.0) & (~((d_tw_orig_sk < 24.0) & (d_tw_fskin > 18.0)))
        if ov_skin.sum() > 40:
            dist_tw = cv2.distanceTransform(tw_a_m.astype(np.uint8), cv2.DIST_L2, 5)
            tw_rgb = L["topwear"][:, :, :3].astype(np.float32)
            tw_lum = tw_rgb.mean(axis=-1)
            tw_sat = tw_rgb.max(axis=-1) - tw_rgb.min(axis=-1)
            # Protect crisp white shirt collars (high lum, low sat) and dark blazer lapels (low lum),
            # while cleanly erasing & feathering the dark premultiplied fringe along exposed chest skin!
            is_white_collar = (tw_lum >= 218.0) & (tw_sat <= 16.0)
            is_dark_lapel = tw_lum <= 88.0
            seam_band = ov_skin & (dist_tw <= 11.0) & (~is_white_collar) & (~is_dark_lapel)
            if seam_band.sum() > 15:
                ramp = np.clip((dist_tw - 4.5) / 6.5, 0.0, 1.0)
                cur_a = L["topwear"][:, :, 3].astype(np.float32)
                L["topwear"][:, :, 3] = np.where(seam_band, np.clip(cur_a * ramp, 0, 255), cur_a).astype(np.uint8)
                L["topwear"][L["topwear"][:, :, 3] < 4] = 0

    # Detect chest jabot vs true bottomwear
    L["jabot"] = np.zeros_like(L["bottomwear"])
    L["real_bottom"] = np.zeros_like(L["bottomwear"])
    if opaque_count(L["bottomwear"]) > 300:
        bys, _ = np.where(L["bottomwear"][:, :, 3] > 20)
        tys, _ = np.where(L["topwear"][:, :, 3] > 20)
        b_top = int(bys.min())
        t_top = int(tys.min()) if len(tys) else int(H * 0.55)
        overlap = int(((L["bottomwear"][:, :, 3] > 20) & (L["topwear"][:, :, 3] > 20)).sum()) / max(opaque_count(L["bottomwear"]), 1)
        if b_top <= t_top + int(H * 0.22) and overlap > 0.55:
            L["jabot"] = L["bottomwear"]
        else:
            L["real_bottom"] = L["bottomwear"]

    # Composite legwear/footwear cleanly UNDER real_bottom while carving slit-dress openings where
    # bare thighs/stockings visibly win in `orig` (e.g. high-slit evening gowns like `r1999_quicksilver`)!
    for under_k in ("legwear", "footwear"):
        under = L.get(under_k)
        if under is not None and opaque_count(under) > 200:
            rb = L["real_bottom"]
            if opaque_count(rb) > 200:
                hand_occ_leg = _union_alpha([L["handwear"], L["arm_L"], L["arm_R"]], thresh=30)
                rb = resolve_overlap_by_orig(
                    rb, under, st.orig, margin=14.0, tuck_erode=-2, propagate_occluder=hand_occ_leg, strip_thin_inside=True
                )
            sa = rb[:, :, 3:4].astype(np.float32) / 255.0
            da = under[:, :, 3:4].astype(np.float32) / 255.0
            out_a = sa + da * (1.0 - sa)
            pre = rb[:, :, :3].astype(np.float32) * sa + under[:, :, :3].astype(np.float32) * da * (1.0 - sa)
            merged = np.zeros_like(rb)
            nz = out_a[:, :, 0] > 1e-4
            merged[nz, :3] = np.clip(pre[nz] / np.maximum(out_a[nz], 1e-4), 0, 255).astype(np.uint8)
            merged[:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
            L["real_bottom"] = merged


def stage3_resolve_overlaps_and_pigment(st: BuildState) -> None:
    L, orig, W, H = st.layers, st.orig, st.W, st.H

    hand_occ = _union_alpha([L["handwear"], L["arm_L"], L["arm_R"]], thresh=30)
    if opaque_count(L["real_bottom"]) > 200 and opaque_count(L["topwear"]) > 200:
        L["topwear"] = resolve_overlap_by_orig(
            L["topwear"], L["real_bottom"], orig, margin=10.0, tuck_erode=0, propagate_occluder=hand_occ, strip_thin_inside=True
        )
        tw_m = (L["topwear"][:, :, 3] > 10).astype(np.uint8)
        n_tc, tc_lbl, tc_st, _ = cv2.connectedComponentsWithStats(tw_m, connectivity=8)
        for k in range(1, n_tc):
            if int(tc_st[k, cv2.CC_STAT_AREA]) < 160:
                L["topwear"][tc_lbl == k] = 0

    st.sleeveless_lobe_mask, st.sleeveless_tuck_mask = resolve_sleeveless_shoulders(L, orig, st.hygiene)
    st.handwear_pre_carve = L["handwear"].copy()

    hw_pre_tw: Optional[np.ndarray] = None
    tw_front_seed = np.zeros((H, W), dtype=bool)
    hw_front_seed = np.zeros((H, W), dtype=bool)
    if opaque_count(L["handwear"]) > 200 and opaque_count(L["topwear"]) > 200:
        hw_pre_tw = L["handwear"].copy()
        ov_ht = (hw_pre_tw[:, :, 3] > 20) & (L["topwear"][:, :, 3] > 10) & (orig[:, :, 3] > 100)
        if np.any(ov_ht):
            of_ht = orig[:, :, :3].astype(np.float32)
            d_hw_ht = np.linalg.norm(of_ht - hw_pre_tw[:, :, :3].astype(np.float32), axis=-1)
            d_tw_ht = np.linalg.norm(of_ht - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
            # Topwear counts as sleeve-in-front wherever it is solid (>=120 alpha) OR a crisp cuff outline (>=55 alpha) matching `orig` far closer than `handwear`!
            tw_front_seed = ov_ht & (L["topwear"][:, :, 3] >= 55) & ((d_tw_ht + 12.0) < d_hw_ht)
            # Exposed arm/skin/glove wins wherever it matches `orig` better OR topwear is merely semi-transparent bleed!
            hw_front_seed = ov_ht & (hw_pre_tw[:, :, 3] > 40) & (
                ((d_hw_ht + 6.0) < d_tw_ht) | ((L["topwear"][:, :, 3] < 160) & (d_hw_ht < 52.0))
            )
        L["handwear"] = resolve_overlap_by_orig(
            L["handwear"], L["topwear"], orig, margin=10.0, tuck_erode=-2, propagate_occluder=(L["front_hair"][:, :, 3] > 20), strip_thin_inside=True
        )
    # Preserve large high-contrast skirt sashes/ribbons visibly crossing IN FRONT of an arm/sleeve (e.g. Claude Code's
    # black diagonal sash over white sleeve), while strictly NEVER carving small dark fingers resting on a dark skirt!
    if opaque_count(L["handwear"]) > 200 and opaque_count(L["real_bottom"]) > 200:
        ov_hb = (L["handwear"][:, :, 3] > 40) & (L["real_bottom"][:, :, 3] > 60) & (orig[:, :, 3] > 120)
        if int(ov_hb.sum()) >= 350:
            of_hb = orig[:, :, :3].astype(np.float32)
            d_rb_hb = np.linalg.norm(of_hb - L["real_bottom"][:, :, :3].astype(np.float32), axis=-1)
            d_hw_hb = np.linalg.norm(of_hb - L["handwear"][:, :, :3].astype(np.float32), axis=-1)
            rb_dom = ov_hb & ((d_rb_hb + 28.0) < d_hw_hb) & (d_rb_hb < 45.0)
            n_rbd, rbd_lbl, rbd_st, _ = cv2.connectedComponentsWithStats(rb_dom.astype(np.uint8), connectivity=8)
            carve_rb = np.zeros((H, W), dtype=bool)
            for k in range(1, n_rbd):
                if int(rbd_st[k, cv2.CC_STAT_AREA]) >= 350:
                    carve_rb |= (rbd_lbl == k)
            if np.any(carve_rb):
                carve_soft = cv2.GaussianBlur(carve_rb.astype(np.float32), (3, 3), 0.7)
                L["handwear"][:, :, 3] = np.clip(L["handwear"][:, :, 3].astype(np.float32) * (1.0 - carve_soft), 0, 255).astype(np.uint8)
                L["handwear"][L["handwear"][:, :, 3] < 8] = 0

    if opaque_count(L["handwear"]) > 300 and opaque_count(L["topwear"]) > 300:
        hw_m = (L["handwear"][:, :, 3] > 15).astype(np.uint8)
        n_hc, hc_lbl, hc_st, hc_cent = cv2.connectedComponentsWithStats(hw_m, connectivity=8)
        if n_hc > 2:
            major_ys = [float(hc_cent[k][1]) for k in range(1, n_hc) if int(hc_st[k, cv2.CC_STAT_AREA]) >= 4000]
            if major_ys:
                lower_arm_y = float(np.median(major_ys))
                top_dil = cv2.dilate((L["topwear"][:, :, 3] > 40).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1) > 128
                for k in range(1, n_hc):
                    area_k = int(hc_st[k, cv2.CC_STAT_AREA])
                    if area_k < 9000 and float(hc_cent[k][1]) < lower_arm_y - 55.0:
                        comp = hc_lbl == k
                        if float((comp & top_dil).sum()) / max(area_k, 1) >= 0.45:
                            # Only merge genuine bare-shoulder skin islands into `topwear` (never paste tiny
                            # cool-colored hair/cloth crumbs onto the top edge of a dark jacket shoulder!)
                            comp_rgb = L["handwear"][comp, :3].astype(np.float32)
                            comp_med = np.median(comp_rgb, axis=0) if len(comp_rgb) else np.zeros(3, np.float32)
                            comp_is_bare_skin = (
                                area_k >= 250
                                and float(comp_med.mean()) >= 155.0
                                and float(comp_med[0] - comp_med[2]) >= 5.0
                                and float((comp & (L["front_hair"][:, :, 3] > 25)).sum()) / max(area_k, 1) < 0.50
                            )
                            if comp_is_bare_skin and np.any(comp & (L["topwear"][:, :, 3] < 220)):
                                tw_solid = L["topwear"][:, :, 3] > 215
                                tw_er = cv2.erode(tw_solid.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
                                # Also strip See-through's 2-3px dark cut-border on `handwear` (`comp`) along the internal edge facing `topwear`!
                                hw_er = cv2.erode((L["handwear"][:, :, 3] > 180).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
                                near_tw = cv2.dilate((L["topwear"][:, :, 3] > 60).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
                                hw_clean_src = comp & (hw_er | (~near_tw))
                                if np.any(hw_clean_src):
                                    _, nn_hw = ndimage.distance_transform_edt(~hw_clean_src, return_indices=True)
                                    hw_rgb_clean = L["handwear"][nn_hw[0], nn_hw[1], :3].astype(np.float32)
                                else:
                                    hw_rgb_clean = L["handwear"][:, :, :3].astype(np.float32)
                                # Harmonize `handwear` shoulder skin tone to adjacent interior `topwear` bare skin so zero straight polygon step forms!
                                tw_skin_ref = tw_er & (cv2.dilate(comp.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)), iterations=1) > 128) & (L["topwear"][:, :, :3].mean(axis=-1) > 165.0)
                                hw_skin_ref = hw_clean_src & (hw_rgb_clean.mean(axis=-1) > 165.0)
                                if int(tw_skin_ref.sum()) >= 30 and int(hw_skin_ref.sum()) >= 30:
                                    delta_sh = np.clip(np.median(L["topwear"][tw_skin_ref, :3].astype(np.float32), axis=0) - np.median(hw_rgb_clean[hw_skin_ref], axis=0), -20.0, 20.0)
                                    hw_rgb_clean = np.clip(hw_rgb_clean + delta_sh[None, None, :], 0.0, 255.0)

                                # Protect vivid garment trim/piping on `topwear` (e.g. sleeveless straps) when merging bright bare shoulder skin!
                                of_sh = orig[:, :, :3].astype(np.float32)
                                d_tw_sh_o = np.linalg.norm(of_sh - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
                                d_hw_sh_o = np.linalg.norm(of_sh - hw_rgb_clean, axis=-1)
                                tw_hsv_m = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2HSV)
                                tw_keeps = (
                                    (L["topwear"][:, :, 3] > 120)
                                    & (orig[:, :, 3] > 120)
                                    & (tw_hsv_m[:, :, 1] >= 80)
                                    & (hw_rgb_clean.mean(axis=-1) > 165.0)
                                    & ((d_tw_sh_o + 14.0) < d_hw_sh_o)
                                )
                                comp_merge = comp & (~tw_keeps)
                                join_seam = comp_merge & (L["topwear"][:, :, 3] > 10) & (~tw_er)
                                dst_a = np.where(join_seam, 0.0, L["topwear"][:, :, 3].astype(np.float32) / 255.0)
                                src_a = L["handwear"][:, :, 3].astype(np.float32) / 255.0
                                out_a = dst_a + src_a * (1.0 - dst_a)
                                safe_a = np.maximum(out_a, 1e-5)
                                for c in range(3):
                                    merged = (L["topwear"][:, :, c].astype(np.float32) * dst_a + hw_rgb_clean[:, :, c] * src_a * (1.0 - dst_a)) / safe_a
                                    L["topwear"][:, :, c] = np.where(comp_merge, np.clip(merged, 0, 255), L["topwear"][:, :, c]).astype(np.uint8)
                                L["topwear"][:, :, 3] = np.where(comp_merge, np.clip(out_a * 255.0, 0, 255), L["topwear"][:, :, 3]).astype(np.uint8)
                                L["merged_shoulder_skin_mask"] |= comp_merge
                            L["handwear"][comp] = 0
        hw_m2 = (L["handwear"][:, :, 3] > 10).astype(np.uint8)
        n_hc2, hc_lbl2, hc_st2, _ = cv2.connectedComponentsWithStats(hw_m2, connectivity=8)
        for k in range(1, n_hc2):
            if int(hc_st2[k, cv2.CC_STAT_AREA]) < 120:
                L["handwear"][hc_lbl2 == k] = 0

    # Universal arm-to-sleeve joint-socket overpaint: keep continuous upper-arm skin/sleeve from raw `handwear`
    # tucked up to 48px (96px @2K) inside solid `topwear` sleeves so swinging arms (`body.arms`) never detach.
    # Exact geometric sleeve-cuff zone: for each visible arm component in `L["handwear"]`, its topmost visible
    # pixel `ay0` IS the sleeve cuff — so `上衣2` (`tw_sleeve_cap_mask`) ONLY exists at `y <= ay0 + 16px`
    # (100% covers off-shoulder/puff/jacket sleeves while NEVER touching lower corsets, wrists, or hands-on-hip!).
    L["topwear_over"] = np.zeros((H, W, 4), dtype=np.uint8)
    st.tw_sleeve_cap_mask = np.zeros((H, W), dtype=bool)
    upper_sleeve_zone = np.zeros((H, W), dtype=bool)
    if hw_pre_tw is not None and opaque_count(L["handwear"]) > 200 and opaque_count(L["topwear"]) > 200:
        hw_vis_u8 = (L["handwear"][:, :, 3] > 35).astype(np.uint8)
        n_ar, ar_lbl, ar_st, _ = cv2.connectedComponentsWithStats(hw_vis_u8, connectivity=8)
        for k in range(1, n_ar):
            if int(ar_st[k, cv2.CC_STAT_AREA]) < 1200:
                continue
            ay0 = int(ar_st[k, cv2.CC_STAT_TOP])
            ah = int(ar_st[k, cv2.CC_STAT_HEIGHT])
            # Measure horizontal span strictly near the top cuff of this arm (`ay0 .. ay0 + 52`)
            comp_top = (ar_lbl == k)
            top_band = comp_top[ay0 : min(H, ay0 + 52), :]
            txs = np.where(top_band)[1]
            if len(txs) < 5:
                continue
            ax0 = max(0, int(txs.min()) - 48)
            ax1 = min(W, int(txs.max()) + 48)
            # Extend dynamically over the full upper-arm / waist-adjacent occlusion zone above any lower hand crossing
            # the torso so hanging sleeves swinging inward NEVER pop in front of the vest waist mid-torso!
            base_drop = min(110, int(0.14 * H))
            tw_core_u = cv2.erode((L["topwear"][:, :, 3] > 140).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
            hw_cross_torso = (
                cv2.morphologyEx(
                    (hw_front_seed & comp_top & tw_core_u).astype(np.uint8) * 255,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                ) > 128
            )
            cross_ys = np.where(hw_cross_torso[min(H, ay0 + int(0.20 * ah)) :, :])[0]
            if len(cross_ys) >= 40:
                hand_cross_y = min(H, ay0 + int(0.20 * ah) + int(cross_ys.min()) - 52)
                max_upper_y = min(H, max(ay0 + base_drop, min(ay0 + int(0.56 * ah), hand_cross_y)))
            else:
                max_upper_y = min(H, ay0 + min(int(0.46 * ah), int(0.28 * H)))
            # Measure horizontal span down to `max_upper_y` on this arm so waist-adjacent hanging sleeves stay inside `usz`
            arm_band = comp_top[ay0:max_upper_y, :]
            ab_xs = np.where(arm_band)[1]
            if len(ab_xs) >= 10:
                ax0 = min(ax0, max(0, int(ab_xs.min()) - 48))
                ax1 = max(ax1, min(W, int(ab_xs.max()) + 48))
            tw_ov_arm = tw_front_seed[ay0:max_upper_y, ax0:ax1]
            # Also check where hanging sleeve stays within 24px of `topwear` along the waist
            arm_near_tw = (
                (cv2.dilate(arm_band.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 11))) > 128)
                & (L["topwear"][ay0:max_upper_y, :, 3] > 100)
            )[:, ax0:ax1]
            if np.any(tw_ov_arm | arm_near_tw):
                ov_ys = np.where(tw_ov_arm | arm_near_tw)[0]
                dyn_drop = int(ov_ys.max()) + 22
                cap_drop = max(base_drop, min(dyn_drop, max_upper_y - ay0))
            else:
                cap_drop = base_drop
            upper_sleeve_zone[max(0, ay0 - 110) : min(H, ay0 + cap_drop), ax0:ax1] = True
        if st.sleeveless_tuck_mask is not None and np.any(st.sleeveless_tuck_mask):
            upper_sleeve_zone |= (
                cv2.dilate(st.sleeveless_tuck_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)), iterations=1)
                > 128
            )

    # Store `upper_sleeve_zone` and `tw_front_seed` on state so `上衣2` covers 100% of shoulder overlaps with zero step!
    st.upper_sleeve_zone = upper_sleeve_zone
    st.tw_front_seed = tw_front_seed
    st.arm_sock_mask = np.zeros((H, W), dtype=bool)
    # Protect ALL exposed arms/skin/hands/wrists/thin fingers & thumbs (`(3,3)` open outside cuff; exact pixels inside cuff!)
    hw_front_clean = np.zeros((H, W), dtype=bool)
    if np.any(hw_front_seed):
        hf_open = cv2.morphologyEx(hw_front_seed.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
        n_hf, hf_lbl, hf_st, _ = cv2.connectedComponentsWithStats(hf_open.astype(np.uint8), connectivity=8)
        for k in range(1, n_hf):
            if int(hf_st[k, cv2.CC_STAT_AREA]) >= 40:
                hw_front_clean |= hf_lbl == k
        # Inside `upper_sleeve_zone`, preserve razor-sharp narrow armpit skin tips directly (never erode away narrow apexes!)
        hw_front_clean |= hw_front_seed & upper_sleeve_zone
    if hw_pre_tw is not None:
        # Inside `upper_sleeve_zone`, only count overlapping pixels as `hw_front_clean` when `handwear` genuinely beat
        # `topwear` in `orig` (`hw_front_seed`), never merely when both layers share similar dark/light tones!
        hw_front_clean |= (L["handwear"][:, :, 3] > 40) & (~tw_front_seed) & ((L["topwear"][:, :, 3] < 80) | (~upper_sleeve_zone))
    st.hw_front_mask = hw_front_clean
    if hw_pre_tw is not None and int((tw_front_seed & upper_sleeve_zone).sum()) >= 200 and opaque_count(L["handwear"]) > 200:
        arm_vis_m = L["handwear"][:, :, 3] > 30
        # Exclude bare shoulder + armpit skin on sleeveless tops from sleeve-cap socket logic (skin belongs strictly on `腕`!)
        # Uses Lab chroma + HSV saturation (invariant to armpit shading, never falsely catches yellow/gold jackets or grey vests!)
        fc_s_sh = L["face"][:, :, 3] > 180
        fc_lab_sh = cv2.cvtColor(L["face"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        sk_ab_sh = np.median(fc_lab_sh[fc_s_sh, 1:3], axis=0) if np.any(fc_s_sh) else np.array([138.0, 140.0], dtype=np.float32)
        tw_lab_sh = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        hw_lab_sh = cv2.cvtColor(hw_pre_tw[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        tw_hsv_sh = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2HSV)
        hw_hsv_sh = cv2.cvtColor(hw_pre_tw[:, :, :3], cv2.COLOR_RGB2HSV)
        tw_rgb_sh = L["topwear"][:, :, :3].astype(np.float32)
        hw_rgb_sh = hw_pre_tw[:, :, :3].astype(np.float32)
        tw_is_sk = (
            (np.linalg.norm(tw_lab_sh[:, :, 1:3] - sk_ab_sh[None, None, :], axis=-1) < 16.0)
            & (tw_rgb_sh[:, :, 0] > tw_rgb_sh[:, :, 1] + 4.0)
            & (tw_rgb_sh[:, :, 0] > tw_rgb_sh[:, :, 2] + 8.0)
            & (tw_lab_sh[:, :, 0] > 112.0)
            & (tw_hsv_sh[:, :, 1] < 86)
        )
        hw_is_sk = (
            (np.linalg.norm(hw_lab_sh[:, :, 1:3] - sk_ab_sh[None, None, :], axis=-1) < 16.0)
            & (hw_rgb_sh[:, :, 0] > hw_rgb_sh[:, :, 1] + 4.0)
            & (hw_rgb_sh[:, :, 0] > hw_rgb_sh[:, :, 2] + 8.0)
            & (hw_lab_sh[:, :, 0] > 112.0)
            & (hw_hsv_sh[:, :, 1] < 86)
        )
        bare_sh_skin = (
            (L["topwear"][:, :, 3] > 20)
            & (hw_pre_tw[:, :, 3] > 30)
            & (orig[:, :, 3] > 120)
            & tw_is_sk
            & hw_is_sk
            & (np.linalg.norm(tw_rgb_sh - hw_rgb_sh, axis=-1) < 42.0)
            & upper_sleeve_zone
        )
        if int(bare_sh_skin.sum()) >= 80:
            # Propagate from confirmed overlapping shoulder skin across the ENTIRE contiguous bare-shoulder skin
            # patch on `topwear` inside `upper_sleeve_zone` (right up to the armhole piping!), so no narrow strip
            # of bare shoulder skin adjacent to `handwear` ever leaks onto `上衣2` with a vertical cliff!
            tw_sk_zone = (L["topwear"][:, :, 3] > 20) & tw_is_sk & upper_sleeve_zone
            n_ts, ts_lbl, _, _ = cv2.connectedComponentsWithStats(tw_sk_zone.astype(np.uint8), connectivity=8)
            full_bare_sh = bare_sh_skin.copy()
            for kk in range(1, n_ts):
                comp_sk = ts_lbl == kk
                if int((comp_sk & bare_sh_skin).sum()) >= 40:
                    full_bare_sh |= comp_sk
            bare_sh_skin = cv2.morphologyEx(full_bare_sh.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
            bare_sh_skin = cv2.dilate(bare_sh_skin.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
            # Never expand bare_sh_skin onto non-skin vest/garment fabric (`~tw_is_sk`)!
            bare_sh_skin &= tw_is_sk | (L["topwear"][:, :, 3] < 40)
            L["merged_shoulder_skin_mask"] |= bare_sh_skin
            # Strip dark See-through cut-border on `handwear` right where bare arm skin overlaps `topwear` bare shoulder skin
            hw_sk_ov = bare_sh_skin & (L["handwear"][:, :, 3] > 8)
            hw_sk_er = cv2.erode((L["handwear"][:, :, 3] > 210).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
            hw_sk_clean = hw_sk_er & hw_is_sk & (L["handwear"][:, :, 3] > 210)
            hw_sk_rim = hw_sk_ov & (~hw_sk_er)
            if np.any(hw_sk_rim) and int(hw_sk_clean.sum()) >= 80:
                _, nn_sk = ndimage.distance_transform_edt(~hw_sk_clean, return_indices=True)
                L["handwear"][hw_sk_rim, :3] = L["handwear"][nn_sk[0][hw_sk_rim], nn_sk[1][hw_sk_rim], :3]
        tw_solid_m = (L["topwear"][:, :, 3] > 140) & (~L["merged_shoulder_skin_mask"]) & upper_sleeve_zone
        # Keep exact cuff contour (only tiny 3x3 close, never 9x9 bridging across narrow armpit skin triangles!)
        tw_seed_up = tw_front_seed & upper_sleeve_zone & (~hw_front_clean)
        tw_closed_cap = cv2.morphologyEx(tw_seed_up.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
        tw_closed_cap &= (~hw_front_clean) & (L["topwear"][:, :, 3] >= 55) & upper_sleeve_zone
        dist_from_arm = ndimage.distance_transform_edt(~arm_vis_m)
        # Single-source continuous extraction from unbroken `hw_pre_tw` strictly at upper shoulder sockets (24px @ 1K = 48px @ 2K)
        sock_cand = (hw_pre_tw[:, :, 3] > 20) & tw_solid_m & (dist_from_arm <= 24.0) & (~arm_vis_m)
        union_s = arm_vis_m | sock_cand
        n_us, us_lbl, _, _ = cv2.connectedComponentsWithStats(union_s.astype(np.uint8), connectivity=8)
        sock_valid = np.zeros((H, W), dtype=bool)
        for k in range(1, n_us):
            comp = us_lbl == k
            if np.any(comp & arm_vis_m) and np.any(comp & sock_cand):
                sock_valid |= comp & sock_cand
        arm_plus_sock = cv2.morphologyEx((arm_vis_m | sock_valid).astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        sock_filled = arm_plus_sock & (hw_pre_tw[:, :, 3] > 20) & (~arm_vis_m) & (L["topwear"][:, :, 3] > 20) & (~L["merged_shoulder_skin_mask"]) & upper_sleeve_zone
        if st.sleeveless_tuck_mask is not None and np.any(st.sleeveless_tuck_mask):
            sock_filled |= st.sleeveless_tuck_mask & (hw_pre_tw[:, :, 3] > 10) & (~arm_vis_m) & (L["topwear"][:, :, 3] > 20)
        if int(sock_filled.sum()) >= 80:
            dist_usz_s = ndimage.distance_transform_edt(upper_sleeve_zone)
            usz_fade_s = np.clip(dist_usz_s / 18.0, 0.0, 1.0)
            usz_fade_s = usz_fade_s * usz_fade_s * (3.0 - 2.0 * usz_fade_s)
            fade = 1.0 - np.clip((dist_from_arm - 14.0) / 10.0, 0.0, 1.0)
            fade = fade * fade * (3.0 - 2.0 * fade) * usz_fade_s
            # Pull cleanly across a generous 16px sleeve-junction band directly from unbroken `hw_pre_tw`
            # (eliminates any cut-arc crack or black dot left by `resolve_overlap_by_orig` on upper arm skin!)
            sock_dil = cv2.dilate(sock_filled.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)), iterations=1) > 128
            seam_band = (
                sock_dil
                & upper_sleeve_zone
                & (~L["merged_shoulder_skin_mask"])
                & (hw_pre_tw[:, :, 3] > 20)
                & (~sock_filled)
                & (arm_vis_m | (dist_from_arm <= 14.0))
            )
            use_pre = sock_filled | seam_band
            pre_a = np.where(sock_filled, (hw_pre_tw[:, :, 3].astype(np.float32) / 255.0) * fade, np.where(seam_band, hw_pre_tw[:, :, 3].astype(np.float32) / 255.0, 0.0))
            w_pre = cv2.GaussianBlur(use_pre.astype(np.float32), (7, 7), 1.4)
            w_pre = np.where(sock_filled | (seam_band & (dist_from_arm <= 10.0)), 1.0, w_pre)
            cur_a = L["handwear"][:, :, 3].astype(np.float32) / 255.0
            out_a = np.where(sock_filled, np.maximum(cur_a, pre_a), np.where(seam_band, np.maximum(cur_a, pre_a * w_pre), cur_a))
            for c in range(3):
                L["handwear"][:, :, c] = np.clip(
                    L["handwear"][:, :, c].astype(np.float32) * (1.0 - w_pre) + hw_pre_tw[:, :, c].astype(np.float32) * w_pre,
                    0,
                    255,
                ).astype(np.uint8)
            L["handwear"][:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
            L["handwear"] = clean_fringe_bleed(L["handwear"])
            raw_cap = (tw_closed_cap | (sock_filled & (L["topwear"][:, :, 3] >= 120))) & upper_sleeve_zone & (~hw_front_clean)
            # Keep only substantial upper-shoulder sleeve caps (drop tiny detached islands/speckles!)
            n_rc, rc_lbl, rc_st, _ = cv2.connectedComponentsWithStats(raw_cap.astype(np.uint8), connectivity=8)
            clean_cap = np.zeros((H, W), dtype=bool)
            for k in range(1, n_rc):
                if int(rc_st[k, cv2.CC_STAT_AREA]) >= 450:
                    clean_cap |= rc_lbl == k
            st.tw_sleeve_cap_mask = clean_cap
            st.arm_sock_mask = sock_filled
            st.hygiene["arm_socket_preserved_px"] = int(sock_filled.sum())
            print(f"  [arm_socket] preserved {int(sock_filled.sum())}px continuous upper-arm socket tucked inside topwear sleeves (clean_cap={int(clean_cap.sum())}px)")

    # Carve exposed ears out of bangs/side_L/side_R
    st.exposed_ear_mask = np.zeros((H, W), dtype=bool)
    if opaque_count(L["ears"]) > 50:
        orig_f3_e = orig[:, :, :3].astype(np.float32)
        d_orig_ear_e = np.linalg.norm(orig_f3_e - L["ears"][:, :, :3].astype(np.float32), axis=-1)
        ear_solid_e = (L["ears"][:, :, 3] > 90) & (orig[:, :, 3] > 120)
        ew_on_canvas = (L["earwear"][:, :, 3] > 25) | st.ew_solid_mask

        def carve_exposed_ear(hair_layer: np.ndarray) -> np.ndarray:
            if opaque_count(hair_layer) < 100:
                return hair_layer
            ov_e = (hair_layer[:, :, 3] > 20) & ear_solid_e
            if int(ov_e.sum()) < 15:
                return hair_layer
            d_orig_h = np.linalg.norm(orig_f3_e - hair_layer[:, :, :3].astype(np.float32), axis=-1)
            ear_wins = ov_e & (((d_orig_ear_e + 8.0) < d_orig_h) | (ew_on_canvas & (d_orig_h > 26.0)))
            true_fh_wins = ov_e & (~ew_on_canvas) & (d_orig_h < 32.0) & ((d_orig_h + 10.0) < d_orig_ear_e)
            if int(ear_wins.sum()) < 20:
                return hair_layer
            ew_u8 = cv2.morphologyEx(ear_wins.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            ew_u8 &= (L["ears"][:, :, 3] > 60).astype(np.uint8) * 255
            ew_u8 &= (~true_fh_wins).astype(np.uint8) * 255
            n_ec, ec_lbl, ec_st, _ = cv2.connectedComponentsWithStats((ew_u8 > 128).astype(np.uint8), connectivity=8)
            clean_ew = np.zeros((H, W), dtype=np.uint8)
            for k in range(1, n_ec):
                if int(ec_st[k, cv2.CC_STAT_AREA]) >= 12:
                    clean_ew[ec_lbl == k] = 255
            if int((clean_ew > 128).sum()) < 20:
                return hair_layer
            ew_dil = cv2.dilate(clean_ew, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
            ew_dil &= (L["ears"][:, :, 3] > 35).astype(np.uint8) * 255
            ew_dil &= (~true_fh_wins).astype(np.uint8) * 255
            st.exposed_ear_mask |= ew_dil > 128
            ew_soft = cv2.GaussianBlur(ew_dil.astype(np.float32) / 255.0, (3, 3), 0.7)
            out_h = hair_layer.copy()
            out_h[:, :, 3] = np.clip(out_h[:, :, 3].astype(np.float32) * (1.0 - ew_soft), 0, 255).astype(np.uint8)
            out_h[out_h[:, :, 3] < 6] = 0
            return clean_fringe_bleed(out_h)

        for k in ("bangs", "side_L", "side_R"):
            L[k] = carve_exposed_ear(L[k])
        L["front_hair"] = L["bangs"].copy()
        for sl in (L["side_L"], L["side_R"]):
            sl_m = sl[:, :, 3] > L["front_hair"][:, :, 3]
            L["front_hair"][sl_m] = sl[sl_m]

    # Edge-aware Guided Filter refinement + smooth outer AA silhouette clipping
    st.orig_has_alpha = int((orig[:, :, 3] < 20).sum()) > 1000
    if st.orig_has_alpha:
        orig_a_f = orig[:, :, 3].astype(np.float32) / 255.0
        orig_semi_cnt = int(((orig[:, :, 3] > 5) & (orig[:, :, 3] < 250)).sum())
        if orig_semi_cnt < max(100, int((orig[:, :, 3] > 128).sum() * 0.005)):
            orig_a_cap = np.clip(cv2.GaussianBlur(orig_a_f, (3, 3), 0.72) * 1.15, 0.0, 1.0)
            core_orig = cv2.erode((orig[:, :, 3] > 128).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 128
            st.orig_a_cap = np.where(core_orig, 1.0, orig_a_cap)
        else:
            st.orig_a_cap = orig_a_f

        tw_cap_occ = st.tw_sleeve_cap_mask if st.tw_sleeve_cap_mask is not None else np.zeros((H, W), dtype=bool)
        ew_occ_pad = cv2.dilate((st.ew_solid_mask | (L["earwear"][:, :, 3] > 20)).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
        studio_fg_s3 = _union_alpha([L["coat_back"], L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"]], 20)
        studio_over_top_s3 = _union_alpha([L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"]], 16)
        fg_all = _union_alpha([L["front_hair"], L["face"], L["neck"], L["topwear"], L["real_bottom"], L["handwear"], L["arm_L"], L["arm_R"], L["jabot"], L["neckwear"]], 25) | studio_fg_s3 | (L["ears"][:, :, 3] > 20) | ew_occ_pad
        # Only treat `handwear` as occluding `topwear` where `handwear` ACTUALLY sits in front of `topwear` in `orig`
        # (never mask out a vest's crisp waist outline next to a side sleeve from Guided Filter edge snapping!)
        of_s3 = orig[:, :, :3].astype(np.float32)
        d_hw_s3 = np.linalg.norm(of_s3 - L["handwear"][:, :, :3].astype(np.float32), axis=-1)
        d_tw_s3 = np.linalg.norm(of_s3 - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
        hw_truly_front = hw_front_clean & (~tw_cap_occ) & (~upper_sleeve_zone) & (
            (L["topwear"][:, :, 3] < 40) | ((d_hw_s3 + 14.0) < d_tw_s3)
        )
        top_occ_m = hw_truly_front | studio_over_top_s3 | _union_alpha([L["front_hair"], L["arm_L"], L["arm_R"], L["neckwear"], L["jabot"], L["face"]], 25)
        hand_occ_m = _union_alpha([L["front_hair"], L["headwear"], L["coat_front"]], 25) | tw_cap_occ
        bot_occ_m = _union_alpha([L["topwear"], L["handwear"], L["arm_L"], L["arm_R"], L["front_hair"], L["coat_back"], L["coat_front"]], 25)
        hw_occ_m = _union_alpha([L["headwear"], L["headwear_L"], L["headwear_R"]], 25)
        face_occ_m = (L["front_hair"][:, :, 3] > 25) | hw_occ_m | _union_alpha([L["eyelash"], L["eyewhite"], L["irides"], L["eyebrow"], L["nose_raw"], L["mouth_raw"]], 18)

        for k in ("bangs", "side_L", "side_R"):
            L[k] = refine_layer_edges_with_orig(L[k], orig, front_occ=hw_occ_m, radius=2, eps=9.0e-4, band_px=4)
        L["back_hair"] = refine_layer_edges_with_orig(L["back_hair"], orig, front_occ=fg_all, radius=3, eps=2.0e-3, band_px=4)
        L["face"] = refine_layer_edges_with_orig(L["face"], orig, front_occ=face_occ_m, radius=2, eps=2.5e-3, band_px=3)
        # Never let Guided Filter expand `topwear` borders upward into adjacent front/back hair locks
        # or snap `handwear` (resting glove/finger outlines) onto dark corsets/skirts underneath!
        hair_adj_tw = cv2.dilate(
            _union_alpha([L["front_hair"], L["back_hair"]], 16).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        ) > 128
        top_gf_occ = top_occ_m | hair_adj_tw
        hand_gf_occ = hand_occ_m | _union_alpha([L["topwear"], L["real_bottom"]], 20)
        L["topwear"] = refine_layer_edges_with_orig(L["topwear"], orig, front_occ=top_gf_occ, radius=3, eps=2.2e-3, band_px=4)
        L["handwear"] = refine_layer_edges_with_orig(L["handwear"], orig, front_occ=hand_gf_occ, radius=3, eps=2.0e-3, band_px=4)
        L["real_bottom"] = refine_layer_edges_with_orig(L["real_bottom"], orig, front_occ=bot_occ_m, radius=3, eps=2.2e-3, band_px=4)

        # Below `upper_sleeve_zone`, where `orig` clearly shows `topwear` in front of a side sleeve (`tw_front_seed`,
        # e.g. a vest waist overlapping a black sleeve behind it), trim `handwear` cleanly at the torso boundary so
        # `上衣2` never has to cut off mid-ribcage over a sleeve and the waist edge stays razor-smooth!
        tw_f_s3 = getattr(st, "tw_front_seed", None)
        if tw_f_s3 is not None:
            hw_behind_waist = (
                (L["handwear"][:, :, 3] > 10)
                & (L["topwear"][:, :, 3] > 120)
                & (~upper_sleeve_zone)
                & (tw_f_s3 | ((d_tw_s3 + 16.0) < d_hw_s3))
                & (d_tw_s3 < 35.0)
            )
            if int(hw_behind_waist.sum()) >= 80:
                # Require contiguous sleeve-behind-waist patches (MORPH_OPEN 5x5 + area>=120px) so
                # 1-3px dark outline specks on resting fingers over a dark corset are NEVER bitten!
                hbw_open = cv2.morphologyEx(
                    hw_behind_waist.astype(np.uint8) * 255,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                )
                n_hbw, hbw_lbl, hbw_st, _ = cv2.connectedComponentsWithStats(hbw_open, connectivity=8)
                hbw_clean = np.zeros((H, W), dtype=bool)
                for kh in range(1, n_hbw):
                    if int(hbw_st[kh, cv2.CC_STAT_AREA]) >= 120:
                        hbw_clean |= hbw_lbl == kh
                if np.any(hbw_clean):
                    hbw_clean = (
                        cv2.dilate(hbw_clean.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                    ) & hw_behind_waist
                    hw_bw_soft = cv2.GaussianBlur(hbw_clean.astype(np.float32), (3, 3), 0.7)
                    hw_bw_soft = np.where(hbw_clean, np.maximum(hw_bw_soft, 0.96), hw_bw_soft * 0.4)
                    L["handwear"][:, :, 3] = np.clip(L["handwear"][:, :, 3].astype(np.float32) * (1.0 - hw_bw_soft), 0, 255).astype(np.uint8)
                    L["handwear"][L["handwear"][:, :, 3] < 6] = 0
        # Pad `fg_all` by 5px when clipping `back_hair` to `orig` so hair strands tucked right behind a bent sleeve/cuff
        # aren't bitten along the sleeve-background boundary; also keep ONLY thin outer flyaway wisps (`is_thin_orig`)
        # solid enough (`orig_a_cap * 1.55`) that Live2D meshing never breaks delicate loops, without inflating thick hair fringe!
        arm_bh_s3 = _union_alpha([L["handwear"], L["arm_L"], L["arm_R"]], 25)
        fg_all_bh_clip = fg_all | (
            (cv2.dilate(arm_bh_s3.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128)
        )
        orig_thick_core = cv2.erode((st.orig_a_cap > 0.20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
        orig_thick_dil = cv2.dilate(orig_thick_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
        is_thin_orig = (orig[:, :, 3] >= 35) & (~orig_thick_dil)
        bh_orig_cap = np.where(is_thin_orig, np.clip(st.orig_a_cap * 1.65, 0.0, 1.0), st.orig_a_cap)
        bh_orig_cap = np.where(orig[:, :, 3] < 22, 0.0, bh_orig_cap)
        L["back_hair"] = _clip_outer_to_orig(L["back_hair"], bh_orig_cap, front_occ=fg_all_bh_clip)
        L["topwear"] = _clip_outer_to_orig(L["topwear"], st.orig_a_cap, front_occ=top_occ_m)
        tw_m3 = (L["topwear"][:, :, 3] > 10).astype(np.uint8)
        n_tc3, tc_lbl3, tc_st3, _ = cv2.connectedComponentsWithStats(tw_m3, connectivity=8)
        for k in range(1, n_tc3):
            if int(tc_st3[k, cv2.CC_STAT_AREA]) < 150:
                L["topwear"][tc_lbl3 == k] = 0
        L["handwear"] = _clip_outer_to_orig(L["handwear"], st.orig_a_cap, front_occ=hand_occ_m)
        hw_m3 = (L["handwear"][:, :, 3] > 10).astype(np.uint8)
        n_hc3, hc_lbl3, hc_st3, _ = cv2.connectedComponentsWithStats(hw_m3, connectivity=8)
        for k in range(1, n_hc3):
            if int(hc_st3[k, cv2.CC_STAT_AREA]) < 150:
                L["handwear"][hc_lbl3 == k] = 0
        L["real_bottom"] = _clip_outer_to_orig(L["real_bottom"], st.orig_a_cap, front_occ=bot_occ_m)
        for k in ("bangs", "side_L", "side_R"):
            L[k] = _clip_outer_to_orig(L[k], st.orig_a_cap, front_occ=hw_occ_m)
        for k in ("headwear", "headwear_L", "headwear_R"):
            L[k] = _clip_outer_to_orig(L[k], st.orig_a_cap)
        # Clip studio garment/coat parts strictly against `orig` empty background so stray slivers never float in arm-hip gaps
        orig_a_strict = orig[:, :, 3].astype(np.float32) / 255.0
        for k_sp in ("coat_back", "coat_front", "chest_bow_ribbon", "waist_bow_ribbon"):
            if opaque_count(L[k_sp]) >= 50:
                L[k_sp] = _clip_outer_to_orig(L[k_sp], orig_a_strict)

    # Restore original brushwork & pigment on unoccluded face FIRST, then freeze snapshot before mouth/nose build!
    hw_occ_all = _union_alpha([L["headwear"], L["headwear_L"], L["headwear_R"]], 25)
    # Dilate front_hair generously (10px) inside `face_occ_pig` so hair-curl cast shadows on cheeks
    # from `orig` are never stamped onto `face` (which would appear as floating whiskers when hair sways!).
    fh_face_raw = _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 20) | (L["front_hair_1x_raw"][:, :, 3] > 16)
    fh_face_shadow = cv2.dilate(fh_face_raw.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1) > 128
    eye_active_m = _union_alpha([L["lash_u_L"], L["lash_u_R"], L["lash_d_L"], L["lash_d_R"], L["white_L"], L["white_R"], L["irides"], L["eyebrow"]], 14)
    eye_active_pad = cv2.dilate(eye_active_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
    face_occ_pig = (
        fh_face_shadow
        | hw_occ_all
        | eye_active_pad
        | (L["nose_raw"][:, :, 3] > 15)
        | (L["mouth_raw"][:, :, 3] > 12)
    )
    mys_m, mxs_m = np.where(L["mouth_raw"][:, :, 3] > 20)
    if len(mxs_m) > 10:
        m_tight = cv2.dilate((L["mouth_raw"][:, :, 3] > 12).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
        face_occ_pig |= m_tight

    feat_prot = (L["nose_raw"][:, :, 3] > 12) | (L["mouth_raw"][:, :, 3] > 10) | _union_alpha([L["eyebrow"]], 12)
    L["face"] = restore_orig_pigment(L["face"], orig, face_occ_pig, direct_blend=0.88, lab_shift=True, occ_k=5, solid_alpha=65, harmonize_occluded=True)
    L["face"] = smooth_occluded_face_forehead(L["face"], L["front_hair"], st.eye_boxes, feature_protect=feat_prot)
    sclera_eye_m = _union_alpha([L["white_L"], L["white_R"]], 20)
    upper_lash_m = _union_alpha([L["lash_u_L"], L["lash_u_R"]], 60)
    L["face"] = soften_face_eye_ghosts(L["face"], st.eye_boxes, sclera_mask=sclera_eye_m, upper_lash_mask=upper_lash_m)
    L["face"] = heal_face_brow_ghosts(L["face"], L["brow_L"], L["brow_R"])
    L["face"] = clean_fringe_bleed(L["face"])
    # Immutable snapshot of restored face RGB before mouth/nose extraction (verified unchanged at Stage 6!)
    snap = L["face"][:, :, :3].copy()
    snap.setflags(write=False)
    st.face_rgb_snapshot_at_mouth = snap

    # Restore pigment on all remaining body/hair/eye/ear/accessory layers
    studio_fg_all = _union_alpha([L["coat_back"], L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"]], 20)
    studio_over_top = _union_alpha([L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"]], 16)
    ew_occ_pad_post = cv2.dilate((st.ew_solid_mask | (L["earwear"][:, :, 3] > 20)).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
    fg_all_post = _union_alpha([L["bangs"], L["side_L"], L["side_R"], L["face"], L["neck"], L["topwear"], L["real_bottom"], L["handwear"], L["arm_L"], L["arm_R"], L["jabot"], L["neckwear"]], 25) | studio_fg_all | (L["ears"][:, :, 3] > 20) | ew_occ_pad_post | hw_occ_all
    dropped_1x_fh = (L["front_hair_1x_raw"][:, :, 3] > 20) & (_union_alpha([L["bangs"], L["side_L"], L["side_R"]], 20) == False)
    dropped_fh_shadow = cv2.dilate(dropped_1x_fh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)), iterations=1) > 128 if np.any(dropped_1x_fh) else np.zeros((H, W), dtype=bool)
    tw_cap_occ_pig = st.tw_sleeve_cap_mask if st.tw_sleeve_cap_mask is not None else np.zeros((H, W), dtype=bool)
    # Single-owner occlusion for `topwear` pigment restoration:
    # ONLY exclude pixels genuinely occluded in `orig` by final foreground layers (or exposed `hw_front_mask` NOT
    # owned by `tw_front_seed` or `arm_sock_mask`). Never mask out exposed shoulder embroidery with stale 1x hair
    # shadows or tucked under-shoulder `handwear` sockets!
    hw_front_m = st.hw_front_mask if st.hw_front_mask is not None else np.zeros((H, W), dtype=bool)
    tw_front_m_pig = getattr(st, "tw_front_seed", np.zeros((H, W), dtype=bool))
    sock_m_pig = getattr(st, "arm_sock_mask", None)
    if sock_m_pig is None:
        sock_m_pig = np.zeros((H, W), dtype=bool)
    hw_real_occ = cv2.erode(
        (hw_front_m & (~tw_cap_occ_pig) & (~tw_front_m_pig) & (~sock_m_pig)).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ) > 128
    studio_over_top_dil = cv2.dilate(studio_over_top.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128 if np.any(studio_over_top) else studio_over_top
    fh_over_tw_pig = cv2.dilate(
        _union_alpha([L["bangs"], L["side_L"], L["side_R"], L["front_hair"]], 16).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    ) > 128
    top_occ_pig = hw_real_occ | studio_over_top_dil | fh_over_tw_pig | ew_occ_pad_post | _union_alpha([L["arm_L"], L["arm_R"], L["neckwear"], L["jabot"], L["face"]], 25)
    # Exclude lower skirt/dress pixels where skirt visually occludes an arm/glove edge from pigment stamping
    rb_over_hw = np.zeros((H, W), dtype=bool)
    if opaque_count(L["real_bottom"]) > 200 and opaque_count(L["handwear"]) > 200:
        ov_rh = (L["real_bottom"][:, :, 3] > 40) & (L["handwear"][:, :, 3] > 40) & (orig[:, :, 3] > 120)
        if np.any(ov_rh):
            of_rh = orig[:, :, :3].astype(np.float32)
            d_rb_o = np.linalg.norm(of_rh - L["real_bottom"][:, :, :3].astype(np.float32), axis=-1)
            d_hw_o = np.linalg.norm(of_rh - L["handwear"][:, :, :3].astype(np.float32), axis=-1)
            rb_over_hw = ov_rh & ((d_rb_o + 8.0) < d_hw_o)
    usz = getattr(st, "upper_sleeve_zone", None)
    hw_front_m = st.hw_front_mask if st.hw_front_mask is not None else np.zeros((H, W), dtype=bool)
    tw_sleeve_occ_full = (L["topwear"][:, :, 3] >= 120) & (~hw_front_m) & usz if usz is not None else np.zeros((H, W), dtype=bool)
    sl_tuck_occ = (
        cv2.dilate(st.sleeveless_tuck_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
        if (st.sleeveless_tuck_mask is not None and np.any(st.sleeveless_tuck_mask))
        else np.zeros((H, W), dtype=bool)
    )
    hw_solid_er = cv2.erode((L["handwear"][:, :, 3] > 180).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
    hw_over_cloth_rim = (L["handwear"][:, :, 3] > 8) & (~hw_solid_er) & _union_alpha([L["topwear"], L["real_bottom"]], 40)
    hand_occ_pig = _union_alpha([L["bangs"], L["side_L"], L["side_R"], L["coat_front"]], 25) | hw_occ_all | tw_cap_occ_pig | tw_sleeve_occ_full | rb_over_hw | sl_tuck_occ | hw_over_cloth_rim
    tw_neck_guard = cv2.dilate((L["topwear"][:, :, 3] > 25).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
    neck_occ_pig = _union_alpha([L["face"], L["bangs"], L["side_L"], L["side_R"], L["ears"], L["earwear"], L["neckwear"], L["jabot"]], 25) | tw_neck_guard | (L["front_hair_1x_raw"][:, :, 3] > 18)
    ear_close_orig = (L["ears"][:, :, 3] > 100) & (np.linalg.norm(orig[:, :, :3].astype(np.float32) - L["ears"][:, :, :3].astype(np.float32), axis=-1) < 26.0)
    fh_occ_pig = hw_occ_all | st.exposed_ear_mask | ear_close_orig | (L["earwear"][:, :, 3] > 20)

    L["neck"] = restore_orig_pigment(L["neck"], orig, neck_occ_pig, direct_blend=0.90, lab_shift=True, occ_k=3, solid_alpha=120, reject_interior_foreign=True)
    L["topwear"] = restore_orig_pigment(L["topwear"], orig, top_occ_pig, direct_blend=0.92, lab_shift=True, occ_k=5, solid_alpha=90, reject_interior_foreign=True)
    # Heal bright/foreign front-hair lock tips baked onto the occluded upper shoulder rim of `topwear` STRICTLY under `front_hair`
    # (zero outward dilation onto visible shoulder highlights, so painted blue-gray shoulder crests stay 100% original!).
    fh_over_tw = _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 50)
    tw_m_fh = L["topwear"][:, :, 3] > 25
    if int((fh_over_tw & tw_m_fh).sum()) >= 30:
        tw_er_rim = cv2.erode(tw_m_fh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 128
        # Sample strictly from eroded interior cloth (`(7,7)`) so nearest-neighbor NEVER picks a 1px jet-black outer ink line!
        tw_unocc_core = cv2.erode(
            (tw_m_fh & (~fh_over_tw) & (L["topwear"][:, :, 3] > 160)).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        ) > 128
        if int(tw_unocc_core.sum()) >= 200:
            _, nn_twc = ndimage.distance_transform_edt(~tw_unocc_core, return_indices=True)
            loc_tw_rgb = L["topwear"][nn_twc[0], nn_twc[1], :3].astype(np.float32)
            fh_u_tw = np.maximum(np.maximum(L["bangs"], L["side_L"]), L["side_R"])
            tw_cur_rgb = L["topwear"][:, :, :3].astype(np.float32)
            d_to_fh = np.linalg.norm(tw_cur_rgb - fh_u_tw[:, :, :3].astype(np.float32), axis=-1)
            d_to_tw = np.linalg.norm(tw_cur_rgb - loc_tw_rgb, axis=-1)
            rim_bleed = tw_m_fh & (~tw_er_rim) & fh_over_tw & (d_to_tw > 48.0) & (tw_cur_rgb.mean(axis=-1) > loc_tw_rgb.mean(axis=-1) + 55.0) & ((d_to_fh + 12.0) < d_to_tw)
            if int(rim_bleed.sum()) >= 4:
                rb_dil = (cv2.dilate(rim_bleed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128) & tw_m_fh & fh_over_tw & (~tw_er_rim)
                L["topwear"][rb_dil, :3] = np.clip(loc_tw_rgb[rb_dil], 0, 255).astype(np.uint8)
    # Smooth any bare-shoulder `handwear`-merge seam or orphaned cast-shadow of dropped 1x shoulder curls strictly on bright bare skin above dark cloth!
    sh_heal_zone = np.zeros((H, W), dtype=bool)
    if np.any(L["merged_shoulder_skin_mask"]):
        sh_er = cv2.erode(L["merged_shoulder_skin_mask"].astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
        sh_dil = cv2.dilate(L["merged_shoulder_skin_mask"].astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1) > 128
        sh_heal_zone |= sh_dil & (~sh_er)
    if np.any(dropped_fh_shadow):
        sh_heal_zone |= dropped_fh_shadow
    if np.any(sh_heal_zone):
        tw_f = L["topwear"][:, :, :3].astype(np.float32)
        tw_lum = tw_f.mean(axis=-1)
        # Match actual face skin chromaticity so cream/white/silver garments & embroidery are never blurred as bare skin.
        fc_sk_m = L["face"][:, :, 3] > 180
        fc_lab_sk = cv2.cvtColor(L["face"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        sk_ab_tw = np.median(fc_lab_sk[fc_sk_m, 1:3], axis=0) if np.any(fc_sk_m) else np.array([138.0, 140.0], dtype=np.float32)
        tw_lab_sk = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        tw_hsv_sk = cv2.cvtColor(L["topwear"][:, :, :3], cv2.COLOR_RGB2HSV)
        bare_skin_tw = (
            (L["topwear"][:, :, 3] > 215)
            & (tw_lum > 155.0)
            & (np.linalg.norm(tw_lab_sk[:, :, 1:3] - sk_ab_tw[None, None, :], axis=-1) < 15.0)
            & (tw_f[:, :, 0] > tw_f[:, :, 1] + 4.0)
            & (tw_f[:, :, 0] > tw_f[:, :, 2] + 8.0)
            & (tw_hsv_sk[:, :, 1] < 82)
        )
        # Never blur visible painted garment details (embroidery, chains, trims) that already match `orig`!
        of_sk = orig[:, :, :3].astype(np.float32)
        orig_lab_sk = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        orig_hsv_sk = cv2.cvtColor(orig[:, :, :3], cv2.COLOR_RGB2HSV)
        orig_is_skin = (
            (orig[:, :, 3] > 180)
            & (of_sk.mean(axis=-1) > 155.0)
            & (np.linalg.norm(orig_lab_sk[:, :, 1:3] - sk_ab_tw[None, None, :], axis=-1) < 15.0)
            & (of_sk[:, :, 0] > of_sk[:, :, 1] + 4.0)
            & (of_sk[:, :, 0] > of_sk[:, :, 2] + 8.0)
            & (orig_hsv_sk[:, :, 1] < 82)
        )
        orig_detail_guard = (orig[:, :, 3] > 180) & (~orig_is_skin) & (np.linalg.norm(tw_f - of_sk, axis=-1) < 32.0)
        orig_detail_guard = cv2.dilate(orig_detail_guard.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        bare_skin_closed = cv2.morphologyEx(bare_skin_tw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
        bare_skin_closed &= (L["topwear"][:, :, 3] > 215) & (~orig_detail_guard)
        bare_skin_safe = cv2.erode(bare_skin_closed.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
        target_sh = sh_heal_zone & bare_skin_safe & (~orig_detail_guard)
        if int(target_sh.sum()) >= 20:
            clean_sh_src = bare_skin_tw & bare_skin_safe & (~target_sh)
            w_sh_src = np.where(clean_sh_src, 1.0, np.where(bare_skin_safe, 0.08, 0.0)).astype(np.float32)
            den_sh = np.maximum(cv2.GaussianBlur(w_sh_src, (0, 0), 14.0), 1e-4)
            smooth_sh = np.empty_like(tw_f)
            for c in range(3):
                smooth_sh[:, :, c] = cv2.GaussianBlur(tw_f[:, :, c] * w_sh_src, (0, 0), 14.0) / den_sh
            w_sh_blend = cv2.GaussianBlur(target_sh.astype(np.float32), (11, 11), 3.0) * bare_skin_safe.astype(np.float32)
            for c in range(3):
                L["topwear"][:, :, c] = np.clip(tw_f[:, :, c] * (1.0 - w_sh_blend * 0.92) + smooth_sh[:, :, c] * (w_sh_blend * 0.92), 0, 255).astype(np.uint8)
    L["handwear"] = restore_orig_pigment(L["handwear"], orig, hand_occ_pig, direct_blend=0.92, lab_shift=True, occ_k=3, solid_alpha=90, reject_interior_foreign=True)
    if opaque_count(L.get("objects", np.zeros((1, 1, 4), dtype=np.uint8)), 25) > 200:
        # Exclude `real_bottom` (skirts/ribbons overlapping the book) from pigment restoration onto `objects`!
        if opaque_count(L["real_bottom"]) > 200:
            L["objects"] = resolve_overlap_by_orig(L["objects"], L["real_bottom"], orig, margin=12.0, tuck_erode=-1, strip_thin_inside=True)
        obj_occ = _union_alpha([L["handwear"], L["bangs"], L["side_L"], L["side_R"], L["topwear"], L["real_bottom"]], 25)
        L["objects"] = refine_layer_edges_with_orig(L["objects"], orig, front_occ=obj_occ, radius=2, eps=1.8e-3, band_px=4)
        L["objects"] = restore_orig_pigment(L["objects"], orig, obj_occ, direct_blend=0.94, lab_shift=True, occ_k=2, solid_alpha=80)
        # Resolve exact per-pixel hand-vs-prop Z-order via `orig` (e.g. thumb IN FRONT of book, 4 gripping fingers BEHIND book -> ZERO ghost fingers!)
        hw_a = L["handwear"][:, :, 3:4].astype(np.float32) / 255.0
        ob_a = L["objects"][:, :, 3:4].astype(np.float32) / 255.0
        ov_oh = (hw_a[:, :, 0] > 0.12) & (ob_a[:, :, 0] > 0.12) & (orig[:, :, 3] > 80)
        obj_in_front = np.zeros((H, W), dtype=bool)
        if np.any(ov_oh):
            of_o = orig[:, :, :3].astype(np.float32)
            d_ob = np.linalg.norm(of_o - L["objects"][:, :, :3].astype(np.float32), axis=-1)
            d_hw = np.linalg.norm(of_o - L["handwear"][:, :, :3].astype(np.float32), axis=-1)
            obj_in_front = ov_oh & ((d_ob + 10.0) < d_hw)
            obj_in_front = (cv2.morphologyEx(obj_in_front.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128) & (ob_a[:, :, 0] > 0.12)
        w_ob_front = cv2.GaussianBlur(obj_in_front.astype(np.float32), (3, 3), 0.7)[..., None]
        # Composite `handwear OVER objects` where hand is in front, and `objects OVER handwear` where prop is in front!
        out_a = np.clip(hw_a + ob_a * (1.0 - hw_a), 0.0, 1.0)
        rgb_hw_top = (L["handwear"][:, :, :3].astype(np.float32) * hw_a + L["objects"][:, :, :3].astype(np.float32) * ob_a * (1.0 - hw_a)) / np.maximum(out_a, 1e-5)
        rgb_ob_top = (L["objects"][:, :, :3].astype(np.float32) * ob_a + L["handwear"][:, :, :3].astype(np.float32) * hw_a * (1.0 - ob_a)) / np.maximum(out_a, 1e-5)
        out_rgb = rgb_hw_top * (1.0 - w_ob_front) + rgb_ob_top * w_ob_front
        L["handwear"][:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        L["handwear"][:, :, 3] = np.clip(out_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
        L["handwear"] = clean_fringe_bleed(L["handwear"])
        print(f"  [objects] integrated handheld prop ({opaque_count(L['objects'], 25)}px, obj_front={int(obj_in_front.sum())}px) with exact orig Z-order")
    for k in ("bangs", "side_L", "side_R"):
        L[k] = restore_orig_pigment(L[k], orig, fh_occ_pig, direct_blend=0.92, lab_shift=True, occ_k=3, solid_alpha=80)
    # Strip leaked bright foreign garment/cape pixels (e.g. white haori border behind dark/crimson hair)
    # out of `back_hair` BEFORE pigment restoration so cape stripes never get stamped onto hair!
    if opaque_count(L["back_hair"]) > 300:
        bh_f = L["back_hair"][:, :, :3].astype(np.float32)
        orig_f_bh = orig[:, :, :3].astype(np.float32)
        bh_vis_m = (L["back_hair"][:, :, 3] > 25) & (~fg_all_post) & (orig[:, :, 3] > 60)
        if int(bh_vis_m.sum()) > 300:
            bh_lum_med = float(np.median(bh_f[bh_vis_m].mean(axis=-1)))
            if bh_lum_med < 165.0:
                orig_lum = orig_f_bh.mean(axis=-1)
                bh_lum = bh_f.mean(axis=-1)
                orig_sat = orig_f_bh.max(axis=-1) - orig_f_bh.min(axis=-1)
                d_bh_orig = np.linalg.norm(orig_f_bh - bh_f, axis=-1)
                # Only treat as leaked foreign white cape/haori where `back_hair` itself is dark (`bh_lum < 135`)
                # AND adjacent to an actual bright garment/cape (NEVER carve bright silver/white hair highlights in open air!)
                bright_garment = np.zeros((H, W), dtype=bool)
                for gk in ("topwear", "real_bottom", "coat_back", "coat_front", "handwear"):
                    g_arr = L.get(gk)
                    if g_arr is not None and g_arr.shape[:2] == (H, W) and opaque_count(g_arr) > 100:
                        bright_garment |= (g_arr[:, :, 3] > 80) & (g_arr[:, :, :3].astype(np.float32).mean(axis=-1) > 175.0)
                near_bright_garment = (
                    cv2.dilate(bright_garment.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)), iterations=1) > 128
                    if np.any(bright_garment)
                    else np.zeros((H, W), dtype=bool)
                )
                foreign_cape = bh_vis_m & near_bright_garment & (bh_lum < 135.0) & (d_bh_orig > 72.0) & (orig_lum > bh_lum_med + 65.0) & (orig_lum > 185.0) & (orig_sat < 42.0)
                if int(foreign_cape.sum()) >= 120:
                    fc_u8 = cv2.morphologyEx(foreign_cape.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    fc_u8 = cv2.dilate(fc_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                    fc_soft = cv2.GaussianBlur(fc_u8.astype(np.float32) / 255.0, (5, 5), 1.1)
                    L["back_hair"][:, :, 3] = np.clip(L["back_hair"][:, :, 3].astype(np.float32) * (1.0 - fc_soft), 0, 255).astype(np.uint8)
                    L["back_hair"][L["back_hair"][:, :, 3] < 6] = 0
                    fg_all_post = fg_all_post | (fc_u8 > 128)
                    st.hygiene["back_hair_foreign_carved_px"] = int((fc_u8 > 128).sum())
                    print(f"  [back_hair] carved {int((fc_u8 > 128).sum())}px of bright foreign cape bleed out of back_hair")
    L["back_hair"] = restore_orig_pigment(L["back_hair"], orig, fg_all_post, direct_blend=0.92, lab_shift=True, occ_k=7, solid_alpha=80, reject_interior_foreign=True)
    L["headwear_back"] = np.zeros((H, W, 4), dtype=np.uint8)
    fh_u_hw = L["bangs"].copy()
    for sl_h in (L["side_L"], L["side_R"]):
        m_sh = sl_h[:, :, 3] > fh_u_hw[:, :, 3]
        fh_u_hw[m_sh] = sl_h[m_sh]
    orig_f_hw = orig[:, :, :3].astype(np.float32)
    d_fh_hw = np.linalg.norm(orig_f_hw - fh_u_hw[:, :, :3].astype(np.float32), axis=-1)
    for k in ("headwear", "headwear_L", "headwear_R"):
        if opaque_count(L[k], 20) > 40:
            ov_hf = (L[k][:, :, 3] > 10) & (fh_u_hw[:, :, 3] > 50) & (orig[:, :, 3] > 120)
            d_hd_hw = np.linalg.norm(orig_f_hw - L[k][:, :, :3].astype(np.float32), axis=-1)
            hw_carve_raw = ov_hf & (d_fh_hw < 80.0) & (d_hd_hw > 48.0) & ((d_fh_hw + 22.0) < d_hd_hw)
            hw_carve = np.zeros_like(hw_carve_raw)
            if int(hw_carve_raw.sum()) >= 45:
                hc_open = cv2.morphologyEx(
                    hw_carve_raw.astype(np.uint8) * 255,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                ) > 128
                n_hc, hc_lbl, hc_st, _ = cv2.connectedComponentsWithStats(hc_open.astype(np.uint8), connectivity=8)
                seed_hc = np.zeros_like(hw_carve_raw)
                for khc in range(1, n_hc):
                    if int(hc_st[khc, cv2.CC_STAT_AREA]) >= 45:
                        seed_hc |= (hc_lbl == khc)
                if np.any(seed_hc):
                    seed_dil = cv2.dilate(seed_hc.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 128
                    hw_carve = hw_carve_raw & seed_dil
            if k == "headwear" and int(hw_carve.sum()) >= 350 and opaque_count(L[k], 20) >= 25000 and opaque_count(L["headwear_L"], 20) < 40 and opaque_count(L["headwear_R"], 20) < 40:
                hw_orig_full = restore_orig_pigment(L[k], orig, (fh_u_hw[:, :, 3] > 40), direct_blend=0.94, lab_shift=True, occ_k=3, solid_alpha=90)
                fg_hw_seed = ov_hf & (d_fh_hw > 42.0) & ((d_hd_hw + 12.0) < d_fh_hw) & (d_hd_hw < 130.0)
                fg_hw_open = cv2.morphologyEx(fg_hw_seed.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                n_fh_c, fh_c_lbl, fh_c_st, _ = cv2.connectedComponentsWithStats(fg_hw_open.astype(np.uint8), connectivity=8)
                fg_hw_keep = np.zeros((H, W), dtype=bool)
                for kfg in range(1, n_fh_c):
                    if int(fh_c_st[kfg, cv2.CC_STAT_AREA]) >= 120:
                        fg_hw_keep |= (fh_c_lbl == kfg)
                if np.any(fg_hw_keep):
                    fg_grow = (
                        (cv2.dilate(fg_hw_keep.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))) > 128)
                        & (L[k][:, :, 3] > 15)
                        & (~hw_carve)
                        & ((~ov_hf) | (d_fh_hw > 34.0))
                    )
                    fg_grow = cv2.morphologyEx(fg_grow.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
                    fg_grow &= (L[k][:, :, 3] > 15) & (~hw_carve)
                    fg_soft = cv2.GaussianBlur(fg_grow.astype(np.float32), (7, 7), 1.6)
                    fg_orig = restore_orig_pigment(L[k], orig, hw_carve, direct_blend=0.96, lab_shift=True, occ_k=2, solid_alpha=90)
                    fg_arr = fg_orig.copy()
                    fg_arr[:, :, 3] = np.clip(fg_arr[:, :, 3].astype(np.float32) * fg_soft, 0, 255).astype(np.uint8)
                    fg_arr[fg_arr[:, :, 3] < 8] = 0
                    L[k] = clean_fringe_bleed(fg_arr)
                else:
                    L[k] = np.zeros_like(L[k])
                L["headwear_back"] = clean_fringe_bleed(hw_orig_full)
                bh_out_crown = (L["back_hair"][:, :, 3] > 10) & (orig[:, :, 3] < 20) & (
                    cv2.dilate((L["headwear_back"][:, :, 3] > 20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 128
                )
                if np.any(bh_out_crown):
                    bh_cut = cv2.GaussianBlur(bh_out_crown.astype(np.float32), (5, 5), 1.2)
                    L["back_hair"][:, :, 3] = np.clip(L["back_hair"][:, :, 3].astype(np.float32) * (1.0 - bh_cut), 0, 255).astype(np.uint8)
                    L["back_hair"][L["back_hair"][:, :, 3] < 6] = 0
                st.hygiene["headwear_split_back_px"] = int((L["headwear_back"][:, :, 3] > 20).sum())
                st.hygiene["headwear_split_front_px"] = int((L[k][:, :, 3] > 20).sum())
                print(f"  [headwear_split] bonnet/crown -> headwear_back ({st.hygiene['headwear_split_back_px']}px), foreground horns/clips -> headwear ({st.hygiene['headwear_split_front_px']}px)")
            else:
                if int(hw_carve.sum()) >= 45:
                    hw_carve_d = (
                        cv2.dilate(hw_carve.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
                    ) & (fh_u_hw[:, :, 3] > 80) & ((d_fh_hw + 14.0) < d_hd_hw)
                    c_soft = cv2.GaussianBlur(hw_carve_d.astype(np.float32), (5, 5), 1.0)
                    c_soft = np.where(hw_carve | hw_carve_d, 1.0, c_soft)
                    L[k][:, :, 3] = np.clip(L[k][:, :, 3].astype(np.float32) * (1.0 - c_soft), 0, 255).astype(np.uint8)
                    L[k][L[k][:, :, 3] < 6] = 0
                L[k] = restore_orig_pigment(L[k], orig, hw_carve, direct_blend=0.92, lab_shift=True, occ_k=2, solid_alpha=100)
        else:
            L[k] = restore_orig_pigment(L[k], orig, np.zeros((H, W), dtype=bool), direct_blend=0.92, lab_shift=True, occ_k=0, solid_alpha=100)

    iris_occ = (L["eyelash"][:, :, 3] > 25) | (L["front_hair"][:, :, 3] > 25)
    L["iris_L"] = restore_orig_pigment(L["iris_L"], orig, iris_occ, direct_blend=0.88, lab_shift=True, occ_k=3)
    L["iris_R"] = restore_orig_pigment(L["iris_R"], orig, iris_occ, direct_blend=0.88, lab_shift=True, occ_k=3)
    ear_skin_occ = _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 110) | (L["face"][:, :, 3] > 180) | (L["earwear"][:, :, 3] > 35)
    L["ear_L"] = refine_layer_edges_with_orig(L["ear_L"], orig, front_occ=ear_skin_occ, radius=2, eps=1.8e-3, band_px=3)
    L["ear_R"] = refine_layer_edges_with_orig(L["ear_R"], orig, front_occ=ear_skin_occ, radius=2, eps=1.8e-3, band_px=3)
    L["ear_L"] = restore_orig_pigment(L["ear_L"], orig, ear_skin_occ, direct_blend=0.90, lab_shift=True, occ_k=2, solid_alpha=120)
    L["ear_R"] = restore_orig_pigment(L["ear_R"], orig, ear_skin_occ, direct_blend=0.90, lab_shift=True, occ_k=2, solid_alpha=120)
    ear_occ = _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 140) | (L["face"][:, :, 3] > 180)
    L["earwear_L"] = purify_fine_accessory(restore_orig_pigment(L["earwear_L"], orig, ear_occ, direct_blend=0.96, lab_shift=True, occ_k=0, solid_alpha=35), is_chain=False)
    L["earwear_R"] = purify_fine_accessory(restore_orig_pigment(L["earwear_R"], orig, ear_occ, direct_blend=0.96, lab_shift=True, occ_k=0, solid_alpha=35), is_chain=False)
    if opaque_count(L["neckwear"], 4) > 60:
        L["neckwear"] = purify_fine_accessory(restore_orig_pigment(L["neckwear"], orig, (L["front_hair"][:, :, 3] > 25) | (L["face"][:, :, 3] > 25), direct_blend=0.95, lab_shift=True, occ_k=0, solid_alpha=20), is_chain=True)
    L["brow_L"], L["brow_R"], brow_comp_info = purify_and_complete_brows(L["brow_L"], L["brow_R"], L["face"], L["front_hair"], orig)
    st.hygiene["brow_completion"] = brow_comp_info
    if brow_comp_info.get("completed_side"):
        print(f"  [brow_overpaint] completed occluded brow_{brow_comp_info['completed_side']}: width {brow_comp_info['old_width']}px -> {brow_comp_info['new_width']}px (peer={brow_comp_info['peer_width']}px)")
    if opaque_count(L["real_bottom"]) > 200:
        bot_occ = _union_alpha([L["topwear"], L["handwear"], L["arm_L"], L["arm_R"], L["front_hair"]], 25)
        L["real_bottom"] = restore_orig_pigment(L["real_bottom"], orig, bot_occ, direct_blend=0.90, lab_shift=False, occ_k=3)

    # Universal unclaimed outer-cape / cloak / haori-tail recovery:
    # When See-through omits flowing outer capes/haori tails, recover substantial panels (`area >= 1500px`)
    # onto a DEDICATED `back_cape` layer placed strictly BEHIND `後髪` / `下装` / `上衣` / `腕` so hair curls,
    # skirt pleats, and swinging arms glide cleanly IN FRONT OF the cape with zero clipping or holes!
    L["back_cape"] = np.zeros((H, W, 4), dtype=np.uint8)
    L["head_ribbon_back"] = np.zeros((H, W, 4), dtype=np.uint8)
    st.hygiene["back_cape_mode"] = "none"
    st.hygiene["unclaimed_orig_before_cape_px"] = 0
    if st.orig_has_alpha and st.tail_png is None and opaque_count(L["topwear"]) > 200:
        cov_list = [
            L["topwear"], L["real_bottom"], L["handwear"], L["arm_L"], L["arm_R"],
            L["coat_back"], L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"],
            L["back_hair"], L["bangs"], L["side_L"], L["side_R"], L["face"], L["neck"],
            L["jabot"], L["neckwear"], L["headwear"], L["headwear_L"], L["headwear_R"], L["headwear_back"],
            L["ears"], L["earwear"],
        ]
        covered = _union_alpha(cov_list, 25)
        tw_ys_r, tw_xs_r = np.where(L["topwear"][:, :, 3] > 60)
        tw_y0_r = int(tw_ys_r.min()) if len(tw_ys_r) else int(H * 0.6)
        tw_y1_r = int(tw_ys_r.max()) if len(tw_ys_r) else H
        tw_x0_r, tw_x1_r = (int(tw_xs_r.min()), int(tw_xs_r.max())) if len(tw_xs_r) else (0, W)
        tw_w_r = max(1, tw_x1_r - tw_x0_r)
        tw_cx_r = 0.5 * (tw_x0_r + tw_x1_r)

        uncl_all = (orig[:, :, 3] > 60) & (~covered)
        n_uh, uh_lbl, uh_st, uh_cen = cv2.connectedComponentsWithStats(uncl_all.astype(np.uint8), connectivity=8)
        face_xs_hr = np.where(L["face"][:, :, 3] > 60)[1]
        fx0_hr = int(face_xs_hr.min()) if len(face_xs_hr) else int(W * 0.35)
        fx1_hr = int(face_xs_hr.max()) if len(face_xs_hr) else int(W * 0.65)
        head_rib_m = np.zeros((H, W), dtype=bool)
        for k_uh in range(1, n_uh):
            area_u = int(uh_st[k_uh, cv2.CC_STAT_AREA])
            if area_u < 350:
                continue
            uy0 = int(uh_st[k_uh, cv2.CC_STAT_TOP])
            uy1 = uy0 + int(uh_st[k_uh, cv2.CC_STAT_HEIGHT])
            ux_c = float(uh_cen[k_uh, 0])
            uy_c = float(uh_cen[k_uh, 1])
            if uy0 < tw_y0_r + 16 and uy1 < H - 40 and uy_c < tw_y0_r + 0.35 * max(1, tw_y1_r - tw_y0_r) and (ux_c < fx0_hr + 40 or ux_c > fx1_hr - 40):
                head_rib_m |= (uh_lbl == k_uh)
        if np.any(head_rib_m):
            hr_vis = (cv2.dilate(head_rib_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128) & (orig[:, :, 3] > 12) & (~covered)
            hr_tuck = (
                (cv2.dilate(head_rib_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 128)
                & ((L["back_hair"][:, :, 3] > 20) | (L["ears"][:, :, 3] > 20) | (L["headwear_back"][:, :, 3] > 20))
                & (~hr_vis)
            )
            hr_rgba = np.zeros((H, W, 4), dtype=np.uint8)
            hr_rgba[hr_vis] = orig[hr_vis]
            if np.any(hr_tuck):
                hr_core = cv2.erode(head_rib_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
                src_hr = hr_core if int(hr_core.sum()) >= 120 else head_rib_m
                _, nn_hr = ndimage.distance_transform_edt(~src_hr, return_indices=True)
                fill_hr = cv2.GaussianBlur(orig[nn_hr[0], nn_hr[1], :3].astype(np.float32), (7, 7), 1.8)
                hr_rgba[hr_tuck, :3] = np.clip(fill_hr[hr_tuck], 0, 255).astype(np.uint8)
                hr_rgba[hr_tuck, 3] = 255
            L["head_ribbon_back"] = clean_fringe_bleed(hr_rgba)
            covered = covered | (L["head_ribbon_back"][:, :, 3] > 25)
            st.hygiene["head_ribbon_back_px"] = int((L["head_ribbon_back"][:, :, 3] > 20).sum())
            print(f"  [head_ribbon_recover] recovered {int(hr_vis.sum())}px ear/head rear ribbons (+{int(hr_tuck.sum())}px tuck) -> head_ribbon_back")

        L["topwear_back"] = np.zeros((H, W, 4), dtype=np.uint8)
        uncl_tw = (orig[:, :, 3] > 60) & (~covered)
        uncl_tw[: max(0, tw_y0_r - 20), :] = False
        tw_near_flank = cv2.dilate((L["topwear"][:, :, 3] > 40).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 128
        n_uf, uf_lbl, uf_st, uf_cen = cv2.connectedComponentsWithStats(uncl_tw.astype(np.uint8), connectivity=8)
        flank_m = np.zeros((H, W), dtype=bool)
        for k_uf in range(1, n_uf):
            area_f = int(uf_st[k_uf, cv2.CC_STAT_AREA])
            fx0_u = int(uf_st[k_uf, cv2.CC_STAT_LEFT])
            fx1_u = fx0_u + int(uf_st[k_uf, cv2.CC_STAT_WIDTH])
            fy1_u = int(uf_st[k_uf, cv2.CC_STAT_TOP]) + int(uf_st[k_uf, cv2.CC_STAT_HEIGHT])
            comp_f = (uf_lbl == k_uf)
            is_strict_flank = area_f >= 800 and ((fx1_u <= tw_x0_r + 65) or (fx0_u >= tw_x1_r - 65)) and opaque_count(L["handwear"]) < 300
            is_bottom_bodice_gap = area_f >= 150 and area_f < 1500 and fy1_u >= H - 10 and fx0_u >= tw_x0_r and fx1_u <= tw_x1_r
            if (is_strict_flank or is_bottom_bodice_gap) and np.any(comp_f & tw_near_flank):
                flank_m |= comp_f
        if np.any(flank_m):
            fl_med_rgb = np.median(orig[flank_m, :3].astype(np.float32), axis=0)
            fl_med_lum = float(fl_med_rgb.mean())
            of_fl = orig[:, :, :3].astype(np.float32)
            bh_fl = L["back_hair"][:, :, :3].astype(np.float32)
            d_orig_fl = np.linalg.norm(of_fl - fl_med_rgb[None, None, :], axis=-1)
            d_orig_bh = np.linalg.norm(of_fl - bh_fl, axis=-1)
            fl_near_bh = (
                (cv2.dilate(flank_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (115, 75))) > 128)
                & (L["back_hair"][:, :, 3] > 20)
                & (L["topwear"][:, :, 3] < 60)
                & (orig[:, :, 3] > 60)
                & (d_orig_bh > 34.0)
                & ((d_orig_fl + 16.0) < d_orig_bh)
            )
            fl_near_bh[: max(0, tw_y0_r), :] = False
            if np.any(fl_near_bh):
                fl_bh_open = cv2.morphologyEx(fl_near_bh.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
                flank_m |= fl_bh_open
            flank_zone = cv2.dilate(flank_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 128
            tw_union_fl = flank_m | (L["topwear"][:, :, 3] > 40)
            filled_holes = ndimage.binary_fill_holes(tw_union_fl) & (~tw_union_fl) & flank_zone & (orig[:, :, 3] > 16)
            closed_gaps = (
                (cv2.morphologyEx(tw_union_fl.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 128)
                & (~tw_union_fl)
                & flank_zone
                & (orig[:, :, 3] > 16)
                & ((L["back_hair"][:, :, 3] < 40) | (d_orig_bh > 24.0))
            )
            closed_gaps[: max(0, tw_y0_r), :] = False
            flank_m |= filled_holes | closed_gaps
            flank_m |= (
                (cv2.morphologyEx(flank_m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 128)
                & (orig[:, :, 3] > 16)
                & (L["topwear"][:, :, 3] < 100)
                & ((L["back_hair"][:, :, 3] < 40) | (d_orig_bh > 24.0) | (d_orig_fl < 42.0))
            )
            flank_m |= ndimage.binary_fill_holes(flank_m | (L["topwear"][:, :, 3] > 40)) & (~(L["topwear"][:, :, 3] > 40)) & flank_zone & (orig[:, :, 3] > 16)
            fl_vis = (
                (
                    flank_m
                    | (
                        (cv2.dilate(flank_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128)
                        & ((L["back_hair"][:, :, 3] < 40) | (d_orig_bh > 24.0))
                    )
                )
                & (orig[:, :, 3] > 12)
                & (L["topwear"][:, :, 3] < 100)
            )
            fl_tuck = (
                (cv2.dilate(flank_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 128)
                & (L["topwear"][:, :, 3] > 20)
                & (~fl_vis)
            )
            fl_rgba = np.zeros((H, W, 4), dtype=np.uint8)
            fl_rgba[fl_vis] = orig[fl_vis]
            if np.any(fl_tuck):
                fl_core = (
                    (cv2.erode(flank_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128)
                    & (np.abs(of_fl.mean(axis=-1) - fl_med_lum) < 55.0)
                )
                src_fl = fl_core if int(fl_core.sum()) >= 120 else flank_m
                _, nn_fl = ndimage.distance_transform_edt(~src_fl, return_indices=True)
                fill_fl = cv2.GaussianBlur(orig[nn_fl[0], nn_fl[1], :3].astype(np.float32), (9, 9), 2.2)
                fl_rgba[fl_tuck, :3] = np.clip(fill_fl[fl_tuck], 0, 255).astype(np.uint8)
                fl_rgba[fl_tuck, 3] = 255
            L["topwear_back"] = clean_fringe_bleed(fl_rgba)
            covered = covered | (L["topwear_back"][:, :, 3] > 25)
            bh_real_m = (L["back_hair"][:, :, 3] > 20) & (~flank_m)
            bh_tuck_keep = cv2.dilate(bh_real_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))) > 128
            bh_halluc_sleeve = (L["back_hair"][:, :, 3] > 10) & flank_m & (~bh_tuck_keep)
            if np.any(bh_halluc_sleeve):
                bhs_soft = cv2.GaussianBlur(bh_halluc_sleeve.astype(np.float32), (9, 9), 2.2)
                L["back_hair"][:, :, 3] = np.clip(L["back_hair"][:, :, 3].astype(np.float32) * (1.0 - bhs_soft), 0, 255).astype(np.uint8)
                L["back_hair"][L["back_hair"][:, :, 3] < 6] = 0
                st.hygiene["back_hair_sleeve_carved_px"] = int(bh_halluc_sleeve.sum())
            st.hygiene["topwear_back_sleeves_px"] = int(fl_vis.sum())
            print(f"  [topwear_back_recover] recovered {int(fl_vis.sum())}px behind-hair sleeves/bodice (+{int(fl_tuck.sum())}px tuck) -> topwear_back")

        y_cut = int(st.eye_y + 0.16 * H)
        unclaimed = (orig[:, :, 3] > 60) & (~covered)
        unclaimed[:y_cut, :] = False
        n_uc, uc_lbl, uc_st, _ = cv2.connectedComponentsWithStats(unclaimed.astype(np.uint8), connectivity=8)
        rec_m = np.zeros((H, W), dtype=bool)
        has_central_bottom_cc = False
        for k in range(1, n_uc):
            if int(uc_st[k, cv2.CC_STAT_AREA]) >= 1500:
                rec_m |= uc_lbl == k
                ux0_k = int(uc_st[k, cv2.CC_STAT_LEFT])
                ux1_k = ux0_k + int(uc_st[k, cv2.CC_STAT_WIDTH])
                uy0_k = int(uc_st[k, cv2.CC_STAT_TOP])
                uy1_k = uy0_k + int(uc_st[k, cv2.CC_STAT_HEIGHT])
                if uy1_k >= H - 24 and uy0_k >= int(H * 0.55) and ux0_k <= tw_cx_r + 0.15 * tw_w_r and ux1_k >= tw_cx_r - 0.15 * tw_w_r:
                    has_central_bottom_cc = True
        st.hygiene["unclaimed_orig_before_cape_px"] = int(rec_m.sum())
        if np.any(rec_m):
            rc_ys, rc_xs = np.where(rec_m)
            rc_cx = float(rc_xs.mean()) if len(rc_xs) else 0.5 * W
            rc_ymax = int(rc_ys.max()) if len(rc_ys) else 0
            rc_ymin = int(rc_ys.min()) if len(rc_ys) else H
            is_missing_bottomwear = (
                opaque_count(L["real_bottom"]) < 300
                and has_central_bottom_cc
                and rc_ymax >= H - 24
                and rc_ymin >= int(H * 0.55)
                and (tw_x0_r + 0.15 * tw_w_r) <= rc_cx <= (tw_x1_r - 0.15 * tw_w_r)
            )
            rec_vis = (cv2.dilate(rec_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128) & (orig[:, :, 3] > 8) & (~covered)
            if is_missing_bottomwear:
                # Recover visible trousers/skirt pixels + smoothly inpaint behind resting hands/waistband overhang
                hw_m_r = L["handwear"][:, :, 3] > 25
                # Identify any false untucked light shirt overhang on `topwear` sitting below the trouser top line right next to/under hands
                rb_rgba = np.zeros((H, W, 4), dtype=np.uint8)
                rb_rgba[rec_vis] = orig[rec_vis]
                # Build solid closed lower-torso silhouette spanning `rec_vis` + any `handwear` resting inside it below `rc_ymin - 4`
                hw_in_pants = hw_m_r.copy()
                hw_in_pants[: max(0, rc_ymin - 6), :] = False
                # Constrain horizontally to the closed outer contour of `rec_vis` + lower torso
                tw_lower = (L["topwear"][:, :, 3] > 40).copy()
                tw_lower[: max(0, rc_ymin - 16), :] = False
                hull_seed = (rec_vis | hw_in_pants | tw_lower) & (orig[:, :, 3] > 20)
                k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))
                hull_closed = (cv2.morphologyEx(hull_seed.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_cl) > 128) & (orig[:, :, 3] > 20)
                dist_rec = ndimage.distance_transform_edt(~rec_vis)
                hull_closed &= (rec_vis | (dist_rec <= 95.0))
                hull_closed[: max(0, rc_ymin - 14), :] = False
                # Trim false untucked bright shirt overhang on `topwear` below the waistband line strictly where
                # `topwear` sits occluded beneath resting hands (prevents white shirt blobs poking through fingers!),
                # and extend `hull_closed` over any trimmed overhang so ZERO transparent gap opens under the hand!
                overhang_mask = np.zeros((H, W), dtype=bool)
                if np.any(hw_in_pants):
                    tw_under_hw = (L["topwear"][:, :, 3] > 20) & (
                        cv2.dilate(hw_m_r.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1) > 128
                    )
                    tw_under_hw[: max(0, rc_ymin - 32), :] = False
                    if np.any(tw_under_hw):
                        rb_med_lum = float(np.median(orig[rec_vis, :3].astype(np.float32).mean(axis=-1)))
                        tw_lum_u = L["topwear"][:, :, :3].astype(np.float32).mean(axis=-1)
                        orig_not_shirt = np.linalg.norm(orig[:, :, :3].astype(np.float32) - L["topwear"][:, :, :3].astype(np.float32), axis=-1) > 22.0
                        overhang = tw_under_hw & orig_not_shirt & (np.abs(tw_lum_u - rb_med_lum) > 55.0)
                        if int(overhang.sum()) > 20:
                            overhang_dil = cv2.dilate(overhang.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
                            overhang_mask = overhang_dil & (orig[:, :, 3] > 20)
                            oh_soft = cv2.GaussianBlur(cv2.dilate(overhang.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1).astype(np.float32) / 255.0, (5, 5), 1.2)
                            L["topwear"][:, :, 3] = np.clip(L["topwear"][:, :, 3].astype(np.float32) * (1.0 - oh_soft), 0, 255).astype(np.uint8)
                            L["topwear"][L["topwear"][:, :, 3] < 4] = 0
                hull_closed |= overhang_mask
                # Fill all occluded pixels inside `hull_closed` (under fingers/hands & waistband tuck) smoothly from clean trouser pixels
                inpaint_mask = hull_closed & (~rec_vis)
                if np.any(inpaint_mask):
                    # Use eroded `rec_vis` interior as clean fabric source so no dark finger outlines bleed in!
                    rec_core = cv2.erode(rec_vis.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
                    src_m = rec_core if int(rec_core.sum()) >= 400 else rec_vis
                    _, nn_idx = ndimage.distance_transform_edt(~src_m, return_indices=True)
                    fill_rgb = orig[nn_idx[0], nn_idx[1], :3].astype(np.float32)
                    fill_sm = cv2.GaussianBlur(fill_rgb, (15, 15), 4.0)
                    rb_rgba[inpaint_mask, :3] = np.clip(fill_sm[inpaint_mask], 0, 255).astype(np.uint8)
                    rb_rgba[inpaint_mask, 3] = 255
                L["real_bottom"] = clean_fringe_bleed(rb_rgba)
                st.hygiene["back_cape_mode"] = "bottomwear_recovered"
                st.hygiene["back_cape_recovered_px"] = int(rec_vis.sum())
                print(f"  [bottomwear_recover] recovered {int(rec_vis.sum())}px missing trousers/skirt (+{int(inpaint_mask.sum())}px hand-occlusion inpaint) -> real_bottom (`下装`)")
            elif st.back_cape_clean_png is not None and st.back_cape_clean_png.exists():
                cape_fg_occ = covered & (~rec_vis)
                L["back_cape"] = integrate_clean_backcape(orig, rec_vis, st.back_cape_clean_png, cape_fg_occ)
                st.hygiene["back_cape_mode"] = "clean_inpaint"
                st.hygiene["back_cape_recovered_px"] = int((L["back_cape"][:, :, 3] > 20).sum())
                print(f"  [back_cape_clean] integrated AI-completed rear cape from {st.back_cape_clean_png.name} ({st.hygiene['back_cape_recovered_px']}px)")
            else:
                fg_arm_sk = _union_alpha([L["handwear"], L["arm_L"], L["arm_R"], L["real_bottom"], L["topwear"]], 22)
                fg_bh_only = (L["back_hair"][:, :, 3] > 60) & (~fg_arm_sk)
                rec_dil_arm = cv2.dilate(rec_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1) > 128
                rec_dil_bh = cv2.dilate(rec_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
                orig_in = orig[:, :, 3] > 80
                tuck_m = ((rec_dil_arm & fg_arm_sk) | (rec_dil_bh & fg_bh_only)) & orig_in & (~rec_vis)
                rec_full = rec_vis | tuck_m
                rec_rgb = orig[:, :, :3].copy()
                if np.any(tuck_m):
                    rec_core = cv2.erode(rec_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
                    src_m = rec_core if int(rec_core.sum()) >= 200 else rec_m
                    _, nn_rec = ndimage.distance_transform_edt(~src_m, return_indices=True)
                    fill_rgb = orig[nn_rec[0], nn_rec[1], :3].astype(np.float32)
                    fill_sm = cv2.GaussianBlur(fill_rgb, (9, 9), 2.5)
                    rec_rgb[tuck_m] = np.clip(fill_sm[tuck_m], 0, 255).astype(np.uint8)
                cape_rgba = np.zeros((H, W, 4), dtype=np.uint8)
                cape_rgba[rec_full, :3] = rec_rgb[rec_full]
                cape_rgba[rec_vis, 3] = orig[rec_vis, 3]
                if np.any(tuck_m):
                    dist_vis = cv2.distanceTransform((~rec_vis).astype(np.uint8), cv2.DIST_L2, 5)
                    tuck_a = np.clip((14.0 - dist_vis) / 4.0, 0.0, 1.0)
                    cape_rgba[tuck_m, 3] = np.clip(tuck_a[tuck_m] * 255.0, 0, 255).astype(np.uint8)
                L["back_cape"] = clean_fringe_bleed(cape_rgba)
                st.hygiene["back_cape_mode"] = "heuristic_tuck"
                st.hygiene["back_cape_recovered_px"] = int(rec_vis.sum())
                print(f"  [back_cape] recovered {int(rec_vis.sum())}px outer cloak/haori (+{int(tuck_m.sum())}px clean-pigment tuck) -> dedicated back layer")


def stage4_nose_mouth_blush(st: BuildState) -> None:
    L, orig, W, H = st.layers, st.orig, st.W, st.H
    L["nose"] = build_seamless_nose(orig, L["face"], L["nose_raw"])
    if st.open_mouth_png is not None and st.open_mouth_png.exists():
        open_im = Image.open(st.open_mouth_png).convert("RGBA")
        if open_im.size != (W, H):
            open_im = open_im.resize((W, H), Image.Resampling.LANCZOS)
        st.mouth_layers = build_painted_mouth_layers(orig, L["face"], L["mouth_raw"], np.array(open_im, dtype=np.uint8))
    else:
        st.mouth_layers = {}


def stage5_seams_and_backhair(st: BuildState) -> None:
    L, orig, W, H = st.layers, st.orig, st.W, st.H
    hair_occ_seam = _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 20)
    hw_union_arr = L["headwear"].copy()
    for hw_s in (L["headwear_L"], L["headwear_R"]):
        hm_s = hw_s[:, :, 3] > hw_union_arr[:, :, 3]
        hw_union_arr[hm_s] = hw_s[hm_s]

    # Inpaint dark premultiplied boundary outline on neck where it meets topwear
    # BEFORE ensure_contact_underlap extends neck downward, so no dark horizontal
    # "choker scar" gets baked into the extended neck skin (and zero holes are punched).
    if opaque_count(L["neck"]) > 100 and opaque_count(L["face"]) > 400:
        f_ys_nk = np.where(L["face"][:, :, 3] > 180)[0]
        if len(f_ys_nk) > 80:
            fy0_nk, fy1_nk = int(f_ys_nk.min()), int(f_ys_nk.max())
            chin_band = (L["face"][:, :, 3] > 200) & (np.arange(H)[:, None] >= int(fy0_nk + 0.65 * (fy1_nk - fy0_nk))) & (np.arange(H)[:, None] <= int(fy1_nk - 6))
            nk_solid = L["neck"][:, :, 3] > 160
            if int(chin_band.sum()) >= 80 and int(nk_solid.sum()) >= 80:
                f_lab = cv2.cvtColor(L["face"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                n_lab = cv2.cvtColor(L["neck"][:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                f_med = np.percentile(f_lab[chin_band], 60, axis=0)
                n_med = np.median(n_lab[nk_solid], axis=0)
                lab_drift = float(np.linalg.norm(n_med - f_med))
                vis_nk = nk_solid & (L["topwear"][:, :, 3] < 40) & (L["face"][:, :, 3] < 40) & (orig[:, :, 3] > 180)
                nk_orig_err = (
                    float(np.median(np.linalg.norm(L["neck"][vis_nk, :3].astype(np.float32) - orig[vis_nk, :3].astype(np.float32), axis=-1)))
                    if int(vis_nk.sum()) >= 40
                    else 99.0
                )
                if lab_drift > 18.0 and nk_orig_err > 24.0:
                    shift = np.array([max(0.0, f_med[0] - n_med[0] - 8.0), f_med[1] - n_med[1], f_med[2] - n_med[2]], dtype=np.float32)
                    n_lab[nk_solid] = np.clip(n_lab[nk_solid] + shift[None, :] * 0.85, 0.0, 255.0)
                    L["neck"][:, :, :3] = cv2.cvtColor(n_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
                    print(f"  [neck_tone] aligned tinted neck LAB toward chin skin (drift={lab_drift:.1f}, orig_err={nk_orig_err:.1f})")

    nk = L["neck"]
    tw = L["topwear"]
    nk_m = nk[:, :, 3] > 20
    tw_m = tw[:, :, 3] > 40
    if nk_m.any() and tw_m.any():
        nk_edge = nk_m & (cv2.erode(nk_m.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0)
        tw_near = cv2.dilate(tw_m.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        nk_interior = (cv2.erode(nk_m.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & (~tw_near)
        if not nk_interior.any():
            nk_interior = nk_m & (~nk_edge)
        if nk_interior.any():
            nk_rgb = nk[:, :, :3].astype(np.float32)
            nk_lum = 0.299 * nk_rgb[:, :, 0] + 0.587 * nk_rgb[:, :, 1] + 0.114 * nk_rgb[:, :, 2]
            med_lum = float(np.median(nk_lum[nk_interior]))
            dark_rim = nk_edge & tw_near & (nk_lum < med_lum - 18.0)
            if dark_rim.any():
                # Fill dark collar-boundary rim strictly from clean interior skin (NEVER cv2.inpaint against black alpha=0 bg!)
                inpaint_m = (cv2.dilate(dark_rim.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & nk_m
                nk_clean = (nk[:, :, 3] > 160) & (~inpaint_m) & (nk_lum >= med_lum - 24.0)
                if int(nk_clean.sum()) < 30:
                    nk_clean = (nk[:, :, 3] > 140) & (~inpaint_m)
                if nk_clean.any():
                    _, nn_nk = ndimage.distance_transform_edt(~nk_clean, return_indices=True)
                    fill_nk = nk[nn_nk[0], nn_nk[1], :3].astype(np.float32)
                    fill_nk = cv2.GaussianBlur(fill_nk, (5, 5), 1.1)
                    L["neck"] = nk.copy()
                    for c in range(3):
                        L["neck"][:, :, c] = np.where(inpaint_m, np.clip(fill_nk[:, :, c], 0, 255).astype(np.uint8), nk[:, :, c])

    # For `("handwear", "topwear")` contact underlap, ONLY use lower exposed `handwear` outside `upper_sleeve_zone`
    # (never let tucked upper-arm shoulder sockets overwrite crisp shoulder embroidery or sleeveless armholes on `topwear`!)
    hw_lower_contact = L["handwear"].copy()
    usz_seam = getattr(st, "upper_sleeve_zone", None)
    sock_seam = getattr(st, "arm_sock_mask", None)
    twf_seam = getattr(st, "tw_front_seed", None)
    excl_hw = np.zeros((H, W), dtype=bool)
    if usz_seam is not None:
        excl_hw |= usz_seam
    if sock_seam is not None:
        excl_hw |= sock_seam
    if twf_seam is not None:
        excl_hw |= twf_seam
    if st.sleeveless_tuck_mask is not None:
        excl_hw |= st.sleeveless_tuck_mask
    if np.any(excl_hw):
        hw_lower_contact[excl_hw] = 0
    # Keep `hw_lower_contact` ONLY where hands/arms actually overlap `topwear`'s solid interior (e.g. hands resting
    # on a vest hem), NEVER along an edge-to-edge side sleeve next to a crisp waist outline (which otherwise pushes
    # 4px pale underlap stair-steps out past the waist ink line!).
    tw_core_hc = cv2.erode((L["topwear"][:, :, 3] > 140).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
    hw_ov_core = (hw_lower_contact[:, :, 3] > 40) & tw_core_hc
    if int(hw_ov_core.sum()) >= 25:
        hw_keep_hc = cv2.dilate(hw_ov_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 128
        hw_lower_contact[~hw_keep_hc] = 0
    else:
        hw_lower_contact[:] = 0

    seam_layers: Dict[str, np.ndarray] = {
        "headwear": hw_union_arr,
        "bangs": L["bangs"],
        "side_L": L["side_L"],
        "side_R": L["side_R"],
        "face": L["face"],
        "ear_L": L["ear_L"],
        "ear_R": L["ear_R"],
        "handwear_lower": hw_lower_contact,
        "topwear": L["topwear"],
        "real_bottom": L["real_bottom"],
        "neck": L["neck"],
    }
    contact_seams = [
        ("face", "ear_L", 9, 2, 0.35, True, 4, 5),
        ("face", "ear_R", 9, 2, 0.35, True, 4, 5),
        ("topwear", "neck", 10, 2, 0.0, True, 7, 9),
        ("topwear", "real_bottom", 10, 1, 0.0, False, 0, 0),
        ("headwear", "bangs", 8, 1, 0.0, False, 0, 0),
        ("headwear", "side_L", 8, 1, 0.0, False, 0, 0),
        ("headwear", "side_R", 8, 1, 0.0, False, 0, 0),
    ]
    for up_k, lo_k, tuck_px, er_px, bl_rgb, do_melt, b_px, bk in contact_seams:
        lo_new, pre_lm, pre_occ = ensure_contact_underlap(
            seam_layers[up_k],
            seam_layers[lo_k],
            tuck_px=tuck_px,
            erode_contact_px=er_px,
            blend_upper_rgb=bl_rgb,
            downward_only=(up_k == "topwear" and lo_k == "neck"),
        )
        seam_layers[lo_k] = lo_new
        if do_melt:
            seam_layers[up_k] = dissolve_internal_skin_seam(
                seam_layers[up_k], seam_layers[lo_k], pre_lm, pre_occ, orig, hair_occ_seam, band_px=b_px, blur_k=bk
            )
    for k in ("bangs", "side_L", "side_R", "face", "ear_L", "ear_R", "topwear", "real_bottom", "neck"):
        L[k] = seam_layers[k]
    if st.sleeveless_lobe_mask is not None and np.any(st.sleeveless_lobe_mask):
        # Never let `ensure_contact_underlap("handwear", "topwear")` push topwear fringe back onto bare sleeveless shoulder skin
        lobe_strict = (
            cv2.erode(st.sleeveless_lobe_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
            > 128
        )
        L["topwear"][lobe_strict] = 0

    # Taper the face-occluded top of `neck` strictly inward into a rounded cylinder aligned with the real visible
    # neck column (prevents wide mushroom-cap cheek flaps from poking out past the jawline under ±30° head tilt!).
    if opaque_count(L["neck"]) > 100 and opaque_count(L["face"]) > 200:
        nk_m_t = L["neck"][:, :, 3] > 80
        fc_m_t = L["face"][:, :, 3] > 180
        nk_ys_t = np.where(nk_m_t.any(axis=1))[0]
        fc_ys_t = np.where(fc_m_t.any(axis=1))[0]
        if len(nk_ys_t) and len(fc_ys_t):
            chin_y = int(fc_ys_t.max())
            face_h = max(60, int(fc_ys_t.max() - fc_ys_t.min()))
            vis_x0s, vis_x1s = [], []
            for y in range(min(int(nk_ys_t.max()), chin_y + 1), min(int(nk_ys_t.max()), chin_y + 45)):
                xs = np.where(nk_m_t[y] & (~fc_m_t[y]))[0]
                if len(xs) >= 16:
                    vis_x0s.append(int(xs.min()))
                    vis_x1s.append(int(xs.max()))
            if not vis_x0s:
                for y in range(max(int(nk_ys_t.min()), chin_y - 6), min(int(nk_ys_t.max()), chin_y + 45)):
                    xs = np.where(nk_m_t[y] & (~fc_m_t[y]))[0]
                    if len(xs) >= 16:
                        vis_x0s.append(int(xs.min()))
                        vis_x1s.append(int(xs.max()))
            if vis_x0s:
                # Use the upper 10 visible neck rows right under the chin (NOT lower trapezius/collar flare!)
                # so the face-occluded neck cylinder matches the slim upper neck column with zero cheek flap!
                ref_x0 = float(np.median(vis_x0s[:10]))
                ref_x1 = float(np.median(vis_x1s[:10]))
                nk_w = max(24.0, ref_x1 - ref_x0)
                nk_cx = 0.5 * (ref_x0 + ref_x1)
                vis_nk_above_ys = np.where(nk_m_t & (~fc_m_t))[0]
                vis_nk_above_ys = vis_nk_above_ys[vis_nk_above_ys < chin_y]
                if len(vis_nk_above_ys) >= 12:
                    dome_base_y = float(np.clip(np.percentile(vis_nk_above_ys, 15), chin_y - 0.28 * face_h, chin_y - 4.0))
                else:
                    dome_base_y = float(chin_y)
                dome_h = max(24.0, 0.28 * face_h)
                yy_n, xx_n = np.mgrid[0:H, 0:W].astype(np.float32)
                # Keep full vertical neck cylinder behind the lower jawline up to `dome_base_y` (eliminates V-chasms
                # behind the jaw on head turn), then smoothly round over into an anatomical elliptical dome above!
                dy_up = np.maximum(0.0, dome_base_y - yy_n)
                rx_dome = max(12.0, 0.5 * nk_w)
                ell_r = np.sqrt(((xx_n - nk_cx) / rx_dome) ** 2 + (dy_up / dome_h) ** 2)
                dome_keep = np.clip((1.03 - ell_r) / 0.12, 0.0, 1.0)
                dome_keep = dome_keep * dome_keep * (3.0 - 2.0 * dome_keep)
                # Apply strictly inside solid head/hair cover strictly above chin_y (inward-eroded so exposed visible neck skin and a 2px underlap behind the jawline are NEVER erased!)
                head_cov_solid = (
                    (L["face"][:, :, 3] > 180)
                    | (L["ears"][:, :, 3] > 180)
                    | (L["earwear"][:, :, 3] > 180)
                    | (L["front_hair"][:, :, 3] > 180)
                )
                head_cov_in = (cv2.erode(head_cov_solid.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128).astype(np.float32)
                head_w = cv2.GaussianBlur(head_cov_in, (5, 5), 1.0) * head_cov_solid.astype(np.float32) * np.clip((float(chin_y) - yy_n) / 10.0, 0.0, 1.0)
                keep_eff = 1.0 - head_w * (1.0 - dome_keep)
                L["neck"][:, :, 3] = np.clip(L["neck"][:, :, 3].astype(np.float32) * keep_eff, 0, 255).astype(np.uint8)
                L["neck"][L["neck"][:, :, 3] < 4] = 0
    L["front_hair"] = L["bangs"].copy()
    for sl in (L["side_L"], L["side_R"]):
        sl_m = sl[:, :, 3] > L["front_hair"][:, :, 3]
        L["front_hair"][sl_m] = sl[sl_m]

    # Localized cheekbone blush built against final face alpha (strictly above mouth!)
    blush = np.zeros((H, W, 4), dtype=np.uint8)
    face_m_in = cv2.erode((L["face"][:, :, 3] > 180).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    face_m_soft = cv2.GaussianBlur(face_m_in.astype(np.float32) / 255.0, (9, 9), 2.5)
    fw_blush = max(int(st.fxs.max() - st.fxs.min()), 80) if len(st.fxs) else 140
    yy_bl, xx_bl = np.mgrid[0:H, 0:W].astype(np.float32)
    blush_a = np.zeros((H, W), dtype=np.float32)
    for eye_m in (L["lash_L"], L["lash_R"]):
        eys, exs = np.where(eye_m[:, :, 3] > 25)
        if len(exs) < 20:
            continue
        ecx = float(exs.mean())
        ey_bot = float(np.percentile(eys, 92))
        rx, ry = fw_blush * 0.165, fw_blush * 0.068
        cy = ey_bot + fw_blush * 0.085
        g = np.exp(-0.5 * (((xx_bl - ecx) / max(rx, 8.0)) ** 2 + ((yy_bl - cy) / max(ry, 5.0)) ** 2))
        blush_a = np.maximum(blush_a, g)
    mys_m = np.where(L["mouth_raw"][:, :, 3] > 20)[0]
    if len(mys_m):
        above_mouth = np.clip((float(mys_m.min()) - 6.0 - yy_bl) / 14.0, 0.0, 1.0)
        above_mouth = above_mouth * above_mouth * (3.0 - 2.0 * above_mouth)
        blush_a *= above_mouth
    blush_a = np.clip(blush_a * 0.40 * face_m_soft, 0.0, 1.0)
    blush[:, :, 0], blush[:, :, 1], blush[:, :, 2] = 216, 132, 128
    blush[:, :, 3] = np.clip(blush_a * 255.0, 0, 255).astype(np.uint8)
    blush[blush[:, :, 3] < 4] = 0
    L["blush"] = blush

    # Back-hair earring ghost Telea heal + clean AI occluded strands integration
    if opaque_count(L["earwear"]) > 40 and opaque_count(L["back_hair"]) > 200:
        ew_raw_m = (st.ew_solid_mask | (L["earwear"][:, :, 3] > 20)) & (L["back_hair"][:, :, 3] > 25)
        ew_ring = (
            cv2.dilate(ew_raw_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1) > 128
        ) & (~ew_raw_m) & (L["back_hair"][:, :, 3] > 160) & (L["face"][:, :, 3] < 20)
        ghost_px = np.zeros((H, W), dtype=bool)
        if int(ew_raw_m.sum()) > 20 and int(ew_ring.sum()) > 30:
            bh_f3_g = L["back_hair"][:, :, :3].astype(np.float32)
            ew_f3_g = L["earwear"][:, :, :3].astype(np.float32)
            hair_ref_col = np.median(bh_f3_g[ew_ring], axis=0)
            d_bh_hair = np.linalg.norm(bh_f3_g - hair_ref_col[None, None, :], axis=-1)
            d_bh_ew = np.linalg.norm(bh_f3_g - ew_f3_g, axis=-1)
            ghost_px = ew_raw_m & (d_bh_hair > 34.0) & (d_bh_ew < d_bh_hair - 6.0)
        if int(ghost_px.sum()) > 25:
            ew_heal_m = cv2.dilate(ghost_px.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
            ew_heal_m &= (L["back_hair"][:, :, 3] > 25).astype(np.uint8) * 255
            bh_inpainted = cv2.inpaint(L["back_hair"][:, :, :3], ew_heal_m, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
            bh_vblur = cv2.GaussianBlur(bh_inpainted, (3, 11), 0)
            bh_healed_rgb = bh_inpainted.astype(np.float32) * 0.55 + bh_vblur.astype(np.float32) * 0.45
            w_heal = cv2.GaussianBlur((ew_heal_m > 128).astype(np.float32), (5, 5), 1.0)
            for c in range(3):
                L["back_hair"][:, :, c] = np.clip(
                    L["back_hair"][:, :, c].astype(np.float32) * (1.0 - w_heal) + bh_healed_rgb[:, :, c] * w_heal,
                    0,
                    255,
                ).astype(np.uint8)

    occluders = _union_alpha([L["face"], L["front_hair"], L["neck"], L["topwear"], L["real_bottom"], L["jabot"], L["coat_back"], L["coat_front"], L["chest_bow_ribbon"], L["waist_bow_ribbon"]], 20)
    st.has_clean_bh = st.back_hair_clean_png is not None and st.back_hair_clean_png.exists()
    transferred = st.transferred_bh_vis | st.dual_scale_bh_vis
    if st.has_clean_bh:
        ew_fh_occ = cv2.dilate(st.ew_erased_from_fh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
        ew_occ_bh = cv2.dilate((L["earwear"][:, :, 3] > 20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
        # Stay strictly inside solid clothing/arms (`alpha > 80`, zero outward dilation!) so visible hair bordering sleeves stays 100% crisp `orig`!
        body_clothes_occ = _union_alpha([L["topwear"], L.get("topwear_back", np.zeros((H, W, 4), dtype=np.uint8)), L["real_bottom"], L["jabot"], L["coat_back"], L["coat_front"], L["handwear"], L["arm_L"], L["arm_R"]], 80)
        bh_pre_clean_solid = L["back_hair"][:, :, 3] > 100
        bh_fg_occ = ((occluders | _union_alpha([L["handwear"], L["arm_L"], L["arm_R"], L["neckwear"], L["ears"]], 20) | ew_fh_occ | ew_occ_bh) & (~transferred)) | body_clothes_occ | ew_occ_bh
        L["back_hair"] = integrate_clean_backhair(L["back_hair"], st.back_hair_clean_png, bh_fg_occ)
        # Seal tiny enclosed transparent pinholes (<=80px) at occluded sleeve-hair strand junctions so
        # dark stage background never peeks through a 3px pinhole beside a sleeve!
        bh_sol_ph = L["back_hair"][:, :, 3] >= 120
        bh_filled_ph = ndimage.binary_fill_holes(bh_sol_ph)
        bh_holes_ph = bh_filled_ph & (~bh_sol_ph)
        if np.any(bh_holes_ph):
            bh_occ_pad_ph = cv2.dilate(bh_fg_occ.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 128
            n_ph, ph_lbl, ph_st, _ = cv2.connectedComponentsWithStats(bh_holes_ph.astype(np.uint8), connectivity=8)
            seal_ph = np.zeros((H, W), dtype=bool)
            for kp in range(1, n_ph):
                if int(ph_st[kp, cv2.CC_STAT_AREA]) <= 80:
                    c_ph = ph_lbl == kp
                    if np.any(c_ph & bh_occ_pad_ph):
                        seal_ph |= c_ph
            if np.any(seal_ph) and int(bh_sol_ph.sum()) >= 200:
                _, nn_ph = ndimage.distance_transform_edt(~bh_sol_ph, return_indices=True)
                L["back_hair"][seal_ph, :3] = L["back_hair"][nn_ph[0][seal_ph], nn_ph[1][seal_ph], :3]
                L["back_hair"][seal_ph, 3] = 255
        if st.orig_has_alpha:
            # Strict outer-silhouette clip: white-bg backhair guides must NEVER protrude outside `orig` empty sky,
            # while keeping a 5px sleeve-crease guard on already-solid See-through curls (`bh_pre_clean_solid`)
            # so bent elbow folds never carve a 5px notch out of a continuous lower curl!
            solid_body_head = _union_alpha(
                [L["face"], L["neck"], L["topwear"], L.get("topwear_back", np.zeros((H, W, 4), dtype=np.uint8)), L["real_bottom"], L["handwear"], L["arm_L"], L["arm_R"], L["ears"], L["earwear"]],
                35,
            )
            solid_arm_bh = _union_alpha([L["handwear"], L["arm_L"], L["arm_R"]], 35)
            solid_bh_pad = solid_body_head | (
                (cv2.dilate(solid_arm_bh.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128)
                & bh_pre_clean_solid
            )
            orig_thick_c2 = cv2.erode((st.orig_a_cap > 0.20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1) > 128
            orig_thick_d2 = cv2.dilate(orig_thick_c2.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1) > 128
            is_thin_o2 = (orig[:, :, 3] >= 35) & (~orig_thick_d2)
            bh_orig_cap2 = np.where(is_thin_o2, np.clip(st.orig_a_cap * 1.65, 0.0, 1.0), st.orig_a_cap)
            bh_orig_cap2 = np.where(orig[:, :, 3] < 22, 0.0, bh_orig_cap2)
            L["back_hair"] = _clip_outer_to_orig(L["back_hair"], bh_orig_cap2, front_occ=solid_bh_pad)
        print(f"  [back_hair_clean] integrated studio painted occluded strands from {st.back_hair_clean_png.name}")
    else:
        L["back_hair"] = remediate_backhair_fog(L["back_hair"], occluders)

    if L.get("topwear_back") is not None and opaque_count(L["topwear_back"]) > 500:
        tb_m_post = L["topwear_back"][:, :, 3] > 100
        d_obh_p = np.linalg.norm(orig[:, :, :3].astype(np.float32) - L["back_hair"][:, :, :3].astype(np.float32), axis=-1)
        d_otb_p = np.linalg.norm(orig[:, :, :3].astype(np.float32) - L["topwear_back"][:, :, :3].astype(np.float32), axis=-1)
        bh_not_sleeve_orig = (L["back_hair"][:, :, 3] > 20) & (
            ((~tb_m_post) & ((orig[:, :, 3] > 20) | (L["topwear"][:, :, 3] > 40)))
            | (tb_m_post & (orig[:, :, 3] > 40) & (d_obh_p < 32.0) & (d_obh_p + 8.0 < d_otb_p))
        )
        bh_tuck_post = cv2.dilate(bh_not_sleeve_orig.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39))) > 128
        bh_slv_post = (L["back_hair"][:, :, 3] > 10) & tb_m_post & (~bh_tuck_post)
        if np.any(bh_slv_post):
            bhs_post = cv2.GaussianBlur(bh_slv_post.astype(np.float32), (11, 11), 2.8)
            L["back_hair"][:, :, 3] = np.clip(L["back_hair"][:, :, 3].astype(np.float32) * (1.0 - bhs_post), 0, 255).astype(np.uint8)
            L["back_hair"][L["back_hair"][:, :, 3] < 6] = 0
            st.hygiene["back_hair_sleeve_carved_px"] = int(bh_slv_post.sum())

    # Universal LOCAL dark-hair white-halo decontamination (100% safe for dual-tone / silver-tipped hair like Lyra!):
    # Compares ONLY semi-transparent outer fringe pixels (`al < 205`) against their LOCAL solid interior hair luminance
    # (never global crown median!), and NEVER overwrites pixels that match `orig` (authentic silver/white highlights!).
    orig_f3_h = orig[:, :, :3].astype(np.float32)
    orig_solid_h = orig[:, :, 3] > 180

    def _scrub_dark_hair_white_halo(arr: np.ndarray, near_white_cloth: Optional[np.ndarray] = None) -> np.ndarray:
        m_solid = arr[:, :, 3] > 205
        if int(m_solid.sum()) < 500:
            return arr
        rgb_f = arr[:, :, :3].astype(np.float32)
        lum = rgb_f.mean(axis=-1)
        med = float(np.median(lum[m_solid]))
        if med >= 115.0:
            return arr
        # Local solid hair luminance field (sigma=10px): on silver tips local_lum ~ 200, on dark navy crown ~ 45!
        solid_f = m_solid.astype(np.float32)
        den_loc = np.maximum(cv2.GaussianBlur(solid_f, (0, 0), 10.0), 1e-4)
        local_lum = cv2.GaussianBlur(lum * solid_f, (0, 0), 10.0) / den_loc
        # Protect any pixel that authentically matches the original artwork (never corrupt real silver/pale hair!)
        matches_orig = orig_solid_h & (np.linalg.norm(rgb_f - orig_f3_h, axis=-1) < 30.0)
        chroma = rgb_f.max(axis=-1) - rgb_f.min(axis=-1)
        al = arr[:, :, 3]
        near_empty = cv2.dilate((al < 15).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
        outer_rim = (al > 4) & (al < 205) & near_empty
        pale_outer = outer_rim & (local_lum < 120.0) & (lum > local_lum + 45.0) & (chroma < 48.0) & (~matches_orig)
        if st.orig_has_alpha:
            pale_outer |= (al > 4) & (al < 205) & (orig[:, :, 3] < 200) & (local_lum < 120.0) & (lum > local_lum + 52.0) & (chroma < 48.0)
        if near_white_cloth is not None:
            pale_outer |= (al > 10) & (al < 185) & near_white_cloth & (local_lum < 95.0) & (lum > local_lum + 48.0) & (chroma < 32.0) & (~matches_orig)
        clean_src = m_solid & (~pale_outer) & (lum <= local_lum + 38.0)
        if np.any(pale_outer) and int(clean_src.sum()) >= 200:
            _, nidx = ndimage.distance_transform_edt(~clean_src, return_indices=True)
            out_arr = arr.copy()
            out_arr[pale_outer, :3] = arr[nidx[0][pale_outer], nidx[1][pale_outer], :3]
            return out_arr
        return arr

    tw_bright_mask = (L["topwear"][:, :, 3] > 60) & (L["topwear"][:, :, :3].astype(np.float32).mean(axis=-1) > 175.0)
    near_white_tw = (
        cv2.dilate(tw_bright_mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1) > 128
        if np.any(tw_bright_mask)
        else None
    )
    L["back_hair"] = _scrub_dark_hair_white_halo(L["back_hair"], near_white_tw)
    for k_fh in ("bangs", "side_L", "side_R", "front_hair"):
        if opaque_count(L[k_fh]) >= 500:
            L[k_fh] = _scrub_dark_hair_white_halo(L[k_fh], None)
            # Drop tiny detached stray micro-specks (<45px) floating far from main hair mass
            n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats((L[k_fh][:, :, 3] > 20).astype(np.uint8), connectivity=8)
            if n_sp > 2:
                for kk in range(1, n_sp):
                    if int(sp_st[kk, cv2.CC_STAT_AREA]) < 45:
                        L[k_fh][sp_lbl == kk] = 0

    # First-principles Z-order decision: if NO exposed arm/hand (`hw_front_mask`) crosses IN FRONT OF solid `topwear`
    # below `upper_sleeve_zone` (e.g. arms hanging naturally at the sides behind a sleeveless vest or blazer),
    # simply place `上衣` ABOVE `腕` directly in the PSD — ZERO `上衣2` needed, ZERO double-mesh bust slip,
    # and ZERO possibility of tucked upper-arm skin poking out onto the chest at any angle!
    L["topwear_over"] = np.zeros((H, W, 4), dtype=np.uint8)
    st.topwear_above_handwear = False
    sock_m = getattr(st, "arm_sock_mask", None)
    tw_front_m = getattr(st, "tw_front_seed", np.zeros((H, W), dtype=bool))
    usz_cap = getattr(st, "upper_sleeve_zone", np.ones((H, W), dtype=bool))
    if opaque_count(L["handwear"]) > 200 and opaque_count(L["topwear"]) > 200 and st.hw_front_mask is not None:
        tw_core_z = cv2.erode((L["topwear"][:, :, 3] > 140).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 128
        hw_over_tw_lower = st.hw_front_mask & tw_core_z & (~usz_cap) & (~tw_front_m)
        hw_over_tw_open = cv2.morphologyEx(hw_over_tw_lower.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
        # Also check if an exposed arm crosses strictly interior across the mid-chest (e.g. arm folded across chest)
        if int(hw_over_tw_open.sum()) < 220 and int(st.tw_sleeve_cap_mask.sum() if st.tw_sleeve_cap_mask is not None else 0) >= 200:
            st.topwear_above_handwear = True
            st.hygiene["topwear_above_handwear"] = True
            print(f"  [arm_socket] no lower hand over torso (hw_over_tw_lower={int(hw_over_tw_open.sum())}px) -> ordering `上衣` directly ABOVE `腕` (zero `上衣2`!)")

    if (not st.topwear_above_handwear) and st.tw_sleeve_cap_mask is not None and int(st.tw_sleeve_cap_mask.sum()) >= 200 and opaque_count(L["topwear"]) > 200:
        # Protect `topwear`'s own crisp pixels & foreground ruffles/lapels (`tw_front_seed`) while NEVER letting
        # `hw_clear_orig` carve sawtooth bites into embroidery/fabric where `topwear` already matches `orig`!
        of_cap = st.orig[:, :, :3].astype(np.float32)
        d_hw_cap = np.linalg.norm(of_cap - L["handwear"][:, :, :3].astype(np.float32), axis=-1)
        d_tw_cap = np.linalg.norm(of_cap - L["topwear"][:, :, :3].astype(np.float32), axis=-1)
        of_lum_cap = of_cap.mean(axis=-1)
        hw_clear_raw = (
            (L["handwear"][:, :, 3] > 60)
            & (st.orig[:, :, 3] > 120)
            & (~tw_front_m)
            & (
                ((d_tw_cap > 26.0) & ((d_hw_cap + 24.0) < d_tw_cap) & (d_hw_cap < 40.0))
                | ((of_lum_cap < 95.0) & (d_tw_cap > 13.0) & ((d_hw_cap + 8.0) < d_tw_cap) & (d_hw_cap < 22.0))
            )
        )
        # Keep ONLY `hw_clear_raw` pixels connected to substantial exposed `handwear` (never punch interior embroidery holes!)
        hw_clear_orig = np.zeros((H, W), dtype=bool)
        if np.any(hw_clear_raw):
            hw_ext_seed = (st.hw_front_mask & usz_cap) if (st.hw_front_mask is not None and np.any(st.hw_front_mask)) else np.zeros((H, W), dtype=bool)
            hw_ext_open = cv2.morphologyEx(hw_ext_seed.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
            n_he, he_lbl, he_st, _ = cv2.connectedComponentsWithStats(hw_ext_open.astype(np.uint8), connectivity=8)
            hw_main_ext = np.zeros((H, W), dtype=bool)
            for k in range(1, n_he):
                if int(he_st[k, cv2.CC_STAT_AREA]) >= 250:
                    hw_main_ext |= he_lbl == k
            # Close narrow interior creases inside a dark foreground sleeve before connectivity check so `上衣2`
            # never leaves Swiss-cheese islands stranded over a dark foreground sleeve owned by `腕`!
            hw_clear_cl = (
                cv2.morphologyEx(hw_clear_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
            ) & (L["handwear"][:, :, 3] > 60) & (~tw_front_m) & (d_hw_cap <= d_tw_cap + 4.0)
            union_ext = hw_main_ext | hw_clear_cl
            n_ue, ue_lbl, _, _ = cv2.connectedComponentsWithStats(union_ext.astype(np.uint8), connectivity=8)
            for k in range(1, n_ue):
                c_ue = ue_lbl == k
                if np.any(c_ue & hw_main_ext) and np.any(c_ue & hw_clear_cl):
                    hw_clear_orig |= c_ue & hw_clear_cl
            # Smooth out 1-2px sawtooth flecks so only real solid sleeve overhangs are trimmed cleanly
            hw_clear_orig = cv2.morphologyEx(hw_clear_orig.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
        # Protect `topwear`'s own crisp visible pixels so `hw_clear_orig` / `hw_lower_dil` NEVER bite 5px sawtooth notches
        # out of a vest/torso outer edge bordering a hanging sleeve!
        tw_owns_orig = (
            (L["topwear"][:, :, 3] > 140)
            & (st.orig[:, :, 3] > 120)
            & (~hw_clear_orig)
            & (d_tw_cap < 26.0)
            & (d_tw_cap <= d_hw_cap + 10.0)
        )
        tw_fg_rim = (
            (
                cv2.dilate((tw_front_m & usz_cap).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
            )
            & (L["topwear"][:, :, 3] >= 60)
            & (~L["merged_shoulder_skin_mask"])
            & (~hw_clear_orig)
        ) | (tw_owns_orig & usz_cap & (~L["merged_shoulder_skin_mask"]))
        # Also drop tiny noisy `hw_front` flecks inside `usz_cap` that punch Swiss-cheese bites into ruffles
        hw_usz = st.hw_front_mask & usz_cap if (st.hw_front_mask is not None and np.any(st.hw_front_mask)) else np.zeros((H, W), dtype=bool)
        if np.any(hw_usz):
            hw_usz_open = cv2.morphologyEx(hw_usz.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
            n_hu, hu_lbl, hu_st, _ = cv2.connectedComponentsWithStats(hw_usz_open.astype(np.uint8), connectivity=8)
            hw_usz_clean = np.zeros((H, W), dtype=bool)
            for k in range(1, n_hu):
                if int(hu_st[k, cv2.CC_STAT_AREA]) >= 250:
                    hw_usz_clean |= hu_lbl == k
            hw_usz_clean = (hw_usz_clean | hw_clear_orig) & (~tw_fg_rim)
        else:
            hw_usz_clean = hw_clear_orig & (~tw_fg_rim)
        if st.hw_front_mask is not None and np.any(st.hw_front_mask):
            hw_lower = st.hw_front_mask & (~usz_cap)
            hw_lower_dil = (
                cv2.dilate(hw_lower.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1) > 128
            ) & (~(tw_owns_orig & usz_cap))
            not_hw_front = ~(hw_lower_dil | hw_usz_clean | (hw_clear_orig & (~tw_owns_orig)))
        else:
            not_hw_front = ~(hw_clear_orig & (~tw_owns_orig))
        # Every pixel where `handwear` (`腕`) sits under or within 24px horizontal swing-reach of foreground `topwear`
        # inside `usz_cap` MUST be covered smoothly by `上衣2` so swinging sleeves NEVER pop in front of the vest waist!
        hw_swing_band = (
            cv2.dilate((L["handwear"][:, :, 3] > 20).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 13)), iterations=1) > 128
        )
        hw_under = ((L["handwear"][:, :, 3] > 10) | (hw_swing_band & tw_owns_orig)) & (~L["merged_shoulder_skin_mask"]) & not_hw_front
        need_cover = (
            ((sock_m if (sock_m is not None and int(sock_m.sum()) >= 80) else st.tw_sleeve_cap_mask) | (hw_under & (tw_front_m | tw_fg_rim)))
            & usz_cap
            & (L["topwear"][:, :, 3] >= 50)
            & not_hw_front
            & (~L["merged_shoulder_skin_mask"])
        )
        # Fill small internal alpha crevices & enclosed holes inside `need_cover` so dark sleeve sockets / bright vest highlights
        # NEVER punch cross-shaped cracks or holes through `上衣2`!
        need_cover_closed = (
            cv2.morphologyEx(need_cover.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 128
        )
        need_cover_closed = ndimage.binary_fill_holes(need_cover_closed) & (L["topwear"][:, :, 3] >= 50) & (~L["merged_shoulder_skin_mask"]) & not_hw_front & usz_cap
        dist_need = ndimage.distance_transform_edt(~need_cover_closed)
        # Full 1.0 over every `handwear`-occluded pixel + 10px motion margin; smooth 16px feather strictly into `上衣`!
        torso_fade = 1.0 - np.clip((dist_need - 10.0) / 16.0, 0.0, 1.0)
        torso_fade = torso_fade * torso_fade * (3.0 - 2.0 * torso_fade)
        torso_fade = np.where(need_cover_closed | (dist_need <= 10.0), 1.0, torso_fade)
        solid_sleeve = ((L["topwear"][:, :, 3] >= 120) | st.tw_sleeve_cap_mask | need_cover_closed) & (L["topwear"][:, :, 3] >= 50) & (~L["merged_shoulder_skin_mask"]) & not_hw_front & (dist_need <= 26.0)
        solid_sleeve = cv2.morphologyEx(solid_sleeve.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
        solid_sleeve = ndimage.binary_fill_holes(solid_sleeve) & (L["topwear"][:, :, 3] >= 50) & (~L["merged_shoulder_skin_mask"]) & not_hw_front
        # Smooth out any remaining 2-4px boundary sawtooth ticks along `solid_sleeve` while preserving `topwear`'s exact outer edge
        solid_sleeve = cv2.morphologyEx(solid_sleeve.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
        solid_sleeve = (cv2.morphologyEx(solid_sleeve.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128) & (L["topwear"][:, :, 3] >= 50) & (~L["merged_shoulder_skin_mask"]) & not_hw_front
        n_cs, cs_lbl, cs_st, _ = cv2.connectedComponentsWithStats(solid_sleeve.astype(np.uint8), connectivity=8)
        cap_clean = np.zeros((H, W), dtype=bool)
        for k in range(1, n_cs):
            comp = cs_lbl == k
            if int(cs_st[k, cv2.CC_STAT_AREA]) >= 350 and np.any(comp & need_cover_closed):
                cap_clean |= comp
        if int(cap_clean.sum()) >= 200:
            cuff_aa = cv2.GaussianBlur(cap_clean.astype(np.float32), (3, 3), 0.7)
            cuff_aa = np.where(cap_clean, np.maximum(cuff_aa, 0.98), cuff_aa * 0.45)
            cap_w = np.where(not_hw_front | need_cover_closed, np.where(need_cover_closed, 1.0, cuff_aa * torso_fade), 0.0)
            tw_over = L["topwear"].copy()
            tw_over[:, :, 3] = np.clip(L["topwear"][:, :, 3].astype(np.float32) * cap_w, 0, 255).astype(np.uint8)
            tw_over[tw_over[:, :, 3] < 8] = 0
            # Keep at most 2 substantial upper-shoulder caps (left & right), dropping stray satellite fragments
            n_ov, ov_lbl, ov_st, _ = cv2.connectedComponentsWithStats((tw_over[:, :, 3] > 10).astype(np.uint8), connectivity=8)
            ov_comps = sorted(
                [(int(ov_st[k, cv2.CC_STAT_AREA]), k) for k in range(1, n_ov) if int(ov_st[k, cv2.CC_STAT_AREA]) >= 350],
                reverse=True,
            )
            keep_ids = {k for _, k in ov_comps[:2]}
            for k in range(1, n_ov):
                if k not in keep_ids:
                    tw_over[ov_lbl == k] = 0
            L["topwear_over"] = tw_over
            print(f"  [arm_socket] built exact-cuff upper-sleeve cap `上衣2` ({opaque_count(tw_over, 20)}px) over continuous `腕`")


def build_arm_underlay(st: BuildState) -> None:
    """`腕2`: hidden parts of arms, sleeves, and props behind `下装` or `上衣`, kept intact under body layers."""
    L = st.layers
    H, W = L["handwear"].shape[:2]
    L["handwear_under"] = np.zeros((H, W, 4), dtype=np.uint8)
    has_skirt = opaque_count(L["real_bottom"], 25) >= 200
    has_top = opaque_count(L["topwear"], 25) >= 200
    if opaque_count(L["handwear"], 25) < 200 or (not has_skirt and not has_top):
        return
    hw = L["handwear_raw"].astype(np.float32)
    ob = L["objects_raw"].astype(np.float32)
    hw_a = hw[:, :, 3:4] / 255.0
    ob_a = ob[:, :, 3:4] / 255.0
    full_a = np.clip(ob_a + hw_a * (1.0 - ob_a), 0.0, 1.0)
    full_rgb = (ob[:, :, :3] * ob_a + hw[:, :, :3] * hw_a * (1.0 - ob_a)) / np.maximum(full_a, 1e-5)
    # Include sleeveless bare-shoulder transfers / merged props captured before topwear overlap carving.
    if st.handwear_pre_carve is not None:
        pc = st.handwear_pre_carve.astype(np.float32)
        pc_a = pc[:, :, 3:4] / 255.0
        use_pc = pc_a[:, :, 0] > np.maximum(full_a[:, :, 0], 0.15)
        full_rgb = np.where(use_pc[:, :, None], pc[:, :, :3], full_rgb)
        full_a = np.maximum(full_a, pc_a)
    body_occ = np.zeros((H, W), dtype=bool)
    if has_skirt:
        body_occ |= L["real_bottom"][:, :, 3] > 60
    if has_top:
        body_occ |= L["topwear"][:, :, 3] > 60
    hidden = body_occ & (full_a[:, :, 0] > 0.5) & (L["handwear"][:, :, 3] < 128)
    hidden = cv2.morphologyEx(hidden.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    if int(hidden.sum()) < 25:
        return
    # Keep only pieces belonging to the visible arm silhouette (connects through `full_a > 0.5` across any soft socket fade).
    arm_vis = L["handwear"][:, :, 3] >= 128
    n_raw, raw_lbl = cv2.connectedComponents((full_a[:, :, 0] > 0.5).astype(np.uint8), connectivity=8)
    arm_raw_ids = set(np.unique(raw_lbl[arm_vis])) - {0}
    in_arm_raw = np.isin(raw_lbl, list(arm_raw_ids)) if arm_raw_ids else np.zeros((H, W), dtype=bool)
    seed = (cv2.dilate(arm_vis.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0) | in_arm_raw
    n_lb, lbl = cv2.connectedComponents(hidden.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(hidden)
    for k in range(1, n_lb):
        comp = lbl == k
        if np.any(comp & seed) and int(comp.sum()) >= 25:
            keep |= comp
    if int(keep.sum()) < 25:
        return
    # Overlap under `腕` so zero hairline gap opens on swing; union body+arm BEFORE eroding outer silhouette so zero 1px trench forms at the seam!
    reach = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    rest_union = body_occ | (L["handwear"][:, :, 3] > 20)
    rest_closed = cv2.morphologyEx(rest_union.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    rest_covered = (cv2.erode(rest_closed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0) | (L["handwear"][:, :, 3] > 20)
    mask = reach & (full_a[:, :, 0] > 0.5) & rest_covered
    mask_cl = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    mask = mask | (mask_cl & (full_a[:, :, 0] > 0.45) & rest_covered)
    under = np.zeros((H, W, 4), dtype=np.uint8)
    under[:, :, :3] = np.clip(full_rgb, 0, 255).astype(np.uint8)
    under[:, :, 3] = np.where(mask, np.clip(full_a[:, :, 0] * 255.0, 0, 255), 0).astype(np.uint8)
    # Harmonize underlay tone per component to match visible `腕` RGB along the overlap band.
    n_um, um_lbl = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    for k in range(1, n_um):
        comp = um_lbl == k
        ov = comp & (L["handwear"][:, :, 3] > 180) & (full_a[:, :, 0] > 0.7)
        if int(ov.sum()) >= 25:
            delta = np.clip(
                np.median(L["handwear"][ov, :3].astype(np.float32), axis=0) - np.median(under[ov, :3].astype(np.float32), axis=0),
                -16.0,
                16.0,
            )
            under[comp, :3] = np.clip(under[comp, :3].astype(np.float32) + delta[None, :], 0, 255).astype(np.uint8)
    under = clean_fringe_bleed(under)
    L["handwear_under"] = under
    # Clean skirt/topwear cut-edge ink along the old carved rim without overwriting unoccluded visible `orig` details on `腕`.
    body_dil = cv2.dilate(body_occ.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    near_keep = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    arm_lum = L["handwear"][:, :, :3].astype(np.float32).mean(axis=-1)
    und_lum = under[:, :, :3].astype(np.float32).mean(axis=-1)
    dark_cut_rim = body_dil & ((und_lum - arm_lum) > 22.0) & (und_lum > 75.0)
    rim = (L["handwear"][:, :, 3] > 0) & mask & near_keep & (body_occ | (L["handwear"][:, :, 3] < 235) | dark_cut_rim)
    L["handwear"][rim, :3] = under[rim, :3]
    st.hygiene["arm_underlay_px"] = int(keep.sum())
    print(f"  [arm_underlay] `腕2` under body: {int(keep.sum())}px of arm/sleeve/prop hidden by `上衣`/`下装` kept for arm swing")


SR_LINE_PARTS = ("eyebrow", "eyelash")


def take_visible_from_orig(layer: np.ndarray, above: List[np.ndarray], orig: np.ndarray) -> np.ndarray:
    """Recolor the part of `layer` that is visible in the original (its solid core, not under `above`) with the
    original's pixels. Hidden parts keep the layer's own (inpainted) colors; the blend is soft at both boundaries."""
    if opaque_count(layer, 20) < 20:
        return layer
    a = layer[:, :, 3].astype(np.float32)
    w = np.clip((a - 120.0) / 110.0, 0.0, 1.0)
    for up in above:
        # Stay a few pixels clear of what covers it, so its outline in the original does not print onto this layer.
        cover = cv2.dilate(up[:, :, 3], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        w *= 1.0 - np.clip(cover.astype(np.float32) / 120.0, 0.0, 1.0)
    w *= np.clip(orig[:, :, 3].astype(np.float32) / 200.0, 0.0, 1.0)
    w = cv2.GaussianBlur(w, (0, 0), 0.8)[..., None]
    out = layer.copy()
    out[:, :, :3] = np.clip(layer[:, :, :3].astype(np.float32) * (1.0 - w) + orig[:, :, :3].astype(np.float32) * w, 0, 255).astype(np.uint8)
    return out


def drop_thin_under_front_hair(back_hair: np.ndarray, front_mask: np.ndarray, width: int = 11) -> np.ndarray:
    """Remove thin slivers of back hair that sit under the front hair.

    Where the front hair covers it, back hair is either solid fill (which the swinging front hair may reveal)
    or leftovers of the front hair's own outline copied in by the decomposition. Those leftovers are thin broken
    strokes; once the front hair swings out they show as a dark dashed line with white gaps. Back hair under the
    front hair keeps only what survives an opening as wide as `width`.
    """
    if not np.any(front_mask):
        return back_hair
    solid = back_hair[:, :, 3] > 40
    opened = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))) > 0
    under = cv2.erode(front_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    drop = solid & ~opened & under
    # Islands of back hair left inside the front hair's footprint after that are the same debris.
    keep = solid & ~drop
    n_lb, lbl, stats, _ = cv2.connectedComponentsWithStats((keep & under).astype(np.uint8), connectivity=8)
    for k in range(1, n_lb):
        if stats[k, cv2.CC_STAT_AREA] < 400:
            drop |= lbl == k
    if int(drop.sum()) < 50:
        return back_hair
    out = back_hair.copy()
    out[drop] = 0
    print(f"  [back_hair] dropped {int(drop.sum())}px of thin outline slivers hidden under the front hair")
    return out


def stage6_pack_psd_and_manifest(st: BuildState) -> Dict[str, object]:
    build_arm_underlay(st)
    L, W, H = st.layers, st.W, st.H
    hierarchy: List[nested_layers.Layer] = []
    clipped_names = {"左ハイライト", "右ハイライト", "左瞳", "右瞳", "上歯", "舌", "口腔底"}
    char_id = st.out_psd.stem

    out_scale = 2 if (st.seethrough_head_dir is not None and st.head_box is not None and W == 1024 and H == 1024) else 1
    out_W, out_H = W * out_scale, H * out_scale

    head_hr_map = {
        "前髪": "front hair",
        "左前髪": "front hair",
        "右前髪": "front hair",
        "左横髪": "front hair",
        "右横髪": "front hair",
        "頭飾": "headwear",
        "左頭飾": "headwear",
        "右頭飾": "headwear",
        "左眉": "eyebrow",
        "右眉": "eyebrow",
        "左上まつ毛": "eyelash",
        "左下まつ毛": "eyelash",
        "右上まつ毛": "eyelash",
        "右下まつ毛": "eyelash",
        "左瞳": "irides",
        "右瞳": "irides",
        "左耳": "ears",
        "右耳": "ears",
        "左耳飾": "earwear",
        "右耳飾": "earwear",
    }
    hr_cache: Dict[str, Optional[np.ndarray]] = {}

    def _get_hr_sub(src_name: str) -> Optional[np.ndarray]:
        if src_name in hr_cache:
            return hr_cache[src_name]
        if st.seethrough_head_dir is None or st.head_box is None or out_scale == 1:
            hr_cache[src_name] = None
            return None
        p = st.seethrough_head_dir / f"{src_name}.png"
        if not p.exists():
            hr_cache[src_name] = None
            return None
        hx0, hy0, hx1, hy1 = st.head_box
        tw, th = (hx1 - hx0) * out_scale, (hy1 - hy0) * out_scale
        # Thin line parts (brows, lashes) come from a decomposition of the super-resolved head when one is present
        # (`sr_lines/`, its own crop box); everything else stays on the regular head pass. 2026-12-01: SR sharpened
        # lines well but changed irises, the mouth and ornaments, so it is limited to these.
        sr_dir = st.seethrough_head_dir / "sr_lines"
        if src_name in SR_LINE_PARTS and (sr_dir / f"{src_name}.png").exists() and (sr_dir / "head_crop_meta.json").exists():
            sx0, sy0, sx1, sy1 = [int(v) for v in json.loads((sr_dir / "head_crop_meta.json").read_text("utf-8"))["box"]]
            canvas = Image.new("RGBA", (st.W * out_scale, st.H * out_scale))
            canvas.paste(Image.open(sr_dir / f"{src_name}.png").convert("RGBA").resize(((sx1 - sx0) * out_scale, (sy1 - sy0) * out_scale), Image.Resampling.LANCZOS), (sx0 * out_scale, sy0 * out_scale))
            sub = np.array(canvas.crop((hx0 * out_scale, hy0 * out_scale, hx1 * out_scale, hy1 * out_scale)), dtype=np.uint8)
            print(f"  [head_sr] {src_name}: using the super-resolved head decomposition", flush=True)
        else:
            sub = np.array(Image.open(p).convert("RGBA").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.uint8)
        sub = strip_corner_artifacts(sub, corner_margin=max(48, int(min(tw, th) * 0.08)), max_corner_area=800)
        sub = clean_fringe_bleed(sub, alpha_cut=10, core_alpha=225)
        hr_cache[src_name] = sub
        return sub

    def _prune_hair_geom_islands(arr: np.ndarray, max_island_area: int = 600) -> None:
        # Match PSD2Live AlphaEdgePreprocessor.geometryMask ([1,2,1] blur + hard=round(p95*0.45)) so faint hair-thin
        # flyaway tips never get sliced into floating 5-vert mesh dashes, then prune residual low-alpha dust.
        for _ in range(2):
            af = arr[:, :, 3].astype(np.int32)
            h = np.empty_like(af)
            h[:, 0] = (af[:, 0] * 3 + af[:, 1] + 2) // 4
            h[:, -1] = (af[:, -2] + af[:, -1] * 3 + 2) // 4
            h[:, 1:-1] = (af[:, :-2] + af[:, 1:-1] * 2 + af[:, 2:] + 2) // 4
            b = np.empty_like(af)
            b[0, :] = (h[0, :] * 3 + h[1, :] + 2) // 4
            b[-1, :] = (h[-2, :] + h[-1, :] * 3 + 2) // 4
            b[1:-1, :] = (h[:-2, :] + h[1:-1, :] * 2 + h[2:, :] + 2) // 4
            nz = b[b > 0]
            p95 = int(np.percentile(nz, 95)) if nz.size else 1
            hard = max(8, int(p95 * 0.45 + 0.5))
            gm = ((af >= 8) & ((af >= hard) | (b >= hard))).astype(np.uint8)
            n_hd, hd_lbl, hd_st, _ = cv2.connectedComponentsWithStats(gm, connectivity=8)
            if n_hd <= 2:
                break
            main_hd = 1 + int(np.argmax(hd_st[1:, cv2.CC_STAT_AREA]))
            drop_hd = np.zeros(arr.shape[:2], dtype=np.uint8)
            for kk in range(1, n_hd):
                if kk != main_hd and int(hd_st[kk, cv2.CC_STAT_AREA]) < max_island_area:
                    drop_hd[hd_lbl == kk] = 255
            if not np.any(drop_hd):
                break
            main_safe = (hd_lbl == main_hd)
            drop_hd = cv2.dilate(drop_hd, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            drop_hd[main_safe] = 0
            arr[drop_hd > 0] = 0
        # Bridge 1px diagonal-only (8-connected but 4-disconnected) corners in PSD2Live's geometryMask so
        # BinaryAlphaMask.contours() (4-connected edge tracer) never splits thin curved flyaways into detached islands!
        cross3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for _ in range(6):
            af = arr[:, :, 3].astype(np.int32)
            h = np.empty_like(af)
            h[:, 0] = (af[:, 0] * 3 + af[:, 1] + 2) // 4
            h[:, -1] = (af[:, -2] + af[:, -1] * 3 + 2) // 4
            h[:, 1:-1] = (af[:, :-2] + af[:, 1:-1] * 2 + af[:, 2:] + 2) // 4
            b = np.empty_like(af)
            b[0, :] = (h[0, :] * 3 + h[1, :] + 2) // 4
            b[-1, :] = (h[-2, :] + h[-1, :] * 3 + 2) // 4
            b[1:-1, :] = (h[:-2, :] + h[1:-1, :] * 2 + h[2:, :] + 2) // 4
            nz = b[b > 0]
            p95 = int(np.percentile(nz, 95)) if nz.size else 1
            hard = max(8, int(p95 * 0.45 + 0.5))
            gm = ((af >= 8) & ((af >= hard) | (b >= hard))).astype(np.uint8)
            n4, lbl4, st4, _ = cv2.connectedComponentsWithStats(gm, connectivity=4)
            if n4 <= 2:
                break
            main4 = (lbl4 == (1 + int(np.argmax(st4[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)
            sec4 = ((lbl4 > 0) & (main4 == 0)).astype(np.uint8)
            bridge = (cv2.dilate(main4, cross3) > 0) & (cv2.dilate(sec4, cross3) > 0) & (gm == 0)
            if not np.any(bridge):
                break
            need_rgb = bridge & (arr[:, :, 3] == 0)
            if np.any(need_rgb):
                _, nearest_i = ndimage.distance_transform_edt(gm == 0, return_indices=True)
                arr[need_rgb, :3] = arr[nearest_i[0][need_rgb], nearest_i[1][need_rgb], :3]
            arr[bridge, 3] = np.maximum(arr[bridge, 3], min(255, hard + 10))
        for th_hd, pad_hd in ((24, 5), (3, 0)):
            n_hd, hd_lbl, hd_st, _ = cv2.connectedComponentsWithStats((arr[:, :, 3] > th_hd).astype(np.uint8), connectivity=8)
            if n_hd > 2:
                main_hd = 1 + int(np.argmax(hd_st[1:, cv2.CC_STAT_AREA]))
                drop_hd = np.zeros(arr.shape[:2], dtype=np.uint8)
                for kk in range(1, n_hd):
                    if kk != main_hd and int(hd_st[kk, cv2.CC_STAT_AREA]) < max_island_area:
                        drop_hd[hd_lbl == kk] = 255
                if np.any(drop_hd):
                    if pad_hd > 0:
                        main_safe = (hd_lbl == main_hd)
                        drop_hd = cv2.dilate(drop_hd, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_hd * 2 + 1, pad_hd * 2 + 1)))
                        drop_hd[main_safe] = 0
                    arr[drop_hd > 0] = 0

    def pack_rgba_2048(name: str, arr: np.ndarray) -> np.ndarray:
        if out_scale == 1:
            return arr.copy()
        if name in ("上唇", "下唇", "口腔", "口腔底", "閉口"):
            # Avoid PIL LANCZOS negative ringing lobes on sharp straight-alpha lip cuts (which create cyan/white fringes on un-premultiplication).
            a_src = arr[:, :, 3]
            rgb_bled = arr[:, :, :3].copy()
            opaque_m = a_src >= 16
            if np.any(opaque_m) and not np.all(opaque_m):
                _, nearest = ndimage.distance_transform_edt(~opaque_m, return_indices=True)
                rgb_bled = rgb_bled[nearest[0], nearest[1]]
            rgb_up = cv2.resize(rgb_bled, (out_W, out_H), interpolation=cv2.INTER_CUBIC)
            a_up = cv2.resize(a_src, (out_W, out_H), interpolation=cv2.INTER_LINEAR)
            up = np.empty((out_H, out_W, 4), dtype=np.uint8)
            up[:, :, :3] = np.clip(rgb_up, 0, 255).astype(np.uint8)
            up[:, :, 3] = np.where(a_up < 4, 0, a_up).astype(np.uint8)
            return up
        up = np.array(Image.fromarray(arr).resize((out_W, out_H), Image.Resampling.LANCZOS), dtype=np.uint8)
        src_name = head_hr_map.get(name)
        if src_name is not None and st.head_box is not None:
            hr_sub = _get_hr_sub(src_name)
            if hr_sub is not None:
                hx0, hy0, hx1, hy1 = st.head_box
                rx0, ry0, rx1, ry1 = hx0 * out_scale, hy0 * out_scale, hx1 * out_scale, hy1 * out_scale
                roi = up[ry0:ry1, rx0:rx1]
                base_a = roi[:, :, 3].astype(np.float32)
                hr_a = hr_sub[:, :, 3].astype(np.float32)
                # For fine facial strokes (`eyebrow` & `eyelash`), use native 2.13x `hr_sub` RGB+alpha DIRECTLY
                # gated by a smooth dilated spatial selector from the 1024px part split — eliminates 1024->2048
                # 2x2 pixel staircasing while cleanly preserving left/right & upper/lower separation!
                if src_name in ("eyebrow", "eyelash") and np.any((base_a > 12.0) & (hr_a > 12.0)):
                    is_brow = src_name == "eyebrow"
                    is_lower_lash = "下" in name
                    # Soft spatial selector around this eye's sub-part (wider for isolated brow, tighter for upper/lower lash split)
                    dil_k = 13 if is_brow else 5
                    sel_bin = (base_a > 16.0).astype(np.uint8) * 255
                    sel_dil = cv2.dilate(sel_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)), iterations=1)
                    sel_w = cv2.GaussianBlur(sel_dil.astype(np.float32) / 255.0, (0, 0), 2.2 if is_brow else 1.2)
                    # Native 2.13x RGB with gentle edge-preserving unsharp crispness for clean 2K illustration strokes
                    hr_f = hr_sub[:, :, :3].astype(np.float32)
                    hr_blur = cv2.GaussianBlur(hr_f, (0, 0), 1.0)
                    hr_sharp = np.clip(hr_f + (hr_f - hr_blur) * (0.60 if is_brow else 0.50), 0.0, 255.0)
                    # Native 2.13x alpha with smooth skin-halo attenuation at 2048px (no 1024px jagged blocks!)
                    face_s = L["face"][:, :, 3] > 200
                    skin_rgb = np.median(L["face"][face_s, :3].astype(np.float32), axis=0) if np.any(face_s) else np.array([232.0, 220.0, 210.0], dtype=np.float32)
                    skin_lum = float(skin_rgb.mean())
                    hr_lum = hr_f.mean(axis=-1)
                    d_skin = np.linalg.norm(hr_f - skin_rgb[None, None, :], axis=-1)
                    a_native = hr_a * sel_w
                    if is_brow:
                        pale = (a_native > 0.0) & (a_native < 220.0) & (hr_lum > skin_lum * 0.80) & (d_skin < 36.0)
                        tp = np.clip((hr_lum - skin_lum * 0.76) / max(skin_lum * 0.18, 10.0), 0.0, 1.0)
                        a_native = np.where(pale, a_native * (1.0 - 0.85 * tp), a_native)
                        sh_n, sw_n = a_native.shape
                        a_ss = cv2.resize(a_native, (sw_n * 2, sh_n * 2), interpolation=cv2.INTER_CUBIC)
                        a_ss = cv2.GaussianBlur(a_ss, (5, 5), 0.85)
                        a_native = cv2.resize(a_ss, (sw_n, sh_n), interpolation=cv2.INTER_AREA)
                        roi_new = np.zeros_like(roi)
                        roi_new[:, :, :3] = hr_sharp.astype(np.uint8)
                        roi_new[:, :, 3] = np.clip(a_native, 0, 255).astype(np.uint8)
                        roi_new[roi_new[:, :, 3] < 7] = 0
                        dark_m = (roi_new[:, :, 3] > 80) & (hr_lum < skin_lum * 0.74)
                        if np.any(dark_m):
                            _, nidx = ndimage.distance_transform_edt(~dark_m, return_indices=True)
                            dark_rgb = hr_sharp[nidx[0], nidx[1]]
                            rim_m = (roi_new[:, :, 3] > 6) & (~dark_m)
                            for c in range(3):
                                roi_new[:, :, c] = np.where(rim_m, np.clip(hr_sharp[:, :, c] * 0.35 + dark_rgb[:, :, c] * 0.65, 0, 255), roi_new[:, :, c]).astype(np.uint8)
                        roi_new = clean_fringe_bleed(roi_new, alpha_cut=7, core_alpha=200)
                        roi[:] = roi_new
                        up[ry0:ry1, rx0:rx1] = roi
                        return up

                    # Eyelashes at native 2048px: strip reddish-pink eyeshadow & blurry VAE alpha haze,
                    # restore crisp 2048px dark lash ink from original art (eyeshadow was already transferred to `face`).
                    o2k_roi = _orig_2k(lines=False)[ry0:ry1, rx0:rx1]
                    o2k_f = o2k_roi[:, :, :3].astype(np.float32)
                    o2k_lum = o2k_f.mean(axis=-1)
                    o2k_rb = o2k_f[:, :, 0] - o2k_f[:, :, 2]
                    fh_2k = cv2.resize(L["front_hair"][:, :, 3], (out_W, out_H), interpolation=cv2.INTER_LINEAR)[ry0:ry1, rx0:rx1]
                    vis_m = (fh_2k < 25) & (o2k_roi[:, :, 3] > 200)
                    vis_w = cv2.GaussianBlur(vis_m.astype(np.float32), (3, 3), 0.7)

                    # Sample authentic neutral dark lash ink from the darkest opaque pixels of the full eye lash map
                    full_dark = (hr_a > 90.0) & (hr_lum < min(90.0, skin_lum * 0.42))
                    if int(full_dark.sum()) >= 20:
                        ink_rgb = np.percentile(hr_f[full_dark], 22, axis=0)
                    else:
                        ink_rgb = np.array([26.0, 20.0, 22.0], dtype=np.float32)
                    ink_rgb[0] = min(float(ink_rgb[0]), float(ink_rgb[2]) + 14.0)
                    ink_rgb = np.clip(ink_rgb, 6.0, 62.0)
                    ink_lum = float(ink_rgb.mean())

                    hr_rb = hr_f[:, :, 0] - hr_f[:, :, 2]
                    eff_lum = vis_w * o2k_lum + (1.0 - vis_w) * hr_lum
                    eff_rb = np.maximum(hr_rb, vis_w * o2k_rb)
                    rb_cut = 20.0 if is_lower_lash else 22.0
                    lum_cut = 48.0 if is_lower_lash else 54.0
                    shadow_w = np.clip((eff_rb - rb_cut) / 18.0, 0.0, 1.0) * np.clip((eff_lum - lum_cut) / 24.0, 0.0, 1.0)
                    a_native = a_native * (1.0 - shadow_w * (0.90 if is_lower_lash else 0.85))

                    if is_lower_lash:
                        bcut = min(132.0, skin_lum * 0.60)
                        tb = np.clip((eff_lum - bcut * 0.84) / max(skin_lum * 0.18, 10.0), 0.0, 1.0)
                        a_native = np.where(eff_lum > bcut * 0.86, a_native * (1.0 - 0.94 * (tb ** 0.72)), a_native)
                        a_native = np.minimum(a_native, np.clip(cv2.GaussianBlur((base_a > 12.0).astype(np.float32), (0, 0), 1.3) * 285.0, 0.0, 255.0))
                    else:
                        bcut = min(132.0, skin_lum * 0.60)
                        tp = np.clip((eff_lum - bcut * 0.86) / max(skin_lum * 0.18, 10.0), 0.0, 1.0)
                        pale_u = (eff_lum > bcut) & ((d_skin < 72.0) | (eff_lum > skin_lum * 0.76))
                        a_native = np.where(pale_u, a_native * (1.0 - 0.96 * (tp ** 0.70)), a_native)
                        a_native = np.minimum(a_native, np.clip(cv2.GaussianBlur((base_a > 12.0).astype(np.float32), (0, 0), 1.3) * 285.0, 0.0, 255.0))

                    # Crisp studio alpha: on hair-unoccluded pixels use pure 2048px original-art ink unmixing
                    # (never let See-through's bloated `occ_a` thicken or clump the artist's tapered lash tips!).
                    hi_cut = 152.0 if not is_lower_lash else 138.0
                    occ_a = (np.clip((a_native - 24.0) / max(hi_cut - 24.0, 35.0), 0.0, 1.0) ** 0.72) * 255.0
                    local_bg = max(skin_lum * 0.92, 190.0)
                    contrast = max(45.0, local_bg - ink_lum)
                    d_dark = np.clip(local_bg - o2k_lum, 0.0, None)
                    dark_bias = 30.0 if is_lower_lash else 38.0
                    unmix_a = np.clip((d_dark - dark_bias) / max(contrast * (0.50 if is_lower_lash else 0.56), 24.0), 0.0, 1.0) * 255.0
                    unmix_a = unmix_a * (1.0 - shadow_w * 0.92)
                    # Gate strictly by crease-stripped 1024px lash mask (`base_a`) so double-eyelid crease never leaks back in
                    supp = cv2.GaussianBlur(((a_native > 18.0) & (base_a > 24.0)).astype(np.float32), (3, 3), 0.65)
                    unmix_a = unmix_a * np.clip(supp * 1.45, 0.0, 1.0)
                    a_crisp = vis_w * unmix_a + (1.0 - vis_w) * occ_a
                    if is_lower_lash:
                        # Gently bridge 1-2px gaps along delicate lower lash line so it never fragments into isolated dots
                        a_crisp = cv2.morphologyEx(a_crisp, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
                    # Smooth 2x supersampled AA preserves razor-sharp wing taper without clumping or stairstepping
                    sh_n, sw_n = a_crisp.shape
                    a_ss = cv2.resize(a_crisp, (sw_n * 2, sh_n * 2), interpolation=cv2.INTER_CUBIC)
                    a_ss = cv2.GaussianBlur(a_ss, (3, 3), 0.60)
                    a_crisp = cv2.resize(a_ss, (sw_n, sh_n), interpolation=cv2.INTER_AREA)
                    # Tighten translucent VAE alpha fringe on muted/painterly lashes at 2048px while keeping smooth AA edges
                    if not is_lower_lash:
                        m_u = a_crisp > 15.0
                        if int(m_u.sum()) >= 20 and float(((a_crisp[m_u] > 15.0) & (a_crisp[m_u] < 200.0)).mean()) > 0.36:
                            t_s = np.clip((a_crisp - 26.0) / 158.0, 0.0, 1.0)
                            a_crisp = 0.25 * a_crisp + 0.75 * (t_s * t_s * (3.0 - 2.0 * t_s)) * 255.0
                    else:
                        m_lo = a_crisp > 15.0
                        if int(m_lo.sum()) >= 20:
                            p85_lo = float(np.percentile(a_crisp[m_lo], 85))
                            if 55.0 <= p85_lo < 200.0:
                                a_crisp = np.clip(a_crisp * min(1.85, 208.0 / p85_lo), 0.0, 255.0)

                    # Purify lash RGB toward crisp dark neutral ink (zero pink-red bleed!)
                    src_rgb = vis_w[:, :, None] * o2k_f + (1.0 - vis_w[:, :, None]) * hr_sharp
                    src_clean = src_rgb.copy()
                    max_r = src_clean[:, :, 2] + (12.0 if is_lower_lash else 16.0)
                    excess_r = np.clip(src_clean[:, :, 0] - max_r, 0.0, None)
                    src_clean[:, :, 0] -= excess_r * 0.90
                    src_clean[:, :, 1] -= excess_r * 0.25
                    core_w = np.clip((a_crisp - 165.0) / 85.0, 0.0, 1.0)
                    too_light = np.clip((src_clean.mean(axis=-1) - (ink_lum + 32.0)) / 42.0, 0.0, 1.0)
                    ink_mix = np.clip((1.0 - core_w * 0.50) + too_light * 0.70, 0.0, 1.0)
                    rgb_new = src_clean * (1.0 - ink_mix[:, :, None]) + ink_rgb[None, None, :] * ink_mix[:, :, None]

                    # On upper eyelashes, fit a robust IRLS quadratic upper-eyelid arch at native 2048px
                    # and prune localized hair-tip lumps protruding sharply above the smooth lash contour.
                    if not is_lower_lash:
                        m_arch = (a_crisp > 80.0).astype(np.uint8)
                        if int(m_arch.sum()) >= 120:
                            sh_l, sw_l = m_arch.shape
                            top_y = np.full(sw_l, sh_l, dtype=np.float32)
                            has_col = np.zeros(sw_l, dtype=bool)
                            for xx in range(sw_l):
                                ys_c = np.where(m_arch[:, xx] > 0)[0]
                                if len(ys_c):
                                    top_y[xx] = float(ys_c.min())
                                    has_col[xx] = True
                            valid_xs = np.where(has_col)[0]
                            if len(valid_xs) >= 24:
                                xs_f = valid_xs.astype(np.float32)
                                ys_f = top_y[valid_xs]
                                w_fit = np.ones_like(xs_f)
                                arch_fn = None
                                for _ in range(4):
                                    arch_fn = np.poly1d(np.polyfit(xs_f, ys_f, deg=2, w=w_fit))
                                    res = ys_f - arch_fn(xs_f)  # negative => sticks UP above smooth arch
                                    w_fit = np.where(res < -2.0, 0.04, 1.0)
                                if arch_fn is not None:
                                    for xx in valid_xs:
                                        arch_y = float(arch_fn(float(xx)))
                                        cut_y = int(np.floor(arch_y - 1.4))
                                        if cut_y > 0 and top_y[xx] < cut_y:
                                            a_crisp[: max(0, cut_y - 1), xx] = 0.0
                                            if cut_y - 1 >= 0:
                                                a_crisp[cut_y - 1, xx] *= 0.30
                                            if cut_y < sh_l:
                                                a_crisp[cut_y, xx] *= 0.70
                    roi_new = np.zeros_like(roi)
                    roi_new[:, :, :3] = np.clip(rgb_new, 0, 255).astype(np.uint8)
                    roi_new[:, :, 3] = np.clip(a_crisp, 0, 255).astype(np.uint8)
                    roi_new[roi_new[:, :, 3] < 14] = 0
                    # Prune tiny detached dust dots along lower/upper lash rim
                    m_cc = (roi_new[:, :, 3] > 14).astype(np.uint8)
                    n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(m_cc, connectivity=8)
                    if n_cc > 2:
                        min_cc = 20 if is_lower_lash else 28
                        for k_cc in range(1, n_cc):
                            if int(st_cc[k_cc, cv2.CC_STAT_AREA]) < min_cc:
                                roi_new[lbl_cc == k_cc] = 0
                    roi_new = clean_fringe_bleed(roi_new, alpha_cut=10, core_alpha=205)
                    roi[:] = roi_new
                    up[ry0:ry1, rx0:rx1] = roi
                    return up
                valid = (base_a > 6.0) & (hr_a > 10.0)
                # Do NOT inject raw See-through VAE high-frequency noise into purified eyebrows (causes rough streaks!)
                if src_name != "eyebrow" and np.any(valid):
                    base_f = roi[:, :, :3].astype(np.float32)
                    hr_f = hr_sub[:, :, :3].astype(np.float32)
                    base_low = cv2.GaussianBlur(base_f, (0, 0), 3.2)
                    hr_low = cv2.GaussianBlur(hr_f, (0, 0), 3.2)
                    hr_hi = hr_f - hr_low
                    w_hi = np.clip(hr_a / 110.0, 0.0, 1.0) * np.clip(base_a / 40.0, 0.0, 1.0)
                    fused = np.clip(base_low + hr_hi + (base_f - base_low) * 0.15, 0.0, 255.0)
                    for c in range(3):
                        roi[:, :, c] = np.clip(base_f[:, :, c] * (1.0 - w_hi) + fused[:, :, c] * w_hi, 0.0, 255.0).astype(np.uint8)
                    if src_name in ("eyelash", "eyebrow", "earwear", "irides", "front hair", "headwear"):
                        a_tight = np.minimum(base_a, np.clip(hr_a * 1.08, 0.0, 255.0))
                        collar = (base_a > 0.0) & (base_a < 245.0) & (hr_a > 10.0)
                        roi[:, :, 3] = np.where(collar, np.clip(base_a * 0.45 + a_tight * 0.55, 0.0, 255.0), base_a).astype(np.uint8)
                        roi[roi[:, :, 3] < 6] = 0
                if src_name == "front hair" and st.fg_hair_promoted_mask is not None and np.any(st.fg_hair_promoted_mask):
                    hr_bh = _get_hr_sub("back hair")
                    if hr_bh is not None:
                        pm_2k = cv2.resize(st.fg_hair_promoted_mask.astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR)[ry0:ry1, rx0:rx1] > 64
                        bh_a = hr_bh[:, :, 3].astype(np.float32)
                        p_valid = pm_2k & (base_a > 10.0) & (hr_a < 18.0) & (bh_a > 15.0)
                        if np.any(p_valid):
                            base_f2 = roi[:, :, :3].astype(np.float32)
                            bh_f2 = hr_bh[:, :, :3].astype(np.float32)
                            base_low2 = cv2.GaussianBlur(base_f2, (0, 0), 3.2)
                            bh_low2 = cv2.GaussianBlur(bh_f2, (0, 0), 3.2)
                            bh_hi2 = bh_f2 - bh_low2
                            w_bh = np.where(p_valid, np.clip(bh_a / 110.0, 0.0, 1.0) * np.clip(base_a / 40.0, 0.0, 1.0), 0.0)
                            fused2 = np.clip(base_low2 + bh_hi2 + (base_f2 - base_low2) * 0.15, 0.0, 255.0)
                            for c in range(3):
                                roi[:, :, c] = np.clip(base_f2[:, :, c] * (1.0 - w_bh) + fused2[:, :, c] * w_bh, 0.0, 255.0).astype(np.uint8)
                up[ry0:ry1, rx0:rx1] = roi
        # 2048px high-fidelity iris catchlight & pupil restoration on unoccluded iris core
        if src_name == "irides":
            o2k = _orig_2k(lines=False)
            fh_2k = cv2.resize(L["front_hair"][:, :, 3], (out_W, out_H), interpolation=cv2.INTER_LINEAR)
            lu_2k = cv2.resize(np.maximum(L["lash_u_L"][:, :, 3], L["lash_u_R"][:, :, 3]), (out_W, out_H), interpolation=cv2.INTER_LINEAR)
            vis_i = (up[:, :, 3] > 140) & (fh_2k < 18) & (lu_2k < 35) & (o2k[:, :, 3] > 200)
            if np.any(vis_i):
                wi = cv2.GaussianBlur(vis_i.astype(np.float32), (5, 5), 1.0) * (up[:, :, 3].astype(np.float32) / 255.0) * 0.90
                up[:, :, :3] = np.clip(up[:, :, :3].astype(np.float32) * (1.0 - wi[:, :, None]) + o2k[:, :, :3].astype(np.float32) * wi[:, :, None], 0, 255).astype(np.uint8)
        # 2048px authentic eye-socket fidelity on `顔`: restore crisp double-eyelid creases (`二重線`),
        # warm under-eye depth & beauty moles strictly OUTSIDE the sclera cavity (keeping closed-eye skin silky clean!)
        if name == "顔":
            o2k = _orig_2k(lines=False)
            scl_2k = cv2.resize(_union_alpha([L["white_L"], L["white_R"]], 20).astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 64
            if np.any(scl_2k):
                lash_2k = cv2.resize(_union_alpha([L["lash_u_L"], L["lash_u_R"], L["lash_d_L"], L["lash_d_R"]], 18).astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 64
                brow_2k = cv2.resize(_union_alpha([L["brow_L"], L["brow_R"]], 16).astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 64
                fh_2k = cv2.resize(L["front_hair"][:, :, 3], (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 20
                k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 51))
                k_scl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 11))
                k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                k_lash = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                # Extra downward pad below sclera (14px) so lower-lid reddish eyeshadow never reads as a second closed eyelid during smile-blink,
                # while keeping the upper double-eyelid crease (`二重線`) and lower-cheek beauty moles 100% crisp!
                k_down = np.zeros((29, 15), dtype=np.uint8)
                k_down[14:, :] = 1
                scl_down = cv2.dilate(scl_2k.astype(np.uint8) * 255, k_down) > 128
                ring_m = (cv2.dilate(scl_2k.astype(np.uint8) * 255, k_ring) > 128) & (up[:, :, 3] > 180) & (o2k[:, :, 3] > 200)
                excl_m = (
                    (cv2.dilate(scl_2k.astype(np.uint8) * 255, k_scl) > 128)
                    | scl_down
                    | (cv2.dilate(lash_2k.astype(np.uint8) * 255, k_lash) > 128)
                    | (cv2.dilate(brow_2k.astype(np.uint8) * 255, k_occ) > 128)
                    | (cv2.dilate(fh_2k.astype(np.uint8) * 255, k_occ) > 128)
                )
                # Never copy jet-black trimmed eyelash-spike tips from `o2k` back onto exposed upper-eyelid skin
                # within 16px of `lash_2k` (preserves softer double-eyelid creases `二重線` & lower-cheek beauty moles!).
                face_med_lum = float(np.median(up[up[:, :, 3] > 200, :3].mean(axis=-1))) if np.any(up[:, :, 3] > 200) else 220.0
                up_lum_2k = up[:, :, :3].astype(np.float32).mean(axis=-1)
                o2k_lum_2k = o2k[:, :, :3].astype(np.float32).mean(axis=-1)
                k_up_scl = np.zeros((69, 27), dtype=np.uint8)
                k_up_scl[34:, :] = 1
                scl_up_band = cv2.dilate(scl_2k.astype(np.uint8) * 255, k_up_scl) > 128
                near_lash_16 = (cv2.dilate(lash_2k.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 128) | scl_up_band
                o2k_lash_remnant = near_lash_16 & ((o2k_lum_2k < face_med_lum - 46.0) | (o2k_lum_2k < up_lum_2k - 36.0))
                o2k_lash_remnant = cv2.dilate(o2k_lash_remnant.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
                excl_m |= o2k_lash_remnant
                eye_skin_m = ring_m & (~excl_m)
                if np.any(eye_skin_m):
                    we = cv2.GaussianBlur(eye_skin_m.astype(np.float32), (7, 7), 1.6) * (~((cv2.dilate(scl_2k.astype(np.uint8) * 255, k_scl) > 128) | scl_down | o2k_lash_remnant)).astype(np.float32) * 0.88
                    up[:, :, :3] = np.clip(up[:, :, :3].astype(np.float32) * (1.0 - we[:, :, None]) + o2k[:, :, :3].astype(np.float32) * we[:, :, None], 0, 255).astype(np.uint8)
            # Native 2048px lower-jawline contour fusion from `out_head/face.png` (raw un-smeared alpha + crisp o2k solid core / smooth hr_fc AA):
            # eliminates 1024->2048 chin notches AND diagonal jawline comb ticks without outward dilation!
            if st.seethrough_head_dir is not None and st.head_box is not None and (st.seethrough_head_dir / "face.png").exists():
                hx0, hy0, hx1, hy1 = st.head_box
                rx0, ry0, rx1, ry1 = hx0 * out_scale, hy0 * out_scale, hx1 * out_scale, hy1 * out_scale
                hr_fc_raw = np.array(
                    Image.open(st.seethrough_head_dir / "face.png").convert("RGBA").resize((rx1 - rx0, ry1 - ry0), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                hr_fc_raw = strip_corner_artifacts(hr_fc_raw, corner_margin=max(48, int(min(rx1 - rx0, ry1 - ry0) * 0.08)), max_corner_area=800)
                hr_full = np.zeros((out_H, out_W, 4), dtype=np.uint8)
                hr_full[ry0:ry1, rx0:rx1] = hr_fc_raw
                n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats((hr_full[:, :, 3] > 20).astype(np.uint8), connectivity=8)
                if n_cc > 1:
                    best_k = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
                    hr_main = cv2.dilate((cc_lbl == best_k).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
                    hr_a_clean = np.where(hr_main, hr_full[:, :, 3], 0).astype(np.float32)
                else:
                    hr_a_clean = hr_full[:, :, 3].astype(np.float32)
                ys_hr, _ = np.where(hr_a_clean > 180.0)
                if len(ys_hr) > 100:
                    fy0_h, fy1_h = int(ys_hr.min()), int(ys_hr.max())
                    fh_h = max(1, fy1_h - fy0_h)
                    yy_h = np.arange(out_H, dtype=np.float32)[:, None]
                    jaw_y = np.clip((yy_h - (fy0_h + 0.50 * fh_h)) / max(16.0, 0.08 * fh_h), 0.0, 1.0)
                    occ_1k = (
                        _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 35)
                        | (L["topwear"][:, :, 3] > 35)
                        | (L["neckwear"][:, :, 3] > 35)
                        | (L["ears"][:, :, 3] > 35)
                        | (L["earwear"][:, :, 3] > 35)
                    )
                    occ_2k = cv2.resize(occ_1k.astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 48
                    if opaque_count(L["mouth_raw"]) > 10:
                        m_2k = cv2.resize((L["mouth_raw"][:, :, 3] > 16).astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 48
                        occ_2k |= cv2.dilate(m_2k.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 128
                    occ_soft = cv2.GaussianBlur(occ_2k.astype(np.float32), (9, 9), 2.0)
                    inner_hr = cv2.erode((hr_a_clean > 200.0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 128
                    outer_lim = cv2.dilate(((up[:, :, 3] > 8) | (hr_a_clean > 8.0)).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 128
                    rim_m = outer_lim & (~inner_hr)
                    rim_w = cv2.GaussianBlur(rim_m.astype(np.float32), (9, 9), 2.0) * jaw_y * np.clip(1.0 - occ_soft * 1.4, 0.0, 1.0)
                    new_a = up[:, :, 3].astype(np.float32) * (1.0 - rim_w) + hr_a_clean * rim_w
                    w_solid = np.clip((hr_a_clean - 190.0) / 50.0, 0.0, 1.0)
                    rim_rgb = o2k[:, :, :3].astype(np.float32) * w_solid[:, :, None] + hr_full[:, :, :3].astype(np.float32) * (1.0 - w_solid[:, :, None])
                    new_rgb = up[:, :, :3].astype(np.float32) * (1.0 - rim_w[:, :, None]) + rim_rgb * rim_w[:, :, None]
                    up[:, :, :3] = np.clip(new_rgb, 0, 255).astype(np.uint8)
                    up[:, :, 3] = np.clip(new_a, 0, 255).astype(np.uint8)
                    up[up[:, :, 3] < 4] = 0
        if name in ("後髪", "後髪左束", "後髪右束"):
            # Restore native 2048px crisp alpha & RGB on thin exterior hair flyaway arcs softened by 1024px See-through
            # resampling (which otherwise dip below PSD2Live's alpha>=115 contour threshold and split into gaps/dashes).
            # Restricted strictly to exterior background-adjacent pixels (`near_orig_bg & ~fg_occ_2k`) so foreground
            # silhouettes and internal left/right back-hair feathering seams remain 100% untouched.
            o2k_bh = _orig_2k(lines=False)
            fg_occ_1k = np.zeros((H, W), dtype=bool)
            for fk, fl in L.items():
                if fk != "back_hair" and isinstance(fl, np.ndarray) and fl.shape == (H, W, 4):
                    fg_occ_1k |= fl[:, :, 3] > 20
            fg_occ_2k = cv2.resize(fg_occ_1k.astype(np.uint8) * 255, (out_W, out_H), interpolation=cv2.INTER_LINEAR) > 48
            fg_occ_2k = cv2.dilate(fg_occ_2k.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
            near_orig_bg = cv2.dilate((o2k_bh[:, :, 3] < 16).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 128
            near_layer = cv2.dilate((up[:, :, 3] >= 12).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 128
            boost_m = near_layer & near_orig_bg & (~fg_occ_2k) & (o2k_bh[:, :, 3] > up[:, :, 3]) & (o2k_bh[:, :, 3] >= 40)
            if np.any(boost_m):
                oa = o2k_bh[:, :, 3].astype(np.float32)
                fa = up[:, :, 3].astype(np.float32)
                wb = np.where(boost_m, np.clip((oa - fa) / np.maximum(oa, 1.0), 0.0, 1.0), 0.0)
                up[:, :, :3] = np.clip(up[:, :, :3].astype(np.float32) * (1.0 - wb[:, :, None]) + o2k_bh[:, :, :3].astype(np.float32) * wb[:, :, None], 0, 255).astype(np.uint8)
                up[:, :, 3] = np.where(boost_m, o2k_bh[:, :, 3], up[:, :, 3])
        if name in ("前髪", "後髪", "後髪左束", "後髪右束"):
            _prune_hair_geom_islands(up, 400 if name == "前髪" else 600)
        return up

    orig_2k_cache: Dict[bool, np.ndarray] = {}

    def _orig_2k(lines: bool = False) -> np.ndarray:
        """The original at output size; with `lines`, the head area comes from the super-resolved head when present."""
        if lines not in orig_2k_cache:
            o2k = np.array(Image.fromarray(st.orig).resize((out_W, out_H), Image.Resampling.LANCZOS), dtype=np.uint8)
            sr_dir = st.seethrough_head_dir / "sr_lines" if st.seethrough_head_dir is not None else None
            if lines and sr_dir is not None and (sr_dir / "head_sr.png").exists() and (sr_dir / "head_crop_meta.json").exists():
                sx0, sy0, sx1, sy1 = [int(v) * out_scale for v in json.loads((sr_dir / "head_crop_meta.json").read_text("utf-8"))["box"]]
                o2k[sy0:sy1, sx0:sx1, :3] = np.array(Image.open(sr_dir / "head_sr.png").convert("RGB").resize((sx1 - sx0, sy1 - sy0), Image.Resampling.LANCZOS), dtype=np.uint8)
            orig_2k_cache[lines] = o2k
        return orig_2k_cache[lines]

    def pack_layer(name: str, arr: np.ndarray) -> nested_layers.Image:
        return rgba_to_psd_layer(name, pack_rgba_2048(name, arr))

    front_ew_layers: List[nested_layers.Layer] = []
    back_ew_layers: List[nested_layers.Layer] = []
    for ew_name, ew_arr in (("左耳飾", L["earwear_L"]), ("右耳飾", L["earwear_R"])):
        if opaque_count(ew_arr) <= 40:
            continue
        ew_m_s = ew_arr[:, :, 3] > 35
        face_cov = float((ew_m_s & (L["face"][:, :, 3] > 180)).sum()) / max(int(ew_m_s.sum()), 1)
        (front_ew_layers if face_cov < 0.08 else back_ew_layers).append(pack_layer(ew_name, ew_arr))

    hw_layers: List[nested_layers.Layer] = []
    if opaque_count(L["hair_tassel_pendant"]) > 120:
        hw_layers.append(pack_layer("頭飾流蘇 pendant", L["hair_tassel_pendant"]))
    if opaque_count(L["headwear_L"]) > 250 and opaque_count(L["headwear_R"]) > 250:
        hw_layers.append(pack_layer("左頭飾", L["headwear_L"]))
        hw_layers.append(pack_layer("右頭飾", L["headwear_R"]))
    elif opaque_count(L["headwear"]) > 250:
        hw_layers.append(pack_layer("頭飾", L["headwear"]))
    if hw_layers:
        hierarchy.append(nested_layers.Group(name="頭飾", closed=False, layers=hw_layers))
    if front_ew_layers:
        hierarchy.append(nested_layers.Group(name="前耳飾", closed=False, layers=front_ew_layers))

    fh_layers = [pack_layer(nm, L[k]) for nm, k in (("前髪", "bangs"), ("左横髪", "side_L"), ("右横髪", "side_R")) if opaque_count(L[k]) > 200]
    if fh_layers:
        hierarchy.append(nested_layers.Group(name="前髪", closed=False, layers=fh_layers))
    if opaque_count(L["eyewear"]) > 300:
        hierarchy.append(nested_layers.Group(name="眼鏡", closed=False, layers=[pack_layer("眼鏡", L["eyewear"])]))

    br_layers = [pack_layer(nm, L[k]) for nm, k in (("左眉", "brow_L"), ("右眉", "brow_R")) if opaque_count(L[k]) > 50]
    if br_layers:
        hierarchy.append(nested_layers.Group(name="眉", closed=False, layers=br_layers))

    fh_2k_occ = [pack_rgba_2048(nm, L[k]) for nm, k in (("前髪", "bangs"), ("左横髪", "side_L"), ("右横髪", "side_R")) if opaque_count(L[k]) > 200]
    eye_groups: List[nested_layers.Layer] = []
    for gname, specs in (
        ("左目", (("左上まつ毛", "lash_u_L"), ("左下まつ毛", "lash_d_L"), ("左瞳", "iris_L"), ("左白目", "white_L"))),
        ("右目", (("右上まつ毛", "lash_u_R"), ("右下まつ毛", "lash_d_R"), ("右瞳", "iris_R"), ("右白目", "white_R"))),
    ):
        if out_scale == 2:
            lu_2k = pack_rgba_2048(specs[0][0], L[specs[0][1]])
            ld_2k = pack_rgba_2048(specs[1][0], L[specs[1][1]])
            ir_2k = pack_rgba_2048(specs[2][0], L[specs[2][1]])
            wh_2k = pack_rgba_2048(specs[3][0], L[specs[3][1]])
            orig_2k = _orig_2k()
            lu_2k = take_visible_from_orig(lu_2k, fh_2k_occ, _orig_2k(lines=True))
            ld_2k = take_visible_from_orig(ld_2k, [lu_2k] + fh_2k_occ, _orig_2k(lines=True))
            ir_2k = take_visible_from_orig(ir_2k, [lu_2k, ld_2k] + fh_2k_occ, orig_2k)
            wh_2k = take_visible_from_orig(wh_2k, [ir_2k, lu_2k, ld_2k] + fh_2k_occ, orig_2k)
            cand_2k = [(specs[0][0], lu_2k), (specs[1][0], ld_2k), (specs[2][0], ir_2k), (specs[3][0], wh_2k)]
            el = [rgba_to_psd_layer(nm, a2k) for nm, a2k in cand_2k if opaque_count(a2k, 8) >= 6]
        else:
            el = [pack_layer(nm, L[k]) for nm, k in specs if opaque_count(L[k]) > 30]
        if el:
            eye_groups.append(nested_layers.Group(name=gname, closed=False, layers=el))
    if eye_groups:
        hierarchy.append(nested_layers.Group(name="目", closed=False, layers=eye_groups))

    if opaque_count(L["nose"], 8) > 10:
        hierarchy.append(nested_layers.Group(name="鼻", closed=False, layers=[pack_layer("鼻", L["nose"])]))

    face_2k = pack_rgba_2048("顔", L["face"])

    lip_layers = [pack_layer(k, st.mouth_layers[k]) for k in ("閉口", "上唇线", "下唇线", "上唇", "下唇") if k in st.mouth_layers and opaque_count(st.mouth_layers[k], 4) > 8]
    oral_layers = [pack_layer(k, st.mouth_layers[k]) for k in ("上歯", "舌", "口腔底", "口腔") if k in st.mouth_layers and opaque_count(st.mouth_layers[k], 4) > 8]
    m_groups: List[nested_layers.Layer] = []
    if lip_layers:
        m_groups.append(nested_layers.Group(name="嘴皮", closed=False, layers=lip_layers))
    if oral_layers:
        m_groups.append(nested_layers.Group(name="口腔组", closed=False, layers=oral_layers))
    if not m_groups:
        raise RuntimeError(f"[{char_id}] open_mouth_png did not produce any mouth layers!")
    hierarchy.append(nested_layers.Group(name="口", closed=False, layers=m_groups))

    face_group_layers: List[nested_layers.Layer] = []
    if opaque_count(L["blush"], 4) > 50:
        face_group_layers.append(pack_layer("頬紅", L["blush"]))
    face_group_layers.append(rgba_to_psd_layer("顔", face_2k))
    hierarchy.append(nested_layers.Group(name="顔", closed=False, layers=face_group_layers))

    if back_ew_layers:
        hierarchy.append(nested_layers.Group(name="耳飾", closed=False, layers=back_ew_layers))
    ear_layers = [pack_layer(nm, L[k]) for nm, k in (("左耳", "ear_L"), ("右耳", "ear_R")) if opaque_count(L[k]) > 50]
    if ear_layers:
        hierarchy.append(nested_layers.Group(name="耳", closed=False, layers=ear_layers))

    if st.topwear_above_handwear:
        body_specs = (
            ("左腕", "arm_L", 200),
            ("右腕", "arm_R", 200),
            ("胸前領結 ribbon", "chest_bow_ribbon", 150),
            ("腰飾 ribbon", "waist_bow_ribbon", 150),
            ("外套前襟", "coat_front", 200),
            ("領飾 ribbon", "jabot", 200),
            ("領飾", "neckwear", 200),
            ("上衣", "topwear", 200),
            ("上衣_後", "topwear_back", 200),
            ("腕", "handwear", 200),
            ("下装", "real_bottom", 200),
            ("腕2", "handwear_under", 200),
            ("外套後擺", "coat_back", 200),
            ("首", "neck", 100),
        )
    else:
        body_specs = (
            ("左腕", "arm_L", 200),
            ("右腕", "arm_R", 200),
            ("胸前領結 ribbon", "chest_bow_ribbon", 150),
            ("腰飾 ribbon", "waist_bow_ribbon", 150),
            ("外套前襟", "coat_front", 200),
            ("領飾 ribbon", "jabot", 200),
            ("領飾", "neckwear", 200),
            ("上衣2", "topwear_over", 200),
            ("腕", "handwear", 200),
            ("上衣", "topwear", 200),
            ("上衣_後", "topwear_back", 200),
            ("下装", "real_bottom", 200),
            ("腕2", "handwear_under", 200),
            ("外套後擺", "coat_back", 200),
            ("首", "neck", 100),
        )
    body_layers = [pack_layer(nm, L[k]) for nm, k, th in body_specs if opaque_count(L[k]) > th]
    if body_layers:
        hierarchy.append(nested_layers.Group(name="体", closed=False, layers=body_layers))

    if opaque_count(L.get("headwear_back", np.zeros((1, 1, 4), dtype=np.uint8))) > 200:
        hierarchy.append(nested_layers.Group(name="頭飾後", closed=False, layers=[pack_layer("頭飾_後", L["headwear_back"])]))

    if opaque_count(L["back_hair"]) > 200:
        L["back_hair"] = drop_thin_under_front_hair(L["back_hair"], _union_alpha([L["bangs"], L["side_L"], L["side_R"]], 40))
        back_hair = L["back_hair"]
        bh_layers: List[nested_layers.Layer] = []
        face_y0 = int(st.fys.min()) if len(st.fys) else int(H * 0.12)
        face_y1 = int(st.fys.max()) if len(st.fys) else int(H * 0.35)
        face_h = max(80, face_y1 - face_y0)
        yy_bh, xx_bh = np.mgrid[0:H, 0:W].astype(np.float32)

        def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
            t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        if st.has_clean_bh:
            lock_body_mask = np.ones((H, W), dtype=np.float32)
        else:
            torso_only_occ = _union_alpha([L["topwear"], L["real_bottom"], L["jabot"]], 35)
            vis_or_arm_bh = (back_hair[:, :, 3] > 20) & (~torso_only_occ)
            if np.any(vis_or_arm_bh):
                k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 175))
                vis_vbridged = (cv2.morphologyEx(vis_or_arm_bh.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_vert) > 128) & (back_hair[:, :, 3] > 20)
                dist_from_vis = ndimage.distance_transform_edt(~vis_vbridged)
                curl_tuck_w = 1.0 - smoothstep(12.0, 22.0, dist_from_vis)
                upper_keep = 1.0 - smoothstep(face_y1 + 0.45 * face_h, face_y1 + 0.78 * face_h, yy_bh)
                lock_body_mask = np.maximum(curl_tuck_w, upper_keep)
            else:
                lock_body_mask = np.ones((H, W), dtype=np.float32)

        w_L = smoothstep(st.face_cx - 24.0, st.face_cx - 4.0, xx_bh) * lock_body_mask
        w_R = smoothstep(st.face_cx + 24.0, st.face_cx + 4.0, xx_bh) * lock_body_mask

        def make_lock(weight: np.ndarray) -> np.ndarray:
            a_f = back_hair[:, :, 3].astype(np.float32) * weight
            n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats((a_f >= 8.0).astype(np.uint8), connectivity=8)
            keep = np.zeros((H, W), dtype=bool)
            if n_cc > 1:
                best = 1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA]))
                keep = lbl_cc == best
                for k in range(1, n_cc):
                    if k != best and int(st_cc[k, cv2.CC_STAT_AREA]) >= 3500:
                        keep |= lbl_cc == k
            out_arr = np.zeros_like(back_hair)
            out_arr[:, :, :3] = back_hair[:, :, :3]
            out_arr[:, :, 3] = np.where(keep, np.clip(a_f, 0, 255), 0).astype(np.uint8)
            out_arr[out_arr[:, :, 3] < 4] = 0
            return clean_fringe_bleed(out_arr)

        occ_body_bh = _union_alpha([L["topwear"], L.get("topwear_back", np.zeros((H, W, 4), dtype=np.uint8)), L["handwear"], L["real_bottom"], L["neck"], L["face"], L["front_hair"]], 25)
        # Open-nape / high twin-tail guard: when there is ZERO visible back hair anywhere behind the lower jaw/neck/collar
        # center column (`|x - face_cx| < 1.15 * face_half_w` below `face_y1 - 0.12 * face_h`), smoothly arch-taper
        # See-through's ragged hidden skull-bottom nape up behind the jawline so head turns / arm swings NEVER reveal
        # a cut-off jagged teal/hair flap beside the neck!
        face_xs_all = np.where(L["face"][:, :, 3] > 60)[1]
        face_half_w = max(45.0, 0.5 * float(int(face_xs_all.max()) - int(face_xs_all.min()))) if len(face_xs_all) > 40 else float(face_h) * 0.42
        vis_nape_band = (
            (back_hair[:, :, 3] > 35)
            & (~occ_body_bh)
            & (np.abs(xx_bh - st.face_cx) < 1.15 * face_half_w)
            & (yy_bh > float(face_y1) - 0.12 * float(face_h))
        )
        if int(vis_nape_band.sum()) < 120:
            xn_norm = np.abs(xx_bh - st.face_cx) / max(face_half_w, 1.0)
            in_nape_col = 1.0 - smoothstep(0.88, 1.15, xn_norm)
            y_nape_arch = float(face_y1) - 0.22 * float(face_h) + 0.14 * float(face_h) * np.minimum(xn_norm, 1.2) ** 2
            nape_cut = smoothstep(y_nape_arch, y_nape_arch + 24.0, yy_bh) * in_nape_col
            back_hair = back_hair.copy()
            back_hair[:, :, 3] = np.clip(back_hair[:, :, 3].astype(np.float32) * (1.0 - nape_cut), 0, 255).astype(np.uint8)
            back_hair[back_hair[:, :, 3] < 4] = 0
            L["back_hair"] = back_hair

        bh_L = make_lock(w_L)
        bh_R = make_lock(w_R)
        # Asymmetric hairstyle guard: on a side whose back-hair lock has ZERO exposed visible hair below the collar/shoulder
        # (e.g. side-swept ponytail where all long hair flows to the opposite side), feather out any deeply-hidden
        # torso skirt below the lowest visible hair pixel along a smooth inward-sloping curve tucked inside the upper
        # collar so head turns NEVER expose a flat horizontal cutoff or swing a phantom flap out the empty shoulder!
        for is_left_lock, lk_side in ((True, bh_L), (False, bh_R)):
            vis_lk = (lk_side[:, :, 3] > 40) & (~occ_body_bh)
            if int(vis_lk.sum()) >= 30:
                max_vis_y = int(np.where(vis_lk)[0].max())
                if max_vis_y < int(face_y1 + 0.95 * face_h):
                    # Slope downward toward the center behind the collar so turning the head never exposes a flat horizontal shelf
                    dist_cx = np.abs(xx_bh - st.face_cx)
                    inward = 1.0 - smoothstep(face_half_w * 0.45, face_half_w * 1.45, dist_cx)
                    y_trim0 = float(max_vis_y + 24.0) + 38.0 * inward
                    trim_w = 1.0 - smoothstep(y_trim0, y_trim0 + 34.0, yy_bh)
                    lk_side[:, :, 3] = np.clip(lk_side[:, :, 3].astype(np.float32) * trim_w, 0, 255).astype(np.uint8)
                    lk_side[lk_side[:, :, 3] < 4] = 0
        if opaque_count(bh_L) > 500 and opaque_count(bh_R) > 500:
            bh_base = back_hair.copy()
            center_strip = 1.0 - smoothstep(28.0, 48.0, np.abs(xx_bh - st.face_cx))
            vert_limit = 1.0 - smoothstep(face_y1 + 0.06 * face_h, face_y1 + 0.30 * face_h, yy_bh)
            lock_union_a = np.maximum(bh_L[:, :, 3], bh_R[:, :, 3]).astype(np.float32) / 255.0
            bh_base[:, :, 3] = np.clip(back_hair[:, :, 3].astype(np.float32) * np.clip(center_strip * vert_limit * lock_union_a, 0.0, 1.0), 0, 255).astype(np.uint8)
            bh_base[bh_base[:, :, 3] < 4] = 0
            bh_base = clean_fringe_bleed(bh_base)
            # Checked at output resolution, where the head-scale detail is fused in: splitting into feathered
            # locks and that fusion can leave thin strokes under the front hair; drop them across all locks.
            locks = {nm: pack_rgba_2048(nm, arr) for nm, arr in (("後髪左束", bh_L), ("後髪右束", bh_R), ("後髪底座", bh_base))}
            front_2k = np.zeros((out_H, out_W), bool)
            for nm, k in (("前髪", "bangs"), ("左横髪", "side_L"), ("右横髪", "side_R")):
                if opaque_count(L[k]) > 80:
                    front_2k |= pack_rgba_2048(nm, L[k])[:, :, 3] > 40
            clear = np.ones((out_H, out_W), np.float32)
            for arr in locks.values():
                clear *= 1.0 - arr[:, :, 3].astype(np.float32) / 255.0
            union = np.zeros((out_H, out_W, 4), np.uint8)
            union[:, :, 3] = np.clip((1.0 - clear) * 255.0, 0, 255).astype(np.uint8)
            gone = (union[:, :, 3] > 0) & (drop_thin_under_front_hair(union, front_2k, width=15)[:, :, 3] == 0)
            for nm_lk, arr in locks.items():
                arr[gone] = 0
                if nm_lk in ("後髪左束", "後髪右束"):
                    _prune_hair_geom_islands(arr, 600)
            print(f"  [back_hair] locks: dropped {int(gone.sum())}px of thin strokes under the front hair at output size")
            bh_layers.append(rgba_to_psd_layer("後髪左束", locks["後髪左束"]))
            bh_layers.append(rgba_to_psd_layer("後髪右束", locks["後髪右束"]))
            if opaque_count(bh_base) > 200:
                bh_layers.append(rgba_to_psd_layer("後髪底座", locks["後髪底座"]))
        else:
            bh_layers.append(pack_layer("後髪", back_hair))
        hierarchy.append(nested_layers.Group(name="後髪", closed=False, layers=bh_layers))

    if opaque_count(L.get("head_ribbon_back", np.zeros((1, 1, 4), dtype=np.uint8))) > 200:
        hierarchy.append(nested_layers.Group(name="頭飾リボン", closed=False, layers=[pack_layer("頭飾リボン", L["head_ribbon_back"])]))

    if st.tail_png is not None and st.tail_png.exists():
        tail_2k = np.array(Image.open(st.tail_png).convert("RGBA").resize((out_W, out_H), Image.Resampling.LANCZOS), dtype=np.uint8)
        if opaque_count(tail_2k) > 200:
            hierarchy.append(nested_layers.Group(name="尻尾", closed=False, layers=[rgba_to_psd_layer("尻尾", tail_2k)]))
    elif opaque_count(L.get("back_cape", np.zeros((1, 1, 4), dtype=np.uint8))) > 400:
        hierarchy.append(nested_layers.Group(name="尻尾", closed=False, layers=[pack_layer("尻尾", L["back_cape"])]))

    psd = nested_layers.nested_layers_to_psd(hierarchy, color_mode=enums.ColorMode.rgb, size=(out_H, out_W), compression=enums.Compression.rle)
    for record in psd.layer_and_mask_info.layer_info.layer_records:
        if get_unicode_layer_name(record) in clipped_names:
            record.clipping = True

    st.out_psd.parent.mkdir(parents=True, exist_ok=True)
    with open(st.out_psd, "wb") as f:
        psd.write(f)

    parsed = PSDImage.open(st.out_psd)
    all_art = [l for l in parsed.descendants() if not l.is_group()]
    elapsed = time.perf_counter() - st.t0

    face_opaque_mask = L["face"][:, :, 3] > 200
    face_rgb_sha256_at_mouth = _sha256_array(st.face_rgb_snapshot_at_mouth[face_opaque_mask])
    face_rgb_sha256_final = _sha256_array(L["face"][face_opaque_mask, :3])
    if face_rgb_sha256_at_mouth != face_rgb_sha256_final:
        raise RuntimeError(f"Face opaque RGB mutated after mouth build! {face_rgb_sha256_at_mouth} != {face_rgb_sha256_final}")

    open_names = {"上唇线", "下唇线", "上歯", "舌", "口腔", "頬紅"}
    rest_img = Image.new("RGBA", (out_W, out_H), (0, 0, 0, 0))
    base_alpha = None
    for l in all_art:
        if l.name in open_names:
            continue
        lim = l.composite()
        if lim is None:
            continue
        full = Image.new("RGBA", (out_W, out_H), (0, 0, 0, 0))
        full.paste(lim.convert("RGBA"), (l.left, l.top))
        farr = np.array(full, dtype=np.uint8)
        if l.clipping and base_alpha is not None:
            farr[:, :, 3] = ((farr[:, :, 3].astype(np.float32) * base_alpha) / 255.0).astype(np.uint8)
            full = Image.fromarray(farr, "RGBA")
        else:
            base_alpha = farr[:, :, 3].astype(np.float32)
        rest_img = Image.alpha_composite(rest_img, full)
    rest_img_1x = rest_img.resize((W, H), Image.Resampling.LANCZOS)
    rest_arr = np.array(rest_img_1x, dtype=np.uint8)

    orig_sil = st.orig[:, :, 3] > 60
    rest_sil = rest_arr[:, :, 3] > 60
    sil_iou = float((orig_sil & rest_sil).sum()) / max(int((orig_sil | rest_sil).sum()), 1)
    y_cut_h = int(st.eye_y + 0.16 * H)
    rem_uncl = orig_sil & (rest_arr[:, :, 3] <= 25)
    rem_uncl[:y_cut_h, :] = False
    n_ru, ru_lbl, ru_st, _ = cv2.connectedComponentsWithStats(rem_uncl.astype(np.uint8), 8)
    rem_big_px = sum(int(ru_st[k, cv2.CC_STAT_AREA]) for k in range(1, n_ru) if int(ru_st[k, cv2.CC_STAT_AREA]) >= 400)

    chin_mae = 0.0
    mys_h, mxs_h = np.where(L["mouth_raw"][:, :, 3] > 20)
    if len(mys_h) > 10:
        cy0 = min(H, int(mys_h.max()) + 4)
        cy1 = min(H, int(mys_h.max()) + 34)
        cx0 = max(0, int(mxs_h.min()) - 18)
        cx1 = min(W, int(mxs_h.max()) + 18)
        chin_m = np.zeros((H, W), dtype=bool)
        chin_m[cy0:cy1, cx0:cx1] = True
        chin_m &= (L["face"][:, :, 3] > 200) & (st.orig[:, :, 3] > 200) & (L["front_hair"][:, :, 3] < 20)
        if int(chin_m.sum()) >= 30:
            chin_mae = float(np.mean(np.abs(rest_arr[chin_m, :3].astype(np.float32) - st.orig[chin_m, :3].astype(np.float32))))

    st.hygiene["rest_silhouette_iou"] = round(sil_iou, 4)
    st.hygiene["unclaimed_after_recovery_px"] = int(rem_big_px)
    st.hygiene["chin_patch_mae"] = round(chin_mae, 2)

    auto_bust_cups = None
    if st.bust_physics:
        from .auto_bust import estimate_auto_bust_cups
        dp_path = st.seethrough_dir / "topwear_depth.png"
        tw_dp = np.array(Image.open(dp_path).convert("L").resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8) if dp_path.exists() else None
        bust_cache = st.out_psd.parent.parent / "build" / char_id / "bust_landmarks.json"
        bare_sh = L.get("merged_shoulder_skin_mask")
        if st.sleeveless_lobe_mask is not None and np.any(st.sleeveless_lobe_mask):
            bare_sh = st.sleeveless_lobe_mask if bare_sh is None else (bare_sh | st.sleeveless_lobe_mask)
        auto_bust_cups = estimate_auto_bust_cups(
            L["face"],
            L["neck"],
            L["nose_raw"],
            L["topwear"],
            L["bottomwear"],
            tw_dp,
            out_canvas=out_W,
            handwear=L["handwear"],
            topwear_over=L["topwear_over"],
            bare_shoulder_mask=bare_sh,
            orig=st.orig,
            cache_path=bust_cache,
            orig_sha256=_sha256_file(st.orig_png),
        )

    repo_root = Path(__file__).resolve().parent.parent

    def _rel_p(p: Optional[Path]) -> Optional[str]:
        if p is None:
            return None
        rp = p.resolve()
        try:
            return rp.relative_to(repo_root).as_posix()
        except ValueError:
            return rp.name

    manifest = {
        "schema": "route_b_psd_manifest/1",
        "psd": _rel_p(st.out_psd),
        "psd_sha256": _sha256_file(st.out_psd),
        "canvas": [out_W, out_H],
        "bust_physics": bool(st.bust_physics),
        "bust_cups": auto_bust_cups,
        "inputs": {
            "orig": _rel_p(st.orig_png),
            "orig_sha256": _sha256_file(st.orig_png),
            "seethrough_dir": _rel_p(st.seethrough_dir),
            "seethrough_head_dir": _rel_p(st.seethrough_head_dir),
            "head_crop_meta_sha256": _sha256_file(st.seethrough_head_dir / "head_crop_meta.json") if st.seethrough_head_dir else None,
            "open_mouth_png": _rel_p(st.open_mouth_png),
            "open_mouth_sha256": _sha256_file(st.open_mouth_png) if st.open_mouth_png and st.open_mouth_png.exists() else None,
            "back_hair_clean_png": _rel_p(st.back_hair_clean_png),
            "back_hair_clean_sha256": _sha256_file(st.back_hair_clean_png) if st.back_hair_clean_png and st.back_hair_clean_png.exists() else None,
            "back_cape_clean_png": _rel_p(st.back_cape_clean_png),
            "back_cape_clean_sha256": _sha256_file(st.back_cape_clean_png) if st.back_cape_clean_png and st.back_cape_clean_png.exists() else None,
            "tail_png": _rel_p(st.tail_png),
        },
        "branches": {
            "mouth_mode_requested": st.mouth_mode,
            "mouth_mode_actual": st.mouth_mode,
            "dual_scale_active": bool(st.seethrough_head_dir is not None),
            "dual_scale_upgraded_layers": list(st.dual_scale_upgraded),
            "output_scale": out_scale,
            "back_hair_mode": "clean_inpaint" if st.has_clean_bh else "fog_fallback",
            "back_cape_mode": st.hygiene.get("back_cape_mode", "none"),
            "synth_sclera": bool(st.synth_sclera),
        },
        "hygiene": dict(st.hygiene),
        "invariants": {
            "face_rgb_sha256_at_mouth": face_rgb_sha256_at_mouth,
            "face_rgb_sha256_final": face_rgb_sha256_final,
            "face_rgb_unchanged_after_mouth": True,
        },
        "layers": [{"idx": idx, "name": l.name, "clip": bool(l.clipping), "bbox": list(l.bbox)} for idx, l in enumerate(all_art)],
    }
    manifest_path = st.out_psd.with_suffix(".build_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {st.out_psd.name} ({out_W}x{out_H}, {st.out_psd.stat().st_size / 1024:.1f} KB, {len(all_art)} art layers, sil_iou={sil_iou:.4f}, chin_mae={chin_mae:.2f}) in {elapsed:.2f}s | manifest -> {manifest_path.name}")
    for idx, l in enumerate(all_art):
        print(f"  [{idx:02d}] {l.name:18s} clip={int(l.clipping)} bbox={l.bbox}")

    if st.preview_dir is not None:
        st.preview_dir.mkdir(parents=True, exist_ok=True)
        comp_open = parsed.composite(force=True).resize((W, H), Image.Resampling.LANCZOS)
        comp_open.save(st.preview_dir / f"{st.out_psd.stem}_open_comp.png")
        rest_img_1x.save(st.preview_dir / f"{st.out_psd.stem}_rest_comp.png")
        bg = Image.new("RGBA", (W, H), (24, 22, 26, 255))
        p1, p2, p3 = Image.alpha_composite(bg, st.orig_im), Image.alpha_composite(bg, rest_img_1x), Image.alpha_composite(bg, comp_open)
        strip = Image.new("RGB", (W * 3, H + 560), (18, 20, 24))
        for i, p in enumerate((p1, p2, p3)):
            strip.paste(p.convert("RGB"), (i * W, 0))
        zbox = (int(st.face_cx - 170), max(0, int(st.eye_y - 110)), int(st.face_cx + 170), min(H, int(st.eye_y + 210)))
        for i, p in enumerate((p1, p2, p3)):
            strip.paste(p.crop(zbox).resize((W, 560), Image.Resampling.LANCZOS).convert("RGB"), (i * W, H))
        d = ImageDraw.Draw(strip)
        for i, title in enumerate(("ORIGINAL", "STUDIO PSD (REST / CLOSED)", "STUDIO PSD (OPEN MOUTH STACK)")):
            d.rectangle([i * W, 0, i * W + 360, 32], fill=(20, 20, 26))
            d.text((i * W + 12, 8), title, fill=(245, 225, 195))
        strip_path = st.preview_dir / f"{st.out_psd.stem}_compare.jpg"
        strip.save(strip_path, quality=92)
        print(f"Saved comparison -> {strip_path}")

    return {"psd": str(st.out_psd), "psd_sha256": manifest["psd_sha256"], "layers": len(all_art), "synth_sclera": st.synth_sclera}


def assemble_studio_psd(
    seethrough_dir: Path,
    orig_png: Path,
    out_psd: Path,
    preview_dir: Optional[Path] = None,
    open_mouth_png: Optional[Path] = None,
    mouth_mode: str = "painted",
    studio_parts_dir: Optional[Path] = None,
    back_hair_clean_png: Optional[Path] = None,
    back_cape_clean_png: Optional[Path] = None,
    seethrough_head_dir: Optional[Path] = None,
    tail_png: Optional[Path] = None,
    single_headwear: bool = False,
    bust_physics: bool = True,
) -> Dict[str, object]:
    if mouth_mode != "painted":
        raise ValueError(f"Unsupported mouth_mode={mouth_mode!r}; expected 'painted'")
    if not open_mouth_png:
        raise ValueError("mouth_mode='painted' requires --open-mouth-png")
    st = BuildState(
        seethrough_dir=seethrough_dir,
        orig_png=orig_png,
        out_psd=out_psd,
        open_mouth_png=open_mouth_png,
        mouth_mode=mouth_mode,
        preview_dir=preview_dir,
        studio_parts_dir=studio_parts_dir,
        back_hair_clean_png=back_hair_clean_png,
        back_cape_clean_png=back_cape_clean_png,
        seethrough_head_dir=seethrough_head_dir,
        tail_png=tail_png,
        single_headwear=single_headwear,
        bust_physics=bust_physics,
    )
    stage1_load_dualscale(st)
    stage2_split_anatomy(st)
    stage3_resolve_overlaps_and_pigment(st)
    stage4_nose_mouth_blush(st)
    stage5_seams_and_backhair(st)
    return stage6_pack_psd_and_manifest(st)
