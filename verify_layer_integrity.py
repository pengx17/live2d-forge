#!/usr/bin/env python3
"""Layer-integrity gate: defects that only show once a layer moves.

The still composite can match the original perfectly while single layers carry problems that the rig exposes
the moment something swings. This gate reads the built PSD (and the raw See-through layers) and checks:

  1. flush_cut   - a moving arm/prop layer cut flush where the skirt covers it: the decomposition's hidden part
                   of the arm/prop (px counted) is in neither `腕` nor the `腕2` underlay, so the swing shows a
                   cut (e.g. half a book cut along the skirt).
  2. accessory_leak - an accessory layer (ribbon/pendant/neckwear) carrying patches that are just the cloth or
                   skin drawn beneath it (e.g. a skin strip inside a pendant that swings with it).
  3. backhair_slivers - thin broken strokes of back hair sitting under the front hair; when the front hair swings
                   they show as a dashed dark line.

Each check writes a crop of what it found into `--audit-dir`, and the JSON report lists the numbers.
Exit code is non-zero when any character fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

ROUTE_B = Path(__file__).resolve().parent
CHARS_CFG = {c["id"]: c for c in json.loads((ROUTE_B / "characters.json").read_text("utf-8")).get("characters", [])}

FLUSH_CUT_MAX_PX = 150
ACCESSORY_LEAK_MAX_PX = 300
BACKHAIR_SLIVER_MAX_PX = 300
SLEEVE_BOX_CUT_MAX_RUN = 36
ACCESSORY_NAME_KEYS = ("ribbon", "領飾", "領結", "腰飾")


def load_layers(psd_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    psd = PSDImage.open(psd_path)
    W, H = psd.size
    layers: dict[str, np.ndarray] = {}
    order: list[str] = []
    for lyr in psd.descendants():
        if lyr.kind != "pixel":
            continue
        canvas = Image.new("RGBA", (W, H))
        try:
            canvas.paste(lyr.topil(), (lyr.left, lyr.top))
        except ValueError:
            continue
        layers[lyr.name] = np.asarray(canvas)
        order.append(lyr.name)
    return layers, order


def load_raw(cid: str, name: str, size: tuple[int, int]) -> np.ndarray | None:
    sd = CHARS_CFG.get(cid, {}).get("seethrough_dir")
    if not sd:
        return None
    p = ROUTE_B / sd / f"{name}.png"
    if not p.exists():
        return None
    return np.asarray(Image.open(p).convert("RGBA").resize(size, Image.LANCZOS))


def composite_below(layers: dict[str, np.ndarray], order: list[str], name: str) -> np.ndarray:
    """What is drawn under layer `name` (psd_tools lists layers bottom to top)."""
    H, W = layers[name].shape[:2]
    acc = np.zeros((H, W, 3), np.float32)
    acc_a = np.zeros((H, W), np.float32)
    for nm in order:
        if nm == name:
            break
        lyr = layers[nm].astype(np.float32)
        a = lyr[:, :, 3] / 255.0
        acc = lyr[:, :, :3] * a[..., None] + acc * (1.0 - a[..., None])
        acc_a = a + acc_a * (1.0 - a)
    return np.concatenate([acc, acc_a[..., None] * 255.0], axis=-1)


def save_crop(mask: np.ndarray, base: np.ndarray, out: Path) -> None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    pad = 60
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(mask.shape[1], xs.max() + pad), min(mask.shape[0], ys.max() + pad)
    vis = base[y0:y1, x0:x1, :3].astype(np.float32) * 0.55
    hit = mask[y0:y1, x0:x1]
    vis[hit] = [255, 0, 200]
    Image.fromarray(vis.astype(np.uint8)).save(out)


def check_flush_cut(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    arm = layers.get("腕")
    skirt, top = layers.get("下装"), layers.get("上衣")
    if arm is None or (skirt is None and top is None):
        return {"px": 0, "skipped": "no arm or body layer"}
    H, W = arm.shape[:2]
    raw = [r for r in (load_raw(cid, "handwear", (W, H)), load_raw(cid, "objects", (W, H))) if r is not None]
    if not raw:
        return {"px": 0, "skipped": "no raw See-through layers"}
    raw_a = np.max(np.stack([r[:, :, 3] for r in raw]), axis=0)
    body_occ = np.zeros((H, W), dtype=bool)
    if skirt is not None:
        body_occ |= skirt[:, :, 3] > 60
    if top is not None:
        body_occ |= top[:, :, 3] > 60
    # Solid parts the decomposition says belong to the arm/prop, hidden by `下装` or `上衣` and missing from both `腕` and `腕2`.
    hidden = (raw_a > 140) & body_occ & (arm[:, :, 3] < 128)
    under = layers.get("腕2")
    if under is not None:
        hidden &= under[:, :, 3] <= 128
    # Sizes match the assembler's, which works at 1024 px.
    sc = W / 1024.0
    k_open = int(round(3 * sc)) | 1
    hidden = cv2.morphologyEx(hidden.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))) > 0
    # A hidden piece belongs to the moving arm if it connects to solid `腕` through the raw decomposition silhouette.
    k_touch = int(round(13 * sc)) | 1
    arm_solid = arm[:, :, 3] >= 128
    n_raw, raw_lbl = cv2.connectedComponents((raw_a > 128).astype(np.uint8), connectivity=8)
    arm_raw_ids = set(np.unique(raw_lbl[arm_solid])) - {0}
    in_arm_raw = np.isin(raw_lbl, list(arm_raw_ids)) if arm_raw_ids else np.zeros_like(hidden)
    touching = (cv2.dilate(arm_solid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_touch, k_touch))) > 0) | in_arm_raw
    n_lb, lbl, stats, _ = cv2.connectedComponentsWithStats(hidden.astype(np.uint8), connectivity=8)
    long_cut = np.zeros_like(hidden)
    for k in range(1, n_lb):
        comp = lbl == k
        if stats[k, cv2.CC_STAT_AREA] >= 40 * sc * sc and np.any(comp & touching):
            long_cut |= comp
    px = int(long_cut.sum())
    if px:
        save_crop(long_cut, arm + 0, audit / f"{cid}_flush_cut.png")
    return {"px": px, "max": FLUSH_CUT_MAX_PX, "ok": px <= FLUSH_CUT_MAX_PX}


def check_accessory_leak(cid: str, layers: dict[str, np.ndarray], order: list[str], audit: Path) -> dict:
    total, per = 0, {}
    for nm in order:
        if not any(k in nm for k in ACCESSORY_NAME_KEYS):
            continue
        acc = layers[nm]
        if int((acc[:, :, 3] > 40).sum()) < 50:
            continue
        below = composite_below(layers, order, nm)
        dist = np.linalg.norm(acc[:, :, :3].astype(np.float32) - below[:, :, :3], axis=-1)
        match = (acc[:, :, 3] > 40) & (below[:, :, 3] > 200) & (dist < 25.0)
        match = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
        n_lb, lbl, stats, _ = cv2.connectedComponentsWithStats(match.astype(np.uint8), connectivity=8)
        leak = np.zeros_like(match)
        for k in range(1, n_lb):
            if stats[k, cv2.CC_STAT_AREA] >= 96:
                leak |= lbl == k
        px = int(leak.sum())
        per[nm] = px
        total += px
        if px:
            save_crop(leak, acc, audit / f"{cid}_accessory_leak.png")
    return {"px": total, "layers": per, "max": ACCESSORY_LEAK_MAX_PX, "ok": total <= ACCESSORY_LEAK_MAX_PX}


def check_backhair_slivers(cid: str, layers: dict[str, np.ndarray], order: list[str], audit: Path) -> dict:
    front = [layers[n] for n in order if n in ("前髪", "左横髪", "右横髪")]
    back = [layers[n] for n in order if n.startswith("後髪")]
    if not front or not back:
        return {"px": 0, "skipped": "no front/back hair"}
    front_a = np.max(np.stack([f[:, :, 3] for f in front]), axis=0) > 40
    under = cv2.erode(front_a.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    # The back hair is split into feathered locks; their alphas composite back to the whole.
    clear = np.ones(back[0].shape[:2], np.float32)
    for b in back:
        clear *= 1.0 - b[:, :, 3].astype(np.float32) / 255.0
    solid = (1.0 - clear) * 255.0 > 40
    opened = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    found = solid & ~opened & under
    total = int(found.sum())
    if total:
        save_crop(found, back[0], audit / f"{cid}_backhair_slivers.png")
    return {"px": total, "max": BACKHAIR_SLIVER_MAX_PX, "ok": total <= BACKHAIR_SLIVER_MAX_PX}


def check_sleeve_cap_box_cut(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect artificial axis-aligned hard alpha cliffs on `上衣2` cutting across solid `上衣` interior."""
    cap, tw = layers.get("上衣2"), layers.get("上衣")
    if cap is None or tw is None:
        return {"max_run": 0, "skipped": "no 上衣2 or 上衣"}
    H, W = cap.shape[:2]
    sc = W / 1024.0
    cap_a = cap[:, :, 3]
    tw_solid = cv2.erode((tw[:, :, 3] >= 160).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    # Hard alpha cliff (opaque >=120 dropping to <=20 within 3px) inside solid topwear interior
    step = max(2, int(round(3 * sc)))
    h_cliff = np.zeros((H, W), dtype=bool)
    h_cliff[:-step, :] |= (cap_a[:-step, :] >= 120) & (cap_a[step:, :] <= 20) & tw_solid[:-step, :] & tw_solid[step:, :]
    h_cliff[step:, :] |= (cap_a[step:, :] >= 120) & (cap_a[:-step, :] <= 20) & tw_solid[step:, :] & tw_solid[:-step, :]
    v_cliff = np.zeros((H, W), dtype=bool)
    v_cliff[:, :-step] |= (cap_a[:, :-step] >= 120) & (cap_a[:, step:] <= 20) & tw_solid[:, :-step] & tw_solid[:, step:]
    v_cliff[:, step:] |= (cap_a[:, step:] >= 120) & (cap_a[:, :-step] <= 20) & tw_solid[:, step:] & tw_solid[:, :-step]

    def max_straight_run(mask_2d: np.ndarray, axis: int) -> tuple[int, np.ndarray]:
        # Measure longest contiguous run along `axis` (1=horizontal row, 0=vertical col)
        best = 0
        hit = np.zeros_like(mask_2d)
        arr = mask_2d if axis == 1 else mask_2d.T
        for r in range(arr.shape[0]):
            row = arr[r]
            if not row.any():
                continue
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]
            for s, e in zip(starts, ends):
                ln = int(e - s)
                if ln > best:
                    best = ln
                if ln >= int(round(SLEEVE_BOX_CUT_MAX_RUN * sc)):
                    if axis == 1:
                        hit[r, s:e] = True
                    else:
                        hit[s:e, r] = True
        return best, hit

    h_run, h_hit = max_straight_run(h_cliff, axis=1)
    v_run, v_hit = max_straight_run(v_cliff, axis=0)
    max_run_1k = int(round(max(h_run, v_run) / sc))
    hit_all = h_hit | v_hit
    if hit_all.any():
        save_crop(hit_all, tw, audit / f"{cid}_sleeve_box_cut.png")
    return {"max_run": max_run_1k, "max": SLEEVE_BOX_CUT_MAX_RUN, "ok": max_run_1k <= SLEEVE_BOX_CUT_MAX_RUN}


COLLAR_VCUT_MAX_RUN = 22


def check_collar_vertical_cut(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    nk_rgba = layers.get("首")
    tw_rgba = layers.get("上衣")
    if nk_rgba is None or tw_rgba is None:
        return {"max_run": 0, "max": COLLAR_VCUT_MAX_RUN, "ok": True}
    fc_rgba = layers.get("顔")
    H, W = tw_rgba.shape[:2]
    nk = nk_rgba[:, :, 3]
    tw = tw_rgba[:, :, 3]
    fc = fc_rgba[:, :, 3] if fc_rgba is not None else np.zeros((H, W), np.uint8)
    if W != 1024:
        nk = cv2.resize(nk, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        tw = cv2.resize(tw, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        fc = cv2.resize(fc, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    nk_m = (nk > 80) & (fc < 40)
    nk_zone = cv2.dilate(nk_m.astype(np.uint8), np.ones((5, 9), np.uint8)) > 0
    tw_m = tw > 140
    v_edge_l = tw_m[:, 1:] & (~tw_m[:, :-1]) & nk_zone[:, :-1] & nk_m[:, :-1]
    v_edge_r = tw_m[:, :-1] & (~tw_m[:, 1:]) & nk_zone[:, 1:] & nk_m[:, 1:]
    max_run = 0
    hit = np.zeros((1024, 1024), dtype=bool)
    for edge, xoff in ((v_edge_l, 0), (v_edge_r, 1)):
        for x in range(edge.shape[1]):
            ys = np.where(edge[:, x])[0]
            if not len(ys):
                continue
            start_y = int(ys[0])
            run = 1
            for i in range(1, len(ys)):
                gap = int(ys[i] - ys[i - 1])
                if gap <= 2:
                    run += gap
                else:
                    if run > COLLAR_VCUT_MAX_RUN:
                        hit[start_y : int(ys[i - 1]) + 1, x + xoff] = True
                    start_y = int(ys[i])
                    run = 1
                if run > max_run:
                    max_run = run
            if run > COLLAR_VCUT_MAX_RUN:
                hit[start_y : int(ys[-1]) + 1, x + xoff] = True
    if hit.any():
        hit_full = cv2.resize(hit.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 if W != 1024 else hit
        save_crop(hit_full, tw_rgba, audit / f"{cid}_collar_vcut.png")
    return {"max_run": int(max_run), "max": COLLAR_VCUT_MAX_RUN, "ok": int(max_run) <= COLLAR_VCUT_MAX_RUN}


HAND_UNDER_HOLE_MAX_PX = 80
EYELASH_SCLERA_RATIO_MAX = 1.05
NECK_HORN_MAX_PX = 5.5
NECK_TOP_FLARE_MAX_PX = 8.0
NECK_SMUDGE_MAX_PX = 12
BACKHAIR_HEAD_HOLE_MAX_FRAC = 0.12


def check_hand_under_holes(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect un-inpainted cutout holes behind resting hands/fingers (causes severed/ghost fingers when limbs move)."""
    hw = layers.get("腕")
    if hw is None:
        return {"px": 0, "max": HAND_UNDER_HOLE_MAX_PX, "ok": True}
    H, W = hw.shape[:2]
    sc = W / 1024.0
    hw_m = hw[:, :, 3] > 60
    under = np.zeros((H, W), dtype=bool)
    for nm in ("上衣", "下衣", "下装", "尻尾", "外披", "後外套"):
        arr = layers.get(nm)
        if arr is not None:
            under |= arr[:, :, 3] > 120
    if not under.any():
        return {"px": 0, "max": HAND_UNDER_HOLE_MAX_PX, "ok": True}
    # Close small gaps up to ~28px in 1024px scale on `under` to find interior holes hidden beneath `腕`
    k = max(5, int(round(31 * sc)) | 1)
    closed = cv2.morphologyEx(under.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 128
    # Only flag holes inside the lower-body torso span (below mid-chest) that sit directly beneath opaque `腕`
    ys_u, xs_u = np.where(under)
    y_mid = int(ys_u.min() + (ys_u.max() - ys_u.min()) * 0.45)
    holes = closed & (~under) & hw_m
    holes[:y_mid, :] = False
    px_1k = int(round(int(holes.sum()) / (sc * sc)))
    if holes.any():
        save_crop(holes, hw, audit / f"{cid}_hand_under_holes.png")
    return {"px": px_1k, "max": HAND_UNDER_HOLE_MAX_PX, "ok": px_1k <= HAND_UNDER_HOLE_MAX_PX}


def check_eyelash_crease_bloat(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Tilt-invariant per-column check for double-eyelid crease / thick eyeshadow baked into upper eyelash."""
    worst = 0.0
    details = {}
    for side, lash_n, scl_n in (("R", "右上まつ毛", "右白目"), ("L", "左上まつ毛", "左白目")):
        lash = layers.get(lash_n)
        scl = layers.get(scl_n)
        if lash is None or scl is None:
            continue
        lm = lash[:, :, 3] > 30
        sm = scl[:, :, 3] > 30
        sy, sx = np.where(sm)
        if len(sy) < 10 or not lm.any():
            continue
        col_lh, col_sh = [], []
        for x in range(int(sx.min()), int(sx.max()) + 1):
            c_sy = np.where(sm[:, x])[0]
            c_ly = np.where(lm[:, x])[0]
            if len(c_sy) >= 4:
                col_sh.append(float(c_sy.max() - c_sy.min() + 1))
                if len(c_ly) >= 2:
                    col_lh.append(float(c_ly.max() - c_ly.min() + 1))
        if not col_sh or not col_lh:
            continue
        sh_p90 = max(6.0, float(np.percentile(col_sh, 90)))
        lh_p90 = float(np.percentile(col_lh, 90))
        ratio = round(lh_p90 / sh_p90, 3)
        details[side] = ratio
        if ratio > worst:
            worst = ratio
    return {"max_ratio": round(worst, 3), "sides": details, "max": EYELASH_SCLERA_RATIO_MAX, "ok": worst <= EYELASH_SCLERA_RATIO_MAX}


def check_neck_horizontal_flare(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect abrupt sideways skin horns on `首` grown horizontally behind standing shirt/mandarin collars."""
    nk_rgba = layers.get("首")
    tw_rgba = layers.get("上衣")
    if nk_rgba is None or tw_rgba is None:
        return {"max_horn_px": 0.0, "max": NECK_HORN_MAX_PX, "ok": True}
    H, W = nk_rgba.shape[:2]
    s = W / 1024.0
    nk = nk_rgba[:, :, 3] > 100
    tw = tw_rgba[:, :, 3] > 120
    nk_ys = np.where(nk.any(axis=1))[0]
    if len(nk_ys) < int(30 * s):
        return {"max_horn_px": 0.0, "max": NECK_HORN_MAX_PX, "ok": True}
    d = max(6, int(round(14 * s)))
    xL, xR = {}, {}
    for y in range(int(nk_ys.min()), int(nk_ys.max()) + 1):
        xs = np.where(nk[y])[0]
        if len(xs) >= int(20 * s):
            xL[y] = int(xs.min())
            xR[y] = int(xs.max())
    y_lo = int(nk_ys.min() + 0.15 * (nk_ys.max() - nk_ys.min()))
    y_hi = int(nk_ys.min() + 0.78 * (nk_ys.max() - nk_ys.min()))
    max_horn = 0.0
    hit = np.zeros((H, W), dtype=bool)
    pad_x = max(2, int(round(3 * s)))
    for y in range(y_lo + d, y_hi):
        if y not in xL or (y - d) not in xL:
            continue
        dl = (xL[y - d] - xL[y]) / s
        if dl > 0 and tw[y, max(0, xL[y]) : min(W, xL[y - d] + 1)].mean() > 0.55 and not tw[y - d, max(0, xL[y - d] - pad_x) : min(W, xL[y - d] + pad_x)].any():
            if dl > max_horn:
                max_horn = dl
            if dl > NECK_HORN_MAX_PX:
                hit[y, max(0, xL[y]) : min(W, xL[y - d] + 1)] = True
        dr = (xR[y] - xR[y - d]) / s
        if dr > 0 and tw[y, max(0, xR[y - d]) : min(W, xR[y] + 1)].mean() > 0.55 and not tw[y - d, max(0, xR[y - d] - pad_x) : min(W, xR[y - d] + pad_x)].any():
            if dr > max_horn:
                max_horn = dr
            if dr > NECK_HORN_MAX_PX:
                hit[y, max(0, xR[y - d]) : min(W, xR[y] + 1)] = True
    if hit.any():
        save_crop(hit, nk_rgba, audit / f"{cid}_neck_horn.png")
    return {"max_horn_px": round(max_horn, 1), "max": NECK_HORN_MAX_PX, "ok": max_horn <= NECK_HORN_MAX_PX}


def check_backhair_center_hole(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect hollow head/nape cutouts inside the union of `後髪*` layers behind `顔` and upper `首`."""
    fc_rgba = layers.get("顔")
    nk_rgba = layers.get("首")
    if fc_rgba is None or nk_rgba is None:
        return {"hole_frac": 0.0, "max": BACKHAIR_HEAD_HOLE_MAX_FRAC, "ok": True}
    H, W = fc_rgba.shape[:2]
    s = W / 1024.0
    bh_union = np.zeros((H, W), dtype=bool)
    for k, arr in layers.items():
        if k.startswith("後髪"):
            bh_union |= arr[:, :, 3] > 80
    if not bh_union.any():
        return {"hole_frac": 0.0, "max": BACKHAIR_HEAD_HOLE_MAX_FRAC, "ok": True}
    fc = fc_rgba[:, :, 3] > 100
    nk = nk_rgba[:, :, 3] > 100
    fc_ys = np.where(fc.any(axis=1))[0]
    nk_ys = np.where(nk.any(axis=1))[0]
    if not len(fc_ys) or not len(nk_ys):
        return {"hole_frac": 0.0, "max": BACKHAIR_HEAD_HOLE_MAX_FRAC, "ok": True}
    head_occ = fc.copy()
    y_nape_hi = min(H, int(nk_ys.min() + 0.35 * (nk_ys.max() - nk_ys.min())))
    head_occ[:y_nape_hi] |= nk[:y_nape_hi]
    y_bh_lo = int(fc_ys.min() + 0.10 * (fc_ys.max() - fc_ys.min()))
    hole_px = occ_span_px = 0
    hit = np.zeros((H, W), dtype=bool)
    for y in range(y_bh_lo, y_nape_hi):
        bxs = np.where(bh_union[y])[0]
        hxs = np.where(head_occ[y])[0]
        if len(bxs) < 4 or len(hxs) < 10:
            continue
        if bxs.min() < hxs.min() + int(15 * s) and bxs.max() > hxs.max() - int(15 * s):
            xa, xb = int(bxs.min()), int(bxs.max()) + 1
            span_m = head_occ[y, xa:xb]
            bh_m = bh_union[y, xa:xb]
            occ_span_px += int(span_m.sum())
            miss = span_m & (~bh_m)
            hole_px += int(miss.sum())
            hit[y, xa:xb] = miss
    hole_frac = round(hole_px / max(1, occ_span_px), 4)
    if hole_frac > BACKHAIR_HEAD_HOLE_MAX_FRAC and hit.any():
        save_crop(hit, fc_rgba, audit / f"{cid}_backhair_hole.png")
    return {"hole_frac": hole_frac, "max": BACKHAIR_HEAD_HOLE_MAX_FRAC, "ok": hole_frac <= BACKHAIR_HEAD_HOLE_MAX_FRAC}


def check_neck_top_flare(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect wide hidden upper-neck cheek flaps behind `顔` that poke out past the jawline when tilting the head."""
    nk_rgba = layers.get("首")
    fc_rgba = layers.get("顔")
    if nk_rgba is None or fc_rgba is None:
        return {"flare_px": 0.0, "max": NECK_TOP_FLARE_MAX_PX, "ok": True}
    H, W = nk_rgba.shape[:2]
    s = W / 1024.0
    nk_m = nk_rgba[:, :, 3] > 100
    fc_m = fc_rgba[:, :, 3] > 100
    nk_ys = np.where(nk_m.any(axis=1))[0]
    fc_ys = np.where(fc_m.any(axis=1))[0]
    if not len(nk_ys) or not len(fc_ys):
        return {"flare_px": 0.0, "max": NECK_TOP_FLARE_MAX_PX, "ok": True}
    chin_y = int(fc_ys.max())
    vis_x0s, vis_x1s = [], []
    # Sample rows strictly below chin_y first so a 3/4-turned jawline never bisects the visible neck width!
    for y in range(min(int(nk_ys.max()), chin_y + 1), min(int(nk_ys.max()), chin_y + int(60 * s))):
        xs = np.where(nk_m[y] & (~fc_m[y]))[0]
        if len(xs) >= int(20 * s):
            vis_x0s.append(int(xs.min()))
            vis_x1s.append(int(xs.max()))
    if not vis_x0s:
        for y in range(max(int(nk_ys.min()), chin_y - int(8 * s)), min(int(nk_ys.max()), chin_y + int(60 * s))):
            xs = np.where(nk_m[y] & (~fc_m[y]))[0]
            if len(xs) >= int(20 * s):
                vis_x0s.append(int(xs.min()))
                vis_x1s.append(int(xs.max()))
    if not vis_x0s:
        return {"flare_px": 0.0, "max": NECK_TOP_FLARE_MAX_PX, "ok": True}
    ref_x0 = float(np.median(vis_x0s[:20]))
    ref_x1 = float(np.median(vis_x1s[:20]))
    hi_m = nk_m.copy()
    hi_m[max(0, chin_y - int(10 * s)) :, :] = False
    hi_xs = np.where(hi_m)[1]
    flare_l = max(0.0, (ref_x0 - float(hi_xs.min())) / s) if len(hi_xs) else 0.0
    flare_r = max(0.0, (float(hi_xs.max()) - ref_x1) / s) if len(hi_xs) else 0.0
    flare = round(max(flare_l, flare_r), 1)
    if flare > NECK_TOP_FLARE_MAX_PX:
        save_crop(hi_m, nk_rgba, audit / f"{cid}_neck_top_flare.png")
    return {"flare_px": flare, "max": NECK_TOP_FLARE_MAX_PX, "ok": flare <= NECK_TOP_FLARE_MAX_PX}


def check_neck_black_smudge(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Detect dark grey/black inpaint smudges along the exposed side edges of `首` near `上衣`."""
    nk_rgba = layers.get("首")
    tw_rgba = layers.get("上衣")
    fc_rgba = layers.get("顔")
    if nk_rgba is None or tw_rgba is None:
        return {"px": 0, "max": NECK_SMUDGE_MAX_PX, "ok": True}
    H, W = nk_rgba.shape[:2]
    s = W / 1024.0
    nk_m = nk_rgba[:, :, 3] > 120
    tw_m = tw_rgba[:, :, 3] > 60
    fc_m = (fc_rgba[:, :, 3] > 100) if fc_rgba is not None else np.zeros((H, W), dtype=bool)
    k_rim = max(3, int(round(13 * s)) | 1)
    k_tw = max(3, int(round(15 * s)) | 1)
    core = cv2.erode(nk_m.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_rim, k_rim))) > 128
    vis_core = core & (~fc_m) & (~tw_m)
    rgb = nk_rgba[:, :, :3].astype(np.float32)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    if vis_core.sum() < 40:
        return {"px": 0, "max": NECK_SMUDGE_MAX_PX, "ok": True}
    med_lum = float(np.median(lum[vis_core]))
    tw_near = cv2.dilate(tw_m.astype(np.uint8) * 255, np.ones((k_tw, k_tw), np.uint8)) > 128
    # Flag dark low-chroma charcoal/black pixels (from black-background TELEA inpaint) strictly on the collar-adjacent neck rim
    # where pixel sits >= 1px inside `nk_m` (double-sided scar!) or is much darker/greyer than warm neck lineart.
    inner_nk = cv2.erode(nk_m.astype(np.uint8) * 255, np.ones((max(3, int(round(3 * s)) | 1), max(3, int(round(3 * s)) | 1)), np.uint8)) > 128
    smudge = inner_nk & (~core) & (~fc_m) & tw_near & (lum < med_lum - 68.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) < 28.0)
    px_1k = int(round(smudge.sum() / (s * s)))
    if px_1k > NECK_SMUDGE_MAX_PX:
        save_crop(smudge, nk_rgba, audit / f"{cid}_neck_smudge.png")
    return {"px": px_1k, "max": NECK_SMUDGE_MAX_PX, "ok": px_1k <= NECK_SMUDGE_MAX_PX}


LASH_PINK_MAX_FRAC = 0.14
LASH_UPPER_SOFT_MAX_FRAC = 0.44
LASH_LOWER_CORE_MIN_P85 = 175.0


def check_eyelash_cleanliness(cid: str, layers: dict, audit: Path) -> dict:
    """Catch reddish-pink eyeshadow bleed & blurry soft-alpha mush on eyelash layers."""
    details = {}
    max_pink = 0.0
    max_u_soft = 0.0
    min_d_p85 = 255.0
    ok = True
    for lname, is_lower in (("左上まつ毛", False), ("右上まつ毛", False), ("左下まつ毛", True), ("右下まつ毛", True)):
        arr = layers.get(lname)
        if arr is None:
            continue
        m = arr[:, :, 3] > 15
        n = int(m.sum())
        if n < 20:
            continue
        rgb = arr[m, :3].astype(np.float32)
        a = arr[m, 3].astype(np.float32)
        lum = rgb.mean(axis=-1)
        rb = rgb[:, 0] - rgb[:, 2]
        pink = float(((rb > 28.0) & (lum > 72.0)).mean())
        soft_a = float(((a > 15.0) & (a < 200.0)).mean())
        p85 = float(np.percentile(a, 85))
        max_pink = max(max_pink, pink)
        if is_lower:
            min_d_p85 = min(min_d_p85, p85)
            if pink > LASH_PINK_MAX_FRAC or p85 < LASH_LOWER_CORE_MIN_P85:
                ok = False
        else:
            max_u_soft = max(max_u_soft, soft_a)
            if pink > LASH_PINK_MAX_FRAC or soft_a > LASH_UPPER_SOFT_MAX_FRAC:
                ok = False
        details[lname] = {"n": n, "pink": round(pink, 3), "soft_a": round(soft_a, 3), "p85": round(p85, 1)}
    return {
        "max_pink": round(max_pink, 3),
        "max_u_soft": round(max_u_soft, 3),
        "min_d_p85": round(min_d_p85, 1),
        "details": details,
        "ok": ok,
    }


def _load_orig_alpha_2048(cid: str, shape: tuple[int, int]) -> np.ndarray | None:
    cfg_path = ROUTE_B / "characters.json"
    if not cfg_path.exists():
        return None
    try:
        chars = json.loads(cfg_path.read_text("utf-8")).get("characters", [])
        entry = next((c for c in chars if c.get("id") == cid), None)
        if not entry or not entry.get("orig"):
            return None
        op = ROUTE_B / entry["orig"]
        if not op.exists():
            return None
        im = Image.open(op).convert("RGBA").resize((shape[1], shape[0]), Image.LANCZOS)
        return np.asarray(im)[:, :, 3]
    except Exception:
        return None


def check_chin_contour_notches(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch bitten/notched chin-tip contour cutouts on `顔` that break the jawline ink line."""
    face = layers.get("顔")
    if face is None:
        return {"notch_px": 0, "ok": True}
    fa = face[:, :, 3]
    ys, _ = np.where(fa > 80)
    if len(ys) < 100:
        return {"notch_px": 0, "ok": True}
    fy0, fy1 = int(ys.min()), int(ys.max())
    fh = max(1, fy1 - fy0)
    closed = cv2.morphologyEx(
        (fa > 80).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ) > 128
    notches = closed & (fa <= 80)
    notches[: fy0 + int(0.78 * fh), :] = False
    orig_a = _load_orig_alpha_2048(cid, fa.shape)
    if orig_a is not None:
        notches &= orig_a > 180
    notch_px = int(notches.sum())
    return {"notch_px": notch_px, "ok": notch_px < 5}


def check_dark_hair_white_fringe(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch white-background matting halos protruding or rimming dark/medium hair layers."""
    hair_names = ("後髪底座", "後髪右束", "後髪左束", "前髪", "左前髪", "右前髪", "左横髪", "右横髪")
    orig_a = None
    protrude_bright = 0
    outer_edge_bright = 0
    for name in hair_names:
        arr = layers.get(name)
        if arr is None:
            continue
        if orig_a is None:
            orig_a = _load_orig_alpha_2048(cid, arr.shape[:2])
        al = arr[:, :, 3]
        solid = al > 180
        if int(solid.sum()) < 500:
            continue
        rgb = arr[:, :, :3].astype(np.float32)
        lum = rgb.mean(axis=-1)
        chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
        med = float(np.median(lum[solid]))
        if med >= 110.0:
            continue
        if orig_a is not None:
            protrude_bright += int(((orig_a < 20) & (al > 20) & (lum > med + 50.0) & (chroma < 55.0)).sum())
            outer_edge_bright += int(((al > 10) & (al < 235) & (lum > med + 65.0) & (chroma < 55.0) & (orig_a < 220)).sum())
        else:
            near_empty = cv2.dilate((al < 15).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 128
            outer_edge_bright += int(((al > 10) & (al < 235) & near_empty & (lum > med + 65.0) & (chroma < 55.0)).sum())
    ok = (protrude_bright <= 60) and (outer_edge_bright <= 220)
    return {
        "protrude_bright": protrude_bright,
        "outer_edge_bright": outer_edge_bright,
        "ok": ok,
    }


def check_empty_bg_slivers(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch stray garment/coat slivers protruding into transparent empty sky (`orig_alpha < 15`)."""
    orig_a = None
    worst_px = 0
    worst_layer = ""
    for name in ("外套後擺", "外套前擺", "上衣", "下装", "上衣2", "腕"):
        arr = layers.get(name)
        if arr is None:
            continue
        if orig_a is None:
            orig_a = _load_orig_alpha_2048(cid, arr.shape[:2])
        if orig_a is None:
            break
        sky = cv2.erode((orig_a < 15).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 128
        px = int(((arr[:, :, 3] > 25) & sky).sum())
        if px > worst_px:
            worst_px = px
            worst_layer = name
    return {"px": worst_px, "layer": worst_layer, "ok": worst_px <= 40}


def check_neck_jaw_bite(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch exposed-neck bites carved behind/beside the lower jawline (which let dark back-hair poke through)."""
    neck = layers.get("首")
    face = layers.get("顔")
    if neck is None or face is None:
        return {"px": 0, "ok": True}
    cfg_path = ROUTE_B / "characters.json"
    st_neck_p = None
    if cfg_path.exists():
        entry = next((c for c in json.loads(cfg_path.read_text("utf-8")).get("characters", []) if c.get("id") == cid), None)
        if entry and entry.get("seethrough_dir"):
            cand = ROUTE_B / entry["seethrough_dir"] / "neck.png"
            if cand.exists():
                st_neck_p = cand
    if st_neck_p is None:
        return {"px": 0, "ok": True}
    h, w = neck.shape[:2]
    st_nk_a = np.asarray(Image.open(st_neck_p).convert("RGBA").resize((w, h), Image.LANCZOS))[:, :, 3]
    fa = face[:, :, 3]
    ys, _ = np.where(fa > 180)
    if len(ys) < 100:
        return {"px": 0, "ok": True}
    fy0, fy1 = int(ys.min()), int(ys.max())
    fh = max(1, fy1 - fy0)
    # Narrow 18px band directly OUTSIDE the lower jawline (y in [fy0+0.62*fh .. fy1+12]) where neck must stay intact!
    jaw_band = (
        cv2.dilate((fa > 180).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)), iterations=1) > 128
    ) & (fa < 40)
    jaw_band[: fy0 + int(0.62 * fh), :] = False
    jaw_band[min(h, fy1 + 14) :, :] = False
    occ = np.zeros((h, w), dtype=bool)
    for k in ("上衣", "上衣2", "前髪", "左前髪", "右前髪", "左横髪", "右横髪", "領飾", "右耳飾", "左耳飾", "右耳", "左耳"):
        if k in layers:
            occ |= layers[k][:, :, 3] > 60
    bite = jaw_band & (~occ) & (st_nk_a > 160) & (neck[:, :, 3] < 40)
    px = int(bite.sum())
    return {"px": px, "ok": px < 80}


def check_jawline_skirt(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch bloated outer jawline alpha skirts protruding past native 2048px `out_head/face.png` (creates diagonal comb ticks)."""
    face = layers.get("顔")
    if face is None:
        return {"px": 0, "ok": True}
    cfg_path = ROUTE_B / "characters.json"
    hd = None
    if cfg_path.exists():
        entry = next((c for c in json.loads(cfg_path.read_text("utf-8")).get("characters", []) if c.get("id") == cid), None)
        if entry and entry.get("seethrough_head_dir"):
            cand = ROUTE_B / entry["seethrough_head_dir"]
            if (cand / "face.png").exists() and (cand / "head_crop_meta.json").exists():
                hd = cand
    if hd is None:
        return {"px": 0, "ok": True}
    h, w = face.shape[:2]
    scale = w / 1024.0
    hx0, hy0, hx1, hy1 = [int(round(v * scale)) for v in json.loads((hd / "head_crop_meta.json").read_text("utf-8"))["box"]]
    hr_fc_a = np.asarray(Image.open(hd / "face.png").convert("RGBA").resize((hx1 - hx0, hy1 - hy0), Image.LANCZOS))[:, :, 3]
    hr_full_a = np.zeros((h, w), dtype=np.uint8)
    hr_full_a[hy0:hy1, hx0:hx1] = hr_fc_a
    fa = face[:, :, 3]
    ys, _ = np.where(fa > 180)
    if len(ys) < 100:
        return {"px": 0, "ok": True}
    fy0, fy1 = int(ys.min()), int(ys.max())
    fh = max(1, fy1 - fy0)
    jaw = np.zeros((h, w), dtype=bool)
    jaw[fy0 + int(0.60 * fh) : min(h, fy1 + 14), :] = True
    occ = np.zeros((h, w), dtype=bool)
    for k in ("上衣", "上衣2", "前髪", "左前髪", "右前髪", "左横髪", "右横髪", "領飾", "右耳飾", "左耳飾", "右耳", "左耳"):
        if k in layers:
            occ |= layers[k][:, :, 3] > 60
    over = jaw & (~occ) & (fa > 25) & (hr_full_a < 12)
    px = int(over.sum())
    return {"px": px, "ok": px <= 180}


def check_headwear_hair_ghost(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch occluded back-portions of 3D headwear (e.g. hair rings/clips behind bangs) leaking over `前髪`."""
    hw_names = ("頭飾", "左頭飾", "右頭飾")
    fh_names = ("前髪", "左前髪", "右前髪", "左横髪", "右横髪")
    if not any(k in layers for k in hw_names) or not any(k in layers for k in fh_names):
        return {"px": 0, "ok": True}
    cfg_path = ROUTE_B / "characters.json"
    if not cfg_path.exists():
        return {"px": 0, "ok": True}
    entry = next((c for c in json.loads(cfg_path.read_text("utf-8")).get("characters", []) if c.get("id") == cid), None)
    if not entry or not entry.get("seethrough_dir") or not entry.get("orig"):
        return {"px": 0, "ok": True}
    st_dir = ROUTE_B / entry["seethrough_dir"]
    if not (st_dir / "headwear.png").exists() or not (st_dir / "front hair.png").exists():
        return {"px": 0, "ok": True}
    ref = next(layers[k] for k in hw_names if k in layers)
    h, w = ref.shape[:2]
    hw_a = np.zeros((h, w), dtype=np.uint8)
    hw_rgb = np.zeros((h, w, 3), dtype=np.float32)
    for k in hw_names:
        if k in layers:
            m_k = layers[k][:, :, 3] > hw_a
            hw_a[m_k] = layers[k][m_k, 3]
            hw_rgb[m_k] = layers[k][m_k, :3]
    fh_a = np.zeros((h, w), dtype=np.uint8)
    for k in fh_names:
        if k in layers:
            fh_a = np.maximum(fh_a, layers[k][:, :, 3])
    st_hd = np.asarray(Image.open(st_dir / "headwear.png").convert("RGBA").resize((w, h), Image.LANCZOS))
    st_fh = np.asarray(Image.open(st_dir / "front hair.png").convert("RGBA").resize((w, h), Image.LANCZOS))
    orig = np.asarray(Image.open(ROUTE_B / entry["orig"]).convert("RGBA").resize((w, h), Image.LANCZOS))
    ov = (hw_a > 35) & (fh_a > 60) & (orig[:, :, 3] > 120) & (st_hd[:, :, 3] > 20) & (st_fh[:, :, 3] > 30)
    if not np.any(ov):
        return {"px": 0, "ok": True}
    d_hd_st = np.linalg.norm(orig[:, :, :3].astype(np.float32) - st_hd[:, :, :3].astype(np.float32), axis=-1)
    d_hd_psd = np.linalg.norm(orig[:, :, :3].astype(np.float32) - hw_rgb, axis=-1)
    d_hd = np.minimum(d_hd_st, d_hd_psd)
    d_fh = np.linalg.norm(orig[:, :, :3].astype(np.float32) - st_fh[:, :, :3].astype(np.float32), axis=-1)
    px = int((ov & (d_fh + 14.0 < d_hd)).sum())
    return {"px": px, "ok": px <= 900}


def _to_1k(arr: np.ndarray) -> np.ndarray:
    if arr.shape[0] == 1024 and arr.shape[1] == 1024:
        return arr
    return cv2.resize(arr, (1024, 1024), interpolation=cv2.INTER_AREA)


def check_topwear_over_integrity(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch fragmented `上衣2`, internal cracks/holes over solid `上衣`, and sleeveless bare skin leaked onto `上衣2`."""
    cap, tw = layers.get("上衣2"), layers.get("上衣")
    if cap is None or tw is None:
        return {"n_cc": 0, "hole_px": 0, "skin_px": 0, "ok": True, "skipped": "no 上衣2"}
    cap1 = _to_1k(cap)
    tw1 = _to_1k(tw)
    cap_m = cap1[:, :, 3] > 25
    if int(cap_m.sum()) < 40:
        return {"n_cc": 0, "hole_px": 0, "skin_px": 0, "ok": True}
    n_lbl, cc_lbl, st_cc, _ = cv2.connectedComponentsWithStats(cap_m.astype(np.uint8), connectivity=8)
    n_cc = sum(1 for k in range(1, n_lbl) if int(st_cc[k, cv2.CC_STAT_AREA]) >= 60)

    from scipy import ndimage

    filled = ndimage.binary_fill_holes(cap_m)
    closed = cv2.morphologyEx(cap_m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 128
    tw_solid = tw1[:, :, 3] >= 160
    # True enclosed interior cracks/holes inside `上衣2` over solid `上衣` (never count smooth outer sleeve concavities)
    holes = (filled | (closed & tw_solid)) & (cap1[:, :, 3] <= 15)
    holes = cv2.morphologyEx(holes.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
    hole_px = int(holes.sum())

    # Detect sleeveless bare-shoulder skin falsely placed onto `上衣2` (Lab chroma matches face skin AND RGB matches arm skin underneath!)
    skin_px = 0
    arm, face = layers.get("腕"), layers.get("顔")
    if arm is not None and face is not None:
        arm1 = _to_1k(arm)
        face1 = _to_1k(face)
        fc_m = face1[:, :, 3] > 180
        if int(fc_m.sum()) >= 50:
            fc_lab = cv2.cvtColor(face1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            sk_ab = np.median(fc_lab[fc_m, 1:3], axis=0)
            cap_lab = cv2.cvtColor(cap1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            arm_lab = cv2.cvtColor(arm1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            d_cap_ab = np.linalg.norm(cap_lab[:, :, 1:3] - sk_ab[None, None, :], axis=-1)
            d_arm_ab = np.linalg.norm(arm_lab[:, :, 1:3] - sk_ab[None, None, :], axis=-1)
            cap_rgb = cap1[:, :, :3].astype(np.float32)
            arm_rgb = arm1[:, :, :3].astype(np.float32)
            d_cap_arm = np.linalg.norm(cap_rgb - arm_rgb, axis=-1)
            cap_hsv = cv2.cvtColor(cap1[:, :, :3], cv2.COLOR_RGB2HSV)
            arm_hsv = cv2.cvtColor(arm1[:, :, :3], cv2.COLOR_RGB2HSV)
            cap_warm = (cap_rgb[:, :, 0] > cap_rgb[:, :, 1] + 4.0) & (cap_rgb[:, :, 0] > cap_rgb[:, :, 2] + 8.0) & (cap_lab[:, :, 0] > 125.0) & (cap_hsv[:, :, 1] < 82)
            arm_warm = (arm_rgb[:, :, 0] > arm_rgb[:, :, 1] + 4.0) & (arm_rgb[:, :, 0] > arm_rgb[:, :, 2] + 8.0) & (arm_lab[:, :, 0] > 125.0) & (arm_hsv[:, :, 1] < 82)
            skin_m = (cap1[:, :, 3] > 120) & (arm1[:, :, 3] > 120) & (d_cap_ab < 14.0) & (d_arm_ab < 14.0) & (d_cap_arm < 28.0) & cap_warm & arm_warm
            # Flag any `上衣2` component that is substantially bare shoulder skin (sleeveless leak),
            # never penalizing a 2% collar-skin border inside a large jacket sleeve cap!
            for k in range(1, n_lbl):
                area_k = int(st_cc[k, cv2.CC_STAT_AREA])
                if area_k < 60:
                    continue
                sk_k = int((skin_m & (cc_lbl == k)).sum())
                if sk_k >= 45 and (sk_k / max(area_k, 1)) >= 0.22:
                    skin_px += sk_k
    if hole_px > 120 or skin_px > 45:
        save_crop(holes if hole_px > 120 else cap_m, cap1, audit / f"{cid}_topwear_over.png")
    ok = (n_cc <= 2) and (hole_px <= 120) and (skin_px <= 45)
    return {"n_cc": n_cc, "hole_px": hole_px, "skin_px": skin_px, "ok": ok}


def check_arm_upper_bite(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Catch missing chunks/bites or black jagged cut-border scars on upper arms (`腕`) not covered by `上衣2`."""
    arm, tw = layers.get("腕"), layers.get("上衣")
    if arm is None or tw is None:
        return {"bite_px": 0, "scar_px": 0, "ok": True, "skipped": "no 腕 or 上衣"}
    raw_hw = load_raw(cid, "handwear", (1024, 1024))
    entry = CHARS_CFG.get(cid) or {}
    orig_p = ROUTE_B / entry["orig"] if entry.get("orig") else None
    if raw_hw is None or orig_p is None or not orig_p.exists():
        return {"bite_px": 0, "scar_px": 0, "ok": True, "skipped": "no raw handwear/orig"}
    orig1 = np.asarray(Image.open(orig_p).convert("RGBA").resize((1024, 1024), Image.LANCZOS))
    arm1 = _to_1k(arm)
    under1 = _to_1k(layers["腕2"]) if "腕2" in layers else np.zeros((1024, 1024, 4), dtype=np.uint8)
    tw1 = _to_1k(tw)
    cap1 = _to_1k(layers["上衣2"]) if "上衣2" in layers else np.zeros((1024, 1024, 4), dtype=np.uint8)

    arm_m = (arm1[:, :, 3] > 30) | (under1[:, :, 3] > 128)
    ays = np.where(arm_m)[0]
    if len(ays) < 100:
        return {"bite_px": 0, "scar_px": 0, "ok": True}
    y_upper_end = int(ays.min() + 0.58 * max(1, int(ays.max() - ays.min())))
    upper_zone = np.zeros((1024, 1024), dtype=bool)
    upper_zone[:y_upper_end, :] = True

    uncovered = cap1[:, :, 3] < 160
    # 1. Internal/edge concavity bite carved into upper arm where raw `handwear` was solid and `上衣2` doesn't cover it
    closed_arm = cv2.morphologyEx(arm_m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 128
    bite_m = upper_zone & closed_arm & (~arm_m) & (raw_hw[:, :, 3] > 140) & uncovered & (tw1[:, :, 3] > 120)
    # Also catch exposed arm pixels missing vs orig
    d_hw = np.linalg.norm(orig1[:, :, :3].astype(np.float32) - raw_hw[:, :, :3].astype(np.float32), axis=-1)
    d_tw = np.linalg.norm(orig1[:, :, :3].astype(np.float32) - tw1[:, :, :3].astype(np.float32), axis=-1)
    miss_exposed = upper_zone & (orig1[:, :, 3] > 150) & (raw_hw[:, :, 3] > 160) & (arm1[:, :, 3] < 40) & uncovered & ((d_hw + 16.0) < d_tw) & (d_hw < 42.0)
    bite_all = cv2.morphologyEx((bite_m | miss_exposed).astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
    bite_px = int(bite_all.sum())

    # 2. Dark black cut-border scars on `腕` sitting exposed over bright `上衣` where BOTH orig and raw_hw are bright (>=145)!
    lum_arm = arm1[:, :, :3].astype(np.float32).mean(axis=-1)
    lum_tw = tw1[:, :, :3].astype(np.float32).mean(axis=-1)
    lum_orig = orig1[:, :, :3].astype(np.float32).mean(axis=-1)
    lum_raw = raw_hw[:, :, :3].astype(np.float32).mean(axis=-1)
    scar_m = (
        upper_zone
        & (arm1[:, :, 3] > 35)
        & uncovered
        & (tw1[:, :, 3] > 140)
        & (lum_tw > 125.0)
        & (lum_orig > 135.0)
        & (lum_raw > 145.0)
        & (lum_arm < 45.0)
    )
    scar_m = cv2.morphologyEx(scar_m.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 128
    scar_px = int(scar_m.sum())
    if bite_px > 140 or scar_px > 35:
        save_crop(bite_all | scar_m, arm1, audit / f"{cid}_arm_upper_bite.png")
    return {"bite_px": bite_px, "scar_px": scar_px, "ok": (bite_px <= 140) and (scar_px <= 35)}


def check_bust_cups_geometry(
    cid: str,
    layers: dict[str, np.ndarray],
    audit: Path,
    bust_cups_override: dict | None = None,
) -> dict:
    """Assert bust cup circles stay inside non-arm torso contour, do not overlap exposed arms, and sit at anatomical chest height."""
    entry = CHARS_CFG.get(cid) or {}
    if entry.get("bust_physics") is False:
        return {"protrude_px": 0.0, "arm_ov": 0.0, "cy_ratio": 0.0, "ok": True, "skipped": "bust_physics=false"}
    bc = bust_cups_override
    if bc is None:
        for cand in (ROUTE_B / "psd" / f"{cid}.build_manifest.json", ROUTE_B / "stage" / f"{cid}.rig_manifest.json"):
            if cand.exists():
                data = json.loads(cand.read_text("utf-8"))
                if data.get("bust_physics") is False:
                    return {"protrude_px": 0.0, "arm_ov": 0.0, "cy_ratio": 0.0, "ok": True, "skipped": "bust_physics=false"}
                if data.get("bust_cups"):
                    bc = data["bust_cups"]
                    break
    if not bc or "r" not in bc or "l" not in bc:
        return {"protrude_px": 0.0, "arm_ov": 0.0, "cy_ratio": 0.0, "ok": True, "skipped": "no bust_cups"}

    tw, face = layers.get("上衣"), layers.get("顔")
    if tw is None or face is None:
        return {"protrude_px": 0.0, "arm_ov": 0.0, "cy_ratio": 0.0, "ok": True, "skipped": "no 上衣/顔"}
    tw1 = _to_1k(tw)
    arm1 = _to_1k(layers["腕"]) if "腕" in layers else np.zeros((1024, 1024, 4), dtype=np.uint8)
    cap1 = _to_1k(layers["上衣2"]) if "上衣2" in layers else np.zeros((1024, 1024, 4), dtype=np.uint8)
    face1 = _to_1k(face)
    canvas = float(bc.get("canvas", 2048))
    s = 1024.0 / canvas
    r = [v * s for v in bc["r"]]
    l = [v * s for v in bc["l"]]
    chest_cx = float(bc.get("chestCx", 0.5 * (bc["r"][0] + bc["l"][0]))) * s
    chest_cy = float(bc.get("chestCy", 0.5 * (bc["r"][1] + bc["l"][1]))) * s
    shoulder_y = float(bc.get("shoulderY", chest_cy / s - 220)) * s

    # Non-arm torso mask: solid `上衣` excluding exposed `腕` (where `上衣2` doesn't cover `腕`)
    # AND excluding lateral bare shoulder skin (`|x - chest_cx| >= 0.48 * fw` in upper chest — never catches central cleavage!)
    exposed_arm = (arm1[:, :, 3] > 120) & (cap1[:, :, 3] < 120)
    fys, fxs = np.where(face1[:, :, 3] > 120)
    fh = float(fys.max() - fys.min()) if len(fys) > 20 else 200.0
    fw = float(fxs.max() - fxs.min()) if len(fxs) > 20 else 180.0
    yy, xx = np.mgrid[0:1024, 0:1024]
    fc_s = face1[:, :, 3] > 180
    bare_lat_skin = np.zeros((1024, 1024), dtype=bool)
    if np.any(fc_s):
        fc_lab = cv2.cvtColor(face1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        sk_ab = np.median(fc_lab[fc_s, 1:3], axis=0)
        tw_lab = cv2.cvtColor(tw1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        tw_hsv = cv2.cvtColor(tw1[:, :, :3], cv2.COLOR_RGB2HSV)
        tw_f = tw1[:, :, :3].astype(np.float32)
        tw_sk = (
            (tw1[:, :, 3] > 120)
            & (np.linalg.norm(tw_lab[:, :, 1:3] - sk_ab[None, None, :], axis=-1) < 15.0)
            & (tw_f[:, :, 0] > tw_f[:, :, 1] + 5.0)
            & (tw_f[:, :, 0] > tw_f[:, :, 2] + 9.0)
            & (tw_lab[:, :, 0] > 118.0)
            & (tw_hsv[:, :, 1] < 82)
            & (np.abs(xx - chest_cx) >= 0.48 * fw)
            & (yy <= chest_cy + 18.0)
        )
        # Keep only skin connected laterally to exposed upper arm (distinguishes bare shoulders from sleeveless chest cutouts)
        arm_dil = cv2.dilate(exposed_arm.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1) > 128
        n_sk, sk_lbl, _, _ = cv2.connectedComponentsWithStats(tw_sk.astype(np.uint8), connectivity=8)
        for k_sk in range(1, n_sk):
            c_sk = sk_lbl == k_sk
            if np.any(c_sk & arm_dil):
                bare_lat_skin |= c_sk
    arm_or_sh = exposed_arm | bare_lat_skin
    torso_m = (tw1[:, :, 3] > 120) & (~arm_or_sh)
    cy_i = int(round(chest_cy))
    band = torso_m[max(0, cy_i - 14) : min(1024, cy_i + 15), :]
    col = band.any(axis=0).astype(np.uint8)
    n_c, _, st_c, _ = cv2.connectedComponentsWithStats(col[None, :], connectivity=8)
    tx0, tx1 = 0.0, 1024.0
    best_dist = 1e9
    for k in range(1, n_c):
        x0k = float(st_c[k, cv2.CC_STAT_LEFT])
        wk = float(st_c[k, cv2.CC_STAT_WIDTH])
        if wk < 40.0:
            continue
        x1k = x0k + wk
        d = 0.0 if (x0k <= chest_cx <= x1k) else min(abs(chest_cx - x0k), abs(chest_cx - x1k))
        if d < best_dist:
            best_dist = d
            tx0, tx1 = x0k, x1k

    protrude_l = max(0.0, tx0 - (r[0] - r[2]))
    protrude_r = max(0.0, (l[0] + l[2]) - tx1)
    protrude_px = round(max(protrude_l, protrude_r), 1)

    # Measure fraction of each cup ellipse area landing on exposed `腕`/bare-shoulder or non-torso background
    max_arm_ov = 0.0
    max_out_ov = 0.0
    for cx, cy, rx, ry in (r, l):
        ell = (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2) <= 1.0
        area = max(1, int(ell.sum()))
        max_arm_ov = max(max_arm_ov, float((ell & arm_or_sh).sum()) / area)
        max_out_ov = max(max_out_ov, float((ell & (~torso_m)).sum()) / area)

    chin_y = float(fys.max()) if len(fys) > 20 else 340.0
    # Check if chest_cy drops below true bust protrusion into lower ribs/waist:
    # on a tapered torso, chest_cy should stay above the narrowest waist by >= 0.14*fh AND within shoulder+0.92*fh
    cy_from_sh = round((chest_cy - shoulder_y) / max(fh, 1.0), 3)
    ok = (protrude_px <= 14.0) and (max_arm_ov <= 0.06) and (max_out_ov <= 0.16) and (0.38 <= cy_from_sh <= 0.92)
    if not ok:
        vis = tw1[:, :, :3].copy()
        cv2.line(vis, (int(tx0), 0), (int(tx0), 1023), (0, 255, 120), 2)
        cv2.line(vis, (int(tx1), 0), (int(tx1), 1023), (0, 255, 120), 2)
        for cx, cy, rx, ry in (r, l):
            cv2.ellipse(vis, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (255, 80, 180), 2)
        Image.fromarray(vis[max(0, cy_i - 220) : min(1024, cy_i + 220), max(0, int(tx0) - 160) : min(1024, int(tx1) + 160)]).save(
            audit / f"{cid}_bust_cups.png"
        )
    return {
        "protrude_px": protrude_px,
        "arm_ov": round(max_arm_ov, 3),
        "out_ov": round(max_out_ov, 3),
        "cy_from_sh": cy_from_sh,
        "tx": [int(tx0), int(tx1)],
        "ok": ok,
    }


def check_sleeveless_double_skin(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Gate 22: Catch duplicated sleeveless bare-shoulder/armpit skin on stationary `上衣` overlapping moving `腕`."""
    tw, hw, face = layers.get("上衣"), layers.get("腕"), layers.get("顔")
    if tw is None or hw is None or face is None:
        return {"px": 0, "ok": True, "skipped": "missing 上衣/腕/顔"}
    tw1, hw1, fc1 = _to_1k(tw), _to_1k(hw), _to_1k(face)
    nk1 = _to_1k(layers["首"]) if "首" in layers else np.zeros((1024, 1024, 4), dtype=np.uint8)
    fc_s = fc1[:, :, 3] > 180
    fys, fxs = np.where(fc_s)
    if len(fxs) < 20:
        return {"px": 0, "ok": True}
    fw = float(fxs.max() - fxs.min())
    fcx = 0.5 * float(fxs.min() + fxs.max())
    nys, nxs = np.where(nk1[:, :, 3] > 120)
    ncx = 0.5 * float(nxs.min() + nxs.max()) if len(nxs) >= 20 else fcx

    fc_lab = cv2.cvtColor(fc1[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    sk_ab = np.median(fc_lab[fc_s, 1:3], axis=0)

    def _sk(arr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2HSV)
        rgb = arr[:, :, :3].astype(np.float32)
        return (
            (arr[:, :, 3] > 35)
            & (np.linalg.norm(lab[:, :, 1:3] - sk_ab[None, None, :], axis=-1) < 18.0)
            & (rgb[:, :, 0] > rgb[:, :, 1] + 4.0)
            & (rgb[:, :, 0] > rgb[:, :, 2] + 8.0)
            & (lab[:, :, 0] > 105.0)
            & (hsv[:, :, 1] < 92)
        )

    tw_sk = _sk(tw1)
    hw_sk = _sk(hw1)
    tw_nonsk = (tw1[:, :, 3] > 140) & (~tw_sk)
    ov_sk = (
        tw_sk
        & hw_sk
        & (np.linalg.norm(tw1[:, :, :3].astype(np.float32) - hw1[:, :, :3].astype(np.float32), axis=-1) < 46.0)
    )
    if int(ov_sk.sum()) < 60:
        return {"px": 0, "ok": True}

    nk_dil = cv2.dilate((nk1[:, :, 3] > 120).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 128
    n_c, lbl, st_c, _ = cv2.connectedComponentsWithStats(tw_sk.astype(np.uint8), connectivity=8)
    bad_m = np.zeros((1024, 1024), dtype=bool)
    for k in range(1, n_c):
        area = int(st_c[k, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        comp = lbl == k
        ov_px = int((comp & ov_sk).sum())
        if ov_px < 60 or (float(ov_px) / float(area)) < 0.22:
            continue
        ys, xs = np.where(comp)
        if float(np.min(np.abs(xs - ncx))) < 0.18 * fw or int((comp & nk_dil).sum()) >= 20:
            continue
        y_top0 = int(ys.min())
        y_top1 = int(ys.min() + max(12, 0.35 * (ys.max() - ys.min())))
        is_left = float(xs.mean()) < ncx
        x_in = int(xs.max()) if is_left else int(xs.min())
        x_a, x_b = (x_in, int(ncx)) if is_left else (int(ncx), x_in)
        if x_b <= x_a + 6:
            continue
        row_g = tw_nonsk[y_top0 : y_top1 + 1, x_a : x_b + 1].sum(axis=1)
        if len(row_g) and float((row_g >= 14).mean()) >= 0.70:
            bad_m |= comp & ov_sk
    px = int(bad_m.sum())
    if px > 120:
        save_crop(bad_m, tw1, audit / f"{cid}_sleeveless_double_skin.png")
    return {"px": px, "ok": px <= 120}


def check_backhair_detached_arm_slivers(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Gate 23: Catch floating detached occluded back-hair slivers peeking behind swinging arms (`腕`)."""
    bh_names = [k for k in ("後髪", "後髪左束", "後髪右束") if k in layers]
    hw = layers.get("腕")
    if not bh_names or hw is None:
        return {"px": 0, "ok": True, "skipped": "missing back_hair or 腕"}
    hw1 = _to_1k(hw)
    occ = np.zeros((1024, 1024), dtype=bool)
    for k in ("上衣", "上衣2", "腕", "顔", "首", "下装", "外套前襟", "外套後擺", "領飾", "前髪", "左横髪", "右横髪"):
        if k in layers:
            occ |= _to_1k(layers[k])[:, :, 3] > 25
    hw_near = cv2.dilate((hw1[:, :, 3] > 35).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 128

    bad_m = np.zeros((1024, 1024), dtype=bool)
    for k in bh_names:
        bh1 = _to_1k(layers[k])
        m = bh1[:, :, 3] > 20
        n_c, lbl, st_c, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n_c <= 2:
            continue
        main_id = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
        for cid_cc in range(1, n_c):
            if cid_cc == main_id:
                continue
            area = int(st_c[cid_cc, cv2.CC_STAT_AREA])
            if area < 120 or area >= 1800:
                continue
            comp = lbl == cid_cc
            vis_ov = int((comp & (~occ)).sum())
            if (float(vis_ov) / float(area)) < 0.12 and int((comp & hw_near).sum()) >= 60:
                bad_m |= comp
    px = int(bad_m.sum())
    if px > 120:
        bh_u = np.zeros((1024, 1024, 4), dtype=np.uint8)
        for k in bh_names:
            b1 = _to_1k(layers[k])
            ms = b1[:, :, 3] > bh_u[:, :, 3]
            bh_u[ms] = b1[ms]
        save_crop(bad_m, bh_u, audit / f"{cid}_backhair_arm_sliver.png")
    return {"px": px, "ok": px <= 120}


SKIP_NON_REST_LAYERS = {
    "上唇", "下唇", "口腔", "上歯", "舌", "口腔底", "上唇线", "下唇线", "頬紅", "顔影",
    "左目閉じ", "右目閉じ", "左目閉", "右目閉", "左笑顔目", "右笑顔目",
}


def check_orig_rest_fidelity(
    cid: str,
    layers: dict[str, np.ndarray],
    order: list[str],
    audit: Path,
) -> dict:
    """Gate 24: Compare static rest PSD composite against `orig` on exposed garment/back-hair interior.

    Catches two real-world regressions that single-layer edge checks miss:
      1. Large blurred/smeared or color-washed patches on exposed `上衣`/`上衣2`/`後髪*` interior
         (e.g. underlap Gaussian blur overwriting shoulder emblems/gold patterns or garment edges).
      2. Enclosed transparent holes punched inside opaque `orig` hair/clothing (e.g. bright silver
         hair highlights misclassified as enclosed white background gaps).
    """
    cfg = CHARS_CFG.get(cid) or {}
    orig_p = ROUTE_B / cfg["orig"] if cfg.get("orig") else (ROUTE_B / "seethrough_v4" / "rgba" / f"{cid}_rgba.png")
    if not orig_p.exists():
        return {"cc45": 0, "hole": 0, "ok": True, "skipped": "missing orig"}

    comp = np.zeros((1024, 1024, 4), dtype=np.float32)
    top_l = np.full((1024, 1024), -1, dtype=np.int32)
    face_m = np.zeros((1024, 1024), dtype=bool)
    names: list[str] = []
    for nm in order:
        if nm in SKIP_NON_REST_LAYERS or ("閉" in nm and nm != "閉口"):
            continue
        arr = layers.get(nm)
        if arr is None:
            continue
        sub = _to_1k(arr).astype(np.float32)
        idx = len(names)
        names.append(nm)
        if nm in ("顔", "左目白", "右目白", "左瞳", "右瞳", "左まつ毛", "右まつ毛", "閉口"):
            face_m |= sub[:, :, 3] > 20
        sa = sub[:, :, 3:4] / 255.0
        da = comp[:, :, 3:4] / 255.0
        oa = sa + da * (1.0 - sa)
        comp[:, :, :3] = (sub[:, :, :3] * sa + comp[:, :, :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-5)
        comp[:, :, 3] = oa[:, :, 0] * 255.0
        top_l[sub[:, :, 3] > 180] = idx

    orig_1k = np.array(Image.open(orig_p).convert("RGBA").resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
    rgb_diff = np.linalg.norm(comp[:, :, :3] - orig_1k[:, :, :3], axis=-1)
    fg = (cv2.erode((orig_1k[:, :, 3] > 230).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (comp[:, :, 3] > 180) & (~face_m)

    tw_ids = [i for i, nm in enumerate(names) if nm in ("上衣", "上衣2", "後髪", "後髪左束", "後髪右束")]
    on_tw_bh = np.isin(top_l, tw_ids) & fg
    bad45 = on_tw_bh & (rgb_diff > 45.0)
    n45, _, st45, _ = cv2.connectedComponentsWithStats(bad45.astype(np.uint8), connectivity=8)
    max_cc45 = max((int(st45[k, cv2.CC_STAT_AREA]) for k in range(1, n45)), default=0)

    comp_solid = (comp[:, :, 3] > 120).astype(np.uint8)
    ff = comp_solid.copy()
    cv2.floodFill(ff, np.zeros((1026, 1026), np.uint8), (0, 0), 2)
    eh = (ff == 0) & (orig_1k[:, :, 3] > 220) & (~face_m)
    neh, _, steh, _ = cv2.connectedComponentsWithStats(eh.astype(np.uint8), connectivity=8)
    max_eh = max((int(steh[k, cv2.CC_STAT_AREA]) for k in range(1, neh)), default=0)

    ok = max_cc45 <= 1050 and max_eh <= 750
    if not ok:
        save_crop(bad45 | eh, np.clip(comp, 0, 255).astype(np.uint8), audit / f"{cid}_orig_fidelity.png")
    return {"cc45": max_cc45, "hole": max_eh, "ok": ok}


def check_arm_underlay_seam(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    """Gate 25: Catch 1-3px transparent trenches inside `腕2` and dark cut-edge stitch lines along the `腕`/`腕2` seam."""
    arm, arm2 = layers.get("腕"), layers.get("腕2")
    if arm is None or arm2 is None:
        return {"trench_a2": 0, "trench_fused": 0, "dark_stitch": 0, "ok": True, "skipped": "no 腕 or 腕2"}
    H, W = arm.shape[:2]
    raw_hw = load_raw(cid, "handwear", (W, H))
    if raw_hw is None:
        return {"trench_a2": 0, "trench_fused": 0, "dark_stitch": 0, "ok": True, "skipped": "no raw handwear"}
    raw_ob = load_raw(cid, "objects", (W, H))
    if raw_ob is not None:
        oa_r = raw_ob[:, :, 3:4].astype(np.float32) / 255.0
        ha_r = raw_hw[:, :, 3:4].astype(np.float32) / 255.0
        fa_r = np.clip(oa_r + ha_r * (1.0 - oa_r), 0.0, 1.0)
        fr_r = (raw_ob[:, :, :3].astype(np.float32) * oa_r + raw_hw[:, :, :3].astype(np.float32) * ha_r * (1.0 - oa_r)) / np.maximum(fa_r, 1e-5)
        raw_hw = np.concatenate([np.clip(fr_r, 0, 255), np.clip(fa_r * 255.0, 0, 255)], axis=-1).astype(np.uint8)
    sc = W / 1024.0
    k_cl = int(round(5 * sc)) | 1
    k_er = int(round(3 * sc)) | 1
    a2 = (arm2[:, :, 3] > 60).astype(np.uint8)
    cl2 = cv2.morphologyEx(a2, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))) > 0
    cl2_in = cv2.erode(cl2.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))) > 0
    trench_a2 = cl2_in & (arm2[:, :, 3] < 80) & (raw_hw[:, :, 3] > 180)

    sa = arm[:, :, 3:4].astype(np.float32) / 255.0
    da = arm2[:, :, 3:4].astype(np.float32) / 255.0
    oa = sa + da * (1.0 - sa)
    fused_a = oa[:, :, 0] * 255.0
    fused_rgb = (arm[:, :, :3].astype(np.float32) * sa + arm2[:, :, :3].astype(np.float32) * da * (1.0 - sa)) / np.maximum(oa, 1e-5)
    f_cl = cv2.morphologyEx((fused_a > 60).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))) > 0
    f_cl_in = cv2.erode(f_cl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er))) > 0
    near_a2 = cv2.dilate(cl2.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))) > 0
    trench_fused = f_cl_in & near_a2 & (fused_a < 160.0) & (raw_hw[:, :, 3] > 180)

    k_edge = int(round(4 * sc)) | 1
    arm_m = (arm[:, :, 3] > 128).astype(np.uint8)
    arm_edge = (cv2.dilate(arm_m, np.ones((k_edge, k_edge), np.uint8)) > 0) & (cv2.erode(arm_m, np.ones((k_edge, k_edge), np.uint8)) == 0)
    seam_zone = arm_edge & cl2_in & (raw_hw[:, :, 3] > 180)
    lum_f = fused_rgb.mean(axis=-1)
    lum_r = raw_hw[:, :, :3].astype(np.float32).mean(axis=-1)
    dark_stitch = seam_zone & ((lum_r - lum_f) > 35.0) & (lum_r > 90.0)

    t2_px = int(trench_a2.sum())
    tf_px = int(trench_fused.sum())
    ds_px = int(dark_stitch.sum())
    max_t2 = int(round(8 * sc * sc))
    max_tf = int(round(16 * sc * sc))
    max_ds = int(round(12 * sc * sc))
    ok = (t2_px <= max_t2) and (tf_px <= max_tf) and (ds_px <= max_ds)
    if not ok:
        save_crop(trench_a2 | trench_fused | dark_stitch, np.clip(fused_rgb, 0, 255).astype(np.uint8), audit / f"{cid}_arm_underlay_seam.png")
    return {"trench_a2": t2_px, "trench_fused": tf_px, "dark_stitch": ds_px, "ok": ok}


def check_topwear_neck_ghost(cid: str, layers: dict[str, np.ndarray], order: list[str], audit: Path) -> dict:
    nk, tw = layers.get("首"), layers.get("上衣")
    if nk is None or tw is None or "上衣" not in order or "首" not in order or order.index("上衣") <= order.index("首"):
        return {"smudge_px": 0, "kept_bc_px": 0, "ok": True, "skipped": "no topwear above neck"}
    orig_rel = CHARS_CFG.get(cid, {}).get("orig")
    if not orig_rel or not (ROUTE_B / orig_rel).exists():
        return {"smudge_px": 0, "kept_bc_px": 0, "ok": True, "skipped": "no orig"}
    H, W = nk.shape[:2]
    orig = np.asarray(Image.open(ROUTE_B / orig_rel).convert("RGBA").resize((W, H), Image.LANCZOS))
    raw_tw = load_raw(cid, "topwear", (W, H))
    above_tw = np.zeros((H, W), dtype=bool)
    for nm in order[order.index("上衣") + 1 :]:
        above_tw |= layers[nm][:, :, 3] > 60
    d_nk = np.linalg.norm(nk[:, :, :3].astype(np.float32) - orig[:, :, :3].astype(np.float32), axis=-1)
    ta = tw[:, :, 3:4].astype(np.float32) / 255.0
    comp = tw[:, :, :3].astype(np.float32) * ta + nk[:, :, :3].astype(np.float32) * (1.0 - ta)
    d_comp = np.linalg.norm(comp - orig[:, :, :3].astype(np.float32), axis=-1)
    sc = W / 1024.0
    k_open = int(round(3 * sc)) | 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    smudge = (nk[:, :, 3] > 200) & (tw[:, :, 3] > 20) & (~above_tw) & (orig[:, :, 3] > 200) & (d_nk < 28.0) & (d_comp > 28.0)
    smudge = cv2.morphologyEx(smudge.astype(np.uint8), cv2.MORPH_OPEN, kern) > 0
    kept_bc = np.zeros((H, W), dtype=bool)
    if raw_tw is not None:
        d_raw_tw = np.linalg.norm(raw_tw[:, :, :3].astype(np.float32) - orig[:, :, :3].astype(np.float32), axis=-1)
        kept_bc = (nk[:, :, 3] > 200) & (tw[:, :, 3] > 128) & (~above_tw) & (orig[:, :, 3] > 200) & (d_nk < 32.0) & (d_raw_tw > 55.0) & (raw_tw[:, :, 3] > 128)
        kept_bc = cv2.morphologyEx(kept_bc.astype(np.uint8), cv2.MORPH_OPEN, kern) > 0
    sm_px, bc_px = int(smudge.sum()), int(kept_bc.sum())
    max_sm = int(round(90 * sc * sc))
    max_bc = int(round(60 * sc * sc))
    ok = (sm_px <= max_sm) and (bc_px <= max_bc)
    if not ok:
        save_crop(smudge | kept_bc, np.clip(comp, 0, 255).astype(np.uint8), audit / f"{cid}_tw_neck_ghost.png")
    return {"smudge_px": sm_px, "kept_bc_px": bc_px, "ok": ok}


def check_headwear_midline_split(cid: str, layers: dict[str, np.ndarray], audit: Path) -> dict:
    rh, lh = layers.get("右頭飾"), layers.get("左頭飾")
    if rh is None or lh is None:
        return {"seam_px": 0, "ok": True}
    H, W = rh.shape[:2]
    sc = W / 1024.0
    k = int(round(6 * sc)) | 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    r_m = rh[:, :, 3] > 20
    l_m = lh[:, :, 3] > 20
    touch = (cv2.dilate(r_m.astype(np.uint8), kern) > 0) & l_m
    seam_px = int(touch.sum())
    if seam_px > 0:
        save_crop(touch, np.maximum(rh, lh), audit / f"{cid}_headwear_split.png")
    return {"seam_px": seam_px, "ok": seam_px == 0}


def check_garment_hair_sandwich(order: list[str]) -> dict:
    bh_idxs = [i for i, nm in enumerate(order) if nm.startswith("後髪")]
    if not bh_idxs:
        return {"below_bh": [], "ok": True}
    bh_top = max(bh_idxs)
    torso_layers = {"上衣", "上衣_後", "上衣2", "下装", "領飾"}
    below = [nm for i, nm in enumerate(order) if nm in torso_layers and i < bh_top]
    return {"below_bh": below, "ok": len(below) == 0}


def run(cid: str, psd_path: Path, audit: Path) -> dict:
    layers, order = load_layers(psd_path)
    res = {
        "flush_cut": check_flush_cut(cid, layers, audit),
        "accessory_leak": check_accessory_leak(cid, layers, order, audit),
        "backhair_slivers": check_backhair_slivers(cid, layers, order, audit),
        "sleeve_box_cut": check_sleeve_cap_box_cut(cid, layers, audit),
        "collar_vcut": check_collar_vertical_cut(cid, layers, audit),
        "hand_under_holes": check_hand_under_holes(cid, layers, audit),
        "eyelash_bloat": check_eyelash_crease_bloat(cid, layers, audit),
        "eyelash_clean": check_eyelash_cleanliness(cid, layers, audit),
        "neck_horn": check_neck_horizontal_flare(cid, layers, audit),
        "neck_top_flare": check_neck_top_flare(cid, layers, audit),
        "neck_smudge": check_neck_black_smudge(cid, layers, audit),
        "backhair_hole": check_backhair_center_hole(cid, layers, audit),
        "chin_notches": check_chin_contour_notches(cid, layers, audit),
        "hair_white_fringe": check_dark_hair_white_fringe(cid, layers, audit),
        "empty_bg_slivers": check_empty_bg_slivers(cid, layers, audit),
        "neck_jaw_bite": check_neck_jaw_bite(cid, layers, audit),
        "jawline_skirt": check_jawline_skirt(cid, layers, audit),
        "headwear_hair_ghost": check_headwear_hair_ghost(cid, layers, audit),
        "topwear_over": check_topwear_over_integrity(cid, layers, audit),
        "arm_upper_bite": check_arm_upper_bite(cid, layers, audit),
        "bust_cups": check_bust_cups_geometry(cid, layers, audit),
        "sleeveless_double_skin": check_sleeveless_double_skin(cid, layers, audit),
        "backhair_arm_slivers": check_backhair_detached_arm_slivers(cid, layers, audit),
        "orig_rest_fidelity": check_orig_rest_fidelity(cid, layers, order, audit),
        "arm_underlay_seam": check_arm_underlay_seam(cid, layers, audit),
        "tw_neck_ghost": check_topwear_neck_ghost(cid, layers, order, audit),
        "hw_midline_split": check_headwear_midline_split(cid, layers, audit),
        "garment_z_order": check_garment_hair_sandwich(order),
    }
    res["ok"] = all(v.get("ok", True) for v in res.values() if isinstance(v, dict))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chars", nargs="+", required=True)
    ap.add_argument("--psd", help="Check this PSD instead of psd/<char>.psd (one character only)")
    ap.add_argument("--audit-dir", default="/tmp/gate_audit")
    ap.add_argument("--out-json", default="/tmp/gate_audit/layer_integrity_report.json")
    args = ap.parse_args()
    audit = Path(args.audit_dir)
    audit.mkdir(parents=True, exist_ok=True)
    report = {}
    for cid in args.chars:
        psd_path = Path(args.psd) if args.psd else ROUTE_B / "psd" / f"{cid}.psd"
        report[cid] = run(cid, psd_path, audit)
        r = report[cid]
        print(f"[layer-integrity] {cid}: {'PASS' if r['ok'] else 'FAIL'}  "
              f"flush_cut={r['flush_cut'].get('px')}  accessory_leak={r['accessory_leak'].get('px')}  "
              f"backhair_slivers={r['backhair_slivers'].get('px')}  sleeve_box_cut={r['sleeve_box_cut'].get('max_run')}  "
              f"collar_vcut={r['collar_vcut'].get('max_run')}  hand_holes={r['hand_under_holes'].get('px')}  "
              f"lash_ratio={r['eyelash_bloat'].get('max_ratio')}  lash_pink={r['eyelash_clean'].get('max_pink')}  "
              f"lash_soft={r['eyelash_clean'].get('max_u_soft')}/p85={r['eyelash_clean'].get('min_d_p85')}  "
              f"neck_horn={r['neck_horn'].get('max_horn_px')}  "
              f"neck_top_flare={r['neck_top_flare'].get('flare_px')}  neck_smudge={r['neck_smudge'].get('px')}  "
              f"bh_hole={r['backhair_hole'].get('hole_frac')}  "
              f"chin_notches={r['chin_notches'].get('notch_px')}  "
              f"hair_fringe={r['hair_white_fringe'].get('protrude_bright')}/{r['hair_white_fringe'].get('outer_edge_bright')}  "
              f"bg_slivers={r['empty_bg_slivers'].get('px')}({r['empty_bg_slivers'].get('layer')})  "
              f"neck_bite={r['neck_jaw_bite'].get('px')}  "
              f"jaw_skirt={r['jawline_skirt'].get('px')}  "
              f"hw_ghost={r['headwear_hair_ghost'].get('px')}  "
              f"top2={r['topwear_over'].get('n_cc')}cc/{r['topwear_over'].get('hole_px')}h/{r['topwear_over'].get('skin_px')}sk  "
              f"arm_bite={r['arm_upper_bite'].get('bite_px')}/{r['arm_upper_bite'].get('scar_px')}  "
              f"bust={r['bust_cups'].get('protrude_px')}px/{r['bust_cups'].get('arm_ov')}/{r['bust_cups'].get('cy_from_sh')}  "
              f"sl_dbl={r['sleeveless_double_skin'].get('px')}  bh_arm_slv={r['backhair_arm_slivers'].get('px')}  "
              f"orig_fid={r['orig_rest_fidelity'].get('cc45')}/{r['orig_rest_fidelity'].get('hole')}  "
              f"arm_seam={r['arm_underlay_seam'].get('trench_a2')}/{r['arm_underlay_seam'].get('trench_fused')}/{r['arm_underlay_seam'].get('dark_stitch')}  "
              f"neck_ghost={r['tw_neck_ghost'].get('smudge_px')}/{r['tw_neck_ghost'].get('kept_bc_px')}  "
              f"hw_split={r['hw_midline_split'].get('seam_px')}  "
              f"z_sand={len(r['garment_z_order'].get('below_bh', []))}", flush=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return 0 if all(r["ok"] for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
