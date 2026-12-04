from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage


@dataclass
class SeamGeometry:
    x0: int
    y0: int
    span: int
    xL: float
    xR: float
    yL: float
    yR: float
    mw: float
    seam_x: np.ndarray
    seam_y_center: np.ndarray
    seam_y_cut: np.ndarray
    skin_rgb: np.ndarray
    ink_rgb: np.ndarray
    lip_rgb: np.ndarray
    lip_strength: float
    chin_y: float


def _load_2048_rgba(p: Path) -> np.ndarray:
    im = Image.open(p).convert("RGBA")
    if im.size != (2048, 2048):
        im = im.resize((2048, 2048), Image.Resampling.LANCZOS)
    return np.array(im, dtype=np.uint8)


def _paste_head_2048(hd_dir: Path, name: str) -> np.ndarray:
    meta = json.loads((hd_dir / "head_crop_meta.json").read_text(encoding="utf-8"))
    x0, y0, x1, y1 = [int(v) * 2 for v in meta["box"]]
    bw, bh = x1 - x0, y1 - y0
    sub = np.array(
        Image.open(hd_dir / f"{name}.png").convert("RGBA").resize((bw, bh), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    canvas = np.zeros((2048, 2048, 4), dtype=np.uint8)
    canvas[y0:y1, x0:x1] = sub
    return canvas


def load_native_mouth_sources(
    orig_path: Path,
    psd_path: Path,
    seethrough_head_dir: Path | None = None,
    seethrough_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    orig_rgba = _load_2048_rgba(orig_path)
    psd = PSDImage.open(psd_path)
    face_canvas = np.zeros((2048, 2048, 4), dtype=np.uint8)
    close_hint = np.zeros((2048, 2048), dtype=bool)
    for l in psd.descendants():
        if l.is_group():
            continue
        if l.name == "顔":
            arr = np.array(l.topil().convert("RGBA"), dtype=np.uint8)
            x0, y0, x1, y1 = l.bbox
            face_canvas[y0:y1, x0:x1] = arr
        elif l.name == "閉口":
            arr = np.array(l.topil().convert("RGBA"), dtype=np.uint8)
            x0, y0, x1, y1 = l.bbox
            close_hint[y0:y1, x0:x1] |= arr[:, :, 3] > 120

    # Prefer localized See-through mouth mask over PSD `閉口` skin collar (which can feather down near chin).
    if seethrough_head_dir and (seethrough_head_dir / "mouth.png").exists():
        st_hint = _paste_head_2048(seethrough_head_dir, "mouth")[:, :, 3] > 28
        if int(st_hint.sum()) >= 40:
            close_hint = st_hint
    elif seethrough_dir and (seethrough_dir / "mouth.png").exists():
        st_hint = _load_2048_rgba(seethrough_dir / "mouth.png")[:, :, 3] > 28
        if int(st_hint.sum()) >= 40:
            close_hint = st_hint

    return orig_rgba[:, :, :3], face_canvas[:, :, :3], face_canvas[:, :, 3], close_hint


def detect_lip_seam(
    orig_rgb: np.ndarray,
    face_rgb: np.ndarray,
    face_alpha: np.ndarray,
    mouth_hint: np.ndarray,
) -> SeamGeometry:
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(mouth_hint.astype(np.uint8), connectivity=8)
    best_cc = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys_h, xs_h = np.where(lbl == best_cc)
    hx0, hx1 = int(xs_h.min()), int(xs_h.max())
    hy0, hy1 = int(ys_h.min()), int(ys_h.max())
    hcx = 0.5 * (hx0 + hx1)
    hcy = 0.5 * (hy0 + hy1)
    hw = max(float(hx1 - hx0), 50.0)

    span = int(round(max(hw * 2.8, 224.0)))
    span = min(span, 320)
    span += span % 2
    x0 = max(0, min(2048 - span, int(round(hcx - 0.5 * span))))
    y0 = max(0, min(2048 - span, int(round(hcy + 0.08 * span - 0.5 * span))))
    x1, y1 = x0 + span, y0 + span

    c_nat = orig_rgb[y0:y1, x0:x1].astype(np.float32)
    b_nat = face_rgb[y0:y1, x0:x1].astype(np.float32)
    fa_nat = (face_alpha[y0:y1, x0:x1] > 180).astype(np.uint8)
    face_in = cv2.erode(fa_nat * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 128

    S = 2
    H = span * S
    c = cv2.resize(c_nat, (H, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)
    b = cv2.resize(b_nat, (H, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 255)
    fi = cv2.resize(face_in.astype(np.uint8) * 255, (H, H), interpolation=cv2.INTER_NEAREST) > 128

    hint_roi = cv2.resize(
        (lbl[y0:y1, x0:x1] == best_cc).astype(np.uint8) * 255, (H, H), interpolation=cv2.INTER_NEAREST
    ) > 128
    search = cv2.dilate(hint_roi.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 29))) > 128
    search &= fi
    search[: max(0, int((hy0 - y0 - 14) * S)), :] = False

    ring = (
        cv2.dilate(search.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 128
    ) & (~search) & fi
    if int(ring.sum()) > 100:
        bias = np.clip(np.median(c[ring] - b[ring], axis=0), -18.0, 18.0)
    else:
        bias = np.zeros(3, dtype=np.float32)
    b_adj = np.clip(b + bias[None, None, :], 0.0, 255.0)

    diff = np.abs(c - b_adj).max(axis=-1)
    dark = np.clip(b_adj.mean(axis=-1) - c.mean(axis=-1), 0.0, 255.0)
    dark_s = cv2.GaussianBlur(dark, (0, 0), 0.65 * S)
    diff_s = cv2.GaussianBlur(diff, (0, 0), 0.85 * S)

    m = (diff_s > 9.5) & search
    n_mc, mlbl, mst, mcen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n_mc > 1:
        hc_x = (hcx - x0) * S
        hc_y = (hcy - y0) * S
        best_k, best_sc = 1, -1.0
        for ki in range(1, n_mc):
            area_k = float(mst[ki, cv2.CC_STAT_AREA])
            d_k = float(np.hypot(mcen[ki][0] - hc_x, mcen[ki][1] - hc_y))
            sc_k = area_k / (1.0 + (d_k / (35.0 * S)) ** 2)
            if sc_k > best_sc:
                best_sc, best_k = sc_k, ki
        m = mlbl == best_k

    p99_dark = float(np.percentile(dark_s[m], 99)) if np.any(m) else 40.0
    ink_core = (dark_s > max(10.0, 0.16 * p99_dark)) & m
    ink_bridged = cv2.morphologyEx(
        ink_core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((S * 2, S * 7), np.uint8)
    ).astype(bool)
    ink_soft = (dark_s > max(6.5, 0.095 * p99_dark)) & m
    ink_dil = cv2.dilate(ink_bridged.astype(np.uint8), np.ones((S * 3, S * 5), np.uint8)).astype(bool)
    ink = ink_bridged | (ink_soft & ink_dil)

    xs_i = np.where(ink.any(axis=0))[0]
    xL_s, xR_s = int(xs_i.min()), int(xs_i.max())
    ys_m = np.where(m.any(axis=1))[0]
    ys0, ys1 = int(ys_m.min()), int(ys_m.max())

    ink_band = cv2.dilate(ink.astype(np.uint8), np.ones((S * 3, S * 3), np.uint8)).astype(bool)
    cost = -dark_s.copy()
    cost[~ink_band] += 75.0
    sub = cost[ys0 : ys1 + 1, xL_s : xR_s + 1]
    hh, ww = sub.shape
    acc = sub.copy()
    bp = np.zeros((hh, ww), dtype=np.int32)
    step_pen = 1.6
    for x in range(1, ww):
        prev = acc[:, x - 1]
        c_up = np.roll(prev, 1) + step_pen
        c_up[0] = 1e9
        c_dn = np.roll(prev, -1) + step_pen
        c_dn[-1] = 1e9
        c_u2 = np.roll(prev, 2) + step_pen * 3.0
        c_u2[:2] = 1e9
        c_d2 = np.roll(prev, -2) + step_pen * 3.0
        c_d2[-2:] = 1e9
        cand = np.stack([c_u2, c_up, prev, c_dn, c_d2], axis=0)
        j = np.argmin(cand, axis=0)
        bp[:, x] = j - 2
        acc[:, x] += cand[j, np.arange(hh)]

    y_end = int(np.argmin(acc[:, -1]))
    path = [y_end]
    for x in range(ww - 1, 0, -1):
        y_end = y_end + int(bp[y_end, x])
        path.append(y_end)
    seam_c = np.array(path[::-1], dtype=np.float32) + float(ys0)
    seam_c = cv2.GaussianBlur(seam_c[None, :], (0, 0), 0.9 * S)[0]

    delta_below = np.zeros(ww, dtype=np.float32)
    for i in range(ww):
        xi = xL_s + i
        yc = int(round(float(seam_c[i])))
        peak = max(float(dark_s[yc, xi]), 1.0)
        thr = peak * 0.48
        d_px = 0.75 * S
        for dy in range(1, int(round(2.4 * S)) + 1):
            yy = min(H - 1, yc + dy)
            if float(dark_s[yy, xi]) <= thr:
                prev_v = float(dark_s[yy - 1, xi])
                cur_v = float(dark_s[yy, xi])
                frac = (prev_v - thr) / max(prev_v - cur_v, 1e-4)
                d_px = (dy - 1) + float(np.clip(frac, 0.0, 1.0))
                break
        else:
            d_px = 1.65 * S
        delta_below[i] = np.clip(d_px, 0.55 * S, 1.75 * S)
    delta_below = cv2.GaussianBlur(delta_below[None, :], (0, 0), 2.2 * S)[0]
    t_arr = np.linspace(0.0, 1.0, ww, dtype=np.float32)
    corner_taper = np.clip(np.minimum(t_arr, 1.0 - t_arr) / 0.12, 0.35, 1.0)
    seam_cut = seam_c + delta_below * corner_taper

    seam_x_nat = x0 + (np.arange(xL_s, xR_s + 1, dtype=np.float32) + 0.5) / S
    seam_yc_nat = y0 + (seam_c + 0.5) / S
    seam_ycut_nat = y0 + (seam_cut + 0.5) / S

    xL = float(seam_x_nat[0])
    xR = float(seam_x_nat[-1])
    yL = float(seam_ycut_nat[0])
    yR = float(seam_ycut_nat[-1])
    mw = max(xR - xL, 20.0)

    skin_rgb = np.median(c[ring], axis=0) if int(ring.sum()) > 50 else np.median(b_adj[fi], axis=0)
    ink_rgb = np.median(c[ink_core], axis=0) if int(ink_core.sum()) > 10 else skin_rgb * 0.45

    yy_g, xx_g = np.mgrid[0:H, 0:H].astype(np.float32)
    seam_full = np.interp(np.arange(H, dtype=np.float32), np.arange(xL_s, xR_s + 1, dtype=np.float32), seam_cut)
    sd = yy_g - seam_full[None, :]
    in_mx = (xx_g >= xL_s + 0.12 * (xR_s - xL_s)) & (xx_g <= xR_s - 0.12 * (xR_s - xL_s))
    lo_lip_band = in_mx & (sd >= 0.8 * S) & (sd <= 0.24 * mw * S) & (~ink_core)
    lip_chroma = np.clip((c[:, :, 0] - c[:, :, 1]) - (skin_rgb[0] - skin_rgb[1]), 0.0, 255.0)
    lip_dark = np.clip(skin_rgb.mean() - c.mean(axis=-1), 0.0, 255.0)
    lip_sig = np.maximum(lip_chroma * 1.4, lip_dark * 0.7)
    if int(lo_lip_band.sum()) > 20:
        p85 = float(np.percentile(lip_sig[lo_lip_band], 85))
        lip_strength = float(np.clip((p85 - 8.0) / 26.0, 0.0, 1.0))
        lip_px = c[lo_lip_band & (lip_sig >= max(8.0, float(np.percentile(lip_sig[lo_lip_band], 65))))]
        lip_rgb = np.median(lip_px, axis=0) if len(lip_px) > 10 else skin_rgb * np.array([0.92, 0.76, 0.74], dtype=np.float32)
    else:
        lip_strength = 0.0
        lip_rgb = skin_rgb * np.array([0.92, 0.76, 0.74], dtype=np.float32)

    cx_col = int(round(0.5 * (xL + xR))) - x0
    fa_col = np.where(face_in[:, np.clip(cx_col, 0, span - 1)])[0]
    chin_y = float(y0 + (int(fa_col.max()) if len(fa_col) else span - 8))

    return SeamGeometry(
        x0=x0,
        y0=y0,
        span=span,
        xL=xL,
        xR=xR,
        yL=yL,
        yR=yR,
        mw=mw,
        seam_x=seam_x_nat,
        seam_y_center=seam_yc_nat,
        seam_y_cut=seam_ycut_nat,
        skin_rgb=skin_rgb.astype(np.float32),
        ink_rgb=ink_rgb.astype(np.float32),
        lip_rgb=lip_rgb.astype(np.float32),
        lip_strength=lip_strength,
        chin_y=chin_y,
    )


def _seam_eval(geom: SeamGeometry, x_canvas: np.ndarray) -> np.ndarray:
    return np.interp(x_canvas, geom.seam_x, geom.seam_y_cut).astype(np.float32)


def _build_grid_tris(n_cols: int, n_rows: int, flip_winding: bool = False) -> np.ndarray:
    tris = []
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            i00 = r * n_cols + c
            i10 = i00 + 1
            i01 = (r + 1) * n_cols + c
            i11 = i01 + 1
            if not flip_winding:
                tris.append((i00, i10, i11))
                tris.append((i00, i11, i01))
            else:
                tris.append((i00, i11, i10))
                tris.append((i00, i01, i11))
    return np.asarray(tris, dtype=np.uint16).ravel()


def _check_positive_areas(pts: np.ndarray, tris: np.ndarray) -> tuple[bool, float]:
    t = tris.reshape(-1, 3)
    a = pts[t[:, 0]]
    b = pts[t[:, 1]]
    c = pts[t[:, 2]]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    med_sign = 1.0 if np.median(area2) >= 0 else -1.0
    signed = area2 * med_sign
    min_a = float(signed.min())
    return (min_a > -1e-4), min_a
