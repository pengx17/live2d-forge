#!/usr/bin/env python3
"""Clean-room 2-Pass Layered Neural Rig Baker for K2D2 (.k2d -> stage.neuralRig JSON).

Runs offline on a GPU (e.g. Google Colab T4, ~38s) to distill a character's 2-pass
(bare-face+body base pass + foreground bangs/headwear pass) 3D head/body deformation
into compact 32x32 int16 forward 2D displacement grids (<400 KB raw, 0 MB runtime AI).

License & Attribution Notice:
- This script and the `stage.neuralRig` 2D grid runtime protocol are MIT-licensed and
  teacher-agnostic; zero neural weights are committed or distributed with this repo.
- Default offline teacher downloads Talking Head Anime 4 (`mode_07`) by Pramook
  Khungurn (`@pkhungurn/talking-head-anime-4-demo`): code is MIT, pretrained weights
  are CC BY-NC 4.0 (Non-Commercial / Research use only).
- 2-pass offline neural flow distillation concept inspired by `@yuyuyzl/EasyVtuberLive2D`
  (100% clean-room independent implementation).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

THA_DIR = Path("/content/talking-head-anime-4-demo")
THA_WEIGHTS_URL = (
    "https://www.dropbox.com/scl/fi/7wec0sur7449iqgtlpi3n/tha4-models.zip"
    "?rlkey=0f9d1djmbvjjjn09469s1adx8&dl=1"
)
THA_PARTS = [
    "eyebrow_decomposer",
    "eyebrow_morphing_combiner",
    "face_morpher",
    "body_morpher",
    "upscaler",
]


def run_cmd(cmd: str) -> None:
    print(f"[cmd] {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def setup_tha4() -> None:
    run_cmd("pip install -q einops")
    if not THA_DIR.exists():
        run_cmd(f"git clone --depth 1 https://github.com/pkhungurn/talking-head-anime-4-demo.git {THA_DIR}")
    d_tha4 = THA_DIR / "data" / "tha4"
    d_tha4.mkdir(parents=True, exist_ok=True)
    if not all((d_tha4 / f"{p}.pt").exists() and (d_tha4 / f"{p}.pt").stat().st_size > 1024 * 1024 for p in THA_PARTS):
        zip_dst = Path("/content/tha4-models.zip")
        run_cmd(f"curl -fL --retry 3 -o {zip_dst} '{THA_WEIGHTS_URL}'")
        extract_tmp = Path("/content/tha4_unzip")
        extract_tmp.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_dst, "r") as zf:
            zf.extractall(extract_tmp)
        for pt in extract_tmp.rglob("*.pt"):
            shutil.copy2(pt, d_tha4 / pt.name)
        zip_dst.unlink(missing_ok=True)
    missing = [p for p in THA_PARTS if not (d_tha4 / f"{p}.pt").exists() or (d_tha4 / f"{p}.pt").stat().st_size < 1024 * 1024]
    if missing:
        raise RuntimeError(f"Missing THA4 weights in {d_tha4}: {missing}")
    print("[info] THA4 weights ready (CC BY-NC 4.0, non-commercial use only)", flush=True)


def eval_1d(ks: list[float], vs: list[float], x: float) -> float:
    if not ks:
        return 0.0
    if x <= ks[0]:
        return float(vs[0])
    if x >= ks[-1]:
        return float(vs[-1])
    for i in range(len(ks) - 1):
        if x <= ks[i + 1]:
            t = (x - ks[i]) / max(1e-6, ks[i + 1] - ks[i])
            return float(vs[i] + (vs[i + 1] - vs[i]) * t)
    return float(vs[-1])


def alpha_over(dst: np.ndarray, src_pm: np.ndarray, x: int = 0, y: int = 0) -> None:
    H, W = dst.shape[:2]
    h, w = src_pm.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    crop = src_pm[y0 - y : y1 - y, x0 - x : x1 - x]
    a = crop[..., 3:4]
    dst[y0:y1, x0:x1] = crop + dst[y0:y1, x0:x1] * (1.0 - a)


def rgba_u8_to_pm(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32) / 255.0
    a = f[..., 3:4]
    return np.concatenate([f[..., :3] * a, a], axis=-1)


def rasterize_p2l_mouth_neutral(stage_meta: dict, tex_map: dict[str, np.ndarray], W: int, H: int) -> np.ndarray:
    """Rasterize neutral closed p2lMouth meshes in head-local canvas space."""
    pm_out = np.zeros((H, W, 4), np.float32)
    p2l = stage_meta.get("p2lMouth")
    if not isinstance(p2l, dict) or not p2l.get("meshes"):
        return pm_out
    for ms in p2l["meshes"]:
        op = float(ms.get("opacity", 1.0))
        op_ch = ms.get("opCh")
        if isinstance(op_ch, dict) and op_ch.get("k") and op_ch.get("v"):
            op *= eval_1d(op_ch["k"], op_ch["v"], 0.0)
        if op <= 0.05:
            continue
        tex_name = ms.get("tex", "")
        if tex_name not in tex_map:
            continue
        tex_pm = tex_map[tex_name]
        th, tw = tex_pm.shape[:2]
        rest = np.frombuffer(base64.b64decode(ms["rest"]), dtype="<f4").reshape(-1, 2)
        uv = np.frombuffer(base64.b64decode(ms["uv"]), dtype="<f4").reshape(-1, 2)
        idx = np.frombuffer(base64.b64decode(ms["idx"]), dtype="<u2").reshape(-1, 3)

        bx0 = max(0, int(math.floor(rest[:, 0].min())) - 2)
        by0 = max(0, int(math.floor(rest[:, 1].min())) - 2)
        bx1 = min(W, int(math.ceil(rest[:, 0].max())) + 2)
        by1 = min(H, int(math.ceil(rest[:, 1].max())) + 2)
        if bx0 >= bx1 or by0 >= by1:
            continue

        patch = np.zeros((by1 - by0, bx1 - bx0, 4), np.float32)
        for tri in idx:
            dst_tri = rest[tri].astype(np.float32)
            src_tri = np.stack([uv[tri, 0] * (tw - 1), uv[tri, 1] * (th - 1)], axis=-1).astype(np.float32)
            tx0 = max(bx0, int(math.floor(dst_tri[:, 0].min())))
            ty0 = max(by0, int(math.floor(dst_tri[:, 1].min())))
            tx1 = min(bx1, int(math.ceil(dst_tri[:, 0].max())) + 1)
            ty1 = min(by1, int(math.ceil(dst_tri[:, 1].max())) + 1)
            if tx0 >= tx1 or ty0 >= ty1:
                continue
            sx0 = max(0, int(math.floor(src_tri[:, 0].min())) - 1)
            sy0 = max(0, int(math.floor(src_tri[:, 1].min())) - 1)
            sx1 = min(tw, int(math.ceil(src_tri[:, 0].max())) + 2)
            sy1 = min(th, int(math.ceil(src_tri[:, 1].max())) + 2)
            if sx0 >= sx1 or sy0 >= sy1:
                continue
            src_rel = src_tri - np.array([sx0, sy0], np.float32)
            dst_rel = dst_tri - np.array([tx0, ty0], np.float32)
            # Skip degenerate triangles
            area = abs((dst_rel[1, 0] - dst_rel[0, 0]) * (dst_rel[2, 1] - dst_rel[0, 1])
                       - (dst_rel[2, 0] - dst_rel[0, 0]) * (dst_rel[1, 1] - dst_rel[0, 1]))
            if area < 1e-3:
                continue
            M = cv2.getAffineTransform(src_rel, dst_rel)
            warped = cv2.warpAffine(
                tex_pm[sy0:sy1, sx0:sx1], M, (tx1 - tx0, ty1 - ty0),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
            )
            mask = np.zeros((ty1 - ty0, tx1 - tx0), np.uint8)
            cv2.fillConvexPoly(mask, np.rint(dst_rel).astype(np.int32), 255)
            m_f = (mask > 0)[..., None].astype(np.float32) * op
            sl = patch[ty0 - by0 : ty1 - by0, tx0 - bx0 : tx1 - bx0]
            w_pm = warped * m_f
            # Max-alpha merge inside single mesh to avoid triangle seam double-blending
            better = w_pm[..., 3:4] > sl[..., 3:4]
            patch[ty0 - by0 : ty1 - by0, tx0 - bx0 : tx1 - bx0] = np.where(better, w_pm, sl)
        alpha_over(pm_out, patch, bx0, by0)
    return pm_out


def rotate_layer_around_piv(tile_pm: np.ndarray, lx: int, ly: int, piv: tuple[float, float], rad: float, W: int, H: int) -> np.ndarray:
    """Exact match to head3d_k2d.js headPose():
    x' = piv[0] + (x - piv[0])*cos(r) - (y - piv[1])*sin(r)
    y' = piv[1] + (x - piv[0])*sin(r) + (y - piv[1])*cos(r)
    """
    cr, sr = math.cos(rad), math.sin(rad)
    px, py = piv
    # Source coords in tile space (u, v) correspond to canvas (lx + u, ly + v)
    M = np.float32([
        [cr, -sr, px + (lx - px) * cr - (ly - py) * sr],
        [sr,  cr, py + (lx - px) * sr + (ly - py) * cr],
    ])
    return np.clip(
        cv2.warpAffine(tile_pm, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)),
        0.0, 1.0,
    )


def render_k2d_world_passes(k2d_path: Path):
    """Render exact world-rest K2D2 passes:
    - world_base: bare face + eyes + neutral mouth + ears + neck + back/mid hair + torso/clothes/bow
    - world_fg_only: front bangs + headwear + earrings ONLY (layers sitting in front of face)
    - world_full: exact full world-rest composite (world_fg_only over world_base)
    Returns (world_base, world_fg_only, world_full, framing, waist_fade, meta_info).
    """
    with open(k2d_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"K2D2", f"Expected K2D2, got {magic}"
        jlen = struct.unpack("<I", f.read(4))[0]
        meta = json.loads(f.read(jlen).decode("utf-8"))
        payload_start = 8 + jlen

        st = meta["stage"]
        W, H = int(st["size"][0]), int(st["size"][1])
        rest_roll_deg = float(st.get("headRestRoll", 0.0))
        rest_roll_rad = math.radians(rest_roll_deg)

        fc = st["curves"]["face"]
        HX = float(fc["cx"])
        FACE_TOP = float(fc["y0"])
        FACE_H = float(len(fc["R"]))
        CHIN_Y = FACE_TOP + FACE_H - 1.0
        CHIN_X = float(fc.get("chinX", HX))
        PIV = (CHIN_X, CHIN_Y - 0.025 * FACE_H)

        # First decode textures (keeping mouth textures handy for p2lMouth)
        layer_tiles = []
        p2l_tex_map: dict[str, np.ndarray] = {}
        for l in meta["layers"]:
            f.seek(payload_start + l["off"])
            raw = f.read(l["len"])
            im = Image.open(io.BytesIO(raw)).convert("RGBA")
            if im.size != (l["w"], l["h"]):
                im = im.resize((l["w"], l["h"]), Image.LANCZOS)
            tile_pm = rgba_u8_to_pm(np.array(im, dtype=np.uint8))
            if l.get("path") == "頭/顔/口P2L":
                p2l_tex_map[l["name"]] = tile_pm
            layer_tiles.append((l, tile_pm))

    p2l_neutral_local = rasterize_p2l_mouth_neutral(st, p2l_tex_map, W, H)
    p2l_neutral_world = rotate_layer_around_piv(p2l_neutral_local, 0, 0, PIV, rest_roll_rad, W, H) if abs(rest_roll_rad) > 1e-6 else p2l_neutral_local

    world_base = np.zeros((H, W, 4), np.float32)
    world_fg_only = np.zeros((H, W, 4), np.float32)
    world_full = np.zeros((H, W, 4), np.float32)
    mouth_drawn = False

    for l, tile_pm in layer_tiles:
        if l.get("hidden"):
            continue
        nm = l.get("name", "")
        pt = l.get("path", "") or ""
        op = float(l.get("opacity", 1.0))
        if op <= 0.01:
            continue
        if nm.startswith(("閉じ目", "笑い目")):
            continue
        if pt == "頭/顔/口P2L":
            if not mouth_drawn:
                alpha_over(world_base, p2l_neutral_world)
                alpha_over(world_full, p2l_neutral_world)
                mouth_drawn = True
            continue

        if op < 0.999:
            tile_pm = tile_pm * op

        is_head = pt.startswith("頭/") or pt in ("後ろ髪", "結び髪")
        # Foreground head layers that sit IN FRONT OF the face (excluded from pass1 bare-face)
        is_fg = (
            pt.startswith(("頭/前髪", "頭/ピン留め", "頭/耳飾"))
            or nm in ("前髪", "headwear_base", "headwear_detail_front")
        )

        x, y = int(l["x"]), int(l["y"])
        if is_head and abs(rest_roll_rad) > 1e-6:
            placed = rotate_layer_around_piv(tile_pm, x, y, PIV, rest_roll_rad, W, H)
            alpha_over(world_full, placed)
            if is_fg:
                alpha_over(world_fg_only, placed)
            else:
                alpha_over(world_base, placed)
        else:
            alpha_over(world_full, tile_pm, x, y)
            if is_fg:
                alpha_over(world_fg_only, tile_pm, x, y)
            else:
                alpha_over(world_base, tile_pm, x, y)

    # Canonical THA4 134px framing in WORLD-REST coordinates
    ys_a = np.nonzero(world_full[..., 3] > 0.15)[0]
    hair_top_y = float(ys_a.min()) if len(ys_a) else max(0.0, FACE_TOP - 0.35 * FACE_H)
    cr, sr = math.cos(rest_roll_rad), math.sin(rest_roll_rad)
    # Rotate face center (HX, FACE_TOP + 0.5*FACE_H) and chin (CHIN_X, CHIN_Y) into world-rest
    fc_y = FACE_TOP + 0.5 * FACE_H
    face_cx_w = PIV[0] + (HX - PIV[0]) * cr - (fc_y - PIV[1]) * sr
    chin_y_w = PIV[1] + (CHIN_X - PIV[0]) * sr + (CHIN_Y - PIV[1]) * cr
    head_h = max(80.0, chin_y_w - hair_top_y)
    S = 134.0 / head_h
    TX = 256.0 - S * face_cx_w
    TY = 64.0 - S * hair_top_y

    framing = {"S": round(S, 6), "TX": round(TX, 4), "TY": round(TY, 4)}

    # Derive smooth waistFade strictly inside the valid 512px THA4 crop so legs/feet stay planted
    y_crop_bot = (512.0 - TY) / S
    waist_y = float(st.get("waistY", chin_y_w + 1.45 * head_h))
    pelvis_y = y_crop_bot - 24.0
    for b in meta.get("skeleton", {}).get("bones", []):
        if b.get("id") == "pelvis" and isinstance(b.get("rest"), list) and len(b["rest"]) >= 2:
            pelvis_y = float(b["rest"][1]) * H
            break
    fade_end = min(pelvis_y, y_crop_bot - 24.0)
    fade_start = min(max(waist_y + 30.0, chin_y_w + 1.15 * head_h), fade_end - 120.0)
    fade_start = max(chin_y_w + 0.8 * head_h, fade_start)
    waist_fade = [round(fade_start, 2), round(fade_end, 2)]

    info = {
        "W": W, "H": H, "headRestRoll": rest_roll_deg, "PIV": list(PIV),
        "hair_top_y": round(hair_top_y, 2), "chin_y_w": round(chin_y_w, 2),
        "face_cx_w": round(face_cx_w, 2), "head_h": round(head_h, 2),
        "y_crop_bot": round(y_crop_bot, 2), "waistFade": waist_fade,
    }
    print("[info] K2D2 world-rest framing:", json.dumps(framing), "meta:", json.dumps(info), flush=True)
    return world_base, world_fg_only, world_full, framing, waist_fade, info


def warp_to_size(pm: np.ndarray, framing: dict, out_sz: int) -> np.ndarray:
    scale_k = out_sz / 512.0
    S = framing["S"] * scale_k
    TX = framing["TX"] * scale_k
    TY = framing["TY"] * scale_k
    h0, w0 = pm.shape[:2]
    sw, sh = max(1, int(round(w0 * S))), max(1, int(round(h0 * S)))
    src = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA)
    kx, ky = w0 / sw, h0 / sh
    M = np.float32([[S * kx, 0.0, TX + 0.5 * S * kx - 0.5], [0.0, S * ky, TY + 0.5 * S * ky - 0.5]])
    return np.clip(
        cv2.warpAffine(src, M, (out_sz, out_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)),
        0.0, 1.0,
    )


def pm512_to_tha_tensor(pm512: np.ndarray, device):
    import torch
    t = torch.from_numpy(pm512.transpose(2, 0, 1)).float()
    a = t[3:4].clamp(0.0, 1.0)
    rgb = torch.where(a > 1e-5, (t[:3] / a.clamp_min(1e-5)).clamp(0.0, 1.0), torch.zeros_like(t[:3]))
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) * a
    return (torch.cat([lin, a], dim=0) * 2.0 - 1.0).unsqueeze(0).to(device)


def tha_tensor_to_pm512(t_4hw) -> np.ndarray:
    out = t_4hw.detach().cpu().permute(1, 2, 0).numpy()
    a = np.clip((out[..., 3:4] + 1.0) * 0.5, 0.0, 1.0)
    lin = np.clip((out[..., :3] + 1.0) * 0.5 / np.maximum(1e-6, a), 0.0, 1.0)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.concatenate([np.clip(rgb, 0.0, 1.0) * a, a], axis=-1).astype(np.float32)


def smooth_fill(field_2hw: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = field_2hw.astype(np.float32).copy()
    m = valid_mask.astype(bool)
    if m.all() or not m.any():
        return out
    _, (ny, nx) = distance_transform_edt(~m, return_indices=True)
    out[0] = out[0, ny, nx]
    out[1] = out[1, ny, nx]
    for sz, iters in ((64, 30), (160, 15)):
        ms = cv2.resize(m.astype(np.uint8), (sz, sz), interpolation=cv2.INTER_AREA) > 0.5
        f0 = cv2.resize(out[0], (sz, sz), interpolation=cv2.INTER_LINEAR)
        f1 = cv2.resize(out[1], (sz, sz), interpolation=cv2.INTER_LINEAR)
        k0, k1 = f0.copy(), f1.copy()
        for _ in range(iters):
            f0 = cv2.blur(f0, (3, 3))
            f1 = cv2.blur(f1, (3, 3))
            f0[ms] = k0[ms]
            f1[ms] = k1[ms]
        u0 = cv2.resize(f0, (512, 512), interpolation=cv2.INTER_LINEAR)
        u1 = cv2.resize(f1, (512, 512), interpolation=cv2.INTER_LINEAR)
        out[0, ~m] = u0[~m]
        out[1, ~m] = u1[~m]
    return out


def backward_flow_to_forward(disp_b_2hw: np.ndarray, out_alpha: np.ndarray, src_alpha: np.ndarray, sigma: float = 0.7) -> np.ndarray:
    H, W = 512, 512
    yt, xt = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    xs = xt + disp_b_2hw[0]
    ys = yt + disp_b_2hw[1]
    src_a_at_s = cv2.remap(
        src_alpha.astype(np.float32),
        (xs - 0.5).astype(np.float32),
        (ys - 0.5).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    mag = np.hypot(disp_b_2hw[0], disp_b_2hw[1])
    valid = (mag < 120.0) & (out_alpha > 0.18) & (src_a_at_s > 0.10)
    valid &= (xs >= 0.5) & (xs <= W - 0.5) & (ys >= 0.5) & (ys <= H - 0.5)
    dxs_dx = np.gradient(xs, axis=1)
    dxs_dy = np.gradient(xs, axis=0)
    dys_dx = np.gradient(ys, axis=1)
    dys_dy = np.gradient(ys, axis=0)
    jac = dxs_dx * dys_dy - dxs_dy * dys_dx
    valid &= jac > 0.05
    w = np.where(valid, np.clip(jac, 0.05, 4.0) ** 1.1, 0.0)
    fx, fy = (xt - xs) * w, (yt - ys) * w
    gx = np.clip(xs - 0.5, 0.0, W - 1.0001)
    gy = np.clip(ys - 0.5, 0.0, H - 1.0001)
    ix0, iy0 = np.floor(gx).astype(np.int32), np.floor(gy).astype(np.int32)
    tx, ty = gx - ix0, gy - iy0
    acc_x = np.zeros((H, W), np.float64)
    acc_y = np.zeros((H, W), np.float64)
    acc_w = np.zeros((H, W), np.float64)
    for di, dj, bw in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        np.add.at(acc_x, (iy0 + dj, ix0 + di), fx * bw)
        np.add.at(acc_y, (iy0 + dj, ix0 + di), fy * bw)
        np.add.at(acc_w, (iy0 + dj, ix0 + di), w * bw)
    have = (acc_w > 1e-3) & (src_alpha > 0.08)
    uf = np.zeros((2, H, W), np.float32)
    uf[0, have] = (acc_x[have] / acc_w[have]).astype(np.float32)
    uf[1, have] = (acc_y[have] / acc_w[have]).astype(np.float32)
    uf = smooth_fill(uf, have)
    if sigma > 0:
        uf[0] = gaussian_filter(uf[0], sigma=sigma, mode="nearest")
        uf[1] = gaussian_filter(uf[1], sigma=sigma, mode="nearest")
    return uf


def grid_min_jacobian(uf_2gg: np.ndarray) -> tuple[float, np.ndarray]:
    G = uf_2gg.shape[1]
    h = 512.0 / G
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    X = xx * h + uf_2gg[0]
    Y = yy * h + uf_2gg[1]
    inv_h2 = 1.0 / (h * h)
    det1 = ((X[:-1, 1:] - X[:-1, :-1]) * (Y[1:, :-1] - Y[:-1, :-1])
            - (X[1:, :-1] - X[:-1, :-1]) * (Y[:-1, 1:] - Y[:-1, :-1])) * inv_h2
    det2 = ((X[1:, 1:] - X[1:, :-1]) * (Y[1:, 1:] - Y[:-1, 1:])
            - (X[1:, 1:] - X[:-1, 1:]) * (Y[1:, 1:] - Y[1:, :-1])) * inv_h2
    cell_min = np.minimum(det1, det2)
    return float(cell_min.min()), cell_min


def untangle_grid(uf_2gg: np.ndarray, min_det: float = 0.25, max_iters: int = 48) -> tuple[np.ndarray, float]:
    u = uf_2gg.astype(np.float32).copy()
    G = u.shape[1]
    for _ in range(max_iters):
        cur_min, cell_min = grid_min_jacobian(u)
        if cur_min >= min_det:
            return u, cur_min
        bad_cells = cell_min < min_det
        v_mask = np.zeros((G, G), dtype=bool)
        v_mask[:-1, :-1] |= bad_cells
        v_mask[:-1, 1:] |= bad_cells
        v_mask[1:, :-1] |= bad_cells
        v_mask[1:, 1:] |= bad_cells
        v_mask = cv2.dilate(v_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
        for c in range(2):
            avg = cv2.blur(u[c], (3, 3), borderType=cv2.BORDER_REPLICATE)
            u[c, v_mask] = 0.65 * u[c, v_mask] + 0.35 * avg[v_mask]
    cur_min, _ = grid_min_jacobian(u)
    return u, cur_min


def compose_forward_grids(u_a: np.ndarray, u_b: np.ndarray) -> np.ndarray:
    G = u_a.shape[1]
    h = 512.0 / G
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    sx = np.clip(xx + u_a[0] / h, 0.0, G - 1.0).astype(np.float32)
    sy = np.clip(yy + u_a[1] / h, 0.0, G - 1.0).astype(np.float32)
    ub_x = cv2.remap(u_b[0].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ub_y = cv2.remap(u_b[1].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([u_a[0] + ub_x, u_a[1] + ub_y], axis=0).astype(np.float32)


def interp_2d(grid_5x5: np.ndarray, vx: float, vy: float) -> np.ndarray:
    fx = np.clip((vx + 1.0) * 2.0, 0.0, 4.0)
    fy = np.clip((vy + 1.0) * 2.0, 0.0, 4.0)
    ix0, iy0 = min(3, int(math.floor(fx))), min(3, int(math.floor(fy)))
    tx, ty = fx - ix0, fy - iy0
    return (
        grid_5x5[iy0, ix0] * (1 - tx) * (1 - ty)
        + grid_5x5[iy0, ix0 + 1] * tx * (1 - ty)
        + grid_5x5[iy0 + 1, ix0] * (1 - tx) * ty
        + grid_5x5[iy0 + 1, ix0 + 1] * tx * ty
    )


def interp_1d(grid_9: np.ndarray, v: float) -> np.ndarray:
    f = np.clip((v + 1.0) * 4.0, 0.0, 8.0)
    i0 = min(7, int(math.floor(f)))
    t = f - i0
    return grid_9[i0] * (1 - t) + grid_9[i0 + 1] * t


def composite_on_bg(pm: np.ndarray, bg_rgb=(24, 28, 36)) -> np.ndarray:
    h, w = pm.shape[:2]
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 0] = bg_rgb[0] / 255.0
    bg[..., 1] = bg_rgb[1] / 255.0
    bg[..., 2] = bg_rgb[2] / 255.0
    a = np.clip(pm[..., 3:4], 0.0, 1.0)
    out = pm[..., :3] + bg * (1.0 - a)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def quantize_i16_b64(arr_f32: np.ndarray, q_scale: float) -> tuple[str, np.ndarray]:
    q = np.clip(np.rint(arr_f32 / q_scale), -32767, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii"), (q.astype(np.float32) * q_scale)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake 2-pass layered stage.neuralRig JSON from a K2D2 .k2d file.")
    ap.add_argument("k2d", type=Path, help="Input .k2d (K2D2) file")
    ap.add_argument("--out", type=Path, default=Path("out_neural_rig/neural_rig.json"))
    ap.add_argument("--preview", type=Path, default=Path("out_neural_rig/bake_2pass_verify_board.png"))
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--q-scale", type=float, default=1.0 / 32.0)
    args = ap.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)

    setup_tha4()
    sys.path.insert(0, str(THA_DIR / "src"))
    import torch
    import torch.nn.functional as F
    from tha4.poser.modes import mode_07
    from tha4.poser.modes.pose_parameters import get_pose_parameters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] torch={torch.__version__}, device={device}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    w_map = {k: str(THA_DIR / "data" / "tha4" / f"{k}.pt") for k in THA_PARTS}
    poser = mode_07.create_poser(device, w_map)
    pp = get_pose_parameters()
    n_params = pp.get_parameter_count()

    world_base, world_fg_only, world_full, framing, waist_fade, info = render_k2d_world_passes(args.k2d)

    pm512_base = warp_to_size(world_base, framing, 512)
    pm512_full = warp_to_size(world_full, framing, 512)
    alpha512_base = pm512_base[..., 3].copy()
    alpha512_full = pm512_full[..., 3].copy()

    t_base = pm512_to_tha_tensor(pm512_base, device)
    t_full = pm512_to_tha_tensor(pm512_full, device)

    zero_pose = torch.zeros((1, n_params), device=device)
    grid_idx = 3
    with torch.no_grad():
        zero_g_base = poser.get_posing_outputs(t_base, zero_pose)[grid_idx][0].cpu().numpy() * 256.0
        zero_g_full = poser.get_posing_outputs(t_full, zero_pose)[grid_idx][0].cpu().numpy() * 256.0

    def eval_tha4(img_t, zero_g, params: dict):
        pose = torch.zeros((1, n_params), device=device)
        for k, v in params.items():
            pose[0, pp.get_parameter_index(k)] = float(v)
        with torch.no_grad():
            outs = poser.get_posing_outputs(img_t, pose)
        rgba512 = tha_tensor_to_pm512(outs[0][0])
        disp_b = outs[grid_idx][0].cpu().numpy() * 256.0 - zero_g
        return rgba512, disp_b

    G = args.grid
    keys5 = [-1.0, -0.5, 0.0, 0.5, 1.0]
    keys9 = np.linspace(-1.0, 1.0, 9).tolist()

    min_det_baked = [1.0]

    def compress_uf(uf512: np.ndarray) -> np.ndarray:
        ux = cv2.resize(uf512[0], (G, G), interpolation=cv2.INTER_AREA)
        uy = cv2.resize(uf512[1], (G, G), interpolation=cv2.INTER_AREA)
        u_clean, dmin = untangle_grid(np.stack([ux, uy], axis=0), min_det=0.25)
        if dmin < min_det_baked[0]:
            min_det_baked[0] = dmin
        return u_clean.astype(np.float32)

    t_d0 = time.time()
    head_base = np.zeros((5, 5, 2, G, G), np.float32)
    head_fg = np.zeros((5, 5, 2, G, G), np.float32)
    roll_base = np.zeros((9, 2, G, G), np.float32)
    roll_fg = np.zeros((9, 2, G, G), np.float32)
    body_grid = np.zeros((5, 5, 2, G, G), np.float32)

    # Pass 1 & 2: 5x5 Head (head_y, head_x)
    for iy, hx in enumerate(keys5):
        for ix, hy in enumerate(keys5):
            if ix == 2 and iy == 2:
                continue
            r1, db1 = eval_tha4(t_base, zero_g_base, {"head_y": hy, "head_x": hx})
            head_base[iy, ix] = compress_uf(backward_flow_to_forward(db1, r1[..., 3], alpha512_base, sigma=0.7))
            r2, db2 = eval_tha4(t_full, zero_g_full, {"head_y": hy, "head_x": hx})
            head_fg[iy, ix] = compress_uf(backward_flow_to_forward(db2, r2[..., 3], alpha512_full, sigma=0.7))

    # Pass 1 & 2: 9-step Roll (neck_z)
    for ir, nz in enumerate(keys9):
        if ir == 4:
            continue
        r1, db1 = eval_tha4(t_base, zero_g_base, {"neck_z": nz})
        roll_base[ir] = compress_uf(backward_flow_to_forward(db1, r1[..., 3], alpha512_base, sigma=0.9))
        r2, db2 = eval_tha4(t_full, zero_g_full, {"neck_z": nz})
        roll_fg[ir] = compress_uf(backward_flow_to_forward(db2, r2[..., 3], alpha512_full, sigma=0.9))

    # Shared 5x5 Body (body_y, body_z) on full pass so head/braid/torso stay cohesive
    for iz, bz in enumerate(keys5):
        for ib, by in enumerate(keys5):
            if ib == 2 and iz == 2:
                continue
            rb, dbb = eval_tha4(t_full, zero_g_full, {"body_y": by, "body_z": bz})
            body_grid[iz, ib] = compress_uf(backward_flow_to_forward(dbb, rb[..., 3], alpha512_full, sigma=1.1))

    distill_sec = time.time() - t_d0
    q_scale = args.q_scale

    hb_b64, hb_dq = quantize_i16_b64(head_base, q_scale)
    hf_b64, hf_dq = quantize_i16_b64(head_fg, q_scale)
    rb_b64, rb_dq = quantize_i16_b64(roll_base, q_scale)
    rf_b64, rf_dq = quantize_i16_b64(roll_fg, q_scale)
    bd_b64, bd_dq = quantize_i16_b64(body_grid, q_scale)

    # Verify post-quantization minDetJ across EVERY slice of all 5 grids
    min_det_post_q = 1.0
    for g_arr in (hb_dq.reshape(-1, 2, G, G), hf_dq.reshape(-1, 2, G, G),
                  rb_dq.reshape(-1, 2, G, G), rf_dq.reshape(-1, 2, G, G),
                  bd_dq.reshape(-1, 2, G, G)):
        for s_i in range(g_arr.shape[0]):
            d, _ = grid_min_jacobian(g_arr[s_i])
            if d < min_det_post_q:
                min_det_post_q = d

    rig_doc = {
        "version": 1,
        "grid": G,
        "framing": framing,
        "qScale": q_scale,
        "waistFade": waist_fade,
        "axisScale": {
            "yawDeg": 28.0,
            "pitchDeg": 22.0,
            "rollDeg": 20.0,
            "bodyYawDeg": 16.0,
            "bodyLeanDeg": 10.0,
        },
        "headBaseB64": hb_b64,
        "headFgB64": hf_b64,
        "rollBaseB64": rb_b64,
        "rollFgB64": rf_b64,
        "bodyB64": bd_b64,
    }
    args.out.write_text(json.dumps(rig_doc, separators=(",", ":")), encoding="utf-8")
    raw_bytes = (head_base.size + head_fg.size + roll_base.size + roll_fg.size + body_grid.size) * 2
    print(f"[info] 2-Pass bake done in {distill_sec:.2f}s! raw={raw_bytes/1024:.1f} KB, json={args.out.stat().st_size/1024:.1f} KB, minDetJ(post-i16)={min_det_post_q:.4f}", flush=True)

    # Render 2-pass layered visual verification plate (using DEQUANTIZED grids!)
    HI_SZ = 640
    hi_base = warp_to_size(world_base, framing, HI_SZ)
    hi_fg = warp_to_size(world_fg_only, framing, HI_SZ)
    hi_base_t = torch.from_numpy(hi_base.transpose(2, 0, 1)).unsqueeze(0).to(device)
    hi_fg_t = torch.from_numpy(hi_fg.transpose(2, 0, 1)).unsqueeze(0).to(device)

    ys512 = torch.arange(512, device=device, dtype=torch.float32) + 0.5
    xs512 = torch.arange(512, device=device, dtype=torch.float32) + 0.5
    yt512, xt512 = torch.meshgrid(ys512, xs512, indexing="ij")
    yt512, xt512 = yt512.unsqueeze(0), xt512.unsqueeze(0)
    ysh = torch.arange(HI_SZ, device=device, dtype=torch.float32) + 0.5
    xsh = torch.arange(HI_SZ, device=device, dtype=torch.float32) + 0.5
    yh_t, xh_t = torch.meshgrid(ysh, xsh, indexing="ij")
    yh_t, xh_t = yh_t.unsqueeze(0), xh_t.unsqueeze(0)

    def warp_t(src_t, uf_compact: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            uf_t = torch.from_numpy(uf_compact.astype(np.float32)).unsqueeze(0).to(device)
            uf512 = F.interpolate(uf_t, size=(512, 512), mode="bicubic", align_corners=False)
            sx, sy = xt512.clone(), yt512.clone()
            for _ in range(14):
                grid = torch.stack([(2.0 * sx / 512.0) - 1.0, (2.0 * sy / 512.0) - 1.0], dim=-1)
                u_s = F.grid_sample(uf512, grid, mode="bilinear", padding_mode="border", align_corners=False)
                sx = 0.35 * sx + 0.65 * (xt512 - u_s[:, 0])
                sy = 0.35 * sy + 0.65 * (yt512 - u_s[:, 1])
            disp_b = torch.stack([sx - xt512, sy - yt512], dim=1) * (HI_SZ / 512.0)
            disp_hi = F.interpolate(disp_b, size=(HI_SZ, HI_SZ), mode="bicubic", align_corners=False)
            g_hi = torch.stack([(2.0 * (xh_t + disp_hi[:, 0]) / HI_SZ) - 1.0, (2.0 * (yh_t + disp_hi[:, 1]) / HI_SZ) - 1.0], dim=-1)
            out = F.grid_sample(src_t, g_hi, mode="bilinear", padding_mode="zeros", align_corners=False)
            return out[0].permute(1, 2, 0).cpu().numpy()

    poses = [
        ("0 deg Rest", dict(head_y=0.0, head_x=0.0, neck_z=0.0, body_y=0.0, body_z=0.0)),
        ("Head+Body Yaw L", dict(head_y=0.95, head_x=0.0, neck_z=0.18, body_y=0.75, body_z=0.22)),
        ("Head+Body Yaw R", dict(head_y=-0.95, head_x=0.0, neck_z=-0.18, body_y=-0.75, body_z=-0.22)),
        ("Head Pitch Up", dict(head_y=0.0, head_x=0.90, neck_z=0.0, body_y=0.0, body_z=0.0)),
        ("Head Pitch Down", dict(head_y=0.0, head_x=-0.85, neck_z=0.0, body_y=0.0, body_z=0.0)),
        ("Body 3D Turn R", dict(head_y=-0.70, head_x=-0.15, neck_z=-0.35, body_y=-1.0, body_z=-0.55)),
    ]

    cell = 420
    pad = 12
    hdr = 56
    lbl_w = 190
    board = Image.new("RGB", (lbl_w + len(poses) * (cell + pad) + pad, hdr + 3 * (cell + pad) + pad), (18, 22, 28))
    draw = ImageDraw.Draw(board)
    draw.text((20, 18), f"K2D2 2-Pass Layered NeuralRig Bake Verify | Distill {distill_sec:.1f}s | Raw {raw_bytes/1024:.0f} KB | minDetJ={min_det_post_q:.3f}", fill=(235, 242, 255))

    row_labels = [
        "Row 1:\nPass 1 Base\n(Bare Face\n+ Body)",
        "Row 2:\n2-Pass Layered\n(Fg Bangs over\nBase, 0 AI)",
        "Row 3:\n2x Closeup\n2-Pass Layered\n(Bangs+Eyes+Bow)",
    ]
    for r_i, rl in enumerate(row_labels):
        draw.text((16, hdr + r_i * (cell + pad) + 140), rl, fill=(170, 215, 255))

    for c_i, (label, p) in enumerate(poses):
        x0 = lbl_w + c_i * (cell + pad)
        draw.text((x0 + 8, hdr - 22), label, fill=(255, 226, 150))
        ub = interp_2d(bd_dq, p["body_y"], p["body_z"])
        u_base, _ = untangle_grid(compose_forward_grids(compose_forward_grids(interp_2d(hb_dq, p["head_y"], p["head_x"]), interp_1d(rb_dq, p["neck_z"])), ub), min_det=0.25)
        u_fg, _ = untangle_grid(compose_forward_grids(compose_forward_grids(interp_2d(hf_dq, p["head_y"], p["head_x"]), interp_1d(rf_dq, p["neck_z"])), ub), min_det=0.25)

        w_base = warp_t(hi_base_t, u_base)
        w_fg = warp_t(hi_fg_t, u_fg)
        w_comp = w_fg + w_base * (1.0 - np.clip(w_fg[..., 3:4], 0.0, 1.0))

        rgb_base = composite_on_bg(w_base)
        rgb_comp = composite_on_bg(w_comp)
        crop_2x = rgb_comp[48:428, 130:510]

        for r_i, im in enumerate((
            Image.fromarray(rgb_base).resize((cell, cell), Image.LANCZOS),
            Image.fromarray(rgb_comp).resize((cell, cell), Image.LANCZOS),
            Image.fromarray(crop_2x).resize((cell, cell), Image.LANCZOS),
        )):
            board.paste(im, (x0, hdr + r_i * (cell + pad)))

    board.save(args.preview)
    metrics = {
        "distill_sec": round(distill_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "raw_grid_bytes": int(raw_bytes),
        "json_bytes": int(args.out.stat().st_size),
        "min_det_j_post_i16": round(float(min_det_post_q), 4),
        "framing": framing,
        "waistFade": waist_fade,
        "meta": info,
    }
    (args.out.parent / "bake_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[done]", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
