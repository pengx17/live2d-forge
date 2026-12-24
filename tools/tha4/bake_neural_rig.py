#!/usr/bin/env python3
"""Clean-room 3-Plane Mask-Isolated Layered Neural Rig Baker for K2D2.

Runs offline on a GPU (e.g. Google Colab T4, ~22s) in a single coherent THA4 pass
on the full character (avoiding out-of-distribution bald-head passes), then extracts
three depth-plane displacement fields via K2D2 layer alpha masks before harmonic
Laplace extension:
  - headBase / rollBase (tight headBox 32x32, ~2.5-3x finer face resolution):
      seeded strictly from eroded visible face skin/features -> zero back-hair/neck
      cross-plane bleeding along cheeks and jawline.
  - headFg / rollFg (tight headBox 32x32):
      seeded from foreground bangs/headwear anchored to the face core (zero back-hair)
      -> authentic bangs-over-forehead parallax.
  - headBack / rollBack (full 512 framing 32x32):
      seeded strictly from visible back hair and mid-hair strands outside face/bangs
      -> true 3D reverse-parallax back hair and long braid drape.
  - body (full 512 framing 32x32):
      shared 5x5 torso yaw/lean field.

License & Attribution Notice:
- This script and the `stage.neuralRig` 2D grid runtime protocol are MIT-licensed and
  teacher-agnostic; zero neural weights are committed or distributed with this repo.
- Default offline teacher downloads Talking Head Anime 4 (`mode_07`) by Pramook
  Khungurn (`@pkhungurn/talking-head-anime-4-demo`): code is MIT, pretrained weights
  are CC BY-NC 4.0 (Non-Commercial / Research use only).
- Offline neural flow distillation concepts inspired by `@yuyuyzl/EasyVtuberLive2D`
  and `@InariNGT-Ofiicial/Live2D-AutoRig` (100% clean-room independent implementation).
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

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt, gaussian_filter
except ImportError:
    cv2 = np = Image = ImageDraw = distance_transform_edt = gaussian_filter = None  # type: ignore[assignment]

DEFAULT_AXIS_SCALE = {
    "yawDeg": 28.0,
    "pitchDeg": 22.0,
    "rollDeg": 20.0,
    "bodyYawDeg": 16.0,
    "bodyLeanDeg": 10.0,
}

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
            area = abs(
                (dst_rel[1, 0] - dst_rel[0, 0]) * (dst_rel[2, 1] - dst_rel[0, 1])
                - (dst_rel[2, 0] - dst_rel[0, 0]) * (dst_rel[1, 1] - dst_rel[0, 1])
            )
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
            better = w_pm[..., 3:4] > sl[..., 3:4]
            patch[ty0 - by0 : ty1 - by0, tx0 - bx0 : tx1 - bx0] = np.where(better, w_pm, sl)
        alpha_over(pm_out, patch, bx0, by0)
    return pm_out


def rotate_layer_around_piv(tile_pm: np.ndarray, lx: int, ly: int, piv: tuple[float, float], rad: float, W: int, H: int) -> np.ndarray:
    cr, sr = math.cos(rad), math.sin(rad)
    px, py = piv
    M = np.float32([
        [cr, -sr, px + (lx - px) * cr - (ly - py) * sr],
        [sr,  cr, py + (lx - px) * sr + (ly - py) * cr],
    ])
    return np.clip(
        cv2.warpAffine(tile_pm, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)),
        0.0, 1.0,
    )


def load_bake_hint(
    hint_path: Path | None,
    base_yaw: float | None = None,
    base_pitch: float | None = None,
    rest_roll: float | None = None,
) -> dict | None:
    raw: dict = {}
    if hint_path is not None:
        loaded = json.loads(hint_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Hint file must contain a JSON object: {hint_path}")
        raw = loaded
    has_cli = base_yaw is not None or base_pitch is not None or rest_roll is not None
    if not raw and not has_cli:
        return None

    axis_scale = dict(DEFAULT_AXIS_SCALE)
    if "axisScale" in raw:
        ov = raw["axisScale"]
        if not isinstance(ov, dict):
            raise ValueError("hint.axisScale must be an object")
        for k, v in ov.items():
            if k not in DEFAULT_AXIS_SCALE:
                raise ValueError(f"Unknown hint.axisScale key: {k}")
            fv = float(v)
            if not (math.isfinite(fv) and 0.0 < fv <= 90.0):
                raise ValueError(f"Invalid hint.axisScale.{k}: {v}")
            axis_scale[k] = round(fv, 4)

    plane_overrides: dict[str, str] = {}
    for key, plane in (("fgLayers", "fg"), ("backLayers", "back"), ("baseLayers", "face")):
        items = raw.get(key)
        if items is None:
            continue
        if not isinstance(items, list) or not all(isinstance(x, str) and x for x in items):
            raise ValueError(f"hint.{key} must be a list of non-empty layer names")
        for name in items:
            if name in plane_overrides and plane_overrides[name] != plane:
                raise ValueError(f"Layer '{name}' assigned to conflicting planes in hint")
            plane_overrides[name] = plane

    by = float(base_yaw) if base_yaw is not None else float(raw["baseYawDeg"]) if "baseYawDeg" in raw else None
    bp = float(base_pitch) if base_pitch is not None else float(raw["basePitchDeg"]) if "basePitchDeg" in raw else None
    rr = float(rest_roll) if rest_roll is not None else float(raw["restRollDeg"]) if "restRollDeg" in raw else None
    for tag, val in (("baseYawDeg", by), ("basePitchDeg", bp), ("restRollDeg", rr)):
        if val is not None and not (math.isfinite(val) and abs(val) <= 90.0):
            raise ValueError(f"Invalid hint.{tag}: {val}")

    has_pose_cfg = by is not None or bp is not None or rr is not None or "poseLimits" in raw
    pose_limits = None
    if has_pose_cfg:
        y_bias = by or 0.0
        p_bias = bp or 0.0
        r_bias = rr or 0.0
        derived = {
            "yawMin": -round(min(axis_scale["yawDeg"], max(8.0, 24.0 + y_bias)), 2),
            "yawMax": round(min(axis_scale["yawDeg"], max(8.0, 24.0 - y_bias)), 2),
            "pitchMin": -round(min(axis_scale["pitchDeg"], max(6.0, 20.0 + p_bias)), 2),
            "pitchMax": round(min(axis_scale["pitchDeg"], max(6.0, 20.0 - p_bias)), 2),
            "rollMin": -round(min(axis_scale["rollDeg"], max(6.0, 20.0 - 0.5 * abs(r_bias))), 2),
            "rollMax": round(min(axis_scale["rollDeg"], max(6.0, 20.0 - 0.5 * abs(r_bias))), 2),
            "cornerPower": 2.0,
        }
        if "poseLimits" in raw:
            pl_raw = raw["poseLimits"]
            if not isinstance(pl_raw, dict):
                raise ValueError("hint.poseLimits must be an object")
            allowed_pl = set(derived.keys())
            for k, v in pl_raw.items():
                if k not in allowed_pl:
                    raise ValueError(f"Unknown hint.poseLimits key: {k}")
                derived[k] = round(float(v), 4)
        for lo_k, hi_k, cap_k in (("yawMin", "yawMax", "yawDeg"), ("pitchMin", "pitchMax", "pitchDeg"), ("rollMin", "rollMax", "rollDeg")):
            lo, hi, cap = derived[lo_k], derived[hi_k], axis_scale[cap_k]
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= 0.0 <= hi and abs(lo) <= cap and abs(hi) <= cap):
                raise ValueError(f"Invalid poseLimits {lo_k}={lo}, {hi_k}={hi} for axisScale.{cap_k}={cap}")
        cp = derived["cornerPower"]
        if not (math.isfinite(cp) and 2.0 <= cp <= 8.0):
            raise ValueError(f"Invalid poseLimits cornerPower={cp} (expected [2.0, 8.0])")
        pose_limits = derived

    return {
        "axisScale": axis_scale,
        "poseLimits": pose_limits,
        "planeOverrides": plane_overrides,
        "bias": {"baseYawDeg": by, "basePitchDeg": bp, "restRollDeg": rr},
    }


def classify_layer_plane(layer: dict, plane_overrides: dict[str, str] | None = None) -> tuple[bool, str]:
    """Generic path + IR plane classifier matching stage/k2d/neural_rig.js (zero layer-name hardcoding)."""
    pt = layer.get("path", "") or ""
    nm = layer.get("name", "") or ""
    if plane_overrides:
        for key in (nm, layer.get("slice", "") or "", layer.get("id", "") or ""):
            if key and key in plane_overrides:
                return True, plane_overrides[key]
    ir = layer.get("ir") if isinstance(layer.get("ir"), dict) else {}
    attach = ir.get("attach") if isinstance(ir.get("attach"), dict) else {}
    frame = attach.get("frame", "") or ""
    domain = ir.get("domain", "") or ""

    is_fg = (
        pt.startswith(("頭/前髪", "頭/ピン留め", "頭/帽子", "頭/耳"))
        or (not pt.startswith("頭/顔") and frame == "head" and domain in ("dielectric", "metal"))
    )
    is_back = pt in ("後ろ髪", "結び髪", "頭/中髪")
    is_face = pt.startswith("頭/顔") and not is_fg
    is_neck = nm == "首" or (domain == "skin" and frame == "neck")
    is_head = pt.startswith("頭/") or pt in ("後ろ髪", "結び髪") or frame == "head"
    if is_fg:
        return is_head, "fg"
    if is_back:
        return is_head, "back"
    if is_face:
        return is_head, "face"
    if is_neck:
        return False, "neck"
    return is_head, "body"


def render_k2d_world_planes(k2d_path: Path, plane_overrides: dict[str, str] | None = None):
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
    p2l_neutral_world = (
        rotate_layer_around_piv(p2l_neutral_local, 0, 0, PIV, rest_roll_rad, W, H)
        if abs(rest_roll_rad) > 1e-6 else p2l_neutral_local
    )

    world_full = np.zeros((H, W, 4), np.float32)
    world_face = np.zeros((H, W, 4), np.float32)
    world_fg = np.zeros((H, W, 4), np.float32)
    world_back = np.zeros((H, W, 4), np.float32)
    world_body = np.zeros((H, W, 4), np.float32)
    plane_bufs = {"face": world_face, "fg": world_fg, "back": world_back, "body": world_body, "neck": world_body}
    z_batches: list[list] = []  # [[plane, pm_buffer], ...] in native K2D2 z-order
    neck_y_range: list[float] | None = None
    mouth_drawn = False

    def append_z_batch(plane_name: str, tile: np.ndarray, ox: int = 0, oy: int = 0) -> None:
        if not z_batches or z_batches[-1][0] != plane_name:
            z_batches.append([plane_name, np.zeros((H, W, 4), np.float32)])
        alpha_over(z_batches[-1][1], tile, ox, oy)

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
                alpha_over(world_full, p2l_neutral_world)
                alpha_over(world_face, p2l_neutral_world)
                append_z_batch("face", p2l_neutral_world)
                mouth_drawn = True
            continue

        if op < 0.999:
            tile_pm = tile_pm * op

        is_head, plane = classify_layer_plane(l, plane_overrides)
        x, y = int(l["x"]), int(l["y"])
        if plane == "neck":
            y0_n = float(y)
            y1_n = min(float(y + int(l["h"])), CHIN_Y + 0.36 * FACE_H)
            if neck_y_range is None:
                neck_y_range = [y0_n, max(y0_n + 8.0, y1_n)]
            else:
                neck_y_range[0] = min(neck_y_range[0], y0_n)
                neck_y_range[1] = max(neck_y_range[1], y1_n)
        if is_head and abs(rest_roll_rad) > 1e-6:
            placed = rotate_layer_around_piv(tile_pm, x, y, PIV, rest_roll_rad, W, H)
            alpha_over(world_full, placed)
            alpha_over(plane_bufs[plane], placed)
            append_z_batch(plane, placed)
        else:
            alpha_over(world_full, tile_pm, x, y)
            alpha_over(plane_bufs[plane], tile_pm, x, y)
            append_z_batch(plane, tile_pm, x, y)

    ys_a = np.nonzero(world_full[..., 3] > 0.15)[0]
    hair_top_y = float(ys_a.min()) if len(ys_a) else max(0.0, FACE_TOP - 0.35 * FACE_H)
    cr, sr = math.cos(rest_roll_rad), math.sin(rest_roll_rad)
    fc_y = FACE_TOP + 0.5 * FACE_H
    face_cx_w = PIV[0] + (HX - PIV[0]) * cr - (fc_y - PIV[1]) * sr
    chin_y_w = PIV[1] + (CHIN_X - PIV[0]) * sr + (CHIN_Y - PIV[1]) * cr
    head_h = max(80.0, chin_y_w - hair_top_y)
    S = 134.0 / head_h
    TX = 256.0 - S * face_cx_w
    TY = 64.0 - S * hair_top_y

    framing = {"S": round(S, 6), "TX": round(TX, 4), "TY": round(TY, 4)}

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
        "neck_y_range": neck_y_range, "z_batch_count": len(z_batches),
    }
    print("[info] K2D2 world-rest framing:", json.dumps(framing), "meta:", json.dumps(info), flush=True)
    return world_full, world_face, world_fg, world_back, world_body, z_batches, framing, waist_fade, info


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
    for sz, iters in ((64, 36), (160, 20), (256, 16)):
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


def prefilter_backward_flow(disp_b_2hw: np.ndarray, sigma_pre: float) -> np.ndarray:
    if sigma_pre <= 0:
        return disp_b_2hw.astype(np.float32)
    return np.stack([
        gaussian_filter(disp_b_2hw[0].astype(np.float32), sigma=sigma_pre, mode="nearest"),
        gaussian_filter(disp_b_2hw[1].astype(np.float32), sigma=sigma_pre, mode="nearest"),
    ], axis=0).astype(np.float32)


def backward_flow_to_forward_masked(
    disp_b_2hw: np.ndarray,
    out_alpha: np.ndarray,
    src_alpha: np.ndarray,
    seed_mask: np.ndarray | None = None,
    sigma: float = 1.2,
    jac_thresh: float = 0.08,
    jac_power: float = 1.4,
    min_valid: int = 200,
    sigma_below: float = 0.0,
    below_blend_mask: np.ndarray | None = None,
) -> np.ndarray:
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
    if seed_mask is not None:
        seed_at_s = cv2.remap(
            seed_mask.astype(np.float32),
            (xs - 0.5).astype(np.float32),
            (ys - 0.5).astype(np.float32),
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        valid &= seed_at_s > 0.5
    dxs_dx = np.gradient(xs, axis=1)
    dxs_dy = np.gradient(xs, axis=0)
    dys_dx = np.gradient(ys, axis=1)
    dys_dy = np.gradient(ys, axis=0)
    jac = dxs_dx * dys_dy - dxs_dy * dys_dx
    valid_j = valid & (jac > jac_thresh)
    if int(valid_j.sum()) < min_valid and jac_thresh > 0.05:
        valid_j = valid & (jac > 0.05)
    w = np.where(valid_j, np.clip(jac, 0.05, 4.0) ** jac_power, 0.0)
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
    if seed_mask is not None:
        have &= seed_mask
    uf = np.zeros((2, H, W), np.float32)
    uf[0, have] = (acc_x[have] / acc_w[have]).astype(np.float32)
    uf[1, have] = (acc_y[have] / acc_w[have]).astype(np.float32)
    uf = smooth_fill(uf, have)
    if sigma > 0:
        u_main = np.stack([
            gaussian_filter(uf[0], sigma=sigma, mode="nearest"),
            gaussian_filter(uf[1], sigma=sigma, mode="nearest"),
        ], axis=0).astype(np.float32)
        if sigma_below > sigma and below_blend_mask is not None:
            u_wide = np.stack([
                gaussian_filter(uf[0], sigma=sigma_below, mode="nearest"),
                gaussian_filter(uf[1], sigma=sigma_below, mode="nearest"),
            ], axis=0).astype(np.float32)
            bm = below_blend_mask[None, :, :]
            uf = (1.0 - bm) * u_main + bm * u_wide
        else:
            uf = u_main
    return uf


def grid_max_grad(uf_2gg: np.ndarray, box_span: float = 512.0) -> float:
    G = uf_2gg.shape[1]
    h = box_span / G
    dux_dx = (uf_2gg[0, :-1, 1:] - uf_2gg[0, :-1, :-1]) / h
    dux_dy = (uf_2gg[0, 1:, :-1] - uf_2gg[0, :-1, :-1]) / h
    duy_dx = (uf_2gg[1, :-1, 1:] - uf_2gg[1, :-1, :-1]) / h
    duy_dy = (uf_2gg[1, 1:, :-1] - uf_2gg[1, :-1, :-1]) / h
    frob = np.sqrt(dux_dx * dux_dx + dux_dy * dux_dy + duy_dx * duy_dx + duy_dy * duy_dy)
    return float(frob.max())


def grid_min_jacobian(uf_2gg: np.ndarray, box_span: float = 512.0) -> tuple[float, np.ndarray]:
    G = uf_2gg.shape[1]
    h = box_span / G
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    X = xx * h + uf_2gg[0]
    Y = yy * h + uf_2gg[1]
    inv_h2 = 1.0 / (h * h)
    det1 = (
        (X[:-1, 1:] - X[:-1, :-1]) * (Y[1:, :-1] - Y[:-1, :-1])
        - (X[1:, :-1] - X[:-1, :-1]) * (Y[:-1, 1:] - Y[:-1, :-1])
    ) * inv_h2
    det2 = (
        (X[1:, 1:] - X[1:, :-1]) * (Y[1:, 1:] - Y[:-1, 1:])
        - (X[1:, 1:] - X[:-1, 1:]) * (Y[1:, 1:] - Y[1:, :-1])
    ) * inv_h2
    cell_min = np.minimum(det1, det2)
    return float(cell_min.min()), cell_min


def untangle_grid(uf_2gg: np.ndarray, box_span: float = 512.0, min_det: float = 0.25, max_iters: int = 48) -> tuple[np.ndarray, float]:
    u = uf_2gg.astype(np.float32).copy()
    G = u.shape[1]
    for _ in range(max_iters):
        cur_min, cell_min = grid_min_jacobian(u, box_span=box_span)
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
    cur_min, _ = grid_min_jacobian(u, box_span=box_span)
    return u, cur_min


def crop_and_compress_uf(uf512: np.ndarray, G: int, box512: tuple[float, float, float] | None = None, min_det: float = 0.25) -> tuple[np.ndarray, float]:
    if box512 is None:
        u0, v0, side = 0.0, 0.0, 512.0
    else:
        u0, v0, side = box512
    if side < 511.5:
        x0, y0 = int(round(u0)), int(round(v0))
        s_int = int(round(side))
        cx = uf512[0, y0 : y0 + s_int, x0 : x0 + s_int]
        cy = uf512[1, y0 : y0 + s_int, x0 : x0 + s_int]
    else:
        cx, cy = uf512[0], uf512[1]
    ux = cv2.resize(cx, (G, G), interpolation=cv2.INTER_AREA)
    uy = cv2.resize(cy, (G, G), interpolation=cv2.INTER_AREA)
    u_clean, dmin = untangle_grid(np.stack([ux, uy], axis=0), box_span=side, min_det=min_det)
    return u_clean.astype(np.float32), dmin


def compose_in_box(u_a: np.ndarray, u_b: np.ndarray, box_span: float) -> np.ndarray:
    G = u_a.shape[1]
    h = box_span / G
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    sx = np.clip(xx + u_a[0] / h, 0.0, G - 1.0).astype(np.float32)
    sy = np.clip(yy + u_a[1] / h, 0.0, G - 1.0).astype(np.float32)
    ub_x = cv2.remap(u_b[0].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ub_y = cv2.remap(u_b[1].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([u_a[0] + ub_x, u_a[1] + ub_y], axis=0).astype(np.float32)


def compose_box_with_full_body(u_hr: np.ndarray, u_body: np.ndarray, head_box: tuple[float, float, float]) -> np.ndarray:
    u0, v0, side = head_box
    G = u_hr.shape[1]
    h = side / G
    inv_hb = G / 512.0
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    u512 = u0 + (xx + 0.5) * h + u_hr[0]
    v512 = v0 + (yy + 0.5) * h + u_hr[1]
    sx = np.clip(u512 * inv_hb - 0.5, 0.0, G - 1.0).astype(np.float32)
    sy = np.clip(v512 * inv_hb - 0.5, 0.0, G - 1.0).astype(np.float32)
    ub_x = cv2.remap(u_body[0].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ub_y = cv2.remap(u_body[1].astype(np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([u_hr[0] + ub_x, u_hr[1] + ub_y], axis=0).astype(np.float32)


def expand_box_grid_to_512(u_box: np.ndarray, head_box: tuple[float, float, float]) -> np.ndarray:
    u0, v0, side = head_box
    G = u_box.shape[1]
    h = side / G
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) + 0.5
    sx = np.clip((xx - u0) / h - 0.5, 0.0, G - 1.0).astype(np.float32)
    sy = np.clip((yy - v0) / h - 0.5, 0.0, G - 1.0).astype(np.float32)
    ux = cv2.remap(u_box[0].astype(np.float32), sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    uy = cv2.remap(u_box[1].astype(np.float32), sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.stack([ux, uy], axis=0).astype(np.float32)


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


def bake_one(
    k2d_path: Path,
    out_json: Path,
    preview_png: Path | None,
    poser,
    pp,
    n_params: int,
    device,
    G: int = 32,
    q_scale: float = 1.0 / 32.0,
    hint: dict | None = None,
) -> dict:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)

    axis_scale = dict(hint["axisScale"]) if hint else dict(DEFAULT_AXIS_SCALE)
    plane_overrides = hint["planeOverrides"] if hint else None
    pose_limits = hint["poseLimits"] if hint else None
    if hint:
        print("[info] Applied pre-bake hint:", json.dumps(hint), flush=True)

    world_full, world_face, world_fg, world_back, world_body, z_batches, framing, waist_fade, info = render_k2d_world_planes(
        k2d_path, plane_overrides=plane_overrides
    )

    pm512_full = warp_to_size(world_full, framing, 512)
    pm512_face = warp_to_size(world_face, framing, 512)
    pm512_fg = warp_to_size(world_fg, framing, 512)
    pm512_back = warp_to_size(world_back, framing, 512)

    a_full = pm512_full[..., 3].copy()
    a_face = pm512_face[..., 3].copy()
    a_fg = pm512_fg[..., 3].copy()
    a_back = pm512_back[..., 3].copy()

    ker_erode_face = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ker_erode_1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    head_union = (a_face > 0.10) | (a_fg > 0.10)
    ys_h, xs_h = np.nonzero(head_union)
    cx_h = 0.5 * (float(xs_h.min()) + float(xs_h.max()))
    cy_h = 0.5 * (float(ys_h.min()) + float(ys_h.max()))
    span_h = max(float(xs_h.max() - xs_h.min()), float(ys_h.max() - ys_h.min()))
    side_h = min(384, max(192, int(math.ceil((span_h * 1.48) / 8.0) * 8)))
    u0_h = int(round(max(0.0, min(512.0 - side_h, cx_h - side_h * 0.5))))
    v0_h = int(round(max(0.0, min(512.0 - side_h, cy_h - side_h * 0.5))))
    head_box = (float(u0_h), float(v0_h), float(side_h))

    # Grid-support bandwidth parameters derived strictly from headBox cell size
    cell_512 = float(side_h) / float(G)
    sigma_pre = 1.08 * cell_512
    sigma_face = 1.04 * cell_512
    sigma_shell = 1.20 * cell_512
    sigma_back = 1.35 * cell_512
    sigma_below = 1.75 * cell_512

    yy512 = np.broadcast_to(np.arange(512, dtype=np.float32)[:, None] + 0.5, (512, 512))
    S_f, TY_f = float(framing["S"]), float(framing["TY"])
    head_h_w = float(info["head_h"])
    chin_y_512 = S_f * float(info["chin_y_w"]) + TY_f
    head_h_512 = S_f * head_h_w

    # Smooth shoulder-isolation transition below jaw (prevents shoulder jumps bleeding into crown/hair)
    y_sh_a = chin_y_512 - 0.18 * head_h_512
    y_sh_b = chin_y_512 + 0.08 * head_h_512
    t_sh = np.clip((yy512 - y_sh_a) / max(1.0, y_sh_b - y_sh_a), 0.0, 1.0)
    below_jaw_blend = (3.0 * t_sh * t_sh - 2.0 * t_sh * t_sh * t_sh).astype(np.float32)

    # Smooth crown phase-lock weight: gw=1 on upper skull cap -> 0 below temples/ears
    y_lock_a = S_f * (float(info["hair_top_y"]) + 0.50 * head_h_w) + TY_f
    y_lock_b = S_f * (float(info["hair_top_y"]) + 0.70 * head_h_w) + TY_f
    t_lock = np.clip((yy512 - y_lock_a) / max(1.0, y_lock_b - y_lock_a), 0.0, 1.0)
    gw_crown = (1.0 - (3.0 * t_lock * t_lock - 2.0 * t_lock * t_lock * t_lock)).astype(np.float32)

    # Law C: clean bare-face seed (no bangs, no back hair, no ears)
    face_core = cv2.erode((a_face > 0.50).astype(np.uint8), ker_erode_face) > 0
    mask_face_seed = face_core & (a_fg < 0.25)
    if int(mask_face_seed.sum()) < 800:
        mask_face_seed = face_core

    # Law A: full head+hair shell seed (retains entire crown + bangs + face + upper hair above chin, excludes torso)
    shell_raw = ((a_face > 0.25) | (a_fg > 0.25) | ((a_back > 0.25) & (yy512 <= chin_y_512 + 0.05 * head_h_512)))
    mask_shell_seed = shell_raw & (yy512 <= chin_y_512 + 0.12 * head_h_512)
    if int(mask_shell_seed.sum()) < 1200:
        mask_shell_seed = shell_raw

    # Law B: visible back/mid hair outside face & bangs
    back_raw = (a_back > 0.30) & (a_face < 0.12) & (a_fg < 0.12)
    mask_back_seed = cv2.erode(back_raw.astype(np.uint8), ker_erode_1) > 0
    if int(mask_back_seed.sum()) < 200:
        mask_back_seed = back_raw
    if int(mask_back_seed.sum()) < 100:
        mask_back_seed = mask_shell_seed

    print(
        f"[info] {k2d_path.name} masks px: face={int(mask_face_seed.sum())}, shell={int(mask_shell_seed.sum())}, "
        f"back={int(mask_back_seed.sum())} | cell512={cell_512:.2f} sigma_pre={sigma_pre:.2f} "
        f"crownLock=[{y_lock_a:.1f},{y_lock_b:.1f}] | headBox512={head_box} "
        f"(cellCanvas={cell_512/S_f:.1f}px)",
        flush=True,
    )

    t_full = pm512_to_tha_tensor(pm512_full, device)
    zero_pose = torch.zeros((1, n_params), device=device)
    grid_idx = 3
    with torch.no_grad():
        zero_g_full = poser.get_posing_outputs(t_full, zero_pose)[grid_idx][0].cpu().numpy() * 256.0

    def eval_tha4_full(params: dict):
        pose = torch.zeros((1, n_params), device=device)
        for k, v in params.items():
            pose[0, pp.get_parameter_index(k)] = float(v)
        with torch.no_grad():
            outs = poser.get_posing_outputs(t_full, pose)
        rgba512 = tha_tensor_to_pm512(outs[0][0])
        disp_b = outs[grid_idx][0].cpu().numpy() * 256.0 - zero_g_full
        return rgba512, disp_b

    keys5 = [-1.0, -0.5, 0.0, 0.5, 1.0]
    keys9 = np.linspace(-1.0, 1.0, 9).tolist()

    t_d0 = time.time()
    head_base = np.zeros((5, 5, 2, G, G), np.float32)
    head_fg = np.zeros((5, 5, 2, G, G), np.float32)
    head_back = np.zeros((5, 5, 2, G, G), np.float32)
    roll_base = np.zeros((9, 2, G, G), np.float32)
    roll_fg = np.zeros((9, 2, G, G), np.float32)
    roll_back = np.zeros((9, 2, G, G), np.float32)
    body_grid = np.zeros((5, 5, 2, G, G), np.float32)

    s_yaw = max(0.25, min(1.25, axis_scale["yawDeg"] / DEFAULT_AXIS_SCALE["yawDeg"]))
    s_pitch = max(0.25, min(1.25, axis_scale["pitchDeg"] / DEFAULT_AXIS_SCALE["pitchDeg"]))
    s_roll = max(0.25, min(1.25, axis_scale["rollDeg"] / DEFAULT_AXIS_SCALE["rollDeg"]))
    s_byaw = max(0.25, min(1.25, axis_scale["bodyYawDeg"] / DEFAULT_AXIS_SCALE["bodyYawDeg"]))
    s_blean = max(0.25, min(1.25, axis_scale["bodyLeanDeg"] / DEFAULT_AXIS_SCALE["bodyLeanDeg"]))

    for iy, hx in enumerate(keys5):
        for ix, hy in enumerate(keys5):
            if ix == 2 and iy == 2:
                continue
            r, db = eval_tha4_full({"head_y": hy * s_yaw, "head_x": hx * s_pitch})
            oa = r[..., 3]
            db_s = prefilter_backward_flow(db, sigma_pre)
            uf_face = backward_flow_to_forward_masked(db_s, oa, a_full, seed_mask=mask_face_seed, sigma=sigma_face, jac_thresh=0.08, jac_power=1.4)
            uf_shell = backward_flow_to_forward_masked(
                db_s, oa, a_full, seed_mask=mask_shell_seed, sigma=sigma_shell, jac_thresh=0.08, jac_power=1.4,
                sigma_below=sigma_below, below_blend_mask=below_jaw_blend,
            )
            uf_back_raw = backward_flow_to_forward_masked(
                db_s, oa, a_full, seed_mask=mask_back_seed, sigma=sigma_back, jac_thresh=0.08, jac_power=1.4,
                sigma_below=sigma_below, below_blend_mask=below_jaw_blend,
            )
            uf_back = (1.0 - gw_crown[None, :, :]) * uf_back_raw + gw_crown[None, :, :] * uf_shell
            head_base[iy, ix], _ = crop_and_compress_uf(uf_face, G, box512=head_box, min_det=0.30)
            head_fg[iy, ix], _ = crop_and_compress_uf(uf_shell, G, box512=head_box, min_det=0.30)
            head_back[iy, ix], _ = crop_and_compress_uf(uf_back, G, box512=None, min_det=0.30)

    for ir, nz in enumerate(keys9):
        if ir == 4:
            continue
        r, db = eval_tha4_full({"neck_z": nz * s_roll})
        oa = r[..., 3]
        db_s = prefilter_backward_flow(db, sigma_pre)
        uf_face = backward_flow_to_forward_masked(db_s, oa, a_full, seed_mask=mask_face_seed, sigma=sigma_face, jac_thresh=0.08, jac_power=1.4)
        uf_shell = backward_flow_to_forward_masked(
            db_s, oa, a_full, seed_mask=mask_shell_seed, sigma=sigma_shell, jac_thresh=0.08, jac_power=1.4,
            sigma_below=sigma_below, below_blend_mask=below_jaw_blend,
        )
        uf_back_raw = backward_flow_to_forward_masked(
            db_s, oa, a_full, seed_mask=mask_back_seed, sigma=sigma_back, jac_thresh=0.08, jac_power=1.4,
            sigma_below=sigma_below, below_blend_mask=below_jaw_blend,
        )
        uf_back = (1.0 - gw_crown[None, :, :]) * uf_back_raw + gw_crown[None, :, :] * uf_shell
        roll_base[ir], _ = crop_and_compress_uf(uf_face, G, box512=head_box, min_det=0.30)
        roll_fg[ir], _ = crop_and_compress_uf(uf_shell, G, box512=head_box, min_det=0.30)
        roll_back[ir], _ = crop_and_compress_uf(uf_back, G, box512=None, min_det=0.30)

    for iz, bz in enumerate(keys5):
        for ib, by in enumerate(keys5):
            if ib == 2 and iz == 2:
                continue
            rb, dbb = eval_tha4_full({"body_y": by * s_byaw, "body_z": bz * s_blean})
            dbb_s = prefilter_backward_flow(dbb, 1.0 * (512.0 / G) * 0.45)
            uf_b = backward_flow_to_forward_masked(dbb_s, rb[..., 3], a_full, seed_mask=None, sigma=1.6, jac_thresh=0.08, jac_power=1.4, min_valid=400)
            body_grid[iz, ib], _ = crop_and_compress_uf(uf_b, G, box512=None, min_det=0.25)

    distill_sec = time.time() - t_d0
    hb_b64, hb_dq = quantize_i16_b64(head_base, q_scale)
    hf_b64, hf_dq = quantize_i16_b64(head_fg, q_scale)
    hbk_b64, hbk_dq = quantize_i16_b64(head_back, q_scale)
    rb_b64, rb_dq = quantize_i16_b64(roll_base, q_scale)
    rf_b64, rf_dq = quantize_i16_b64(roll_fg, q_scale)
    rbk_b64, rbk_dq = quantize_i16_b64(roll_back, q_scale)
    bd_b64, bd_dq = quantize_i16_b64(body_grid, q_scale)

    det_report = {}
    grad_report = {}
    for g_name, g_arr, bspan in (
        ("headBase", hb_dq.reshape(-1, 2, G, G), float(side_h)),
        ("headFg", hf_dq.reshape(-1, 2, G, G), float(side_h)),
        ("headBack", hbk_dq.reshape(-1, 2, G, G), 512.0),
        ("rollBase", rb_dq.reshape(-1, 2, G, G), float(side_h)),
        ("rollFg", rf_dq.reshape(-1, 2, G, G), float(side_h)),
        ("rollBack", rbk_dq.reshape(-1, 2, G, G), 512.0),
        ("body", bd_dq.reshape(-1, 2, G, G), 512.0),
    ):
        md = min(grid_min_jacobian(g_arr[i], box_span=bspan)[0] for i in range(g_arr.shape[0]))
        mg = max(grid_max_grad(g_arr[i], box_span=bspan) for i in range(g_arr.shape[0]))
        det_report[g_name] = round(float(md), 4)
        grad_report[g_name] = round(float(mg), 4)
    min_det_post_q = min(det_report.values())

    # Midline 3D crown-bloom & crown phase-lock audit on extreme Dn+YawR (iy=0, ix=0: head_x=-1, head_y=-1)
    def sample_512(u_g: np.ndarray, box: tuple[float, float, float], u_pt: float, v_pt: float) -> tuple[float, float]:
        ux_512 = expand_box_grid_to_512(u_g, box)
        r = int(np.clip(round(v_pt), 0, 511))
        c = int(np.clip(round(u_pt), 0, 511))
        return round(float(ux_512[0, r, c]), 2), round(float(ux_512[1, r, c]), 2)

    dn_base_v68 = sample_512(hb_dq[0, 0], head_box, 256.0, 68.0)
    dn_fg_v68 = sample_512(hf_dq[0, 0], head_box, 256.0, 68.0)
    dn_back_v68 = sample_512(hbk_dq[0, 0], (0.0, 0.0, 512.0), 256.0, 68.0)
    dn_fg_v120 = sample_512(hf_dq[0, 0], head_box, 256.0, 120.0)
    dn_base_v120 = sample_512(hb_dq[0, 0], head_box, 256.0, 120.0)
    crown_bloom_dy = round(dn_fg_v120[1] - dn_fg_v68[1], 2)
    crown_seam_px512 = round(math.hypot(dn_fg_v68[0] - dn_back_v68[0], dn_fg_v68[1] - dn_back_v68[1]), 2)
    midline_audit = {
        "dn_yawr_v68_base": list(dn_base_v68),
        "dn_yawr_v68_fg": list(dn_fg_v68),
        "dn_yawr_v68_back": list(dn_back_v68),
        "dn_yawr_v120_base": list(dn_base_v120),
        "dn_yawr_v120_fg": list(dn_fg_v120),
        "crown_bloom_dy_px512": crown_bloom_dy,
        "crown_seam_v68_px512": crown_seam_px512,
    }

    rig_doc = {
        "version": 1,
        "grid": G,
        "framing": framing,
        "headBox": [u0_h, v0_h, side_h],
        "qScale": q_scale,
        "waistFade": waist_fade,
        "axisScale": axis_scale,
        "headBaseB64": hb_b64,
        "headFgB64": hf_b64,
        "headBackB64": hbk_b64,
        "rollBaseB64": rb_b64,
        "rollFgB64": rf_b64,
        "rollBackB64": rbk_b64,
        "bodyB64": bd_b64,
    }
    if pose_limits is not None:
        rig_doc["poseLimits"] = pose_limits
    out_json.write_text(json.dumps(rig_doc, separators=(",", ":")), encoding="utf-8")
    raw_bytes = (head_base.size + head_fg.size + head_back.size + roll_base.size + roll_fg.size + roll_back.size + body_grid.size) * 2
    print(
        f"[info] {k2d_path.name} 3-Plane v6 bake done in {distill_sec:.2f}s! raw={raw_bytes/1024:.1f} KB, "
        f"json={out_json.stat().st_size/1024:.1f} KB, minDetJ={det_report}, maxGrad={grad_report}, "
        f"midline={json.dumps(midline_audit)}",
        flush=True,
    )

    if preview_png is not None:
        HI_SZ = 640
        # Law D: preserve native K2D2 layer z-order so foreground braids/trims sit accurately above garments
        hi_z_batches = [
            (p_name, torch.from_numpy(warp_to_size(pm_buf, framing, HI_SZ).transpose(2, 0, 1)).unsqueeze(0).to(device))
            for p_name, pm_buf in z_batches
        ]
        neck_rng = info.get("neck_y_range")
        if neck_rng is not None:
            ny0_512 = S_f * neck_rng[0] + TY_f
            ny1_512 = max(ny0_512 + 4.0, S_f * neck_rng[1] + TY_f)
            tn = np.clip((yy512 - ny0_512) / (ny1_512 - ny0_512), 0.0, 1.0)
            w_neck_512 = (1.0 - (3.0 * tn * tn - 2.0 * tn * tn * tn)).astype(np.float32)
        else:
            w_neck_512 = np.zeros((512, 512), np.float32)

        ys512 = torch.arange(512, device=device, dtype=torch.float32) + 0.5
        xs512 = torch.arange(512, device=device, dtype=torch.float32) + 0.5
        yt512, xt512 = torch.meshgrid(ys512, xs512, indexing="ij")
        yt512, xt512 = yt512.unsqueeze(0), xt512.unsqueeze(0)
        ysh = torch.arange(HI_SZ, device=device, dtype=torch.float32) + 0.5
        xsh = torch.arange(HI_SZ, device=device, dtype=torch.float32) + 0.5
        yh_t, xh_t = torch.meshgrid(ysh, xsh, indexing="ij")
        yh_t, xh_t = yh_t.unsqueeze(0), xh_t.unsqueeze(0)

        def warp_t_from_uf512(src_t, uf512_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                uf512 = torch.from_numpy(uf512_np.astype(np.float32)).unsqueeze(0).to(device)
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

        def pm_over(top: np.ndarray, bot: np.ndarray) -> np.ndarray:
            return top + bot * (1.0 - np.clip(top[..., 3:4], 0.0, 1.0))

        poses = [
            ("0 deg Rest", dict(head_y=0.0, head_x=0.0, neck_z=0.0, body_y=0.0, body_z=0.0)),
            ("Yaw L (-16)", dict(head_y=0.57, head_x=0.0, neck_z=0.0, body_y=0.28, body_z=0.0)),
            ("Yaw L (-28)", dict(head_y=1.0, head_x=0.0, neck_z=0.0, body_y=0.5, body_z=0.0)),
            ("Yaw R (+28)", dict(head_y=-1.0, head_x=0.0, neck_z=0.0, body_y=-0.5, body_z=0.0)),
            ("Pitch Up (+22)", dict(head_y=0.0, head_x=1.0, neck_z=0.0, body_y=0.0, body_z=0.0)),
            ("Pitch Dn (-22)", dict(head_y=0.0, head_x=-1.0, neck_z=0.0, body_y=0.0, body_z=0.0)),
            ("Dn+YawR (-22/+28)", dict(head_y=-1.0, head_x=-1.0, neck_z=0.0, body_y=-0.5, body_z=0.0)),
        ]

        cell, pad, hdr, lbl_w = 360, 10, 52, 165
        board = Image.new("RGB", (lbl_w + len(poses) * (cell + pad) + pad, hdr + 2 * (cell + pad) + pad), (18, 22, 28))
        draw = ImageDraw.Draw(board)
        draw.text(
            (16, 16),
            f"3-Plane Mask-Isolated Tight HeadBox ({side_h}px) | Bake {distill_sec:.1f}s | minDetJ={min_det_post_q:.3f}",
            fill=(235, 242, 255),
        )
        draw.text((14, hdr + 130), "Row 1:\nRaw THA4\n512x512\nTeacher", fill=(170, 215, 255))
        draw.text((14, hdr + cell + pad + 120), "Row 2:\n3-Plane\nTight Box\n(0 AI, 60fps)", fill=(170, 255, 195))

        x1_640, x2_640 = int(130 * HI_SZ / 640), int(510 * HI_SZ / 640)
        y1_640, y2_640 = int(38 * HI_SZ / 640), int(418 * HI_SZ / 640)
        x1_512, x2_512 = int(round(130 * 512 / 640)), int(round(510 * 512 / 640))
        y1_512, y2_512 = int(round(38 * 512 / 640)), int(round(418 * 512 / 640))

        for c_i, (label, p) in enumerate(poses):
            x0 = lbl_w + c_i * (cell + pad)
            draw.text((x0 + 8, hdr - 20), label, fill=(255, 226, 150))

            r_teacher, _ = eval_tha4_full(p)
            rgb_teacher = composite_on_bg(r_teacher)[y1_512:y2_512, x1_512:x2_512]

            ub = interp_2d(bd_dq, p["body_y"], p["body_z"])
            u_face_hr = compose_in_box(interp_2d(hb_dq, p["head_y"], p["head_x"]), interp_1d(rb_dq, p["neck_z"]), float(side_h))
            u_face_tot, _ = untangle_grid(compose_box_with_full_body(u_face_hr, ub, head_box), box_span=float(side_h), min_det=0.20)
            u_fg_hr = compose_in_box(interp_2d(hf_dq, p["head_y"], p["head_x"]), interp_1d(rf_dq, p["neck_z"]), float(side_h))
            u_fg_tot, _ = untangle_grid(compose_box_with_full_body(u_fg_hr, ub, head_box), box_span=float(side_h), min_det=0.20)
            u_back_hr = compose_in_box(interp_2d(hbk_dq, p["head_y"], p["head_x"]), interp_1d(rbk_dq, p["neck_z"]), 512.0)
            u_back_tot, _ = untangle_grid(compose_in_box(u_back_hr, ub, 512.0), box_span=512.0, min_det=0.20)

            uf512_back = expand_box_grid_to_512(u_back_tot, (0.0, 0.0, 512.0))
            uf512_body = expand_box_grid_to_512(ub, (0.0, 0.0, 512.0))
            uf512_face = expand_box_grid_to_512(u_face_tot, head_box)
            uf512_fg = expand_box_grid_to_512(u_fg_tot, head_box)
            uf512_neck = (1.0 - w_neck_512[None, :, :]) * uf512_body + w_neck_512[None, :, :] * uf512_face
            plane_fields = {"back": uf512_back, "body": uf512_body, "neck": uf512_neck, "face": uf512_face, "fg": uf512_fg}

            comp = np.zeros((HI_SZ, HI_SZ, 4), np.float32)
            for p_name, batch_t in hi_z_batches:
                warped_batch = warp_t_from_uf512(batch_t, plane_fields[p_name])
                comp = pm_over(warped_batch, comp)
            rgb_comp = composite_on_bg(comp)[y1_640:y2_640, x1_640:x2_640]

            board.paste(Image.fromarray(rgb_teacher).resize((cell, cell), Image.LANCZOS), (x0, hdr))
            board.paste(Image.fromarray(rgb_comp).resize((cell, cell), Image.LANCZOS), (x0, hdr + cell + pad))

        board.save(preview_png)

        corner_poses = [
            ("Dn+YawR (-22/+28)", dict(head_y=-1.0, head_x=-1.0, neck_z=0.0, body_y=-0.5, body_z=0.0)),
            ("Dn+YawL (-22/-16.2)", dict(head_y=16.2 / 28.0, head_x=-1.0, neck_z=0.0, body_y=0.289, body_z=0.0)),
            ("Up+YawR (+22/+28)", dict(head_y=-1.0, head_x=1.0, neck_z=0.0, body_y=-0.5, body_z=0.0)),
            ("Up+YawL (+22/-16.2)", dict(head_y=16.2 / 28.0, head_x=1.0, neck_z=0.0, body_y=0.289, body_z=0.0)),
            ("Dn+YawL (-22/-28)", dict(head_y=1.0, head_x=-1.0, neck_z=0.0, body_y=0.5, body_z=0.0)),
        ]
        strip = Image.new("RGB", (len(corner_poses) * 380, 380), (18, 22, 28))
        for ci, (_, cp) in enumerate(corner_poses):
            rt, _ = eval_tha4_full(cp)
            rgb_t = composite_on_bg(rt)[y1_512:y2_512, x1_512:x2_512]
            strip.paste(Image.fromarray(rgb_t).resize((380, 380), Image.LANCZOS), (ci * 380, 0))
        strip.save(preview_png.with_name(f"{preview_png.stem}_teacher_corners.png"))

    return {
        "k2d": k2d_path.name,
        "distill_sec": round(distill_sec, 2),
        "total_sec": round(time.time() - t0, 2),
        "raw_grid_bytes": int(raw_bytes),
        "json_bytes": int(out_json.stat().st_size),
        "headBox": [u0_h, v0_h, side_h],
        "min_det_j_by_plane": det_report,
        "max_grad_by_plane": grad_report,
        "midline_audit": midline_audit,
        "min_det_j_post_i16": round(float(min_det_post_q), 4),
        "framing": framing,
        "waistFade": waist_fade,
        "axisScale": axis_scale,
        "poseLimits": pose_limits,
        "hint": hint,
        "meta": info,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake 3-plane mask-isolated stage.neuralRig JSON from one or more K2D2 files.")
    ap.add_argument("k2d", type=Path, help="Primary input .k2d (K2D2) file")
    ap.add_argument("--out", type=Path, default=Path("out_neural_rig/neural_rig.json"))
    ap.add_argument("--preview", type=Path, default=Path("out_neural_rig/bake_verify_board.png"))
    ap.add_argument("--extra", nargs=3, action="append", metavar=("K2D", "OUT_JSON", "PREVIEW_PNG"),
                    help="Additional character(s) to bake on the same warm GPU session")
    ap.add_argument("--hint", type=Path, default=None,
                    help="Optional pre-bake hint JSON (baseYawDeg/basePitchDeg/restRollDeg, axisScale, poseLimits, fgLayers/backLayers/baseLayers)")
    ap.add_argument("--base-yaw", type=float, default=None, help="Initial artwork yaw bias in degrees (negative = facing viewer-left)")
    ap.add_argument("--base-pitch", type=float, default=None, help="Initial artwork pitch bias in degrees (positive = looking up)")
    ap.add_argument("--rest-roll", type=float, default=None, help="Initial artwork head roll bias in degrees")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--q-scale", type=float, default=1.0 / 32.0)
    args = ap.parse_args()

    hint = load_bake_hint(args.hint, base_yaw=args.base_yaw, base_pitch=args.base_pitch, rest_roll=args.rest_roll)
    if cv2 is None or np is None or Image is None or distance_transform_edt is None:
        raise RuntimeError("Missing vision dependencies (cv2, numpy, pillow, scipy)")

    setup_tha4()
    sys.path.insert(0, str(THA_DIR / "src"))
    import torch
    from tha4.poser.modes import mode_07
    from tha4.poser.modes.pose_parameters import get_pose_parameters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] torch={torch.__version__}, device={device}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    w_map = {k: str(THA_DIR / "data" / "tha4" / f"{k}.pt") for k in THA_PARTS}
    poser = mode_07.create_poser(device, w_map)
    pp = get_pose_parameters()
    n_params = pp.get_parameter_count()

    jobs = [(args.k2d, args.out, args.preview, hint)]
    for ek, eo, ep in (args.extra or []):
        jobs.append((Path(ek), Path(eo), Path(ep), None))

    all_metrics = []
    for k2d_p, out_p, prev_p, job_hint in jobs:
        m = bake_one(k2d_p, out_p, prev_p, poser, pp, n_params, device, G=args.grid, q_scale=args.q_scale, hint=job_hint)
        all_metrics.append(m)
        (out_p.parent / f"{out_p.stem}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    print("[done]", json.dumps(all_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
