#!/usr/bin/env python3
"""nb3_forge.py — Universal Perception-Grounded Single-Hop Live2D Pipeline (Nano Banana 3).

Character-agnostic, zero hardcoded crop coordinates, zero manual Z-order tables:
  Stage 0  : 2K Dense Visual Perception (part_seg, depth, normals, clay, metalness)
  Plan     : Auto-discover present parts & square super-res crop boxes from Stage-0 part_seg.png
  Stage 1  : Single-hop decomposition directly from [orig, clay, part_seg] (all <= 6 layers/call)
  Assemble : 3-Stratum + DAG Visible-Surface Ownership Z-order solver + General Semantic Leak Gate
             + Strictly-Safe Optical Anchoring + Compact Nested PSD + Standardized nb3_pack.json + QA Audit

Usage:
  python3 nb3_forge.py stage0   --input <char_rgba.png> --out <dir>
  python3 nb3_forge.py plan     --input <char_rgba.png> --out <dir>
  python3 nb3_forge.py split    --input <char_rgba.png> --out <dir> [--tasks t1,t2,...]
  python3 nb3_forge.py assemble --input <char_rgba.png> --out <dir>
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-nano-banana-3"
API_REVISION = "2026-05-20"
W = H = 2048

# Universal 11-Class Live2D Semantic Palette (character-agnostic!)
SEMANTIC_PALETTE = {
    "bg":            (0,   0,   0),
    "back_hair":     (0,   51,  204),  # Pure Dark Blue
    "front_hair":    (0,   238, 255),  # Bright Cyan
    "headwear":      (255, 238, 0),    # Pure Yellow
    "accessories":   (255, 34,  34),   # Pure Red
    "face":          (255, 204, 153),  # Warm Peach
    "neck_chest":    (255, 68,  170),  # Hot Pink
    "sleeves_outer": (0,   221, 68),   # Bright Green
    "arms_hands":    (255, 119, 0),    # Vivid Orange
    "topwear":       (221, 0,   238),  # Bright Magenta
    "waist_belt":    (221, 221, 221),  # Pure Light Gray
    "lower_garment": (119, 34,  255),  # Deep Purple
}

# Universal Stage-0 Perception Prompts (100% character-agnostic!)
STAGE0_PROMPTS = {
    "depth": (
        "Compute a dense, pixel-aligned camera-space depth map of this 2D anime/illustrated character on a pure solid black (#000000) background. "
        "Preserve the EXACT silhouette, pixel coordinates, scale, and pose (do NOT shift, crop, or alter any edge). "
        "Encode relative camera depth as a smooth, high-precision monochrome grayscale map: closest foreground surfaces (front bangs, raised hands/forearms, front lapels/accessories, front cloth folds) are brightest white (#FFFFFF); farthest surfaces behind the torso (back hair behind shoulders/sleeves/body) are darkest gray (#202020). "
        "Pay STRICT attention to true 3D occlusion order: any hair hanging behind the neck, shoulders, sleeves, or torso MUST be darker/deeper than the shoulders, sleeves, and arms in front of it. "
        "Output ONLY this clean single grayscale depth map image."
    ),
    "normals": (
        "Predict a dense, pixel-aligned camera-space 3D surface normal map of this 2D character illustration on a pure solid black (#000000) background. "
        "Preserve the EXACT silhouette, pixel coordinates, scale, and pose (do NOT shift or crop). "
        "Use standard OpenGL camera-space RGB normal encoding: Red = X (-1 left -> 0, +1 right -> 255), Green = Y (-1 down -> 0, +1 up -> 255), Blue = Z (0 grazing -> 128, +1 facing camera -> 255; flat camera-facing = RGB(128,128,255)). "
        "Render rich, sculptural 3D surface curvature across the face, nose ridge, collar/chest, arms, hands, layered garment folds, and voluminous hair locks. "
        "Output ONLY this clean single RGB surface normal map image."
    ),
    "clay": (
        "Render a clean, pixel-aligned 3D matte white clay / ambient-occlusion sculpture ('白模') of this 2D character on a pure solid black (#000000) background. "
        "Preserve the EXACT silhouette, pixel coordinates, scale, hair strands, fingers, clothing folds, and accessories (do NOT shift or crop). "
        "Strip away ALL color, albedo texture, makeup, and flat ink lines; show ONLY smooth matte light-gray/white sculptural 3D geometry with soft studio key lighting from top-left and crisp ambient occlusion shadows inside every overlap crease (hair over forehead, chin over neck/collar, outer sleeves/robes over torso/arms, raised hands over waist/torso, garments over back hair). "
        "Output ONLY this single 3D white clay sculpture image."
    ),
    "part_seg": (
        "Produce a crisp, pixel-aligned universal Live2D semantic part segmentation map of this 2D character on a pure solid black (#000000) background. "
        "Preserve the EXACT silhouette, pixel coordinates, and fine hair/finger edges (do NOT shift or crop). "
        "Fill every visible part with a FLAT, UNIFORM, HIGH-CONTRAST solid RGB color (NO shading, NO gradients, NO outlines) using this EXACT legend (omit any category not present on this character):\n"
        "- Pure Dark Blue (#0033CC): ALL back hair hanging BEHIND the head, neck, shoulders, sleeves, or torso (including hair visible behind/below armpits or sleeves!);\n"
        "- Bright Cyan (#00EEFF): front hair crown, top bun/hair mass, forehead bangs, and side cheek/front locks strictly IN FRONT of the face, neck, and shoulders (NEVER color hair behind shoulders/sleeves cyan!);\n"
        "- Pure Yellow (#FFEE00): headwear & hair ornaments (hairpins, hats, ribbons, crowns, hairclips, horns);\n"
        "- Pure Red (#FF2222): jewelry & hanging accessories (earrings, tassels, necklaces, chokers, glasses, brooches);\n"
        "- Warm Peach (#FFCC99): head/face skin, ears, eyes, eyebrows, nose, mouth;\n"
        "- Hot Pink (#FF44AA): bare neck skin and any exposed bare collarbone/chest/shoulder skin;\n"
        "- Bright Green (#00DD44): outer sleeves, wide sleeves, off-shoulder wraps, jackets, coats, outer robes draped over the shoulders and arms;\n"
        "- Vivid Orange (#FF7700): bare arms, fitted inner sleeves/gloves, wrists, palms, hands, and fingers (especially any hand resting in front of the waist or chest!);\n"
        "- Bright Magenta (#DD00EE): main upper-torso garment / inner robe / shirt / blouse / bodice / collar;\n"
        "- Pure Light Gray (#DDDDDD): waist belt, waist sash, obi, corset, or waist tie;\n"
        "- Deep Purple (#7722FF): lower garment below the waist (skirt, lower robe, pants, shorts, legs).\n"
        "Output ONLY this single flat color-coded segmentation map image."
    ),
    "metalness": (
        "Predict a dense, pixel-aligned PBR metalness and specular reflectance map of this 2D character on a pure solid black (#000000) background. "
        "Preserve the EXACT pixel coordinates and fine decorative details (do NOT shift or crop). "
        "Encode reflectance as grayscale: pure white (#FFFFFF) for metallic hardware, clasps, gold/silver embroidery, hairpins, jewelry frames, and gemstones; medium-bright gray (#909090-#C0C0C0) for satin/silk sheen and polished trims; dim gray (#282828-#484848) for soft hair highlights; pure black (#000000) for matte skin, matte cloth, and background. "
        "Output ONLY this single grayscale PBR metalness map image."
    ),
}

COMMON_SPLIT_HEADER = (
    "You are a master Live2D character rigger performing SINGLE-HOP high-fidelity multi-layer decomposition directly from "
    "Image 1 (ORIGINAL 2D artwork). Use Image 2 (3D White Clay Sculpture showing exact 3D volume and overlap creases) "
    "and Image 3 (Color-Coded Universal Semantic Part Map) strictly as spatial and occlusion guides.\n"
    "CRITICAL FIDELITY RULES:\n"
    "1. Preserve 100% of Image 1's EXACT original pixel coordinates, scale, silhouette, art style, lineart weight, shading, material transitions (bare skin vs sleeve/glove cuffs vs trims), and color palette on every visible pixel (do NOT brighten, flatten, oversharpen, shift cuffs, or invent details).\n"
    "2. You MUST output the exact number of SEPARATE full-canvas registered RGBA layer images listed below on transparent backgrounds, strictly back-to-front in z-order.\n"
    "3. Cleanly inpaint ONLY hidden areas occluded behind front parts so joint rotation and physics sway never open gaps.\n"
)


# -------------------- PSD PackBits Utilities --------------------
def packbits_encode_row(row: bytes) -> bytes:
    out = bytearray()
    n = len(row)
    i = 0
    while i < n:
        run_end = i + 1
        while run_end < n and row[run_end] == row[i] and (run_end - i) < 128:
            run_end += 1
        run_len = run_end - i
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(row[i])
            i = run_end
        else:
            lit_start = i
            i += 1
            while i < n and (i - lit_start) < 128:
                if i + 2 < n and row[i] == row[i + 1] == row[i + 2]:
                    break
                i += 1
            out.append(i - lit_start - 1)
            out.extend(row[lit_start:i])
    return bytes(out)


def encode_rle_channel(arr2d: np.ndarray) -> bytes:
    h, w = arr2d.shape
    if h == 0 or w == 0:
        return struct.pack(">H", 0)
    rows = [packbits_encode_row(arr2d[y].tobytes()) for y in range(h)]
    counts = b"".join(struct.pack(">H", len(r)) for r in rows)
    return struct.pack(">H", 1) + counts + b"".join(rows)


# -------------------- NB3 API Client --------------------
def call_nb3(
    img_paths: list[tuple[str, Path]],
    prompt: str,
    image_size: str,
    out_dir: Path,
    tag: str,
    thinking: str = "medium",
    single_output: bool = False,
) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in environment")
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = []
    for label, p in img_paths:
        if label:
            inputs.append({"type": "text", "text": label})
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        inputs.append({"type": "image", "mime_type": mime, "data": b64})
    inputs.append({"type": "text", "text": prompt})

    payload = {
        "model": MODEL,
        "input": inputs,
        "generation_config": {"thinking_level": thinking},
        "response_format": {
            "type": "image",
            "aspect_ratio": "1:1",
            "mime_type": "image/png",
            "image_size": image_size,
        },
    }
    req_path = out_dir / f"{tag}_req.json"
    resp_path = out_dir / f"{tag}_resp.json"
    req_path.write_text(json.dumps(payload), encoding="utf-8")

    t0 = time.time()
    proc = subprocess.run(
        [
            "curl", "-sS", "--max-time", "360",
            "-w", "\n%{http_code}",
            "-X", "POST", ENDPOINT,
            "-H", f"x-goog-api-key: {api_key}",
            "-H", "Content-Type: application/json",
            "-H", f"Api-Revision: {API_REVISION}",
            "-d", f"@{req_path}",
            "-o", str(resp_path),
        ],
        capture_output=True,
        text=True,
    )
    elapsed = round(time.time() - t0, 2)
    req_path.unlink(missing_ok=True)
    http_code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "000"
    raw = resp_path.read_text(encoding="utf-8", errors="replace") if resp_path.exists() else ""

    info = {
        "tag": tag, "image_size": image_size, "thinking": thinking,
        "http_code": http_code, "elapsed_s": elapsed,
        "layers": [], "status": None, "error": None, "usage": None,
    }
    try:
        doc = json.loads(raw)
    except Exception as e:
        info["error"] = f"non-JSON ({e}): {raw[:300]}"
        (out_dir / f"{tag}_meta.json").write_text(json.dumps(info, indent=2))
        return info

    info["status"] = doc.get("status")
    info["error"] = doc.get("error")
    info["usage"] = doc.get("usage")
    imgs = []
    for step in doc.get("steps") or []:
        if isinstance(step, dict) and step.get("type") == "model_output":
            for b in step.get("content") or []:
                if isinstance(b, dict) and b.get("type") == "image" and b.get("data"):
                    imgs.append(b["data"])

    # Deduplicate exact duplicate final frame (NB3 occasionally emits final layer twice)
    dedup_imgs = []
    for b64 in imgs:
        if dedup_imgs and b64 == dedup_imgs[-1]:
            continue
        dedup_imgs.append(b64)

    for idx, b64 in enumerate(dedup_imgs):
        lp = out_dir / (f"{tag}.png" if (single_output and len(dedup_imgs) == 1) else f"{tag}_layer_{idx:02d}.png")
        lp.write_bytes(base64.b64decode(b64))
        info["layers"].append(str(lp))

    resp_path.unlink(missing_ok=True)
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(info, indent=2))
    print(f"[{tag}] http={http_code} elapsed={elapsed}s imgs={len(dedup_imgs)} status={info['status']} err={info['error']}", flush=True)
    return info


# -------------------- Semantic Parsing & Auto-Planning --------------------
def load_rgba_2k(p: Path) -> np.ndarray:
    im = Image.open(p).convert("RGBA")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


def parse_semantic_masks(seg_rgb: np.ndarray) -> dict[str, np.ndarray]:
    names = list(SEMANTIC_PALETTE.keys())
    pal = np.array([SEMANTIC_PALETTE[k] for k in names], dtype=np.float32)
    flat = seg_rgb.reshape(-1, 3).astype(np.float32)
    idx_out = np.empty(flat.shape[0], dtype=np.uint8)
    chunk = 524288
    for s in range(0, flat.shape[0], chunk):
        sub = flat[s:s + chunk]
        dists = ((sub[:, None, :] - pal[None, :, :]) ** 2).sum(axis=-1)
        idx_out[s:s + chunk] = np.argmin(dists, axis=-1).astype(np.uint8)
    label_map = idx_out.reshape(H, W)
    return {name: (label_map == i) for i, name in enumerate(names)}


def clean_semantic_mask(mask: np.ndarray, min_comp_px: int = 80) -> np.ndarray:
    """Remove 1-2px anti-aliased color-bleed speckles along semantic boundaries before bbox/crop."""
    opened = ndi.binary_opening(mask, iterations=1)
    lbl, n = ndi.label(opened)
    if n == 0:
        return mask
    sizes = ndi.sum(opened, lbl, range(1, n + 1))
    keep = np.zeros_like(mask, dtype=bool)
    max_s = float(np.max(sizes)) if len(sizes) else 0.0
    thr = max(min_comp_px, int(max_s * 0.015))
    for k, s in enumerate(sizes, start=1):
        if s >= thr:
            keep |= (lbl == k)
    return keep if keep.any() else mask


def square_bbox_from_mask(mask: np.ndarray, pad: float = 1.5, min_side: int = 280, y_shift_frac: float = 0.0) -> list[int]:
    cm = clean_semantic_mask(mask)
    ys, xs = np.where(cm)
    if len(ys) == 0:
        return [0, 0, W, H]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0, y1 - y0
    side = int(max(min_side, max(bw, bh) * pad))
    side = min(side, W)
    cx = (x0 + x1) // 2
    cy = int((y0 + y1) // 2 + bh * y_shift_frac)
    ox = max(0, min(W - side, cx - side // 2))
    oy = max(0, min(H - side, cy - side // 2))
    return [ox, oy, ox + side, oy + side]


def build_auto_plan(orig_path: Path, out_root: Path) -> dict:
    s0 = out_root / "stage0"
    seg_rgb = np.array(Image.open(s0 / "part_seg.png").convert("RGB").resize((W, H), Image.NEAREST))
    masks = parse_semantic_masks(seg_rgb)
    counts = {k: int(v.sum()) for k, v in masks.items()}

    # Auto-compute crop boxes purely from Stage-0 semantic masks (ZERO hardcoded coords!)
    face_m = clean_semantic_mask(masks["face"])
    head_box = square_bbox_from_mask(face_m, pad=2.15, min_side=520, y_shift_frac=-0.12)
    # Eyes sit in upper-middle band of the face mask!
    fys, fxs = np.where(face_m)
    fy0, fy1 = int(fys.min()), int(fys.max())
    fx0, fx1 = int(fxs.min()), int(fxs.max())
    eye_band = face_m.copy()
    eye_band[:int(fy0 + (fy1 - fy0) * 0.12), :] = False
    eye_band[int(fy0 + (fy1 - fy0) * 0.65):, :] = False
    eyes_box = square_bbox_from_mask(eye_band, pad=1.40, min_side=340, y_shift_frac=0.0)

    tasks = []

    # 1) Back Hair (2K, 4L)
    if counts["back_hair"] >= 1500:
        tasks.append({
            "id": "back_hair", "sem": "back_hair", "stratum": 0, "size": "2K", "crop": None,
            "layer_specs": [
                ("back_hair_core", True),
                ("back_hair_left_clump", True),
                ("back_hair_right_clump", True),
                ("back_hair_accent_strands", False),
            ],
            "prompt": COMMON_SPLIT_HEADER + (
                "Decompose ONLY the back hair corresponding to the Dark Blue (#0033CC) region in Image 3 (Semantic Part Map) — "
                "including ALL hair visible behind the neck, shoulders, sleeves, or torso. Cleanly inpaint the hidden central sheet behind the head/neck/torso so head tilting never opens holes. "
                "Output 4 separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
                "(1) back_hair_core: broad continuous central sheet of back hair behind head, neck, and torso;\n"
                "(2) back_hair_left_clump: viewer-left outer flowing hair clump for independent sway;\n"
                "(3) back_hair_right_clump: viewer-right outer flowing hair clump for independent sway;\n"
                "(4) back_hair_accent_strands: outermost delicate floating hair tips and stray wisps."
            ),
        })

    # 2) Torso Foundation (2K, auto-adapted 2-3L depending on whether neck_chest / waist_belt / lower_garment exist!)
    tf_parts = []
    tf_specs = []
    if counts["neck_chest"] >= 800:
        tf_parts.append("neck_and_chest_skin: ONLY the continuous bare neck cylinder and exposed collarbone/chest/shoulder skin (Hot Pink #FF44AA in Image 3), extending smoothly 40px upward BEHIND the jawline using shaded neck-shadow tone (NEVER draw a bright white face/chin outline on top of the neck!), and cleanly removing/inpainting behind any necklace, collar overlap, or draping hair")
        tf_specs.append(("neck_chest_skin", "neck_chest", True))
    if counts["lower_garment"] >= 1500:
        tf_parts.append("lower_garment_base: ONLY the lower garment below the waist (Deep Purple #7722FF in Image 3), cleanly extending slightly upward behind the waist belt/sash")
        tf_specs.append(("lower_garment_base", "lower_garment", True))
    if counts["waist_belt"] >= 1200:
        tf_parts.append("waist_belt: ONLY the waist belt, sash, obi, or corset (Light Gray #DDDDDD in Image 3), cleanly REMOVING and inpainting behind any Vivid Orange hand/fingers or ribbons resting in front of it")
        tf_specs.append(("waist_belt", "waist_belt", True))
    if tf_parts:
        numbered = ";\n".join(f"({i+1}) {desc}" for i, desc in enumerate(tf_parts))
        tasks.append({
            "id": "torso_foundation", "sem": "multi", "stratum": 1, "size": "2K", "crop": None,
            "layer_specs": [(n, a) for n, _, a in tf_specs],
            "layer_sems": [s for _, s, _ in tf_specs],
            "prompt": COMMON_SPLIT_HEADER + (
                f"Decompose ONLY the torso foundation components listed below guided by Image 3 (Semantic Part Map) and Image 2 (White Clay). "
                f"STRICTLY EXCLUDE hair, face, topwear/outer sleeves, and hands/arms (cleanly inpainting underneath front occluders!). "
                f"Output {len(tf_parts)} separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
                + numbered + "."
            ),
        })

    # 3) Topwear & Outer Sleeves (2K, 3-4L auto-adapted!)
    has_top = counts["topwear"] >= 1500
    has_slv = counts["sleeves_outer"] >= 1500
    if has_top or has_slv:
        tw_parts = []
        tw_specs = []
        if has_top:
            tw_parts.append("topwear_base: the main upper-torso garment foundation / inner collar / shirt / bodice base (Bright Magenta #DD00EE in Image 3), cleanly inpainting behind any front lapels, crossover wrap, or hands")
            tw_specs.append(("topwear_base", "topwear", True))
            tw_parts.append("topwear_front_detail: the frontmost overlapping upper-garment sculptural folds, lapels, crossover wrap, chest cups, clasps, or central embroidery sitting on top of topwear_base (Bright Magenta #DD00EE in Image 3)")
            tw_specs.append(("topwear_front_detail", "topwear", True))
        if has_slv:
            tw_parts.append("sleeve_outer_viewer_left: ONLY the viewer-left outer sleeve, wide sleeve, off-shoulder wrap, or outer coat/robe panel (viewer-left half of Bright Green #00DD44 in Image 3) — ZERO back hair curls!")
            tw_specs.append(("sleeve_outer_viewer_left", "sleeves_outer", True))
            tw_parts.append("sleeve_outer_viewer_right: ONLY the viewer-right outer sleeve, wide sleeve, off-shoulder wrap, or outer coat/robe panel (viewer-right half of Bright Green #00DD44 in Image 3) — ZERO back hair curls!")
            tw_specs.append(("sleeve_outer_viewer_right", "sleeves_outer", True))
        numbered = ";\n".join(f"({i+1}) {desc}" for i, desc in enumerate(tw_parts))
        tasks.append({
            "id": "topwear_sleeves", "sem": "multi", "stratum": 1, "size": "2K", "crop": None,
            "layer_specs": [(n, a) for n, _, a in tw_specs],
            "layer_sems": [s for _, s, _ in tw_specs],
            "prompt": COMMON_SPLIT_HEADER + (
                f"Decompose ONLY the upper torso garment and outer sleeves guided by Image 3 (Bright Magenta #DD00EE = topwear, Bright Green #00DD44 = outer sleeves/robes) and Image 2 (White Clay). "
                f"STRICTLY EXCLUDE hair, head, bare chest skin, waist belt, and Vivid Orange hands resting in front (cleanly inpaint cloth underneath any front hand!). "
                f"Output {len(tw_parts)} separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
                + numbered + "."
            ),
        })

    # 4) Articulated Arms & Hands (auto-frames compact single-hand at 1K super-res vs wide two-arm at 2K!)
    if counts["arms_hands"] >= 1200:
        ah_box = square_bbox_from_mask(masks["arms_hands"], pad=1.45, min_side=360)
        ah_side = ah_box[2] - ah_box[0]
        if ah_side <= 950:
            tasks.append({
                "id": "arms_hands", "sem": "arms_hands", "stratum": 1, "size": "1K", "crop": ah_box,
                "layer_specs": [
                    ("hand_wrist_palm", True),
                    ("hand_fingers", True),
                ],
                "prompt": COMMON_SPLIT_HEADER + (
                    "This zoomed super-resolution crop directly from Image 1 (ORIGINAL artwork) shows the visible hand/wrist (Vivid Orange #FF7700 in Image 3). "
                    "STRICTLY EXCLUDE any sleeve, waist sash, belt, or torso cloth pixels behind the hand. "
                    "Output 2 separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
                    "(1) hand_wrist_palm: the wrist, back of hand, palm, and thumb cleanly isolated with a rounded wrist cap;\n"
                    "(2) hand_fingers: the articulated fingers extending cleanly from the palm."
                ),
            })
        else:
            tasks.append({
                "id": "arms_hands", "sem": "arms_hands", "stratum": 1, "size": "2K", "crop": None,
                "layer_specs": [
                    ("arm_upper_viewer_left", True),
                    ("forearm_hand_viewer_left", True),
                    ("arm_upper_viewer_right", True),
                    ("forearm_hand_viewer_right", True),
                ],
                "prompt": COMMON_SPLIT_HEADER + (
                    "Decompose ONLY the arms, inner sleeves/gloves, wrists, palms, and hands corresponding to the Vivid Orange (#FF7700) region in Image 3 (Semantic Part Map). "
                    "CRITICAL MATERIAL-CUFF RULE: Preserve Image 1's EXACT boundaries between bare skin, sleeves, gloves, cuffs, and bracelets at their EXACT pixel coordinates — NEVER raise or lower a glove/sleeve cuff! "
                    "Round/inpaint each elbow joint cap cleanly so rotating the forearm never opens a gap. STRICTLY EXCLUDE outer green sleeves, waist belt, torso cloth, and back hair. "
                    "If one side has only a hand/forearm visible (no separate upper arm), leave its upper-arm layer minimal/empty rather than inventing a fake limb. "
                    "Output 4 separate full-canvas registered RGBA layers on transparent backgrounds:\n"
                    "(1) arm_upper_viewer_left: viewer-left upper arm down to elbow with rounded elbow cap (if visible/present);\n"
                    "(2) forearm_hand_viewer_left: viewer-left forearm, wrist, palm, and fingers starting cleanly at elbow/wrist;\n"
                    "(3) arm_upper_viewer_right: viewer-right upper arm down to elbow with rounded elbow cap (if visible/present);\n"
                    "(4) forearm_hand_viewer_right: viewer-right forearm, wrist, palm, and fingers starting cleanly at elbow/wrist."
                ),
            })

    # 5) Head & Face Base (1K auto-cropped directly from orig!)
    tasks.append({
        "id": "head_base", "sem": "face", "stratum": 2, "size": "1K", "crop": head_box,
        "layer_specs": [
            ("face_skin_complete", True),
            ("ears", True),
            ("eyebrows", False),
            ("nose", False),
            ("mouth_closed", False),
        ],
        "prompt": COMMON_SPLIT_HEADER + (
            "This zoomed high-resolution crop directly from Image 1 (ORIGINAL artwork) shows the character's head (Warm Peach #FFCC99 in Image 3). "
            "CRITICAL ART-STYLE LOCK: Preserve 100% of Image 1's EXACT original skin hue, painterly grain/lineart, subtle cheek blush, eye-socket shading, and jawline contour — do NOT brighten, whiten, or flatten the face! "
            "Cut cleanly along the jawline/chin with ZERO neck or collar below the chin. "
            "Decompose into 5 separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order (STRICTLY EXCLUDE the eyes themselves — inpaint matching skin where the eyes sit):\n"
            "(1) face_skin_complete: complete bald head dome and face skin stopping cleanly at the chin/jawline, KEEPING all subtle original shading and blush, with ONLY front hair, eyes, eyebrows, nose, mouth, and ears cleanly removed and inpainted;\n"
            "(2) ears: left and/or right visible ears ONLY;\n"
            "(3) eyebrows: both eyebrows ONLY (exact original color and brushwork);\n"
            "(4) nose: exact original nose line, shadow, and highlight ONLY;\n"
            "(5) mouth_closed: exact original closed mouth line and subtle lip shading ONLY."
        ),
    })

    # 6) Super-Res Eyes (1K ultra-tight auto-crop directly from orig!)
    tasks.append({
        "id": "eyes", "sem": "face", "stratum": 2, "size": "1K", "crop": eyes_box,
        "layer_specs": [
            ("sclera", True),
            ("iris_base", True),
            ("pupil_ring", False),
            ("eye_highlights", False),
            ("lower_eyelashes", False),
            ("upper_eyelashes_crease", False),
        ],
        "prompt": COMMON_SPLIT_HEADER + (
            "This ultra-zoomed super-resolution crop directly from Image 1 (ORIGINAL artwork) focuses on BOTH eyes. "
            "CRITICAL ART-STYLE LOCK: Preserve 100% of Image 1's EXACT original iris palette, upper-lid shadow, lash thickness, and contrast — do NOT oversaturate, brighten, or thicken any line! "
            "Extract ONLY eye components on transparent backgrounds (ZERO face skin, eyebrows, or hair bangs!). "
            "Output 6 separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
            "(1) sclera: eye whites (sclera) with upper-lid cast shadow for both eyes;\n"
            "(2) iris_base: iris base color and gradient for both eyes (no dark pupil center, no white catchlights);\n"
            "(3) pupil_ring: dark central pupil and dark outer iris limbal ring for both eyes;\n"
            "(4) eye_highlights: specular catchlight dots and gleams inside both eyes;\n"
            "(5) lower_eyelashes: lower lash line and subtle under-eye lashes for both eyes;\n"
            "(6) upper_eyelashes_crease: upper eyelashes, lash-line shadow, and double-eyelid creases for both eyes."
        ),
    })

    # 7) Front Hair & Bangs (auto-frames compact hair at 1K super-res vs long chest-draping hair at 2K!)
    if counts["front_hair"] >= 1200:
        fh_union = clean_semantic_mask(masks["front_hair"]) | (clean_semantic_mask(masks["headwear"]) if counts["headwear"] >= 1200 else np.zeros((H, W), dtype=bool))
        fh_box = square_bbox_from_mask(fh_union, pad=1.35, min_side=520)
        fh_side = fh_box[2] - fh_box[0]
        use_crop = fh_box if fh_side <= 1180 else None
        tasks.append({
            "id": "front_hair", "sem": "front_hair", "stratum": 2,
            "size": "1K" if use_crop else "2K", "crop": use_crop,
            "layer_specs": [
                ("hair_crown", True),
                ("side_hair_viewer_left", True),
                ("side_hair_viewer_right", True),
                ("bangs_sides", True),
                ("bangs_center", True),
            ],
            "prompt": COMMON_SPLIT_HEADER + (
                "Decompose ONLY the front hair strictly corresponding to the Bright Cyan (#00EEFF) region in Image 3 (Semantic Part Map). "
                "CRITICAL OCCLUSION RULE: STRICTLY EXCLUDE ALL Dark Blue (#0033CC) back hair hanging behind the shoulders, sleeves, or torso, and EXCLUDE any Yellow headwear/hairpins (inpaint smooth continuous crown hair underneath any headwear!). "
                "Output 5 separate full-canvas registered RGBA layers on transparent backgrounds, strictly back-to-front in z-order:\n"
                "(1) hair_crown: top crown hair dome / hair bun and parted scalp hair (with headwear cleanly removed and hair inpainted underneath);\n"
                "(2) side_hair_viewer_left: viewer-left cheek lock and front side hair strictly inside the Cyan region;\n"
                "(3) side_hair_viewer_right: viewer-right cheek lock and front side hair strictly inside the Cyan region;\n"
                "(4) bangs_sides: viewer-left and viewer-right outer forehead bangs locks;\n"
                "(5) bangs_center: central forehead bangs wisps over the glabella/brows."
            ),
        })

    # 8) Optional Auto-Detected Headwear (1K crop, ONLY if present!)
    if counts["headwear"] >= 1200:
        hw_box = square_bbox_from_mask(masks["headwear"], pad=1.45, min_side=320)
        tasks.append({
            "id": "headwear", "sem": "headwear", "stratum": 2, "size": "1K", "crop": hw_box,
            "layer_specs": [
                ("headwear_base", True),
                ("headwear_detail_front", True),
            ],
            "prompt": COMMON_SPLIT_HEADER + (
                "This zoomed super-resolution crop directly from Image 1 (ORIGINAL artwork) shows the headwear / hair ornament (Pure Yellow #FFEE00 in Image 3). "
                "Extract ONLY the headwear/ornament at its EXACT pixel coordinates (ZERO hair pixels!). "
                "Output 2 separate full-canvas registered RGBA layers on transparent backgrounds, back-to-front:\n"
                "(1) headwear_base: the main hairpin shaft, band, hat base, or back decorative mount;\n"
                "(2) headwear_detail_front: the frontmost ornate crest, wings, gemstones, ribbons, or hanging ornament parts."
            ),
        })

    # 9) Optional Auto-Detected Accessories (1K crop, ONLY if present!)
    if counts["accessories"] >= 350:
        acc_box = square_bbox_from_mask(masks["accessories"], pad=1.45, min_side=320)
        tasks.append({
            "id": "accessories", "sem": "accessories", "stratum": 2, "size": "1K", "crop": acc_box,
            "single_output": True,
            "layer_specs": [("accessories_all", True)],
            "prompt": COMMON_SPLIT_HEADER + (
                "This zoomed crop directly from Image 1 (ORIGINAL artwork) shows the jewelry/accessories (Pure Red #FF2222 in Image 3: earrings, tassels, necklace, glasses, or brooches). "
                "Extract ONLY these Pure Red accessories cleanly on a single transparent RGBA layer preserving Image 1's EXACT pixel coordinates and fine lines (ZERO hair, ear, skin, or clothing pixels!)."
            ),
        })

    plan = {
        "orig": str(orig_path),
        "semantic_pixel_counts": counts,
        "tasks": tasks,
    }
    (out_root / "plan.json").write_text(json.dumps(plan, indent=2))
    print(f"[plan] Scheduled {len(tasks)} single-hop tasks (auto-skipped absent parts): {[t['id'] for t in tasks]}")
    return plan


# -------------------- Stage 0 & Stage 1 Execution --------------------
def run_stage0(orig_path: Path, out_root: Path, only_tasks: list[str] | None = None):
    s0 = out_root / "stage0"
    s0.mkdir(parents=True, exist_ok=True)
    orig_2k = s0 / "orig_2k.png"
    if not orig_2k.exists():
        Image.open(orig_path).convert("RGBA").resize((W, H), Image.LANCZOS).save(orig_2k)
    todo = only_tasks or ["depth", "normals", "clay", "part_seg", "metalness"]
    for task in todo:
        if (s0 / f"{task}.png").exists():
            print(f"[stage0] {task}.png already exists, skipping.")
            continue
        call_nb3([("", orig_2k)], STAGE0_PROMPTS[task], "2K", s0, task, thinking="high", single_output=True)


def prepare_task_inputs(orig_path: Path, out_root: Path, task: dict) -> list[tuple[str, Path]]:
    s0 = out_root / "stage0"
    inp = out_root / "split_layers" / "_inputs"
    inp.mkdir(parents=True, exist_ok=True)
    orig = Image.open(orig_path).convert("RGBA").resize((W, H), Image.LANCZOS)
    clay = Image.open(s0 / "clay.png").convert("RGB").resize((W, H), Image.LANCZOS)
    seg = Image.open(s0 / "part_seg.png").convert("RGB").resize((W, H), Image.LANCZOS)

    if task["crop"] is not None:
        box = tuple(task["crop"])
        paths = []
        for lbl, key, im in [
            ("Image 1 (ORIGINAL 2D artwork, cropped):", "orig", orig),
            ("Image 2 (3D White Clay Sculpture, aligned):", "clay", clay),
            ("Image 3 (Color-Coded Semantic Part Map, aligned):", "seg", seg),
        ]:
            p = inp / f"{task['id']}_in_{key}.png"
            if not p.exists():
                im.crop(box).resize((1024, 1024), Image.LANCZOS).save(p)
            paths.append((lbl, p))
        return paths
    else:
        p_orig = inp / "full_orig_2k.png"
        if not p_orig.exists():
            orig.save(p_orig)
        paths = [("Image 1 (ORIGINAL 2D artwork, 2K full canvas):", p_orig)]
        for lbl, key, im in [
            ("Image 2 (3D White Clay Sculpture, aligned full canvas):", "clay", clay),
            ("Image 3 (Color-Coded Semantic Part Map, aligned full canvas):", "seg", seg),
        ]:
            p = inp / f"full_{key}_1k.png"
            if not p.exists():
                im.resize((1024, 1024), Image.LANCZOS).save(p)
            paths.append((lbl, p))
        return paths


def run_split_tasks(orig_path: Path, out_root: Path, only_ids: list[str] | None = None):
    plan = json.loads((out_root / "plan.json").read_text())
    sp_dir = out_root / "split_layers"
    sp_dir.mkdir(parents=True, exist_ok=True)
    for t in plan["tasks"]:
        if only_ids and t["id"] not in only_ids:
            continue
        imgs = prepare_task_inputs(orig_path, out_root, t)
        call_nb3(imgs, t["prompt"], t["size"], sp_dir, t["id"], thinking="medium", single_output=bool(t.get("single_output")))


# -------------------- Stage 2: Universal Assembly, Auto-DAG & Optical Anchor --------------------
def clean_layer(arr: np.ndarray, alpha_thr: int = 8) -> np.ndarray:
    out = arr.copy()
    out[out[..., 3] < alpha_thr] = 0
    return out


def paste_crop_to_2k(p: Path, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    side = x1 - x0
    im = Image.open(p).convert("RGBA").resize((side, side), Image.LANCZOS)
    c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    c.paste(im, (x0, y0))
    return np.array(c, dtype=np.uint8)


def find_lr_split_x(arr: np.ndarray) -> int | None:
    col_sum = (arr[..., 3] > 20).sum(axis=0)
    xs = np.where(col_sum > 0)[0]
    if len(xs) < 20:
        return None
    lo, hi = int(xs.min()), int(xs.max())
    if hi - lo < 40:
        return None
    mid_lo = lo + (hi - lo) // 4
    mid_hi = hi - (hi - lo) // 4
    mid_min = int(col_sum[mid_lo:mid_hi + 1].min())
    # Only split L/R if there is a genuine clear valley (two separate left/right components!)
    if mid_min > col_sum.max() * 0.25:
        return None
    return int(mid_lo + np.argmin(col_sum[mid_lo:mid_hi + 1]))


def split_connected_accessories(arr: np.ndarray) -> list[tuple[str, np.ndarray, bool]]:
    """Automatically split non-overlapping accessories (earrings, tassels, necklace, etc.) by connected components!"""
    m = arr[..., 3] > 20
    if m.sum() < 50:
        return []
    # Dilate slightly so beads/chains of one earring stay grouped
    lbl, n = ndi.label(ndi.binary_dilation(m, iterations=12))
    comps = []
    for k in range(1, n + 1):
        cm = (lbl == k) & m
        if cm.sum() < 80:
            continue
        ys, xs = np.where(cm)
        sub = np.zeros_like(arr)
        sub[cm] = arr[cm]
        comps.append((float(xs.mean()), float(ys.mean()), sub))
    comps.sort(key=lambda c: (c[1] > H * 0.35, c[0]))
    out = []
    for idx, (cx, cy, sub) in enumerate(comps):
        out.append((f"accessory_{idx+1}", sub, True))
    return out


def solve_stratum_dag(units: list[dict], seg_masks: dict[str, np.ndarray], depth_f: np.ndarray) -> tuple[list[dict], list[str], dict[str, set[str]]]:
    """Universal 3-Stratum + Visible-Surface Ownership DAG Solver:
    - Stratum 0 (back_hair) ALWAYS behind Stratum 1 (body/limbs) & Stratum 2 (head/front_hair/headwear).
    - Within each stratum (and for cross-stratum head/chest overlaps), part_seg Visible-Surface Ownership
      determines exact pose-dependent occlusion automatically!
    - Reachable-front map uses TRUE DAG reachability (never linear topo-sort artifacts!).
    """
    n = len(units)
    unit_masks = []
    for u in units:
        m = np.zeros((H, W), dtype=bool)
        for _, arr, vis, _ in u["layers"]:
            if vis:
                m |= (arr[..., 3] > 80)
        unit_masks.append(m)

    edges = defaultdict(dict)
    logs = []

    for i in range(n):
        for j in range(i + 1, n):
            si_st, sj_st = units[i]["stratum"], units[j]["stratum"]
            if si_st != sj_st:
                # Strict stratum ordering between non-adjacent or structural strata (Stratum 0 < 1 < 2)
                if si_st < sj_st:
                    edges[i][j] = (100.0, f"stratum {si_st}<{sj_st}")
                else:
                    edges[j][i] = (100.0, f"stratum {sj_st}<{si_st}")
                continue

            # Same stratum: solve pose-dependent occlusion purely from Stage-0 part_seg + depth!
            ov = unit_masks[i] & unit_masks[j]
            ov_cnt = int(ov.sum())
            if ov_cnt < 120:
                continue
            si, sj = units[i]["sem"], units[j]["sem"]
            if si == sj:
                only_i = unit_masks[i] & (~unit_masks[j])
                only_j = unit_masks[j] & (~unit_masks[i])
                if only_i.sum() > 50 and only_j.sum() > 50:
                    di = float(np.median(depth_f[only_i]))
                    dj = float(np.median(depth_f[only_j]))
                    if abs(di - dj) > 5.0:
                        if dj > di:
                            edges[i][j] = (abs(dj - di), f"depth {di:.0f}->{dj:.0f}")
                            logs.append(f"  {units[i]['id']:24s} < {units[j]['id']:24s} [depth {di:.0f}->{dj:.0f}]")
                        else:
                            edges[j][i] = (abs(di - dj), f"depth {dj:.0f}->{di:.0f}")
                            logs.append(f"  {units[j]['id']:24s} < {units[i]['id']:24s} [depth {dj:.0f}->{di:.0f}]")
                continue

            vi = int((ov & seg_masks[si]).sum())
            vj = int((ov & seg_masks[sj]).sum())
            tot = vi + vj
            if tot < 80:
                continue
            ri, rj = vi / tot, vj / tot
            if abs(ri - rj) < 0.15:
                continue
            conf = abs(ri - rj) * float(np.log1p(tot))
            if rj > ri:
                edges[i][j] = (conf, f"part_seg {sj}:{rj:.0%}>{si}:{ri:.0%}")
                logs.append(f"  {units[i]['id']:24s} < {units[j]['id']:24s} [part_seg {sj}:{rj:.0%} > {si}:{ri:.0%}, ov={ov_cnt}]")
            else:
                edges[j][i] = (conf, f"part_seg {si}:{ri:.0%}>{sj}:{rj:.0%}")
                logs.append(f"  {units[j]['id']:24s} < {units[i]['id']:24s} [part_seg {si}:{ri:.0%} > {sj}:{rj:.0%}, ov={ov_cnt}]")

    # Break any tiny feedback cycle by dropping weakest non-stratum edge
    def find_cycle():
        color = [0] * n
        parent = {}
        def dfs(u):
            color[u] = 1
            for v in list(edges[u].keys()):
                if color[v] == 1:
                    cyc = [v, u]; cur = u
                    while cur != v and cur in parent:
                        cur = parent[cur]; cyc.append(cur)
                    return list(reversed(cyc))
                if color[v] == 0:
                    parent[v] = u
                    r = dfs(v)
                    if r: return r
            color[u] = 2
            return None
        for u in range(n):
            if color[u] == 0:
                r = dfs(u)
                if r: return r
        return None

    while True:
        cyc = find_cycle()
        if not cyc: break
        weak = min(((edges[cyc[k]][cyc[k+1]][0], cyc[k], cyc[k+1]) for k in range(len(cyc)-1)))
        logs.append(f"  [cycle-break] dropped {units[weak[1]]['id']} < {units[weak[2]]['id']} (w={weak[0]:.2f})")
        del edges[weak[1]][weak[2]]

    indeg = [0] * n
    for u in range(n):
        for v in edges[u]:
            indeg[v] += 1
    vis_depths = []
    for i in range(n):
        vm = unit_masks[i] & seg_masks[units[i]["sem"]]
        vis_depths.append(float(np.median(depth_f[vm])) if vm.sum() > 30 else 0.0)

    ready = [i for i in range(n) if indeg[i] == 0]
    order = []
    while ready:
        ready.sort(key=lambda idx: (units[idx]["stratum"], vis_depths[idx], idx))
        u = ready.pop(0)
        order.append(u)
        for v in edges[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)

    # Compute TRUE DAG reachability for every unit (which semantic classes ACTUALLY sit in front of unit i!)
    reachable_sems = {}
    for i in range(n):
        seen = set()
        stack = [i]
        while stack:
            cur = stack.pop()
            for nxt in edges[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        sems = {units[i]["sem"]} | {units[j]["sem"] for j in seen}
        reachable_sems[units[i]["id"]] = sems

    return [units[i] for i in order], logs, reachable_sems


def _disk(r: int) -> np.ndarray:
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def apply_safe_semantic_gate(
    sorted_units: list[dict],
    seg_masks: dict[str, np.ndarray],
    reachable_sems: dict[str, set[str]],
    orig_u8: np.ndarray,
) -> list[tuple[str, np.ndarray, bool, bool]]:
    """Safe Universal Semantic Leak Gate:
    - Never allows pixels outside dilated ORIG silhouette (kills floating BG blobs).
    - Allows ALL pixels inside Own(sem) + circular margin into BG + ALL semantic classes reachable forward in DAG
      (where the layer legitimately inpaints hidden regions behind front occluders).
    - Uses a tight circular margin against non-occluding behind-classes so foreground locks (e.g. front_hair)
      cannot carry blurry back-hair slabs across their boundary when animated.
    """
    orig_sil = ndi.binary_dilation(orig_u8[..., 3] > 6, structure=_disk(4))
    bg_m = seg_masks.get("bg", orig_u8[..., 3] <= 6)
    disk_bg = _disk(10)
    disk_occ = _disk(8)
    disk_tight_fh = _disk(2)
    disk_tight = _disk(4)
    flat_specs = []
    for u in sorted_units:
        uid = u["id"]
        sem = u["sem"]
        occ_m = np.zeros((H, W), dtype=bool)
        for fs in reachable_sems[uid]:
            if fs != sem:
                occ_m |= seg_masks[fs]
        own = seg_masks[sem]
        # Generous circular margin into BG & own class; tight circular margin into non-occluding behind-classes.
        behind_other = (~own) & (~occ_m) & (~bg_m)
        own_wide = ndi.binary_dilation(own, structure=disk_bg) & (~behind_other)
        own_tight = ndi.binary_dilation(own, structure=disk_tight_fh if sem == "front_hair" else disk_tight)
        occ_pad = ndi.binary_dilation(occ_m, structure=disk_occ)
        allowed = (own | own_wide | own_tight | occ_pad) & orig_sil
        sigma = 0.9 if sem == "front_hair" else 1.5
        gate_soft = ndi.gaussian_filter(allowed.astype(np.float32), sigma=sigma)
        gate_soft = np.clip(np.maximum(gate_soft, own.astype(np.float32)), 0.0, 1.0)

        for name, arr, vis, allow_anchor in u["layers"]:
            if not vis:
                flat_specs.append((name, arr, vis, allow_anchor))
                continue
            clipped = arr.copy()
            b_px = int((clipped[..., 3] > 20).sum())
            clipped[..., 3] = np.clip(clipped[..., 3].astype(np.float32) * gate_soft, 0, 255).astype(np.uint8)
            clipped[clipped[..., 3] == 0] = 0
            a_px = int((clipped[..., 3] > 20).sum())
            if b_px - a_px > 1500:
                print(f"  [safe-gate] {name:26s} ({sem:13s}): trimmed {b_px - a_px:6d} leak px")
            flat_specs.append((name, clipped, vis, allow_anchor))
    return flat_specs


def optical_anchor_stack(
    flat_layers: list[tuple[str, np.ndarray, bool, bool]],
    flat_sems: list[str],
    seg_masks: dict[str, np.ndarray],
    orig_rgba: np.ndarray,
) -> list[tuple[str, np.ndarray, bool]]:
    n = len(flat_layers)
    orig_rgb = orig_rgba[..., :3].astype(np.float32)
    orig_a = orig_rgba[..., 3].astype(np.float32) / 255.0

    above_a = [np.zeros((H, W), dtype=np.float32) for _ in range(n)]
    running = np.zeros((H, W), dtype=np.float32)
    for k in range(n - 1, -1, -1):
        above_a[k] = running.copy()
        _, arr, vis, _ = flat_layers[k]
        if vis:
            a = arr[..., 3].astype(np.float32) / 255.0
            running = running + a * (1.0 - running)

    out_layers = []
    for k, (name, arr_in, vis, allow_anchor) in enumerate(flat_layers):
        arr = clean_layer(arr_in)
        if not vis or not allow_anchor:
            out_layers.append((name, arr, vis))
            continue

        a_k = arr[..., 3].astype(np.float32) / 255.0
        occ_5 = ndi.binary_dilation(above_a[k] > 0.05, iterations=5)
        occ_10 = ndi.binary_dilation(above_a[k] > 0.05, iterations=10)
        vis_hard = (a_k > 0.92) & (~occ_5) & (orig_a > 0.92)
        if int(vis_hard.sum()) < 350:
            out_layers.append((name, arr, vis))
            continue

        rgb_k = arr[..., :3].astype(np.float32)
        delta = orig_rgb - rgb_k
        inlier = vis_hard & (np.abs(delta).mean(axis=-1) < 35.0)
        if int(inlier.sum()) >= 180:
            w_ds = inlier.astype(np.float32)[::4, ::4]
            d_ds = (delta * inlier[..., None])[::4, ::4]
            w_blur = ndi.gaussian_filter(w_ds, sigma=14.0)
            w_far = ndi.gaussian_filter(w_ds, sigma=48.0)
            bias_ds = np.zeros_like(d_ds)
            for c in range(3):
                num_near = ndi.gaussian_filter(d_ds[..., c], sigma=14.0)
                num_far = ndi.gaussian_filter(d_ds[..., c], sigma=48.0)
                b_near = num_near / np.maximum(w_blur, 1e-4)
                b_far = num_far / np.maximum(w_far, 1e-4)
                mix = np.clip(w_blur / 0.08, 0.0, 1.0)
                bias_ds[..., c] = mix * b_near + (1.0 - mix) * b_far
            bias_ds = np.clip(bias_ds, -28.0, 28.0)
            bias_full = np.repeat(np.repeat(bias_ds, 4, axis=0), 4, axis=1)
        else:
            bias_full = np.zeros_like(rgb_k)

        rgb_hidden = np.clip(rgb_k + bias_full, 0.0, 255.0)
        mat_diff = np.abs(orig_rgb - rgb_hidden).mean(axis=-1)
        mat_ok = np.clip((34.0 - mat_diff) / 16.0, 0.0, 1.0)
        # Deep Owned Surface Theorem: pixels strictly inside own Stage-0 semantic mask (eroded 3px)
        # AND >10px away from ANY upper occluder are 100% guaranteed ground-truth own-class pixels!
        # Locking them unconditionally heals NB3 color/material hallucinations (e.g. desaturated lapels,
        # shifted cuffs) with ZERO ghosting risk on occluded boundaries!
        own_sem_m = ndi.binary_erosion(seg_masks.get(flat_sems[k], np.zeros((H, W), dtype=bool)), iterations=3)
        deep_own = (a_k > 0.92) & (~occ_10) & (orig_a > 0.92) & own_sem_m
        vis_eroded = ndi.binary_erosion(vis_hard, iterations=1)
        lock_mask = np.maximum(vis_eroded.astype(np.float32) * mat_ok, deep_own.astype(np.float32))
        w_vis = ndi.gaussian_filter(lock_mask, sigma=1.5)
        w_vis = w_vis * np.clip((a_k - 0.5) * 2.0, 0.0, 1.0) * np.clip(1.0 - above_a[k] * 4.0, 0.0, 1.0)

        rgb_final = rgb_hidden * (1.0 - w_vis[..., None]) + orig_rgb * w_vis[..., None]
        res = arr.copy()
        res[..., :3] = np.clip(rgb_final, 0, 255).astype(np.uint8)
        res[res[..., 3] == 0] = 0
        out_layers.append((name, res, vis))

    return out_layers


def ensure_neck_chin_plug(
    anchored: list[tuple[str, np.ndarray, bool]],
    flat_sems: list[str],
    orig_rgba: np.ndarray,
) -> list[tuple[str, np.ndarray, bool]]:
    """Universal 9DoF Chin-Neck Continuity Rule (pure geometry, character-agnostic):
    1. Locate the `face_complete` mask and `neck_chest` layer(s).
    2. If a `neck_chest` layer stops abruptly right at the jawline (e.g. Qinglan), smoothly extrude
       the upper neck column ~36px upward strictly INSIDE `face_complete` using the under-chin shadow
       color so 9DoF Pitch-Up never exposes a chin gap while resting pose changes by 0.00 px.
    3. Right under the jawline (within 10px below `face_complete`), anchor the cast chin shadow on
       visible `neck_chest` directly to ORIG so no pale chin-plug halo ever peeks out!
    """
    face_idx = next((i for i, (n, _, v) in enumerate(anchored) if v and "face_complete" in n), None)
    if face_idx is None:
        return anchored
    face_m = anchored[face_idx][1][..., 3] > 80
    if face_m.sum() < 500:
        return anchored
    # Band strictly below chin (visible under-chin shadow strip, 1..14px outside face_m)
    face_dil14 = ndi.binary_dilation(face_m, iterations=14)
    under_chin_band = face_dil14 & (~face_m) & (orig_rgba[..., 3] > 200)

    # Also compute cumulative occlusion strictly above each layer k (excluding layers behind face)
    n = len(anchored)
    above_a = [np.zeros((H, W), dtype=np.float32) for _ in range(n)]
    run = np.zeros((H, W), dtype=np.float32)
    for k in range(n - 1, -1, -1):
        above_a[k] = run.copy()
        if anchored[k][2]:
            a = anchored[k][1][..., 3].astype(np.float32) / 255.0
            run = run + a * (1.0 - run)

    out = list(anchored)
    for k, (name, arr, vis) in enumerate(anchored):
        if not vis or flat_sems[k] != "neck_chest":
            continue
        cur = arr.copy()
        neck_m = cur[..., 3] > 80
        # 1) Fix under-chin visible cast shadow right against jawline (where 5px occ_5 skipped earlier)
        # Exclude any hair/accessories sitting above neck (above_a[k] < 0.08 except face_m which is already excluded!)
        above_non_face = np.zeros((H, W), dtype=np.float32)
        for j in range(k + 1, n):
            if j == face_idx or not anchored[j][2]:
                continue
            aj = anchored[j][1][..., 3].astype(np.float32) / 255.0
            above_non_face = above_non_face + aj * (1.0 - above_non_face)
        chin_fix = neck_m & under_chin_band & (above_non_face < 0.05)
        if chin_fix.sum() > 30:
            # Softly lock visible under-chin shadow to ORIG right up to the jawline!
            w = ndi.gaussian_filter(chin_fix.astype(np.float32), sigma=1.2) * (neck_m.astype(np.float32)) * np.clip(1.0 - above_non_face * 5.0, 0.0, 1.0)
            cur_f = cur[..., :3].astype(np.float32)
            cur[..., :3] = np.clip(cur_f * (1.0 - w[..., None]) + orig_rgba[..., :3].astype(np.float32) * w[..., None], 0, 255).astype(np.uint8)

        # 2) Universal 9DoF Hidden Neck Plug behind `face_complete`:
        # Always replace/extrude ONLY the hidden region strictly inside `face_inner` (0px resting impact!)
        # up to 44px above the chin line using smooth shaded neck-shadow skin sampled 8..18px below the chin
        # (eliminates BOTH bright fake-chin plugs like Malachite AND missing neck caps like Qinglan!).
        face_inner = ndi.binary_erosion(face_m, iterations=2)
        ys_nk = np.where(neck_m & under_chin_band)[0]
        if len(ys_nk) > 20:
            chin_y = int(np.percentile(ys_nk, 20))
            ys_all, xs_all = np.where(neck_m & (~face_m) & (np.arange(H)[:, None] < chin_y + 55))
            if len(xs_all) > 30:
                x_min, x_max = int(np.percentile(xs_all, 3)), int(np.percentile(xs_all, 97))
                # Build clean shaded neck-plug buffer strictly inside face_inner
                plug_rgb = np.zeros((H, W, 3), dtype=np.float32)
                plug_a = np.zeros((H, W), dtype=np.float32)
                # Precompute per-column clean shaded neck color from 8..20px below the jawline (ignoring dark ink lines!)
                col_colors = {}
                for x in range(x_min, x_max + 1):
                    col_ys = np.where(neck_m[:, x] & (~face_m[:, x]))[0]
                    if len(col_ys) == 0:
                        continue
                    top_y = int(col_ys[0])
                    s_lo, s_hi = min(H - 1, top_y + 6), min(H, top_y + 22)
                    strip = cur[s_lo:s_hi, x, :3].astype(np.float32)
                    strip_a = cur[s_lo:s_hi, x, 3]
                    ok = strip_a > 180
                    if ok.sum() == 0:
                        continue
                    # Pick 40th percentile luminance pixel (shaded neck skin, avoids dark outline & bright highlight)
                    vals = strip[ok]
                    lums = 0.299 * vals[:, 0] + 0.587 * vals[:, 1] + 0.114 * vals[:, 2]
                    good = vals[lums > 85.0]
                    if len(good) == 0:
                        good = vals
                    col_colors[x] = (top_y, np.percentile(good, 35, axis=0))
                # Smooth colors horizontally across neck width so zero vertical streaks ever form!
                xs_sorted = sorted(col_colors.keys())
                if len(xs_sorted) >= 5:
                    raw_c = np.array([col_colors[x][1] for x in xs_sorted], dtype=np.float32)
                    sm_c = ndi.gaussian_filter1d(raw_c, sigma=6.0, axis=0)
                    for idx_x, x in enumerate(xs_sorted):
                        top_y = col_colors[x][0]
                        c_rgb = sm_c[idx_x]
                        for dy in range(0, 44):
                            yy = top_y - dy
                            if yy < 0 or not face_inner[yy, x]:
                                continue
                            fade = max(0.0, 1.0 - max(0, dy - 30) / 14.0)
                            plug_rgb[yy, x] = c_rgb * (1.0 - 0.0025 * dy)
                            plug_a[yy, x] = fade
                # Clear any bright fake-chin pixels higher up inside face_inner, replace with clean plug
                cur[face_inner] = 0
                pm = plug_a > 0.01
                cur[pm, :3] = np.clip(plug_rgb[pm], 0, 255).astype(np.uint8)
                cur[pm, 3] = np.clip(plug_a[pm] * 255.0, 0, 255).astype(np.uint8)
        out[k] = (name, cur, vis)
    return out


def over_all(layers: list[tuple[str, np.ndarray, bool]]) -> np.ndarray:
    canvas = np.zeros((H, W, 4), dtype=np.float32)
    for _, arr, vis in layers:
        if not vis:
            continue
        c = clean_layer(arr).astype(np.float32)
        a = c[..., 3:4] / 255.0
        da = canvas[..., 3:4] / 255.0
        out_a = a + da * (1.0 - a)
        out_rgb = np.where(out_a > 1e-6, (c[..., :3] * a + canvas[..., :3] * da * (1.0 - a)) / np.maximum(out_a, 1e-6), 0.0)
        canvas[..., :3] = out_rgb
        canvas[..., 3:4] = out_a * 255.0
    return np.clip(canvas, 0, 255).astype(np.uint8)


def pack_psd(sorted_units: list[dict], layer_map: dict[str, tuple[np.ndarray, bool]], dst: Path, merged_rgba: np.ndarray):
    records = []
    for u in sorted_units:
        records.append({"kind": "close", "name": "</Layer group>", "lsct": 3, "visible": True})
        for name, _, _, _ in u["layers"]:
            arr, vis = layer_map[name]
            records.append({"kind": "pixel", "name": name, "arr": clean_layer(arr), "visible": vis})
        records.append({"kind": "open", "name": u["title"], "lsct": 1, "visible": True})

    rec_headers, chan_blobs = [], []
    for rec in records:
        flags = 0 if rec["visible"] else 2
        if rec["kind"] != "pixel":
            nt = nl = nb = nr = 0
            chans = [(-1, 2), (0, 2), (1, 2), (2, 2)]
            for _ in chans:
                chan_blobs.append(struct.pack(">H", 0))
        else:
            arr = rec["arr"]
            ys, xs = np.where(arr[..., 3] > 0)
            if len(ys) == 0:
                nt = nl = nb = nr = 0
                chans = [(-1, 2), (0, 2), (1, 2), (2, 2)]
                for _ in chans:
                    chan_blobs.append(struct.pack(">H", 0))
            else:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                nt, nl, nb, nr = y0, x0, y1, x1
                sub = arr[y0:y1, x0:x1]
                chans = []
                for cid, cidx in [(-1, 3), (0, 0), (1, 1), (2, 2)]:
                    blob = encode_rle_channel(sub[..., cidx])
                    chans.append((cid, len(blob)))
                    chan_blobs.append(blob)

        ascii_name = rec["name"].encode("ascii", "replace")[:255]
        pascal = bytes([len(ascii_name)]) + ascii_name
        pascal += b"\x00" * ((4 - (len(pascal) % 4)) % 4)
        u16 = rec["name"].encode("utf-16-be")
        luni_body = struct.pack(">I", len(rec["name"])) + u16
        if len(luni_body) & 1:
            luni_body += b"\x00"
        addl = b"8BIMluni" + struct.pack(">I", len(luni_body)) + luni_body
        if rec["kind"] != "pixel":
            lsct_body = struct.pack(">I", rec["lsct"])
            addl += b"8BIMlsct" + struct.pack(">I", len(lsct_body)) + lsct_body

        ex = struct.pack(">II", 0, 0) + pascal + addl
        hdr = bytearray()
        hdr.extend(struct.pack(">iiii", nt, nl, nb, nr))
        hdr.extend(struct.pack(">H", len(chans)))
        for cid, clen in chans:
            hdr.extend(struct.pack(">hI", cid, clen))
        hdr.extend(b"8BIMnorm")
        hdr.extend(struct.pack(">BBBB", 255, 0, flags, 0))
        hdr.extend(struct.pack(">I", len(ex)))
        hdr.extend(ex)
        rec_headers.append(bytes(hdr))

    li_body = bytearray()
    li_body.extend(struct.pack(">h", -len(records)))
    for h in rec_headers:
        li_body.extend(h)
    for b in chan_blobs:
        li_body.extend(b)
    if len(li_body) & 1:
        li_body.append(0)
    lm_body = struct.pack(">I", len(li_body)) + bytes(li_body) + struct.pack(">I", 0)

    merged_rows, merged_counts = [], []
    for cidx in (0, 1, 2, 3):
        blob = encode_rle_channel(merged_rgba[..., cidx])
        merged_counts.append(blob[2:2 + 2 * H])
        merged_rows.append(blob[2 + 2 * H:])
    merged_sec = struct.pack(">H", 1) + b"".join(merged_counts) + b"".join(merged_rows)
    header = b"8BPS" + struct.pack(">H6sHIIHH", 1, b"\x00" * 6, 4, H, W, 8, 3)
    dst.write_bytes(header + struct.pack(">I", 0) + struct.pack(">I", 0) + struct.pack(">I", len(lm_body)) + lm_body + merged_sec)


def assemble_pipeline(orig_path: Path, out_root: Path):
    s0 = out_root / "stage0"
    sp = out_root / "split_layers"
    audit = out_root / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    plan = json.loads((out_root / "plan.json").read_text())

    orig_u8 = load_rgba_2k(orig_path)
    seg_rgb = np.array(Image.open(s0 / "part_seg.png").convert("RGB").resize((W, H), Image.NEAREST))
    depth_f = np.array(Image.open(s0 / "depth.png").convert("L").resize((W, H), Image.NEAREST), dtype=np.float32)
    seg_masks = parse_semantic_masks(seg_rgb)

    # Load generated layers into atomic anatomical units (ZERO manual Z-order!)
    units = []
    head_layers = []
    eye_layers = []

    for t in plan["tasks"]:
        tid = t["id"]
        box = t["crop"]
        def load_i(idx: int) -> np.ndarray | None:
            p = sp / (f"{tid}.png" if t.get("single_output") else f"{tid}_layer_{idx:02d}.png")
            if not p.exists():
                return None
            return paste_crop_to_2k(p, box) if box is not None else load_rgba_2k(p)

        if tid == "head_base":
            face = load_i(0); ears = load_i(1); brows = load_i(2); nose = load_i(3); mouth = load_i(4)
            if ears is not None:
                ex = find_lr_split_x(ears)
                if ex:
                    er, el = ears.copy(), ears.copy(); er[:, ex:] = 0; el[:, :ex] = 0
                    head_layers.append(("ear_R", er, True, True))
                    head_layers.append(("face_complete", face, True, True))
                    head_layers.append(("ear_L", el, True, True))
                else:
                    head_layers.append(("ears", ears, True, True))
                    head_layers.append(("face_complete", face, True, True))
            else:
                head_layers.append(("face_complete", face, True, True))
            if mouth is not None:
                head_layers.append(("mouth_closed", mouth, True, False))
            # Placeholder slot for eyes inserted right after mouth, before nose/brows!
            head_layers.append(("__EYES_SLOT__", None, False, False))
            if nose is not None:
                head_layers.append(("nose", nose, True, False))
            if brows is not None:
                bx = find_lr_split_x(brows)
                if bx:
                    br, bl = brows.copy(), brows.copy(); br[:, bx:] = 0; bl[:, :bx] = 0
                    head_layers.append(("brow_R", br, True, False))
                    head_layers.append(("brow_L", bl, True, False))
                else:
                    head_layers.append(("brows", brows, True, False))
        elif tid == "eyes":
            ey = [load_i(i) for i in range(6)]
            if ey[0] is not None:
                # Universal gentle iris-veil check: never let pupil_ring lay a heavy mid-tone veil across iris
                if ey[2] is not None:
                    p2 = ey[2].copy()
                    lum = 0.299 * p2[..., 0] + 0.587 * p2[..., 1] + 0.114 * p2[..., 2]
                    p2[..., 3] = np.clip(p2[..., 3].astype(np.float32) * np.where(lum < 78.0, 0.85, 0.25), 0, 255).astype(np.uint8)
                    ey[2] = p2
                ex = find_lr_split_x(ey[0])
                names_ey = ["sclera", "iris_base", "pupil_ring", "highlights", "lower_lash", "upper_lash"]
                anchors_ey = [True, True, False, False, False, False]
                if ex:
                    for side_tag, is_r in [("R", True), ("L", False)]:
                        for idx_e, arr_e in enumerate(ey):
                            if arr_e is None: continue
                            sub = arr_e.copy()
                            if is_r: sub[:, ex:] = 0
                            else: sub[:, :ex] = 0
                            eye_layers.append((f"{names_ey[idx_e]}_{side_tag}", sub, True, anchors_ey[idx_e]))
                else:
                    for idx_e, arr_e in enumerate(ey):
                        if arr_e is not None:
                            eye_layers.append((names_ey[idx_e], arr_e, True, anchors_ey[idx_e]))
        elif tid == "accessories":
            acc = load_i(0)
            if acc is not None:
                parts = split_connected_accessories(acc)
                if parts:
                    units.append({
                        "id": "accessories", "sem": "accessories", "stratum": 2,
                        "title": f"Accessories ({len(parts)}L)",
                        "layers": [(n, a, True, True) for n, a, _ in parts],
                    })
        elif tid == "arms_hands":
            # Split into atomic arm units so e.g. a raised foreground hand sorts IN FRONT of waist_belt
            # while a hanging upper arm sorts BEHIND chest/sleeves AUTOMATICALLY!
            specs = t["layer_specs"]
            loaded_a = [(specs[i][0], load_i(i), specs[i][1]) for i in range(len(specs))]
            for nm, arr, anc in loaded_a:
                if arr is None or int((arr[..., 3] > 20).sum()) < 300:
                    continue
                units.append({
                    "id": nm, "sem": "arms_hands", "stratum": 1,
                    "title": f"Arm · {nm}",
                    "layers": [(nm, arr, True, anc)],
                })
        elif t["sem"] == "multi":
            # Group layers sharing the same semantic class into atomic units so DAG sorts each independently!
            by_sem = defaultdict(list)
            for i, (nm, anc) in enumerate(t["layer_specs"]):
                arr = load_i(i)
                if arr is None or int((arr[..., 3] > 20).sum()) < 200:
                    continue
                by_sem[t["layer_sems"][i]].append((nm, arr, True, anc))
            for sem_k, llist in by_sem.items():
                units.append({
                    "id": f"{tid}_{sem_k}", "sem": sem_k, "stratum": t["stratum"],
                    "title": f"{sem_k} ({len(llist)}L)",
                    "layers": llist,
                })
        else:
            llist = []
            for i, (nm, anc) in enumerate(t["layer_specs"]):
                arr = load_i(i)
                if arr is None or int((arr[..., 3] > 20).sum()) < 200:
                    continue
                llist.append((nm, arr, True, anc))
            if llist:
                units.append({
                    "id": tid, "sem": t["sem"], "stratum": t["stratum"],
                    "title": f"{tid} ({len(llist)}L)",
                    "layers": llist,
                })

    # Splice eyes into head_base unit
    final_head = []
    for item in head_layers:
        if item[0] == "__EYES_SLOT__":
            final_head.extend(eye_layers)
        else:
            final_head.append(item)
    if final_head:
        units.append({
            "id": "head_face", "sem": "face", "stratum": 2,
            "title": f"Head & Face ({len(final_head)}L)",
            "layers": final_head,
        })

    # 1) Auto-DAG Z-Order
    sorted_units, dag_logs, reachable_sems = solve_stratum_dag(units, seg_masks, depth_f)
    print("=== AUTO-SOLVED DAG OCCLUSION EDGES ===")
    for l in dag_logs:
        print(l)
    print("=== AUTO-SOLVED Z-ORDER (back -> front) ===")
    for idx, u in enumerate(sorted_units):
        print(f"  [{idx:02d}] S{u['stratum']} {u['id']:28s} ({u['sem']}, {len(u['layers'])}L)")

    # 2) Universal Safe Semantic Leak Gate
    print("=== SAFE UNIVERSAL SEMANTIC LEAK GATE ===")
    gated_specs = apply_safe_semantic_gate(sorted_units, seg_masks, reachable_sems, orig_u8)
    flat_sems = [u["sem"] for u in sorted_units for _ in u["layers"]]

    # 3) Optical Anchoring + Universal 9DoF Chin-Neck Continuity + Metrics
    raw_comp = over_all([(n, a, v) for n, a, v, _ in gated_specs])
    anchored = optical_anchor_stack(gated_specs, flat_sems, seg_masks, orig_u8)
    anchored = ensure_neck_chin_plug(anchored, flat_sems, orig_u8)
    final_comp = over_all(anchored)

    m_orig = orig_u8[..., 3] > 20
    raw_diff = np.abs(orig_u8[..., :3].astype(np.float32) - raw_comp[..., :3].astype(np.float32))
    fin_diff = np.abs(orig_u8[..., :3].astype(np.float32) - final_comp[..., :3].astype(np.float32))
    raw_mae = float(raw_diff[m_orig].mean())
    fin_mae = float(fin_diff[m_orig].mean())
    iou = float((m_orig & (final_comp[..., 3] > 20)).sum() / max(1, (m_orig | (final_comp[..., 3] > 20)).sum()))

    per_sem_mae = {}
    for sem_k, sm in seg_masks.items():
        if sem_k == "bg" or sm.sum() < 200:
            continue
        per_sem_mae[sem_k] = {
            "px": int(sm.sum()),
            "raw_mae": round(float(raw_diff[sm].mean()), 2),
            "final_mae": round(float(fin_diff[sm].mean()), 2),
        }

    print(f"\n[QA] Layers={len(anchored)} | sil_IoU={iou:.4f} | RAW MAE={raw_mae:.2f} | FINAL MAE={fin_mae:.2f}")
    for k, v in per_sem_mae.items():
        print(f"  {k:15s}: px={v['px']:7d} | raw_mae={v['raw_mae']:5.2f} -> final_mae={v['final_mae']:5.2f}")

    # 4) Export PSD + clean layers + standardized nb3_pack.json
    char_name = orig_path.stem.replace("_rgba", "")
    psd_path = out_root / f"{char_name}_nb3_pro_{len(anchored)}layers.psd"
    lmap = {name: (arr, vis) for name, arr, vis in anchored}
    pack_psd(sorted_units, lmap, psd_path, final_comp)

    clean_dir = out_root / "clean_layers"
    clean_dir.mkdir(parents=True, exist_ok=True)
    layer_manifest = []
    for idx, (name, arr, vis) in enumerate(anchored):
        fn = f"{idx:02d}_{name}.png"
        Image.fromarray(arr, "RGBA").save(clean_dir / fn)
        layer_manifest.append({"index": idx, "name": name, "file": fn, "visible": vis})

    qa_report = {
        "character": char_name,
        "layer_count": len(anchored),
        "psd_file": str(psd_path),
        "psd_mb": round(psd_path.stat().st_size / 1024 / 1024, 2),
        "sil_iou": round(iou, 4),
        "raw_mae": round(raw_mae, 2),
        "final_mae": round(fin_mae, 2),
        "pass_qa": bool(iou >= 0.985 and fin_mae <= 4.5),
        "per_semantic_mae": per_sem_mae,
        "auto_z_order": [{"id": u["id"], "stratum": u["stratum"], "sem": u["sem"], "layers": len(u["layers"])} for u in sorted_units],
        "dag_edges": dag_logs,
    }
    (out_root / "nb3_pack.json").write_text(json.dumps({"qa": qa_report, "layers": layer_manifest}, ensure_ascii=False, indent=2))
    print(f"[DONE] PSD={psd_path.name} ({qa_report['psd_mb']} MB), QA_PASS={qa_report['pass_qa']}")

    # 5) Auto-Generate Visual Audit Pack (Stage-0 sheet + Overview 5x Heatmap + Auto-Zooms + Hidden-Inpaint Proof)
    bg = np.array([26, 31, 39], dtype=np.float32)
    def flat_im(arr):
        a = arr[..., 3:4].astype(np.float32) / 255.0
        return Image.fromarray(np.clip(arr[..., :3] * a + bg * (1.0 - a), 0, 255).astype(np.uint8), "RGB")

    o_im = flat_im(orig_u8); c_im = flat_im(final_comp)
    err_map = fin_diff.mean(axis=-1) * m_orig
    hm = np.zeros((H, W, 3), dtype=np.uint8)
    e5 = np.clip(err_map * 5.0, 0, 255)
    hm[..., 0] = e5.astype(np.uint8)
    hm[..., 1] = np.clip((e5 - 120) * 1.5, 0, 255).astype(np.uint8)
    hm[..., 2] = np.clip(m_orig.astype(np.uint8) * 35, 0, 255)
    hm_im = Image.fromarray(hm, "RGB")

    ov = Image.new("RGB", (680 * 3, 680), (16, 20, 26))
    ov.paste(o_im.resize((680, 680), Image.LANCZOS), (0, 0))
    ov.paste(c_im.resize((680, 680), Image.LANCZOS), (680, 0))
    ov.paste(hm_im.resize((680, 680), Image.LANCZOS), (1360, 0))
    dr = ImageDraw.Draw(ov)
    for i, t in enumerate([f"ORIG ({char_name})", f"NB3 Forge ({len(anchored)}L | IoU={iou:.4f} MAE={fin_mae:.2f})", "5x Diff Heatmap"]):
        dr.rectangle([i * 680, 0, i * 680 + 430, 26], fill=(12, 16, 22))
        dr.text((i * 680 + 8, 6), t, fill=(130, 245, 200) if i == 1 else (235, 235, 240))
    ov.save(audit / "audit_overview_heatmap.png")

    # Stage-0 Contact Sheet
    s0_names = ["orig", "depth", "normals", "clay", "part_seg", "metalness"]
    s0_sheet = Image.new("RGB", (640 * 3, 640 * 2), (10, 12, 16))
    for i, sn in enumerate(s0_names):
        im_s = o_im if sn == "orig" else Image.open(s0 / f"{sn}.png").convert("RGB")
        tile = im_s.resize((640, 640), Image.LANCZOS)
        ds = ImageDraw.Draw(tile)
        ds.rectangle([0, 0, 220, 24], fill=(12, 16, 22))
        ds.text((8, 5), f"{char_name} · {sn.upper()}", fill=(130, 245, 200))
        s0_sheet.paste(tile, ((i % 3) * 640, (i // 3) * 640))
    s0_sheet.save(audit / "audit_stage0_sheet.png")

    # Auto-Zoom Detail Comparison (Head/Eyes + Upper Torso/Arms)
    head_bx = tuple(plan["tasks"][[t["id"] for t in plan["tasks"]].index("head_base")]["crop"])
    torso_m = seg_masks["topwear"] | seg_masks["waist_belt"] | seg_masks["arms_hands"]
    torso_bx = tuple(square_bbox_from_mask(torso_m, pad=1.15, min_side=800))
    z = Image.new("RGB", (580 * 2, 580 * 2), (16, 20, 26))
    for r, (lbl, bx) in enumerate([("Auto-Crop Head & Eyes", head_bx), ("Auto-Crop Torso, Arms & Waist", torso_bx)]):
        for c_i, src in enumerate([o_im, c_im]):
            tile = src.crop(bx).resize((580, 580), Image.LANCZOS)
            d2 = ImageDraw.Draw(tile)
            d2.rectangle([0, 0, 340, 24], fill=(12, 16, 22))
            d2.text((8, 5), f"{lbl} - " + ("ORIG" if c_i == 0 else "NB3 Forge"), fill=(130, 245, 200) if c_i == 1 else (235, 235, 240))
            z.paste(tile, (c_i * 580, r * 580))
    z.save(audit / "audit_detail_zooms.png")

    # Exploded Individual Layer Grid (up to 18 key layers to verify hidden inpainting!)
    pick = []
    for name, arr, vis in anchored:
        if vis and int((arr[..., 3] > 20).sum()) >= 500:
            pick.append((name, arr))
    # Evenly sample 18 layers if > 18
    if len(pick) > 18:
        idxs = np.linspace(0, len(pick) - 1, 18, dtype=int)
        pick = [pick[i] for i in idxs]
    grid = Image.new("RGB", (340 * 6, 340 * 3), (16, 20, 26))
    for i, (nm, arr) in enumerate(pick):
        ys, xs = np.where(arr[..., 3] > 20)
        bx = square_bbox_from_mask(arr[..., 3] > 20, pad=1.25, min_side=240)
        tile = flat_im(arr).crop(tuple(bx)).resize((340, 340), Image.LANCZOS)
        dg = ImageDraw.Draw(tile)
        dg.rectangle([0, 0, 280, 22], fill=(12, 16, 22))
        dg.text((6, 4), nm[:34], fill=(130, 245, 200))
        grid.paste(tile, ((i % 6) * 340, (i // 6) * 340))
    grid.save(audit / "audit_layers_grid.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage0", "plan", "split", "assemble"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs for parallel split batches")
    args = ap.parse_args()
    orig = Path(args.input)
    out = Path(args.out)
    if args.cmd == "stage0":
        only = [x.strip() for x in args.tasks.split(",") if x.strip()] or None
        run_stage0(orig, out, only)
    elif args.cmd == "plan":
        build_auto_plan(orig, out)
    elif args.cmd == "split":
        only = [x.strip() for x in args.tasks.split(",") if x.strip()] or None
        run_split_tasks(orig, out, only)
    elif args.cmd == "assemble":
        assemble_pipeline(orig, out)


if __name__ == "__main__":
    main()
