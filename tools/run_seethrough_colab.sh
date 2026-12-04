#!/usr/bin/env bash
# Fast Dual-Scale See-through runner for Colab G4 (RTX PRO 6000 96GB) / L4 / persistent CUDA hosts.
# Usage:
#   bash run_seethrough_colab.sh <char_id> <input_rgba_or_rgb.png> [steps=20] [depth_mode=marigold_fast]
#
# Acceleration features (benchmarked 2026-11-29):
#   1. HF_XET_HIGH_PERFORMANCE=1 (modern HF Xet parallel transfer; ~43s for all 13 GB cold, 0s on warm VM)
#   2. Smart minimal pip check (installs only missing `psd-tools kornia`, ~15s vs ~120s full reinstall)
#   3. Native fp16 CUDA SDPA + single-session Full + 2x face-anchored Head crop (G4: ~56s dual at 20 steps)
#   4. Fast depth mode (`marigold_fast`: 1-step 512px = 5.2s on G4; `marigold`: full 768px = 10.7s on G4; `none`: skip)
set -euo pipefail

CHAR_ID="${1:?Usage: run_seethrough_colab.sh <char_id> <input.png> [steps] [depth_mode] [head_steps]}"
INPUT_IMG="${2:?Usage: run_seethrough_colab.sh <char_id> <input.png> [steps] [depth_mode] [head_steps]}"
STEPS="${3:-18}"
DEPTH_MODE="${4:-marigold_fast}"
HEAD_STEPS="${5:-auto}"
# Optional 6th argument `anime`: decompose a 4x anime super-resolution (Real-ESRGAN x4plus_anime_6B) of the head crop
# instead of the upsampled original, so eyes, lashes and mouth come out sharp. Saved as out_head/<id>/head_sr.png,
# which the assembler also uses for those parts' visible pixels.
HEAD_SR="${6:-}"
if [ "$HEAD_STEPS" = "auto" ]; then
  if [ "$STEPS" -ge 16 ]; then
    HEAD_STEPS=$((STEPS - 4))
  else
    HEAD_STEPS="$STEPS"
  fi
fi

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1

WORKDIR="$PWD"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

if [ ! -d "$WORKDIR/see-through" ]; then
  git clone --depth 1 https://github.com/shitagaki-lab/see-through.git "$WORKDIR/see-through"
fi
cd "$WORKDIR/see-through"
ln -sf common/assets assets
git checkout -- common/utils/inference_utils.py inference/scripts/inference_psd.py

MISSING=$(python3 - <<'PY'
import importlib
pkgs = [
    ("diffusers", "diffusers"), ("transformers", "transformers"), ("accelerate", "accelerate"),
    ("psd_tools", "psd-tools"), ("kornia", "kornia"), ("timm", "timm"), ("einops", "einops"),
    ("omegaconf", "omegaconf"), ("safetensors", "safetensors"),
    ("cv2", "opencv-python-headless"), ("skimage", "scikit-image"), ("scipy", "scipy"),
    ("huggingface_hub", "huggingface_hub"),
]
print(" ".join(p for m, p in pkgs if importlib.util.find_spec(m) is None))
PY
)
if [ -n "$MISSING" ]; then
  echo "[pip] installing missing: $MISSING"
  pip install -q $MISSING
fi

export PYTHONPATH="$WORKDIR/see-through/common:$WORKDIR/see-through/inference:$WORKDIR/see-through:${PYTHONPATH:-}"

python3 - <<'PY'
import pathlib

iu_path = pathlib.Path("common/utils/inference_utils.py")
txt = iu_path.read_text(encoding="utf-8").replace("\r\n", "\n")

old_block = """        trans_vae = TransparentVAE.from_pretrained(pretrained, subfolder='trans_vae')
        if unet_ckpt is None:
            unet = UNetFrameConditionModel.from_pretrained(pretrained, subfolder='unet')
        else:
            print(f'load unet from {unet_ckpt}')
            unet = UNetFrameConditionModel.from_pretrained(unet_ckpt)
        layerdiff_pipeline = KDiffusionStableDiffusionXLPipeline.from_pretrained(
            pretrained,
            trans_vae=trans_vae, unet=unet,
            scheduler=None
        )"""
new_block = """        trans_vae = TransparentVAE.from_pretrained(
            pretrained, subfolder='trans_vae', torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(dtype=torch.float16, device='cuda')
        gc.collect()
        if unet_ckpt is None:
            unet = UNetFrameConditionModel.from_pretrained(
                pretrained, subfolder='unet', torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).to(dtype=torch.float16, device='cuda', memory_format=torch.channels_last)
        else:
            unet = UNetFrameConditionModel.from_pretrained(
                unet_ckpt, torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).to(dtype=torch.float16, device='cuda', memory_format=torch.channels_last)
        gc.collect()
        layerdiff_pipeline = KDiffusionStableDiffusionXLPipeline.from_pretrained(
            pretrained,
            trans_vae=trans_vae, unet=unet,
            scheduler=None,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )"""
assert old_block in txt
txt = txt.replace(old_block, new_block)

old_mari = """        unet = UNetFrameConditionModel.from_pretrained(pretrained, subfolder='unet')
        marigold_pipeline = MarigoldDepthPipeline.from_pretrained(pretrained, unet=unet)"""
new_mari = """        unet = UNetFrameConditionModel.from_pretrained(
            pretrained, subfolder='unet', torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(dtype=torch.float16, device='cuda')
        gc.collect()
        marigold_pipeline = MarigoldDepthPipeline.from_pretrained(
            pretrained, unet=unet, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )"""
assert old_mari in txt
txt = txt.replace(old_mari, new_mari)
txt = txt.replace("torch.bfloat16", "torch.float16")

old_cache = """    if cache_tag_embeds:
        pipeline.cache_tag_embeds()"""
new_cache = """    if cache_tag_embeds:
        pipeline.cache_tag_embeds()
        # Drop text encoders completely after caching tag embeds (frees both VRAM and Colab T4 12.7GB system RAM)
        if hasattr(pipeline, 'text_encoder'):
            pipeline.text_encoder = None
        if hasattr(pipeline, 'text_encoder_2'):
            pipeline.text_encoder_2 = None
        gc.collect()
        torch.cuda.empty_cache()"""
assert old_cache in txt
txt = txt.replace(old_cache, new_cache)

txt += """

def release_pipelines():
    global layerdiff_pipeline, marigold_pipeline
    layerdiff_pipeline = None
    marigold_pipeline = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
iu_path.write_text(txt, encoding="utf-8")
PY

CHAR_ID="$CHAR_ID" INPUT_IMG="$INPUT_IMG" STEPS="$STEPS" HEAD_STEPS="$HEAD_STEPS" DEPTH_MODE="$DEPTH_MODE" WORKDIR="$WORKDIR" HEAD_SR="$HEAD_SR" python3 - <<'PY'
import json, os, time
from importlib.util import find_spec as importlib_util_find
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

from utils.inference_utils import apply_layerdiff, release_pipelines
from utils.torch_utils import seed_everything

work = Path(os.environ["WORKDIR"])
cid = os.environ["CHAR_ID"]
src_in = Path(os.environ["INPUT_IMG"])
if not src_in.is_absolute():
    src_in = work / src_in
steps = int(os.environ["STEPS"])
head_steps = int(os.environ["HEAD_STEPS"])

in_dir = work / "inputs"
head_dir = work / "head_inputs"
out_full = work / "out"
out_head = work / "out_head"
for d in (in_dir, head_dir, out_full, out_head):
    d.mkdir(parents=True, exist_ok=True)

im = Image.open(src_in).convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
white = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
white.alpha_composite(im)
src_rgb = in_dir / f"{cid}.png"
white.convert("RGB").save(src_rgb)

repo_ld = "layerdifforg/seethroughv0.0.2_layerdiff3d"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
use_offload = False
print(f"[gpu] vram={vram_gb:.1f}GB group_offload={use_offload}", flush=True)

full_dir = out_full / cid
t0 = time.perf_counter()
if (full_dir / "face.png").exists():
    print(f"[1/4] Full LayerDiff: cached on disk, skipping!", flush=True)
else:
    seed_everything(42)
    with torch.inference_mode():
        apply_layerdiff(str(src_rgb), repo_ld, save_dir=str(out_full), seed=42, resolution=1024, disable_progressbar=False, num_inference_steps=steps, group_offload=use_offload)
    print(f"[1/4] Full LayerDiff ({steps} steps): {time.perf_counter() - t0:.1f}s", flush=True)

face_m = (np.asarray(Image.open(full_dir / "face.png").convert("RGBA"))[:, :, 3] > 30)
face_m[:24, :] = False; face_m[-24:, :] = False; face_m[:, :24] = False; face_m[:, -24:] = False
n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(face_m.astype(np.uint8), 8)
if n_cc > 1:
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    face_m = (lbl == best)
fys, fxs = np.where(face_m)
fcx, fcy = 0.5 * (fxs.min() + fxs.max()), 0.5 * (fys.min() + fys.max())
fw, fh = max(1, int(fxs.max() - fxs.min())), max(1, int(fys.max() - fys.min()))
span = int(max(fw, fh) * 2.55)
span = max(360, min(560, span))
bx0 = max(0, min(1024 - span, int(round(fcx - span * 0.50))))
by0 = max(0, min(1024 - span, int(round(fcy - span * 0.52))))
bx1, by1 = bx0 + span, by0 + span
scale = round(1024.0 / span, 3)

head_rgb = head_dir / f"{cid}.png"
crop = white.convert("RGB").crop((bx0, by0, bx1, by1))
if os.environ.get("HEAD_SR") == "anime":
    import urllib.request, subprocess, sys
    if importlib_util_find("spandrel") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "spandrel"], check=True)
    from spandrel import ModelLoader
    wpath = work / "anime6b.pth"
    if not wpath.exists():
        urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", wpath)
    srm = ModelLoader().load_from_file(str(wpath)).cuda().eval()
    with torch.no_grad():
        y = srm(torch.from_numpy(np.array(crop)).float().div(255).permute(2, 0, 1)[None].cuda())
    sr = y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy().astype(np.float32) * 255.0
    # Keep the artwork's own look: tone and paper grain from the original, only the line detail from the super-resolution
    # (plain SR washes painted styles out into flat cel shading).
    up = np.asarray(crop.resize((sr.shape[1], sr.shape[0]), Image.Resampling.LANCZOS)).astype(np.float32)
    out = sr - cv2.GaussianBlur(sr, (0, 0), 6.0) + cv2.GaussianBlur(up, (0, 0), 6.0)
    sr_hi = sr - cv2.GaussianBlur(sr, (0, 0), 2.5)
    line = np.clip(np.abs(sr_hi).mean(axis=2, keepdims=True) / 18.0, 0.0, 1.0)
    out = out + (up - cv2.GaussianBlur(up, (0, 0), 2.5)) * (1.0 - line)
    crop = Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))
    del srm
    torch.cuda.empty_cache()
    (out_head / cid).mkdir(parents=True, exist_ok=True)
    crop.save(out_head / cid / "head_sr.png")
    print(f"[head_crop] super-resolved head crop {crop.size}", flush=True)
crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(head_rgb)
(out_head / cid).mkdir(parents=True, exist_ok=True)
(out_head / cid / "head_crop_meta.json").write_text(
    json.dumps({"box": [bx0, by0, bx1, by1], "scale": scale, "orig_size": [1024, 1024]}, indent=2) + "\n",
    encoding="utf-8",
)
print(f"[head_crop] box=({bx0},{by0},{bx1},{by1}) scale={scale}x", flush=True)

t1 = time.perf_counter()
if (out_head / cid / "face.png").exists():
    print(f"[2/4] 2x Head LayerDiff: cached on disk, skipping!", flush=True)
else:
    seed_everything(42)
    with torch.inference_mode():
        apply_layerdiff(str(head_rgb), repo_ld, save_dir=str(out_head), seed=42, resolution=1024, disable_progressbar=False, num_inference_steps=head_steps, group_offload=use_offload)
    print(f"[2/4] 2x Head LayerDiff ({head_steps} steps): {time.perf_counter() - t1:.1f}s", flush=True)
release_pipelines()
PY

# Run Marigold depth + PSD part extraction in a FRESH Python process so 100% of LayerDiff RAM is returned to OS (prevents T4 12.7GB RAM OOM!)
CHAR_ID="$CHAR_ID" DEPTH_MODE="$DEPTH_MODE" WORKDIR="$WORKDIR" python3 - <<'PY'
import os, time
from pathlib import Path
import torch

from utils.inference_utils import apply_marigold, further_extr, release_pipelines
from utils.torch_utils import seed_everything

work = Path(os.environ["WORKDIR"])
cid = os.environ["CHAR_ID"]
depth_mode = os.environ["DEPTH_MODE"]
src_rgb = work / "inputs" / f"{cid}.png"
head_rgb = work / "head_inputs" / f"{cid}.png"
out_full = work / "out"
out_head = work / "out_head"
repo_dp = "24yearsold/seethroughv0.0.1_marigold"

t2 = time.perf_counter()
if depth_mode != "none":
    d_res = 512 if depth_mode == "marigold_fast" else 768
    d_steps = 1 if depth_mode == "marigold_fast" else -1
    for sp, sd in ((src_rgb, out_full), (head_rgb, out_head)):
        seed_everything(42)
        with torch.inference_mode():
            apply_marigold(str(sp), repo_dp, save_dir=str(sd), seed=42, disable_progressbar=False, resolution=d_res, num_inference_steps=d_steps, group_offload=False)
    release_pipelines()
t_depth = time.perf_counter() - t2
print(f"[3/4] Depth ({depth_mode}): {t_depth:.1f}s", flush=True)

t3 = time.perf_counter()
further_extr(str(out_full / cid), rotate=False, save_to_psd=False, tblr_split=True)
further_extr(str(out_head / cid), rotate=False, save_to_psd=False, tblr_split=True)
t_extr = time.perf_counter() - t3
print(f"[4/4] Extract: {t_extr:.1f}s", flush=True)
PY

tar -czf "$WORKDIR/${CHAR_ID}_seethrough_bundle.tar.gz" -C "$WORKDIR" "out/${CHAR_ID}" "out_head/${CHAR_ID}"
ls -lh "$WORKDIR/${CHAR_ID}_seethrough_bundle.tar.gz"
