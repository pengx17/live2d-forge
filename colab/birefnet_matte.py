#!/usr/bin/env python3
"""Alpha matte for a character portrait with BiRefNet-HR (MIT), on a CUDA host such as Colab T4.

Writes an 8-bit grayscale matte the same size as the input; `prep_rgba.py --matte` turns it into the RGBA cutout.
Run through `tools/run_birefnet_colab.sh`. Tested 2026-12-01 against the rule-based cutout and AlphaAnything:
fewest wrong alpha pixels of the three, keeps flyaway hair and sheer fabric, ~2 s per image on a T4.
"""
import argparse
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

REPO = "ZhengPeng7/BiRefNet_HR-matting"
# The model ships its own code (trust_remote_code); pin the reviewed revision.
REVISION = "5d6b6f8adcb5b417c871b1d84ceaae9871355b7f"
SIZE = 2048


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--suffix", default="_matte.png")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageSegmentation.from_pretrained(REPO, revision=REVISION, trust_remote_code=True).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    tf = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    for path in args.inputs:
        im = Image.open(path)
        rgb = im.convert("RGB")
        if im.mode == "RGBA":
            # Flatten onto white, the background the cutout's color cleanup assumes.
            rgb = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im.convert("RGBA")).convert("RGB")
        x = tf(rgb).unsqueeze(0).to(dev)
        if dev == "cuda":
            x = x.half()
        with torch.no_grad():
            pred = model(x)[-1].sigmoid().float().cpu()[0, 0].numpy()
        matte = Image.fromarray((pred * 255).clip(0, 255).astype(np.uint8)).resize(rgb.size, Image.LANCZOS)
        out = path.rsplit(".", 1)[0] + args.suffix
        matte.save(out)
        print(f"[birefnet] {path} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
