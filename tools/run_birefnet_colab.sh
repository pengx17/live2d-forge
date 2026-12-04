#!/usr/bin/env bash
# Alpha mattes for new character portraits on a Colab T4 (or any CUDA host). Run it from a directory that holds
# the portraits and birefnet_matte.py; it writes <name>_matte.png next to each one.
#   bash run_birefnet_colab.sh portrait1.png [portrait2.png ...]
set -euo pipefail
export HF_XET_HIGH_PERFORMANCE=1
python -c "import timm, kornia, einops" 2>/dev/null || pip install -q timm kornia einops
python birefnet_matte.py "$@"
