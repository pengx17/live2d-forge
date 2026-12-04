#!/usr/bin/env python3
"""
CLI entrypoint for the Route B modular 6-stage Studio PSD pipeline (`route_b/psd_pipeline/`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from psd_pipeline.anatomy import (
    soften_face_eye_ghosts,
    split_bilateral,
    split_eyelash_upper_lower,
    split_front_hair_clusters,
    synthesize_sclera_for_eye,
)
from psd_pipeline.assembler import assemble_studio_psd
from psd_pipeline.back_hair import integrate_clean_backhair, remediate_backhair_fog
from psd_pipeline.edge_pigment import (
    clean_fringe_bleed,
    dissolve_internal_skin_seam,
    ensure_contact_underlap,
    guided_filter_alpha,
    refine_layer_edges_with_orig,
    resolve_overlap_by_orig,
    restore_orig_pigment,
)
from psd_pipeline.io_utils import load_rgba, opaque_count, rgba_to_psd_layer, strip_corner_artifacts
from psd_pipeline.mouth_nose import build_painted_mouth_layers, build_seamless_nose

__all__ = [
    "assemble_studio_psd",
    "build_painted_mouth_layers",
    "build_seamless_nose",
    "clean_fringe_bleed",
    "dissolve_internal_skin_seam",
    "ensure_contact_underlap",
    "guided_filter_alpha",
    "integrate_clean_backhair",
    "load_rgba",
    "opaque_count",
    "refine_layer_edges_with_orig",
    "remediate_backhair_fog",
    "resolve_overlap_by_orig",
    "restore_orig_pigment",
    "rgba_to_psd_layer",
    "soften_face_eye_ghosts",
    "split_bilateral",
    "split_eyelash_upper_lower",
    "split_front_hair_clusters",
    "strip_corner_artifacts",
    "synthesize_sclera_for_eye",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seethrough-dir", type=Path, required=True)
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--out-psd", type=Path, required=True)
    ap.add_argument("--preview-dir", type=Path, default=None)
    ap.add_argument("--open-mouth-png", type=Path, default=None)
    ap.add_argument("--mouth-mode", choices=("painted",), default="painted")
    ap.add_argument("--studio-parts-dir", type=Path, default=None)
    ap.add_argument("--back-hair-clean", type=Path, default=None)
    ap.add_argument("--back-cape-clean", type=Path, default=None)
    ap.add_argument("--seethrough-head-dir", type=Path, default=None)
    ap.add_argument("--tail-png", type=Path, default=None)
    ap.add_argument("--single-headwear", action="store_true")
    ap.add_argument("--no-bust-physics", action="store_true")
    args = ap.parse_args()
    assemble_studio_psd(
        seethrough_dir=args.seethrough_dir,
        orig_png=args.orig,
        out_psd=args.out_psd,
        preview_dir=args.preview_dir,
        open_mouth_png=args.open_mouth_png,
        mouth_mode=args.mouth_mode,
        studio_parts_dir=args.studio_parts_dir,
        back_hair_clean_png=args.back_hair_clean,
        back_cape_clean_png=args.back_cape_clean,
        seethrough_head_dir=args.seethrough_head_dir,
        tail_png=args.tail_png,
        single_headwear=args.single_headwear,
        bust_physics=not args.no_bust_physics,
    )


if __name__ == "__main__":
    main()
