#!/usr/bin/env python3
"""Generate a character portrait with codex that already avoids what the pipeline handles badly.

The description says who the character is; `psd_pipeline.art_rules` adds the constraints learned from past
defects (props behind skirts, skin inside pendants, hair over arms, stiff hanging arms, sheer fabric,
semi-realistic faces). codex draws it with a native alpha channel (tested 2026-12-01: flyaway hair keeps soft alpha),
so it needs no cutout model; `run_workflow.py onboard` uses that alpha directly and audits the same rules.

  python tools/gen_character_art.py --desc "silver-haired swordswoman, navy coat, hand on hip" --out art.png
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROUTE_B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROUTE_B))

from gen_guides import _call_codex  # noqa: E402
from psd_pipeline.art_rules import codex_prompt_suffix  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--desc", required=True, help="Who the character is: look, outfit, pose, mood")
    ap.add_argument("--ref", nargs="*", default=[], help="Optional reference images for style")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prompt = (
        "Create ONE new 1024x1024 anime character portrait (upper body) on a TRANSPARENT background: output a PNG "
        "with a real alpha channel, background fully transparent, flyaway hair and sheer parts keeping partial alpha. "
        "Character: "
        f"{args.desc}" + codex_prompt_suffix()
    )
    refs = [Path(r).resolve() for r in args.ref]
    with tempfile.TemporaryDirectory() as td:
        im = _call_codex(prompt, refs, Path(td), "character_art", keep_alpha=True)
    if im is None:
        print("[gen_character_art] codex returned no image", file=sys.stderr)
        return 1
    if im.getchannel("A").getextrema()[0] > 10:
        print("[gen_character_art] codex returned no transparency; cut it out with tools/run_birefnet_colab.sh", file=sys.stderr)
    im.save(args.out)
    print(f"[gen_character_art] saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
