#!/usr/bin/env python3
"""
Hard-Locked Deploy Gate for Route B (`tools/deploy_pages.py`).

Refuses to deploy `pages_dist/` to Cloudflare Pages unless:
  1. `stage/` and `pages_dist/stage/` are byte-identical (`tools/check_stage_sync.py`), AND
  2. Every target character has a fresh `build/<cid>/qa_receipt.json` with:
     - `ok == true`
     - `vlm_bypassed == false`
     - Exact SHA-256 match against the live `stage/<cid>.p2lrt` and `stage/<cid>.rig_manifest.json`
     - Every individual gate in `gates` == True.

Never bypass this lock. If any check fails, fix the root cause and re-run `verify_all.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _sha256(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_receipts(chars: list[str]) -> list[str]:
    errors: list[str] = []
    for cid in chars:
        rp = ROOT / "build" / cid / "qa_receipt.json"
        if not rp.exists():
            errors.append(f"[{cid}] Missing qa_receipt.json ({rp}) — run verify_all.py first.")
            continue
        try:
            rec = json.loads(rp.read_text("utf-8"))
        except Exception as e:
            errors.append(f"[{cid}] Invalid qa_receipt.json: {e}")
            continue
        if not rec.get("ok"):
            errors.append(f"[{cid}] qa_receipt.json ok != true (gates={rec.get('gates')}).")
        if rec.get("vlm_bypassed", True):
            errors.append(f"[{cid}] VLM critic was bypassed (`vlm_bypassed=true`) — deploy refused.")
        gates = rec.get("gates") or {}
        bad_gates = [k for k, v in gates.items() if not v]
        if bad_gates:
            errors.append(f"[{cid}] Failed gate(s) in receipt: {bad_gates}")
        shas = rec.get("sha256") or {}
        for key, rel in (("p2lrt", f"stage/{cid}.p2lrt"), ("rig_manifest", f"stage/{cid}.rig_manifest.json")):
            actual = _sha256(ROOT / rel)
            expected = shas.get(key, "")
            if not actual or actual != expected:
                errors.append(f"[{cid}] Stale {rel}: receipt sha={expected[:12]} != disk sha={actual[:12]} — re-run verify_all.py.")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard-locked Cloudflare Pages deploy gate")
    ap.add_argument("--chars", nargs="+", required=True, help="Characters modified/verified in this release")
    ap.add_argument("--project", default="live2d-workflow")
    ap.add_argument("--dry-run", action="store_true", help="Validate all locks without invoking wrangler deploy")
    ap.add_argument("--sync", action="store_true", help="Auto-run check_stage_sync.py --sync before validating")
    args = ap.parse_args()

    py = sys.executable
    if args.sync:
        rc = subprocess.run([py, str(ROOT / "tools/check_stage_sync.py"), "--sync"], cwd=str(ROOT)).returncode
        if rc != 0:
            print("DEPLOY BLOCKED: check_stage_sync.py --sync failed.", flush=True)
            return rc

    rc_sync = subprocess.run([py, str(ROOT / "tools/check_stage_sync.py")], cwd=str(ROOT)).returncode
    if rc_sync != 0:
        print("DEPLOY BLOCKED: stage/ and pages_dist/stage/ drifted. Run check_stage_sync.py --sync first.", flush=True)
        return 2

    errors = verify_receipts(args.chars)
    if errors:
        print("DEPLOY BLOCKED by hard QA receipt lock:", flush=True)
        for e in errors:
            print(f"  - {e}", flush=True)
        return 3

    print(f"[deploy-lock] ALL LOCKS PASSED for {args.chars} (sync=OK, receipts=OK, SHA-256=EXACT, VLM=PASS).", flush=True)
    if args.dry_run:
        print("[deploy-lock] --dry-run set, skipping wrangler pages deploy.", flush=True)
        return 0

    cmd = [
        "npx",
        "wrangler",
        "pages",
        "deploy",
        "pages_dist",
        f"--project-name={args.project}",
        "--commit-dirty=true",
    ]
    print(f"[deploy-lock] Running: {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


if __name__ == "__main__":
    sys.exit(main())
