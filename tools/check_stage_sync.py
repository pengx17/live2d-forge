#!/usr/bin/env python3
"""Verify zero drift between canonical `stage/` files, `manifest.json` hashes, and generated `pages_dist/stage/`."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "stage"
DIST = ROOT / "pages_dist" / "stage"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_or_sync_manifest_hashes(sync_mode: bool) -> list[str]:
    man_p = STAGE / "manifest.json"
    if not man_p.exists():
        return []
    entries = json.loads(man_p.read_text("utf-8"))
    stale: list[str] = []
    updated = 0
    for e in entries:
        cid = e.get("id", "")
        for field_path, field_hash, default_rel in (
            ("p2lrt", "hash", f"./{cid}.p2lrt"),
            ("k2d", "k2dHash", f"./{cid}.k2d"),
        ):
            rel_val = e.get(field_path)
            if not rel_val and field_path == "k2d":
                continue
            rel = str(rel_val or default_rel).lstrip("./")
            asset = STAGE / rel
            if not asset.exists():
                continue
            actual_h = sha(asset)[:10]
            if e.get(field_hash) != actual_h:
                if sync_mode:
                    print(f"[stage-sync] Updated manifest.json {field_hash} for {cid}: {e.get(field_hash)} -> {actual_h}")
                    e[field_hash] = actual_h
                    updated += 1
                else:
                    stale.append(f"manifest.json:{cid}:{field_hash} (manifest={e.get(field_hash)} != disk={actual_h})")
    if sync_mode and updated:
        man_p.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stale


def main() -> int:
    sync_mode = "--sync" in sys.argv
    stale_hashes = check_or_sync_manifest_hashes(sync_mode)
    mismatches: list[str] = list(stale_hashes)
    synced = 0
    for src in sorted(STAGE.rglob("*")):
        if not src.is_file() or src.name.startswith("_"):
            continue
        rel = src.relative_to(STAGE)
        dst = DIST / rel
        if not dst.exists() or sha(src) != sha(dst):
            if sync_mode:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
                synced += 1
            else:
                mismatches.append(str(rel))
    if sync_mode:
        print(f"[stage-sync] Synced {synced} file(s) stage/ -> pages_dist/stage/")
        return 0
    if mismatches:
        print(f"[stage-sync] FAIL: {len(mismatches)} drift(s) between stage/manifest.json and pages_dist/stage/:")
        for m in mismatches:
            print(f"  - {m}")
        return 1
    print("[stage-sync] PASS: stage/, manifest.json hashes, and pages_dist/stage/ are byte-identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
