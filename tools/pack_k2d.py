import argparse
import hashlib
import io
import json
import struct
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MAGIC = b"K2D1"


def pack_char(char_name, quality=94):
    src_dir = ROOT / "models_k2d" / char_name
    man_path = src_dir / "model.json"
    if not man_path.exists():
        raise FileNotFoundError(f"Missing {man_path}")
    model = json.loads(man_path.read_text())
    parts_dir = src_dir / "parts"

    chunks = []
    offset = 0
    layers_out = []
    for L in model["layers"]:
        p = parts_dir / L["src"]
        im = Image.open(p).convert("RGBA")
        buf = io.BytesIO()
        if L.get("path") == "頭/顔/口P2L":
            im.save(buf, format="WEBP", lossless=True, exact=True, method=4)
        else:
            im.save(buf, format="WEBP", quality=quality, method=4, exact=True)
        raw = buf.getvalue()
        entry = dict(L)
        entry["off"] = offset
        entry["len"] = len(raw)
        entry["mime"] = "image/webp"
        entry.pop("src", None)
        layers_out.append(entry)
        chunks.append(raw)
        offset += len(raw)

    model_out = dict(model)
    model_out["layers"] = layers_out
    json_bytes = json.dumps(model_out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    out_path = ROOT / "stage" / f"{char_name}.k2d"
    payload = MAGIC + struct.pack("<I", len(json_bytes)) + json_bytes + b"".join(chunks)
    out_path.write_bytes(payload)
    h10 = hashlib.sha256(payload).hexdigest()[:10]
    print(f"Packed {char_name:18s} -> stage/{char_name}.k2d ({len(payload) / 1048576:.2f} MB, {len(layers_out)} layers, sha={h10})")
    return h10, len(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chars", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--quality", type=int, default=94)
    args = ap.parse_args()

    stage_man_path = ROOT / "stage" / "manifest.json"
    stage_man = json.loads(stage_man_path.read_text())
    targets = [m["id"] for m in stage_man] if args.all else list(args.chars)
    if not targets:
        ap.error("Provide char name(s) or --all")

    hashes = {}
    total_bytes = 0
    for cid in targets:
        h10, sz = pack_char(cid, quality=args.quality)
        hashes[cid] = h10
        total_bytes += sz

    for m in stage_man:
        if m["id"] in hashes:
            m["k2d"] = f"./{m['id']}.k2d"
            m["k2dHash"] = hashes[m["id"]]
    stage_man_path.write_text(json.dumps(stage_man, ensure_ascii=False, indent=2) + "\n")
    print(f"Total packed: {len(hashes)} chars, {total_bytes / 1048576:.2f} MB; updated stage/manifest.json")


if __name__ == "__main__":
    main()
