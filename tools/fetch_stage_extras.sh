#!/bin/sh
# Files the stage serves but git does not track: MediaPipe face tracking (self-hosted so it loads where Google's
# CDN is blocked) and optional per-character VTube Studio zips.
set -e
cd "$(dirname "$0")/.."
V=0.10.14
D=pages_dist/stage/mediapipe
mkdir -p "$D"
curl -sfL -o "$D/vision_bundle.mjs" "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@$V/vision_bundle.mjs"
for f in vision_wasm_internal.js vision_wasm_internal.wasm vision_wasm_nosimd_internal.js vision_wasm_nosimd_internal.wasm; do
  curl -sfL -o "$D/$f" "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@$V/wasm/$f"
done
curl -sfL -o "$D/face_landmarker.task" "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
mkdir -p pages_dist/stage/vts
for c in $(node -e "const fs=require('fs');const m=JSON.parse(fs.readFileSync('pages_dist/stage/manifest.json','utf8'));const a=Array.isArray(m)?m:(m.characters||[]);console.log(a.map(x=>x.id).join(' '))"); do
  [ -d "build/$c/vts" ] || continue
  (cd "build/$c" && rm -f "../../pages_dist/stage/vts/$c.zip" && zip -qr "../../pages_dist/stage/vts/$c.zip" vts -x "*.report.json")
done
