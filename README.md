# Live2D Forge

End-to-end single-image-to-Live2D pipeline and browser WebGPU interactive stage: turn a single static anime/illustration portrait into a layered 2K PSD, a single-file `.k2d` character bundle, and a 60 fps real-time browser avatar with 3D head motion, multi-strand hair inertia, eye gaze, lip-sync, and webcam face tracking.

All local tooling (codecs, computer vision, 2K PSD assembly, `.k2d` rigging & direct mouth morph synthesis, 28-gate integrity verifier, mutation self-test, static server, and workflow CLI) is compiled to a single native binary in **[Pion](https://github.com/AFK-surf/pion)** with zero local Python, zero Java/PSD2Live, and zero native C dependencies.

- **Interactive Workflow Explainer**: https://live2d-workflow.pages.dev
- **Live WebGPU Stage (11+ Characters)**: https://live2d-workflow.pages.dev/stage/

## Architecture

1. **Remote GPU Decomposition (`colab/`)**
   - Dual-scale head + full-body semantic layer decomposition via [`See-through`](https://github.com/shitagaki-lab/see-through) (`colab/run_seethrough_colab.sh`) and optional BiRefNet-HR alpha matting (`colab/run_birefnet_colab.sh`, `colab/birefnet_matte.py`). This is the sole cloud PyTorch step.
2. **Pure-Pion 2K PSD Assembly (`packages/psd_pipeline/`, `packages/codec/`, `packages/cv/`)**
   - Pure-Pion PNG/JPEG/WebP/PSD codecs, exact 2D EDT, OpenCV-exact morphology, Telea inpainting, bilateral/guided filtering, and Delaunay triangulation.
   - Occluded back-hair, painted open-mouth, and arm-underlay restoration; sleeveless shoulder resolution; standing-collar neck hygiene; and 3D-projective bilateral bust landmarks.
3. **Pure-Pion Stage B Builder & Pure-WebGPU Runtime (`packages/k2d/`, `stage/k2d/`)**
   - Compiles layered 2K PSDs directly into compact single-file `.k2d` WebP character bundles (~1.2–2.0 MB) with synthesized 21-cell 2D `p2lMouth` vowel meshes (no Java/PSD2Live required).
   - True 3D skull/jaw projection (`head3d_k2d.js`), multi-strand continuous hair inertia (`hair_inertia_k2d.js`), 2-bone FK limbs, and artist-faithful sclera/eyelash preservation with anti-convergence binocular eye gaze (`engine.js`).
   - Bit-exact deterministic `reset()` (`window.__reset1999()`) for shardable frame-accurate 60 fps video capture.
4. **Pure-Pion 28-Gate QA & Zero-Dep Node CDP Verification (`packages/qa/`, `scripts/capture_qa.mjs`, `qa_bank/`)**
   - 28-gate automated layer integrity verifier (`live2d-forge verify`), 10-mutation verifier self-test (`live2d-forge verify-self-test`), and VLM visual critic (`live2d-forge critic`).
   - Zero-dependency Node.js 22 CDP headless WebGPU runner (`scripts/capture_qa.mjs`) for 6-law physics verification and multi-pose screenshot capture.

## Repository Layout

```text
live2d-forge/
├── pion.toml             # Pion multi-package workspace manifest
├── pion.lock             # Locked AFK-surf/pion-packages dependencies
├── src/                  # `live2d-forge` CLI entry, server, sync, prep, guides, voice, workflow
├── packages/
│   ├── codec/            # Pure-Pion PNG, JPEG, WebP, and layered PSD reader/writer
│   ├── cv/               # Pure-Pion connected components, 2D EDT, morphology, filters, Telea inpaint, Delaunay
│   ├── psd_pipeline/     # 6-stage 2K studio PSD assembly, anatomy, overlaps, back-hair, bust landmarks
│   ├── k2d/              # Pure-Pion `.k2d` character builder, direct mouth morph meshes, and container packer
│   └── qa/               # 28-gate layer integrity verifier, 10-mutation self-test, and VLM critic
├── scripts/
│   └── capture_qa.mjs    # Zero-dependency Node 22 CDP headless WebGPU physics & capture driver
├── stage/                # Single source of truth for the interactive browser stage (pure JS + WebGPU WGSL)
│   ├── k2d/              # Stage B pure-WebGPU engine (head3d, hair inertia, keyshapes, renderer)
│   ├── modules/          # Shared math, personas, skeleton debug overlay
│   └── index.html        # Main stage UI, audio lip-sync, face tracking, and live voice bridge
├── colab/                # Cloud-only PyTorch GPU scripts (See-through + BiRefNet-HR)
├── qa_bank/              # QA rubric and regression history
├── pages_dist/           # Workflow explainer page shell (pages_dist/stage/ synced at deploy time)
└── characters.json       # Character manifest and per-character pipeline configuration
```

## Quick Start

```bash
# Build and test the native Pion CLI
pionc test
pionc build --release -o ./live2d-forge

# Run the local interactive stage (requires built .k2d assets in stage/)
./live2d-forge serve 8798
# Open http://127.0.0.1:8798/

# Build layered 2K PSD + compile & pack Stage B .k2d bundle for a character
./live2d-forge build --chars zzz_yixuan --force --pack

# Run the 28-gate layer integrity verifier & 10-mutation self-test
./live2d-forge verify --chars zzz_yixuan
./live2d-forge verify-self-test

# Run headless WebGPU 6-law physics verification & multi-pose capture (Node 22 + Chromium)
node scripts/capture_qa.mjs physics --chars zzz_yixuan

# Sync stage/ -> pages_dist/stage/ and deploy to Cloudflare Pages
./live2d-forge check-sync --sync
sh tools/fetch_stage_extras.sh
./live2d-forge deploy --project live2d-workflow --branch main
```

## Credits & Acknowledgments

Live2D Forge builds on and draws inspiration from the following open-source projects and research:

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[Pion](https://github.com/AFK-surf/pion)** | MIT | Native systems language powering the entire local CLI, codecs, CV, PSD assembly, `.k2d` builder, and 28-gate verifier |
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (LayerDiff 3D + pseudo-depth) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with automatic extreme-pose safe envelopes, artist sclera/eyelash preservation, and anti-convergence binocular gaze |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits (`colab/`) |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition |
| **[Marigold](https://github.com/prs-eth/Marigold)** | Apache-2.0 | Monocular depth diffusion backbone used by See-through's depth ordering pass |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

## License

[MIT](LICENSE)
