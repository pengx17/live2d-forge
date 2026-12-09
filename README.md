# Live2D Forge

General-purpose, single-binary **single-image-to-Live2D** compiler CLI (`live2d-forge`) and pure-WebGPU interactive browser stage: turn any static anime/illustration portrait into a layered 2K `.psd`, a compact single-file `.k2d` character bundle (~1.2–2.0 MB), and a 60 fps real-time browser avatar with true-3D skull projection, brushstroke hair-flow physics, dual-flap mouth morphs, dynamic jawline ink, eye gaze, lip-sync, and webcam face tracking.

All local tooling (PNG/JPEG/WebP/PSD codecs, computer vision, dual-backend PSD assembly, `.k2d` rigging & direct mouth morph synthesis, 28-gate pixel integrity verifier, and VLM visual critic) is compiled to a single native binary in **[Pion](https://github.com/AFK-surf/pion)** with zero local Python, zero Java/PSD2Live, and zero native C dependencies.

- **Interactive Workflow Explainer**: https://live2d-workflow.pages.dev
- **Live WebGPU Stage (13 Characters)**: https://live2d-workflow.pages.dev/stage/

## Pipeline Workflow

```mermaid
flowchart TD
    IN["Single Portrait (PNG / JPG)"] --> PREP["1. prep — Cutout + Normalize + Entry VLM Audit"]
    PREP --> DEC{"2. decompose — Dual Backends"}
    DEC -- "--backend seethrough (Free GPU)" --> ST["See-through Layers -> Pure-Pion 2K PSD"]
    DEC -- "--backend nb3 (GPU-free API)" --> NB["NanoBanana 3 Perception + Pyramid <=6-Layer Split -> PSD"]
    ST --> PSD["Layered 2K PSD"]
    NB --> PSD
    PSD --> BUILD["3. build — Auto-detect Backend · Hair Flow · Rigging -> .k2d"]
    BUILD --> K2D["Single-file avatar.k2d"]
    PSD --> VER{"4. verify — 28-Gate Integrity + VLM Visual Critic"}
    K2D --> VER
    VER --> OUT["Deliverable .k2d + .psd"]
```

## Core CLI (`live2d-forge`)

`live2d-forge` is **file-first** and works in any directory with zero repository coupling (`input -> output`):

| Command | Usage | Purpose |
|---|---|---|
| `prep` | `live2d-forge prep <img> -o <rgba.png> [--matte <png>] [--vlm auto\|off]` | Background cutout, 1024 RGBA normalization, and entry VLM artwork audit |
| `decompose` | `live2d-forge decompose <rgba.png> -o <out.psd> --backend nb3\|seethrough [options]` | Dual-backend layer decomposition: **NanoBanana 3** (no GPU needed) or **See-through** (free Colab/local GPU) |
| `build` | `live2d-forge build <in.psd> -o <out.k2d> [--orig <rgba.png>] [--no-pack]` | Auto-detects PSD backend, extracts face/hair-flow/mouth/limb rigs, and packs single-file `.k2d` |
| `verify` | `live2d-forge verify <in.psd> [--orig <rgba.png>] [--vlm auto\|off] [--self-test]` | 28-gate pixel/geometric integrity verifier + integrated VLM visual critic (`--vlm`, `--vlm-art`, `--vlm-rig`, `--vlm-overlay`) |
| `run` | `live2d-forge run <img> -o <out.k2d> [--backend nb3\|seethrough] [--vlm auto\|off]` | End-to-end `prep -> decompose -> build -> verify` in one command |
| `probe` | `live2d-forge probe <png\|jpg\|webp\|psd\|k2d>` | Fast inspection of image dimensions, PSD layer tree, or `.k2d` bundle metadata |

Multi-character repositories can also invoke `build --manifest characters.json` and `verify --manifest characters.json`.

## Quick Start

```bash
# Build and test the native Pion CLI
pionc test
pionc build --release -o ./live2d-forge

# End-to-end single image -> .k2d (GPU-free NanoBanana 3 backend; requires GEMINI_API_KEY)
./live2d-forge run portrait.png -o avatar.k2d --backend nb3

# Or step-by-step with the free-GPU See-through backend
./live2d-forge prep portrait.png -o clean_rgba.png
./live2d-forge decompose clean_rgba.png -o avatar.psd --backend seethrough --seethrough-dir ./seethrough_out
./live2d-forge build avatar.psd -o avatar.k2d --orig clean_rgba.png
./live2d-forge verify avatar.psd --orig clean_rgba.png --seethrough-dir ./seethrough_out --vlm auto
./live2d-forge probe avatar.k2d
```

## Showcase Site & Auxiliary Tools (Outside Core CLI)

Operations specific to this repository's showcase site live cleanly in `scripts/` and `tools/` (zero-dependency Node 22):

```bash
# Batch-build characters from characters.json
./live2d-forge build --manifest characters.json --chars zzz_yixuan --force

# Run showcase site status, local preview, headless WebGPU QA, sync, and Cloudflare Pages deploy
node scripts/site.mjs status
node scripts/site.mjs serve 8798
node scripts/site.mjs qa --chars r1999_malachite guofeng_qinglan r1999_bohemian
node scripts/site.mjs sync
sh tools/fetch_stage_extras.sh
node scripts/site.mjs deploy --project live2d-workflow --branch main

# Optional auxiliary helpers (outside core compiler)
node tools/gen_guides.mjs --mode open-mouth --input clean_rgba.png -o open_mouth.png
node tools/voice/gen_voice.mjs --char-id my_char --label "My Char" --out-dir stage
```

## Repository Layout

```text
live2d-forge/
├── pion.toml             # Pion multi-package workspace manifest
├── pion.lock             # Locked AFK-surf/pion-packages dependencies
├── src/                  # Slim 6-command CLI (`main`, `prep`, `nb3_forge_plan`, `nb3_forge_asm`, `run`)
├── packages/
│   ├── codec/            # Pure-Pion PNG, JPEG, WebP, and layered PSD reader/writer
│   ├── cv/               # Pure-Pion connected components, 2D EDT, morphology, filters, Telea inpaint, Delaunay
│   ├── psd_pipeline/     # 6-stage 2K studio PSD assembly, anatomy, overlaps, back-hair, bust landmarks
│   ├── k2d/              # Pure-Pion `.k2d` builders (See-through + NB3), hair-flow, dual-flap mouth morphs, packer
│   └── qa/               # 28-gate layer integrity verifier, 11-mutation self-test, and VLM visual critic
├── stage/                # Interactive pure-WebGPU browser player (`stage/k2d/`, `stage/modules/`, `stage/index.html`)
├── scripts/
│   ├── capture_qa.mjs    # Zero-dependency Node 22 CDP headless WebGPU physics & capture driver
│   └── site.mjs          # Showcase site ops (`sync`, `serve`, `deploy`, `status`, `qa`)
├── tools/                # Optional auxiliary scripts (`gen_guides.mjs`, `voice/gen_voice.mjs`, `fetch_stage_extras.sh`)
├── colab/                # Cloud-only PyTorch GPU scripts (See-through + BiRefNet-HR)
├── qa_bank/              # QA rubric and regression history
├── pages_dist/           # Workflow explainer page shell (`pages_dist/stage/` synced at deploy time)
└── characters.json       # Showcase character registry (`pipeline: "seethrough" | "nb3"`)
```

## Credits & Acknowledgments

Live2D Forge builds on and draws inspiration from the following open-source projects and research:

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[Pion](https://github.com/AFK-surf/pion)** | MIT | Native systems language powering the entire local CLI, codecs, CV, PSD assembly, `.k2d` builder, and 28-gate verifier |
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (LayerDiff 3D + pseudo-depth) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with automatic extreme-pose safe envelopes, brushstroke hair-flow fields, dynamic jawline ink, and anti-convergence binocular gaze |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits (`colab/`) |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition |
| **[Marigold](https://github.com/prs-eth/Marigold)** | Apache-2.0 | Monocular depth diffusion backbone used by See-through's depth ordering pass |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

## License

[MIT](LICENSE)
