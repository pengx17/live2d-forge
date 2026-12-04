# Live2D Forge

End-to-end single-image-to-Live2D pipeline and browser WebGPU interactive stage: turn a single static anime/illustration portrait into a layered PSD, an automated Live2D rig, and a 60 fps real-time browser avatar with 3D head motion, multi-strand hair inertia, eye gaze, lip-sync, webcam face tracking, and VTube Studio export.

- **Interactive Workflow Explainer**: https://live2d-workflow.pages.dev
- **Live WebGPU Stage (11+ Characters)**: https://live2d-workflow.pages.dev/stage/

## Architecture

1. **Semantic Decomposition & PSD Assembly (`psd_pipeline/`, `build_live2d_psd.py`, `gen_guides.py`)**
   - Dual-scale head + full-body decomposition via [`See-through`](https://github.com/shitagaki-lab/see-through) (with optional BiRefNet matting in `tools/prep_rgba.py`).
   - Occluded back-hair, open-mouth, and arm-underlay restoration (`psd_pipeline/back_hair.py`, `psd_pipeline/mouth_nose.py`, `psd_pipeline/assembler.py`).
   - Continuous midline headwear preservation, standing-collar neck hygiene, and 3D-projective bilateral bust landmarks (`psd_pipeline/auto_bust.py`).
2. **Stage B Pure-WebGPU Runtime (`stage/k2d/`, `tools/build_k2d_char.py`, `tools/pack_k2d.py`)**
   - Compiles layered PSDs into compact single-file `.k2d` WebP character bundles (~1.2–2.0 MB).
   - True 3D skull/jaw projection (`head3d_k2d.js`), multi-strand continuous hair inertia (`hair_inertia_k2d.js`), 2-bone FK limbs, and artist-faithful sclera/eyelash preservation with anti-convergence binocular eye gaze (`engine.js`).
   - Bit-exact deterministic `reset()` (`window.__reset1999()`) for shardable frame-accurate 60 fps video capture.
3. **Stage A Live2D & VTube Studio Export (`compile_tuned_live2d.py`, `painted_morph_mouth.py`, `stage/p2l.js`)**
   - Automated PSD2Live rigging, PaintedMorph mouth injection, `.p2lrt` WebAssembly playback, and VTube Studio `.moc3` export.
4. **Interactive Stage & Self-Evolving QA Gates (`stage/`, `verify_all.py`, `verify_layer_integrity.py`, `qa_bank/`)**
   - Real-time voice acting lip-sync, MediaPipe webcam face tracking (`stage/face-track.js`), and interactive skeleton debug overlay (`?debug=1`).
   - 27-gate automated layer integrity verifier (`verify_layer_integrity.py`), mutation self-test (`qa_bank/verify_verifier.py`), 6-law physics checks (`verify_physics_laws.py`), and multi-pose WebGPU QA (`verify_auto_qa.py`).

## Repository Layout

```text
live2d-forge/
├── psd_pipeline/         # PSD assembly, anatomy, overlap resolution, bust & back-hair restoration
├── stage/                # Single source of truth for the interactive browser stage
│   ├── k2d/              # Stage B pure-WebGPU engine (head3d, hair inertia, keyshapes, renderer)
│   ├── modules/          # Shared math, personas, skeleton debug overlay, Stage A physics
│   └── index.html        # Main stage UI, audio lip-sync, face tracking, and live voice bridge
├── tools/                # k2d builder/packer, matting, voice generation, and Pages deploy gate
├── qa_bank/              # QA rubric and verifier mutation self-test
├── pages_dist/           # Workflow explainer page shell (pages_dist/stage/ synced at deploy time)
├── run_workflow.py       # End-to-end build / compile / verify / heal CLI
├── verify_all.py         # Unified QA entry point
└── characters.json       # Character manifest and per-character pipeline configuration
```

## Quick Start

```bash
# Install Python dependencies
pip install -r requirements.txt

# Run the local interactive stage (requires built .k2d / .p2lrt assets in stage/)
python stage/server.py 8798
# Open http://127.0.0.1:8798/

# Build layered PSD + compile Stage B .k2d bundle for a character
python run_workflow.py build --chars guofeng_qinglan --force
python tools/build_k2d_char.py guofeng_qinglan
python tools/pack_k2d.py guofeng_qinglan

# Run the 27-gate layer integrity & unified verification suite
python verify_layer_integrity.py --chars guofeng_qinglan
python verify_all.py --chars guofeng_qinglan zzz_yixuan

# Sync stage/ -> pages_dist/stage/ and deploy to Cloudflare Pages
python tools/check_stage_sync.py --sync
sh tools/fetch_stage_extras.sh
npx wrangler pages deploy pages_dist --project-name=live2d-workflow --branch=main
```

## Credits & Acknowledgments

Live2D Forge builds on and draws inspiration from the following open-source projects and research:

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (LayerDiff 3D + pseudo-depth) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with automatic extreme-pose safe envelopes, artist sclera/eyelash preservation, and anti-convergence binocular gaze |
| **[PSD2Live](https://github.com/tsunehimatoi/psd2live)** (by `tsunehimatoi`) | GPL-3.0 / Runtime MIT | Automated PSD-to-Live2D rigging compiler, Stage A `.p2lrt` WebAssembly runtime, and VTube Studio `.moc3` export |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition |
| **[Marigold](https://github.com/prs-eth/Marigold)** | Apache-2.0 | Monocular depth diffusion backbone used by See-through's depth ordering pass |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Additional tooling: `psd-tools`, `pytoshop`, `Playwright`, `OpenCV`, `SciPy`, OpenAI GPT Image, and Google Gemini / Gemini TTS. Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

## License

[MIT](LICENSE)
