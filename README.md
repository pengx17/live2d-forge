# Live2D Forge

General-purpose, single-binary **single-image-to-Live2D** compiler CLI (`live2d-forge`) and pure-WebGPU browser player: turn any static anime/illustration portrait into a layered 2K `.psd`, a compact single-file `.k2d` character bundle (~1.2–2.0 MB), and a 60 fps real-time browser avatar with true-3D skull projection, brushstroke hair-flow physics, dual-flap mouth morphs, dynamic jawline ink, eye gaze, lip-sync, and webcam face tracking.

All local tooling (PNG/JPEG/WebP/PSD codecs, computer vision, dual-backend PSD assembly, `.k2d` rigging & direct mouth morph synthesis, 34-gate pixel integrity verifier, and VLM visual critic) compiles to a single native binary in **[Pion](https://github.com/AFK-surf/pion)** with zero local Python, zero Java/PSD2Live, and zero native C dependencies.

- **Interactive Workflow Explainer (Celeste Flagship)**: https://live2d-forge.pages.dev
- **Live WebGPU Stage (Celeste Flagship)**: https://live2d-forge.pages.dev/stage/

## Pipeline Workflow

```mermaid
flowchart TD
    IN["Single Portrait (PNG / JPG)"] --> PREP["1. prep — Cutout + Normalize"]
    PREP --> VLM1{"Entry VLM Audit — Framing / Occlusion / Riggability"}
    VLM1 -- "Reject / Revise" --> IN
    VLM1 -- "Pass" --> DEC{"2. decompose — Choose Backend"}

    DEC -- "--backend seethrough (Free GPU)" --> ST["See-through Layers + Optional Guides -> Pure-Pion 2K PSD"]
    DEC -- "--backend nb3 (GPU-free API)" --> NB["NanoBanana 3 Perception + Multi-Scale <=6-Layer Split + Auto Blink -> PSD"]

    ST --> PSD["Layered 2K PSD"]
    NB --> PSD

    PSD --> BUILD["3. build — Auto-detect Backend · Hair Flow · Optional --vlm-rig -> .k2d"]
    BUILD --> K2D["Single-file avatar.k2d"]

    PSD --> VER{"4. verify — 34-Gate Integrity + VLM Visual Critic"}
    K2D --> VER

    VER -- "Fail (Pinpoint Defect)" --> DEC
    VER -- "Pass" --> OUT["Deliverable .k2d + .psd"]
```

## Install / Build

### Prebuilt Binaries (Recommended — No Toolchain Required)

Check **[GitHub Releases](https://github.com/pengx17/live2d-forge/releases)** for the standalone binary for your platform. The release workflow builds `darwin-arm64`, `linux-x86_64`, `linux-arm64` and `windows-x86_64` archives. For tags predating Windows support, follow the source build below.

```bash
# Example: macOS Apple Silicon (replace v0.1.0 / target as needed)
curl -fsSL https://github.com/pengx17/live2d-forge/releases/latest/download/live2d-forge-v0.1.0-darwin-arm64.tar.gz | tar -xz
./live2d-forge-v0.1.0-darwin-arm64/live2d-forge --help
```

### Build from Source

- **[Pion](https://github.com/AFK-surf/pion)** toolchain (`pionc`, `qbe`, `libpionrt.a` — see `toolchain.toml` for the pinned commit)
- Optional: `cwebp` on `PATH` for smaller lossy WebP textures inside `.k2d` (falls back automatically to built-in pure-Pion lossless WebP if absent)
- Optional: **Node.js 22+** for showcase site ops (`scripts/site.mjs`), headless WebGPU QA (`scripts/capture_qa.mjs`), and auxiliary tools (`tools/`)

```bash
pionc test
pionc build --release -o ./live2d-forge
./live2d-forge --help
```

### Windows 11 x64 (PowerShell)

Install Git for Windows and add a 64-bit MinGW-w64 toolchain to `PATH` (tested with LLVM-MinGW UCRT, Clang 20.1.5). To bootstrap the pinned compiler, also provide Python 3 as `python3` or `python` for upstream build timings. Run from the repository root.

```powershell
& "$env:ProgramFiles\Git\bin\bash.exe" scripts/bootstrap-windows.sh
$env:Path = "$HOME\.cache\pion-toolchain\bin;$env:Path"
pionc doctor --json
pionc test
pionc build --release -o live2d-forge.exe
.\live2d-forge.exe --help
.\live2d-forge.exe probe .\portrait.png
.\live2d-forge.exe prep .\portrait.png -o .\clean.png --vlm codex --out-json .\prep_report.json
.\live2d-forge.exe build .\avatar.psd -o .\avatar.k2d --orig .\clean.png
```

Only the compiler bootstrap uses Git Bash. With LLVM strip, the pinned Pion build can expand COFF `.bss` in the runtime archive. The helper skips the upstream size check for that tool while keeping the compiler self-rebuild check (see [Pion #684](https://github.com/AFK-surf/pion/pull/684)). Forge runs directly from PowerShell or cmd. Online backends use Windows `curl.exe` or a provider CLI such as `codex.exe` on `PATH`.

If a proxy uses a private CA, set `CURL_CA_BUNDLE` to its trusted PEM bundle. Forge passes this path to Windows curl explicitly. If Schannel reports that revocation status is unknown because the proxy provides no revocation information, you can opt in for the current PowerShell session with `$env:FORGE_SSL_REVOKE_BEST_EFFORT = "1"`. This tolerates unavailable revocation information only when a custom bundle is set. It weakens revocation checking. Chain and hostname verification remain enabled. Clear the override with `Remove-Item Env:FORGE_SSL_REVOKE_BEST_EFFORT` after testing.

For a local stage, use Node.js 22+ and Chrome or Edge with WebGPU. Set `$env:CHROME_PATH` to override browser detection. The first command downloads missing demo bundles and checks them against `stage/manifest.json`. Skip it if you already have those assets.

```powershell
node tools/fetch_stage_extras.mjs --models
node scripts/site.mjs sync
node scripts/site.mjs qa
node scripts/site.mjs serve 8798
```

QA runs headless. The preview server serves [the stage](http://127.0.0.1:8798/stage/) until Ctrl+C. The demo bundles contain player data only. Verification fixtures are excluded from Git. For `verify --self-test`, use a registered character with `psd/<id>.psd` and a build or rig manifest containing `bust_cups`. The reference-dependent mutations also need the original RGBA and the matching See-through `handwear.png` at the paths in `characters.json`. Without these, the baseline can pass while mutations go undetected.

## Choosing a Decomposition Backend

`live2d-forge` keeps **both** decomposition routes as first-class backends sharing the exact same `.k2d` compiler, physics engine, and WebGPU stage:

| Backend | Flag | Hardware / Cost | Output | Best For |
|---|---|---|---|---|
| **NanoBanana 3** | `--backend nb3` | No GPU required · `GEMINI_API_KEY` | 35–60 layers (6 perception maps + single-hop multi-scale `<=6`-layer split + 6-slot open-coat plackets + auto 1K blink guide + compressed SSE download + auto Z-order DAG) | Running anywhere without a 24 GB GPU; fine separated eyes, hair locks, coat panels, and accessories |
| **See-through** | `--backend seethrough` | Free Colab T4 / local 24 GB GPU · $0 API | ~31–37 layers (dual-scale body + 2× head decomposition + pure-Pion 6-stage assembly) | Zero API cost, fast batch builds, continuous painted back hair |

`live2d-forge build` auto-detects whether an input `.psd` came from `nb3` or `seethrough` — no manual flag needed downstream.

> **Why single-hop multi-scale crops instead of multi-hop cascading?**
> `--backend nb3` deliberately runs **perception-guided single-hop tasks** (every `<=6`-layer call takes direct crops of the original portrait + aligned `clay` & `part_seg`, from 2K full body down to ultra-zoomed 1K eyes) instead of recursively feeding Pass 1 outputs into Pass 2/3. Multi-hop image-to-image cascading washes out painterly brush texture and fine facial lineart while compounding upstream mask errors; selective 2-hop peeling is only warranted for heavily occluded under-layers (e.g. a cloak or crossed arms hiding the chest).

## Core CLI (`live2d-forge`)

`live2d-forge` is **file-first** and runs in any directory with zero repository coupling (`input -> output`):

| Command | Usage | Purpose |
|---|---|---|
| `prep` | `live2d-forge prep <img> -o <rgba.png> [--matte <png>] [--vlm auto\|off] [--out-json <path>]` | Background cutout (with light-color protection), 1024 RGBA normalization, and entry VLM artwork audit |
| `decompose` | `live2d-forge decompose <rgba.png> -o <out.psd> --backend nb3\|seethrough [--no-hair-finish] [options]` | Run NanoBanana 3 pyramid split (`--stage all\|stage0\|plan\|split\|assemble`) or assemble See-through layers into a 2K PSD |
| `build` | `live2d-forge build <in.psd> -o <out.k2d> [--orig <rgba.png>] [--vlm-rig] [--no-pack] [--quality 94] [--lossless]` | Auto-detect PSD backend, extract head/face curves, brushstroke hair-flow fields, dual-flap mouth morphs, limb/bust/accessory physics, optional VLM rig hints, and pack `.k2d` |
| `verify` | `live2d-forge verify <in.psd> [--orig <rgba.png>] [--vlm auto\|off] [--self-test] [options]` | Run 34-gate pixel/geometric integrity checks (including NB3 rest/face/mouth fidelity, `motion_imprint` & `limb_pair_separation`) + integrated VLM visual critic |
| `run` | `live2d-forge run <img> -o <out.k2d> [--backend nb3\|seethrough] [--work-dir <dir>] [--vlm auto\|off] [--vlm-rig] [--no-hair-finish]` | End-to-end `prep -> decompose -> build -> verify` in one command |
| `probe` | `live2d-forge probe <png\|jpg\|webp\|psd\|k2d>` | Fast inspection of image dimensions/alpha, PSD layer tree, or `.k2d` bundle metadata & SHA |

`build` and `run` accept `--vlm-rig` (off by default). The same reference and crop sheet used for arm calibration also request two optional layer fields. Visible head ornaments are appended when the sheet still fits within 64 crops. An absent or misaligned hints array leaves arm validation intact. Unknown values are ignored.

| Layer field | Allowed values | Playback |
|---|---|---|
| `surface` | `silver`, `wax`, `matte` | Isolated accessory layers can use neutral metal reflections or skip jewelry lighting for wax and fabric. Leave mixed materials unset. |
| `rigidity` | `rigid` | Fitted front panels retain torso and seam motion without ribbon sway. Matching pinned pieces move together when all agree. Solid ear pendulums keep the primary swing without secondary bending. |

Hints cannot specify attachments, joint coordinates or spring coefficients. Bundles without hints use the original heuristics. Review newly built bundles in motion because the visual model can misclassify a crop.

### Quick Start: NanoBanana 3 Backend (No GPU)

```bash
export GEMINI_API_KEY="your-key"

# One-shot: single portrait -> .k2d (writes intermediates to .avatar_forge/)
./live2d-forge run portrait.png -o avatar.k2d --backend nb3

# Or step-by-step (supports resuming/re-running individual NB3 stages)
./live2d-forge prep portrait.png -o clean.png --vlm auto
./live2d-forge decompose clean.png -o avatar.psd --backend nb3 --work-dir ./nb3_work
./live2d-forge build avatar.psd -o avatar.k2d --orig clean.png
./live2d-forge verify avatar.psd --orig clean.png --vlm auto
./live2d-forge probe avatar.k2d
```

NB3 generates one extra 1K closed-eye reference from the eye crop. Keep the matching `*_closed_eyes.png` and `*_open_mouth.png` files beside the PSD when moving it for a later build. A stage that declares an expression guide now fails live QA if the player cannot load it.

When the part map contains both a top and outer sleeves, the garment split reserves a sixth slot for the torso-mounted front panels of an open coat. It can be empty. Use a fresh work directory when upgrading a previous five-slot split. Check arm motion for duplicate opening edges and inspect the lining under the sleeves.

Reuse the same `--work-dir` to resume an interrupted NB3 run. Forge checks the normalized canvas against `stage0/orig_2k.png` before reusing results. Pick a new directory for a changed image. `--vlm off` disables the visual critic only. Both backends still write `audit/integrity.json` inside the run directory unless you pass `--skip-verify`. A failed integrity check returns a nonzero exit status and leaves the PSD and K2D available for inspection.

NB3 can recover missing foreground in a separate `source_underlay` bound to the upper body. Check `nb3_pack.json` for `source_underlay_px`. At 1% or more of the foreground, Forge sets `review_attachment` and prints the largest recovered region's bounding box. Inspect moving attachments even if static verification passes. Recovered props do not have independent joints.

### Offline benchmark loop

Keep `bench.json` outside the checkout. Use `node scripts/bench_loop.mjs <command> --bench-dir DIR --work-dir TMP --json` with the same private work directory throughout.\
Define `targets[id]` with a `cache` (assembled from its saved canvas) or frozen `psd` with a matching `orig` or `source` image, a lower-is-better `metric` and `max` (defaults to `copiedTrim` and 0). Paths resolve from DIR.\
Run `status`, then `eval --ring 1 --target ID`. Add `--with-public` for the models listed in `public` under `publicDir`. Set `privateTerms` for aliases beyond the target IDs.\
Two consecutive flat or worse scores stop that target. Ring 1 requires offline `verify` against the original. A green objective locks evaluation until `status --ack-pr` or checkout of an updated origin/main. PSD approval also requires full live QA. Re-evaluate older approvals that lack verification.\
For `eval --ring 2 --target GAP`, set `gaps[GAP].target`, the target's `reference` video, `flagship` from `public`, and `drive` with `fps` (30 or 60), `hz`, `drag` and `gaze`.\
Review the 10-second flagship, candidate and reference comparison locally. Run `pr-check` before pushing. Evaluation needs Pion and WebGPU Chromium, plus FFmpeg for video. After reviewing a changed judge, pass `--allow-gate-update` on the next evaluation to establish a fresh baseline.

### Quick Start: See-through Backend (Free GPU)

```bash
# 1. Prepare clean transparent RGBA (optional: run colab/run_birefnet_colab.sh for opaque backgrounds)
./live2d-forge prep portrait.png -o clean.png --vlm auto

# 2. Run See-through semantic decomposition on a Colab/local GPU (produces ./seethrough_out and ./seethrough_head)
bash colab/run_seethrough_colab.sh my_char clean.png

# 3. Assemble 2K PSD, compile .k2d, and verify (one-shot or step-by-step)
./live2d-forge run clean.png -o avatar.k2d --backend seethrough --skip-prep \
  --seethrough-dir ./seethrough_out \
  --seethrough-head-dir ./seethrough_head \
  --vlm auto
```

### Multi-Character Manifest Mode

Repositories managing multiple characters via `characters.json` can batch-build and batch-verify:

```bash
./live2d-forge build --manifest characters.json --chars oc_celeste guofeng_qinglan_nb3 --force
./live2d-forge verify --manifest characters.json --chars oc_celeste
```

## Quality Gates & VLM Visual Critic

Generative layer decomposition can fail semantically (z-order inversions, chest/neck seams, unnatural open-mouth styling) in ways pure pixel heuristics miss. Quality gating is built into the core loop in two stages:

1. **Entry Artwork Audit** (`prep --vlm auto` or `verify --vlm-art <img>`) evaluates a single illustrated character, including full-body and airborne poses. In the prep report, `art_audit.issues` lists source defects and layer checks. Minor checks such as `held_prop` and `jaw_contact` identify where to separate layers and what to test in motion. Multiple subjects, unreadable facial features, severe blur, unfinished artwork and failed cutouts block entry even if labeled minor. Passing still requires the critic's approval, no major or blocker issues, and minimum scores of 7.5 for art, 6 for pose and 7 for riggability.
2. **Post-Decomposition & Rig Audit (`verify`)**:
   - **Detail ownership during NB3 assembly**. Before clipping, compare connected regions in the part map with the original artwork and visible split layers. Preserve an attached detail on a neighboring layer only when its nominal group has little matching paint and a single connected candidate wins. Record transfers in `nb3_pack.json` under `qa.attachments`. Assembly stops if a transferred detail loses more than 2% of its original support or appears mostly duplicated on another visible layer. Ambiguous cases keep the normal clipping rules.
   - **NB3 release evidence**. Keep the generated `<id>.psd.admission.json` next to `psd/<id>.psd` when building and reviewing the model. Use `node scripts/site.mjs release-gate --char <id> --work-dir <directory-containing-plan.json>` (default `work/<id>/nb3_work`, or use the `nb3` subdirectory of a `run` workspace). The gate requires the original reviewed files, complete split or wave reviews, accepted paint for planned rear hair, and fresh motion and live reviews for the staged bundle. Use the cached `stage0/orig_2k.png` as the reference. Only SHA-256 digests of the receipt and PSD enter the bundle. Legacy models still load. Reassemble and rebuild before a new release. Offline `verify --vlm off` and `--no-hair-finish` remain available for diagnosis and cannot certify skipped stages.
   - **Packed detail audit**. Run `node scripts/site.mjs release-gate --char <id> --orig <aligned.png>` with an aligned source image. For NB3 the release sheet step also compares the decoded rest textures with that image in both directions. It writes `<id>_details.json` and a paired crop sheet when regions are found. Red boxes mark connected color or alpha discrepancies covering at least 0.01% of the canvas (minimum 12 pixels). The gate also blocks compact missing marks as small as 0.002% (minimum 12 pixels) when they cover at least half their bounding box, span at least three registration radii on both axes and show strong contrast on opaque paint across at least 80% of the discrepancy. Red regions and identical visible textures at the same placement fail the gate. Amber boxes flag other differences for review. Lip meshes and the procedural face stroke are assessed on the live pose sheets. Opaque references cannot verify missing outer silhouettes. Locating a difference alone does not identify the responsible layer.
   - **34 deterministic pixel/geometric gates** (`live2d-forge verify avatar.psd --orig clean.png`): catches flush cuts, accessory leaks, back-hair slivers, eyelash bloat, neck flares/bites, jawline skirts, bust-cup drift, NB3 rest-pose body/face/mouth local fidelity (`orig_rest_fidelity`, `face_cc45`, `mouth_cc45`), garment-hair sandwich inversions, moving-foreground under-layer contamination (`motion_imprint`), and duplicate limbs or disconnected elbows (`limb_pair_separation`).
   - **Live WebGPU & 1:1 diff-panel audits**: `scripts/capture_qa.mjs` enforces Laws 8–15, declared expression-guide loading, and sleeve-to-garment duplication (`checkSleeveGarmentDup` in `scripts/pose_qa.mjs`); `./live2d-forge diff-panel --before FILE --after FILE [--orig FILE] --out panel.png` renders 1:1 `[Orig | Before | After | Heatmap]` Top-3 worst local region panels accounting for `headRestRoll`.
   - **PSD composition VLM review** (`--vlm auto`): renders a 3-panel `Original | PSD Rest Composite | 5x Diff Heatmap` sheet and grades z-order, seams, and texture integrity.
   - **Live rig & 1:1 crop VLM audits**: `verify --vlm-rig <orig_vs_rest.png> --dynamic <stress.png> --mouth <prog.png>` and `verify --vlm-overlay <crop_dir> --char-id <id>`.
   - **Verifier self-test**: `live2d-forge verify --self-test` checks up to 16 synthetic defect mutations and the clean baseline for false positives.

### Environment Variables

| Variable | Used By | Default |
|---|---|---|
| `GEMINI_API_KEY` | `--backend nb3`, `--vlm auto\|gemini`, `tools/gen_guides.mjs` | — |
| `NB3_MODEL` | `--backend nb3` | `gemini-nano-banana-3` |
| `GEMINI_CRITIC_MODEL` | `verify --vlm gemini` / `prep --vlm gemini` | `gemini-3.5-flash` |
| `OPENAI_API_KEY` | `verify --vlm auto\|openai` / `prep --vlm auto\|openai` | — |
| `OPENAI_CRITIC_MODEL` | `verify --vlm openai` | `gpt-4o` |

When `--vlm auto` is set with no API keys, `live2d-forge` also auto-detects logged-in local multimodal CLIs (`codex`, `claude`, `agy`).

## WebGPU Stage & Embedding `.k2d`

Any `.k2d` bundle produced by `live2d-forge build` loads directly in browsers with WebGPU via `stage/k2d/k2d_stage_player.js` (<1 ms/frame JS CPU, 60 fps default cap):

```js
import { K2DStagePlayer } from "./stage/k2d/k2d_stage_player.js";

const bytes = new Uint8Array(await (await fetch("./avatar.k2d")).arrayBuffer());
const player = await K2DStagePlayer.fromBytes(document.querySelector("canvas"), bytes);
player.setParameter("ParamAngleX", 12);
player.update(1 / 60);
player.draw();
```

Useful stage URL parameters on `/stage/`:
- `?char=<id>` — select character
- `?fps=60|120|0` — frame rate cap (default `60`; `0` unlocks native display refresh)
- `?hairFlow=0|1|1.5` — toggle or scale brushstroke hair-flow elasticity
- `?acting=0` — disable narrative micro-expression idle director
- `?dynOutline=0` — disable screen-space dynamic jawline ink
- `?debug=1` — show real-time hair chains, torso spine, limbs, and pendulum overlay

> **WebGL2 / Cross-Engine Playback**: Both `.k2d` bundles (including `p2lMouth` dual-flap mouth meshes) and layered 2K `.psd` exports can also be played in WebGL2 browsers via [LivLiv Player](https://github.com/livliv-dev/player) (`@livliv-dev/player/import`, Apache-2.0) — [try the browser importer](https://livliv-dev.github.io/player/example/import.html) for lip sync, MediaPipe face tracking, and `.livliv` export.

### Painted expressions on stage

An optional `expressionGuide` in the stage manifest pairs a JSON profile with a PNG cheek layer of the same basename. Celeste's profile records five samples from left to right in model pixels for each lid and the lip line. Lid and lip offsets are relative to the neutral artwork. The closed lash line and cheek rectangle use bundle coordinates. Re-register them if the source artwork changes. The standalone K2D download stays unchanged.

Celeste maps Chinese and English clause moods to smile, curiosity, shyness and a wink. Free acting uses all five poses, including a soft sigh. The live voice tool accepts `smile`, `curious` (or `surprised`), `shy`, `wink`, `sigh` and `neutral`. Face tracking bypasses the guide. With `stepExternal`, use `expression: { mood: 'smile', speech: true }` to keep the current vowel and opening, or `expression: { weight: 0 }` for an immediate return to the original frame.

### Checking hand contact and cloth deformation

For a gesture intended to move the hand relative to fabric, run `./live2d-forge contact-response control.json repeat.json driven.json`. Record a control twice and change only the gesture in the third run. Each file contains the same model SHA256 in `model`, `"coordinateFrame":"fixed"` and a `frames` array. Each frame contains the sample time in seconds (`time`) and equal-sized `hand` and `cloth` arrays of [x,y] positions in screen pixels. Project paired material points from the initial contact patch in the same order throughout. Use a fixed view and deterministic geometry. A failed repeat invalidates the comparison.

The report locates the frame with the largest median relative displacement after subtracting the control. It reports the hand and fabric contributions at that instant. Exit 2 means only the fabric moved detectably or the response was unresolved at one-pixel precision. A detected hand response still requires visual review of direction, timing, occlusion and contact. Test gestures that keep a grip separately.

Use `./live2d-forge refit-hair current.k2d rebuilt.k2d result.k2d` to copy compatible hair geometry and texture chunks into a new bundle. The output path must be unused. The diff-panel command accepts PNG or K2D inputs (K2D texture decoding uses ffmpeg), writes optional JSON with `--out-json`, and returns status 1 for detected regressions with `--fail-on-regression`.

To check whether a constraint distorts nearby artwork, run `./live2d-forge mesh-strain layer.json control.json repeat.json driven.json` for one regular renderer grid. Capture all three clips at a constant rate, from the same initial state and with the same runtime. Repeat the control exactly. Record a fresh control for each runtime change.

* Put the model SHA256 in `model` in all four files. The layer needs `name,x,y,w,h,cols,n` (total vertices in `n`) and `alpha` (base64 of the original layer's row-major 8-bit alpha plane, one byte per pixel).
* Each clip needs `fps` and `frames`. Number each frame consecutively from zero in `i`. In each frame's `geometry.parts` array include the same layer fields except alpha and a flat `pos` array of model-space x,y pairs in grid order before camera projection.
* Inspect both `fromRest` (original artwork) and `fromControl` (same-frame idle mesh). The report gives the 95th percentile and peak absolute departure of principal stretches from 1 across frames and sampled triangles. The peak includes the source triangle center and frame index. A triangle contributes if its centroid or a midpoint between that centroid and a vertex has alpha above 190. This samples paint coverage only. Check occlusion and local distortion in the actual footage. Any flipped or collapsed triangle, including in transparent padding, triggers exit 2. Invalid controls invalidate the run.

## Showcase Site & Auxiliary Tools (Outside Core CLI)

Operations specific to this repository's demo website live cleanly outside `live2d-forge` in `scripts/` and `tools/` (zero-dependency Node 22):

```bash
# Showcase site status, local preview, headless WebGPU physics + i18n QA, sync, and Cloudflare Pages deploy
node scripts/site.mjs status
node scripts/site.mjs serve 8798
node scripts/site.mjs qa --chars oc_celeste guofeng_qinglan_nb3 obsidian_lyra otome_chenzhou
node scripts/site.mjs sync
node tools/fetch_stage_extras.mjs
node scripts/site.mjs deploy --project live2d-forge --branch main

# Optional auxiliary helpers (outside core compiler)
node tools/gen_guides.mjs --mode open-mouth --input clean.png -o open_mouth.png
node tools/gen_guides.mjs --mode back-hair --input clean.png --back-hair raw_backhair.png -o backhair_clean.png
node tools/gen_guides.mjs --mode art --desc "anime portrait..." -o portrait.png
node tools/voice/gen_voice.mjs --char-id my_char --label "My Char" --out-dir stage
```

## Repository Layout

```text
live2d-forge/
├── pion.toml             # Pion multi-package workspace manifest
├── pion.lock             # Locked AFK-surf/pion-packages dependencies
├── toolchain.toml        # Pinned Pion & Node toolchain versions
├── src/                  # Slim 6-command CLI (`main`, `prep`, `run`, `nb3_forge_plan`, `nb3_forge_asm`, `nb3_stream`, `nb3_outerwear`, `nb3_front_locks`, `nb3_contacts`, `nb3_attachment`, `nb3_waist`, `nb3_hair_finish`)
├── packages/
│   ├── host/             # Platform paths, temporary directories and child processes
│   ├── codec/            # Pure-Pion PNG, JPEG, WebP, and layered PSD reader/writer
│   ├── cv/               # Pure-Pion connected components, 2D EDT, morphology, filters, Telea inpaint, Delaunay, attachments, lip isolation
│   ├── psd_pipeline/     # 6-stage 2K studio PSD assembly, anatomy, overlaps, back-hair, bust landmarks
│   ├── k2d/              # Pure-Pion `.k2d` builders (See-through + NB3), hair-flow, visible-clump & trim preservation, dual-flap mouth morphs, `--vlm-rig` hints, packer
│   └── qa/               # 34-gate layer integrity verifier (`motion_imprint`, NB3 rest/face/mouth fidelity), 16-mutation self-test, and VLM visual critic
├── stage/                # Interactive pure-WebGPU browser player (`stage/k2d/`, `stage/modules/`, `stage/index.html`)
├── scripts/
│   ├── capture_qa.mjs    # Zero-dependency Node 22 CDP headless WebGPU Laws 8–15 & capture driver
│   ├── pose_qa.mjs       # Dynamic pose, arm ownership, face geometry, and sleeve-garment duplication checks
│   ├── detail_audit.mjs  # Packed rest-texture detail & compact high-contrast omission audit
│   ├── bench_loop.mjs    # Offline Ring 1 / Ring 2 benchmark evaluator & PR gate
│   └── site.mjs          # Showcase site ops (`sync`, `serve`, `deploy`, `status`, `qa`, `release-gate`)
├── tools/                # Optional auxiliary scripts (`gen_guides.mjs`, `voice/gen_voice.mjs`, `fetch_stage_extras.mjs`)
├── colab/                # Cloud-only PyTorch GPU scripts (See-through + BiRefNet-HR)
├── qa_bank/              # QA rubric and regression history
├── pages_dist/           # Workflow explainer page shell (`pages_dist/stage/` synced at deploy time)
└── characters.json       # Showcase character registry (`pipeline: "seethrough" | "nb3"`)
```

## Credits & Acknowledgments

Live2D Forge builds on and draws inspiration from the following open-source projects and research:

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[Pion](https://github.com/AFK-surf/pion)** | MIT | Native systems language powering the entire local CLI, codecs, CV, PSD assembly, `.k2d` builder, and 34-gate verifier |
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (`--backend seethrough`, LayerDiff 3D + pseudo-depth) |
| **[Live2D multi-key editing](https://docs.live2d.com/en/cubism-editor-manual/multi-key/), [Haru expressions](https://github.com/Live2D/CubismWebSamples/tree/develop/Samples/Resources/Haru/expressions) & [Palkaloid](https://palkaloid.com/431/set-smile-eyes/)** | Animation reference | Combining eye openness with a smiling lash arc and independent mouth shaping in the WebGPU player |
| **[@NatsuPP3 — Low side bun](https://x.com/natsupp3/status/2131013562487251008)** | Creative Reference | Direct animation & kinematics reference for our 4-node cascading S-wave hair physics rhythm (root-to-tip phase lag & 2× tip overshoot) and spherical 3D head-turn volume shift — implemented from scratch in Pion + WebGPU |
| **[Cubism Breath](https://docs.live2d.com/en/cubism-sdk-manual/breath/) & [Spine physics constraints](https://esotericsoftware.com/spine-physics-constraints)** | Idle motion | Cubism's cyclic inputs and Spine's inertia and damping inspired this implementation. Forge adds a second harmonic for short hems and shoulder-length hair, and estimates the load on each hair guide from the width it carries. |
| **[Live2D Cubism physics](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) and [KAZUYA's skirt tutorial](https://sites.google.com/cybernoids.jp/cubism2/tutorials/user_tutorials/kazuya1)** | Animation reference | Multi-stage pendulum outputs and curved skirt deformation inspired the separate middle and hem responses on each garment panel. |
| **[Live2D Cubism](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) & [Esoteric Software · Animating with Spine #8](https://esotericsoftware.com/blog/Follow-through-and-overlapping-action-Animating-with-Spine-8)** | Animation reference | Cubism's multi-stage pendulums and Spine's overlapping action inspired the delay from shoulder to hair tip and from wrist to cuff during breathing. |
| **Kavan et al. (I3D 2007 / TOG 2008), Perlin (SIGGRAPH 2002) & Thomas & Johnston (1981)** | Academic / Animation Reference | Mathematical basis for `stage/k2d/limb_physics_k2d.js`: 2D SE(2) volume-preserving rotational skinning, $C^2$ quintic smootherstep joint blending, and 3-stage cascaded proximal-to-distal overlapping action for arms, torso-masked wide sleeves, and lower-garment hems |
| **[@jenny178888 — Nijicon 7 Showcase](https://x.com/jenny178888/status/2130894303325303219)** | Creative Reference | Benchmark reference for high-emotion micro-expressions and accessory optical micro-interactions (explored in an isolated branch, held back pending higher fidelity) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with 3-MRT PBR relighting, automatic female dual-cup bust physics, automatic extreme-pose safe envelopes, brushstroke hair-flow fields, dynamic jawline ink, and anti-convergence binocular gaze |
| **NanoBanana 3, Gemini 3.8 Flash TTS & Gemini 4 Live** | API | GPU-free 6-map perception (including anatomical `bust_landmarks` mask), single-hop multi-scale `<=6`-layer semantic decomposition (`--backend nb3`), 4-channel PBR normal/material maps with `headRestRoll` inverse alignment, and bilingual Celeste voice acting / Gemini 4 Live WebSocket chat |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits (`colab/`) |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition |
| **[Marigold](https://github.com/prs-eth/Marigold)** | Apache-2.0 | Monocular depth diffusion backbone used by See-through's depth ordering pass |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

### Stage materials and print styles

Clean (`?style=off`) uses single-pass albedo-preserving optics by default (preserving painted hair, cloth, and glass hues under directional lighting and pointer-following lanterns, and distinguishing grayscale depth maps from packed metal channels). Bundles built with `--vlm-rig` can also tag isolated accessories (`silver`, `wax`, `matte`) and rigid head pins / fitted garment panels (`rigid`). Open `?optics=classic` to compare the previous lighting on the same character. Acrylic (`?style=acrylic`) uses a WebGPU compute pass to cache two scales of flat brush marks and pigment height in sprite space. Holo Foil, Cel, Watercolor, Gold Leaf and Comic use the same layer coordinates for thin-film highlights, ink contours, pigment pooling, leaf patterns and halftones. Select them with `?style=holo`, `?style=cel`, `?style=wash`, `?style=gold` or `?style=comic`. The lantern and camera change the lighting while marks follow each deformed sprite. Retired style links fall back to Clean.

Try the experimental cornea and recessed iris in Clean with `?iris=depth`. Head turns and gaze separate the surface catchlight from the deeper pupil. The lantern moves the reflection and the transmitted arc. This requires both sclera and iris layers for each eye. A painted pupil can move within the iris texture, but highlights baked into the same texture cannot move independently. Omit the parameter to use the default eyes.

Clean reflects the stage backdrop and moving lights in metal hardware. For an NB3 alias with matching normals and no separate material map, run `./live2d-forge pack-relight <work-dir>/stage0 <alias>_depth.webp` with `cwebp` installed. This optional offline step combines aligned 8-bit `depth.png` and `metalness.png` into a lossless WebP. Put it beside `<alias>_normals.webp` in `stage/relight_maps/`. Red holds depth and green holds the hardware mask. The mask follows connected bevels from bright regions and can miss small or dim details. Without a metalness source, keep the original grayscale depth. An explicit material map takes precedence.

The Greenhouse pairs Clean with afternoon light from its upper-left windows. Use `?scene=conservatory&style=off&lantern=0` for daylight alone and add `&window=0` to compare with the original lighting. The soft shadows follow the painted window rails on the back wall and lower clothing. Other environments, transparent backgrounds and print styles keep their own lighting.

The stage approximates these effects in real time. It uses the original layer colors for local relief where normal maps are unavailable. The following works informed the shading and art direction.

- [Bluepoch · Reverse: 1999](https://store.steampowered.com/app/3092660/Reverse_1999/) for portrait contrast, [American Cinematographer · The Taste of Things](https://theasc.com/article/the-taste-of-things-cinematography/) for window light and reflected fill, and the [ARRI Lighting Handbook](https://www.arri.com/resource/blob/83996/409091c612f371b0c68b41d9dcb636db/arri-lighting-handbook-english-data.pdf#page=5) for soft shadows.
- [Epic · Digital Humans](https://dev.epicgames.com/documentation/en-us/unreal-engine/digital-humans?application_version=4.27) for cornea, iris and skin.
- [Scheuermann · Ruby](https://shaderwrangler.com/publications/hairsketch/) for dual hair highlights.
- [Google · Filament](https://github.com/google/filament/blob/main/docs/Filament.md.html) for velvet and anisotropic silk.
- [Rubjo · gemrenderer](https://rubjo.github.io/gemrenderer/) for gem dispersion.
- [Ritschel · SSDO](https://diglib.eg.org/bitstream/handle/10.2312/8227/ritschel.pdf?sequence=1#page=65) for directional occlusion and color bounce.
- [Sony Pictures Imageworks](https://www.imageworks.com/our-craft/feature-animation/movies/spider-man-spider-verse) for comic dots and hatching.
- [Cleveland Museum of Art](https://www.clevelandart.org/art/1969.127) for mineral colors and gold leaf.
- [JAANUS · Seigaiha](https://www.aisf.or.jp/~jaanus/deta/s/seigaiha.htm) for overlapping waves.
- [Belcour & Barla](https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html) for thin films.
- [Motomura · GDC 2015](https://media.gdcvault.com/gdc2015/presentations/Motomura_Junya_GuiltyGearXrd.pdf) for cel shading.
- [Curtis et al.](https://grail.cs.washington.edu/wp-content/uploads/2015/08/curtis-1997-cgw.pdf) for watercolor edge pooling and granulation.
- [Bousseau et al.](https://www.npcglib.org/paper.php?entryid=741) for watercolor temporal coherence.
- [Hertzmann · Painterly Rendering](https://mrl.cs.nyu.edu/publications/painterly98/) for multiple brush scales and contours.
- [Hertzmann · Fast Paint Texture](https://www.dgp.toronto.edu/papers/ahertzmann_NPAR2002.pdf) for height fields for paint relief.
- [Alla Eddine Rakik · Stroke-Based Rendering](https://allarakik.com/stroke-rendering) for stable per-stroke samples.

### Showcase Character & Artwork Notice

The default public showcase (`live2d-forge.pages.dev` and default `/stage/` view) displays the original flagship character **Celeste** (`oc_celeste`), created for Live2D Forge with full bilingual Gemini 3.8 Flash TTS acting and Gemini 4 Live voice chat.

Additional original demo bundles (`guofeng_qinglan_nb3`, `obsidian_lyra`, `otome_chenzhou`) and historical offline regression entries remain marked `"hidden": true` in `stage/manifest.json` for automated WebGPU QA and regression benchmarking. Any third-party names and copyrights referenced in historical manifest entries or academic/artistic citations belong to their respective owners, with no affiliation or endorsement implied. If any rightsholder prefers an entry removed, please open a [GitHub Issue](https://github.com/pengx17/live2d-forge/issues) and it will be taken down promptly.

## License

[MIT](LICENSE)
