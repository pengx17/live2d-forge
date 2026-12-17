# Live2D Forge

Live2D Forge turns a single character illustration into a playable `K2D2` WebGPU Live2D avatar. Orchestration, semantic decomposition, and visual review live in [`SKILL.md`](SKILL.md); deterministic image clipping, generation, packing, harmonic rigging, verification, and static publishing live in six atomic [Pion](https://github.com/AFK-surf/pion) CLI commands. The browser player (`stage/`) uses native ES modules and WebGPU with no bundler or Python runtime.

- **Interactive Workflow Explainer (Celeste Flagship)**: https://live2d-forge.pages.dev
- **Live WebGPU Stage (Celeste Flagship)**: https://live2d-forge.pages.dev/stage/

## Workflow

```mermaid
flowchart TD
    IN["Single Portrait (PNG / JPG)"] --> PREP["1. prep — Cutout + Normalize"]
    PREP --> DEC["2. Agent + gen — Clean RGBA Layers & layer_ir.json (SKILL.md)"]
    DEC --> CUT["Optional: cut — Exact Mask Crop / Defringe / Refine"]
    CUT --> PACK["3. pack — Compile K2D2 (Curves, p2lMouth, Surface Maps, Δw=0 Weights)"]
    DEC --> PACK
    PACK --> VER["4. verify — 7 Checks (framing, geometry, contacts, privacy, structure, rig_head, pixels)"]
    VER -- "Fail" --> DEC
    VER -- "Pass" --> SITE["5. site sync / serve / deploy — WebGPU Stage & 1:1 Review"]
```

Full step-by-step authoring rules and the `layer_ir.json` schema live in [`SKILL.md`](SKILL.md).

## Build from Source

- **Pion toolchain** pinned in `toolchain.toml` (`pion_rev`, `pion_packages_rev`)
- **Optional**: **Node.js 22+** for `scripts/stage.test.mjs` and `scripts/capture.mjs` (headless WebGPU screenshots, MP4 recording via `ffmpeg`, and local preview server)

```bash
pionc build --release --locked -o live2d-forge
./live2d-forge --help
```

## Six Atomic CLI Commands

| Command | Usage | Purpose |
|---|---|---|
| `prep` | `live2d-forge prep <input> -o <rgba.png> [--matte <png>] [--size <px>] [--full-body] [--preview-dark <png>] [--out-json <path>]` | Normalize background, canvas framing, and alignment guides. |
| `cut` | `live2d-forge cut <src.png> [<mask.png>] -o <out.png> [...]` / `cut eyes\|mouth\|restore\|peel\|underlap\|smooth\|fill\|paste ...` | Pure mask clipping, ellipse dilation, defringing, bbox JSON, and refinement subcommands (`eyes`, `mouth`, `restore`, `peel`, `underlap`, `smooth`, `fill`, `paste`). |
| `gen` | `live2d-forge gen --prompt-file <txt> [--img [<src>::][<label>=]<path> ...] --out-dir <dir> [--size 1K\|2K] [--aspect 1:1] [--thinking minimal\|medium\|high] [--model <id>] [--ir <layer_ir.json> --target <id>]` | Run native-alpha layer generation with `pending.txt` resumability, request-digest guards, `receipt.json` output, and optional `layer_ir.json` reference-whitelist validation. |
| `pack` | `live2d-forge pack <layer_ir.json> --layers <dir> -o <out.k2d> [--bake-surface] [--force]` | Compile RGBA layers and metadata into a `K2D2` bundle (also accepts `<in.k2d> [--ir <layer_ir.json>]` for `K2D1 -> K2D2` migration). |
| `verify` | `live2d-forge verify <bundle.k2d> [--orig <png>] [--ir <layer_ir.json>] [--out-json <path>]` | Run the 7 checks (`framing`, `geometry`, `contacts`, `privacy`, `structure`, `rig_head`, `pixels`) and emit a JSON receipt. |
| `site` | `live2d-forge site sync\|serve\|status\|deploy [--check] [--dry-run] [--root <dir>]` | Mirror `stage/` to `pages_dist/stage/` (preserving `mediapipe/` and `vts/`), update `k2dHash`, inject a content-hashed `<script type="importmap">`, serve locally, or deploy via Wrangler. |

## Stage, Checks & Capture

- **Stage runtime (`stage/`)**: native ES modules without hand-written `?v=` strings; `site sync` injects deterministic 10-hex cache-busting hashes into `pages_dist/stage/index.html` only. `stage/k2d/materials.json` is the single source of truth shared between the Pion compiler and `stage/k2d/layer_ir.js`. Full-body `K2D2` bundles open with an upper-body primary framing and remain zoomable/pannable to full body. The interactive `K2D2` stage supports `stage.bustCups` with debug bust-cup overlays disabled (`bustOverlay = null`), and `scripts/capture.mjs` strips `bustCups` in memory.
- **Skeletal dynamics (`stage/k2d/skeleton.js`)**: unified second-order implicit-Euler spring-damper solver with Kelvin-Voigt pelvis-to-chest coupling, analytical 2-bone IK, contact projection, bounded stepping, and arbitrary 2D orientation invariance (`0`, `1`, or `2` legs).
- **Capture & checks (`scripts/`)**:
  - `scripts/capture.mjs` — zero-dependency Node 22 CDP CLI (`serve`, `shot`, `record`, `check`; bust physics disabled by default in memory).
  - `scripts/stage.test.mjs` — core behavior tests for bundle decoding, `runtimeIR`, solver dynamics, views, cloth, eyes, and lip-sync.
- **Verification**:

```bash
pionc fmt --check
pionc check --locked --include-tests
pionc check --locked --target amd64_win
pionc run --locked -p forge_architecture -- HEAD^1
pionc test
node --test scripts/*.test.mjs
```

`tools/architecture` enforces a `<= 1,000`-line limit on tracked source files (with a shrink-only ratchet for longer existing files), a non-increasing total `code_tokens()` ratchet with per-bucket reporting across tracked production sources (`src/`, `packages/`, `stage/`, excluding `*_test.pion` and `/testdata/`), acyclic `stage/` ES module imports, zero inline JS lines in `stage/index.html` (excluding `<script type="importmap">`), the approved `extern "C"` allowlist (`tools/architecture/native.txt`), and zero leaked private paths or credentials.

## Repository Layout

| Path | Contents |
|---|---|
| `SKILL.md` | Authoritative agent-driven decomposition workflow and `layer_ir.json` schema. |
| `src/` | Six CLI commands (`prep`, `cut`, `gen`, `pack`, `verify`, `site`), I/O, digest, and voice helpers. |
| `packages/` | Pure-Pion workspace packages (`codec`, `cv`, `host`, `k2d`, `qa`). |
| `stage/` | WebGPU runtime (`stage/k2d/`, WGSL shaders, `materials.json`), app modules (`stage/modules/`), and `manifest.json`. |
| `scripts/` | `capture.mjs`, `stage.test.mjs`, and `bootstrap-windows.sh`. |
| `tools/architecture/` | Repository hygiene, ratchet, and import-graph gate (`forge_architecture`). |
| `schema/` | Layer catalog (`layers.json`). |
| `pages_dist/` | Static explainer landing page (`pages_dist/stage/` is generated by `site sync` and gitignored). |

## Credits & Acknowledgments

These projects, papers and creator tutorials informed the compiler and stage.

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[Pion](https://github.com/AFK-surf/pion)** | MIT | Native systems language powering the entire local CLI, codecs, CV, `.k2d` compiler, and 7-check verifier |
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (earlier backend and architectural reference for LayerDiff 3D + pseudo-depth) |
| **[Live2D multi-key editing](https://docs.live2d.com/en/cubism-editor-manual/multi-key/), [Haru expressions](https://github.com/Live2D/CubismWebSamples/tree/develop/Samples/Resources/Haru/expressions) & [Palkaloid](https://palkaloid.com/431/set-smile-eyes/)** | Animation reference | Combining eye openness with a smiling lash arc and independent mouth shaping in the WebGPU player |
| **[cillia · Head Angle Example](https://cillia.itch.io/live2d-head-angle-workflow-example)** | Creator reference | Independent eyelid skin and eye-layer hierarchy. Forge also credits cillia’s cloth physics examples for separating clothing and accessory motion. |
| **[Sreda (@vv_sredu)](https://x.com/vv_sredu)** | Visual reference | Three layers of parallax on a spherical eye. The corneal reflection, iris and pupil move at different depths. 球面嵌套的三层眼球视差参考。 |
| **[@Apple_Teaspoon](https://x.com/Apple_Teaspoon)** | Rigging reference | Glue joins the lip edges to the surrounding skin. A five-point Deform Path guides the mouth as it opens and smiles. 参考 Glue 让唇缘与口周皮肤共用边界的做法，以及用五点 Deform Path 联动开口与微笑的技法。 |
| **[@yurancoco](https://x.com/yurancoco/status/2132141975239610373)** | Visual reference | Eye shape during a head turn, the eyelid arc at full closure, jaw motion as the mouth opens and lower lid lift during a smile. 参考侧转时的眼形、闭眼时的睑弧、张嘴时的下颌联动与微笑时下眼睑的轻微上抬。 |
| **[乾物ひもの (@himono_vtuber)](https://www.youtube.com/watch?v=QGvthdaR3aU)** | Creator tutorial | Lash compression during a blink: the lashes shorten and gather as the lid closes. |
| **[雨瀬おるこ](https://www.youtube.com/watch?v=KyGq43NexxI)** | Creator tutorial | Vowel mouth shapes and jaw movement during mouth opening. |
| **[PSD2Live](https://github.com/tsunehimatoi/psd2live)** | GPL-3.0, runtime MIT | The early prototype used its rigging and export tools. Its 21-cell mouth grid informed `p2lMouth`. Forge now generates the meshes in Pion without a Java runtime. |
| **[@NatsuPP3 — Low side bun](https://x.com/natsupp3/status/2131013562487251008)** | Creative Reference | Direct animation & kinematics reference for our 4-node cascading S-wave hair physics rhythm (root-to-tip phase lag & 2× tip overshoot) and spherical 3D head-turn volume shift — implemented from scratch in Pion + WebGPU |
| **[Cubism Breath](https://docs.live2d.com/en/cubism-sdk-manual/breath/) & [Spine physics constraints](https://esotericsoftware.com/spine-physics-constraints)** | Idle motion | Cubism's cyclic inputs and Spine's inertia and damping inspired this implementation. Forge adds a second harmonic for short hems and shoulder-length hair, and estimates the load on each hair guide from the width it carries. |
| **[Live2D Cubism physics](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) and [KAZUYA's skirt tutorial](https://sites.google.com/cybernoids.jp/cubism2/tutorials/user_tutorials/kazuya1)** | Animation reference | Multi-stage pendulum outputs and curved skirt deformation inspired the separate middle and hem responses on each garment panel. |
| **[Live2D Cubism](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) & [Esoteric Software · Animating with Spine #8](https://esotericsoftware.com/blog/Follow-through-and-overlapping-action-Animating-with-Spine-8)** | Animation reference | Cubism's multi-stage pendulums and Spine's overlapping action inspired the delay from shoulder to hair tip and from wrist to cuff during breathing. |
| **[Kavan et al.](https://doi.org/10.1145/1409625.1409627) (I3D 2007 / TOG 2008), [Perlin](https://doi.org/10.1145/566654.566636) (SIGGRAPH 2002) & Thomas & Johnston (1981)** | Academic / Animation Reference | Mathematical basis for the earlier limb physics module: 2D SE(2) volume-preserving rotational skinning, $C^2$ quintic smootherstep joint blending, and 3-stage cascaded proximal-to-distal overlapping action for arms, torso-masked wide sleeves, and lower-garment hems |
| **[@jenny178888 — Nijicon 7 Showcase](https://x.com/jenny178888/status/2130894303325303219)** | Creative Reference | Benchmark reference for high-emotion micro-expressions and accessory optical micro-interactions (explored in an isolated branch, held back pending higher fidelity) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with 3-MRT PBR relighting, optional `stage.bustCups` chest physics (debug rings disabled, stripped in `scripts/capture.mjs`), automatic extreme-pose safe envelopes, brushstroke hair-flow fields, dynamic jawline ink, and anti-convergence binocular gaze |
| **NanoBanana 3, Gemini 3.8 Flash TTS & Gemini 4 Live** | API | native-transparent multi-layer PNG decomposition via `gen` (`origOnly` for face passes; earlier 6-map perception archive), 4-channel PBR normal/material maps with `headRestRoll` inverse alignment, and bilingual Celeste voice acting / Gemini 4 Live WebSocket chat |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits (earlier optional alpha matting reference) |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition (earlier See-through route) |
| **[Marigold](https://github.com/prs-eth/Marigold)** | Apache-2.0 | Monocular depth diffusion backbone used by See-through's depth ordering pass (earlier See-through route) |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

### Stage materials and print styles

Clean (`?style=off`) uses single-pass albedo-preserving optics by default (preserving painted hair, cloth, and glass hues under directional lighting and pointer-following lanterns, and distinguishing grayscale depth maps from packed metal channels). Authored `layer_ir.json` bundles can also tag isolated accessories (`silver`, `wax`, `matte`) and rigid head pins / fitted garment panels (`rigid`). Open `?optics=classic` to compare the previous lighting on the same character. Acrylic (`?style=acrylic`) uses a WebGPU compute pass to cache two scales of flat brush marks and pigment height in sprite space. Holo Foil, Cel, Watercolor, Gold Leaf and Comic use the same layer coordinates for thin-film highlights, ink contours, pigment pooling, leaf patterns and halftones. Select them with `?style=holo`, `?style=cel`, `?style=wash`, `?style=gold` or `?style=comic`. The lantern and camera change the lighting while marks follow each deformed sprite. Retired style links fall back to Clean.

Each eye with separate sclera and iris layers gets depth in the base sprite pass, even with lighting off or a transparent background. A separate catchlight lags the iris during a glance and moves forward relative to the pupil on head turns. A pupil painted into the iris shares its refraction. A highlight painted into the same texture cannot move independently. Clean lighting adds a transmitted arc and lid shadow.

Clean reflects the stage backdrop and moving lights in metal hardware. For an NB3 alias with matching normals and no separate material map, combine aligned 8-bit `depth.png` (red) and `metalness.png` (green) into a lossless WebP and place it beside `<alias>_normals.webp` in `stage/relight_maps/`. The mask follows connected bevels from bright regions and can miss small or dim details. Without a metalness source, keep the original grayscale depth. An explicit material map takes precedence.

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

The stage manifest contains a single character, `oc_celeste`. Any third-party names and copyrights referenced in historical manifest entries or academic/artistic citations belong to their respective owners, with no affiliation or endorsement implied. If any rightsholder prefers an entry removed, please open a [GitHub Issue](https://github.com/pengx17/live2d-forge/issues) and it will be taken down promptly.

## License

[MIT](LICENSE)
