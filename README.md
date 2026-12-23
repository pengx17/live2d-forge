# Live2D Forge

Live2D Forge turns a single character illustration into a playable `K2D2` WebGPU Live2D avatar. Blueprint authoring, semantic decomposition, and blind visual review live in [`SKILL.md`](SKILL.md); deterministic image surgery, layer generation, packing, harmonic rigging, verification, and static publishing live in six atomic [Pion](https://github.com/AFK-surf/pion) CLI commands. The interactive stage (`stage/`) runs directly on native ES modules and WebGPU.

- **Interactive Workflow Explainer (Celeste Flagship)**: https://live2d-forge.pages.dev
- **Live WebGPU Stage (Celeste Flagship)**: https://live2d-forge.pages.dev/stage/

<table>
  <tr>
    <td align="center" width="33.3%">
      <img src="pages_dist/assets/c_curtain_orig.webp" alt="Single input character illustration (Celeste)" width="100%" /><br />
      <sub><b>Single Input Portrait</b><br />Original illustration (<code>Celeste</code>)</sub>
    </td>
    <td align="center" width="33.3%">
      <img src="assets/readme/hero_live_greenhouse.webp" alt="Live WebGPU stage rendered in Greenhouse daylight" width="100%" /><br />
      <sub><b>Live WebGPU Stage</b><br />Greenhouse daylight &amp; painted skin-tone preservation</sub>
    </td>
    <td align="center" width="33.3%">
      <img src="assets/readme/hero_rig_overlay.webp" alt="21-bone rig overlay with 4-node hair chains and dual-cup underwires" width="100%" /><br />
      <sub><b>21-Bone Rig + Dual-Cup Underwires</b><br />4-node S-wave hair, 3D head pivot &amp; clavicle anchor</sub>
    </td>
  </tr>
</table>

## Workflow

```mermaid
flowchart TD
    IN["Single Portrait (PNG / JPG)"] --> PREP["1. prep — Cutout & Canvas Normalization"]
    PREP --> IR["2. Freeze 6-Section layer_ir.json Blueprint (layers · refs · covers · attach · pose)"]
    IR --> GEN["3. gen + cut — Native-Alpha Passes, origOnly + cut restore & Isolated Repair"]
    GEN --> PACK["4. pack --bake-surface — Compile K2D2 (p2lMouth, form/strand Maps, Δw=0 Weights)"]
    PACK --> VER["5. verify — 7 Hard Checks (framing, geometry, contacts, privacy, structure, rig_head, pixels)"]
    VER -- "Check fail" --> IR
    VER -- "Pass" --> REV["6. site serve — 1:1 Original Compare & Zero-History Blind Review (SKILL.md)"]
    REV -- "Visual defect (1–2 rounds)" --> GEN
    REV -- "Approved" --> PUB["7. site sync / deploy — Live WebGPU Stage"]
```

Full step-by-step authoring rules, the 6-section `layer_ir.json` schema, and the zero-history blind review protocol live in [`SKILL.md`](SKILL.md).

### Blueprint Isolation & Occlusion Repair

Draw order (`layers`), generation inputs (`refs`), and skeletal attachment (`attach`) are frozen as three separate lines in `layer_ir.json` before spending `gen` calls. When an occluded backing layer such as back hair copies foreground bangs from the portrait, cutting off the portrait from `refs` and running an isolated single-image repair drops foreground imprint correlation from `0.9450` to `0.0288` (while `pack` auto-derives the soft cranial backing `後頭部`).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="pages_dist/assets/c_bh_raw.webp" alt="Back hair generated with the portrait left in refs, copying foreground bangs and face shadow" width="320" /><br />
      <sub><b>Portrait left in <code>refs</code></b><br />Copies foreground middle-part bangs &amp; face hollow (imprint corr <code>0.9450</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="pages_dist/assets/c_bh_clean.webp" alt="Back hair after isolated single-image repair with portrait omitted from refs" width="320" /><br />
      <sub><b>Isolated single-image repair</b><br />Portrait omitted from <code>refs</code> + <code>STRUCTURAL HINTS</code> (imprint corr <code>0.0288</code>)</sub>
    </td>
  </tr>
</table>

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

- **Stage runtime (`stage/`)**: native ES modules without hand-written `?v=` strings; `site sync` injects deterministic 10-hex cache-busting hashes into `pages_dist/stage/index.html` only. `stage/k2d/materials.json` is the single source of truth shared between the Pion compiler and `stage/k2d/layer_ir.js`. Running `pack --bake-surface` embeds decoded-resolution `form` and `strand` surface maps directly in `.k2d` for the 5–6 MRT WebGPU deferred relighter. Full-body `K2D2` bundles open with an upper-body primary framing and remain zoomable/pannable to full body. The interactive stage drives `stage.bustCups` on by default; the rig overlay traces both cup underwires and the clavicle anchor from the deformed mesh.
- **Skeletal dynamics (`stage/k2d/skeleton.js`)**: unified second-order implicit-Euler spring-damper solver with Kelvin-Voigt pelvis-to-chest coupling, analytical 2-bone IK, contact projection, bounded stepping, and arbitrary 2D orientation invariance (`0`, `1`, or `2` legs).
- **Capture & checks (`scripts/`)**:
  - `scripts/capture.mjs` — Node 22 CDP CLI (`serve`, `shot`, `record`, `check`; bust physics on by default, `--no-bust` strips it in memory).
  - `scripts/stage.test.mjs` — core behavior tests for bundle decoding, `runtimeIR`, solver dynamics, views, cloth, eyes, and lip-sync.

### Pure-2D Offline Surface Baking & Real-Time Relighting

No 3D mesh assets are required. `pack --bake-surface` inflates layer silhouettes into 2D `form` normal/AO maps and extracts structure-tensor hair `strand` tangent fields offline, which the WebGPU deferred pass combines with layer-order shadows and white-point-normalized skin shading.

<table>
  <tr>
    <td align="center" width="33.3%">
      <img src="pages_dist/assets/c_lt_normal.webp" alt="Offline-baked contour-inflated form normal map" width="100%" /><br />
      <sub><b>Inflated <code>form</code> Normals</b><br />Baked offline from 2D layer silhouettes</sub>
    </td>
    <td align="center" width="33.3%">
      <img src="pages_dist/assets/c_lt_clay.webp" alt="Clay-shaded preview using only baked 2D normals and AO" width="100%" /><br />
      <sub><b>2D Clay Illumination Preview</b><br />Normals + baked AO under upper-left key light</sub>
    </td>
    <td align="center" width="33.3%">
      <img src="pages_dist/assets/c_hair_flow.webp" alt="Baked structure-tensor hair tangent orientation field" width="100%" /><br />
      <sub><b>Hair-Flow <code>strand</code> Field</b><br />Structure-tensor tangents for anisotropic sheen</sub>
    </td>
  </tr>
</table>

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
| `SKILL.md` | Authoritative agent-driven decomposition workflow, `layer_ir.json` schema, and blind visual review rules. |
| `src/` | Six CLI commands (`prep`, `cut`, `gen`, `pack`, `verify`, `site`), pixel-surgery helpers (`mouth`, `patch`, `refine`), I/O, and SHA-256 digests. |
| `packages/` | Pion workspace packages (`codec`, `cv`, `host`, `k2d`, `qa`). |
| `stage/` | WebGPU runtime (`stage/k2d/`, WGSL shaders, `materials.json`), app modules (`stage/modules/`), and `manifest.json`. |
| `scripts/` | `capture.mjs`, `stage.test.mjs`, and `bootstrap-windows.sh`. |
| `tools/architecture/` | Repository hygiene, ratchet, and import-graph gate (`forge_architecture`). |
| `schema/` | Layer catalog (`layers.json`). |
| `assets/` | Reference guide plates (`assets/guides/`) and README showcase renders (`assets/readme/`). |
| `pages_dist/` | Static explainer landing page (`pages_dist/stage/` is generated by `site sync` and gitignored). |

## Credits & Acknowledgments

These projects, papers and creator tutorials informed the compiler and stage.

| Project | License | Role in Live2D Forge |
|---|---|---|
| **[Pion](https://github.com/AFK-surf/pion)** | MIT | Native systems language powering the entire local CLI, codecs, CV, `.k2d` compiler, and 7-check verifier |
| **[See-through](https://github.com/shitagaki-lab/see-through)** ([arXiv:2602.03749](https://arxiv.org/abs/2602.03749), SIGGRAPH — Jian Lin, Chengze Li, Haoyun Qin, Kwun Wang Chan, Yanghua Jin, Hanyuan Liu, Stephen Chun Wang Choy, Xueting Liu) | Apache-2.0 | Single-image anime semantic layer decomposition (earlier backend and architectural reference for LayerDiff 3D + pseudo-depth) |
| **[Baran & Popović](https://doi.org/10.1145/1276377.1276467) (SIGGRAPH 2007) & [Joshi et al.](https://doi.org/10.1145/1276377.1276466) (SIGGRAPH 2007)** | Academic Reference | Discrete harmonic coordinates ($\Delta w = 0$) for smooth, topology-independent skeletal skinning weights compiled offline in `packages/k2d/src/skeleton.pion` |
| **[Johnston · Lumo](https://doi.org/10.1145/508530.508538) (NPAR 2002)** | Academic Reference | Silhouette-inflated 2D normal generation inspiring the offline `form` normal/AO baker (`packages/k2d/src/surface.pion`) |
| **[Kass & Witkin](https://doi.org/10.1016/0734-189X(87)90043-0) (CVGIP 1987)** | Academic Reference | Structure-tensor orientation field estimation used to bake per-pixel hair-flow `strand` tangents (`packages/k2d/src/hair_flow.pion`) |
| **[Felzenszwalb & Huttenlocher](https://doi.org/10.4086/toc.2012.v008a019) (Theory of Computing 2012)** | Academic Reference | Linear-time separable Euclidean Distance Transform (`packages/cv/src/edt.pion`) powering `cut restore`, `cut underlap`, contour inflation, and jaw de-outlining |
| **[Live2D multi-key editing](https://docs.live2d.com/en/cubism-editor-manual/multi-key/), [Haru expressions](https://github.com/Live2D/CubismWebSamples/tree/develop/Samples/Resources/Haru/expressions) & [Palkaloid](https://palkaloid.com/431/set-smile-eyes/)** | Animation reference | Combining eye openness with a smiling lash arc and independent mouth shaping in the WebGPU player |
| **[cillia · Head Angle Example](https://cillia.itch.io/live2d-head-angle-workflow-example)** | Creator reference | Independent eyelid skin and eye-layer hierarchy. Forge also credits cillia’s cloth physics examples for separating clothing and accessory motion. |
| **[Live2D FaceMeshStudio (很久的开发周记)](https://github.com/henjiu0628-ui/Live2D-FaceMeshStudio)** ([BV15FULzuE5F](https://www.bilibili.com/video/BV15FULzuE5F/)) | Rigging reference | Regular facial depth grid + cervical 3D rotation pivot for wide 9-axis head turns (`Yaw ±24°–28° / Pitch +16°/−20°`) with foreshortening and zero face-mesh fold. 规则面部深度网格与虚拟脖颈 3D 旋转支点的大角度九轴转头参考。 |
| **[Talking Head Anime 4 (`@pkhungurn`)](https://github.com/pkhungurn/talking-head-anime-4-demo)** | Code MIT · Pretrained weights CC BY-NC 4.0 (Non-Commercial / Research only) | Optional offline neural teacher used by `tools/tha4/bake_neural_rig.py` to bake 3D head/body flow into compact `32×32` 2D displacement grids (`stage.neuralRig`). Main repo is MIT with zero bundled weights; `stage.neuralRig` is a teacher-agnostic 2D grid protocol. 可选离线神经教师，仅用于烘焙 `stage.neuralRig` 纯 2D 网格（主仓 MIT 零权重入库；THA4 预训练权重限非商用/研究）。 |
| **[EasyVtuberLive2D (`@yuyuyzl`)](https://github.com/yuyuyzl/EasyVtuberLive2D)** | Clean-room reference | Architectural reference for offline layered neural flow distillation (separating bare-face/body base, foreground bangs/headwear, and back-hair depth planes so live eyes, mouth, hair inertia, and ornaments stay fully editable); implemented from scratch in MIT clean-room code (`stage/k2d/neural_rig.js`, `tools/tha4/bake_neural_rig.py`). 净室独立实现的离线分层神经流蒸馏参考。 |
| **[Live2D-AutoRig (`@InariNGT-Ofiicial`)](https://github.com/InariNGT-Ofiicial/Live2D-AutoRig)** | Clean-room reference | Reference for neural-rig head/body flow distillation and mask-isolated displacement baking; implemented independently from scratch in MIT clean-room code (`stage/k2d/neural_rig.js`, `tools/tha4/bake_neural_rig.py`). 离线神经流蒸馏与掩码隔离位移网格烘焙参考（净室独立实现）。 |
| **[Sreda (@vv_sredu)](https://x.com/vv_sredu)** | Visual reference | Three layers of parallax on a spherical eye. The corneal reflection, iris and pupil move at different depths. 球面嵌套的三层眼球视差参考。 |
| **[@jettelly](https://x.com/jettelly/status/2131977414461075669)** | Shader reference | Concave-iris interior parallax and corneal refraction depth cues. 凹面虹膜内视差与角膜折射纵深参考。 |
| **[@popopo_library](https://x.com/popopo_library/status/2133012596144123997)** | Visual reference | Translucent corneal limbus Fresnel wet-rim crescent and delicate lower-lid tear meniscus over any painted iris texture. 纹理无关的假角膜缘菲涅尔水光弧与下睑细泪膜参考。 |
| **[@Apple_Teaspoon](https://x.com/Apple_Teaspoon)** | Rigging reference | Glue joins the lip edges to the surrounding skin. A five-point Deform Path guides the mouth as it opens and smiles. 参考 Glue 让唇缘与口周皮肤共用边界的做法，以及用五点 Deform Path 联动开口与微笑的技法。 |
| **[@yurancoco](https://x.com/yurancoco/status/2132141975239610373)** | Visual reference | Eye shape during a head turn, the eyelid arc at full closure, jaw motion as the mouth opens and lower lid lift during a smile. 参考侧转时的眼形、闭眼时的睑弧、张嘴时的下颌联动与微笑时下眼睑的轻微上抬。 |
| **[乾物ひもの (@himono_vtuber)](https://www.youtube.com/watch?v=QGvthdaR3aU)** | Creator tutorial | Lash compression during a blink: the lashes shorten and gather as the lid closes. |
| **[雨瀬おるこ](https://www.youtube.com/watch?v=KyGq43NexxI)** | Creator tutorial | Vowel mouth shapes and jaw movement during mouth opening. |
| **[PSD2Live](https://github.com/tsunehimatoi/psd2live)** | GPL-3.0, runtime MIT | The early prototype used its rigging and export tools. Its 21-cell mouth grid informed `p2lMouth`; Forge now compiles the meshes directly in Pion. |
| **[@NatsuPP3 — Low side bun](https://x.com/natsupp3/status/2131013562487251008)** | Creative Reference | Direct animation & kinematics reference for our 4-node cascading S-wave hair physics rhythm (root-to-tip phase lag & 2× tip overshoot) and spherical 3D head-turn volume shift — implemented from scratch in Pion + WebGPU |
| **[Cubism Breath](https://docs.live2d.com/en/cubism-sdk-manual/breath/) & [Spine physics constraints](https://esotericsoftware.com/spine-physics-constraints)** | Idle motion | Cubism's cyclic inputs and Spine's inertia and damping inspired this implementation. Forge adds a second harmonic for short hems and shoulder-length hair, and estimates the load on each hair guide from the width it carries. |
| **[Live2D Cubism physics](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) and [KAZUYA's skirt tutorial](https://sites.google.com/cybernoids.jp/cubism2/tutorials/user_tutorials/kazuya1)** | Animation reference | Multi-stage pendulum outputs and curved skirt deformation inspired the separate middle and hem responses on each garment panel. |
| **[Live2D Cubism](https://docs.live2d.com/en/cubism-editor-manual/physical-operation-setting/) & [Esoteric Software · Animating with Spine #8](https://esotericsoftware.com/blog/Follow-through-and-overlapping-action-Animating-with-Spine-8)** | Animation reference | Cubism's multi-stage pendulums and Spine's overlapping action inspired the delay from shoulder to hair tip and from wrist to cuff during breathing. |
| **[Kavan et al.](https://doi.org/10.1145/1409625.1409627) (I3D 2007 / TOG 2008), [Perlin](https://doi.org/10.1145/566654.566636) (SIGGRAPH 2002) & Thomas & Johnston (1981)** | Academic / Animation Reference | Mathematical basis for the earlier limb physics module: 2D SE(2) volume-preserving rotational skinning, $C^2$ quintic smootherstep joint blending, and 3-stage cascaded proximal-to-distal overlapping action for arms, torso-masked wide sleeves, and lower-garment hems |
| **[@jenny178888 — Nijicon 7 Showcase](https://x.com/jenny178888/status/2130894303325303219)** | Creative Reference | Benchmark reference for high-emotion micro-expressions and accessory optical micro-interactions (explored in an isolated branch, held back pending higher fidelity) |
| **[Keshin2D](https://github.com/rotejin/Keshin2D)** (by `@rotejin`) | MIT | Core inspiration and architectural reference for Stage B (`stage/k2d/`): 3D head projection, multi-strand continuous hair inertia, and keyshape eyelids — rewritten in pure WebGPU WGSL and extended with 5–6 MRT deferred G-buffer relighting (with painted-skin-tone white-point normalization), `stage.bustCups` chest physics (on by default with deformed-mesh cup underwires and clavicle anchor in the rig overlay; `--no-bust` opts out in `scripts/capture.mjs`), automatic extreme-pose safe envelopes, brushstroke hair-flow fields, dynamic jawline ink, and anti-convergence binocular gaze |
| **NanoBanana 3, Gemini 3.8 Flash TTS & Gemini 4 Live** | API | Native-transparent multi-layer PNG decomposition via `gen` (`origOnly` for face passes and isolated single-image occluded repair), paired with offline `form`/`strand` surface baking in `pack --bake-surface`, plus bilingual Celeste voice acting and Gemini 4 Live WebSocket chat |
| **[BiRefNet-HR](https://github.com/ZhengPeng7/BiRefNet)** (`ZhengPeng7/BiRefNet_HR-matting`) | MIT | Optional high-resolution alpha matting for non-transparent portraits (earlier optional alpha matting reference) |
| **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) | BSD-3-Clause | 2× face-pass super-resolution prior to facial decomposition (earlier See-through route) |
| **[Marigold](https://github.com/prs-eth/Marigold) & [Marigold-Normals v1.1](https://huggingface.co/prs-eth/marigold-normals-v1-1)** | Apache-2.0 | Offline diffusion 3D surface normal baking (`prs-eth/marigold-normals-v1-1`) for smooth pleated cloth & garment `surface.form` normal maps (zero runtime AI), and monocular depth backbone for the earlier See-through depth ordering pass. 离线平滑 3D 织物褶皱法线烘焙与早期深度排序参考。 |
| **[MediaPipe Face Landmarker](https://github.com/google-ai-edge/mediapipe)** | Apache-2.0 | Self-hosted in-browser WASM webcam face tracking (`stage/face-track.js`) |

Live2D Forge is an independent open-source project and is not affiliated with or endorsed by Live2D Inc. (no proprietary Cubism SDK components are included).

### Stage materials and print styles

Clean (`?style=off`) uses single-pass albedo-preserving optics by default (preserving painted skin, hair, cloth, and glass hues under directional lighting and pointer-following lanterns, and distinguishing grayscale depth maps from packed metal channels). Authored `layer_ir.json` bundles can also tag isolated accessories (`silver`, `wax`, `matte`) and rigid head pins / fitted garment panels (`rigid`). Open `?optics=classic` to compare the previous lighting on the same character. Acrylic (`?style=acrylic`) uses a WebGPU compute pass to cache two scales of flat brush marks and pigment height in sprite space. Holo Foil, Cel, Watercolor, Gold Leaf and Comic use the same layer coordinates for thin-film highlights, ink contours, pigment pooling, leaf patterns and halftones. Select them with `?style=holo`, `?style=cel`, `?style=wash`, `?style=gold` or `?style=comic`. The lantern and camera change the lighting while marks follow each deformed sprite. Retired style links fall back to Clean.

Each eye with separate sclera and iris layers gets depth in the base sprite pass, even with lighting off or a transparent background. A separate catchlight lags the iris during a glance and moves forward relative to the pupil on head turns. A pupil painted into the iris shares its refraction. A highlight painted into the same texture cannot move independently. Clean lighting adds a transmitted arc and lid shadow.

<p align="center">
  <img src="pages_dist/assets/c_eye_comp.webp" alt="8-layer spherical eye refraction and catchlight parallax close-up" width="680" /><br />
  <sub><b>8-Layer Spherical Eye Refraction</b> — independent sclera, iris, pupil, and lagged corneal catchlight</sub>
</p>

By default, `pack --bake-surface` embeds decoded-resolution `form` and `strand` maps directly inside `.k2d`. Clean reflects the stage backdrop and moving lights in metal hardware; optional external maps remain supported as overrides—combine aligned 8-bit `depth.png` (red) and `metalness.png` (green) into a lossless WebP and place it beside `<alias>_normals.webp` in `stage/relight_maps/`. The mask follows connected bevels from bright regions and can miss small or dim details. Without a metalness source, keep the original grayscale depth. An explicit material map takes precedence.

The Greenhouse pairs Clean with afternoon light from its upper-left windows. Use `?scene=conservatory&style=off&lantern=0` for daylight alone and add `&window=0` to compare with the original lighting. The soft shadows follow the painted window rails on the back wall and lower clothing. Other environments, transparent backgrounds and print styles keep their own lighting.

The stage approximates these effects in real time. It uses the original layer colors for local relief where normal maps are unavailable. The following works informed the shading and art direction.

- [Bluepoch · Reverse: 1999](https://store.steampowered.com/app/3092660/Reverse_1999/) for portrait contrast, [American Cinematographer · The Taste of Things](https://theasc.com/article/the-taste-of-things-cinematography/) for window light and reflected fill, and the [ARRI Lighting Handbook](https://www.arri.com/resource/blob/83996/409091c612f371b0c68b41d9dcb636db/arri-lighting-handbook-english-data.pdf#page=5) for soft shadows.
- [Epic · Digital Humans](https://dev.epicgames.com/documentation/en-us/unreal-engine/digital-humans?application_version=4.27) for cornea, iris and skin.
- [Scheuermann · Ruby](https://shaderwrangler.com/publications/hairsketch/) for dual hair highlights.
- [Google · Filament](https://github.com/google/filament/blob/main/docs/Filament.md.html) for the standard Cloth BRDF (`D_Charlie` sheen + `V_Neubelt` visibility), velvet, and anisotropic silk.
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
