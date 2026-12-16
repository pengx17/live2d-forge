---
name: live2d-forge
description: Turn a single character illustration into a playable K2D2 WebGPU Live2D bundle using agent-driven decomposition and six deterministic CLI commands.
---

# Live2D Forge Workflow

This repository keeps orchestration in this skill and locks geometry, API transport, packing, verification, and static publishing inside six deterministic `live2d-forge` commands. Do not add orchestration scripts, per-character special cases, or empirical skinning numbers.

## 1. Atomic CLI Commands

Build once from repo root with `pionc build --release --locked -o live2d-forge`.

- `live2d-forge prep <input> -o <rgba.png> [--matte <png>] [--size <px>] [--full-body] [--preview-dark <png>] [--out-json <path>]` — normalize background, canvas framing, and alignment guides (`--size` defaults to `2048` when the input exceeds `1024`, otherwise `1024`).
- `live2d-forge cut <src.png> [<mask.png>] -o <out.png> [--color-mask RRGGBB [--color-tol <n>]] [--over <png>] [--under <png>] [--subtract <png>] [--sub-dilate <r>] [--erase x,y,w,h] [--crop x,y,w,h] [--resize w,h] [--place x,y,w,h,cw,ch] [--resize-nearest] [--trim] [--box x,y,w,h] [--alpha-thresh <n>] [--split-cc <dir>] [--keep-cc i,j,...] [--min-area <n>] [--merge-gap <px>] [--defringe <r>] [--dilate <r>] [--bbox-json <path>]` — deterministic mask/rectangle crop, hex color-key mask extraction, alpha compositing (`--over` source-over, `--under` destination-over behind the core), subtraction (negative `--sub-dilate` keeps a hidden underlap margin), canvas placement (`--place`), nearest-neighbor resampling (`--resize-nearest`), connected-component splitting/filtering, haze-trimmed `--box` supersample alignment, dilation, fringe bleed cleanup, and bbox JSON. Subcommands: `cut eyes` (split R/L, complete clipped iris circle at native res, soften opaque pupil disc, separate lower-lash bleed from upper lash, extract feathered eyelid skin & closed-eye patch), `cut mouth` (extract harmonized 4-layer painted mouth `mouth_closed`, `mouth_open`, `upper_lip`, `lower_lip` + `mouth.json` from `--orig`, `--open`, `--closed`, optional `--face` and `--box`), `cut neck` (extend neck underlap behind jawline), `cut restore` (lock unoccluded interior RGB to original with smooth hidden-margin bias), `cut peel` (separate a contrasting foreground band such as a bracelet inside `--roi` via border-derived Lab distance and inpaint the occluded strip), `cut skull` (build the 100% solid `#0033CC` full-cranium + behind-face + behind-neck amodal guide over dimmed original for serial back-hair generation, with optional `--size` nearest-neighbor output), and `cut underlap` (extend opaque edge RGB of a background garment up to `--px` pixels strictly behind an adjacent foreground occluder to prevent drag-seam slits).
- `live2d-forge gen --prompt-file <txt> [--img <label>=<path> ...] --out-dir <dir> [--size 1K|2K] [--aspect 1:1] [--thinking minimal|medium|high] [--model <id>] [--concurrency N]` — minimal native-transparent multi-layer client for the Gemini Interactions API (`gemini-nano-banana-3`, `Api-Revision: 2026-05-20`, `response_format.mime_type: "image/png"`, `--thinking` defaults to `medium`). Reads `GEMINI_API_KEY` from the environment (exits `1` immediately if empty), calls `curl` with proxy environment variables preserved, resumes pending background IDs via `pending.txt`, writes `layer_00.png`, `layer_01.png`, ... and a `receipt.json` (dimensions, channel count, `hasAlpha`, `hasTransparent`, `elapsedMs`). Zero hardcoded prompts or character logic.
- `live2d-forge pack <layer_ir.json> --layers <dir> -o <out.k2d> [--bake-surface] [--force]` — compile authored PNG/WebP layers and metadata into one `K2D2` bundle (supports optional logical `w`/`h` smaller than decoded `2×`/`4×` high-resolution textures, high-res upright head rotation, facial curves, direct `p2lMouth` when both `mouth_closed` and `mouth_open` exist, hair flow fields, optional PBR surface maps baked at decoded texture resolution, and discrete harmonic `Δw = 0` skeletal weights).
- `live2d-forge pack <in.k2d> -o <out.k2d> [--ir <layer_ir.json>] [--bake-surface] [--force]` — migrate a `K2D1` bundle to `K2D2`, optionally overlaying top-level IR fields matched by layer `name`. Never overwrites inputs in place; pass `--force` to replace an existing target.
- `live2d-forge verify <bundle.k2d> [--orig <png>] [--out-json <path>]` — enforce the seven static/structural/pixel hard invariants and emit a minimal JSON receipt (`ok`, `checks`, `errors`, `warnings`, `summary`). Exits `0` on pass, `1` on failure.
- `live2d-forge site sync|serve|status|deploy [--check] [--dry-run] [--root <dir>]` — mirror `stage/` to `pages_dist/stage/` (preserving self-hosted `mediapipe/` and `vts/`), refresh `k2dHash`, and inject a deterministic 10-hex content-hashed `<script type="importmap">` plus entry `?v=` queries into `pages_dist/stage/index.html` only. `site serve` runs `node scripts/capture.mjs serve --site-dir <dir> --port <port>`. Never put `?v=` hashes in tracked `stage/index.html`.

## 2. End-to-End Pipeline

1. **Prepare**: Run `prep` on the original illustration. Inspect the normalized RGBA at 1:1 before spending image-generation calls.
2. **Decompose (agent + image generation)**:
   - Produce clean RGBA layers ordered bottom-to-top following `schema/layers.json` (plus character-specific garment, limb, or accessory parts). Keep filenames ASCII (relative PNG/WebP under `--layers`) and set unique `name` values in `layer_ir.json`.
   - Separate behind-the-head backing (`後頭部`), back hair (`後ろ髪`), neck (`首`), legs (`leg_far`, `leg_near` when present; `0`, `1`, or `2` legs are all valid — split left/right legs by connected components rather than a vertical column cut so tilted boots never slice across legs), lower garment, torso (`topwear_base`), sleeves/arms, ears, head/face (`輪郭ベース` or `顔` — keep the outer jawline/chin rim clean warm skin without a baked dark-brown outline, set `stage.faceOutlineless: true`, and pass the sampled original `stage.faceInk` when stripped; `pack` scales EDT jawline de-outlining by the actual decoded supersample scale), 4-layer painted mouth (`閉口`, `口腔`, `上唇`, `下唇` emitted by `cut mouth --face` so `build_direct_p2l_mouth` preserves painted lower-lip pigment and gloss rather than falling back to bare skin on `口P2L_1`), independent feathered nose (`鼻` at `頭/顔/鼻`, inpainted cleanly out of `輪郭ベース` so nose and mouth parallax match during yaw), eyes (`右白目`/`白目R`, `右瞳`/`瞳ベースR`, `右眉`/`眉R`, `左白目`/`白目L`, `左瞳`/`瞳ベースL`, `左眉`/`眉L`, seamlessly inpaint the occluded iris footprint inside `白目R/L` from the visible sclera wings so gaze shifts never expose a bright oval step, lashes, and `閉じ目R/L` with feathered eyelid skin from below the brow past the closed lash line for `paintedBlink: true`), front/side hair, and headwear.
   - **Serial `back_hair` dependency & mutually exclusive hair layers**: ALWAYS run `back_hair` generation *after* `face`, `ears`, `neck_chest`, `headwear`, `accessories`, and `front_hair` pass 1:1 inspection. Feed exactly three inputs: (1) original 2D artwork for palette/brushwork, (2) a peeled guide with every foreground occluder (`face + ears + neck/chest + headwear + accessories + front_hair/bangs/front hanging locks`) physically hollowed to transparent via ellipse dilation (`k = 7`, `--sub-dilate 3`), and (3) a 100% solid `#0033CC` full-cranium + behind-face + behind-neck amodal guide from `cut skull --size 1024` (zero face hole, zero internal cyan front-hair island, nearest-neighbor scaled). Never run `back_hair` in parallel directly from raw original + white clay + unpeeled semantic map. Keep `後ろ髪`, `中髪`, and `前髪` strictly mutually exclusive: subtract `前髪`'s crown/bangs from `中髪` (using negative `--sub-dilate` only for a thin hidden tuck under the root) so `中髪` never duplicates the full crown/bangs or shares an ear-side lock with `後ろ髪`, and composite optional auxiliary back-hair clumps *behind* `back_hair_core` using `--under`.
   - Generate clean inpainted backing wherever motion exposes pixels behind hair, arms, sleeves, collars, or mouth/eyes — including extending thin garment straps or ribbons severed by draping hair in a local square crop all the way under the shoulder/outerwear edge, and using `cut underlap` on flush sliding garment seams. Preserve original line art and palette.
   - Generate native transparent multi-layer RGBA PNGs strictly through `live2d-forge gen` (check `receipt.json` confirms `channels: 4` and real semi-transparency `hasAlpha: true`). Use `live2d-forge cut <src.png> --crop x,y,w,h -o <tile.png>` to slice square reference crops (`head_box`, `eyes_box`, `headwear_box`, `accessories_box`) directly from the prepared original, and keep the resulting `2×`/`4×` high-resolution layers without downsampling by setting their logical `w`/`h` in `layer_ir.json`. Use `cut <src.png> <mask.png>` only for exact mask clipping, defringing, or grayscale-max dilation (preserving soft alpha) without altering interior pixels. Never fall back to opaque RGB JPEG green-screen keying or linear alpha projection hacks, and never write out-of-repo `.py`/`.c` shadow scripts to replace core pipeline logic. Leave `輪郭ベース` alpha smooth and let `pack` apply EDT jawline de-outlining and rim smoothing when `stage.faceOutlineless: true`.
   - Set `path` on every layer to match the stage classifier (e.g. `後ろ髪`, `頭/中髪`, `頭/前髪`, `頭/耳`, `頭/耳飾`, `頭/ピン留め`, `頭/顔/輪郭`, `頭/顔/顎裏`, `頭/顔/鼻`, `頭/顔/眉毛`, `頭/顔/瞳R`, `頭/顔/瞳L`, `頭/顔/口P2L`, `上半身`, `上半身/リボン`, `上半身/上着後ろ`, `上半身/腕`, `下装`); otherwise non-head layers fall back to `bodyT`. Keep draw order `後頭部 < 後ろ髪`, `中髪 < 輪郭ベース`, `頭/耳 < 輪郭ベース`, and `輪郭ベース < 前髪`. Attach `輪郭ベース` to `首` with `mode: "hinged"` (never `"rigid"` or `"fitted"`), and split ears into separate `頭/耳` layers before `輪郭ベース` so `excludeFace` does not clip the tops of dangling `頭/耳飾`. Dangling `頭/耳飾` layers must be listed in `stage.physics` (pendulum) or `stage.rigidPins` to be drawn and animated, and any earring ghost must be painted out of `後ろ髪`.
   - For multi-strand S-wave hair sway, provide `stage.hairClumps.<name>` with `{g, shell, field: true, strands: [{g, root, width, tip, groupId}]}` where `strands` is non-empty and every strand is non-degenerate (`root != tip`; author roots near the hair crown/attachment edge so `max(root.y)` does not drag down hair lift); `pack` attaches the extracted `flow` tensor when baking, derives `後頭部` right before `後ろ髪` when listed in `stage.hairRigid` and absent from inputs, computes adjacent `hairClumps[].contact` stitch maps from upright overlap (e.g. `中髪` → `前髪`), and omits incomplete entries with bare `{flow}` or empty `strands`.
   - Inspect every solo layer at 1:1 on both dark and light neutral backgrounds before packing. Reject detached hair sparks, stray limb bleed, opaque gaps inside closed loops, and flat hard-cut holes behind moving hair.
3. **Author `layer_ir.json`**: Record semantic metadata, attachment topology, optional `limbs`/`lowerRig`, and `stage` framing (schema below). Derive materials strictly from `stage/k2d/materials.json`.
4. **Pack**: Run `pack layer_ir.json --layers <dir> -o <out.k2d> --bake-surface`.
   - `pack` computes skinning weights from pure geometry (discrete harmonic `Δw = 0` on the shared coarse grid, pure-geometry ankle/sole `pad` pin, `cross_foot` bar on planted legs, top-4 uint8 quantization summing to `255`).
   - Any pose is valid: `0`, `1`, or `2` legs, upright, tilted, lying, upside-down, crossed, or airborne (`stance: "lifted"`). Only finite coordinates and non-zero bone segment lengths are required.
5. **Verify**: Run `verify <out.k2d> --orig prepped.png --out-json verify.json` and fix root causes on failure:
   - `framing`: valid `K2D1`/`K2D2` framing, `payloadSize`, non-overlapping in-bounds blocks, `layers.slice` bijection, finite numbers.
   - `geometry`: valid meshes, `<= 4` non-negative weights summing to `255`, valid bone indices, non-zero bone lengths, valid winding (0 flipped rest triangles).
   - `contacts`: planted contact rest error `== 0`, anchor cell foot weight `== 255`, valid `attach.mode` (`rigid|hinged|fitted|free`), valid `s<idx>` `attach.parent` references, and when `surfaceVersion == 1`, `surface.strand` present iff `domain == "hair"` (`1×`), and `surface.form` dimensions match `ceil(texW/s)×ceil(texH/s)` against the decoded layer texture `(texW, texH)` (`s ∈ {1,2,4}` for `metal`/`dielectric`, `s = 4` otherwise).
   - `privacy`: zero restricted names (checked by hash, never echoed), local absolute paths, or credential prefixes (on token boundaries) across decoded header strings and receipts after stripping 64-hex digests.
   - `structure`: every decoded layer satisfies `w <= texW <= 8192`, `h <= texH <= 8192`, and proportional aspect ratio within `2%` (plus 1-px rounding slack); no dangling layer references in `hairRigid`/`hairClumps`/`physics[].layers`/`rigidPins`; face layer named `輪郭ベース` (not bare `顔`); `hairClumps[].strands` non-empty and non-degenerate (`root != tip`, no fixed upright assumption); draw order `後頭部 < 後ろ髪`, `中髪 < 輪郭ベース`, `頭/耳 < 輪郭ベース`, `輪郭ベース < 前髪`; no cross-frame `rigid`/`fitted` head attachment to a non-head parent; `attach.edges[].neighbor` resolved to valid `s<idx>` on non-legacy `K2D2` bundles; every `頭/耳飾` is pinned in `physics`/`rigidPins` and does not overlap `輪郭ベース` by `> 5%` when separate `頭/耳` layers are absent.
   - `rig_head`: `白目R`/`白目L` vertical delta `<= 1.5 px` (scaled to logical canvas coordinates); `|curves.face.cx - eyeMidX| <= 0.08 * faceW`; `eyeR.C`/`eyeL.C` present when `paintedBlink: true`; when `瞳ベースR`/`瞳ベースL` exist, records `missingEyeParts` in `summary`/`warnings` if any of `瞳孔R/L` or `ハイライト1R/L` is absent and fails if `stage.tune` or `stage.eyeTune` is omitted; rejects flat `{xa:0, xb:1, Y:[c,c]}` placeholder mouth curves when eyes or `p2lMouth` are present; `curves.mouth.Y` endpoint tilt `<= 0.15 * width` when `p2lMouth` is present.
   - `pixels`: when `faceOutlineless: true`, lower-face semi-transparent rim is not `> 40` luma darker than interior skin and the scale-normalized inner-jaw dark band (`jawInnerDarkDelta`, `p75` across decoded-resolution rows/columns inside `[1.5s, 10s]` px) stays `<= 35`; lower-face jaw contour jitter stays `<= 10%`; when `p2lMouth` and `口P2L_1` are present, lower-lip Lab contrast (`lipPigmentDelta`, `p90` ΔE of central-half opaque pixels vs feathered skirt skin) stays `>= 8.0` (catches missing `lower_lip` pigment); when `後ろ髪` is present, `後ろ髪 ∪ 後頭部` covers `>= 75%` of `輪郭ベース` plus upper neck (`backHairFaceCovPct`) with `<= 5%` interior transparent hole inside the face (`backHairFaceHolePct`); when both `中髪` and `前髪` are present, `|中髪 ∩ 前髪| / |前髪|` (`midFrontOverlapPct`) stays `<= 65%` (catches duplicated crown/bangs); reports `backHair`/`frontHair` `semi%` and `hard_255%` in `summary`; when `--orig` is supplied, fails if unoccluded solid outer hair contour pixels are blurred (`a < 180`) above `22%` or internal composite seam gaps exceed `0.05%` (`internalGapPct`).
6. **Visual Review & Publish**:
   - Serve locally via `site sync` + `site serve` (never run `site deploy` without explicit approval).
   - Compare default native upper-body framing and full-body motion against the original illustration at 1:1 (rest, head yaw/pitch/roll, blink, mouth vowels, sway/drag/lean). Check both light and dark backgrounds for seams, halos, dynamic flips, and hair/collar gaps.
   - Keep `bustCups` unset / chest physics off and omit chest cup overlay rings in character review videos.

## 3. `layer_ir.json` Schema

Top-level object (`canvas` at root, or `stage.canvas` fallback; `width`/`height` or `w`/`h`):

```json
{
  "canvas": { "width": 2048, "height": 2048 },
  "stage": {
    "name": "character_id",
    "waistY": 1100,
    "neck": { "complete": true },
    "paintedBlink": true,
    "head3dMode": "true3d",
    "cornealGloss": false,
    "hairRigid": ["後頭部"],
    "limbs": {},
    "lowerRig": {}
  },
  "layers": [
    {
      "name": "後ろ髪",
      "file": "s01_back_hair.png",
      "x": 0,
      "y": 0,
      "opacity": 1.0,
      "blend": "normal",
      "clip": false,
      "hidden": false,
      "domain": "hair",
      "kind": "default",
      "mat": [0.38, 0.0, 0.7, 0.0],
      "role": 0,
      "rigidity": 0.18,
      "weight": 0.35,
      "seamGroup": 2,
      "occluder": false,
      "attach": {
        "frame": "head",
        "mode": "free",
        "parent": "顔",
        "anchor": [0.5, 0.05],
        "occluded": false,
        "edges": []
      }
    }
  ]
}
```

Field rules:

- **Layer files & placement**: at least one of `name`/`id` (unique `name`); `file` defaults to `<id>.png` (relative PNG/WebP, no `..`); pixel offsets `x`/`y` default to `0`; integer logical `w`/`h` default to the decoded image size, or may be set smaller for `2×`/`4×` supersampled textures (`w <= texW <= 8192`, `h <= texH <= 8192`, aspect within `2%` + 1-px rounding; `form`/`strand` are baked at decoded `(texW, texH)` while curves, hair flow, and `verify --orig` sample logical `1×`). Optional passthrough: `path`, `opacity`, `blend`, `clip`, `hidden`, `bustTarget`, `dressHem`, `surface`, `curve`. IR fields may be nested under `ir` or flat on the layer object.
- **Head uprighting & curve/mouth auto-extraction**: when `stage.headRestRoll` is omitted and `face_complete`, `sclera_R`, and `sclera_L` are present with `|roll| >= 1.2°`, `pack` automatically rotates head layers (`頭/**`, `後ろ髪`, `結び髪`, `表情差分/**`) and their `hairClumps`/`physics[].frame.anchor`/`rigidPins`/`ir.attach.anchor` coordinates upright around the chin pivot via premultiplied Catmull-Rom bicubic sampling, leaving body/`首`/`skeleton`/`limbs`/`lowerRig`/`waistY`/`view` untouched, and records `stage.headRestRoll`, `stage.faceCenterUV`, and (when `鼻` is present) `stage.noseSpec`; caller-supplied `stage.faceInk` is preserved. Curve key resolves `curve → ir.sourceId → id → name`. Provide `face_complete` (`輪郭ベース`/`顔`, also emits `RL`/`RR`) or `stage.curves.face.{cx,y0,R,chinX?}`. Optional: `nose` (`鼻`), `sclera_R/L` (`白目R/L`, `右白目`/`左白目`), `iris_base_R/L` (`瞳ベースR/L`, `右瞳`/`左瞳`), `brow_R/L` (`眉R/L`, `右眉`/`左眉`), `eye_closed_R/L` (`閉じ目R/L`, `右閉じ目`/`左閉じ目` — traces the darkest lash line and emits `C` matching `U`/`L` length; `pack` clears `paintedBlink` to `false` if closed-eye curves are missing), `mouth_closed` (`閉口`), `mouth_open` (`口腔`/`mouth_cavity`), `upper_lip` (`上唇`/`lip_upper`), `lower_lip` (`下唇`/`lip_lower`). When both `mouth_closed` and `mouth_open` exist, `pack` replaces the mouth slots with `p2lMouth` tiles (`口P2L_*`) at `mouth_closed`.
- **Skeleton & pendulum inputs**: `stage.waistY` (pixels, defaults to midpoint of chin and canvas bottom); optional `limbs.arms[].{side,sh,el,wr,tip}` (`side` ±1, pixels); optional `lowerRig.legs[].{frame,hip,knee,ankle,stance,heel,toe}` (`leg_l`/`leg_r`, normalized `[0,1]`, `heel`/`toe` required when `stance: "planted"` and computed from each leg's own bottom opaque pixels). Compiled into `skeleton` and stripped from `stage`. Optional `stage.physics[]` pendulums (`{id,label,type:"pendulum",stiff,layers,pivot,frame:{surf:"ear",stand:true,anchor},gain,k,c,grav,max}`) stay on `stage` to drive dangling `頭/耳飾` accessories.
- **`domain` & `mat`**: `[roughness, metallic, sheen, subsurface]` matching `stage/k2d/materials.json` (auto-filled from `(domain, kind)` if omitted; use `dielectric` rather than `metal` for painted gold/jewelry so it stays warm gold on flat neutral backgrounds):
  - `skin`: `[0.55, 0.0, 0.0, 0.45]` | `hair`: `[0.38, 0.0, 0.7, 0.0]` | `eye`: `[0.1, 0.0, 0.0, 0.2]` | `metal`: `[0.2, 0.92, 0.0, 0.0]`
  - `dielectric`: `wax [0.76, 0.0, 0.05, 0.25]`, `default [0.12, 0.0, 0.15, 0.65]`
  - `fabric`: `satin|silk [0.3, 0.0, 0.85, 0.0]`, `pleated|twill [0.64, 0.0, 0.48, 0.0]`, `velvet [0.78, 0.0, 0.82, 0.0]`, `matte [0.8, 0.0, 0.12, 0.0]`, `default [0.88, 0.0, 0.65, 0.0]`
- **`role` (`0..4`)**: if omitted on `fabric` with `rigidity < 0.90`, `pack` maps `lower_garment`/`dressHem` → `1`, `sleeves_outer`/`outerwear_*`/`arm_*` frame → `2`, `topwear` → `3`, else `4`; otherwise `0`.
- **`fixedGroup`**: derived automatically as `seamGroup` when `seamGroup > 0` and `attach.edges` has `kind: "fixed"`; otherwise `0`.
- **`attach.parent` & `edges`**: `parent` and `edges[].neighbor` accept an exact slice ID, layer `name`, `id`/`sourceId`, or legacy alias (`face_complete`, `neck_chest_skin`); `pack` rewrites both resolved references to stable `s<idx>` slice IDs. `mode` must be one of `rigid`, `hinged`, `fitted`, `free`. Every `edges[]` item must include `neighbor` (non-empty string), `kind` (`fixed` or `sliding`), and `underlap_px` (integer `>= 0`).
- **Migration overlay (`--ir`)**: provide `{"layers": [{"name": "...", ...}]}`; matched by `name`, overriding top-level IR fields while preserving pixels and `stage` metadata.

## 4. 1:1 Self-Check Checklist

- [ ] Mandatory Solo review board inspected at 1:1 on light and dark backgrounds before shipping: all 4 hair layers side by side (`後頭部 | 後ろ髪 | 中髪 | 前髪` — solid rounded back-hair shell, zero duplicated crown/bangs or face holes), `口P2L_0..3` (preserving painted lip pigment and clean oral background), `輪郭ベース` jawline zoomed `3×` on dark background (single clean edge, zero residual inner dark stripe), `首` top edge (smooth fade, no hard V-cut on pitch-up), `2×`/`4×` eye layers, and speaking/drag peak frames; no sparks, halos, magenta fringe, stray bleed, or severed straps under moving hair; hard binary edge ratio (`alpha == 255` adjacent to `0` over all boundary pixels) stays near `0%` on face, eyes, lashes, hair, and accessories.
- [ ] `verify <out.k2d>` exits `0` (`ok: true`, `0` errors).
- [ ] Rest frame matches original illustration silhouette, face, eyes, and mouth.
- [ ] Extreme yaw/pitch/roll, half-blink (`閉じ目R/L` covers iris cleanly with `eyeR/L.C` present), dangling `頭/耳飾` (no ghost on `後ろ髪`), mouth vowels, and drag/sway show no torn seams, dynamic flips, or drifting planted feet (`heel`/`toe` directly under each leg's sole).
- [ ] `site sync --check` passes and tracked `stage/index.html` contains unversioned `./stage.css` and `./modules/stage_app.js` with zero inline `<script>`.

## 5. Privacy, Attribution, and Code Hygiene Redlines

- Never commit or publish third-party/private test assets, restricted names, local absolute paths, credentials, or `.k2d` bundles built from non-public inputs.
- Keep `creditZh` / `creditEn` in `stage/manifest.json` accurate and only publish cleared assets.
- Do not add `.py` helpers or self-explanatory narrative comments to the repository.
- Run `pionc fmt --check`, `pionc check --locked --include-tests`, `pionc check --target amd64_win`, and `pionc test` before pushing changes.
