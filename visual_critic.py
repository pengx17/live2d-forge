#!/usr/bin/env python3
"""
Automated Multimodal VLM Visual Critic for Route B Live2D Pipeline (`route_b/visual_critic.py`).

Two strict visual gates (zero rubber-stamping):
  1. `audit-art` : Pre-flight quality & Live2D riggability gate on raw/RGBA input artwork BEFORE cloud GPU spend.
  2. `audit-rig` : Stage D live dynamic-motion + half-open-speech visual critic with machine-readable `auto_action`s.

Backends (`--provider auto|codex|gemini|openai`): defaults to logged-in `codex exec --output-schema` when no API key is set.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from psd_pipeline.art_rules import audit_checklist  # noqa: E402

ART_AUDIT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "pass",
        "art_quality_score",
        "pose_naturalness_score",
        "riggability_score",
        "recommended_mouth_mood",
        "issues",
        "summary",
    ],
    "properties": {
        "pass": {"type": "boolean"},
        "art_quality_score": {"type": "number", "minimum": 1, "maximum": 10},
        "pose_naturalness_score": {"type": "number", "minimum": 1, "maximum": 10},
        "riggability_score": {"type": "number", "minimum": 1, "maximum": 10},
        "recommended_mouth_mood": {"type": "string", "enum": ["stoic", "warm", "cheerful"]},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["severity", "category", "description"],
                "properties": {
                    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
                    "category": {
                        "type": "string",
                        "enum": ["art_quality", "stiff_pose", "occlusion", "cutout_halo", "framing", "anatomy"],
                    },
                    "description": {"type": "string"},
                },
            },
        },
        "summary": {"type": "string"},
    },
}

RIG_AUDIT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pass", "overall_score", "scores", "defects", "summary"],
    "properties": {
        "pass": {"type": "boolean"},
        "overall_score": {"type": "number", "minimum": 1, "maximum": 10},
        "scores": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "silhouette_fidelity",
                "hair_motion",
                "cape_and_limbs",
                "mouth_progression",
                "face_and_eyes",
            ],
            "properties": {
                "silhouette_fidelity": {"type": "number", "minimum": 1, "maximum": 10},
                "hair_motion": {"type": "number", "minimum": 1, "maximum": 10},
                "cape_and_limbs": {"type": "number", "minimum": 1, "maximum": 10},
                "mouth_progression": {"type": "number", "minimum": 1, "maximum": 10},
                "face_and_eyes": {"type": "number", "minimum": 1, "maximum": 10},
            },
        },
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["area", "severity", "panel", "description", "auto_action"],
                "properties": {
                    "area": {
                        "type": "string",
                        "enum": ["mouth", "hair", "cape", "limbs", "face", "silhouette"],
                    },
                    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
                    "panel": {"type": "string"},
                    "description": {"type": "string"},
                    "auto_action": {
                        "type": "string",
                        "enum": [
                            "regen_open_mouth",
                            "regen_back_hair",
                            "regen_back_cape",
                            "rebuild",
                            "reject_art",
                            "none",
                        ],
                    },
                },
            },
        },
        "summary": {"type": "string"},
    },
}


def resolve_provider(provider: str) -> str:
    if provider != "auto":
        return provider
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if shutil.which("codex"):
        return "codex"
    if shutil.which("claude"):
        return "claude"
    if shutil.which("agy"):
        return "agy"
    raise RuntimeError("No multimodal critic provider available (need GEMINI_API_KEY, OPENAI_API_KEY, or logged-in `codex`/`claude`/`agy` CLI).")


def _prepare_vlm_images(image_paths: List[Path], td_p: Path, max_side: int = 1280) -> List[Path]:
    from PIL import Image

    out: List[Path] = []
    for idx, img in enumerate(image_paths):
        img_p = img.resolve()
        if img_p.stat().st_size > 420_000:
            im = Image.open(img_p).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            jpg_p = td_p / f"img_{idx}.jpg"
            im.save(jpg_p, format="JPEG", quality=93)
            img_p = jpg_p
        out.append(img_p)
    return out


def _call_codex_json(prompt: str, image_paths: List[Path], schema: Dict[str, Any], effort: str = "medium") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rb_vlm_") as td:
        td_p = Path(td)
        schema_p = td_p / "schema.json"
        out_p = td_p / "out.json"
        schema_p.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        eff = (effort or os.environ.get("CODEX_REASONING_EFFORT", "medium")).strip() or "medium"
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            f"model_reasoning_effort={eff}",
            "--output-schema",
            str(schema_p),
            "-o",
            str(out_p),
        ]
        model = os.environ.get("CODEX_CRITIC_MODEL")
        if model:
            cmd.extend(["-m", model])
        for img_p in _prepare_vlm_images(image_paths, td_p, max_side=1280):
            cmd.extend(["-i", str(img_p)])
        cmd.append("-")
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=480)
        if proc.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"codex critic failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        raw = out_p.read_text("utf-8").strip()
        return json.loads(raw)


def _extract_cli_json(stdout: str) -> Dict[str, Any]:
    data = json.loads(stdout.strip())
    if isinstance(data, dict):
        if isinstance(data.get("structured_output"), dict):
            return data["structured_output"]
        if isinstance(data.get("result"), str):
            txt = data["result"].strip()
            if txt.startswith("```"):
                txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(txt)
    return data


def _call_claude_json(prompt: str, image_paths: List[Path], schema: Dict[str, Any], effort: str = "high") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rb_vlm_cl_") as td:
        td_p = Path(td)
        imgs = _prepare_vlm_images(image_paths, td_p, max_side=1280)
        model = os.environ.get("CLAUDE_CRITIC_MODEL", "claude-opus-5-5").strip() or "claude-opus-5-5"
        eff = (effort or os.environ.get("CLAUDE_REASONING_EFFORT", "high")).strip() or "high"
        if eff == "xhigh":
            eff = "max"
        img_list = "\n".join(f"- Image {i + 1}: {p}" for i, p in enumerate(imgs))
        full_prompt = f"Read each image file below directly using your vision capability before answering:\n{img_list}\n\n{prompt}"
        cmd = [
            "claude",
            "-p",
            "--model",
            model,
            "--effort",
            eff,
            "--no-session-persistence",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema),
            "--allowedTools",
            "Read",
            "--add-dir",
            str(td_p),
            "--",
            full_prompt,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"claude critic failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        return _extract_cli_json(proc.stdout)


def _call_agy_json(prompt: str, image_paths: List[Path], schema: Dict[str, Any], effort: str = "high") -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rb_vlm_agy_") as td:
        td_p = Path(td)
        imgs = _prepare_vlm_images(image_paths, td_p, max_side=1280)
        model = os.environ.get("AGY_CRITIC_MODEL", "gemini-4-neon").strip() or "gemini-4-neon"
        eff = (effort or os.environ.get("AGY_REASONING_EFFORT", "high")).strip() or "high"
        img_list = "\n".join(f"- Image {i + 1}: {p}" for i, p in enumerate(imgs))
        full_prompt = f"Read each image file below directly using your read_file vision tool before answering:\n{img_list}\n\n{prompt}"
        cmd = [
            "agy",
            "-p",
            "--model",
            model,
            "--effort",
            eff,
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema),
            full_prompt,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"agy critic failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        return _extract_cli_json(proc.stdout)


def _call_gemini_json(prompt: str, image_paths: List[Path], schema: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.environ["GEMINI_API_KEY"].strip()
    model = os.environ.get("GEMINI_CRITIC_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: List[dict] = [{"text": prompt}]
    for img in image_paths:
        mime = "image/jpeg" if img.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(img.read_bytes()).decode("ascii")}})
    body = json.dumps({
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
            "temperature": 0.1,
        },
    }).encode("utf-8")
    if os.environ.get("CURL_CA_BUNDLE") or os.environ.get("HTTPS_PROXY"):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tf.write(body)
            tmp_req = tf.name
        try:
            proc = subprocess.run(
                ["curl", "-sS", "--max-time", "180", "-X", "POST", url, "-H", "Content-Type: application/json", "-H", f"x-goog-api-key: {api_key}", "--data-binary", f"@{tmp_req}"],
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
        finally:
            try:
                os.unlink(tmp_req)
            except OSError:
                pass
    else:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    txt = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(txt)


def _call_openai_json(prompt: str, image_paths: List[Path], schema: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.environ["OPENAI_API_KEY"].strip()
    model = os.environ.get("OPENAI_CRITIC_MODEL", "gpt-4o")
    content: List[dict] = [{"type": "text", "text": prompt}]
    for img in image_paths:
        mime = "image/jpeg" if img.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}})
    body = json.dumps({
        "model": model,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": content}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "audit_result", "strict": True, "schema": schema},
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return json.loads(data["choices"][0]["message"]["content"])


def _run_vlm(provider: str, prompt: str, images: List[Path], schema: Dict[str, Any], effort: str = "medium") -> Dict[str, Any]:
    p = resolve_provider(provider)
    if p == "codex":
        return _call_codex_json(prompt, images, schema, effort=effort)
    if p == "claude":
        return _call_claude_json(prompt, images, schema, effort=effort)
    if p == "agy":
        return _call_agy_json(prompt, images, schema, effort=effort)
    if p == "gemini":
        return _call_gemini_json(prompt, images, schema)
    if p == "openai":
        return _call_openai_json(prompt, images, schema)
    raise ValueError(f"Unsupported provider: {p}")


def audit_input_artwork(image_path: Path, provider: str = "auto", effort: str = "medium") -> Dict[str, Any]:
    prompt = (
        "You are an uncompromising AAA Game Character Art Director & Senior Live2D Rigging Supervisor "
        "(Reverse: 1999 / Zenless Zone Zero / Arknights standard). Do NOT run any tools or commands; inspect the attached "
        "character portrait image directly and return ONLY valid JSON matching the schema.\n\n"
        "Evaluate whether this portrait is high enough quality AND structurally suited for a flagship one-shot Live2D rig:\n"
        "1. `art_quality_score` (1-10): Judge lighting depth, material differentiation (fabric/metal/leather/hair sheen), "
        "lineart refinement, facial appeal, and silhouette craft. Generic flat AI anime sheets with plastic flat shading "
        "or cheap repetitive costume blocks score <= 6.5. AAA gacha/studio character art scores 8-10.\n"
        "2. `pose_naturalness_score` (1-10): Note that Live2D characters stand facing front/3/4 cleanly — a composed, "
        "dignified frontal stance with asymmetric costume/hair/hand detail scores 6.5-8, and a graceful relaxed asymmetric "
        "stance (e.g. hand on hip, gentle contrapposto, soft head tilt) scores 8-10. Rigid 'paper-doll' A-poses with BOTH "
        "arms stiffly splayed outward symmetrically and matching spread fingers score <= 5.\n"
        "3. `riggability_score` (1-10): Check that both eyes and the closed mouth are fully unobstructed (no hand/collar/prop "
        "blocking face), framing is clean upper-body or 3/4 portrait with headroom, edges have zero enclosed white pockets, "
        "and avoid triple-stacked hair+arm+cape tangles at the elbows that break single-pass layer separation. "
        "Also check each of these known limits of our pipeline; any one clearly violated is a `major` issue:\n"
        + audit_checklist() + "\n"
        "4. `recommended_mouth_mood`: Pick `stoic` (cool/composed/dignified/serious), `warm` (graceful subtle smile/poised), "
        "or `cheerful` (bright lively/chibi smile).\n"
        "5. Set `pass=true` ONLY if `art_quality_score >= 7.5`, `pose_naturalness_score >= 6.0`, `riggability_score >= 7.0`, "
        "and there are zero `blocker`/`major` issues."
    )
    res = _run_vlm(provider, prompt, [image_path], ART_AUDIT_SCHEMA, effort=effort)
    has_bad = any(i["severity"] in ("blocker", "major") for i in res.get("issues") or [])
    strict_pass = (
        bool(res.get("pass"))
        and float(res.get("art_quality_score", 0)) >= 7.5
        and float(res.get("pose_naturalness_score", 0)) >= 6.0
        and float(res.get("riggability_score", 0)) >= 7.0
        and not has_bad
    )
    res["strict_pass"] = strict_pass
    return res


def audit_live_rig(
    char_id: str,
    orig_vs_rest_img: Path,
    dynamic_stress_img: Path,
    mouth_progression_img: Path,
    provider: str = "auto",
    extreme_joints_img: Path | None = None,
    effort: str = "medium",
) -> Dict[str, Any]:
    imgs = [orig_vs_rest_img, dynamic_stress_img, mouth_progression_img]
    extra_desc = ""
    if extreme_joints_img is not None and extreme_joints_img.exists():
        imgs.append(extreme_joints_img)
        extra_desc = (
            "4. `extreme_joints`: 4 tight 1:1 stress crops — [Head Roll Z=-25deg (head/neck/collar), "
            "Head Roll Z=+25deg (head/neck/collar), Closed Eyes Blink+Smile (eyelashes 1:1), "
            "Look Up Y=+25deg + Gaze (face/neck 1:1)].\n"
        )
    prompt = (
        f"You are an unforgiving AAA Live2D Art Director & QA Lead inspecting character `{char_id}` BEFORE release. "
        f"Do NOT run any shell commands or tools — inspect the {len(imgs)} attached high-resolution audit sheets directly and return "
        "ONLY strict JSON matching the schema.\n\n"
        "Attached images:\n"
        "1. `orig_vs_rest`: Left = Original Artwork, Right = Live WebGPU Rest Render (same framing).\n"
        "2. `dynamic_stress`: 6 panels of the LIVE WebGPU character under motion — [Rest Full, Head Turn Left -16deg, "
        "Head Turn Right +16deg, Fast Drag Hair/Limb Whip, Upper-Body Hair/Collar/Neck 1:1 Crop (Turned), "
        "Lower Cape/Arm/Skirt Seam 1:1 Crop (Swayed)].\n"
        "3. `mouth_progression`: 6 tight 1:1 face crops across speech onset [Closed 0.00, Onset 0.14, Half 0.28, "
        "Mid 0.48, Open A 0.78, Smile I/E].\n"
        + extra_desc
        + "\nCHECK RIGOROUSLY FOR THESE EXACT FAILURE MODES (do NOT rubber-stamp — flag any visible flaw!):\n"
        "- **Silhouette & Rest Fidelity (`orig_vs_rest`)**: Missing capes/ribbons/hair tips, pale chin rectangle box, "
        "alpha cutouts, muddy color drift, or dark halos around contours.\n"
        "- **Hair Separation & Motion (`dynamic_stress` panels 2-5)**: Front side-locks glued to torso/collar and tearing away "
        "from temples during head turn; FOREIGN-color garment stripes bleeding inside back hair (e.g. white cloth inside red/dark hair — "
        "note: normal hair-colored strands/tips of a white/silver-haired character swaying behind arms or waist are expected Live2D physics, "
        "NOT bleed unless they have harsh rectangular cutout edges or foreign garment color!); blurry gray fog/slime behind neck/shoulders; "
        "floating severed hair fragments.\n"
        "- **Cape / Coat / Limbs (`dynamic_stress` panels 1-4 & 6)**: Jagged sawtooth notches where outer hair/elbows meet a "
        "rear cape; detached boxy sleeves tearing away from vest/shoulders when arms sway; harsh dark cutout fringes.\n"
        "- **Head Angles, Neck Pivot, Eyelashes & Seams (`dynamic_stress` + `extreme_joints`)**: Far eye pushed behind bangs or crushed "
        "against the cheek contour on 3/4-turned characters; broken S-curve head-on-neck roll where the chin shifts opposite to the neck "
        "or a sharp neck spike protrudes outside the tilted jaw at Z=±25deg; blurry, pixelated, or pinkish-red eyeshadow-smeared closed "
        "eyelashes during blink/smile; hair crown stretched into a pointy cone on upward pitch; eyebrows collapsing onto eyelashes; "
        "neck separating from jawline or ears detaching from temples.\n"
        "- **Mouth Onset & Speech (`mouth_progression`)**: Double-mouth ghosting / stacked banana-lines at 0.14 or 0.28; "
        "sudden pinch into a narrow tall shouting D-hole; pale/discolored square box on chin; misaligned lip seam or blurry "
        "3D plastic lips on a 2D cel face.\n\n"
        "Severity rules:\n"
        "- `blocker`: Clearly broken visual artifact (double mouth, missing garment, severed hair lock, huge jagged cutout, chin box, neck spike, broken neck-chin shear).\n"
        "- `major`: Noticeable polish defect an attentive viewer spots immediately in motion or 1:1 crop (cape notch/step, "
        "foreign color bleed in hair, blurry/pinkish smeared closed eyelashes, unnatural narrow/weird mouth shape, stiff detached sleeve gap).\n"
        "- `minor`: Subtle micro-imperfection only visible on extreme zoom.\n\n"
        "Map each defect to the best `auto_action` (`regen_open_mouth`, `regen_back_hair`, `regen_back_cape`, `rebuild`, "
        "`reject_art`, or `none`). Set `pass=true` ONLY if `overall_score >= 7.5`, every sub-score >= 7, and ZERO `blocker` or `major` defects exist."
    )
    res = _run_vlm(provider, prompt, imgs, RIG_AUDIT_SCHEMA, effort=effort)
    scores = res.get("scores") or {}
    min_sub = min((float(v) for v in scores.values()), default=0.0)
    has_bad = any(d["severity"] in ("blocker", "major") for d in res.get("defects") or [])
    strict_pass = bool(res.get("pass")) and float(res.get("overall_score", 0)) >= 7.5 and min_sub >= 7.0 and not has_bad
    res["strict_pass"] = strict_pass
    return res


OVERLAY_AUDIT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["pass", "claims", "new_verifier_misses", "summary"],
    "properties": {
        "pass": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["rule_id", "crop_id", "verdict", "evidence"],
                "properties": {
                    "rule_id": {"type": "string"},
                    "crop_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["pass", "fail", "na"]},
                    "evidence": {"type": "string"},
                },
            },
        },
        "new_verifier_misses": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["crop_id", "severity", "description", "suggested_gate"],
                "properties": {
                    "crop_id": {"type": "string"},
                    "severity": {"type": "string", "enum": ["blocker", "major", "minor"]},
                    "description": {"type": "string"},
                    "suggested_gate": {"type": "string"},
                },
            },
        },
        "summary": {"type": "string"},
    },
}


def audit_localized_overlay(
    char_id: str,
    crop_paths: Dict[str, Path],
    rubric_path: Path,
    misses_path: Path,
    provider: str = "auto",
    effort: str = "medium",
) -> Dict[str, Any]:
    """VQS + EvalGen localized 1:1 atomic visual audit (overlay + clean ORIG-vs-RENDER + multi-angle)."""
    rubric = json.loads(rubric_path.read_text("utf-8"))
    imgs: List[Path] = []
    rubric_lines: List[str] = []
    idx = 1
    for crop in rubric.get("crops") or []:
        cid_crop = crop["id"]
        p = crop_paths.get(cid_crop)
        if not p or not p.exists():
            continue
        imgs.append(p)
        rubric_lines.append(f"Image {idx} (`{cid_crop}` — {crop['label']}):")
        for rule in crop.get("rules") or []:
            rubric_lines.append(f"  - [{rule['id']}] {rule['claim']}")
        idx += 1
    if not imgs:
        raise RuntimeError("No localized 1:1 overlay crops found for audit-overlay.")

    prompt = (
        f"You are a ruthless Live2D rigging & layer-integrity inspector auditing `{char_id}` via 1:1 zoomed crops "
        "(skeleton+bust overlay crops plus clean un-overlaid `arm_swing_armpit`, side-by-side `orig_vs_render_torso` & "
        "`orig_vs_render_hair` [LEFT = Original Artwork, RIGHT = Live WebGPU Render], and 6-panel `multi_angle_extremes`).\n"
        "Avoid global-image informativeness bias: inspect ONLY the actual pixels in each 1:1 crop and verify EVERY atomic claim below.\n\n"
        + "\n".join(rubric_lines)
        + "\n\nRules:\n"
        "- Grade EVERY listed `rule_id` strictly (`pass`, `fail`, or `na` e.g. bust rules on male characters with no bust circles).\n"
        "- Look EXTRA closely at:\n"
        "  1) `orig_vs_render_torso` & `orig_vs_render_hair`: compare LEFT (original) vs RIGHT (live render) pixel-by-pixel for smeared shoulders/emblems, jagged eroded armhole/bust outlines, punched black holes in bright hair, dark specks on light/silver hair tips, or horizontal cuts across shoulder locks.\n"
        "  2) `multi_angle_extremes` & `arm_swing_armpit`: check ALL 6 extreme poses for ANY double-skin armpit meat-flap, detached peach/white polygon poking across the chest/bust, curved dotted shoulder seam, broken neck-chin shear, or dirty open mouth.\n"
        "  3) Overlay crops: check that BOTH bust circle centers sit directly on the painted breast mounds on opposite sides of the sternum (NEVER on tie/buttons or outer blazer/armhole), and red hair bones follow opaque hair without slashing wide empty air.\n"
        "- Do NOT report minor antialiasing differences or normal live hair-strand sway as defects; flag ONLY real visible artifacts.\n"
        "- If you spot ANY real defect, mark the matching rule `fail` AND add it to `new_verifier_misses` with a concrete `suggested_gate`.\n"
        "- Set `pass=true` ONLY if ZERO rules are `fail` and ZERO `blocker`/`major` misses exist."
    )
    res = _run_vlm(provider, prompt, imgs, OVERLAY_AUDIT_SCHEMA, effort=effort)
    has_fail = any(c["verdict"] == "fail" for c in (res.get("claims") or []))
    has_bad = any(m["severity"] in ("blocker", "major") for m in (res.get("new_verifier_misses") or []))
    res["strict_pass"] = bool(res.get("pass")) and not has_fail and not has_bad

    # Self-evolving feedback loop: log any newly discovered visual miss to `qa_bank/misses.jsonl`
    # and increment hit counters on `qa_bank/qa_rubric.json`.
    from datetime import datetime, timezone

    failed_ids = {c["rule_id"] for c in (res.get("claims") or []) if c["verdict"] == "fail"}
    if failed_ids:
        for crop in rubric.get("crops") or []:
            for rule in crop.get("rules") or []:
                if rule["id"] in failed_ids:
                    rule["hits"] = int(rule.get("hits", 0)) + 1
        rubric["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rubric_path.write_text(json.dumps(rubric, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    misses = [m for m in (res.get("new_verifier_misses") or []) if m["severity"] in ("blocker", "major")]
    if misses:
        misses_path.parent.mkdir(parents=True, exist_ok=True)
        with misses_path.open("a", encoding="utf-8") as fh:
            for m in misses:
                rec = {
                    "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "char": char_id,
                    "source": "vlm_overlay_critic",
                    "area": m["crop_id"],
                    "defect": m["description"],
                    "suggested_gate": m["suggested_gate"],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Route B Multimodal Visual Critic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    providers = ["auto", "codex", "claude", "agy", "gemini", "openai"]
    efforts = ["low", "medium", "high", "xhigh"]

    sp_art = sub.add_parser("audit-art")
    sp_art.add_argument("--image", type=Path, required=True)
    sp_art.add_argument("--provider", choices=providers, default="auto")
    sp_art.add_argument("--effort", choices=efforts, default="medium")
    sp_art.add_argument("--out-json", type=Path, default=None)

    sp_rig = sub.add_parser("audit-rig")
    sp_rig.add_argument("--char-id", required=True)
    sp_rig.add_argument("--orig-vs-rest", type=Path, required=True)
    sp_rig.add_argument("--dynamic-stress", type=Path, required=True)
    sp_rig.add_argument("--mouth-progression", type=Path, required=True)
    sp_rig.add_argument("--provider", choices=providers, default="auto")
    sp_rig.add_argument("--effort", choices=efforts, default="medium")
    sp_rig.add_argument("--out-json", type=Path, default=None)

    sp_ov = sub.add_parser("audit-overlay")
    sp_ov.add_argument("--char-id", required=True)
    sp_ov.add_argument("--crop-dir", type=Path, required=True)
    sp_ov.add_argument("--rubric", type=Path, default=Path(__file__).resolve().parent / "qa_bank/qa_rubric.json")
    sp_ov.add_argument("--misses", type=Path, default=Path(__file__).resolve().parent / "qa_bank/misses.jsonl")
    sp_ov.add_argument("--provider", choices=providers, default="auto")
    sp_ov.add_argument("--effort", choices=efforts, default="medium")
    sp_ov.add_argument("--out-json", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "audit-art":
        res = audit_input_artwork(args.image, provider=args.provider, effort=args.effort)
    elif args.cmd == "audit-overlay":
        rub = json.loads(args.rubric.read_text("utf-8"))
        crop_paths = {
            c["id"]: args.crop_dir / f"{args.char_id}_{c['id']}.png"
            for c in (rub.get("crops") or [])
        }
        res = audit_localized_overlay(
            args.char_id, crop_paths, args.rubric, args.misses, provider=args.provider, effort=args.effort
        )
    else:
        res = audit_live_rig(
            args.char_id,
            args.orig_vs_rest,
            args.dynamic_stress,
            args.mouth_progression,
            provider=args.provider,
            effort=args.effort,
        )

    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt, flush=True)
    if not res.get("strict_pass"):
        sys.exit(2)


if __name__ == "__main__":
    main()
