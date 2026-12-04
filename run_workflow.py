#!/usr/bin/env python3
"""
Unified Route B Closed-Loop Live2D Workflow CLI (`status`, `guides`, `build`, `compile`, `verify`, `heal`, `onboard`, `all`, `snapshot`).

Reads declarative character definitions from `route_b/characters.json`, caches PSD & Live2D builds by
input + script SHA-256, runs the 4-stage anti-regression + dynamic VLM visual critic gate, auto-heals
rejected guides with targeted defect feedback, and promotes to `route_b/stage/` ONLY after all gates
and 6 physics laws pass GREEN.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROUTE_B = Path(__file__).resolve().parent
WS = ROUTE_B.parent
PY = sys.executable


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.is_file():
            h.update(str(p.relative_to(ROUTE_B)).encode("utf-8"))
            h.update(b"\0")
            h.update(sha256_file(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def load_registry(filter_chars: list[str] | None = None) -> tuple[dict, list[dict]]:
    data = json.loads((ROUTE_B / "characters.json").read_text("utf-8"))
    defaults = data.get("defaults") or {}
    chars = data.get("characters") or []
    if filter_chars:
        by_id = {c["id"]: c for c in chars}
        missing = [cid for cid in filter_chars if cid not in by_id]
        if missing:
            raise SystemExit(f"Unknown character IDs (not in characters.json): {missing}")
        chars = [by_id[cid] for cid in filter_chars]
    return defaults, chars


def upsert_character_registry(entry: dict) -> None:
    reg_path = ROUTE_B / "characters.json"
    data = json.loads(reg_path.read_text("utf-8"))
    chars = data.get("characters") or []
    replaced = False
    for idx, ch in enumerate(chars):
        if ch["id"] == entry["id"]:
            merged = dict(ch)
            merged.update(entry)
            chars[idx] = merged
            replaced = True
            break
    if not replaced:
        chars.append(entry)
    data["characters"] = chars
    tmp = reg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, reg_path)


def psd_is_fresh(char: dict, defaults: dict) -> tuple[bool, str]:
    cid = char["id"]
    psd_path = ROUTE_B / defaults["psd_dir"] / f"{cid}.psd"
    man_path = psd_path.with_suffix(".build_manifest.json")
    if not psd_path.exists() or not man_path.exists():
        return False, "missing psd/manifest"
    man = json.loads(man_path.read_text("utf-8"))
    if man.get("psd_sha256") != sha256_file(psd_path):
        return False, "psd sha mismatch"
    inputs = man.get("inputs") or {}
    checks = [
        ("orig_sha256", ROUTE_B / char["orig"]),
        ("head_crop_meta_sha256", ROUTE_B / char["seethrough_head_dir"] / "head_crop_meta.json"),
    ]
    if char.get("open_mouth_png"):
        checks.append(("open_mouth_sha256", ROUTE_B / char["open_mouth_png"]))
    if char.get("back_hair_clean_png"):
        checks.append(("back_hair_clean_sha256", ROUTE_B / char["back_hair_clean_png"]))
    if char.get("back_cape_clean_png"):
        checks.append(("back_cape_clean_sha256", ROUTE_B / char["back_cape_clean_png"]))
    for k, p in checks:
        if not p.exists() or inputs.get(k) != sha256_file(p):
            return False, f"input changed: {k}"
    if (man.get("branches") or {}).get("mouth_mode_actual") != defaults.get("mouth_mode", "painted"):
        return False, "mouth_mode changed"
    if bool(man.get("bust_physics", True)) != bool(char.get("bust_physics", True)):
        return False, "bust_physics changed"
    return True, man["psd_sha256"][:12]


def _compiler_tree_sha() -> str:
    return sha256_tree([
        ROUTE_B / "compile_tuned_live2d.py",
        ROUTE_B / "painted_morph_mouth.py",
        ROUTE_B / "p2lrt_codec.py",
        ROUTE_B / "mouth_seam.py",
    ])


def compile_is_fresh(char: dict, defaults: dict, compiler_sha: str) -> tuple[bool, str]:
    cid = char["id"]
    psd_path = ROUTE_B / defaults["psd_dir"] / f"{cid}.psd"
    rm_path = ROUTE_B / defaults["build_dir"] / cid / f"{cid}.rig_manifest.json"
    if not psd_path.exists() or not rm_path.exists():
        return False, "missing rig_manifest"
    rm = json.loads(rm_path.read_text("utf-8"))
    if rm.get("psd_sha256") != sha256_file(psd_path):
        return False, "psd changed"
    if rm.get("compiler_tree_sha256") != compiler_sha:
        return False, "compiler changed"
    if char.get("open_mouth_png"):
        om_p = ROUTE_B / char["open_mouth_png"]
        if not om_p.exists() or (rm.get("painted_morph") or {}).get("open_mouth_sha256") != sha256_file(om_p):
            return False, "open_mouth changed"
    if not Path(rm.get("p2lrt", "")).exists() or not Path(rm.get("moc3", "")).exists():
        return False, "missing p2lrt/moc3"
    return True, rm["p2lrt_sha256"][:12]


def cmd_status(chars: list[dict], defaults: dict) -> None:
    compiler_sha = _compiler_tree_sha()
    stage_dir = ROUTE_B / defaults["stage_dir"]
    print(f"{'Character':20s} | {'Guides':15s} | {'PSD':18s} | {'Build Rig':18s} | {'Stage Live':18s}")
    print("-" * 100)
    for ch in chars:
        cid = ch["id"]
        has_bh = bool(ch.get("back_hair_clean_png")) and (ROUTE_B / ch["back_hair_clean_png"]).exists()
        has_om = bool(ch.get("open_mouth_png")) and (ROUTE_B / ch["open_mouth_png"]).exists()
        has_bc = bool(ch.get("back_cape_clean_png")) and (ROUTE_B / ch["back_cape_clean_png"]).exists()
        g_parts = [p for p, ok in (("BH", has_bh), ("OM", has_om), ("BC", has_bc)) if ok]
        g_msg = ("OK (" + "+".join(g_parts) + ")") if (has_bh and has_om) else ("MISSING" if not g_parts else "PARTIAL(" + "+".join(g_parts) + ")")
        p_ok, p_msg = psd_is_fresh(ch, defaults)
        c_ok, c_msg = compile_is_fresh(ch, defaults, compiler_sha)
        st_p2l = stage_dir / f"{cid}.p2lrt"
        st_rm = stage_dir / f"{cid}.rig_manifest.json"
        if st_p2l.exists() and st_rm.exists():
            s_sha = sha256_file(st_p2l)[:12]
            b_rm_p = ROUTE_B / defaults["build_dir"] / cid / f"{cid}.rig_manifest.json"
            in_sync = b_rm_p.exists() and json.loads(b_rm_p.read_text("utf-8")).get("p2lrt_sha256", "")[:12] == s_sha
            s_msg = f"OK ({s_sha})" if in_sync else f"OLD ({s_sha})"
        else:
            s_msg = "MISSING"
        print(f"{cid:20s} | {g_msg:15s} | {('OK ' + p_msg if p_ok else 'STALE: ' + p_msg):18s} | {('OK ' + c_msg if c_ok else 'STALE: ' + c_msg):18s} | {s_msg:18s}")


def cmd_guides(
    chars: list[dict],
    kinds: list[str],
    provider: str,
    candidates: int,
    force: bool,
    dry_run: bool,
    max_rounds: int = 2,
    feedback: str = "",
) -> None:
    cmd = [
        PY,
        str(ROUTE_B / "gen_guides.py"),
        "--chars",
        *[c["id"] for c in chars],
        "--kinds",
        *kinds,
        "--provider",
        provider,
        "--candidates",
        str(candidates),
        "--max-rounds",
        str(max_rounds),
    ]
    if feedback.strip():
        cmd.extend(["--feedback", feedback.strip()])
    if force:
        cmd.append("--force")
    if dry_run:
        cmd.append("--dry-run")
    subprocess.run(cmd, cwd=str(WS), check=True)


def cmd_build(chars: list[dict], defaults: dict, force: bool) -> None:
    for ch in chars:
        cid = ch["id"]
        fresh, reason = psd_is_fresh(ch, defaults)
        if fresh and not force:
            print(f"[build] {cid}: up-to-date (psd_sha={reason}, skip; pass --force to rebuild)", flush=True)
            continue
        cmd = [
            PY,
            str(ROUTE_B / "build_live2d_psd.py"),
            "--seethrough-dir", str(ROUTE_B / ch["seethrough_dir"]),
            "--seethrough-head-dir", str(ROUTE_B / ch["seethrough_head_dir"]),
            "--orig", str(ROUTE_B / ch["orig"]),
            "--mouth-mode", defaults.get("mouth_mode", "painted"),
            "--out-psd", str(ROUTE_B / defaults["psd_dir"] / f"{cid}.psd"),
            "--preview-dir", str(ROUTE_B / defaults["preview_dir"]),
        ]
        if ch.get("open_mouth_png"):
            cmd.extend(["--open-mouth-png", str(ROUTE_B / ch["open_mouth_png"])])
        if ch.get("back_hair_clean_png"):
            cmd.extend(["--back-hair-clean", str(ROUTE_B / ch["back_hair_clean_png"])])
        if ch.get("back_cape_clean_png"):
            cmd.extend(["--back-cape-clean", str(ROUTE_B / ch["back_cape_clean_png"])])
        if ch.get("tail_png"):
            cmd.extend(["--tail-png", str(ROUTE_B / ch["tail_png"])])
        if ch.get("studio_parts_dir"):
            cmd.extend(["--studio-parts-dir", str(ROUTE_B / ch["studio_parts_dir"])])
        if ch.get("single_headwear"):
            cmd.append("--single-headwear")
        if ch.get("bust_physics") is False:
            cmd.append("--no-bust-physics")
        print(f"=== [build] {cid} ({'forced' if force else reason}) ===", flush=True)
        subprocess.run(cmd, cwd=str(WS), check=True)


def cmd_compile(chars: list[dict], defaults: dict, force: bool, promote: bool) -> None:
    compiler_sha = _compiler_tree_sha()
    todo: list[str] = []
    for ch in chars:
        cid = ch["id"]
        fresh, reason = compile_is_fresh(ch, defaults, compiler_sha)
        if fresh and not force:
            print(f"[compile] {cid}: up-to-date (p2lrt_sha={reason}, skip; pass --force to recompile)", flush=True)
        else:
            print(f"[compile] {cid}: queued ({'forced' if force else reason})", flush=True)
            todo.append(cid)
    if not todo:
        return
    cmd = [PY, str(ROUTE_B / "compile_tuned_live2d.py"), "--chars", *todo, "--preset", defaults.get("preset", "r1999")]
    if not promote:
        cmd.append("--no-promote")
    subprocess.run(cmd, cwd=str(WS), check=True)


def cmd_verify(
    chars: list[dict],
    promote: bool,
    out_strip: str,
    vlm_critic: str = "auto",
    audit_dir: str = "/tmp/gate_audit",
    audit_all: bool = False,
    skip_physics: bool = False,
    check: bool = True,
) -> int:
    cmd = [
        PY,
        str(ROUTE_B / "verify_pipeline_gate.py"),
        "--chars",
        *[c["id"] for c in chars],
        "--out-strip",
        out_strip,
        "--audit-dir",
        audit_dir,
        "--vlm-critic",
        vlm_critic,
    ]
    if promote:
        cmd.append("--promote")
    if audit_all:
        cmd.append("--audit-all")
    if skip_physics:
        cmd.append("--skip-physics")
    proc = subprocess.run(cmd, cwd=str(WS), check=check)
    rc = int(proc.returncode)
    # Defects that only show once a layer moves: flush-cut arms/props, skin leaked into accessories, back-hair slivers.
    li_proc = subprocess.run(
        [PY, str(ROUTE_B / "verify_layer_integrity.py"), "--chars", *[c["id"] for c in chars],
         "--audit-dir", audit_dir, "--out-json", str(Path(audit_dir) / "layer_integrity_report.json")],
        cwd=str(WS), check=check,
    )
    rc = rc or int(li_proc.returncode)
    if rc == 0 and not skip_physics:
        qa_cmd = [
            PY,
            str(ROUTE_B / "verify_auto_qa.py"),
            "--chars",
            *[c["id"] for c in chars],
            "--out-angles",
            str(Path(audit_dir) / "auto_qa_angles.png"),
            "--out-bust",
            str(Path(audit_dir) / "auto_qa_bust.png"),
            "--out-json",
            str(Path(audit_dir) / "auto_qa_report.json"),
        ]
        qa_proc = subprocess.run(qa_cmd, cwd=str(WS), check=check)
        rc = int(qa_proc.returncode)
    return rc


def cmd_heal(
    chars: list[dict],
    defaults: dict,
    provider: str = "auto",
    vlm_critic: str = "auto",
    candidates: int = 2,
    max_heal: int = 2,
    promote: bool = False,
    out_strip: str = "/tmp/verify_v54_gate.jpg",
    audit_dir: str = "/tmp/gate_audit",
    skip_physics: bool = False,
) -> None:
    """Closed-loop self-healing cycle: build -> compile -> 4-stage gate + VLM critic -> targeted guide regen -> re-verify."""
    cids = [c["id"] for c in chars]
    for attempt in range(0, max_heal + 1):
        defaults, cur_chars = load_registry(cids)
        print(f"\n================ [HEAL CYCLE {attempt}/{max_heal}] {cids} ================", flush=True)
        cmd_build(cur_chars, defaults, force=(attempt > 0))
        cmd_compile(cur_chars, defaults, force=(attempt > 0), promote=False)
        rc = cmd_verify(
            cur_chars,
            promote=False,
            out_strip=out_strip,
            vlm_critic=vlm_critic,
            audit_dir=audit_dir,
            audit_all=True,
            skip_physics=True,
            check=False,
        )
        if rc == 0:
            print(f"[heal] ALL 4 STAGES GREEN on attempt {attempt}!", flush=True)
            if promote:
                cmd_verify(
                    cur_chars,
                    promote=True,
                    out_strip=out_strip,
                    vlm_critic="off",
                    audit_dir=audit_dir,
                    audit_all=False,
                    skip_physics=skip_physics,
                    check=True,
                )
            return

        if attempt >= max_heal:
            raise SystemExit(f"[heal] Gate still failing after {max_heal} auto-heal round(s); refusing promote. Inspect /tmp/verify_v54_gate_report.json")

        rep_p = Path("/tmp/verify_v54_gate_report.json")
        if not rep_p.exists():
            raise SystemExit("[heal] Missing gate report JSON; cannot auto-heal.")
        rep = json.loads(rep_p.read_text("utf-8"))

        did_action = False
        for ch in cur_chars:
            cid = ch["id"]
            actions: dict[str, list[str]] = {}
            sd = rep.get("stage_d", {}).get(cid) or {}
            for d in sd.get("defects") or []:
                if d.get("severity") not in ("blocker", "major"):
                    continue
                act = d.get("auto_action", "none")
                if act == "reject_art":
                    raise SystemExit(f"[heal] [{cid}] Visual critic flagged base artwork as unriggable (`reject_art`): {d.get('description')}")
                if act in ("regen_open_mouth", "regen_back_hair", "regen_back_cape"):
                    actions.setdefault(act, []).append(f"({d.get('panel', '')}) {d.get('description', '')}")

            sa = rep.get("stage_a", {}).get(cid) or {}
            sa_m = sa.get("metrics") or {}
            if int(sa_m.get("unclaimed_after_recovery_px", 0)) > 1200 and not ch.get("back_cape_clean_png"):
                actions.setdefault("regen_back_cape", []).append(
                    f"Stage A detected {sa_m.get('unclaimed_after_recovery_px')}px uncovered outer cape/garment area; generate clean continuous rear cape layer."
                )

            act_to_kind = {
                "regen_open_mouth": "open_mouth",
                "regen_back_hair": "back_hair",
                "regen_back_cape": "back_cape",
            }
            for act, notes in actions.items():
                kind = act_to_kind[act]
                fb = " | ".join(notes)
                print(f"[heal] [{cid}] Auto-regenerating `{kind}` with targeted critic feedback: {fb}", flush=True)
                cmd_guides(
                    [ch],
                    kinds=[kind],
                    provider=provider,
                    candidates=candidates,
                    force=True,
                    dry_run=False,
                    max_rounds=2,
                    feedback=fb,
                )
                did_action = True

        if not did_action:
            raise SystemExit("[heal] Gate failed with no auto-healable guide defect (check /tmp/verify_v54_gate_report.json). Refusing promote.")


def cmd_onboard(args: argparse.Namespace) -> None:
    cid = args.id
    rgba_rel = f"seethrough_v4/rgba/{cid}_rgba.png"
    rgba_abs = ROUTE_B / rgba_rel
    prep_json = Path(f"/tmp/prep_rgba_{cid}.json")

    print(f"=== [onboard 1/6] Pre-flight RGBA cutout & input-art VLM gate ({cid}) ===", flush=True)
    prep_cmd = [
        PY,
        str(ROUTE_B / "tools/prep_rgba.py"),
        "--input", str(Path(args.image).resolve()),
        "--out-rgba", str(rgba_abs),
        "--audit-art", args.audit_art,
        "--out-json", str(prep_json),
    ]
    if getattr(args, "matte", None):
        prep_cmd += ["--matte", str(Path(args.matte).resolve())]
    else:
        try:
            from PIL import Image as _Im
            has_alpha = _Im.open(args.image).convert("RGBA").getchannel("A").getextrema()[0] < 10
        except Exception:
            has_alpha = False
        if has_alpha:
            print("[onboard] input already has transparency (e.g. codex native alpha): using it as the cutout", flush=True)
        else:
            print("[onboard] no transparency and no --matte: cutting out with the white-background rules "
                  "(run tools/run_birefnet_colab.sh for a learned matte)", flush=True)
    p_prep = subprocess.run(prep_cmd, cwd=str(WS), check=False)
    if p_prep.returncode != 0:
        raise SystemExit(f"[onboard] Pre-flight input art gate rejected `{args.image}` (see {prep_json}). Pass --audit-art off only if intentionally overriding.")
    prep_res = json.loads(prep_json.read_text("utf-8"))
    rec_mood = (prep_res.get("art_audit") or {}).get("recommended_mouth_mood") or "warm"
    mood = rec_mood if args.mood == "auto" else args.mood
    zoom = args.zoom if args.zoom is not None else float(prep_res.get("recommended_zoom", 1.10))
    offset_y = args.offset_y if args.offset_y is not None else int(prep_res.get("recommended_offsetY", 44))

    st_rel = f"seethrough_v4/out/{cid}"
    st_head_rel = f"seethrough_v4/out_head/{cid}"
    st_abs = ROUTE_B / st_rel
    st_head_abs = ROUTE_B / st_head_rel

    if args.seethrough_dir:
        src_st = Path(args.seethrough_dir).resolve()
        if src_st != st_abs.resolve():
            shutil.copytree(src_st, st_abs, dirs_exist_ok=True)
    if args.seethrough_head_dir:
        src_sh = Path(args.seethrough_head_dir).resolve()
        if src_sh != st_head_abs.resolve():
            shutil.copytree(src_sh, st_head_abs, dirs_exist_ok=True)

    print(f"=== [onboard 2/6] Register `{cid}` in route_b/characters.json (mood={mood}, zoom={zoom}, offsetY={offset_y}) ===", flush=True)
    upsert_character_registry({
        "id": cid,
        "label": args.label,
        "orig": rgba_rel,
        "seethrough_dir": st_rel,
        "seethrough_head_dir": st_head_rel,
        "mouth_mood": mood,
        "zoom": zoom,
        "offsetY": offset_y,
        "voiceZh": True,
        "voiceEn": True,
    })

    print(f"=== [onboard 3/6] Verify Dual-Scale See-through outputs ===", flush=True)
    if not (st_abs / "face.png").exists() or not (st_head_abs / "head_crop_meta.json").exists():
        if args.seethrough_cmd:
            cmd_str = args.seethrough_cmd.format(id=cid, rgba=str(rgba_abs), out_dir=str(st_abs), head_dir=str(st_head_abs))
            subprocess.run(cmd_str, shell=True, cwd=str(WS), check=True)
        else:
            raise SystemExit(
                f"[onboard] Missing dual-scale See-through outputs at `{st_abs}` & `{st_head_abs}`.\n"
                f"Run cloud See-through first (`bash route_b/tools/run_seethrough_colab.sh {cid} {rgba_abs} 20 marigold_fast`), "
                f"unpack into `{st_abs}` + `{st_head_abs}`, then re-run this exact onboard command."
            )

    print(f"=== [onboard 4/6] Self-healing Generative Fill guides (back_hair + open_mouth + auto_cape) ===", flush=True)
    defaults, chars = load_registry([cid])
    cmd_guides(
        chars,
        kinds=["back_hair", "open_mouth", "auto_cape"],
        provider=args.provider,
        candidates=args.candidates,
        force=args.force,
        dry_run=False,
        max_rounds=2,
    )

    print(f"=== [onboard 5/6] Closed-Loop Build -> Compile -> 4-Stage Gate + VLM Critic -> Auto-Heal ===", flush=True)
    defaults, chars = load_registry([cid])
    cmd_heal(
        chars,
        defaults,
        provider=args.provider,
        vlm_critic=args.vlm_critic,
        candidates=args.candidates,
        max_heal=args.max_heal,
        promote=False,
        out_strip=args.out_strip,
        audit_dir=args.audit_dir,
        skip_physics=True,
    )

    print(f"=== [onboard 6/6] Generate ZH+EN voice tracks & Promote + 6-Law Physics Gate ===", flush=True)
    v_cmd = [
        PY,
        str(ROUTE_B / "tools/gen_voice.py"),
        "--char-id", cid,
        "--label", args.label,
        "--mood", mood,
    ]
    if args.zh_text:
        v_cmd.extend(["--zh-text", args.zh_text])
    if args.en_text:
        v_cmd.extend(["--en-text", args.en_text])
    subprocess.run(v_cmd, cwd=str(WS), check=True)

    if args.promote:
        defaults, chars = load_registry([cid])
        cmd_verify(
            chars,
            promote=True,
            out_strip=args.out_strip,
            vlm_critic="off",
            audit_dir=args.audit_dir,
            audit_all=False,
            skip_physics=args.skip_physics,
            check=True,
        )
    print(f"\n[onboard] SUCCESS! `{cid}` passed all closed-loop gates (promoted={args.promote}).", flush=True)


def cmd_snapshot(chars: list[dict], defaults: dict, name: str) -> None:
    snap_dir = ROUTE_B / "snapshots" / name
    if snap_dir.exists():
        raise SystemExit(f"Snapshot already exists (immutable!): {snap_dir}")
    snap_dir.mkdir(parents=True)

    git_rev = subprocess.check_output(["git", "-C", str(ROUTE_B), "rev-parse", "HEAD"], text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "-C", str(ROUTE_B), "status", "--porcelain"], text=True).strip())

    for rel in (
        "README.md",
        "characters.json",
        "run_workflow.py",
        "gen_guides.py",
        "visual_critic.py",
        "build_live2d_psd.py",
        "compile_tuned_live2d.py",
        "painted_morph_mouth.py",
        "p2lrt_codec.py",
        "mouth_seam.py",
        "verify_pipeline_gate.py",
        "verify_physics_laws.py",
        "tools/Moc3Audit.java",
        "tools/run_seethrough_colab.sh",
        "tools/prep_rgba.py",
        "tools/gen_voice.py",
        "stage/index.html",
        "stage/p2l-director.js",
        "stage/manifest.json",
    ):
        src = ROUTE_B / rel
        if src.exists():
            dst = snap_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    shutil.copytree(ROUTE_B / "psd_pipeline", snap_dir / "psd_pipeline", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROUTE_B / "assets/guides", snap_dir / "assets/guides")

    char_hashes = {}
    for ch in chars:
        cid = ch["id"]
        psd_p = ROUTE_B / defaults["psd_dir"] / f"{cid}.psd"
        bm_p = psd_p.with_suffix(".build_manifest.json")
        rm_p = ROUTE_B / defaults["stage_dir"] / f"{cid}.rig_manifest.json"
        p2l_p = ROUTE_B / defaults["stage_dir"] / f"{cid}.p2lrt"
        vzh_p = ROUTE_B / defaults["stage_dir"] / f"voice_{cid}.json"
        ven_p = ROUTE_B / defaults["stage_dir"] / f"voice_{cid}_en.json"
        for src, rel in (
            (bm_p, f"psd/{cid}.build_manifest.json"),
            (rm_p, f"stage/{cid}.rig_manifest.json"),
            (p2l_p, f"stage/{cid}.p2lrt"),
            (vzh_p, f"stage/voice_{cid}.json"),
            (ven_p, f"stage/voice_{cid}_en.json"),
        ):
            if src.exists():
                dst = snap_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        char_hashes[cid] = {
            "psd_sha256": sha256_file(psd_p) if psd_p.exists() else None,
            "p2lrt_sha256": sha256_file(p2l_p) if p2l_p.exists() else None,
        }

    meta = {
        "schema": "route_b_snapshot/1",
        "name": name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_rev": git_rev,
        "git_dirty": git_dirty,
        "characters": char_hashes,
    }
    (snap_dir / "SNAPSHOT.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    zip_out = Path(f"/tmp/route_b_golden_workflow_{name}.zip")
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(snap_dir.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(Path(name) / f.relative_to(snap_dir)))
    print(f"Created immutable snapshot -> {snap_dir} ({zip_out}, {zip_out.stat().st_size / 1e6:.2f} MB, git={git_rev[:8]}, dirty={git_dirty})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Route B Closed-Loop Live2D Workflow")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("status", "guides", "build", "compile", "verify", "heal", "all", "snapshot", "stage-qa"):
        sp = sub.add_parser(name)
        sp.add_argument("--chars", nargs="+", default=None)
        if name in ("guides", "build", "compile", "all"):
            sp.add_argument("--force", action="store_true")
        if name in ("guides", "all", "heal"):
            sp.add_argument("--provider", choices=["auto", "codex", "gemini", "openai"], default="auto")
            sp.add_argument("--candidates", type=int, default=2)
        if name in ("guides", "all"):
            sp.add_argument("--kinds", nargs="+", choices=["back_hair", "open_mouth", "back_cape", "auto_cape"], default=["back_hair", "open_mouth", "auto_cape"])
            sp.add_argument("--max-rounds", type=int, default=2)
            sp.add_argument("--feedback", default="")
            sp.add_argument("--dry-run", action="store_true")
        if name in ("compile", "verify", "heal", "all"):
            sp.add_argument("--promote", action="store_true")
        if name in ("verify", "heal", "all"):
            sp.add_argument("--out-strip", default="/tmp/verify_v54_gate.jpg")
            sp.add_argument("--audit-dir", default="/tmp/gate_audit")
            sp.add_argument("--vlm-critic", choices=["auto", "codex", "gemini", "openai", "off"], default="auto")
            sp.add_argument("--skip-physics", action="store_true")
        if name == "verify":
            sp.add_argument("--audit-all", action="store_true")
        if name in ("heal", "all"):
            sp.add_argument("--max-heal", type=int, default=2)
        if name == "snapshot":
            sp.add_argument("--name", required=True)

    sp_ob = sub.add_parser("onboard", help="Single-command closed-loop character onboarding")
    sp_ob.add_argument("--id", required=True)
    sp_ob.add_argument("--label", required=True)
    sp_ob.add_argument("--image", required=True)
    sp_ob.add_argument("--matte", default=None,
                       help="BiRefNet-HR alpha matte for --image (tools/run_birefnet_colab.sh on Colab T4). "
                            "Without it the white-background rules cut out, which lose flyaway hair and sheer fabric.")
    sp_ob.add_argument("--seethrough-dir", default=None)
    sp_ob.add_argument("--seethrough-head-dir", default=None)
    sp_ob.add_argument("--seethrough-cmd", default=None)
    sp_ob.add_argument("--mood", choices=["auto", "stoic", "warm", "cheerful"], default="auto")
    sp_ob.add_argument("--zoom", type=float, default=None)
    sp_ob.add_argument("--offset-y", type=int, default=None)
    sp_ob.add_argument("--zh-text", default=None)
    sp_ob.add_argument("--en-text", default=None)
    sp_ob.add_argument("--provider", choices=["auto", "codex", "gemini", "openai"], default="auto")
    sp_ob.add_argument("--audit-art", choices=["auto", "codex", "gemini", "openai", "off"], default="auto")
    sp_ob.add_argument("--vlm-critic", choices=["auto", "codex", "gemini", "openai", "off"], default="auto")
    sp_ob.add_argument("--candidates", type=int, default=2)
    sp_ob.add_argument("--max-heal", type=int, default=2)
    sp_ob.add_argument("--force", action="store_true")
    sp_ob.add_argument("--promote", action="store_true")
    sp_ob.add_argument("--out-strip", default="/tmp/verify_v54_gate.jpg")
    sp_ob.add_argument("--audit-dir", default="/tmp/gate_audit")
    sp_ob.add_argument("--skip-physics", action="store_true")

    args = ap.parse_args()
    if args.cmd == "onboard":
        cmd_onboard(args)
        return

    defaults, chars = load_registry(args.chars)
    if args.cmd == "status":
        cmd_status(chars, defaults)
    elif args.cmd == "guides":
        cmd_guides(
            chars,
            kinds=args.kinds,
            provider=args.provider,
            candidates=args.candidates,
            force=args.force,
            dry_run=args.dry_run,
            max_rounds=args.max_rounds,
            feedback=args.feedback,
        )
    elif args.cmd == "build":
        cmd_build(chars, defaults, force=args.force)
    elif args.cmd == "compile":
        cmd_compile(chars, defaults, force=args.force, promote=args.promote)
    elif args.cmd == "verify":
        cmd_verify(
            chars,
            promote=args.promote,
            out_strip=args.out_strip,
            vlm_critic=args.vlm_critic,
            audit_dir=args.audit_dir,
            audit_all=args.audit_all,
            skip_physics=args.skip_physics,
            check=True,
        )
    elif args.cmd == "heal":
        cmd_heal(
            chars,
            defaults,
            provider=args.provider,
            vlm_critic=args.vlm_critic,
            candidates=args.candidates,
            max_heal=args.max_heal,
            promote=args.promote,
            out_strip=args.out_strip,
            audit_dir=args.audit_dir,
            skip_physics=args.skip_physics,
        )
    elif args.cmd == "all":
        cmd_guides(
            chars,
            kinds=args.kinds,
            provider=args.provider,
            candidates=args.candidates,
            force=args.force,
            dry_run=args.dry_run,
            max_rounds=args.max_rounds,
            feedback=args.feedback,
        )
        if not args.dry_run:
            defaults, chars = load_registry(args.chars)
            cmd_heal(
                chars,
                defaults,
                provider=args.provider,
                vlm_critic=args.vlm_critic,
                candidates=args.candidates,
                max_heal=args.max_heal,
                promote=args.promote,
                out_strip=args.out_strip,
                audit_dir=args.audit_dir,
                skip_physics=args.skip_physics,
            )
    elif args.cmd == "snapshot":
        cmd_snapshot(chars, defaults, name=args.name)
    elif args.cmd == "stage-qa":
        cids = [c["id"] for c in chars]
        subprocess.run([PY, str(ROUTE_B / "verify_physics_laws.py"), "--chars", *cids], cwd=str(WS), check=True)
        subprocess.run([PY, str(ROUTE_B / "verify_auto_qa.py"), "--chars", *cids], cwd=str(WS), check=True)


if __name__ == "__main__":
    main()
