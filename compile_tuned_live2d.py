#!/usr/bin/env python3
"""
Compile anatomically tuned Live2D rigs from Route B Studio PSDs via headless `psd2live-cli mcp`.

Stage 0 hardened architecture (100% general, zero per-character hardcoding):
- Dynamic free MCP port (safe for parallel runs).
- Geometry-derived accessory XPBD pins from actual PSD layer bboxes (zero hardcoded canvas coordinates).
- Explicit modifier & simulation whitelist (fails loudly on unexpected modifiers or unapproved XPBD sims).
- Cleanly removes disabled/failed modifier entries, bakes the active modifier stack via `modifier_apply`
  (verified bit-for-bit equal by PSD2Live's own RigIR check), then binds localized `頬紅` blush opacity
  and deletes all 18 mouth/vowel/capture/jaw BlendShape & grid bindings on `顔` (`face_skin`) and `頬紅`
  (`blush`) -> true 0.0000px chin & face-skin lock while preserving 100% of mouth vowels, Funnel,
  PuckerWiden, head turns, expressions, swings, and physics.
- Emits `<char_id>.rig_manifest.json` with exact semantic mesh roles (`face_skin`, `blush`, `neck`,
  `topwear`, hair meshes, mouth meshes) and SHA-256 provenance for `stage/index.html` and `verify_pipeline_gate.py`.
- Supports `--no-promote` so candidates stay in `route_b/build/` until `verify_pipeline_gate.py --promote` passes.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

WS = Path(os.environ.get("LIVE2D_WS", str(Path(__file__).resolve().parent.parent)))
CLI = WS / "v4_proto/psd2live-char/psd2live-cli"
sys.path.insert(0, str(WS / "v4_proto/psd2live-char/repo/tools"))
import mcp_proxy  # noqa: E402

ALLOWED_ACTIVE_SIM_IDS = frozenset({"sim_chest_bow", "sim_waist_bow", "sim_hair_tassel"})

REQUIRED_DISABLED_MODIFIERS = frozenset(
    {
        "eye.see-through",
        "brow.see-through",
        "mouth.jaw",
        "mouth.spring",
        "mouth.outline",
        "expression.gloom",
        "body.bust",
        "face.neck",
    }
)

KNOWN_MODIFIER_TYPES = frozenset(
    {
        "rig.scaffold",
        "face/fitted",
        "face/legacy",
        "face.depth-turn",
        "face.neck",
        "body/legacy",
        "body.bust",
        "body.arms",
        "hair",
        "hair/legacy",
        "hair/chains",
        "eye/fitted",
        "eye/legacy",
        "eye.wide",
        "eye.smile",
        "eye.emotion",
        "eye.gaze-lid",
        "eye.highlight",
        "eye.aftershock",
        "eye.lid-fade",
        "eye.squash",
        "eye.see-through",
        "brow/fitted",
        "brow/legacy",
        "brow.shape",
        "brow.spring",
        "brow.lid-coupling",
        "brow.blink",
        "brow.see-through",
        "mouth/fitted",
        "mouth/legacy",
        "mouth.outline",
        "mouth.vowel",
        "mouth.capture",
        "mouth.tongue",
        "mouth.jaw",
        "mouth.cheek-lid",
        "mouth.interior-depth",
        "mouth.spring",
        "outfit.skirt",
        "outfit.ribbons",
        "outfit.creature",
        "expression.toggles",
        "expression.cheek",
        "expression.gloom",
        "skin.clip",
        "simulation",
        "swing",
        "physics",
        "motion",
        "psd2live.native.core/eye-wide",
        "psd2live.native.core/eye-squash",
    }
)

MOUTH_FACE_LOCK_PARAMS = (
    "ParamMouthOpenY",
    "ParamMouthForm",
    "ParamA",
    "ParamI",
    "ParamU",
    "ParamE",
    "ParamO",
    "ParamMouthFunnel",
    "ParamMouthPuckerWiden",
    "ParamMouthPuckerWidenL",
    "ParamMouthPuckerWidenR",
    "ParamJawOpen",
    "ParamMouthX",
    "ParamMouthShrug",
    "ParamCheekPuff",
    "ParamMouthCornerL",
    "ParamMouthCornerR",
    "ParamMouthPressLipOpen",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def zip_directory(src_dir: Path, zip_path: Path, root_folder: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(zip_path.suffix + f".tmp.{os.getpid()}")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(src_dir.rglob("*")):
            if f.is_file() and not f.name.endswith(".report.json"):
                zf.write(f, arcname=str(Path(root_folder) / f.relative_to(src_dir)))
    os.replace(tmp, zip_path)


def patch_vtube_screen_buttons(vts_dir: Path) -> None:
    for vj in vts_dir.glob("*.vtube.json"):
        data = json.loads(vj.read_text("utf-8"))
        for hk in data.get("Hotkeys", []):
            trig = hk.get("Triggers")
            if isinstance(trig, dict) and trig.get("ScreenButton") == 0:
                trig["ScreenButton"] = -1
        vj.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")


def enhance_vts_physics3(vts_dir: Path) -> int:
    """
    Tune exported Live2D Cubism Physics3 chains (`*.physics3.json`) so VTube Studio gets
    the same silky slow-frequency cushioned hair, body-coupled back-hair sway, and soft
    dangling accessory pendulums calibrated for our v7.2/v8.0 Elastic engine.
    """
    tuned = 0
    for pj in vts_dir.glob("*.physics3.json"):
        data = json.loads(pj.read_text("utf-8"))
        dict_map = {d.get("Id", ""): d.get("Name", "") for d in (data.get("Meta") or {}).get("PhysicsDictionary") or []}
        total_in = 0
        total_out = 0
        total_v = 0
        for ps in data.get("PhysicsSettings") or []:
            pid = str(ps.get("Id") or "")
            name = str(dict_map.get(pid, pid))
            nl = name.lower()
            inputs = ps.get("Input") or []
            outputs = ps.get("Output") or []
            verts = ps.get("Vertices") or []

            # Couple torso sway (ParamBodyAngleX / ParamBodyAngleZ) into back hair & accessories
            existing_src = {str((inp.get("Source") or {}).get("Id") or "") for inp in inputs}
            is_back_hair = "back" in nl and "hair" in nl and "bounce" not in nl
            is_front_hair = "front" in nl and "hair" in nl and "bounce" not in nl
            is_bounce = "bounce" in nl
            is_acc = any(k in nl for k in ("ear", "neck", "jabot", "tail", "ribbon", "pendant", "accessory"))

            if is_back_hair and "ParamBodyAngleX" not in existing_src:
                inputs.append({"Source": {"Target": "Parameter", "Id": "ParamBodyAngleX"}, "Weight": 36.0, "Type": "X", "Reflect": False})
                inputs.append({"Source": {"Target": "Parameter", "Id": "ParamBodyAngleZ"}, "Weight": 42.0, "Type": "Angle", "Reflect": False})
            elif is_acc and "ParamBodyAngleZ" not in existing_src:
                inputs.append({"Source": {"Target": "Parameter", "Id": "ParamBodyAngleZ"}, "Weight": 35.0, "Type": "Angle", "Reflect": False})

            # Calibrate pendulum vertices to silky slow elastic response (zero high-freq jitter)
            for idx_v, v in enumerate(verts):
                if idx_v == 0:
                    continue
                if is_back_hair:
                    v["Mobility"] = round(min(0.96, max(0.86, float(v.get("Mobility", 0.90)) * 1.03)), 4)
                    v["Delay"] = round(min(1.65, max(0.95, float(v.get("Delay", 1.15)) * 1.08)), 4)
                    v["Acceleration"] = round(min(1.28, max(0.95, float(v.get("Acceleration", 1.05)) * 1.04)), 4)
                elif is_front_hair:
                    v["Mobility"] = round(min(0.95, max(0.86, float(v.get("Mobility", 0.91)) * 1.01)), 4)
                    v["Delay"] = round(min(1.25, max(0.82, float(v.get("Delay", 0.92)) * 1.04)), 4)
                    v["Acceleration"] = round(min(1.36, max(1.00, float(v.get("Acceleration", 1.20)))), 4)
                elif is_bounce:
                    v["Mobility"] = round(min(0.94, float(v.get("Mobility", 0.90)) * 1.02), 4)
                    v["Delay"] = round(min(1.35, max(0.90, float(v.get("Delay", 0.95)) * 1.12)), 4)
                    v["Acceleration"] = round(min(1.30, float(v.get("Acceleration", 1.20)) * 0.96), 4)
                elif is_acc:
                    v["Mobility"] = round(min(0.96, max(0.88, float(v.get("Mobility", 0.90)) * 1.04)), 4)
                    v["Delay"] = round(min(1.30, max(0.85, float(v.get("Delay", 0.95)) * 1.06)), 4)
                    v["Acceleration"] = round(min(1.42, max(1.05, float(v.get("Acceleration", 1.20)) * 1.08)), 4)

            for out in outputs:
                if is_back_hair:
                    out["Scale"] = round(min(1.9, float(out.get("Scale", 1.4)) * 1.12), 4)
                elif is_acc:
                    out["Scale"] = round(min(1.8, float(out.get("Scale", 1.2)) * 1.15), 4)

            ps["Input"] = inputs
            ps["Output"] = outputs
            ps["Vertices"] = verts
            total_in += len(inputs)
            total_out += len(outputs)
            total_v += len(verts)
            tuned += 1

        meta = data.setdefault("Meta", {})
        meta["PhysicsSettingCount"] = len(data.get("PhysicsSettings") or [])
        meta["TotalInputCount"] = total_in
        meta["TotalOutputCount"] = total_out
        meta["VertexCount"] = total_v
        meta["Fps"] = 60
        pj.write_text(json.dumps(data, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return tuned


def inspect_all_pages(client: mcp_proxy.Client, scope: str) -> list:
    items = []
    offset = 0
    for _ in range(30):
        res, _ = client.call("workspace_inspect", {"scope": scope, "offset": offset, "limit": 64})
        items.extend(res.get("items") or [])
        nxt = res.get("next")
        if nxt is None:
            break
        offset = int(nxt)
    return items


def tune_and_export(
    client: mcp_proxy.Client,
    char_id: str,
    psd_path: Path,
    build_root: Path,
    stage_dir: Path,
    preset: str = "r1999",
    promote: bool = True,
    skip_cmo3: bool = False,
) -> Path:
    t0 = time.perf_counter()
    prof: dict[str, float] = {}
    t_step = t0
    def mark(label: str) -> None:
        nonlocal t_step
        now = time.perf_counter()
        prof[label] = round(now - t_step, 2)
        t_step = now

    if not psd_path.exists():
        raise FileNotFoundError(f"Missing PSD for {char_id}: {psd_path}")

    from psd_tools import PSDImage as _PSDImage

    _psd_geom = _PSDImage.open(psd_path)
    _lmap = {l.name: l for l in _psd_geom.descendants() if not l.is_group()}

    print(f"\n================ [{char_id}] Importing {psd_path.name} (preset={preset}, promote={promote}, skip_cmo3={skip_cmo3}) ================", flush=True)
    client.edit(
        "project_import_psd",
        path=str(psd_path.resolve()),
        discard_unsaved=True,
        modifiers="full",
    )
    mark("import_psd")

    all_layers = inspect_all_pages(client, "layers")
    has_lr_arms = any("左腕" in (l.get("name") or "") for l in all_layers) and any("右腕" in (l.get("name") or "") for l in all_layers)
    all_objs = inspect_all_pages(client, "objects")

    mesh_by_name: dict[str, str] = {}
    for o in all_objs:
        tgt = str(o.get("target", ""))
        nm = (o.get("name") or "").strip()
        if tgt.startswith("mesh:") and not tgt.startswith("mesh:modifier:") and nm:
            mid = tgt.split("mesh:", 1)[1]
            if nm in mesh_by_name and mesh_by_name[nm] != mid:
                raise RuntimeError(f"[{char_id}] Duplicate mesh layer name {nm!r}: {mesh_by_name[nm]} vs {mid}")
            mesh_by_name[nm] = mid

    def find_mesh_id(substr: str, exact: bool = False) -> str | None:
        if exact:
            return mesh_by_name.get(substr)
        hit = next(
            (
                o
                for o in all_objs
                if substr in (o.get("name") or "")
                and str(o.get("target", "")).startswith("mesh:")
                and not str(o.get("target", "")).startswith("mesh:modifier:")
            ),
            None,
        )
        return str(hit["target"]).split("mesh:", 1)[1] if hit else None

    # Geometry-derived top-pin gradient for optional separated accessory layers (100% general, zero hardcoded pixels!)
    studio_sim_specs = [
        ("胸前領結", "sim_chest_bow", "cloth", "silk", {"goal": 0.11, "damping": 1.25, "bend": 0.24, "slack": 0.02}),
        ("腰飾", "sim_waist_bow", "cloth", "silk", {"goal": 0.08, "damping": 1.10, "bend": 0.20, "slack": 0.02}),
        ("頭飾流蘇", "sim_hair_tassel", "hair", "fine_hair", {"goal": 0.04, "damping": 0.90, "bend": 0.10, "area": 0.08, "slack": 0.02}),
    ]
    wired_studio_sims: list[str] = []
    for substr, sim_id, sim_kind, mat_preset, mat_ov in studio_sim_specs:
        hit = next((o for o in all_objs if substr in (o.get("name") or "") and str(o.get("target", "")).startswith("mesh:")), None)
        if not hit:
            continue
        lname = (hit.get("name") or "").strip()
        layer_geom = _lmap.get(lname)
        if layer_geom is None:
            raise RuntimeError(f"[{char_id}] Matched accessory mesh {lname!r} not found in PSD layer map")
        w = max(1.0, float(layer_geom.right - layer_geom.left))
        h = max(1.0, float(layer_geom.bottom - layer_geom.top))
        cx = float(layer_geom.left) + 0.5 * w
        p_from = [round(cx, 1), round(float(layer_geom.top) + 0.02 * h, 1)]
        p_to = [round(cx, 1), round(float(layer_geom.top) + 0.18 * h, 1)]
        mesh_id = str(hit["target"]).split("mesh:", 1)[1]
        print(f"[{char_id}] Wiring live XPBD {sim_id} on {mesh_id} ({lname}) pin={p_from}->{p_to}", flush=True)
        client.edit(
            "vertex_group_paint",
            edit={
                "action": "gradient",
                "targets": [mesh_id],
                "kind": "pin",
                "name": f"{sim_id}_pin",
                "mode": "set",
                "strength": 1.0,
                "from": p_from,
                "to": p_to,
            },
        )
        client.edit(
            "simulation_put",
            id=sim_id,
            name=f"{lname} (live)",
            kind=sim_kind,
            targets=[mesh_id],
            material_preset=mat_preset,
            material=mat_ov,
            groups={"pin": f"{sim_id}_pin"},
            auto_bake=True,
        )
        wired_studio_sims.append(sim_id)
        print(f"[{char_id}] Live simulation {sim_id} baked & active!", flush=True)

    back_base_id = find_mesh_id("後髪底座")
    back_l_id = find_mesh_id("後髪左束")
    back_r_id = find_mesh_id("後髪右束")
    wisp_l_id = find_mesh_id("後髪左細絲")
    wisp_r_id = find_mesh_id("後髪右細絲")
    front_id = find_mesh_id("前髪", exact=True)
    bang_l_id = find_mesh_id("左前髪", exact=True)
    bang_r_id = find_mesh_id("右前髪", exact=True)
    side_r_id = find_mesh_id("右横髪")
    side_l_id = find_mesh_id("左横髪")
    highlight_l_id = find_mesh_id("左ハイライト", exact=True)
    highlight_r_id = find_mesh_id("右ハイライト", exact=True)
    if back_l_id and back_r_id:
        client.edit("model_apply_preset", preset="classic_back_hair", sway=False)
        print(f"[{char_id}] Disabled XPBD preset_back_hair & classic sway -> using C2 2-segment Warp pendulums on {back_base_id}, {back_l_id}, {back_r_id}!", flush=True)

    stack_res, _ = client.call("modifier_stack", {})
    entries = stack_res.get("entries", [])
    print(f"[{char_id}] Modifier stack ({len(entries)} entries): {[(e.get('id'), e.get('type')) for e in entries]}", flush=True)

    unknown_types = sorted({str(e.get("type")) for e in entries if str(e.get("type")) not in KNOWN_MODIFIER_TYPES})
    if unknown_types:
        raise RuntimeError(f"[{char_id}] Unknown PSD2Live modifier types encountered (update whitelist explicitly!): {unknown_types}")

    disabled_types_recorded: set[str] = set()
    active_sims_recorded: list[str] = []

    # SPEEDUP (5x compile!): Remove non-whitelisted XPBD simulations (`preset_front_hair`, `preset_back_hair`,
    # `preset_top`, `preset_skirt`) and disabled modifiers in REVERSE order FIRST, BEFORE tuning upstream modifiers!
    # Otherwise every single `modifier_update` on m2..m28 triggers 4 unnecessary XPBD physics re-bakes (~90s wasted!).
    removed_ids: set[str] = set()
    for entry in reversed(entries):
        mid = entry["id"]
        mtype = entry["type"]
        cfg = entry.get("config") or {}
        if mtype == "simulation":
            sid = str(cfg.get("id") or "")
            if sid not in ALLOWED_ACTIVE_SIM_IDS:
                client.edit("modifier_remove", id=mid)
                removed_ids.add(mid)
                print(f"[{char_id}] Pre-removed non-whitelisted XPBD {mid} ({sid!r})", flush=True)
            else:
                active_sims_recorded.append(sid)
        elif mtype in REQUIRED_DISABLED_MODIFIERS:
            client.edit("modifier_remove", id=mid)
            removed_ids.add(mid)
            disabled_types_recorded.add(mtype)
            print(f"[{char_id}] Pre-removed disabled modifier {mid} ({mtype})", flush=True)
        elif mtype == "outfit.ribbons" and wired_studio_sims:
            client.edit("modifier_remove", id=mid)
            removed_ids.add(mid)
            disabled_types_recorded.add(mtype)
            print(f"[{char_id}] Pre-removed {mid} (outfit.ribbons) in favor of live XPBD simulations", flush=True)
    mark("preremove_sims")

    for entry in entries:
        mid = entry["id"]
        if mid in removed_ids:
            continue
        mtype = entry["type"]
        cfg = json.loads(json.dumps(entry.get("config") or {}))
        changed = False

        if mtype == "face/fitted":
            if preset == "r1999":
                cfg["strength"] = 0.54
                vals = cfg.setdefault("values", {})
                vals.update(
                    {
                        "turn": 34.0,
                        "look": 62.0,
                        "depth": 85.0,
                        "cornerRoll": -45.0,
                        "backParallax": -22.0,
                        "hairFollow": 50.0,
                        "accessory": 44.0,
                    }
                )
                if isinstance(cfg.get("tuning"), dict):
                    cfg["tuning"].update(
                        {
                            "headShellTurn": 0.72,
                            "headShellCrown": 0.22,
                            "headShellTilt": 0.65,
                        }
                    )
            else:
                cfg["strength"] = 0.65
                vals = cfg.setdefault("values", {})
                vals.update(
                    {
                        "turn": 34.0,
                        "look": 62.0,
                        "depth": 85.0,
                        "cornerRoll": -55.0,
                        "backParallax": -55.0,
                        "hairFollow": 45.0,
                        "accessory": 30.0,
                    }
                )
                if isinstance(cfg.get("tuning"), dict):
                    cfg["tuning"].update({"headShellTurn": 0.70, "headShellCrown": 0.18, "headShellTilt": 0.60})
            changed = True
        elif mtype == "body/legacy":
            cfg["strength"] = 0.84 if preset == "r1999" else 0.75
            if preset == "r1999" and isinstance(cfg.get("tuning"), dict):
                cfg["tuning"].update({"breathLift": 8.5, "breathWiden": 5.5, "bodyZDegrees": 5.5, "turnDegrees": 12.0})
            changed = True
        elif mtype == "hair":
            vals = cfg.setdefault("values", {})
            vals["swing"] = 72.0 if preset == "r1999" else 52.0
            vals["softness"] = 68.0 if preset == "r1999" else 45.0
            if isinstance(cfg.get("tuning"), dict):
                cfg["tuning"].update({"backHairTurn": 0.52, "backHairTilt": -0.18, "hairRollHold": 30.0})
            changed = True
        elif mtype == "eye/fitted":
            vals = cfg.setdefault("values", {})
            vals["lowerShare"] = 14.0
            vals["roundness"] = 72.0
            vals["lashSquash"] = 25.0
            changed = True
        elif mtype == "eye.gaze-lid":
            cfg.setdefault("values", {})["follow"] = 12.0
            changed = True
        elif mtype == "eye.aftershock":
            cfg.setdefault("values", {})["softness"] = 30.0
            changed = True
        elif mtype == "mouth/fitted":
            vals = cfg.setdefault("values", {})
            vals["narrow"] = 18.0
            vals["early"] = 32.0
            vals["inside"] = 50.0
            vals["form"] = 58.0
            changed = True
        elif mtype == "mouth.cheek-lid":
            cfg.setdefault("values", {})["strength"] = 55.0
            changed = True
        elif mtype == "outfit.ribbons":
            cfg.setdefault("values", {})["swing"] = 68.0 if preset == "r1999" else 52.0
            changed = True
        elif mtype == "expression.cheek":
            cfg.setdefault("values", {})["strength"] = 0.0
            changed = True

        if changed:
            client.edit("modifier_update", id=mid, type=mtype, config=cfg)
            print(f"[{char_id}] Tuned {mid} ({mtype}) OK", flush=True)
    mark("tune_modifiers")

    _face_h = max(80, (_lmap["顔"].bottom - _lmap["顔"].top)) if "顔" in _lmap else 180
    _hair_h = max([(_lmap[nm].bottom - _lmap[nm].top) for nm in ("後髪右束", "後髪左束", "後髪") if nm in _lmap] or [0])
    long_hair = (_hair_h / _face_h) >= 1.85
    bm_l, bm_r, bsoft = (0.072, 0.075, 0.38) if long_hair else (0.062, 0.065, 0.42)
    hair_swings = [
        (back_base_id, "swing_back_base", "Back Hair Center Backing", 0.30, 0.0, 0.028, 0.01, 0.50, 0.25, False),
        (back_l_id, "swing_back_l", "Back Hair Left (crown-to-tip)", 0.22, 3.0, bm_l, 0.022, bsoft, 0.10, True),
        (back_r_id, "swing_back_r", "Back Hair Right (crown-to-tip)", 0.22, -3.0, bm_r, 0.022, bsoft, 0.10, True),
        (wisp_l_id, "swing_wisp_l", "Outer Wisp Left (feathery)", 0.04, 10.0, 0.13, 0.04, 0.34, 0.0, False),
        (wisp_r_id, "swing_wisp_r", "Outer Wisp Right (feathery)", 0.04, -12.0, 0.13, 0.04, 0.34, 0.0, False),
        (front_id, "swing_front", "Center Front Bangs (seamless)", 0.14, 0.0, 0.092, 0.028, 0.35, 0.18, True),
        (bang_l_id, "swing_bang_l", "Artisan Bang Cluster Left", 0.09, -2.2, 0.108, 0.032, 0.33, 0.11, True),
        (bang_r_id, "swing_bang_r", "Artisan Bang Cluster Right", 0.09, 2.2, 0.105, 0.032, 0.33, 0.11, True),
        (side_r_id, "swing_side_r", "Side Tendril Right (detached)", 0.04, 4.0, 0.125, 0.035, 0.32, 0.05, True),
        (side_l_id, "swing_side_l", "Side Tendril Left (detached)", 0.04, -4.0, 0.130, 0.035, 0.32, 0.05, True),
    ]
    for mid, sw_id, sw_name, off_along, tilt_deg, mag_x, lift_x, soft_x, par_x, add_vert in hair_swings:
        if not mid:
            continue
        motions = [
            {
                "kind": "lateral",
                "segments": 2,
                "magnitude": mag_x,
                "lift": lift_x,
                "softness": soft_x,
                "parallel": par_x,
            }
        ]
        if add_vert:
            v_mag, v_soft = (0.062, 0.66) if sw_id == "swing_front" else (0.048, 0.70)
            motions.append({"kind": "vertical", "segments": 1, "magnitude": v_mag, "softness": v_soft})
        client.edit(
            "swing_put",
            id=sw_id,
            name=sw_name,
            targets=[mid],
            preset="hair",
            fulcrum="top",
            offset_along=off_along,
            tilt=tilt_deg,
            physics_enabled=False,
            motions=motions,
        )
        print(f"[{char_id}] Wired C2 2-segment hair swing {sw_id} on {mid} OK!", flush=True)

    for ear_sub, sw_id, sw_name in (
        ("左耳飾", "swing_ear_l", "Left Drop Earring"),
        ("右耳飾", "swing_ear_r", "Right Drop Earring"),
    ):
        ear_mid = find_mesh_id(ear_sub)
        if ear_mid:
            ear_obj, _ = client.call("workspace_inspect", {"scope": "objects", "target": f"mesh:{ear_mid}"})
            ear_axes = ear_obj.get("axes") or {}
            if ear_axes:
                ax_names = list(ear_axes.keys())
                combos = list(itertools.product(*(ear_axes[k] for k in ax_names)))
                for off in range(0, len(combos), 120):
                    batch = [
                        {"op": "reset", "target": f"mesh:{ear_mid}", "key": dict(zip(ax_names, vals)), "to": "rest"}
                        for vals in combos[off : off + 120]
                    ]
                    client.edit("keyform_apply", changes=batch)
                print(f"[{char_id}] Reset {len(combos)} direct styled-turn keyforms on {ear_mid} ({ear_sub})!", flush=True)
            client.edit(
                "swing_put",
                id=sw_id,
                name=sw_name,
                targets=[ear_mid],
                preset="accessory",
                fulcrum="top",
                offset_along=0.0,
                physics_enabled=True,
                motions=[{"kind": "lateral", "segments": 1, "magnitude": 0.065, "lift": 0.015, "softness": 0.22}],
            )
            print(f"[{char_id}] Wired top-pinned earring pendulum {sw_id} on {ear_mid} OK!", flush=True)

    for acc_sub, sw_id, sw_name, mag, soft in (
        ("首飾", "swing_neckwear", "Neck Pendant / Cravat Sway", 0.055, 0.34),
        ("胸飾", "swing_jabot", "Chest Ribbon / Jabot Sway", 0.060, 0.38),
    ):
        acc_mid = find_mesh_id(acc_sub, exact=True)
        if acc_mid:
            client.edit(
                "swing_put",
                id=sw_id,
                name=sw_name,
                targets=[acc_mid],
                preset="accessory",
                fulcrum="top",
                offset_along=0.05,
                physics_enabled=True,
                motions=[{"kind": "lateral", "segments": 1, "magnitude": mag, "lift": 0.012, "softness": soft}],
            )
            print(f"[{char_id}] Wired top-pinned accessory pendulum {sw_id} on {acc_mid} OK!", flush=True)

    tail_mid = find_mesh_id("尻尾", exact=True)
    if tail_mid:
        client.edit(
            "swing_put",
            id="swing_tail",
            name="Tail Sway",
            targets=[tail_mid],
            preset="accessory",
            fulcrum="top",
            offset_along=0.08,
            physics_enabled=True,
            motions=[{"kind": "lateral", "segments": 2, "magnitude": 0.075, "lift": 0.02, "softness": 0.42}],
        )
        print(f"[{char_id}] Wired universal tail swing pendulum swing_tail on {tail_mid} OK!", flush=True)

    if has_lr_arms:
        for side_tag, mesh_id, swing_id, px_id, py_id in (
            ("Left", "ArtMeshHandwearL", "swing_arm_l", "ParamHandLX", "ParamHandLY"),
            ("Right", "ArtMeshHandwearR", "swing_arm_r", "ParamHandRX", "ParamHandRY"),
        ):
            m_info, _ = client.call("workspace_inspect", {"scope": "objects", "target": f"mesh:{mesh_id}"})
            hang_warp = m_info.get("parent")
            if not hang_warp:
                continue
            client.edit(
                "swing_put",
                id=swing_id,
                name=f"{side_tag} Arm & Hand Gesture",
                targets=[hang_warp],
                fulcrum="top",
                offset_along=0.28,
                physics_enabled=False,
                motions=[
                    {
                        "kind": "lateral",
                        "segments": 1,
                        "parameters": [px_id],
                        "magnitude": 0.16,
                        "lift": 0.12,
                        "softness": 0.65,
                        "parallel": 0.15,
                    },
                    {
                        "kind": "vertical",
                        "segments": 1,
                        "parameters": [py_id],
                        "magnitude": 0.14,
                        "softness": 0.65,
                    },
                ],
            )
            print(f"[{char_id}] Wired studio arm swing {swing_id} on {hang_warp} -> {px_id}, {py_id} OK!", flush=True)

    mark("swings")
    # Audit final modifier stack before baking:
    # Remove disabled/failed entries in reverse order, verify every surviving entry is ACTIVE and whitelisted,
    # then bake the full active stack into ordinary authored rig content via `modifier_apply(prefix)` so
    # subsequent BlendShape deletions on `顔`/`頬紅` cannot be re-injected by `mouth.vowel`!
    stack_res, _ = client.call("modifier_stack", {})
    pre_entries = stack_res.get("entries", [])
    for e in reversed(pre_entries):
        if e.get("status") != "active" or not e.get("enabled", True):
            client.edit("modifier_remove", id=e["id"])

    stack_res, _ = client.call("modifier_stack", {})
    active_entries = stack_res.get("entries", [])
    bad_entries = [(e["id"], e["type"], e.get("status"), e.get("error")) for e in active_entries if e.get("status") != "active"]
    if bad_entries:
        raise RuntimeError(f"[{char_id}] Non-active modifiers survived cleanup: {bad_entries}")

    surviving_sims = [
        str((e.get("config") or {}).get("id") or "")
        for e in active_entries
        if e.get("type") == "simulation"
    ]
    bad_sims = [s for s in surviving_sims if s not in ALLOWED_ACTIVE_SIM_IDS]
    if bad_sims:
        raise RuntimeError(f"[{char_id}] Unapproved active simulations survived cleanup: {bad_sims}")

    active_modifier_summary = [{"id": e["id"], "type": e["type"]} for e in active_entries]
    if active_entries:
        last_id = active_entries[-1]["id"]
        client.edit("modifier_apply", id=last_id, scope="prefix")
        print(f"[{char_id}] Baked {len(active_entries)} active modifiers via modifier_apply({last_id}, prefix) OK!", flush=True)
    mark("modifier_apply")

    # Densify `上衣` (`ArtMeshTopwear`) interior triangulation AFTER `modifier_apply`!
    # Running `layer_mesh_rebuild` before `modifier_apply` triggers `MaterializedMeshRebuild` while `mouth/fitted`
    # is unbaked and collapses layered lip skin; running it post-bake remeshes ONLY `ArtMeshTopwear` while preserving
    # 100% of baked `MouthSkinField` plump lip geometry!
    for lyr in all_layers:
        lname_m = (lyr.get("name") or "").strip()
        if lname_m in ("上衣", "上衣2", "外套後擺", "外套前襟"):
            client.edit(
                "layer_mesh_update",
                layer_id=lyr["id"],
                changes={
                    "outerMargin": 4.0,
                    "interiorDensity": 92.0,
                    "maxEdgeDistance": 8.0,
                    "fillParameters": {"poisson": {"edgeRatio": 1.15, "gradation": 0.25}},
                },
            )
            client.edit("layer_mesh_rebuild", layer_id=lyr["id"])
            print(f"[{char_id}] Post-bake densified `{lname_m}` ({lyr['id']}) mesh (outerMargin=4, interiorDensity=92, maxEdgeDistance=8) OK!", flush=True)
        elif lname_m in ("腕", "腕L", "腕R", "右腕", "左腕"):
            # Pad arm/sleeve boundary by 5px so coarse default triangulation chords never slice off rounded
            # sleeveless armpit lobes, tucked sockets, or slender glove fingers at rest or during swing!
            client.edit(
                "layer_mesh_update",
                layer_id=lyr["id"],
                changes={
                    "outerMargin": 5.0,
                    "maxEdgeDistance": 12.0,
                    "interiorDensity": 78.0,
                },
            )
            client.edit("layer_mesh_rebuild", layer_id=lyr["id"])
            print(f"[{char_id}] Post-bake padded `{lname_m}` ({lyr['id']}) mesh (outerMargin=5, interiorDensity=78, maxEdgeDistance=12) OK!", flush=True)
        elif lname_m in ("後髪左束", "後髪右束", "後髪"):
            # Wrap thin outer curved wispy strands (e.g. twin-tail flyaways) inside clean padded triangles so coarse
            # boundary chords NEVER slice off delicate hair curves at rest or break them into slivers during swing!
            client.edit(
                "layer_mesh_update",
                layer_id=lyr["id"],
                changes={
                    "outerMargin": 5.0,
                    "maxEdgeDistance": 10.0,
                    "interiorDensity": 76.0,
                    "wrap": 10.0,
                },
            )
            client.edit("layer_mesh_rebuild", layer_id=lyr["id"])
            print(f"[{char_id}] Post-bake wrapped `{lname_m}` ({lyr['id']}) mesh (outerMargin=5, maxEdgeDistance=10, wrap=10) OK!", flush=True)
    mark("remesh_topwear")

    # Fail-fast semantic face/blush resolution (NEVER fall back to `"ArtMeshFace"` if `顔` is missing!)
    face_skin_id = find_mesh_id("顔", exact=True)
    if not face_skin_id:
        raise RuntimeError(f"[{char_id}] Required face skin layer `顔` not found in PSD2Live objects!")
    blush_id = find_mesh_id("頬紅", exact=True) or find_mesh_id("頬紅")
    if blush_id and blush_id == face_skin_id:
        raise RuntimeError(f"[{char_id}] Face skin `顔` and blush `頬紅` resolved to the same mesh {face_skin_id}!")

    # Bind localized cheekbone blush (`頬紅`) opacity to ParamCheek (0 -> 0.0, 1 -> 0.85) on baked rig!
    # (`keyform_apply op=set` creates the ParamCheek opacity track automatically on the mesh.)
    if blush_id:
        client.edit(
            "keyform_apply",
            changes=[
                {"op": "set", "target": f"mesh:{blush_id}", "key": {"ParamCheek": 0.0}, "channels": {"opacity": 0.0}},
                {"op": "set", "target": f"mesh:{blush_id}", "key": {"ParamCheek": 1.0}, "channels": {"opacity": 0.85}},
            ],
        )
        print(f"[{char_id}] Bound localized cheekbone blush {blush_id} opacity(ParamCheek: 0->0.0, 1->0.85) OK!", flush=True)

    # Preserve PSD2Live's native `mouth/fitted` opacity & geometry (exact golden_v5_20261127 behavior, with post-bake `上衣` keeping MouthSkinField 100% intact).

    # Surgically strip EVERY mouth/vowel/capture/jaw BlendShape and grid binding on `顔` and `頬紅` AFTER bake!
    # Batched into a single `keyform_apply` edit instead of 36 sequential round-trips!
    all_params = inspect_all_pages(client, "parameters")
    existing_param_ids = {p["id"] for p in all_params}
    deleted_by_target: dict[str, list[str]] = {}
    batch_del_changes: list[dict] = []
    for tid in [face_skin_id] + ([blush_id] if blush_id else []):
        del_list = [pname for pname in MOUTH_FACE_LOCK_PARAMS if pname in existing_param_ids]
        deleted_by_target[tid] = del_list
        for pname in del_list:
            batch_del_changes.append({"op": "delete", "target": f"mesh:{tid}", "parameter": pname})
    if batch_del_changes:
        client.edit("keyform_apply", changes=batch_del_changes)
        for tid, del_list in deleted_by_target.items():
            print(f"[{char_id}] Batched-deleted {len(del_list)} mouth/vowel/capture bindings on {tid}", flush=True)
    mark("face_lock_batched")

    face_obj_after, _ = client.call("workspace_inspect", {"scope": "objects", "target": f"mesh:{face_skin_id}"})
    remaining_face_axes = list((face_obj_after.get("axes") or {}).keys())
    leaked_mouth_axes = [a for a in remaining_face_axes if a in MOUTH_FACE_LOCK_PARAMS]
    if leaked_mouth_axes:
        raise RuntimeError(f"[{char_id}] Mouth axes leaked on {face_skin_id} after delete: {leaked_mouth_axes}")

    # Export web, vtube-studio (needed by Stage B .moc3 gate), and optionally cmo3
    char_build = build_root / char_id
    export_specs = [("web", "web"), ("vtube-studio", "vts")]
    if not skip_cmo3:
        export_specs.append(("cmo3", "cmo3"))
    for target, sub in export_specs:
        out_dir = char_build / sub
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res = client.edit(
            "project_export_target",
            target=target,
            output_directory=str(out_dir.resolve()),
        )
        mark(f"export_{sub}")
        print(f"[{char_id}] Exported {target} -> {out_dir} ({res.get('files', []) if isinstance(res, dict) else ''})", flush=True)

    web_p2lrts = list((char_build / "web").glob("*.p2lrt"))
    assert web_p2lrts, f"No .p2lrt exported for {char_id}"
    p2lrt_path = web_p2lrts[0]
    moc3_paths = list((char_build / "vts").glob("*.moc3"))
    assert moc3_paths, f"No .moc3 exported for {char_id}"
    moc3_path = moc3_paths[0]

    # Inject PaintedMorph (real artist-painted 3D open mouth + co-registered geometric morph from exact closed mouth)
    route_b_root = Path(__file__).resolve().parent
    reg_chars = json.loads((route_b_root / "characters.json").read_text("utf-8")).get("characters") or []
    char_cfg = next((c for c in reg_chars if c.get("id") == char_id), None)
    mouth_engine = "native"
    painted_morph_info: dict | None = None
    if char_cfg and char_cfg.get("open_mouth_png"):
        sys.path.insert(0, str(route_b_root))
        from painted_morph_mouth import inject_painted_morph_p2lrt

        orig_p = route_b_root / char_cfg["orig"]
        open_p = route_b_root / char_cfg["open_mouth_png"]
        st_head = route_b_root / char_cfg["seethrough_head_dir"] if char_cfg.get("seethrough_head_dir") else None
        st_dir = route_b_root / char_cfg["seethrough_dir"] if char_cfg.get("seethrough_dir") else None
        pm_res = inject_painted_morph_p2lrt(
            in_p2lrt=p2lrt_path,
            out_p2lrt=p2lrt_path,
            orig_path=orig_p,
            psd_path=psd_path,
            open_mouth_path=open_p,
            seethrough_head_dir=st_head,
            seethrough_dir=st_dir,
        )
        if not pm_res.get("tri_ok_all") or float(pm_res.get("max_rt_err_px", 99.0)) > 0.05:
            raise RuntimeError(f"[{char_id}] PaintedMorph failed geometric invariant: {pm_res}")
        def _rel_repo(p: Path) -> str:
            rp = p.resolve()
            try:
                return rp.relative_to(route_b_root).as_posix()
            except ValueError:
                return rp.name

        mouth_engine = "painted_morph"
        painted_morph_info = {
            **pm_res,
            "open_mouth_png": _rel_repo(open_p),
            "open_mouth_sha256": sha256_file(open_p),
        }
        print(f"[{char_id}] Injected PaintedMorph into {p2lrt_path.name}: {pm_res}", flush=True)
    mark("painted_morph")

    # Hash compiler tree (compile_tuned_live2d + PaintedMorph modules) for run_workflow freshness
    h_tree = hashlib.sha256()
    for p_mod in sorted(
        [
            route_b_root / "compile_tuned_live2d.py",
            route_b_root / "painted_morph_mouth.py",
            route_b_root / "p2lrt_codec.py",
            route_b_root / "mouth_seam.py",
        ]
    ):
        if p_mod.is_file():
            h_tree.update(str(p_mod.relative_to(route_b_root)).encode("utf-8"))
            h_tree.update(b"\0")
            h_tree.update(sha256_file(p_mod).encode("ascii"))
            h_tree.update(b"\n")
    compiler_tree_sha = h_tree.hexdigest()

    # Build semantic rig manifest (consumed by stage/index.html + verify_pipeline_gate.py -> ZERO ArtMeshFace* guessing!)
    psd_manifest_path = psd_path.with_suffix(".build_manifest.json")
    roles = {
        "face_skin": face_skin_id,
        "blush": blush_id,
        "neck": find_mesh_id("首", exact=True),
        "topwear": find_mesh_id("上衣", exact=True),
        "bottomwear": find_mesh_id("下装", exact=True),
        "front_hair": front_id,
        "bang_hair_l": bang_l_id,
        "bang_hair_r": bang_r_id,
        "side_hair_l": side_l_id,
        "side_hair_r": side_r_id,
        "back_hair_base": back_base_id,
        "back_hair_l": back_l_id,
        "back_hair_r": back_r_id,
        "back_hair_wisp_l": wisp_l_id,
        "back_hair_wisp_r": wisp_r_id,
        "eye_highlight_l": highlight_l_id,
        "eye_highlight_r": highlight_r_id,
        "mouth_close": find_mesh_id("閉口", exact=True),
        "mouth_cavity": find_mesh_id("口腔", exact=True),
        "mouth_upper_lip": find_mesh_id("上唇", exact=True),
        "mouth_lower_lip": find_mesh_id("下唇", exact=True),
        "ear_l": find_mesh_id("左耳", exact=True),
        "ear_r": find_mesh_id("右耳", exact=True),
        "earwear_l": find_mesh_id("左耳飾", exact=True),
        "earwear_r": find_mesh_id("右耳飾", exact=True),
        "neckwear": find_mesh_id("首飾", exact=True),
        "jabot": find_mesh_id("胸飾", exact=True),
        "headwear": find_mesh_id("頭飾", exact=True),
        "headwear_l": find_mesh_id("左頭飾", exact=True),
        "headwear_r": find_mesh_id("右頭飾", exact=True),
        "handwear": find_mesh_id("腕", exact=True),
        "tail": find_mesh_id("尻尾", exact=True),
        "back_cape": find_mesh_id("外披", exact=True),
        "coat_back": find_mesh_id("外套後擺", exact=True),
        "coat_front": find_mesh_id("外套前襟", exact=True),
        "chest_bow_ribbon": find_mesh_id("胸前領結 ribbon", exact=True) or find_mesh_id("胸前領結"),
        "waist_bow_ribbon": find_mesh_id("腰飾 ribbon", exact=True) or find_mesh_id("腰飾"),
    }
    psd_manifest_data = json.loads(psd_manifest_path.read_text("utf-8")) if psd_manifest_path.exists() else {}
    def _rel_path(p: Path) -> str:
        rp = p.resolve()
        try:
            return rp.relative_to(route_b_root).as_posix()
        except ValueError:
            return rp.name

    rig_manifest = {
        "schema": "route_b_rig_manifest/1",
        "char_id": char_id,
        "preset": preset,
        "compiler_sha256": sha256_file(Path(__file__).resolve()),
        "compiler_tree_sha256": compiler_tree_sha,
        "mouth_engine": mouth_engine,
        "painted_morph": painted_morph_info,
        "bust_physics": bool(psd_manifest_data.get("bust_physics", True)),
        "bust_cups": (psd_manifest_data.get("bust_cups") or None) if psd_manifest_data.get("bust_physics", True) else None,
        "psd": _rel_path(psd_path),
        "psd_sha256": sha256_file(psd_path),
        "psd_manifest_sha256": sha256_file(psd_manifest_path) if psd_manifest_path.exists() else None,
        "p2lrt": _rel_path(p2lrt_path),
        "p2lrt_sha256": sha256_file(p2lrt_path),
        "moc3": _rel_path(moc3_path),
        "moc3_sha256": sha256_file(moc3_path),
        "parameter_count": len(all_params),
        "roles": roles,
        "mesh_by_layer_name": mesh_by_name,
        "disabled_modifiers": sorted(disabled_types_recorded),
        "active_modifiers_baked": active_modifier_summary,
        "active_simulations": surviving_sims,
        "face_lock_deleted_params": deleted_by_target,
        "remaining_face_axes": remaining_face_axes,
    }
    rig_manifest_path = char_build / f"{char_id}.rig_manifest.json"
    rig_manifest_path.write_text(json.dumps(rig_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{char_id}] Wrote rig manifest -> {rig_manifest_path}", flush=True)

    # Enhance VTS Physics3 chains & package VTS zip cleanly
    n_phys3 = enhance_vts_physics3(char_build / "vts")
    print(f"[{char_id}] Enhanced {n_phys3} VTS Physics3 chains in {(char_build / 'vts').name}", flush=True)
    patch_vtube_screen_buttons(char_build / "vts")
    zip_directory(char_build / "vts", build_root / f"{char_id}-vtubestudio.zip", char_id)
    mark("vts_zip")

    if promote:
        from p2lrt_codec import optimize_p2lrt
        tmp_opt = stage_dir / f".{char_id}.p2lrt.opt.tmp"
        rep_opt = optimize_p2lrt(p2lrt_path, tmp_opt, max_tex_dim=4096, webp_quality=92, compress_chunks=True)
        os.replace(tmp_opt, stage_dir / f"{char_id}.p2lrt")
        atomic_copy(rig_manifest_path, stage_dir / f"{char_id}.rig_manifest.json")
        # Always refresh `stage/manifest.json` `.p2lrt` SHA-256 hash on promote so 7-day CDN/browser caches bust immediately!
        man_p = stage_dir / "manifest.json"
        if man_p.exists():
            new_h = hashlib.sha256((stage_dir / f"{char_id}.p2lrt").read_bytes()).hexdigest()[:10]
            man_entries = json.loads(man_p.read_text("utf-8"))
            for me in man_entries:
                if me.get("id") == char_id:
                    me["hash"] = new_h
            man_p.write_text(json.dumps(man_entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[{char_id}] Atomically promoted WebP-optimized .p2lrt ({rep_opt['opt_bytes']/1048576:.2f}MB) + .rig_manifest.json -> {stage_dir}",
            flush=True,
        )
    else:
        print(f"[{char_id}] Staging-only build (--no-promote): waiting for verify_pipeline_gate.py --promote", flush=True)

    print(f"[{char_id}] [PROFILE] {json.dumps(prof)}", flush=True)
    print(f"[{char_id}] Done in {time.perf_counter() - t0:.1f}s!", flush=True)
    return rig_manifest_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", nargs="+", default=["r1999_malachite", "r1999_quicksilver", "r1999_bohemian"])
    ap.add_argument("--preset", default="r1999")
    ap.add_argument("--no-promote", action="store_true", help="Write only to route_b/build; promote via verify_pipeline_gate.py --promote")
    ap.add_argument("--skip-cmo3", action="store_true", help="Skip .cmo3 export (keeps web .p2lrt and vts .moc3)")
    args = ap.parse_args()

    port = pick_free_port()
    token = secrets.token_urlsafe(32)
    store_dir = Path(tempfile.mkdtemp(prefix="p2l_mcp_"))
    t_jvm = time.perf_counter()
    proc = subprocess.Popen(
        [str(CLI), "mcp", "--port", str(port), "--token", token, "--store", str(store_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        endpoint = f"http://127.0.0.1:{port}/mcp"
        t_start = time.time()
        while time.time() - t_start < 40:
            line = proc.stdout.readline()
            if not line:
                break
            print("[mcp]", line.rstrip(), flush=True)
            if "endpoint" in line.lower() or "http://" in line:
                break
        print(f"[PROFILE] jvm_mcp_boot={time.perf_counter() - t_jvm:.2f}s", flush=True)
        os.environ["PSD2LIVE_MCP_ENDPOINT"] = endpoint
        os.environ["PSD2LIVE_MCP_TOKEN"] = token
        mcp_proxy.ENDPOINT = endpoint

        with mcp_proxy.Client(endpoint=endpoint, token=token) as client:
            for ch in args.chars:
                tune_and_export(
                    client,
                    ch,
                    WS / "route_b/psd" / f"{ch}.psd",
                    WS / "route_b/build",
                    WS / "route_b/stage",
                    preset=args.preset,
                    promote=not args.no_promote,
                    skip_cmo3=args.skip_cmo3,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(store_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
