#!/usr/bin/env python3
"""
Route B 3-Stage Anti-Regression Gate (Stage A: PSD, Stage B: .moc3 / Rig Manifest, Stage C: Playwright Live WebGPU).

Usage:
  ./v4_proto/psd2live-char/.venv/bin/python route_b/verify_pipeline_gate.py --chars r1999_malachite r1999_quicksilver r1999_bohemian --promote
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from psd_tools import PSDImage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visual_critic
from p2lrt_codec import optimize_p2lrt

WS = Path(os.environ.get("LIVE2D_WS", str(Path(__file__).resolve().parent.parent)))
JAVA_BIN = Path("/opt/homebrew/opt/openjdk@21/bin/java")
UMAMO_CP = str(WS / "v4_proto/psd2live-char/app/PSD2Live.app/Contents/app/*")
MOC3_AUDIT_JAVA = WS / "route_b/tools/Moc3Audit.java"
BASE_URL = "http://127.0.0.1:8798"

MOUTH_LOCK_PARAMS = frozenset(
    {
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
    }
)
REQUIRED_MOUTH_BS_PARAMS = ("ParamA", "ParamI", "ParamU", "ParamE", "ParamO", "ParamMouthFunnel", "ParamMouthPuckerWiden")
ALLOWED_ACTIVE_SIM_IDS = frozenset({"sim_chest_bow", "sim_waist_bow", "sim_hair_tassel"})
REQUIRED_DISABLED_MODIFIERS = frozenset(
    {"eye.see-through", "brow.see-through", "mouth.jaw", "mouth.spring", "mouth.outline", "expression.gloom", "body.bust"}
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


def get_chromium() -> str:
    hits = sorted(
        glob.glob(
            str(
                Path.home()
                / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"
            )
        )
    )
    if not hits:
        raise RuntimeError("No Playwright chromium_headless_shell found in ~/Library/Caches/ms-playwright")
    return hits[-1]


def load_font(size: int = 18):
    for p in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def check(cond: bool, msg: str, errors: list[str]) -> None:
    if not cond:
        errors.append(msg)


def run_stage_a(char_id: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    psd_path = WS / "route_b/psd" / f"{char_id}.psd"
    man_path = psd_path.with_suffix(".build_manifest.json")
    check(psd_path.exists(), f"[{char_id}][A] Missing PSD: {psd_path}", errors)
    check(man_path.exists(), f"[{char_id}][A] Missing build manifest: {man_path}", errors)
    if errors:
        return errors, {}

    man = json.loads(man_path.read_text("utf-8"))
    actual_psd_sha = sha256_file(psd_path)
    check(man.get("psd_sha256") == actual_psd_sha, f"[{char_id}][A] PSD SHA mismatch vs build_manifest.json", errors)

    branches = man.get("branches") or {}
    mouth_mode_act = branches.get("mouth_mode_actual")
    check(
        branches.get("mouth_mode_requested") == mouth_mode_act and mouth_mode_act == "painted",
        f"[{char_id}][A] Mouth mode drift: {branches.get('mouth_mode_requested')} -> {mouth_mode_act} (expected 'painted')",
        errors,
    )
    check(bool(branches.get("dual_scale_active")), f"[{char_id}][A] Dual-scale head upgrade inactive", errors)
    inputs = man.get("inputs") or {}
    if inputs.get("back_hair_clean_png"):
        check(branches.get("back_hair_mode") == "clean_inpaint", f"[{char_id}][A] Back hair mode is {branches.get('back_hair_mode')}, expected clean_inpaint", errors)
    check(not branches.get("synth_sclera"), f"[{char_id}][A] Unexpected synth_sclera=True", errors)

    inv = man.get("invariants") or {}
    check(bool(inv.get("face_rgb_unchanged_after_mouth")), f"[{char_id}][A] Face RGB mutated after mouth build!", errors)

    req_inputs = [
        ("orig", "orig_sha256"),
        ("open_mouth_png", "open_mouth_sha256"),
    ]
    if inputs.get("back_hair_clean_png"):
        req_inputs.append(("back_hair_clean_png", "back_hair_clean_sha256"))
    for k_path, k_sha in req_inputs:
        p_str = inputs.get(k_path)
        check(bool(p_str) and Path(p_str).exists(), f"[{char_id}][A] Missing manifest input {k_path}: {p_str}", errors)
        if p_str and Path(p_str).exists():
            check(sha256_file(Path(p_str)) == inputs.get(k_sha), f"[{char_id}][A] Input SHA mismatch for {k_path}", errors)

    # Pixel invariants from PSD layers
    psd = PSDImage.open(psd_path)
    lmap = {l.name: l for l in psd.descendants() if not l.is_group()}
    for req_layer in ("顔", "口腔", "下唇", "上唇", "閉口", "前髪", "後髪底座", "後髪左束", "後髪右束"):
        check(req_layer in lmap, f"[{char_id}][A] Missing required PSD layer `{req_layer}`", errors)

    metrics: dict = {"psd_sha256": actual_psd_sha, "layer_count": len(lmap)}

    # Anti-regression topological coherence check on all front/side hair strand layers:
    # Forbids detached cheek/ear curl-tip orphan islands that split away from their parent lock during sway!
    from scipy import ndimage as _ndi

    W_h, H_h = psd.width, psd.height
    fh_union_m = np.zeros((H_h, W_h), dtype=bool)
    strand_canvases: dict[str, np.ndarray] = {}
    for sname in ("前髪", "左前髪", "右前髪", "左横髪", "右横髪"):
        if sname in lmap:
            sl = lmap[sname]
            sc = np.zeros((H_h, W_h, 4), dtype=np.uint8)
            if sl.right > sl.left and sl.bottom > sl.top:
                sc[sl.top : sl.bottom, sl.left : sl.right] = np.asarray(sl.composite().convert("RGBA"))
            strand_canvases[sname] = sc
            fh_union_m |= sc[..., 3] > 32
    if np.any(fh_union_m) and len(strand_canvases) >= 2:
        u_ys = np.where(fh_union_m)[0]
        crown_y0 = int(u_ys.min())
        hair_span = max(120, int(u_ys.max()) - crown_y0)
        # Identify genuinely separate components in the union front_hair silhouette itself (e.g. detached sideburn)
        u_lbl, u_n = _ndi.label(fh_union_m)
        orphan_hair_islands: list[str] = []
        for sname, sc in strand_canvases.items():
            smask = sc[..., 3] > 32
            if not np.any(smask):
                continue
            slbl, sn = _ndi.label(smask)
            if sn <= 1:
                continue
            areas = [(i, int((slbl == i).sum())) for i in range(1, sn + 1)]
            main_i = max(areas, key=lambda t: t[1])[0]
            for cid_i, area_i in areas:
                if cid_i == main_i or area_i < 28:
                    continue
                comp_m = slbl == cid_i
                cy_top = int(np.where(comp_m)[0].min())
                # Allow large upper-crown root lobes anchored near top of head
                if area_i >= 4500 and cy_top <= crown_y0 + int(0.20 * hair_span):
                    continue
                # Allow ONLY if this island is an entire disconnected component in fh_union_m itself (not sliced across strands!)
                u_id = int(u_lbl[comp_m][0])
                u_area = int((u_lbl == u_id).sum())
                if area_i >= int(0.92 * u_area):
                    continue
                cys, cxs = np.where(comp_m)
                orphan_hair_islands.append(f"{sname}(area={area_i}, box=[{int(cxs.min())},{int(cys.min())},{int(cxs.max())},{int(cys.max())}])")
        metrics["orphan_hair_islands"] = orphan_hair_islands
        check(
            not orphan_hair_islands,
            f"[{char_id}][A] Severed orphan hair-tip islands detected across strands: {orphan_hair_islands}",
            errors,
        )
    if "顔" in lmap and "閉口" in lmap:
        W, H = psd.width, psd.height
        c_scale_a = max(float(W) / 1024.0, 1.0)
        face_canvas = np.zeros((H, W, 4), dtype=np.uint8)
        fl = lmap["顔"]
        face_canvas[fl.top : fl.bottom, fl.left : fl.right] = np.asarray(fl.composite().convert("RGBA"))
        mc_canvas = np.zeros((H, W, 4), dtype=np.uint8)
        ml = lmap["閉口"]
        mc_canvas[ml.top : ml.bottom, ml.left : ml.right] = np.asarray(ml.composite().convert("RGBA"))
        # Outer feather rim of closed mouth layer (alpha in [16, 110), excluding >=110 core lip pigment) must blend seamlessly with face skin
        rim = (mc_canvas[..., 3] > 16) & (mc_canvas[..., 3] < 110) & (face_canvas[..., 3] > 200)
        if rim.sum() > 20:
            rim_diff = float(np.mean(np.abs(mc_canvas[rim, :3].astype(np.float32) - face_canvas[rim, :3].astype(np.float32))))
            metrics["mouth_rim_mae_rgb"] = round(rim_diff, 2)
            check(rim_diff < 18.0, f"[{char_id}][A] Painted mouth rim color mismatch vs face skin: MAE={rim_diff:.2f}", errors)

    # Rest composite vs original RGBA MAE + Silhouette IoU + Unclaimed Hole + Chin Box check
    orig_path = inputs.get("orig")
    if orig_path and Path(orig_path).exists():
        orig_im = Image.open(orig_path).convert("RGBA")
        if orig_im.size != (1024, 1024):
            orig_im = orig_im.resize((1024, 1024), Image.Resampling.LANCZOS)
        rc_prev = WS / "route_b/preview" / f"{char_id}_rest_comp.png"
        if rc_prev.exists():
            rest_im = Image.open(rc_prev).convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        else:
            rest_im = psd.composite(force=True).convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS)
        orig = np.asarray(orig_im)
        comp = np.asarray(rest_im)
        opaque = orig[..., 3] > 230
        mae = float(np.mean(np.abs(comp[opaque, :3].astype(np.float32) - orig[opaque, :3].astype(np.float32))))
        metrics["canvas"] = [psd.width, psd.height]
        metrics["rest_composite_mae_rgb"] = round(mae, 2)
        check(mae < 12.0, f"[{char_id}][A] Rest PSD composite drifted from orig RGBA: MAE={mae:.2f}", errors)

        hyg = man.get("hygiene") or {}
        if "rest_silhouette_iou" in hyg:
            sil_iou = float(hyg["rest_silhouette_iou"])
            rem_big = int(hyg.get("unclaimed_after_recovery_px", 0))
            chin_mae = float(hyg.get("chin_patch_mae", 0.0))
        else:
            orig_sil = orig[..., 3] > 60
            rest_sil = comp[..., 3] > 60
            sil_iou = float((orig_sil & rest_sil).sum()) / max(int((orig_sil | rest_sil).sum()), 1)
            eye_y = 350
            for en in ("左上まつ毛", "右上まつ毛"):
                if en in lmap:
                    eye_y = int((lmap[en].top + lmap[en].bottom) * 0.5 / max(psd.height / 1024.0, 1.0))
                    break
            rem = orig_sil & (comp[..., 3] <= 25)
            rem[: int(eye_y + 0.16 * 1024), :] = False
            n_ru, _, st_ru, _ = cv2.connectedComponentsWithStats(rem.astype(np.uint8), 8)
            rem_big = sum(int(st_ru[k, cv2.CC_STAT_AREA]) for k in range(1, n_ru) if int(st_ru[k, cv2.CC_STAT_AREA]) >= 400)
            chin_mae = 0.0
            if "閉口" in lmap and "顔" in lmap:
                ml_c, fl_c = lmap["閉口"], lmap["顔"]
                sc_c = max(psd.width / 1024.0, 1.0)
                cy0, cy1 = min(1024, int(ml_c.bottom / sc_c) + 4), min(1024, int(ml_c.bottom / sc_c) + 34)
                cx0, cx1 = max(0, int(ml_c.left / sc_c) - 10), min(1024, int(ml_c.right / sc_c) + 10)
                fc = np.zeros((psd.height, psd.width), dtype=np.uint8)
                fc[fl_c.top : fl_c.bottom, fl_c.left : fl_c.right] = np.asarray(fl_c.composite().convert("RGBA"))[:, :, 3]
                fc1 = cv2.resize(fc, (1024, 1024), interpolation=cv2.INTER_NEAREST) > 200
                cm = np.zeros((1024, 1024), dtype=bool)
                cm[cy0:cy1, cx0:cx1] = True
                cm &= fc1 & (orig[:, :, 3] > 200)
                if cm.sum() >= 30:
                    chin_mae = float(np.mean(np.abs(comp[cm, :3].astype(np.float32) - orig[cm, :3].astype(np.float32))))
        metrics["rest_silhouette_iou"] = round(sil_iou, 4)
        metrics["unclaimed_after_recovery_px"] = int(rem_big)
        metrics["chin_patch_mae"] = round(chin_mae, 2)
        metrics["back_cape_mode"] = (man.get("branches") or {}).get("back_cape_mode", "none")
        check(sil_iou >= 0.975, f"[{char_id}][A] Rest silhouette IoU too low ({sil_iou:.4f} < 0.975 — missing garment/hair!)", errors)
        check(rem_big <= 1200, f"[{char_id}][A] Unclaimed garment/body holes remain after recovery: {rem_big}px (> 1200px)", errors)
        check(chin_mae <= 11.0, f"[{char_id}][A] Chin region below mouth drifted vs orig (chin_mae={chin_mae:.2f} > 11.0 — pale box/smudge!)", errors)

    return errors, metrics


def run_stage_b(char_id: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    build_dir = WS / "route_b/build" / char_id
    rig_man_path = build_dir / f"{char_id}.rig_manifest.json"
    psd_path = WS / "route_b/psd" / f"{char_id}.psd"
    check(rig_man_path.exists(), f"[{char_id}][B] Missing rig_manifest.json: {rig_man_path}", errors)
    if errors:
        return errors, {}

    rm = json.loads(rig_man_path.read_text("utf-8"))
    check(rm.get("psd_sha256") == sha256_file(psd_path), f"[{char_id}][B] Stale compile: rig_manifest psd_sha256 != current PSD", errors)

    roles = rm.get("roles") or {}
    face_skin = roles.get("face_skin")
    blush = roles.get("blush")
    check(bool(face_skin), f"[{char_id}][B] roles.face_skin missing", errors)
    check(face_skin != blush, f"[{char_id}][B] roles.face_skin == roles.blush ({face_skin})", errors)
    for req_role in ("topwear", "front_hair", "back_hair_base", "back_hair_l", "back_hair_r"):
        check(bool(roles.get(req_role)), f"[{char_id}][B] roles.{req_role} missing", errors)

    active_sims = set(rm.get("active_simulations") or [])
    check(active_sims <= ALLOWED_ACTIVE_SIM_IDS, f"[{char_id}][B] Unapproved active simulations: {sorted(active_sims - ALLOWED_ACTIVE_SIM_IDS)}", errors)
    disabled_mods = set(rm.get("disabled_modifiers") or [])
    missing_dis = REQUIRED_DISABLED_MODIFIERS - disabled_mods
    check(not missing_dis, f"[{char_id}][B] Required modifiers not recorded disabled: {sorted(missing_dis)}", errors)
    check(not (set(rm.get("remaining_face_axes") or []) & MOUTH_LOCK_PARAMS), f"[{char_id}][B] Mouth axes leaked on face_skin", errors)

    moc3_path = Path(rm["moc3"])
    check(moc3_path.exists(), f"[{char_id}][B] Missing .moc3: {moc3_path}", errors)
    p2lrt_path = Path(rm["p2lrt"])
    check(p2lrt_path.exists(), f"[{char_id}][B] Missing .p2lrt: {p2lrt_path}", errors)
    if errors:
        return errors, {"rig_manifest": rm}

    proc = subprocess.run(
        [str(JAVA_BIN), "-cp", UMAMO_CP, str(MOC3_AUDIT_JAVA), str(moc3_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    check(proc.returncode == 0, f"[{char_id}][B] Moc3Audit failed: {proc.stderr[:300]}", errors)
    if proc.returncode != 0:
        return errors, {"rig_manifest": rm}

    moc = json.loads(proc.stdout)
    nz_bs = moc.get("nonzero_blend_shapes_by_mesh") or {}
    face_bs = sorted(set(nz_bs.get(face_skin, [])) & MOUTH_LOCK_PARAMS)
    check(not face_bs, f"[{char_id}][B] Non-zero mouth BlendShapes on face_skin ({face_skin}): {face_bs}", errors)
    if blush:
        blush_bs = sorted(set(nz_bs.get(blush, [])) & MOUTH_LOCK_PARAMS)
        check(not blush_bs, f"[{char_id}][B] Non-zero mouth BlendShapes on blush ({blush}): {blush_bs}", errors)

    mouth_meshes = [m for m in (roles.get("mouth_cavity"), roles.get("mouth_upper_lip"), roles.get("mouth_lower_lip"), roles.get("mouth_close")) if m]
    mouth_bs_union: set[str] = set()
    for mm in mouth_meshes:
        mouth_bs_union.update(nz_bs.get(mm, []))
    missing_mouth_bs = [p for p in REQUIRED_MOUTH_BS_PARAMS if p not in mouth_bs_union]
    check(not missing_mouth_bs, f"[{char_id}][B] Mouth meshes lost required BlendShapes: {missing_mouth_bs}", errors)

    pm_meta = rm.get("painted_morph") or {}
    open_mw = float(pm_meta.get("open_mw", 0.0))
    open_oh = float(pm_meta.get("open_oh", 0.0))
    if open_mw > 5.0 and open_oh > 1.0:
        open_asp = open_oh / open_mw
        check(
            0.16 <= open_asp <= 0.64,
            f"[{char_id}][B] PaintedMorph open-mouth aspect out of natural range [0.16, 0.64]: {open_asp:.3f} (mw={open_mw:.1f}, oh={open_oh:.1f})",
            errors,
        )

    metrics = {
        "face_skin": face_skin,
        "blush": blush,
        "parameter_count": moc.get("parameter_count"),
        "art_mesh_count": moc.get("art_mesh_count"),
        "blend_shape_count": moc.get("blend_shape_count"),
        "face_mouth_bs": face_bs,
        "mouth_bs_count": len(mouth_bs_union),
        "rig_manifest": rm,
    }
    return errors, metrics


def run_stage_c_candidates(
    char_ids: list[str],
    stage_b_info: dict[str, dict],
    out_strip: Path,
    audit_dir: Path | None = None,
) -> tuple[list[str], dict]:
    errors: list[str] = []
    results: dict[str, dict] = {}
    stage_dir = WS / "route_b/stage"
    tmp_files: list[Path] = []
    strip_rows: list[Image.Image] = []
    font_title = load_font(20)
    font_sub = load_font(15)

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=get_chromium(),
                headless=True,
                args=["--enable-unsafe-webgpu", "--use-angle=metal"],
            )
            ctx = browser.new_context(viewport={"width": 640, "height": 640}, device_scale_factor=2)
            page = ctx.new_page()
            golden_stage_dir = WS / "route_b/snapshots/golden_v6.0_artisan_20261128/stage"

            def _serve_golden(route):
                fname = route.request.url.split("/__golden_v60/", 1)[1].split("?", 1)[0]
                fpath = golden_stage_dir / fname
                if fpath.exists():
                    route.fulfill(status=200, content_type="application/octet-stream", body=fpath.read_bytes())
                else:
                    route.fulfill(status=404, body=b"not found")

            page.route("**/__golden_v60/*", _serve_golden)
            page.goto(f"{BASE_URL}/", wait_until="domcontentloaded")

            for cid in char_ids:
                rm = stage_b_info[cid]["rig_manifest"]
                roles = rm["roles"]
                face_skin = roles["face_skin"]
                blush = roles.get("blush")
                mouth_ids = [m for m in (roles.get("mouth_close"), roles.get("mouth_cavity"), roles.get("mouth_upper_lip"), roles.get("mouth_lower_lip")) if m]

                # Temporarily place candidate p2lrt under stage/ with unique prefix so local server serves it cleanly
                cand_name = f"_gate_cand_{cid}_{os.getpid()}.p2lrt"
                cand_stage = stage_dir / cand_name
                shutil.copy2(Path(rm["p2lrt"]), cand_stage)
                tmp_files.append(cand_stage)

                ev = page.evaluate(
                    """async ({ candUrl, goldenUrl, faceSkin, blush, mouthIds }) => {
                        const mod = await import('./p2l.js?v=' + Date.now());
                        let wrap = document.getElementById('__gate_wrap');
                        if (wrap) wrap.remove();
                        wrap = document.createElement('div');
                        wrap.id = '__gate_wrap';
                        wrap.style.cssText = 'position:fixed;inset:0;background:#1e1c1a;z-index:99999;display:flex;align-items:center;justify-content:center;';
                        const cvs = document.createElement('canvas');
                        cvs.id = '__gate_canvas';
                        cvs.width = 1024; cvs.height = 1024;
                        cvs.style.cssText = 'width:512px;height:512px;';
                        wrap.appendChild(cvs);
                        document.body.appendChild(wrap);

                        const p = await mod.P2LPlayer.create(cvs, './p2l_runtime.wasm', candUrl);
                        p.stop?.();
                        p.behaviors?.(0);
                        p.play?.(null);
                        p.view.zoom = 2.6;
                        p.view.x = 0;
                        p.view.y = 430;
                        const ids = p.list(p.rt.p2l_mesh_count, p.rt.p2l_mesh_id);
                        const tracked = Array.from(new Set([faceSkin, ...(blush ? [blush] : []), ...mouthIds])).filter(id => ids.includes(id));
                        const idIdx = Object.fromEntries(tracked.map(id => [id, ids.indexOf(id)]));
                        const allParams = [
                            'ParamMouthOpenY', 'ParamMouthForm', 'ParamA', 'ParamI', 'ParamU', 'ParamE', 'ParamO',
                            'ParamMouthFunnel', 'ParamMouthPuckerWiden', 'ParamMouthPuckerWidenL', 'ParamMouthPuckerWidenR',
                            'ParamMouthPressLipOpen', 'ParamJawOpen', 'ParamMouthX', 'ParamMouthShrug', 'ParamCheekPuff',
                            'ParamAngleX', 'ParamAngleY', 'ParamAngleZ', 'ParamCheek'
                        ];
                        function resetAll() {
                            for (const k of allParams) { try { p.setParameter(k, 0); } catch (_) {} }
                            p.update(0);
                        }
                        resetAll();
                        const rest = {};
                        for (const id of tracked) rest[id] = Float32Array.from(p.meshVertices(idIdx[id]));

                        // Frame face+chin tightly for visual snapshots
                        const fv = rest[faceSkin];
                        let fx0 = 1e9, fx1 = -1e9, fy0 = 1e9, fy1 = -1e9;
                        for (let i = 0; i < fv.length; i += 2) {
                            if (fv[i] < fx0) fx0 = fv[i]; if (fv[i] > fx1) fx1 = fv[i];
                            if (fv[i+1] < fy0) fy0 = fv[i+1]; if (fv[i+1] > fy1) fy1 = fv[i+1];
                        }

                        function measure(paramsMap) {
                            resetAll();
                            for (const [k, v] of Object.entries(paramsMap)) { try { p.setParameter(k, v); } catch (_) {} }
                            p.update(0);
                            const out = {};
                            for (const id of tracked) {
                                const cur = p.meshVertices(idIdx[id]);
                                const r = rest[id];
                                let mx = 0;
                                for (let i = 0; i < cur.length; i += 2) {
                                    const d = Math.hypot(cur[i] - r[i], cur[i+1] - r[i+1]);
                                    if (d > mx) mx = d;
                                }
                                out[id] = +mx.toFixed(4);
                            }
                            return out;
                        }
                        const cases = {
                            'MouthOpenY=1': { ParamMouthOpenY: 1 },
                            'MouthForm=+1': { ParamMouthOpenY: 0.7, ParamMouthForm: 1 },
                            'MouthForm=-1': { ParamMouthOpenY: 0.7, ParamMouthForm: -1 },
                            'ParamA=1': { ParamMouthOpenY: 1, ParamA: 1 },
                            'ParamI=1': { ParamMouthOpenY: 1, ParamI: 1 },
                            'ParamU=1': { ParamMouthOpenY: 1, ParamU: 1 },
                            'ParamE=1': { ParamMouthOpenY: 1, ParamE: 1 },
                            'ParamO=1': { ParamMouthOpenY: 1, ParamO: 1 },
                            'Funnel=1': { ParamMouthOpenY: 0.8, ParamMouthFunnel: 1 },
                            'PuckerWiden=-1': { ParamMouthOpenY: 0.8, ParamMouthPuckerWiden: -1 },
                            'PuckerWiden=+1': { ParamMouthOpenY: 0.8, ParamMouthPuckerWiden: 1 },
                            'PressLipOpen=1': { ParamMouthPressLipOpen: 1 },
                            'JawOpen=1': { ParamJawOpen: 1 },
                            'ALL_STACKED_SPEECH': {
                                ParamMouthOpenY: 1, ParamMouthForm: -1, ParamA: 1, ParamI: 1, ParamU: 1, ParamE: 1, ParamO: 1,
                                ParamMouthFunnel: 1, ParamMouthPuckerWiden: -1, ParamMouthPressLipOpen: 1, ParamJawOpen: 1,
                                ParamMouthX: 1, ParamMouthShrug: 1, ParamCheekPuff: 1
                            },
                            'HEAD_TURN_X25': { ParamAngleX: 25 },
                        };
                        const report = {};
                        for (const [label, mp] of Object.entries(cases)) report[label] = measure(mp);

                        // Benchmark 30 updates for perf budget
                        const t0 = performance.now();
                        for (let i = 0; i < 30; i++) p.update(1 / 60);
                        const avgUpdateMs = +((performance.now() - t0) / 30).toFixed(3);

                        // Verify localized cheekbone blush (ParamCheek: 0 -> invisible, 1 -> visible, 0 face displacement)
                        let blushOpacity0 = null, blushOpacity1 = null;
                        if (blush && p.rt.p2l_mesh_opacity) {
                            const bi = idIdx[blush];
                            resetAll();
                            p.setParameter('ParamCheek', 0);
                            p.update(0);
                            blushOpacity0 = +p.rt.p2l_mesh_opacity(p.rig, bi).toFixed(3);
                            p.setParameter('ParamCheek', 1);
                            p.update(0);
                            blushOpacity1 = +p.rt.p2l_mesh_opacity(p.rig, bi).toFixed(3);
                            resetAll();
                        }

                        let mouthOnset = null;
                        let mouthAblation = null;
                        const mcId = mouthIds[0], moId = mouthIds[1], muId = mouthIds[2], mlId = mouthIds[3];
                        if (mcId && moId && muId && mlId && idIdx[mcId] !== undefined && idIdx[moId] !== undefined && idIdx[muId] !== undefined && idIdx[mlId] !== undefined && p.rt.p2l_mesh_opacity) {
                            const mci = idIdx[mcId], moi = idIdx[moId], mui = idIdx[muId], mli = idIdx[mlId];
                            mouthOnset = {};
                            for (const ov of [0.0, 0.03, 0.06, 0.30, 0.40]) {
                                resetAll();
                                p.setParameter('ParamMouthOpenY', ov);
                                p.update(0);
                                let moMulR = null;
                                if (p.rt.p2l_mesh_colors && p.colors !== undefined) {
                                    p.rt.p2l_mesh_colors(p.rig, moi, p.colors, p.colors + 12);
                                    moMulR = +new Float32Array(p.rt.memory.buffer, p.colors, 3)[0].toFixed(3);
                                }
                                mouthOnset[ov.toFixed(2)] = {
                                    mc: +p.rt.p2l_mesh_opacity(p.rig, mci).toFixed(3),
                                    mu: +p.rt.p2l_mesh_opacity(p.rig, mui).toFixed(3),
                                    ml: +p.rt.p2l_mesh_opacity(p.rig, mli).toFixed(3),
                                    mo: +p.rt.p2l_mesh_opacity(p.rig, moi).toFixed(3),
                                    moMulR,
                                };
                            }
                            resetAll();
                        }

                        // Measure whether ArtMeshMouth3 (oral cavity) ever shoots below ArtMeshMouth2 (lower lip flap)
                        // on stacked vowel poses (ParamO + Funnel, ParamE, ParamA):
                        let oralOvershoot = null;
                        if (moId && mlId && idIdx[moId] !== undefined && idIdx[mlId] !== undefined) {
                            const moi = idIdx[moId], mli = idIdx[mlId];
                            const ySpan = (mi) => {
                                const v = p.meshVertices(mi);
                                let y0 = 1e9, y1 = -1e9;
                                for (let k = 1; k < v.length; k += 2) { if (v[k] < y0) y0 = v[k]; if (v[k] > y1) y1 = v[k]; }
                                return [y0, y1];
                            };
                            oralOvershoot = {};
                            for (const [vlbl, vpars] of [
                                ['O', { ParamMouthOpenY: 0.70, ParamO: 0.50, ParamMouthFunnel: 0.26, ParamMouthPuckerWiden: -0.14 }],
                                ['E', { ParamMouthOpenY: 0.60, ParamMouthForm: 0.35, ParamE: 0.55 }],
                                ['U', { ParamMouthOpenY: 0.56, ParamU: 0.45, ParamMouthFunnel: 0.24, ParamMouthPuckerWiden: -0.18 }],
                                ['A', { ParamMouthOpenY: 0.78, ParamA: 0.65 }],
                            ]) {
                                resetAll();
                                for (const [k, val] of Object.entries(vpars)) { try { p.setParameter(k, val); } catch (_) {} }
                                p.update(0);
                                const [oy0, oy1] = ySpan(moi);
                                const [ly0, ly1] = ySpan(mli);
                                // Lower lip flap outer chin skirt ends at ly1; oral cavity must stay tucked strictly above ly1 - 0.32*(ly1-ly0)
                                const lipH = Math.max(1, ly1 - ly0);
                                const oralFrac = +((oy1 - ly0) / lipH).toFixed(3);
                                oralOvershoot[vlbl] = { oy0: +oy0.toFixed(1), oy1: +oy1.toFixed(1), ly0: +ly0.toFixed(1), ly1: +ly1.toFixed(1), oralFrac };
                            }
                            resetAll();
                        }

                        // Frozen rendered-pixel mouth ablation (compares vs golden_v6.0 when available, else self-ablation)
                        {
                            const dpr = window.devicePixelRatio || 1;
                            const cssSz = Math.round(512 / dpr);
                            const abCvs = document.createElement('canvas');
                            abCvs.width = 512; abCvs.height = 512;
                            abCvs.style.cssText = `position:fixed;left:0;top:0;width:${cssSz}px;height:${cssSz}px;opacity:0.01;pointer-events:none;`;
                            document.body.appendChild(abCvs);
                            async function runAblation(modelUrl, fixedCenter) {
                                const ap = await mod.P2LPlayer.create(abCvs, './p2l_runtime.wasm', modelUrl);
                                ap.stop?.(); ap.behaviors?.(0); ap.play?.(null);
                                const mIds = ap.list(ap.rt.p2l_mesh_count, ap.rt.p2l_mesh_id);
                                const mouthSet = new Set();
                                for (let i = 0; i < mIds.length; i++) {
                                    if (/Mouth|Lip/i.test(mIds[i])) mouthSet.add(i);
                                }
                                const openIdx = ap.parameters.indexOf('ParamMouthOpenY');
                                const resetAp = () => {
                                    for (const pid of ap.parameters) {
                                        const v = (pid === 'ParamEyeLOpen' || pid === 'ParamEyeROpen') ? 1 : 0;
                                        try { ap.setParameter(pid, v); } catch (_) {}
                                    }
                                    ap.update(0);
                                };
                                resetAp();
                                let ctr = fixedCenter;
                                if (!ctr) {
                                    let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
                                    const ci = mIds.findIndex(id => /MouthClose/i.test(id));
                                    const scan = ci >= 0 ? [ci] : Array.from(mouthSet);
                                    for (const idx of scan) {
                                        const v = ap.meshVertices(idx);
                                        for (let k = 0; k < v.length; k += 2) {
                                            if (v[k] < x0) x0 = v[k]; if (v[k] > x1) x1 = v[k];
                                            if (v[k+1] < y0) y0 = v[k+1]; if (v[k+1] > y1) y1 = v[k+1];
                                        }
                                    }
                                    ctr = [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
                                }
                                const zoom = 5.4;
                                const cw = abCvs.clientWidth || cssSz;
                                const ch = abCvs.clientHeight || cssSz;
                                const cssScale = Math.min(cw / (ap.width || 1024), ch / (ap.height || 1024)) * zoom;
                                ap.view.zoom = zoom;
                                ap.view.x = ((ap.width || 1024) * 0.5 - ctr[0]) * cssScale;
                                ap.view.y = ((ap.height || 1024) * 0.5 - ctr[1]) * cssScale;
                                ap.draw();
                                const rw = abCvs.width, rh = abCvs.height;
                                const nBytes = rw * rh * 4;
                                const readCvs = document.createElement('canvas');
                                readCvs.width = rw; readCvs.height = rh;
                                const read2d = readCvs.getContext('2d', { willReadFrequently: true });
                                const grabPixels = () => {
                                    read2d.clearRect(0, 0, rw, rh);
                                    read2d.drawImage(abCvs, 0, 0);
                                    return read2d.getImageData(0, 0, rw, rh).data;
                                };
                                const origDrawCmd = ap.drawCommand.bind(ap);
                                const counts = {};
                                let maxParamErr = 0;
                                for (const u of [0.00, 0.06, 0.08, 0.22, 0.45, 0.78]) {
                                    resetAp();
                                    ap.setParameter('ParamMouthOpenY', u);
                                    ap.update(0);
                                    if (openIdx >= 0) {
                                        const actual = ap.parameterValues()[openIdx];
                                        maxParamErr = Math.max(maxParamErr, Math.abs(actual - u));
                                    }
                                    ap.drawCommand = origDrawCmd;
                                    ap.draw();
                                    const bufFull = grabPixels();
                                    ap.drawCommand = (m, target) => { if (!mouthSet.has(m)) origDrawCmd(m, target); };
                                    ap.draw();
                                    ap.drawCommand = origDrawCmd;
                                    const bufNo = grabPixels();
                                    let cnt = 0;
                                    for (let i = 0; i < nBytes; i += 4) {
                                        const d = Math.abs(bufFull[i] - bufNo[i]) + Math.abs(bufFull[i+1] - bufNo[i+1]) + Math.abs(bufFull[i+2] - bufNo[i+2]);
                                        if (d >= 60) cnt++;
                                    }
                                    counts[u.toFixed(2)] = cnt;
                                }
                                ap.dispose?.();
                                return { counts, ctr, maxParamErr: +maxParamErr.toFixed(5), rw, rh };
                            }
                            const gRes = goldenUrl ? await runAblation(goldenUrl, null) : null;
                            const cRes = await runAblation(candUrl, gRes ? gRes.ctr : null);
                            abCvs.remove();
                            mouthAblation = {
                                golden: gRes ? gRes.counts : null,
                                cand: cRes.counts,
                                maxParamErr: gRes ? Math.max(gRes.maxParamErr, cRes.maxParamErr) : cRes.maxParamErr,
                                buffer: [cRes.rw, cRes.rh],
                            };
                        }

                        // Leave player mounted for visual pose captures
                        window.__gatePlayer = p;
                        window.__gateReset = resetAll;
                        window.__gateFaceBox = [fx0, fy0, fx1, fy1];
                        return { report, avgUpdateMs, expressions: p.expressions, meshCount: ids.length, blushOpacity0, blushOpacity1, mouthOnset, oralOvershoot, mouthAblation };
                    }""",
                    {
                        "candUrl": f"./{cand_name}?v={int(time.time()*1000)}",
                        "goldenUrl": f"./__golden_v60/{cid}.p2lrt" if (golden_stage_dir / f"{cid}.p2lrt").exists() else None,
                        "faceSkin": face_skin,
                        "blush": blush,
                        "mouthIds": mouth_ids,
                    },
                )

                rep = ev["report"]
                speech_keys = [k for k in rep.keys() if k != "HEAD_TURN_X25"]
                max_face = max(rep[k][face_skin] for k in speech_keys)
                max_blush = max((rep[k][blush] for k in speech_keys), default=0.0) if blush else 0.0
                check(max_face <= 0.05, f"[{cid}][C] Face skin ({face_skin}) moved {max_face:.4f}px during speech (limit <= 0.05px)", errors)
                if blush:
                    check(max_blush <= 0.05, f"[{cid}][C] Blush ({blush}) moved {max_blush:.4f}px during speech (limit <= 0.05px)", errors)

                max_mouth_open = max(rep["MouthOpenY=1"].get(m, 0.0) for m in mouth_ids)
                max_vowel = max(max(rep[vp].get(m, 0.0) for m in mouth_ids) for vp in ("ParamA=1", "ParamI=1", "ParamU=1", "ParamE=1", "ParamO=1"))
                max_funnel = max(rep["Funnel=1"].get(m, 0.0) for m in mouth_ids)
                max_pucker = max(rep["PuckerWiden=-1"].get(m, 0.0) for m in mouth_ids)
                head_turn_face = rep["HEAD_TURN_X25"][face_skin]

                # Normalize motion sanity thresholds cleanly when PSD canvas is 2048x2048 (vs 1024 baseline)
                bm_path = WS / "route_b/psd" / f"{cid}.build_manifest.json"
                c_scale = 1.0
                if bm_path.exists():
                    c_wh = json.loads(bm_path.read_text("utf-8")).get("canvas") or [1024, 1024]
                    c_scale = max(float(c_wh[0]) / 1024.0, 1.0)
                check(max_mouth_open >= 3.0 * c_scale, f"[{cid}][C] MouthOpenY=1 barely moved mouth ({max_mouth_open:.2f}px)", errors)
                check(max_vowel >= 4.0 * c_scale, f"[{cid}][C] Vowel BlendShapes barely moved mouth ({max_vowel:.2f}px)", errors)
                check(max_funnel >= 2.0 * c_scale, f"[{cid}][C] ParamMouthFunnel barely moved mouth ({max_funnel:.2f}px)", errors)
                check(max_pucker >= 2.0 * c_scale, f"[{cid}][C] ParamMouthPuckerWiden barely moved mouth ({max_pucker:.2f}px)", errors)
                check(4.5 * c_scale <= head_turn_face <= 25.0 * c_scale, f"[{cid}][C] ParamAngleX=25 face turn out of poised r1999 range [{4.5*c_scale:.1f}, {25.0*c_scale:.1f}]px: {head_turn_face:.2f}px", errors)
                check(ev["avgUpdateMs"] < 5.0, f"[{cid}][C] WASM update too slow: {ev['avgUpdateMs']:.3f}ms/frame", errors)
                if ev.get("blushOpacity0") is not None and ev.get("blushOpacity1") is not None:
                    check(ev["blushOpacity0"] <= 0.05, f"[{cid}][C] Blush visible at rest ParamCheek=0: opacity={ev['blushOpacity0']}", errors)
                    check(ev["blushOpacity1"] >= 0.70, f"[{cid}][C] Blush too faint at ParamCheek=1: opacity={ev['blushOpacity1']}", errors)
                mo = ev.get("mouthOnset")
                mouth_engine = rm.get("mouth_engine", "native")
                check(mo is not None, f"[{cid}][C] mouthOnset missing (refusing silent skip)", errors)
                if mo is not None:
                    if mouth_engine == "painted_morph":
                        pm_meta = rm.get("painted_morph") or {}
                        check(bool(pm_meta.get("tri_ok_all")), f"[{cid}][C] PaintedMorph tri_ok_all is False: {pm_meta}", errors)
                        check(float(pm_meta.get("max_rt_err_px", 99.0)) <= 0.05, f"[{cid}][C] PaintedMorph rt_err too high: {pm_meta}", errors)
                        check(
                            mo["0.00"]["mc"] >= 0.98 and mo["0.00"]["ml"] <= 0.02 and mo["0.00"]["mu"] <= 0.02 and mo["0.00"]["mo"] <= 0.02,
                            f"[{cid}][C] PaintedMorph rest not bit-clean (skirt/oral bleed at 0.00): {mo['0.00']}",
                            errors,
                        )
                        check(
                            mo["0.06"]["ml"] >= 0.98 and mo["0.06"]["mu"] >= 0.98 and 0.50 <= mo["0.06"]["mc"] <= 1.00,
                            f"[{cid}][C] PaintedMorph co-registered crossfade wrong at 0.06: {mo['0.06']}",
                            errors,
                        )
                        check(
                            mo["0.40"]["mc"] <= 0.02 and mo["0.40"]["ml"] >= 0.98 and mo["0.30"]["moMulR"] is not None and mo["0.30"]["moMulR"] >= 0.98,
                            f"[{cid}][C] PaintedMorph open finish or oral multiplyColor wrong: 0.30={mo['0.30']} 0.40={mo['0.40']}",
                            errors,
                        )
                    else:
                        check(mo["0.00"]["mc"] >= 0.98 and mo["0.00"]["ml"] <= 0.02, f"[{cid}][C] mouth_close not clean at rest: {mo}", errors)
                        check(mo["0.06"]["mc"] <= 0.02 and mo["0.06"]["ml"] >= 0.98, f"[{cid}][C] native mouth_close handoff incomplete at OpenY=0.06: {mo}", errors)
                        check(
                            mo["0.06"]["moMulR"] is not None and mo["0.30"]["moMulR"] is not None and mo["0.06"]["moMulR"] >= 0.98 and mo["0.30"]["moMulR"] >= 0.98,
                            f"[{cid}][C] unexpected oral multiplyColor darkening or missing color API: {mo}",
                            errors,
                        )
                ab = ev.get("mouthAblation")
                check(ab is not None, f"[{cid}][C] mouthAblation missing", errors)
                oo = ev.get("oralOvershoot")
                if oo is not None:
                    for vlbl, oinfo in oo.items():
                        check(
                            oinfo["oralFrac"] <= 0.68,
                            f"[{cid}][C] Oral cavity shoots below lower lip flap on vowel {vlbl}: oralFrac={oinfo['oralFrac']} ({oinfo})",
                            errors,
                        )
                ab_ratios: dict[str, float] = {}
                if ab is not None:
                    check(ab["maxParamErr"] <= 0.01, f"[{cid}][C] Parameter readback mismatch: maxErr={ab['maxParamErr']}", errors)
                    c0 = int(ab["cand"].get("0.00", 0))
                    c06 = int(ab["cand"].get("0.06", 0))
                    c78 = int(ab["cand"].get("0.78", 0))
                    check(c0 >= 150, f"[{cid}][C] Invalid rest mouth pixel coverage P(0.00)={c0}", errors)
                    check(c78 > c0, f"[{cid}][C] Open mouth P(0.78)={c78} did not expand vs rest P(0.00)={c0}", errors)
                    if mouth_engine == "painted_morph":
                        c08 = int(ab["cand"].get("0.08", 0))
                        c22 = int(ab["cand"].get("0.22", 0))
                        c45 = int(ab["cand"].get("0.45", 0))
                        check(c06 >= int(0.85 * c0), f"[{cid}][C] PaintedMorph shrank at onset P(0.06)={c06} vs P(0.00)={c0}", errors)
                        check(c08 >= int(0.85 * c0), f"[{cid}][C] PaintedMorph shrank at onset P(0.08)={c08} vs P(0.00)={c0}", errors)
                        check(c22 >= int(0.95 * c0), f"[{cid}][C] PaintedMorph shrank at P(0.22)={c22} vs P(0.00)={c0}", errors)
                        check(c45 >= int(0.98 * c22), f"[{cid}][C] PaintedMorph non-monotonic P(0.45)={c45} < P(0.22)={c22}", errors)
                        check(c78 <= int(12.0 * c0), f"[{cid}][C] PaintedMorph mouth coverage bloated P(0.78)={c78} vs P(0.00)={c0}", errors)
                    if ab.get("golden"):
                        bounds = (
                            {"0.00": (0.75, 1.30)}
                            if mouth_engine == "painted_morph"
                            else {
                                "0.00": (0.80, 1.25),
                                "0.06": (0.75, 1.25),
                                "0.08": (0.75, 1.25),
                                "0.22": (0.75, 1.25),
                                "0.45": (0.78, 1.20),
                                "0.78": (0.78, 1.20),
                            }
                        )
                        for uk, (lo_r, hi_r) in bounds.items():
                            gv = int(ab["golden"].get(uk, 0))
                            cv = int(ab["cand"].get(uk, 0))
                            check(gv >= 200, f"[{cid}][C] Invalid golden_v6.0 ablation baseline P({uk})={gv} (camera mis-framed!)", errors)
                            ratio = round(cv / max(gv, 1), 3)
                            ab_ratios[uk] = ratio
                            check(
                                lo_r <= ratio <= hi_r,
                                f"[{cid}][C] Rendered mouth pixel coverage P({uk})={cv} drifted vs golden_v6.0={gv} (ratio={ratio:.3f}, limit [{lo_r}, {hi_r}])",
                                errors,
                            )

                # Capture 5 realistic spoken poses using the exact restrained live-stage vowel/capture gains
                poses = [
                    ("Rest (Closed)", {}),
                    ("Vowel A (Open)", {"ParamMouthOpenY": 0.82, "ParamA": 0.68}),
                    ("Vowel I/E (Smile)", {"ParamMouthOpenY": 0.62, "ParamMouthForm": 0.45, "ParamI": 0.55, "ParamE": 0.45}),
                    ("Round O (Tuned)", {"ParamMouthOpenY": 0.70, "ParamO": 0.46, "ParamMouthFunnel": 0.26, "ParamMouthPuckerWiden": -0.14}),
                    ("Soft U (Tuned)", {"ParamMouthOpenY": 0.56, "ParamU": 0.42, "ParamMouthFunnel": 0.24, "ParamMouthPuckerWiden": -0.18}),
                ]
                tiles: list[Image.Image] = []
                for label, pmap in poses:
                    page.evaluate(
                        """(pmap) => {
                            const p = window.__gatePlayer;
                            window.__gateReset();
                            const [x0, y0, x1, y1] = window.__gateFaceBox;
                            const cx = 0.5 * (x0 + x1);
                            const cy = 0.5 * (y0 + y1) + (y1 - y0) * 0.14;
                            p.view.zoom = 3.0;
                            const cssScale = Math.min(512 / (p.width || 1024), 512 / (p.height || 1024)) * p.view.zoom;
                            p.view.x = ((p.width || 1024) * 0.5 - cx) * cssScale;
                            p.view.y = ((p.height || 1024) * 0.5 - cy) * cssScale;
                            for (const [k, v] of Object.entries(pmap)) { try { p.setParameter(k, v); } catch (_) {} }
                            p.update(0);
                            p.draw();
                        }""",
                        pmap,
                    )
                    raw = page.locator("#__gate_canvas").screenshot(type="png")
                    im = Image.open(io.BytesIO(raw)).convert("RGB").resize((320, 320), Image.Resampling.LANCZOS)
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 320, 30], fill=(18, 16, 15))
                    dr.text((8, 6), f"{cid}: {label}", fill=(240, 232, 215), font=font_sub)
                    tiles.append(im)

                # Add 6th tile: 8x amplified pixel diff between Rest and Round O (proves ONLY mouth moves, chin=0!)
                arr_rest = np.asarray(tiles[0], dtype=np.int16)
                arr_stk = np.asarray(tiles[3], dtype=np.int16)
                diff = np.clip(np.abs(arr_stk - arr_rest) * 8, 0, 255).astype(np.uint8)
                diff_im = Image.fromarray(diff)
                dr = ImageDraw.Draw(diff_im)
                dr.rectangle([0, 0, 320, 30], fill=(18, 16, 15))
                dr.text((8, 6), f"8x Diff (face={max_face:.4f}px)", fill=(120, 245, 160) if max_face <= 0.05 else (255, 90, 90), font=font_sub)
                tiles.append(diff_im)

                row = Image.new("RGB", (320 * len(tiles), 320), (16, 15, 14))
                for idx, t_im in enumerate(tiles):
                    row.paste(t_im, (idx * 320, 0))
                strip_rows.append(row)

                # Capture 6-step high-res mouth onset progression sheet (exposes half-open double-mouth ghosting & pinching!)
                if audit_dir is not None:
                    c_aud = audit_dir / cid
                    c_aud.mkdir(parents=True, exist_ok=True)
                    prog_poses = [
                        ("0.00 Closed", {}),
                        ("0.14 Onset", {"ParamMouthOpenY": 0.14, "ParamA": 0.10}),
                        ("0.28 Half-Open", {"ParamMouthOpenY": 0.28, "ParamA": 0.22}),
                        ("0.48 Mid-Open", {"ParamMouthOpenY": 0.48, "ParamA": 0.40}),
                        ("0.78 Open A", {"ParamMouthOpenY": 0.78, "ParamA": 0.65}),
                        ("0.62 Smile I/E", {"ParamMouthOpenY": 0.62, "ParamMouthForm": 0.45, "ParamI": 0.55, "ParamE": 0.45}),
                    ]
                    mp_tiles: list[Image.Image] = []
                    for mlabel, mpmap in prog_poses:
                        page.evaluate(
                            """(pmap) => {
                                const p = window.__gatePlayer;
                                window.__gateReset();
                                const [x0, y0, x1, y1] = window.__gateFaceBox;
                                const cx = 0.5 * (x0 + x1);
                                const cy = 0.5 * (y0 + y1) + (y1 - y0) * 0.16;
                                p.view.zoom = 3.4;
                                const cssScale = Math.min(512 / (p.width || 1024), 512 / (p.height || 1024)) * p.view.zoom;
                                p.view.x = ((p.width || 1024) * 0.5 - cx) * cssScale;
                                p.view.y = ((p.height || 1024) * 0.5 - cy) * cssScale;
                                for (const [k, v] of Object.entries(pmap)) { try { p.setParameter(k, v); } catch (_) {} }
                                p.update(0);
                                p.draw();
                            }""",
                            mpmap,
                        )
                        mraw = page.locator("#__gate_canvas").screenshot(type="png")
                        mim = Image.open(io.BytesIO(mraw)).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                        mdr = ImageDraw.Draw(mim)
                        mdr.rectangle([0, 0, 512, 34], fill=(16, 14, 14))
                        mdr.text((10, 7), f"{cid} · {mlabel}", fill=(246, 232, 200), font=font_title)
                        mp_tiles.append(mim)
                    mp_sheet = Image.new("RGB", (512 * 3, 512 * 2), (16, 15, 14))
                    for idx_m, mim in enumerate(mp_tiles):
                        mp_sheet.paste(mim, ((idx_m % 3) * 512, (idx_m // 3) * 512))
                    mp_sheet.save(c_aud / "mouth_progression.jpg", quality=94)

                page.evaluate("() => { window.__gatePlayer?.dispose?.(); window.__gatePlayer = null; }")
                results[cid] = {
                    "face_skin": face_skin,
                    "max_face_speech_px": max_face,
                    "max_blush_speech_px": max_blush,
                    "max_mouth_open_px": max_mouth_open,
                    "max_vowel_px": max_vowel,
                    "max_funnel_px": max_funnel,
                    "max_pucker_px": max_pucker,
                    "head_turn_x25_face_px": head_turn_face,
                    "blush_opacity": [ev.get("blushOpacity0"), ev.get("blushOpacity1")],
                    "avg_wasm_update_ms": ev["avgUpdateMs"],
                    "expressions": ev["expressions"],
                    "mouth_ablation_ratios": ab_ratios,
                    "mouth_ablation": ab,
                }

            browser.close()

        if strip_rows:
            W = strip_rows[0].width
            H = 44 + sum(r.height for r in strip_rows)
            sheet = Image.new("RGB", (W, H), (14, 13, 12))
            dr = ImageDraw.Draw(sheet)
            dr.text((14, 11), "Route B Frozen Pixel-Ablation Gate vs golden_v6.0 — 0.0000px Chin Lock (2x WebGPU)", fill=(246, 232, 200), font=font_title)
            y = 44
            for r in strip_rows:
                sheet.paste(r, (0, y))
                y += r.height
            out_strip.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(out_strip, quality=93)
    finally:
        for tf in tmp_files:
            if tf.exists():
                tf.unlink()

    return errors, results


def run_stage_c_live_stage(char_ids: list[str]) -> tuple[list[str], dict]:
    """Post-promotion smoke test against the live stage/index.html page."""
    errors: list[str] = []
    out: dict[str, dict] = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=get_chromium(),
            headless=True,
            args=["--enable-unsafe-webgpu", "--use-angle=metal"],
        )
        ctx = browser.new_context(viewport={"width": 1280, "height": 820}, device_scale_factor=1)
        page = ctx.new_page()
        for cid in char_ids:
            page_errors: list[str] = []
            console_errors: list[str] = []
            on_pe = lambda err: page_errors.append(str(err))
            on_ce = lambda msg: console_errors.append(msg.text) if msg.type == "error" else None
            page.on("pageerror", on_pe)
            page.on("console", on_ce)
            page.goto(f"{BASE_URL}/?char={cid}", wait_until="domcontentloaded")
            page.wait_for_function("(c) => window.__loadedCharId === c", arg=cid, timeout=25000)
            page.wait_for_timeout(250)
            st = page.evaluate(
                """() => {
                    window.__reset1999();
                    for (let i = 0; i < 6; i++) window.__step1999(1/60, { mouse: [0.3, 0.1] }, true);
                    const ps = window.__getPhysState();
                    return {
                        rigManifestLoaded: Boolean(window.__rigManifest),
                        faceSkinRole: window.__rigManifest?.roles?.face_skin || null,
                        bustPhysics: window.__rigManifest?.bust_physics !== false,
                        bustVerts: ps.bust.nVerts,
                        hairRigCount: ps.hairSpines.length,
                        hairKinds: ps.hairSpines.map(r => `${r.id}:${r.kind}`),
                    };
                }"""
            )
            page.remove_listener("pageerror", on_pe)
            page.remove_listener("console", on_ce)
            check(not page_errors, f"[{cid}][Stage] pageerrors: {page_errors}", errors)
            check(not console_errors, f"[{cid}][Stage] console errors: {console_errors}", errors)
            check(bool(st["rigManifestLoaded"]), f"[{cid}][Stage] rig_manifest.json did not load in stage/index.html", errors)
            if st["bustPhysics"]:
                check(st["bustVerts"] >= 8, f"[{cid}][Stage] bustRig has too few vertices: {st['bustVerts']}", errors)
            else:
                check(st["bustVerts"] == 0, f"[{cid}][Stage] bustRig must have 0 vertices when bust_physics=false, got {st['bustVerts']}", errors)
            check(st["hairRigCount"] >= 3, f"[{cid}][Stage] hairSpineRig count too low: {st['hairRigCount']}", errors)
            out[cid] = st
        browser.close()
    return errors, out


def run_stage_c_dynamic_audit(
    char_ids: list[str],
    stage_b_info: dict[str, dict],
    audit_dir: Path,
) -> dict[str, dict[str, str]]:
    """Capture 2x Retina orig_vs_rest + 6-panel dynamic motion stress sheets on candidate builds via Playwright route interception."""
    font_title = load_font(20)
    reg_by_id = {
        c["id"]: c
        for c in json.loads((WS / "route_b/characters.json").read_text("utf-8")).get("characters", [])
    }
    audit_files: dict[str, dict[str, str]] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=get_chromium(),
            headless=True,
            args=["--enable-unsafe-webgpu", "--use-angle=metal"],
        )
        ctx = browser.new_context(viewport={"width": 768, "height": 768}, device_scale_factor=2)
        page = ctx.new_page()

        for cid in char_ids:
            rm = stage_b_info[cid]["rig_manifest"]
            p2l_bytes = Path(rm["p2lrt"]).read_bytes()
            rm_path = WS / "route_b/build" / cid / f"{cid}.rig_manifest.json"
            rm_bytes = rm_path.read_bytes()
            bm_path = WS / "route_b/psd" / f"{cid}.build_manifest.json"
            orig_path = Path(json.loads(bm_path.read_text("utf-8"))["inputs"]["orig"])
            cfg = reg_by_id.get(cid) or {}
            cand_entry = [{
                "id": cid,
                "label": cfg.get("label", cid),
                "p2lrt": f"./{cid}.p2lrt",
                "rigManifest": True,
                "zoom": cfg.get("zoom", 1.08),
                "offsetY": cfg.get("offsetY", 40),
                "voiceZh": False,
                "voiceEn": False,
                **({"mouthMood": cfg["mouth_mood"]} if cfg.get("mouth_mood") else {}),
            }]
            man_bytes = json.dumps(cand_entry, ensure_ascii=False).encode("utf-8")

            def _make_fulfill(ct: str, data: bytes):
                def _handler(route):
                    route.fulfill(status=200, content_type=ct, body=data)
                return _handler

            page.unroute("**/*")
            page.route("**/manifest.json*", _make_fulfill("application/json", man_bytes))
            page.route(f"**/{cid}.p2lrt*", _make_fulfill("application/octet-stream", p2l_bytes))
            page.route(f"**/{cid}.rig_manifest.json*", _make_fulfill("application/json", rm_bytes))

            page.goto(f"{BASE_URL}/?char={cid}", wait_until="domcontentloaded")
            page.wait_for_function("(c) => window.__loadedCharId === c && Boolean(window.__rigManifest)", arg=cid, timeout=25000)
            page.add_style_tag(content="header, footer, #motes, #live-drawer, #subtitle, #error { display: none !important; } #stage-wrap { position: fixed !important; inset: 0 !important; }")
            page.wait_for_timeout(120)

            def snap_stage() -> Image.Image:
                raw = page.locator("#stage").screenshot(type="png")
                return Image.open(io.BytesIO(raw)).convert("RGB")

            # 1a. Exact 1:1 uncropped Rest frame (zoom=1, offset=0) for apples-to-apples orig_vs_rest comparison
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 6; i++) window.__step1999(1/60, { mouse: [0, 0], breeze: false, noBreath: true }, false);
                if (window.__p2l) { window.__p2l.view.zoom = 1.0; window.__p2l.view.x = 0; window.__p2l.view.y = 0; window.__p2l.draw(); }
            }""")
            im_rest_1to1 = snap_stage()
            page.evaluate("""(cfg) => {
                if (window.__p2l) { window.__p2l.view.zoom = cfg.zoom; window.__p2l.view.x = 0; window.__p2l.view.y = cfg.offsetY; }
            }""", {"zoom": cand_entry[0]["zoom"], "offsetY": cand_entry[0]["offsetY"]})

            # 1b. Rest Full at stage framing
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 6; i++) window.__step1999(1/60, { mouse: [0, 0], breeze: false, noBreath: true }, true);
            }""")
            im_rest = snap_stage()

            # 2. Head Turn Left (-16deg) + Limbs
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 42; i++) window.__step1999(1/60, { mouse: [-0.95, 0.05], breeze: true, limbs: true }, i === 41);
            }""")
            im_left = snap_stage()

            # 3. Head Turn Right (+16deg) + Limbs
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 42; i++) window.__step1999(1/60, { mouse: [0.95, 0.05], breeze: true, limbs: true }, i === 41);
            }""")
            im_right = snap_stage()

            # 4. Centered Fast Drag Whip (wind left then whip right so character stays centered while hair/cape/limbs hit peak sway)
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 9; i++) window.__step1999(1/60, { mouse: [-0.35, 0.0], drag: [-11, 0], breeze: true, limbs: true }, false);
                for (let i = 0; i < 9; i++) window.__step1999(1/60, { mouse: [0.55, 0.0], drag: [11, 0], breeze: true, limbs: true }, i === 8);
            }""")
            im_whip = snap_stage()

            # 5. Extreme Joint & Blink 1:1 Stress Sheet (AngleZ ±25, Closed Eyes Blink+Smile, Look Up Y=+25)
            def snap_pose(params: dict) -> Image.Image:
                page.evaluate("""(prm) => {
                    window.__reset1999();
                    window.__step1999(0, { breeze: false, noBreath: true }, false);
                    const p = window.__p2l;
                    for (const [k, v] of Object.entries(prm)) p.setParameter(k, v);
                    p.update(0);
                    if (window.__applyNeckFollow) window.__applyNeckFollow(p);
                    p.draw();
                }""", params)
                return snap_stage()

            z_min, z_max, z_rest = page.evaluate("() => window.__safeRollRange ? window.__safeRollRange() : [-20, 20, 0]")
            im_zm = snap_pose({"ParamAngleZ": z_min, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0})
            im_zp = snap_pose({"ParamAngleZ": z_max, "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0})
            im_blink = snap_pose({"ParamEyeLOpen": 0.0, "ParamEyeROpen": 0.0, "ParamEyeLSmile": 0.85, "ParamEyeRSmile": 0.85})
            page.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 42; i++) window.__step1999(1/60, { mouse: [0, -0.95], breeze: false, noBreath: true, head3d: true }, i === 41);
            }""")
            im_up = snap_stage()
            W_s, H_s = im_rest.size
            c_zm = im_zm.crop((int(W_s * 0.16), int(H_s * 0.06), int(W_s * 0.84), int(H_s * 0.74))).resize((512, 512), Image.Resampling.LANCZOS)
            c_zp = im_zp.crop((int(W_s * 0.16), int(H_s * 0.06), int(W_s * 0.84), int(H_s * 0.74))).resize((512, 512), Image.Resampling.LANCZOS)
            c_bl = im_blink.crop((int(W_s * 0.25), int(H_s * 0.12), int(W_s * 0.75), int(H_s * 0.62))).resize((512, 512), Image.Resampling.LANCZOS)
            c_up = im_up.crop((int(W_s * 0.18), int(H_s * 0.06), int(W_s * 0.82), int(H_s * 0.70))).resize((512, 512), Image.Resampling.LANCZOS)

            # Build orig_vs_rest.jpg (1024x512)
            c_aud = audit_dir / cid
            c_aud.mkdir(parents=True, exist_ok=True)
            ext_panels = [
                ("1. Head Roll Z=-25deg (Neck/Chin)", c_zm),
                ("2. Head Roll Z=+25deg (Neck/Chin)", c_zp),
                ("3. Blink Closed + Smile (1:1 Lashes)", c_bl),
                ("4. Look Up Y=+25deg + Gaze", c_up),
            ]
            ext = Image.new("RGB", (1024, 1024), (16, 14, 15))
            for idx_e, (elbl, eim) in enumerate(ext_panels):
                ex = (idx_e % 2) * 512
                ey = (idx_e // 2) * 512
                edr = ImageDraw.Draw(eim)
                edr.rectangle([0, 0, 512, 34], fill=(16, 14, 15))
                edr.text((10, 7), elbl, fill=(246, 232, 200), font=font_title)
                ext.paste(eim, (ex, ey))
            ext_p = c_aud / "extreme_joints.jpg"
            ext.save(ext_p, quality=94)

            # Build orig_vs_rest.jpg (1024x1024: top = Full-Body Orig vs Live Rest, bottom = 1:1 Head/Eyes Orig vs Live Rest)
            orig_full = Image.open(orig_path).convert("RGBA")
            bg_full = Image.new("RGBA", orig_full.size, (24, 21, 23, 255))
            orig_full_rgb = Image.alpha_composite(bg_full, orig_full).convert("RGB")
            orig_rgb = orig_full_rgb.resize((512, 512), Image.Resampling.LANCZOS)
            rest_512 = im_rest_1to1.resize((512, 512), Image.Resampling.LANCZOS)
            ow, oh = orig_full_rgb.size
            rw, rh = im_rest_1to1.size
            orig_head = orig_full_rgb.crop((int(ow * 0.24), int(oh * 0.02), int(ow * 0.76), int(oh * 0.54))).resize((512, 512), Image.Resampling.LANCZOS)
            rest_head = im_rest_1to1.crop((int(rw * 0.24), int(rh * 0.02), int(rw * 0.76), int(rh * 0.54))).resize((512, 512), Image.Resampling.LANCZOS)
            ovr = Image.new("RGB", (1024, 1024), (16, 14, 15))
            ovr.paste(orig_rgb, (0, 0))
            ovr.paste(rest_512, (512, 0))
            ovr.paste(orig_head, (0, 512))
            ovr.paste(rest_head, (512, 512))
            dr_o = ImageDraw.Draw(ovr)
            for xi, yi, lbl in (
                (0, 0, f"{cid} · ORIGINAL ART"),
                (512, 0, f"{cid} · LIVE WEBGL REST"),
                (0, 512, f"{cid} · ORIGINAL 1:1 HEAD/EYES"),
                (512, 512, f"{cid} · LIVE REST 1:1 HEAD/EYES"),
            ):
                dr_o.rectangle([xi, yi, xi + 512, yi + 34], fill=(16, 14, 15))
                dr_o.text((xi + 10, yi + 7), lbl, fill=(246, 232, 200), font=font_title)
            ovr_p = c_aud / "orig_vs_rest.jpg"
            ovr.save(ovr_p, quality=94)

            # Build 6-panel dynamic_stress.jpg (1536x1024)
            crop_upper = im_right.crop((int(W_s * 0.22), int(H_s * 0.14), int(W_s * 0.78), int(H_s * 0.70))).resize((512, 512), Image.Resampling.LANCZOS)
            crop_lower = im_whip.crop((int(W_s * 0.14), int(H_s * 0.34), int(W_s * 0.86), int(H_s * 0.96))).resize((512, 512), Image.Resampling.LANCZOS)
            panels = [
                ("1. Rest Full", im_rest.resize((512, 512), Image.Resampling.LANCZOS)),
                ("2. Head Turn Left (-16deg)", im_left.resize((512, 512), Image.Resampling.LANCZOS)),
                ("3. Head Turn Right (+16deg)", im_right.resize((512, 512), Image.Resampling.LANCZOS)),
                ("4. Fast Drag Whip + Limbs", im_whip.resize((512, 512), Image.Resampling.LANCZOS)),
                ("5. 1:1 Upper Hair/Collar (Turned)", crop_upper),
                ("6. 1:1 Cape/Arm/Skirt Seam (Whipped)", crop_lower),
            ]
            dyn = Image.new("RGB", (512 * 3, 512 * 2), (16, 14, 15))
            for idx_p, (plbl, pim) in enumerate(panels):
                px = (idx_p % 3) * 512
                py = (idx_p // 3) * 512
                pdr = ImageDraw.Draw(pim)
                pdr.rectangle([0, 0, 512, 34], fill=(16, 14, 15))
                pdr.text((10, 7), plbl, fill=(246, 232, 200), font=font_title)
                dyn.paste(pim, (px, py))
            dyn_p = c_aud / "dynamic_stress.jpg"
            dyn.save(dyn_p, quality=94)

            audit_files[cid] = {
                "orig_vs_rest": str(ovr_p),
                "dynamic_stress": str(dyn_p),
                "extreme_joints": str(ext_p),
                "mouth_progression": str(c_aud / "mouth_progression.jpg"),
            }

        browser.close()
    return audit_files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", nargs="+", default=["r1999_malachite", "r1999_quicksilver", "r1999_bohemian"])
    ap.add_argument("--promote", action="store_true", help="Atomically promote candidate .p2lrt + .rig_manifest.json to route_b/stage/ ONLY if all gates PASS")
    ap.add_argument("--out-strip", default="/tmp/verify_v54_gate.jpg")
    ap.add_argument("--audit-dir", type=Path, default=Path("/tmp/gate_audit"))
    ap.add_argument("--vlm-critic", choices=["auto", "codex", "gemini", "openai", "off"], default="auto")
    ap.add_argument("--audit-all", action="store_true", help="Run Stages C & D even if Stages A/B report errors (never promotes on failure)")
    ap.add_argument("--skip-physics", action="store_true", help="Skip post-promotion 6-law physics verification")
    args = ap.parse_args()

    all_errors: list[str] = []
    report: dict = {
        "chars": args.chars,
        "stage_a": {},
        "stage_b": {},
        "stage_c": {},
        "stage_d": {},
        "audit_files": {},
        "promoted": False,
    }

    print("=== Stage A: PSD, Build Manifest & Layer Hygiene Invariants ===", flush=True)
    for cid in args.chars:
        errs, info = run_stage_a(cid)
        report["stage_a"][cid] = {"ok": not errs, "metrics": info, "errors": errs}
        all_errors.extend(errs)
        print(f"  [{cid}] Stage A {'PASS' if not errs else 'FAIL'} | {info}", flush=True)

    print("=== Stage B: Rig Manifest & .moc3 BlendShape Audit ===", flush=True)
    b_info_map: dict[str, dict] = {}
    for cid in args.chars:
        errs, info = run_stage_b(cid)
        b_info_map[cid] = info
        report["stage_b"][cid] = {
            "ok": not errs,
            "metrics": {k: v for k, v in info.items() if k != "rig_manifest"},
            "errors": errs,
        }
        all_errors.extend(errs)
        print(f"  [{cid}] Stage B {'PASS' if not errs else 'FAIL'} | face={info.get('face_skin')} face_mouth_bs={info.get('face_mouth_bs')} mouth_bs_count={info.get('mouth_bs_count')}", flush=True)

    can_run_c = all("rig_manifest" in b_info_map.get(cid, {}) for cid in args.chars)
    if can_run_c and (not all_errors or args.audit_all):
        print("=== Stage C: Playwright Live WebGPU Vertex, Ablation & Dynamic Stress Capture ===", flush=True)
        c_errs, c_info = run_stage_c_candidates(args.chars, b_info_map, Path(args.out_strip), audit_dir=args.audit_dir)
        report["stage_c"] = c_info
        all_errors.extend(c_errs)
        for cid, ci in c_info.items():
            print(
                f"  [{cid}] Stage C | face_speech_max={ci['max_face_speech_px']:.4f}px blush_max={ci['max_blush_speech_px']:.4f}px "
                f"mouth_open={ci['max_mouth_open_px']:.2f}px vowel={ci['max_vowel_px']:.2f}px funnel={ci['max_funnel_px']:.2f}px "
                f"pucker={ci['max_pucker_px']:.2f}px headX25={ci['head_turn_x25_face_px']:.2f}px wasm={ci['avg_wasm_update_ms']}ms",
                flush=True,
            )
        audit_files = run_stage_c_dynamic_audit(args.chars, b_info_map, args.audit_dir)
        report["audit_files"] = audit_files
        for cid, af in audit_files.items():
            print(f"  [{cid}] Dynamic audit sheets -> {af['dynamic_stress']} | {af['mouth_progression']}", flush=True)

        if args.vlm_critic != "off":
            print(f"=== Stage D: Multimodal VLM Visual Critic (provider={args.vlm_critic}) ===", flush=True)
            for cid in args.chars:
                af = audit_files[cid]
                try:
                    vres = visual_critic.audit_live_rig(
                        cid,
                        Path(af["orig_vs_rest"]),
                        Path(af["dynamic_stress"]),
                        Path(af["mouth_progression"]),
                        provider=args.vlm_critic,
                        extreme_joints_img=Path(af["extreme_joints"]) if af.get("extreme_joints") else None,
                    )
                except Exception as exc:
                    vres = {"pass": False, "strict_pass": False, "overall_score": 0, "scores": {}, "defects": [], "summary": f"VLM critic error: {exc}"}
                    all_errors.append(f"[{cid}][D] VLM visual critic errored: {exc}")
                report["stage_d"][cid] = vres
                bad_defs = [d for d in (vres.get("defects") or []) if d.get("severity") in ("blocker", "major")]
                print(
                    f"  [{cid}] Stage D {'PASS' if vres.get('strict_pass') else 'FAIL'} | score={vres.get('overall_score')} "
                    f"sub={vres.get('scores')} major_or_blocker={len(bad_defs)} | {vres.get('summary')}",
                    flush=True,
                )
                if not vres.get("strict_pass"):
                    for d in bad_defs:
                        print(f"    - [{d['severity'].upper()}][{d['area']} -> {d['auto_action']}] ({d['panel']}): {d['description']}", flush=True)
                    all_errors.append(
                        f"[{cid}][D] VLM visual critic rejected (score={vres.get('overall_score')}, defects={len(bad_defs)}): {vres.get('summary')}"
                    )

    if all_errors:
        print("\n!!! PIPELINE GATE FAILED (refusing promote) !!!", flush=True)
        for e in all_errors:
            print("  ERROR:", e, flush=True)
        Path("/tmp/verify_v54_gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(1)

    if args.promote:
        stage_dir = WS / "route_b/stage"
        print("=== Atomic Promotion -> route_b/stage/ (4K WebP + zlib) ===", flush=True)
        for cid in args.chars:
            rm = b_info_map[cid]["rig_manifest"]
            rep = optimize_p2lrt(Path(rm["p2lrt"]), stage_dir / f"{cid}.p2lrt", max_tex_dim=4096, webp_quality=92, compress_chunks=True)
            atomic_copy(WS / "route_b/build" / cid / f"{cid}.rig_manifest.json", stage_dir / f"{cid}.rig_manifest.json")
            print(
                f"  [{cid}] Promoted optimized .p2lrt ({rep['orig_bytes']/1e6:.2f} MB -> {rep['opt_bytes']/1e6:.2f} MB, -{rep['reduction_pct']}%) + .rig_manifest.json atomically!",
                flush=True,
            )
        reg_by_id = {
            c["id"]: c
            for c in json.loads((WS / "route_b/characters.json").read_text("utf-8")).get("characters", [])
        }
        cur_man = json.loads((stage_dir / "manifest.json").read_text("utf-8")) if (stage_dir / "manifest.json").exists() else []
        by_id = {e["id"]: e for e in cur_man}
        order = [e["id"] for e in cur_man]
        for cid in args.chars:
            cfg = reg_by_id.get(cid)
            if not cfg:
                continue
            entry = {
                "id": cid,
                "label": cfg["label"],
                "p2lrt": f"./{cid}.p2lrt",
                "rigManifest": True,
                "hash": sha256_file(stage_dir / f"{cid}.p2lrt")[:10],
                "zoom": cfg.get("zoom", 1.16),
                "offsetY": cfg.get("offsetY", 62),
                "voiceZh": bool(cfg.get("voiceZh", True)),
                "voiceEn": bool(cfg.get("voiceEn", True)),
            }
            if cfg.get("mouth_mood"):
                entry["mouthMood"] = cfg["mouth_mood"]
            by_id[cid] = entry
            if cid not in order:
                order.append(cid)
        new_man = [by_id[i] for i in order if i in by_id]
        tmp_man = stage_dir / f"manifest.json.tmp.{os.getpid()}"
        tmp_man.write_text(json.dumps(new_man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_man, stage_dir / "manifest.json")
        print(f"  Synced stage/manifest.json atomically ({len(new_man)} chars)!", flush=True)
        report["promoted"] = True

        print("=== Post-Promotion Live Stage Smoke Test ===", flush=True)
        st_errs, st_info = run_stage_c_live_stage(args.chars)
        report["live_stage"] = st_info
        if st_errs:
            for e in st_errs:
                print("  ERROR:", e, flush=True)
            sys.exit(1)
        for cid, si in st_info.items():
            print(f"  [{cid}] Live Stage PASS | {si}", flush=True)

        if not args.skip_physics:
            print("=== Post-Promotion 6-Law Physics Gate ===", flush=True)
            ph = subprocess.run(
                [sys.executable, str(WS / "route_b/verify_physics_laws.py"), "--chars", *args.chars],
                cwd=str(WS),
                check=False,
            )
            if ph.returncode != 0:
                print("  ERROR: verify_physics_laws.py failed!", flush=True)
                sys.exit(1)

    Path("/tmp/verify_v54_gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL GATES GREEN! Visual strip -> {args.out_strip}", flush=True)


if __name__ == "__main__":
    main()
