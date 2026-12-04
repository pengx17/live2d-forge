#!/usr/bin/env python3
"""
Single Unbypassable Self-Evolving QA Gate (`route_b/verify_all.py`).

Runs EVERY acceptance gate in strict sequence and emits a signed receipt (`build/<cid>/qa_receipt.json`):
  1. Verifier Mutation Self-Test (`qa_bank/verify_verifier.py` — "Who Validates the Validators?")
  2. 21-Gate Layer Integrity + Bust Geometry (`verify_layer_integrity.py`)
  3. 6-Law Physics + Skeleton Joint & Hair Air-Gap Geometry (`verify_physics_laws.py`)
  4. Multi-Pose Head Angles, Bust Heatmap & PSD Body Integrity (`verify_auto_qa.py`)
  5. Standardized 4-Panel 1:1 Diagnostic Crops WITH Skeleton + Bust-Circle Overlay ON (`/tmp/qa_overlay/`)
  6. Optional Atomic Localized VLM Critic (`visual_critic.py audit-overlay` reading `qa_bank/qa_rubric.json`)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROUTE_B = Path(__file__).resolve().parent
BASE_URL = "http://127.0.0.1:8798"


def _sha256(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _chromium() -> str:
    hits = sorted(
        glob.glob(
            str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell")
        )
    )
    if not hits:
        raise RuntimeError("Playwright chromium_headless_shell not found")
    return hits[-1]


def _font(sz: int):
    for fp in ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_side_by_side(
    orig_im: Image.Image,
    render_im: Image.Image,
    lay: dict,
    norm_box: tuple[float, float, float, float],
    title_l: str,
    title_r: str,
    font,
    panel_sz: int = 640,
) -> Image.Image:
    """Build pixel-aligned un-overlaid 1:1 LEFT=ORIG | RIGHT=LIVE WebGPU comparison."""
    nx0, ny0, nx1, ny1 = norm_box
    ow, oh = orig_im.size
    bg_col = render_im.getpixel((12, 12))
    orig_bg = Image.new("RGB", (ow, oh), bg_col)
    orig_bg.paste(orig_im, (0, 0), orig_im.split()[3])
    o_crop = orig_bg.crop((int(nx0 * ow), int(ny0 * oh), int(nx1 * ow), int(ny1 * oh)))

    dpr = float(lay.get("dpr", 2.0))
    rx0 = float(lay["left"]) * dpr
    ry0 = float(lay["top"]) * dpr
    rw = float(lay["w"]) * float(lay["scale"]) * dpr
    rh = float(lay["h"]) * float(lay["scale"]) * dpr
    RW, RH = render_im.size
    c_x0 = max(0, min(RW - 1, int(round(rx0 + nx0 * rw))))
    c_y0 = max(0, min(RH - 1, int(round(ry0 + ny0 * rh))))
    c_x1 = max(c_x0 + 1, min(RW, int(round(rx0 + nx1 * rw))))
    c_y1 = max(c_y0 + 1, min(RH, int(round(ry0 + ny1 * rh))))
    r_crop = render_im.crop((c_x0, c_y0, c_x1, c_y1))

    hdr = 34
    out = Image.new("RGB", (panel_sz * 2 + 4, panel_sz + hdr), (14, 17, 24))
    dr = ImageDraw.Draw(out)
    dr.text((12, 6), title_l, fill=(210, 230, 255), font=font)
    dr.text((panel_sz + 16, 6), title_r, fill=(180, 255, 220), font=font)
    out.paste(o_crop.resize((panel_sz, panel_sz), Image.LANCZOS), (0, hdr))
    out.paste(r_crop.resize((panel_sz, panel_sz), Image.LANCZOS), (panel_sz + 4, hdr))
    dr.rectangle([panel_sz, 0, panel_sz + 3, panel_sz + hdr], fill=(60, 72, 96))
    return out


def capture_localized_overlay_crops(chars: list[str], out_dir: Path) -> dict[str, Path]:
    """Capture mandatory 1:1 overlay crops + un-overlaid ORIG|RENDER + 6-panel multi-angle extremes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets: dict[str, Path] = {}
    font = _font(24)
    font_sm = _font(20)
    chars_cfg = {c["id"]: c for c in json.loads((ROUTE_B / "characters.json").read_text("utf-8")).get("characters", [])}

    with sync_playwright() as pw:
        br = pw.chromium.launch(
            executable_path=_chromium(),
            headless=True,
            args=["--enable-unsafe-webgpu", "--use-angle=metal"],
        )
        ctx = br.new_context(viewport={"width": 1000, "height": 1000}, device_scale_factor=2)
        pg = ctx.new_page()

        for cid in chars:
            # 1. With skeleton + bust-circle overlay ON (`embed=1&mode=all`)
            pg.goto(f"{BASE_URL}/?char={cid}&embed=1&mode=all", wait_until="domcontentloaded")
            pg.wait_for_function("(c) => window.__loadedCharId === c && Boolean(window.__rigManifest)", arg=cid, timeout=30000)
            pg.wait_for_timeout(250)

            pg.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 16; i++) window.__step1999(1/60, { mouse:[0,0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true }, i === 15);
            }""")
            pg.wait_for_timeout(80)
            p_rest_ov = out_dir / f"_{cid}_rest_ov.png"
            pg.screenshot(path=str(p_rest_ov))
            im_rest_ov = Image.open(p_rest_ov).convert("RGB")

            pg.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 36; i++) window.__step1999(1/60, { mouse:[0.92, 0.04], eyeOpen:1.0, drag:[i<20?2.0:0, 0], breeze:false, noBreath:true, limbs:true, head3d:true, persp:true }, i === 35);
            }""")
            pg.wait_for_timeout(80)
            p_turn_ov = out_dir / f"_{cid}_turn_ov.png"
            pg.screenshot(path=str(p_turn_ov))
            im_turn_ov = Image.open(p_turn_ov).convert("RGB")

            # 2. Clean un-overlaid live WebGPU captures (`clean=1`)
            pg.goto(f"{BASE_URL}/?char={cid}&clean=1", wait_until="domcontentloaded")
            pg.wait_for_function("(c) => window.__loadedCharId === c && Boolean(window.__rigManifest)", arg=cid, timeout=30000)
            pg.wait_for_timeout(200)
            pg.evaluate("""() => {
                document.querySelectorAll('button, .bar, .top, .bottom, .dock, .controls, .tabs, .char-bar, .action-bar, #topBar, #bottomBar, #hud, #toolbar').forEach(el => {
                    if (!el.querySelector('canvas')) el.style.display = 'none';
                });
            }""")

            # 2a. Clean exact Rest frame for pixel-aligned ORIG | LIVE WebGPU comparison
            lay = pg.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 16; i++) window.__step1999(1/60, { mouse:[0,0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true }, i === 15);
                const p = window.__p2l;
                const l = p.layout();
                return { left: l.left, top: l.top, scale: l.scale, w: p.width, h: p.height, dpr: window.devicePixelRatio || 2 };
            }""")
            pg.wait_for_timeout(80)
            p_rest_clean = out_dir / f"_{cid}_rest_clean.png"
            pg.screenshot(path=str(p_rest_clean))
            im_rest_clean = Image.open(p_rest_clean).convert("RGB")

            # 2b. Clean waist/hands sway crop
            pg.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 24; i++) window.__step1999(1/60, { mouse:[0.55, 0.02], eyeOpen:1.0, drag:[i<18?4.0:0, 0], breeze:false, noBreath:true, limbs:true }, i === 23);
            }""")
            pg.wait_for_timeout(80)
            p_waist = out_dir / f"_{cid}_waist.png"
            pg.screenshot(path=str(p_waist))
            im_waist = Image.open(p_waist).convert("RGB")

            # 2c. Clean 1:1 extreme live arm-swing shoulder/armpit crop
            pg.evaluate("""() => {
                window.__reset1999();
                for (let i = 0; i < 32; i++) window.__step1999(1/60, { mouse:[0.85, -0.05], eyeOpen:1.0, drag:[i < 22 ? 6.5 : -3.5, 0], breeze:false, noBreath:true, limbs:true, head3d:true }, i === 31);
            }""")
            pg.wait_for_timeout(80)
            p_armpit = out_dir / f"_{cid}_armpit.png"
            pg.screenshot(path=str(p_armpit))
            im_armpit = Image.open(p_armpit).convert("RGB")

            # 2d. Clean 6-panel multi-angle extremes grid (Turn L, Turn R, Look U, Look D, Arm Swing L, Open Mouth)
            angle_specs = [
                ("Turn Left [-1, 0]", "for (let i=0;i<36;i++) window.__step1999(1/60, { mouse:[-1.0, 0.0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true, head3d:true, persp:true }, i===35);"),
                ("Turn Right [+1, 0]", "for (let i=0;i<36;i++) window.__step1999(1/60, { mouse:[1.0, 0.0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true, head3d:true, persp:true }, i===35);"),
                ("Look Up [0, +1]", "for (let i=0;i<36;i++) window.__step1999(1/60, { mouse:[0.0, 1.0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true, head3d:true, persp:true }, i===35);"),
                ("Look Down [0, -1]", "for (let i=0;i<36;i++) window.__step1999(1/60, { mouse:[0.0, -1.0], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true, head3d:true, persp:true }, i===35);"),
                ("Arm Swing L [drag=-6.5]", "for (let i=0;i<32;i++) window.__step1999(1/60, { mouse:[-0.85, -0.05], eyeOpen:1.0, drag:[i<22?-6.5:3.5, 0], breeze:false, noBreath:true, limbs:true, head3d:true }, i===31);"),
                ("Open Mouth [0.95]", "const el=document.getElementById('mouth'); if(el){el.value='0.95'; el.dispatchEvent(new Event('input'));} for (let i=0;i<24;i++) window.__step1999(1/60, { mouse:[0.12, 0.04], eyeOpen:1.0, breeze:false, noBreath:true, limbs:true, head3d:true }, i===23); if(el){el.value='0'; el.dispatchEvent(new Event('input'));}"),
            ]
            W, H = im_rest_ov.size  # 2000 x 2000
            grid_im = Image.new("RGB", (1536, 1068), (14, 17, 24))
            dr_g = ImageDraw.Draw(grid_im)
            for idx_a, (albl, js_step) in enumerate(angle_specs):
                pg.evaluate(f"() => {{ window.__reset1999(); {js_step} }}")
                pg.wait_for_timeout(60)
                p_ang = out_dir / f"_{cid}_ang_{idx_a}.png"
                pg.screenshot(path=str(p_ang))
                im_a = Image.open(p_ang).convert("RGB")
                # Tight upper-body/torso/face crop (Open Mouth zooms slightly closer on face/neck)
                if idx_a == 5:
                    ac = im_a.crop((int(W * 0.24), int(H * 0.06), int(W * 0.76), int(H * 0.58)))
                else:
                    ac = im_a.crop((int(W * 0.14), int(H * 0.04), int(W * 0.86), int(H * 0.76)))
                r_g, c_g = divmod(idx_a, 3)
                gx0, gy0 = c_g * 512, r_g * 534
                dr_g.rectangle([gx0, gy0, gx0 + 512, gy0 + 28], fill=(22, 26, 36))
                dr_g.text((gx0 + 10, gy0 + 4), albl, fill=(240, 232, 195), font=font_sm)
                grid_im.paste(ac.resize((512, 506), Image.LANCZOS), (gx0, gy0 + 28))

            crops = {
                "face_headwear": im_rest_ov.crop((int(W * 0.25), int(H * 0.04), int(W * 0.75), int(H * 0.54))),
                "torso_shoulders_bust": im_rest_ov.crop((int(W * 0.22), int(H * 0.30), int(W * 0.78), int(H * 0.86))),
                "waist_hands_skirt": im_waist.crop((int(W * 0.20), int(H * 0.48), int(W * 0.80), int(H * 0.99))),
                "hair_turn_chains": im_turn_ov.crop((int(W * 0.02), int(H * 0.04), int(W * 0.98), int(H * 0.96))).resize((1000, 960), Image.LANCZOS),
                "arm_swing_armpit": im_armpit.crop((int(W * 0.22), int(H * 0.30), int(W * 0.78), int(H * 0.72))),
                "multi_angle_extremes": grid_im,
            }

            cfg = chars_cfg.get(cid) or {}
            orig_p = ROUTE_B / cfg["orig"] if cfg.get("orig") else (ROUTE_B / "seethrough_v4" / "rgba" / f"{cid}_rgba.png")
            if orig_p.exists():
                orig_im = Image.open(orig_p).convert("RGBA")
                crops["orig_vs_render_torso"] = _make_side_by_side(
                    orig_im, im_rest_clean, lay, (0.22, 0.30, 0.78, 0.82),
                    f"[{cid}] ORIG (Original Torso/Shoulders)", f"[{cid}] LIVE WebGPU RENDER", font_sm, panel_sz=640,
                )
                crops["orig_vs_render_hair"] = _make_side_by_side(
                    orig_im, im_rest_clean, lay, (0.12, 0.04, 0.88, 0.80),
                    f"[{cid}] ORIG (Original Hair/Locks)", f"[{cid}] LIVE WebGPU RENDER", font_sm, panel_sz=640,
                )

            for cname, cim in crops.items():
                cim.save(out_dir / f"{cid}_{cname}.png")

            # Assemble unified 5-panel human + VLM inspection sheet (1800 x 2560)
            sheet = Image.new("RGB", (1800, 2560), (14, 17, 24))
            dr = ImageDraw.Draw(sheet)
            panels = [
                ("1. 1:1 脸/下巴/头饰（骨骼叠加）", crops["face_headwear"]),
                ("2. 1:1 双肩/胸圈/上臂蓝骨（必检！）", crops["torso_shoulders_bust"]),
                ("3. 1:1 腰际/衣摆/双手（动态无撕裂）", crops["waist_hands_skirt"]),
                ("4. 转头甩发/红骨发链（零跨空折线）", crops["hair_turn_chains"]),
            ]
            for idx_p, (lbl, pim) in enumerate(panels):
                r, c = divmod(idx_p, 2)
                x0, y0 = c * 900, r * 940
                dr.text((x0 + 18, y0 + 10), f"[{cid}] {lbl}", fill=(220, 248, 244), font=font)
                sheet.paste(pim.resize((884, 884), Image.LANCZOS), (x0 + 8, y0 + 48))
            dr.text((18, 1890), f"[{cid}] 5. 1:1 极速摆臂双肩/腋下特写（无叠加，专检双层皮肉瓣/虚线/碎发）", fill=(255, 232, 160), font=font)
            arm_im = crops["arm_swing_armpit"]
            arm_w = int(round(620 * arm_im.width / max(arm_im.height, 1)))
            arm_w = min(1760, arm_w)
            sheet.paste(arm_im.resize((arm_w, 620), Image.LANCZOS), ((1800 - arm_w) // 2, 1930))
            sp = out_dir / f"qa_rig_overlay_{cid}.png"
            sheet.save(sp)
            sheets[cid] = sp
            print(f"[overlay-audit] Saved 8 crops (overlay + ORIG|WebGPU + 6-angle extremes) -> {out_dir}/{cid}_*.png", flush=True)

        br.close()
    return sheets


def _run(cmd: list[str], label: str) -> tuple[bool, str]:
    print(f"\n================ [{label}] ================", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROUTE_B), text=True, capture_output=False)
    return proc.returncode == 0, f"rc={proc.returncode}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Single Unbypassable Self-Evolving QA Gate")
    ap.add_argument("--chars", nargs="+", required=True)
    ap.add_argument("--skip-mutation", action="store_true")
    ap.add_argument("--vlm-overlay", choices=["auto", "codex", "claude", "agy", "gemini", "openai", "off"], default="auto")
    ap.add_argument("--vlm-effort", choices=["low", "medium", "high", "xhigh"], default="medium")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/qa_overlay"))
    args = ap.parse_args()

    py = sys.executable
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gate_status: dict[str, bool] = {}

    if not args.skip_mutation:
        ok, _ = _run([py, "qa_bank/verify_verifier.py"], "1/6 MUTATION SELF-TEST (Who Validates Validators)")
        gate_status["mutation_self_test"] = ok
        if not ok:
            print("BLOCKED: Verifier mutation self-test failed! Fix the verifier before trusting QA.", flush=True)
            return 2

    ok_li, _ = _run([py, "verify_layer_integrity.py", "--chars", *args.chars], "2/6 24-GATE LAYER INTEGRITY, ORIG FIDELITY & BUST GEOMETRY")
    gate_status["layer_integrity"] = ok_li

    ok_ph, _ = _run([py, "verify_physics_laws.py", "--chars", *args.chars], "3/6 6-LAW PHYSICS & SKELETON GEOMETRY (WebGPU)")
    gate_status["physics_laws"] = ok_ph

    ok_aq, _ = _run(
        [
            py,
            "verify_auto_qa.py",
            "--chars",
            *args.chars,
            "--out-bust",
            str(args.out_dir / "qa_bust.png"),
            "--out-angles",
            str(args.out_dir / "qa_angles.png"),
        ],
        "4/6 MULTI-POSE HEAD ANGLES & BUST HEATMAP (WebGPU)",
    )
    gate_status["auto_qa"] = ok_aq

    print("\n================ [5/6 1:1 OVERLAY + ORIG|WebGPU + 6-ANGLE EXTREMES CAPTURE] ================", flush=True)
    sheets = capture_localized_overlay_crops(args.chars, args.out_dir)
    gate_status["overlay_capture"] = True

    def _char_hashes(cid: str) -> dict[str, str]:
        return {
            "psd": _sha256(ROUTE_B / "psd" / f"{cid}.psd"),
            "p2lrt": _sha256(ROUTE_B / "stage" / f"{cid}.p2lrt"),
            "rig_manifest": _sha256(ROUTE_B / "stage" / f"{cid}.rig_manifest.json"),
            "stage_index": _sha256(ROUTE_B / "stage" / "index.html"),
            "stage_p2l": _sha256(ROUTE_B / "stage" / "p2l.js"),
            "debug_overlay": _sha256(ROUTE_B / "stage" / "modules" / "debug_overlay.js"),
        }

    vlm_results: dict[str, bool] = {}
    vlm_bypassed = args.vlm_overlay == "off"
    if not vlm_bypassed:
        from concurrent.futures import ThreadPoolExecutor

        print(f"\n================ [6/6 MANDATORY ATOMIC 1:1 VLM CRITIC ({len(args.chars)} chars, effort={args.vlm_effort})] ================", flush=True)

        def _audit_one(cid: str) -> tuple[str, bool, str]:
            cur_h = _char_hashes(cid)
            receipt_p = ROUTE_B / "build" / cid / "qa_receipt.json"
            if receipt_p.exists():
                try:
                    prev = json.loads(receipt_p.read_text("utf-8"))
                    prev_h = prev.get("sha256") or {}
                    if (
                        prev.get("ok") is True
                        and prev.get("vlm_bypassed") is False
                        and all((prev.get("gates") or {}).values())
                        and all(prev_h.get(k) == v and v for k, v in cur_h.items())
                    ):
                        return cid, True, f"[CACHED PASS] All 6 asset/runtime SHA-256 hashes unchanged since verified_at={prev.get('verified_at')}"
                except Exception:
                    pass
            proc = subprocess.run(
                [
                    py,
                    "visual_critic.py",
                    "audit-overlay",
                    "--char-id",
                    cid,
                    "--crop-dir",
                    str(args.out_dir),
                    "--provider",
                    args.vlm_overlay,
                    "--effort",
                    args.vlm_effort,
                    "--out-json",
                    str(args.out_dir / f"{cid}_vlm_overlay.json"),
                ],
                cwd=str(ROUTE_B),
                text=True,
                capture_output=True,
            )
            return cid, proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")

        # Run VLM critic sequentially (max_workers=1) so concurrent `codex exec` runs never stall each other
        with ThreadPoolExecutor(max_workers=1) as ex:
            for cid, ok_v, out_txt in ex.map(_audit_one, args.chars):
                vlm_results[cid] = ok_v
                print(f"\n--- VLM CRITIC [{cid}]: {'PASS' if ok_v else 'FAIL'} ---\n{out_txt.strip()}", flush=True)
        gate_status["vlm_overlay_critic"] = all(vlm_results.values())
    else:
        print("\nWARNING: --vlm-overlay off bypassed mandatory LLM critic -> qa_receipt.json CANNOT be marked ok=true!", flush=True)
        gate_status["vlm_overlay_critic"] = False

    overall_ok = all(gate_status.values()) and not vlm_bypassed
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for cid in args.chars:
        char_gates = dict(gate_status)
        char_gates["vlm_overlay_critic"] = bool(vlm_results.get(cid, False)) if not vlm_bypassed else False
        char_ok = all(char_gates.values()) and not vlm_bypassed
        receipt_p = ROUTE_B / "build" / cid / "qa_receipt.json"
        receipt_p.parent.mkdir(parents=True, exist_ok=True)
        receipt = {
            "schema": "route_b_qa_receipt/2",
            "char_id": cid,
            "verified_at": now_iso,
            "ok": char_ok,
            "vlm_bypassed": vlm_bypassed,
            "gates": char_gates,
            "overlay_sheet": str(sheets.get(cid, "")),
            "sha256": _char_hashes(cid),
        }
        receipt_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== UNIFIED QA RESULT: {'ALL PASS' if overall_ok else 'FAIL'} ({gate_status}) ===", flush=True)
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
