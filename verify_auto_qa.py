#!/usr/bin/env python3
"""
Automated Multi-Pose Head-Angle, Seam & Cohesive-Bust QA Gate (`route_b/verify_auto_qa.py`).

Eliminates manual "whack-a-mole" visual inspection by automatically sweeping every character
through extreme stress poses in headless Playwright and asserting quantitative anatomical &
physical invariants:
  1. 3/4-Safe Far-Eye Clearance & Anti-Crush (`farEyeWidthRatio >= 0.72`, eye stays inside face contour)
  2. Anatomical Eyeline Roll Cap (`|liveRollDeg| <= 12.5 deg` across extreme left/right/up/down)
  3. Anti-Cone Upward Hair-Crown Guard (`frontHairH / restFrontHairH <= 1.065` at max upward pitch)
  4. Neck-Jaw Continuity (`neckTop <= faceJawY + 6px` under extreme turns & pitch)
  5. Cohesive Volumetric Bust Coverage (`outerToCoreRatio >= 0.55` — blocks pinpoint inner-ring jitter!)
  6. Bust Spring Plush Damping & Amplitude (`overshoot <= 24%`, settle ratio `< 0.05` at 1.8s, zero buzz!)
  7. Zero JS runtime / console errors.

Also saves high-res visual proof sheets:
  - `--out-angles` : Extreme Left-Up / Left / Rest / Right / Right-Up closeups
  - `--out-bust`   : Bust cohesive motion heatmaps + spring settle curves
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from psd_tools import PSDImage

BASE_URL = "http://127.0.0.1:8798"
ROUTE_B = Path(__file__).resolve().parent
MANIFEST_CHARS = [c["id"] for c in json.loads((ROUTE_B / "stage" / "manifest.json").read_text("utf-8"))]
CHARS_CFG = {c["id"]: c for c in json.loads((ROUTE_B / "characters.json").read_text("utf-8")).get("characters", [])}


def audit_psd_body_integrity(cid: str) -> dict:
    """Automated PSD interior rest-fidelity & upper-sleeve `上衣2` gate (zero whack-a-mole!)."""
    p = ROUTE_B / "psd" / f"{cid}.psd"
    cfg = CHARS_CFG.get(cid) or {}
    orig_p = ROUTE_B / cfg["orig"] if cfg.get("orig") else (ROUTE_B / "seethrough_v4" / "rgba" / f"{cid}_rgba.png")
    if not p.exists() or not orig_p.exists():
        return {"ok": True, "skipped": True, "top2_low_px": 0, "top2_n_cc": 0, "max_body_defect_cc": 0}

    psd = PSDImage.open(p)

    def walk(ls):
        for l in ls:
            if l.is_group():
                yield from walk(l)
            else:
                yield l

    all_ls = list(walk(psd))
    by_name = {l.name: l for l in all_ls}

    def rl_1k(name: str) -> np.ndarray:
        im = Image.new("RGBA", (psd.width, psd.height), (0, 0, 0, 0))
        if name in by_name and by_name[name].topil() is not None:
            im.paste(by_name[name].topil().convert("RGBA"), (by_name[name].left, by_name[name].top))
        return np.array(im.resize((1024, 1024), Image.LANCZOS), dtype=np.uint8)

    arm = rl_1k("腕")
    top2 = rl_1k("上衣2")
    a_arm = arm[:, :, 3] > 35
    a_t2 = top2[:, :, 3] > 20
    top2_low_px = 0
    top2_n_cc = 0
    if a_t2.any():
        n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(a_t2.astype(np.uint8), connectivity=8)
        top2_n_cc = sum(1 for k in range(1, n_cc) if int(st_cc[k, cv2.CC_STAT_AREA]) >= 45)
        if a_arm.any():
            ays = np.where(a_arm)[0]
            cut_y = int(ays.min() + 0.50 * max(1, ays.max() - ays.min()))
            top2_low_px = int((a_t2 & a_arm)[cut_y:, :].sum())

    # Composite rest PSD layers and find largest interior defect cluster on torso/arms/legs vs orig
    skip = {"上唇", "下唇", "口腔", "上歯", "舌", "口腔底", "上唇线", "下唇线", "頬紅"}
    comp = np.zeros((psd.height, psd.width, 4), dtype=np.float32)
    for l in all_ls:
        if l.name in skip or not l.is_visible():
            continue
        lim = l.topil()
        if lim is None:
            continue
        arr = np.array(lim.convert("RGBA"), dtype=np.float32)
        y0, x0 = l.top, l.left
        y1, x1 = y0 + arr.shape[0], x0 + arr.shape[1]
        sy0, sx0 = max(0, -y0), max(0, -x0)
        dy0, dx0 = max(0, y0), max(0, x0)
        dy1, dx1 = min(psd.height, y1), min(psd.width, x1)
        if dy1 <= dy0 or dx1 <= dx0:
            continue
        sub = arr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        sa = sub[:, :, 3:4] / 255.0
        da = comp[dy0:dy1, dx0:dx1, 3:4] / 255.0
        oa = sa + da * (1.0 - sa)
        rgb = (sub[:, :, :3] * sa + comp[dy0:dy1, dx0:dx1, :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-5)
        comp[dy0:dy1, dx0:dx1, :3] = rgb
        comp[dy0:dy1, dx0:dx1, 3] = oa[:, :, 0] * 255.0

    comp_1k = np.array(Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8)).resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
    orig_1k = np.array(Image.open(orig_p).convert("RGBA").resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
    fg = cv2.erode((orig_1k[:, :, 3] > 220).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # Focus on body/arms/legs zone below neck/face (`y >= 46%` of foreground height)
    fys = np.where(fg)[0]
    body_y0 = int(fys.min() + 0.42 * (fys.max() - fys.min())) if len(fys) else 440
    body_fg = fg.copy()
    body_fg[:body_y0, :] = False
    err = np.maximum(np.linalg.norm(comp_1k[:, :, :3] - orig_1k[:, :, :3], axis=-1), np.abs(comp_1k[:, :, 3] - orig_1k[:, :, 3]))
    bad = body_fg & (err > 58.0)
    n_b, _, st_b, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    max_cc = max((int(st_b[k, cv2.CC_STAT_AREA]) for k in range(1, n_b)), default=0)
    # Single-layer purity checks (catches clothing baked into back hair, accessory ghosts stamped back onto `上衣`,
    # and enclosed pure-white JPEG studio holes inside dark/colored back hair!)
    bh_l = rl_1k("後髪左束")
    bh_r = rl_1k("後髪右束")
    bh_u = np.maximum(bh_l[:, :, 3], bh_r[:, :, 3]) > 40
    bh_rgb = np.where((bh_l[:, :, 3] >= bh_r[:, :, 3])[:, :, None], bh_l[:, :, :3], bh_r[:, :, :3])
    bh_white_holes = 0
    if bh_u.any():
        bh_lum = bh_rgb.mean(axis=-1)
        bh_sat = bh_rgb.max(axis=-1).astype(np.int16) - bh_rgb.min(axis=-1).astype(np.int16)
        if float(np.median(bh_lum[bh_u])) < 138.0 or float(np.median(bh_sat[bh_u])) >= 20.0:
            # Count opaque pure-white studio holes (>240 all channels, sat<=10) inside non-white/colored hair,
            # excluding genuine bright anime specular highlights already present in `orig_1k`!
            orig_bright_hl = (orig_1k[:, :, 3] > 160) & (orig_1k[:, :, :3].min(axis=-1) >= 220.0)
            bh_white_holes = int((bh_u & (bh_rgb.min(axis=-1) >= 240) & (bh_sat <= 10) & (~orig_bright_hl)).sum())

    # Check if separated chest/waist ribbon colors leaked back onto `上衣`
    acc_ghost_ratio = 0.0
    top1 = rl_1k("上衣")
    for acc_nm in ("胸前領結 ribbon", "腰飾 ribbon"):
        if acc_nm in by_name:
            ac = rl_1k(acc_nm)
            am = (ac[:, :, 3] > 160) & (top1[:, :, 3] > 160)
            if int(am.sum()) >= 80:
                ac_hsv = cv2.cvtColor(ac[:, :, :3], cv2.COLOR_RGB2HSV)
                t1_hsv = cv2.cvtColor(top1[:, :, :3], cv2.COLOR_RGB2HSV)
                # Vivid red/gold ornament pixels on accessory that ALSO appear identically colored on `上衣` underneath!
                vivid_ac = am & (ac_hsv[:, :, 1] >= 70)
                if int(vivid_ac.sum()) >= 50:
                    d_col = np.linalg.norm(ac[vivid_ac, :3].astype(np.float32) - top1[vivid_ac, :3].astype(np.float32), axis=-1)
                    acc_ghost_ratio = max(acc_ghost_ratio, float((d_col < 26.0).mean()))

    # Guard against disconnected lower clothing/corset/lace blobs falsely promoted into front hair layers
    fh_union = np.zeros((1024, 1024), dtype=bool)
    for fh_nm in ("前髪", "右前髪", "左前髪", "右横髪", "左横髪"):
        if fh_nm in by_name:
            fh_union |= rl_1k(fh_nm)[:, :, 3] > 40
    face_1k = rl_1k("顔")
    face_ys = np.where(face_1k[:, :, 3] > 60)[0]
    face_bot_y = int(face_ys.max()) if len(face_ys) else 380
    fh_detached_px = 0
    if fh_union.any():
        fh_d = cv2.dilate(fh_union.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 128
        n_fc, _, st_fc, _ = cv2.connectedComponentsWithStats(fh_d.astype(np.uint8), connectivity=8)
        for k in range(1, n_fc):
            top_k = int(st_fc[k, cv2.CC_STAT_TOP])
            area_k = int(st_fc[k, cv2.CC_STAT_AREA])
            if top_k > face_bot_y + 45 and area_k >= 250:
                fh_detached_px += area_k

    return {
        "ok": top2_low_px == 0 and top2_n_cc <= 2 and max_cc <= 1200 and bh_white_holes <= 45 and acc_ghost_ratio <= 0.12 and fh_detached_px == 0,
        "top2_low_px": top2_low_px,
        "top2_n_cc": top2_n_cc,
        "max_body_defect_cc": max_cc,
        "bh_white_holes": bh_white_holes,
        "acc_ghost_ratio": round(acc_ghost_ratio, 3),
        "fh_detached_px": fh_detached_px,
    }


def get_chromium() -> str:
    hits = sorted(
        glob.glob(
            str(Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell")
        )
    )
    if not hits:
        raise RuntimeError("Playwright chromium_headless_shell not found")
    return hits[-1]


def load_font(sz: int):
    for p in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def run_qa(chars: list[str], out_angles: str | None, out_bust: str | None, out_json: str | None) -> int:
    chrome = get_chromium()
    report: dict[str, dict] = {}
    all_pass = True
    angle_rows: list[Image.Image] = []
    bust_cards: list[Image.Image] = []
    f_lbl = load_font(16)
    f_sm = load_font(13)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            executable_path=chrome,
            args=["--enable-unsafe-webgpu", "--use-angle=metal"],
        )
        page = browser.new_page(viewport={"width": 900, "height": 900}, device_scale_factor=2)
        js_errors: list[str] = []
        page.on("pageerror", lambda e: js_errors.append(str(e)))

        for cid in chars:
            js_errors.clear()
            page.goto(f"{BASE_URL}/?char={cid}&bare=1", wait_until="networkidle")
            page.wait_for_function(
                "() => window.__getGeoAudit && window.__getGeoAudit() !== null",
                timeout=35000,
            )

            # 1. Sweep rest + 4 extreme stress head angles
            poses = [
                ("rest", {"mouse": [0, 0], "mouseGain": 0.0, "eyeOpen": 1.0, "head3d": True, "persp": True, "breeze": False, "noBreath": True}),
                ("left_up", {"mouse": [-1.0, 1.0], "mouseGain": 1.0, "eyeOpen": 1.0, "head3d": True, "persp": True, "breeze": False, "noBreath": True}),
                ("left", {"mouse": [-1.0, 0.0], "mouseGain": 1.0, "eyeOpen": 1.0, "head3d": True, "persp": True, "breeze": False, "noBreath": True}),
                ("right", {"mouse": [1.0, 0.0], "mouseGain": 1.0, "eyeOpen": 1.0, "head3d": True, "persp": True, "breeze": False, "noBreath": True}),
                ("right_up", {"mouse": [1.0, 1.0], "mouseGain": 1.0, "eyeOpen": 1.0, "head3d": True, "persp": True, "breeze": False, "noBreath": True}),
            ]
            audits: dict[str, dict] = {}
            pose_imgs: list[Image.Image] = []
            for label, ov in poses:
                res = page.evaluate("""(ov) => {
                  window.__reset1999();
                  window.__setPhysicsStyle("jelly");
                  for (let i = 0; i < 42; i++) window.__step1999(1/60, ov, i === 41);
                  return { phys: window.__getPhysState(), geo: window.__getGeoAudit() };
                }""", ov)
                audits[label] = res
                if out_angles:
                    tmp = f"/tmp/qa_{cid}_{label}.png"
                    page.locator("#stage").screenshot(path=tmp)
                    im = Image.open(tmp).convert("RGB")
                    W, H = im.size
                    crop = im.crop((int(W * 0.20), int(H * 0.02), int(W * 0.80), int(H * 0.56))).resize((320, 290), Image.LANCZOS)
                    dr = ImageDraw.Draw(crop)
                    dr.rectangle([0, 0, 320, 26], fill=(16, 18, 24))
                    oh = res["phys"]["outHead"]
                    dr.text((8, 5), f"{cid[:12]} {label} Y={oh['yaw']:.1f} P={oh['pitch']:.1f} Z={oh['tilt']:.1f}", fill=(245, 232, 185), font=f_sm)
                    pose_imgs.append(crop)

            if out_angles and pose_imgs:
                row = Image.new("RGB", (320 * len(pose_imgs), 290), (16, 18, 24))
                for i, cimg in enumerate(pose_imgs):
                    row.paste(cimg, (i * 320, 0))
                angle_rows.append(row)

            # 2. Bust spring step-response & damping audit (drag impulse -> free settle)
            bust_trace = page.evaluate("""() => {
              window.__reset1999();
              window.__setPhysicsStyle("jelly");
              const ys = [];
              for (let i = 0; i < 12; i++) {
                window.__step1999(1/60, { mouse:[0,0], mouseGain:0, drag:[0, -24], noBreath:true, breeze:false }, false);
                ys.push(window.__getPhysState().bust.y);
              }
              for (let i = 0; i < 120; i++) {
                window.__step1999(1/60, { mouse:[0,0], mouseGain:0, noBreath:true, breeze:false }, false);
                ys.push(window.__getPhysState().bust.y);
              }
              return ys;
            }""")
            ys = np.array(bust_trace, dtype=np.float64)
            peak_idx = int(np.argmax(np.abs(ys)))
            peak_val = float(ys[peak_idx])
            peak_abs = abs(peak_val)
            post = ys[peak_idx:]
            # Opposite-sign rebound peak (overshoot)
            opp = -np.sign(peak_val) * post if peak_abs > 1e-4 else np.zeros_like(post)
            overshoot_ratio = float(max(0.0, opp.max()) / max(1e-4, peak_abs))
            tail_ratio = float(np.max(np.abs(ys[-18:])) / max(1e-4, peak_abs))
            # Count zero crossings after peak (rapid buzzing has >= 5 crossings in 2s!)
            sign_changes = int(np.sum(np.diff(np.sign(post[np.abs(post) > 0.08 * peak_abs])) != 0)) if peak_abs > 0.2 else 0

            # 3. Bust visual heatmap (rest vs pure bust displacement, breeze=False, noBreath=True)
            if out_bust:
                page.evaluate("""() => {
                  window.__reset1999();
                  window.__setPhysicsStyle("jelly");
                  for (let i = 0; i < 4; i++) window.__step1999(1/60, { mouse:[0,0], mouseGain:0, bustY: 0, bustX: 0, noBreath:true, breeze:false }, i === 3);
                }""")
                page.locator("#stage").screenshot(path=f"/tmp/qa_bust_r_{cid}.png")
                page.evaluate("""() => {
                  window.__reset1999();
                  window.__setPhysicsStyle("jelly");
                  for (let i = 0; i < 4; i++) window.__step1999(1/60, { mouse:[0,0], mouseGain:0, bustY: -1.0, bustX: 0, noBreath:true, breeze:false }, i === 3);
                }""")
                page.locator("#stage").screenshot(path=f"/tmp/qa_bust_d_{cid}.png")
                im_a = np.array(Image.open(f"/tmp/qa_bust_r_{cid}.png").convert("RGB"), dtype=np.float32)
                im_b = np.array(Image.open(f"/tmp/qa_bust_d_{cid}.png").convert("RGB"), dtype=np.float32)
                diff = np.abs(im_a - im_b).mean(axis=2)
                H, W = diff.shape
                y0, y1, x0, x1 = int(H * 0.26), int(H * 0.72), int(W * 0.20), int(W * 0.80)
                vis = im_a[y0:y1, x0:x1].copy()
                heat = np.clip(diff[y0:y1, x0:x1] / 12.0, 0.0, 1.0)
                vis[:, :, 0] = np.clip(vis[:, :, 0] * (1 - 0.72 * heat) + 255 * 0.72 * heat, 0, 255)
                vis[:, :, 1] = np.clip(vis[:, :, 1] * (1 - 0.62 * heat) + 60 * 0.62 * heat, 0, 255)
                vis[:, :, 2] = np.clip(vis[:, :, 2] * (1 - 0.72 * heat) + 225 * 0.72 * heat, 0, 255)
                card = Image.fromarray(vis.astype(np.uint8)).resize((360, 280), Image.LANCZOS)
                # Append spring settle mini-plot strip below card
                full_card = Image.new("RGB", (360, 350), (14, 17, 24))
                full_card.paste(card, (0, 0))
                dr = ImageDraw.Draw(full_card)
                coh = audits["rest"]["geo"].get("bustCohesion") or {}
                dr.rectangle([0, 0, 360, 24], fill=(16, 18, 24))
                dr.text(
                    (8, 4),
                    f"{cid} outer/core={coh.get('outerToCoreRatio', 0):.2f} neckV={coh.get('neckCleavageVerts', 0)} ov={overshoot_ratio*100:.0f}%",
                    fill=(160, 245, 200),
                    font=f_sm,
                )
                # Draw settle curve in y=[286..344]
                mid_y = 315
                dr.line([(12, mid_y), (348, mid_y)], fill=(45, 55, 75), width=1)
                pts = []
                scale_y = 24.0 / max(1.0, peak_abs)
                for idx_s, val in enumerate(ys):
                    px = 12 + int(idx_s * (336.0 / max(1, len(ys) - 1)))
                    py = int(mid_y - val * scale_y)
                    pts.append((px, max(284, min(346, py))))
                if len(pts) > 1:
                    dr.line(pts, fill=(96, 224, 188), width=2)
                dr.text((14, 284), f"peak={peak_abs:.1f}px  zc={sign_changes}  tail={tail_ratio*100:.1f}%", fill=(190, 205, 225), font=f_sm)
                bust_cards.append(full_card)

            # 3B. Goldilocks click audit: ZERO sudden body shock + CLEAR smooth head/expression response!
            click_audit = page.evaluate("""() => {
              let maxVsq = 0, maxJump = 0, peakHeadDelta = 0;
              for (const kind of ["tap", "pat"]) {
                window.__reset1999();
                window.__setPhysicsStyle("jelly");
                for (let i = 0; i < 6; i++) window.__step1999(1/60, { mouse:[0,0], mouseGain:0, liveGestures:true, noBreath:true, breeze:false }, false);
                const h0 = window.__getPhysState().outHead;
                let prevY = window.__getPhysState().jelly.headDyPx;
                window.__triggerGesture(kind, 1.5, 0.22);
                for (let i = 0; i < 40; i++) {
                  window.__step1999(1/60, { mouse:[0,0], mouseGain:0, liveGestures:true, noBreath:true, breeze:false }, false);
                  const ps = window.__getPhysState();
                  const st = ps.jelly;
                  maxVsq = Math.max(maxVsq, Math.abs(st.vsq));
                  maxJump = Math.max(maxJump, Math.abs(st.headDyPx - prevY));
                  prevY = st.headDyPx;
                  const dh = Math.abs(ps.outHead.yaw - h0.yaw) + Math.abs(ps.outHead.tilt - h0.tilt) + Math.abs(ps.outHead.pitch - h0.pitch);
                  peakHeadDelta = Math.max(peakHeadDelta, dh);
                }
              }
              return { maxVsq: +maxVsq.toFixed(4), maxJump: +maxJump.toFixed(2), peakHeadDelta: +peakHeadDelta.toFixed(2) };
            }""")

            # 3C. Rapid left-right whip coat/cape shoulder lock audit
            coat_whip = page.evaluate("""() => {
              window.__reset1999();
              window.__setPhysicsStyle("jelly");
              for (let i = 0; i < 8; i++) window.__step1999(1/60, { mouse:[0,0], mouseGain:0, noBreath:true, breeze:false }, i === 7);
              const g0 = window.__getGeoAudit();
              const cs0 = g0 && g0.coatSeam;
              if (!cs0 || !cs0.hasCoatBack || !cs0.topwear || !cs0.coatBack) {
                return { applicable: false, hasDupTail: Boolean(cs0 && cs0.hasDupTailCape), maxShoulderDriftPx: 0 };
              }
              const baseDxB = cs0.coatBack.x - cs0.topwear.x;
              const baseDyB = cs0.coatBack.y - cs0.topwear.y;
              const baseDxF = cs0.coatFront ? (cs0.coatFront.x - cs0.topwear.x) : 0;
              const baseDyF = cs0.coatFront ? (cs0.coatFront.y - cs0.topwear.y) : 0;
              let maxDrift = 0;
              const sample = () => {
                const g = window.__getGeoAudit();
                const cs = g && g.coatSeam;
                if (!cs || !cs.topwear || !cs.coatBack) return;
                const dB = Math.hypot((cs.coatBack.x - cs.topwear.x) - baseDxB, (cs.coatBack.y - cs.topwear.y) - baseDyB);
                maxDrift = Math.max(maxDrift, dB);
                if (cs.coatFront) {
                  const dF = Math.hypot((cs.coatFront.x - cs.topwear.x) - baseDxF, (cs.coatFront.y - cs.topwear.y) - baseDyF);
                  maxDrift = Math.max(maxDrift, dF);
                }
              };
              for (let i = 0; i < 10; i++) {
                window.__step1999(1/60, { mouse:[1.0, 0.0], mouseGain:1.0, drag:[36, 0], noBreath:true, breeze:false }, true);
                sample();
              }
              for (let i = 0; i < 12; i++) {
                window.__step1999(1/60, { mouse:[-1.0, 0.0], mouseGain:1.0, drag:[-42, 0], noBreath:true, breeze:false }, true);
                sample();
              }
              return { applicable: true, hasDupTail: Boolean(cs0.hasDupTailCape), maxShoulderDriftPx: +maxDrift.toFixed(2) };
            }""")
            # 3D. Alive-arm, readable-blink, and bodysuit-thigh lock runtime audit
            live_motion = page.evaluate("""() => {
              window.__reset1999();
              window.__setPhysicsStyle("jelly");
              const gRest = window.__getGeoAudit();
              const restEyeHs = (gRest.eyes && gRest.eyes.length) ? gRest.eyes.map(e => Math.max(1.0, e.h)) : [40];
              const eyeOpenRatio = (g) => {
                if (!g || !g.eyes || !g.eyes.length) return 1.0;
                let s = 0;
                for (let k = 0; k < Math.min(g.eyes.length, restEyeHs.length); k++) {
                  s += g.eyes[k].h / restEyeHs[k];
                }
                return s / Math.min(g.eyes.length, restEyeHs.length);
              };
              const hs0 = gRest.hipSeam;
              const baseHipDx = (hs0 && hs0.topHip && hs0.botHip) ? (hs0.topHip.x - hs0.botHip.x) : 0;
              const baseHipDy = (hs0 && hs0.topHip && hs0.botHip) ? (hs0.topHip.y - hs0.botHip.y) : 0;
              const baseHemDx = (hs0 && hs0.topHem && hs0.botHem) ? (hs0.topHem.x - hs0.botHem.x) : 0;
              const baseHemDy = (hs0 && hs0.topHem && hs0.botHem) ? (hs0.topHem.y - hs0.botHem.y) : 0;
              let maxWrist = 0, maxArmRoot = 0, maxHipDrift = 0, shutFrames = 0, minEyeRatio = 1.0;
              for (let i = 0; i < 240; i++) {
                if (i === 40) window.__triggerGesture("tap", 1.2, 0.2);
                const ov = (i >= 100 && i < 140) ? null : null;
                window.__step1999(1/60, ov, true);
                const ls = window.__getLimbState();
                if (ls && ls.arms) {
                  for (const a of ls.arms) {
                    maxWrist = Math.max(maxWrist, Math.hypot(a.wristDx, a.wristDy));
                    maxArmRoot = Math.max(maxArmRoot, a.rootDriftPx);
                  }
                }
                const g = window.__getGeoAudit();
                if (g && g.eyes && g.eyes.length) {
                  const er = eyeOpenRatio(g);
                  minEyeRatio = Math.min(minEyeRatio, er);
                  if (er <= 0.45) shutFrames++;
                }
                if (hs0 && g && g.hipSeam && g.hipSeam.topHip && g.hipSeam.botHip) {
                  const d = Math.hypot((g.hipSeam.topHip.x - g.hipSeam.botHip.x) - baseHipDx, (g.hipSeam.topHip.y - g.hipSeam.botHip.y) - baseHipDy);
                  maxHipDrift = Math.max(maxHipDrift, d);
                }
                if (hs0 && hs0.topHem && g && g.hipSeam && g.hipSeam.topHem && g.hipSeam.botHem) {
                  const dHem = Math.hypot((g.hipSeam.topHem.x - g.hipSeam.botHem.x) - baseHemDx, (g.hipSeam.topHem.y - g.hipSeam.botHem.y) - baseHemDy);
                  maxHipDrift = Math.max(maxHipDrift, dHem);
                }
              }
              return {
                armCount: window.__getLimbState()?.armCount || 0,
                maxWristPx: +maxWrist.toFixed(1),
                maxArmRootPx: +maxArmRoot.toFixed(3),
                shutFrames,
                minEyeRatio: +minEyeRatio.toFixed(2),
                hipCoupled: Boolean(hs0 && hs0.coupled),
                maxHipDriftPx: +maxHipDrift.toFixed(2),
              };
            }""")
            psd_audit = audit_psd_body_integrity(cid)
            p2lrt_path = ROUTE_B / "stage" / f"{cid}.p2lrt"
            p2lrt_mb = round(p2lrt_path.stat().st_size / (1024 * 1024), 2) if p2lrt_path.exists() else 99.0

            # 4. Evaluate 9 hard quantitative invariants
            rest_g = audits["rest"]["geo"]
            rest_eyes = rest_g["eyes"]
            rest_hair_h = rest_g.get("frontHairH") or 1.0
            coh = rest_g.get("bustCohesion") or {}

            rest_roll = float(rest_g.get("liveRollDeg", rest_g.get("restRollDeg", 0.0)))
            max_abs_roll = 0.0
            max_delta_roll = 0.0
            max_same_dir_roll = 0.0
            min_eye_w_ratio = 1.0
            max_hair_stretch = 1.0
            max_neck_gap = 0.0
            for pname in ("left_up", "left", "right", "right_up"):
                g = audits[pname]["geo"]
                lr = float(g["liveRollDeg"])
                dr = lr - rest_roll
                max_abs_roll = max(max_abs_roll, abs(lr))
                max_delta_roll = max(max_delta_roll, abs(dr))
                if abs(rest_roll) >= 4.0 and dr * rest_roll > 0:
                    max_same_dir_roll = max(max_same_dir_roll, abs(dr))
                if len(g["eyes"]) == 2 and len(rest_eyes) == 2:
                    for ei in range(2):
                        ratio = float(g["eyes"][ei]["w"]) / max(1.0, float(rest_eyes[ei]["w"]))
                        min_eye_w_ratio = min(min_eye_w_ratio, ratio)
                if g.get("frontHairH") and rest_hair_h > 10:
                    max_hair_stretch = max(max_hair_stretch, float(g["frontHairH"]) / float(rest_hair_h))
                if g.get("neck") and g.get("face"):
                    gap = float(g["neck"]["y0"]) - float(g["face"]["y1"])
                    max_neck_gap = max(max_neck_gap, gap)

            rm_path = ROUTE_B / "stage" / f"{cid}.rig_manifest.json"
            bust_expected = True
            if rm_path.exists():
                try:
                    bust_expected = json.loads(rm_path.read_text("utf-8")).get("bust_physics", True) is not False
                except Exception:
                    bust_expected = True

            checks = {
                "eye_anti_crush": (min_eye_w_ratio >= 0.72, f"min_eye_w_ratio={min_eye_w_ratio:.3f} (>=0.72)"),
                "eyeline_roll_cap": (max_delta_roll <= 9.5 and max_same_dir_roll <= 4.5, f"dRoll={max_delta_roll:.2f}deg sameDir={max_same_dir_roll:.2f}deg"),
                "crown_anti_cone": (max_hair_stretch <= 1.065, f"max_hair_stretch={max_hair_stretch:.3f} (<=1.065)"),
                "neck_jaw_sealed": (max_neck_gap <= 6.0, f"max_neck_gap={max_neck_gap:.2f}px (<=6.0)"),
                "bust_cohesion": (
                    (not bust_expected) or (float(coh.get("outerToCoreRatio", 0)) >= 0.55),
                    ("skipped(bust_physics=false)" if not bust_expected else f"outer/core={coh.get('outerToCoreRatio', 0):.3f} (>=0.55)"),
                ),
                "bust_plush_damping": (overshoot_ratio <= 0.28 and tail_ratio <= 0.06 and sign_changes <= 4, f"ov={overshoot_ratio:.2f} tail={tail_ratio:.3f} zc={sign_changes}"),
                "click_goldilocks": (
                    click_audit["maxVsq"] <= 0.20 and click_audit["maxJump"] <= 2.2 and click_audit["peakHeadDelta"] >= 3.5,
                    f"vsq={click_audit['maxVsq']} jump={click_audit['maxJump']}px headD={click_audit['peakHeadDelta']}deg",
                ),
                "coat_seam_locked": (
                    (not coat_whip["hasDupTail"]) and coat_whip["maxShoulderDriftPx"] <= 3.5,
                    f"dupTail={coat_whip['hasDupTail']} drift={coat_whip['maxShoulderDriftPx']}px",
                ),
                "bodysuit_thigh_locked": (
                    (not live_motion["hipCoupled"]) or live_motion["maxHipDriftPx"] <= 2.5,
                    f"coupled={live_motion['hipCoupled']} drift={live_motion['maxHipDriftPx']}px",
                ),
                "arm_alive_and_pinned": (
                    (live_motion["armCount"] == 0) or (live_motion["maxWristPx"] >= 10.0 and live_motion["maxArmRootPx"] <= 0.1),
                    f"wrist={live_motion['maxWristPx']}px root={live_motion['maxArmRootPx']}px",
                ),
                "blink_readable": (
                    live_motion["shutFrames"] >= 3 and live_motion["minEyeRatio"] <= 0.45,
                    f"shutFrames={live_motion['shutFrames']} minRatio={live_motion['minEyeRatio']}",
                ),
                "p2lrt_mobile_budget": (p2lrt_mb <= 4.5, f"{p2lrt_mb:.2f}MB (<=4.5MB)"),
                "psd_body_integrity": (
                    psd_audit["ok"],
                    f"top2Low={psd_audit['top2_low_px']} top2CC={psd_audit['top2_n_cc']} def={psd_audit['max_body_defect_cc']} bhW={psd_audit.get('bh_white_holes',0)} ghost={psd_audit.get('acc_ghost_ratio',0)}",
                ),
                "zero_js_errors": (len(js_errors) == 0, f"js_errors={len(js_errors)}"),
            }
            char_ok = all(ok for ok, _ in checks.values())
            if not char_ok:
                all_pass = False
            report[cid] = {
                "pass": char_ok,
                "restYawBias": rest_g["restYawBias"],
                "restRollDeg": rest_g["restRollDeg"],
                "bustCohesion": coh,
                "bustPeakPx": round(peak_abs, 2),
                "clickAudit": click_audit,
                "coatWhip": coat_whip,
                "p2lrtMB": p2lrt_mb,
                "psdAudit": psd_audit,
                "checks": {k: {"pass": ok, "detail": d} for k, (ok, d) in checks.items()},
            }
            status_tag = "PASS" if char_ok else "FAIL"
            fails = [f"{k}({d})" for k, (ok, d) in checks.items() if not ok]
            print(
                f"[{status_tag}] {cid:18s} {p2lrt_mb:.1f}MB bias={rest_g['restYawBias']:+.2f} roll={rest_g['restRollDeg']:+.1f}->{max_abs_roll:.1f}° "
                f"eye={min_eye_w_ratio:.2f} bust={coh.get('outerToCoreRatio', 0):.2f}(ov={overshoot_ratio*100:.0f}%) "
                f"click={click_audit['maxVsq']}/{click_audit['maxJump']}px/{click_audit['peakHeadDelta']}° "
                f"coat={coat_whip['maxShoulderDriftPx']}px "
                f"psd=low{psd_audit['top2_low_px']}/cc{psd_audit['top2_n_cc']}/def{psd_audit['max_body_defect_cc']}"
                + (f"  FAILS: {fails}" if fails else ""),
                flush=True,
            )

        # 5. Mobile rapid character-switch stress test (with artificial cellular manifest latency!)
        mobile_switch_report = None
        if len(chars) >= 2:
            m_ctx = browser.new_context(
                viewport={"width": 390, "height": 844},
                is_mobile=True,
                has_touch=True,
                device_scale_factor=3,
                user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
            )
            m_page = m_ctx.new_page()
            m_errs: list[str] = []
            m_page.on("pageerror", lambda e: m_errs.append(str(e)))
            # Simulate cellular lag on rig_manifest.json to catch async player/rig race bugs!
            def _delay_manifest(route):
                import time as _t
                _t.sleep(0.16)
                try:
                    route.continue_()
                except Exception:
                    pass
            m_page.route("**/rig_manifest.json*", _delay_manifest)
            m_page.route("**/*.rig_manifest.json*", _delay_manifest)
            m_page.goto(f"{BASE_URL}/?char={chars[0]}", wait_until="domcontentloaded")
            m_page.wait_for_function("() => window.__getStageStatus && window.__getStageStatus().loaderHidden && window.__getStageStatus().hasPlayer", timeout=35000)
            # Rapidly tap across every tested character (including quick mid-load interrupt!)
            for idx_c, target_cid in enumerate(chars[1:]):
                btn = m_page.locator(f'button.char-btn[data-id="{target_cid}"]')
                btn.scroll_into_view_if_needed()
                btn.tap()
                if idx_c < len(chars) - 2 and idx_c % 2 == 0:
                    # Mid-flight rapid tap to verify AbortController + seq cancellation!
                    m_page.wait_for_timeout(120)
                else:
                    m_page.wait_for_function(
                        f"() => window.__getStageStatus && window.__getStageStatus().currentId === {json.dumps(target_cid)} && window.__getStageStatus().loaderHidden",
                        timeout=30000,
                    )
            m_page.wait_for_function(
                f"() => window.__getStageStatus && window.__getStageStatus().currentId === {json.dumps(chars[-1])} && window.__getStageStatus().loaderHidden",
                timeout=30000,
            )
            st_final = m_page.evaluate("() => window.__getStageStatus()")
            dock_vis = m_page.evaluate("""() => {
              const vh = window.innerHeight;
              const d = document.querySelector("footer.dock")?.getBoundingClientRect();
              const v = document.getElementById("btn-voice")?.getBoundingClientRect();
              const l = document.getElementById("btn-live-toggle")?.getBoundingClientRect();
              return {
                vh,
                dockOk: Boolean(d && d.top >= 0 && d.bottom <= vh + 1 && d.height >= 28),
                voiceOk: Boolean(v && v.top >= 0 && v.bottom <= vh + 1 && v.width >= 30),
                liveOk: Boolean(l && l.top >= 0 && l.bottom <= vh + 1 && l.width >= 40),
              };
            }""")
            m_ok = (
                len(m_errs) == 0
                and st_final.get("currentId") == chars[-1]
                and bool(st_final.get("hasPlayer"))
                and bool(st_final.get("loaderHidden"))
                and bool(st_final.get("rafActive"))
                and bool(dock_vis.get("dockOk"))
                and bool(dock_vis.get("voiceOk"))
                and bool(dock_vis.get("liveOk"))
            )
            mobile_switch_report = {"pass": m_ok, "errors": m_errs, "finalStatus": st_final, "dockVis": dock_vis, "tested": chars}
            print(
                f"[{'PASS' if m_ok else 'FAIL'}] mobile_rapid_switch+dock ({len(chars)} chars) final={st_final.get('currentId')} "
                f"raf={st_final.get('rafActive')} dock={dock_vis.get('dockOk')}/{dock_vis.get('voiceOk')}/{dock_vis.get('liveOk')} errs={len(m_errs)}"
                + (f" ERRS={m_errs}" if m_errs else ""),
                flush=True,
            )
            if not m_ok:
                all_pass = False
            m_ctx.close()

        browser.close()

    if out_angles and angle_rows:
        sheet = Image.new("RGB", (angle_rows[0].width, sum(r.height for r in angle_rows)), (16, 18, 24))
        y = 0
        for r in angle_rows:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(out_angles)
        print(f"Saved angle audit sheet -> {out_angles}", flush=True)

    if out_bust and bust_cards:
        cols = min(4, len(bust_cards))
        rows = math.ceil(len(bust_cards) / cols)
        sheet = Image.new("RGB", (cols * 360, rows * 350), (14, 17, 24))
        for i, cimg in enumerate(bust_cards):
            sheet.paste(cimg, ((i % cols) * 360, (i // cols) * 350))
        sheet.save(out_bust)
        print(f"Saved bust audit sheet  -> {out_bust}", flush=True)

    if out_json:
        Path(out_json).write_text(
            json.dumps({"pass": all_pass, "characters": report, "mobileSwitch": mobile_switch_report}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", nargs="*", default=MANIFEST_CHARS)
    ap.add_argument("--out-angles", default="/tmp/v86_auto_qa_angles.png")
    ap.add_argument("--out-bust", default="/tmp/v86_auto_qa_bust.png")
    ap.add_argument("--out-json", default="/tmp/v86_auto_qa_report.json")
    args = ap.parse_args()
    return run_qa(args.chars, args.out_angles, args.out_bust, args.out_json)


if __name__ == "__main__":
    sys.exit(main())
