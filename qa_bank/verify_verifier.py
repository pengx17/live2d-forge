#!/usr/bin/env python3
"""
"Who Validates the Validators?" — Self-Testing Mutation Suite for Route B QA Gates (`qa_bank/verify_verifier.py`).

Injects synthetic anatomical/layer defects into a passing golden character (`zzz_yixuan`) and asserts
that our deterministic gates catch 100% of injected faults (`recall == 1.0`) while maintaining `0`
false positives on unmodified clean baselines (`precision == 1.0`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROUTE_B = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROUTE_B))
import verify_layer_integrity as vli  # noqa: E402


def main() -> int:
    audit = Path("/tmp/gate_audit_mut")
    audit.mkdir(parents=True, exist_ok=True)
    cid = "zzz_yixuan"
    psd_p = ROUTE_B / "psd" / f"{cid}.psd"
    layers, order = vli.load_layers(psd_p)
    bc_base = None
    for cand in (ROUTE_B / "psd" / f"{cid}.build_manifest.json", ROUTE_B / "stage" / f"{cid}.rig_manifest.json"):
        if cand.exists():
            data = json.loads(cand.read_text("utf-8"))
            if data.get("bust_cups"):
                bc_base = dict(data["bust_cups"])
                break
    assert bc_base is not None, f"Missing bust_cups for {cid}"

    # 0. Clean baseline must PASS all 6 graduated gates
    top2_cid, top2_layers = cid, layers
    if "上衣2" not in top2_layers:
        top2_cid = "r1999_beryl"
        top2_layers, _ = vli.load_layers(ROUTE_B / "psd" / f"{top2_cid}.psd")
    base_top2 = vli.check_topwear_over_integrity(top2_cid, top2_layers, audit)
    base_arm = vli.check_arm_upper_bite(cid, layers, audit)
    base_bust = vli.check_bust_cups_geometry(cid, layers, audit, bust_cups_override=bc_base)
    base_sl = vli.check_sleeveless_double_skin(cid, layers, audit)
    base_bh = vli.check_backhair_detached_arm_slivers(cid, layers, audit)
    base_orig = vli.check_orig_rest_fidelity(cid, layers, order, audit)
    print(f"[baseline {cid}] top2={base_top2} arm={base_arm} bust={base_bust} sl={base_sl} bh_slv={base_bh} orig={base_orig}")
    assert base_top2["ok"], f"False positive on clean {cid} topwear_over: {base_top2}"
    assert base_arm["ok"], f"False positive on clean {cid} arm_upper_bite: {base_arm}"
    assert base_bust["ok"], f"False positive on clean {cid} bust_cups: {base_bust}"
    assert base_sl["ok"], f"False positive on clean {cid} sleeveless_double_skin: {base_sl}"
    assert base_bh["ok"], f"False positive on clean {cid} backhair_detached_arm_slivers: {base_bh}"
    assert base_orig["ok"], f"False positive on clean {cid} orig_rest_fidelity: {base_orig}"

    results = []

    # Mutation 1: Punch a true enclosed interior hole at the thickest interior of `上衣2`
    import cv2

    m1 = {k: v.copy() for k, v in top2_layers.items()}
    dt1 = cv2.distanceTransform((m1["上衣2"][:, :, 3] > 200).astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(int(np.argmax(dt1)), dt1.shape)
    rad = max(14, min(28, int(dt1[cy, cx] * 0.55)))
    cv2.circle(m1["上衣2"], (int(cx), int(cy)), rad, (0, 0, 0, 0), -1)
    r1 = vli.check_topwear_over_integrity(top2_cid, m1, audit)
    results.append(("mut1_top2_internal_hole", not r1["ok"], r1))
    del m1

    # Mutation 2: Fragment `上衣2` into 4 disconnected pieces
    m2 = {k: v.copy() for k, v in top2_layers.items()}
    m2["上衣2"][cy - 10 : cy + 10, :, :] = 0
    m2["上衣2"][:, cx - 10 : cx + 10, :] = 0
    r2 = vli.check_topwear_over_integrity(top2_cid, m2, audit)
    results.append(("mut2_top2_fragmented", not r2["ok"], r2))
    del m2

    # Mutation 3: Leak a bare-shoulder skin sliver component onto `上衣2` matching arm skin underneath
    m3 = {k: v.copy() for k, v in top2_layers.items()}
    fc_m = m3["顔"][:, :, 3] > 200
    skin_rgb = np.median(m3["顔"][fc_m, :3], axis=0).astype(np.uint8)
    m3["上衣2"][:] = 0
    m3["上衣2"][cy - 40 : cy + 40, cx - 25 : cx + 25, :3] = skin_rgb
    m3["上衣2"][cy - 40 : cy + 40, cx - 25 : cx + 25, 3] = 255
    m3["腕"][cy - 40 : cy + 40, cx - 25 : cx + 25, :3] = skin_rgb
    m3["腕"][cy - 40 : cy + 40, cx - 25 : cx + 25, 3] = 255
    r3 = vli.check_topwear_over_integrity(top2_cid, m3, audit)
    results.append(("mut3_top2_bare_skin", not r3["ok"], r3))
    del m3

    # Mutation 4: Bite a 40x40px chunk out of exposed upper `腕`
    m4 = {k: v.copy() for k, v in layers.items()}
    top2_a4 = m4["上衣2"][:, :, 3] if "上衣2" in m4 else np.zeros(m4["腕"].shape[:2], dtype=np.uint8)
    ays, axs = np.where((m4["腕"][:, :, 3] > 200) & (top2_a4 < 40))
    iy = int(np.percentile(ays, 25))
    band = np.abs(ays - iy) < 10
    cand_x = axs[band & (axs < 1024)]
    if len(cand_x) == 0:
        cand_x = axs[band]
    ix = int(np.median(cand_x))
    m4["腕"][iy - 36 : iy + 36, ix - 36 : ix + 36, :] = 0
    r4 = vli.check_arm_upper_bite(cid, m4, audit)
    results.append(("mut4_arm_upper_bite", not r4["ok"], r4))
    del m4

    # Mutation 5: Shift right bust cup +90px@2K outside torso silhouette onto arm
    bc5 = dict(bc_base)
    bc5["l"] = [bc_base["l"][0] + 180.0, bc_base["l"][1], bc_base["l"][2], bc_base["l"][3]]
    r5 = vli.check_bust_cups_geometry(cid, layers, audit, bust_cups_override=bc5)
    results.append(("mut5_bust_off_torso", not r5["ok"], r5))

    # Mutation 6: Drop chestCy +260px@2K down into waist/lower ribs
    bc6 = dict(bc_base)
    bc6["chestCy"] = bc_base["chestCy"] + 260.0
    bc6["r"] = [bc_base["r"][0], bc_base["r"][1] + 260.0, bc_base["r"][2], bc_base["r"][3]]
    bc6["l"] = [bc_base["l"][0], bc_base["l"][1] + 260.0, bc_base["l"][2], bc_base["l"][3]]
    r6 = vli.check_bust_cups_geometry(cid, layers, audit, bust_cups_override=bc6)
    results.append(("mut6_bust_too_low", not r6["ok"], r6))

    # Mutation 7: Paint a duplicate sleeveless lateral bare-shoulder skin lobe onto `上衣` overlapping bare `腕`
    m7 = {k: v.copy() for k, v in layers.items()}
    fc_m7 = m7["顔"][:, :, 3] > 200
    skin_rgb7 = np.median(m7["顔"][fc_m7, :3], axis=0).astype(np.uint8)
    top2_a7 = m7["上衣2"][:, :, 3] if "上衣2" in m7 else np.zeros(m7["腕"].shape[:2], dtype=np.uint8)
    ays7, axs7 = np.where((m7["腕"][:, :, 3] > 200) & (top2_a7 < 40))
    # Pick left upper arm patch strictly lateral to torso garment
    left_m7 = axs7 < 900
    if np.any(left_m7):
        y7 = int(np.percentile(ays7[left_m7], 15))
        x7 = int(np.median(axs7[left_m7 & (np.abs(ays7 - y7) < 30)]))
    else:
        y7, x7 = 880, 740
    m7["上衣"][y7 - 70 : y7 + 70, x7 - 45 : x7 + 45, :3] = skin_rgb7
    m7["上衣"][y7 - 70 : y7 + 70, x7 - 45 : x7 + 45, 3] = 255
    m7["腕"][y7 - 70 : y7 + 70, x7 - 45 : x7 + 45, :3] = skin_rgb7
    m7["腕"][y7 - 70 : y7 + 70, x7 - 45 : x7 + 45, 3] = 255
    r7 = vli.check_sleeveless_double_skin(cid, m7, audit)
    results.append(("mut7_sleeveless_double_skin", not r7["ok"], r7))
    del m7

    # Mutation 8: Inject a detached occluded back-hair sliver directly behind the upper arm (`腕`)
    m8 = {k: v.copy() for k, v in layers.items()}
    bh_k = next(k for k in ("後髪右束", "後髪左束", "後髪") if k in m8)
    m8[bh_k][y7 - 80 : y7 + 80, x7 - 30 : x7 + 30] = 0
    m8[bh_k][y7 - 40 : y7 + 40, x7 - 20 : x7 + 20] = (90, 210, 195, 255)
    r8 = vli.check_backhair_detached_arm_slivers(cid, m8, audit)
    results.append(("mut8_detached_backhair_sliver", not r8["ok"], r8))
    del m8

    # Mutation 9: Smear/color-wash a 160x160px patch inside exposed `上衣` (simulates underlap blur over emblems)
    m9 = {k: v.copy() for k, v in layers.items()}
    tw_vis = (m9["上衣"][:, :, 3] > 220) & (m9["顔"][:, :, 3] < 20)
    if "上衣2" in m9:
        tw_vis &= m9["上衣2"][:, :, 3] < 20
    dt9 = cv2.distanceTransform(tw_vis.astype(np.uint8), cv2.DIST_L2, 5)
    ty9, tx9 = np.unravel_index(int(np.argmax(dt9)), dt9.shape)
    m9["上衣"][max(0, ty9 - 90) : ty9 + 90, max(0, tx9 - 90) : tx9 + 90, :3] = (140, 140, 155)
    r9 = vli.check_orig_rest_fidelity(cid, m9, order, audit)
    results.append(("mut9_orig_topwear_smear", not r9["ok"], r9))
    del m9

    # Mutation 10: Punch an enclosed 90px-radius black hole inside opaque back hair (simulates bright hair mis-hole)
    m10 = {k: v.copy() for k, v in layers.items()}
    dt10 = cv2.distanceTransform((m10[bh_k][:, :, 3] > 220).astype(np.uint8), cv2.DIST_L2, 5)
    hy10, hx10 = np.unravel_index(int(np.argmax(dt10)), dt10.shape)
    for k in m10:
        cv2.circle(m10[k], (int(hx10), int(hy10)), 80, (0, 0, 0, 0), -1)
    r10 = vli.check_orig_rest_fidelity(cid, m10, order, audit)
    results.append(("mut10_orig_backhair_hole", not r10["ok"], r10))
    del m10

    all_ok = True
    for name, caught, detail in results:
        print(f"  [{'CAUGHT' if caught else 'MISSED'}] {name}: {detail}")
        if not caught:
            all_ok = False
    print(f"Mutation Self-Test Recall: {sum(1 for _, c, _ in results if c)}/{len(results)} ({'PASS' if all_ok else 'FAIL'})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
