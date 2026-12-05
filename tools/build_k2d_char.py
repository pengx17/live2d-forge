import argparse
import base64
import io
import json
import math
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import p2lrt_codec as pc  # noqa: E402


def rotate_premul(img, piv, deg):
    if abs(deg) < 1e-4:
        return img.copy()
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(piv, -deg, 1.0)
    a = img[..., 3:4].astype(np.float32) / 255.0
    pm = np.concatenate([img[..., :3].astype(np.float32) * a, img[..., 3:4].astype(np.float32)], axis=2)
    warped = cv2.warpAffine(pm, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    wa = np.clip(warped[..., 3:4], 0, 255)
    rgb = np.where(wa > 0.5, np.clip(warped[..., :3] * 255.0 / np.maximum(wa, 0.5), 0, 255), 0)
    return np.concatenate([rgb, wa], axis=2).astype(np.uint8)


def over(dst, src):
    sa = src[..., 3:4].astype(np.float32) / 255.0
    da = dst[..., 3:4].astype(np.float32) / 255.0
    oa = sa + da * (1.0 - sa)
    orgb = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-6)
    return np.concatenate([np.clip(orgb, 0, 255), np.clip(oa * 255.0, 0, 255)], axis=2).astype(np.uint8)


def extract_psd_layers(psd_path):
    psd = PSDImage.open(psd_path)
    W, H = psd.size
    layers = {}
    order = []
    for l in psd.descendants():
        if l.is_group():
            continue
        x0, y0, x1, y1 = l.bbox
        if x1 <= x0 or y1 <= y0:
            continue
        pil_im = l.topil()
        if pil_im is None:
            continue
        arr = np.asarray(pil_im.convert("RGBA"), dtype=np.uint8)
        full = np.zeros((H, W, 4), dtype=np.uint8)
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x1), min(H, y1)
        if cx1 > cx0 and cy1 > cy0:
            full[cy0:cy1, cx0:cx1] = arr[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        layers[l.name] = full
        order.append(l.name)
    return W, H, layers, order


def find_orig_portrait(char_name, W, H, layers, order):
    candidates = [
        ROOT / "work" / char_name / f"{char_name}_rgba.png",
        ROOT / "seethrough_v4" / "rgba" / f"{char_name}_rgba.png",
        ROOT / "seethrough_out" / "rgba" / f"{char_name}_rgba.png",
    ]
    for p in candidates:
        if p.exists():
            im = Image.open(p).convert("RGBA")
            if im.size != (W, H):
                im = im.resize((W, H), Image.Resampling.LANCZOS)
            return np.asarray(im, dtype=np.uint8), str(p)
    comp = np.zeros((H, W, 4), dtype=np.uint8)
    for nm in order:
        if nm in ("口腔", "上唇", "下唇"):
            continue
        comp = over(comp, layers[nm])
    return comp, "psd_composite"


def compute_upright_transform(layers):
    face_a = layers["顔"][..., 3] > 24
    fys, fxs = np.where(face_a)
    fy0, fy1 = int(fys.min()), int(fys.max())
    face_h = max(1.0, float(fy1 - fy0 + 1))
    chin_x_raw = float(fxs[fys >= fy1 - 3].mean())
    piv = (chin_x_raw, float(fy1) - 0.025 * face_h)

    er_a = layers["右白目"][..., 3] > 24
    el_a = layers["左白目"][..., 3] > 24
    eyR, exR = np.where(er_a)
    eyL, exL = np.where(el_a)
    rest_roll = math.degrees(math.atan2(float(eyL.mean() - eyR.mean()), max(1.0, float(exL.mean() - exR.mean()))))
    if abs(rest_roll) < 1.2:
        rest_roll = 0.0
    up_deg = -rest_roll

    # Fixed-point refinement so headPose()'s pivot [CHIN_X, CHIN_Y - 0.025*FACE_H] in upright space equals piv.
    for _ in range(3):
        f_up = rotate_premul(layers["顔"], piv, up_deg)
        fa = f_up[..., 3] > 24
        ys, xs = np.where(fa)
        y0, y1 = int(ys.min()), int(ys.max())
        cx = float(xs[ys >= y1 - 3].mean())
        fh = max(1.0, float(y1 - y0 + 1))
        piv_up = (cx, float(y1) - 0.025 * fh)
        if math.hypot(piv_up[0] - piv[0], piv_up[1] - piv[1]) < 0.4:
            break
        ang = math.radians(-up_deg)
        dx, dy = piv_up[0] - piv[0], piv_up[1] - piv[1]
        piv = (piv[0] + dx * math.cos(ang) - dy * math.sin(ang), piv[1] + dx * math.sin(ang) + dy * math.cos(ang))

    return piv, rest_roll, up_deg


def dijkstra_vertical_seam(rgba, x_guide, y0, y1, band=48, ds=2):
    H, W = rgba.shape[:2]
    hs = max(4, (y1 - y0) // ds)
    ws = max(4, W // ds)
    sub = cv2.resize(rgba[y0:y1], (ws, hs), interpolation=cv2.INTER_AREA)
    lum = (0.3 * sub[..., 0] + 0.59 * sub[..., 1] + 0.11 * sub[..., 2]).astype(np.float32) / 255.0
    alp = sub[..., 3].astype(np.float32) / 255.0
    # Transparent gaps and dark painted grooves carry low cost so cuts snap naturally between locks.
    cost_img = np.where(alp < 0.15, 0.05, 0.16 + 1.85 * (lum ** 1.6))

    y_ds = np.linspace(0, len(x_guide) - 1, hs)
    g_ds = np.interp(y_ds, np.arange(len(x_guide)), x_guide) / ds
    b = max(4, int(round(band / ds)))

    dp = np.full((hs, ws), 1e9, dtype=np.float32)
    prev = np.full((hs, ws), -1, dtype=np.int16)
    g0 = int(round(g_ds[0]))
    for x in range(max(0, g0 - b), min(ws, g0 + b + 1)):
        dp[0, x] = cost_img[0, x] + 0.012 * abs(x - g0)

    for r in range(1, hs):
        gx = g_ds[r]
        x_lo = max(1, int(gx - b))
        x_hi = min(ws - 1, int(gx + b) + 1)
        for x in range(x_lo, x_hi):
            best_v = 1e9
            best_px = x
            for dx in (-2, -1, 0, 1, 2):
                px = x + dx
                if 0 <= px < ws:
                    v = dp[r - 1, px] + 0.055 * abs(dx) + 0.018 * (dx * dx)
                    if v < best_v:
                        best_v = v
                        best_px = px
            guide_pen = 0.010 * ((x - gx) ** 2) / max(1.0, b * 0.65)
            dp[r, x] = best_v + cost_img[r, x] + guide_pen
            prev[r, x] = best_px

    g_end = int(round(g_ds[hs - 1]))
    s0, s1 = max(0, g_end - b), min(ws, g_end + b + 1)
    x_cur = s0 + int(np.argmin(dp[hs - 1, s0:s1])) if s1 > s0 else max(0, min(ws - 1, g_end))
    xs = np.zeros(hs, dtype=np.float32)
    for r in range(hs - 1, -1, -1):
        xs[r] = x_cur * ds
        if r > 0 and prev[r, x_cur] >= 0:
            x_cur = int(prev[r, x_cur])
    xs = cv2.GaussianBlur(xs[:, None], (1, 15), 0)[:, 0]
    return np.interp(np.arange(y1 - y0), np.linspace(0, y1 - y0 - 1, hs), xs)


def soft_extract_with_overlap(src_rgba, mask_bool, expand_px=12, feather_px=10, widen_k=0.05):
    m = (mask_bool & (src_rgba[..., 3] > 8)).astype(np.uint8)
    if m.sum() < 40:
        return None
    if expand_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (expand_px * 2 + 1, expand_px * 2 + 1))
        m_exp = cv2.dilate(m, k)
    else:
        m_exp = m
    dist = cv2.distanceTransform(m_exp, cv2.DIST_L2, 5)
    inner = m.astype(np.float32)
    if feather_px > 0:
        soft = np.clip(dist / float(max(1, feather_px)), 0.0, 1.0)
        soft = soft * soft * (3.0 - 2.0 * soft)
        alpha_mul = np.where(inner > 0.5, 1.0, soft * 0.92)
    else:
        alpha_mul = m_exp.astype(np.float32)
    out = src_rgba.copy()
    out[..., 3] = np.clip(src_rgba[..., 3].astype(np.float32) * alpha_mul, 0, 255).astype(np.uint8)
    if widen_k > 0:
        ys, xs = np.where(out[..., 3] > 16)
        if len(xs) > 40:
            x0, x1 = max(0, int(xs.min()) - 24), min(out.shape[1], int(xs.max()) + 25)
            y0, y1 = max(0, int(ys.min()) - 12), min(out.shape[0], int(ys.max()) + 13)
            crop = out[y0:y1, x0:x1].astype(np.float32)
            a_c = crop[..., 3:4] / 255.0
            pm = np.concatenate([crop[..., :3] * a_c, crop[..., 3:4]], axis=2)
            ch, cw = pm.shape[:2]
            xs_row = np.arange(cw, dtype=np.float32)
            a_bin = pm[..., 3] > 24
            has = a_bin.any(1)
            if has.sum() > 8:
                cx = np.where(has, (a_bin * xs_row).sum(1) / np.maximum(a_bin.sum(1), 1), np.nan)
                idx = np.arange(ch)
                cx = np.interp(idx, idx[has], cx[has])
                cx = cv2.GaussianBlur(cx.astype(np.float32)[:, None], (1, 31), 0)[:, 0]
                mx = (cx[:, None] + (xs_row[None, :] - cx[:, None]) / (1.0 + widen_k)).astype(np.float32)
                my = np.repeat(np.arange(ch, dtype=np.float32)[:, None], cw, 1)
                rem = cv2.remap(pm, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                al = np.clip(rem[..., 3:4], 0, 255)
                rgb = np.where(al > 0.5, np.clip(rem[..., :3] * 255.0 / np.maximum(al, 0.5), 0, 255), 0)
                out[y0:y1, x0:x1] = np.concatenate([rgb, al], axis=2).astype(np.uint8)
    return out


def row_span_guides(alpha_bool, y0, y1, n_clumps):
    span_len = y1 - y0
    left = np.full(span_len, np.nan, dtype=np.float32)
    right = np.full(span_len, np.nan, dtype=np.float32)
    for i, y in enumerate(range(y0, y1)):
        xs = np.where(alpha_bool[y])[0]
        if len(xs) >= 2:
            left[i] = float(xs.min())
            right[i] = float(xs.max())
    valid = ~np.isnan(left)
    idx = np.arange(span_len)
    left = np.interp(idx, idx[valid], left[valid])
    right = np.interp(idx, idx[valid], right[valid])
    k_sm = max(9, (span_len // 14) | 1)
    left = cv2.GaussianBlur(left[:, None], (1, k_sm), 0)[:, 0]
    right = cv2.GaussianBlur(right[:, None], (1, k_sm), 0)[:, 0]
    guides = []
    for k in range(1, n_clumps):
        t = k / float(n_clumps)
        guides.append(left + t * (right - left))
    return guides, left, right


def split_hair_lobe(rgba, n_clumps, HX, R0, is_back=True, ds=2, band_scale=0.38, clip_anchors=None, chin_y=None):
    H, W = rgba.shape[:2]
    a = rgba[..., 3] > 16
    ys, xs = np.where(a)
    if len(xs) < 200:
        return [], False, None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    h_span = y1 - y0
    max_reach = float(max(abs(xs.min() - HX), abs(xs.max() - HX)))
    # True twin-tails/pigtails extend dramatically past the skull (>4.2*R0, e.g. 5.9*R0), unlike cascading long hair (~2.8-3.8*R0).
    is_twintail = bool(is_back and max_reach > 4.2 * R0 and h_span > 5.0 * R0)

    tie_pt = None
    if is_twintail:
        lobe_side = -1.0 if float(xs.mean()) < HX else 1.0
        yy_g, xx_g = np.mgrid[0:H, 0:W]
        # Exclude only the upper skull dome; keep 100% of inward-curling lower twin-tail locks below the chin.
        y_cut = chin_y if chin_y is not None else int(y0 + 0.30 * h_span)
        outer_a = a & ((yy_g >= y_cut) | (((xx_g - HX) * lobe_side) > 0.95 * R0))
        if clip_anchors:
            same_clips = [pt for pt in clip_anchors if (pt[0] - HX) * lobe_side > 0.8 * R0]
            if same_clips:
                tie_pt = [round(same_clips[0][0], 1), round(same_clips[0][1], 1)]
        if tie_pt is None and outer_a.sum() > 200:
            oys, oxs = np.where(outer_a)
            oy0 = int(oys.min())
            top_m = oys <= oy0 + int(0.10 * h_span)
            tie_pt = [round(float(oxs[top_m].mean()), 1), round(float(oys[top_m].mean()), 1)]
        # Use 3 lush full-length fanning ribbons per twin-tail so outer wisps never disconnect mid-air.
        n_clumps = 3
        a_work = outer_a if outer_a.sum() > 500 else a
        wys, wxs = np.where(a_work)
        y0, y1 = int(wys.min()), int(wys.max()) + 1
        guides, left_arr, right_arr = row_span_guides(a_work, y0, y1, n_clumps)
    else:
        a_work = a
        guides, left_arr, right_arr = row_span_guides(a_work, y0, y1, n_clumps)
        if not is_back:
            # Prevent all bangs seams from funneling into a single narrow asymmetric shoulder curl below the face.
            span_w = right_arr - left_arr
            ref_w = float(np.percentile(span_w, 80))
            wide_rows = np.where(span_w >= 0.65 * ref_w)[0]
            if len(wide_rows) >= 8:
                ref_l = float(np.median(left_arr[wide_rows]))
                ref_r = float(np.median(right_arr[wide_rows]))
                eff_l = np.where(span_w < 0.62 * ref_w, ref_l, left_arr)
                eff_r = np.where(span_w < 0.62 * ref_w, ref_r, right_arr)
                k_sm = max(11, ((y1 - y0) // 12) | 1)
                eff_l = cv2.GaussianBlur(eff_l[:, None], (1, k_sm), 0)[:, 0]
                eff_r = cv2.GaussianBlur(eff_r[:, None], (1, k_sm), 0)[:, 0]
                guides = [eff_l + (k / float(n_clumps)) * (eff_r - eff_l) for k in range(1, n_clumps)]
                left_arr, right_arr = eff_l, eff_r

    avg_w = float(np.percentile(right_arr - left_arr, 75))
    band = max(14, int(round(avg_w / max(1, n_clumps) * band_scale)))
    seams = [dijkstra_vertical_seam(rgba, g, y0, y1, band=band, ds=ds) for g in guides]
    seam_arr = np.stack(seams, axis=0)
    # Prevent multiple seams from collapsing into a single transparent valley between long side-locks.
    min_sep = max(10.0, avg_w / max(1, n_clumps) * 0.35)
    for r in range(seam_arr.shape[1]):
        col = np.sort(seam_arr[:, r])
        for k in range(1, len(col)):
            if col[k] < col[k - 1] + min_sep:
                col[k] = col[k - 1] + min_sep
        seam_arr[:, r] = col

    labels = np.full((H, W), -1, dtype=np.int16)
    for r_idx, y in enumerate(range(y0, y1)):
        row_a = a_work[y]
        if not row_a.any():
            continue
        xs_row = np.where(row_a)[0]
        labels[y, xs_row] = np.searchsorted(seam_arr[:, r_idx], xs_row)

    results = []
    for cid in range(n_clumps):
        mask = labels == cid
        if mask.sum() < 120:
            continue
        ys_c, xs_c = np.where(mask)
        ymin, ymax = float(ys_c.min()), float(ys_c.max())
        c_span = max(1.0, ymax - ymin)
        top_b = ys_c <= (ymin + 0.14 * c_span)
        bot_b = ys_c >= (ymax - 0.14 * c_span)
        own_root = [float(xs_c[top_b].mean()), float(ys_c[top_b].mean())]
        tip = [round(float(xs_c[bot_b].mean()), 1), round(float(ys_c[bot_b].mean()), 1)]
        if is_twintail and tie_pt is not None:
            # Pin every twin-tail ribbon right to the ponytail tie root so ribbons fan seamlessly without mid-air detachment.
            root = [round(tie_pt[0], 1), round(tie_pt[1], 1)]
        else:
            root = [round(own_root[0], 1), round(own_root[1], 1)]
        clump_rgba = soft_extract_with_overlap(
            rgba, mask,
            expand_px=18 if is_back else 14,
            feather_px=14 if is_back else 11,
            widen_k=0.04,
        )
        if clump_rgba is None:
            continue
        side_tag = "L" if float(xs_c.mean()) < HX else "R"
        gid = f"tt_{side_tag}" if is_twintail else (f"back_{side_tag}" if is_back else f"front_{side_tag}")
        results.append({
            "rgba": clump_rgba,
            "mask": mask,
            "root": root,
            "tip": tip,
            "cx": float(xs_c.mean()),
            "is_twintail": is_twintail,
            "group_id": gid,
        })
    return results, is_twintail, tie_pt


def extract_original_eye(orig_up, face_up, front_up, sclera_psd, iris_psd, uplash_psd, H, W):
    ea = sclera_psd[..., 3] > 24
    ys, xs = np.where(ea)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    xa, xb = x0, x1 - 1
    U_arr, L_arr = [], []
    for x in range(xa, xb + 1):
        col = np.where(ea[:, x])[0]
        if len(col) >= 2:
            U_arr.append(float(col.min()))
            L_arr.append(float(col.max()))
        else:
            U_arr.append(U_arr[-1] if U_arr else float(0.5 * (y0 + y1)))
            L_arr.append(L_arr[-1] if L_arr else float(0.5 * (y0 + y1)))
    U_sm = cv2.GaussianBlur(np.array(U_arr, dtype=np.float32)[:, None], (1, 5), 0)[:, 0]
    L_sm = cv2.GaussianBlur(np.array(L_arr, dtype=np.float32)[:, None], (1, 5), 0)[:, 0]

    crop_o = orig_up[y0:y1, x0:x1].copy()
    crop_a = ea[y0:y1, x0:x1]
    ch, cw = crop_o.shape[:2]
    rgb = crop_o[..., :3].astype(np.float32)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    sat = rgb.max(2) - rgb.min(2)
    cy_l, cx_l = np.mgrid[0:ch, 0:cw]
    ca_in = cv2.erode(crop_a.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    # Use PSD iris layer as exact geometric seed when present (style-agnostic across anime & painterly eyes).
    used_psd_iris = False
    if iris_psd is not None:
        ia_crop = (iris_psd[y0:y1, x0:x1, 3] > 40) & crop_a
        if ia_crop.sum() > 80:
            iy_p, ix_p = np.where(ia_crop)
            px_l = float(0.5 * (ix_p.min() + ix_p.max()))
            rx_i = max(12.0, 0.5 * (ix_p.max() - ix_p.min()) + 0.8)
            ry_i = max(12.0, 0.5 * (iy_p.max() - iy_p.min()) + 0.8)
            py_l = float(0.5 * (iy_p.min() + iy_p.max()))
            used_psd_iris = True
    if not used_psd_iris:
        iris_cand = ca_in & ((lum < 176) | ((lum < 210) & (sat > 18))) & (cx_l > cw * 0.14) & (cx_l < cw * 0.86)
        n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(iris_cand.astype(np.uint8), connectivity=8)
        best_cc = max(range(1, n_cc), key=lambda k: st_cc[k, 4]) if n_cc > 1 else 0
        imask_cc = (lab_cc == best_cc) if best_cc > 0 else iris_cand
        iy_cc, ix_cc = np.where(imask_cc)
        px_l = float(0.5 * (ix_cc.min() + ix_cc.max()))
        rx_i = max(12.0, 0.5 * (ix_cc.max() - ix_cc.min()) + 0.6)
        ry_i = max(12.0, rx_i * 0.94)
        py_l = float(iy_cc.max()) - ry_i * 0.90

    dist_p = np.hypot((cx_l - px_l) / rx_i, (cy_l - py_l) / ry_i)
    iris_alpha = np.clip((1.03 - dist_p) / 0.10, 0.0, 1.0)

    pad_top = 8
    ic_ext = np.zeros((ch + pad_top, cw, 4), dtype=np.uint8)
    ic_ext[pad_top:, :, :3] = crop_o[..., :3]
    ic_ext[pad_top:, :, 3] = np.clip(iris_alpha * np.where(crop_a, 255.0, 0.0), 0, 255).astype(np.uint8)
    valid_top = crop_a & (dist_p < 0.92) & (cy_l < py_l + 2)
    top_dark = np.percentile(crop_o[valid_top, :3], 22, axis=0).astype(np.float32) if valid_top.any() else np.array([56, 54, 52], dtype=np.float32)
    for r_e in range(ch + pad_top):
        yl = r_e - pad_top
        for c_e in range(cw):
            dp = np.hypot((c_e - px_l) / rx_i, (yl - py_l) / ry_i)
            if dp <= 1.03 and ic_ext[r_e, c_e, 3] < 210 and yl < py_l:
                av = int(np.clip((1.03 - dp) / 0.10, 0.0, 1.0) * 255.0)
                ic_ext[r_e, c_e, :3] = np.clip(top_dark * (0.86 + 0.14 * max(0.0, 1.0 - dp)), 0, 255).astype(np.uint8)
                ic_ext[r_e, c_e, 3] = max(ic_ext[r_e, c_e, 3], av)
    iris_full = np.zeros((H, W, 4), dtype=np.uint8)
    iris_full[max(0, y0 - pad_top):y1, x0:x1] = ic_ext[max(0, pad_top - y0):]

    hair_occ = front_up[..., 3] > 110
    face_in = face_up[..., 3] > 32
    hair_c = hair_occ[y0:y1, x0:x1]
    scl_cand = ca_in & (dist_p > 1.08) & (~hair_c) & (lum > 105)
    if scl_cand.sum() < 12:
        scl_cand = crop_a & (dist_p > 1.08) & (~hair_c) & (lum > 80)
    base_scl = np.percentile(crop_o[scl_cand, :3], 55, axis=0).astype(np.float32) if scl_cand.sum() >= 8 else np.array([218.0, 214.0, 212.0], dtype=np.float32)
    scl_lum_med = float(np.median(lum[scl_cand])) if scl_cand.sum() >= 8 else 200.0
    scl_dark_thr = min(118.0, max(72.0, scl_lum_med * 0.64))
    col_u = np.clip(U_sm - float(y0), 0.0, float(max(1, ch - 1)))[None, :]
    col_l = np.clip(L_sm - float(y0), col_u + 4.0, float(max(5, ch - 1)))[None, :]
    y_norm = np.clip((cy_l - col_u) / np.maximum(4.0, col_l - col_u), 0.0, 1.0)
    top_sh = 0.74 + 0.26 * np.clip(y_norm / 0.56, 0.0, 1.0)
    x_edge = np.abs(2.0 * cx_l / max(1.0, float(cw - 1)) - 1.0)
    corner_sh = 1.0 - 0.14 * np.clip((x_edge - 0.45) / 0.55, 0.0, 1.0) ** 2
    sh_rgb = np.stack([top_sh * corner_sh * 0.99, top_sh * corner_sh * 0.995, top_sh * corner_sh * 1.005], axis=-1)
    base_fill = np.clip(base_scl[None, None, :] * sh_rgb, 0, 255).astype(np.float32)
    w_orig_scl = (
        np.clip((dist_p - 1.04) / 0.16, 0.0, 1.0)
        * np.clip((lum - scl_dark_thr) / 28.0, 0.0, 1.0)
        * (~hair_c).astype(np.float32)
    )
    scl_rgb = base_fill * (1.0 - w_orig_scl[..., None]) + rgb * w_orig_scl[..., None]
    scl_crop = np.zeros((ch, cw, 4), dtype=np.uint8)
    scl_crop[..., :3] = np.clip(scl_rgb, 0, 255).astype(np.uint8)
    scl_crop[..., 3] = sclera_psd[y0:y1, x0:x1, 3]
    sclera_full = np.zeros((H, W, 4), dtype=np.uint8)
    sclera_full[y0:y1, x0:x1] = scl_crop

    vis_scl_mask = crop_a & ((dist_p <= 1.05) | ((lum >= scl_dark_thr) & (~hair_c)))
    if vis_scl_mask.any():
        vis_xs = np.where(vis_scl_mask.any(axis=0))[0]
        vis_xa, vis_xb = int(x0 + vis_xs.min()), int(x0 + vis_xs.max())
    else:
        vis_xa, vis_xb = xa, xb

    pad_l = max(34, int(round(cw * 0.44)))
    rx0, ry0 = max(0, x0 - pad_l), max(0, y0 - max(28, int(round(ch * 0.50))))
    rx1, ry1 = min(W, x1 + pad_l), min(H, y1 + max(18, int(round(ch * 0.30))))
    ro = orig_up[ry0:ry1, rx0:rx1, :3].astype(np.float32)
    rf = face_up[ry0:ry1, rx0:rx1, :3].astype(np.float32)
    rh, rw = ro.shape[:2]
    yy_r, xx_r = np.mgrid[ry0:ry1, rx0:rx1]

    o_lum = 0.299 * ro[..., 0] + 0.587 * ro[..., 1] + 0.114 * ro[..., 2]
    f_lum = 0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]
    dark_diff = np.maximum(0.0, f_lum - o_lum)

    xs_u = np.arange(xa, xb + 1, dtype=np.float32)
    U_ext = np.interp(np.arange(rx0, rx1, dtype=np.float32), xs_u, U_sm)
    L_ext = np.interp(np.arange(rx0, rx1, dtype=np.float32), xs_u, L_sm)
    mid_ext = 0.5 * (U_ext + L_ext)

    ea_r = ea[ry0:ry1, rx0:rx1]
    ea_in = cv2.erode(ea.astype(np.uint8), np.ones((5, 5), np.uint8))[ry0:ry1, rx0:rx1] > 0
    dist_r = np.hypot((xx_r - (x0 + px_l)) / rx_i, (yy_r - (y0 + py_l)) / ry_i)
    hair_r = hair_occ[ry0:ry1, rx0:rx1]
    hair_r_closed = cv2.morphologyEx(hair_r.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 128
    valid_r = face_in[ry0:ry1, rx0:rx1] & (~(hair_r | (hair_r_closed & (~ea_r)))) & (~ea_in)
    # Retain dark upper/outer eyelash & liner pixels that overlap the PSD sclera mask outside the iris,
    # plus neutral-black upper-lid eyeliner along the top rim so sliding the iris never reveals a circular bite.
    o_sat = ro.max(2) - ro.min(2)
    in_ea_dark = ea_r & (~hair_r) & (dist_r > 1.06) & (o_lum < scl_dark_thr)
    top_rim_depth = min(14.0, max(5.0, ch * 0.14))
    top_rim_dark = ea_r & (~hair_r) & (yy_r <= (U_ext[None, :] + top_rim_depth)) & (dist_r > 0.86) & (o_lum < min(64.0, scl_dark_thr * 0.65)) & (o_sat < 28.0)
    ea_dark_a = np.clip((scl_dark_thr - o_lum) / 36.0, 0.0, 1.0)

    lash_h_up = min(26.0, max(12.0, ch * 0.22))
    h_pad = max(28.0, cw * 0.36)
    upper_zone = valid_r & (yy_r <= (mid_ext[None, :] + 3.0)) & (yy_r >= (U_ext[None, :] - lash_h_up))
    h_feather = np.clip((xx_r - (xa - h_pad)) / 6.0, 0.0, 1.0) * np.clip(((xb + h_pad) - xx_r) / 6.0, 0.0, 1.0)
    up_alpha = np.where(upper_zone, np.clip((dark_diff - 26.0) / 42.0, 0.0, 1.0) * h_feather, 0.0)
    up_alpha = np.maximum(up_alpha, np.where((in_ea_dark | top_rim_dark) & (yy_r <= mid_ext[None, :] + 2.5), ea_dark_a, 0.0))

    up_cc_m = (up_alpha > 0.12).astype(np.uint8)
    n_u, lab_u, st_u, _ = cv2.connectedComponentsWithStats(up_cc_m, connectivity=8)
    keep_u = np.zeros_like(up_cc_m)
    for k in range(1, n_u):
        if st_u[k, 4] >= 12:
            keep_u[lab_u == k] = 1
    up_alpha = np.where(cv2.dilate(keep_u, np.ones((5, 5), np.uint8)) > 0, up_alpha, 0.0)

    core_lash = ro[up_alpha > 0.65]
    lash_dark = np.percentile(core_lash, 20, axis=0).astype(np.float32) if len(core_lash) > 16 else np.array([42.0, 36.0, 36.0], dtype=np.float32)
    up_rgba_r = np.zeros((rh, rw, 4), dtype=np.uint8)
    up_rgb = np.where(up_alpha[..., None] < 0.7, ro * 0.65 + lash_dark[None, None, :] * 0.35, ro)

    if uplash_psd is not None:
        ps_crop = uplash_psd[ry0:ry1, rx0:rx1]
        ps_a = ps_crop[..., 3].astype(np.float32) / 255.0
        ps_rgb = ps_crop[..., :3].astype(np.float32)
        ps_not_pink = (ps_rgb.mean(axis=-1) < 130.0) & ((ps_rgb[..., 0] - ps_rgb[..., 2]) < 34.0)
        occ_r = cv2.dilate(hair_r.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fill_zone = occ_r & (dist_r > 1.06) & (ps_a > 0.08) & ps_not_pink
        up_rgb = np.where(fill_zone[..., None] & (ps_a > up_alpha)[..., None], ps_rgb, up_rgb)
        up_alpha = np.where(fill_zone, np.maximum(up_alpha, ps_a), up_alpha)

    up_cc2 = (up_alpha > 0.14).astype(np.uint8)
    n_u2, lab_u2, st_u2, cen_u2 = cv2.connectedComponentsWithStats(up_cc2, connectivity=8)
    if n_u2 > 2:
        main_u = max(range(1, n_u2), key=lambda kk: int(st_u2[kk, 4]))
        main_y0 = int(st_u2[main_u, 1])
        keep_u2 = (lab_u2 == main_u).astype(np.uint8)
        for kk in range(1, n_u2):
            if kk == main_u:
                continue
            xk0 = int(st_u2[kk, 0])
            wk = int(st_u2[kk, 2])
            hk = int(st_u2[kk, 3])
            yk0 = int(st_u2[kk, 1])
            yk1 = yk0 + hk
            cx_k = rx0 + xk0 + 0.5 * wk
            if hk > 2.0 * max(1, wk) and (cx_k < xa - 4.0 or cx_k > xb + 18.0):
                continue
            if yk1 < main_y0 + 8 and int(st_u2[kk, 4]) < 60:
                continue
            if yk1 >= main_y0 + 2 and int(st_u2[kk, 4]) >= 18:
                keep_u2[lab_u2 == kk] = 1
        up_alpha = np.where(cv2.dilate(keep_u2, np.ones((5, 5), np.uint8)) > 0, up_alpha, 0.0)

    up_rgba_r[..., :3] = np.clip(up_rgb, 0, 255).astype(np.uint8)
    up_rgba_r[..., 3] = np.clip(up_alpha * 255.0, 0, 255).astype(np.uint8)
    upper_lash_full = np.zeros((H, W, 4), dtype=np.uint8)
    upper_lash_full[ry0:ry1, rx0:rx1] = up_rgba_r

    lower_zone = valid_r & (yy_r > (mid_ext[None, :] + 1.0)) & (yy_r <= (L_ext[None, :] + 16.0)) & (xx_r >= xa - 12) & (xx_r <= xb + 12)
    lo_alpha = np.where(lower_zone, np.clip((dark_diff - 10.0) / 50.0, 0.0, 1.0), 0.0)
    lo_alpha = np.maximum(lo_alpha, np.where(in_ea_dark & (yy_r > mid_ext[None, :] + 1.5), ea_dark_a, 0.0))
    lo_rgba_r = np.zeros((rh, rw, 4), dtype=np.uint8)
    lo_rgb = np.where(lo_alpha[..., None] < 0.7, ro * 0.65 + lash_dark[None, None, :] * 0.35, ro)
    lo_rgba_r[..., :3] = np.clip(lo_rgb, 0, 255).astype(np.uint8)
    lo_rgba_r[..., 3] = np.clip(lo_alpha * 255.0, 0, 255).astype(np.uint8)
    lower_lash_full = np.zeros((H, W, 4), dtype=np.uint8)
    lower_lash_full[ry0:ry1, rx0:rx1] = lo_rgba_r

    lid_skin = np.zeros((rh, rw, 4), dtype=np.uint8)
    lid_top = max(14.0, ch * 0.30)
    lid_zone = (yy_r >= (U_ext[None, :] - lid_top)) & (yy_r <= (U_ext[None, :] + 5.0)) & (xx_r >= xa - 5) & (xx_r <= xb + 5) & face_in[ry0:ry1, rx0:rx1]
    t_top = np.clip((yy_r - (U_ext[None, :] - lid_top)) / 7.0, 0.0, 1.0)
    t_bot = np.clip(((U_ext[None, :] + 5.0) - yy_r) / 4.0, 0.0, 1.0)
    t_x = np.clip((xx_r - (xa - 5.0)) / 6.0, 0.0, 1.0) * np.clip(((xb + 5.0) - xx_r) / 6.0, 0.0, 1.0)
    ls_a = np.where(lid_zone, t_top * t_bot * t_x, 0.0)
    shadow_edge = 1.0 - 0.03 * np.clip(1.0 - np.abs(yy_r - U_ext[None, :]) / 4.5, 0.0, 1.0)
    upper_band = lid_zone & (~hair_r)
    cheek_band = (yy_r >= (L_ext[None, :] + 6.0)) & (yy_r <= (L_ext[None, :] + max(24.0, ch * 0.55))) & (xx_r >= xa) & (xx_r <= xb) & face_in[ry0:ry1, rx0:rx1] & (~hair_r)
    lid_rf = rf.copy()
    if int(lid_zone.sum()) >= 40:
        ref_rgb = rf[upper_band] if int(upper_band.sum()) >= 40 else (rf[cheek_band] if int(cheek_band.sum()) >= 40 else rf[lid_zone])
        ref_lum = ref_rgb.mean(axis=-1)
        clean_sel = ref_lum >= float(np.percentile(ref_lum, 60))
        lid_med = np.median(ref_rgb[clean_sel], axis=0) if np.any(clean_sel) else np.median(ref_rgb, axis=0)
        cheek_med = np.median(rf[cheek_band], axis=0) if int(cheek_band.sum()) >= 40 else lid_med
        ghost_w = np.clip((float(lid_med.mean()) - 28.0 - rf.mean(axis=-1)) / 24.0, 0.0, 1.0)
        ghost_w = cv2.GaussianBlur(ghost_w.astype(np.float32), (0, 0), 2.5)
        lid_clean = rf * (1.0 - ghost_w[..., None]) + lid_med[None, None, :] * ghost_w[..., None]
        src_w = (face_in[ry0:ry1, rx0:rx1] & (~hair_r)).astype(np.float32)
        sig_l = max(6.0, cw * 0.08)
        den_l = cv2.GaussianBlur(src_w, (0, 0), sig_l) + 1e-3
        lid_sm = np.empty_like(lid_clean)
        for c_i in range(3):
            lid_sm[..., c_i] = (cv2.GaussianBlur(lid_clean[..., c_i] * src_w, (0, 0), sig_l) + lid_med[c_i] * 1e-3) / den_l
        lid_rf = lid_sm * 0.62 + cheek_med[None, None, :] * 0.38
    lid_skin[..., :3] = np.clip(lid_rf * shadow_edge[..., None], 0, 255).astype(np.uint8)
    lid_skin[..., 3] = np.clip(ls_a * 255.0, 0, 255).astype(np.uint8)
    lid_skin_full = np.zeros((H, W, 4), dtype=np.uint8)
    lid_skin_full[ry0:ry1, rx0:rx1] = lid_skin

    curve = {
        "xa": xa, "xb": xb,
        "visXa": vis_xa, "visXb": vis_xb,
        "U": [round(float(v), 2) for v in U_sm],
        "L": [round(float(v), 2) for v in L_sm],
        "iris": [round(float(x0 + px_l), 2), round(float(y0 + py_l), 2)],
    }
    return sclera_full, iris_full, lid_skin_full, upper_lash_full, lower_lash_full, curve


def extract_p2l_mouth(char_name, piv, up_deg, parts_dir, add_raw_layer):
    p2l_path = ROOT / "stage" / f"{char_name}.p2lrt"
    if not p2l_path.exists():
        return None
    pf = pc.load_p2lrt(p2l_path)
    pnames = [p["id"] for p in pf.params]
    mouth_meshes = [m for m in pf.meshes if "Mouth" in pf.sget(m.sid)]
    if not mouth_meshes:
        return None
    mouth_meshes.sort(key=lambda m: m.draw_order)

    M = cv2.getRotationMatrix2D(piv, -up_deg, 1.0) if abs(up_deg) >= 1e-4 else None

    def to_upright(pts_local, par_idx):
        pts_c = pc.deformer_to_canvas_rest(pf, par_idx, pts_local)
        if M is None:
            return pts_c.astype(np.float32)
        x = M[0, 0] * pts_c[:, 0] + M[0, 1] * pts_c[:, 1] + M[0, 2]
        y = M[1, 0] * pts_c[:, 0] + M[1, 1] * pts_c[:, 1] + M[1, 2]
        return np.stack([x, y], axis=-1).astype(np.float32)

    def b64_f32(arr):
        return base64.b64encode(np.asarray(arr, dtype="<f4").ravel().tobytes()).decode("ascii")

    def b64_u16(arr):
        return base64.b64encode(np.asarray(arr, dtype="<u2").ravel().tobytes()).decode("ascii")

    def b64_i16_q20(delta_arr):
        q = np.clip(np.round(np.asarray(delta_arr, dtype=np.float32).ravel() * 20.0), -32767, 32767).astype("<i2")
        return base64.b64encode(q.tobytes()).decode("ascii")

    tex_cache = {}
    out_meshes = []
    for k_idx, m in enumerate(mouth_meshes):
        tp = m.texture_page
        if tp not in tex_cache:
            tex_cache[tp] = Image.open(io.BytesIO(pf.textures[tp]["payload"])).convert("RGBA")
        atlas = tex_cache[tp]
        aw, ah = atlas.size

        uv = np.frombuffer(m.uvs[2], dtype="<f4").reshape(-1, 2).copy()
        idx_codec, _, idx_raw = m.indices
        idx = np.frombuffer(idx_raw, dtype="<u2" if idx_codec == 16 else "<u4").astype(np.uint16)

        px0 = max(0, int(math.floor(float(uv[:, 0].min()) * aw)) - 2)
        py0 = max(0, int(math.floor(float(uv[:, 1].min()) * ah)) - 2)
        px1 = min(aw, int(math.ceil(float(uv[:, 0].max()) * aw)) + 2)
        py1 = min(ah, int(math.ceil(float(uv[:, 1].max()) * ah)) + 2)
        cw, ch = max(2, px1 - px0), max(2, py1 - py0)
        crop_im = atlas.crop((px0, py0, px0 + cw, py0 + ch))
        uv_remapped = np.stack([
            (uv[:, 0] * aw - px0) / float(cw),
            (uv[:, 1] * ah - py0) / float(ch),
        ], axis=-1).astype(np.float32)

        layer_nm = f"口P2L_{k_idx}"
        add_raw_layer(layer_nm, "頭/顔/口P2L", crop_im)

        rest_local = np.frombuffer(m.positions[2], dtype="<f4").reshape(-1, 2)
        rest_up = to_upright(rest_local, m.parent)

        grid_out = None
        if m.grid:
            ax_list, cells = m.grid
            axes_out = [{"p": pnames[pr], "k": [round(float(x), 4) for x in ks]} for pr, ks in ax_list]
            cells_out = []
            for coords, val in cells:
                d_loc = np.frombuffer(val[2], dtype="<f4").reshape(-1, 2)
                pts_up = to_upright(rest_local + d_loc, m.parent)
                cells_out.append({"c": list(coords), "d": b64_i16_q20(pts_up - rest_up)})
            grid_out = {"axes": axes_out, "cells": cells_out}

        binds_out = []
        for pr, ks, neu, vals, _lims in m.bindings:
            pname = pnames[pr]
            k_list = [round(float(x), 4) for x in ks]
            v_list = []
            any_nz = False
            for vi, v in enumerate(vals):
                if v is None or vi == neu:
                    v_list.append(None)
                    continue
                d_loc = np.frombuffer(v[0][2], dtype="<f4").reshape(-1, 2)
                if float(np.abs(d_loc).max()) < 1e-6:
                    v_list.append(None)
                    continue
                delta_up = to_upright(rest_local + d_loc, m.parent) - rest_up
                if float(np.abs(delta_up).max()) < 0.04:
                    v_list.append(None)
                    continue
                any_nz = True
                v_list.append(b64_i16_q20(delta_up))
            if any_nz:
                binds_out.append({"p": pname, "k": k_list, "n": int(neu), "d": v_list})

        op_ch = None
        mul_ch = None
        for ch_id, kind, cg in m.channels:
            if cg is None or not cg[0]:
                continue
            pr0, ks0 = cg[0][0]
            if ch_id == 1 and kind == 0:
                op_ch = {
                    "p": pnames[pr0],
                    "k": [round(float(x), 4) for x in ks0],
                    "v": [round(float(v), 4) for _, v in sorted(cg[1], key=lambda it: it[0][0])],
                }
            elif ch_id == 2 and kind == 1:
                mul_ch = {
                    "p": pnames[pr0],
                    "k": [round(float(x), 4) for x in ks0],
                    "v": [[round(float(c), 4) for c in v] for _, v in sorted(cg[1], key=lambda it: it[0][0])],
                }

        out_meshes.append({
            "id": pf.sget(m.sid),
            "tex": layer_nm,
            "nv": int(rest_up.shape[0]),
            "rest": b64_f32(rest_up),
            "uv": b64_f32(uv_remapped),
            "idx": b64_u16(idx),
            "grid": grid_out,
            "bindings": binds_out,
            "opacity": float(m.opacity),
            "opCh": op_ch,
            "mulCh": mul_ch,
            "mul": [round(float(c), 4) for c in m.multiply],
        })
    return {"qScale": 0.05, "meshes": out_meshes}


def build_character(char_name):
    psd_path = ROOT / "psd" / f"{char_name}.psd"
    if not psd_path.exists():
        raise FileNotFoundError(f"PSD not found: {psd_path}")

    W, H, raw_layers, order = extract_psd_layers(psd_path)
    orig_raw, orig_src = find_orig_portrait(char_name, W, H, raw_layers, order)
    piv, rest_roll, up_deg = compute_upright_transform(raw_layers)

    def get_up(nm):
        return rotate_premul(raw_layers[nm], piv, up_deg) if nm in raw_layers else None

    orig_up = rotate_premul(orig_raw, piv, up_deg)
    face_up = get_up("顔")
    front_up = get_up("前髪")
    for extra_f in ("右前髪", "左前髪"):
        if extra_f in raw_layers:
            front_up = over(front_up, get_up(extra_f))
    side_hair_layers = [(nm, get_up(nm)) for nm in ("右横髪", "左横髪") if nm in raw_layers]
    front_occ = front_up.copy()
    for _, s_up in side_hair_layers:
        front_occ = over(front_occ, s_up)

    scleraR, irisR, lidSkinR, upLashR, loLashR, eyeR_curve = extract_original_eye(
        orig_up, face_up, front_occ, get_up("右白目"), get_up("右瞳"), get_up("右上まつ毛"), H, W
    )
    scleraL, irisL, lidSkinL, upLashL, loLashL, eyeL_curve = extract_original_eye(
        orig_up, face_up, front_occ, get_up("左白目"), get_up("左瞳"), get_up("左上まつ毛"), H, W
    )

    fa = face_up[..., 3] > 24
    ys_f, xs_f = np.where(fa)
    y0_f, y1_f = int(ys_f.min()), int(ys_f.max())
    face_h = y1_f - y0_f + 1
    chin_x = float(xs_f[ys_f >= y1_f - 3].mean())
    eye_mid_x = 0.5 * (eyeR_curve["iris"][0] + eyeL_curve["iris"][0])
    eye_mid_y = 0.5 * (eyeR_curve["iris"][1] + eyeL_curve["iris"][1])
    HX = round(0.5 * (eye_mid_x + chin_x), 2)

    RL_raw, RR_raw, R_raw = [], [], []
    for y in range(y0_f, y1_f + 1):
        row = np.where(fa[y])[0]
        if len(row) >= 2:
            rl = max(8.0, HX - float(row.min()))
            rr = max(8.0, float(row.max()) - HX)
        else:
            rl = RL_raw[-1] if RL_raw else 10.0
            rr = RR_raw[-1] if RR_raw else 10.0
        RL_raw.append(rl)
        RR_raw.append(rr)
        R_raw.append(0.5 * (rl + rr))
    RL_sm = cv2.GaussianBlur(np.array(RL_raw, dtype=np.float32)[:, None], (1, 13), 0)[:, 0]
    RR_sm = cv2.GaussianBlur(np.array(RR_raw, dtype=np.float32)[:, None], (1, 13), 0)[:, 0]
    R_sm = cv2.GaussianBlur(np.array(R_raw, dtype=np.float32)[:, None], (1, 13), 0)[:, 0]
    R0 = float(R_sm.max())

    face_curve = {
        "cx": HX,
        "chinX": round(chin_x, 2),
        "y0": y0_f,
        "R": [round(float(v), 2) for v in R_sm],
        "RL": [round(float(v), 2) for v in RL_sm],
        "RR": [round(float(v), 2) for v in RR_sm],
    }

    closed_up = get_up("閉口").copy()
    # Clean stray non-mouth pixels (e.g. nose tip fragment) by keeping the main component closest to mouth level.
    ma_cc_n, ma_lbl, ma_st, ma_cen = cv2.connectedComponentsWithStats((closed_up[..., 3] > 24).astype(np.uint8), connectivity=8)
    if ma_cc_n > 2:
        best_ci = 1
        best_sc = -1.0
        for ci in range(1, ma_cc_n):
            area_c = float(ma_st[ci, cv2.CC_STAT_AREA])
            if area_c < 18:
                continue
            dx_c = abs(float(ma_cen[ci][0]) - HX)
            sc = area_c / (1.0 + (dx_c / max(1.0, 0.35 * R0)) ** 2)
            if sc > best_sc:
                best_sc = sc
                best_ci = ci
        keep_m = ma_lbl == best_ci
        keep_m = cv2.dilate(keep_m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        closed_up[~keep_m] = 0
    ma = closed_up[..., 3] > 24
    mys, mxs = np.where(ma)
    m_xa, m_xb = int(mxs.min()), int(mxs.max())
    m_Y = []
    for x in range(m_xa, m_xb + 1):
        col = np.where(ma[:, x])[0]
        m_Y.append(round(float(col.mean()), 2) if len(col) else (m_Y[-1] if m_Y else float(mys.mean())))
    mouth_curve = {"xa": m_xa, "xb": m_xb, "Y": m_Y}

    # Auto-align open-mouth group (口腔/上唇/下唇) as one locked unit if off-center relative to 閉口.
    cav_up = get_up("口腔").copy()
    ulip_up = get_up("上唇").copy()
    llip_up = get_up("下唇").copy()
    closed_cx = 0.5 * (m_xa + m_xb)
    c_ys, c_xs = np.where(cav_up[..., 3] > 48)
    if len(c_xs):
        open_cx = 0.5 * (float(c_xs.min()) + float(c_xs.max()))
        dx_open = int(round(closed_cx - open_cx)) if abs(open_cx - closed_cx) > 10.0 else 0
        if dx_open != 0:
            def _shift_x(arr, dx):
                out = np.zeros_like(arr)
                if dx > 0:
                    out[:, dx:] = arr[:, :-dx]
                else:
                    out[:, :dx] = arr[:, -dx:]
                return out
            cav_up = _shift_x(cav_up, dx_open)
            ulip_up = _shift_x(ulip_up, dx_open)
            llip_up = _shift_x(llip_up, dx_open)

    # Extract universal 2-curve open-mouth lip contours (U0 upper rim, L0 lower rim, C0 closed seam) for MouthRig.
    vis_cav = (cav_up[..., 3] > 105) & (ulip_up[..., 3] < 180) & (llip_up[..., 3] < 180)
    if int(vis_cav.sum()) < 24:
        vis_cav = cav_up[..., 3] > 120
    vc_n, vc_lbl, vc_st, _ = cv2.connectedComponentsWithStats(vis_cav.astype(np.uint8), connectivity=8)
    if vc_n > 1:
        vc_best = 1 + int(np.argmax(vc_st[1:, cv2.CC_STAT_AREA]))
        vis_cav = vc_lbl == vc_best
    vys, vxs = np.where(vis_cav)
    o_xa, o_xb = int(vxs.min()), int(vxs.max())
    o_span = max(4, o_xb - o_xa)
    u_raw = np.zeros(o_span + 1, dtype=np.float32)
    l_raw = np.zeros(o_span + 1, dtype=np.float32)
    for xi in range(o_span + 1):
        col = np.where(vis_cav[:, o_xa + xi])[0]
        if len(col):
            u_raw[xi] = float(col.min())
            l_raw[xi] = float(col.max())
        elif xi > 0:
            u_raw[xi] = u_raw[xi - 1]
            l_raw[xi] = l_raw[xi - 1]
    u_raw = cv2.GaussianBlur(u_raw[None, :], (0, 0), 1.4)[0]
    l_raw = cv2.GaussianBlur(l_raw[None, :], (0, 0), 1.4)[0]
    NM = 33
    us_m = np.linspace(0.0, float(o_span), NM)
    xs_m = o_xa + us_m
    U0_arr = np.interp(us_m, np.arange(o_span + 1, dtype=np.float32), u_raw)
    L0_arr = np.interp(us_m, np.arange(o_span + 1, dtype=np.float32), l_raw)
    # Straight chord baseline between open-mouth corners (matching P2L MouthFit.baseline(u), never bowing into a U-smirk!).
    y_corner_l = 0.5 * (float(U0_arr[0]) + float(L0_arr[0]))
    y_corner_r = 0.5 * (float(U0_arr[-1]) + float(L0_arr[-1]))
    # Compute subtle neutral closed-seam vertical level from darkest lip line of 閉口 (clamped near straight chord).
    c_ys_mid, c_xs_mid = np.where(closed_up[..., 3] > 80)
    if len(c_ys_mid):
        c_lum_all = 255.0 - closed_up[..., :3].astype(np.float32).mean(axis=-1)
        mid_mask = (np.abs(c_xs_mid - 0.5 * (o_xa + o_xb)) <= 0.25 * o_span)
        if int(mid_mask.sum()) >= 4:
            ys_m = c_ys_mid[mid_mask]
            ws_m = np.maximum(1.0, c_lum_all[ys_m, c_xs_mid[mid_mask]]) ** 2
            y_close_mid = float((ys_m * ws_m).sum() / ws_m.sum())
        else:
            y_close_mid = 0.5 * (y_corner_l + y_corner_r)
    else:
        y_close_mid = 0.5 * (y_corner_l + y_corner_r)
    C0_arr = np.zeros(NM, dtype=np.float32)
    for i in range(NM):
        t = i / (NM - 1)
        pinch = min(1.0, min(t, 1.0 - t) / 0.08)
        pinch = pinch * pinch * (3.0 - 2.0 * pinch)
        yc = y_corner_l if t < 0.5 else y_corner_r
        U0_arr[i] = yc + (U0_arr[i] - yc) * pinch
        L0_arr[i] = yc + (L0_arr[i] - yc) * pinch
        if L0_arr[i] < U0_arr[i]:
            mid_ul = 0.5 * (U0_arr[i] + L0_arr[i])
            U0_arr[i] = L0_arr[i] = mid_ul
        # Straight corner-to-corner baseline with at most ±2.5px gentle contour bow toward real lip line.
        y_chord = y_corner_l * (1.0 - t) + y_corner_r * t
        bow = np.clip(y_close_mid - 0.5 * (y_corner_l + y_corner_r), -2.5, 2.5) * (4.0 * t * (1.0 - t))
        # Keep baseline in the upper ~32% of the opening so upper lip stays calm and lower lip drops cleanly (exact P2L behavior).
        y_p2l = float(U0_arr[i]) + 0.30 * float(L0_arr[i] - U0_arr[i])
        y_base = 0.65 * (y_chord + bow) + 0.35 * y_p2l
        C0_arr[i] = float(np.clip(y_base, U0_arr[i], L0_arr[i]))
    mouth_open_curve = {
        "xa": o_xa,
        "xb": o_xb,
        "U0": [round(float(v), 2) for v in U0_arr],
        "L0": [round(float(v), 2) for v in L0_arr],
        "C0": [round(float(v), 2) for v in C0_arr],
    }

    browR_up, browL_up, nose_up = get_up("右眉"), get_up("左眉"), get_up("鼻")
    byR, bxR = np.where(browR_up[..., 3] > 24)
    byL, bxL = np.where(browL_up[..., 3] > 24)
    browR_pt = [round(float(bxR.mean()), 2), round(float(byR.mean()), 2)]
    browL_pt = [round(float(bxL.mean()), 2), round(float(byL.mean()), 2)]
    _, nx_n = np.where(nose_up[..., 3] > 24)
    nose_ax = round(float(nx_n.mean()), 2)

    # Precompute hair-clip anchors (頭飾/右頭飾/左頭飾) so concentrated twin-tail roots align right behind clips.
    clip_anchors = []
    for acc_nm in [nm for nm in order if "頭飾" in nm]:
        acc_up = get_up(acc_nm)
        ay_p, ax_p = np.where(acc_up[..., 3] > 24)
        if len(ax_p):
            clip_anchors.append([float(ax_p.mean()), float(ay_p.mean())])

    # Compute multi-strand physics guides (roots/tips) per continuous hair sheet WITHOUT knife-cutting curls!
    yy, xx = np.mgrid[0:H, 0:W]
    back_base_up = get_up("後髪底座") if "後髪底座" in raw_layers else np.zeros((H, W, 4), dtype=np.uint8)
    back_r_up = get_up("後髪右束")
    back_l_up = get_up("後髪左束")
    back_fields = []
    any_twintail = False
    for lobe_nm, lobe_up in [("後髪右束", back_r_up), ("後髪左束", back_l_up)]:
        if lobe_up is None:
            continue
        la = lobe_up[..., 3] > 16
        lys, lxs = np.where(la)
        if len(lxs) < 200:
            continue
        lobe_w = float(lxs.max() - lxs.min())
        n_sub = 2 if lobe_w < 1.3 * R0 else (3 if lobe_w < 2.1 * R0 else 4)
        subs, is_tt, _ = split_hair_lobe(lobe_up, n_sub, HX, R0, is_back=True, ds=2, band_scale=0.38, clip_anchors=clip_anchors, chin_y=y1_f)
        if is_tt:
            any_twintail = True
        if subs:
            back_fields.append((lobe_nm, lobe_up, subs))

    # Back underlayer (後頭部): crown/behind-neck anchor base only (no hanging rigid blurred ghost).
    back_under = np.zeros((H, W, 4), dtype=np.uint8)
    crown_w = np.clip((y1_f + 0.18 * face_h - yy) / max(1.0, 0.34 * face_h), 0.0, 1.0)
    rad_w = np.clip((1.28 * R0 - np.abs(xx - HX)) / max(1.0, 0.32 * R0), 0.0, 1.0)
    under_mask = crown_w * rad_w
    for src_b in [back_base_up, back_r_up, back_l_up]:
        if src_b is None:
            continue
        l_cr = src_b.copy()
        l_cr[..., 3] = np.clip(l_cr[..., 3].astype(np.float32) * under_mask, 0, 255).astype(np.uint8)
        back_under = over(back_under, l_cr)

    # Front hair multi-strand physics guides on unbroken continuous 前髪 sheet (zero sliced diagonal curls!).
    front_clumps, _, _ = split_hair_lobe(front_up, 7, HX, R0, is_back=False, ds=1, band_scale=0.35)

    # Output directory
    model_dir = ROOT / "models_k2d" / char_name
    parts_dir = model_dir / "parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)

    layers_out = []
    lid = 0

    def add_layer(name, path, rgba, opacity=1.0, blend="normal", hidden=False, extra=None):
        nonlocal lid
        if rgba is None:
            return None
        a = rgba[..., 3] > 2
        ys, xs = np.where(a)
        if len(xs) == 0:
            return None
        pad = 2
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(W, int(xs.max()) + 1 + pad)
        y1 = min(H, int(ys.max()) + 1 + pad)
        src_name = f"L{lid:03d}.png"
        Image.fromarray(rgba[y0:y1, x0:x1]).save(parts_dir / src_name)
        entry = {
            "id": lid, "name": name, "path": path, "src": src_name,
            "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
            "opacity": opacity, "blend": blend, "clip": False, "hidden": hidden,
        }
        if extra:
            entry.update(extra)
        layers_out.append(entry)
        lid += 1
        return entry

    hair_clumps = {}
    if "頭飾リボン" in raw_layers:
        rib_up = get_up("頭飾リボン")
        ra = (rib_up[..., 3] > 16).astype(np.uint8)
        n_rc, lbl_rc, st_rc, cen_rc = cv2.connectedComponentsWithStats(ra, connectivity=8)
        rib_parts = []
        for k_rc in range(1, n_rc):
            if int(st_rc[k_rc, cv2.CC_STAT_AREA]) < 400:
                continue
            rm = lbl_rc == k_rc
            rys, rxs = np.where(rm)
            y0_r, y1_r = float(rys.min()), float(rys.max())
            rh_r = max(1.0, y1_r - y0_r)
            top_sel = rys <= (y0_r + 0.22 * rh_r)
            bot_sel = rys >= (y1_r - 0.14 * rh_r)
            rx_r = float(rxs[top_sel].mean()) if np.any(top_sel) else float(cen_rc[k_rc, 0])
            ry_r = float(rys[top_sel].mean()) if np.any(top_sel) else y0_r
            tx_r = float(rxs[bot_sel].mean()) if np.any(bot_sel) else float(cen_rc[k_rc, 0])
            ty_r = float(rys[bot_sel].mean()) if np.any(bot_sel) else y1_r
            part_rgba = np.zeros_like(rib_up)
            part_rgba[rm] = rib_up[rm]
            rib_parts.append((float(cen_rc[k_rc, 0]), part_rgba, [round(rx_r, 1), round(ry_r, 1)], [round(tx_r, 1), round(ty_r, 1)]))
        rib_parts.sort(key=lambda t: t[0])
        if rib_parts:
            for idx_r, (cx_r, part_rgba, r_pt, t_pt) in enumerate(rib_parts):
                r_nm = f"頭飾リボン{'R' if cx_r < HX else 'L'}" if len(rib_parts) <= 2 else f"頭飾リボン_{idx_r}"
                if r_nm in hair_clumps:
                    r_nm = f"頭飾リボン_{idx_r}"
                add_layer(r_nm, "後ろ髪", part_rgba)
                hair_clumps[r_nm] = {
                    "g": "back",
                    "root": r_pt,
                    "tip": t_pt,
                    "groupId": "back_L" if cx_r < HX else "back_R",
                }
        else:
            add_layer("頭飾リボン", "後ろ髪", rib_up)
    add_layer("後頭部", "後ろ髪", back_under)
    for lobe_nm, lobe_up, subs in back_fields:
        add_layer(lobe_nm, "後ろ髪", lobe_up)
        strands = []
        for c in subs:
            st = {"g": "back", "root": c["root"], "tip": c["tip"]}
            if c.get("group_id"):
                st["groupId"] = c["group_id"]
            strands.append(st)
        hair_clumps[lobe_nm] = {"g": "back", "field": True, "strands": strands}
    if "頭飾_後" in raw_layers:
        add_layer("頭飾_後", "頭/ピン留め", get_up("頭飾_後"))

    # Body layers in exact PSD z-order (world space), including 2-bone FK arm splits & optional cloth/tail physics.
    waist_y = min(H - 60, int(y1_f + 0.72 * (H - y1_f)))
    body_set = {"首", "下装", "上衣_後", "上衣", "腕", "腕2", "上衣2", "領飾", "外套後擺", "外套前襟", "尻尾"}
    body_names = [nm for nm in order if nm in body_set or "ribbon" in nm.lower()]
    physics_specs = []
    limbs_arms = []
    has_lower_limb = False

    def _build_arm_joint_spec(mask_u8, side_sign):
        ys_a, xs_a = np.where(mask_u8 > 0)
        if len(xs_a) < 80:
            return None
        y_min, y_max = float(ys_a.min()), float(ys_a.max())
        h_arm = max(24.0, y_max - y_min)
        top_sel = ys_a <= (y_min + 0.14 * h_arm)
        if int(top_sel.sum()) < 4:
            top_sel = ys_a <= (y_min + 0.25 * h_arm)
        sh_x = float(xs_a[top_sel].mean())
        sh_y = float(ys_a[top_sel].mean())
        d_sh = np.hypot(xs_a - sh_x, ys_a - sh_y)
        r_max = max(32.0, float(np.percentile(d_sh, 96)))
        tip_sel = d_sh >= float(np.percentile(d_sh, 92))
        tip_x = float(xs_a[tip_sel].mean())
        tip_y = float(ys_a[tip_sel].mean())
        el_sel = (d_sh >= 0.42 * r_max) & (d_sh <= 0.56 * r_max)
        if int(el_sel.sum()) >= 8:
            el_x = float(xs_a[el_sel].mean())
            el_y = float(ys_a[el_sel].mean())
        else:
            el_x = 0.52 * sh_x + 0.48 * tip_x
            el_y = 0.52 * sh_y + 0.48 * tip_y
        # Gently dampen folded arms crossing across the torso centerline so sleeves don't separate from chest/waist.
        crossed = (side_sign < 0 and tip_x > HX - 0.12 * R0) or (side_sign > 0 and tip_x < HX + 0.12 * R0)
        pose_gain = 0.58 if crossed else 1.0
        return {
            "side": int(side_sign),
            "sh": [round(sh_x, 1), round(sh_y, 1)],
            "el": [round(el_x, 1), round(el_y, 1)],
            "tip": [round(tip_x, 1), round(tip_y, 1)],
            "poseGain": pose_gain,
        }

    # Pre-split `腕` and `腕2` into independent left/right arms using the complete uncarved silhouette (`腕 | 腕2`),
    # placing arms without foreground chest overlap strictly behind `上衣` (zero carve bites, zero inpaint hacks).
    arm_rgba = raw_layers.get("腕")
    arm2_rgba = raw_layers.get("腕2")
    tw_rgba = raw_layers.get("上衣")
    tw2_rgba = raw_layers.get("上衣2")
    bw_rgba = raw_layers.get("下装")
    under_skirt_arms = []
    mid_arms = []
    over_top_arms = []
    arm_split_ok = False
    if arm_rgba is not None:
        aa = ((arm_rgba[..., 3] > 20) | ((arm2_rgba[..., 3] > 20) if arm2_rgba is not None else False)).astype(np.uint8)
        n_cc, lbl_cc, st_cc, cen_cc = cv2.connectedComponentsWithStats(aa, connectivity=8)
        major = [ci for ci in range(1, n_cc) if st_cc[ci, cv2.CC_STAT_AREA] >= 1500]
        minor = [ci for ci in range(1, n_cc) if 8 <= st_cc[ci, cv2.CC_STAT_AREA] < 1500]
        clusters = [{"ids": [ci], "cx": float(cen_cc[ci][0]), "cy": float(cen_cc[ci][1])} for ci in major]
        if len(clusters) == 1:
            x0_c = int(st_cc[major[0], 0])
            x1_c = x0_c + int(st_cc[major[0], 2])
            if x0_c < HX - 0.35 * R0 and x1_c > HX + 0.35 * R0:
                lo_x = max(x0_c + 8, int(HX - 0.45 * R0))
                hi_x = min(x1_c - 8, int(HX + 0.45 * R0))
                col_cnt = (lbl_cc[:, lo_x:hi_x] == major[0]).sum(axis=0)
                split_x = lo_x + int(np.argmin(col_cnt))
                m_l = ((lbl_cc == major[0]) & (np.arange(W)[None, :] < split_x)).astype(np.uint8)
                m_r = ((lbl_cc == major[0]) & (np.arange(W)[None, :] >= split_x)).astype(np.uint8)
                split_masks = [(-1, m_l), (1, m_r)]
            else:
                s_sgn = -1 if clusters[0]["cx"] < HX else 1
                split_masks = [(s_sgn, (lbl_cc == major[0]).astype(np.uint8))]
        elif len(clusters) >= 2:
            left_ids, right_ids = [], []
            for cl in clusters:
                (left_ids if cl["cx"] < HX else right_ids).extend(cl["ids"])
            for mi in minor:
                mcx, mcy = float(cen_cc[mi][0]), float(cen_cc[mi][1])
                best = min(clusters, key=lambda c: math.hypot(c["cx"] - mcx, c["cy"] - mcy))
                (left_ids if best["cx"] < HX else right_ids).append(mi)
            split_masks = []
            if left_ids:
                split_masks.append((-1, np.isin(lbl_cc, left_ids).astype(np.uint8)))
            if right_ids:
                split_masks.append((1, np.isin(lbl_cc, right_ids).astype(np.uint8)))
        else:
            split_masks = []

        if split_masks:
            arm_split_ok = True
            orig_f = orig_raw[..., :3].astype(np.float32)
            tw_core = (
                cv2.erode((tw_rgba[..., 3] > 160).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
                if tw_rgba is not None else np.zeros((H, W), dtype=bool)
            )
            tw2_m = (tw2_rgba[..., 3] > 120) if tw2_rgba is not None else np.zeros((H, W), dtype=bool)
            bw_solid = (bw_rgba[..., 3] > 60) if bw_rgba is not None else np.zeros((H, W), dtype=bool)
            for side_sgn, m_union in split_masks:
                m_dil = cv2.dilate(m_union, np.ones((5, 5), np.uint8)) > 0
                sub_arm = np.where(m_dil[..., None], arm_rgba, 0).astype(np.uint8)
                sub_arm2 = np.where(m_dil[..., None], arm2_rgba, 0).astype(np.uint8) if arm2_rgba is not None else np.zeros_like(sub_arm)
                sub_nm = "腕R" if side_sgn < 0 else "腕L"
                sub2_nm = "腕2R" if side_sgn < 0 else "腕2L"
                spec = _build_arm_joint_spec(m_union, side_sgn)
                if spec:
                    spec["layer"] = sub_nm
                    limbs_arms.append(spec)
                # Place the whole arm strictly behind `上衣` only when `上衣` genuinely occludes it (or PSD already orders `上衣` above `腕`),
                # never demoting bare-shoulder arms beneath duplicate same-tone skin on `上衣`.
                psd_tw_above = ("上衣" in order and "腕" in order and order.index("上衣") > order.index("腕"))
                arm_behind_top = psd_tw_above
                if (not psd_tw_above) and tw_rgba is not None and int((sub_arm[..., 3] > 20).sum()) > 100:
                    ov = (sub_arm[..., 3] > 120) & tw_core & (~tw2_m) & (orig_raw[..., 3] > 140)
                    ov_all = ((sub_arm[..., 3] > 120) | (sub_arm2[..., 3] > 120)) & tw_core & (orig_raw[..., 3] > 140)
                    d_arm = np.linalg.norm(orig_f - sub_arm[..., :3].astype(np.float32), axis=-1)
                    d_tw = np.linalg.norm(orig_f - tw_rgba[..., :3].astype(np.float32), axis=-1)
                    hw_over = ov & ((d_arm + 16.0) < d_tw) & (d_arm < 45.0)
                    hw_over = cv2.morphologyEx(hw_over.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                    tw_over = ov_all & ((d_tw + 16.0) < d_arm) & (d_tw < 45.0)
                    tw_over = cv2.morphologyEx(tw_over.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                    arm_behind_top = (int(hw_over.sum()) < 350) and (int(tw_over.sum()) >= 800)
                if arm_behind_top:
                    def _fuse_arm_seam(base_under, top_arm):
                        u_solid = base_under[..., 3] > 160
                        t_solid = top_arm[..., 3] > 180
                        if not (np.any(u_solid) and np.any(t_solid)):
                            return over(base_under, top_arm)
                        near_u = cv2.dilate((u_solid & (~t_solid)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
                        t_er = cv2.erode(t_solid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
                        trim_seam = near_u & u_solid & (~t_er)
                        w_top = np.where(trim_seam, 0.0, top_arm[..., 3].astype(np.float32) / 255.0)
                        w_top_sm = cv2.GaussianBlur(w_top, (9, 9), 2.0)
                        out = over(base_under, top_arm)
                        in_blend = u_solid & near_u
                        if np.any(in_blend):
                            wb = w_top_sm[in_blend, None]
                            blended_rgb = top_arm[in_blend, :3].astype(np.float32) * wb + base_under[in_blend, :3].astype(np.float32) * (1.0 - wb)
                            out[in_blend, :3] = np.clip(blended_rgb, 0, 255).astype(np.uint8)
                            out[in_blend, 3] = np.maximum(base_under[in_blend, 3], top_arm[in_blend, 3])
                        return out

                    behind_sk = bw_solid & (sub_arm2[..., 3] > 20) & (sub_arm[..., 3] < 128)
                    if int(behind_sk.sum()) >= 40:
                        sk_reach = cv2.dilate(behind_sk.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
                        sk_under = np.where(sk_reach[..., None], sub_arm2, 0).astype(np.uint8)
                        under_skirt_arms.append((sub2_nm, sk_under, side_sgn))
                        arm2_above_sk = np.where((~behind_sk)[..., None], sub_arm2, 0).astype(np.uint8)
                        fused = _fuse_arm_seam(arm2_above_sk, sub_arm)
                    else:
                        fused = _fuse_arm_seam(sub_arm2, sub_arm)
                    mid_arms.append((sub_nm, fused, side_sgn))
                else:
                    if int((sub_arm2[..., 3] > 20).sum()) >= 40:
                        under_skirt_arms.append((sub2_nm, sub_arm2, side_sgn))
                    over_top_arms.append((sub_nm, sub_arm, side_sgn))

    emitted_under = False
    emitted_mid = False
    for nm in body_names:
        if nm == "腕2":
            if arm_split_ok:
                if not emitted_under:
                    for u_nm, u_rgba, u_side in under_skirt_arms:
                        add_layer(u_nm, "上半身/腕", u_rgba, extra={"limbSide": int(u_side)})
                    emitted_under = True
            else:
                a2 = raw_layers[nm][..., 3] > 20
                _, xs2 = np.where(a2)
                side2 = (-1 if float(xs2.mean()) < HX else 1) if len(xs2) else -1
                add_layer(nm, "上半身/腕", raw_layers[nm], extra={"limbSide": int(side2)})
        elif nm in ("下装", "外套後擺"):
            if nm == "下装" and arm_split_ok and not emitted_under:
                for u_nm, u_rgba, u_side in under_skirt_arms:
                    add_layer(u_nm, "上半身/腕", u_rgba, extra={"limbSide": int(u_side)})
                emitted_under = True
            ba = raw_layers[nm][..., 3] > 24
            bys, _ = np.where(ba)
            if len(bys) and nm == "下装":
                waist_y = int(bys.min())
                has_lower_limb = True
            add_layer(nm, "下装", raw_layers[nm], extra={"dressHem": True})
        elif nm == "上衣":
            if arm_split_ok and not emitted_under:
                for u_nm, u_rgba, u_side in under_skirt_arms:
                    add_layer(u_nm, "上半身/腕", u_rgba, extra={"limbSide": int(u_side)})
                emitted_under = True
            if arm_split_ok and not emitted_mid:
                for m_nm, m_rgba, m_side in mid_arms:
                    add_layer(m_nm, "上半身/腕", m_rgba, extra={"limbSide": int(m_side)})
                emitted_mid = True
            add_layer(nm, "上半身", raw_layers[nm])
        elif nm == "腕":
            if arm_split_ok:
                if not emitted_mid:
                    for m_nm, m_rgba, m_side in mid_arms:
                        add_layer(m_nm, "上半身/腕", m_rgba, extra={"limbSide": int(m_side)})
                    emitted_mid = True
                for o_nm, o_rgba, o_side in over_top_arms:
                    add_layer(o_nm, "上半身/腕", o_rgba, extra={"limbSide": int(o_side)})
            else:
                add_layer(nm, "上半身", arm_rgba)
        elif nm == "上衣2":
            if (not arm_split_ok) or over_top_arms:
                add_layer(nm, "上半身", raw_layers[nm])
        elif nm == "尻尾" or "ribbon" in nm.lower():
            ent = add_layer(nm, "上半身", raw_layers[nm])
            if ent:
                physics_specs.append({
                    "id": f"body_{len(physics_specs)}",
                    "label": nm,
                    "type": "cloth",
                    "attach": "body",
                    "layers": [nm],
                    "pivot": [0.5, 0.10],
                    "gain": 1.15, "k": 82, "c": 5.2, "grav": 0.35,
                })
        else:
            add_layer(nm, "上半身", raw_layers[nm])

    # Ears & behind-front-hair earrings (preserve exact PSD z-order for foreground earrings drawn above 前髪!).
    front_psd_idx = max((order.index(nm) for nm in order if "前髪" in nm or "横髪" in nm), default=-1)
    ear_specs = [("右耳飾", "earringR", "耳饰R"), ("左耳飾", "earringL", "耳饰L")]
    fg_ear_specs = []
    if "右耳" in raw_layers:
        add_layer("右耳", "頭/耳", get_up("右耳"))
    if "左耳" in raw_layers:
        add_layer("左耳", "頭/耳", get_up("左耳"))
    def _emit_earring(ear_acc, pid, lbl):
        ent = add_layer(ear_acc, "頭/耳飾", get_up(ear_acc))
        if ent:
            physics_specs.append({
                "id": pid, "label": lbl, "type": "pendulum", "stiff": False,
                "layers": [ear_acc], "pivot": [0.5, 0.08],
                "frame": {"surf": "ear", "stand": True, "anchor": [round(ent["x"] + ent["w"] * 0.5, 1), round(ent["y"] + ent["h"] * 0.08, 1)]},
                "gain": 1.35, "k": 66, "c": 2.8, "grav": 1.0,
            })
    for ear_acc, pid, lbl in ear_specs:
        if ear_acc not in raw_layers:
            continue
        if order.index(ear_acc) > front_psd_idx:
            fg_ear_specs.append((ear_acc, pid, lbl))
        else:
            _emit_earring(ear_acc, pid, lbl)

    # Face + 100% original portrait eyes & lashes + native mouth + brows
    add_layer("輪郭ベース", "頭/顔/輪郭", face_up)
    if "頬紅" in raw_layers:
        add_layer("頬", "頭/顔/輪郭", get_up("頬紅"), opacity=0.32)
    add_layer("鼻", "頭/顔/鼻", nose_up)

    add_layer("白目R", "頭/顔/瞳R", scleraR)
    add_layer("瞳ベースR", "頭/顔/瞳R", irisR)
    add_layer("上まぶた肌R", "頭/顔/瞳R", lidSkinR)
    add_layer("下まつ毛R", "頭/顔/瞳R", loLashR)
    add_layer("上まつ毛R", "頭/顔/瞳R", upLashR)

    add_layer("白目L", "頭/顔/瞳L", scleraL)
    add_layer("瞳ベースL", "頭/顔/瞳L", irisL)
    add_layer("上まぶた肌L", "頭/顔/瞳L", lidSkinL)
    add_layer("下まつ毛L", "頭/顔/瞳L", loLashL)
    add_layer("上まつ毛L", "頭/顔/瞳L", upLashL)

    def add_raw_layer(name, path, pil_im):
        nonlocal lid
        src_name = f"L{lid:03d}.png"
        pil_im.save(parts_dir / src_name)
        entry = {
            "id": lid, "name": name, "path": path, "src": src_name,
            "x": 0, "y": 0, "w": pil_im.width, "h": pil_im.height,
            "opacity": 1.0, "blend": "normal", "clip": False, "hidden": True,
        }
        layers_out.append(entry)
        lid += 1
        return entry

    p2l_mouth = extract_p2l_mouth(char_name, piv, up_deg, parts_dir, add_raw_layer)
    if p2l_mouth is None:
        add_layer("口腔", "頭/顔/口", cav_up)
        add_layer("下唇", "頭/顔/口", llip_up)
        add_layer("上唇", "頭/顔/口", ulip_up)
        add_layer("閉口", "頭/顔/口", closed_up)

    add_layer("眉R", "頭/顔/眉毛", browR_up)
    add_layer("眉L", "頭/顔/眉毛", browL_up)

    # Front hair: unbroken continuous 前髪 sheet driven by multi-strand smooth field + optional pre-separated side locks.
    for s_nm, s_rgba in side_hair_layers:
        sa = s_rgba[..., 3] > 16
        sys_s, sxs_s = np.where(sa)
        if len(sxs_s) >= 120:
            sy0, sy1 = float(sys_s.min()), float(sys_s.max())
            top_b = sys_s <= (sy0 + 0.14 * max(1.0, sy1 - sy0))
            bot_b = sys_s >= (sy1 - 0.14 * max(1.0, sy1 - sy0))
            s_root = [round(float(sxs_s[top_b].mean()), 1), round(float(sys_s[top_b].mean()), 1)]
            s_tip = [round(float(sxs_s[bot_b].mean()), 1), round(float(sys_s[bot_b].mean()), 1)]
            add_layer(s_nm, "頭/前髪", s_rgba)
            hair_clumps[s_nm] = {"g": "side", "d": 0, "shared": False, "root": s_root, "tip": s_tip}
    if front_clumps:
        add_layer("前髪", "頭/前髪", front_up)
        f_strands = []
        for c in front_clumps:
            grp = "bangs" if abs(c["root"][0] - HX) <= 0.65 * R0 else "side"
            st = {"g": grp, "root": c["root"], "tip": c["tip"]}
            if c.get("group_id"):
                st["groupId"] = c["group_id"]
            f_strands.append(st)
        hair_clumps["前髪"] = {"g": "bangs", "field": True, "strands": f_strands}

    # Foreground earrings (drawn ABOVE 前髪 in PSD, e.g. Beryl/Malachite/Claude/Chenzhou 左耳飾, Qinglan 右耳飾).
    for ear_acc, pid, lbl in fg_ear_specs:
        _emit_earring(ear_acc, pid, lbl)

    # Hairpins / hair clips (頭飾, 右頭飾, 左頭飾): split spatially separated temple clusters automatically,
    # pin each localized clip directly to its own 3D skull surface anchor (never a distant clump tip!),
    # and deform full-width headbands/headdresses smoothly across the 3D skull shell.
    rigid_pins = {}
    for acc_nm in [nm for nm in order if "頭飾" in nm and nm not in ("頭飾_後", "頭飾リボン")]:
        acc_up = get_up(acc_nm)
        aa = (acc_up[..., 3] > 20).astype(np.uint8)
        n_cc, lbl_cc, st_cc, cen_cc = cv2.connectedComponentsWithStats(aa, connectivity=8)
        # Group nearby connected components (bbox gap <= 0.45 * R0) into spatial clusters.
        comps = []
        for ci in range(1, n_cc):
            if st_cc[ci, cv2.CC_STAT_AREA] < 8:
                continue
            bx, by, bw, bh = int(st_cc[ci, 0]), int(st_cc[ci, 1]), int(st_cc[ci, 2]), int(st_cc[ci, 3])
            comps.append({"ids": [ci], "x0": bx, "y0": by, "x1": bx + bw, "y1": by + bh})
        merge_thr = max(32.0, 0.48 * R0)
        merged = True
        while merged and len(comps) > 1:
            merged = False
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    dx = max(0, max(comps[i]["x0"] - comps[j]["x1"], comps[j]["x0"] - comps[i]["x1"]))
                    dy = max(0, max(comps[i]["y0"] - comps[j]["y1"], comps[j]["y0"] - comps[i]["y1"]))
                    if math.hypot(dx, dy) <= merge_thr:
                        comps[i]["ids"].extend(comps[j]["ids"])
                        comps[i]["x0"] = min(comps[i]["x0"], comps[j]["x0"])
                        comps[i]["y0"] = min(comps[i]["y0"], comps[j]["y0"])
                        comps[i]["x1"] = max(comps[i]["x1"], comps[j]["x1"])
                        comps[i]["y1"] = max(comps[i]["y1"], comps[j]["y1"])
                        comps.pop(j)
                        merged = True
                        break
                if merged:
                    break
        if not comps:
            continue
        for k_cl, cl in enumerate(comps):
            sub_nm = acc_nm if len(comps) == 1 else f"{acc_nm}_{k_cl}"
            if len(comps) == 1:
                sub_rgba = acc_up
            else:
                cmask = np.isin(lbl_cc, cl["ids"])
                cmask = cv2.dilate(cmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                sub_rgba = np.where(cmask[..., None], acc_up, 0).astype(np.uint8)
            ent = add_layer(sub_nm, "頭/ピン留め", sub_rgba)
            if ent is None:
                continue
            ay_p, ax_p = np.where(sub_rgba[..., 3] > 24)
            anc = [round(float(ax_p.mean()), 1), round(float(ay_p.mean()), 1)]
            # Wide headbands/headdresses spanning across the skull deform smoothly on SHELL.clumpFront (no single rigid pin).
            if ent["w"] <= 1.35 * R0:
                rigid_pins[sub_nm] = {"anchor": anc, "surf": "clumpFront"}

    # Auto-discover stage voices for this character
    voices = []
    stage_dir = ROOT / "stage"
    for vp in sorted(stage_dir.glob(f"voice_{char_name}*.json")):
        mp3 = vp.with_suffix(".mp3")
        if mp3.exists():
            tag = vp.stem.replace(f"voice_{char_name}", "").lstrip("_") or "ZH"
            voices.append({
                "label": f"语音 ({tag.upper()})",
                "json": f"/stage_voices/{vp.name}",
                "audio": f"/stage_voices/{mp3.name}",
            })

    # Framing from full portrait bounds
    oa = orig_raw[..., 3] > 16
    oys, oxs = np.where(oa)
    view_cx = round(float(0.5 * (oxs.min() + oxs.max())), 1) if len(oxs) else W * 0.5
    view_cy = round(float(0.5 * (oys.min() + oys.max())), 1) if len(oys) else H * 0.5
    view_half = round(float(max(oys.max() - oys.min(), (oxs.max() - oxs.min()) * 0.65) * 0.53), 1) if len(oys) else 940.0

    model_json = {
        "name": char_name,
        "size": [W, H],
        "yMax": H,
        "waistY": waist_y,
        "headRestRoll": round(rest_roll, 4),
        "head3dMode": "true3d",
        "hideExprUI": True,
        "cornealGloss": False,
        "cheekBulge": 0.25,
        "view": {"cx": view_cx, "cy": view_cy, "half": view_half, "zoom": 1.0},
        "pitch": {"top": 0.0, "upK": 0.90, "downK": 0.96, "chinUp": 0.14, "cheekUpZ": -0.10, "jawUpZ": -0.04},
        "noseSpec": {"ax": nose_ax, "z": 0.88, "asym": 0.16, "lead": 0.02},
        "backShellZ": [-0.14, -0.26],
        "tune": {
            "yawMax": 26, "upMax": 16, "downMax": 24, "rollMax": 16,
            "depth": 0.92, "sway": 2.0, "inertia": 1.05, "solid": 0.80,
            "faceFit": 1, "mouthFit": 1, "mouthDownSize": 0, "mouthPitchBend": 0,
            "eyeFit": 0.85, "headTilt": 0.82, "faceDown": 0.72, "turn": 1.25,
            "strand": 1.1, "fluff": 1.15, "exprLive": 1, "link": 0.75,
            "browBounce": 0.65, "bodyMove": 1, "lash": 0,
        },
        "params": {"mouthForm": 0, "mouthWidth": 1, "browShow": 0.25},
        "neck": {"complete": True},
        "eyeTune": {"puru": 0.45, "lens": 0.5, "shimmer": 0.45, "gazeBounce": 0.75},
        "browAmp": 8,
        "hairWrap": 0.55 if not any_twintail else 0.28,
        "hairRigid": ["前髪下地", "後頭部", "頭飾リボン"],
        "hairClumps": hair_clumps,
        "rigidPins": rigid_pins,
        "physics": physics_specs,
        "limbs": {
            "arms": limbs_arms,
            "legs": {"waistY": waist_y, "hasLower": has_lower_limb},
        },
        "voices": voices,
        "p2lMouth": p2l_mouth,
        "curves": {
            "face": face_curve,
            "eyeR": eyeR_curve,
            "eyeL": eyeL_curve,
            "browR": browR_pt,
            "browL": browL_pt,
            "mouth": mouth_curve,
            "mouthOpen": mouth_open_curve,
        },
        "layers": layers_out,
    }
    (model_dir / "model.json").write_text(json.dumps(model_json, ensure_ascii=False, indent=2))

    # Save debug clump & eye-fidelity check sheets into /tmp for mandatory visual audit
    recon = face_up.copy()
    for lyr in [scleraR, irisR, scleraL, irisL, upLashR, loLashR, upLashL, loLashL]:
        recon = over(recon, lyr)
    ex0 = max(0, min(eyeR_curve["xa"], eyeL_curve["xa"]) - 35)
    ex1 = min(W, max(eyeR_curve["xb"], eyeL_curve["xb"]) + 35)
    ey0 = max(0, int(eye_mid_y - face_h * 0.24))
    ey1 = min(H, int(eye_mid_y + face_h * 0.24))
    ew_c = max(1, ex1 - ex0)
    eh_c = max(1, ey1 - ey0)
    eh_s = int(round(560 * eh_c / ew_c))
    ev = Image.new("RGB", (560, eh_s * 2), (20, 24, 32))
    ev.paste(Image.fromarray(orig_up[ey0:ey1, ex0:ex1]).resize((560, eh_s), Image.Resampling.LANCZOS).convert("RGB"), (0, 0))
    ev.paste(Image.fromarray(recon[ey0:ey1, ex0:ex1]).resize((560, eh_s), Image.Resampling.LANCZOS).convert("RGB"), (0, eh_s))
    de = ImageDraw.Draw(ev)
    de.rectangle([4, 4, 210, 26], fill=(12, 16, 24)); de.text((8, 8), f"{char_name} Original Eyes", fill=(240, 246, 255))
    de.rectangle([4, eh_s + 4, 240, eh_s + 26], fill=(12, 16, 24)); de.text((8, eh_s + 8), f"{char_name} Extracted Stage B", fill=(82, 214, 166))
    ev.save(f"/tmp/{char_name}_k2d_eye_fidelity.png")

    pal = [(230, 80, 80), (245, 165, 60), (240, 220, 70), (95, 210, 120), (65, 200, 215), (90, 140, 240), (175, 105, 240), (235, 95, 175)]
    cvis = Image.new("RGBA", (W, H), (18, 22, 30, 255))
    all_b_subs = [c for _, _, subs in back_fields for c in subs]
    for i, c in enumerate(all_b_subs):
        ov = np.zeros((H, W, 4), dtype=np.uint8)
        ov[c["mask"]] = [*pal[i % len(pal)], 175]
        cvis.alpha_composite(Image.fromarray(ov))
    for i, c in enumerate(front_clumps):
        ov = np.zeros((H, W, 4), dtype=np.uint8)
        ov[c["mask"]] = [*pal[(i + 3) % len(pal)], 215]
        cvis.alpha_composite(Image.fromarray(ov))
    dc = ImageDraw.Draw(cvis)
    for nm, info in hair_clumps.items():
        sts = info["strands"] if info.get("field") else [info]
        for st in sts:
            r, t = st["root"], st["tip"]
            dc.line([tuple(r), tuple(t)], fill=(255, 255, 255, 255), width=4)
            dc.ellipse([r[0] - 8, r[1] - 8, r[0] + 8, r[1] + 8], fill=(80, 255, 120, 255))
            dc.ellipse([t[0] - 8, t[1] - 8, t[0] + 8, t[1] + 8], fill=(255, 80, 80, 255))
    cvis.resize((760, 760), Image.Resampling.LANCZOS).convert("RGB").save(f"/tmp/{char_name}_k2d_clumps.png")

    rl_e = float(RL_sm[min(len(RL_sm) - 1, max(0, int(eye_mid_y) - y0_f))])
    rr_e = float(RR_sm[min(len(RR_sm) - 1, max(0, int(eye_mid_y) - y0_f))])
    print(
        f"Built {char_name}: {len(layers_out)} layers, {len(all_b_subs)} back strands (continuous={len(back_fields)}, twintail={any_twintail}), "
        f"{len(front_clumps)} front strands, pins={list(rigid_pins.keys())}, phys={[p['id'] for p in physics_specs]}, "
        f"restRoll={rest_roll:+.2f}d, HX={HX}, RL@eye={rl_e:.1f}, RR@eye={rr_e:.1f}, orig={orig_src}"
    )


def write_roster():
    models_dir = ROOT / "models_k2d"
    stage_man_path = ROOT / "stage" / "manifest.json"
    label_map = {}
    order_ids = []
    if stage_man_path.exists():
        for item in json.loads(stage_man_path.read_text()):
            label_map[item["id"]] = item.get("label", item["id"])
            order_ids.append(item["id"])
    built = sorted(p.name for p in models_dir.iterdir() if p.is_dir() and (p / "model.json").exists())
    ordered = [cid for cid in reversed(order_ids) if cid in built] + [cid for cid in built if cid not in order_ids]
    roster = [{"id": cid, "label": f"{label_map.get(cid, cid)} ({cid})"} for cid in ordered]
    roster.append({"id": "chiwa", "label": "Chiwa · 正面 Q 版基准 (chiwa)"})
    (models_dir / "roster.json").write_text(json.dumps(roster, ensure_ascii=False, indent=2))
    print(f"Updated models_k2d/roster.json ({len(roster)} models)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("chars", nargs="*", help="Character id(s) matching route_b/psd/<char>.psd")
    ap.add_argument("--all", action="store_true", help="Build all characters in route_b/stage/manifest.json")
    ap.add_argument("--skip-existing", action="store_true", help="Skip characters that already have models_k2d/<id>/model.json")
    args = ap.parse_args()
    targets = list(args.chars)
    if args.all:
        man = json.loads((ROOT / "stage" / "manifest.json").read_text())
        targets = [item["id"] for item in man]
    if not targets:
        ap.error("Provide at least one character id or --all")
    for cid in targets:
        if args.skip_existing and (ROOT / "models_k2d" / cid / "model.json").exists():
            print(f"Skipping existing {cid}")
            continue
        build_character(cid)
    write_roster()
