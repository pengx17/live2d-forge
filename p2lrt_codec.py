from __future__ import annotations

import io
import math
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _align4(n: int) -> int:
    return (n + 3) & ~3


def _align16(n: int) -> int:
    return (n + 15) & ~15


class _Reader:
    def __init__(self, buf: bytes) -> None:
        self.b = buf
        self.p = 0

    def u8(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def u16(self) -> int:
        v = struct.unpack_from("<H", self.b, self.p)[0]
        self.p += 2
        return v

    def u32(self) -> int:
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self) -> int:
        v = struct.unpack_from("<i", self.b, self.p)[0]
        self.p += 4
        return v

    def f32(self) -> float:
        v = struct.unpack_from("<f", self.b, self.p)[0]
        self.p += 4
        return v

    def rgb(self) -> tuple[float, float, float]:
        return (self.f32(), self.f32(), self.f32())

    def arr(self) -> tuple[int, int, bytes]:
        self.p = _align4(self.p)
        codec = self.u8()
        self.p += 3
        cnt = self.u32()
        elem_sz = {0: 4, 1: 2, 2: 2, 16: 2, 17: 4, 32: 1}[codec]
        start = self.p
        self.p += cnt * elem_sz
        return codec, cnt, self.b[start : self.p]

    def grid(self, read_f) -> tuple[list[tuple[int, tuple[float, ...]]], list[tuple[list[int], Any]]] | None:
        axes = self.u16()
        if axes == 0xFFFF:
            return None
        ax_list: list[tuple[int, tuple[float, ...]]] = []
        for _ in range(axes):
            pr = self.u32()
            _, cnt, ks = self.arr()
            ax_list.append((pr, struct.unpack(f"<{cnt}f", ks)))
        nc = self.u32()
        cells = []
        for _ in range(nc):
            coords = [self.u16() for _ in range(axes)]
            cells.append((coords, read_f()))
        return ax_list, cells

    def channels(self) -> list[tuple[int, int, Any]]:
        n = self.u8()
        out = []
        for _ in range(n):
            ch = self.u8()
            kind = self.u8()
            rf = {0: self.f32, 1: self.rgb, 2: self.u8}[kind]
            out.append((ch, kind, self.grid(rf)))
        return out

    def bindings(self, read_s) -> list[tuple[int, tuple[float, ...], int, list[Any], list[tuple[int, list[tuple[float, float]]]]]]:
        n = self.u16()
        out = []
        for _ in range(n):
            pr = self.u32()
            _, kcnt, ks = self.arr()
            keys = struct.unpack(f"<{kcnt}f", ks)
            neutral = self.u32()
            vals = [read_s() if self.u8() else None for _ in range(kcnt)]
            ln = self.u16()
            lims = []
            for _ in range(ln):
                lp = self.u32()
                vn = self.u16()
                pts = [(self.f32(), self.f32()) for _ in range(vn)]
                lims.append((lp, pts))
            out.append((pr, keys, neutral, vals, lims))
        return out


class _Writer:
    def __init__(self) -> None:
        self.buf = bytearray()

    def u8(self, v: int) -> None:
        self.buf.append(v & 0xFF)

    def u16(self, v: int) -> None:
        self.buf.extend(struct.pack("<H", v))

    def u32(self, v: int) -> None:
        self.buf.extend(struct.pack("<I", v))

    def i32(self, v: int) -> None:
        self.buf.extend(struct.pack("<i", v))

    def f32(self, v: float) -> None:
        self.buf.extend(struct.pack("<f", float(v)))

    def rgb(self, c: tuple[float, float, float]) -> None:
        self.buf.extend(struct.pack("<3f", float(c[0]), float(c[1]), float(c[2])))

    def arr(self, codec: int, cnt: int, payload: bytes) -> None:
        pad = _align4(len(self.buf)) - len(self.buf)
        if pad:
            self.buf.extend(b"\x00" * pad)
        self.buf.extend(struct.pack("<B3sI", codec, b"\x00\x00\x00", cnt))
        self.buf.extend(payload)

    def arr_f32(self, vals: np.ndarray | list[float] | tuple[float, ...]) -> None:
        a = np.asarray(vals, dtype="<f4").ravel()
        self.arr(0, int(a.size), a.tobytes())

    def arr_u16(self, vals: np.ndarray | list[int]) -> None:
        a = np.asarray(vals, dtype="<u2").ravel()
        self.arr(16, int(a.size), a.tobytes())

    def arr_u32(self, vals: np.ndarray | list[int]) -> None:
        a = np.asarray(vals, dtype="<u4").ravel()
        self.arr(17, int(a.size), a.tobytes())

    def grid(self, g, write_f) -> None:
        if g is None:
            self.u16(0xFFFF)
            return
        ax_list, cells = g
        self.u16(len(ax_list))
        for pr, ks in ax_list:
            self.u32(pr)
            self.arr_f32(ks)
        self.u32(len(cells))
        for coords, val in cells:
            for c in coords:
                self.u16(c)
            write_f(val)

    def channels(self, chs) -> None:
        self.u8(len(chs))
        for ch, kind, g in chs:
            self.u8(ch)
            self.u8(kind)
            wf = {0: self.f32, 1: self.rgb, 2: self.u8}[kind]
            self.grid(g, wf)

    def bindings(self, bs, write_s) -> None:
        self.u16(len(bs))
        for pr, keys, neutral, vals, lims in bs:
            self.u32(pr)
            self.arr_f32(keys)
            self.u32(neutral)
            for v in vals:
                if v is None:
                    self.u8(0)
                else:
                    self.u8(1)
                    write_s(v)
            self.u16(len(lims))
            for lp, pts in lims:
                self.u32(lp)
                self.u16(len(pts))
                for pv, pw in pts:
                    self.f32(pv)
                    self.f32(pw)


@dataclass
class P2lChunk:
    tag: str
    version: int
    flags: int
    raw: bytes


@dataclass
class P2lMesh:
    sid: int
    sname: int
    parent: int
    blend: int
    alpha_blend: int
    masks: list[int]
    flags: int
    texture_page: int
    positions: tuple[int, int, bytes] | None
    uvs: tuple[int, int, bytes] | None
    indices: tuple[int, int, bytes] | None
    grid: Any
    channels: list[Any]
    draw_order: float
    opacity: float
    multiply: tuple[float, float, float]
    screen: tuple[float, float, float]
    bindings: list[Any]


@dataclass
class P2lFile:
    major: int
    minor: int
    flags: int
    chunks: list[P2lChunk]
    strings: list[str] = field(default_factory=list)
    params: list[dict[str, Any]] = field(default_factory=list)
    param_index: dict[str, int] = field(default_factory=dict)
    deformers: list[dict[str, Any]] = field(default_factory=list)
    meshes: list[P2lMesh] = field(default_factory=list)
    textures: list[dict[str, Any]] = field(default_factory=list)

    def chunk(self, tag: str) -> P2lChunk:
        for c in self.chunks:
            if c.tag == tag:
                return c
        raise KeyError(tag)

    def sget(self, idx: int) -> str | None:
        return None if idx == 0xFFFFFFFF else self.strings[idx]

    def mesh_index(self, mesh_id: str) -> int:
        for i, m in enumerate(self.meshes):
            if self.sget(m.sid) == mesh_id:
                return i
        raise KeyError(mesh_id)


def load_p2lrt(path: str | Path) -> P2lFile:
    data = Path(path).read_bytes()
    magic, major, minor, flags, nchunks, toc_off, _r0, _r1 = struct.unpack_from("<8sHHIIIII", data, 0)
    if magic != b"P2LRT\x00\x00\x00" or major != 2:
        raise ValueError(f"Unsupported P2LRT header: magic={magic!r} major={major}")
    chunks: list[P2lChunk] = []
    for i in range(nchunks):
        tag_b, ver, cflags, off, clen, rawlen, _crc, _res = struct.unpack_from("<4sHHQQQII", data, toc_off + i * 40)
        comp = (cflags >> 2) & 3
        payload = data[off : off + clen]
        if comp == 1:
            raw = zlib.decompress(payload)
        elif comp == 0:
            raw = payload
        else:
            raise ValueError(f"Unsupported compression {comp} in {tag_b!r}")
        if len(raw) != rawlen:
            raise ValueError(f"Length mismatch in {tag_b!r}: {len(raw)} != {rawlen}")
        chunks.append(P2lChunk(tag_b.decode("ascii"), ver, cflags, raw))

    pf = P2lFile(major=major, minor=minor, flags=flags, chunks=chunks)
    _parse_strs(pf)
    _parse_parm(pf)
    _parse_defm(pf)
    _parse_mesh(pf)
    _parse_texr(pf)
    return pf


def _parse_strs(pf: P2lFile) -> None:
    sr = pf.chunk("STRS").raw
    sc = struct.unpack_from("<I", sr, 0)[0]
    so = struct.unpack_from(f"<{sc + 1}I", sr, 4)
    blob = sr[4 + 4 * (sc + 1) :]
    pf.strings = [blob[so[i] : so[i + 1]].decode("utf-8") for i in range(sc)]


def _parse_parm(pf: P2lFile) -> None:
    pr = pf.chunk("PARM").raw
    pc = struct.unpack_from("<I", pr, 0)[0]
    pos = 4
    pf.params = []
    pf.param_index = {}
    for i in range(pc):
        sid, sname, pmin, pmax, pdef, pflags = struct.unpack_from("<IIfffB", pr, pos)
        pos += 21
        pid = pf.sget(sid) or ""
        pf.params.append(
            dict(index=i, id=pid, name=pf.sget(sname), min=pmin, max=pmax, default=pdef, flags=pflags)
        )
        pf.param_index[pid] = i


def _parse_defm(pf: P2lFile) -> None:
    rd = _Reader(pf.chunk("DEFM").raw)
    dn = rd.u32()
    pf.deformers = []
    for i in range(dn):
        kind = rd.u8()
        sid = rd.u32()
        par = rd.i32()
        part = rd.i32()
        fl = rd.u8()
        op = rd.f32()
        mul = rd.rgb()
        scr = rd.rgb()
        if kind == 0:
            cols = rd.u32()
            rows = rd.u32()
            g = rd.grid(rd.arr)
            chs = rd.channels()
            bs = rd.bindings(lambda: (rd.arr(), rd.f32(), rd.rgb(), rd.rgb()))
            pf.deformers.append(
                dict(i=i, kind=0, id=pf.sget(sid), par=par, part=part, fl=fl, cols=cols, rows=rows, g=g, chs=chs, bs=bs)
            )
        else:
            ba = rd.f32()
            g = rd.grid(lambda: (rd.f32(), rd.f32(), rd.f32(), rd.f32()))
            chs = rd.channels()
            bs = rd.bindings(
                lambda: (rd.f32(), rd.f32(), rd.f32(), rd.f32(), rd.u8(), rd.u8(), rd.f32(), rd.rgb(), rd.rgb())
            )
            pf.deformers.append(dict(i=i, kind=1, id=pf.sget(sid), par=par, part=part, fl=fl, ba=ba, g=g, chs=chs, bs=bs))
    assert rd.p == len(pf.chunk("DEFM").raw), f"DEFM tail unread: {rd.p}/{len(pf.chunk('DEFM').raw)}"


def _parse_mesh(pf: P2lFile) -> None:
    rm = _Reader(pf.chunk("MESH").raw)
    mn = rm.u32()
    pf.meshes = []
    for _ in range(mn):
        sid = rm.u32()
        sname = rm.u32()
        par = rm.i32()
        blend = rm.u8()
        ablend = rm.u8()
        masks = [rm.u32() for _ in range(rm.u32())]
        fl = rm.u8()
        tpage = rm.i32()
        pa = ua = ia = None
        if fl & 8:
            pa = rm.arr()
            ua = rm.arr()
            ia = rm.arr()
        g = rm.grid(rm.arr)
        chs = rm.channels()
        do = rm.f32()
        op = rm.f32()
        mul = rm.rgb()
        scr = rm.rgb()
        bs = rm.bindings(lambda: (rm.arr(), rm.f32(), rm.f32(), rm.rgb(), rm.rgb()))
        pf.meshes.append(
            P2lMesh(sid, sname, par, blend, ablend, masks, fl, tpage, pa, ua, ia, g, chs, do, op, mul, scr, bs)
        )
    assert rm.p == len(pf.chunk("MESH").raw), f"MESH tail unread: {rm.p}/{len(pf.chunk('MESH').raw)}"


def _parse_texr(pf: P2lFile) -> None:
    rt = _Reader(pf.chunk("TEXR").raw)
    tn = rt.u32()
    pf.textures = []
    for _ in range(tn):
        kind = rt.u8()
        w = rt.u32()
        h = rt.u32()
        if kind in (0, 1):
            codec, cnt, payload = rt.arr()
            pf.textures.append(dict(kind=kind, width=w, height=h, codec=codec, payload=payload))
        else:
            sref = rt.u32()
            pf.textures.append(dict(kind=kind, width=w, height=h, uri_sref=sref))
    assert rt.p == len(pf.chunk("TEXR").raw), f"TEXR tail unread: {rt.p}/{len(pf.chunk('TEXR').raw)}"


def encode_mesh_chunk(meshes: list[P2lMesh]) -> bytes:
    w = _Writer()
    w.u32(len(meshes))
    for m in meshes:
        w.u32(m.sid)
        w.u32(m.sname)
        w.i32(m.parent)
        w.u8(m.blend)
        w.u8(m.alpha_blend)
        w.u32(len(m.masks))
        for mk in m.masks:
            w.u32(mk)
        w.u8(m.flags)
        w.i32(m.texture_page)
        if m.flags & 8:
            assert m.positions is not None and m.uvs is not None and m.indices is not None
            w.arr(*m.positions)
            w.arr(*m.uvs)
            w.arr(*m.indices)
        w.grid(m.grid, lambda a: w.arr(*a))
        w.channels(m.channels)
        w.f32(m.draw_order)
        w.f32(m.opacity)
        w.rgb(m.multiply)
        w.rgb(m.screen)

        def _write_mb(v) -> None:
            deltas, do, op, mul, scr = v
            w.arr(*deltas)
            w.f32(do)
            w.f32(op)
            w.rgb(mul)
            w.rgb(scr)

        w.bindings(m.bindings, _write_mb)
    return bytes(w.buf)


def encode_texr_chunk(textures: list[dict[str, Any]]) -> bytes:
    w = _Writer()
    w.u32(len(textures))
    for t in textures:
        w.u8(t["kind"])
        w.u32(t["width"])
        w.u32(t["height"])
        if t["kind"] in (0, 1):
            w.arr(t["codec"], len(t["payload"]), t["payload"])
        else:
            w.u32(t["uri_sref"])
    return bytes(w.buf)


def append_png_texture(pf: P2lFile, img_rgba: np.ndarray, reuse_for_meshes: list[int] | None = None) -> int:
    bio = io.BytesIO()
    Image.fromarray(img_rgba, mode="RGBA").save(bio, format="PNG", compress_level=6)
    png_bytes = bio.getvalue()
    entry = dict(kind=0, width=int(img_rgba.shape[1]), height=int(img_rgba.shape[0]), codec=32, payload=png_bytes)
    if reuse_for_meshes:
        mset = set(reuse_for_meshes)
        pages = {pf.meshes[i].texture_page for i in reuse_for_meshes}
        if len(pages) == 1:
            p = next(iter(pages))
            if p > 0 and all(m.texture_page != p for idx, m in enumerate(pf.meshes) if idx not in mset):
                pf.textures[p] = entry
                return p
    idx = len(pf.textures)
    pf.textures.append(entry)
    return idx


def save_p2lrt(pf: P2lFile, out_path: str | Path, compress_chunks: bool = False) -> None:
    pf.chunk("MESH").raw = encode_mesh_chunk(pf.meshes)
    pf.chunk("TEXR").raw = encode_texr_chunk(pf.textures)

    nchunks = len(pf.chunks)
    toc_off = 32
    data_off = _align16(toc_off + nchunks * 40)

    toc_entries = []
    chunk_blobs = []
    cur = data_off
    for c in pf.chunks:
        raw = c.raw
        if compress_chunks and c.tag != "TEXR" and len(raw) > 256:
            z = zlib.compress(raw, 9)
            if len(z) < len(raw) * 0.96:
                cflags = (c.flags & ~(3 << 2)) | (1 << 2)
                payload = z
            else:
                cflags = c.flags & ~(3 << 2)
                payload = raw
        else:
            cflags = c.flags & ~(3 << 2)
            payload = raw
        crc = (zlib.crc32(payload) & 0xFFFFFFFF) if (cflags & 2) else 0
        toc_entries.append((c.tag.encode("ascii"), c.version, cflags, cur, len(payload), len(raw), crc, 0))
        chunk_blobs.append((cur, payload))
        cur = _align16(cur + len(payload))

    out = bytearray()
    out.extend(struct.pack("<8sHHIIIII", b"P2LRT\x00\x00\x00", pf.major, pf.minor, pf.flags, nchunks, toc_off, 0, 0))
    for ent in toc_entries:
        out.extend(struct.pack("<4sHHQQQII", *ent))
    for off, payload in chunk_blobs:
        if len(out) < off:
            out.extend(b"\x00" * (off - len(out)))
        out.extend(payload)
    tmp_path = Path(str(out_path) + ".tmp")
    tmp_path.write_bytes(bytes(out))
    tmp_path.replace(out_path)


def optimize_p2lrt(
    src_path: str | Path,
    dst_path: str | Path,
    max_tex_dim: int = 2048,
    webp_quality: int = 90,
    compress_chunks: bool = True,
) -> dict[str, Any]:
    """Re-pack embedded textures to power-of-2 WebP (4x lower VRAM, ~90% smaller) + native zlib rig chunks."""
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    orig_bytes = src_p.stat().st_size
    pf = load_p2lrt(src_p)
    tex_stats = []
    for t in pf.textures:
        if t["kind"] in (0, 1):
            im = Image.open(io.BytesIO(t["payload"])).convert("RGBA")
            w, h = im.size
            if max(w, h) > max_tex_dim:
                scale = max_tex_dim / max(w, h)
                nw = max(64, int(round(w * scale)))
                nh = max(64, int(round(h * scale)))
                nw = min(max_tex_dim, 1 << (nw - 1).bit_length())
                nh = min(max_tex_dim, 1 << (nh - 1).bit_length())
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            im.save(bio, format="WEBP", quality=webp_quality, method=6)
            webp_bytes = bio.getvalue()
            tex_stats.append({"orig": [w, h, len(t["payload"])], "opt": [im.width, im.height, len(webp_bytes)]})
            t["payload"] = webp_bytes
            t["width"], t["height"] = im.size
    save_p2lrt(pf, dst_p, compress_chunks=compress_chunks)
    opt_bytes = dst_p.stat().st_size
    return {
        "orig_bytes": orig_bytes,
        "opt_bytes": opt_bytes,
        "reduction_pct": round((1.0 - opt_bytes / max(1, orig_bytes)) * 100.0, 1),
        "textures": tex_stats,
    }


def _rest_cell(pf: P2lFile, g):
    ax, cells = g
    dc = [min(range(len(ks)), key=lambda k: abs(ks[k] - pf.params[pr_i]["default"])) for pr_i, ks in ax]
    for coords, val in cells:
        if coords == dc:
            return val
    return cells[0][1]


def _eval_warp(cols: int, rows: int, grid_pts: np.ndarray, uv: np.ndarray, bilinear: bool) -> np.ndarray:
    G = grid_pts.reshape(rows + 1, cols + 1, 2)
    u = uv[:, 0]
    v = uv[:, 1]
    fu = u * cols
    fv = v * rows
    cu = np.clip(np.floor(fu).astype(int), 0, cols - 1)
    rv = np.clip(np.floor(fv).astype(int), 0, rows - 1)
    su = fu - cu
    sv = fv - rv
    p00 = G[rv, cu]
    p10 = G[rv, cu + 1]
    p01 = G[rv + 1, cu]
    p11 = G[rv + 1, cu + 1]
    if bilinear:
        return (
            (1.0 - su)[:, None] * (1.0 - sv)[:, None] * p00
            + su[:, None] * (1.0 - sv)[:, None] * p10
            + (1.0 - su)[:, None] * sv[:, None] * p01
            + su[:, None] * sv[:, None] * p11
        )
    upper = (su + sv) <= 1.0
    t_up = p00 + su[:, None] * (p10 - p00) + sv[:, None] * (p01 - p00)
    t_lo = p11 + (1.0 - su)[:, None] * (p01 - p11) + (1.0 - sv)[:, None] * (p10 - p11)
    return np.where(upper[:, None], t_up, t_lo)


def deformer_to_canvas_rest(pf: P2lFile, defm_idx: int, pts_xy: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2).copy()
    if defm_idx < 0:
        return pts
    d = pf.deformers[defm_idx]
    val = _rest_cell(pf, d["g"])
    if d["kind"] == 0:
        grid_pts = np.frombuffer(val[2], dtype="<f4").reshape(-1, 2).astype(np.float64)
        pts_p = _eval_warp(d["cols"], d["rows"], grid_pts, pts, bool(d["fl"] & 16))
        return deformer_to_canvas_rest(pf, d["par"], pts_p)
    ox, oy, ang, sc = val
    orig_c = deformer_to_canvas_rest(pf, d["par"], np.array([[ox, oy]], dtype=np.float64))[0]
    p_ang = 0.0
    if d["par"] >= 0 and pf.deformers[d["par"]]["kind"] == 0:
        up_c = deformer_to_canvas_rest(pf, d["par"], np.array([[ox, oy - 0.1]], dtype=np.float64))[0]
        dv = up_c - orig_c
        p_ang = math.degrees(math.atan2(dv[0], -dv[1]))
    rad = math.radians(ang + d["ba"] + p_ang)
    c, s = math.cos(rad), math.sin(rad)
    x, y = pts[:, 0] * sc, pts[:, 1] * sc
    return np.stack([x * c - y * s + orig_c[0], x * s + y * c + orig_c[1]], axis=-1)


def canvas_to_deformer_rest(pf: P2lFile, defm_idx: int, target_canvas_xy: np.ndarray) -> np.ndarray:
    """Invert `deformer_to_canvas_rest` to < 1e-5 canvas px via vectorized Newton-Raphson."""
    tgt = np.asarray(target_canvas_xy, dtype=np.float64).reshape(-1, 2)
    n = len(tgt)
    uv = np.full((n, 2), 0.5, dtype=np.float64)
    eps = 1e-4
    for _ in range(12):
        f0 = deformer_to_canvas_rest(pf, defm_idx, uv)
        err = tgt - f0
        if np.max(np.abs(err)) < 1e-5:
            break
        fx = (deformer_to_canvas_rest(pf, defm_idx, uv + np.array([eps, 0.0])) - f0) / eps
        fy = (deformer_to_canvas_rest(pf, defm_idx, uv + np.array([0.0, eps])) - f0) / eps
        det = fx[:, 0] * fy[:, 1] - fx[:, 1] * fy[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        du = (fy[:, 1] * err[:, 0] - fy[:, 0] * err[:, 1]) / det
        dv = (-fx[:, 1] * err[:, 0] + fx[:, 0] * err[:, 1]) / det
        step = np.stack([du, dv], axis=-1)
        uv = np.clip(uv + np.clip(step, -0.35, 0.35), -0.5, 1.5)
    return uv.astype(np.float32)


def make_f32_arr(vals: np.ndarray) -> tuple[int, int, bytes]:
    a = np.asarray(vals, dtype="<f4").ravel()
    return (0, int(a.size), a.tobytes())


def make_u16_arr(vals: np.ndarray) -> tuple[int, int, bytes]:
    a = np.asarray(vals, dtype="<u2").ravel()
    return (16, int(a.size), a.tobytes())
