from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import packbits
import pytoshop
import pytoshop.codecs
import pytoshop.util
from PIL import Image
from pytoshop import enums
from pytoshop.user import nested_layers

pytoshop.codecs.packbits = packbits


def _sha256_file(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()



def _clean_encode_unicode_string(text: str) -> bytes:
    encoded = text.encode("utf_16_be")
    raw = struct.pack(">L", len(text)) + encoded
    if len(raw) % 4 != 0:
        raw += b"\x00" * (4 - (len(raw) % 4))
    return raw


pytoshop.util.encode_unicode_string = _clean_encode_unicode_string


def strip_corner_artifacts(arr: np.ndarray, corner_margin: int = 36, max_corner_area: int = 250) -> np.ndarray:
    """
    See-through V3 TransparentVAE leaves tiny (~10-65px) decoding specks in the extreme
    canvas corners (e.g. (1010, 1009)) and 1px edge slivers along x=0/y=0, plus faint alpha=1..10 haze.
    Zero faint dust and remove edge/corner specks so every PSD layer has a razor-tight bounding box
    for PSD2Live's HeadTurn, EyeFitting, BrowRig, and HairChain!
    """
    out = arr.copy()
    h, w = out.shape[:2]
    # Hard-zero invisible alpha haze first so rgba_to_psd_layer (alpha > 0) never stretches bbox
    out[out[:, :, 3] < 12] = 0
    m = (out[:, :, 3] >= 12).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return out
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    for lbl in range(1, n):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x0, y0, bw, bh = stats[lbl, :4]
        x1, y1 = x0 + bw, y0 + bh
        in_corner = (
            (x1 <= corner_margin or x0 >= w - corner_margin)
            and (y1 <= corner_margin or y0 >= h - corner_margin)
        )
        touches_edge = (x0 <= 4 or x1 >= w - 4 or y0 <= 4 or y1 >= h - 4)
        # Drop corner specks, tiny edge slivers, and isolated <20px dust on large layers
        if (
            (in_corner and area <= max_corner_area)
            or (touches_edge and area <= 80)
            or (area <= 18 and max_area > 500)
        ):
            out[labels == lbl] = 0
    return out


def load_rgba(path: Path, size: Tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.zeros((size[1], size[0], 4), dtype=np.uint8)
    im = Image.open(path).convert("RGBA")
    if im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return strip_corner_artifacts(np.array(im, dtype=np.uint8))


def opaque_count(arr: np.ndarray, thresh: int = 15) -> int:
    return int((arr[:, :, 3] > thresh).sum())




def rgba_to_psd_layer(name: str, arr: np.ndarray) -> nested_layers.Image:
    H, W = arr.shape[:2]
    ys, xs = np.where(arr[:, :, 3] > 0)
    if len(xs) == 0:
        top, left, bottom, right = H // 2, W // 2, H // 2 + 1, W // 2 + 1
    else:
        top = max(0, int(ys.min()) - 2)
        left = max(0, int(xs.min()) - 2)
        bottom = min(H, int(ys.max()) + 3)
        right = min(W, int(xs.max()) + 3)
    sub = arr[top:bottom, left:right]
    channels: Dict[int, np.ndarray] = {
        -1: np.ascontiguousarray(sub[:, :, 3]),
        0: np.ascontiguousarray(sub[:, :, 0]),
        1: np.ascontiguousarray(sub[:, :, 1]),
        2: np.ascontiguousarray(sub[:, :, 2]),
    }
    return nested_layers.Image(
        name=name,
        visible=True,
        opacity=255,
        blend_mode=enums.BlendMode.normal,
        top=top,
        left=left,
        bottom=bottom,
        right=right,
        channels=channels,
    )


def get_unicode_layer_name(record) -> str:
    for block in record.blocks:
        if isinstance(block, pytoshop.tagged_block.UnicodeLayerName):
            return block.name
    return record.name


