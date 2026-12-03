"""Preprocessing, ROI clamping, quad geometry/deskew, and tiling helpers for OCRia-nano-1.

Pure OpenCV + NumPy helpers with zero optional ML dependencies so lean
``annolid[gui]`` installs import this module cleanly.
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

# Input tensor & tiling constants matching upstream OCRia-nano-1 defaults.
_REC_H = 32
_REC_STRIDE_DEFAULT = 4
_REC_MAX_W = 1280
_REC_BUCKET_W = 128
_REC_BATCH = 32
_ROUTER_W = 512
_ROUTER_BATCH = 64
_TILE_SIZE = 1024
_TILE_OVERLAP = 300


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale, RGBA, float, or 16-bit images to contiguous RGB ``uint8``."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            max_val = float(finite.max()) if finite.size else 0.0
            if max_val <= 1.0 + 1e-6:
                arr = np.clip(finite * 255.0, 0.0, 255.0).astype(np.uint8)
            elif max_val > 255.0:
                scale = 255.0 / max_val
                arr = np.clip(finite * scale, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(finite, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype == np.uint16:
            max_val = int(arr.max()) if arr.size else 0
            if max_val > 4095:
                arr = (arr >> 8).astype(np.uint8)
            elif max_val > 255:
                scale = 255.0 / float(max_val)
                arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(
                    np.uint8
                )
            else:
                arr = arr.astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.integer):
            max_val = int(arr.max()) if arr.size else 0
            if max_val > 255:
                scale = 255.0 / float(max_val)
                arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(
                    np.uint8
                )
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr)


def clamp_roi(
    roi: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Clamp ``(x1, y1, x2, y2)`` ROI coordinates to image bounds, or return ``None`` if < 2x2."""
    rx1, ry1, rx2, ry2 = roi
    x1 = max(0, min(int(width), int(rx1)))
    y1 = max(0, min(int(height), int(ry1)))
    x2 = max(0, min(int(width), int(rx2)))
    y2 = max(0, min(int(height), int(ry2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def crop_image_roi(
    img: np.ndarray,
    roi: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray | None, float, float]:
    """Crop ``img`` to a clamped ROI and return ``(cropped_img, dx, dy)``."""
    if roi is None:
        return img, 0.0, 0.0
    ih, iw = img.shape[:2]
    clamped = clamp_roi(roi, iw, ih)
    if clamped is None:
        return None, 0.0, 0.0
    x1, y1, x2, y2 = clamped
    return np.ascontiguousarray(img[y1:y2, x1:x2]), float(x1), float(y1)


def _quad_extent(q: np.ndarray) -> tuple[float, float, float, float]:
    xs = q[:, 0]
    ys = q[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _quad_center(q: np.ndarray) -> tuple[float, float]:
    return float(q[:, 0].mean()), float(q[:, 1].mean())


def _quad_height(q: np.ndarray) -> float:
    dx = float(q[3, 0] - q[0, 0])
    dy = float(q[3, 1] - q[0, 1])
    return math.hypot(dx, dy)


def _inside_quad_extent(q: np.ndarray, pt: tuple[float, float]) -> bool:
    x0, y0, x1, y1 = _quad_extent(q)
    return x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1


def order_quad(q: np.ndarray) -> np.ndarray:
    """Order 4 corners as ``[TL, TR, BR, BL]`` along the line's long axis."""
    pts = np.asarray(q, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    u = e1 if float(np.hypot(e1[0], e1[1])) >= float(np.hypot(e2[0], e2[1])) else e2
    n = float(np.hypot(u[0], u[1])) + 1e-6
    u = u / n
    if u[0] < 0.0:
        u = -u
    v = np.array([-u[1], u[0]], dtype=np.float32)
    rel = pts - c
    a = rel @ u
    b = rel @ v
    tl = int(np.argmin(a + b))
    tr = int(np.argmax(a - b))
    br = int(np.argmax(a + b))
    bl = int(np.argmin(a - b))
    return pts[[tl, tr, br, bl]].copy()


def _quad_crop_size(quad: np.ndarray) -> tuple[int, int]:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    w = max(
        2,
        int(
            max(
                float(np.hypot(q[1, 0] - q[0, 0], q[1, 1] - q[0, 1])),
                float(np.hypot(q[2, 0] - q[3, 0], q[2, 1] - q[3, 1])),
            )
        ),
    )
    h = max(
        2,
        int(
            max(
                float(np.hypot(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1])),
                float(np.hypot(q[2, 0] - q[1, 0], q[2, 1] - q[1, 1])),
            )
        ),
    )
    return w, h


def _crop_quad_rotated_tall(quad: np.ndarray) -> bool:
    w, h = _quad_crop_size(quad)
    return float(h) / float(w) >= 1.5


def _crop_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    w, h = _quad_crop_size(q)
    dst = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(q, dst)
    cropped = cv2.warpPerspective(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if float(h) / float(w) >= 1.5:
        return np.ascontiguousarray(np.rot90(cropped, 1))
    return cropped


def _reading_frame(
    q: np.ndarray, flip: bool, sideways: bool, orig_w: int
) -> np.ndarray:
    p = q.copy()
    if flip:
        p = p[[2, 3, 0, 1]].copy()
    if sideways:
        mapped = np.empty_like(p)
        mapped[:, 0] = float(orig_w) - 1.0 - p[:, 1]
        mapped[:, 1] = p[:, 0]
        p = mapped
    return p


def prepare_detector_input(
    img_rgb: np.ndarray,
    long_side: int,
) -> tuple[np.ndarray, float, float, float, int]:
    """Resize and normalize an RGB image for ``det.onnx`` (multiples of 32)."""
    big_h, big_w = float(img_rgb.shape[0]), float(img_rgb.shape[1])
    s = min(float(long_side) / max(big_h, big_w, 1.0), 1.0)
    h = max(32, int(round(big_h * s / 32.0)) * 32)
    w = max(32, int(round(big_w * s / 32.0)) * 32)
    sx, sy = float(w) / max(big_w, 1.0), float(h) / max(big_h, 1.0)
    if w == img_rgb.shape[1] and h == img_rgb.shape[0]:
        small = img_rgb
    else:
        small = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(x, dtype=np.float32), s, sx, sy, h


def _prep_line_gray(crop: np.ndarray, min_w: int, max_w: int) -> np.ndarray:
    if crop.ndim == 3 and crop.shape[2] >= 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    elif crop.ndim == 3:
        gray = crop[:, :, 0]
    else:
        gray = crop
    gh, gw = gray.shape[:2]
    nw = max(
        min_w, min(max_w, int(round(float(gw) * float(_REC_H) / float(max(1, gh)))))
    )
    if nw == gw and gh == _REC_H:
        return gray
    interp = cv2.INTER_AREA if gh > _REC_H else cv2.INTER_LINEAR
    return cv2.resize(gray, (nw, _REC_H), interpolation=interp)


def prep_router_crop(crop: np.ndarray) -> np.ndarray:
    """Prepare one line crop as a normalized ``(32, 512)`` float32 router tensor."""
    gray = _prep_line_gray(crop, 8, 1_000_000)
    gw = gray.shape[1]
    if gw < _ROUTER_W:
        reps = (_ROUTER_W + gw - 1) // gw
        tiled = np.tile(gray, (1, reps))[:, :_ROUTER_W]
    else:
        tiled = gray[:, :_ROUTER_W]
    return (tiled.astype(np.float32) / 127.5) - 1.0


def pad_recognizer_batch(
    lines: Sequence[np.ndarray],
    batch_idx: Sequence[int],
) -> np.ndarray:
    """Bucket-pad and normalize a batch of grayscale line crops to ``(B, 1, 32, W)``."""
    maxw = max(lines[i].shape[1] for i in batch_idx)
    padded_w = ((maxw + _REC_BUCKET_W - 1) // _REC_BUCKET_W) * _REC_BUCKET_W
    x = np.ones((len(batch_idx), 1, _REC_H, padded_w), dtype=np.float32)
    for j, i in enumerate(batch_idx):
        line_img = lines[i]
        lw = line_img.shape[1]
        x[j, 0, :, :lw] = (line_img.astype(np.float64) / 127.5 - 1.0).astype(np.float32)
    return x


def _tile_starts(n: int, size: int, overlap: int) -> list[int]:
    if n <= size or size <= overlap:
        return [0]
    k = math.ceil((n - overlap) / (size - overlap))
    step = float(n - size) / float(k - 1)
    return [int(round(i * step)) for i in range(k)]


def _tile_core(starts: Sequence[int], i: int, n: int, size: int) -> tuple[float, float]:
    lo = 0.0 if i == 0 else 0.5 * (starts[i] + min(starts[i - 1] + size, n))
    hi = (
        float(n)
        if i + 1 == len(starts)
        else 0.5 * (starts[i + 1] + min(starts[i] + size, n))
    )
    return lo, hi


__all__ = [
    "_REC_BATCH",
    "_REC_BUCKET_W",
    "_REC_H",
    "_REC_MAX_W",
    "_REC_STRIDE_DEFAULT",
    "_ROUTER_BATCH",
    "_ROUTER_W",
    "_TILE_OVERLAP",
    "_TILE_SIZE",
    "_crop_quad",
    "_crop_quad_rotated_tall",
    "_inside_quad_extent",
    "_prep_line_gray",
    "_quad_center",
    "_quad_crop_size",
    "_quad_extent",
    "_quad_height",
    "_reading_frame",
    "_tile_core",
    "_tile_starts",
    "clamp_roi",
    "crop_image_roi",
    "ensure_rgb_uint8",
    "order_quad",
    "pad_recognizer_batch",
    "prep_router_crop",
    "prepare_detector_input",
]
