"""Lean depth NDJSON codec, quantization, statistics, and colormap helpers.

Intentionally keeps zero optional ML or GUI dependencies (only stdlib, NumPy,
and OpenCV with PIL fallback) so GUI overlays, simulation 3D lifting, and core
depth pipelines share a single fast, consistent implementation without breaking
lean ``annolid[gui]`` or frozen desktop bundles.
"""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any, Mapping, Optional, Tuple

import cv2
import numpy as np

__all__ = [
    "build_depth_record",
    "colorize_depth_inferno_rgb",
    "colorize_depth_map",
    "decode_depth_png_b64",
    "decode_depth_record",
    "depth_display_range",
    "depth_finite_stats",
    "encode_depth_png_b64",
    "pad_frame_to_even",
    "quantize_depth_u16",
]


def pad_frame_to_even(frame: np.ndarray) -> np.ndarray:
    """Edge-pad a 2D/3D frame by at most 1 px so height and width are even for libx264."""
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        return arr
    h, w = int(arr.shape[0]), int(arr.shape[1])
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return arr
    if arr.ndim == 2:
        pad_spec = ((0, pad_h), (0, pad_w))
    else:
        pad_spec = ((0, pad_h), (0, pad_w), (0, 0))
    return np.ascontiguousarray(np.pad(arr, pad_spec, mode="edge"))


def colorize_depth_inferno_rgb(depth_u8: np.ndarray) -> np.ndarray:
    """Apply OpenCV Inferno colormap to a 2D ``uint8`` depth slice and return RGB ``uint8``."""
    u8 = np.ascontiguousarray(depth_u8, dtype=np.uint8)
    colored_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def depth_display_range(
    depth: np.ndarray,
    *,
    max_samples: Optional[int] = None,
) -> Tuple[float, float]:
    """Compute robust ``(p1, p99)`` display bounds over finite values in ``depth``."""
    arr = np.asarray(depth, dtype=np.float32)
    flat = arr.ravel()
    if max_samples is not None and max_samples > 0 and flat.size > int(max_samples):
        stride = max(1, flat.size // int(max_samples))
        sample = flat[::stride]
    else:
        sample = flat
    finite = sample if np.isfinite(sample).all() else sample[np.isfinite(sample)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(finite, (1.0, 99.0)))
    if hi - lo < 1e-6:
        lo = float(finite.min())
        hi = float(finite.max())
        if hi - lo < 1e-6:
            hi = lo + 1e-6
    return lo, hi


def depth_finite_stats(depth: np.ndarray) -> dict[str, float]:
    """Return finite ``min``, ``max``, and ``mean`` without emitting all-NaN warnings."""
    arr = np.asarray(depth, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
    }


def colorize_depth_map(
    depth_map: np.ndarray,
    *,
    grayscale: bool = False,
    alpha: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, float, float]:
    """Render a 2D depth array into an RGB or RGBA ``uint8`` visualization."""
    depth = np.asarray(depth_map, dtype=np.float32)
    d_min, d_max = depth_display_range(depth, max_samples=max_samples)
    safe_depth = np.nan_to_num(depth, nan=d_min, posinf=d_max, neginf=d_min)
    depth_clipped = np.clip(safe_depth, d_min, d_max)
    inv_span = 255.0 / (d_max - d_min + 1e-9)
    indices = np.clip(np.round((depth_clipped - d_min) * inv_span), 0.0, 255.0).astype(
        np.uint8
    )

    if grayscale:
        rgb = np.repeat(indices[..., None], 3, axis=2)
    else:
        rgb = colorize_depth_inferno_rgb(indices)

    if alpha is None:
        return np.ascontiguousarray(rgb), d_min, d_max

    h, w = rgb.shape[:2]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = int(np.clip(int(alpha), 0, 255))
    return rgba, d_min, d_max


def quantize_depth_u16(depth: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Quantize a float depth map to ``uint16`` with finite ``(d_min, d_max)`` bounds."""
    arr = np.asarray(depth, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint16), 0.0, 1.0
    d_min = float(finite.min())
    d_max = float(finite.max())
    if abs(d_max - d_min) < 1e-6:
        d_max = d_min + 1e-6
    safe_depth = np.where(np.isfinite(arr), arr, d_min)
    normalized = (safe_depth - d_min) / (d_max - d_min)
    quantized = np.clip(np.round(normalized * 65535.0), 0.0, 65535.0).astype(np.uint16)
    return quantized, d_min, d_max


def encode_depth_png_b64(quantized: np.ndarray, *, compression: int = 1) -> str:
    """Encode a 2D quantized depth image as a base64-encoded lossless PNG string."""
    img = np.ascontiguousarray(quantized)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D quantized depth image, got shape {img.shape}.")
    ok, buf = cv2.imencode(
        ".png",
        img,
        [int(cv2.IMWRITE_PNG_COMPRESSION), int(np.clip(compression, 0, 9))],
    )
    if not ok:
        raise RuntimeError("Failed to encode depth map as PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_depth_png_b64(encoded_b64: str) -> np.ndarray:
    """Decode a base64-encoded PNG depth image into a 2D NumPy array."""
    if not isinstance(encoded_b64, str) or not encoded_b64.strip():
        raise ValueError("Empty or invalid base64 depth PNG payload.")
    try:
        raw_bytes = base64.b64decode(encoded_b64)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 encoding in depth PNG payload.") from exc
    if not raw_bytes:
        raise ValueError("Decoded depth PNG byte stream is empty.")

    arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        from PIL import Image

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                arr = np.array(img)
        except Exception as exc:
            raise ValueError("Failed to decode depth PNG bytes.") from exc

    if arr is None or arr.size == 0:
        raise ValueError("Decoded depth map is empty.")
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D decoded depth map, got shape {arr.shape}.")
    return arr


def decode_depth_record(record: Mapping[str, Any]) -> np.ndarray:
    """Decode an Annolid ``depth.ndjson`` frame record into a ``float32`` depth array."""
    other_data = record.get("otherData")
    depth_info = (
        other_data.get("depth_map") if isinstance(other_data, Mapping) else None
    )
    if not isinstance(depth_info, Mapping):
        raise ValueError("Depth record is missing otherData.depth_map")
    encoded = depth_info.get("image_data")
    if not isinstance(encoded, str) or not encoded.strip():
        raise ValueError("Depth record is missing otherData.depth_map.image_data")

    scale = depth_info.get("scale")
    scale_map = scale if isinstance(scale, Mapping) else {}
    try:
        d_min = float(scale_map.get("min", 0.0))
        d_max = float(scale_map.get("max", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Depth record has non-numeric scale bounds.") from exc
    if not (np.isfinite(d_min) and np.isfinite(d_max)):
        raise ValueError("Depth record has non-finite scale bounds.")

    raw_arr = decode_depth_png_b64(encoded)
    if raw_arr.dtype == np.uint8:
        max_val = 255.0
    elif raw_arr.dtype == np.uint16:
        max_val = 65535.0
    elif np.issubdtype(raw_arr.dtype, np.floating):
        max_val = 1.0
    else:
        max_val = 65535.0 if float(np.max(raw_arr)) > 255.0 else 255.0

    quantized = raw_arr.astype(np.float32, copy=False)
    return quantized * np.float32((d_max - d_min) / max_val) + np.float32(d_min)


def build_depth_record(
    video_name: str,
    frame_index: int,
    depth_map: np.ndarray,
    image_height: int,
    image_width: int,
) -> dict[str, object]:
    """Build a canonical Annolid ``depth.ndjson`` frame record."""
    quantized, d_min, d_max = quantize_depth_u16(depth_map)
    if quantized.ndim == 2:
        quantized_2d = quantized
    elif quantized.size == int(image_height) * int(image_width):
        quantized_2d = quantized.reshape((int(image_height), int(image_width)))
    else:
        raise ValueError(
            f"Cannot reshape depth map of shape {quantized.shape} to ({image_height}, {image_width})."
        )
    depth_png = encode_depth_png_b64(quantized_2d)
    return {
        "version": "Depth-Anything",
        "flags": {},
        "shapes": [],
        "imagePath": "",
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
        "otherData": {
            "depth_map": {
                "image_data": depth_png,
                "scale": {"min": d_min, "max": d_max},
                "dtype": "uint16",
            }
        },
        "frame_index": int(frame_index),
        "video_name": str(video_name),
    }
