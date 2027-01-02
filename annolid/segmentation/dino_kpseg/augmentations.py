"""Pose augmentation, instance cropping, and keypoint target builders for DinoKPSEG."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch

from annolid.utils.logger import logger

__all__ = [
    "DinoKPSEGAugmentConfig",
    "_affine_matrix",
    "_apply_affine_to_keypoints",
    "_apply_hflip_to_keypoints",
    "_apply_pose_augmentations",
    "_build_keypoint_targets",
    "_crop_instance",
    "_invert_affine_3x3_to_pil_coeffs",
    "_pil_color_jitter",
]


@dataclass(frozen=True)
class DinoKPSEGAugmentConfig:
    """YOLO-style, lightweight pose augmentations.

    Note: This intentionally avoids mosaic/mixup to keep geometry and feature extraction simple.
    """

    enabled: bool = False
    hflip_prob: float = 0.5
    degrees: float = 0.0
    translate: float = 0.0
    scale: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    seed: Optional[int] = None


def _pil_color_jitter(
    pil: Image.Image,
    *,
    rng: np.random.Generator,
    brightness: float,
    contrast: float,
    saturation: float,
) -> Image.Image:
    if brightness <= 0 and contrast <= 0 and saturation <= 0:
        return pil

    from PIL import ImageEnhance

    out = pil
    if brightness > 0:
        out = ImageEnhance.Brightness(out).enhance(
            float(rng.uniform(1.0 - brightness, 1.0 + brightness))
        )
    if contrast > 0:
        out = ImageEnhance.Contrast(out).enhance(
            float(rng.uniform(1.0 - contrast, 1.0 + contrast))
        )
    if saturation > 0:
        out = ImageEnhance.Color(out).enhance(
            float(rng.uniform(1.0 - saturation, 1.0 + saturation))
        )
    return out


def _affine_matrix(
    *,
    width: int,
    height: int,
    rng: np.random.Generator,
    degrees: float,
    translate: float,
    scale: float,
) -> Optional[np.ndarray]:
    if degrees <= 0 and translate <= 0 and scale <= 0:
        return None

    angle = float(rng.uniform(-degrees, degrees)) if degrees > 0 else 0.0
    sc = float(rng.uniform(1.0 - scale, 1.0 + scale)) if scale > 0 else 1.0
    tx = float(rng.uniform(-translate, translate) * width) if translate > 0 else 0.0
    ty = float(rng.uniform(-translate, translate) * height) if translate > 0 else 0.0

    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
    rad = np.deg2rad(angle)
    c = float(np.cos(rad))
    s = float(np.sin(rad))

    m = np.array(
        [
            [c * sc, -s * sc, 0.0],
            [s * sc, c * sc, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    t1 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    t2 = np.array(
        [[1.0, 0.0, cx + tx], [0.0, 1.0, cy + ty], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    return (t2 @ m @ t1).astype(np.float32, copy=False)


def _apply_affine_to_keypoints(
    keypoints_instances: List[np.ndarray],
    *,
    width: int,
    height: int,
    m: np.ndarray,
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for kpts in keypoints_instances:
        if kpts.ndim != 2 or kpts.shape[1] < 3:
            out.append(kpts)
            continue

        xy = kpts[:, :2].astype(np.float32, copy=True)
        v = kpts[:, 2:3].astype(np.float32, copy=True)

        xy[:, 0] *= float(width)
        xy[:, 1] *= float(height)

        ones = np.ones((xy.shape[0], 1), dtype=np.float32)
        pts = np.concatenate([xy, ones], axis=1)  # [K,3]
        pts_t = (pts @ m.T)[:, :2]

        x_norm = pts_t[:, 0] / max(1.0, float(width))
        y_norm = pts_t[:, 1] / max(1.0, float(height))

        inside = (x_norm >= 0.0) & (x_norm <= 1.0) & (y_norm >= 0.0) & (y_norm <= 1.0)
        v = np.where(inside[:, None], v, np.zeros_like(v))
        updated = np.concatenate([x_norm[:, None], y_norm[:, None], v], axis=1).astype(
            np.float32, copy=False
        )
        out.append(updated)
    return out


def _apply_hflip_to_keypoints(
    keypoints_instances: List[np.ndarray],
    *,
    flip_idx: Optional[List[int]],
) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for kpts in keypoints_instances:
        if kpts.ndim != 2 or kpts.shape[1] < 2:
            out.append(kpts)
            continue
        updated = kpts.astype(np.float32, copy=True)
        updated[:, 0] = 1.0 - updated[:, 0]
        if flip_idx and len(flip_idx) == int(updated.shape[0]):
            updated = updated[np.asarray(flip_idx, dtype=np.int64)]
        out.append(updated)
    return out


def _invert_affine_3x3_to_pil_coeffs(
    m: np.ndarray,
) -> tuple[float, float, float, float, float, float]:
    """Invert a 3x3 affine matrix (with last row [0,0,1]) and return PIL coeffs.

    PIL expects (a, b, c, d, e, f) mapping output->input:
      x_in = a*x_out + b*y_out + c
      y_in = d*x_out + e*y_out + f
    """
    mat = np.asarray(m, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError("Expected 3x3 matrix")
    if not np.allclose(mat[2, :], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("Expected affine matrix with last row [0,0,1]")

    a, b, c = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    d, e, f = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
    det = a * e - b * d
    if abs(det) < 1e-12:
        raise ValueError("Singular affine matrix")

    inv_a = e / det
    inv_b = -b / det
    inv_d = -d / det
    inv_e = a / det
    inv_c = (b * f - c * e) / det
    inv_f = (c * d - a * f) / det
    return (inv_a, inv_b, inv_c, inv_d, inv_e, inv_f)


def _apply_pose_augmentations(
    pil: Image.Image,
    keypoints_instances: List[np.ndarray],
    *,
    cfg: DinoKPSEGAugmentConfig,
    flip_idx: Optional[List[int]],
    rng: np.random.Generator,
) -> tuple[Image.Image, List[np.ndarray]]:
    if not cfg.enabled:
        return pil, keypoints_instances

    width, height = pil.size
    if width <= 1 or height <= 1:
        return pil, keypoints_instances

    pil = _pil_color_jitter(
        pil,
        rng=rng,
        brightness=float(cfg.brightness),
        contrast=float(cfg.contrast),
        saturation=float(cfg.saturation),
    )

    m = _affine_matrix(
        width=width,
        height=height,
        rng=rng,
        degrees=float(cfg.degrees),
        translate=float(cfg.translate),
        scale=float(cfg.scale),
    )
    if m is not None:
        try:
            coeffs = _invert_affine_3x3_to_pil_coeffs(m)
            pil = pil.transform(
                (width, height),
                Image.Transform.AFFINE,
                coeffs,
                resample=Image.Resampling.BILINEAR,
                fillcolor=(114, 114, 114),
            )
        except (ValueError, ArithmeticError, OSError, RuntimeError) as exc:
            logger.debug("Skipping affine warp pose augmentation: %s", exc)
            m = None
        if m is not None:
            keypoints_instances = _apply_affine_to_keypoints(
                keypoints_instances,
                width=width,
                height=height,
                m=m,
            )

    if (
        flip_idx is not None
        and float(cfg.hflip_prob) > 0
        and float(rng.random()) < float(cfg.hflip_prob)
    ):
        pil = ImageOps.mirror(pil)
        keypoints_instances = _apply_hflip_to_keypoints(
            keypoints_instances, flip_idx=flip_idx
        )

    return pil, keypoints_instances


def _crop_instance(
    pil: Image.Image,
    *,
    bbox: np.ndarray,
    keypoints: np.ndarray,
    bbox_scale: float,
) -> Tuple[Image.Image, np.ndarray]:
    width, height = pil.size
    if width <= 1 or height <= 1:
        return pil, keypoints
    if bbox.shape[0] < 4:
        return pil, keypoints

    cx, cy, bw, bh = [float(x) for x in bbox[:4]]
    if bw <= 0 or bh <= 0:
        return pil, keypoints

    bw_px = float(bw) * float(width) * float(bbox_scale)
    bh_px = float(bh) * float(height) * float(bbox_scale)
    if bw_px <= 1.0 or bh_px <= 1.0:
        return pil, keypoints

    x1 = cx * float(width) - bw_px / 2.0
    y1 = cy * float(height) - bh_px / 2.0
    x2 = cx * float(width) + bw_px / 2.0
    y2 = cy * float(height) + bh_px / 2.0

    x1 = max(0, int(math.floor(x1)))
    y1 = max(0, int(math.floor(y1)))
    x2 = min(int(width), int(math.ceil(x2)))
    y2 = min(int(height), int(math.ceil(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return pil, keypoints

    crop = pil.crop((x1, y1, x2, y2))
    crop_w = float(max(1, x2 - x1))
    crop_h = float(max(1, y2 - y1))

    kpts = keypoints.astype(np.float32, copy=True)
    if kpts.ndim != 2 or kpts.shape[1] < 2:
        return crop, kpts

    x_px = kpts[:, 0] * float(width)
    y_px = kpts[:, 1] * float(height)
    x_norm = (x_px - float(x1)) / crop_w
    y_norm = (y_px - float(y1)) / crop_h
    inside = (x_norm >= 0.0) & (x_norm <= 1.0) & (y_norm >= 0.0) & (y_norm <= 1.0)

    kpts[:, 0] = np.clip(x_norm, 0.0, 1.0)
    kpts[:, 1] = np.clip(y_norm, 0.0, 1.0)
    if kpts.shape[1] >= 3:
        vis = kpts[:, 2]
        vis = np.where(inside, vis, np.zeros_like(vis))
        kpts[:, 2] = vis
    else:
        vis = np.where(inside, np.float32(2.0), np.float32(0.0)).astype(np.float32)
        kpts = np.concatenate([kpts[:, :2], vis[:, None]], axis=1)
    return crop, kpts


def _build_keypoint_targets(
    keypoints_instances: Iterable[np.ndarray],
    *,
    grid_hw: Tuple[int, int],
    patch_size: int,
    resized_hw_px: Tuple[int, int],
    radius_px: float,
    original_hw_px: Tuple[int, int],
    mask_type: str = "gaussian",
    heatmap_sigma_px: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kpt_instances = list(keypoints_instances)
    if not kpt_instances:
        raise ValueError("Expected at least one keypoint instance array")

    kpt_count = int(kpt_instances[0].shape[0])
    h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
    resized_h, resized_w = int(resized_hw_px[0]), int(resized_hw_px[1])
    orig_h, orig_w = int(original_hw_px[0]), int(original_hw_px[1])

    scale = 0.5 * ((resized_w / max(1, orig_w)) + (resized_h / max(1, orig_h)))
    radius_res = max(1.0, float(radius_px) * float(scale))
    radius2 = radius_res * radius_res

    x_centers = (np.arange(w_p, dtype=np.float32) + 0.5) * float(patch_size)
    y_centers = (np.arange(h_p, dtype=np.float32) + 0.5) * float(patch_size)
    yy = y_centers[:, None]
    xx = x_centers[None, :]

    mask_mode = str(mask_type or "gaussian").strip().lower()
    if mask_mode not in {"disk", "gaussian"}:
        raise ValueError(f"Unsupported mask_type: {mask_type!r}")

    sigma_res = None
    denom = None
    if mask_mode == "gaussian":
        if heatmap_sigma_px is not None and float(heatmap_sigma_px) > 0:
            sigma_res = float(heatmap_sigma_px) * float(scale)
        else:
            # Use full radius as sigma so early-training targets are broad
            # enough for the model to match before the radius schedule
            # sharpens them.
            sigma_res = radius_res
        sigma_res = max(1.0, float(sigma_res))
        denom = 2.0 * sigma_res * sigma_res

    masks = np.zeros((kpt_count, h_p, w_p), dtype=np.float32)
    coords = np.zeros((kpt_count, 2), dtype=np.float32)
    coord_counts = np.zeros((kpt_count,), dtype=np.int32)

    for keypoints in kpt_instances:
        if (
            keypoints.ndim != 2
            or keypoints.shape[0] != kpt_count
            or keypoints.shape[1] < 2
        ):
            continue
        has_vis = keypoints.shape[1] >= 3
        for k in range(kpt_count):
            row = keypoints[k]
            x_norm = float(row[0])
            y_norm = float(row[1])
            if not (math.isfinite(x_norm) and math.isfinite(y_norm)):
                continue
            if has_vis:
                v = float(row[2])
            else:
                v = 2.0 if (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0) else 0.0
            if v <= 0:
                continue
            x_res = float(x_norm) * float(resized_w)
            y_res = float(y_norm) * float(resized_h)
            dist2 = (xx - x_res) ** 2 + (yy - y_res) ** 2
            if mask_mode == "gaussian" and denom is not None:
                blob = np.exp(-dist2 / float(denom)).astype(np.float32, copy=False)
            else:
                blob = (dist2 <= radius2).astype(np.float32)
            masks[k] = np.maximum(masks[k], blob)

            if coord_counts[k] == 0:
                coords[k, 0] = x_res
                coords[k, 1] = y_res
                coord_counts[k] = 1
            else:
                coord_counts[k] += 1

    coord_mask = (coord_counts == 1).astype(np.float32)
    return (
        torch.from_numpy(masks),
        torch.from_numpy(coords),
        torch.from_numpy(coord_mask),
    )
