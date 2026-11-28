"""Universal pose dataset loading, pose-aware augmentation, and target generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.negative_frames import (
    discover_negative_frame_indices,
    is_negative_frame_payload,
)
from annolid.annotation.pose_interop.converters import read_pose_dataset
from annolid.annotation.pose_interop.model import PoseDataset
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.datasets.labelme_collection import resolve_image_path
from annolid.utils.annotation_store import load_labelme_json

__all__ = [
    "PoseSample",
    "PoseAugmentConfig",
    "FastPoseTorchDataset",
    "load_pose_samples",
    "split_pose_samples",
    "infer_pose_metadata",
    "letterbox_image_and_keypoints",
    "unletterbox_keypoints",
    "draw_gaussian_2d",
    "build_single_targets",
    "build_multi_targets",
]

# ImageNet mean/std normalization (works cleanly for both scratch and pretrained backbones).
_NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class PoseSample:
    """One labeled frame (or explicit negative background frame) for pose training/eval."""

    image_path: Optional[Path]
    frame_index: int
    keypoints_xyv: np.ndarray  # (N_inst, K, 3) float32 -> (x, y, vis in {0, 1, 2})
    is_negative: bool = False
    source_group: str = "default"
    image_rgb: Optional[np.ndarray] = None  # optional in-memory RGB cache
    instance_names: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PoseAugmentConfig:
    """Pose-aware data augmentation parameters."""

    enabled: bool = True
    rotation_deg: float = 180.0
    scale_range: Tuple[float, float] = (0.82, 1.18)
    translate_frac: float = 0.08
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    brightness_jitter: float = 0.22
    contrast_jitter: float = 0.22
    noise_std: float = 6.0
    blur_prob: float = 0.15
    cutout_prob: float = 0.20


def normalize_rgb_to_chw(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB ``(H, W, 3)`` to float32 normalized ``(3, H, W)``."""
    arr = img_rgb.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - _NORM_MEAN) / _NORM_STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def letterbox_image_and_keypoints(
    img_rgb: np.ndarray,
    kps_xyv: np.ndarray,
    target_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Aspect-preserving resize + pad to ``target_hw``; returns ``(img, kps, (scale, pad_x, pad_y))``."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    oh, ow = int(img_rgb.shape[0]), int(img_rgb.shape[1])
    scale = min(float(tw) / max(1.0, float(ow)), float(th) / max(1.0, float(oh)))
    nw = max(1, int(round(ow * scale)))
    nh = max(1, int(round(oh * scale)))
    pad_x = 0.5 * float(tw - nw)
    pad_y = 0.5 * float(th - nh)

    if nw != ow or nh != oh:
        resized = cv2.resize(
            img_rgb,
            (nw, nh),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
    else:
        resized = img_rgb

    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    x0 = int(round(pad_x))
    y0 = int(round(pad_y))
    x1 = min(tw, x0 + nw)
    y1 = min(th, y0 + nh)
    canvas[y0:y1, x0:x1] = resized[: y1 - y0, : x1 - x0]

    out_kps = kps_xyv.astype(np.float32, copy=True)
    if out_kps.size > 0:
        valid = out_kps[..., 2] > 0
        out_kps[..., 0] = np.where(valid, out_kps[..., 0] * scale + float(x0), 0.0)
        out_kps[..., 1] = np.where(valid, out_kps[..., 1] * scale + float(y0), 0.0)
    return canvas, out_kps, (float(scale), float(x0), float(y0))


def unletterbox_keypoints(
    kps_xy: np.ndarray,
    meta: Tuple[float, float, float],
) -> np.ndarray:
    """Invert ``letterbox_image_and_keypoints`` back to original image pixels."""
    scale, pad_x, pad_y = meta
    out = np.asarray(kps_xy, dtype=np.float32).copy()
    if out.size == 0:
        return out
    inv_s = 1.0 / max(float(scale), 1e-6)
    out[..., 0] = (out[..., 0] - float(pad_x)) * inv_s
    out[..., 1] = (out[..., 1] - float(pad_y)) * inv_s
    return out


def infer_pose_metadata(
    samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    requested_mode: str = "auto",
) -> Tuple[
    str, Tuple[str, ...], Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]
]:
    """Return ``(mode, keypoint_names, edge_indices, sym_pair_indices)``."""
    kp_names = tuple(schema.keypoints)
    kp_to_idx = {name: i for i, name in enumerate(kp_names)}

    edges_idx: List[Tuple[int, int]] = []
    for a, b in schema.base_edges():
        if a in kp_to_idx and b in kp_to_idx and a != b:
            edges_idx.append((kp_to_idx[a], kp_to_idx[b]))

    raw_sym = list(schema.symmetry_pairs or PoseSchema.infer_symmetry_pairs(kp_names))
    sym_idx: List[Tuple[int, int]] = []
    for left_kp, right_kp in raw_sym:
        if left_kp in kp_to_idx and right_kp in kp_to_idx and left_kp != right_kp:
            sym_idx.append((kp_to_idx[left_kp], kp_to_idx[right_kp]))

    mode_norm = str(requested_mode or "auto").strip().lower()
    if mode_norm not in {"single", "multi"}:
        max_inst = max((int(s.keypoints_xyv.shape[0]) for s in samples), default=1)
        mode_norm = "multi" if max_inst > 1 else "single"
    return mode_norm, kp_names, tuple(edges_idx), tuple(sym_idx)


def load_pose_samples(
    source: str | Path | PoseDataset,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    source_format: str = "auto",
    include_negative_frames: bool = True,
) -> Tuple[List[PoseSample], PoseSchema]:
    """Load pose samples (including explicit negative frames) from any Annolid pose source."""
    if isinstance(source, PoseDataset):
        dataset = source
        source_path: Optional[Path] = None
    else:
        source_path = Path(source).expanduser().resolve()
        dataset = read_pose_dataset(
            source_path, source_format=source_format, pose_schema=pose_schema
        )

    if isinstance(pose_schema, PoseSchema):
        schema = pose_schema
    elif pose_schema is not None:
        schema = PoseSchema.load(pose_schema)
    elif source_path is not None:
        found = find_pose_schema_in_dir(source_path, search_parent=True)
        schema = (
            PoseSchema.load(found)
            if found is not None
            else dataset.to_pose_schema(preset="auto")
        )
    else:
        schema = dataset.to_pose_schema(preset="auto")

    kp_names = list(schema.keypoints or dataset.resolved_keypoints())
    kp_to_idx = {name: i for i, name in enumerate(kp_names)}
    num_k = len(kp_names)
    if num_k == 0:
        raise ValueError("Pose dataset has no keypoints.")

    samples: List[PoseSample] = []
    seen_frames: set[int] = set()

    for frame in dataset.frames:
        img_path: Optional[Path] = None
        if frame.source_image_path:
            cand = Path(frame.source_image_path)
            if cand.is_file():
                img_path = cand
        if img_path is None and frame.source_json_path:
            resolved = resolve_image_path(Path(frame.source_json_path))
            if resolved is not None and resolved.is_file():
                img_path = resolved
        if img_path is None and frame.image_path and source_path is not None:
            base = source_path if source_path.is_dir() else source_path.parent
            cand = base / frame.image_path
            if cand.is_file():
                img_path = cand
        if img_path is None:
            continue

        arr = np.zeros((len(frame.instances), num_k, 3), dtype=np.float32)
        inst_names: List[str] = []
        for i_idx, inst in enumerate(frame.instances):
            inst_names.append(str(inst.instance_name or f"instance_{i_idx}"))
            for kp_name, pt in inst.keypoints.items():
                k_i = kp_to_idx.get(kp_name)
                if k_i is None or pt is None or not pt.is_valid:
                    continue
                vis = int(pt.visibility)
                if vis <= int(KeypointVisibility.MISSING):
                    continue
                arr[i_idx, k_i, 0] = float(pt.x)
                arr[i_idx, k_i, 1] = float(pt.y)
                arr[i_idx, k_i, 2] = float(vis)

        group_name = str(frame.video_name or "").strip() or (
            img_path.parent.name if img_path is not None else "default"
        )
        seen_frames.add(int(frame.frame_index))
        samples.append(
            PoseSample(
                image_path=img_path,
                frame_index=int(frame.frame_index),
                keypoints_xyv=arr,
                is_negative=(len(frame.instances) == 0),
                source_group=group_name,
                instance_names=tuple(inst_names),
            )
        )

    # Also include explicit negative frames from LabelMe directories (shapes=[]).
    if include_negative_frames and source_path is not None and source_path.is_dir():
        neg_frames, _conflicts = discover_negative_frame_indices(source_path)
        for json_path in sorted(source_path.glob("*.json")):
            if json_path.name.startswith("pose_schema"):
                continue
            try:
                payload = load_labelme_json(json_path)
            except Exception:
                continue
            if not isinstance(payload, dict) or not is_negative_frame_payload(payload):
                continue
            img_path = resolve_image_path(json_path)
            if img_path is None or not img_path.is_file():
                continue
            # Extract frame number if present; otherwise hash stem deterministically.
            digits = "".join(ch for ch in json_path.stem.split("_")[-1] if ch.isdigit())
            f_idx = int(digits) if digits else len(samples) + 100000
            if f_idx in seen_frames and f_idx not in neg_frames:
                continue
            if any(s.image_path == img_path for s in samples):
                continue
            seen_frames.add(f_idx)
            samples.append(
                PoseSample(
                    image_path=img_path,
                    frame_index=f_idx,
                    keypoints_xyv=np.zeros((0, num_k, 3), dtype=np.float32),
                    is_negative=True,
                    source_group=img_path.parent.name,
                    instance_names=(),
                )
            )

    samples.sort(key=lambda s: (int(s.frame_index), str(s.image_path or "")))
    return samples, schema


def split_pose_samples(
    samples: Sequence[PoseSample],
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[PoseSample], List[PoseSample]]:
    """Split samples into train/val deterministically, grouping by ``source_group`` when possible."""
    items = list(samples)
    if len(items) <= 1:
        return items, list(items)
    val_frac = max(0.05, min(0.5, float(val_fraction)))
    rng = random.Random(int(seed))

    groups: Dict[str, List[PoseSample]] = {}
    for s in items:
        groups.setdefault(str(s.source_group or "default"), []).append(s)

    # Group-level split when >= 3 distinct source groups exist (prevents temporal/session leakage).
    if len(groups) >= 3:
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        n_val_groups = max(1, int(round(len(group_keys) * val_frac)))
        val_keys = set(group_keys[:n_val_groups])
        train_out: List[PoseSample] = []
        val_out: List[PoseSample] = []
        for k in sorted(groups.keys()):
            if k in val_keys:
                val_out.extend(groups[k])
            else:
                train_out.extend(groups[k])
        if train_out and val_out:
            return train_out, val_out

    # Otherwise stratified split across positive vs negative samples.
    pos = [s for s in items if not s.is_negative]
    neg = [s for s in items if s.is_negative]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_val_pos = max(1, int(round(len(pos) * val_frac))) if len(pos) > 1 else 0
    n_val_neg = max(1, int(round(len(neg) * val_frac))) if len(neg) > 1 else 0
    val_out = pos[:n_val_pos] + neg[:n_val_neg]
    train_out = pos[n_val_pos:] + neg[n_val_neg:]
    if not train_out:
        train_out = list(val_out)
    if not val_out:
        val_out = list(train_out[:1])
    return train_out, val_out


def augment_pose_sample(
    img_rgb: np.ndarray,
    kps_xyv: np.ndarray,
    *,
    cfg: PoseAugmentConfig,
    symmetry_pairs: Sequence[Tuple[int, int]],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply pose-aware geometric + photometric augmentations with symmetry-safe flips."""
    img = img_rgb.copy()
    kps = kps_xyv.astype(np.float32, copy=True)
    h, w = int(img.shape[0]), int(img.shape[1])

    # 1. Symmetry-preserving horizontal flip.
    if cfg.hflip_prob > 0.0 and float(rng.random()) < float(cfg.hflip_prob):
        img = np.ascontiguousarray(img[:, ::-1, :])
        if kps.size > 0:
            valid = kps[..., 2] > 0
            kps[..., 0] = np.where(valid, (float(w) - 1.0) - kps[..., 0], 0.0)
            for left_i, right_i in symmetry_pairs:
                if left_i < kps.shape[1] and right_i < kps.shape[1]:
                    tmp = kps[:, left_i, :].copy()
                    kps[:, left_i, :] = kps[:, right_i, :]
                    kps[:, right_i, :] = tmp

    # 2. Symmetry-preserving vertical flip (for top-down arenas).
    if cfg.vflip_prob > 0.0 and float(rng.random()) < float(cfg.vflip_prob):
        img = np.ascontiguousarray(img[::-1, :, :])
        if kps.size > 0:
            valid = kps[..., 2] > 0
            kps[..., 1] = np.where(valid, (float(h) - 1.0) - kps[..., 1], 0.0)
            for left_i, right_i in symmetry_pairs:
                if left_i < kps.shape[1] and right_i < kps.shape[1]:
                    tmp = kps[:, left_i, :].copy()
                    kps[:, left_i, :] = kps[:, right_i, :]
                    kps[:, right_i, :] = tmp

    # 3. Random affine (rotation + scale + translation).
    angle = (
        float(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
        if cfg.rotation_deg > 0
        else 0.0
    )
    scale = float(rng.uniform(cfg.scale_range[0], cfg.scale_range[1]))
    tx = float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)) * float(w)
    ty = float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)) * float(h)

    mat = cv2.getRotationMatrix2D((0.5 * w, 0.5 * h), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    img = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if kps.size > 0:
        valid = kps[..., 2] > 0
        nx = mat[0, 0] * kps[..., 0] + mat[0, 1] * kps[..., 1] + mat[0, 2]
        ny = mat[1, 0] * kps[..., 0] + mat[1, 1] * kps[..., 1] + mat[1, 2]
        in_bounds = (
            (nx >= 0.0) & (nx <= float(w - 1)) & (ny >= 0.0) & (ny <= float(h - 1))
        )
        keep = valid & in_bounds
        kps[..., 0] = np.where(keep, nx, 0.0)
        kps[..., 1] = np.where(keep, ny, 0.0)
        kps[..., 2] = np.where(keep, kps[..., 2], 0.0)

    # 4. Photometric jitter (brightness, contrast, noise, mild blur, random cutout).
    if cfg.brightness_jitter > 0.0 or cfg.contrast_jitter > 0.0:
        alpha = float(rng.uniform(1.0 - cfg.contrast_jitter, 1.0 + cfg.contrast_jitter))
        beta = float(rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter) * 255.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )

    if cfg.noise_std > 0.0 and float(rng.random()) < 0.5:
        noise = rng.normal(0.0, float(cfg.noise_std), size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    if cfg.blur_prob > 0.0 and float(rng.random()) < float(cfg.blur_prob):
        img = cv2.GaussianBlur(img, (3, 3), 0.75)

    if cfg.cutout_prob > 0.0 and float(rng.random()) < float(cfg.cutout_prob):
        cw = int(rng.integers(max(8, w // 14), max(12, w // 6)))
        ch = int(rng.integers(max(8, h // 14), max(12, h // 6)))
        cx = int(rng.integers(0, max(1, w - cw)))
        cy = int(rng.integers(0, max(1, h - ch)))
        fill_val = int(rng.integers(40, 200))
        img[cy : cy + ch, cx : cx + cw] = fill_val

    return img, kps


def draw_gaussian_2d(
    heatmap: np.ndarray,
    cx: float,
    cy: float,
    sigma: float,
) -> None:
    """In-place max-blend a 2D Gaussian peak centered at integer ``(int(cx), int(cy))``."""
    h, w = int(heatmap.shape[0]), int(heatmap.shape[1])
    ix = int(round(cx))
    iy = int(round(cy))
    if ix < 0 or ix >= w or iy < 0 or iy >= h:
        return
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    x0 = max(0, ix - radius)
    x1 = min(w - 1, ix + radius)
    y0 = max(0, iy - radius)
    y1 = min(h - 1, iy + radius)
    if x1 < x0 or y1 < y0:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float32) - float(ix)
    ys = np.arange(y0, y1 + 1, dtype=np.float32) - float(iy)
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * float(sigma) ** 2))
    patch = heatmap[y0 : y1 + 1, x0 : x1 + 1]
    np.maximum(patch, g, out=patch)


def build_single_targets(
    kps_xyv: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    stride: int,
    num_keypoints: int,
    sigma_hm: float = 1.8,
    sigma_simcc: float = 3.0,
) -> Dict[str, torch.Tensor]:
    """Build single-animal supervision tensors (handles negative frames cleanly)."""
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    h4 = h_in // int(stride)
    w4 = w_in // int(stride)
    k = int(num_keypoints)

    hm = np.zeros((k, h4, w4), dtype=np.float32)
    simcc_x = np.zeros((k, w_in), dtype=np.float32)
    simcc_y = np.zeros((k, h_in), dtype=np.float32)
    coords = np.zeros((k, 2), dtype=np.float32)
    valid = np.zeros((k,), dtype=np.float32)

    if kps_xyv.shape[0] > 0:
        # Select instance with most valid keypoints if multiple exist.
        best_i = int(np.argmax((kps_xyv[:, :, 2] > 0).sum(axis=1)))
        inst = kps_xyv[best_i]
        xs_grid = np.arange(w_in, dtype=np.float32) + 0.5
        ys_grid = np.arange(h_in, dtype=np.float32) + 0.5
        inv_2s2 = 1.0 / (2.0 * float(sigma_simcc) ** 2)

        for ki in range(k):
            if inst[ki, 2] <= 0:
                continue
            x, y = float(inst[ki, 0]), float(inst[ki, 1])
            if not (0.0 <= x < float(w_in) and 0.0 <= y < float(h_in)):
                continue
            valid[ki] = 1.0
            coords[ki, 0] = x
            coords[ki, 1] = y
            gx = x / float(stride) - 0.5
            gy = y / float(stride) - 0.5
            draw_gaussian_2d(hm[ki], gx, gy, sigma_hm)

            gx_1d = np.exp(-((xs_grid - x) ** 2) * inv_2s2)
            gy_1d = np.exp(-((ys_grid - y) ** 2) * inv_2s2)
            simcc_x[ki] = gx_1d / max(float(gx_1d.sum()), 1e-8)
            simcc_y[ki] = gy_1d / max(float(gy_1d.sum()), 1e-8)

    return {
        "hm": torch.from_numpy(hm),
        "simcc_x": torch.from_numpy(simcc_x),
        "simcc_y": torch.from_numpy(simcc_y),
        "coords": torch.from_numpy(coords),
        "valid": torch.from_numpy(valid),
    }


def build_multi_targets(
    kps_xyv: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    stride: int,
    num_keypoints: int,
    sigma_center: float = 2.2,
    sigma_kp: float = 1.5,
) -> Dict[str, torch.Tensor]:
    """Build single-stage multi-animal CenterPose + Local Heatmap Snap targets."""
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    h4 = h_in // int(stride)
    w4 = w_in // int(stride)
    k = int(num_keypoints)

    center_hm = np.zeros((1, h4, w4), dtype=np.float32)
    center_offsets = np.zeros((2 * k, h4, w4), dtype=np.float32)
    center_mask = np.zeros((1, h4, w4), dtype=np.float32)
    center_kp_valid = np.zeros((k, h4, w4), dtype=np.float32)
    kp_hm = np.zeros((k, h4, w4), dtype=np.float32)
    kp_offsets = np.zeros((2 * k, h4, w4), dtype=np.float32)
    kp_off_mask = np.zeros((k, h4, w4), dtype=np.float32)

    # Track nearest-center distance per pixel so overlapping 3x3 patches stay assigned to closest animal.
    center_owner_dist = np.full((h4, w4), float("inf"), dtype=np.float32)

    for inst_i in range(int(kps_xyv.shape[0])):
        inst = kps_xyv[inst_i]
        valid_pts = [
            (ki, float(inst[ki, 0]), float(inst[ki, 1]))
            for ki in range(k)
            if inst[ki, 2] > 0
            and 0.0 <= float(inst[ki, 0]) < float(w_in)
            and 0.0 <= float(inst[ki, 1]) < float(h_in)
        ]
        if not valid_pts:
            continue

        # Robust instance center = midpoint of valid keypoints' bounding box (centered on torso).
        xs = [p[1] for p in valid_pts]
        ys = [p[2] for p in valid_pts]
        cx_px = 0.5 * (min(xs) + max(xs))
        cy_px = 0.5 * (min(ys) + max(ys))
        cx_g = cx_px / float(stride) - 0.5
        cy_g = cy_px / float(stride) - 0.5
        cxi = max(0, min(w4 - 1, int(round(cx_g))))
        cyi = max(0, min(h4 - 1, int(round(cy_g))))
        draw_gaussian_2d(center_hm[0], float(cxi), float(cyi), sigma_center)

        # Supervise a 3x3 neighborhood around (cxi, cyi) for strong center-offset robustness.
        for dy in (-1, 0, 1):
            ny = cyi + dy
            if ny < 0 or ny >= h4:
                continue
            for dx in (-1, 0, 1):
                nx = cxi + dx
                if nx < 0 or nx >= w4:
                    continue
                d_own = math.hypot(nx - cx_g, ny - cy_g)
                if d_own >= float(center_owner_dist[ny, nx]):
                    continue
                center_owner_dist[ny, nx] = float(d_own)
                center_mask[0, ny, nx] = 1.0
                center_kp_valid[:, ny, nx] = 0.0
                for ki, px, py in valid_pts:
                    kp_gx = px / float(stride) - 0.5
                    kp_gy = py / float(stride) - 0.5
                    center_offsets[2 * ki, ny, nx] = kp_gx - float(nx)
                    center_offsets[2 * ki + 1, ny, nx] = kp_gy - float(ny)
                    center_kp_valid[ki, ny, nx] = 1.0

        # Local keypoint heatmaps + sub-pixel offsets.
        for ki, px, py in valid_pts:
            kp_gx = px / float(stride) - 0.5
            kp_gy = py / float(stride) - 0.5
            kxi = max(0, min(w4 - 1, int(round(kp_gx))))
            kyi = max(0, min(h4 - 1, int(round(kp_gy))))
            draw_gaussian_2d(kp_hm[ki], float(kxi), float(kyi), sigma_kp)
            kp_offsets[2 * ki, kyi, kxi] = float(
                np.clip(kp_gx - float(kxi), -0.75, 0.75)
            )
            kp_offsets[2 * ki + 1, kyi, kxi] = float(
                np.clip(kp_gy - float(kyi), -0.75, 0.75)
            )
            kp_off_mask[ki, kyi, kxi] = 1.0

    return {
        "center_hm": torch.from_numpy(center_hm),
        "center_offsets": torch.from_numpy(center_offsets),
        "center_mask": torch.from_numpy(center_mask),
        "center_kp_valid": torch.from_numpy(center_kp_valid),
        "kp_hm": torch.from_numpy(kp_hm),
        "kp_offsets": torch.from_numpy(kp_offsets),
        "kp_off_mask": torch.from_numpy(kp_off_mask),
    }


class FastPoseTorchDataset(Dataset):
    """PyTorch Dataset returning normalized images + FastPose targets."""

    def __init__(
        self,
        samples: Sequence[PoseSample],
        *,
        mode: str,
        num_keypoints: int,
        input_hw: Tuple[int, int] = (256, 256),
        stride: int = 4,
        symmetry_pairs: Sequence[Tuple[int, int]] = (),
        augment: Optional[PoseAugmentConfig] = None,
        cache_images: bool = True,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.mode = str(mode).strip().lower()
        self.num_keypoints = int(num_keypoints)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.stride = int(stride)
        self.symmetry_pairs = tuple((int(a), int(b)) for a, b in symmetry_pairs)
        self.augment = augment
        self.cache_images = bool(cache_images)
        self._img_cache: Dict[int, np.ndarray] = {}
        self._base_seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_rgb(self, index: int) -> np.ndarray:
        sample = self.samples[index]
        if sample.image_rgb is not None:
            return sample.image_rgb
        if self.cache_images and index in self._img_cache:
            return self._img_cache[index]
        if sample.image_path is None:
            raise ValueError(f"Sample {index} has neither image_rgb nor image_path.")
        bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.cache_images and len(self._img_cache) < 2048:
            self._img_cache[index] = rgb
        return rgb

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        rgb = self._read_rgb(index)
        img_lb, kps_lb, _meta = letterbox_image_and_keypoints(
            rgb, sample.keypoints_xyv, self.input_hw
        )

        if self.augment is not None and self.augment.enabled:
            h_seed = int.from_bytes(
                hashlib.blake2b(
                    f"{self._base_seed}:{self._epoch}:{index}".encode(), digest_size=8
                ).digest(),
                "little",
            )
            rng = np.random.default_rng(h_seed)
            img_lb, kps_lb = augment_pose_sample(
                img_lb,
                kps_lb,
                cfg=self.augment,
                symmetry_pairs=self.symmetry_pairs,
                rng=rng,
            )

        x_tensor = torch.from_numpy(normalize_rgb_to_chw(img_lb))
        if self.mode == "single":
            targets = build_single_targets(
                kps_lb,
                input_hw=self.input_hw,
                stride=self.stride,
                num_keypoints=self.num_keypoints,
            )
        else:
            targets = build_multi_targets(
                kps_lb,
                input_hw=self.input_hw,
                stride=self.stride,
                num_keypoints=self.num_keypoints,
            )
        return {
            "image": x_tensor,
            "targets": targets,
            "frame_index": sample.frame_index,
        }
