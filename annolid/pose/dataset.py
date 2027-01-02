"""Universal pose dataset loading, pose-aware augmentation, and target generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.datasets.labelme_collection import resolve_image_path
from annolid.utils.annotation_store import load_labelme_json
from annolid.utils.numerics import (
    IMAGENET_MEAN_F32 as _NORM_MEAN,
    IMAGENET_STD_F32 as _NORM_STD,
)

__all__ = [
    "PoseSample",
    "PoseAugmentConfig",
    "FastPoseTorchDataset",
    "VALID_PREPROCESS_MODES",
    "preprocess_rgb_for_fastpose",
    "normalize_rgb_to_chw",
    "letterbox_and_normalize_batch_rgb",
    "load_pose_samples",
    "load_video_pose_samples",
    "split_pose_samples",
    "split_pose_samples_temporal",
    "recommend_input_size",
    "infer_pose_metadata",
    "letterbox_image_and_keypoints",
    "unletterbox_keypoints",
    "draw_gaussian_2d",
    "build_single_targets",
    "build_multi_targets",
]

VALID_PREPROCESS_MODES: Tuple[str, ...] = ("standard", "clahe", "clahe_blend")

_NORM_LUT = np.stack(
    [
        (np.arange(256, dtype=np.float32) * (1.0 / 255.0) - _NORM_MEAN[c])
        / _NORM_STD[c]
        for c in range(3)
    ],
    axis=0,
)  # (3, 256) float32 lookup table for fused uint8 -> normalized float32 CHW
_NORM_LUT.flags.writeable = False
_PAD_NORM = _NORM_LUT[:, 114].reshape(3, 1, 1)
_PAD_NORM.flags.writeable = False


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
    defined_mask: Optional[np.ndarray] = (
        None  # optional (K,) float32 in {0, 1}; 0 = undefined in source dataset
    )


@dataclass(frozen=True)
class PoseAugmentConfig:
    """Pose-aware data augmentation parameters."""

    enabled: bool = True
    auto_orient: bool = True  # adapt rotation/vflip to training orientation spread
    rotation_deg: float = 180.0
    scale_range: Tuple[float, float] = (0.82, 1.18)
    translate_frac: float = 0.08
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    brightness_jitter: float = 0.22
    contrast_jitter: float = 0.22
    gamma_jitter: float = 0.25
    noise_std: float = 6.0
    blur_prob: float = 0.15
    cutout_prob: float = 0.20
    anisotropic_scale_jitter: float = 0.0
    local_contrast_prob: float = 0.0
    # FastPose v3 figure-ground polarity & bright-coat IR washout invariance (zero inference cost):
    polarity_invert_prob: float = 0.0
    bg_washout_prob: float = 0.0


def adapt_augment_config_for_samples(
    train_samples: Sequence[PoseSample],
    cfg: PoseAugmentConfig,
    *,
    symmetry_pairs: Sequence[Tuple[int, int]] = (),
) -> PoseAugmentConfig:
    """Adapt rotation/flip/shift augmentation strictly from training-split orientation spread.

    Top-down free-roaming arenas (360-deg headings, low circular resultant ``R``) keep full
    ``+-180`` deg rotation + flips. Directional / tethered / side-view setups (``R >= 0.65``)
    automatically disable impossible upside-down flips and strengthen translation jitter so the
    model generalizes cleanly across spatial shifts without wasting capacity on inverted poses.
    """
    if not cfg.enabled or not cfg.auto_orient or not train_samples:
        return cfg
    angles: List[float] = []
    for s in train_samples:
        kps = s.keypoints_xyv
        if kps.ndim != 3 or kps.shape[0] == 0 or kps.shape[1] < 2:
            continue
        for i in range(kps.shape[0]):
            valid_idx = np.nonzero(kps[i, :, 2] > 0)[0]
            if valid_idx.size < 2:
                continue
            p0 = kps[i, int(valid_idx[0]), :2]
            p1 = kps[i, int(valid_idx[-1]), :2]
            dx = float(p0[0] - p1[0])
            dy = float(p0[1] - p1[1])
            if math.hypot(dx, dy) > 4.0:
                angles.append(math.atan2(dy, dx))
    if len(angles) < 8:
        return cfg

    ang = np.asarray(angles, dtype=np.float64)
    r_len = float(math.hypot(float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang)))))
    if r_len < 0.65:
        return cfg

    # Strongly directional / tethered setup (e.g. side-view fly): preserve gravity axis!
    circ_std_deg = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(r_len, 1e-6)))))
    rot_deg = min(40.0, max(18.0, 2.5 * circ_std_deg))
    return PoseAugmentConfig(
        enabled=cfg.enabled,
        auto_orient=cfg.auto_orient,
        rotation_deg=min(float(cfg.rotation_deg), rot_deg),
        scale_range=(
            max(0.85, float(cfg.scale_range[0])),
            min(1.15, float(cfg.scale_range[1])),
        ),
        translate_frac=max(float(cfg.translate_frac), 0.15),
        hflip_prob=float(cfg.hflip_prob) if symmetry_pairs else 0.0,
        vflip_prob=0.0,
        brightness_jitter=cfg.brightness_jitter,
        contrast_jitter=cfg.contrast_jitter,
        gamma_jitter=cfg.gamma_jitter,
        noise_std=cfg.noise_std,
        blur_prob=cfg.blur_prob,
        cutout_prob=min(float(cfg.cutout_prob), 0.12),
        anisotropic_scale_jitter=cfg.anisotropic_scale_jitter,
        local_contrast_prob=cfg.local_contrast_prob,
        polarity_invert_prob=getattr(cfg, "polarity_invert_prob", 0.0),
        bg_washout_prob=getattr(cfg, "bg_washout_prob", 0.0),
    )


def preprocess_rgb_for_fastpose(
    img_rgb: np.ndarray,
    *,
    mode: str = "standard",
) -> np.ndarray:
    """Apply optional config-persisted contrast-adaptive preprocessing to uint8 RGB.

    - ``"standard"``: identity (default, backward compatible with all legacy models).
    - ``"clahe"``: local contrast-limited adaptive histogram equalization on luminance
      (direct grayscale fast-path for monochrome IR cameras, Lab L-channel for color).
    - ``"clahe_blend"``: 50/50 blend of original RGB and CLAHE luminance enhancement,
      preserving global coat albedo (black vs. white) while sharpening low-contrast
      anatomical contours on bright coats against bright arena bedding.
    """
    norm_mode = str(mode or "standard").strip().lower()
    if norm_mode == "standard":
        return img_rgb
    if norm_mode not in VALID_PREPROCESS_MODES:
        raise ValueError(
            f"Unsupported preprocess_mode={mode!r}; expected one of {VALID_PREPROCESS_MODES}."
        )
    if img_rgb.ndim != 3 or img_rgb.shape[2] < 3:
        return img_rgb

    img_u8 = (
        img_rgb
        if img_rgb.dtype == np.uint8
        else np.clip(img_rgb, 0, 255).astype(np.uint8)
    )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Fast path for monochrome IR arenas stored as 3-channel RGB (R == G == B).
    if np.array_equal(img_u8[:, :, 0], img_u8[:, :, 1]) and np.array_equal(
        img_u8[:, :, 1], img_u8[:, :, 2]
    ):
        eq_l = clahe.apply(img_u8[:, :, 0])
        if norm_mode == "clahe_blend":
            eq_l = (
                (img_u8[:, :, 0].astype(np.uint16) + eq_l.astype(np.uint16)) >> 1
            ).astype(np.uint8)
        return np.repeat(eq_l[:, :, None], 3, axis=2)

    lab = cv2.cvtColor(img_u8[:, :, :3], cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    eq_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if norm_mode == "clahe_blend":
        return (
            (img_u8[:, :, :3].astype(np.uint16) + eq_rgb.astype(np.uint16)) >> 1
        ).astype(np.uint8)
    return eq_rgb


def normalize_rgb_to_chw(
    img_rgb: np.ndarray,
    *,
    preprocess_mode: str = "standard",
) -> np.ndarray:
    """Convert uint8 RGB ``(H, W, 3)`` to float32 normalized ``(3, H, W)``."""
    proc = (
        preprocess_rgb_for_fastpose(img_rgb, mode=preprocess_mode)
        if preprocess_mode != "standard"
        else img_rgb
    )
    if proc.dtype == np.uint8 and proc.ndim == 3 and proc.shape[2] == 3:
        h, w = int(proc.shape[0]), int(proc.shape[1])
        out = np.empty((3, h, w), dtype=np.float32)
        out[0] = _NORM_LUT[0][proc[:, :, 0]]
        out[1] = _NORM_LUT[1][proc[:, :, 1]]
        out[2] = _NORM_LUT[2][proc[:, :, 2]]
        return out
    arr = proc.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - _NORM_MEAN) / _NORM_STD
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


def letterbox_and_normalize_batch_rgb(
    images_rgb: Sequence[np.ndarray],
    target_hw: Tuple[int, int],
    *,
    preprocess_mode: str = "standard",
    fast_mipmap: bool = True,
) -> Tuple[np.ndarray, List[Tuple[float, float, float]]]:
    """Fused aspect-preserving anti-aliased letterbox + ImageNet CHW normalization.

    For downscaling ratios >= 2x with ``fast_mipmap=True``, applies SIMD 5-tap Gaussian
    ``cv2.pyrDown`` halving stages followed by ``cv2.INTER_LINEAR`` and a precomputed
    ``(3, 256)`` float32 LUT scatter directly into a pre-padded ``(B, 3, H, W)`` buffer
    (~8x faster than ``INTER_AREA`` + float32 normalize while preserving anti-aliasing).
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    n = len(images_rgb)
    out = np.empty((n, 3, th, tw), dtype=np.float32)
    metas: List[Tuple[float, float, float]] = []
    norm_mode = str(preprocess_mode or "standard").strip().lower()

    for idx, img_rgb in enumerate(images_rgb):
        if img_rgb.ndim == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.ndim == 3 and img_rgb.shape[2] == 4:
            img_rgb = img_rgb[:, :, :3]
        oh, ow = int(img_rgb.shape[0]), int(img_rgb.shape[1])
        scale = min(float(tw) / max(1.0, float(ow)), float(th) / max(1.0, float(oh)))
        nw = max(1, int(round(ow * scale)))
        nh = max(1, int(round(oh * scale)))
        x0 = max(0, int(round(0.5 * float(tw - nw))))
        y0 = max(0, int(round(0.5 * float(th - nh))))
        x1 = min(tw, x0 + nw)
        y1 = min(th, y0 + nh)
        eff_h = y1 - y0
        eff_w = x1 - x0

        if norm_mode == "standard":
            if y0 > 0:
                out[idx, :, :y0, :] = _PAD_NORM
            if y1 < th:
                out[idx, :, y1:, :] = _PAD_NORM
            if x0 > 0:
                out[idx, :, y0:y1, :x0] = _PAD_NORM
            if x1 < tw:
                out[idx, :, y0:y1, x1:] = _PAD_NORM

        if nw != ow or nh != oh:
            if fast_mipmap and scale < 1.0:
                cur = img_rgb
                while cur.shape[1] >= nw * 2 and cur.shape[0] >= nh * 2:
                    cur = cv2.pyrDown(cur)
                resized = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_LINEAR)
            else:
                resized = cv2.resize(
                    img_rgb,
                    (nw, nh),
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
                )
        else:
            resized = img_rgb

        if norm_mode != "standard":
            # Apply contrast equalization on full padded canvas for parity with legacy path.
            canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
            canvas[y0:y1, x0:x1] = resized[:eff_h, :eff_w]
            out[idx] = normalize_rgb_to_chw(canvas, preprocess_mode=norm_mode)
        elif resized.dtype == np.uint8 and resized.ndim == 3 and resized.shape[2] == 3:
            patch = resized[:eff_h, :eff_w]
            out[idx, 0, y0:y1, x0:x1] = _NORM_LUT[0][patch[:, :, 0]]
            out[idx, 1, y0:y1, x0:x1] = _NORM_LUT[1][patch[:, :, 1]]
            out[idx, 2, y0:y1, x0:x1] = _NORM_LUT[2][patch[:, :, 2]]
        else:
            patch = resized[:eff_h, :eff_w]
            arr = (patch.astype(np.float32) * (1.0 / 255.0) - _NORM_MEAN) / _NORM_STD
            out[idx, :, y0:y1, x0:x1] = np.transpose(arr, (2, 0, 1))
        metas.append((float(scale), float(x0), float(y0)))
    return out, metas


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

    # Also include explicit negative frames from LabelMe directories (shapes=[]),
    # covering both nested directories and NDJSON AnnotationStore records.
    if include_negative_frames and source_path is not None and source_path.is_dir():
        from annolid.datasets.labelme_collection import is_non_labelme_json
        from annolid.utils.annotation_store import iter_dual_source_frame_records

        neg_frames, _conflicts = discover_negative_frame_indices(source_path)
        seen_image_paths: set[Path] = {
            s.image_path.resolve() for s in samples if s.image_path is not None
        }
        for json_path, dual_fnum, payload, _stat_path in iter_dual_source_frame_records(
            source_path,
            recursive=True,
            exclude_json=lambda p: _is_auxiliary_json_name(p.name)
            or is_non_labelme_json(p),
            canonical_store_only=False,
        ):
            if (
                not isinstance(payload, dict)
                or not isinstance(payload.get("shapes"), list)
                or not is_negative_frame_payload(payload)
            ):
                continue
            img_path = resolve_image_path(json_path, payload=payload)
            if img_path is None or not img_path.is_file():
                continue
            resolved_img = img_path.resolve()
            if resolved_img in seen_image_paths:
                continue
            if dual_fnum is not None:
                f_idx = int(dual_fnum)
            else:
                digits = "".join(
                    ch for ch in json_path.stem.split("_")[-1] if ch.isdigit()
                )
                f_idx = int(digits) if digits else len(samples) + 100000
            if f_idx in seen_frames and f_idx not in neg_frames:
                continue
            seen_frames.add(f_idx)
            seen_image_paths.add(resolved_img)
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
    from annolid.datasets._utils import balanced_group_split_keys

    items = list(samples)
    if len(items) <= 1:
        return items, list(items)
    val_frac = max(0.05, min(0.5, float(val_fraction)))
    rng = random.Random(int(seed))

    groups: Dict[str, List[PoseSample]] = {}
    for s in items:
        groups.setdefault(str(s.source_group or "default"), []).append(s)

    # Group-level split whenever >= 2 distinct source groups exist (prevents video/session leakage).
    if len(groups) >= 2:
        train_keys, val_keys, _test_keys = balanced_group_split_keys(
            {k: len(v) for k, v in groups.items()},
            val_size=val_frac,
            test_size=0.0,
            seed=int(seed),
        )
        val_set = set(val_keys)
        train_out: List[PoseSample] = []
        val_out: List[PoseSample] = []
        for k in sorted(groups.keys()):
            if k in val_set:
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


def recommend_input_size(
    image_hw: Tuple[int, int],
    *,
    target_long_side: int = 256,
    min_side: int = 128,
    max_side: int = 512,
    divisor: int = 16,
) -> Tuple[int, int]:
    """Recommend aspect-ratio-preserving ``(H, W)`` input dimensions divisible by ``divisor``."""
    h_orig, w_orig = max(1, int(image_hw[0])), max(1, int(image_hw[1]))
    long_orig = max(h_orig, w_orig)
    eff_long = min(
        int(max_side), max(int(min_side), min(long_orig, int(target_long_side)))
    )
    eff_long = max(int(divisor), int(round(eff_long / float(divisor))) * int(divisor))
    scale = float(eff_long) / float(long_orig)
    h_scaled = int(math.ceil((h_orig * scale) / float(divisor))) * int(divisor)
    w_scaled = int(math.ceil((w_orig * scale) / float(divisor))) * int(divisor)
    h_out = max(int(min_side), min(int(max_side), h_scaled))
    w_out = max(int(min_side), min(int(max_side), w_scaled))
    # Keep multiple of divisor after clamping.
    h_out = max(int(divisor), (h_out // int(divisor)) * int(divisor))
    w_out = max(int(divisor), (w_out // int(divisor)) * int(divisor))
    return int(h_out), int(w_out)


def split_pose_samples_temporal(
    samples: Sequence[PoseSample],
    *,
    val_fraction: float = 0.25,
    gap_fraction: float = 0.05,
) -> Tuple[List[PoseSample], List[PoseSample]]:
    """Leak-free contiguous temporal split: past frames -> train, buffer gap dropped, future -> val."""
    ordered = sorted(
        samples, key=lambda s: (int(s.frame_index), str(s.image_path or ""))
    )
    n = len(ordered)
    if n <= 1:
        return list(ordered), list(ordered)
    val_frac = max(0.05, min(0.5, float(val_fraction)))
    gap_frac = max(0.0, min(0.2, float(gap_fraction)))
    n_val = max(1, int(round(n * val_frac)))
    n_gap = int(round(n * gap_frac))
    n_train = max(1, n - n_val - n_gap)
    if n_train + n_val > n:
        n_gap = 0
        n_train = max(1, n - n_val)
    train_out = ordered[:n_train]
    val_out = ordered[n - n_val :]
    return train_out, val_out


_FRAME_NUM_RE = re.compile(r"(\d+)$")


def _extract_frame_index_from_record(rec: Mapping[str, Any], fallback: int) -> int:
    for key in ("frame", "frame_index", "frame_number"):
        val = rec.get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    img_path = str(rec.get("imagePath") or "")
    stem = Path(img_path).stem if img_path else ""
    m = _FRAME_NUM_RE.search(stem)
    if m:
        return int(m.group(1))
    return int(fallback)


def _load_tracking_centroids(
    tracking_csv: Optional[str | Path],
) -> Dict[int, Dict[str, Tuple[float, float]]]:
    """Read ``{frame_index: {instance_name: (cx, cy)}}`` from an Annolid tracking CSV."""
    if tracking_csv is None:
        return {}
    path = Path(tracking_csv).expanduser().resolve()
    if not path.is_file():
        return {}
    out: Dict[int, Dict[str, Tuple[float, float]]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                f_idx = int(float(row.get("frame_number") or row.get("frame") or -1))
                cx = float(row.get("cx") or "nan")
                cy = float(row.get("cy") or "nan")
            except (TypeError, ValueError):
                continue
            if f_idx < 0 or not (math.isfinite(cx) and math.isfinite(cy)):
                continue
            name = str(row.get("instance_name") or "mouse").strip() or "mouse"
            out.setdefault(f_idx, {})[name] = (cx, cy)
    return out


def _polygon_to_mask(
    points: Sequence[Sequence[float]], hw: Tuple[int, int]
) -> Optional[np.ndarray]:
    if not points or len(points) < 3:
        return None
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return None
    poly = np.round(pts[:, :2]).astype(np.int32)
    mask = np.zeros((int(hw[0]), int(hw[1])), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    if int(np.count_nonzero(mask)) < 4:
        return None
    return mask.astype(np.float32)


def _resolve_silhouette_headings(
    frame_indices: Sequence[int],
    major_axes: Sequence[np.ndarray],
    elongations: Sequence[float],
    taper_scores: Sequence[float],
    centroids_by_frame: Mapping[int, Tuple[float, float]],
    *,
    vel_window: int = 4,
    min_speed_px: float = 0.8,
) -> List[np.ndarray]:
    """Globally disambiguate 180-deg PCA axis sign via 2-state Viterbi DP (velocity + taper + continuity)."""
    n = len(frame_indices)
    if n == 0:
        return []

    all_sorted_frames = sorted(centroids_by_frame.keys())
    frame_pos = {f: i for i, f in enumerate(all_sorted_frames)}

    emissions = np.zeros((n, 2), dtype=np.float64)  # state 0 -> +u, state 1 -> -u
    for i, f_idx in enumerate(frame_indices):
        u = major_axes[i]
        # Compute local smoothed locomotion velocity from full centroid timeline.
        vel_term = 0.0
        pos = frame_pos.get(int(f_idx))
        if pos is not None:
            p0 = max(0, pos - int(vel_window))
            p1 = min(len(all_sorted_frames) - 1, pos + int(vel_window))
            if p1 > p0:
                f0, f1 = all_sorted_frames[p0], all_sorted_frames[p1]
                dt = max(1, f1 - f0)
                if dt <= 4 * int(vel_window):
                    c0 = centroids_by_frame[f0]
                    c1 = centroids_by_frame[f1]
                    vx = (c1[0] - c0[0]) / float(dt)
                    vy = (c1[1] - c0[1]) / float(dt)
                    spd = math.hypot(vx, vy)
                    if spd >= float(min_speed_px):
                        v_u = np.array([vx / spd, vy / spd], dtype=np.float64)
                        vel_term = 4.5 * min(spd / 2.0, 2.5) * float(np.dot(u, v_u))
        taper_term = 0.35 * float(taper_scores[i])
        score_pos = vel_term + taper_term
        emissions[i, 0] = score_pos
        emissions[i, 1] = -score_pos

    dp = np.zeros((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int64)
    dp[0] = emissions[0]
    signs = (1.0, -1.0)

    for i in range(1, n):
        df = max(1, int(frame_indices[i]) - int(frame_indices[i - 1]))
        decay = math.exp(-float(df - 1) / 30.0)
        w_trans = 2.2 * min(float(elongations[i - 1]), float(elongations[i])) * decay
        dot_u = float(np.dot(major_axes[i - 1], major_axes[i]))
        for cur in (0, 1):
            s_cur = signs[cur]
            best_val = -1e18
            best_prev = 0
            for prev in (0, 1):
                s_prev = signs[prev]
                val = (
                    dp[i - 1, prev]
                    + w_trans * (s_prev * s_cur * dot_u)
                    + emissions[i, cur]
                )
                if val > best_val:
                    best_val = val
                    best_prev = prev
            dp[i, cur] = best_val
            back[i, cur] = best_prev

    states = [0] * n
    states[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    return [major_axes[i] * signs[states[i]] for i in range(n)]


def _parse_point_shapes_record(
    rec: Mapping[str, Any],
    *,
    known_kp_names: Optional[Sequence[str]] = None,
) -> Tuple[List[PoseInstance], List[str]]:
    """Parse point shapes from one LabelMe record into multi- or single-animal ``PoseInstance``s."""
    shapes = rec.get("shapes") or []
    grouped: Dict[Tuple[Optional[int], str], Dict[str, PosePoint]] = {}
    discovered_kps: List[str] = []
    discovered_set: set[str] = set()

    # Detect common instance prefixes across point labels (e.g. resident_nose, intruder_nose).
    point_shapes = [
        s
        for s in shapes
        if isinstance(s, Mapping)
        and str(s.get("shape_type") or "").strip().lower() == "point"
        and s.get("points")
    ]
    if not point_shapes:
        return [], []

    from annolid.annotation.keypoint_visibility import visibility_from_labelme_shape

    known_set = set(known_kp_names or ())
    anatomical_prefixes = frozenset(
        {
            "left",
            "right",
            "top",
            "bottom",
            "front",
            "back",
            "upper",
            "lower",
            "fore",
            "hind",
            "mid",
            "tail",
            "head",
            "body",
            "ear",
            "eye",
            "hip",
            "paw",
            "foot",
            "leg",
            "wing",
            "fin",
        }
    )

    # Check whether labels carry true instance prefixes (e.g. "resident_nose" / "intruder_nose")
    # without shattering underscored anatomical names like "left_ear" / "right_hip" / "tail_base".
    prefix_suffixes: Dict[str, set[str]] = {}
    for s in point_shapes:
        lbl = str(s.get("label") or "").strip()
        if "_" not in lbl or (known_set and lbl in known_set):
            continue
        pref, suf = lbl.split("_", 1)
        if not pref or not suf or pref.lower() in anatomical_prefixes:
            continue
        if known_set and suf not in known_set:
            continue
        prefix_suffixes.setdefault(pref, set()).add(suf)

    suffix_to_prefixes: Dict[str, int] = {}
    for _pref, sufs in prefix_suffixes.items():
        for suf in sufs:
            suffix_to_prefixes[suf] = suffix_to_prefixes.get(suf, 0) + 1
    shared_suffixes = {suf for suf, cnt in suffix_to_prefixes.items() if cnt >= 2}
    has_prefix_groups = (len(prefix_suffixes) >= 2 and bool(shared_suffixes)) or (
        bool(known_set)
        and bool(prefix_suffixes)
        and any(suf in known_set for sufs in prefix_suffixes.values() for suf in sufs)
    )

    for s in point_shapes:
        lbl = str(s.get("label") or "").strip()
        pts = s.get("points") or []
        if not lbl or not pts:
            continue
        pt0 = pts[0]
        if len(pt0) < 2:
            continue
        x, y = float(pt0[0]), float(pt0[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        gid = s.get("group_id")
        if (
            has_prefix_groups
            and "_" in lbl
            and not (known_set and lbl in known_set)
            and lbl.split("_", 1)[0] in prefix_suffixes
        ):
            pref, kp_name = lbl.split("_", 1)
            inst_key = (gid if gid is not None else None, pref)
        else:
            inst_key = (gid if gid is not None else 0, f"instance_{gid or 0}")
            kp_name = lbl
        if known_set and kp_name not in known_set:
            continue
        if kp_name not in discovered_set:
            discovered_set.add(kp_name)
            discovered_kps.append(kp_name)
        raw_vis = visibility_from_labelme_shape(s)
        vis = 2 if raw_vis is None else int(raw_vis)
        grouped.setdefault(inst_key, {})[kp_name] = PosePoint(
            x=x, y=y, visibility=vis, score=1.0
        )

    instances: List[PoseInstance] = []
    for idx, ((gid, inst_name), kp_map) in enumerate(
        sorted(
            grouped.items(),
            key=lambda kv: (kv[0][0] if kv[0][0] is not None else 999, kv[0][1]),
        )
    ):
        instances.append(
            PoseInstance(
                instance_name=str(inst_name),
                keypoints=kp_map,
                track_id=int(gid) if gid is not None else idx,
                score=1.0,
                is_predicted=False,
            )
        )
    return instances, discovered_kps


_NON_ANNOTATION_JSON_NAMES = frozenset(
    {
        "project.annolid.json",
        "pose_schema.json",
        "pose_label_qc.json",
        "identity_governor_report.json",
        "temporal_identity_repair_report.json",
    }
)
_NON_ANNOTATION_JSON_SUFFIXES = (
    "_report.json",
    "_zones.json",
    "_stats.json",
    ".segments.json",
)


def _is_auxiliary_json_name(name: str) -> bool:
    low = str(name or "").lower()
    if not low.endswith(".json"):
        return True
    if low in _NON_ANNOTATION_JSON_NAMES or low.startswith("pose_schema"):
        return True
    return any(low.endswith(suffix) for suffix in _NON_ANNOTATION_JSON_SUFFIXES)


def _discover_annotation_records(
    video_path: Path,
    annotation_source: Optional[str | Path] = None,
) -> Tuple[List[Tuple[int, Dict[str, Any]]], Path]:
    """Load all annotation records ``[(frame_idx, payload), ...]`` from NDJSON or per-frame JSONs."""
    if annotation_source is not None:
        src = Path(annotation_source).expanduser().resolve()
    else:
        cand_dir = video_path.parent / video_path.stem
        if cand_dir.is_dir():
            src = cand_dir
        else:
            raise FileNotFoundError(
                f"Annotation directory not found for video {video_path.name}: expected {cand_dir}"
            )

    from annolid.utils.annotation_store import (
        AnnotationStore,
        _record_to_labelme_payload,
        iter_annotation_stores_in_dir,
    )

    ndjson_files: List[Path] = []
    if src.is_file() and src.suffix.lower() == ".ndjson":
        ndjson_files = [src]
    elif src.is_dir():
        ndjson_files = iter_annotation_stores_in_dir(src)

    records_by_frame: Dict[int, Dict[str, Any]] = {}
    for nd_path in ndjson_files:
        try:
            store = AnnotationStore(nd_path)
            for f_idx, raw_rec in store.iter_records().items():
                if not isinstance(raw_rec, dict):
                    continue
                records_by_frame[int(f_idx)] = _record_to_labelme_payload(raw_rec)
        except Exception:
            with nd_path.open("r", encoding="utf-8") as fh:
                for line_i, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    f_idx = _extract_frame_index_from_record(rec, line_i)
                    records_by_frame[f_idx] = rec
    if src.is_dir():
        # Always overlay per-frame disk JSONs (manual seeds / edits) over store records.
        json_files = sorted(
            p for p in src.glob("*.json") if not _is_auxiliary_json_name(p.name)
        )
        for idx, jp in enumerate(json_files):
            try:
                rec = load_labelme_json(jp)
            except Exception:
                continue
            if not isinstance(rec, dict) or not isinstance(rec.get("shapes"), list):
                continue
            m = _FRAME_NUM_RE.search(jp.stem)
            fallback_f = int(m.group(1)) if m else idx
            f_idx = _extract_frame_index_from_record(rec, fallback_f)
            records_by_frame[f_idx] = rec
    elif not ndjson_files:
        raise FileNotFoundError(f"Unsupported annotation source: {src}")

    ordered = sorted(records_by_frame.items(), key=lambda kv: kv[0])
    return ordered, src


def load_video_pose_samples(
    video_path: str | Path,
    annotation_source: Optional[str | Path] = None,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    tracking_csv: Optional[str | Path] = None,
    max_samples: int = 480,
    min_frame_index: Optional[int] = None,
    max_frame_index: Optional[int] = None,
    derive_from_polygons: str = "auto",
    include_negative_frames: bool = False,
) -> Tuple[List[PoseSample], PoseSchema, PoseDataset]:
    """Load pose samples directly from a video + LabelMe JSON/NDJSON annotations (no PNG extraction).

    Supports:
    - Direct multi- or single-animal ``point`` keypoint annotations (e.g. CalMS21/MARS).
    - Insect 3-tagma body-part polygons (``head``, ``thorax``, ``abdomen``) via
      :func:`annolid.postprocessing.body_part_to_pose.extract_insect_pose_from_part_masks`.
    - Animal whole-body or body-part polygons (e.g. ``mouse`` silhouette) via
      velocity-anchored Viterbi heading disambiguation +
      :func:`annolid.postprocessing.body_part_to_pose.extract_pose_from_part_masks`.
    """
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    records, src_path = _discover_annotation_records(vpath, annotation_source)
    if not records:
        raise ValueError(f"No annotation records found in: {src_path}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {vpath}")
    try:
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        vid_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Filter records to valid video frame bounds and optional [min_frame_index, max_frame_index].
        if vid_total > 0:
            records = [(f, r) for f, r in records if 0 <= f < vid_total]
        if min_frame_index is not None:
            records = [(f, r) for f, r in records if f >= int(min_frame_index)]
        if max_frame_index is not None:
            records = [(f, r) for f, r in records if f <= int(max_frame_index)]
        if not records:
            raise ValueError(
                f"No annotation frames overlap video frame count ({vid_total})."
            )

        # Inspect annotation modality on a small probe subset.
        probe = records[:: max(1, len(records) // 25)][:25]
        has_points = False
        poly_labels: set[str] = set()
        for _f, rec in probe:
            for sh in rec.get("shapes") or []:
                if not isinstance(sh, Mapping):
                    continue
                st = str(sh.get("shape_type") or "").strip().lower()
                lbl = str(sh.get("label") or "").strip().lower()
                if st == "point":
                    has_points = True
                elif st == "polygon" and lbl:
                    poly_labels.add(lbl)

        mode_kind = "points"
        if not has_points:
            if str(derive_from_polygons).lower() == "never":
                raise ValueError(f"No point keypoints found in {src_path}")
            if {"head", "thorax", "abdomen"}.issubset(poly_labels):
                mode_kind = "insect_tagma"
            else:
                mode_kind = "silhouette_mouse"

        # Build full centroid timeline for silhouette heading disambiguation before subsampling.
        tracking_centroids: Dict[int, Tuple[float, float]] = {}
        if mode_kind == "silhouette_mouse":
            t_map = _load_tracking_centroids(tracking_csv)
            if t_map:
                for f_i, inst_map in t_map.items():
                    first_xy = next(iter(inst_map.values()))
                    tracking_centroids[f_i] = first_xy
            else:
                for f_i, rec in records:
                    for sh in rec.get("shapes") or []:
                        if str(sh.get("shape_type") or "").lower() == "polygon":
                            pts = np.asarray(sh.get("points") or [], dtype=np.float64)
                            if pts.ndim == 2 and pts.shape[0] >= 3:
                                tracking_centroids[f_i] = (
                                    float(pts[:, 0].mean()),
                                    float(pts[:, 1].mean()),
                                )
                                break

        # Uniformly subsample across the video timeline up to max_samples.
        n_avail = len(records)
        if max_samples > 0 and n_avail > int(max_samples):
            sel_idx = np.linspace(0, n_avail - 1, int(max_samples), dtype=np.int64)
            selected = [records[int(i)] for i in sorted(set(sel_idx.tolist()))]
        else:
            selected = list(records)

        # Resolve schema & convert selected records to PoseFrames.
        schema: Optional[PoseSchema] = None
        if isinstance(pose_schema, PoseSchema):
            schema = pose_schema
        elif pose_schema is not None:
            schema = PoseSchema.load(pose_schema)
        elif src_path.is_dir():
            found = find_pose_schema_in_dir(src_path, search_parent=True)
            if found is not None:
                schema = PoseSchema.load(found)

        parsed_frames: List[Tuple[int, List[PoseInstance]]] = []
        if mode_kind == "points":
            kp_order: List[str] = list(schema.keypoints) if schema is not None else []
            kp_seen = set(kp_order)
            for f_i, rec in selected:
                insts, kps_found = _parse_point_shapes_record(
                    rec, known_kp_names=schema.keypoints if schema is not None else None
                )
                for kn in kps_found:
                    if kn not in kp_seen:
                        kp_seen.add(kn)
                        kp_order.append(kn)
                if insts or (
                    include_negative_frames and is_negative_frame_payload(rec)
                ):
                    parsed_frames.append((f_i, insts))
            if schema is None:
                calms_edges = [
                    ("nose", "left_ear"),
                    ("nose", "right_ear"),
                    ("nose", "neck"),
                    ("left_ear", "neck"),
                    ("right_ear", "neck"),
                    ("neck", "left_hip"),
                    ("neck", "right_hip"),
                    ("neck", "tail_base"),
                    ("left_hip", "tail_base"),
                    ("right_hip", "tail_base"),
                ]
                edges = [
                    (a, b) for a, b in calms_edges if a in kp_seen and b in kp_seen
                ]
                if not edges and len(kp_order) >= 2:
                    edges = [
                        (kp_order[i], kp_order[i + 1]) for i in range(len(kp_order) - 1)
                    ]
                schema = PoseSchema(
                    version="1.0",
                    keypoints=kp_order,
                    edges=edges,
                    symmetry_pairs=PoseSchema.infer_symmetry_pairs(kp_order),
                )
        elif mode_kind == "insect_tagma":
            from annolid.postprocessing.body_part_to_pose import (
                INSECT_3TAGMA_KEYPOINTS,
                extract_insect_pose_from_part_masks,
            )

            prev_h: Optional[np.ndarray] = None
            for f_i, rec in selected:
                h = int(rec.get("imageHeight") or vid_h)
                w = int(rec.get("imageWidth") or vid_w)
                pm: Dict[str, Optional[np.ndarray]] = {}
                for sh in rec.get("shapes") or []:
                    if str(sh.get("shape_type") or "").lower() != "polygon":
                        continue
                    lbl = str(sh.get("label") or "").strip().lower()
                    if lbl in ("head", "thorax", "abdomen"):
                        m = _polygon_to_mask(sh.get("points") or [], (h, w))
                        if m is not None:
                            pm[lbl] = m if lbl not in pm else np.maximum(pm[lbl], m)
                kps, prev_h = extract_insect_pose_from_part_masks(
                    pm, prev_heading_u=prev_h
                )
                if len(kps) == len(INSECT_3TAGMA_KEYPOINTS):
                    parsed_frames.append(
                        (
                            f_i,
                            [
                                PoseInstance(
                                    instance_name="fly_1",
                                    keypoints=kps,
                                    track_id=0,
                                    score=1.0,
                                    is_predicted=False,
                                )
                            ],
                        )
                    )
            if schema is None:
                kp_list = list(INSECT_3TAGMA_KEYPOINTS)
                schema = PoseSchema(
                    version="1.0",
                    keypoints=kp_list,
                    edges=[
                        (kp_list[i], kp_list[i + 1]) for i in range(len(kp_list) - 1)
                    ],
                    symmetry_pairs=[],
                )
        else:
            from annolid.postprocessing.body_part_to_pose import (
                CALMS7_KEYPOINTS,
                extract_pose_from_part_masks,
            )

            # Pass 1: compute analytical polygon moments across ALL annotated frames in the video
            # so 2-state Viterbi DP runs frame-by-frame (df=1) with zero stationary-bout heading flips!
            all_f: List[int] = []
            all_maj: List[np.ndarray] = []
            all_elong: List[float] = []
            all_taper: List[float] = []
            selected_set = {f_i for f_i, _ in selected}

            for f_i, rec in records:
                poly_pts: Optional[np.ndarray] = None
                for sh in rec.get("shapes") or []:
                    if str(sh.get("shape_type") or "").lower() != "polygon":
                        continue
                    pts = np.asarray(sh.get("points") or [], dtype=np.float32)
                    if pts.ndim == 2 and pts.shape[0] >= 3:
                        poly_pts = pts[:, :2]
                        break
                if poly_pts is None:
                    continue
                m = cv2.moments(poly_pts)
                area = float(m.get("m00", 0.0))
                if area < 12.0:
                    continue
                cx = float(m["m10"]) / area
                cy = float(m["m01"]) / area
                if f_i not in tracking_centroids:
                    tracking_centroids[f_i] = (cx, cy)
                mu20 = float(m["mu20"]) / area
                mu02 = float(m["mu02"]) / area
                mu11 = float(m["mu11"]) / area
                theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
                major = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
                tr = mu20 + mu02
                disc = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
                lam1 = max(1e-6, 0.5 * (tr + disc))
                lam2 = max(0.0, 0.5 * (tr - disc))
                elong = max(0.0, 1.0 - lam2 / lam1)
                # Lightweight vertex-based width taper along major axis (snout narrower than rump).
                rel = poly_pts.astype(np.float64) - np.array([[cx, cy]])
                minor = np.array([-major[1], major[0]], dtype=np.float64)
                pa = rel @ major
                pl = np.abs(rel @ minor)
                q_hi = float(np.percentile(pa, 65.0))
                q_lo = float(np.percentile(pa, 35.0))
                w_pos = float(np.mean(pl[pa >= q_hi])) if np.any(pa >= q_hi) else 0.0
                w_neg = float(np.mean(pl[pa <= q_lo])) if np.any(pa <= q_lo) else 0.0
                taper = (w_neg - w_pos) / max(1.0, w_neg + w_pos)
                all_f.append(int(f_i))
                all_maj.append(major)
                all_elong.append(elong)
                all_taper.append(taper)

            resolved_all = _resolve_silhouette_headings(
                all_f, all_maj, all_elong, all_taper, tracking_centroids
            )
            heading_by_frame = {
                f_i: hu for f_i, hu in zip(all_f, resolved_all) if f_i in selected_set
            }

            for f_i, rec in selected:
                hu = heading_by_frame.get(int(f_i))
                if hu is None:
                    continue
                h = int(rec.get("imageHeight") or vid_h)
                w = int(rec.get("imageWidth") or vid_w)
                mask: Optional[np.ndarray] = None
                for sh in rec.get("shapes") or []:
                    if str(sh.get("shape_type") or "").lower() != "polygon":
                        continue
                    pm = _polygon_to_mask(sh.get("points") or [], (h, w))
                    if pm is not None:
                        mask = pm if mask is None else np.maximum(mask, pm)
                if mask is None:
                    continue
                kps, _ = extract_pose_from_part_masks(
                    {}, instance_mask=mask, prev_heading_u=hu
                )
                if kps:
                    parsed_frames.append(
                        (
                            f_i,
                            [
                                PoseInstance(
                                    instance_name="mouse_1",
                                    keypoints=kps,
                                    track_id=0,
                                    score=1.0,
                                    is_predicted=False,
                                )
                            ],
                        )
                    )
            if schema is None:
                kp_list = list(CALMS7_KEYPOINTS)
                schema = PoseSchema(
                    version="1.0",
                    keypoints=kp_list,
                    edges=[
                        ("nose", "left_ear"),
                        ("nose", "right_ear"),
                        ("nose", "neck"),
                        ("left_ear", "neck"),
                        ("right_ear", "neck"),
                        ("neck", "left_hip"),
                        ("neck", "right_hip"),
                        ("neck", "tail_base"),
                        ("left_hip", "tail_base"),
                        ("right_hip", "tail_base"),
                    ],
                    symmetry_pairs=[
                        ("left_ear", "right_ear"),
                        ("left_hip", "right_hip"),
                    ],
                )

        assert schema is not None
        kp_names = list(schema.keypoints)
        kp_to_idx = {n: i for i, n in enumerate(kp_names)}
        num_k = len(kp_names)

        # Decode ONLY the selected video frames directly into RGB numpy arrays!
        samples: List[PoseSample] = []
        gt_frames: List[PoseFrame] = []
        cur_pos = -1
        for f_i, insts in parsed_frames:
            if cur_pos < 0 or f_i < cur_pos or (f_i - cur_pos) > 32:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_i))
                cur_pos = f_i
            else:
                while cur_pos < f_i:
                    if not cap.grab():
                        break
                    cur_pos += 1
            ret, bgr = cap.read()
            cur_pos += 1
            if not ret or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h_f, w_f = int(rgb.shape[0]), int(rgb.shape[1])

            arr = np.zeros((len(insts), num_k, 3), dtype=np.float32)
            inst_names: List[str] = []
            for ii, inst in enumerate(insts):
                inst_names.append(str(inst.instance_name or f"instance_{ii}"))
                for kn, pt in inst.keypoints.items():
                    ki = kp_to_idx.get(kn)
                    if ki is None or not pt.is_valid or int(pt.visibility) <= 0:
                        continue
                    arr[ii, ki, 0] = float(pt.x)
                    arr[ii, ki, 1] = float(pt.y)
                    arr[ii, ki, 2] = float(pt.visibility)

            samples.append(
                PoseSample(
                    image_path=None,
                    frame_index=int(f_i),
                    keypoints_xyv=arr,
                    is_negative=(len(insts) == 0),
                    source_group=vpath.stem,
                    image_rgb=rgb,
                    instance_names=tuple(inst_names),
                    metadata={"video_path": str(vpath), "mode_kind": mode_kind},
                )
            )
            gt_frames.append(
                PoseFrame(
                    frame_index=int(f_i),
                    instances=insts,
                    image_path=f"{vpath.stem}_{f_i:09d}.png",
                    image_width=w_f,
                    image_height=h_f,
                    video_name=vpath.stem,
                )
            )
    finally:
        cap.release()

    max_inst = max((len(fr.instances) for fr in gt_frames), default=1)
    gt_dataset = PoseDataset(
        frames=gt_frames,
        keypoints=kp_names,
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=(max_inst > 1),
        source_format=f"video_{mode_kind}",
    )
    return samples, schema, gt_dataset


def _augment_pose_sample_impl(
    img_rgb: np.ndarray,
    kps_xyv: np.ndarray,
    *,
    cfg: PoseAugmentConfig,
    symmetry_pairs: Sequence[Tuple[int, int]],
    rng: np.random.Generator,
    defined_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Apply pose-aware geometric + photometric augmentations with symmetry-safe flips."""
    img = img_rgb.copy()
    kps = kps_xyv.astype(np.float32, copy=True)
    def_m = (
        None
        if defined_mask is None
        else np.asarray(defined_mask, dtype=np.float32).copy()
    )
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
        if def_m is not None:
            for left_i, right_i in symmetry_pairs:
                if left_i < def_m.shape[0] and right_i < def_m.shape[0]:
                    def_m[left_i], def_m[right_i] = def_m[right_i], def_m[left_i]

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
        if def_m is not None:
            for left_i, right_i in symmetry_pairs:
                if left_i < def_m.shape[0] and right_i < def_m.shape[0]:
                    def_m[left_i], def_m[right_i] = def_m[right_i], def_m[left_i]

    # 3. Random affine (rotation + isotropic/anisotropic scale + translation).
    angle = (
        float(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
        if cfg.rotation_deg > 0
        else 0.0
    )
    scale = float(rng.uniform(cfg.scale_range[0], cfg.scale_range[1]))
    tx = float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)) * float(w)
    ty = float(rng.uniform(-cfg.translate_frac, cfg.translate_frac)) * float(h)

    cx_f, cy_f = 0.5 * float(w), 0.5 * float(h)
    aniso = float(getattr(cfg, "anisotropic_scale_jitter", 0.0) or 0.0)
    if aniso > 0.0:
        # Chirality-preserving anisotropic aspect warp (sx > 0, sy > 0) simulates curled/hunched
        # foreshortening without swapping anatomical left/right handedness.
        a_lim = min(0.35, aniso)
        sx = scale * float(rng.uniform(1.0 - a_lim, 1.0 + a_lim))
        sy = scale * float(rng.uniform(1.0 - a_lim, 1.0 + a_lim))
        rad = math.radians(-angle)
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        m00 = cos_a * sx
        m01 = -sin_a * sy
        m10 = sin_a * sx
        m11 = cos_a * sy
        mat = np.array(
            [
                [m00, m01, cx_f + tx - (m00 * cx_f + m01 * cy_f)],
                [m10, m11, cy_f + ty - (m10 * cx_f + m11 * cy_f)],
            ],
            dtype=np.float64,
        )
    else:
        mat = cv2.getRotationMatrix2D((cx_f, cy_f), angle, scale)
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

    # 4. Photometric jitter (brightness, contrast, gamma, noise, mild blur, random cutout).
    if cfg.brightness_jitter > 0.0 or cfg.contrast_jitter > 0.0:
        alpha = float(rng.uniform(1.0 - cfg.contrast_jitter, 1.0 + cfg.contrast_jitter))
        beta = float(rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter) * 255.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(
            np.uint8
        )

    if cfg.gamma_jitter > 0.0 and float(rng.random()) < 0.5:
        gamma = float(
            math.exp(rng.uniform(-float(cfg.gamma_jitter), float(cfg.gamma_jitter)))
        )
        lut = np.clip(
            np.round(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        img = cv2.LUT(img, lut)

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

    lc_prob = float(getattr(cfg, "local_contrast_prob", 0.0) or 0.0)
    if lc_prob > 0.0 and float(rng.random()) < lc_prob:
        if float(rng.random()) < 0.5:
            img = preprocess_rgb_for_fastpose(img, mode="clahe_blend")
        else:
            # Mild bright-coat highlight compression / lift to build invariance to washed-out coats.
            lift = float(rng.uniform(14.0, 38.0))
            gain = float(rng.uniform(0.72, 0.92))
            img = np.clip(img.astype(np.float32) * gain + lift, 0.0, 255.0).astype(
                np.uint8
            )

    # 5. FastPose v3 figure-ground polarity & IR bright-coat washout invariance.
    # Luminance inversion (255 - I) preserves 100% of geometric contours and keypoint coordinates
    # while transforming dark-on-light animals into light-on-dark (and bright-on-bright) coats.
    # Polarity inversion and IR washout are mutually exclusive so a single frame is never
    # double-corrupted, preserving clean foreground/background detector recall.
    pol_prob = max(0.0, float(getattr(cfg, "polarity_invert_prob", 0.0) or 0.0))
    wash_prob = max(0.0, float(getattr(cfg, "bg_washout_prob", 0.0) or 0.0))
    if pol_prob > 0.0 or wash_prob > 0.0:
        r_pol = float(rng.random())
        if r_pol < pol_prob:
            if float(rng.random()) < 0.75:
                # Full luminance inversion (with optional monochrome conversion matching IR cameras).
                inv = 255 - img
                if float(rng.random()) < 0.30:
                    gray = cv2.cvtColor(inv, cv2.COLOR_RGB2GRAY)
                    inv = np.repeat(gray[:, :, None], 3, axis=2)
                img = inv
            else:
                # Soft inverted-contrast blend (partial polarity flip + monochrome IR shift).
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
                inv_g = 255.0 - gray
                gain = float(rng.uniform(0.65, 0.95))
                bias = float(rng.uniform(12.0, 50.0))
                out_g = np.clip(inv_g * gain + bias, 0.0, 255.0).astype(np.uint8)
                img = np.repeat(out_g[:, :, None], 3, axis=2)
        elif r_pol < pol_prob + wash_prob:
            # Simulate bright-on-bright IR bedding washout (high luminance floor + mild contrast drop).
            gain = float(rng.uniform(0.65, 0.90))
            floor_lift = float(rng.uniform(25.0, 68.0))
            arr_f = img.astype(np.float32)
            if float(rng.random()) < 0.35:
                g_f = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
                arr_f = np.repeat(g_f[:, :, None], 3, axis=2)
            img = np.clip(arr_f * gain + floor_lift, 0.0, 255.0).astype(np.uint8)

    return img, kps, def_m


def augment_pose_sample(
    img_rgb: np.ndarray,
    kps_xyv: np.ndarray,
    *,
    cfg: PoseAugmentConfig,
    symmetry_pairs: Sequence[Tuple[int, int]],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply pose-aware geometric + photometric augmentations with symmetry-safe flips."""
    img, kps, _dm = _augment_pose_sample_impl(
        img_rgb,
        kps_xyv,
        cfg=cfg,
        symmetry_pairs=symmetry_pairs,
        rng=rng,
        defined_mask=None,
    )
    return img, kps


def draw_gaussian_2d(
    heatmap: np.ndarray,
    cx: float,
    cy: float,
    sigma: float,
    *,
    unbiased: bool = False,
) -> None:
    """In-place max-blend a 2D Gaussian peak.

    When ``unbiased=False`` (v2 default), centers the Gaussian at integer ``(round(cx), round(cy))``.
    When ``unbiased=True`` (FastPose v3), centers at exact continuous ``(cx, cy)`` and normalizes
    by the nearest integer grid value so ``heatmap[iy, ix] == 1.0`` (preserving exact focal-loss
    positive anchors) while ``log(heatmap)`` keeps identical first and second spatial derivatives
    to the exact continuous Gaussian for DARK quadratic Taylor decoding.
    """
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
    inv_2s2 = 1.0 / (2.0 * float(sigma) ** 2)
    if unbiased:
        xs = np.arange(x0, x1 + 1, dtype=np.float32) - float(cx)
        ys = np.arange(y0, y1 + 1, dtype=np.float32) - float(cy)
        d2 = xs[None, :] ** 2 + ys[:, None] ** 2
        d2_peak = float(ix - float(cx)) ** 2 + float(iy - float(cy)) ** 2
        g = np.minimum(1.0, np.exp(-(d2 - d2_peak) * inv_2s2)).astype(np.float32)
        g[iy - y0, ix - x0] = 1.0
    else:
        xs = np.arange(x0, x1 + 1, dtype=np.float32) - float(ix)
        ys = np.arange(y0, y1 + 1, dtype=np.float32) - float(iy)
        g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) * inv_2s2)
    patch = heatmap[y0 : y1 + 1, x0 : x1 + 1]
    np.maximum(patch, g, out=patch)


def build_single_targets(
    kps_xyv: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    stride: int,
    num_keypoints: int,
    kp_stride: Optional[int] = None,
    sigma_hm: Optional[float] = None,
    sigma_simcc: float = 3.0,
    defined_mask: Optional[np.ndarray] = None,
    unbiased_gaussian: bool = False,
) -> Dict[str, torch.Tensor]:
    """Build single-animal supervision tensors (supports stride-2 or stride-4 heatmaps)."""
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    eff_stride = int(kp_stride if kp_stride is not None else stride)
    h_k = h_in // eff_stride
    w_k = w_in // eff_stride
    k = int(num_keypoints)
    eff_sigma = (
        float(sigma_hm) if sigma_hm is not None else (2.2 if eff_stride <= 2 else 1.8)
    )

    if defined_mask is None:
        def_m = np.ones((k,), dtype=np.float32)
    else:
        def_m = (
            np.asarray(defined_mask, dtype=np.float32).reshape(-1)[:k] > 0.5
        ).astype(np.float32)
        if def_m.shape[0] < k:
            pad = np.ones((k - def_m.shape[0],), dtype=np.float32)
            def_m = np.concatenate([def_m, pad], axis=0)

    hm = np.zeros((k, h_k, w_k), dtype=np.float32)
    simcc_x = np.zeros((k, w_in), dtype=np.float32)
    simcc_y = np.zeros((k, h_in), dtype=np.float32)
    coords = np.zeros((k, 2), dtype=np.float32)
    valid = np.zeros((k,), dtype=np.float32)

    if kps_xyv.shape[0] > 0:
        best_i = int(np.argmax((kps_xyv[:, :, 2] > 0).sum(axis=1)))
        inst = kps_xyv[best_i]
        xs_grid = np.arange(w_in, dtype=np.float32) + 0.5
        ys_grid = np.arange(h_in, dtype=np.float32) + 0.5
        inv_2s2 = 1.0 / (2.0 * float(sigma_simcc) ** 2)

        for ki in range(k):
            if def_m[ki] <= 0.5 or inst[ki, 2] <= 0:
                continue
            x, y = float(inst[ki, 0]), float(inst[ki, 1])
            if not (0.0 <= x < float(w_in) and 0.0 <= y < float(h_in)):
                continue
            valid[ki] = 1.0
            coords[ki, 0] = x
            coords[ki, 1] = y
            gx = x / float(eff_stride) - 0.5
            gy = y / float(eff_stride) - 0.5
            draw_gaussian_2d(
                hm[ki], gx, gy, eff_sigma, unbiased=bool(unbiased_gaussian)
            )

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
        "defined_mask": torch.from_numpy(def_m),
    }


def build_multi_targets(
    kps_xyv: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    stride: int,
    num_keypoints: int,
    kp_stride: Optional[int] = None,
    sigma_center: float = 1.6,
    sigma_kp: Optional[float] = None,
    adaptive_sigma: bool = True,
    kp_offset_radius: int = 1,
    defined_mask: Optional[np.ndarray] = None,
    center_keypoint_indices: Optional[Sequence[int]] = None,
    unbiased_gaussian: bool = False,
    center_mode: str = "bbox",
    kp_offset_max: float = 0.75,
) -> Dict[str, torch.Tensor]:
    """Build single-stage multi-animal CenterPose (stride-4) + Local Heatmap Snap (stride-2/4) targets.

    When ``adaptive_sigma=True`` (FastPose v2.2), Gaussian radii tighten adaptively
    for close-contact pairs and Voronoi saddle cells between nearby centers are
    attenuated so adjacent animals do not merge into one unimodal heatmap peak.
    ``kp_offset_radius=1`` supervises local keypoint sub-pixel offsets across a
    nearest-owner 3x3 neighborhood rather than a single integer cell.
    ``defined_mask`` (FastPose v2.3) implements SuperAnimal keypoint gradient masking
    for heterogeneous panoptic multi-dataset training.
    """
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    h_c = h_in // int(stride)
    w_c = w_in // int(stride)
    eff_kp_stride = int(kp_stride if kp_stride is not None else stride)
    h_k = h_in // eff_kp_stride
    w_k = w_in // eff_kp_stride
    k = int(num_keypoints)
    eff_sigma_kp = (
        float(sigma_kp)
        if sigma_kp is not None
        else (1.45 if eff_kp_stride <= 2 else 1.15)
    )

    if defined_mask is None:
        def_m = np.ones((k,), dtype=np.float32)
    else:
        def_m = (
            np.asarray(defined_mask, dtype=np.float32).reshape(-1)[:k] > 0.5
        ).astype(np.float32)
        if def_m.shape[0] < k:
            pad = np.ones((k - def_m.shape[0],), dtype=np.float32)
            def_m = np.concatenate([def_m, pad], axis=0)

    core_idx_set = (
        {int(i) for i in center_keypoint_indices if 0 <= int(i) < k}
        if center_keypoint_indices
        else None
    )

    center_hm = np.zeros((1, h_c, w_c), dtype=np.float32)
    center_offsets = np.zeros((2 * k, h_c, w_c), dtype=np.float32)
    center_mask = np.zeros((1, h_c, w_c), dtype=np.float32)
    center_kp_valid = np.zeros((k, h_c, w_c), dtype=np.float32)
    center_scale = np.ones((2, h_c, w_c), dtype=np.float32)
    center_area = np.ones((1, h_c, w_c), dtype=np.float32)
    kp_hm = np.zeros((k, h_k, w_k), dtype=np.float32)
    kp_offsets = np.zeros((2 * k, h_k, w_k), dtype=np.float32)
    kp_off_mask = np.zeros((k, h_k, w_k), dtype=np.float32)

    center_owner_dist = np.full((h_c, w_c), float("inf"), dtype=np.float32)
    kp_owner_dist = np.full((k, h_k, w_k), float("inf"), dtype=np.float32)

    # Pass 1: Gather valid instances, centers, and characteristic COCO OKS scales.
    inst_records: List[
        Tuple[
            float, float, int, int, float, float, float, List[Tuple[int, float, float]]
        ]
    ] = []
    kp_positions_by_type: List[List[Tuple[float, float]]] = [[] for _ in range(k)]
    cmode = str(center_mode or "bbox").strip().lower()
    off_clip = max(0.75, float(kp_offset_max))

    for inst_i in range(int(kps_xyv.shape[0])):
        inst = kps_xyv[inst_i]
        valid_pts = [
            (ki, float(inst[ki, 0]), float(inst[ki, 1]))
            for ki in range(k)
            if def_m[ki] > 0.5
            and inst[ki, 2] > 0
            and 0.0 <= float(inst[ki, 0]) < float(w_in)
            and 0.0 <= float(inst[ki, 1]) < float(h_in)
        ]
        if not valid_pts:
            continue

        center_pts = (
            [p for p in valid_pts if p[0] in core_idx_set]
            if core_idx_set is not None
            else valid_pts
        )
        if not center_pts:
            center_pts = valid_pts

        xs = [p[1] for p in center_pts]
        ys = [p[2] for p in center_pts]
        if cmode == "anatomical_centroid":
            # Core-body centroid stays anchored on torso even during curled C-shape postures.
            cx_px = float(sum(xs)) / float(len(xs))
            cy_px = float(sum(ys)) / float(len(ys))
        else:
            cx_px = 0.5 * (min(xs) + max(xs))
            cy_px = 0.5 * (min(ys) + max(ys))
        all_xs = [p[1] for p in valid_pts]
        all_ys = [p[2] for p in valid_pts]
        bw_g = max(2.0, (max(all_xs) - min(all_xs)) / float(stride))
        bh_g = max(2.0, (max(all_ys) - min(all_ys)) / float(stride))
        diag_g = math.hypot(bw_g, bh_g)
        area_g = max(16.0, bw_g * bh_g, (0.5 * diag_g) ** 2)

        cx_g = cx_px / float(stride) - 0.5
        cy_g = cy_px / float(stride) - 0.5
        cxi = max(0, min(w_c - 1, int(round(cx_g))))
        cyi = max(0, min(h_c - 1, int(round(cy_g))))
        inst_records.append((cx_g, cy_g, cxi, cyi, bw_g, bh_g, area_g, valid_pts))
        for ki, px, py in valid_pts:
            kp_positions_by_type[ki].append(
                (px / float(eff_kp_stride) - 0.5, py / float(eff_kp_stride) - 0.5)
            )

    k_rad = max(0, int(kp_offset_radius))

    # Pass 2: Render adaptive center & keypoint heatmaps and nearest-owner offset fields.
    for idx_i, (cx_g, cy_g, cxi, cyi, bw_g, bh_g, area_g, valid_pts) in enumerate(
        inst_records
    ):
        sig_c = float(sigma_center)
        if bool(adaptive_sigma) and len(inst_records) > 1:
            d_nn = min(
                math.hypot(cx_g - ox_g, cy_g - oy_g)
                for idx_j, (ox_g, oy_g, *_rest) in enumerate(inst_records)
                if idx_j != idx_i
            )
            if math.isfinite(d_nn):
                sig_c = max(0.75, min(sig_c, 0.32 * d_nn))
        draw_gaussian_2d(
            center_hm[0],
            float(cx_g) if unbiased_gaussian else float(cxi),
            float(cy_g) if unbiased_gaussian else float(cyi),
            sig_c,
            unbiased=bool(unbiased_gaussian),
        )

        for dy in (-1, 0, 1):
            ny = cyi + dy
            if ny < 0 or ny >= h_c:
                continue
            for dx in (-1, 0, 1):
                nx = cxi + dx
                if nx < 0 or nx >= w_c:
                    continue
                d_own = math.hypot(nx - cx_g, ny - cy_g)
                if d_own >= float(center_owner_dist[ny, nx]):
                    continue
                center_owner_dist[ny, nx] = float(d_own)
                center_mask[0, ny, nx] = 1.0
                center_scale[0, ny, nx] = float(bw_g)
                center_scale[1, ny, nx] = float(bh_g)
                center_area[0, ny, nx] = float(area_g)
                center_kp_valid[:, ny, nx] = 0.0
                for ki, px, py in valid_pts:
                    kp_gx = px / float(stride) - 0.5
                    kp_gy = py / float(stride) - 0.5
                    center_offsets[2 * ki, ny, nx] = kp_gx - float(nx)
                    center_offsets[2 * ki + 1, ny, nx] = kp_gy - float(ny)
                    center_kp_valid[ki, ny, nx] = 1.0

        # High-resolution (stride-2/4) local keypoint heatmaps + nearest-owner neighborhood offsets.
        for ki, px, py in valid_pts:
            kp_gx = px / float(eff_kp_stride) - 0.5
            kp_gy = py / float(eff_kp_stride) - 0.5
            kxi = max(0, min(w_k - 1, int(round(kp_gx))))
            kyi = max(0, min(h_k - 1, int(round(kp_gy))))

            sig_k = eff_sigma_kp
            if bool(adaptive_sigma) and len(kp_positions_by_type[ki]) > 1:
                others = [
                    math.hypot(kp_gx - ox, kp_gy - oy)
                    for ox, oy in kp_positions_by_type[ki]
                    if abs(ox - kp_gx) > 1e-4 or abs(oy - kp_gy) > 1e-4
                ]
                if others:
                    sig_k = max(0.85, min(sig_k, 0.32 * min(others)))
            draw_gaussian_2d(
                kp_hm[ki],
                float(kp_gx) if unbiased_gaussian else float(kxi),
                float(kp_gy) if unbiased_gaussian else float(kyi),
                sig_k,
                unbiased=bool(unbiased_gaussian),
            )

            for dy in range(-k_rad, k_rad + 1):
                ny = kyi + dy
                if ny < 0 or ny >= h_k:
                    continue
                for dx in range(-k_rad, k_rad + 1):
                    nx = kxi + dx
                    if nx < 0 or nx >= w_k:
                        continue
                    d_kown = math.hypot(nx - kp_gx, ny - kp_gy)
                    if d_kown >= float(kp_owner_dist[ki, ny, nx]):
                        continue
                    kp_owner_dist[ki, ny, nx] = float(d_kown)
                    kp_offsets[2 * ki, ny, nx] = float(
                        np.clip(kp_gx - float(nx), -off_clip, off_clip)
                    )
                    kp_offsets[2 * ki + 1, ny, nx] = float(
                        np.clip(kp_gy - float(ny), -off_clip, off_clip)
                    )
                    kp_off_mask[ki, ny, nx] = 1.0

    # Pass 3: Carve Voronoi separation troughs between close-contact animal centers
    # so penalty-reduced focal loss strongly suppresses merged double-hump bridges.
    if bool(adaptive_sigma) and len(inst_records) > 1:
        peak_cells = {(rec[2], rec[3]) for rec in inst_records}
        for i in range(len(inst_records)):
            cxi_a, cyi_a = inst_records[i][2], inst_records[i][3]
            for j in range(i + 1, len(inst_records)):
                cxi_b, cyi_b = inst_records[j][2], inst_records[j][3]
                d_ab = math.hypot(cxi_a - cxi_b, cyi_a - cyi_b)
                if d_ab < 1.8 or d_ab > 6.5:
                    continue
                x0 = max(0, min(cxi_a, cxi_b) - 1)
                x1 = min(w_c - 1, max(cxi_a, cxi_b) + 1)
                y0 = max(0, min(cyi_a, cyi_b) - 1)
                y1 = min(h_c - 1, max(cyi_a, cyi_b) + 1)
                for gy in range(y0, y1 + 1):
                    for gx in range(x0, x1 + 1):
                        if (gx, gy) in peak_cells:
                            continue
                        da = math.hypot(gx - cxi_a, gy - cyi_a)
                        db = math.hypot(gx - cxi_b, gy - cyi_b)
                        if abs(da - db) <= 0.75 and (da + db) <= (d_ab + 1.5):
                            center_hm[0, gy, gx] *= 0.25

    return {
        "center_hm": torch.from_numpy(center_hm),
        "center_offsets": torch.from_numpy(center_offsets),
        "center_mask": torch.from_numpy(center_mask),
        "center_kp_valid": torch.from_numpy(center_kp_valid),
        "center_scale": torch.from_numpy(center_scale),
        "center_area": torch.from_numpy(center_area),
        "kp_hm": torch.from_numpy(kp_hm),
        "kp_offsets": torch.from_numpy(kp_offsets),
        "kp_off_mask": torch.from_numpy(kp_off_mask),
        "kp_defined_mask": torch.from_numpy(def_m),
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
        kp_stride: int = 2,
        symmetry_pairs: Sequence[Tuple[int, int]] = (),
        augment: Optional[PoseAugmentConfig] = None,
        cache_images: bool = True,
        seed: int = 42,
        sigma_center: float = 1.6,
        sigma_kp: Optional[float] = None,
        adaptive_sigma: bool = True,
        kp_offset_radius: int = 1,
        center_keypoint_indices: Optional[Sequence[int]] = None,
        preprocess_mode: str = "standard",
        unbiased_gaussian: bool = False,
        center_mode: str = "bbox",
        kp_offset_max: float = 0.75,
    ) -> None:
        self.samples = list(samples)
        self.mode = str(mode).strip().lower()
        self.num_keypoints = int(num_keypoints)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.stride = int(stride)
        self.kp_stride = int(kp_stride)
        self.symmetry_pairs = tuple((int(a), int(b)) for a, b in symmetry_pairs)
        self.augment = augment
        self.cache_images = bool(cache_images)
        self._lb_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._base_seed = int(seed)
        self._epoch = 0
        self.sigma_center = float(sigma_center)
        self.sigma_kp = None if sigma_kp is None else float(sigma_kp)
        self.adaptive_sigma = bool(adaptive_sigma)
        self.kp_offset_radius = int(kp_offset_radius)
        self.center_keypoint_indices = (
            tuple(int(i) for i in center_keypoint_indices)
            if center_keypoint_indices
            else None
        )
        self.preprocess_mode = str(preprocess_mode or "standard").strip().lower()
        self.unbiased_gaussian = bool(unbiased_gaussian)
        self.center_mode = str(center_mode or "bbox").strip().lower()
        self.kp_offset_max = float(kp_offset_max)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.samples)

    def _read_letterboxed(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.cache_images and index in self._lb_cache:
            img_c, kps_c = self._lb_cache[index]
            return img_c, kps_c
        sample = self.samples[index]
        if sample.image_rgb is not None:
            rgb = sample.image_rgb
        elif sample.image_path is not None:
            bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {sample.image_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Sample {index} has neither image_rgb nor image_path.")
        img_lb, kps_lb, _meta = letterbox_image_and_keypoints(
            rgb, sample.keypoints_xyv, self.input_hw
        )
        if self.cache_images and len(self._lb_cache) < 6144:
            self._lb_cache[index] = (img_lb, kps_lb)
        return img_lb, kps_lb

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        img_lb, kps_lb = self._read_letterboxed(index)
        def_mask = sample.defined_mask

        if self.augment is not None and self.augment.enabled:
            h_seed = int.from_bytes(
                hashlib.blake2b(
                    f"{self._base_seed}:{self._epoch}:{index}".encode(), digest_size=8
                ).digest(),
                "little",
            )
            rng = np.random.default_rng(h_seed)
            img_lb, kps_lb, def_mask = _augment_pose_sample_impl(
                img_lb,
                kps_lb,
                cfg=self.augment,
                symmetry_pairs=self.symmetry_pairs,
                rng=rng,
                defined_mask=def_mask,
            )

        x_tensor = torch.from_numpy(
            normalize_rgb_to_chw(img_lb, preprocess_mode=self.preprocess_mode)
        )
        if self.mode == "single":
            targets = build_single_targets(
                kps_lb,
                input_hw=self.input_hw,
                stride=self.stride,
                kp_stride=self.kp_stride,
                num_keypoints=self.num_keypoints,
                defined_mask=def_mask,
                unbiased_gaussian=self.unbiased_gaussian,
            )
        else:
            targets = build_multi_targets(
                kps_lb,
                input_hw=self.input_hw,
                stride=self.stride,
                kp_stride=self.kp_stride,
                num_keypoints=self.num_keypoints,
                sigma_center=self.sigma_center,
                sigma_kp=self.sigma_kp,
                adaptive_sigma=self.adaptive_sigma,
                kp_offset_radius=self.kp_offset_radius,
                defined_mask=def_mask,
                center_keypoint_indices=self.center_keypoint_indices,
                unbiased_gaussian=self.unbiased_gaussian,
                center_mode=self.center_mode,
                kp_offset_max=self.kp_offset_max,
            )
        return {
            "image": x_tensor,
            "targets": targets,
            "frame_index": sample.frame_index,
        }
