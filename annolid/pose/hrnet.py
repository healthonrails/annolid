"""Annolid Top-Down HRNet-W32, FastPose-TopDown, Cascade & Cross-Arch Distillation.

Implements a faithful, hardware-aware reproduction of SuperAnimal Top-Down HRNet-W32
(Ye et al., Nature Communications 2024, arXiv:2203.07436) alongside lightweight
FastPose-TopDown crop refiners (ResNet-18, ShuffleNetV2, HRNet-W18-Small-v2),
detector-free ``FastPose -> TopDown`` cascades, and cross-architecture
``HRNet-W32 -> Single-Stage FastPose`` panoptic distillation.

Key capabilities:
1. Exact unbiased affine bounding-box cropping & inverse projection (zero pixel drift).
2. True 29.3M-param ``HRNet-W32`` (with optional multi-scale stage-4 fusion) and
   compact ``resnet18`` / ``shufflenet_v2`` / ``hrnet_w18_small_v2`` crop models,
   all supporting algebraic ``Conv+BN`` fusion, ONNX FP32 export, and per-channel INT8.
3. Exact three-state keypoint gradient masking (SuperAnimal Eq. 1: ``v == -1`` masked
   with exact zero gradient) + unbiased Gaussian heatmaps.
4. DARK quadratic Taylor sub-pixel decoding + exact Flip-TTA heatmap ensembling.
5. Memory-replay continual fine-tuning with automatic BatchNorm stat freezing (<64 samples).
6. ``distill_panoptic_samples_from_topdown`` to complete missing ``v == -1`` panoptic
   labels across multi-lab training corpora for single-stage FastPose v2.4.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import logging
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import PoseSample, normalize_rgb_to_chw
from annolid.pose.model import (
    ConvBNAct,
    SPPFBlock,
    _HRNetEncoder,
    _ResNet18TruncatedEncoder,
    _ShuffleNetV2TruncatedEncoder,
)
from annolid.pose.panoptic import (
    _freeze_batchnorm_stats,
    canonicalize_keypoint_name,
    compute_balanced_group_weights,
)
from annolid.pose.predictor import _optimal_ort_cpu_threads
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

logger = logging.getLogger(__name__)

__all__ = [
    "TopDownPoseConfig",
    "TopDownTrainConfig",
    "TopDownTrainResult",
    "TopDownCropInstance",
    "TopDownPoseNet",
    "TopDownHeatmapLoss",
    "TopDownPosePredictor",
    "CascadePosePredictor",
    "bbox_from_keypoints",
    "get_affine_transform",
    "apply_affine_points",
    "decode_heatmaps_dark_np",
    "extract_topdown_crop_instances",
    "load_topdown_init_weights",
    "build_topdown_memory_replay_instances",
    "train_topdown_pose",
    "export_topdown_onnx",
    "quantize_topdown_onnx_int8",
    "distill_panoptic_samples_from_topdown",
]


@dataclass(frozen=True)
class TopDownPoseConfig:
    """Architecture configuration for :class:`TopDownPoseNet`."""

    num_keypoints: int
    backbone: str = (
        "hrnet_w32"  # "hrnet_w32" | "hrnet_w18_small_v2" | "resnet18" | "shufflenet_v2"
    )
    input_size: Tuple[int, int] = (256, 256)  # (height, width)
    heatmap_stride: int = 4  # 4 -> 64x64 for 256x256 (exact HRNet / SuperAnimal)
    in_channels: int = 3
    pretrained: bool = False
    fuse_multiscale: bool = False  # True -> fuse all 4 HRNet stage-4 scales at stride 4
    padding_scale: float = 1.25  # standard MMPose / SuperAnimal bbox expansion
    keypoint_names: Tuple[str, ...] = ()
    skeleton_edges: Tuple[Tuple[int, int], ...] = ()
    symmetry_pairs: Tuple[Tuple[int, int], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_keypoints": int(self.num_keypoints),
            "backbone": str(self.backbone),
            "input_size": [int(self.input_size[0]), int(self.input_size[1])],
            "heatmap_stride": int(self.heatmap_stride),
            "in_channels": int(self.in_channels),
            "pretrained": bool(self.pretrained),
            "fuse_multiscale": bool(self.fuse_multiscale),
            "padding_scale": float(self.padding_scale),
            "keypoint_names": list(self.keypoint_names),
            "skeleton_edges": [[int(a), int(b)] for a, b in self.skeleton_edges],
            "symmetry_pairs": [[int(a), int(b)] for a, b in self.symmetry_pairs],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TopDownPoseConfig":
        raw_sz = data.get("input_size") or [256, 256]
        return cls(
            num_keypoints=int(data["num_keypoints"]),
            backbone=str(data.get("backbone", "hrnet_w32")),
            input_size=(int(raw_sz[0]), int(raw_sz[1])),
            heatmap_stride=int(data.get("heatmap_stride", 4)),
            in_channels=int(data.get("in_channels", 3)),
            pretrained=bool(data.get("pretrained", False)),
            fuse_multiscale=bool(data.get("fuse_multiscale", False)),
            padding_scale=float(data.get("padding_scale", 1.25)),
            keypoint_names=tuple(str(k) for k in (data.get("keypoint_names") or ())),
            skeleton_edges=tuple(
                (int(e[0]), int(e[1])) for e in (data.get("skeleton_edges") or ())
            ),
            symmetry_pairs=tuple(
                (int(p[0]), int(p[1])) for p in (data.get("symmetry_pairs") or ())
            ),
        )


@dataclass
class TopDownTrainConfig:
    """Training hyperparameters for Top-Down HRNet-W32 / FastPose-TopDown."""

    backbone: str = "hrnet_w32"
    pretrained: bool = True
    fuse_multiscale: bool = False
    input_size: Tuple[int, int] = (256, 256)
    heatmap_stride: int = 4
    heatmap_sigma: float = 2.0
    padding_scale: float = 1.25
    epochs: int = 30
    batch_size: int = 32
    lr: float = 5.0e-4
    backbone_lr_mult: float = 0.5
    weight_decay: float = 1.0e-4
    warmup_epochs: int = 2
    scheduler: str = "cosine"  # "cosine" | "multistep"
    ema_decay: float = 0.995
    ema_every: int = 2
    grad_clip: float = 5.0
    amp_dtype: Optional[str] = None  # None | "bfloat16" | "float16" (MPS/CUDA)
    device: str = "auto"
    seed: int = 42
    num_workers: int = 0
    val_interval: int = 2
    export_onnx: bool = True
    save_last_checkpoint: bool = True
    # Panoptic / continual fine-tuning options (SuperAnimal protocol):
    init_weights: Optional[str] = None
    init_mode: str = "finetune"  # "finetune" | "transfer"
    keypoint_map: Optional[Dict[str, str]] = None
    memory_replay: bool = False
    replay_threshold: float = 0.55
    freeze_bn_stats: Optional[bool] = None  # None -> auto-True when N < 64
    balanced_group_sampling: bool = True
    balanced_group_power: float = 0.5
    defined_occluded_weight: float = 0.0
    # Augmentations (AP-10K / SuperAnimal top-down protocol):
    rotation_deg: float = 180.0
    scale_range: Tuple[float, float] = (0.70, 1.30)
    shift_frac: float = 0.08
    hflip_prob: float = 0.5
    vflip_prob: float = 0.5
    half_body_prob: float = 0.25
    brightness_jitter: float = 0.22
    contrast_jitter: float = 0.22
    gamma_jitter: float = 0.22
    polarity_invert_prob: float = 0.0
    bg_washout_prob: float = 0.0
    select_best_on_val: bool = True


@dataclass
class TopDownTrainResult:
    """Artifacts & summary metrics from :func:`train_topdown_pose`."""

    output_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    onnx_path: Optional[Path]
    pose_schema_path: Path
    config: TopDownPoseConfig
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    best_val_pck_norm: Optional[float]
    train_seconds: float
    num_parameters: int
    history: Tuple[Dict[str, float], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "best_checkpoint": str(self.best_checkpoint),
            "last_checkpoint": str(self.last_checkpoint),
            "onnx_path": str(self.onnx_path) if self.onnx_path is not None else None,
            "pose_schema_path": str(self.pose_schema_path),
            "config": self.config.to_dict(),
            "epochs_trained": int(self.epochs_trained),
            "best_epoch": int(self.best_epoch),
            "best_val_loss": float(self.best_val_loss),
            "best_val_pck_norm": self.best_val_pck_norm,
            "train_seconds": round(float(self.train_seconds), 3),
            "num_parameters": int(self.num_parameters),
            "history": list(self.history),
        }


@dataclass
class TopDownCropInstance:
    """One cropped animal instance for top-down training/evaluation."""

    image_path: Optional[Path]
    frame_index: int
    instance_index: int
    bbox_xyxy: Tuple[float, float, float, float]
    keypoints_xyv: np.ndarray  # (K, 3) float32 in original image pixels
    defined_mask: Optional[np.ndarray] = None  # (K,) float32 (1=defined, 0=undefined)
    source_group: str = "default"
    image_rgb: Optional[np.ndarray] = None


def bbox_from_keypoints(
    kps_xyv: np.ndarray,
    *,
    image_hw: Optional[Tuple[int, int]] = None,
    min_size: float = 24.0,
    expand_margin: float = 0.12,
) -> Tuple[float, float, float, float]:
    """Compute a tight, non-degenerate ``(x1, y1, x2, y2)`` bounding box from keypoints."""
    arr = np.asarray(kps_xyv, dtype=np.float32)
    vis = (arr[:, 2] > 0.0) & np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    if not np.any(vis):
        if image_hw is not None:
            return (0.0, 0.0, float(image_hw[1]), float(image_hw[0]))
        return (0.0, 0.0, float(min_size), float(min_size))
    xs = arr[vis, 0]
    ys = arr[vis, 1]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    w = max(float(min_size), x2 - x1)
    h = max(float(min_size), y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    w *= 1.0 + 2.0 * float(expand_margin)
    h *= 1.0 + 2.0 * float(expand_margin)
    bx1, by1 = cx - 0.5 * w, cy - 0.5 * h
    bx2, by2 = cx + 0.5 * w, cy + 0.5 * h
    if image_hw is not None:
        ih, iw = float(image_hw[0]), float(image_hw[1])
        bx1 = max(0.0, min(iw - 1.0, bx1))
        by1 = max(0.0, min(ih - 1.0, by1))
        bx2 = max(bx1 + 2.0, min(iw, bx2))
        by2 = max(by1 + 2.0, min(ih, by2))
    return (float(bx1), float(by1), float(bx2), float(by2))


def get_affine_transform(
    bbox_xyxy: Tuple[float, float, float, float],
    output_hw: Tuple[int, int],
    *,
    padding_scale: float = 1.25,
    scale_mult: float = 1.0,
    rot_deg: float = 0.0,
    shift_xy_frac: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact unbiased UDP 2x3 affine matrix (src -> crop) and its analytical inverse.

    Uses exact pixel-center alignment ``[(W-1)/2, (H-1)/2]`` so horizontal flipping in crop
    space is strictly zero-bias (no 1-pixel shift artifact during Flip-TTA).
    """
    out_h, out_w = int(output_hw[0]), int(output_hw[1])
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = max(16.0, x2 - x1) * float(padding_scale) * float(scale_mult)
    bh = max(16.0, y2 - y1) * float(padding_scale) * float(scale_mult)

    aspect = float(out_w) / float(max(1, out_h))
    if bw > aspect * bh:
        bh = bw / aspect
    else:
        bw = bh * aspect

    cx += float(shift_xy_frac[0]) * bw
    cy += float(shift_xy_frac[1]) * bh

    rad = math.radians(float(rot_deg))
    c_r, s_r = math.cos(rad), math.sin(rad)

    # Three anchor points: center, right half-span, bottom half-span.
    rx, ry = 0.5 * bw * c_r, 0.5 * bw * s_r
    dx, dy = -0.5 * bh * s_r, 0.5 * bh * c_r

    src_pts = np.array(
        [
            [cx, cy],
            [cx + rx, cy + ry],
            [cx + dx, cy + dy],
        ],
        dtype=np.float32,
    )
    dst_cx = 0.5 * float(out_w - 1)
    dst_cy = 0.5 * float(out_h - 1)
    dst_pts = np.array(
        [
            [dst_cx, dst_cy],
            [float(out_w - 1), dst_cy],
            [dst_cx, float(out_h - 1)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getAffineTransform(src_pts, dst_pts)
    inv = cv2.getAffineTransform(dst_pts, src_pts)
    return mat.astype(np.float32), inv.astype(np.float32)


def apply_affine_points(pts_xy: np.ndarray, mat_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine transform to ``(..., 2)`` coordinates."""
    pts = np.asarray(pts_xy, dtype=np.float32)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 2)
    ones = np.ones((flat.shape[0], 1), dtype=np.float32)
    hom = np.concatenate([flat, ones], axis=1)
    out = hom @ np.asarray(mat_2x3, dtype=np.float32).T
    return out.reshape(orig_shape)


def _draw_unbiased_gaussian(
    hm: np.ndarray,
    cx: float,
    cy: float,
    sigma: float,
) -> None:
    """Draw a continuous-centered (UDP unbiased) 2D Gaussian onto ``hm`` in-place."""
    h, w = hm.shape
    radius = int(math.ceil(3.0 * float(sigma)))
    x0 = max(0, int(math.floor(cx)) - radius)
    x1 = min(w - 1, int(math.ceil(cx)) + radius)
    y0 = max(0, int(math.floor(cy)) - radius)
    y1 = min(h - 1, int(math.ceil(cy)) + radius)
    if x0 > x1 or y0 > y1:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float32) - float(cx)
    ys = np.arange(y0, y1 + 1, dtype=np.float32) - float(cy)
    inv_2s2 = 0.5 / max(1e-6, float(sigma) * float(sigma))
    g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) * inv_2s2)
    hm[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(hm[y0 : y1 + 1, x0 : x1 + 1], g)


def decode_heatmaps_dark_np(
    heatmaps: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    use_dark: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ``(B, K, H_hm, W_hm)`` heatmaps to crop-space ``(B, K, 2)`` coords & ``(B, K)`` scores.

    Combines vectorized DARK quadratic Taylor expansion in log-heatmap space around each
    argmax peak with a fallback to quarter-pixel neighbor refinement when the local
    Hessian is ill-conditioned. Uses exact UDP pixel-center mapping
    ``coord_px = coord_hm * (W_in - 1) / (W_hm - 1)``.
    """
    hm = np.asarray(heatmaps, dtype=np.float32)
    b, k, hh, ww = hm.shape
    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    sx = float(max(1, in_w - 1)) / float(max(1, ww - 1))
    sy = float(max(1, in_h - 1)) / float(max(1, hh - 1))

    flat = hm.reshape(b, k, -1)
    idx = np.argmax(flat, axis=-1)  # (B, K)
    maxvals = np.take_along_axis(flat, idx[..., None], axis=-1)[..., 0]
    scores = np.clip(maxvals, 0.0, 1.0).astype(np.float32)

    ys_i = (idx // ww).astype(np.int64)
    xs_i = (idx % ww).astype(np.int64)
    fx = xs_i.astype(np.float64)
    fy = ys_i.astype(np.float64)

    interior = (xs_i >= 1) & (xs_i < ww - 1) & (ys_i >= 1) & (ys_i < hh - 1)
    if np.any(interior):
        bi, ki = np.nonzero(interior)
        px = xs_i[bi, ki]
        py = ys_i[bi, ki]
        p00 = hm[bi, ki, py - 1, px - 1]
        p01 = hm[bi, ki, py - 1, px]
        p02 = hm[bi, ki, py - 1, px + 1]
        p10 = hm[bi, ki, py, px - 1]
        p11 = hm[bi, ki, py, px]
        p12 = hm[bi, ki, py, px + 1]
        p20 = hm[bi, ki, py + 1, px - 1]
        p21 = hm[bi, ki, py + 1, px]
        p22 = hm[bi, ki, py + 1, px + 1]
        fb_x = 0.25 * np.sign(p12 - p10)
        fb_y = 0.25 * np.sign(p21 - p01)
        if bool(use_dark):
            l00 = np.log(np.maximum(p00, 1e-6))
            l01 = np.log(np.maximum(p01, 1e-6))
            l02 = np.log(np.maximum(p02, 1e-6))
            l10 = np.log(np.maximum(p10, 1e-6))
            l11 = np.log(np.maximum(p11, 1e-6))
            l12 = np.log(np.maximum(p12, 1e-6))
            l20 = np.log(np.maximum(p20, 1e-6))
            l21 = np.log(np.maximum(p21, 1e-6))
            l22 = np.log(np.maximum(p22, 1e-6))
            dx = 0.5 * (l12 - l10)
            dy = 0.5 * (l21 - l01)
            dxx = l12 - 2.0 * l11 + l10
            dyy = l21 - 2.0 * l11 + l01
            dxy = 0.25 * (l22 - l20 - l02 + l00)
            det = dxx * dyy - dxy * dxy
            ok_h = (p11 > 1e-4) & (dxx < -1e-5) & (dyy < -1e-5) & (det > 1e-6)
            safe_det = np.where(ok_h, det, 1.0)
            off_x = -(dyy * dx - dxy * dy) / safe_det
            off_y = -(-dxy * dx + dxx * dy) / safe_det
            ok = ok_h & (np.abs(off_x) <= 0.75) & (np.abs(off_y) <= 0.75)
            fx[bi, ki] += np.where(ok, np.clip(off_x, -0.5, 0.5), fb_x)
            fy[bi, ki] += np.where(ok, np.clip(off_y, -0.5, 0.5), fb_y)
        else:
            fx[bi, ki] += fb_x
            fy[bi, ki] += fb_y

    coords = np.stack([fx * sx, fy * sy], axis=-1).astype(np.float32)
    return coords, scores


class TopDownPoseNet(nn.Module):
    """Unified Top-Down Pose Network supporting HRNet-W32 & lightweight FastPose backbones."""

    def __init__(self, config: TopDownPoseConfig) -> None:
        super().__init__()
        self.config = config
        bb = str(config.backbone or "hrnet_w32").strip().lower()
        self.backbone_name = bb

        if bb in {"hrnet_w32", "hrnet_w18_small_v2", "hrnet_w18"}:
            self.encoder: nn.Module = _HRNetEncoder(
                arch=bb,
                pretrained=bool(config.pretrained),
                in_channels=int(config.in_channels),
            )
            self._is_hrnet = True
            c4, c8, c16, c32 = self.encoder.stage4_channels
            if bool(config.fuse_multiscale):
                total_c = int(c4 + c8 + c16 + c32)
                mid_c = 128 if bb == "hrnet_w32" else 64
                self.ms_proj: Optional[nn.Module] = ConvBNAct(
                    total_c, mid_c, kernel_size=1, act=True
                )
                self.head = nn.Conv2d(mid_c, int(config.num_keypoints), kernel_size=1)
            else:
                self.ms_proj = None
                # Exact canonical HRNet-W32 / SuperAnimal final 1x1 conv on stage4[0].
                self.head = nn.Conv2d(c4, int(config.num_keypoints), kernel_size=1)
        elif bb in {"resnet18", "shufflenet_v2"}:
            self._is_hrnet = False
            self.ms_proj = None
            if bb == "resnet18":
                self.encoder = _ResNet18TruncatedEncoder(
                    pretrained=bool(config.pretrained),
                    in_channels=int(config.in_channels),
                )
                fpn_dim = 128
            else:
                self.encoder = _ShuffleNetV2TruncatedEncoder(
                    pretrained=bool(config.pretrained),
                    in_channels=int(config.in_channels),
                )
                fpn_dim = 80
            _c0, c1, c2, c3 = self.encoder.out_channels
            self.sppf = SPPFBlock(c3, pool_size=5)
            self.lat3 = ConvBNAct(c3, fpn_dim, kernel_size=1, act=False)
            self.lat2 = ConvBNAct(c2, fpn_dim, kernel_size=1, act=False)
            self.lat1 = ConvBNAct(c1, fpn_dim, kernel_size=1, act=False)
            self.smooth2 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, act=True)
            self.smooth1 = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, act=True)
            self.refine = ConvBNAct(fpn_dim, fpn_dim, kernel_size=3, act=True)
            self.head = nn.Conv2d(fpn_dim, int(config.num_keypoints), kernel_size=1)
        else:
            raise ValueError(
                f"Unsupported TopDownPoseNet backbone {config.backbone!r}; expected "
                "'hrnet_w32', 'hrnet_w18_small_v2', 'hrnet_w18', 'resnet18', or 'shufflenet_v2'."
            )

        nn.init.normal_(self.head.weight, std=0.001)
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, 0.0)
        self._is_fused = False

    def backbone_parameters(self) -> List[nn.Parameter]:
        return list(self.encoder.parameters())

    def head_parameters(self) -> List[nn.Parameter]:
        bb_ids = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return stride-4 keypoint heatmaps ``(B, K, H/4, W/4)``."""
        if self._is_hrnet:
            branches = self.encoder.forward_stage4(x)
            if self.ms_proj is not None:
                b0 = branches[0]
                b1 = F.interpolate(
                    branches[1], scale_factor=2.0, mode="bilinear", align_corners=False
                )
                b2 = F.interpolate(
                    branches[2], scale_factor=4.0, mode="bilinear", align_corners=False
                )
                b3 = F.interpolate(
                    branches[3], scale_factor=8.0, mode="bilinear", align_corners=False
                )
                feat = self.ms_proj(torch.cat([b0, b1, b2, b3], dim=1))
            else:
                feat = branches[0]
            return self.head(feat)

        _s2, s4, s8, s16 = self.encoder(x)
        s16 = self.sppf(s16)
        p16 = self.lat3(s16)
        p8 = self.smooth2(
            self.lat2(s8)
            + F.interpolate(p16, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        p4 = self.smooth1(
            self.lat1(s4)
            + F.interpolate(p8, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        return self.head(self.refine(p4))

    @torch.no_grad()
    def fuse_for_inference(self) -> "TopDownPoseNet":
        """Algebraically fold all Conv2d+BatchNorm2d layers for faster ONNX/CPU inference."""
        self.eval()
        if hasattr(self.encoder, "fuse"):
            self.encoder.fuse()
        for mod in self.modules():
            if isinstance(mod, ConvBNAct):
                mod.fuse()
        self._is_fused = True
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TopDownHeatmapLoss(nn.Module):
    """SuperAnimal-exact Keypoint Gradient Masking MSE heatmap loss (Eq. 1)."""

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        pred_hm: torch.Tensor,
        target_hm: torch.Tensor,
        target_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked joint-MSE loss.

        Args:
            pred_hm: ``(B, K, H, W)`` predicted heatmaps.
            target_hm: ``(B, K, H, W)`` Gaussian ground-truth heatmaps.
            target_weight: ``(B, K)`` binary/float mask where undefined keypoints
                (``v == -1``) have exact weight ``0.0``.
        """
        w = target_weight.to(dtype=pred_hm.dtype).unsqueeze(-1).unsqueeze(-1)
        sq = (pred_hm - target_hm.to(dtype=pred_hm.dtype)).pow(2) * w
        # Mean over spatial pixels, normalized by active weighted channels.
        per_ch = sq.mean(dim=(2, 3))
        denom = target_weight.to(dtype=pred_hm.dtype).sum().clamp_min(1.0)
        return 0.5 * per_ch.sum() / denom


def _resolve_sample_bbox_xyxy(
    sample: PoseSample,
    inst_idx: int,
    *,
    image_hw: Optional[Tuple[int, int]] = None,
    bbox_by_frame_inst: Optional[
        Dict[Tuple[int, int], Tuple[float, float, float, float]]
    ] = None,
) -> Tuple[float, float, float, float]:
    """Resolve an instance's ``(x1, y1, x2, y2)`` bbox from overrides, metadata, or keypoints."""
    if (
        bbox_by_frame_inst is not None
        and (int(sample.frame_index), int(inst_idx)) in bbox_by_frame_inst
    ):
        return bbox_by_frame_inst[(int(sample.frame_index), int(inst_idx))]
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    raw_xyxy = meta.get("bboxes_xyxy")
    if isinstance(raw_xyxy, (list, tuple)) and inst_idx < len(raw_xyxy):
        b = raw_xyxy[inst_idx]
        if (
            isinstance(b, (list, tuple))
            and len(b) == 4
            and float(b[2]) > float(b[0])
            and float(b[3]) > float(b[1])
        ):
            return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    # COCO [x, y, w, h] format populated by load_panoptic_coco_samples:
    raw_xywh = meta.get("bboxes")
    if isinstance(raw_xywh, (list, tuple)) and inst_idx < len(raw_xywh):
        b = raw_xywh[inst_idx]
        if (
            isinstance(b, (list, tuple))
            and len(b) == 4
            and float(b[2]) > 2.0
            and float(b[3]) > 2.0
        ):
            return (
                float(b[0]),
                float(b[1]),
                float(b[0]) + float(b[2]),
                float(b[1]) + float(b[3]),
            )
    ihw = image_hw
    if ihw is None and sample.image_rgb is not None:
        ihw = (int(sample.image_rgb.shape[0]), int(sample.image_rgb.shape[1]))
    return bbox_from_keypoints(sample.keypoints_xyv[inst_idx], image_hw=ihw)


def extract_topdown_crop_instances(
    samples: Sequence[PoseSample],
    *,
    bbox_by_frame_inst: Optional[
        Dict[Tuple[int, int], Tuple[float, float, float, float]]
    ] = None,
) -> List[TopDownCropInstance]:
    """Flatten multi-animal :class:`PoseSample` frames into per-instance crop records."""
    crops: List[TopDownCropInstance] = []
    for s in samples:
        if s.is_negative or s.keypoints_xyv.shape[0] == 0:
            continue
        kps_all = np.asarray(s.keypoints_xyv, dtype=np.float32)
        n_inst = kps_all.shape[0]
        for ii in range(n_inst):
            kps_i = kps_all[ii]
            if int((kps_i[:, 2] > 0.0).sum()) < 2:
                continue
            bbox = _resolve_sample_bbox_xyxy(
                s, ii, bbox_by_frame_inst=bbox_by_frame_inst
            )
            dm = (
                np.asarray(s.defined_mask, dtype=np.float32).copy()
                if s.defined_mask is not None
                else None
            )
            crops.append(
                TopDownCropInstance(
                    image_path=s.image_path,
                    frame_index=int(s.frame_index),
                    instance_index=int(ii),
                    bbox_xyxy=bbox,
                    keypoints_xyv=kps_i.copy(),
                    defined_mask=dm,
                    source_group=str(s.source_group or "default"),
                    image_rgb=s.image_rgb,
                )
            )
    return crops


class _TopDownCropDataset(Dataset):
    """PyTorch Dataset yielding affine-cropped images + masked Gaussian heatmaps."""

    def __init__(
        self,
        crops: Sequence[TopDownCropInstance],
        *,
        num_keypoints: int,
        input_hw: Tuple[int, int] = (256, 256),
        heatmap_stride: int = 4,
        heatmap_sigma: float = 2.0,
        padding_scale: float = 1.25,
        symmetry_pairs: Sequence[Tuple[int, int]] = (),
        augment: bool = True,
        rotation_deg: float = 180.0,
        scale_range: Tuple[float, float] = (0.70, 1.30),
        shift_frac: float = 0.08,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        half_body_prob: float = 0.25,
        brightness_jitter: float = 0.22,
        contrast_jitter: float = 0.22,
        gamma_jitter: float = 0.22,
        polarity_invert_prob: float = 0.0,
        bg_washout_prob: float = 0.0,
        defined_occluded_weight: float = 0.0,
        seed: int = 42,
        cache_images: bool = True,
    ) -> None:
        self.crops = list(crops)
        self.num_keypoints = int(num_keypoints)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.heatmap_stride = int(heatmap_stride)
        self.hm_hw = (
            max(1, self.input_hw[0] // self.heatmap_stride),
            max(1, self.input_hw[1] // self.heatmap_stride),
        )
        self.heatmap_sigma = float(heatmap_sigma)
        self.padding_scale = float(padding_scale)
        self.symmetry_pairs = tuple((int(a), int(b)) for a, b in symmetry_pairs)
        self.augment = bool(augment)
        self.rotation_deg = float(rotation_deg)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.shift_frac = float(shift_frac)
        self.hflip_prob = float(hflip_prob)
        self.vflip_prob = float(vflip_prob)
        self.half_body_prob = float(half_body_prob)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.gamma_jitter = float(gamma_jitter)
        self.polarity_invert_prob = float(polarity_invert_prob)
        self.bg_washout_prob = float(bg_washout_prob)
        self.defined_occluded_weight = float(defined_occluded_weight)
        self._base_seed = int(seed)
        self._epoch = 0
        self.cache_images = bool(cache_images)
        # Cache pre-cropped base patches (at padding_scale * 1.45) to keep RAM modest & fast!
        self._base_crop_cache: Dict[
            int, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]
        ] = {}

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.crops)

    def _load_base_patch(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
        if self.cache_images and idx in self._base_crop_cache:
            return self._base_crop_cache[idx]
        c = self.crops[idx]
        if c.image_rgb is not None:
            rgb = np.asarray(c.image_rgb, dtype=np.uint8)
        elif c.image_path is not None:
            bgr = cv2.imread(str(c.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {c.image_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(
                f"Crop instance {idx} has neither image_rgb nor image_path."
            )

        # Crop an expanded ROI around the animal so we only cache ~350x350 patches in RAM
        # (10x less RAM than caching full 1024x1024 frames for 4,200 instances!).
        h_img, w_img = rgb.shape[:2]
        x1, y1, x2, y2 = c.bbox_xyxy
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(32.0, max(x2 - x1, y2 - y1)) * self.padding_scale * 1.85
        rx0 = max(0, int(math.floor(cx - 0.5 * side)))
        ry0 = max(0, int(math.floor(cy - 0.5 * side)))
        rx1 = min(w_img, int(math.ceil(cx + 0.5 * side)))
        ry1 = min(h_img, int(math.ceil(cy + 0.5 * side)))
        patch = np.ascontiguousarray(rgb[ry0:ry1, rx0:rx1])
        kps_local = c.keypoints_xyv.copy()
        vis = kps_local[:, 2] > 0.0
        kps_local[vis, 0] -= float(rx0)
        kps_local[vis, 1] -= float(ry0)
        box_local = (x1 - rx0, y1 - ry0, x2 - rx0, y2 - ry0)
        if self.cache_images and len(self._base_crop_cache) < 8192:
            self._base_crop_cache[idx] = (patch, kps_local, box_local)
        return patch, kps_local, box_local

    def __getitem__(self, index: int) -> Dict[str, Any]:
        c = self.crops[index]
        patch, kps_local, box_local = self._load_base_patch(index)
        kps = kps_local.copy()
        dm = (
            c.defined_mask.copy()
            if c.defined_mask is not None
            else np.ones((self.num_keypoints,), dtype=np.float32)
        )
        bbox = box_local

        scale_mult = 1.0
        rot_deg = 0.0
        shift_xy = (0.0, 0.0)
        do_hflip = False
        do_vflip = False
        rng: Optional[np.random.Generator] = None

        if self.augment:
            h_seed = int.from_bytes(
                hashlib.blake2b(
                    f"{self._base_seed}:{self._epoch}:{index}".encode(), digest_size=8
                ).digest(),
                "little",
            )
            rng = np.random.default_rng(h_seed)

            # Optional AP-10K / SuperAnimal half-body crop augmentation
            vis_idx = np.where(kps[:, 2] > 0.0)[0]
            if (
                self.half_body_prob > 0.0
                and len(vis_idx) >= 6
                and float(rng.random()) < self.half_body_prob
            ):
                k_sub = int(rng.integers(max(3, len(vis_idx) // 2), len(vis_idx)))
                chosen = rng.choice(vis_idx, size=k_sub, replace=False)
                sub_pts = kps[chosen]
                bbox = bbox_from_keypoints(
                    sub_pts,
                    image_hw=(patch.shape[0], patch.shape[1]),
                    expand_margin=0.20,
                )

            scale_mult = float(rng.uniform(self.scale_range[0], self.scale_range[1]))
            rot_deg = float(rng.uniform(-self.rotation_deg, self.rotation_deg))
            shift_xy = (
                float(rng.uniform(-self.shift_frac, self.shift_frac)),
                float(rng.uniform(-self.shift_frac, self.shift_frac)),
            )
            do_hflip = float(rng.random()) < self.hflip_prob
            do_vflip = float(rng.random()) < self.vflip_prob

        mat, _inv = get_affine_transform(
            bbox,
            self.input_hw,
            padding_scale=self.padding_scale,
            scale_mult=scale_mult,
            rot_deg=rot_deg,
            shift_xy_frac=shift_xy,
        )
        in_h, in_w = self.input_hw
        crop_img = cv2.warpAffine(
            patch,
            mat,
            (in_w, in_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        vis_mask = kps[:, 2] > 0.0
        if np.any(vis_mask):
            kps[vis_mask, :2] = apply_affine_points(kps[vis_mask, :2], mat)

        if do_hflip:
            crop_img = np.ascontiguousarray(crop_img[:, ::-1, :])
            if np.any(vis_mask):
                kps[vis_mask, 0] = float(in_w - 1) - kps[vis_mask, 0]
            for a, b in self.symmetry_pairs:
                if 0 <= a < self.num_keypoints and 0 <= b < self.num_keypoints:
                    kps[[a, b]] = kps[[b, a]]
                    dm[[a, b]] = dm[[b, a]]
            vis_mask = kps[:, 2] > 0.0
        if do_vflip:
            crop_img = np.ascontiguousarray(crop_img[::-1, :, :])
            if np.any(vis_mask):
                kps[vis_mask, 1] = float(in_h - 1) - kps[vis_mask, 1]
            for a, b in self.symmetry_pairs:
                if 0 <= a < self.num_keypoints and 0 <= b < self.num_keypoints:
                    kps[[a, b]] = kps[[b, a]]
                    dm[[a, b]] = dm[[b, a]]

        if self.augment and rng is not None:
            img_f = crop_img.astype(np.float32)
            if self.contrast_jitter > 0.0:
                alpha = 1.0 + float(
                    rng.uniform(-self.contrast_jitter, self.contrast_jitter)
                )
                img_f = (img_f - 127.5) * alpha + 127.5
            if self.brightness_jitter > 0.0:
                beta = (
                    float(rng.uniform(-self.brightness_jitter, self.brightness_jitter))
                    * 255.0
                )
                img_f = img_f + beta
            img_f = np.clip(img_f, 0.0, 255.0)
            if self.gamma_jitter > 0.0 and float(rng.random()) < 0.7:
                gamma = math.exp(
                    float(rng.uniform(-self.gamma_jitter, self.gamma_jitter))
                )
                img_f = np.power(img_f / 255.0, gamma) * 255.0
            crop_img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
            if self.polarity_invert_prob > 0.0 or self.bg_washout_prob > 0.0:
                r_pol = float(rng.random())
                if r_pol < self.polarity_invert_prob:
                    if float(rng.random()) < 0.75:
                        inv = 255 - crop_img
                        if float(rng.random()) < 0.30:
                            g_inv = cv2.cvtColor(inv, cv2.COLOR_RGB2GRAY)
                            inv = np.repeat(g_inv[:, :, None], 3, axis=2)
                        crop_img = inv
                    else:
                        g_f = cv2.cvtColor(crop_img, cv2.COLOR_RGB2GRAY).astype(
                            np.float32
                        )
                        inv_g = 255.0 - g_f
                        gain = float(rng.uniform(0.65, 0.95))
                        bias = float(rng.uniform(12.0, 50.0))
                        out_g = np.clip(inv_g * gain + bias, 0.0, 255.0).astype(
                            np.uint8
                        )
                        crop_img = np.repeat(out_g[:, :, None], 3, axis=2)
                elif r_pol < self.polarity_invert_prob + self.bg_washout_prob:
                    gain = float(rng.uniform(0.65, 0.90))
                    floor_lift = float(rng.uniform(25.0, 68.0))
                    arr_w = crop_img.astype(np.float32)
                    if float(rng.random()) < 0.35:
                        gw = cv2.cvtColor(crop_img, cv2.COLOR_RGB2GRAY).astype(
                            np.float32
                        )
                        arr_w = np.repeat(gw[:, :, None], 3, axis=2)
                    crop_img = np.clip(arr_w * gain + floor_lift, 0.0, 255.0).astype(
                        np.uint8
                    )

        # Build unbiased UDP Gaussian target heatmaps & exact 3-state gradient mask weights.
        hh, ww = self.hm_hw
        hm = np.zeros((self.num_keypoints, hh, ww), dtype=np.float32)
        tw = np.zeros((self.num_keypoints,), dtype=np.float32)
        sx = float(max(1, ww - 1)) / float(max(1, in_w - 1))
        sy = float(max(1, hh - 1)) / float(max(1, in_h - 1))
        for ki in range(self.num_keypoints):
            if float(dm[ki]) < 0.5:
                # Undefined keypoint (v == -1): exact zero gradient!
                tw[ki] = 0.0
                continue
            if float(kps[ki, 2]) > 0.0:
                px, py = float(kps[ki, 0]), float(kps[ki, 1])
                if 0.0 <= px <= float(in_w - 1) and 0.0 <= py <= float(in_h - 1):
                    _draw_unbiased_gaussian(
                        hm[ki], px * sx, py * sy, self.heatmap_sigma
                    )
                    tw[ki] = 1.0
                else:
                    tw[ki] = self.defined_occluded_weight
            else:
                tw[ki] = self.defined_occluded_weight

        return {
            "image": torch.from_numpy(normalize_rgb_to_chw(crop_img)),
            "target_hm": torch.from_numpy(hm),
            "target_weight": torch.from_numpy(tw),
            "kps_crop": torch.from_numpy(kps),
        }


def load_topdown_init_weights(
    model: TopDownPoseNet,
    init_weights: str | Path,
    *,
    init_mode: str = "finetune",
    keypoint_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Load pretrained :class:`TopDownPoseNet` weights with automatic keypoint-head slicing."""
    ckpt = Path(init_weights).expanduser().resolve()
    payload = safe_torch_load(ckpt, map_location="cpu")
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Invalid TopDownPose checkpoint: {ckpt}")
    src_state = payload["model_state"]
    src_cfg = payload.get("config") or {}
    src_kps = [str(k) for k in (src_cfg.get("keypoint_names") or ())]
    dst_kps = list(model.config.keypoint_names)
    mode_norm = str(init_mode or "finetune").strip().lower()

    dst_state = model.state_dict()
    to_load: Dict[str, torch.Tensor] = {}
    loaded = 0
    sliced = 0
    skipped = 0

    src_canon = {canonicalize_keypoint_name(k): i for i, k in enumerate(src_kps)}
    idx_map: List[Tuple[int, int]] = []
    matched: Dict[str, str] = {}
    for di, dk in enumerate(dst_kps):
        mapped = keypoint_map.get(dk, dk) if keypoint_map else dk
        si = src_canon.get(canonicalize_keypoint_name(mapped))
        if si is not None:
            idx_map.append((di, si))
            matched[dk] = src_kps[si]

    for k, dst_t in dst_state.items():
        if mode_norm == "transfer" and k.startswith("head."):
            skipped += 1
            continue
        if k not in src_state:
            skipped += 1
            continue
        src_t = src_state[k]
        if tuple(src_t.shape) == tuple(dst_t.shape) and (
            not k.startswith("head.") or (src_kps == dst_kps and not keypoint_map)
        ):
            to_load[k] = src_t.to(dtype=dst_t.dtype)
            loaded += 1
        elif k.startswith("head.") and idx_map:
            new_t = dst_t.clone()
            for di, si in idx_map:
                if di < new_t.shape[0] and si < src_t.shape[0]:
                    new_t[di] = src_t[si].to(dtype=dst_t.dtype)
            to_load[k] = new_t
            sliced += 1
        else:
            skipped += 1

    model.load_state_dict(to_load, strict=False)
    return {
        "checkpoint": str(ckpt),
        "init_mode": mode_norm,
        "loaded_tensors": loaded,
        "sliced_tensors": sliced,
        "skipped_tensors": skipped,
        "matched_keypoints": matched,
    }


def _create_topdown_ort_session(
    onnx_path: Path,
    *,
    ort_provider: str = "auto",
    ort_num_threads: Optional[int] = None,
    ort_allow_spinning: Optional[bool] = None,
) -> Tuple[Any, str]:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = (
        max(1, int(ort_num_threads))
        if ort_num_threads is not None
        else _optimal_ort_cpu_threads()
    )
    sess_opts.inter_op_num_threads = 1
    if ort_allow_spinning is not None:
        sess_opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if ort_allow_spinning else "0"
        )
    avail = set(ort.get_available_providers())
    req = str(ort_provider or "auto").strip().lower()
    if req == "cpu":
        providers = ["CPUExecutionProvider"]
    elif req == "coreml" and "CoreMLExecutionProvider" in avail:
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif req == "cuda" and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif req == "auto":
        providers = []
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
    else:
        providers = ["CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=providers
        )
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        import warnings

        warnings.warn(
            f"ONNX Runtime provider(s) {providers} failed on {Path(onnx_path).name} "
            f"({exc}); falling back to CPUExecutionProvider.",
            RuntimeWarning,
            stacklevel=2,
        )
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return sess, str(active)


class TopDownPosePredictor:
    """High-speed PyTorch / ONNX Runtime predictor for :class:`TopDownPoseNet` (with Flip-TTA)."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        ort_provider: str = "auto",
        ort_num_threads: Optional[int] = None,
        ort_allow_spinning: Optional[bool] = None,
        flip_tta: bool = True,
        use_dark: bool = True,
        kp_threshold: float = 0.0,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"TopDownPose weights not found: {self.weights_path}"
            )
        self.flip_tta = bool(flip_tta)
        self.use_dark = bool(use_dark)
        self.kp_threshold = float(kp_threshold)
        b_norm = str(backend or "auto").strip().lower()
        if b_norm == "auto":
            b_norm = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "torch"
        self.backend = b_norm

        self._torch_model: Optional[TopDownPoseNet] = None
        self._torch_device: Optional[torch.device] = None
        self._ort_session: Optional[Any] = None
        self._ort_input_name: str = "images"

        if self.backend == "onnx":
            meta_path = self.weights_path.with_suffix(".json")
            if not meta_path.is_file():
                # Fallback to sibling best.json when loading quantized INT8 ONNX
                alt = self.weights_path.with_name("best.json")
                if alt.is_file():
                    meta_path = alt
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Missing sidecar metadata JSON for ONNX TopDown model: {meta_path}"
                )
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.config = TopDownPoseConfig.from_dict(meta["config"])
            self._ort_session, self.active_provider = _create_topdown_ort_session(
                self.weights_path,
                ort_provider=ort_provider,
                ort_num_threads=ort_num_threads,
                ort_allow_spinning=ort_allow_spinning,
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
        else:
            from annolid.pose.trainer import resolve_torch_device

            payload = safe_torch_load(self.weights_path, map_location="cpu")
            self.config = TopDownPoseConfig.from_dict(payload["config"])
            self._torch_device = resolve_torch_device(device)
            model = TopDownPoseNet(self.config)
            model.load_state_dict(payload["model_state"])
            model.fuse_for_inference()
            model.to(self._torch_device).eval()
            self._torch_model = model
            self.active_provider = f"torch:{self._torch_device.type}"

        self._sym_pairs = list(self.config.symmetry_pairs)

    def _forward_batch_np(self, x_nchw: np.ndarray) -> np.ndarray:
        if self.backend == "onnx":
            assert self._ort_session is not None
            return np.asarray(
                self._ort_session.run(None, {self._ort_input_name: x_nchw})[0],
                dtype=np.float32,
            )
        assert self._torch_model is not None and self._torch_device is not None
        with torch.inference_mode():
            t = torch.from_numpy(x_nchw).to(self._torch_device)
            hm = self._torch_model(t)
            return hm.detach().cpu().numpy().astype(np.float32, copy=False)

    def predict_crops_rgb(
        self,
        images_rgb: Sequence[np.ndarray],
        bboxes_xyxy: Sequence[Tuple[float, float, float, float]],
        *,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict full-frame ``(N, K, 2)`` coordinates & ``(N, K)`` scores for ``N`` crops."""
        n = len(images_rgb)
        k = int(self.config.num_keypoints)
        if n == 0:
            return np.zeros((0, k, 2), dtype=np.float32), np.zeros(
                (0, k), dtype=np.float32
            )
        in_h, in_w = self.config.input_size
        all_coords = np.zeros((n, k, 2), dtype=np.float32)
        all_scores = np.zeros((n, k), dtype=np.float32)
        bs = max(1, int(batch_size))

        for start in range(0, n, bs):
            end = min(n, start + bs)
            batch_x: List[np.ndarray] = []
            invs: List[np.ndarray] = []
            for i in range(start, end):
                mat, inv = get_affine_transform(
                    bboxes_xyxy[i],
                    self.config.input_size,
                    padding_scale=self.config.padding_scale,
                )
                crop = cv2.warpAffine(
                    images_rgb[i],
                    mat,
                    (in_w, in_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(114, 114, 114),
                )
                batch_x.append(normalize_rgb_to_chw(crop))
                invs.append(inv)
            x_np = np.stack(batch_x, axis=0).astype(np.float32, copy=False)
            hm = self._forward_batch_np(x_np)
            if self.flip_tta:
                x_flip = np.ascontiguousarray(x_np[:, :, :, ::-1])
                hm_f = self._forward_batch_np(x_flip)
                hm_f = np.ascontiguousarray(hm_f[:, :, :, ::-1])
                if self._sym_pairs:
                    hm_perm = hm_f.copy()
                    for a, b in self._sym_pairs:
                        if 0 <= a < k and 0 <= b < k:
                            hm_perm[:, a] = hm_f[:, b]
                            hm_perm[:, b] = hm_f[:, a]
                    hm_f = hm_perm
                hm = 0.5 * (hm + hm_f)

            crop_xy, sc = decode_heatmaps_dark_np(
                hm, input_hw=self.config.input_size, use_dark=self.use_dark
            )
            for bi in range(end - start):
                all_coords[start + bi] = apply_affine_points(crop_xy[bi], invs[bi])
                all_scores[start + bi] = sc[bi]
        return all_coords, all_scores

    def predict_samples_with_gt_bboxes(
        self,
        samples: Sequence[PoseSample],
        *,
        batch_size: int = 32,
        bbox_by_frame_inst: Optional[
            Dict[Tuple[int, int], Tuple[float, float, float, float]]
        ] = None,
    ) -> Tuple[PoseDataset, Dict[str, float]]:
        """Evaluate on ``PoseSample``s using GT/provided bboxes (exact SuperAnimal Table S1 protocol)."""
        t0 = time.perf_counter()
        kp_names = list(self.config.keypoint_names)
        frames_out: List[PoseFrame] = []
        n_crops = 0
        for s in samples:
            if s.is_negative or s.keypoints_xyv.shape[0] == 0:
                frames_out.append(
                    PoseFrame(frame_index=int(s.frame_index), instances=[])
                )
                continue
            if s.image_rgb is not None:
                rgb = np.asarray(s.image_rgb, dtype=np.uint8)
            elif s.image_path is not None:
                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {s.image_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                raise ValueError("PoseSample missing both image_rgb and image_path.")
            n_inst = int(s.keypoints_xyv.shape[0])
            bboxes: List[Tuple[float, float, float, float]] = [
                _resolve_sample_bbox_xyxy(
                    s,
                    ii,
                    image_hw=(rgb.shape[0], rgb.shape[1]),
                    bbox_by_frame_inst=bbox_by_frame_inst,
                )
                for ii in range(n_inst)
            ]
            coords, scores = self.predict_crops_rgb(
                [rgb] * n_inst, bboxes, batch_size=batch_size
            )
            n_crops += n_inst
            insts: List[PoseInstance] = []
            for ii in range(n_inst):
                kdict: Dict[str, PosePoint] = {}
                for ki, kname in enumerate(kp_names):
                    sc_v = float(scores[ii, ki])
                    if sc_v >= self.kp_threshold:
                        kdict[kname] = PosePoint(
                            x=float(coords[ii, ki, 0]),
                            y=float(coords[ii, ki, 1]),
                            visibility=int(KeypointVisibility.VISIBLE),
                            score=sc_v,
                        )
                insts.append(
                    PoseInstance(
                        instance_name=f"animal_{ii + 1}",
                        keypoints=kdict,
                        score=float(np.mean(scores[ii])),
                        is_predicted=True,
                    )
                )
            frames_out.append(
                PoseFrame(frame_index=int(s.frame_index), instances=insts)
            )
        elapsed = max(1e-9, time.perf_counter() - t0)
        pds = PoseDataset(
            frames=frames_out,
            keypoints=kp_names,
            edges=[
                (kp_names[a], kp_names[b])
                for a, b in self.config.skeleton_edges
                if 0 <= a < len(kp_names) and 0 <= b < len(kp_names)
            ],
            symmetry_pairs=[
                (kp_names[a], kp_names[b])
                for a, b in self.config.symmetry_pairs
                if 0 <= a < len(kp_names) and 0 <= b < len(kp_names)
            ],
            multi_animal=True,
        )
        return pds, {
            "num_frames": float(len(samples)),
            "num_crops": float(n_crops),
            "elapsed_seconds": float(elapsed),
            "fps": float(len(samples)) / elapsed,
            "crops_per_second": float(n_crops) / elapsed,
        }


class CascadePosePredictor:
    """Detector-free ``FastPose -> TopDown`` cascade (zero GT bounding boxes needed).

    Stage 1 runs a single-pass ``FastPosePredictor`` (e.g., 0.96 MB ShuffleNet or 3.40 MB R18)
    to detect all animal instances and derive tight bounding boxes in O(1) time.
    Stage 2 batches all detected animal crops through a ``TopDownPosePredictor`` (e.g.,
    ``HRNet-W32`` or ``FastPose-TopDown-r18``) for high-precision 256x256 keypoint refinement.
    """

    def __init__(
        self,
        detector: Any,  # FastPosePredictor
        refiner: TopDownPosePredictor,
        *,
        box_expand_margin: float = 0.14,
        min_box_size: float = 28.0,
    ) -> None:
        self.detector = detector
        self.refiner = refiner
        self.box_expand_margin = float(box_expand_margin)
        self.min_box_size = float(min_box_size)

    def predict_samples(
        self,
        samples: Sequence[PoseSample],
        *,
        det_batch_size: int = 8,
        crop_batch_size: int = 32,
    ) -> Tuple[PoseDataset, Dict[str, float]]:
        t0 = time.perf_counter()
        det_ds, _det_timing = self.detector.predict_samples(
            samples, batch_size=det_batch_size
        )
        det_by_f = {int(f.frame_index): f for f in det_ds.frames}
        kp_names = list(self.refiner.config.keypoint_names)
        frames_out: List[PoseFrame] = []
        n_crops = 0

        for s in samples:
            f_det = det_by_f.get(int(s.frame_index))
            if f_det is None or not f_det.instances:
                frames_out.append(
                    PoseFrame(frame_index=int(s.frame_index), instances=[])
                )
                continue
            if s.image_rgb is not None:
                rgb = np.asarray(s.image_rgb, dtype=np.uint8)
            elif s.image_path is not None:
                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {s.image_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                raise ValueError("PoseSample missing both image_rgb and image_path.")

            bboxes: List[Tuple[float, float, float, float]] = []
            det_scores: List[float] = []
            for inst in f_det.instances:
                pts = [
                    (float(pt.x), float(pt.y), 2.0)
                    for pt in inst.keypoints.values()
                    if pt.is_valid and float(pt.score or 0.0) >= 0.08
                ]
                if not pts:
                    pts = [
                        (float(pt.x), float(pt.y), 2.0)
                        for pt in inst.keypoints.values()
                        if pt.is_valid
                    ]
                if len(pts) < 2:
                    continue
                bboxes.append(
                    bbox_from_keypoints(
                        np.asarray(pts, dtype=np.float32),
                        image_hw=(rgb.shape[0], rgb.shape[1]),
                        min_size=self.min_box_size,
                        expand_margin=self.box_expand_margin,
                    )
                )
                det_scores.append(float(inst.score or 0.5))

            if not bboxes:
                frames_out.append(
                    PoseFrame(frame_index=int(s.frame_index), instances=[])
                )
                continue

            coords, scores = self.refiner.predict_crops_rgb(
                [rgb] * len(bboxes), bboxes, batch_size=crop_batch_size
            )
            n_crops += len(bboxes)
            insts: List[PoseInstance] = []
            for ii in range(len(bboxes)):
                kdict: Dict[str, PosePoint] = {}
                for ki, kname in enumerate(kp_names):
                    sc_v = float(scores[ii, ki])
                    if sc_v >= self.refiner.kp_threshold:
                        kdict[kname] = PosePoint(
                            x=float(coords[ii, ki, 0]),
                            y=float(coords[ii, ki, 1]),
                            visibility=int(KeypointVisibility.VISIBLE),
                            score=sc_v,
                        )
                insts.append(
                    PoseInstance(
                        instance_name=f"animal_{ii + 1}",
                        keypoints=kdict,
                        score=float(
                            math.sqrt(
                                max(1e-6, det_scores[ii])
                                * max(1e-6, float(np.mean(scores[ii])))
                            )
                        ),
                        is_predicted=True,
                    )
                )
            frames_out.append(
                PoseFrame(frame_index=int(s.frame_index), instances=insts)
            )

        elapsed = max(1e-9, time.perf_counter() - t0)
        pds = PoseDataset(
            frames=frames_out,
            keypoints=kp_names,
            edges=[
                (kp_names[a], kp_names[b])
                for a, b in self.refiner.config.skeleton_edges
                if 0 <= a < len(kp_names) and 0 <= b < len(kp_names)
            ],
            symmetry_pairs=[
                (kp_names[a], kp_names[b])
                for a, b in self.refiner.config.symmetry_pairs
                if 0 <= a < len(kp_names) and 0 <= b < len(kp_names)
            ],
            multi_animal=True,
        )
        return pds, {
            "num_frames": float(len(samples)),
            "num_crops": float(n_crops),
            "elapsed_seconds": float(elapsed),
            "fps": float(len(samples)) / elapsed,
        }


def build_topdown_memory_replay_instances(
    crops: Sequence[TopDownCropInstance],
    *,
    init_weights: str | Path,
    target_schema: PoseSchema,
    device: str = "auto",
    replay_threshold: float = 0.55,
    batch_size: int = 32,
    keypoint_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[TopDownCropInstance], Dict[str, Any]]:
    """SuperAnimal Memory Replay for Top-Down HRNet-W32 / FastPose-TopDown.

    Runs frozen zero-shot Flip-TTA teacher inference on target animal crops and fills
    undefined (``defined_mask == 0``) panoptic keypoints above ``replay_threshold``,
    preserving all user ground-truth annotations bit-for-bit untouched.
    """
    predictor = TopDownPosePredictor(
        init_weights, backend="torch", device=device, flip_tta=True, kp_threshold=0.0
    )
    tgt_kps = list(target_schema.keypoints)
    src_kps = list(predictor.config.keypoint_names)
    src_idx = {canonicalize_keypoint_name(k): i for i, k in enumerate(src_kps)}
    k_tgt = len(tgt_kps)

    need_idx = [
        i
        for i, c in enumerate(crops)
        if c.defined_mask is not None and float(c.defined_mask.min()) < 0.5
    ]
    if not need_idx:
        return list(crops), {
            "crops_checked": 0,
            "crops_replayed": 0,
            "slots_replayed": 0,
        }

    # Load RGBs & run batched Flip-TTA teacher inference.
    rgbs: List[np.ndarray] = []
    boxes: List[Tuple[float, float, float, float]] = []
    for i in need_idx:
        c = crops[i]
        if c.image_rgb is not None:
            rgb = np.asarray(c.image_rgb, dtype=np.uint8)
        elif c.image_path is not None:
            bgr = cv2.imread(str(c.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {c.image_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(
                "TopDownCropInstance missing both image_rgb and image_path."
            )
        rgbs.append(rgb)
        boxes.append(c.bbox_xyxy)

    pred_xy, pred_sc = predictor.predict_crops_rgb(rgbs, boxes, batch_size=batch_size)
    pred_lookup = {need_idx[j]: (pred_xy[j], pred_sc[j]) for j in range(len(need_idx))}

    out: List[TopDownCropInstance] = []
    crops_replayed = 0
    slots_replayed = 0
    for i, c in enumerate(crops):
        if i not in pred_lookup:
            out.append(c)
            continue
        pxy, psc = pred_lookup[i]
        new_kps = c.keypoints_xyv.copy()
        dm = (
            c.defined_mask.copy()
            if c.defined_mask is not None
            else np.ones((k_tgt,), dtype=np.float32)
        )
        replayed_any = False
        for ki in range(k_tgt):
            if float(dm[ki]) > 0.5:
                continue
            mapped_name = (
                keypoint_map.get(tgt_kps[ki], tgt_kps[ki])
                if keypoint_map
                else tgt_kps[ki]
            )
            si = src_idx.get(canonicalize_keypoint_name(mapped_name))
            if si is None:
                continue
            if float(psc[si]) >= float(replay_threshold) and np.all(
                np.isfinite(pxy[si])
            ):
                new_kps[ki, 0] = float(pxy[si, 0])
                new_kps[ki, 1] = float(pxy[si, 1])
                new_kps[ki, 2] = 2.0
                dm[ki] = 1.0
                replayed_any = True
                slots_replayed += 1
        if replayed_any:
            crops_replayed += 1
        out.append(
            TopDownCropInstance(
                image_path=c.image_path,
                frame_index=c.frame_index,
                instance_index=c.instance_index,
                bbox_xyxy=c.bbox_xyxy,
                keypoints_xyv=new_kps,
                defined_mask=dm,
                source_group=c.source_group,
                image_rgb=c.image_rgb,
            )
        )
    return out, {
        "crops_checked": len(need_idx),
        "crops_replayed": int(crops_replayed),
        "slots_replayed": int(slots_replayed),
        "replay_threshold": float(replay_threshold),
    }


def distill_panoptic_samples_from_topdown(
    samples: Sequence[PoseSample],
    teacher: TopDownPosePredictor,
    target_schema: PoseSchema,
    *,
    distill_threshold: float = 0.50,
    batch_size: int = 32,
) -> Tuple[List[PoseSample], Dict[str, Any]]:
    """Cross-Architecture Panoptic Distillation (``HRNet-W32 -> Single-Stage FastPose``).

    Runs a strong Top-Down teacher (e.g., reproduced SuperAnimal ``HRNet-W32`` with
    Flip-TTA) on every GT animal crop across a multi-lab training corpus and fills ONLY
    the missing undefined (``defined_mask == 0``) panoptic keypoints whose confidence
    exceeds ``distill_threshold``. All original human GT annotations stay bit-exact.

    Because single-stage ``FastPose`` trains on the resulting dense 27-kp supervision,
    it inherits ``HRNet-W32``'s cross-lab anatomical precision with zero extra test-time
    latency or parameters.
    """
    tgt_kps = list(target_schema.keypoints)
    src_kps = list(teacher.config.keypoint_names)
    src_idx = {canonicalize_keypoint_name(k): i for i, k in enumerate(src_kps)}
    k_tgt = len(tgt_kps)

    out_samples: List[PoseSample] = []
    frames_distilled = 0
    slots_filled = 0
    total_undefined_slots = 0

    # Process in frame chunks to keep peak memory small.
    chunk = 64
    for c_start in range(0, len(samples), chunk):
        sub = samples[c_start : c_start + chunk]
        crop_rgbs: List[np.ndarray] = []
        crop_boxes: List[Tuple[float, float, float, float]] = []
        crop_refs: List[Tuple[int, int]] = []  # (local_sample_idx, inst_idx)

        for si_loc, s in enumerate(sub):
            if s.is_negative or s.keypoints_xyv.shape[0] == 0:
                continue
            dm = s.defined_mask
            if dm is not None and float(dm.min()) >= 0.5:
                continue
            if s.image_rgb is not None:
                rgb = np.asarray(s.image_rgb, dtype=np.uint8)
            elif s.image_path is not None:
                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {s.image_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                continue
            for ii in range(int(s.keypoints_xyv.shape[0])):
                box = _resolve_sample_bbox_xyxy(
                    s, ii, image_hw=(rgb.shape[0], rgb.shape[1])
                )
                crop_rgbs.append(rgb)
                crop_boxes.append(box)
                crop_refs.append((si_loc, ii))

        preds_map: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        if crop_rgbs:
            pxy_all, psc_all = teacher.predict_crops_rgb(
                crop_rgbs, crop_boxes, batch_size=batch_size
            )
            for idx_c, ref in enumerate(crop_refs):
                preds_map[ref] = (pxy_all[idx_c], psc_all[idx_c])

        for si_loc, s in enumerate(sub):
            if s.is_negative or s.keypoints_xyv.shape[0] == 0 or s.defined_mask is None:
                out_samples.append(s)
                continue
            n_inst = int(s.keypoints_xyv.shape[0])
            if not all((si_loc, ii) in preds_map for ii in range(n_inst)):
                out_samples.append(s)
                continue
            new_kps = s.keypoints_xyv.copy()
            new_dm = s.defined_mask.copy()
            filled_any = False
            for ki in range(k_tgt):
                if float(new_dm[ki]) > 0.5:
                    continue
                total_undefined_slots += 1
                src_k = src_idx.get(canonicalize_keypoint_name(tgt_kps[ki]))
                if src_k is None:
                    continue
                ok_all = True
                pts_k: List[Tuple[int, float, float]] = []
                for ii in range(n_inst):
                    pxy, psc = preds_map[(si_loc, ii)]
                    if float(psc[src_k]) < float(distill_threshold) or not np.all(
                        np.isfinite(pxy[src_k])
                    ):
                        ok_all = False
                        break
                    pts_k.append((ii, float(pxy[src_k, 0]), float(pxy[src_k, 1])))
                if ok_all and len(pts_k) == n_inst:
                    for ii, px, py in pts_k:
                        new_kps[ii, ki, 0] = px
                        new_kps[ii, ki, 1] = py
                        new_kps[ii, ki, 2] = 2.0
                    new_dm[ki] = 1.0
                    filled_any = True
                    slots_filled += 1
            if filled_any:
                frames_distilled += 1
            out_samples.append(
                PoseSample(
                    image_path=s.image_path,
                    frame_index=s.frame_index,
                    keypoints_xyv=new_kps,
                    is_negative=s.is_negative,
                    source_group=s.source_group,
                    image_rgb=s.image_rgb,
                    instance_names=s.instance_names,
                    metadata=dict(s.metadata),
                    defined_mask=new_dm,
                )
            )

    return out_samples, {
        "frames_total": len(samples),
        "frames_distilled": int(frames_distilled),
        "slots_filled": int(slots_filled),
        "total_undefined_slots": int(total_undefined_slots),
        "fill_ratio": round(
            float(slots_filled) / float(max(1, total_undefined_slots)), 4
        ),
        "distill_threshold": float(distill_threshold),
    }


def export_topdown_onnx(
    checkpoint_path: str | Path,
    onnx_output_path: str | Path,
    *,
    opset: int = 17,
) -> Path:
    """Fuse Conv+BN layers and export a :class:`TopDownPoseNet` checkpoint to ONNX."""
    ckpt = Path(checkpoint_path).expanduser().resolve()
    out = Path(onnx_output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = safe_torch_load(ckpt, map_location="cpu")
    cfg = TopDownPoseConfig.from_dict(payload["config"])
    model = TopDownPoseNet(cfg)
    model.load_state_dict(payload["model_state"])
    model.fuse_for_inference().eval().cpu()

    h_in, w_in = cfg.input_size
    dummy = torch.randn(1, int(cfg.in_channels), h_in, w_in, dtype=torch.float32)
    tmp_out = out.with_suffix(".onnx.tmp")
    export_kw: Dict[str, Any] = dict(
        input_names=["images"],
        output_names=["heatmaps"],
        dynamic_axes={"images": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=int(opset),
        do_constant_folding=True,
    )
    try:
        try:
            torch.onnx.export(model, (dummy,), str(tmp_out), dynamo=False, **export_kw)
        except TypeError:
            torch.onnx.export(model, (dummy,), str(tmp_out), **export_kw)
        tmp_out.replace(out)
    finally:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)

    meta_path = out.with_suffix(".json")
    atomic_write_json(
        meta_path,
        {
            "format": "annolid_topdown_pose_v1",
            "config": cfg.to_dict(),
            "schema": payload.get("schema"),
        },
        indent=2,
    )
    return out


def quantize_topdown_onnx_int8(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    *,
    calibration_crops_rgb: Sequence[np.ndarray],
    per_channel: bool = True,
) -> Path:
    """Static QDQ INT8 quantization for :class:`TopDownPoseNet` ONNX models."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    src = Path(fp32_onnx_path).expanduser().resolve()
    dst = Path(int8_onnx_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta_src = src.with_suffix(".json")
    import json

    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    cfg = TopDownPoseConfig.from_dict(meta["config"])
    h_in, w_in = cfg.input_size

    batches: List[Dict[str, np.ndarray]] = []
    for img in calibration_crops_rgb:
        arr = np.asarray(img, dtype=np.uint8)
        if arr.shape[:2] != (h_in, w_in):
            arr = cv2.resize(arr, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        x = normalize_rgb_to_chw(arr)[None, ...].astype(np.float32, copy=False)
        batches.append({"images": x})
    if not batches:
        raise ValueError("calibration_crops_rgb must contain at least one image.")

    class _Reader(CalibrationDataReader):
        def __init__(self, items: List[Dict[str, np.ndarray]]) -> None:
            self._it = iter(items)

        def get_next(self) -> Optional[Dict[str, np.ndarray]]:
            return next(self._it, None)

    tmp_dst = dst.with_suffix(".onnx.tmp")
    try:
        quantize_static(
            model_input=str(src),
            model_output=str(tmp_dst),
            calibration_data_reader=_Reader(batches),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=bool(per_channel),
        )
        tmp_dst.replace(dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
    atomic_write_json(dst.with_suffix(".json"), meta, indent=2)
    return dst


def train_topdown_pose(
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    output_dir: str | Path,
    *,
    pose_schema: PoseSchema,
    config: Optional[TopDownTrainConfig] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
) -> TopDownTrainResult:
    """Train or continual-finetune a Top-Down HRNet-W32 or FastPose-TopDown model."""
    from annolid.pose.trainer import (
        _ModelEMA,
        _atomic_torch_save,
        resolve_torch_device,
        sync_torch_device,
    )

    cfg = config or TopDownTrainConfig()
    t0 = time.perf_counter()
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    schema_path = out_dir / "pose_schema.json"
    pose_schema.save(schema_path)

    kp_names = list(pose_schema.keypoints)
    kp_to_idx = {k: i for i, k in enumerate(kp_names)}
    edges = tuple(
        (kp_to_idx[a], kp_to_idx[b])
        for a, b in pose_schema.base_edges()
        if a in kp_to_idx and b in kp_to_idx
    )
    sym_pairs = tuple(
        (kp_to_idx[a], kp_to_idx[b])
        for a, b in pose_schema.symmetry_pairs
        if a in kp_to_idx and b in kp_to_idx
    )

    tr_crops = extract_topdown_crop_instances(train_samples)
    va_crops = extract_topdown_crop_instances(val_samples)
    if not tr_crops:
        raise ValueError(
            "No valid training animal instances found for Top-Down training."
        )
    if not va_crops:
        va_crops = list(tr_crops[: min(32, len(tr_crops))])

    # SuperAnimal Memory Replay on undefined channels before training.
    replay_info: Optional[Dict[str, Any]] = None
    if bool(cfg.memory_replay) and cfg.init_weights:
        tr_crops, replay_info = build_topdown_memory_replay_instances(
            tr_crops,
            init_weights=cfg.init_weights,
            target_schema=pose_schema,
            device=cfg.device,
            replay_threshold=float(cfg.replay_threshold),
            batch_size=max(8, int(cfg.batch_size)),
            keypoint_map=cfg.keypoint_map,
        )

    model_cfg = TopDownPoseConfig(
        num_keypoints=len(kp_names),
        backbone=str(cfg.backbone),
        input_size=(int(cfg.input_size[0]), int(cfg.input_size[1])),
        heatmap_stride=int(cfg.heatmap_stride),
        in_channels=3,
        pretrained=bool(cfg.pretrained and not cfg.init_weights),
        fuse_multiscale=bool(cfg.fuse_multiscale),
        padding_scale=float(cfg.padding_scale),
        keypoint_names=tuple(kp_names),
        skeleton_edges=edges,
        symmetry_pairs=sym_pairs,
    )

    device = resolve_torch_device(cfg.device)
    model = TopDownPoseNet(model_cfg)
    init_info: Optional[Dict[str, Any]] = None
    if cfg.init_weights:
        init_info = load_topdown_init_weights(
            model,
            cfg.init_weights,
            init_mode=str(cfg.init_mode),
            keypoint_map=cfg.keypoint_map,
        )
    model = model.to(device)

    # SuperAnimal small-data protocol (<64 training crops -> freeze BN stats).
    should_freeze_bn = (
        bool(cfg.freeze_bn_stats)
        if cfg.freeze_bn_stats is not None
        else bool(cfg.init_weights and len(tr_crops) < 64)
    )

    tr_ds = _TopDownCropDataset(
        tr_crops,
        num_keypoints=len(kp_names),
        input_hw=model_cfg.input_size,
        heatmap_stride=model_cfg.heatmap_stride,
        heatmap_sigma=float(cfg.heatmap_sigma),
        padding_scale=model_cfg.padding_scale,
        symmetry_pairs=sym_pairs,
        augment=True,
        rotation_deg=float(cfg.rotation_deg),
        scale_range=cfg.scale_range,
        shift_frac=float(cfg.shift_frac),
        hflip_prob=float(cfg.hflip_prob),
        vflip_prob=float(cfg.vflip_prob),
        half_body_prob=float(cfg.half_body_prob),
        brightness_jitter=float(cfg.brightness_jitter),
        contrast_jitter=float(cfg.contrast_jitter),
        gamma_jitter=float(cfg.gamma_jitter),
        polarity_invert_prob=float(cfg.polarity_invert_prob),
        bg_washout_prob=float(cfg.bg_washout_prob),
        defined_occluded_weight=float(cfg.defined_occluded_weight),
        seed=int(cfg.seed),
    )
    va_ds = _TopDownCropDataset(
        va_crops,
        num_keypoints=len(kp_names),
        input_hw=model_cfg.input_size,
        heatmap_stride=model_cfg.heatmap_stride,
        heatmap_sigma=float(cfg.heatmap_sigma),
        padding_scale=model_cfg.padding_scale,
        symmetry_pairs=sym_pairs,
        augment=False,
        defined_occluded_weight=float(cfg.defined_occluded_weight),
        seed=int(cfg.seed),
    )

    train_sampler = None
    if bool(cfg.balanced_group_sampling) and len(tr_crops) > 1:
        # Reuse inverse-frequency source_group balancing
        dummy_samples = [
            PoseSample(
                image_path=None,
                frame_index=c.frame_index,
                keypoints_xyv=np.zeros((0, 1, 3), dtype=np.float32),
                source_group=c.source_group,
            )
            for c in tr_crops
        ]
        w_grp = compute_balanced_group_weights(
            dummy_samples, power=float(cfg.balanced_group_power)
        )
        gen = torch.Generator()
        gen.manual_seed(int(cfg.seed))
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(w_grp, dtype=torch.double),
            num_samples=len(tr_crops),
            replacement=True,
            generator=gen,
        )

    eff_bs = max(1, min(int(cfg.batch_size), len(tr_ds)))
    tr_loader = DataLoader(
        tr_ds,
        batch_size=eff_bs,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=int(cfg.num_workers),
        drop_last=False,
    )
    va_loader: Optional[DataLoader] = (
        DataLoader(
            va_ds,
            batch_size=max(1, min(int(cfg.batch_size), len(va_ds))),
            shuffle=False,
            num_workers=int(cfg.num_workers),
            drop_last=False,
        )
        if len(va_ds) > 0
        else None
    )

    criterion = TopDownHeatmapLoss()
    use_split_lr = bool(cfg.pretrained) or bool(cfg.init_weights)
    if use_split_lr and float(cfg.backbone_lr_mult) < 1.0:
        param_groups = [
            {
                "params": model.backbone_parameters(),
                "lr": float(cfg.lr) * float(cfg.backbone_lr_mult),
            },
            {"params": model.head_parameters(), "lr": float(cfg.lr)},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": float(cfg.lr)}]

    optimizer = torch.optim.AdamW(
        param_groups, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
    )
    total_epochs = max(1, int(cfg.epochs))
    warmup_ep = max(0, min(int(cfg.warmup_epochs), total_epochs - 1))

    if str(cfg.scheduler).strip().lower() == "multistep":
        m1 = max(1, int(round(total_epochs * (170.0 / 210.0))))
        m2 = max(m1 + 1, int(round(total_epochs * (200.0 / 210.0))))

        def _lr_lambda(ep: int) -> float:
            if warmup_ep > 0 and ep < warmup_ep:
                return float(ep + 1) / float(warmup_ep + 1)
            if ep >= m2:
                return 0.01
            if ep >= m1:
                return 0.1
            return 1.0

    else:

        def _lr_lambda(ep: int) -> float:
            if warmup_ep > 0 and ep < warmup_ep:
                return float(ep + 1) / float(warmup_ep + 1)
            prog = float(ep - warmup_ep) / float(max(1, total_epochs - warmup_ep))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    ema = (
        _ModelEMA(model, decay=float(cfg.ema_decay))
        if float(cfg.ema_decay) > 0.0
        else None
    )
    ema_every = max(1, int(cfg.ema_every))
    val_every = max(1, int(cfg.val_interval))

    best_val_loss = float("inf")
    best_val_pck: Optional[float] = None
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    global_step = 0

    amp_dt: Optional[torch.dtype] = None
    if cfg.amp_dtype and device.type in {"mps", "cuda"}:
        req_amp = str(cfg.amp_dtype).strip().lower()
        if req_amp in {"bf16", "bfloat16"}:
            amp_dt = torch.bfloat16
        elif req_amp in {"fp16", "float16"}:
            if device.type == "mps":
                logger.warning(
                    "Disabling unsafe float16 autocast on MPS (GradScaler is unsupported); "
                    "falling back to float32."
                )
            else:
                amp_dt = torch.float16
    scaler = (
        torch.amp.GradScaler("cuda")
        if (device.type == "cuda" and amp_dt == torch.float16)
        else None
    )

    for ep in range(1, total_epochs + 1):
        tr_ds.set_epoch(ep)
        model.train()
        if should_freeze_bn:
            _freeze_batchnorm_stats(model)
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in tr_loader:
            imgs = batch["image"].to(device, non_blocking=False)
            tgt = batch["target_hm"].to(device, non_blocking=False)
            tw = batch["target_weight"].to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            if amp_dt is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dt):
                    pred = model(imgs)
                # Always compute heatmap MSE in float32 for zero underflow/overflow.
                loss = criterion(pred.float(), tgt, tw)
            else:
                pred = model(imgs)
                loss = criterion(pred, tgt, tw)
            if scaler is not None:
                scaler.scale(loss).backward()
                if float(cfg.grad_clip) > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(cfg.grad_clip)
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if float(cfg.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(cfg.grad_clip)
                    )
                optimizer.step()
            global_step += 1
            if ema is not None and (global_step % ema_every == 0):
                ema.update(model)
            bs_i = int(imgs.shape[0])
            tr_loss_sum += float(loss.detach().item()) * bs_i
            tr_n += bs_i

        scheduler.step()
        train_loss = tr_loss_sum / float(max(1, tr_n))
        row: Dict[str, float] = {
            "epoch": float(ep),
            "lr": float(optimizer.param_groups[-1]["lr"]),
            "train_loss": round(train_loss, 7),
        }

        if (
            va_loader is not None
            and bool(cfg.select_best_on_val)
            and (ep % val_every == 0 or ep == total_epochs)
        ):
            eval_model = ema.ema if (ema is not None and ema.updates > 0) else model
            eval_model.eval()
            va_loss_sum = 0.0
            va_n = 0
            pck_ok = 0
            pck_tot = 0
            pck_thr_px = 0.05 * float(max(model_cfg.input_size))
            with torch.inference_mode():
                for batch in va_loader:
                    imgs = batch["image"].to(device, non_blocking=False)
                    tgt = batch["target_hm"].to(device, non_blocking=False)
                    tw = batch["target_weight"].to(device, non_blocking=False)
                    pred = eval_model(imgs)
                    vloss = criterion(pred, tgt, tw)
                    bs_i = int(imgs.shape[0])
                    va_loss_sum += float(vloss.item()) * bs_i
                    va_n += bs_i

                    pxy, _psc = decode_heatmaps_dark_np(
                        pred.detach().cpu().numpy(),
                        input_hw=model_cfg.input_size,
                        use_dark=True,
                    )
                    k_gt = batch["kps_crop"].numpy()
                    tw_np = tw.detach().cpu().numpy()
                    for bi in range(bs_i):
                        for ki in range(len(kp_names)):
                            if tw_np[bi, ki] > 0.5 and k_gt[bi, ki, 2] > 0.0:
                                d = math.hypot(
                                    float(pxy[bi, ki, 0] - k_gt[bi, ki, 0]),
                                    float(pxy[bi, ki, 1] - k_gt[bi, ki, 1]),
                                )
                                pck_tot += 1
                                if d <= pck_thr_px:
                                    pck_ok += 1

            val_loss = va_loss_sum / float(max(1, va_n))
            val_pck = float(pck_ok) / float(max(1, pck_tot)) if pck_tot > 0 else None
            row["val_loss"] = round(val_loss, 7)
            if val_pck is not None:
                row["val_pck05"] = round(val_pck, 4)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_pck = val_pck
                best_epoch = ep
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in eval_model.state_dict().items()
                }
        history.append(row)
        if progress_callback is not None:
            progress_callback(ep, total_epochs, row)

    final_model = ema.ema if (ema is not None and ema.updates > 0) else model
    last_state = {
        k: v.detach().cpu().clone() for k, v in final_model.state_dict().items()
    }
    if best_state is None or not bool(cfg.select_best_on_val):
        best_state = last_state
        best_epoch = total_epochs

    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"
    base_payload = {
        "format": "annolid_topdown_pose_v1",
        "config": model_cfg.to_dict(),
        "schema": pose_schema.to_dict(),
        "train_config": asdict(cfg),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_pck05": best_val_pck,
        "init_info": init_info,
        "memory_replay_info": replay_info,
        "freeze_bn_stats": bool(should_freeze_bn),
    }
    _atomic_torch_save({**base_payload, "model_state": best_state}, best_ckpt)
    if bool(cfg.save_last_checkpoint):
        _atomic_torch_save({**base_payload, "model_state": last_state}, last_ckpt)
    else:
        last_ckpt = best_ckpt

    onnx_path: Optional[Path] = None
    if bool(cfg.export_onnx):
        try:
            onnx_path = export_topdown_onnx(best_ckpt, out_dir / "best.onnx")
        except Exception as exc:
            logger.warning(
                "Top-Down ONNX export failed for %s: %s",
                best_ckpt,
                exc,
                exc_info=True,
            )
            onnx_path = None

    sync_torch_device(device)
    elapsed = time.perf_counter() - t0
    res = TopDownTrainResult(
        output_dir=out_dir,
        best_checkpoint=best_ckpt,
        last_checkpoint=last_ckpt,
        onnx_path=onnx_path,
        pose_schema_path=schema_path,
        config=model_cfg,
        epochs_trained=len(history),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_pck_norm=best_val_pck,
        train_seconds=elapsed,
        num_parameters=model.count_parameters(),
        history=tuple(history),
    )
    atomic_write_json(out_dir / "train_summary.json", res.to_dict(), indent=2)
    return res
