"""Lightweight dual-head diffeomorphic registration & segmentation network
(``MousePartMorphNet``) for estimating mouse body parts from Cutie instance masks.

Combines:
1. A compact depthwise-separable inverted-residual U-Net (~75K–350K params,
   160–710 KB FP16) operating on canonical orientation-normalized ``(mask, SDF,
   thickness, coord_uv, optional RGB)`` ROI crops.
2. A VoxelMorph-inspired differentiable **Stationary Velocity Field (SVF)**
   scaling-and-squaring head that warps a built-in canonical 3D Mouse Atlas
   template diffeomorphically onto the Cutie silhouette.
3. A direct dense body-part segmentation head fused with the warped 3D atlas
   prior via a learned spatial gate.

Supports:
- Fast CPU / Apple Silicon MPS / CUDA inference under ``torch.inference_mode()``.
- Self-contained training directly from Annolid's procedural :class:`Mouse3DAtlas`
  plus optional adaptation/distillation on real Cutie instance masks (using ANTs
  3D Atlas SyN pseudo-labels + self-supervised silhouette alignment).
- Safe checkpoint serialization/loading via :func:`annolid.utils.safe_torch_load.safe_torch_load`
  and optional ONNX export.

All ``torch`` imports are deferred until execution so lean Annolid installs
without PyTorch remain completely unaffected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.ants_registration import (
    AtlasRegistrationResult,
    RegistrationMetrics,
    _binary_dice_and_iou,
    _build_square_mapping,
    _crop_mask_to_square_area_preserving,
    _crop_to_square,
    _fill_uncovered_work_probs,
    _global_ncc,
    _square_to_crop,
    compute_jacobian_determinant,
)
from annolid.segmentation.body_parts_geometry import (
    _InstanceCrop,
    _prepare_instance_crop,
)
from annolid.segmentation.body_parts_pose import estimate_body_frame_pose
from annolid.segmentation.mouse_3d_atlas import (
    ATLAS_GRANULARITY_SPECS,
    CAMERA_VIEW_ELEVATION_DEG,
    Mouse3DAtlas,
    Mouse3DPose,
    VALID_ATLAS_GRANULARITIES,
    VALID_CAMERA_VIEWS,
    compute_normalized_sdf,
)
from annolid.utils.atomic_io import atomic_write_json

from annolid.segmentation.mouse_part_network_training import (
    _augment_photometric_domain as _augment_photometric_domain,
    fine_tune_mouse_part_morph_net,
    generate_synthetic_morph_dataset,
    train_mouse_part_morph_net,
)

# Model architecture presets: (channels, input_size)
MORPH_NET_PRESETS: Dict[str, Dict[str, Any]] = {
    "micro": {
        "channels": (16, 32, 48, 64),
        "input_size": 64,
        "description": "Ultra-fast (~75K params, ~160 KB FP16) for real-time CPU videos",
    },
    "balanced": {
        "channels": (24, 48, 72, 96),
        "input_size": 64,
        "description": "Balanced (~185K params, ~380 KB FP16) VoxelMorph SVF + Seg",
    },
    "high_detail": {
        "channels": (32, 64, 96, 128),
        "input_size": 96,
        "description": "High detail (~350K params, ~710 KB FP16) for fine ears/snout/limbs",
    },
}


@dataclass(slots=True)
class MousePartMorphNetConfig:
    """Architecture and input configuration for :class:`MousePartMorphNet`."""

    preset: str = "balanced"
    granularity: str = "semantic"
    camera_view: str = "top"
    input_size: int = 64
    channels: Tuple[int, int, int, int] = (24, 48, 72, 96)
    use_rgb: bool = True
    canonical_align: bool = True
    svf_steps: int = 5
    max_flow_norm: float = 0.38  # Max normalized grid displacement ([-1, 1] coords)
    use_aspp: bool = True  # Multi-dilation ASPP bottleneck context
    head_mode: str = "dual_gated"  # dual_gated | svf_only | direct_only
    smooth_svf: bool = True  # Separable Gaussian fluid velocity smoothing (ANTs analog)
    use_polarity_head: bool = (
        True  # Anti-symmetric Canonical Orientation Verification head
    )
    part_names: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.preset = str(self.preset or "balanced").strip().lower()
        if self.preset in MORPH_NET_PRESETS:
            spec = MORPH_NET_PRESETS[self.preset]
            if not self.channels:
                self.channels = tuple(spec["channels"])
        self.granularity = str(self.granularity or "semantic").strip().lower()
        if self.granularity not in VALID_ATLAS_GRANULARITIES:
            raise ValueError(
                f"Unsupported granularity '{self.granularity}'. "
                f"Expected one of {VALID_ATLAS_GRANULARITIES}."
            )
        self.camera_view = str(self.camera_view or "top").strip().lower()
        if self.camera_view not in VALID_CAMERA_VIEWS:
            raise ValueError(
                f"Unsupported camera_view '{self.camera_view}'. "
                f"Expected one of {VALID_CAMERA_VIEWS}."
            )
        self.input_size = max(32, min(160, int(self.input_size)))
        self.channels = tuple(max(8, int(c)) for c in self.channels)
        if len(self.channels) != 4:
            raise ValueError("channels must be a 4-tuple (c1, c2, c3, c4).")
        if not self.part_names:
            self.part_names = tuple(ATLAS_GRANULARITY_SPECS[self.granularity][1:])
        else:
            self.part_names = tuple(
                str(p).strip() for p in self.part_names if str(p).strip()
            )
        self.svf_steps = max(0, min(7, int(self.svf_steps)))
        self.use_aspp = bool(self.use_aspp)
        self.smooth_svf = bool(self.smooth_svf)
        self.use_polarity_head = bool(self.use_polarity_head)
        self.head_mode = str(self.head_mode or "dual_gated").strip().lower()
        if self.head_mode not in {
            "dual_gated",
            "svf_only",
            "direct_only",
            "direct_no_svf",
        }:
            raise ValueError(
                f"Unsupported head_mode '{self.head_mode}'. "
                "Expected 'dual_gated', 'svf_only', 'direct_only', or 'direct_no_svf'."
            )

    @property
    def num_classes(self) -> int:
        return 1 + len(self.part_names)  # 0=background + K anatomical parts

    @property
    def in_channels(self) -> int:
        # mask (1) + sdf (1) + thickness (1) + coord_xy (2) + optional rgb (3)
        return 8 if self.use_rgb else 5

    @classmethod
    def from_preset(
        cls,
        preset: str = "balanced",
        *,
        granularity: str = "semantic",
        camera_view: str = "top",
        use_rgb: bool = True,
        canonical_align: bool = True,
    ) -> "MousePartMorphNetConfig":
        key = str(preset or "balanced").strip().lower()
        spec = MORPH_NET_PRESETS.get(key, MORPH_NET_PRESETS["balanced"])
        return cls(
            preset=key if key in MORPH_NET_PRESETS else "balanced",
            granularity=granularity,
            camera_view=camera_view,
            input_size=int(spec["input_size"]),
            channels=tuple(spec["channels"]),
            use_rgb=use_rgb,
            canonical_align=canonical_align,
        )


@dataclass(slots=True)
class MorphNetTrainConfig:
    """Training / optimization hyperparameters for :class:`MousePartMorphNet`."""

    model_config: MousePartMorphNetConfig = field(
        default_factory=MousePartMorphNetConfig
    )
    num_train_samples: int = 320
    num_val_samples: int = 64
    epochs: int = 18
    batch_size: int = 16
    learning_rate: float = 2.5e-3
    weight_decay: float = 1e-4
    rgb_dropout_prob: float = 0.40
    silhouette_loss_weight: float = 0.55
    smoothness_loss_weight: float = 0.08
    jacobian_loss_weight: float = 1.5
    polarity_loss_weight: float = 0.18
    seed: int = 42
    device: Optional[str] = None
    include_tail_prob: float = 0.68
    # FastPose/MorphAtlas v4 coat-polarity & dual-scale trunk-zoom invariance (0 inference cost)
    polarity_invert_prob: float = 0.0
    bg_washout_prob: float = 0.0
    dual_scale_tailless_prob: float = 0.0
    select_best_on_val: bool = True
    # Optional extra labeled digital-twin crops: Sequence of (rgb, mask, part_map)
    extra_labeled_samples: Optional[
        Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = None
    # Optional real Cutie mask adaptation / SyN distillation
    cutie_adaptation_crops: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None
    cutie_pseudo_weight: float = 0.85
    cutie_min_syn_dice: float = 0.72
    precomputed_synthetic_data: Optional[Mapping[str, Any]] = None
    save_path: Optional[Path | str] = None
    export_onnx_path: Optional[Path | str] = None


@dataclass(slots=True)
class MorphNetTrainingReport:
    """Structured training summary and per-epoch history for UI charts & CLI JSON."""

    checkpoint_path: Optional[str]
    onnx_path: Optional[str]
    device_used: str
    param_count: int
    checkpoint_size_kb: float
    best_epoch: int
    best_val_dice: float
    best_val_loss: float
    final_train_loss: float
    num_synthetic_train: int
    num_cutie_adapted: int
    elapsed_sec: float
    onnx_max_abs_diff: Optional[float] = None
    history: List[Dict[str, float]] = field(default_factory=list)
    model_config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _require_torch() -> Any:
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for MousePartMorphNet training and inference. "
            "Use ANTs 3D Atlas SyN registration (zero PyTorch needed) or install PyTorch."
        ) from exc
    return torch


def resolve_morph_device(requested: Optional[str] = None) -> str:
    """Resolve PyTorch compute device while strictly honoring explicit ``device='cpu'``."""
    torch = _require_torch()
    req = str(requested or "").strip().lower()
    if req in {"cpu", "cuda", "mps"}:
        if req == "cuda" and not torch.cuda.is_available():
            return "cpu"
        if req == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            return "cpu"
        return req
    if req.startswith("cuda:"):
        return req if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_morph_net_checkpoint_dir() -> Path:
    """Return user-writable directory for saved MousePartMorphNet checkpoints."""
    override = os.environ.get("ANNOLID_MORPH_CACHE_DIR", "").strip()
    if override:
        root = Path(override).expanduser()
    else:
        root = Path.home() / ".annolid" / "models" / "mouse_part_morph"
    root.mkdir(parents=True, exist_ok=True)
    return root


def default_morph_net_checkpoint_path(
    *,
    preset: str = "micro",
    granularity: str = "semantic",
    camera_view: str = "top",
) -> Path:
    """Return deterministic cache path for an auto-bootstrapped MousePartMorphNet."""
    p = str(preset or "micro").strip().lower()
    if p not in MORPH_NET_PRESETS:
        p = "micro"
    g = str(granularity or "semantic").strip().lower()
    if g not in VALID_ATLAS_GRANULARITIES:
        g = "semantic"
    v = str(camera_view or "top").strip().lower()
    if v not in VALID_CAMERA_VIEWS:
        v = "top"
    return default_morph_net_checkpoint_dir() / f"default_{p}_{g}_{v}.pt"


def ensure_default_morph_net_checkpoint(
    *,
    preset: str = "micro",
    granularity: str = "semantic",
    camera_view: str = "top",
    device: Optional[str] = None,
    num_train_samples: int = 160,
    num_val_samples: int = 32,
    epochs: int = 12,
    batch_size: int = 16,
    learning_rate: float = 4.0e-3,
    force_retrain: bool = False,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Path:
    """Return a cached default MousePartMorphNet checkpoint, bootstrapping on first use.

    Keeps zero binary model weights in the repository while enabling out-of-the-box
    ``morph_net`` and ``atlas_hybrid`` inference by training and atomically caching a
    compact synthetic 3D-atlas checkpoint under ``~/.annolid/models/mouse_part_morph/``.
    """
    target_path = default_morph_net_checkpoint_path(
        preset=preset,
        granularity=granularity,
        camera_view=camera_view,
    )
    if target_path.is_file() and not force_retrain:
        return target_path

    cfg = MousePartMorphNetConfig.from_preset(
        preset=preset,
        granularity=granularity,
        camera_view=camera_view,
        use_rgb=True,
        canonical_align=True,
    )
    train_cfg = MorphNetTrainConfig(
        model_config=cfg,
        num_train_samples=max(16, int(num_train_samples)),
        num_val_samples=max(8, int(num_val_samples)),
        epochs=max(1, int(epochs)),
        batch_size=max(4, int(batch_size)),
        learning_rate=float(learning_rate),
        device=device,
        save_path=target_path,
    )
    train_mouse_part_morph_net(
        train_cfg,
        progress_callback=progress_callback,
        log_callback=log_callback,
        cancel_event=cancel_event,
    )
    return target_path


# ---------------------------------------------------------------------------
# Canonical input feature builder (pure NumPy + OpenCV)
# ---------------------------------------------------------------------------


def _rotate_square_array(
    arr: np.ndarray,
    angle_deg: float,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: Any = 0.0,
) -> np.ndarray:
    H, W = arr.shape[:2]
    center = (0.5 * (W - 1), 0.5 * (H - 1))
    mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    return cv2.warpAffine(
        arr,
        mat,
        (W, H),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def build_morph_input_tensor(
    square_mask: np.ndarray,
    *,
    square_rgb: Optional[np.ndarray] = None,
    use_rgb: bool = True,
) -> np.ndarray:
    """Build normalized ``(C_in, S, S)`` float32 feature tensor from square mask (+ optional RGB)."""
    mask_bool = np.asarray(square_mask, dtype=bool)
    S = mask_bool.shape[0]
    mask_f = mask_bool.astype(np.float32)
    sdf = compute_normalized_sdf(mask_bool)

    if np.any(mask_bool):
        edt = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
        max_edt = max(1.0, float(edt.max()))
        thick = (edt / max_edt).astype(np.float32)
    else:
        thick = np.zeros((S, S), dtype=np.float32)

    lin = np.linspace(-1.0, 1.0, S, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin, indexing="xy")

    channels = [mask_f, sdf, thick, gx, gy]
    if use_rgb:
        if square_rgb is not None and square_rgb.ndim == 3 and square_rgb.shape[2] >= 3:
            rgb_f = square_rgb[:, :, :3].astype(np.float32) / 255.0
            # Zero-center foreground luminance/color so the network generalizes across coat strains
            if np.any(mask_bool):
                fg_mean = rgb_f[mask_bool].mean(axis=0, keepdims=True)
                fg_std = np.maximum(0.08, rgb_f[mask_bool].std(axis=0, keepdims=True))
                rgb_norm = np.where(
                    mask_bool[:, :, None],
                    np.clip(
                        (rgb_f - fg_mean[None, :, :]) / fg_std[None, :, :], -3.0, 3.0
                    )
                    / 3.0,
                    0.0,
                ).astype(np.float32)
            else:
                rgb_norm = np.zeros((S, S, 3), dtype=np.float32)
            channels.extend([rgb_norm[:, :, 0], rgb_norm[:, :, 1], rgb_norm[:, :, 2]])
        else:
            zeros = np.zeros((S, S), dtype=np.float32)
            channels.extend([zeros, zeros, zeros])
    return np.stack(channels, axis=0).astype(np.float32, copy=False)


def _canonical_atlas_template_arrays(
    cfg: MousePartMorphNetConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build canonical neutral 3D Mouse Atlas ``(mask [1,S,S], part_probs [K+1,S,S])``."""
    atlas = Mouse3DAtlas()
    el = (
        90.0
        if cfg.camera_view == "auto"
        else CAMERA_VIEW_ELEVATION_DEG.get(cfg.camera_view, 90.0)
    )
    rendered = atlas.render(
        Mouse3DPose(
            yaw_deg=0.0,
            elevation_deg=el,
            tail_length_ratio=0.75,
            scale=1.15,
        ),
        image_size=(cfg.input_size, cfg.input_size),
        granularity=cfg.granularity,
        compute_sdf=False,
        compute_probs=True,
    )
    mask_t = rendered.binary_mask.astype(np.float32)[None, :, :]
    bg_p = (1.0 - mask_t).astype(np.float32)
    full_probs = np.concatenate([bg_p, rendered.part_probs], axis=0).astype(np.float32)
    return mask_t, full_probs


# ---------------------------------------------------------------------------
# Compact PyTorch Neural Architecture: MousePartMorphNet
# ---------------------------------------------------------------------------


def build_mouse_part_morph_net(cfg: MousePartMorphNetConfig) -> Any:
    """Instantiate the PyTorch :class:`MousePartMorphNet` module."""
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    def _gn(c: int) -> nn.GroupNorm:
        for g in (8, 4, 2, 1):
            if c % g == 0:
                return nn.GroupNorm(g, c)
        return nn.GroupNorm(1, c)

    class _SEBlock(nn.Module):
        def __init__(self, c: int, reduction: int = 4) -> None:
            super().__init__()
            mid = max(4, c // reduction)
            self.fc1 = nn.Conv2d(c, mid, kernel_size=1)
            self.fc2 = nn.Conv2d(mid, c, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = F.adaptive_avg_pool2d(x, 1)
            s = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
            return x * s

    class _MicroResBlock(nn.Module):
        """Depthwise-separable multi-scale residual block with Squeeze-and-Excitation."""

        def __init__(self, c_in: int, c_out: int, dilation: int = 1) -> None:
            super().__init__()
            self.proj = (
                nn.Conv2d(c_in, c_out, kernel_size=1, bias=False)
                if c_in != c_out
                else nn.Identity()
            )
            self.dw = nn.Conv2d(
                c_out,
                c_out,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=c_out,
                bias=False,
            )
            self.norm1 = _gn(c_out)
            self.pw = nn.Conv2d(c_out, c_out, kernel_size=1, bias=False)
            self.norm2 = _gn(c_out)
            self.se = _SEBlock(c_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x)
            y = F.silu(self.norm1(self.dw(h)))
            y = self.se(self.norm2(self.pw(y)))
            return F.silu(h + y)

    class _MicroASPP(nn.Module):
        """Lightweight depthwise multi-dilation context pyramid for global posture context."""

        def __init__(self, c: int) -> None:
            super().__init__()
            mid = max(16, c // 2)
            self.b1 = nn.Sequential(
                nn.Conv2d(c, mid, kernel_size=1, bias=False),
                _gn(mid),
                nn.SiLU(inplace=True),
            )
            self.b2 = nn.Sequential(
                nn.Conv2d(
                    c, c, kernel_size=3, padding=2, dilation=2, groups=c, bias=False
                ),
                nn.Conv2d(c, mid, kernel_size=1, bias=False),
                _gn(mid),
                nn.SiLU(inplace=True),
            )
            self.b4 = nn.Sequential(
                nn.Conv2d(
                    c, c, kernel_size=3, padding=4, dilation=4, groups=c, bias=False
                ),
                nn.Conv2d(c, mid, kernel_size=1, bias=False),
                _gn(mid),
                nn.SiLU(inplace=True),
            )
            self.gap = nn.Sequential(
                nn.Conv2d(c, mid, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(mid * 4, c, kernel_size=1, bias=False),
                _gn(c),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gp = self.gap(F.adaptive_avg_pool2d(x, 1))
            gp = F.interpolate(gp, size=x.shape[-2:], mode="nearest")
            cat = torch.cat([self.b1(x), self.b2(x), self.b4(x), gp], dim=1)
            return F.silu(x + self.fuse(cat))

    class _SpatialTransformer2D(nn.Module):
        """Differentiable 2D warping & scaling-and-squaring SVF diffeomorphic integrator."""

        def __init__(self, size: int, svf_steps: int = 5) -> None:
            super().__init__()
            self.size = int(size)
            self.svf_steps = int(svf_steps)
            lin = torch.linspace(-1.0, 1.0, self.size)
            gy, gx = torch.meshgrid(lin, lin, indexing="ij")
            # (1, 2, H, W) normalized identity coordinates in [-1, 1]
            self.register_buffer("id_grid", torch.stack([gx, gy], dim=0).unsqueeze(0))

        def warp(self, src: torch.Tensor, disp_norm: torch.Tensor) -> torch.Tensor:
            grid = (self.id_grid + disp_norm).permute(0, 2, 3, 1)
            return F.grid_sample(
                src,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )

        def integrate_svf(self, vel_norm: torch.Tensor) -> torch.Tensor:
            if self.svf_steps <= 0:
                return vel_norm
            disp = vel_norm / float(1 << self.svf_steps)
            for _ in range(self.svf_steps):
                disp = disp + self.warp(disp, disp)
            return disp

    class MousePartMorphNet(nn.Module):
        """Compact dual-head diffeomorphic registration + body-part segmentation network."""

        def __init__(self, config: MousePartMorphNetConfig) -> None:
            super().__init__()
            self.cfg = config
            c1, c2, c3, c4 = config.channels
            n_cls = config.num_classes

            # Encoder
            self.stem = nn.Sequential(
                nn.Conv2d(config.in_channels, c1, kernel_size=3, padding=1, bias=False),
                _gn(c1),
                nn.SiLU(inplace=True),
                _MicroResBlock(c1, c1, dilation=1),
            )
            self.enc2 = nn.Sequential(
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(c2),
                nn.SiLU(inplace=True),
                _MicroResBlock(c2, c2, dilation=1),
            )
            self.enc3 = nn.Sequential(
                nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(c3),
                nn.SiLU(inplace=True),
                _MicroResBlock(c3, c3, dilation=2),
            )
            bottleneck_layers: List[nn.Module] = [
                nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(c4),
                nn.SiLU(inplace=True),
                _MicroResBlock(c4, c4, dilation=2),
                _MicroResBlock(c4, c4, dilation=1),
            ]
            if config.use_aspp:
                bottleneck_layers.append(_MicroASPP(c4))
            self.bottleneck = nn.Sequential(*bottleneck_layers)

            # Decoder
            self.dec3 = _MicroResBlock(c4 + c3, c3, dilation=1)
            self.dec2 = _MicroResBlock(c3 + c2, c2, dilation=1)
            self.dec1 = _MicroResBlock(c2 + c1, c1, dilation=1)

            # Head 1: VoxelMorph SVF diffeomorphic velocity field
            self.svf_head = nn.Sequential(
                nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
                _gn(c1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1, 2, kernel_size=3, padding=1),
            )
            # Zero-init final velocity conv so training begins from exact identity warp!
            nn.init.zeros_(self.svf_head[-1].weight)
            nn.init.zeros_(self.svf_head[-1].bias)

            self.stn = _SpatialTransformer2D(
                size=config.input_size, svf_steps=config.svf_steps
            )

            # Canonical 3D Mouse Atlas buffers warped by the SVF head
            atlas_mask_np, atlas_probs_np = _canonical_atlas_template_arrays(config)
            self.register_buffer(
                "atlas_mask", torch.from_numpy(atlas_mask_np).unsqueeze(0)
            )
            self.register_buffer(
                "atlas_probs", torch.from_numpy(atlas_probs_np).unsqueeze(0)
            )

            # Head 2: Direct dense segmentation + learned spatial atlas fusion gate
            self.direct_head = nn.Conv2d(c1, n_cls, kernel_size=1)
            self.fusion_gate = nn.Sequential(
                nn.Conv2d(c1 + n_cls, max(8, c1 // 2), kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(8, c1 // 2), 1, kernel_size=1),
            )

            # Fixed separable 7x7 Gaussian fluid regularizer for fold-free neural SVF
            if config.smooth_svf:
                rad = 3
                sigma = 2.0
                xs = torch.arange(-rad, rad + 1, dtype=torch.float32)
                g1d = torch.exp(-0.5 * (xs / sigma).pow(2))
                g1d = g1d / g1d.sum()
                self.register_buffer(
                    "svf_gauss_x", g1d.view(1, 1, 1, -1).repeat(2, 1, 1, 1)
                )
                self.register_buffer(
                    "svf_gauss_y", g1d.view(1, 1, -1, 1).repeat(2, 1, 1, 1)
                )

            # Head 3: Anti-symmetric Canonical Orientation Verification (COV) head
            if config.use_polarity_head:
                pol_mid = min(24, max(16, c4 // 4))
                self.polarity_head = nn.Sequential(
                    nn.Linear(c4 * 2, pol_mid),
                    nn.SiLU(inplace=True),
                    nn.Linear(pol_mid, 1),
                )

        def _polarity_from_bottleneck(self, b: torch.Tensor) -> torch.Tensor:
            if not self.cfg.use_polarity_head:
                return b.new_zeros((b.shape[0],))
            # Scale gradient into shared encoder so COV never dominates dense segmentation
            b_pol = 0.35 * b + 0.65 * b.detach()
            b_post, b_ant = torch.chunk(b_pol, 2, dim=-1)
            f_post = b_post.mean(dim=(2, 3))
            f_ant = b_ant.mean(dim=(2, 3))
            # Anti-symmetric difference swaps sign under 180-deg rotation!
            feat = torch.cat([f_ant - f_post, f_ant + f_post], dim=1)
            return self.polarity_head(feat).squeeze(-1)

        def predict_polarity_logit(self, x: torch.Tensor) -> torch.Tensor:
            """Fast encoder-only forward pass for 180-deg inverted COV hard negatives."""
            e1 = self.stem(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.bottleneck(e3)
            return self._polarity_from_bottleneck(b)

        def _smooth_velocity(self, vel_raw: torch.Tensor) -> torch.Tensor:
            if self.cfg.smooth_svf:
                v = vel_raw
                # Two separable 7x7 Gaussian passes (sigma_eff ~= 2.83 px, ONNX-native)
                for _ in range(2):
                    v = F.conv2d(v, self.svf_gauss_x, padding=(0, 3), groups=2)
                    v = F.conv2d(v, self.svf_gauss_y, padding=(3, 0), groups=2)
                return v
            v = F.avg_pool2d(vel_raw, kernel_size=3, stride=1, padding=1)
            return F.avg_pool2d(v, kernel_size=3, stride=1, padding=1)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            bsz = x.shape[0]
            e1 = self.stem(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.bottleneck(e3)
            polarity_logit = self._polarity_from_bottleneck(b)

            d3 = self.dec3(
                torch.cat(
                    [
                        F.interpolate(
                            b, size=e3.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        e3,
                    ],
                    dim=1,
                )
            )
            d2 = self.dec2(
                torch.cat(
                    [
                        F.interpolate(
                            d3, size=e2.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        e2,
                    ],
                    dim=1,
                )
            )
            d1 = self.dec1(
                torch.cat(
                    [
                        F.interpolate(
                            d2, size=e1.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        e1,
                    ],
                    dim=1,
                )
            )

            direct_logits = self.direct_head(d1)
            if self.cfg.head_mode == "direct_no_svf":
                # Genuinely warp-free direct U-Net + COV (zero SVF compute or atlas prior)
                zero_flow = torch.zeros(
                    (bsz, 2, d1.shape[-2], d1.shape[-1]),
                    dtype=d1.dtype,
                    device=d1.device,
                )
                fg_mask = x[:, 0:1]
                return {
                    "logits": direct_logits,
                    "direct_logits": direct_logits,
                    "warped_mask": fg_mask,
                    "warped_probs": self.atlas_probs.expand(bsz, -1, -1, -1),
                    "velocity": zero_flow,
                    "disp_norm": zero_flow,
                    "polarity_logit": polarity_logit,
                }

            vel_raw = torch.tanh(self.svf_head(d1)) * float(self.cfg.max_flow_norm)
            vel_norm = self._smooth_velocity(vel_raw)
            disp_norm = self.stn.integrate_svf(vel_norm)

            atlas_m = self.atlas_mask.expand(bsz, -1, -1, -1)
            atlas_p = self.atlas_probs.expand(bsz, -1, -1, -1)
            warped_mask = self.stn.warp(atlas_m, disp_norm)
            warped_probs = self.stn.warp(atlas_p, disp_norm).clamp(1e-4, 1.0)
            warped_logp = torch.log(warped_probs)

            if self.cfg.head_mode == "svf_only":
                # Pure diffeomorphic 3D atlas warp (keeps graph connected cleanly)
                fused_logits = warped_logp + 0.0 * direct_logits
            elif self.cfg.head_mode == "direct_only":
                # Direct segmentation logits with auxiliary SVF multi-task regularization
                fused_logits = direct_logits + 0.0 * warped_logp
            else:
                gate = torch.sigmoid(
                    self.fusion_gate(torch.cat([d1, warped_probs], dim=1))
                )
                fused_logits = direct_logits + gate * warped_logp
            return {
                "logits": fused_logits,
                "direct_logits": direct_logits,
                "warped_mask": warped_mask,
                "warped_probs": warped_probs,
                "velocity": vel_norm,
                "disp_norm": disp_norm,
                "polarity_logit": polarity_logit,
            }

    return MousePartMorphNet(cfg)


def count_model_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _flip_input_180_torch(xb: Any) -> Any:
    """Rotate a canonical ``(B, C_in, S, S)`` input tensor by 180 deg keeping static coords."""
    torch = _require_torch()
    xf = torch.flip(xb, dims=(-2, -1)).clone()
    if xf.shape[1] >= 5:
        xf[:, 3:5] = xb[:, 3:5]
    return xf


def compute_morph_net_loss(
    outputs: Mapping[str, Any],
    target_part_ids: Any,
    target_mask: Any,
    *,
    has_part_label: Optional[Any] = None,
    sample_weights: Optional[Any] = None,
    silhouette_weight: float = 0.55,
    smoothness_weight: float = 0.08,
    jacobian_weight: float = 1.5,
    boundary_weight: float = 0.65,
    tversky_weight: float = 0.55,
    polarity_neg_logit: Optional[Any] = None,
    polarity_weight: float = 0.18,
) -> Tuple[Any, Dict[str, float]]:
    """Composite supervised + boundary/Tversky + diffeomorphic Jacobian + COV loss."""
    torch = _require_torch()
    import torch.nn.functional as F

    logits = outputs["logits"]
    warped_mask = outputs["warped_mask"]
    vel = outputs["velocity"]
    disp_norm = outputs["disp_norm"]
    n_cls = int(logits.shape[1])

    # Upweight minority anatomical regions (snout, ears, limbs, tail) over large torso/bg.
    if n_cls == 6:  # semantic: bg, head, snout, ear, torso, tail
        w = torch.tensor(
            [0.35, 1.35, 2.80, 2.90, 1.00, 2.30],
            device=logits.device,
            dtype=torch.float32,
        )
    elif n_cls == 4:  # coarse: bg, head, torso, tail
        w = torch.tensor(
            [0.35, 1.40, 1.00, 2.10],
            device=logits.device,
            dtype=torch.float32,
        )
    else:
        w = torch.ones(n_cls, device=logits.device, dtype=torch.float32)
        w[0] = 0.35

    if has_part_label is None:
        sup_mask = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
    else:
        sup_mask = has_part_label.bool()

    tgt_m = target_mask.float()
    if tgt_m.ndim == 3:
        tgt_m = tgt_m.unsqueeze(1)

    if bool(sup_mask.any()):
        sup_logits = logits[sup_mask]
        sup_targets = target_part_ids[sup_mask].long()
        sup_fg = tgt_m[sup_mask]
        sup_weights = (
            sample_weights[sup_mask].float().clamp(min=0.0)
            if sample_weights is not None
            else None
        )
        ce_map = F.cross_entropy(sup_logits, sup_targets, weight=w, reduction="none")
        # Emphasize 3x3 anatomical part-transition boundaries inside foreground
        if float(boundary_weight) > 0.0:
            y_f = sup_targets.unsqueeze(1).float()
            y_max = F.max_pool2d(y_f, kernel_size=3, stride=1, padding=1)
            y_min = -F.max_pool2d(-y_f, kernel_size=3, stride=1, padding=1)
            bnd = ((y_max != y_min).float() * sup_fg).squeeze(1)
            ce_weighted_map = ce_map * (1.0 + float(boundary_weight) * bnd)
        else:
            ce_weighted_map = ce_map

        if sup_weights is not None:
            w_mean = sup_weights.mean()
            if float(w_mean.detach().item()) > 0.0:
                ce_per_sample = ce_weighted_map.mean(dim=(1, 2))
                loss_ce = (ce_per_sample * sup_weights).mean()
            else:
                loss_ce = torch.zeros((), device=logits.device)
        else:
            loss_ce = ce_weighted_map.mean()

        probs = F.softmax(sup_logits, dim=1)
        tgt_oh = (
            F.one_hot(sup_targets.clamp(0, n_cls - 1), num_classes=n_cls)
            .permute(0, 3, 1, 2)
            .float()
        )
        # Foreground-masked Soft Dice + Recall-weighted Tversky for tiny parts (snout/ear/tail)
        fg_probs = probs[:, 1:] * sup_fg
        fg_tgt = tgt_oh[:, 1:] * sup_fg
        if sup_weights is not None:
            w_mean = sup_weights.mean()
            if float(w_mean.detach().item()) > 0.0:
                sw_4d = sup_weights.view(-1, 1, 1, 1)
                tp = (fg_probs * fg_tgt * sw_4d).sum(dim=(0, 2, 3))
                fp = (fg_probs * (1.0 - fg_tgt) * sw_4d).sum(dim=(0, 2, 3))
                fn = ((1.0 - fg_probs) * fg_tgt * sw_4d).sum(dim=(0, 2, 3))
                dice_per_c = (2.0 * tp + 1.0) / (2.0 * tp + fp + fn + 1.0)
                loss_dice = (1.0 - dice_per_c).mean() * w_mean
                tversky_per_c = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
                loss_tversky = (1.0 - tversky_per_c).mean() * w_mean
                fg_dice_val = float(dice_per_c.mean().detach().item())
            else:
                loss_dice = torch.zeros((), device=logits.device)
                loss_tversky = torch.zeros((), device=logits.device)
                fg_dice_val = 0.0
        else:
            tp = (fg_probs * fg_tgt).sum(dim=(0, 2, 3))
            fp = (fg_probs * (1.0 - fg_tgt)).sum(dim=(0, 2, 3))
            fn = ((1.0 - fg_probs) * fg_tgt).sum(dim=(0, 2, 3))
            dice_per_c = (2.0 * tp + 1.0) / (2.0 * tp + fp + fn + 1.0)
            loss_dice = (1.0 - dice_per_c).mean()
            tversky_per_c = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
            loss_tversky = (1.0 - tversky_per_c).mean()
            fg_dice_val = float(dice_per_c.mean().detach().item())
    else:
        loss_ce = torch.zeros((), device=logits.device)
        loss_dice = torch.zeros((), device=logits.device)
        loss_tversky = torch.zeros((), device=logits.device)
        fg_dice_val = 0.0

    # VoxelMorph silhouette registration loss (works even on unlabeled Cutie masks!)
    sil_inter = (warped_mask * tgt_m).sum(dim=(1, 2, 3))
    sil_denom = warped_mask.sum(dim=(1, 2, 3)) + tgt_m.sum(dim=(1, 2, 3))
    sil_dice = (2.0 * sil_inter + 1.0) / (sil_denom + 1.0)
    loss_sil = (1.0 - sil_dice).mean() + 0.35 * F.l1_loss(warped_mask, tgt_m)

    # Pixel-scaled spatial diffusion regularizer on stationary velocity field ||grad v_px||^2
    H_v, W_v = int(vel.shape[-2]), int(vel.shape[-1])
    px_scale = 0.5 * float(max(H_v, W_v) - 1)
    dv_dx = (vel[:, :, :, 1:] - vel[:, :, :, :-1]) * px_scale
    dv_dy = (vel[:, :, 1:, :] - vel[:, :, :-1, :]) * px_scale
    loss_smooth = (dv_dx * dv_dx).mean() + (dv_dy * dv_dy).mean()

    # Explicit Diffeomorphic Jacobian Positivity Barrier on integrated warp phi = Id + u
    ux_px = disp_norm[:, 0] * (0.5 * float(W_v - 1))
    uy_px = disp_norm[:, 1] * (0.5 * float(H_v - 1))
    dux_dx = ux_px[:, :-1, 1:] - ux_px[:, :-1, :-1]
    dux_dy = ux_px[:, 1:, :-1] - ux_px[:, :-1, :-1]
    duy_dx = uy_px[:, :-1, 1:] - uy_px[:, :-1, :-1]
    duy_dy = uy_px[:, 1:, :-1] - uy_px[:, :-1, :-1]
    det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    loss_jac = F.relu(0.20 - det_j).pow(2).mean() + 0.01 * (det_j - 1.0).pow(2).mean()
    folded_ratio = float((det_j <= 0.0).float().mean().detach().item())

    # Canonical Orientation Verification (COV) contrastive BCE + margin loss
    pol_pos = outputs.get("polarity_logit")
    if (
        pol_pos is not None
        and polarity_neg_logit is not None
        and float(polarity_weight) > 0.0
    ):
        ones = torch.ones_like(pol_pos)
        zeros = torch.zeros_like(polarity_neg_logit)
        loss_pol = (
            0.5
            * (
                F.binary_cross_entropy_with_logits(pol_pos, ones)
                + F.binary_cross_entropy_with_logits(polarity_neg_logit, zeros)
            )
            + 0.5 * F.softplus(-(pol_pos - polarity_neg_logit)).mean()
        )
    else:
        loss_pol = torch.zeros((), device=logits.device)

    total = (
        loss_ce
        + 1.05 * loss_dice
        + float(tversky_weight) * loss_tversky
        + float(silhouette_weight) * loss_sil
        + float(smoothness_weight) * loss_smooth
        + float(jacobian_weight) * loss_jac
        + float(polarity_weight) * loss_pol
    )
    return total, {
        "total": float(total.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "dice_loss": float(loss_dice.detach().item()),
        "fg_dice": fg_dice_val,
        "sil_dice": float(sil_dice.mean().detach().item()),
        "smooth": float(loss_smooth.detach().item()),
        "jac_loss": float(loss_jac.detach().item()),
        "folded_ratio": folded_ratio,
        "pol_loss": float(loss_pol.detach().item()),
    }


# ---------------------------------------------------------------------------
# Safe checkpoint persistence & ONNX export
# ---------------------------------------------------------------------------


def save_morph_net_checkpoint(
    model: Any,
    path: str | Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    fp16: bool = True,
) -> Path:
    """Atomically save a compact FP16 :class:`MousePartMorphNet` checkpoint."""
    torch = _require_torch()
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve full FP32 precision for spatial grid & atlas probability buffers
    fp32_buffer_names = {name for name, _buf in model.named_buffers()}
    state: Dict[str, Any] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if (
            fp16
            and t.is_floating_point()
            and t.ndim >= 2
            and k not in fp32_buffer_names
        ):
            t = t.half()
        state[k] = t

    payload = {
        "format": "annolid_mouse_part_morph_net_v1",
        "config": asdict(model.cfg),
        "state_dict": state,
        "metadata": dict(metadata or {}),
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=".morphnet_", suffix=".pt.tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(out_path))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return out_path


def load_morph_net_checkpoint(
    path: str | Path,
    *,
    device: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a saved :class:`MousePartMorphNet` checkpoint using :func:`safe_torch_load`."""
    from annolid.utils.safe_torch_load import safe_torch_load

    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MousePartMorphNet checkpoint not found: {resolved}")
    raw = safe_torch_load(str(resolved), map_location="cpu")
    if not isinstance(raw, Mapping) or "state_dict" not in raw:
        raise ValueError(f"Invalid MousePartMorphNet checkpoint format: {resolved}")

    cfg_dict = dict(raw.get("config") or {})
    if "channels" in cfg_dict:
        cfg_dict["channels"] = tuple(int(c) for c in cfg_dict["channels"])
    if "part_names" in cfg_dict:
        cfg_dict["part_names"] = tuple(str(p) for p in cfg_dict["part_names"])
    cfg_dict.setdefault("use_aspp", False)
    cfg_dict.setdefault("head_mode", "dual_gated")
    cfg_dict.setdefault("smooth_svf", False)
    cfg_dict.setdefault("use_polarity_head", False)
    cfg = MousePartMorphNetConfig(**cfg_dict)

    model = build_mouse_part_morph_net(cfg)
    sd = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in raw["state_dict"].items()
    }
    model.load_state_dict(sd, strict=True)
    dev = resolve_morph_device(device)
    model.to(dev)
    model.eval()
    return model, dict(raw.get("metadata") or {})


def _onnx_meta_path(onnx_path: Path) -> Path:
    return onnx_path.with_name(f"{onnx_path.name}.meta.json")


def _softmax_chw_numpy(logits_chw: np.ndarray) -> np.ndarray:
    shifted = logits_chw - np.max(logits_chw, axis=0, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 40.0))
    return (ex / np.maximum(np.sum(ex, axis=0, keepdims=True), 1e-8)).astype(np.float32)


def export_morph_net_onnx(
    model: Any,
    output_path: str | Path,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    verify_parity: bool = False,
) -> Path:
    """Atomically export a trained :class:`MousePartMorphNet` to ONNX + metadata sidecar.

    Outputs ``(logits, warped_mask, disp_norm)`` for pure ONNX Runtime inference with
    zero PyTorch dependency at runtime.
    """
    torch = _require_torch()
    import torch.nn as nn

    class _OnnxWrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.inner(x)
            return (
                out["logits"],
                out["warped_mask"],
                out["disp_norm"],
                out["polarity_logit"],
            )

    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg
    cpu_model = build_mouse_part_morph_net(cfg)
    cpu_model.load_state_dict(
        {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        strict=True,
    )
    cpu_model.eval()
    wrapper = _OnnxWrapper(cpu_model)
    wrapper.eval()
    dummy = torch.zeros(1, cfg.in_channels, cfg.input_size, cfg.input_size)

    fd, tmp_name = tempfile.mkstemp(
        prefix=".morphnet_", suffix=".onnx.tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    try:
        with torch.inference_mode():
            exported_modern = False
            try:
                batch_dim = torch.export.Dim("batch", min=1, max=64)
                torch.onnx.export(
                    wrapper,
                    (dummy,),
                    tmp_name,
                    input_names=["input"],
                    output_names=[
                        "logits",
                        "warped_mask",
                        "disp_norm",
                        "polarity_logit",
                    ],
                    dynamic_shapes={"x": {0: batch_dim}},
                    opset_version=18,
                    dynamo=True,
                    external_data=False,
                )
                exported_modern = True
            except Exception:
                exported_modern = False

            if not exported_modern:
                export_kwargs: Dict[str, Any] = {
                    "input_names": ["input"],
                    "output_names": [
                        "logits",
                        "warped_mask",
                        "disp_norm",
                        "polarity_logit",
                    ],
                    "dynamic_axes": {
                        "input": {0: "batch"},
                        "logits": {0: "batch"},
                        "warped_mask": {0: "batch"},
                        "disp_norm": {0: "batch"},
                        "polarity_logit": {0: "batch"},
                    },
                    "opset_version": 16,
                }
                try:
                    torch.onnx.export(
                        wrapper, dummy, tmp_name, dynamo=False, **export_kwargs
                    )
                except TypeError:
                    torch.onnx.export(wrapper, dummy, tmp_name, **export_kwargs)
        # Strip verbose dynamo node.metadata_props debug strings (~35% protobuf size savings)
        try:
            import onnx

            om = onnx.load(tmp_name)
            for node in om.graph.node:
                del node.metadata_props[:]
            del om.metadata_props[:]
            onnx.save(om, tmp_name)
        except Exception as exc:
            logging.getLogger(__name__).debug(
                "Skipping optional ONNX metadata stripping for %s: %s", out_path, exc
            )
        os.replace(tmp_name, str(out_path))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise

    meta_payload = {
        "format": "annolid_mouse_part_morph_net_onnx_v1",
        "config": asdict(cfg),
        "metadata": dict(metadata or {}),
    }
    atomic_write_json(_onnx_meta_path(out_path), meta_payload)

    if verify_parity:
        max_diff = verify_morph_net_onnx_parity(cpu_model, out_path)
        if max_diff > 1e-2:
            raise RuntimeError(
                f"ONNX export numerical parity check failed (max_abs_diff={max_diff:.4f})."
            )
    return out_path


def verify_morph_net_onnx_parity(
    model: Any,
    onnx_path: str | Path,
    *,
    seed: int = 0,
) -> float:
    """Verify ONNX Runtime numerical parity against PyTorch across B=1 and B=4 masked inputs."""
    torch = _require_torch()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required to verify MousePartMorphNet ONNX parity."
        ) from exc

    cfg = model.cfg
    rng = np.random.default_rng(int(seed))
    S = int(cfg.input_size)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

    def _make_batch(bsz: int) -> np.ndarray:
        tensors = []
        for _ in range(bsz):
            cy = float(rng.uniform(0.42 * S, 0.58 * S))
            cx = float(rng.uniform(0.42 * S, 0.58 * S))
            rx = float(rng.uniform(0.24 * S, 0.36 * S))
            ry = float(rng.uniform(0.11 * S, 0.20 * S))
            m_b = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            rgb = (
                rng.integers(20, 235, size=(S, S, 3), dtype=np.uint8)
                if cfg.use_rgb
                else None
            )
            tensors.append(
                build_morph_input_tensor(m_b, square_rgb=rgb, use_rgb=cfg.use_rgb)
            )
        return np.stack(tensors, axis=0).astype(np.float32)

    cpu_model = build_mouse_part_morph_net(cfg)
    cpu_model.load_state_dict(
        {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        strict=True,
    )
    cpu_model.eval()
    sess = ort.InferenceSession(
        str(Path(onnx_path).expanduser().resolve()),
        providers=["CPUExecutionProvider"],
    )
    max_diff = 0.0
    for bsz in (1, 4):
        x_np = _make_batch(bsz)
        with torch.inference_mode():
            pt = cpu_model(torch.from_numpy(x_np))
            pt_vals = (
                pt["logits"].numpy(),
                pt["warped_mask"].numpy(),
                pt["disp_norm"].numpy(),
                pt["polarity_logit"].numpy(),
            )
        ort_vals = sess.run(None, {"input": x_np})
        diffs = [float(np.max(np.abs(a - b))) for a, b in zip(pt_vals, ort_vals)]
        if diffs:
            max_diff = max(max_diff, max(diffs))
    return max_diff


def load_morph_net_onnx_metadata(
    path: str | Path,
) -> Tuple[Path, MousePartMorphNetConfig, Dict[str, Any]]:
    """Read ONNX sidecar config & metadata without instantiating an InferenceSession."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"MousePartMorphNet ONNX file not found: {resolved}")

    meta_path = _onnx_meta_path(resolved)
    if not meta_path.is_file():
        alt_meta = resolved.with_suffix(".meta.json")
        if alt_meta.is_file():
            meta_path = alt_meta
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Companion metadata sidecar not found for ONNX model: {meta_path}"
        )

    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg_dict = dict(raw_meta.get("config") or {})
    if "channels" in cfg_dict:
        cfg_dict["channels"] = tuple(int(c) for c in cfg_dict["channels"])
    if "part_names" in cfg_dict:
        cfg_dict["part_names"] = tuple(str(p) for p in cfg_dict["part_names"])
    cfg_dict.setdefault("use_aspp", False)
    cfg_dict.setdefault("head_mode", "dual_gated")
    cfg_dict.setdefault("smooth_svf", False)
    cfg_dict.setdefault("use_polarity_head", False)
    cfg = MousePartMorphNetConfig(**cfg_dict)
    return resolved, cfg, dict(raw_meta.get("metadata") or {})


def load_morph_net_onnx_session(
    path: str | Path,
    *,
    device: Optional[str] = None,
    intra_op_num_threads: Optional[int] = None,
    inter_op_num_threads: int = 1,
) -> Tuple[Any, MousePartMorphNetConfig, Dict[str, Any]]:
    """Load an exported ``MousePartMorphNet`` ONNX model with zero PyTorch dependency."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required to run .onnx MousePartMorphNet checkpoints. "
            "Install onnxruntime or load a .pt checkpoint instead."
        ) from exc

    resolved, cfg, meta = load_morph_net_onnx_metadata(path)
    avail = list(ort.get_available_providers())
    req = str(device or "").strip().lower()
    if req == "cpu":
        providers = ["CPUExecutionProvider"]
    elif req.startswith("cuda") and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif req == "mps" and "CoreMLExecutionProvider" in avail:
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = [
            p
            for p in (
                "CUDAExecutionProvider",
                "CoreMLExecutionProvider",
                "CPUExecutionProvider",
            )
            if p in avail
        ] or ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    if intra_op_num_threads is not None:
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = int(inter_op_num_threads)
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(resolved), sess_options=sess_opts, providers=providers
    )
    return sess, cfg, meta


# ---------------------------------------------------------------------------
# Fast Inference Wrapper (compatible with AtlasRegistrationResult & hybrid SyN)
# ---------------------------------------------------------------------------


def _extract_trunk_zoom_mask(
    work_mask: np.ndarray,
    *,
    min_dilation_ratio: float = 1.35,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Isolate an elongated protruding thin tail from the trunk core for dual-scale zoom.

    When a tracked instance mask spans a long protruding tail, fitting the entire mask
    into a square ``64x64`` SVF grid dilutes head/snout/ear resolution by 2-3x.
    Returns ``(trunk_mask, tail_mask)`` when stripping the thin protruding tail shrinks
    the tight square crop span by at least ``min_dilation_ratio``, else ``None``.
    """
    m = np.asarray(work_mask, dtype=bool)
    n_fg = int(np.count_nonzero(m))
    if n_fg < 64:
        return None
    ys_all, xs_all = np.nonzero(m)
    full_span = float(
        max(xs_all.max() - xs_all.min() + 1, ys_all.max() - ys_all.min() + 1)
    )
    if full_span < 20.0:
        return None

    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    max_dt = float(dt[m].max())
    if max_dt < 3.0:
        return None

    core = m & (dt >= 0.42 * max_dt)
    if int(np.count_nonzero(core)) < 24:
        return None
    dil_r = max(2, int(math.ceil(0.68 * max_dt)) + 2)
    k_core = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1)
    )
    near_core = cv2.dilate(core.astype(np.uint8), k_core) > 0
    protruding = m & (~near_core)
    if int(np.count_nonzero(protruding)) < max(8, int(0.015 * n_fg)):
        return None

    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(
        protruding.astype(np.uint8), connectivity=8
    )
    if n_cc <= 1:
        return None

    tail_mask = np.zeros_like(m, dtype=bool)
    for cid in range(1, n_cc):
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < max(8, int(0.015 * n_fg)):
            continue
        ty, tx = np.nonzero(cc_lbl == cid)
        span_c = math.hypot(float(tx.max() - tx.min()), float(ty.max() - ty.min()))
        if span_c < 0.22 * full_span:
            continue
        pts_c = np.stack([tx, ty], axis=1).astype(np.float32)
        if pts_c.shape[0] >= 4:
            evals = np.sort(np.maximum(np.linalg.eigvalsh(np.cov(pts_c.T)), 1e-4))
            elong = float(math.sqrt(evals[1] / evals[0]))
            if elong < 1.80:
                continue
        tail_mask |= cc_lbl == cid

    if not np.any(tail_mask):
        return None
    trunk_mask = m & (~tail_mask)
    if int(np.count_nonzero(trunk_mask)) < max(40, int(0.45 * n_fg)):
        return None

    ys_t, xs_t = np.nonzero(trunk_mask)
    trunk_span = float(max(xs_t.max() - xs_t.min() + 1, ys_t.max() - ys_t.min() + 1))
    if full_span / max(1.0, trunk_span) < float(min_dilation_ratio):
        return None
    return trunk_mask, tail_mask


class MousePartMorphNetPredictor:
    """Inference predictor for PyTorch (``.pt``) or ONNX Runtime (``.onnx``) checkpoints."""

    def __init__(
        self,
        model: Optional[Any] = None,
        *,
        device: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        onnx_session: Optional[Any] = None,
        config: Optional[MousePartMorphNetConfig] = None,
        dual_scale_trunk_zoom: bool = False,
        compute_diagnostics: bool = True,
        batch_orientations: bool = True,
    ) -> None:
        if onnx_session is not None:
            if config is None:
                raise ValueError(
                    "config is required when initializing from onnx_session."
                )
            self.backend = "onnxruntime"
            self.onnx_session = onnx_session
            self.model = None
            self.device = str(device or "cpu")
            self.cfg: MousePartMorphNetConfig = config
        else:
            if model is None:
                raise ValueError("Either model or onnx_session must be provided.")
            self.backend = "torch"
            self.onnx_session = None
            self.device = resolve_morph_device(device)
            self.model = model.to(self.device)
            self.model.eval()
            self.cfg = model.cfg
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.dual_scale_trunk_zoom: bool = bool(dual_scale_trunk_zoom)
        self.compute_diagnostics: bool = bool(compute_diagnostics)
        self.batch_orientations: bool = bool(batch_orientations)
        self._last_heading_by_instance: Dict[str, Tuple[float, float]] = {}
        self._last_winning_candidate_idx: int = 0
        self._last_forward_batch_calls: int = 0
        self._last_forward_candidates: int = 0

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: Optional[str] = None,
        dual_scale_trunk_zoom: bool = False,
        compute_diagnostics: bool = True,
        batch_orientations: bool = True,
        intra_op_num_threads: Optional[int] = None,
    ) -> "MousePartMorphNetPredictor":
        resolved = Path(path).expanduser().resolve()
        if resolved.suffix.lower() == ".onnx":
            sess, cfg, meta = load_morph_net_onnx_session(
                resolved,
                device=device,
                intra_op_num_threads=intra_op_num_threads,
            )
            return cls(
                None,
                device=device,
                metadata=meta,
                onnx_session=sess,
                config=cfg,
                dual_scale_trunk_zoom=dual_scale_trunk_zoom,
                compute_diagnostics=compute_diagnostics,
                batch_orientations=batch_orientations,
            )
        model, meta = load_morph_net_checkpoint(resolved, device=device)
        return cls(
            model,
            device=device,
            metadata=meta,
            dual_scale_trunk_zoom=dual_scale_trunk_zoom,
            compute_diagnostics=compute_diagnostics,
            batch_orientations=batch_orientations,
        )

    def reset_temporal_state(self) -> None:
        self._last_heading_by_instance.clear()
        self._last_winning_candidate_idx = 0

    def _run_raw_forward_batch(
        self, x_batch: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run batched forward pass returning ``(probs_bkhw, warped_bhw, disp_b2hw, pol_b)``."""
        x_in = np.asarray(x_batch, dtype=np.float32)
        bsz = int(x_in.shape[0])
        if self.backend == "onnxruntime":
            out_list = self.onnx_session.run(None, {"input": x_in})
            logits_b = np.asarray(out_list[0], dtype=np.float32)
            probs_b = np.stack(
                [_softmax_chw_numpy(logits_b[i]) for i in range(bsz)], axis=0
            )
            if len(out_list) >= 3:
                warped_b = np.asarray(out_list[1][:, 0], dtype=np.float32)
                disp_b = np.asarray(out_list[2], dtype=np.float32)
            else:
                warped_b = (1.0 - probs_b[:, 0]).astype(np.float32)
                disp_b = np.asarray(out_list[1], dtype=np.float32)
            if len(out_list) >= 4 and self.cfg.use_polarity_head:
                pl_b = np.asarray(out_list[3], dtype=np.float32).reshape(bsz)
                pol_b = (1.0 / (1.0 + np.exp(-np.clip(pl_b, -30.0, 30.0)))).astype(
                    np.float32
                )
            else:
                pol_b = np.full((bsz,), 0.5, dtype=np.float32)
            return probs_b, warped_b, disp_b, pol_b

        torch = _require_torch()
        import torch.nn.functional as F

        x_t = torch.from_numpy(x_in).to(self.device)
        with torch.inference_mode():
            out = self.model(x_t)
            probs_b = F.softmax(out["logits"], dim=1).detach().cpu().numpy()
            warped_b = out["warped_mask"][:, 0].detach().cpu().numpy()
            disp_b = out["disp_norm"].detach().cpu().numpy()
            if self.cfg.use_polarity_head and "polarity_logit" in out:
                pl_b = out["polarity_logit"].detach().cpu().numpy().reshape(bsz)
                pol_b = (1.0 / (1.0 + np.exp(-np.clip(pl_b, -30.0, 30.0)))).astype(
                    np.float32
                )
            else:
                pol_b = np.full((bsz,), 0.5, dtype=np.float32)
        return probs_b, warped_b, disp_b, pol_b

    def _run_raw_forward(
        self, x_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run single-item forward pass returning ``(probs_full, warped_mask, disp_norm, pol_prob)``."""
        probs_b, warped_b, disp_b, pol_b = self._run_raw_forward_batch(x_np[None, ...])
        return probs_b[0], warped_b[0], disp_b[0], float(pol_b[0])

    def predict_crop(
        self,
        crop: _InstanceCrop,
        *,
        instance_label: str = "mouse",
        polarity_override: str = "auto",
        velocity_xy: Optional[Tuple[float, float]] = None,
        camera_view: Optional[str] = None,
        dual_scale_trunk_zoom: Optional[bool] = None,
    ) -> AtlasRegistrationResult:
        """Predict dense body-part probabilities & diffeomorphic warp field on ``crop``."""
        use_zoom = (
            self.dual_scale_trunk_zoom
            if dual_scale_trunk_zoom is None
            else bool(dual_scale_trunk_zoom)
        )
        full_res = self._predict_crop_single(
            crop,
            instance_label=instance_label,
            polarity_override=polarity_override,
            velocity_xy=velocity_xy,
            camera_view=camera_view,
        )
        if not use_zoom:
            return full_res

        work_mask = np.asarray(crop.work_mask, dtype=bool)
        split = _extract_trunk_zoom_mask(work_mask)
        if split is None:
            return full_res
        trunk_mask, tail_mask = split

        # Compute exact tail-to-trunk anterior direction before stripping tail so Pass 2
        # gets 2-3x higher trunk/head/ear resolution without ever losing tail polarity!
        ty_m, tx_m = np.nonzero(tail_mask)
        ky_m, kx_m = np.nonzero(trunk_mask)
        hint_vec: Optional[Tuple[float, float]] = None
        if tx_m.size > 0 and kx_m.size > 0:
            vx_h = float(kx_m.mean() - tx_m.mean())
            vy_h = float(ky_m.mean() - ty_m.mean())
            nrm_h = math.hypot(vx_h, vy_h)
            if nrm_h > 2.0:
                hint_vec = (vx_h / nrm_h, vy_h / nrm_h)

        # Run a trunk-locked zoomed diffeomorphic pass (2-3x higher head/snout/ear resolution!)
        # anchored by Pass 1's tail-to-trunk polarity vector while keeping COV verification.
        zoom_crop = replace(crop, work_mask=trunk_mask)
        saved_prev = self._last_heading_by_instance.get(instance_label)
        zoom_res = self._predict_crop_single(
            zoom_crop,
            instance_label=instance_label,
            polarity_override=polarity_override,
            velocity_xy=velocity_xy,
            camera_view=camera_view,
            anterior_hint_vec=hint_vec,
        )
        # Restore full-pass heading when full pass had an unambiguous protruding tail cue
        if full_res.metrics.polarity_cue_used == "tail" and saved_prev is not None:
            self._last_heading_by_instance[instance_label] = saved_prev

        # Compose zoomed trunk probabilities + full-mask tail probabilities (0 px leakage!)
        full_p = full_res.work_part_probs
        zoom_p = zoom_res.work_part_probs
        K = full_p.shape[0]
        comp = np.zeros_like(full_p, dtype=np.float32)
        # On the trunk core, prefer zoomed probabilities (suppressing spurious tail bleed)
        tail_idx = (
            self.cfg.part_names.index("tail") if "tail" in self.cfg.part_names else -1
        )
        zoom_clean = zoom_p.copy()
        if tail_idx >= 0 and K > 1:
            zoom_clean[tail_idx] *= 0.25
        comp[:, trunk_mask] = (
            0.80 * zoom_clean[:, trunk_mask] + 0.20 * full_p[:, trunk_mask]
        )
        # On the isolated protruding tail, keep full-pass tail prediction cleanly
        comp[:, tail_mask] = full_p[:, tail_mask]
        if tail_idx >= 0:
            comp[tail_idx, tail_mask] = np.maximum(comp[tail_idx, tail_mask], 0.85)
        comp = _fill_uncovered_work_probs(comp, work_mask)

        full_res.work_part_probs = comp
        full_res.metrics.folded_pixel_ratio = round(
            max(
                float(full_res.metrics.folded_pixel_ratio),
                float(zoom_res.metrics.folded_pixel_ratio),
            ),
            4,
        )
        full_res.metrics.min_jacobian = round(
            min(
                float(full_res.metrics.min_jacobian),
                float(zoom_res.metrics.min_jacobian),
            ),
            4,
        )
        full_res.metrics.polarity_margin = round(
            max(
                float(full_res.metrics.polarity_margin),
                float(zoom_res.metrics.polarity_margin),
            ),
            4,
        )
        full_res.metrics.runtime_ms = round(
            float(full_res.metrics.runtime_ms) + float(zoom_res.metrics.runtime_ms), 2
        )
        return full_res

    def _predict_crop_single(
        self,
        crop: _InstanceCrop,
        *,
        instance_label: str = "mouse",
        polarity_override: str = "auto",
        velocity_xy: Optional[Tuple[float, float]] = None,
        camera_view: Optional[str] = None,
        anterior_hint_vec: Optional[Tuple[float, float]] = None,
    ) -> AtlasRegistrationResult:
        """Single-scale diffeomorphic prediction on ``crop``."""
        t0 = time.perf_counter()
        S = int(self.cfg.input_size)
        work_mask = np.asarray(crop.work_mask, dtype=bool)
        wh, ww = work_mask.shape

        mapping = _build_square_mapping(work_mask, square_size=S, pad_ratio=0.24)
        square_mask = _crop_mask_to_square_area_preserving(
            work_mask, mapping, threshold=0.15
        )
        square_rgb = (
            _crop_to_square(
                crop.work_rgb,
                mapping,
                interpolation=cv2.INTER_LINEAR,
                border_value=0,
            ).astype(np.uint8)
            if crop.work_rgb is not None and crop.work_rgb.size > 0
            else None
        )
        vel_sq: Optional[Tuple[float, float]] = None
        if velocity_xy is not None:
            sq_scale = float(S) / max(1.0, float(mapping.src_span))
            vel_sq = (
                float(velocity_xy[0]) * sq_scale,
                float(velocity_xy[1]) * sq_scale,
            )

        rot_deg = 0.0
        pose_frame = estimate_body_frame_pose(square_mask)
        prev_h = self._last_heading_by_instance.get(instance_label)
        if self.cfg.canonical_align and np.any(square_mask):
            ax_x, ax_y = pose_frame.axial_vec
            if (
                anterior_hint_vec is not None
                and (ax_x * anterior_hint_vec[0] + ax_y * anterior_hint_vec[1]) < 0.0
            ):
                ax_x, ax_y = -ax_x, -ax_y
            elif prev_h is not None and (ax_x * prev_h[0] + ax_y * prev_h[1]) < 0.0:
                ax_x, ax_y = -ax_x, -ax_y
            rot_deg = math.degrees(math.atan2(ax_y, ax_x))
            if str(polarity_override).strip().lower() == "flip":
                rot_deg += 180.0

        def _prep_at_angle(angle: float) -> Tuple[np.ndarray, np.ndarray]:
            if abs(angle) > 1e-3:
                m_rot = (
                    _rotate_square_array(
                        square_mask.astype(np.float32),
                        angle,
                        interpolation=cv2.INTER_LINEAR,
                        border_value=0.0,
                    )
                    > 0.35
                )
                rgb_rot = (
                    _rotate_square_array(
                        square_rgb,
                        angle,
                        interpolation=cv2.INTER_LINEAR,
                        border_value=(0, 0, 0),
                    )
                    if square_rgb is not None and self.cfg.use_rgb
                    else None
                )
            else:
                m_rot = square_mask
                rgb_rot = square_rgb if self.cfg.use_rgb else None
            x_np = build_morph_input_tensor(
                m_rot, square_rgb=rgb_rot, use_rgb=self.cfg.use_rgb
            )
            return m_rot, x_np

        def _unpack_candidate(
            m_rot: np.ndarray,
            probs_full: np.ndarray,
            warped_m: np.ndarray,
            disp_n: np.ndarray,
            pol_prob: float,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
            fg_p = probs_full[1:]
            peak = float(np.max(fg_p, axis=0)[m_rot].mean()) if np.any(m_rot) else 0.0
            if self.cfg.head_mode == "direct_no_svf":
                return fg_p, warped_m, disp_n, peak, float(pol_prob)
            sil_d, _ = _binary_dice_and_iou(warped_m >= 0.45, m_rot)
            return fg_p, warped_m, disp_n, 0.55 * peak + 0.45 * sil_d, float(pol_prob)

        def _forward_at_angles(
            angles: Sequence[float],
        ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
            prepped = [_prep_at_angle(a) for a in angles]
            if self.batch_orientations and len(prepped) > 1:
                x_b = np.stack([p[1] for p in prepped], axis=0)
                probs_b, wm_b, disp_b, pol_b = self._run_raw_forward_batch(x_b)
                self._last_forward_batch_calls += 1
                self._last_forward_candidates += len(prepped)
                return [
                    _unpack_candidate(
                        prepped[i][0], probs_b[i], wm_b[i], disp_b[i], float(pol_b[i])
                    )
                    for i in range(len(prepped))
                ]
            out_list = []
            for m_rot, x_np in prepped:
                pf, wm, dn, pp = self._run_raw_forward(x_np)
                self._last_forward_batch_calls += 1
                self._last_forward_candidates += 1
                out_list.append(_unpack_candidate(m_rot, pf, wm, dn, pp))
            return out_list

        self._last_forward_batch_calls = 0
        self._last_forward_candidates = 0

        pol_mode = str(polarity_override).strip().lower()
        polarity_margin = 1.0
        polarity_cue = "override" if pol_mode != "auto" else "temporal"
        if self.cfg.canonical_align and pol_mode == "auto":
            from annolid.segmentation.ants_registration import (
                _estimate_tail_and_polarity_cues,
            )

            cues = _estimate_tail_and_polarity_cues(
                square_mask,
                pose_frame,
                square_rgb=square_rgb,
                velocity_sq=vel_sq,
            )
            tail_vec = cues.get("tail_to_core_vec")
            vel_vec = cues.get("velocity_vec")
            taper_vec = cues.get("taper_vec")
            rgb_vec = cues.get("rgb_anterior_vec")
            if tail_vec is not None:
                polarity_cue = "tail"
            elif vel_vec is not None:
                polarity_cue = "motion"
            elif prev_h is not None:
                polarity_cue = "temporal"
            elif rgb_vec is not None or taper_vec is not None:
                polarity_cue = "rgb_taper"
            else:
                polarity_cue = "geometry"

            eff_view = (
                str(camera_view or self.cfg.camera_view or "auto").strip().lower()
            )
            is_oblique_or_side = eff_view in {"oblique", "side"}
            is_upright_oblique = is_oblique_or_side and (
                abs(math.sin(math.radians(rot_deg))) > 0.45
            )
            is_degenerate_pca = bool(
                cues.get("is_foreshortened_or_huddled")
                or float(pose_frame.aspect_ratio) < 1.38
            )

            def _score_orientation(
                ang: float,
                base_sc: float,
                pol_p: float,
            ) -> float:
                rad_a = math.radians(ang)
                hx, hy = math.cos(rad_a), math.sin(rad_a)
                sc = float(base_sc)
                if self.cfg.use_polarity_head:
                    sc += 0.52 * float(pol_p)
                if tail_vec is not None:
                    sc += 0.35 * (hx * tail_vec[0] + hy * tail_vec[1])
                elif anterior_hint_vec is not None:
                    sc += 0.45 * (hx * anterior_hint_vec[0] + hy * anterior_hint_vec[1])
                if vel_vec is not None:
                    v_str = float(cues.get("velocity_strength", 1.0))
                    sc += 0.28 * v_str * (hx * vel_vec[0] + hy * vel_vec[1])
                if is_oblique_or_side and (abs(hy) > 0.45 or is_degenerate_pca):
                    # In oblique/side views, upright/rearing rodents elevate the head (-y).
                    sc += 0.30 * (-hy)
                if prev_h is not None:
                    sc += 0.18 * (hx * prev_h[0] + hy * prev_h[1])
                if tail_vec is None and taper_vec is not None:
                    sc += 0.10 * (hx * taper_vec[0] + hy * taper_vec[1])
                if tail_vec is None and rgb_vec is not None:
                    sc += 0.09 * (hx * rgb_vec[0] + hy * rgb_vec[1])
                return sc

            # Evaluate candidate orientations (single batched forward when multi-eval is known upfront)
            known_multi = (
                prev_h is None
                or tail_vec is not None
                or vel_vec is not None
                or is_upright_oblique
                or is_degenerate_pca
            )
            if known_multi:
                cand_angles = [rot_deg, rot_deg + 180.0]
                if is_degenerate_pca:
                    cand_angles.extend([rot_deg + 90.0, rot_deg - 90.0])
                outs = _forward_at_angles(cand_angles)
                cand_results = [
                    (_score_orientation(ang_c, raw_scc, polc), ang_c, pc, wmc, dc)
                    for ang_c, (pc, wmc, dc, raw_scc, polc) in zip(cand_angles, outs)
                ]
                need_multi_eval = True
            else:
                p0, wm0, d0, raw_sc0, pol0 = _forward_at_angles([rot_deg])[0]
                cov_uncertain = bool(self.cfg.use_polarity_head and pol0 < 0.72)
                need_multi_eval = cov_uncertain
                if need_multi_eval:
                    p1, wm1, d1, raw_sc1, pol1 = _forward_at_angles([rot_deg + 180.0])[
                        0
                    ]
                    cand_results = [
                        (
                            _score_orientation(rot_deg, raw_sc0, pol0),
                            rot_deg,
                            p0,
                            wm0,
                            d0,
                        ),
                        (
                            _score_orientation(rot_deg + 180.0, raw_sc1, pol1),
                            rot_deg + 180.0,
                            p1,
                            wm1,
                            d1,
                        ),
                    ]
                else:
                    cand_results = []
            if need_multi_eval:
                # Slight hysteresis (+0.015) favoring primary orientation on exact ties
                best_idx = 0
                best_sc = cand_results[0][0]
                for idx_c in range(1, len(cand_results)):
                    if cand_results[idx_c][0] > best_sc + 0.015:
                        best_sc = cand_results[idx_c][0]
                        best_idx = idx_c
                second_sc = max(
                    (
                        cand_results[i][0]
                        for i in range(len(cand_results))
                        if i != best_idx
                    ),
                    default=best_sc - 1.0,
                )
                polarity_margin = float(max(0.0, best_sc - second_sc))
                self._last_winning_candidate_idx = int(best_idx)
                _, rot_deg, fg_probs_rot, warped_m_rot, disp_norm_rot = cand_results[
                    best_idx
                ]
                if self.cfg.use_polarity_head and tail_vec is None and vel_vec is None:
                    if is_oblique_or_side and -math.sin(math.radians(rot_deg)) > 0.45:
                        polarity_cue = "gravity_rearing"
                    else:
                        polarity_cue = "cov_head"
            else:
                self._last_winning_candidate_idx = 0
                fg_probs_rot, warped_m_rot, disp_norm_rot = p0, wm0, d0
        else:
            self._last_winning_candidate_idx = 0
            fg_probs_rot, warped_m_rot, disp_norm_rot, _, _ = _forward_at_angles(
                [rot_deg]
            )[0]

        # Rotate predictions back to square crop frame (keep continuous before upsampling!)
        K = fg_probs_rot.shape[0]
        if abs(rot_deg) > 1e-3:
            sq_probs_cont = np.zeros((K, S, S), dtype=np.float32)
            for k in range(K):
                sq_probs_cont[k] = _rotate_square_array(
                    fg_probs_rot[k],
                    -rot_deg,
                    interpolation=cv2.INTER_LINEAR,
                    border_value=0.0,
                )
            warped_m_sq = _rotate_square_array(
                warped_m_rot, -rot_deg, interpolation=cv2.INTER_LINEAR, border_value=0.0
            )
            # Rotate displacement vectors & image grid back into square coordinates
            dx_px = disp_norm_rot[0] * (0.5 * (S - 1))
            dy_px = disp_norm_rot[1] * (0.5 * (S - 1))
            rad = math.radians(-rot_deg)
            cr, sr = math.cos(rad), math.sin(rad)
            dx_r = _rotate_square_array(
                cr * dx_px + sr * dy_px,
                -rot_deg,
                interpolation=cv2.INTER_LINEAR,
                border_value=0.0,
            )
            dy_r = _rotate_square_array(
                -sr * dx_px + cr * dy_px,
                -rot_deg,
                interpolation=cv2.INTER_LINEAR,
                border_value=0.0,
            )
            disp_px = np.stack([dx_r, dy_r], axis=0).astype(np.float32)
        else:
            sq_probs_cont = fg_probs_rot.astype(np.float32, copy=False)
            warped_m_sq = warped_m_rot.astype(np.float32, copy=False)
            disp_px = (disp_norm_rot * (0.5 * (S - 1))).astype(np.float32)

        # Remap continuous probabilities to native work_crop resolution BEFORE masking
        # and Voronoi-fill any thin foreground tips so argmax never defaults to class 0!
        work_probs = np.zeros((K, wh, ww), dtype=np.float32)
        for k in range(K):
            work_probs[k] = _square_to_crop(
                sq_probs_cont[k],
                mapping,
                interpolation=cv2.INTER_LINEAR,
                border_value=0.0,
            )
        work_probs = _fill_uncovered_work_probs(work_probs, work_mask)

        sq_probs = sq_probs_cont.copy()
        sq_probs[:, ~square_mask] = 0.0
        denom = np.sum(sq_probs, axis=0, keepdims=True)
        sq_probs = np.where(
            denom > 1e-6, sq_probs / np.maximum(denom, 1e-6), 0.0
        ).astype(np.float32)

        # Estimate heading vector for temporal continuity
        head_r = math.radians(rot_deg)
        self._last_heading_by_instance[instance_label] = (
            math.cos(head_r),
            math.sin(head_r),
        )

        el = (
            90.0
            if self.cfg.camera_view == "auto"
            else CAMERA_VIEW_ELEVATION_DEG.get(self.cfg.camera_view, 90.0)
        )
        fitted_pose = Mouse3DPose(
            yaw_deg=((rot_deg + 180.0) % 360.0) - 180.0,
            elevation_deg=el,
        )
        warped_mask_b = warped_m_sq >= 0.45
        dice_f, iou_f = _binary_dice_and_iou(warped_mask_b, square_mask)
        if self.compute_diagnostics:
            # Render matching rigid atlas snapshot for consistent GUI diagnostics
            atlas = Mouse3DAtlas()
            rigid_atlas = atlas.render(
                fitted_pose,
                image_size=(S, S),
                granularity=self.cfg.granularity,
                compute_sdf=True,
                compute_probs=False,
            )
            sdf_sq = compute_normalized_sdf(square_mask)
            sdf_w = compute_normalized_sdf(warped_mask_b)
            ncc_f = _global_ncc(sdf_w, sdf_sq)
            jac = compute_jacobian_determinant(disp_px)
            disp_mag = np.sqrt(disp_px[0] * disp_px[0] + disp_px[1] * disp_px[1])
            if np.any(square_mask):
                min_j = float(np.min(jac[square_mask]))
                mean_j = float(np.mean(jac[square_mask]))
                fold_r = float(np.mean(jac[square_mask] <= 0.0))
                mean_d = float(np.mean(disp_mag[square_mask]))
                max_d = float(np.max(disp_mag[square_mask]))
                part_conf = float(np.max(sq_probs, axis=0)[square_mask].mean())
            else:
                min_j, mean_j, fold_r, mean_d, max_d, part_conf = (
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                )
        else:
            rigid_atlas = None
            ncc_f = 0.0
            jac = np.ones((S, S), dtype=np.float32)
            min_j, mean_j, fold_r, mean_d, max_d = 1.0, 1.0, 0.0, 0.0, 0.0
            part_conf = (
                float(np.max(sq_probs, axis=0)[square_mask].mean())
                if np.any(square_mask)
                else 0.0
            )

        polarity_ambiguous = bool(
            pol_mode == "auto"
            and polarity_cue not in {"override", "keypoints"}
            and polarity_margin < 0.04
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return AtlasRegistrationResult(
            part_names=self.cfg.part_names,
            work_part_probs=work_probs,
            square_part_probs=sq_probs,
            square_fixed_mask=square_mask,
            square_atlas_rigid=rigid_atlas,
            square_warped_atlas_mask=warped_mask_b,
            square_warped_atlas_shading=np.where(
                warped_mask_b, warped_m_sq, 0.0
            ).astype(np.float32),
            displacement_xy=disp_px,
            inverse_displacement_xy=(-disp_px).astype(np.float32),
            jacobian_det=jac,
            fitted_pose=fitted_pose,
            keypoints_work={},
            metrics=RegistrationMetrics(
                dice_rigid=round(dice_f, 4),
                dice_final=round(dice_f, 4),
                iou_final=round(iou_f, 4),
                ncc_sdf_rigid=round(ncc_f, 4),
                ncc_sdf_final=round(ncc_f, 4),
                min_jacobian=round(min_j, 4),
                mean_jacobian=round(mean_j, 4),
                folded_pixel_ratio=round(fold_r, 4),
                mean_displacement_px=round(mean_d, 3),
                max_displacement_px=round(max_d, 3),
                confidence=round(
                    float(
                        np.clip(
                            0.65 * part_conf
                            + 0.35 * dice_f
                            - (0.10 if polarity_ambiguous else 0.0),
                            0.0,
                            1.0,
                        )
                    ),
                    4,
                ),
                runtime_ms=round(runtime_ms, 2),
                polarity_margin=round(float(polarity_margin), 4),
                polarity_ambiguous=polarity_ambiguous,
                polarity_cue_used=polarity_cue,
            ),
            square_to_work_transform=(
                mapping.src_x0,
                mapping.src_y0,
                mapping.src_span,
                float(mapping.square_size),
            ),
        )

    def predict_instance(
        self,
        frame_rgb: np.ndarray,
        instance_mask: np.ndarray,
        *,
        instance_label: str = "mouse",
        crop_size: int = 224,
        crop_padding_ratio: float = 0.12,
        polarity_override: str = "auto",
        velocity_xy: Optional[Tuple[float, float]] = None,
        camera_view: Optional[str] = None,
    ) -> Optional[Tuple[_InstanceCrop, AtlasRegistrationResult]]:
        crop = _prepare_instance_crop(
            frame_rgb,
            instance_mask,
            crop_size=crop_size,
            padding_ratio=crop_padding_ratio,
        )
        if crop is None:
            return None
        vel_work = (
            (
                float(velocity_xy[0]) * crop.scale_x,
                float(velocity_xy[1]) * crop.scale_y,
            )
            if velocity_xy is not None
            else None
        )
        return crop, self.predict_crop(
            crop,
            instance_label=instance_label,
            polarity_override=polarity_override,
            velocity_xy=vel_work,
            camera_view=camera_view,
        )


__all__ = [
    "MORPH_NET_PRESETS",
    "MorphNetTrainConfig",
    "MorphNetTrainingReport",
    "MousePartMorphNetConfig",
    "MousePartMorphNetPredictor",
    "build_morph_input_tensor",
    "build_mouse_part_morph_net",
    "compute_morph_net_loss",
    "count_model_parameters",
    "default_morph_net_checkpoint_dir",
    "default_morph_net_checkpoint_path",
    "ensure_default_morph_net_checkpoint",
    "export_morph_net_onnx",
    "fine_tune_mouse_part_morph_net",
    "generate_synthetic_morph_dataset",
    "load_morph_net_checkpoint",
    "load_morph_net_onnx_session",
    "resolve_morph_device",
    "save_morph_net_checkpoint",
    "train_mouse_part_morph_net",
    "verify_morph_net_onnx_parity",
]
