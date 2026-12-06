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

from dataclasses import asdict, dataclass, field
import json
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
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    AtlasRegistrationResult,
    RegistrationMetrics,
    _binary_dice_and_iou,
    _build_square_mapping,
    _crop_to_square,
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
    seed: int = 42
    device: Optional[str] = None
    include_tail_prob: float = 0.80
    # Optional real Cutie mask adaptation / SyN distillation
    cutie_adaptation_crops: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None
    cutie_pseudo_weight: float = 0.85
    cutie_min_syn_dice: float = 0.72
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
            self.bottleneck = nn.Sequential(
                nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(c4),
                nn.SiLU(inplace=True),
                _MicroResBlock(c4, c4, dilation=2),
                _MicroResBlock(c4, c4, dilation=1),
            )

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

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            bsz = x.shape[0]
            e1 = self.stem(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            b = self.bottleneck(e3)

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

            vel_raw = torch.tanh(self.svf_head(d1)) * float(self.cfg.max_flow_norm)
            # Differentiable fluid smoothing (2x 3x3 average pool) guarantees fold-free warps
            vel_norm = F.avg_pool2d(vel_raw, kernel_size=3, stride=1, padding=1)
            vel_norm = F.avg_pool2d(vel_norm, kernel_size=3, stride=1, padding=1)
            disp_norm = self.stn.integrate_svf(vel_norm)

            atlas_m = self.atlas_mask.expand(bsz, -1, -1, -1)
            atlas_p = self.atlas_probs.expand(bsz, -1, -1, -1)
            warped_mask = self.stn.warp(atlas_m, disp_norm)
            warped_probs = self.stn.warp(atlas_p, disp_norm).clamp(1e-4, 1.0)
            warped_logp = torch.log(warped_probs)

            direct_logits = self.direct_head(d1)
            gate = torch.sigmoid(self.fusion_gate(torch.cat([d1, warped_probs], dim=1)))
            fused_logits = direct_logits + gate * warped_logp
            return {
                "logits": fused_logits,
                "direct_logits": direct_logits,
                "warped_mask": warped_mask,
                "warped_probs": warped_probs,
                "velocity": vel_norm,
                "disp_norm": disp_norm,
            }

    return MousePartMorphNet(cfg)


def count_model_parameters(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def compute_morph_net_loss(
    outputs: Mapping[str, Any],
    target_part_ids: Any,
    target_mask: Any,
    *,
    has_part_label: Optional[Any] = None,
    silhouette_weight: float = 0.55,
    smoothness_weight: float = 0.08,
) -> Tuple[Any, Dict[str, float]]:
    """Composite supervised + VoxelMorph diffeomorphic registration loss."""
    torch = _require_torch()
    import torch.nn.functional as F

    logits = outputs["logits"]
    warped_mask = outputs["warped_mask"]
    vel = outputs["velocity"]
    n_cls = int(logits.shape[1])

    # Upweight minority anatomical regions (snout, ears, limbs, tail) over large torso/bg.
    if n_cls == 6:  # semantic: bg, head, snout, ear, torso, tail
        w = torch.tensor(
            [0.35, 1.35, 2.40, 2.60, 1.00, 2.20],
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
        loss_ce = F.cross_entropy(sup_logits, sup_targets, weight=w)
        probs = F.softmax(sup_logits, dim=1)
        tgt_oh = (
            F.one_hot(sup_targets.clamp(0, n_cls - 1), num_classes=n_cls)
            .permute(0, 3, 1, 2)
            .float()
        )
        # Mask foreground Soft Dice inside the known Cutie mask for sharper part boundaries
        fg_probs = probs[:, 1:] * sup_fg
        fg_tgt = tgt_oh[:, 1:] * sup_fg
        inter = (fg_probs * fg_tgt).sum(dim=(0, 2, 3))
        denom = fg_probs.sum(dim=(0, 2, 3)) + fg_tgt.sum(dim=(0, 2, 3))
        dice_per_c = (2.0 * inter + 1.0) / (denom + 1.0)
        loss_dice = (1.0 - dice_per_c).mean()
        fg_dice_val = float(dice_per_c.mean().detach().item())
    else:
        loss_ce = torch.zeros((), device=logits.device)
        loss_dice = torch.zeros((), device=logits.device)
        fg_dice_val = 0.0

    # VoxelMorph silhouette registration loss (works even on unlabeled Cutie masks!)
    sil_inter = (warped_mask * tgt_m).sum(dim=(1, 2, 3))
    sil_denom = warped_mask.sum(dim=(1, 2, 3)) + tgt_m.sum(dim=(1, 2, 3))
    sil_dice = (2.0 * sil_inter + 1.0) / (sil_denom + 1.0)
    loss_sil = (1.0 - sil_dice).mean() + 0.35 * F.l1_loss(warped_mask, tgt_m)

    # Spatial diffusion regularizer on stationary velocity field ||grad v||^2
    dv_dx = vel[:, :, :, 1:] - vel[:, :, :, :-1]
    dv_dy = vel[:, :, 1:, :] - vel[:, :, :-1, :]
    loss_smooth = (dv_dx * dv_dx).mean() + (dv_dy * dv_dy).mean()

    total = (
        loss_ce
        + 1.15 * loss_dice
        + float(silhouette_weight) * loss_sil
        + float(smoothness_weight) * loss_smooth
    )
    return total, {
        "total": float(total.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "dice_loss": float(loss_dice.detach().item()),
        "fg_dice": fg_dice_val,
        "sil_dice": float(sil_dice.mean().detach().item()),
        "smooth": float(loss_smooth.detach().item()),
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
    state: Dict[str, Any] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if fp16 and t.is_floating_point() and t.ndim >= 2:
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
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out = self.inner(x)
            return out["logits"], out["warped_mask"], out["disp_norm"]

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
                    output_names=["logits", "warped_mask", "disp_norm"],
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
                    "output_names": ["logits", "warped_mask", "disp_norm"],
                    "dynamic_axes": {
                        "input": {0: "batch"},
                        "logits": {0: "batch"},
                        "warped_mask": {0: "batch"},
                        "disp_norm": {0: "batch"},
                    },
                    "opset_version": 16,
                }
                try:
                    torch.onnx.export(
                        wrapper, dummy, tmp_name, dynamo=False, **export_kwargs
                    )
                except TypeError:
                    torch.onnx.export(wrapper, dummy, tmp_name, **export_kwargs)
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
    """Verify ONNX Runtime output numerical parity against PyTorch ``model``."""
    torch = _require_torch()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required to verify MousePartMorphNet ONNX parity."
        ) from exc

    cfg = model.cfg
    rng = np.random.default_rng(int(seed))
    x_np = rng.normal(
        0.0, 0.5, size=(1, cfg.in_channels, cfg.input_size, cfg.input_size)
    ).astype(np.float32)

    cpu_model = build_mouse_part_morph_net(cfg)
    cpu_model.load_state_dict(
        {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        strict=True,
    )
    cpu_model.eval()
    with torch.inference_mode():
        pt = cpu_model(torch.from_numpy(x_np))
        pt_vals = (
            pt["logits"].numpy(),
            pt["warped_mask"].numpy(),
            pt["disp_norm"].numpy(),
        )

    sess = ort.InferenceSession(
        str(Path(onnx_path).expanduser().resolve()),
        providers=["CPUExecutionProvider"],
    )
    ort_vals = sess.run(None, {"input": x_np})
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(pt_vals, ort_vals)]
    return max(diffs) if diffs else 0.0


def load_morph_net_onnx_session(
    path: str | Path,
    *,
    device: Optional[str] = None,
) -> Tuple[Any, MousePartMorphNetConfig, Dict[str, Any]]:
    """Load an exported ``MousePartMorphNet`` ONNX model with zero PyTorch dependency."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required to run .onnx MousePartMorphNet checkpoints. "
            "Install onnxruntime or load a .pt checkpoint instead."
        ) from exc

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
    cfg = MousePartMorphNetConfig(**cfg_dict)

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

    sess = ort.InferenceSession(str(resolved), providers=providers)
    return sess, cfg, dict(raw_meta.get("metadata") or {})


# ---------------------------------------------------------------------------
# Synthetic 3D Atlas + Cutie Mask Adaptation Dataset & Training Loop
# ---------------------------------------------------------------------------


def _augment_cutie_mask_edges(
    mask: np.ndarray,
    part_map: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply realistic Cutie-style boundary roughness / slight morphological jitter."""
    m_u8 = mask.astype(np.uint8)
    op = float(rng.random())
    if op < 0.25:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m_u8 = cv2.dilate(m_u8, k, iterations=1)
    elif op < 0.45:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(m_u8, k, iterations=1)
        if int(np.count_nonzero(eroded)) >= 20:
            m_u8 = eroded
    new_mask = m_u8 > 0
    new_parts = part_map.copy()
    new_parts[~new_mask] = 0
    added = new_mask & (new_parts == 0)
    if np.any(added) and np.any(new_parts > 0):
        inv = (new_parts == 0).astype(np.uint8)
        _d, nearest = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        ys, xs = np.nonzero(inv == 0)
        if ys.size > 0:
            idx_m = np.clip(nearest[added] - 1, 0, ys.size - 1)
            new_parts[added] = new_parts[ys[idx_m], xs[idx_m]]
    return new_mask, new_parts


def _prepare_training_sample(
    mask_sq: np.ndarray,
    part_map_sq: np.ndarray,
    rgb_sq: Optional[np.ndarray],
    cfg: MousePartMorphNetConfig,
    rng: np.random.Generator,
    *,
    is_train: bool = True,
    rgb_dropout_prob: float = 0.40,
    true_yaw_deg: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tight-crop normalize, canonically orient (+x anterior), and assemble input tensor."""
    S = int(cfg.input_size)
    raw_m = np.asarray(mask_sq, dtype=bool)
    raw_p = np.asarray(part_map_sq, dtype=np.uint8)

    # Match inference framing 1:1 via tight isotropic square crop mapping!
    mapping = _build_square_mapping(raw_m, square_size=S, pad_ratio=0.24)
    m = (
        _crop_to_square(
            raw_m.astype(np.uint8),
            mapping,
            interpolation=cv2.INTER_NEAREST,
            border_value=0.0,
        )
        > 0
    )
    p = _crop_to_square(
        raw_p,
        mapping,
        interpolation=cv2.INTER_NEAREST,
        border_value=0.0,
    ).astype(np.uint8)
    rgb = (
        _crop_to_square(
            rgb_sq,
            mapping,
            interpolation=cv2.INTER_LINEAR,
            border_value=0,
        ).astype(np.uint8)
        if rgb_sq is not None
        else None
    )

    if cfg.canonical_align and np.any(m):
        if true_yaw_deg is not None:
            base_yaw = float(true_yaw_deg)
        else:
            pose = estimate_body_frame_pose(m)
            base_yaw = math.degrees(math.atan2(pose.axial_vec[1], pose.axial_vec[0]))
        jitter = float(rng.uniform(-22.0, 22.0)) if is_train else 0.0
        rot_deg = base_yaw + jitter
        m = (
            _rotate_square_array(
                m.astype(np.uint8),
                rot_deg,
                interpolation=cv2.INTER_NEAREST,
                border_value=0,
            )
            > 0
        )
        p = _rotate_square_array(
            p,
            rot_deg,
            interpolation=cv2.INTER_NEAREST,
            border_value=0,
        )
        if rgb is not None:
            rgb = _rotate_square_array(
                rgb,
                rot_deg,
                interpolation=cv2.INTER_LINEAR,
                border_value=(0, 0, 0),
            )

    if is_train:
        m, p = _augment_cutie_mask_edges(m, p, rng)
        if cfg.use_rgb and float(rng.random()) < float(rgb_dropout_prob):
            rgb = None

    x_feat = build_morph_input_tensor(m, square_rgb=rgb, use_rgb=cfg.use_rgb)
    return x_feat, p.astype(np.int64), m.astype(np.float32)


def train_mouse_part_morph_net(
    train_config: MorphNetTrainConfig,
    *,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> MorphNetTrainingReport:
    """Train/optimize :class:`MousePartMorphNet` on 3D Mouse Atlas + optional Cutie masks."""
    torch = _require_torch()
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(str(msg))

    def _prog(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(int(max(0, min(100, pct))), str(msg))

    cfg = train_config.model_config
    device = resolve_morph_device(train_config.device)
    rng_train = np.random.default_rng(int(train_config.seed))
    rng_val = np.random.default_rng(int(train_config.seed) + 9973)
    torch.manual_seed(int(train_config.seed))

    atlas = Mouse3DAtlas()
    S = int(cfg.input_size)

    _log(
        f"Synthesizing {train_config.num_train_samples} train + "
        f"{train_config.num_val_samples} val 3D mouse atlas crops "
        f"({S}x{S}, granularity={cfg.granularity}, view={cfg.camera_view})..."
    )
    _prog(4, "Generating synthetic 3D mouse training samples...")

    train_x: List[np.ndarray] = []
    train_y: List[np.ndarray] = []
    train_m: List[np.ndarray] = []
    train_has_lbl: List[bool] = []

    for idx in range(int(train_config.num_train_samples)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_train,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=train_config.include_tail_prob,
        )
        xf, yf, mf = _prepare_training_sample(
            rendered.binary_mask,
            rendered.part_map,
            syn_rgb,
            cfg,
            rng_train,
            is_train=True,
            rgb_dropout_prob=train_config.rgb_dropout_prob,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        train_x.append(xf)
        train_y.append(yf)
        train_m.append(mf)
        train_has_lbl.append(True)

    # Optional adaptation/distillation from real Cutie instance masks via ANTs 3D SyN
    num_cutie_adapted = 0
    raw_cutie_crops = list(train_config.cutie_adaptation_crops or ())
    if raw_cutie_crops:
        _log(
            f"Distilling ANTs 3D Atlas SyN pseudo-labels on {len(raw_cutie_crops)} "
            "real Cutie instance mask(s)..."
        )
        _prog(14, "Running ANTs 3D Atlas SyN distillation on Cutie masks...")
        syn_reg = ANTsMouseAtlasRegistrar(
            ANTsRegistrationConfig(
                camera_view=cfg.camera_view,
                granularity=cfg.granularity,
                work_size=S,
                pyramid_sizes=(max(32, S // 2), S),
                syn_iterations=(12, 8),
            ),
            atlas=atlas,
        )
        for c_idx, (c_rgb, c_mask) in enumerate(raw_cutie_crops):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Training cancelled by user.")
            res_pair = syn_reg.register_instance(
                c_rgb,
                c_mask,
                instance_label=f"adapt_{c_idx}",
                crop_size=max(S, 128),
            )
            if res_pair is None:
                continue
            crop_obj, reg_res = res_pair
            sq_m = reg_res.square_fixed_mask
            if not np.any(sq_m):
                continue
            mapping = _build_square_mapping(
                crop_obj.work_mask, square_size=S, pad_ratio=0.24
            )
            sq_rgb = _crop_to_square(
                crop_obj.work_rgb,
                mapping,
                interpolation=cv2.INTER_LINEAR,
                border_value=0,
            ).astype(np.uint8)
            high_conf = float(reg_res.metrics.dice_final) >= float(
                train_config.cutie_min_syn_dice
            )
            if high_conf:
                pseudo_p = np.where(
                    sq_m,
                    np.argmax(reg_res.square_part_probs, axis=0) + 1,
                    0,
                ).astype(np.uint8)
            else:
                pseudo_p = np.zeros((S, S), dtype=np.uint8)
            xf, yf, mf = _prepare_training_sample(
                sq_m,
                pseudo_p,
                sq_rgb,
                cfg,
                rng_train,
                is_train=True,
                rgb_dropout_prob=train_config.rgb_dropout_prob * 0.5,
                true_yaw_deg=reg_res.fitted_pose.yaw_deg,
            )
            train_x.append(xf)
            train_y.append(yf)
            train_m.append(mf)
            train_has_lbl.append(high_conf)
            num_cutie_adapted += 1

    val_x: List[np.ndarray] = []
    val_y: List[np.ndarray] = []
    val_m: List[np.ndarray] = []
    for _ in range(int(train_config.num_val_samples)):
        rendered, syn_rgb = atlas.sample_random_training_example(
            rng_val,
            image_size=(S, S),
            granularity=cfg.granularity,
            camera_view=cfg.camera_view,
            include_tail_prob=train_config.include_tail_prob,
        )
        xf, yf, mf = _prepare_training_sample(
            rendered.binary_mask,
            rendered.part_map,
            syn_rgb,
            cfg,
            rng_val,
            is_train=False,
            rgb_dropout_prob=0.0,
            true_yaw_deg=rendered.pose.yaw_deg,
        )
        val_x.append(xf)
        val_y.append(yf)
        val_m.append(mf)

    tx_t = torch.from_numpy(np.stack(train_x, axis=0))
    ty_t = torch.from_numpy(np.stack(train_y, axis=0))
    tm_t = torch.from_numpy(np.stack(train_m, axis=0))
    th_t = torch.tensor(train_has_lbl, dtype=torch.bool)

    vx_t = torch.from_numpy(np.stack(val_x, axis=0))
    vy_t = torch.from_numpy(np.stack(val_y, axis=0))
    vm_t = torch.from_numpy(np.stack(val_m, axis=0))

    model = build_mouse_part_morph_net(cfg).to(device)
    param_count = count_model_parameters(model)
    _log(
        f"Built MousePartMorphNet ({cfg.preset}, {param_count:,} params) on {device}. "
        f"Training {train_config.epochs} epoch(s)..."
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config.learning_rate),
        weight_decay=float(train_config.weight_decay),
    )
    epochs = max(1, int(train_config.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(train_config.learning_rate) * 0.05
    )

    n_train = tx_t.shape[0]
    bs = max(2, min(int(train_config.batch_size), n_train))
    best_val_dice = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Training cancelled by user.")
        model.train()
        perm = torch.randperm(n_train)
        tr_loss_acc = 0.0
        tr_dice_acc = 0.0
        n_batches = 0

        for start in range(0, n_train, bs):
            idx_b = perm[start : start + bs]
            xb = tx_t[idx_b].to(device)
            yb = ty_t[idx_b].to(device)
            mb = tm_t[idx_b].to(device)
            hb = th_t[idx_b].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss, stats = compute_morph_net_loss(
                out,
                yb,
                mb,
                has_part_label=hb,
                silhouette_weight=train_config.silhouette_loss_weight,
                smoothness_weight=train_config.smoothness_loss_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()

            tr_loss_acc += stats["total"]
            tr_dice_acc += stats["fg_dice"]
            n_batches += 1

        scheduler.step()
        train_loss = tr_loss_acc / max(1, n_batches)
        train_dice = tr_dice_acc / max(1, n_batches)

        # Validation evaluation under torch.inference_mode()
        model.eval()
        val_loss_acc = 0.0
        val_dice_acc = 0.0
        val_sil_acc = 0.0
        n_val_b = 0
        with torch.inference_mode():
            for start in range(0, vx_t.shape[0], bs):
                xb = vx_t[start : start + bs].to(device)
                yb = vy_t[start : start + bs].to(device)
                mb = vm_t[start : start + bs].to(device)
                out = model(xb)
                _vl, vstats = compute_morph_net_loss(
                    out,
                    yb,
                    mb,
                    silhouette_weight=train_config.silhouette_loss_weight,
                    smoothness_weight=train_config.smoothness_loss_weight,
                )
                val_loss_acc += vstats["total"]
                val_dice_acc += vstats["fg_dice"]
                val_sil_acc += vstats["sil_dice"]
                n_val_b += 1

        val_loss = val_loss_acc / max(1, n_val_b)
        val_dice = val_dice_acc / max(1, n_val_b)
        val_sil = val_sil_acc / max(1, n_val_b)

        row = {
            "epoch": float(ep),
            "train_loss": round(train_loss, 4),
            "train_dice": round(train_dice, 4),
            "val_loss": round(val_loss, 4),
            "val_dice": round(val_dice, 4),
            "val_sil_dice": round(val_sil, 4),
        }
        history.append(row)

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        pct = 20 + int(round(75.0 * float(ep) / float(epochs)))
        _prog(
            pct, f"Epoch {ep}/{epochs} — val_dice={val_dice:.3f}, loss={val_loss:.3f}"
        )
        _log(
            f"Epoch {ep:02d}/{epochs:02d} | train_loss={train_loss:.4f} "
            f"train_dice={train_dice:.3f} | val_loss={val_loss:.4f} "
            f"val_dice={val_dice:.3f} | warp_sil_dice={val_sil:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    ckpt_path_str: Optional[str] = None
    ckpt_size_kb = 0.0
    if train_config.save_path is not None:
        saved = save_morph_net_checkpoint(
            model,
            train_config.save_path,
            metadata={
                "param_count": param_count,
                "best_epoch": best_epoch,
                "best_val_dice": round(best_val_dice, 4),
                "best_val_loss": round(best_val_loss, 4),
                "num_synthetic_train": int(train_config.num_train_samples),
                "num_cutie_adapted": int(num_cutie_adapted),
            },
            fp16=True,
        )
        ckpt_path_str = str(saved)
        ckpt_size_kb = round(saved.stat().st_size / 1024.0, 2)
        _log(f"Saved compact FP16 checkpoint ({ckpt_size_kb:.1f} KB) to {saved}")

    onnx_path_str: Optional[str] = None
    if train_config.export_onnx_path is not None:
        try:
            exported = export_morph_net_onnx(
                model,
                train_config.export_onnx_path,
                metadata={
                    "param_count": param_count,
                    "best_epoch": best_epoch,
                    "best_val_dice": round(best_val_dice, 4),
                    "best_val_loss": round(best_val_loss, 4),
                },
            )
            onnx_path_str = str(exported)
            _log(f"Exported ONNX model to {exported}")
        except Exception as exc:
            _log(f"[WARN] ONNX export skipped/failed: {exc}")

    elapsed = time.perf_counter() - t0
    _prog(100, f"Training complete (best val Dice {best_val_dice:.3f})")

    return MorphNetTrainingReport(
        checkpoint_path=ckpt_path_str,
        onnx_path=onnx_path_str,
        device_used=device,
        param_count=param_count,
        checkpoint_size_kb=ckpt_size_kb,
        best_epoch=best_epoch,
        best_val_dice=round(best_val_dice, 4),
        best_val_loss=round(best_val_loss, 4),
        final_train_loss=round(history[-1]["train_loss"], 4) if history else 0.0,
        num_synthetic_train=int(train_config.num_train_samples),
        num_cutie_adapted=int(num_cutie_adapted),
        elapsed_sec=round(elapsed, 2),
        history=history,
        model_config=asdict(cfg),
    )


# ---------------------------------------------------------------------------
# Fast Inference Wrapper (compatible with AtlasRegistrationResult & hybrid SyN)
# ---------------------------------------------------------------------------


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
        self._last_heading_by_instance: Dict[str, Tuple[float, float]] = {}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: Optional[str] = None,
    ) -> "MousePartMorphNetPredictor":
        resolved = Path(path).expanduser().resolve()
        if resolved.suffix.lower() == ".onnx":
            sess, cfg, meta = load_morph_net_onnx_session(resolved, device=device)
            return cls(
                None,
                device=device,
                metadata=meta,
                onnx_session=sess,
                config=cfg,
            )
        model, meta = load_morph_net_checkpoint(resolved, device=device)
        return cls(model, device=device, metadata=meta)

    def reset_temporal_state(self) -> None:
        self._last_heading_by_instance.clear()

    def _run_raw_forward(
        self, x_np: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run backend forward pass returning ``(probs_full, warped_mask, disp_norm)``."""
        if self.backend == "onnxruntime":
            out_list = self.onnx_session.run(
                None, {"input": x_np[None, ...].astype(np.float32)}
            )
            logits = np.asarray(out_list[0][0], dtype=np.float32)
            probs_full = _softmax_chw_numpy(logits)
            if len(out_list) >= 3:
                warped_m = np.asarray(out_list[1][0, 0], dtype=np.float32)
                disp_n = np.asarray(out_list[2][0], dtype=np.float32)
            else:
                warped_m = (1.0 - probs_full[0]).astype(np.float32)
                disp_n = np.asarray(out_list[1][0], dtype=np.float32)
            return probs_full, warped_m, disp_n

        torch = _require_torch()
        import torch.nn.functional as F

        x_t = torch.from_numpy(x_np[None, ...]).to(self.device)
        with torch.inference_mode():
            out = self.model(x_t)
            probs_full = F.softmax(out["logits"], dim=1)[0].detach().cpu().numpy()
            warped_m = out["warped_mask"][0, 0].detach().cpu().numpy()
            disp_n = out["disp_norm"][0].detach().cpu().numpy()
        return probs_full, warped_m, disp_n

    def predict_crop(
        self,
        crop: _InstanceCrop,
        *,
        instance_label: str = "mouse",
        polarity_override: str = "auto",
        velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> AtlasRegistrationResult:
        """Predict dense body-part probabilities & diffeomorphic warp field on ``crop``."""
        t0 = time.perf_counter()
        S = int(self.cfg.input_size)
        work_mask = np.asarray(crop.work_mask, dtype=bool)
        wh, ww = work_mask.shape

        mapping = _build_square_mapping(work_mask, square_size=S, pad_ratio=0.24)
        square_mask = (
            _crop_to_square(
                work_mask.astype(np.uint8),
                mapping,
                interpolation=cv2.INTER_NEAREST,
                border_value=0.0,
            )
            > 0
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
            if prev_h is not None and (ax_x * prev_h[0] + ax_y * prev_h[1]) < 0.0:
                ax_x, ax_y = -ax_x, -ax_y
            rot_deg = math.degrees(math.atan2(ax_y, ax_x))
            if str(polarity_override).strip().lower() == "flip":
                rot_deg += 180.0

        def _forward_at_angle(
            angle: float,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            if abs(angle) > 1e-3:
                m_rot = (
                    _rotate_square_array(
                        square_mask.astype(np.uint8),
                        angle,
                        interpolation=cv2.INTER_NEAREST,
                        border_value=0,
                    )
                    > 0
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
            probs_full, warped_m, disp_n = self._run_raw_forward(x_np)
            fg_p = probs_full[1:]
            if np.any(m_rot):
                peak = float(np.max(fg_p, axis=0)[m_rot].mean())
            else:
                peak = 0.0
            sil_d, _ = _binary_dice_and_iou(warped_m >= 0.45, m_rot)
            return fg_p, warped_m, disp_n, 0.55 * peak + 0.45 * sil_d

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

            need_dual_eval = (
                prev_h is None
                or tail_vec is not None
                or vel_vec is not None
                or bool(cues.get("is_foreshortened_or_huddled"))
            )
            if need_dual_eval:
                p0, wm0, d0, sc0 = _forward_at_angle(rot_deg)
                p1, wm1, d1, sc1 = _forward_at_angle(rot_deg + 180.0)
                r0 = math.radians(rot_deg)
                r1 = math.radians(rot_deg + 180.0)
                h0 = (math.cos(r0), math.sin(r0))
                h1 = (math.cos(r1), math.sin(r1))
                if tail_vec is not None:
                    sc0 += 0.35 * (h0[0] * tail_vec[0] + h0[1] * tail_vec[1])
                    sc1 += 0.35 * (h1[0] * tail_vec[0] + h1[1] * tail_vec[1])
                if vel_vec is not None:
                    v_str = float(cues.get("velocity_strength", 1.0))
                    sc0 += 0.28 * v_str * (h0[0] * vel_vec[0] + h0[1] * vel_vec[1])
                    sc1 += 0.28 * v_str * (h1[0] * vel_vec[0] + h1[1] * vel_vec[1])
                if prev_h is not None:
                    sc0 += 0.20 * (h0[0] * prev_h[0] + h0[1] * prev_h[1])
                    sc1 += 0.20 * (h1[0] * prev_h[0] + h1[1] * prev_h[1])
                if tail_vec is None and taper_vec is not None:
                    sc0 += 0.10 * (h0[0] * taper_vec[0] + h0[1] * taper_vec[1])
                    sc1 += 0.10 * (h1[0] * taper_vec[0] + h1[1] * taper_vec[1])
                if tail_vec is None and rgb_vec is not None:
                    sc0 += 0.09 * (h0[0] * rgb_vec[0] + h0[1] * rgb_vec[1])
                    sc1 += 0.09 * (h1[0] * rgb_vec[0] + h1[1] * rgb_vec[1])

                polarity_margin = float(abs(sc0 - sc1))
                if sc1 > sc0 + 0.015:
                    rot_deg += 180.0
                    fg_probs_rot, warped_m_rot, disp_norm_rot = p1, wm1, d1
                else:
                    fg_probs_rot, warped_m_rot, disp_norm_rot = p0, wm0, d0
            else:
                fg_probs_rot, warped_m_rot, disp_norm_rot, _ = _forward_at_angle(
                    rot_deg
                )
        else:
            fg_probs_rot, warped_m_rot, disp_norm_rot, _ = _forward_at_angle(rot_deg)

        # Rotate predictions back to square crop frame
        K = fg_probs_rot.shape[0]
        if abs(rot_deg) > 1e-3:
            sq_probs = np.zeros((K, S, S), dtype=np.float32)
            for k in range(K):
                sq_probs[k] = _rotate_square_array(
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
            sq_probs = fg_probs_rot.astype(np.float32, copy=False)
            warped_m_sq = warped_m_rot.astype(np.float32, copy=False)
            disp_px = (disp_norm_rot * (0.5 * (S - 1))).astype(np.float32)

        sq_probs[:, ~square_mask] = 0.0
        denom = np.sum(sq_probs, axis=0, keepdims=True)
        sq_probs = np.where(
            denom > 1e-6, sq_probs / np.maximum(denom, 1e-6), 0.0
        ).astype(np.float32)

        # Remap back to native work_crop resolution
        work_probs = np.zeros((K, wh, ww), dtype=np.float32)
        for k in range(K):
            work_probs[k] = _square_to_crop(
                sq_probs[k], mapping, interpolation=cv2.INTER_LINEAR, border_value=0.0
            )
        work_probs[:, ~work_mask] = 0.0
        w_denom = np.sum(work_probs, axis=0, keepdims=True)
        work_probs = np.where(
            w_denom > 1e-6, work_probs / np.maximum(w_denom, 1e-6), 0.0
        ).astype(np.float32)

        # Estimate heading vector for temporal continuity
        head_r = math.radians(rot_deg)
        self._last_heading_by_instance[instance_label] = (
            math.cos(head_r),
            math.sin(head_r),
        )

        # Render matching rigid atlas snapshot for consistent GUI diagnostics
        atlas = Mouse3DAtlas()
        el = (
            90.0
            if self.cfg.camera_view == "auto"
            else CAMERA_VIEW_ELEVATION_DEG.get(self.cfg.camera_view, 90.0)
        )
        fitted_pose = Mouse3DPose(
            yaw_deg=((rot_deg + 180.0) % 360.0) - 180.0,
            elevation_deg=el,
        )
        rigid_atlas = atlas.render(
            fitted_pose,
            image_size=(S, S),
            granularity=self.cfg.granularity,
            compute_sdf=True,
            compute_probs=False,
        )

        warped_mask_b = warped_m_sq >= 0.45
        dice_f, iou_f = _binary_dice_and_iou(warped_mask_b, square_mask)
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
    "load_morph_net_checkpoint",
    "load_morph_net_onnx_session",
    "resolve_morph_device",
    "save_morph_net_checkpoint",
    "train_mouse_part_morph_net",
    "verify_morph_net_onnx_parity",
]
