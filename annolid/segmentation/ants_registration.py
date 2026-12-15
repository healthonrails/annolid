"""ANTs-inspired 3D Mouse Atlas -> 2D Instance Mask registration engine.

Implements a three-stage biomedical atlas registration pipeline modeled after
ANTs Symmetric Normalization (SyN; Avants et al., 2008) in pure NumPy + OpenCV:

1. **Stage 1 (Global Rigid + Articulated 3D Pose Optimization)**:
   Matches Annolid's articulated 3D mouse model (:class:`Mouse3DAtlas`) to a
   Cutie (or SAM/YOLO/manual) binary instance mask using multi-hypothesis
   polarity/view/curvature search followed by coordinate-descent refinement
   over 3D pose & scale parameters.
2. **Stage 2 (Multi-Resolution Symmetric Diffeomorphic SyN-2D)**:
   Symmetrically warps both Moving Atlas and Fixed Instance Mask toward a
   shared midpoint using Local Normalized Cross-Correlation (LNCC) + Active
   Demons forces on multi-channel ``(mask, signed_distance_field)`` inputs,
   regularized with Gaussian fluid/elastic smoothing, scaling-and-squaring
   diffeomorphic integration, and inverse-consistency projection.
3. **Stage 3 (Diffeomorphic Atlas Label & Keypoint Pullback)**:
   Pulls back anatomical body-part probability maps strictly inside the
   instance mask, pushes 3D atlas anatomical keypoints forward via the inverse
   diffeomorphism, and computes quantitative registration QC metrics (before/after
   Dice, SDF NCC, Jacobian determinant folding checks, displacement magnitude).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.body_parts_geometry import (
    _InstanceCrop,
    _prepare_instance_crop,
    _scale_keypoints_to_work,
    bridge_disconnected_mask_islands,
)
from annolid.segmentation.body_parts_pose import BodyFramePose, estimate_body_frame_pose
from annolid.segmentation.mouse_3d_atlas import (
    CAMERA_VIEW_ELEVATION_DEG,
    MOUSE_PART_COLORS_RGB,
    Mouse3DAtlas,
    Mouse3DPose,
    RenderedMouseAtlas,
    VALID_ATLAS_GRANULARITIES,
    VALID_CAMERA_VIEWS,
    compute_normalized_sdf,
)
from annolid.utils.body_part_shapes import keypoint_axial_polarity


@dataclass(slots=True)
class ANTsRegistrationConfig:
    """Configuration for ANTs-inspired 3D Mouse Atlas SyN registration."""

    camera_view: str = "auto"  # auto | top | oblique | side | bottom
    granularity: str = "semantic"  # coarse | coarse_limbs | semantic | fine
    work_size: int = 96  # Square registration grid side (px)
    pyramid_sizes: Tuple[int, ...] = (48, 96)
    syn_iterations: Tuple[int, ...] = (18, 12)
    syn_step_size: float = 0.45  # Gradient ascent step multiplier
    syn_max_step_px: float = 1.6  # Per-iteration displacement clamp (px)
    syn_grad_sigma: float = 2.6  # Fluid update Gaussian sigma (px)
    syn_total_sigma: float = 0.65  # Elastic total-field Gaussian sigma (px)
    lncc_radius: int = 4  # Box-filter window radius for symmetric LNCC
    lncc_weight: float = 0.55  # Relative weight of LNCC force vs Demons force
    demons_weight: float = 0.45
    squaring_steps: int = 4  # Scaling-and-squaring steps for exp(v)
    tail_mode: str = "auto"  # auto | include | exclude
    polarity_override: str = "auto"  # auto | keep | flip
    refine_stage1: bool = True
    enable_syn: bool = True
    bridge_occluded_islands: bool = True
    enable_rgb_syn: bool = True
    rgb_syn_weight: float = 0.22
    refine_anatomy_topology: bool = True
    temporal_heading_weight: float = 0.16
    keypoint_prior_weight: float = 0.35
    velocity_heading_weight: float = 0.24
    taper_polarity_weight: float = 0.09
    rgb_polarity_weight: float = 0.08
    polarity_ambiguity_threshold: float = 0.035
    enforce_diffeomorphic_barrier: bool = True
    min_jacobian_det: float = 0.05

    def __post_init__(self) -> None:
        self.camera_view = str(self.camera_view or "auto").strip().lower()
        if self.camera_view not in VALID_CAMERA_VIEWS:
            raise ValueError(
                f"Unsupported camera_view '{self.camera_view}'. "
                f"Expected one of {VALID_CAMERA_VIEWS}."
            )
        self.granularity = str(self.granularity or "semantic").strip().lower()
        if self.granularity not in VALID_ATLAS_GRANULARITIES:
            raise ValueError(
                f"Unsupported granularity '{self.granularity}'. "
                f"Expected one of {VALID_ATLAS_GRANULARITIES}."
            )
        self.tail_mode = str(self.tail_mode or "auto").strip().lower()
        if self.tail_mode not in {"auto", "include", "exclude"}:
            raise ValueError(
                f"Unsupported tail_mode '{self.tail_mode}'. "
                "Expected 'auto', 'include', or 'exclude'."
            )
        self.polarity_override = str(self.polarity_override or "auto").strip().lower()
        if self.polarity_override not in {"auto", "keep", "flip"}:
            raise ValueError(
                f"Unsupported polarity_override '{self.polarity_override}'. "
                "Expected 'auto', 'keep', or 'flip'."
            )
        self.work_size = max(32, min(192, int(self.work_size)))
        if not self.pyramid_sizes:
            self.pyramid_sizes = (self.work_size,)
        else:
            self.pyramid_sizes = tuple(
                max(24, min(self.work_size, int(s))) for s in self.pyramid_sizes
            )
            if self.pyramid_sizes[-1] != self.work_size:
                self.pyramid_sizes = (*self.pyramid_sizes[:-1], self.work_size)
        if not self.syn_iterations:
            self.syn_iterations = tuple(10 for _ in self.pyramid_sizes)
        elif len(self.syn_iterations) < len(self.pyramid_sizes):
            pad_val = int(self.syn_iterations[-1])
            self.syn_iterations = tuple(
                [int(v) for v in self.syn_iterations]
                + [pad_val] * (len(self.pyramid_sizes) - len(self.syn_iterations))
            )
        else:
            self.syn_iterations = tuple(
                max(0, int(v)) for v in self.syn_iterations[: len(self.pyramid_sizes)]
            )


@dataclass(slots=True)
class RegistrationMetrics:
    """Quantitative quality-control diagnostics for a single registration."""

    dice_rigid: float = 0.0
    dice_final: float = 0.0
    iou_final: float = 0.0
    ncc_sdf_rigid: float = 0.0
    ncc_sdf_final: float = 0.0
    min_jacobian: float = 1.0
    mean_jacobian: float = 1.0
    folded_pixel_ratio: float = 0.0
    mean_displacement_px: float = 0.0
    max_displacement_px: float = 0.0
    confidence: float = 0.0
    runtime_ms: float = 0.0
    polarity_margin: float = 1.0
    polarity_ambiguous: bool = False
    polarity_cue_used: str = "geometry"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AtlasRegistrationResult:
    """Full output of registering the 3D Mouse Atlas to an instance crop."""

    part_names: Tuple[str, ...]
    work_part_probs: np.ndarray  # (K, work_h, work_w) float32 on original work_crop
    square_part_probs: np.ndarray  # (K, S, S) float32 on square registration grid
    square_fixed_mask: np.ndarray  # (S, S) bool
    square_atlas_rigid: RenderedMouseAtlas
    square_warped_atlas_mask: np.ndarray  # (S, S) bool
    square_warped_atlas_shading: np.ndarray  # (S, S) float32
    displacement_xy: (
        np.ndarray
    )  # (2, S, S) float32 forward pullback displacement (dx, dy)
    inverse_displacement_xy: np.ndarray  # (2, S, S) float32 push-forward displacement
    jacobian_det: np.ndarray  # (S, S) float32 det(J_Phi)
    fitted_pose: Mouse3DPose
    keypoints_work: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    metrics: RegistrationMetrics = field(default_factory=RegistrationMetrics)
    square_to_work_transform: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


@dataclass(slots=True)
class _SquareCanvasMapping:
    """Reversible isotropic mapping between a crop ``(H, W)`` and square grid ``(S, S)``."""

    square_size: int
    crop_h: int
    crop_w: int
    # Bounding box inside crop mapped to square grid with margin
    src_x0: float
    src_y0: float
    src_span: float  # Square world span in crop pixels


def _build_square_mapping(
    mask: np.ndarray,
    *,
    square_size: int,
    pad_ratio: float = 0.24,
) -> _SquareCanvasMapping:
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        span = float(max(H, W))
        return _SquareCanvasMapping(
            square_size=square_size,
            crop_h=H,
            crop_w=W,
            src_x0=0.5 * W - 0.5 * span,
            src_y0=0.5 * H - 0.5 * span,
            src_span=max(1.0, span),
        )
    x0, x1 = float(xs.min()), float(xs.max()) + 1.0
    y0, y1 = float(ys.min()), float(ys.max()) + 1.0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    base_span = max(8.0, x1 - x0, y1 - y0)
    span = base_span * (1.0 + 2.0 * float(pad_ratio))
    return _SquareCanvasMapping(
        square_size=square_size,
        crop_h=H,
        crop_w=W,
        src_x0=cx - 0.5 * span,
        src_y0=cy - 0.5 * span,
        src_span=span,
    )


def _crop_to_square(
    arr: np.ndarray,
    mapping: _SquareCanvasMapping,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: float = 0.0,
) -> np.ndarray:
    S = int(mapping.square_size)
    scale = mapping.src_span / float(max(1, S - 1))
    coords = np.arange(S, dtype=np.float32) * scale
    map_x = np.broadcast_to((mapping.src_x0 + coords)[None, :], (S, S)).astype(
        np.float32
    )
    map_y = np.broadcast_to((mapping.src_y0 + coords)[:, None], (S, S)).astype(
        np.float32
    )
    return cv2.remap(
        arr,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _crop_mask_to_square_area_preserving(
    mask: np.ndarray,
    mapping: _SquareCanvasMapping,
    *,
    threshold: float = 0.15,
) -> np.ndarray:
    """Downsample binary mask with zero body-edge bloat while preserving thin appendages (tails)."""
    mask_b = np.asarray(mask, dtype=bool)
    src = mask_b.astype(np.float32)
    scale = float(mapping.src_span) / float(max(1, int(mapping.square_size) - 1))
    # Zero-bloat body silhouette at exact 0.50 iso-contour
    body_sq = (
        _crop_to_square(src, mapping, interpolation=cv2.INTER_LINEAR, border_value=0.0)
        >= 0.50
    )
    if scale <= 2.05 or not np.any(mask_b):
        return body_sq
    # Preserve narrow sub-resolution appendages (e.g. 2-3px tails) without bloating thick torso edges
    dt = cv2.distanceTransform(mask_b.astype(np.uint8), cv2.DIST_L2, 5)
    thin_only = mask_b & (dt <= max(2.2, 1.10 * scale))
    if not np.any(thin_only):
        return body_sq
    # Exclude thin rim directly hugging thick trunk core so body perimeter never dilates
    thick_core = mask_b & (dt > max(2.5, 1.35 * scale))
    if np.any(thick_core):
        dil_r = max(2, int(math.ceil(1.35 * scale)))
        k_d = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1)
        )
        near_thick = cv2.dilate(thick_core.astype(np.uint8), k_d) > 0
        thin_only = thin_only & (~near_thick)
    if not np.any(thin_only):
        return body_sq
    sigma = max(0.55, 0.42 * scale)
    thin_blur = cv2.GaussianBlur(
        thin_only.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma
    )
    thin_sq = _crop_to_square(
        thin_blur, mapping, interpolation=cv2.INTER_LINEAR, border_value=0.0
    ) > float(threshold)
    return body_sq | thin_sq


def _fill_uncovered_work_probs(
    work_probs: np.ndarray,
    work_mask: np.ndarray,
) -> np.ndarray:
    """Clamp to ``work_mask`` and Voronoi-fill zero-sum foreground pixels (zero silent class-0 argmax)."""
    m = np.asarray(work_mask, dtype=bool)
    out = np.asarray(work_probs, dtype=np.float32).copy()
    out[:, ~m] = 0.0
    if out.shape[0] == 0 or not np.any(m):
        return out
    w_sum = np.sum(out, axis=0)
    valid = m & (w_sum > 1e-5)
    missing = m & (~valid)
    if np.any(missing) and np.any(valid):
        inv = (~valid).astype(np.uint8)
        _d, labels = cv2.distanceTransformWithLabels(
            inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        vy, vx = np.nonzero(valid)
        if vy.size > 0:
            idx_m = np.clip(labels[missing] - 1, 0, vy.size - 1)
            out[:, missing] = out[:, vy[idx_m], vx[idx_m]]
            w_sum = np.sum(out, axis=0)
    elif np.any(missing):
        # Zero-overlap fallback: assign uniform simplex mass across K parts on M
        out[:, missing] = 1.0 / float(out.shape[0])
        w_sum = np.sum(out, axis=0)
    denom = w_sum[None, :, :]
    return np.where(denom > 1e-6, out / np.maximum(denom, 1e-6), 0.0).astype(np.float32)


def _square_to_crop(
    arr: np.ndarray,
    mapping: _SquareCanvasMapping,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: float = 0.0,
) -> np.ndarray:
    S = int(mapping.square_size)
    inv_scale = float(max(1, S - 1)) / max(1e-6, mapping.src_span)
    xs = (np.arange(mapping.crop_w, dtype=np.float32) - mapping.src_x0) * inv_scale
    ys = (np.arange(mapping.crop_h, dtype=np.float32) - mapping.src_y0) * inv_scale
    map_x = np.broadcast_to(xs[None, :], (mapping.crop_h, mapping.crop_w)).astype(
        np.float32
    )
    map_y = np.broadcast_to(ys[:, None], (mapping.crop_h, mapping.crop_w)).astype(
        np.float32
    )
    return cv2.remap(
        arr,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _point_crop_to_square(
    pt: Tuple[float, float], mapping: _SquareCanvasMapping
) -> Tuple[float, float]:
    inv_scale = float(max(1, mapping.square_size - 1)) / max(1e-6, mapping.src_span)
    return (
        float((pt[0] - mapping.src_x0) * inv_scale),
        float((pt[1] - mapping.src_y0) * inv_scale),
    )


def _point_square_to_crop(
    pt: Tuple[float, float], mapping: _SquareCanvasMapping
) -> Tuple[float, float]:
    scale = mapping.src_span / float(max(1, mapping.square_size - 1))
    return (
        float(mapping.src_x0 + pt[0] * scale),
        float(mapping.src_y0 + pt[1] * scale),
    )


# ---------------------------------------------------------------------------
# Diffeomorphic field operators (pure NumPy + OpenCV)
# ---------------------------------------------------------------------------


def _identity_grid(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
        indexing="xy",
    )
    return gx, gy


def warp_image_with_displacement(
    image: np.ndarray,
    disp_xy: np.ndarray,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value: float = 0.0,
) -> np.ndarray:
    """Warp ``image`` ``(H, W)`` or ``(C, H, W)`` by pullback displacement ``disp_xy`` ``(2, H, W)``."""
    H, W = disp_xy.shape[1], disp_xy.shape[2]
    gx, gy = _identity_grid(H, W)
    map_x = (gx + disp_xy[0]).astype(np.float32, copy=False)
    map_y = (gy + disp_xy[1]).astype(np.float32, copy=False)
    if image.ndim == 2:
        return cv2.remap(
            image.astype(np.float32, copy=False),
            map_x,
            map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value,
        )
    out = np.empty((image.shape[0], H, W), dtype=np.float32)
    for c in range(image.shape[0]):
        out[c] = cv2.remap(
            image[c].astype(np.float32, copy=False),
            map_x,
            map_y,
            interpolation=interpolation,
            borderMode=border_mode,
            borderValue=border_value,
        )
    return out


def compose_displacements(
    disp_outer: np.ndarray,
    disp_inner: np.ndarray,
) -> np.ndarray:
    """Compose ``phi_outer(phi_inner(x)) = x + disp_inner(x) + disp_outer(x + disp_inner(x))``."""
    warped_outer = warp_image_with_displacement(
        disp_outer,
        disp_inner,
        interpolation=cv2.INTER_LINEAR,
        border_mode=cv2.BORDER_REPLICATE,
    )
    return (disp_inner + warped_outer).astype(np.float32, copy=False)


def integrate_stationary_velocity(
    vel_xy: np.ndarray,
    *,
    steps: int = 4,
) -> np.ndarray:
    """Integrate stationary velocity field ``vel_xy`` via scaling-and-squaring ``exp(v)``."""
    n = max(0, int(steps))
    if n == 0:
        return vel_xy.astype(np.float32, copy=True)
    disp = (vel_xy / float(1 << n)).astype(np.float32, copy=True)
    for _ in range(n):
        disp = compose_displacements(disp, disp)
    return disp


def smooth_displacement_field(
    disp_xy: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Apply isotropic Gaussian regularization to a 2D displacement/velocity field."""
    sig = float(sigma)
    if sig <= 1e-4:
        return disp_xy
    out = np.empty_like(disp_xy, dtype=np.float32)
    out[0] = cv2.GaussianBlur(
        disp_xy[0], (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REPLICATE
    )
    out[1] = cv2.GaussianBlur(
        disp_xy[1], (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REPLICATE
    )
    return out


def invert_displacement_fixed_point(
    disp_xy: np.ndarray,
    *,
    init_inv: Optional[np.ndarray] = None,
    iterations: int = 5,
) -> np.ndarray:
    """Approximate smooth inverse displacement ``u^{-1}`` via fixed-point iteration."""
    inv = (
        init_inv.astype(np.float32, copy=True)
        if init_inv is not None
        else (-disp_xy).astype(np.float32, copy=True)
    )
    for _ in range(max(1, int(iterations))):
        inv = -warp_image_with_displacement(
            disp_xy,
            inv,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REPLICATE,
        )
    return inv.astype(np.float32, copy=False)


def resize_displacement_field(
    disp_xy: np.ndarray,
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Resize displacement field ``(2, H, W)`` to ``target_hw`` scaling vector lengths properly."""
    old_h, old_w = disp_xy.shape[1], disp_xy.shape[2]
    new_h, new_w = int(target_hw[0]), int(target_hw[1])
    if (old_h, old_w) == (new_h, new_w):
        return disp_xy.copy()
    sx = float(new_w) / float(max(1, old_w))
    sy = float(new_h) / float(max(1, old_h))
    out = np.empty((2, new_h, new_w), dtype=np.float32)
    out[0] = cv2.resize(disp_xy[0], (new_w, new_h), interpolation=cv2.INTER_LINEAR) * sx
    out[1] = cv2.resize(disp_xy[1], (new_w, new_h), interpolation=cv2.INTER_LINEAR) * sy
    return out


def compute_jacobian_determinant(disp_xy: np.ndarray) -> np.ndarray:
    """Compute pointwise Jacobian determinant ``det(I + grad(u))`` of ``Phi(x) = x + u(x)``."""
    ux, uy = disp_xy[0], disp_xy[1]
    dux_dy, dux_dx = np.gradient(ux)
    duy_dy, duy_dx = np.gradient(uy)
    det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
    return det_j.astype(np.float32)


def _image_gradients(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return gx, gy


def _symmetric_lncc_force(
    i1: np.ndarray,
    i2: np.ndarray,
    *,
    radius: int = 4,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ANTs-style Symmetric Local Normalized Cross-Correlation forces ``(f1, f2)``."""
    ksize = (2 * max(1, int(radius)) + 1, 2 * max(1, int(radius)) + 1)
    m1 = cv2.boxFilter(i1, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    m2 = cv2.boxFilter(i2, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    c1 = i1 - m1
    c2 = i2 - m2
    s12 = cv2.boxFilter(c1 * c2, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    s11 = (
        cv2.boxFilter(c1 * c1, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE) + eps
    )
    s22 = (
        cv2.boxFilter(c2 * c2, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE) + eps
    )

    # Euler-Lagrange derivative of local CC = s12^2 / (s11 * s22) w.r.t. I1 and I2.
    # Positive sign moves I1 toward I2 (maximizing CC).
    scale = (2.0 * s12) / (s11 * s22)
    d_i1 = scale * (c2 - (s12 / s11) * c1)
    d_i2 = scale * (c1 - (s12 / s22) * c2)

    g1x, g1y = _image_gradients(i1)
    g2x, g2y = _image_gradients(i2)
    g1_norm = np.sqrt(g1x * g1x + g1y * g1y) + 0.15
    g2_norm = np.sqrt(g2x * g2x + g2y * g2y) + 0.15

    # Normalize gradient direction so LNCC force has stable pixel units.
    f1 = np.stack([d_i1 * (g1x / g1_norm), d_i1 * (g1y / g1_norm)], axis=0)
    f2 = np.stack([d_i2 * (g2x / g2_norm), d_i2 * (g2y / g2_norm)], axis=0)
    return np.clip(f1, -2.5, 2.5).astype(np.float32), np.clip(f2, -2.5, 2.5).astype(
        np.float32
    )


def _symmetric_demons_force(
    i1: np.ndarray,
    i2: np.ndarray,
    *,
    alpha: float = 1.2,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric Thirion Active Demons optical-flow force between midpoint images ``(i1, i2)``."""
    diff = i2 - i1
    g1x, g1y = _image_gradients(i1)
    g2x, g2y = _image_gradients(i2)
    # Average midpoint gradient improves stability near sharp silhouette borders.
    gx = 0.5 * (g1x + g2x)
    gy = 0.5 * (g1y + g2y)
    denom = gx * gx + gy * gy + (alpha * diff) ** 2 + eps
    fx = (diff * gx) / denom
    fy = (diff * gy) / denom
    f1 = np.stack([fx, fy], axis=0).astype(np.float32)
    f2 = (-f1).astype(np.float32)
    return f1, f2


def _binary_dice_and_iou(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    ab = np.asarray(a, dtype=bool)
    bb = np.asarray(b, dtype=bool)
    inter = float(np.count_nonzero(ab & bb))
    sa = float(np.count_nonzero(ab))
    sb = float(np.count_nonzero(bb))
    union = sa + sb - inter
    dice = (2.0 * inter / (sa + sb)) if (sa + sb) > 0.0 else 0.0
    iou = (inter / union) if union > 0.0 else 0.0
    return dice, iou


def _global_ncc(
    a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None
) -> float:
    if mask is not None and np.any(mask):
        va = a[mask].astype(np.float64)
        vb = b[mask].astype(np.float64)
    else:
        va = a.ravel().astype(np.float64)
        vb = b.ravel().astype(np.float64)
    if va.size < 4:
        return 0.0
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = math.sqrt(float(np.sum(va * va) * np.sum(vb * vb)))
    if denom <= 1e-10:
        return 0.0
    return float(np.clip(np.sum(va * vb) / denom, -1.0, 1.0))


def _estimate_tail_and_polarity_cues(
    square_mask: np.ndarray,
    pose_frame: BodyFramePose,
    *,
    square_rgb: Optional[np.ndarray] = None,
    keypoints_sq: Optional[Mapping[str, Tuple[float, float]]] = None,
    prev_pose: Optional[Mouse3DPose] = None,
    velocity_sq: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Extract geometric, RGB dermal/feature, motion, and temporal polarity cues."""
    mask_bool = np.asarray(square_mask, dtype=bool)
    S = mask_bool.shape[0]
    fg_u = pose_frame.u_map[mask_bool]

    # Precompute mask solidity early so compact huddled/rearing rims do not fire spurious tails
    ys, xs = np.nonzero(mask_bool)
    area_px = float(xs.size)
    area_frac = area_px / float(max(1, S * S))
    solidity = 1.0
    body_span_sq = 0.0
    if xs.size >= 16:
        body_span_sq = float(
            math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        )
        cnts_s, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if cnts_s:
            hull = cv2.convexHull(max(cnts_s, key=cv2.contourArea))
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 1.0:
                solidity = float(np.clip(area_px / hull_area, 0.0, 1.0))

    # Measure thin-appendage (tail) presence directly in 2D spatial coordinates so
    # curled C/U-shaped mice never confuse geodesic u_map with linear PCA orientation.
    has_thin_tail = False
    tail_to_core_vec: Optional[Tuple[float, float]] = None
    protruding_tail_mask: Optional[np.ndarray] = None
    if fg_u.size >= 24:
        dt_px = cv2.distanceTransform(
            mask_bool.astype(np.uint8), cv2.DIST_L2, 5
        ).astype(np.float32)
        max_dt_px = float(dt_px[mask_bool].max()) if np.any(mask_bool) else 0.0
        thin_mask = mask_bool & (pose_frame.thickness_map < 0.26)
        core_mask = mask_bool & (pose_frame.thickness_map >= 0.45)
        # Scale core dilation by actual trunk half-width (0.64 * max_dt_px) so the outer
        # rim of a fat/huddled/rearing trunk never forms a false donut ring in protruding_thin.
        if np.any(core_mask):
            dil_r = max(2, int(math.ceil(0.64 * max_dt_px)) + 1)
            k_core = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1)
            )
            near_core = cv2.dilate(core_mask.astype(np.uint8), k_core) > 0
            protruding_thin = thin_mask & (~near_core)
        else:
            protruding_thin = thin_mask

        n_prot = int(np.count_nonzero(protruding_thin))
        n_fg = int(np.count_nonzero(mask_bool))
        min_tail_frac = 0.026 if solidity >= 0.84 else 0.018
        min_tail_elong = 2.45 if solidity >= 0.84 else 2.0
        if n_prot >= max(6, int(min_tail_frac * n_fg)) and np.any(core_mask):
            # Take largest protruding thin component and verify it is tail-like (elongated,
            # not a stubby snout, protruding ear/paw, or perimeter rim).
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(
                protruding_thin.astype(np.uint8), connectivity=8
            )
            if n_cc > 1:
                best_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
                cc_area = int(cc_stats[best_cc, cv2.CC_STAT_AREA])
                if cc_area >= max(5, int(min_tail_frac * n_fg)):
                    ty_s, tx_s = np.nonzero(cc_lbl == best_cc)
                    pts_c = np.stack([tx_s, ty_s], axis=1).astype(np.float32)
                    cc_elong = 1.0
                    if pts_c.shape[0] >= 4:
                        cov_c = np.cov(pts_c.T)
                        evals_c = np.sort(np.maximum(np.linalg.eigvalsh(cov_c), 1e-4))
                        cc_elong = float(math.sqrt(evals_c[1] / evals_c[0]))
                    if cc_elong >= min_tail_elong:
                        cc_span = math.hypot(
                            float(tx_s.max() - tx_s.min()),
                            float(ty_s.max() - ty_s.min()),
                        )
                        if cc_span >= 0.20 * max(12.0, body_span_sq):
                            has_thin_tail = True
                            protruding_tail_mask = cc_lbl == best_cc
                            cy_s, cx_s = np.nonzero(core_mask)
                            vx = float(cx_s.mean() - tx_s.mean())
                            vy = float(cy_s.mean() - ty_s.mean())
                            nrm = math.hypot(vx, vy)
                            if nrm > 2.0:
                                tail_to_core_vec = (vx / nrm, vy / nrm)

    # Estimate whether body is curved (C/U shape) and which way it bends laterally.
    bend_hint = 0.0
    if fg_u.size >= 24:
        fg_v = pose_frame.v_map[mask_bool]
        ends = np.abs(fg_u) >= float(np.percentile(np.abs(fg_u), 70))
        mid = np.abs(fg_u) <= float(np.percentile(np.abs(fg_u), 35))
        if np.any(ends) and np.any(mid):
            bend_v = float(fg_v[ends].mean() - fg_v[mid].mean())
            bend_hint = float(np.clip(-bend_v * 1.6, -1.2, 1.2))

    is_foreshortened_or_huddled = bool(
        (not has_thin_tail)
        and float(pose_frame.aspect_ratio) < 1.48
        and solidity >= 0.74
    )

    # Snout-taper vs pelvic-rump asymmetry cue (breaks 180-deg ambiguity when tail is tucked/absent).
    # In top/oblique/huddled silhouettes without a tail, the anterior snout tapers narrower
    # (lower medial thickness & lower cross-sectional width) than the broader rounded rump.
    taper_vec: Optional[Tuple[float, float]] = None
    if (
        (not has_thin_tail)
        and fg_u.size >= 36
        and float(pose_frame.aspect_ratio) >= 1.08
    ):
        ax_x, ax_y = float(pose_frame.axial_vec[0]), float(pose_frame.axial_vec[1])
        proj_a = (xs.astype(np.float32) - float(pose_frame.centroid_x)) * ax_x + (
            ys.astype(np.float32) - float(pose_frame.centroid_y)
        ) * ax_y
        p_hi = float(np.percentile(proj_a, 72))
        p_lo = float(np.percentile(proj_a, 28))
        pos_sel = proj_a >= p_hi
        neg_sel = proj_a <= p_lo
        if int(np.count_nonzero(pos_sel)) >= 8 and int(np.count_nonzero(neg_sel)) >= 8:
            fg_thick = pose_frame.thickness_map[mask_bool]
            t_pos = float(np.mean(fg_thick[pos_sel]))
            t_neg = float(np.mean(fg_thick[neg_sel]))
            t_max = max(t_pos, t_neg, 1e-4)
            rel_diff = (t_neg - t_pos) / t_max  # >0 => +axial end is narrower (snout)
            if abs(rel_diff) >= 0.06:
                sign_t = 1.0 if rel_diff > 0.0 else -1.0
                taper_vec = (sign_t * ax_x, sign_t * ax_y)

    # Optional RGB anterior-feature contrast cue (ears/eyes/snout have higher interior Lab
    # chromatic/gradient contrast than the smooth dorsal rump on real mouse videos).
    rgb_anterior_vec: Optional[Tuple[float, float]] = None
    if (
        (not has_thin_tail)
        and square_rgb is not None
        and square_rgb.shape[:2] == (S, S)
        and fg_u.size >= 36
    ):
        rgb_fg = square_rgb[mask_bool].astype(np.float32)
        if float(rgb_fg.std()) >= 6.5:
            lab_sq = cv2.cvtColor(square_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            # Strip 1px outer silhouette border so background edge doesn't dominate Sobel energy
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            inner_m = cv2.erode(mask_bool.astype(np.uint8), k3, iterations=1) > 0
            if int(np.count_nonzero(inner_m)) >= 24:
                med_ab = np.median(lab_sq[inner_m, 1:], axis=0)
                chroma_dev = np.sqrt(
                    np.sum((lab_sq[..., 1:] - med_ab[None, None, :]) ** 2, axis=-1)
                )
                l_blur = cv2.GaussianBlur(lab_sq[..., 0], (0, 0), sigmaX=0.8)
                gx_l = cv2.Sobel(l_blur, cv2.CV_32F, 1, 0, ksize=3)
                gy_l = cv2.Sobel(l_blur, cv2.CV_32F, 0, 1, ksize=3)
                grad_l = np.sqrt(gx_l * gx_l + gy_l * gy_l)
                feat_energy = chroma_dev / (
                    float(np.percentile(chroma_dev[inner_m], 90)) + 1.0
                ) + 0.65 * (grad_l / (float(np.percentile(grad_l[inner_m], 90)) + 1.0))
                iy_s, ix_s = np.nonzero(inner_m)
                ax_x, ax_y = (
                    float(pose_frame.axial_vec[0]),
                    float(pose_frame.axial_vec[1]),
                )
                proj_in = (
                    ix_s.astype(np.float32) - float(pose_frame.centroid_x)
                ) * ax_x + (
                    iy_s.astype(np.float32) - float(pose_frame.centroid_y)
                ) * ax_y
                en_in = feat_energy[inner_m]
                pos_in = proj_in >= float(np.percentile(proj_in, 68))
                neg_in = proj_in <= float(np.percentile(proj_in, 32))
                if (
                    int(np.count_nonzero(pos_in)) >= 6
                    and int(np.count_nonzero(neg_in)) >= 6
                ):
                    e_pos = float(np.mean(en_in[pos_in]))
                    e_neg = float(np.mean(en_in[neg_in]))
                    ratio = max(e_pos, e_neg) / max(min(e_pos, e_neg), 1e-4)
                    if ratio >= 1.18:
                        sign_r = 1.0 if e_pos > e_neg else -1.0
                        rgb_anterior_vec = (sign_r * ax_x, sign_r * ax_y)

    # Motion / forward locomotion velocity heading cue
    velocity_vec: Optional[Tuple[float, float]] = None
    velocity_strength = 0.0
    if velocity_sq is not None:
        vx_s, vy_s = float(velocity_sq[0]), float(velocity_sq[1])
        spd = math.hypot(vx_s, vy_s)
        min_spd = max(1.1, 0.04 * max(12.0, body_span_sq))
        if math.isfinite(spd) and spd >= min_spd:
            velocity_vec = (vx_s / spd, vy_s / spd)
            velocity_strength = float(
                np.clip(spd / max(2.8, 0.13 * max(12.0, body_span_sq)), 0.25, 1.0)
            )

    # Keypoint anterior/posterior vector in square coordinates
    kp_vec: Optional[Tuple[float, float]] = None
    if keypoints_sq:
        ant: List[Tuple[float, float]] = []
        post: List[Tuple[float, float]] = []
        for kname, (kx, ky) in keypoints_sq.items():
            pol = keypoint_axial_polarity(kname)
            if pol > 0.0:
                ant.append((kx, ky))
            elif pol < 0.0:
                post.append((kx, ky))
        if ant and post:
            vx = float(np.mean([p[0] for p in ant]) - np.mean([p[0] for p in post]))
            vy = float(np.mean([p[1] for p in ant]) - np.mean([p[1] for p in post]))
            nrm = math.hypot(vx, vy)
            if nrm > 2.0:
                kp_vec = (vx / nrm, vy / nrm)
        elif ant:
            vx = float(np.mean([p[0] for p in ant]) - pose_frame.centroid_x)
            vy = float(np.mean([p[1] for p in ant]) - pose_frame.centroid_y)
            nrm = math.hypot(vx, vy)
            if nrm > 2.0:
                kp_vec = (vx / nrm, vy / nrm)
        elif post:
            vx = float(pose_frame.centroid_x - np.mean([p[0] for p in post]))
            vy = float(pose_frame.centroid_y - np.mean([p[1] for p in post]))
            nrm = math.hypot(vx, vy)
            if nrm > 2.0:
                kp_vec = (vx / nrm, vy / nrm)

    prev_vec: Optional[Tuple[float, float]] = None
    if prev_pose is not None:
        rad = math.radians(float(prev_pose.yaw_deg))
        prev_vec = (math.cos(rad), math.sin(rad))

    return {
        "has_thin_tail": has_thin_tail,
        "tail_to_core_vec": tail_to_core_vec,
        "protruding_tail_mask": protruding_tail_mask,
        "taper_vec": taper_vec,
        "rgb_anterior_vec": rgb_anterior_vec,
        "velocity_vec": velocity_vec,
        "velocity_strength": velocity_strength,
        "bend_hint": bend_hint,
        "kp_vec": kp_vec,
        "prev_vec": prev_vec,
        "area_frac": area_frac,
        "solidity": solidity,
        "is_foreshortened_or_huddled": is_foreshortened_or_huddled,
        "aspect_ratio": float(pose_frame.aspect_ratio),
        "tortuosity": float(pose_frame.tortuosity),
        "base_yaw_deg": math.degrees(
            math.atan2(pose_frame.axial_vec[1], pose_frame.axial_vec[0])
        ),
    }


def _compute_rgb_dermal_saliency(
    square_rgb: Optional[np.ndarray],
    square_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """Compute an illumination-invariant interior dermal saliency map in ``[0, 1]``.

    Highlights high-contrast anterior anatomical structures (ears, snout, eyes) relative
    to uniform dorsal fur, returning ``None`` on flat/synthetic constant-color images.
    """
    if square_rgb is None or square_rgb.shape[:2] != square_mask.shape[:2]:
        return None
    mask_bool = np.asarray(square_mask, dtype=bool)
    if int(np.count_nonzero(mask_bool)) < 36:
        return None
    fg_rgb = square_rgb[mask_bool].astype(np.float32)
    if float(fg_rgb.std()) < 6.5:
        return None

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(mask_bool.astype(np.uint8), k3, iterations=1) > 0
    if int(np.count_nonzero(inner)) < 24:
        return None

    lab = cv2.cvtColor(square_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    med_ab = np.median(lab[inner, 1:], axis=0)
    chroma = np.sqrt(np.sum((lab[..., 1:] - med_ab[None, None, :]) ** 2, axis=-1))
    l_sm = cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=0.9)
    gx = cv2.Sobel(l_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_sm, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    c_scale = float(np.percentile(chroma[inner], 92)) + 1.5
    g_scale = float(np.percentile(grad[inner], 92)) + 1.5
    sal = np.clip(0.60 * (chroma / c_scale) + 0.40 * (grad / g_scale), 0.0, 1.5)
    sal = np.where(inner, sal, 0.0).astype(np.float32)
    sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=1.2, sigmaY=1.2)
    s_max = float(sal.max())
    if s_max < 1e-4:
        return None
    return np.clip(sal / max(0.5, s_max), 0.0, 1.0).astype(np.float32)


def _compute_atlas_dermal_saliency(rendered: RenderedMouseAtlas) -> np.ndarray:
    """Compute canonical 3D atlas dermal saliency map (ears + snout peaks) in ``[0, 1]``."""
    fine = rendered.fine_part_map
    sal = np.zeros(fine.shape, dtype=np.float32)
    sal[(fine == 3) | (fine == 4)] = 1.0  # pinnae / ears
    sal[fine == 2] = 0.85  # anterior snout / muzzle
    sal[fine == 1] = 0.25  # subtle head feature contrast
    sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=1.3, sigmaY=1.3)
    sal[~rendered.binary_mask] = 0.0
    s_max = float(sal.max())
    if s_max > 1e-4:
        sal /= s_max
    return sal.astype(np.float32)


def _refine_pulled_back_anatomy_topology(
    warped_probs: np.ndarray,
    part_names: Sequence[str],
    square_mask: np.ndarray,
    pose_frame: BodyFramePose,
    rigid_atlas: RenderedMouseAtlas,
    phi_inv: np.ndarray,
    *,
    tail_mode: str = "auto",
) -> np.ndarray:
    """Apply topology-preserving geodesic tail-branch and anterior snout-cap refinement."""
    K, S, _ = warped_probs.shape
    mask_bool = np.asarray(square_mask, dtype=bool)
    if K == 0 or not np.any(mask_bool):
        return warped_probs

    probs = warped_probs.copy()
    name_to_idx = {str(n): i for i, n in enumerate(part_names)}

    # Push nose & tail_base landmarks forward to identify true posterior/anterior ends
    def _push_pt(name: str) -> Optional[Tuple[float, float]]:
        pt = rigid_atlas.keypoints_2d.get(name)
        if pt is None:
            return None
        qx, qy = float(pt[0]), float(pt[1])
        ix = int(np.clip(round(qx), 0, S - 1))
        iy = int(np.clip(round(qy), 0, S - 1))
        return (qx + float(phi_inv[0, iy, ix]), qy + float(phi_inv[1, iy, ix]))

    nose_pt = _push_pt("nose")
    tail_base_pt = _push_pt("tail_base")
    neck_pt = _push_pt("neck")

    # 1. Geodesic posterior thin-tail branch locking + core-trunk bleed suppression
    if "tail" in name_to_idx and tail_mode != "exclude":
        tail_idx = name_to_idx["tail"]
        torso_idx = name_to_idx.get("torso")
        dt_px = cv2.distanceTransform(
            mask_bool.astype(np.uint8), cv2.DIST_L2, 5
        ).astype(np.float32)
        max_dt_px = float(dt_px[mask_bool].max()) if np.any(mask_bool) else 0.0
        core_mask = mask_bool & (pose_frame.thickness_map >= 0.45)
        thin_mask = mask_bool & (pose_frame.thickness_map < 0.28)

        # Suppress spurious tail probability inside the thick central trunk core
        if np.any(core_mask) and torso_idx is not None:
            bleed = probs[tail_idx, core_mask]
            excess = np.maximum(0.0, bleed - 0.04)
            probs[tail_idx, core_mask] = np.minimum(bleed, 0.04)
            probs[torso_idx, core_mask] += excess

        # Identify posterior protruding thin tail components
        found_protruding_tail = False
        if np.any(core_mask) and max_dt_px >= 2.0:
            dil_r = max(2, int(math.ceil(0.62 * max_dt_px)) + 1)
            k_core = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1)
            )
            near_core = cv2.dilate(core_mask.astype(np.uint8), k_core) > 0
            prot_thin = thin_mask & (~near_core)
            n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(
                prot_thin.astype(np.uint8), connectivity=8
            )
            n_fg = int(np.count_nonzero(mask_bool))
            ys_fg, xs_fg = np.nonzero(mask_bool)
            body_span_sq = (
                math.hypot(
                    float(xs_fg.max() - xs_fg.min()),
                    float(ys_fg.max() - ys_fg.min()),
                )
                if xs_fg.size > 0
                else 0.0
            )
            for cid in range(1, n_cc):
                c_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
                if c_area < max(4, int(0.012 * n_fg)):
                    continue
                cm = cc_lbl == cid
                cy_s, cx_s = np.nonzero(cm)
                cc_span = math.hypot(
                    float(cx_s.max() - cx_s.min()),
                    float(cy_s.max() - cy_s.min()),
                )
                if cc_span < 0.20 * max(12.0, body_span_sq):
                    continue
                pts_c = np.stack([cx_s, cy_s], axis=1).astype(np.float32)
                cc_elong = 1.0
                if pts_c.shape[0] >= 4:
                    cov_c = np.cov(pts_c.T)
                    evals_c = np.sort(np.maximum(np.linalg.eigvalsh(cov_c), 1e-4))
                    cc_elong = float(math.sqrt(evals_c[1] / evals_c[0]))
                if cc_elong < 1.9:
                    continue
                c_cx, c_cy = float(cx_s.mean()), float(cy_s.mean())
                # Verify this protruding thin component is closer to tail_base than nose!
                is_posterior = True
                if nose_pt is not None and tail_base_pt is not None:
                    d_nose = math.hypot(c_cx - nose_pt[0], c_cy - nose_pt[1])
                    d_tail = math.hypot(c_cx - tail_base_pt[0], c_cy - tail_base_pt[1])
                    is_posterior = d_tail < d_nose
                if is_posterior:
                    found_protruding_tail = True
                    probs[:, cm] *= 0.12
                    probs[tail_idx, cm] = np.maximum(probs[tail_idx, cm], 0.88)

        # On tailless atlas fits with no protruding thin tail, remove residual phantom tail bleed
        if (
            not found_protruding_tail
            and float(rigid_atlas.pose.tail_length_ratio) <= 0.05
            and torso_idx is not None
        ):
            probs[torso_idx, mask_bool] += probs[tail_idx, mask_bool]
            probs[tail_idx, mask_bool] = 0.0

    # 2. Anterior snout-muzzle alignment inside predicted head+snout cap
    if "snout" in name_to_idx and "head" in name_to_idx:
        snout_idx = name_to_idx["snout"]
        head_idx = name_to_idx["head"]
        winners = np.argmax(probs, axis=0)
        head_region = mask_bool & ((winners == head_idx) | (winners == snout_idx))
        n_hr = int(np.count_nonzero(head_region))
        if n_hr >= 12 and nose_pt is not None:
            hy_s, hx_s = np.nonzero(head_region)
            if neck_pt is not None:
                fx = nose_pt[0] - neck_pt[0]
                fy = nose_pt[1] - neck_pt[1]
            else:
                fx = nose_pt[0] - float(hx_s.mean())
                fy = nose_pt[1] - float(hy_s.mean())
            fnrm = math.hypot(fx, fy)
            if fnrm > 2.0:
                ux, uy = fx / fnrm, fy / fnrm
                proj = hx_s.astype(np.float32) * ux + hy_s.astype(np.float32) * uy
                p_snout = float(np.percentile(proj, 85.0))
                tip_sel = proj >= p_snout
                if np.any(tip_sel):
                    ty_tip, tx_tip = hy_s[tip_sel], hx_s[tip_sel]
                    # Gently align anterior muzzle cap probability with anatomic tip
                    probs[snout_idx, ty_tip, tx_tip] = (
                        0.55 * probs[snout_idx, ty_tip, tx_tip] + 0.45 * 0.82
                    )
                    probs[head_idx, ty_tip, tx_tip] *= 0.55

    probs[:, ~mask_bool] = 0.0
    denom = np.sum(probs, axis=0, keepdims=True)
    return np.where(denom > 1e-6, probs / np.maximum(denom, 1e-6), 0.0).astype(
        np.float32
    )


def _run_syn_2d(
    moving_mask: np.ndarray,
    moving_sdf: np.ndarray,
    fixed_mask: np.ndarray,
    fixed_sdf: np.ndarray,
    config: ANTsRegistrationConfig,
    *,
    moving_saliency: Optional[np.ndarray] = None,
    fixed_saliency: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-resolution ANTs-inspired Symmetric Diffeomorphic Registration (SyN-2D).

    Returns ``(phi_forward_disp, phi_inverse_disp)`` on the finest grid ``(2, S, S)``:
    - ``phi_forward_disp`` pulls Moving Atlas pixels onto Fixed Target: ``M(x + phi_fwd(x)) ≈ F(x)``.
    - ``phi_inverse_disp`` pushes Moving Atlas points/keypoints forward to Fixed Target.
    """
    S_full = fixed_mask.shape[0]
    m_mask_full = cv2.GaussianBlur(
        moving_mask.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.8
    )
    f_mask_full = cv2.GaussianBlur(
        fixed_mask.astype(np.float32), (0, 0), sigmaX=0.8, sigmaY=0.8
    )
    use_rgb_sal = (
        bool(config.enable_rgb_syn)
        and moving_saliency is not None
        and fixed_saliency is not None
        and float(config.rgb_syn_weight) > 1e-4
    )

    u1: Optional[np.ndarray] = None
    u1_inv: Optional[np.ndarray] = None
    u2: Optional[np.ndarray] = None
    u2_inv: Optional[np.ndarray] = None

    for lvl_idx, lvl_size in enumerate(config.pyramid_sizes):
        n_iters = int(config.syn_iterations[lvl_idx])
        sz = int(lvl_size)
        scale_ratio = float(sz) / float(max(1, S_full))

        if sz == S_full:
            m_m = m_mask_full
            f_m = f_mask_full
            m_s = moving_sdf
            f_s = fixed_sdf
            m_sal = moving_saliency if use_rgb_sal else None
            f_sal = fixed_saliency if use_rgb_sal else None
        else:
            m_m = cv2.resize(m_mask_full, (sz, sz), interpolation=cv2.INTER_AREA)
            f_m = cv2.resize(f_mask_full, (sz, sz), interpolation=cv2.INTER_AREA)
            m_s = cv2.resize(moving_sdf, (sz, sz), interpolation=cv2.INTER_AREA)
            f_s = cv2.resize(fixed_sdf, (sz, sz), interpolation=cv2.INTER_AREA)
            m_sal = (
                cv2.resize(moving_saliency, (sz, sz), interpolation=cv2.INTER_AREA)
                if use_rgb_sal and moving_saliency is not None
                else None
            )
            f_sal = (
                cv2.resize(fixed_saliency, (sz, sz), interpolation=cv2.INTER_AREA)
                if use_rgb_sal and fixed_saliency is not None
                else None
            )

        if u1 is None:
            u1 = np.zeros((2, sz, sz), dtype=np.float32)
            u1_inv = np.zeros((2, sz, sz), dtype=np.float32)
            u2 = np.zeros((2, sz, sz), dtype=np.float32)
            u2_inv = np.zeros((2, sz, sz), dtype=np.float32)
        else:
            u1 = resize_displacement_field(u1, (sz, sz))
            u1_inv = resize_displacement_field(u1_inv, (sz, sz))
            u2 = resize_displacement_field(u2, (sz, sz))
            u2_inv = resize_displacement_field(u2_inv, (sz, sz))

        grad_sig = max(1.0, float(config.syn_grad_sigma) * scale_ratio)
        total_sig = max(0.0, float(config.syn_total_sigma) * scale_ratio)
        max_step = max(0.5, float(config.syn_max_step_px) * scale_ratio)
        cc_rad = max(2, int(round(config.lncc_radius * scale_ratio)))
        step_lr = float(config.syn_step_size)

        # Gate SyN driving forces smoothly to the active silhouette capture band.
        active_band = np.clip(1.0 + 0.5 * np.maximum(m_s, f_s), 0.0, 1.0).astype(
            np.float32
        )
        band_bool = active_band > 0.10

        prev_loss = float("inf")
        stagnant = 0

        for _it in range(n_iters):
            i1_m = warp_image_with_displacement(m_m, u1)
            i2_m = warp_image_with_displacement(f_m, u2)
            i1_s = warp_image_with_displacement(m_s, u1)
            i2_s = warp_image_with_displacement(f_s, u2)

            if np.any(band_bool):
                cur_loss = float(
                    np.mean((i1_m[band_bool] - i2_m[band_bool]) ** 2)
                    + 0.35 * np.mean((i1_s[band_bool] - i2_s[band_bool]) ** 2)
                )
            else:
                cur_loss = float(np.mean((i1_m - i2_m) ** 2))
            if cur_loss > prev_loss * 0.9995:
                stagnant += 1
                if stagnant >= 3:
                    break
            else:
                stagnant = 0
                prev_loss = cur_loss

            # Multi-channel symmetric forces: LNCC on SDF + Active Demons on Mask, SDF & RGB Saliency
            f1_lncc, f2_lncc = _symmetric_lncc_force(i1_s, i2_s, radius=cc_rad)
            f1_dm_m, f2_dm_m = _symmetric_demons_force(i1_m, i2_m, alpha=1.2)
            f1_dm_s, f2_dm_s = _symmetric_demons_force(i1_s, i2_s, alpha=1.4)

            w_cc = float(config.lncc_weight)
            w_dm = float(config.demons_weight)
            f1_total = w_cc * f1_lncc + w_dm * (0.65 * f1_dm_m + 0.35 * f1_dm_s)
            f2_total = w_cc * f2_lncc + w_dm * (0.65 * f2_dm_m + 0.35 * f2_dm_s)

            if m_sal is not None and f_sal is not None:
                i1_sal = warp_image_with_displacement(m_sal, u1)
                i2_sal = warp_image_with_displacement(f_sal, u2)
                f1_sal, f2_sal = _symmetric_demons_force(i1_sal, i2_sal, alpha=1.5)
                w_rgb = float(config.rgb_syn_weight)
                f1_total = f1_total + w_rgb * f1_sal
                f2_total = f2_total + w_rgb * f2_sal

            force1 = f1_total * active_band[None, :, :]
            force2 = f2_total * active_band[None, :, :]

            # Fluid smoothing + step-norm clamping for diffeomorphic stability
            v1 = smooth_displacement_field(force1 * step_lr, grad_sig)
            v2 = smooth_displacement_field(force2 * step_lr, grad_sig)
            n1 = np.sqrt(v1[0] * v1[0] + v1[1] * v1[1])
            n2 = np.sqrt(v2[0] * v2[0] + v2[1] * v2[1])
            s1 = np.minimum(1.0, max_step / np.maximum(n1, 1e-6))
            s2 = np.minimum(1.0, max_step / np.maximum(n2, 1e-6))
            v1 *= s1[None, :, :]
            v2 *= s2[None, :, :]

            # Scaling-and-squaring diffeomorphic update & inverse composition
            du1 = integrate_stationary_velocity(v1, steps=config.squaring_steps)
            du1_inv = integrate_stationary_velocity(-v1, steps=config.squaring_steps)
            du2 = integrate_stationary_velocity(v2, steps=config.squaring_steps)
            du2_inv = integrate_stationary_velocity(-v2, steps=config.squaring_steps)

            u1 = compose_displacements(u1, du1)
            u1_inv = compose_displacements(du1_inv, u1_inv)
            u2 = compose_displacements(u2, du2)
            u2_inv = compose_displacements(du2_inv, u2_inv)

            if total_sig > 0.05:
                u1 = smooth_displacement_field(u1, total_sig)
                u2 = smooth_displacement_field(u2, total_sig)

        # Enforce exact inverse consistency at the end of each pyramid level
        u1_inv = invert_displacement_fixed_point(u1, init_inv=u1_inv, iterations=3)
        u2_inv = invert_displacement_fixed_point(u2, init_inv=u2_inv, iterations=3)

    assert (
        u1 is not None and u1_inv is not None and u2 is not None and u2_inv is not None
    )
    # Pullback Phi(x) = phi_1(phi_2^{-1}(x)) maps Fixed Target x -> Moving Atlas coords
    phi_forward = compose_displacements(u1, u2_inv)
    # Pushforward Phi^{-1}(q) = phi_2(phi_1^{-1}(q)) maps Moving Atlas q -> Fixed Target coords
    phi_inverse = compose_displacements(u2, u1_inv)
    if bool(getattr(config, "enforce_diffeomorphic_barrier", True)):
        phi_forward, projected = _enforce_discrete_diffeomorphic_barrier(
            phi_forward,
            min_det=float(getattr(config, "min_jacobian_det", 0.05)),
        )
        if projected:
            phi_inverse = invert_displacement_fixed_point(
                phi_forward, init_inv=phi_inverse, iterations=5
            )
    return phi_forward, phi_inverse


def _enforce_discrete_diffeomorphic_barrier(
    disp_xy: np.ndarray,
    *,
    min_det: float = 0.05,
    max_iters: int = 12,
) -> Tuple[np.ndarray, bool]:
    """Project a discrete displacement field onto the fold-free set ``det(I + grad u) > min_det``.

    Because ``u = 0`` satisfies ``det(I) = 1.0 > min_det``, adaptive local elastic
    smoothing coupled with monotone damping is guaranteed to terminate with strictly
    positive discrete Jacobian determinant at every pixel (0.000% folding).
    """
    u = disp_xy.astype(np.float32, copy=True)
    target_det = float(max(1e-4, min(0.5, min_det)))
    jac = compute_jacobian_determinant(u)
    if float(np.min(jac)) > target_det:
        return u, False

    for step in range(max_iters):
        sigma = 0.9 + 0.35 * float(step)
        u_sm = smooth_displacement_field(u, sigma)
        # First try pure elastic smoothing on folded neighborhoods; if still folded, damp
        jac_sm = compute_jacobian_determinant(u_sm)
        if float(np.min(jac_sm)) > target_det:
            return u_sm, True
        damp = 0.86 if step < 6 else 0.72
        u = (u_sm * damp).astype(np.float32, copy=False)
        if float(np.min(compute_jacobian_determinant(u))) > target_det:
            return u, True

    # Analytic worst-case exact fallback: scale u by alpha in [0, 1] via binary search
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if float(np.min(compute_jacobian_determinant(u * mid))) > target_det:
            lo = mid
        else:
            hi = mid
    return (u * lo).astype(np.float32, copy=False), True


class ANTsMouseAtlasRegistrar:
    """Registers Annolid's 3D Mouse Atlas onto 2D Cutie/SAM/YOLO instance masks."""

    def __init__(
        self,
        config: Optional[ANTsRegistrationConfig] = None,
        *,
        atlas: Optional[Mouse3DAtlas] = None,
    ) -> None:
        self.config = config or ANTsRegistrationConfig()
        self.atlas = atlas or Mouse3DAtlas()
        self._last_pose_by_instance: Dict[str, Mouse3DPose] = {}

    def reset_temporal_state(self) -> None:
        self._last_pose_by_instance.clear()

    def _score_pose_hypothesis(
        self,
        pose: Mouse3DPose,
        *,
        fixed_mask: np.ndarray,
        fixed_sdf: np.ndarray,
        eval_band: np.ndarray,
        cues: Mapping[str, Any],
        eval_size: int,
    ) -> Tuple[float, Mouse3DPose]:
        """Render ``pose`` at ``eval_size`` and return multi-metric silhouette similarity."""
        rendered = self.atlas.render(
            pose,
            image_size=(eval_size, eval_size),
            granularity=self.config.granularity,
            compute_sdf=True,
            compute_probs=False,
        )
        am = rendered.binary_mask
        if not np.any(am):
            return -10.0, pose

        dice, _iou = _binary_dice_and_iou(am, fixed_mask)
        ncc = _global_ncc(rendered.sdf_map, fixed_sdf, mask=eval_band)

        # Core trunk overlap (thick medial interior) + thin-appendage (tail/snout) overlap
        fixed_core = fixed_sdf > 0.30
        atlas_core = rendered.sdf_map > 0.30
        core_dice, _ = _binary_dice_and_iou(atlas_core, fixed_core)

        fixed_thin = fixed_mask & (fixed_sdf <= 0.28)
        atlas_thin = am & (rendered.sdf_map <= 0.28)
        thin_dice, _ = _binary_dice_and_iou(atlas_thin, fixed_thin)

        score = (
            0.50 * dice + 0.24 * max(-0.5, ncc) + 0.16 * core_dice + 0.10 * thin_dice
        )

        # Use true 3D-projected anterior heading (nose - spine_mid) so upright rearing poses
        # (yaw=0, pitch=60, az!=0) align accurately with 2D motion, gravity, RGB, and tail cues.
        nose_2d = rendered.keypoints_2d.get("nose")
        mid_2d = rendered.keypoints_2d.get("spine_mid")
        if nose_2d is not None and mid_2d is not None:
            dx_h = float(nose_2d[0] - mid_2d[0])
            dy_h = float(nose_2d[1] - mid_2d[1])
            hn = math.hypot(dx_h, dy_h)
            if hn > 1.5:
                hx, hy = dx_h / hn, dy_h / hn
            else:
                yaw_rad = math.radians(float(pose.yaw_deg))
                hx, hy = math.cos(yaw_rad), math.sin(yaw_rad)
        else:
            yaw_rad = math.radians(float(pose.yaw_deg))
            hx, hy = math.cos(yaw_rad), math.sin(yaw_rad)

        kp_vec = cues.get("kp_vec")
        if kp_vec is not None:
            cos_kp = hx * kp_vec[0] + hy * kp_vec[1]
            score += float(self.config.keypoint_prior_weight) * cos_kp

        prev_vec = cues.get("prev_vec")
        if prev_vec is not None:
            cos_prev = hx * prev_vec[0] + hy * prev_vec[1]
            score += float(self.config.temporal_heading_weight) * cos_prev

        tail_vec = cues.get("tail_to_core_vec")
        if tail_vec is not None:
            score += 0.14 * (hx * tail_vec[0] + hy * tail_vec[1])

        vel_vec = cues.get("velocity_vec")
        if vel_vec is not None:
            v_str = float(cues.get("velocity_strength", 1.0))
            score += (
                float(self.config.velocity_heading_weight)
                * v_str
                * (hx * vel_vec[0] + hy * vel_vec[1])
            )

        taper_vec = cues.get("taper_vec")
        if taper_vec is not None and tail_vec is None:
            score += float(self.config.taper_polarity_weight) * (
                hx * taper_vec[0] + hy * taper_vec[1]
            )

        rgb_vec = cues.get("rgb_anterior_vec")
        if rgb_vec is not None and tail_vec is None:
            score += float(self.config.rgb_polarity_weight) * (
                hx * rgb_vec[0] + hy * rgb_vec[1]
            )

        # Physical upright gravity prior for rearing / vertical silhouettes in oblique/side views
        if abs(float(pose.elevation_deg)) < 68.0 and (
            float(pose.body_pitch_deg) >= 18.0
            or (abs(hy) > 0.50 and not cues.get("has_thin_tail"))
        ):
            score += 0.08 * (-hy)

        # Mild regularization against extreme unrealistic deformations
        elong_reg = 0.008 if cues.get("is_foreshortened_or_huddled") else 0.015
        reg_pen = (
            0.008 * (pose.spine_bend**2)
            + 0.012 * (pose.head_yaw**2)
            + elong_reg * ((pose.body_elongation - 1.0) ** 2)
            + 0.018 * ((pose.body_width_scale - 1.0) ** 2)
        )
        return float(score - reg_pen), pose

    def _fit_stage1_3d_pose(
        self,
        square_mask: np.ndarray,
        square_sdf: np.ndarray,
        pose_frame: BodyFramePose,
        *,
        square_rgb: Optional[np.ndarray] = None,
        keypoints_sq: Optional[Mapping[str, Tuple[float, float]]] = None,
        prev_pose: Optional[Mouse3DPose] = None,
        velocity_sq: Optional[Tuple[float, float]] = None,
    ) -> Tuple[Mouse3DPose, float, str]:
        """Stage 1: Multi-hypothesis 3D pose search + coordinate-descent refinement.

        Returns ``(best_pose, polarity_margin, polarity_cue_used)``.
        """
        cues = _estimate_tail_and_polarity_cues(
            square_mask,
            pose_frame,
            square_rgb=square_rgb,
            keypoints_sq=keypoints_sq,
            prev_pose=prev_pose,
            velocity_sq=velocity_sq,
        )

        # Identify primary polarity cue for diagnostic reporting
        if self.config.polarity_override != "auto":
            cue_used = "override"
        elif cues.get("kp_vec") is not None:
            cue_used = "keypoints"
        elif cues.get("tail_to_core_vec") is not None:
            cue_used = "tail"
        elif cues.get("velocity_vec") is not None:
            cue_used = "motion"
        elif cues.get("prev_vec") is not None:
            cue_used = "temporal"
        elif (
            cues.get("rgb_anterior_vec") is not None
            or cues.get("taper_vec") is not None
        ):
            cue_used = "rgb_taper"
        else:
            cue_used = "geometry"

        # Downsample fixed target to 48x48 for ultra-fast hypothesis screening.
        s_coarse = 48
        f_mask_c = (
            cv2.resize(
                square_mask.astype(np.uint8),
                (s_coarse, s_coarse),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        f_sdf_c = compute_normalized_sdf(f_mask_c)
        band_c = f_sdf_c > -0.75

        # Build yaw hypotheses: sample 8 angles whenever coiled/curved or near-circular!
        base_yaw = float(cues["base_yaw_deg"])
        is_huddled = bool(cues.get("is_foreshortened_or_huddled"))
        is_curved_or_round = (
            is_huddled
            or float(cues["aspect_ratio"]) < 1.38
            or float(cues["tortuosity"]) > 1.14
            or abs(float(cues["bend_hint"])) > 0.25
        )
        if self.config.polarity_override == "flip":
            yaw_candidates = [((base_yaw + 180.0) + 180.0) % 360.0 - 180.0]
        elif self.config.polarity_override == "keep":
            yaw_candidates = [base_yaw]
        elif is_curved_or_round:
            yaw_candidates = [
                ((base_yaw + deg + 180.0) % 360.0) - 180.0
                for deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
            ]
        else:
            yaw_candidates = [
                base_yaw,
                ((base_yaw + 180.0 + 180.0) % 360.0) - 180.0,
            ]

        if self.config.camera_view == "auto":
            elev_candidates = [90.0, 45.0, 0.0]
        else:
            elev_candidates = [
                CAMERA_VIEW_ELEVATION_DEG.get(self.config.camera_view, 90.0)
            ]

        is_compact_tailless = (
            (not cues["has_thin_tail"])
            and float(cues.get("solidity", 0.0)) >= 0.80
            and self.config.tail_mode == "auto"
        )
        if self.config.tail_mode == "exclude" or is_compact_tailless:
            tail_candidates = [0.0]
        elif self.config.tail_mode == "include":
            tail_candidates = [0.85]
        else:
            tail_candidates = [0.90, 0.0] if cues["has_thin_tail"] else [0.0, 0.75]

        bend_candidates = (
            [0.0, 0.85, -0.85] if is_curved_or_round else [0.0, 0.55, -0.55]
        )

        # Estimate baseline area scaling once for neutral pose
        neutral_ref = self.atlas.render(
            Mouse3DPose(
                elevation_deg=elev_candidates[0],
                tail_length_ratio=tail_candidates[0],
            ),
            image_size=(s_coarse, s_coarse),
            granularity=self.config.granularity,
            compute_sdf=False,
            compute_probs=False,
        )
        ref_area = max(16.0, float(np.count_nonzero(neutral_ref.binary_mask)))
        tgt_area = max(16.0, float(np.count_nonzero(f_mask_c)))
        init_scale = float(np.clip(math.sqrt(tgt_area / ref_area), 0.55, 1.85))

        ys_c, xs_c = np.nonzero(f_mask_c)
        init_tx = (
            float((float(xs_c.mean()) - 0.5 * (s_coarse - 1)) / (0.5 * s_coarse))
            if xs_c.size > 0
            else 0.0
        )
        init_ty = (
            float((float(ys_c.mean()) - 0.5 * (s_coarse - 1)) / (0.5 * s_coarse))
            if ys_c.size > 0
            else 0.0
        )

        # Warm-start candidate from previous frame when tracking sequentially in video!
        scored: List[Tuple[float, Mouse3DPose]] = []
        if prev_pose is not None and self.config.polarity_override == "auto":
            warm = Mouse3DPose(
                yaw_deg=prev_pose.yaw_deg,
                elevation_deg=prev_pose.elevation_deg,
                azimuth_deg=prev_pose.azimuth_deg,
                spine_bend=prev_pose.spine_bend,
                spine_arch=prev_pose.spine_arch,
                head_yaw=prev_pose.head_yaw,
                tail_yaw=prev_pose.tail_yaw,
                tail_curl=prev_pose.tail_curl,
                tail_length_ratio=prev_pose.tail_length_ratio,
                body_elongation=prev_pose.body_elongation,
                body_width_scale=prev_pose.body_width_scale,
                scale=init_scale,
                tx=init_tx,
                ty=init_ty,
            )
            scored.append(
                self._score_pose_hypothesis(
                    warm,
                    fixed_mask=f_mask_c,
                    fixed_sdf=f_sdf_c,
                    eval_band=band_c,
                    cues=cues,
                    eval_size=s_coarse,
                )
            )

        for yaw_c in yaw_candidates:
            for elev_c in elev_candidates:
                for tail_c in tail_candidates:
                    for bend_c in bend_candidates:
                        cand = Mouse3DPose(
                            yaw_deg=((yaw_c + 180.0) % 360.0) - 180.0,
                            elevation_deg=elev_c,
                            spine_bend=bend_c,
                            tail_length_ratio=tail_c,
                            scale=init_scale,
                            tx=init_tx,
                            ty=init_ty,
                        )
                        scored.append(
                            self._score_pose_hypothesis(
                                cand,
                                fixed_mask=f_mask_c,
                                fixed_sdf=f_sdf_c,
                                eval_band=band_c,
                                cues=cues,
                                eval_size=s_coarse,
                            )
                        )
                # Explicit foreshortened huddled posture hypotheses when compact
                if is_huddled and self.config.tail_mode != "include":
                    huddled_cand = Mouse3DPose(
                        yaw_deg=((yaw_c + 180.0) % 360.0) - 180.0,
                        elevation_deg=elev_c,
                        spine_bend=0.0,
                        spine_arch=0.60,
                        head_pitch=0.35,
                        tail_length_ratio=0.0,
                        body_elongation=0.62,
                        body_width_scale=1.15,
                        scale=min(1.85, init_scale * 1.12),
                        tx=init_tx,
                        ty=init_ty,
                    )
                    scored.append(
                        self._score_pose_hypothesis(
                            huddled_cand,
                            fixed_mask=f_mask_c,
                            fixed_sdf=f_sdf_c,
                            eval_band=band_c,
                            cues=cues,
                            eval_size=s_coarse,
                        )
                    )

        # True 3D upright bipedal rearing hypotheses (yaw=0, high body_pitch, varied turntable azimuth,
        # NO 2D camera roll!) for oblique/side cameras.
        if self.config.tail_mode != "include":
            for elev_c in elev_candidates:
                if abs(float(elev_c)) >= 68.0:
                    continue
                for az_c in (-55.0, -15.0, 15.0, 55.0):
                    rear_cand = Mouse3DPose(
                        yaw_deg=0.0,
                        elevation_deg=elev_c,
                        azimuth_deg=az_c,
                        body_pitch_deg=60.0,
                        spine_bend=0.0,
                        spine_arch=0.35,
                        head_pitch=0.20,
                        tail_length_ratio=0.0,
                        body_elongation=0.82,
                        body_width_scale=1.12,
                        scale=min(1.85, init_scale * 1.10),
                        tx=init_tx,
                        ty=init_ty,
                    )
                    scored.append(
                        self._score_pose_hypothesis(
                            rear_cand,
                            fixed_mask=f_mask_c,
                            fixed_sdf=f_sdf_c,
                            eval_band=band_c,
                            cues=cues,
                            eval_size=s_coarse,
                        )
                    )

        scored.sort(key=lambda item: item[0], reverse=True)
        if not self.config.refine_stage1:
            if self.config.polarity_override != "auto":
                return scored[0][1], 1.0, cue_used
            y0 = float(scored[0][1].yaw_deg)
            opp_sc = next(
                (
                    sc
                    for sc, p in scored[1:]
                    if abs(((float(p.yaw_deg) - y0 + 180.0) % 360.0) - 180.0) >= 110.0
                ),
                scored[0][0] - 1.0,
            )
            return scored[0][1], max(0.0, float(scored[0][0] - opp_sc)), cue_used

        # Pick top-2 well-separated yaw hypotheses (including opposite polarity) so both
        # modes receive full articulated refinement and produce an accurate polarity margin!
        seeds_to_refine: List[Mouse3DPose] = [scored[0][1]]
        if self.config.polarity_override == "auto":
            y0 = float(scored[0][1].yaw_deg)
            for _sc, cand_p in scored[1:]:
                ang_diff = abs(((float(cand_p.yaw_deg) - y0 + 180.0) % 360.0) - 180.0)
                if ang_diff >= 110.0:
                    seeds_to_refine.append(cand_p)
                    break
            if len(seeds_to_refine) == 1:
                for _sc, cand_p in scored[1:]:
                    ang_diff = abs(
                        ((float(cand_p.yaw_deg) - y0 + 180.0) % 360.0) - 180.0
                    )
                    if ang_diff >= 80.0:
                        seeds_to_refine.append(cand_p)
                        break

        # Stage 1b: Adaptive pattern-search refinement at 64x64 resolution
        s_ref = min(64, int(self.config.work_size))
        f_mask_r = (
            cv2.resize(
                square_mask.astype(np.uint8),
                (s_ref, s_ref),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        f_sdf_r = compute_normalized_sdf(f_mask_r)
        band_r = f_sdf_r > -0.75

        param_specs: List[Tuple[str, float, float, float]] = [
            ("yaw_deg", 18.0, -360.0, 360.0),
            ("scale", 0.14, 0.45, 2.20),
            ("tx", 0.08, -0.45, 0.45),
            ("ty", 0.08, -0.45, 0.45),
            ("spine_bend", 0.38, -1.65, 1.65),
            ("body_elongation", 0.14, 0.48, 1.48),
            ("body_width_scale", 0.12, 0.70, 1.48),
            ("head_yaw", 0.34, -1.20, 1.20),
        ]
        if is_huddled or self.config.camera_view in {"auto", "oblique", "side"}:
            param_specs.append(("spine_arch", 0.28, -0.25, 0.90))
            param_specs.append(("body_pitch_deg", 16.0, -10.0, 72.0))
            param_specs.append(("azimuth_deg", 22.0, -75.0, 75.0))
        if self.config.tail_mode != "exclude" and not is_compact_tailless:
            param_specs.extend(
                [
                    ("tail_length_ratio", 0.28, 0.0, 1.25),
                    ("tail_yaw", 0.45, -1.45, 1.45),
                    ("tail_curl", 0.65, -2.30, 2.30),
                ]
            )
        if self.config.camera_view == "auto":
            param_specs.append(("elevation_deg", 18.0, -90.0, 90.0))

        refined_results: List[Tuple[float, Mouse3DPose]] = []
        for seed_pose in seeds_to_refine:
            cur_pose = Mouse3DPose(**seed_pose.to_dict())
            cur_score, cur_pose = self._score_pose_hypothesis(
                cur_pose,
                fixed_mask=f_mask_r,
                fixed_sdf=f_sdf_r,
                eval_band=band_r,
                cues=cues,
                eval_size=s_ref,
            )
            for round_scale in (1.0, 0.45):
                for attr, base_step, lo, hi in param_specs:
                    step = base_step * round_scale
                    base_val = float(getattr(cur_pose, attr))
                    for delta in (step, -step):
                        cand_val = base_val + delta
                        if attr == "yaw_deg":
                            cand_val = ((cand_val + 180.0) % 360.0) - 180.0
                        else:
                            cand_val = float(np.clip(cand_val, lo, hi))
                        if abs(cand_val - base_val) < 1e-6:
                            continue
                        trial = Mouse3DPose(**cur_pose.to_dict())
                        setattr(trial, attr, cand_val)
                        t_score, _ = self._score_pose_hypothesis(
                            trial,
                            fixed_mask=f_mask_r,
                            fixed_sdf=f_sdf_r,
                            eval_band=band_r,
                            cues=cues,
                            eval_size=s_ref,
                        )
                        if t_score > cur_score + 1e-4:
                            cur_score = t_score
                            cur_pose = trial
                            break
            refined_results.append((cur_score, cur_pose))

        refined_results.sort(key=lambda item: item[0], reverse=True)
        best_final_score, best_final_pose = refined_results[0]
        best_final_pose.yaw_deg = ((best_final_pose.yaw_deg + 180.0) % 360.0) - 180.0

        if self.config.polarity_override != "auto":
            polarity_margin = 1.0
        elif len(refined_results) >= 2:
            opp_pose = refined_results[1][1]
            ang_sep = abs(
                (
                    (float(opp_pose.yaw_deg) - float(best_final_pose.yaw_deg) + 180.0)
                    % 360.0
                )
                - 180.0
            )
            if ang_sep >= 95.0:
                polarity_margin = max(
                    0.0, float(best_final_score - refined_results[1][0])
                )
            else:
                # Both refined seeds converged to the same heading -> evaluate exact 180-deg flip!
                flipped_check = Mouse3DPose(**best_final_pose.to_dict())
                flipped_check.yaw_deg = (
                    ((best_final_pose.yaw_deg + 180.0) + 180.0) % 360.0
                ) - 180.0
                flipped_check.spine_bend = -flipped_check.spine_bend
                flipped_check.head_yaw = -flipped_check.head_yaw
                opp_sc, _ = self._score_pose_hypothesis(
                    flipped_check,
                    fixed_mask=f_mask_r,
                    fixed_sdf=f_sdf_r,
                    eval_band=band_r,
                    cues=cues,
                    eval_size=s_ref,
                )
                polarity_margin = max(0.0, float(best_final_score - opp_sc))
        else:
            polarity_margin = 1.0

        return best_final_pose, polarity_margin, cue_used

    def register_crop(
        self,
        crop: _InstanceCrop,
        *,
        instance_label: str = "mouse",
        keypoints_work: Optional[Mapping[str, Tuple[float, float]]] = None,
        prev_pose: Optional[Mouse3DPose] = None,
        velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> AtlasRegistrationResult:
        """Register the 3D Mouse Atlas to an :class:`_InstanceCrop`."""
        t0 = time.perf_counter()
        S = int(self.config.work_size)
        work_mask = np.asarray(crop.work_mask, dtype=bool)
        wh, ww = work_mask.shape

        # Bridge disconnected occlusion islands (e.g. wire cage bars / bedding) for
        # registration geometry while keeping final probabilities strictly inside work_mask!
        reg_work_mask = (
            bridge_disconnected_mask_islands(work_mask, max_gap_px=26, min_island_px=6)
            if self.config.bridge_occluded_islands
            else work_mask
        )

        mapping = _build_square_mapping(reg_work_mask, square_size=S, pad_ratio=0.24)
        square_mask = _crop_mask_to_square_area_preserving(
            reg_work_mask, mapping, threshold=0.15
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
        square_sdf = compute_normalized_sdf(square_mask)

        kps_sq = (
            {k: _point_crop_to_square(pt, mapping) for k, pt in keypoints_work.items()}
            if keypoints_work
            else None
        )
        vel_sq: Optional[Tuple[float, float]] = None
        if velocity_xy is not None:
            sq_scale = float(S) / max(1.0, float(mapping.src_span))
            vel_sq = (
                float(velocity_xy[0]) * sq_scale,
                float(velocity_xy[1]) * sq_scale,
            )
        effective_prev = (
            prev_pose
            if prev_pose is not None
            else self._last_pose_by_instance.get(instance_label)
        )
        pose_frame = estimate_body_frame_pose(
            square_mask,
            keypoints_work=kps_sq,
        )

        # Stage 1: Global Rigid + Articulated 3D Pose
        fitted_pose, polarity_margin, polarity_cue = self._fit_stage1_3d_pose(
            square_mask,
            square_sdf,
            pose_frame,
            square_rgb=square_rgb,
            keypoints_sq=kps_sq,
            prev_pose=effective_prev,
            velocity_sq=vel_sq,
        )
        rigid_atlas = self.atlas.render(
            fitted_pose,
            image_size=(S, S),
            granularity=self.config.granularity,
            compute_sdf=True,
            compute_probs=True,
        )

        eval_band = (square_sdf > -0.80) | (rigid_atlas.sdf_map > -0.80)
        dice_rigid, _ = _binary_dice_and_iou(rigid_atlas.binary_mask, square_mask)
        ncc_rigid = _global_ncc(rigid_atlas.sdf_map, square_sdf, mask=eval_band)

        # Stage 2: Multi-Resolution Symmetric Diffeomorphic SyN-2D
        if self.config.enable_syn and any(it > 0 for it in self.config.syn_iterations):
            fixed_sal = (
                _compute_rgb_dermal_saliency(square_rgb, square_mask)
                if self.config.enable_rgb_syn
                else None
            )
            moving_sal = (
                _compute_atlas_dermal_saliency(rigid_atlas)
                if fixed_sal is not None
                else None
            )
            phi_fwd, phi_inv = _run_syn_2d(
                rigid_atlas.binary_mask,
                rigid_atlas.sdf_map,
                square_mask,
                square_sdf,
                self.config,
                moving_saliency=moving_sal,
                fixed_saliency=fixed_sal,
            )
        else:
            phi_fwd = np.zeros((2, S, S), dtype=np.float32)
            phi_inv = np.zeros((2, S, S), dtype=np.float32)

        # Stage 3: Diffeomorphic Atlas Label & Keypoint Pullback
        warped_mask_f = warp_image_with_displacement(
            rigid_atlas.binary_mask.astype(np.float32),
            phi_fwd,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0.0,
        )
        warped_mask = warped_mask_f >= 0.45
        warped_sdf = compute_normalized_sdf(warped_mask)
        warped_shading = warp_image_with_displacement(
            rigid_atlas.shading_map,
            phi_fwd,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0.0,
        )
        warped_probs = warp_image_with_displacement(
            rigid_atlas.part_probs,
            phi_fwd,
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_CONSTANT,
            border_value=0.0,
        )

        # Fill any uncovered pixels strictly inside square_mask by nearest valid warped part
        # so the entire Cutie mask gets clean, full-coverage body-part probabilities.
        K = warped_probs.shape[0]
        if K > 0 and np.any(square_mask):
            prob_sum = np.sum(warped_probs, axis=0)
            covered = (prob_sum > 0.05) & square_mask
            uncovered = square_mask & (~covered)
            if np.any(uncovered) and np.any(covered):
                inv_cov = (~covered).astype(np.uint8)
                _d, nearest = cv2.distanceTransformWithLabels(
                    inv_cov, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                )
                src_ys, src_xs = np.nonzero(inv_cov == 0)
                if src_ys.size > 0:
                    idx_map = np.clip(nearest[uncovered] - 1, 0, src_ys.size - 1)
                    ny = src_ys[idx_map]
                    nx = src_xs[idx_map]
                    for k_idx in range(K):
                        warped_probs[k_idx, uncovered] = warped_probs[k_idx, ny, nx]
            elif np.any(uncovered):
                warped_probs[:, uncovered] = 1.0 / float(K)
            warped_probs[:, ~square_mask] = 0.0
            denom = np.sum(warped_probs, axis=0, keepdims=True)
            warped_probs = np.where(
                denom > 1e-6,
                warped_probs / np.maximum(denom, 1e-6),
                0.0,
            ).astype(np.float32)

        if self.config.refine_anatomy_topology and K > 0 and np.any(square_mask):
            warped_probs = _refine_pulled_back_anatomy_topology(
                warped_probs,
                rigid_atlas.part_names,
                square_mask,
                pose_frame,
                rigid_atlas,
                phi_inv,
                tail_mode=self.config.tail_mode,
            )

        # Map square part probabilities back to crop.work_mask coordinates (K, wh, ww)
        work_probs = np.zeros((K, wh, ww), dtype=np.float32)
        for k_idx in range(K):
            work_probs[k_idx] = _square_to_crop(
                warped_probs[k_idx],
                mapping,
                interpolation=cv2.INTER_LINEAR,
                border_value=0.0,
            )
        work_probs = _fill_uncovered_work_probs(work_probs, work_mask)

        # Push 3D atlas keypoints forward into target crop coordinates via Phi^{-1}
        keypoints_out: Dict[str, Tuple[float, float]] = {}
        for kname, (qx, qy) in rigid_atlas.keypoints_2d.items():
            qi_x = int(np.clip(round(qx), 0, S - 1))
            qi_y = int(np.clip(round(qy), 0, S - 1))
            tx_sq = float(qx + float(phi_inv[0, qi_y, qi_x]))
            ty_sq = float(qy + float(phi_inv[1, qi_y, qi_x]))
            wx, wy = _point_square_to_crop((tx_sq, ty_sq), mapping)
            keypoints_out[kname] = (
                float(np.clip(wx, 0.0, max(0.0, ww - 1.0))),
                float(np.clip(wy, 0.0, max(0.0, wh - 1.0))),
            )

        # Quantitative QC diagnostics
        dice_final, iou_final = _binary_dice_and_iou(warped_mask, square_mask)
        ncc_final = _global_ncc(warped_sdf, square_sdf, mask=eval_band)
        jac = compute_jacobian_determinant(phi_fwd)
        disp_mag = np.sqrt(phi_fwd[0] * phi_fwd[0] + phi_fwd[1] * phi_fwd[1])
        if np.any(square_mask):
            jac_fg = jac[square_mask]
            min_jac = float(np.min(jac_fg))
            mean_jac = float(np.mean(jac_fg))
            folded_ratio = float(np.mean(jac_fg <= 0.0))
            mean_disp = float(np.mean(disp_mag[square_mask]))
            max_disp = float(np.max(disp_mag[square_mask]))
        else:
            min_jac, mean_jac, folded_ratio, mean_disp, max_disp = (
                1.0,
                1.0,
                0.0,
                0.0,
                0.0,
            )

        # Composite registration confidence in [0, 1]
        polarity_ambiguous = bool(
            self.config.polarity_override == "auto"
            and polarity_cue not in {"override", "keypoints"}
            and polarity_margin < float(self.config.polarity_ambiguity_threshold)
        )
        jac_pen = min(0.35, 2.0 * folded_ratio + max(0.0, -min_jac) * 0.25)
        amb_pen = 0.12 if polarity_ambiguous else 0.0
        conf = float(
            np.clip(
                0.65 * dice_final + 0.35 * max(0.0, ncc_final) - jac_pen - amb_pen,
                0.0,
                1.0,
            )
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        self._last_pose_by_instance[instance_label] = fitted_pose

        return AtlasRegistrationResult(
            part_names=rigid_atlas.part_names,
            work_part_probs=work_probs,
            square_part_probs=warped_probs,
            square_fixed_mask=square_mask,
            square_atlas_rigid=rigid_atlas,
            square_warped_atlas_mask=warped_mask,
            square_warped_atlas_shading=warped_shading,
            displacement_xy=phi_fwd,
            inverse_displacement_xy=phi_inv,
            jacobian_det=jac,
            fitted_pose=fitted_pose,
            keypoints_work=keypoints_out,
            metrics=RegistrationMetrics(
                dice_rigid=round(dice_rigid, 4),
                dice_final=round(dice_final, 4),
                iou_final=round(iou_final, 4),
                ncc_sdf_rigid=round(ncc_rigid, 4),
                ncc_sdf_final=round(ncc_final, 4),
                min_jacobian=round(min_jac, 4),
                mean_jacobian=round(mean_jac, 4),
                folded_pixel_ratio=round(folded_ratio, 4),
                mean_displacement_px=round(mean_disp, 3),
                max_displacement_px=round(max_disp, 3),
                confidence=round(conf, 4),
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

    def register_instance(
        self,
        frame_rgb: np.ndarray,
        instance_mask: np.ndarray,
        *,
        instance_label: str = "mouse",
        crop_size: int = 224,
        crop_padding_ratio: float = 0.12,
        keypoints: Optional[Mapping[str, Tuple[float, float]]] = None,
        prev_pose: Optional[Mouse3DPose] = None,
        velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[_InstanceCrop, AtlasRegistrationResult]]:
        """Convenience wrapper accepting full-frame RGB + binary instance mask."""
        crop = _prepare_instance_crop(
            frame_rgb,
            instance_mask,
            crop_size=crop_size,
            padding_ratio=crop_padding_ratio,
        )
        if crop is None:
            return None
        kps_work = _scale_keypoints_to_work(keypoints, crop)
        vel_work = (
            (
                float(velocity_xy[0]) * crop.scale_x,
                float(velocity_xy[1]) * crop.scale_y,
            )
            if velocity_xy is not None
            else None
        )
        result = self.register_crop(
            crop,
            instance_label=instance_label,
            keypoints_work=kps_work,
            prev_pose=prev_pose,
            velocity_xy=vel_work,
        )
        return crop, result


# ---------------------------------------------------------------------------
# Diagnostic visualization renderers (pure NumPy + OpenCV for Qt QImage display)
# ---------------------------------------------------------------------------


def render_part_overlay_rgb(
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    part_names: Sequence[str],
    part_probs: np.ndarray,
    *,
    keypoints_xy: Optional[Mapping[str, Tuple[float, float]]] = None,
    alpha: float = 0.58,
) -> np.ndarray:
    """Render translucent color-coded body-part masks, contours, and optional keypoints on RGB."""
    base = np.asarray(crop_rgb, dtype=np.uint8).copy()
    mask_bool = np.asarray(crop_mask, dtype=bool)
    H, W = mask_bool.shape
    if base.shape[:2] != (H, W):
        base = cv2.resize(base, (W, H), interpolation=cv2.INTER_LINEAR)

    if part_probs.size > 0 and len(part_names) > 0 and np.any(mask_bool):
        probs = part_probs
        if probs.shape[1:] != (H, W):
            resized = np.zeros((probs.shape[0], H, W), dtype=np.float32)
            for k in range(probs.shape[0]):
                resized[k] = cv2.resize(
                    probs[k], (W, H), interpolation=cv2.INTER_LINEAR
                )
            probs = resized
        winners = np.argmax(probs, axis=0)
        overlay = base.astype(np.float32)
        for idx, pname in enumerate(part_names):
            pm = mask_bool & (winners == idx) & (probs[idx] > 0.05)
            if not np.any(pm):
                continue
            col = np.array(
                MOUSE_PART_COLORS_RGB.get(pname, (148, 163, 184)), dtype=np.float32
            )
            overlay[pm] = (1.0 - alpha) * overlay[pm] + alpha * col[None, :]
            cnts, _ = cv2.findContours(
                pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(
                overlay,
                cnts,
                -1,
                tuple(int(c) for c in col),
                thickness=1,
            )
        base = np.clip(overlay, 0, 255).astype(np.uint8)

    # Outer Cutie parent silhouette contour in crisp white
    p_cnts, _ = cv2.findContours(
        mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(base, p_cnts, -1, (255, 255, 255), thickness=1)

    if keypoints_xy:
        for kname, (kx, ky) in keypoints_xy.items():
            px, py = int(round(kx)), int(round(ky))
            if 0 <= px < W and 0 <= py < H:
                col = (255, 230, 64) if "nose" in kname else (255, 255, 255)
                cv2.circle(base, (px, py), 3, (15, 23, 42), thickness=-1)
                cv2.circle(base, (px, py), 2, col, thickness=-1)
    return base


def render_deformation_grid_rgb(
    displacement_xy: np.ndarray,
    jacobian_det: np.ndarray,
    fixed_mask: np.ndarray,
    *,
    out_size: int = 240,
    grid_step: int = 8,
) -> np.ndarray:
    """Visualize the ANTs SyN diffeomorphic warp mesh over a Jacobian determinant heatmap."""
    S = displacement_xy.shape[1]
    # Background heatmap encoding det(J): blue (<1 compression), slate (~1), amber (>1 expansion), red (<=0 fold)
    log_j = np.clip(np.log2(np.maximum(jacobian_det, 1e-3)), -1.5, 1.5)
    norm_j = ((log_j + 1.5) / 3.0 * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_j, cv2.COLORMAP_TWILIGHT_SHIFTED)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Highlight any folded pixels (det J <= 0) in bright red, dim background outside mask
    folded = jacobian_det <= 0.0
    if np.any(folded):
        heat_rgb[folded] = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    bg_dim = ~np.asarray(fixed_mask, dtype=bool)
    heat_rgb[bg_dim] *= 0.42

    canvas = cv2.resize(
        np.clip(heat_rgb, 0, 255).astype(np.uint8),
        (out_size, out_size),
        interpolation=cv2.INTER_LINEAR,
    )
    scale = float(out_size) / float(max(1, S))

    # Draw warped coordinate grid lines showing the smooth diffeomorphic pullback field
    step = max(4, int(grid_step))
    for y in range(0, S, step):
        pts = []
        for x in range(0, S, 2):
            wx = (x + float(displacement_xy[0, y, x])) * scale
            wy = (y + float(displacement_xy[1, y, x])) * scale
            pts.append([int(round(wx)), int(round(wy))])
        if len(pts) >= 2:
            cv2.polylines(
                canvas,
                [np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)],
                False,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )
    for x in range(0, S, step):
        pts = []
        for y in range(0, S, 2):
            wx = (x + float(displacement_xy[0, y, x])) * scale
            wy = (y + float(displacement_xy[1, y, x])) * scale
            pts.append([int(round(wx)), int(round(wy))])
        if len(pts) >= 2:
            cv2.polylines(
                canvas,
                [np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)],
                False,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )

    # Overlay target mask contour in emerald
    mask_up = (
        cv2.resize(
            fixed_mask.astype(np.uint8),
            (out_size, out_size),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    cnts, _ = cv2.findContours(
        mask_up.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(canvas, cnts, -1, (52, 211, 153), 2, cv2.LINE_AA)
    return canvas


def prescan_atlas_polarity_anchor_and_velocities(
    target_frames: Sequence[int],
    frame_paths: Mapping[int, Any],
    *,
    video_height: int,
    video_width: int,
    should_stop: Optional[Any] = None,
) -> Tuple[Optional[int], Dict[int, Dict[str, Tuple[float, float]]], bool]:
    """Pre-scan tracked instance masks to compute forward locomotion velocities and anchor frame.

    Returns ``(polarity_anchor_frame, forward_velocities_by_frame, stopped)``.
    """
    from collections import defaultdict

    from annolid.segmentation.body_parts_geometry import (
        parse_frame_instances_and_seed_parts,
    )
    from annolid.utils.annotation_store import AnnotationStoreError, load_labelme_json

    forward_velocities_by_frame: Dict[int, Dict[str, Tuple[float, float]]] = {}
    if len(target_frames) < 2:
        return None, forward_velocities_by_frame, False

    inst_centroids: Dict[str, List[Tuple[int, float, float, float]]] = defaultdict(list)
    frame_base_anchor_scores: Dict[int, float] = {}

    for fnum_p in target_frames:
        if should_stop is not None and should_stop():
            return None, forward_velocities_by_frame, True
        try:
            pl_p = load_labelme_json(frame_paths[fnum_p])
        except (FileNotFoundError, AnnotationStoreError, ValueError):
            continue
        raw_sh_p = pl_p.get("shapes")
        if isinstance(raw_sh_p, list) and any(
            isinstance(sh, Mapping)
            and str(sh.get("description") or "") == "Mouse3DAtlasKeypoint"
            for sh in raw_sh_p
        ):
            pl_p = dict(pl_p)
            pl_p["shapes"] = [
                sh
                for sh in raw_sh_p
                if not (
                    isinstance(sh, Mapping)
                    and str(sh.get("description") or "") == "Mouse3DAtlasKeypoint"
                )
            ]
        pm_p, _pp_p, _pg_p, _sp_p, kp_p = parse_frame_instances_and_seed_parts(
            pl_p,
            default_height=video_height,
            default_width=video_width,
            infer_nested_seeds=False,
        )
        f_score = 0.0
        for inst_p, msk_p in pm_p.items():
            ys_p, xs_p = np.nonzero(msk_p)
            if xs_p.size < 12:
                continue
            cx_p, cy_p = float(xs_p.mean()), float(ys_p.mean())
            span_p = float(
                math.hypot(
                    float(xs_p.max() - xs_p.min()),
                    float(ys_p.max() - ys_p.min()),
                )
            )
            inst_centroids[inst_p].append((int(fnum_p), cx_p, cy_p, span_p))
            if kp_p.get(inst_p):
                f_score = max(f_score, 3.0)
            else:
                x0_p, x1_p = int(xs_p.min()), int(xs_p.max()) + 1
                y0_p, y1_p = int(ys_p.min()), int(ys_p.max()) + 1
                sub_m = msk_p[y0_p:y1_p, x0_p:x1_p]
                mp_s = _build_square_mapping(sub_m, square_size=48, pad_ratio=0.22)
                sq_m = (
                    _crop_to_square(
                        sub_m.astype(np.uint8),
                        mp_s,
                        interpolation=cv2.INTER_NEAREST,
                        border_value=0.0,
                    )
                    > 0
                )
                if int(np.count_nonzero(sq_m)) >= 24:
                    pf_p = estimate_body_frame_pose(sq_m)
                    cues_p = _estimate_tail_and_polarity_cues(sq_m, pf_p)
                    if cues_p.get("has_thin_tail"):
                        f_score = max(f_score, 2.2)
                    elif cues_p.get("taper_vec") is not None and not cues_p.get(
                        "is_foreshortened_or_huddled"
                    ):
                        f_score = max(f_score, 0.55)
        frame_base_anchor_scores[int(fnum_p)] = f_score

    frame_motion_scores: Dict[int, float] = defaultdict(float)
    for inst_p, pts_t in inst_centroids.items():
        n_t = len(pts_t)
        if n_t < 2:
            continue
        for i_t, (fn_i, cx_i, cy_i, span_i) in enumerate(pts_t):
            if 0 < i_t < n_t - 1:
                fn_prev, cx_prev, cy_prev, _ = pts_t[i_t - 1]
                fn_next, cx_next, cy_next, _ = pts_t[i_t + 1]
                dt_f = float(max(1, fn_next - fn_prev))
                vx_f = (cx_next - cx_prev) / dt_f
                vy_f = (cy_next - cy_prev) / dt_f
            elif i_t == 0:
                fn_next, cx_next, cy_next, _ = pts_t[1]
                dt_f = float(max(1, fn_next - fn_i))
                vx_f = (cx_next - cx_i) / dt_f
                vy_f = (cy_next - cy_i) / dt_f
            else:
                fn_prev, cx_prev, cy_prev, _ = pts_t[i_t - 1]
                dt_f = float(max(1, fn_i - fn_prev))
                vx_f = (cx_i - cx_prev) / dt_f
                vy_f = (cy_i - cy_prev) / dt_f
            forward_velocities_by_frame.setdefault(fn_i, {})[inst_p] = (vx_f, vy_f)
            spd_i = math.hypot(vx_f, vy_f)
            if spd_i >= max(2.0, 0.08 * max(12.0, span_i)):
                frame_motion_scores[fn_i] = max(
                    frame_motion_scores[fn_i],
                    min(1.8, 1.2 + spd_i / max(8.0, 0.25 * max(12.0, span_i))),
                )

    combined_anchor = {
        fn: frame_base_anchor_scores.get(fn, 0.0) + frame_motion_scores.get(fn, 0.0)
        for fn in target_frames
    }
    first_fn = target_frames[0]
    best_fn = max(target_frames, key=lambda fn: (combined_anchor[fn], -fn))
    polarity_anchor_frame: Optional[int] = None
    if combined_anchor[first_fn] < 1.15 and combined_anchor[best_fn] >= max(
        1.45, combined_anchor[first_fn] + 0.55
    ):
        polarity_anchor_frame = int(best_fn)

    return polarity_anchor_frame, forward_velocities_by_frame, False


__all__ = [
    "ANTsMouseAtlasRegistrar",
    "ANTsRegistrationConfig",
    "AtlasRegistrationResult",
    "RegistrationMetrics",
    "compose_displacements",
    "compute_jacobian_determinant",
    "integrate_stationary_velocity",
    "invert_displacement_fixed_point",
    "prescan_atlas_polarity_anchor_and_velocities",
    "render_deformation_grid_rgb",
    "render_part_overlay_rgb",
    "resize_displacement_field",
    "smooth_displacement_field",
    "warp_image_with_displacement",
]
