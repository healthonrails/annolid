"""Descriptor preparation, scoring, codebook, support-probe, and assignment helpers for DINO tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import zlib
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

import numpy as np

from annolid.utils.assignment import solve_linear_assignment

if TYPE_CHECKING:
    import torch

    from annolid.tracking.dino_keypoint_types import (
        BodyPrior,
        Candidate,
        KeypointTrack,
        MotionPrior,
        RefineRegion,
        SupportProbe,
    )
    from annolid.tracking.domain import InstanceRegistry

__all__ = [
    "RegionCandidateBatch",
    "UpdateScoringConfig",
    "appearance_score",
    "apply_external_correction_batch",
    "avg_pool_descriptor_map",
    "backward_consistency_score",
    "backward_consistency_scores_batch",
    "baseline_penalty",
    "candidate_preselect_count",
    "collect_appearance_codebook",
    "compute_context_map",
    "evaluate_region_candidates",
    "evaluate_track_visibility_gates",
    "initialize_seed_tracks",
    "is_secondary_assignment_track",
    "manual_anchor_weight",
    "normalize_descriptor",
    "part_shared_descriptor",
    "part_shared_key",
    "part_shared_weight",
    "positionally_debias_feature_grid",
    "prepare_matching_feature_grid",
    "preselect_region_candidates",
    "reference_descriptor",
    "refresh_support_probes",
    "resolve_assignments",
    "resolve_assignments_greedy",
    "resolve_assignments_hungarian",
    "resolve_homologous_seed_descriptor",
    "resolve_instance_region_feats",
    "sample_point_descriptor",
    "sample_support_probes",
    "support_score",
    "support_scores_batch",
    "track_cell_key",
    "update_accepted_track_state",
    "update_appearance_codebook",
    "update_manual_anchor_codebook",
    "update_part_shared_descriptor",
    "update_support_probe_mask_flags",
]


@dataclass(frozen=True)
class UpdateScoringConfig:
    """Resolved per-frame scoring weights and feature toggles for tracker update."""

    context_weight: float
    appearance_weight: float
    baseline_weight: float
    struct_weight: float
    symmetry_weight: float
    motion_penalty_weight: float
    support_weight: float
    backward_weight: float
    velocity_smoothing: float
    use_body_prior: bool
    use_backward_consistency: bool
    use_pixel_region: bool
    use_cluster_refine: bool
    tracking_enabled: bool
    effective_min_similarity: float

    @classmethod
    def from_runtime(
        cls,
        runtime_config: object,
        *,
        min_similarity: float,
        has_prev_matching_feats: bool,
    ) -> "UpdateScoringConfig":
        struct_weight = float(
            max(0.0, getattr(runtime_config, "structural_consistency_weight", 0.0))
        )
        backward_weight = float(
            max(
                0.0,
                getattr(runtime_config, "dinov3_backward_consistency_weight", 0.0),
            )
        )
        tracking_enabled = bool(getattr(runtime_config, "tracking_enable", False))
        effective_min_similarity = (
            max(
                float(min_similarity),
                float(
                    getattr(
                        runtime_config,
                        "tracking_instance_match_min_similarity",
                        0.0,
                    )
                ),
            )
            if tracking_enabled
            else float(min_similarity)
        )
        return cls(
            context_weight=float(
                max(0.0, getattr(runtime_config, "context_weight", 0.0))
            ),
            appearance_weight=float(
                max(0.0, getattr(runtime_config, "appearance_bundle_weight", 0.0))
            ),
            baseline_weight=float(
                max(0.0, getattr(runtime_config, "baseline_similarity_weight", 0.0))
            ),
            struct_weight=struct_weight,
            symmetry_weight=float(
                max(0.0, getattr(runtime_config, "symmetry_penalty", 0.0))
            ),
            motion_penalty_weight=float(
                max(0.0, getattr(runtime_config, "motion_prior_penalty_weight", 0.0))
            ),
            support_weight=float(
                max(0.0, getattr(runtime_config, "support_probe_weight", 0.0))
            ),
            backward_weight=backward_weight,
            velocity_smoothing=float(
                np.clip(getattr(runtime_config, "velocity_smoothing", 0.0), 0.0, 1.0)
            ),
            use_body_prior=struct_weight > 0.0,
            use_backward_consistency=(
                backward_weight > 0.0
                and bool(getattr(runtime_config, "dinov3_backward_consistency", False))
                and bool(has_prev_matching_feats)
            ),
            use_pixel_region=bool(
                getattr(runtime_config, "pixel_region_refine_enabled", False)
            ),
            use_cluster_refine=(
                bool(getattr(runtime_config, "keypoint_cluster_refine", False))
                and int(getattr(runtime_config, "keypoint_cluster_refine_radius", 0))
                > 0
            ),
            tracking_enabled=tracking_enabled,
            effective_min_similarity=effective_min_similarity,
        )


@dataclass
class RegionCandidateBatch:
    """Preselected similarity candidates and optional refinement heatmap for one track."""

    region_w: int
    candidate_indices_list: List[int]
    sims_selected_np: Optional[np.ndarray]
    sims_current_np: Optional[np.ndarray]
    candidate_descs: Any
    appearance_scores_np: Optional[np.ndarray]
    context_scores_np: Optional[np.ndarray]
    cand_rows_np: np.ndarray
    cand_cols_np: np.ndarray
    mask_region: Optional[np.ndarray]
    refine_region: Optional[RefineRegion]


def normalize_descriptor(
    descriptor: torch.Tensor,
    *,
    clone: bool = True,
) -> torch.Tensor:
    """L2-normalize a 1D descriptor tensor."""
    if clone:
        descriptor = descriptor.detach().clone()
    else:
        descriptor = descriptor.detach()
    return descriptor / (descriptor.norm() + 1e-12)


def avg_pool_descriptor_map(
    feats: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Apply square average pooling of ``2 * radius + 1`` across a ``[C, H, W]`` grid."""
    if radius <= 0:
        return feats
    import torch.nn.functional as F

    kernel = 2 * radius + 1
    pooled = F.avg_pool2d(
        feats.unsqueeze(0),
        kernel_size=kernel,
        stride=1,
        padding=radius,
    )
    return pooled.squeeze(0)


def prepare_matching_feature_grid(
    feats: torch.Tensor,
    runtime_config: object,
    *,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor],
    debias_fn: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Normalize and optionally positionally debias a DINO feature grid."""
    normalized = normalize_fn(feats)
    if not bool(getattr(runtime_config, "dinov3_positional_debias", False)):
        return normalized
    strength = float(
        np.clip(
            getattr(runtime_config, "dinov3_positional_debias_strength", 0.0),
            0.0,
            1.0,
        )
    )
    if strength <= 0.0:
        return normalized
    components = max(
        1,
        int(getattr(runtime_config, "dinov3_positional_debias_components", 6)),
    )
    return debias_fn(
        normalized,
        components=components,
        strength=strength,
    )


def positionally_debias_feature_grid(
    feats: torch.Tensor,
    *,
    components: int,
    strength: float,
    svd_basis_fn: Callable[..., Optional[torch.Tensor]],
    apply_channel_basis_fn: Callable[..., torch.Tensor],
    normalize_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Suppress low-dimensional positional DINO responses."""
    if feats.dim() != 3:
        return feats
    channels, grid_h, grid_w = feats.shape
    if channels <= 0 or grid_h * grid_w <= 2:
        return feats
    svd_basis = svd_basis_fn(
        feats,
        components=components,
    )
    if svd_basis is not None and svd_basis.numel() > 0:
        return apply_channel_basis_fn(
            feats,
            svd_basis,
            strength=strength,
        )

    from annolid.features.dinov3_feature_grid import coordinate_debias_basis

    basis = coordinate_debias_basis(
        grid_h,
        grid_w,
        components=components,
        device=feats.device,
        dtype=feats.dtype,
    )
    if basis is None or basis.numel() == 0:
        return feats

    flat = feats.reshape(channels, -1).transpose(0, 1)
    positional_component = basis @ (basis.transpose(0, 1) @ flat)
    debiased = flat - float(strength) * positional_component
    debiased = debiased.transpose(0, 1).reshape_as(feats)
    return normalize_fn(debiased)


def compute_context_map(
    normalized_feats: torch.Tensor,
    runtime_config: object,
    *,
    avg_pool_fn: Callable[[torch.Tensor, int], torch.Tensor],
    normalize_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Optional[torch.Tensor]:
    """Build single- or multi-scale pooled context descriptors across the feature grid."""
    weight = float(max(0.0, getattr(runtime_config, "context_weight", 0.0)))
    radius = int(getattr(runtime_config, "context_radius", 0))
    if weight <= 0.0 or radius <= 0:
        return None
    use_gauss = bool(getattr(runtime_config, "context_gaussian_pooling", False))
    if use_gauss:
        from annolid.tracking.gaussian_region import gaussian_smooth_feature_grid

        small = gaussian_smooth_feature_grid(
            normalized_feats,
            radius=radius,
            sigma=max(0.6, 0.65 * float(radius)),
            mask_aware=False,
            blend=1.0,
            normalize=False,
        )
    else:
        small = avg_pool_fn(normalized_feats, radius)
    large_radius = int(getattr(runtime_config, "context_radius_large", radius))
    if large_radius > radius:
        if use_gauss:
            from annolid.tracking.gaussian_region import gaussian_smooth_feature_grid

            large = gaussian_smooth_feature_grid(
                normalized_feats,
                radius=large_radius,
                sigma=max(0.8, 0.65 * float(large_radius)),
                mask_aware=False,
                blend=1.0,
                normalize=False,
            )
        else:
            large = avg_pool_fn(normalized_feats, large_radius)
        blend = float(
            np.clip(
                getattr(runtime_config, "context_large_weight", 0.0),
                0.0,
                1.0,
            )
        )
        combined = (1.0 - blend) * small + blend * large
    else:
        combined = small
    return normalize_fn(combined)


def resolve_instance_region_feats(
    matching_feats: torch.Tensor,
    mask_cache: Dict[str, Dict[str, object]],
    runtime_config: object,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute Gaussian region-smoothed feature grids globally and per masked instance."""
    radius = max(0, int(getattr(runtime_config, "region_descriptor_radius", 0)))
    blend = float(
        np.clip(getattr(runtime_config, "region_descriptor_blend", 0.5), 0.0, 1.0)
    )
    if radius <= 0 or blend <= 0.0:
        return matching_feats, {}
    from annolid.tracking.gaussian_region import gaussian_smooth_feature_grid

    sigma = max(1e-4, float(getattr(runtime_config, "region_descriptor_sigma", 0.85)))
    mask_aware = bool(getattr(runtime_config, "region_descriptor_mask_aware", True))
    default_feats = gaussian_smooth_feature_grid(
        matching_feats,
        radius=radius,
        sigma=sigma,
        patch_mask=None,
        mask_aware=False,
        blend=blend,
        normalize=True,
    )
    per_instance: Dict[str, torch.Tensor] = {}
    if mask_aware and mask_cache:
        for inst_label, entry in mask_cache.items():
            patch_mask = entry.get("patch_mask") if entry else None
            if patch_mask is None:
                continue
            per_instance[inst_label] = gaussian_smooth_feature_grid(
                matching_feats,
                radius=radius,
                sigma=sigma,
                patch_mask=patch_mask,  # type: ignore[arg-type]
                mask_aware=True,
                blend=blend,
                normalize=True,
            )
    return default_feats, per_instance


def sample_point_descriptor(
    feats: torch.Tensor,
    *,
    xy: Tuple[float, float],
    patch_rc: Tuple[int, int],
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    roi_offset: Tuple[float, float],
    roi_size: Tuple[int, int],
    patch_size: int,
    runtime_config: object,
    patch_mask: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Sample a point descriptor at integer patch cell or continuous sub-patch coordinates."""
    if not bool(getattr(runtime_config, "region_subpatch_sampling", False)):
        return feats[:, patch_rc[0], patch_rc[1]].detach().clone()
    from annolid.tracking.gaussian_region import (
        pixel_to_continuous_patch,
        sample_subpatch_gaussian_descriptor,
    )

    cont_rc = pixel_to_continuous_patch(
        xy[0],
        xy[1],
        roi_offset=roi_offset,
        roi_size=roi_size,
        scale_x=scale_x,
        scale_y=scale_y,
        patch_size=float(patch_size),
        grid_hw=grid_hw,
    )
    radius = max(1, int(getattr(runtime_config, "region_descriptor_radius", 1) or 1))
    sigma = max(0.35, float(getattr(runtime_config, "region_descriptor_sigma", 0.85)))
    mask_aware = bool(getattr(runtime_config, "region_descriptor_mask_aware", True))
    return sample_subpatch_gaussian_descriptor(
        feats,
        cont_rc=cont_rc,
        radius=radius,
        sigma=sigma,
        patch_mask=patch_mask,
        mask_aware=mask_aware,
    )


def reference_descriptor(
    feats: torch.Tensor,
    patch_rc: Tuple[int, int],
    grid_hw: Tuple[int, int],
    base_desc: torch.Tensor,
    *,
    support_radius: int,
    center_weight: float,
) -> torch.Tensor:
    """Blend a center patch descriptor with its local spatial neighborhood mean."""
    desc = base_desc
    if support_radius > 0:
        r_min = max(0, patch_rc[0] - support_radius)
        r_max = min(grid_hw[0] - 1, patch_rc[0] + support_radius)
        c_min = max(0, patch_rc[1] - support_radius)
        c_max = min(grid_hw[1] - 1, patch_rc[1] + support_radius)
        region = feats[:, r_min : r_max + 1, c_min : c_max + 1]
        region = region.reshape(region.shape[0], -1)
        region_mean = region.mean(dim=1).detach()
        region_mean = region_mean / (region_mean.norm() + 1e-12)
        mix = center_weight * base_desc + (1.0 - center_weight) * region_mean
        desc = mix / (mix.norm() + 1e-12)
    return desc


def resolve_homologous_seed_descriptor(
    *,
    instance_label: str,
    display_label: str,
    track_key: str,
    visible_part_descs: Dict[str, List[torch.Tensor]],
    manual_anchor_codebooks: Mapping[str, torch.Tensor],
    part_shared_descriptors: Mapping[str, torch.Tensor],
    device: Any,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> Optional[torch.Tensor]:
    """Resolve a clean descriptor for an occluded seed keypoint from visible homologs."""
    import torch

    _ = instance_label
    manual = manual_anchor_codebooks.get(track_key)
    if manual is not None and manual.numel() > 0:
        mean_manual = manual.mean(dim=0).to(device=device)
        return normalize_fn(mean_manual)

    norm_lbl = (display_label or "").strip().lower()
    candidates: List[torch.Tensor] = []
    if norm_lbl and norm_lbl in visible_part_descs:
        candidates.extend(visible_part_descs[norm_lbl])

    if not candidates and display_label.strip() in part_shared_descriptors:
        candidates.append(part_shared_descriptors[display_label.strip()])

    if not candidates and norm_lbl:
        swaps = (
            ("left_", "right_"),
            ("right_", "left_"),
            ("_left", "_right"),
            ("_right", "_left"),
            ("l_", "r_"),
            ("r_", "l_"),
        )
        for src, dst in swaps:
            if src in norm_lbl:
                partner_lbl = norm_lbl.replace(src, dst, 1)
                if partner_lbl in visible_part_descs:
                    candidates.extend(visible_part_descs[partner_lbl])
                    break

    if not candidates:
        return None
    stacked = torch.stack(
        [c.to(device=device, dtype=torch.float32) for c in candidates], dim=0
    )
    return normalize_fn(stacked.mean(dim=0))


def collect_appearance_codebook(
    feats: torch.Tensor,
    patch_rc: Tuple[int, int],
    *,
    radius: int,
    max_samples: int,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> Optional[torch.Tensor]:
    """Collect a normalized local descriptor codebook around ``patch_rc``."""
    import torch

    radius = max(0, int(radius))
    max_samples = max(1, int(max_samples))
    grid_h, grid_w = int(feats.shape[1]), int(feats.shape[2])
    if grid_h <= 0 or grid_w <= 0:
        return None
    descriptors: List[torch.Tensor] = []
    seen: Set[Tuple[int, int]] = set()
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            rr = min(max(patch_rc[0] + dr, 0), grid_h - 1)
            cc = min(max(patch_rc[1] + dc, 0), grid_w - 1)
            if (rr, cc) in seen:
                continue
            seen.add((rr, cc))
            desc = normalize_fn(feats[:, rr, cc])
            descriptors.append(desc)
            if len(descriptors) >= max_samples:
                break
        if len(descriptors) >= max_samples:
            break
    if not descriptors:
        return None
    return torch.stack(descriptors, dim=0)


def update_appearance_codebook(
    track: KeypointTrack,
    descriptor: torch.Tensor,
    *,
    max_samples: int,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> None:
    """Prepend a novel normalized descriptor into a track's bounded appearance codebook."""
    import torch

    descriptor = normalize_fn(descriptor)
    max_samples = max(1, int(max_samples))
    if track.appearance_codebook is None:
        track.appearance_codebook = descriptor.unsqueeze(0)
        return
    codebook = track.appearance_codebook
    if descriptor.device != codebook.device:
        descriptor = descriptor.to(codebook.device)
    similarity = torch.matmul(codebook, descriptor)
    if bool((similarity > 0.999).any().item()):
        return
    updated = torch.cat([descriptor.unsqueeze(0), codebook], dim=0)
    if updated.shape[0] > max_samples:
        updated = updated[:max_samples]
    track.appearance_codebook = updated


def update_manual_anchor_codebook(
    manual_anchor_codebooks: Dict[str, torch.Tensor],
    track_key: str,
    descriptor: torch.Tensor,
    *,
    max_samples: int,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> None:
    """Store a normalized CPU descriptor into the persistent manual anchor codebook."""
    import torch

    desc = normalize_fn(descriptor).to("cpu")
    codebook = manual_anchor_codebooks.get(track_key)
    if codebook is None:
        manual_anchor_codebooks[track_key] = desc.unsqueeze(0)
        return

    similarity = torch.matmul(codebook, desc)
    if bool((similarity > 0.999).any().item()):
        return

    updated = torch.cat([desc.unsqueeze(0), codebook], dim=0)
    max_samples = max(1, int(max_samples))
    if updated.shape[0] > max_samples:
        updated = updated[:max_samples]
    manual_anchor_codebooks[track_key] = updated


def manual_anchor_weight(
    track: KeypointTrack,
    *,
    reference_weight: float,
) -> float:
    """Compute adaptive similarity blend weight for long-term manual anchor descriptors."""
    if track.manual_codebook is None or reference_weight <= 0.0:
        return 0.0
    base = float(np.clip(reference_weight, 0.0, 1.0))
    boost = 0.1 * min(5.0, float(max(0, int(track.misses))))
    boost += 0.25 * (1.0 - float(np.clip(track.quality, 0.0, 1.0)))
    return float(np.clip(base + boost, 0.0, 0.95))


def part_shared_key(track: KeypointTrack) -> Optional[str]:
    """Return canonical shared-part descriptor key for a track."""
    label = (track.display_label or "").strip()
    return label or None


def part_shared_descriptor(
    track: KeypointTrack,
    part_shared_descriptors: Mapping[str, torch.Tensor],
    device: Any,
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Lookup cross-instance shared part descriptor on ``device``."""
    key = part_shared_key(track)
    if not key:
        return None, None
    descriptor = part_shared_descriptors.get(key)
    if descriptor is None:
        return key, None
    if descriptor.device != device:
        descriptor = descriptor.to(device)
    return key, descriptor


def part_shared_weight(
    track: KeypointTrack,
    key: Optional[str],
    part_shared_counts: Mapping[str, int],
    runtime_config: object,
) -> float:
    """Compute warmed-up similarity blend weight for cross-instance shared part descriptors."""
    base = float(max(0.0, getattr(runtime_config, "part_shared_weight", 0.0)))
    if base <= 0.0 or key is None:
        return 0.0
    count = int(part_shared_counts.get(key, 0))
    if count <= 0:
        return 0.0
    quality = float(np.clip(track.quality, 0.0, 1.0))
    boost = 0.1 * min(4.0, float(max(0, track.misses)))
    boost += 0.25 * (1.0 - quality)
    warmup = min(1.0, count / 3.0)
    weight = (base + boost) * warmup
    return float(np.clip(weight, 0.0, 0.95))


def update_part_shared_descriptor(
    track: KeypointTrack,
    descriptor: torch.Tensor,
    part_shared_descriptors: Dict[str, torch.Tensor],
    part_shared_counts: Dict[str, int],
    runtime_config: object,
    *,
    confidence: float,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> None:
    """EMA-update a shared anatomical part descriptor across instances."""
    key = part_shared_key(track)
    if not key:
        return
    momentum = float(max(0.0, getattr(runtime_config, "part_shared_momentum", 0.0)))
    if momentum <= 0.0:
        return
    conf = float(np.clip(confidence, 0.0, 1.0))
    if conf < 0.1:
        return
    desc = normalize_fn(descriptor).to("cpu")
    existing = part_shared_descriptors.get(key)
    if existing is None:
        part_shared_descriptors[key] = desc
        part_shared_counts[key] = 1
        return
    if existing.device != desc.device:
        existing = existing.to(desc.device)
    adaptive = momentum * (0.25 + 0.75 * conf)
    blended = (1.0 - adaptive) * existing + adaptive * desc
    part_shared_descriptors[key] = blended / (blended.norm() + 1e-12)
    part_shared_counts[key] = part_shared_counts.get(key, 1) + 1


def sample_support_probes(
    track_key: str,
    feats: torch.Tensor,
    patch_rc: Tuple[int, int],
    grid_hw: Tuple[int, int],
    patch_mask: Optional[np.ndarray],
    runtime_config: object,
    *,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> List[SupportProbe]:
    """Sample deterministic Gaussian-offset contextual support probes around ``patch_rc``."""
    from annolid.tracking.dino_keypoint_types import SupportProbe

    count = max(0, int(getattr(runtime_config, "support_probe_count", 0)))
    if count <= 0:
        return []
    sigma = max(1e-4, float(getattr(runtime_config, "support_probe_sigma", 1.5)))
    radius = max(1, int(getattr(runtime_config, "support_probe_radius", 2)))
    mask_only = bool(getattr(runtime_config, "support_probe_mask_only", False))
    rng = np.random.default_rng(zlib.crc32(str(track_key).encode("utf-8")) & 0xFFFFFFFF)
    probes: List[SupportProbe] = []
    used: Set[Tuple[int, int]] = set()
    grid_h, grid_w = grid_hw
    max_attempts = max(20, count * 20)

    def try_sample(enforce_mask: bool) -> None:
        attempts = 0
        while len(probes) < count and attempts < max_attempts:
            attempts += 1
            offsets = rng.normal(loc=0.0, scale=sigma, size=2)
            dr = int(round(float(offsets[0])))
            dc = int(round(float(offsets[1])))
            if dr == 0 and dc == 0:
                continue
            if abs(dr) > radius or abs(dc) > radius:
                continue
            sr = patch_rc[0] + dr
            sc = patch_rc[1] + dc
            if not (0 <= sr < grid_h and 0 <= sc < grid_w):
                continue
            offset_tuple = (dr, dc)
            if offset_tuple in used:
                continue
            if patch_mask is not None and enforce_mask and not patch_mask[sr, sc]:
                continue
            descriptor = normalize_fn(feats[:, sr, sc])
            distance_sq = (dr / sigma) ** 2 + (dc / sigma) ** 2
            weight = math.exp(-0.5 * distance_sq)
            in_mask = bool(patch_mask is not None and patch_mask[sr, sc])
            probes.append(
                SupportProbe(
                    offset_rc=offset_tuple,
                    descriptor=descriptor,
                    weight=weight,
                    in_mask=in_mask,
                )
            )
            used.add(offset_tuple)

    try_sample(mask_only)
    if len(probes) < count and mask_only:
        try_sample(False)

    if len(probes) < count:
        fallback_offsets = [
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ]
        for dr, dc in fallback_offsets:
            if len(probes) >= count:
                break
            sr = patch_rc[0] + dr
            sc = patch_rc[1] + dc
            if not (0 <= sr < grid_h and 0 <= sc < grid_w):
                continue
            if (dr, dc) in used:
                continue
            if patch_mask is not None and mask_only and not patch_mask[sr, sc]:
                continue
            descriptor = normalize_fn(feats[:, sr, sc])
            in_mask = bool(patch_mask is not None and patch_mask[sr, sc])
            probes.append(
                SupportProbe(
                    offset_rc=(dr, dc),
                    descriptor=descriptor,
                    weight=1.0,
                    in_mask=in_mask,
                )
            )
            used.add((dr, dc))
    return probes


def refresh_support_probes(
    track: KeypointTrack,
    feats: torch.Tensor,
    *,
    normalized_feats: Optional[torch.Tensor] = None,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> None:
    """Refresh support probe descriptors at the track's updated patch location."""
    if not track.support_probes:
        return
    grid_h, grid_w = feats.shape[1:]
    for probe in track.support_probes:
        sr = track.patch_rc[0] + probe.offset_rc[0]
        sc = track.patch_rc[1] + probe.offset_rc[1]
        if 0 <= sr < grid_h and 0 <= sc < grid_w:
            if normalized_feats is None:
                probe.descriptor = normalize_fn(feats[:, sr, sc])
            else:
                probe.descriptor = normalized_feats[:, sr, sc].detach().clone()


def update_support_probe_mask_flags(
    track: KeypointTrack,
    patch_mask: Optional[np.ndarray],
) -> None:
    """Update per-probe ``in_mask`` flags from the current instance patch mask."""
    if not track.support_probes or patch_mask is None:
        return
    grid_h, grid_w = patch_mask.shape
    for probe in track.support_probes:
        sr = track.patch_rc[0] + probe.offset_rc[0]
        sc = track.patch_rc[1] + probe.offset_rc[1]
        probe.in_mask = bool(
            0 <= sr < grid_h and 0 <= sc < grid_w and patch_mask[sr, sc]
        )


def candidate_preselect_count(
    track: KeypointTrack,
    region_size: int,
    *,
    max_candidates: int,
    runtime_config: object,
) -> int:
    """Determine top-k candidate preselection count inside a track's search window."""
    if region_size <= 0:
        return 0
    ratio = float(
        max(
            0.0,
            min(1.0, getattr(runtime_config, "candidate_prune_ratio", 1.0)),
        )
    )
    min_candidates = max(0, int(getattr(runtime_config, "candidate_prune_min", 0)))
    if ratio >= 1.0:
        return region_size
    if track.misses > 0:
        return region_size
    quality = float(np.clip(track.quality, 0.0, 1.0))
    dynamic_ratio = ratio + (1.0 - ratio) * (1.0 - quality)
    preselect = int(math.ceil(region_size * dynamic_ratio))
    preselect = max(preselect, min_candidates, max_candidates)
    return min(region_size, preselect)


def appearance_score(
    track: KeypointTrack,
    candidate_desc: torch.Tensor,
    *,
    weight: float,
) -> float:
    """Score a candidate descriptor against the track's appearance codebook."""
    import torch

    weight = float(max(0.0, weight))
    if weight <= 0.0 or track.appearance_codebook is None:
        return 0.0
    codebook = track.appearance_codebook
    if (
        codebook.device != candidate_desc.device
        or codebook.dtype != candidate_desc.dtype
    ):
        codebook = codebook.to(device=candidate_desc.device, dtype=candidate_desc.dtype)
        track.appearance_codebook = codebook
    sims = torch.matmul(codebook, candidate_desc)
    return float(sims.max().item()) * weight


def baseline_penalty(
    track: KeypointTrack,
    similarity: float,
    *,
    weight: float,
) -> float:
    """Penalize similarity drop below the track's baseline appearance score."""
    weight = float(max(0.0, weight))
    if weight <= 0.0:
        return 0.0
    delta = track.baseline_similarity - similarity
    return weight * max(0.0, delta)


def support_score(
    track: KeypointTrack,
    candidate_rc: Tuple[int, int],
    feats: torch.Tensor,
    patch_mask: Optional[np.ndarray],
    *,
    weight: float,
    mask_bonus: float,
    normalized_feats: Optional[torch.Tensor] = None,
    normalize_fn: Callable[[torch.Tensor], torch.Tensor] = normalize_descriptor,
) -> float:
    """Compute scalar contextual support-probe score for a single candidate cell."""
    import torch

    weight = float(max(0.0, weight))
    if weight <= 0.0 or not track.support_probes:
        return 0.0
    grid_h, grid_w = feats.shape[1:]
    total_weight = 0.0
    accum = 0.0
    penalties = 0.0
    mask_bonus = float(mask_bonus)
    for probe in track.support_probes:
        probe_weight = max(1e-6, float(probe.weight))
        total_weight += probe_weight
        sr = candidate_rc[0] + probe.offset_rc[0]
        sc = candidate_rc[1] + probe.offset_rc[1]
        if not (0 <= sr < grid_h and 0 <= sc < grid_w):
            penalties += probe_weight
            continue
        if normalized_feats is None:
            desc = normalize_fn(feats[:, sr, sc])
        else:
            desc = normalized_feats[:, sr, sc]
        descriptor = probe.descriptor
        if descriptor.device != desc.device:
            descriptor = descriptor.to(desc.device)
            probe.descriptor = descriptor
        sim = torch.dot(desc, descriptor).item()
        accum += probe_weight * sim
        if patch_mask is not None and patch_mask[sr, sc]:
            accum += probe_weight * mask_bonus
    if total_weight <= 0.0:
        return 0.0
    normalized = accum / total_weight
    penalty_ratio = penalties / total_weight if total_weight else 0.0
    return weight * (normalized - penalty_ratio)


def support_scores_batch(
    track: KeypointTrack,
    candidate_rows: np.ndarray,
    candidate_cols: np.ndarray,
    normalized_feats: torch.Tensor,
    patch_mask: Optional[np.ndarray],
    *,
    weight: float,
    mask_bonus: float,
) -> np.ndarray:
    """Vectorized contextual support-probe scores for all candidates of one track."""
    import torch

    num_cand = int(candidate_rows.shape[0])
    if num_cand == 0:
        return np.zeros((0,), dtype=np.float64)
    weight = float(max(0.0, weight))
    probes = track.support_probes
    if weight <= 0.0 or not probes:
        return np.zeros((num_cand,), dtype=np.float64)

    grid_h, grid_w = int(normalized_feats.shape[1]), int(normalized_feats.shape[2])
    if grid_h <= 0 or grid_w <= 0:
        return np.zeros((num_cand,), dtype=np.float64)
    probe_weights = np.array(
        [max(1e-6, float(p.weight)) for p in probes], dtype=np.float64
    )
    total_weight = float(np.sum(probe_weights))
    if total_weight <= 0.0:
        return np.zeros((num_cand,), dtype=np.float64)

    offsets_r = np.array([int(p.offset_rc[0]) for p in probes], dtype=np.int64)
    offsets_c = np.array([int(p.offset_rc[1]) for p in probes], dtype=np.int64)
    sr = candidate_rows[:, None] + offsets_r[None, :]
    sc = candidate_cols[:, None] + offsets_c[None, :]
    in_bounds = (sr >= 0) & (sr < grid_h) & (sc >= 0) & (sc < grid_w)

    sr_clamped = np.clip(sr, 0, max(0, grid_h - 1))
    sc_clamped = np.clip(sc, 0, max(0, grid_w - 1))

    feat_dev = normalized_feats.device
    feat_dtype = normalized_feats.dtype
    probe_descs_list: List[torch.Tensor] = []
    for p in probes:
        d = p.descriptor
        if d.device != feat_dev or d.dtype != feat_dtype:
            d = d.to(device=feat_dev, dtype=feat_dtype)
            p.descriptor = d
        probe_descs_list.append(d)
    probe_mat = torch.stack(probe_descs_list, dim=0)  # [P, C]

    sr_t = torch.from_numpy(sr_clamped).to(device=feat_dev, dtype=torch.long)
    sc_t = torch.from_numpy(sc_clamped).to(device=feat_dev, dtype=torch.long)
    sampled = normalized_feats[:, sr_t, sc_t].permute(1, 2, 0)  # [K, P, C]
    sims_np = (
        (sampled * probe_mat.unsqueeze(0)).sum(dim=-1).detach().cpu().numpy()
    ).astype(np.float64)

    mask_bonus = float(mask_bonus)
    if (
        patch_mask is not None
        and mask_bonus != 0.0
        and tuple(patch_mask.shape) == (grid_h, grid_w)
    ):
        in_mask = in_bounds & patch_mask[sr_clamped, sc_clamped].astype(bool)
        sims_np = sims_np + in_mask.astype(np.float64) * mask_bonus

    valid_sims = np.where(in_bounds, sims_np, 0.0)
    accum = valid_sims @ probe_weights
    penalties = (~in_bounds).astype(np.float64) @ probe_weights
    return weight * ((accum - penalties) / total_weight)


def backward_consistency_score(
    candidate_desc: torch.Tensor,
    *,
    previous_feats: torch.Tensor,
    previous_rc: Tuple[int, int],
    weight: float,
    tolerance: int,
    search_radius: int,
) -> float:
    """Compute scalar forward-backward feature cycle-consistency score."""
    import torch

    weight = float(max(0.0, weight))
    if weight <= 0.0 or previous_feats.dim() != 3:
        return 0.0
    if candidate_desc.device != previous_feats.device:
        candidate_desc = candidate_desc.to(previous_feats.device)

    prev_flat = previous_feats.reshape(previous_feats.shape[0], -1)
    if prev_flat.numel() == 0:
        return 0.0
    sims = torch.matmul(candidate_desc, prev_flat)
    best_idx = int(torch.argmax(sims).item())
    best_sim = max(0.0, float(sims[best_idx].item()))
    if best_sim <= 0.0:
        return 0.0

    grid_h, grid_w = previous_feats.shape[1:]
    if grid_h <= 0 or grid_w <= 0:
        return 0.0
    best_r = int(best_idx // grid_w)
    best_c = int(best_idx % grid_w)
    dist = math.hypot(float(best_r - previous_rc[0]), float(best_c - previous_rc[1]))
    tol = max(0, int(tolerance))
    if dist <= float(tol):
        return weight * best_sim

    radius = max(1.0, float(search_radius))
    penalty = min(1.0, (dist - float(tol)) / radius)
    return -weight * best_sim * penalty


def backward_consistency_scores_batch(
    candidate_descs: torch.Tensor,
    *,
    previous_flat: torch.Tensor,
    previous_grid_hw: Tuple[int, int],
    previous_rc: Tuple[int, int],
    weight: float,
    tolerance: int,
    search_radius: int,
) -> np.ndarray:
    """Compute vectorized forward-backward cycle-consistency scores for candidate columns."""
    import torch

    num_cand = int(candidate_descs.shape[1]) if candidate_descs.ndim == 2 else 0
    if num_cand == 0:
        return np.zeros((0,), dtype=np.float64)
    weight = float(max(0.0, weight))
    grid_h, grid_w = int(previous_grid_hw[0]), int(previous_grid_hw[1])
    if weight <= 0.0 or previous_flat.numel() == 0 or grid_h <= 0 or grid_w <= 0:
        return np.zeros((num_cand,), dtype=np.float64)
    if candidate_descs.device != previous_flat.device:
        candidate_descs = candidate_descs.to(previous_flat.device)

    sims = torch.matmul(candidate_descs.transpose(0, 1), previous_flat)
    best_vals, best_indices = torch.max(sims, dim=1)
    best_sim = np.maximum(0.0, best_vals.detach().cpu().numpy().astype(np.float64))
    best_idx_np = best_indices.detach().cpu().numpy()
    best_r = (best_idx_np // grid_w).astype(np.float64)
    best_c = (best_idx_np % grid_w).astype(np.float64)
    dist = np.hypot(best_r - float(previous_rc[0]), best_c - float(previous_rc[1]))
    tol = float(max(0, int(tolerance)))
    radius = max(1.0, float(search_radius))
    penalty = np.minimum(1.0, np.maximum(0.0, dist - tol) / radius)
    scores = np.where(
        best_sim <= 0.0,
        0.0,
        np.where(dist <= tol, weight * best_sim, -weight * best_sim * penalty),
    )
    return scores


def preselect_region_candidates(
    *,
    track: KeypointTrack,
    track_feats: torch.Tensor,
    r_min: int,
    r_max: int,
    c_min: int,
    c_max: int,
    shared_weight: float,
    shared_descriptor: Optional[torch.Tensor],
    manual_weight: float,
    manual_codebook: Optional[torch.Tensor],
    patch_mask: Optional[np.ndarray],
    restrict_to_mask: bool,
    similarity_bonus: float,
    context_map: Optional[torch.Tensor],
    use_context: bool,
    use_appearance: bool,
    appearance_weight: float,
    preselect_count_fn: Callable[[KeypointTrack, int], int],
    build_refine_region: bool,
    collapsed_masks: Set[str],
) -> RegionCandidateBatch:
    """Score a track's local search window, preselect top-k cells, and build refine logits."""
    import torch
    from annolid.tracking.dino_keypoint_types import RefineRegion

    region_feats = track_feats[:, r_min : r_max + 1, c_min : c_max + 1]
    region_h, region_w = region_feats.shape[1:]
    region_flat = region_feats.reshape(region_feats.shape[0], -1).transpose(0, 1)
    feat_dev = region_flat.device
    feat_dtype = region_flat.dtype
    track_desc = track.descriptor
    if track_desc.device != feat_dev or track_desc.dtype != feat_dtype:
        track_desc = track_desc.to(device=feat_dev, dtype=feat_dtype)
        track.descriptor = track_desc
    sims_current = torch.matmul(region_flat, track_desc)
    sims = sims_current
    if shared_weight > 0.0 and shared_descriptor is not None:
        if (
            shared_descriptor.device != feat_dev
            or shared_descriptor.dtype != feat_dtype
        ):
            shared_descriptor = shared_descriptor.to(device=feat_dev, dtype=feat_dtype)
        sims_shared = torch.matmul(region_flat, shared_descriptor)
        sims = (1.0 - shared_weight) * sims + shared_weight * sims_shared
    if manual_weight > 0.0 and manual_codebook is not None:
        if manual_codebook.device != feat_dev or manual_codebook.dtype != feat_dtype:
            manual_codebook = manual_codebook.to(device=feat_dev, dtype=feat_dtype)
        anchor_sims = torch.matmul(region_flat, manual_codebook.transpose(0, 1))
        sims_manual = anchor_sims.max(dim=1).values
        sims = (1.0 - manual_weight) * sims + manual_weight * sims_manual

    mask_region = None
    mask_flat = None
    if patch_mask is not None:
        mask_region = patch_mask[r_min : r_max + 1, c_min : c_max + 1]
        mask_flat = torch.from_numpy(mask_region.reshape(-1)).to(sims.device)
        if restrict_to_mask:
            sims = sims.masked_fill(~mask_flat, float("-inf"))

    region_size = int(sims.numel())
    preselect_k = preselect_count_fn(track, region_size)
    if preselect_k >= region_size:
        candidate_indices = torch.arange(region_size, device=sims.device)
    else:
        candidate_indices = torch.topk(sims, k=preselect_k).indices

    if mask_flat is not None and restrict_to_mask and candidate_indices.numel() > 0:
        valid = mask_flat[candidate_indices]
        candidate_indices = candidate_indices[valid]

    sims_selected = (
        sims[candidate_indices] if candidate_indices.numel() > 0 else sims[:0]
    )
    sims_current_selected = (
        sims_current[candidate_indices]
        if candidate_indices.numel() > 0
        else sims_current[:0]
    )

    norm_region_flat = region_feats.reshape(region_feats.shape[0], -1)
    candidate_descs = (
        norm_region_flat[:, candidate_indices]
        if candidate_indices.numel() > 0
        else norm_region_flat[:, :0]
    )

    context_scores = None
    if (
        use_context
        and context_map is not None
        and track.context_descriptor is not None
        and candidate_indices.numel() > 0
    ):
        context_region_flat = context_map[
            :, r_min : r_max + 1, c_min : c_max + 1
        ].reshape(context_map.shape[0], -1)
        candidate_contexts = context_region_flat[:, candidate_indices]
        ctx_desc = track.context_descriptor
        if (
            ctx_desc.device != candidate_contexts.device
            or ctx_desc.dtype != candidate_contexts.dtype
        ):
            ctx_desc = ctx_desc.to(
                device=candidate_contexts.device, dtype=candidate_contexts.dtype
            )
            track.context_descriptor = ctx_desc
        context_scores = torch.matmul(ctx_desc, candidate_contexts)

    appearance_scores = None
    if (
        use_appearance
        and track.appearance_codebook is not None
        and candidate_indices.numel() > 0
    ):
        app_cb = track.appearance_codebook
        if (
            app_cb.device != candidate_descs.device
            or app_cb.dtype != candidate_descs.dtype
        ):
            app_cb = app_cb.to(
                device=candidate_descs.device, dtype=candidate_descs.dtype
            )
            track.appearance_codebook = app_cb
        appearance_scores = torch.matmul(app_cb, candidate_descs).max(dim=0).values
        if appearance_weight != 1.0:
            appearance_scores = appearance_scores * appearance_weight

    candidate_indices_list = candidate_indices.tolist()
    num_sel = len(candidate_indices_list)
    sims_selected_np = sims_selected.detach().cpu().numpy() if num_sel > 0 else None
    sims_current_np = (
        sims_current_selected.detach().cpu().numpy() if num_sel > 0 else None
    )
    appearance_scores_np = (
        appearance_scores.detach().cpu().numpy()
        if appearance_scores is not None and num_sel > 0
        else None
    )
    context_scores_np = (
        context_scores.detach().cpu().numpy()
        if context_scores is not None and num_sel > 0
        else None
    )
    cand_rows_np = (
        np.array(
            [r_min + int(f // region_w) for f in candidate_indices_list],
            dtype=np.int64,
        )
        if num_sel > 0
        else np.empty((0,), dtype=np.int64)
    )
    cand_cols_np = (
        np.array(
            [c_min + int(f % region_w) for f in candidate_indices_list],
            dtype=np.int64,
        )
        if num_sel > 0
        else np.empty((0,), dtype=np.int64)
    )

    refine_region: Optional[RefineRegion] = None
    if build_refine_region:
        refine_logits = sims.reshape(region_h, region_w).detach().cpu().numpy()
        if mask_region is not None:
            refine_logits = refine_logits + mask_region.astype(np.float32) * float(
                similarity_bonus
            )
        valid_mask = None
        if (
            mask_region is not None
            and restrict_to_mask
            and track.instance_label not in collapsed_masks
        ):
            valid_mask = mask_region.astype(bool, copy=False)
        refine_region = RefineRegion(
            logits=refine_logits,
            r_min=r_min,
            c_min=c_min,
            valid_mask=valid_mask,
        )

    return RegionCandidateBatch(
        region_w=int(region_w),
        candidate_indices_list=candidate_indices_list,
        sims_selected_np=sims_selected_np,
        sims_current_np=sims_current_np,
        candidate_descs=candidate_descs,
        appearance_scores_np=appearance_scores_np,
        context_scores_np=context_scores_np,
        cand_rows_np=cand_rows_np,
        cand_cols_np=cand_cols_np,
        mask_region=mask_region,
        refine_region=refine_region,
    )


def evaluate_region_candidates(
    *,
    track: KeypointTrack,
    batch: RegionCandidateBatch,
    scoring: UpdateScoringConfig,
    restrict_to_mask: bool,
    similarity_bonus: float,
    patch_centers_x: np.ndarray,
    patch_centers_y: np.ndarray,
    use_struct_penalty: bool,
    use_symmetry_penalty: bool,
    use_motion_penalty: bool,
    is_fresh_start: bool,
    previous_positions: Dict[str, Tuple[float, float]],
    body_prior: Optional[BodyPrior],
    motion_prior: Optional[MotionPrior],
    support_scores_np: Optional[np.ndarray],
    backward_scores_np: Optional[np.ndarray],
    instance_context: Dict[str, Dict[str, object]],
    exclusive_other_mask: Optional[np.ndarray],
    structural_penalty_fn: Callable[
        [KeypointTrack, Tuple[float, float], Dict[str, Tuple[float, float]]], float
    ],
    crowding_penalty_fn: Callable[
        [KeypointTrack, Tuple[float, float], Dict[str, Tuple[float, float]]], float
    ],
    body_prior_penalty_fn: Callable[
        [KeypointTrack, Tuple[int, int], Optional[BodyPrior]], float
    ],
    symmetry_penalty_fn: Callable[[KeypointTrack, Tuple[float, float]], float],
    motion_prior_penalty_fn: Callable[..., float],
    multi_animal_penalty_fn: Callable[
        [KeypointTrack, Tuple[float, float], Dict[str, Dict[str, object]]], float
    ],
) -> List[Candidate]:
    """Combine similarity, appearance, context, prior, and geometric penalties into Candidates."""
    from annolid.tracking.dino_keypoint_types import Candidate

    candidates: List[Candidate] = []
    if not batch.candidate_indices_list:
        return candidates
    assert batch.sims_selected_np is not None
    assert batch.sims_current_np is not None

    for idx, flat_idx in enumerate(batch.candidate_indices_list):
        local_r = int(flat_idx // batch.region_w)
        local_c = int(flat_idx % batch.region_w)
        if (
            batch.mask_region is not None
            and not batch.mask_region[local_r, local_c]
            and restrict_to_mask
        ):
            continue
        r = int(batch.cand_rows_np[idx])
        c = int(batch.cand_cols_np[idx])
        candidate_sim = float(batch.sims_selected_np[idx])
        candidate_sim_current = float(batch.sims_current_np[idx])
        candidate_score = candidate_sim
        if batch.mask_region is not None and bool(batch.mask_region[local_r, local_c]):
            candidate_score += similarity_bonus
        candidate_desc = batch.candidate_descs[:, idx]
        candidate_xy = (
            float(patch_centers_x[c]),
            float(patch_centers_y[r]),
        )
        if batch.appearance_scores_np is not None:
            candidate_score += float(batch.appearance_scores_np[idx])
        if batch.context_scores_np is not None:
            candidate_score += scoring.context_weight * float(
                batch.context_scores_np[idx]
            )
        if use_struct_penalty:
            candidate_score -= structural_penalty_fn(
                track, candidate_xy, previous_positions
            )
            candidate_score -= crowding_penalty_fn(
                track, candidate_xy, previous_positions
            )
        if scoring.use_body_prior:
            candidate_score -= body_prior_penalty_fn(track, (r, c), body_prior)
        if use_symmetry_penalty:
            candidate_score -= symmetry_penalty_fn(track, candidate_xy)
        if scoring.baseline_weight > 0.0:
            candidate_score -= scoring.baseline_weight * max(
                0.0, track.baseline_similarity - candidate_sim_current
            )
        if use_motion_penalty:
            candidate_score -= motion_prior_penalty_fn(
                track,
                candidate_xy,
                motion_prior,
                similarity=float(candidate_sim),
            )
        if support_scores_np is not None:
            candidate_score += float(support_scores_np[idx])
        if backward_scores_np is not None:
            candidate_score += float(backward_scores_np[idx])
        if scoring.tracking_enabled and not is_fresh_start:
            candidate_score -= multi_animal_penalty_fn(
                track, candidate_xy, instance_context
            )
        if exclusive_other_mask is not None:
            cix = int(round(candidate_xy[0]))
            ciy = int(round(candidate_xy[1]))
            if (
                0 <= ciy < exclusive_other_mask.shape[0]
                and 0 <= cix < exclusive_other_mask.shape[1]
                and bool(exclusive_other_mask[ciy, cix])
            ):
                candidate_score -= 0.85
        candidates.append(
            Candidate(
                rc=(r, c),
                xy=candidate_xy,
                score=candidate_score,
                similarity=float(candidate_sim),
                descriptor=candidate_desc,
            )
        )
    return candidates


def evaluate_track_visibility_gates(
    *,
    track: KeypointTrack,
    x: float,
    y: float,
    quality: float,
    effective_min_similarity: float,
    mask_pixels: Optional[np.ndarray],
    other_excl: Optional[np.ndarray],
    collapsed_masks: Set[str],
    mask_enforce_position: bool,
    mask_enforce_snap_radius: int,
    mask_enforce_reject_outside: bool,
    accepted_visible_by_inst: Mapping[str, List[Tuple[str, float, float]]],
    assignment_prior: Optional[MotionPrior],
    tracking_enabled: bool,
    is_fresh_start: bool,
    current_visible_positions: Dict[str, Tuple[float, float]],
    instance_context: Dict[str, Dict[str, object]],
    body_prior: Optional[BodyPrior],
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    point_in_mask_fn: Callable[[float, float, Optional[np.ndarray]], bool],
    enforce_mask_position_fn: Callable[..., Tuple[float, float, bool]],
    should_accept_jump_fn: Callable[..., bool],
    satisfies_tracking_constraints_fn: Callable[..., bool],
    pixel_to_patch_fn: Callable[
        [float, float, float, float, Tuple[int, int]], Tuple[int, int]
    ],
    should_accept_body_prior_fn: Callable[..., bool],
) -> Tuple[float, float, bool, float, bool]:
    """Run mask, occluded-seed, jump, tracking, and body-prior visibility gates."""
    candidate_visible = True
    body_prior_rejected = False
    if point_in_mask_fn(x, y, other_excl):
        if mask_pixels is not None and np.any(mask_pixels):
            x, y, snapped_own = enforce_mask_position_fn(
                x,
                y,
                mask_pixels,
                search_radius=max(int(mask_enforce_snap_radius), 20),
            )
            if not snapped_own or point_in_mask_fn(x, y, other_excl):
                candidate_visible = False
        else:
            candidate_visible = False

    if (
        candidate_visible
        and mask_enforce_position
        and mask_pixels is not None
        and mask_pixels.size > 0
        and bool(np.any(mask_pixels))
    ):
        pre_snap_x, pre_snap_y = float(x), float(y)
        x, y, inside_mask = enforce_mask_position_fn(
            x,
            y,
            mask_pixels,
            search_radius=mask_enforce_snap_radius,
        )
        if not inside_mask and mask_enforce_reject_outside:
            if (
                track.instance_label in collapsed_masks
                and quality >= effective_min_similarity + 0.12
                and not point_in_mask_fn(pre_snap_x, pre_snap_y, other_excl)
            ):
                x, y = pre_snap_x, pre_snap_y
                candidate_visible = True
            else:
                candidate_visible = False

    if candidate_visible and track.seeded_occluded:
        if not track.has_clean_seed_descriptor:
            candidate_visible = False
        elif quality < max(effective_min_similarity + 0.12, 0.58):
            candidate_visible = False
        else:
            for _sib_lbl, sib_x, sib_y in accepted_visible_by_inst.get(
                track.instance_label, []
            ):
                if math.hypot(x - sib_x, y - sib_y) < 7.0:
                    candidate_visible = False
                    break

    similarity_conf = 0.0
    if candidate_visible:
        similarity_conf = float(
            np.clip(
                (quality - effective_min_similarity)
                / max(1e-6, 1.0 - effective_min_similarity),
                0.0,
                1.0,
            )
        )
        candidate_visible = should_accept_jump_fn(
            track,
            candidate_xy=(x, y),
            prior=assignment_prior,
            similarity_confidence=similarity_conf,
        )
        if candidate_visible and tracking_enabled and not is_fresh_start:
            candidate_visible = satisfies_tracking_constraints_fn(
                track,
                candidate_xy=(x, y),
                previous_positions=current_visible_positions,
                instance_context=instance_context,
            )
        if candidate_visible:
            candidate_rc = pixel_to_patch_fn(x, y, scale_x, scale_y, grid_hw)
            body_prior_accept = should_accept_body_prior_fn(
                track,
                candidate_rc=candidate_rc,
                body_prior=body_prior,
                candidate_xy=(x, y),
                prior=assignment_prior,
            )
            body_prior_rejected = not body_prior_accept
            candidate_visible = candidate_visible and body_prior_accept

    return (
        float(x),
        float(y),
        bool(candidate_visible),
        float(similarity_conf),
        bool(body_prior_rejected),
    )


def update_accepted_track_state(
    *,
    track: KeypointTrack,
    x: float,
    y: float,
    similarity_conf: float,
    aux_conf: float,
    momentum: float,
    reference_weight: float,
    velocity_smoothing: float,
    track_feats: torch.Tensor,
    context_map: Optional[torch.Tensor],
    mask_descriptor: Optional[torch.Tensor],
    patch_mask: Optional[np.ndarray],
    body_prior: Optional[BodyPrior],
    frame_gray: np.ndarray,
    use_pixel_region: bool,
    runtime_config: object,
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    pixel_to_patch_fn: Callable[
        [float, float, float, float, Tuple[int, int]], Tuple[int, int]
    ],
    sample_point_descriptor_fn: Callable[..., torch.Tensor],
    apply_mask_descriptor_fn: Callable[
        [torch.Tensor, Optional[torch.Tensor]], torch.Tensor
    ],
    sample_support_probes_fn: Callable[..., List[SupportProbe]],
    update_part_shared_fn: Callable[..., None],
    update_appearance_codebook_fn: Callable[[KeypointTrack, torch.Tensor], None],
    refresh_support_probes_fn: Callable[..., None],
    update_support_probe_mask_flags_fn: Callable[
        [KeypointTrack, Optional[np.ndarray]], None
    ],
    instance_angle_rad: Optional[float] = None,
) -> None:
    """Update track descriptors, codebooks, probes, body coords, and velocity after acceptance."""
    import torch

    was_seeded_occluded = track.seeded_occluded
    track.misses = 0
    track.seeded_occluded = False
    track.patch_rc = pixel_to_patch_fn(x, y, scale_x, scale_y, grid_hw)
    new_desc = sample_point_descriptor_fn(
        track_feats,
        xy=(float(x), float(y)),
        patch_rc=track.patch_rc,
        scale_x=scale_x,
        scale_y=scale_y,
        grid_hw=grid_hw,
        patch_mask=patch_mask,
    )
    if was_seeded_occluded:
        track.reference_descriptor = new_desc.clone()
        if use_pixel_region and track.pixel_template is None:
            from annolid.tracking.gaussian_region import (
                extract_gaussian_pixel_template,
            )

            track.pixel_template = extract_gaussian_pixel_template(
                frame_gray,
                (float(x), float(y)),
                window_px=int(getattr(runtime_config, "pixel_region_window", 11)),
                sigma_px=float(getattr(runtime_config, "pixel_region_sigma", 3.0)),
                num_orientations=max(
                    1,
                    int(getattr(runtime_config, "pixel_region_num_orientations", 12)),
                ),
            )
            if track.pixel_template is not None:
                track.template_heading_rad = float(instance_angle_rad or 0.0)
                track.last_template_angle_rad = 0.0
        if not track.support_probes:
            track.support_probes = sample_support_probes_fn(
                track.key,
                track_feats,
                track.patch_rc,
                grid_hw,
                patch_mask,
            )

    combined_conf = float(
        np.clip(
            similarity_conf * (0.65 + 0.35 * aux_conf),
            0.0,
            1.0,
        )
    )
    effective_momentum = momentum * combined_conf

    if (
        track.descriptor.device != new_desc.device
        or track.descriptor.dtype != new_desc.dtype
    ):
        track.descriptor = track.descriptor.to(
            device=new_desc.device, dtype=new_desc.dtype
        )
    if (
        track.reference_descriptor.device != new_desc.device
        or track.reference_descriptor.dtype != new_desc.dtype
    ):
        track.reference_descriptor = track.reference_descriptor.to(
            device=new_desc.device, dtype=new_desc.dtype
        )

    blended = (
        1.0 - effective_momentum
    ) * track.descriptor + effective_momentum * new_desc
    if reference_weight > 0.0:
        effective_reference = reference_weight + (
            (1.0 - reference_weight) * (1.0 - combined_conf)
        )
        blended = (
            1.0 - effective_reference
        ) * blended + effective_reference * track.reference_descriptor
    blended = apply_mask_descriptor_fn(blended, mask_descriptor)
    track.descriptor = blended / (blended.norm() + 1e-12)
    if context_map is not None:
        new_context = sample_point_descriptor_fn(
            context_map,
            xy=(float(x), float(y)),
            patch_rc=track.patch_rc,
            scale_x=scale_x,
            scale_y=scale_y,
            grid_hw=grid_hw,
            patch_mask=patch_mask,
        )
        if track.context_descriptor is None:
            track.context_descriptor = new_context
        else:
            if (
                track.context_descriptor.device != new_context.device
                or track.context_descriptor.dtype != new_context.dtype
            ):
                track.context_descriptor = track.context_descriptor.to(
                    device=new_context.device, dtype=new_context.dtype
                )
            blended_context = (
                1.0 - effective_momentum
            ) * track.context_descriptor + effective_momentum * new_context
            track.context_descriptor = blended_context / (
                blended_context.norm() + 1e-12
            )
    update_part_shared_fn(
        track,
        track.descriptor,
        confidence=combined_conf,
    )
    update_appearance_codebook_fn(track, new_desc)
    if body_prior is not None:
        current_body = body_prior.signature(
            (float(track.patch_rc[0]), float(track.patch_rc[1]))
        )
        if track.body_coords is None:
            track.body_coords = current_body
        else:
            alpha = 0.1 * float(np.clip(combined_conf, 0.0, 1.0))
            track.body_coords = (
                (1.0 - alpha) * track.body_coords[0] + alpha * current_body[0],
                (1.0 - alpha) * track.body_coords[1] + alpha * current_body[1],
                (1.0 - alpha) * track.body_coords[2] + alpha * current_body[2],
            )
    if track.appearance_codebook is not None:
        if (
            track.appearance_codebook.device != track.descriptor.device
            or track.appearance_codebook.dtype != track.descriptor.dtype
        ):
            track.appearance_codebook = track.appearance_codebook.to(
                device=track.descriptor.device, dtype=track.descriptor.dtype
            )
        refreshed = torch.matmul(track.appearance_codebook, track.descriptor)
        track.baseline_similarity = min(
            1.0,
            max(
                track.baseline_similarity,
                float(refreshed.max().item()),
            ),
        )
    refresh_support_probes_fn(track, track_feats, normalized_feats=track_feats)
    update_support_probe_mask_flags_fn(track, patch_mask)
    velocity_base_x, velocity_base_y = track.last_position
    delta_x = x - velocity_base_x
    delta_y = y - velocity_base_y
    track.velocity = (
        (1.0 - velocity_smoothing) * track.velocity[0] + velocity_smoothing * delta_x,
        (1.0 - velocity_smoothing) * track.velocity[1] + velocity_smoothing * delta_y,
    )


def track_cell_key(
    tracks: Optional[Mapping[str, KeypointTrack]],
    track_key: str,
    rc: Tuple[int, int],
) -> Tuple[str, int, int]:
    """Return instance-scoped patch cell key preventing intra-instance collisions."""
    tracks_map = tracks or {}
    trk = tracks_map.get(track_key)
    inst_lbl = str(trk.instance_label) if trk is not None else ""
    return (inst_lbl, int(rc[0]), int(rc[1]))


def is_secondary_assignment_track(
    tracks: Optional[Mapping[str, KeypointTrack]],
    track_key: str,
) -> bool:
    """Return True for occluded or currently missed tracks assigned in wave 2."""
    tracks_map = tracks or {}
    trk = tracks_map.get(track_key)
    if trk is None:
        return False
    return bool(trk.seeded_occluded or trk.misses > 0)


def resolve_assignments_greedy(
    track_candidates: Dict[str, List[Candidate]],
    *,
    track_cell_key_fn: Callable[[str, Tuple[int, int]], Tuple[str, int, int]],
) -> Dict[str, Optional[Candidate]]:
    """Resolve one-to-one patch cell assignments greedily with iterative preemption."""
    candidate_pool: Dict[str, deque[Candidate]] = {
        key: deque(c for c in candidates if math.isfinite(float(c.score)))
        for key, candidates in track_candidates.items()
    }
    assignments: Dict[str, Optional[Candidate]] = {}
    rc_owner: Dict[Tuple[str, int, int], str] = {}

    def _top_score(key: str) -> float:
        pool = candidate_pool.get(key)
        return float(pool[0].score) if pool else float("-inf")

    order = sorted(track_candidates.keys(), key=_top_score, reverse=True)
    for initial_key in order:
        pending = deque([initial_key])
        while pending:
            track_key = pending.popleft()
            candidates = candidate_pool.get(track_key)
            assigned = False
            while candidates:
                candidate = candidates.popleft()
                rc_key = track_cell_key_fn(track_key, candidate.rc)
                owner = rc_owner.get(rc_key)
                if owner is None:
                    assignments[track_key] = candidate
                    rc_owner[rc_key] = track_key
                    assigned = True
                    break
                existing_candidate = assignments.get(owner)
                if existing_candidate is None:
                    assignments[track_key] = candidate
                    rc_owner[rc_key] = track_key
                    assigned = True
                    break
                if candidate.score > existing_candidate.score:
                    assignments[track_key] = candidate
                    rc_owner[rc_key] = track_key
                    assignments.pop(owner, None)
                    pending.appendleft(owner)
                    assigned = True
                    break
            if not assigned:
                assignments[track_key] = None
    return assignments


def resolve_assignments_hungarian(
    track_candidates: Dict[str, List[Candidate]],
    *,
    track_cell_key_fn: Callable[[str, Tuple[int, int]], Tuple[str, int, int]],
) -> Dict[str, Optional[Candidate]]:
    """Resolve maximum-score one-to-one assignments via shared linear assignment solver."""
    track_keys = list(track_candidates.keys())
    if not track_keys:
        return {}

    rc_index: Dict[Tuple[str, int, int], int] = {}
    by_track_rc: List[Dict[int, Candidate]] = []
    has_any = False
    for key in track_keys:
        mapping: Dict[int, Candidate] = {}
        for cand in track_candidates.get(key, []):
            if not math.isfinite(cand.score):
                continue
            cell_key = track_cell_key_fn(key, cand.rc)
            col = rc_index.setdefault(cell_key, len(rc_index))
            prev = mapping.get(col)
            if prev is None or cand.score > prev.score:
                mapping[col] = cand
            has_any = True
        by_track_rc.append(mapping)

    if not has_any:
        return {key: None for key in track_keys}

    num_tracks = len(track_keys)
    num_cells = len(rc_index)
    cost_matrix: List[List[Optional[float]]] = [
        [None] * num_cells for _ in range(num_tracks)
    ]
    for row_idx, mapping in enumerate(by_track_rc):
        for col_idx, cand in mapping.items():
            cost_matrix[row_idx][col_idx] = -float(cand.score)

    assignments: Dict[str, Optional[Candidate]] = {key: None for key in track_keys}
    for r_idx, c_idx in solve_linear_assignment(cost_matrix):
        cand = by_track_rc[r_idx].get(c_idx)
        if cand is not None:
            assignments[track_keys[r_idx]] = cand
    return assignments


def resolve_assignments(
    track_candidates: Dict[str, List[Candidate]],
    *,
    use_hungarian: bool,
    is_secondary_fn: Callable[[str], bool],
    track_cell_key_fn: Callable[[str, Tuple[int, int]], Tuple[str, int, int]],
    greedy_solver: Optional[
        Callable[[Dict[str, List[Candidate]]], Dict[str, Optional[Candidate]]]
    ] = None,
    hungarian_solver: Optional[
        Callable[[Dict[str, List[Candidate]]], Dict[str, Optional[Candidate]]]
    ] = None,
) -> Dict[str, Optional[Candidate]]:
    """Resolve two-wave track-to-cell assignments prioritizing visible tracks over missed ones."""
    wave1_cands: Dict[str, List[Candidate]] = {}
    wave2_keys: List[str] = []
    for key, cands in track_candidates.items():
        if is_secondary_fn(key):
            wave2_keys.append(key)
        else:
            wave1_cands[key] = cands

    if use_hungarian:
        solver = hungarian_solver or (
            lambda cands: resolve_assignments_hungarian(
                cands, track_cell_key_fn=track_cell_key_fn
            )
        )
    else:
        solver = greedy_solver or (
            lambda cands: resolve_assignments_greedy(
                cands, track_cell_key_fn=track_cell_key_fn
            )
        )

    if not wave2_keys:
        return solver(track_candidates)

    assignments: Dict[str, Optional[Candidate]] = {}
    claimed_cells: Set[Tuple[str, int, int]] = set()
    if wave1_cands:
        wave1_res = solver(wave1_cands)
        assignments.update(wave1_res)
        for k, cand in wave1_res.items():
            if cand is not None:
                claimed_cells.add(track_cell_key_fn(k, cand.rc))

    wave2_cands: Dict[str, List[Candidate]] = {
        k: [
            c
            for c in track_candidates.get(k, [])
            if track_cell_key_fn(k, c.rc) not in claimed_cells
        ]
        for k in wave2_keys
    }
    assignments.update(solver(wave2_cands))
    return assignments


def initialize_seed_tracks(
    *,
    registry: InstanceRegistry,
    default_region_feats: torch.Tensor,
    instance_region_feats: Mapping[str, torch.Tensor],
    mask_cache: Mapping[str, Dict[str, object]],
    context_map: Optional[torch.Tensor],
    body_priors: Mapping[str, BodyPrior],
    frame_gray: np.ndarray,
    runtime_config: object,
    manual_anchor_codebooks: Dict[str, torch.Tensor],
    manual_pixel_templates: Dict[str, Any],
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    pixel_to_patch_fn: Callable[
        [float, float, float, float, Tuple[int, int]], Tuple[int, int]
    ],
    sample_point_descriptor_fn: Callable[..., torch.Tensor],
    reference_descriptor_fn: Callable[
        [torch.Tensor, Tuple[int, int], Tuple[int, int], torch.Tensor], torch.Tensor
    ],
    update_manual_anchor_fn: Callable[[str, torch.Tensor], None],
    apply_mask_descriptor_fn: Callable[
        [torch.Tensor, Optional[torch.Tensor]], torch.Tensor
    ],
    collect_appearance_codebook_fn: Callable[
        [torch.Tensor, Tuple[int, int]], Optional[torch.Tensor]
    ],
    sample_support_probes_fn: Callable[..., List[SupportProbe]],
    update_part_shared_fn: Callable[..., None],
    resolve_homologous_fn: Callable[..., Optional[torch.Tensor]],
    normalize_descriptor_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, KeypointTrack]:
    """Initialize visible and occluded KeypointTrack states from seed registry annotations."""
    import torch
    from annolid.tracking.dino_keypoint_types import KeypointTrack
    from annolid.tracking.gaussian_region import extract_gaussian_pixel_template

    use_pixel_region = bool(
        getattr(runtime_config, "pixel_region_refine_enabled", False)
    )
    pixel_region_window = int(getattr(runtime_config, "pixel_region_window", 11))
    pixel_region_sigma = float(getattr(runtime_config, "pixel_region_sigma", 3.0))
    pixel_region_num_orientations = max(
        1, int(getattr(runtime_config, "pixel_region_num_orientations", 12))
    )

    tracks: Dict[str, KeypointTrack] = {}
    occluded_seeds: List[Tuple[object, object]] = []
    visible_part_descs: Dict[str, List[torch.Tensor]] = {}
    for instance in registry:
        track_feats = instance_region_feats.get(instance.label, default_region_feats)
        cache_entry = mask_cache.get(instance.label)
        mask_descriptor = cache_entry.get("descriptor") if cache_entry else None
        patch_mask = cache_entry.get("patch_mask") if cache_entry else None
        for keypoint in instance.keypoints.values():
            if not bool(getattr(keypoint, "visible", True)):
                occluded_seeds.append((instance, keypoint))
                continue
            patch_rc = pixel_to_patch_fn(
                keypoint.x, keypoint.y, scale_x, scale_y, grid_hw
            )
            base_desc = sample_point_descriptor_fn(
                track_feats,
                xy=(float(keypoint.x), float(keypoint.y)),
                patch_rc=patch_rc,
                scale_x=scale_x,
                scale_y=scale_y,
                grid_hw=grid_hw,
                patch_mask=patch_mask,
            )
            reference_desc = reference_descriptor_fn(
                track_feats, patch_rc, grid_hw, base_desc
            )
            update_manual_anchor_fn(keypoint.key, reference_desc)
            descriptor = apply_mask_descriptor_fn(
                reference_desc.clone(),
                mask_descriptor,  # type: ignore[arg-type]
            )
            context_desc = (
                sample_point_descriptor_fn(
                    context_map,
                    xy=(float(keypoint.x), float(keypoint.y)),
                    patch_rc=patch_rc,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    grid_hw=grid_hw,
                    patch_mask=patch_mask,
                )
                if context_map is not None
                else None
            )
            pixel_template = None
            if use_pixel_region:
                pixel_template = extract_gaussian_pixel_template(
                    frame_gray,
                    (float(keypoint.x), float(keypoint.y)),
                    window_px=pixel_region_window,
                    sigma_px=pixel_region_sigma,
                    num_orientations=pixel_region_num_orientations,
                )
                if pixel_template is not None:
                    manual_pixel_templates[keypoint.key] = pixel_template
                else:
                    pixel_template = manual_pixel_templates.get(keypoint.key)

            track = KeypointTrack(
                key=keypoint.key,
                storage_label=keypoint.storage_label,
                instance_label=instance.label,
                display_label=keypoint.label,
                patch_rc=patch_rc,
                descriptor=descriptor,
                reference_descriptor=reference_desc.clone(),
                context_descriptor=context_desc,
                manual_codebook=manual_anchor_codebooks.get(keypoint.key),
                last_position=(float(keypoint.x), float(keypoint.y)),
                pixel_template=pixel_template,
                seed_position=(float(keypoint.x), float(keypoint.y)),
                template_heading_rad=0.0,
                last_template_angle_rad=0.0,
                seeded_occluded=False,
                has_clean_seed_descriptor=True,
            )
            track.appearance_codebook = collect_appearance_codebook_fn(
                track_feats, patch_rc
            )
            if track.appearance_codebook is not None:
                baseline = torch.matmul(track.appearance_codebook, track.descriptor)
                track.baseline_similarity = float(baseline.max().item())
            track.support_probes = sample_support_probes_fn(
                track.key,
                track_feats,
                patch_rc,
                grid_hw,
                patch_mask,
            )
            body_prior = body_priors.get(instance.label)
            if body_prior is not None:
                track.body_coords = body_prior.signature(
                    (float(patch_rc[0]), float(patch_rc[1]))
                )
            update_part_shared_fn(track, reference_desc, confidence=1.0)
            norm_lbl = (keypoint.label or "").strip().lower()
            if norm_lbl:
                visible_part_descs.setdefault(norm_lbl, []).append(
                    reference_desc.detach().clone()
                )
            tracks[keypoint.key] = track

    # Pass 2: Initialize occluded seed keypoints without polluting codebooks or
    # pixel templates with the occluding surface.
    for instance, keypoint in occluded_seeds:
        inst_label = str(getattr(instance, "label", ""))
        kp_key = str(getattr(keypoint, "key", ""))
        kp_label = str(getattr(keypoint, "label", ""))
        kp_storage = str(getattr(keypoint, "storage_label", kp_label))
        kx = float(getattr(keypoint, "x", 0.0))
        ky = float(getattr(keypoint, "y", 0.0))
        track_feats = instance_region_feats.get(inst_label, default_region_feats)
        cache_entry = mask_cache.get(inst_label)
        mask_descriptor = cache_entry.get("descriptor") if cache_entry else None
        patch_mask = cache_entry.get("patch_mask") if cache_entry else None
        patch_rc = pixel_to_patch_fn(kx, ky, scale_x, scale_y, grid_hw)

        homologous_desc = resolve_homologous_fn(
            instance_label=inst_label,
            display_label=kp_label,
            track_key=kp_key,
            visible_part_descs=visible_part_descs,
            device=track_feats.device,
        )
        has_clean = homologous_desc is not None
        if homologous_desc is not None:
            reference_desc = homologous_desc
        else:
            base_desc = sample_point_descriptor_fn(
                track_feats,
                xy=(kx, ky),
                patch_rc=patch_rc,
                scale_x=scale_x,
                scale_y=scale_y,
                grid_hw=grid_hw,
                patch_mask=patch_mask,
            )
            reference_desc = normalize_descriptor_fn(base_desc)

        descriptor = apply_mask_descriptor_fn(
            reference_desc.clone(),
            mask_descriptor,  # type: ignore[arg-type]
        )
        existing_manual = manual_anchor_codebooks.get(kp_key)
        track = KeypointTrack(
            key=kp_key,
            storage_label=kp_storage,
            instance_label=inst_label,
            display_label=kp_label,
            patch_rc=patch_rc,
            descriptor=descriptor,
            reference_descriptor=reference_desc.clone(),
            context_descriptor=None,
            manual_codebook=existing_manual,
            misses=1,
            last_position=(kx, ky),
            quality=0.0,
            appearance_codebook=None,
            baseline_similarity=0.85,
            pixel_template=manual_pixel_templates.get(kp_key),
            seed_position=(kx, ky),
            template_heading_rad=0.0,
            last_template_angle_rad=0.0,
            seeded_occluded=True,
            has_clean_seed_descriptor=bool(
                has_clean
                or (existing_manual is not None and existing_manual.numel() > 0)
            ),
        )
        body_prior = body_priors.get(inst_label)
        if body_prior is not None:
            track.body_coords = body_prior.signature(
                (float(patch_rc[0]), float(patch_rc[1]))
            )
        tracks[kp_key] = track

    return tracks


def apply_external_correction_batch(
    *,
    tracks: Mapping[str, KeypointTrack],
    corrections: Dict[str, Tuple[float, float]],
    feats: torch.Tensor,
    grid_hw: Tuple[int, int],
    scale_x: float,
    scale_y: float,
    blend_alpha: Optional[float],
    runtime_config: object,
    last_patch_masks: Mapping[str, np.ndarray],
    prev_gray: Optional[np.ndarray],
    manual_pixel_templates: Dict[str, Any],
    pixel_to_patch_fn: Callable[
        [float, float, float, float, Tuple[int, int]], Tuple[int, int]
    ],
    sample_point_descriptor_fn: Callable[..., torch.Tensor],
    normalize_descriptor_fn: Callable[[torch.Tensor], torch.Tensor],
    update_appearance_codebook_fn: Callable[[KeypointTrack, torch.Tensor], None],
    procrustes_rotation_fn: Callable[[str], Optional[float]],
) -> None:
    """Apply a batch of externally corrected keypoint coordinates to track state."""
    from annolid.tracking.gaussian_region import extract_gaussian_pixel_template

    alpha = (
        float(blend_alpha)
        if blend_alpha is not None
        else float(getattr(runtime_config, "kpseg_blend_alpha", 1.0))
    )
    alpha = float(max(0.0, min(1.0, alpha)))

    refreshed_template_tracks: List[KeypointTrack] = []
    for track_key, coord in corrections.items():
        track = tracks.get(track_key)
        if track is None:
            continue
        x, y = float(coord[0]), float(coord[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        dx = x - float(track.last_position[0])
        dy = y - float(track.last_position[1])
        if (dx * dx + dy * dy) < 1e-6:
            continue
        rr, cc = pixel_to_patch_fn(x, y, scale_x, scale_y, grid_hw)
        if rr < 0 or cc < 0 or rr >= feats.shape[1] or cc >= feats.shape[2]:
            continue
        patch_mask = last_patch_masks.get(track.instance_label)
        new_desc = sample_point_descriptor_fn(
            feats,
            xy=(x, y),
            patch_rc=(rr, cc),
            scale_x=scale_x,
            scale_y=scale_y,
            grid_hw=grid_hw,
            patch_mask=patch_mask,
        )
        refreshed_tpl = None
        if (
            bool(getattr(runtime_config, "pixel_region_refine_enabled", False))
            and prev_gray is not None
        ):
            refreshed_tpl = extract_gaussian_pixel_template(
                prev_gray,
                (x, y),
                window_px=int(getattr(runtime_config, "pixel_region_window", 11)),
                sigma_px=float(getattr(runtime_config, "pixel_region_sigma", 3.0)),
                num_orientations=max(
                    1,
                    int(getattr(runtime_config, "pixel_region_num_orientations", 12)),
                ),
            )
        if (
            track.descriptor.device != new_desc.device
            or track.descriptor.dtype != new_desc.dtype
        ):
            track.descriptor = track.descriptor.to(
                device=new_desc.device, dtype=new_desc.dtype
            )
        blended = (
            new_desc
            if alpha >= 1.0
            else (1.0 - alpha) * track.descriptor + alpha * new_desc
        )
        track.descriptor = normalize_descriptor_fn(blended)
        track.patch_rc = (rr, cc)
        track.last_position = (x, y)
        track.velocity = (0.0, 0.0)
        track.misses = 0
        track.seeded_occluded = False
        track.has_clean_seed_descriptor = True
        track.quality = max(track.quality, 0.0)
        if refreshed_tpl is not None:
            track.pixel_template = refreshed_tpl
            manual_pixel_templates[track_key] = refreshed_tpl
            track.last_template_angle_rad = 0.0
            refreshed_template_tracks.append(track)
        update_appearance_codebook_fn(track, new_desc)

    if refreshed_template_tracks:
        headings_by_inst: Dict[str, float] = {}
        for trk in refreshed_template_tracks:
            if trk.instance_label not in headings_by_inst:
                inst_rot = procrustes_rotation_fn(trk.instance_label)
                headings_by_inst[trk.instance_label] = float(inst_rot or 0.0)
            trk.template_heading_rad = headings_by_inst[trk.instance_label]
