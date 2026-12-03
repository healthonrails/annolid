"""ROI determination, mask caching, boundary snapping, and mask geometry helpers for DINO tracking."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Set, Tuple

import cv2
import numpy as np
import torch

from annolid.tracking.dino_keypoint_types import BodyPrior, KeypointTrack, MotionPrior
from annolid.tracking.domain import InstanceRegistry

__all__ = [
    "apply_mask_descriptor",
    "body_prior_penalty",
    "build_mask_cache",
    "compute_active_mask_relations",
    "compute_body_prior",
    "compute_body_priors",
    "compute_instance_ref_spans",
    "compute_mask_descriptor",
    "crop_masks_for_roi",
    "determine_roi",
    "dilate_patch_mask",
    "mask_similarity_bonus",
    "mask_to_patch",
    "multi_animal_instance_penalty",
    "patch_to_pixel",
    "pixel_to_patch",
    "point_in_mask",
    "prepare_multi_animal_instance_context",
    "should_accept_body_prior",
    "snap_point_to_mask",
]


def determine_roi(
    width: int,
    height: int,
    mask_lookup: Optional[Dict[str, np.ndarray]],
    polygons: Optional[List[List[Tuple[float, float]]]],
    *,
    patch_size: int,
    prev_roi_box: Tuple[int, int, int, int],
    has_tracks: bool,
) -> Tuple[int, int, int, int]:
    """Determine tight padded ``(left, top, right, bottom)`` ROI from masks or polygons."""
    min_x, min_y = width, height
    max_x, max_y = 0, 0
    found = False

    if mask_lookup:
        for mask in mask_lookup.values():
            if mask is None:
                continue
            ys, xs = np.nonzero(mask)
            if xs.size == 0 or ys.size == 0:
                continue
            min_x = min(min_x, int(xs.min()))
            min_y = min(min_y, int(ys.min()))
            max_x = max(max_x, int(xs.max()))
            max_y = max(max_y, int(ys.max()))
            found = True

    if not found and polygons:
        for polygon in polygons:
            if not polygon:
                continue
            xs, ys = zip(*polygon)
            min_x = min(min_x, int(math.floor(min(xs))))
            min_y = min(min_y, int(math.floor(min(ys))))
            max_x = max(max_x, int(math.ceil(max(xs))))
            max_y = max(max_y, int(math.ceil(max(ys))))
            found = True

    if not found:
        prev_left, prev_top, prev_right, prev_bottom = prev_roi_box
        if (
            has_tracks
            and 0 <= prev_left < prev_right <= width
            and 0 <= prev_top < prev_bottom <= height
        ):
            return (
                int(prev_left),
                int(prev_top),
                int(prev_right),
                int(prev_bottom),
            )
        return (0, 0, width, height)

    margin = max(patch_size * 2, 16)
    left = max(0, min_x - margin)
    top = max(0, min_y - margin)
    right = min(width, max_x + margin + 1)
    bottom = min(height, max_y + margin + 1)

    min_width = max(1, patch_size)
    min_height = max(1, patch_size)

    if right - left < min_width:
        center = (left + right) / 2.0
        left = int(max(0, math.floor(center - min_width / 2)))
        right = int(min(width, left + min_width))
    if bottom - top < min_height:
        center = (top + bottom) / 2.0
        top = int(max(0, math.floor(center - min_height / 2)))
        bottom = int(min(height, top + min_height))

    if right <= left:
        right = min(width, left + 1)
    if bottom <= top:
        bottom = min(height, top + 1)

    return (int(left), int(top), int(right), int(bottom))


def crop_masks_for_roi(
    mask_lookup: Optional[Dict[str, np.ndarray]],
    roi_box: Tuple[int, int, int, int],
) -> Dict[str, np.ndarray]:
    """Slice instance masks to ``roi_box`` as boolean arrays."""
    if not mask_lookup:
        return {}
    left, top, right, bottom = roi_box
    cropped: Dict[str, np.ndarray] = {}
    for label, mask in mask_lookup.items():
        if mask is None:
            continue
        h, w = mask.shape[:2]
        y0 = max(0, min(top, h))
        y1 = max(0, min(bottom, h))
        x0 = max(0, min(left, w))
        x1 = max(0, min(right, w))
        if y0 >= y1 or x0 >= x1:
            continue
        region = mask[y0:y1, x0:x1]
        if region.size == 0:
            continue
        cropped[label] = region.astype(bool)
    return cropped


def pixel_to_patch(
    x: float,
    y: float,
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    *,
    roi_offset: Tuple[float, float],
    roi_size: Tuple[int, int],
    patch_size: int,
) -> Tuple[int, int]:
    """Convert image-space ``(x, y)`` into clamped patch-grid ``(row, col)``."""
    grid_h, grid_w = grid_hw
    offset_x, offset_y = roi_offset
    roi_w, roi_h = roi_size
    local_x = x - offset_x
    local_y = y - offset_y
    if roi_w > 0:
        local_x = min(max(local_x, 0.0), float(roi_w - 1))
    if roi_h > 0:
        local_y = min(max(local_y, 0.0), float(roi_h - 1))
    resized_x = local_x * scale_x
    resized_y = local_y * scale_y
    patch_c = int(resized_x / patch_size)
    patch_r = int(resized_y / patch_size)
    patch_c = max(0, min(grid_w - 1, patch_c))
    patch_r = max(0, min(grid_h - 1, patch_r))
    return patch_r, patch_c


def patch_to_pixel(
    patch_rc: Tuple[int, int],
    scale_x: float,
    scale_y: float,
    *,
    roi_offset: Tuple[float, float],
    patch_size: int,
) -> Tuple[float, float]:
    """Convert patch-grid ``(row, col)`` center back into full-image ``(x, y)``."""
    r, c = patch_rc
    center_resized_x = (c + 0.5) * patch_size
    center_resized_y = (r + 0.5) * patch_size
    local_x = center_resized_x / scale_x if scale_x else 0.0
    local_y = center_resized_y / scale_y if scale_y else 0.0
    return (
        local_x + roi_offset[0],
        local_y + roi_offset[1],
    )


def point_in_mask(
    x: float,
    y: float,
    mask: Optional[np.ndarray],
) -> bool:
    """Return True when rounded ``(x, y)`` falls inside a non-empty boolean mask."""
    if mask is None or mask.size == 0:
        return False
    ix = int(round(float(x)))
    iy = int(round(float(y)))
    height, width = mask.shape[:2]
    if 0 <= iy < height and 0 <= ix < width:
        return bool(mask[iy, ix])
    return False


def snap_point_to_mask(
    x: float,
    y: float,
    mask: np.ndarray,
    *,
    search_radius: int,
) -> Tuple[float, float, bool]:
    """Snap ``(x, y)`` onto the nearest foreground pixel within ``search_radius``."""
    height, width = mask.shape

    def clamp_index(value: float, upper: int) -> int:
        return int(min(max(math.floor(value), 0), upper - 1))

    floored_x = math.floor(x)
    floored_y = math.floor(y)
    cx = clamp_index(x, width)
    cy = clamp_index(y, height)
    if floored_x == cx and floored_y == cy and mask[cy, cx]:
        return x, y, True

    best_xy: Optional[Tuple[float, float]] = None

    for radius in range(1, search_radius + 1):
        y_min = max(0, cy - radius)
        y_max = min(height - 1, cy + radius)
        x_min = max(0, cx - radius)
        x_max = min(width - 1, cx + radius)
        region = mask[y_min : y_max + 1, x_min : x_max + 1]
        if not region.any():
            continue
        ys, xs = np.nonzero(region)
        xs = xs + x_min
        ys = ys + y_min
        diff_x = xs.astype(np.float32) - float(x)
        diff_y = ys.astype(np.float32) - float(y)
        dist_sq = diff_x * diff_x + diff_y * diff_y
        idx = int(np.argmin(dist_sq))
        best_xy = (float(xs[idx]), float(ys[idx]))
        break

    if best_xy is not None:
        snapped_x = min(max(best_xy[0] + 0.001, 0.0), width - 1.0)
        snapped_y = min(max(best_xy[1] + 0.001, 0.0), height - 1.0)
        return snapped_x, snapped_y, True

    return x, y, False


def mask_to_patch(mask: np.ndarray, grid_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a pixel mask to patch-grid resolution while preserving thin structures."""
    grid_h, grid_w = grid_hw
    mask_h, mask_w = mask.shape[:2]
    if grid_h < mask_h or grid_w < mask_w:
        resized = cv2.resize(
            mask.astype(np.float32),
            (grid_w, grid_h),
            interpolation=cv2.INTER_AREA,
        )
        return resized > 0.0
    resized = cv2.resize(
        mask.astype(np.uint8), (grid_w, grid_h), interpolation=cv2.INTER_NEAREST
    )
    return resized.astype(bool)


def dilate_patch_mask(
    patch_mask: np.ndarray,
    kernel_size: int,
    iterations: int,
) -> np.ndarray:
    """Morphologically dilate a boolean patch mask."""
    if iterations <= 0:
        return patch_mask
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    dilated = cv2.dilate(patch_mask.astype(np.uint8), kernel, iterations=iterations)
    return dilated.astype(bool)


def mask_similarity_bonus(misses: int, base_bonus: float) -> float:
    """Compute decayed in-mask similarity bonus for active or fallback masks."""
    bonus = float(max(0.0, base_bonus))
    if bonus <= 0.0:
        return 0.0
    if misses <= 0:
        return bonus
    decay = max(0.0, 1.0 - 0.25 * (misses - 1))
    return bonus * 0.5 * decay


def compute_mask_descriptor(
    feats: torch.Tensor,
    patch_mask: np.ndarray,
) -> Optional[torch.Tensor]:
    """Pool L2-normalized mean feature descriptor over active patch-mask cells."""
    mask_tensor = torch.from_numpy(patch_mask.astype(np.bool_)).to(feats.device)
    flat_mask = mask_tensor.view(-1)
    if not bool(flat_mask.any().item()):
        return None
    flat_feats = feats.view(feats.shape[0], -1)
    masked_feats = flat_feats[:, flat_mask]
    if masked_feats.numel() == 0:
        return None
    descriptor = masked_feats.mean(dim=1).detach()
    return descriptor / (descriptor.norm() + 1e-12)


def apply_mask_descriptor(
    descriptor: torch.Tensor,
    mask_descriptor: Optional[torch.Tensor],
    weight: float,
) -> torch.Tensor:
    """Blend a keypoint descriptor with its instance mask descriptor."""
    if mask_descriptor is None or weight <= 0.0:
        return descriptor
    blended = (1.0 - weight) * descriptor + weight * mask_descriptor
    return blended / (blended.norm() + 1e-12)


def build_mask_cache(
    feats: torch.Tensor,
    mask_lookup: Optional[Dict[str, np.ndarray]],
    grid_hw: Tuple[int, int],
    *,
    allow_fallback: bool,
    runtime_config: object,
    mask_descriptor_weight: float,
    last_patch_masks: Dict[str, np.ndarray],
    mask_miss_counts: Dict[str, int],
) -> Dict[str, Dict[str, object]]:
    """Build per-instance patch masks, descriptors, and bonuses with fallback caching."""
    cache: Dict[str, Dict[str, object]] = {}
    kernel_size = max(1, int(getattr(runtime_config, "mask_dilation_kernel")))
    if kernel_size % 2 == 0:
        kernel_size += 1
    iterations = max(0, int(getattr(runtime_config, "mask_dilation_iterations")))
    base_bonus = float(getattr(runtime_config, "mask_similarity_bonus"))
    mask_lookup = mask_lookup or {}

    for label, mask in mask_lookup.items():
        if mask is None:
            continue
        patch_mask = mask_to_patch(mask, grid_hw)
        if not patch_mask.any():
            continue
        if iterations > 0:
            patch_mask = dilate_patch_mask(patch_mask, kernel_size, iterations)
        descriptor = None
        if mask_descriptor_weight > 0.0:
            descriptor = compute_mask_descriptor(feats, patch_mask)
        cache[label] = {
            "patch_mask": patch_mask,
            "descriptor": descriptor,
            "similarity_bonus": mask_similarity_bonus(0, base_bonus),
        }
        last_patch_masks[label] = patch_mask
        mask_miss_counts[label] = 0

    if not allow_fallback:
        return cache

    allowed_misses = max(0, int(getattr(runtime_config, "max_mask_fallback_frames")))
    for label, stored_mask in list(last_patch_masks.items()):
        if label in cache:
            continue
        misses = mask_miss_counts.get(label, 0) + 1
        mask_miss_counts[label] = misses
        if misses > allowed_misses:
            continue
        fallback_mask = stored_mask
        if iterations > 0:
            fallback_mask = dilate_patch_mask(fallback_mask, kernel_size, iterations)
        descriptor = None
        if mask_descriptor_weight > 0.0:
            descriptor = compute_mask_descriptor(feats, fallback_mask)
        cache[label] = {
            "patch_mask": fallback_mask,
            "descriptor": descriptor,
            "similarity_bonus": mask_similarity_bonus(misses, base_bonus),
        }
    return cache


def compute_active_mask_relations(
    mask_lookup: Optional[Dict[str, np.ndarray]],
    instance_ref_span: Mapping[str, float],
) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, np.ndarray], Set[str]]:
    """Compute boolean active masks, exclusive-other-instance masks, and collapsed mask labels."""
    active_masks: Dict[str, Optional[np.ndarray]] = {}
    if mask_lookup:
        active_masks = {
            label: mask.astype(bool) if mask is not None else None
            for label, mask in mask_lookup.items()
        }
    exclusive_other_masks: Dict[str, np.ndarray] = {}
    collapsed_masks: Set[str] = set()
    if active_masks:
        valid_masks = {
            lbl: m
            for lbl, m in active_masks.items()
            if m is not None and m.size > 0 and np.any(m)
        }
        for inst_lbl, own_m in active_masks.items():
            if own_m is not None and np.any(own_m):
                ref_span = instance_ref_span.get(inst_lbl, 0.0)
                if ref_span > 8.0:
                    cur_span = math.sqrt(float(np.count_nonzero(own_m)))
                    if 0.0 < cur_span < 0.72 * ref_span:
                        collapsed_masks.add(inst_lbl)
            others = [m for lbl, m in valid_masks.items() if lbl != inst_lbl]
            if others:
                other_union = np.logical_or.reduce(others)
                exclusive_other_masks[inst_lbl] = (
                    other_union & (~own_m) if own_m is not None else other_union
                )
    return active_masks, exclusive_other_masks, collapsed_masks


def compute_body_prior(
    *,
    label: str,
    patch_mask: np.ndarray,
    instance_body_axes: Dict[str, Tuple[float, float]],
) -> Optional[BodyPrior]:
    """Compute PCA body axes and distance-transform thickness signature for a patch mask."""
    if patch_mask is None or patch_mask.size == 0:
        return None
    ys, xs = np.nonzero(patch_mask)
    if xs.size < 16:
        return None

    mask_u8 = patch_mask.astype(np.uint8) * 255
    if bool(np.all(patch_mask)):
        padded_u8 = np.pad(mask_u8, 1, mode="constant", constant_values=0)
        thickness_map = cv2.distanceTransform(padded_u8, cv2.DIST_L2, 3)[1:-1, 1:-1]
    else:
        thickness_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    thickness_values = thickness_map[patch_mask].astype(np.float64, copy=False)
    sigma_thickness = float(np.std(thickness_values))
    if not math.isfinite(sigma_thickness) or sigma_thickness < 1e-6:
        sigma_thickness = float(np.median(thickness_values))
    if not math.isfinite(sigma_thickness):
        sigma_thickness = 1.0
    sigma_thickness = max(1.0, float(sigma_thickness))

    coords = np.stack([ys.astype(np.float32), xs.astype(np.float32)], axis=1)
    centroid = coords.mean(axis=0)
    centered = coords - centroid
    cov = (centered.T @ centered) / float(max(1, coords.shape[0] - 1))
    eigvals, eigvecs = np.linalg.eigh(cov)

    axis = eigvecs[:, 1]
    axis_norm = float(np.linalg.norm(axis) + 1e-6)
    axis = axis / axis_norm
    perp = np.array([-axis[1], axis[0]], dtype=np.float32)

    prev_axis = instance_body_axes.get(label)
    if prev_axis is not None:
        dot = float(axis[0] * prev_axis[0] + axis[1] * prev_axis[1])
        if dot < 0.0:
            axis = -axis
            perp = -perp
    instance_body_axes[label] = (float(axis[0]), float(axis[1]))

    sigma_axis = float(np.sqrt(max(float(eigvals[1]), 1e-6)))
    sigma_perp = float(np.sqrt(max(float(eigvals[0]), 1e-6)))

    return BodyPrior(
        centroid_rc=(float(centroid[0]), float(centroid[1])),
        axis_rc=(float(axis[0]), float(axis[1])),
        perp_rc=(float(perp[0]), float(perp[1])),
        sigma_axis=max(1.0, sigma_axis),
        sigma_perp=max(1.0, sigma_perp),
        thickness_map=thickness_map.astype(np.float32, copy=False),
        sigma_thickness=float(sigma_thickness),
    )


def compute_body_priors(
    mask_cache: Dict[str, Dict[str, object]],
    instance_body_axes: Dict[str, Tuple[float, float]],
) -> Dict[str, BodyPrior]:
    """Compute ``BodyPrior`` descriptors for every cached instance patch mask."""
    priors: Dict[str, BodyPrior] = {}
    for label, entry in mask_cache.items():
        patch_mask = entry.get("patch_mask")
        if patch_mask is None:
            continue
        prior = compute_body_prior(
            label=label,
            patch_mask=patch_mask,  # type: ignore[arg-type]
            instance_body_axes=instance_body_axes,
        )
        if prior is not None:
            priors[label] = prior
    return priors


def should_accept_body_prior(
    track: KeypointTrack,
    *,
    candidate_rc: Tuple[int, int],
    body_prior: Optional[BodyPrior],
    structural_consistency_weight: float,
    candidate_xy: Optional[Tuple[float, float]] = None,
    prior: Optional[MotionPrior] = None,
) -> bool:
    """Gate a candidate coordinate against its instance PCA body coordinate signature."""
    weight = float(max(0.0, structural_consistency_weight))
    if weight <= 0.0:
        return True
    if body_prior is None or track.body_coords is None:
        return True

    if candidate_xy is not None and prior is not None and prior.flow_vec is not None:
        flow_dist = math.hypot(
            float(candidate_xy[0]) - float(prior.predicted_xy[0]),
            float(candidate_xy[1]) - float(prior.predicted_xy[1]),
        )
        if flow_dist <= max(10.0, float(prior.radius_px) * 0.65):
            return True

    cand_t, cand_p, cand_th = body_prior.signature(
        (float(candidate_rc[0]), float(candidate_rc[1]))
    )
    ref_t, ref_p, ref_th = track.body_coords
    sigma_t = max(1.0, float(body_prior.sigma_axis))
    sigma_p = max(1.0, float(body_prior.sigma_perp))
    sigma_th = max(1.0, float(body_prior.sigma_thickness))
    dt = (cand_t - ref_t) / sigma_t
    dp = (cand_p - ref_p) / sigma_p
    dth = (cand_th - ref_th) / sigma_th
    d2 = dt * dt + dp * dp + dth * dth
    # 2-sigma gate in body coordinates prevents ear->tail swaps on elongated
    # masks; relax to 3-sigma when articulated curling/rearing foreshortens PCA.
    threshold = 9.0 if (bool(track.struct_refs) and sigma_t < 1.75 * sigma_p) else 4.0
    return bool(d2 <= threshold)


def body_prior_penalty(
    track: KeypointTrack,
    candidate_rc: Tuple[int, int],
    body_prior: Optional[BodyPrior],
    *,
    structural_consistency_weight: float,
) -> float:
    """Compute soft penalty for deviating from an instance's body coordinate signature."""
    weight = float(max(0.0, structural_consistency_weight))
    if weight <= 0.0 or body_prior is None or track.body_coords is None:
        return 0.0

    cand_t, cand_p, cand_th = body_prior.signature(
        (float(candidate_rc[0]), float(candidate_rc[1]))
    )
    ref_t, ref_p, ref_th = track.body_coords
    sigma_t = max(1.0, float(body_prior.sigma_axis))
    sigma_p = max(1.0, float(body_prior.sigma_perp))
    sigma_th = max(1.0, float(body_prior.sigma_thickness))
    dt = (cand_t - ref_t) / sigma_t
    dp = (cand_p - ref_p) / sigma_p
    dth = (cand_th - ref_th) / sigma_th
    d2 = dt * dt + dp * dp + dth * dth

    penalty = weight * (1.0 - math.exp(-0.5 * float(d2)))
    if track.struct_refs:
        penalty *= 0.35
    relief = 1.0 / (1.0 + 0.5 * max(0, int(track.misses)))
    return penalty * relief


def compute_instance_ref_spans(
    registry: InstanceRegistry,
    mask_lookup: Optional[Dict[str, np.ndarray]],
) -> Dict[str, float]:
    """Compute baseline spatial span per instance from seed mask area or keypoint RMS."""
    spans: Dict[str, float] = {}
    masks = mask_lookup or {}
    for instance in registry:
        mask = masks.get(instance.label)
        if mask is not None and np.any(mask):
            area = float(np.count_nonzero(mask))
            if area > 0.0:
                spans[instance.label] = math.sqrt(area)
                continue
        pts = [
            (float(kp.x), float(kp.y))
            for kp in instance.keypoints.values()
            if kp.visible and math.isfinite(kp.x) and math.isfinite(kp.y)
        ]
        if len(pts) >= 2:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            rms = math.sqrt(
                sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in pts) / len(pts)
            )
            if rms > 1e-3:
                spans[instance.label] = rms
    return spans


def prepare_multi_animal_instance_context(
    tracks: Mapping[str, KeypointTrack],
    previous_positions: Dict[str, Tuple[float, float]],
    active_masks: Dict[str, Optional[np.ndarray]],
    instance_ref_span: Mapping[str, float],
) -> Dict[str, Dict[str, object]]:
    """Build per-instance centroid, pose-offset, and mask-size deviation context."""
    tracks_by_inst: Dict[str, List[KeypointTrack]] = {}
    for trk in tracks.values():
        tracks_by_inst.setdefault(trk.instance_label, []).append(trk)

    context: Dict[str, Dict[str, object]] = {}
    for inst_label, inst_tracks in tracks_by_inst.items():
        reliable_tracks = [t for t in inst_tracks if t.misses == 0] or inst_tracks
        prev_pts = [
            previous_positions.get(t.key, t.last_position) for t in reliable_tracks
        ]
        prev_cx = sum(p[0] for p in prev_pts) / max(1, len(prev_pts))
        prev_cy = sum(p[1] for p in prev_pts) / max(1, len(prev_pts))

        pred_pts = [
            (
                previous_positions.get(t.key, t.last_position)[0] + t.velocity[0],
                previous_positions.get(t.key, t.last_position)[1] + t.velocity[1],
            )
            for t in reliable_tracks
        ]
        pred_cx = sum(p[0] for p in pred_pts) / max(1, len(pred_pts))
        pred_cy = sum(p[1] for p in pred_pts) / max(1, len(pred_pts))

        mask = active_masks.get(inst_label)
        target_centroid = (pred_cx, pred_cy)
        size_ratio_dev = 0.0
        has_mask = False
        if mask is not None and np.any(mask):
            ys, xs = np.nonzero(mask)
            target_centroid = (float(xs.mean()), float(ys.mean()))
            has_mask = True
            ref_span = instance_ref_span.get(inst_label, 0.0)
            if ref_span > 1e-3:
                cur_span = math.sqrt(float(xs.size))
                size_ratio_dev = abs(cur_span - ref_span) / ref_span

        offsets: Dict[str, Tuple[float, float]] = {}
        offsets_norm: Dict[str, float] = {}
        for trk in inst_tracks:
            px, py = previous_positions.get(trk.key, trk.last_position)
            dx = float(px - prev_cx)
            dy = float(py - prev_cy)
            offsets[trk.key] = (dx, dy)
            offsets_norm[trk.key] = math.hypot(dx, dy)

        context[inst_label] = {
            "target_centroid": target_centroid,
            "offsets": offsets,
            "offsets_norm": offsets_norm,
            "num_tracks": len(inst_tracks),
            "has_mask": has_mask,
            "size_ratio_dev": size_ratio_dev,
        }
    return context


def multi_animal_instance_penalty(
    track: KeypointTrack,
    candidate_xy: Tuple[float, float],
    instance_context: Dict[str, Dict[str, object]],
    runtime_config: object,
) -> float:
    """Penalize candidates deviating from their instance mask centroid and pose offset."""
    ctx = instance_context.get(track.instance_label)
    if not ctx:
        return 0.0
    scale_px = max(
        1.0,
        float(getattr(runtime_config, "tracking_instance_match_distance_px", 150.0)),
    )
    centroid_w = max(
        0.0, float(getattr(runtime_config, "tracking_centroid_weight", 0.0))
    )
    pose_w = max(0.0, float(getattr(runtime_config, "tracking_pose_weight", 0.0)))
    size_w = max(0.0, float(getattr(runtime_config, "tracking_size_weight", 0.0)))

    target_cx, target_cy = ctx["target_centroid"]  # type: ignore[misc]
    offsets: Dict[str, Tuple[float, float]] = ctx["offsets"]  # type: ignore[assignment]
    expected_dx, expected_dy = offsets.get(track.key, (0.0, 0.0))
    num_tracks = int(ctx.get("num_tracks", 1))  # type: ignore[arg-type]
    has_mask = bool(ctx.get("has_mask", False))

    cand_dx = float(candidate_xy[0] - target_cx)
    cand_dy = float(candidate_xy[1] - target_cy)
    centroid_excess = max(
        0.0, math.hypot(cand_dx, cand_dy) - math.hypot(expected_dx, expected_dy)
    )
    penalty = 0.1 * centroid_w * min(2.0, centroid_excess / scale_px)

    if has_mask or num_tracks >= 2:
        pose_err = math.hypot(cand_dx - expected_dx, cand_dy - expected_dy)
        penalty += 0.1 * pose_w * min(2.0, pose_err / scale_px)

    size_dev = float(ctx.get("size_ratio_dev", 0.0))  # type: ignore[arg-type]
    if size_dev > 0.0 and size_w > 0.0:
        penalty += 0.05 * size_w * min(2.0, size_dev)

    relief = 1.0 / (1.0 + 0.5 * max(0, int(track.misses)))
    return penalty * relief
