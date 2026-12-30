"""Geometric, structural, symmetry, connected-peak, and skeletal helpers for DINO tracking."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Set, Tuple

import numpy as np

from annolid.annotation.pose_schema import PoseSchema
from annolid.tracking.domain import InstanceRegistry

if TYPE_CHECKING:
    from annolid.tracking.dino_keypoint_types import (
        Candidate,
        FrameMotionEstimate,
        KeypointTrack,
        MotionPrior,
        PixelFlowEstimate,
        RefineRegion,
    )

__all__ = [
    "filter_candidates_by_tracking_constraints",
    "handle_rejected_track_update",
    "handle_track_miss_limits",
    "initialize_structural_refs",
    "initialize_symmetry_refs",
    "refine_assigned_keypoint",
    "refine_keypoint_xy",
    "refine_keypoint_xy_from_connected_peak",
    "resolve_track_motion_and_prior",
    "satisfies_tracking_constraints",
    "skeletal_stretch_ratio",
    "structural_penalty",
    "symmetry_penalty",
    "update_symmetry_midpoints",
]


def refine_keypoint_xy(
    *,
    center_rc: Tuple[int, int],
    fallback_xy: Tuple[float, float],
    candidate_cloud: List[Tuple[Tuple[int, int], Tuple[float, float], float, float]],
    radius: int,
    sigma: float,
    temperature: float,
) -> Tuple[float, float, float]:
    """Refine a keypoint coordinate via Gaussian-weighted softmax over local candidates."""
    radius = int(radius)
    if radius <= 0 or not candidate_cloud:
        return fallback_xy[0], fallback_xy[1], 0.0

    sigma = max(1e-4, float(sigma))
    temperature = max(1e-4, float(temperature))
    inv_sigma_sq = 1.0 / (sigma * sigma)

    selected: List[Tuple[int, int, Tuple[float, float], float]] = []
    for rc, xy, similarity, _score in candidate_cloud:
        dr = rc[0] - center_rc[0]
        dc = rc[1] - center_rc[1]
        if abs(dr) > radius or abs(dc) > radius:
            continue
        sim_val = float(similarity)
        px, py = float(xy[0]), float(xy[1])
        if not (math.isfinite(sim_val) and math.isfinite(px) and math.isfinite(py)):
            continue
        selected.append((dr, dc, (px, py), sim_val))
    if not selected:
        return fallback_xy[0], fallback_xy[1], 0.0

    max_similarity = max(item[3] for item in selected)
    total = 0.0
    sum_x = 0.0
    sum_y = 0.0
    max_weight = 0.0
    for dr, dc, xy, similarity in selected:
        dist_sq = float(dr * dr + dc * dc)
        spatial = math.exp(-0.5 * dist_sq * inv_sigma_sq)
        weight = math.exp(
            max(-700.0, (float(similarity) - float(max_similarity)) / temperature)
        )
        w = spatial * weight
        max_weight = max(max_weight, w)
        total += w
        sum_x += w * float(xy[0])
        sum_y += w * float(xy[1])
    if (
        not math.isfinite(total)
        or total <= 1e-12
        or not (math.isfinite(sum_x) and math.isfinite(sum_y))
    ):
        return fallback_xy[0], fallback_xy[1], 0.0
    confidence = float(np.clip(max_weight / total, 0.0, 1.0))
    return (sum_x / total, sum_y / total, confidence)


def refine_keypoint_xy_from_connected_peak(
    *,
    center_rc: Tuple[int, int],
    fallback_xy: Tuple[float, float],
    refine_region: Optional[RefineRegion],
    patch_centers_x: np.ndarray,
    patch_centers_y: np.ndarray,
    radius: int,
    drop: float,
    sigma: float,
    temperature: float,
) -> Tuple[float, float, float]:
    """Refine a keypoint coordinate over the 8-connected peak component around ``center_rc``."""
    radius = int(radius)
    if radius <= 0 or refine_region is None:
        return fallback_xy[0], fallback_xy[1], 0.0

    logits = refine_region.logits
    if logits.ndim != 2 or logits.size == 0:
        return fallback_xy[0], fallback_xy[1], 0.0

    local_r = int(center_rc[0] - refine_region.r_min)
    local_c = int(center_rc[1] - refine_region.c_min)
    if (
        local_r < 0
        or local_c < 0
        or local_r >= int(logits.shape[0])
        or local_c >= int(logits.shape[1])
    ):
        return fallback_xy[0], fallback_xy[1], 0.0

    valid_mask = (
        refine_region.valid_mask
        if refine_region.valid_mask is not None
        and refine_region.valid_mask.shape == logits.shape
        else None
    )
    if valid_mask is not None and not bool(valid_mask[local_r, local_c]):
        return fallback_xy[0], fallback_xy[1], 0.0

    r_start = max(0, local_r - radius)
    r_end = min(int(logits.shape[0]) - 1, local_r + radius)
    c_start = max(0, local_c - radius)
    c_end = min(int(logits.shape[1]) - 1, local_c + radius)
    center_score = float(logits[local_r, local_c])
    if not math.isfinite(center_score):
        return fallback_xy[0], fallback_xy[1], 0.0
    threshold = center_score - float(max(0.0, drop))

    stack = [(local_r, local_c)]
    visited: Set[Tuple[int, int]] = set()
    component: List[Tuple[int, int, float]] = []
    while stack:
        r_idx, c_idx = stack.pop()
        key = (r_idx, c_idx)
        if key in visited:
            continue
        visited.add(key)
        if r_idx < r_start or r_idx > r_end or c_idx < c_start or c_idx > c_end:
            continue
        if valid_mask is not None and not bool(valid_mask[r_idx, c_idx]):
            continue
        score = float(logits[r_idx, c_idx])
        if not math.isfinite(score) or score < threshold:
            continue
        component.append((r_idx, c_idx, score))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                stack.append((r_idx + dr, c_idx + dc))

    if len(component) <= 1:
        return fallback_xy[0], fallback_xy[1], 0.0

    max_similarity = max(item[2] for item in component)
    temperature = max(1e-4, float(temperature))
    sigma = max(0.5, float(sigma))
    inv_sigma_sq = 1.0 / (sigma * sigma)
    total = 0.0
    sum_x = 0.0
    sum_y = 0.0
    max_weight = 0.0
    for r_idx, c_idx, similarity in component:
        global_r = int(refine_region.r_min + r_idx)
        global_c = int(refine_region.c_min + c_idx)
        if (
            global_r < 0
            or global_c < 0
            or global_r >= len(patch_centers_y)
            or global_c >= len(patch_centers_x)
        ):
            continue
        dr = float(r_idx - local_r)
        dc = float(c_idx - local_c)
        spatial = math.exp(-0.5 * (dr * dr + dc * dc) * inv_sigma_sq)
        sim_w = math.exp(
            max(-700.0, (float(similarity) - float(max_similarity)) / temperature)
        )
        weight = spatial * sim_w
        max_weight = max(max_weight, weight)
        total += weight
        sum_x += weight * float(patch_centers_x[global_c])
        sum_y += weight * float(patch_centers_y[global_r])
    if (
        not math.isfinite(total)
        or total <= 1e-12
        or not (math.isfinite(sum_x) and math.isfinite(sum_y))
    ):
        return fallback_xy[0], fallback_xy[1], 0.0

    confidence = float(np.clip(max_weight / total, 0.0, 1.0))
    return (sum_x / total, sum_y / total, confidence)


def initialize_structural_refs(
    registry: InstanceRegistry,
    tracks: Mapping[str, KeypointTrack],
    *,
    max_neighbors: int = 4,
) -> None:
    """Populate each track's nearest intra-instance reference distances."""
    for instance in registry:
        keypoints = {kp.key: kp for kp in instance.keypoints.values()}
        for key, kp in keypoints.items():
            track = tracks.get(key)
            if track is None:
                continue
            ranked: List[Tuple[int, float, str]] = []
            for other_key, other in keypoints.items():
                if other_key == key:
                    continue
                dist = math.hypot(other.x - kp.x, other.y - kp.y)
                if dist > 1e-6:
                    occ_rank = 0 if bool(getattr(other, "visible", True)) else 1
                    ranked.append((occ_rank, dist, other_key))
            ranked.sort(key=lambda item: (item[0], item[1]))
            track.struct_refs = {
                other_key: dist for _occ, dist, other_key in ranked[:max_neighbors]
            }


def initialize_symmetry_refs(
    registry: InstanceRegistry,
    tracks: Mapping[str, KeypointTrack],
    runtime_config: object,
) -> None:
    """Bind left/right symmetry partner metadata across tracks per instance."""
    pairs = getattr(runtime_config, "symmetry_pairs", ()) or ()
    symmetry_penalty_val = float(
        getattr(runtime_config, "symmetry_penalty", 0.0) or 0.0
    )
    if not pairs and symmetry_penalty_val <= 0.0:
        return
    lower_pairs = {
        (str(left).strip().lower(), str(right).strip().lower())
        for left, right in pairs
        if str(left).strip() and str(right).strip()
    }
    allow_inferred_lr = bool(
        (not lower_pairs and symmetry_penalty_val > 0.0)
        or ("left", "right") in lower_pairs
        or ("right", "left") in lower_pairs
        or ("l", "r") in lower_pairs
        or ("r", "l") in lower_pairs
    )

    def _bind_pair(left_track: KeypointTrack, right_track: KeypointTrack) -> None:
        if (
            left_track.key == right_track.key
            or left_track.symmetry_partner is not None
            or right_track.symmetry_partner is not None
        ):
            return
        left_pos = left_track.last_position
        right_pos = right_track.last_position
        axis = (
            left_pos[0] - right_pos[0],
            left_pos[1] - right_pos[1],
        )
        norm = math.hypot(axis[0], axis[1])
        if norm <= 1e-6:
            return
        axis_unit = (axis[0] / norm, axis[1] / norm)
        midpoint = (
            (left_pos[0] + right_pos[0]) / 2.0,
            (left_pos[1] + right_pos[1]) / 2.0,
        )
        left_track.symmetry_axis = axis_unit
        left_track.symmetry_midpoint = midpoint
        left_track.symmetry_sign = 1.0
        left_track.symmetry_partner = right_track.key
        right_track.symmetry_axis = axis_unit
        right_track.symmetry_midpoint = midpoint
        right_track.symmetry_sign = -1.0
        right_track.symmetry_partner = left_track.key

    for instance in registry:
        label_to_track: Dict[str, KeypointTrack] = {}
        lower_to_track: Dict[str, KeypointTrack] = {}
        for kp in instance.keypoints.values():
            track = tracks.get(kp.key)
            if track:
                label_to_track[kp.label] = track
                lower_to_track.setdefault(kp.label.lower(), track)

        for left_label, right_label in pairs:
            left_track = label_to_track.get(left_label) or lower_to_track.get(
                str(left_label).strip().lower()
            )
            right_track = label_to_track.get(right_label) or lower_to_track.get(
                str(right_label).strip().lower()
            )
            if not left_track or not right_track:
                continue
            _bind_pair(left_track, right_track)

        if allow_inferred_lr and len(label_to_track) >= 2:
            unpaired_labels = [
                lbl
                for lbl, trk in label_to_track.items()
                if trk.symmetry_partner is None
            ]
            for left_label, right_label in PoseSchema.infer_symmetry_pairs(
                unpaired_labels
            ):
                left_track = label_to_track.get(left_label)
                right_track = label_to_track.get(right_label)
                if left_track and right_track:
                    _bind_pair(left_track, right_track)


def structural_penalty(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    candidate_xy: Tuple[float, float],
    previous_positions: Dict[str, Tuple[float, float]],
    *,
    weight: float,
    is_fresh_start: bool,
) -> float:
    """Penalize candidates that stretch or compress intra-instance neighbor distances."""
    weight = float(max(0.0, weight))
    if weight <= 0.0 or not track.struct_refs:
        return 0.0
    if is_fresh_start:
        return 0.0

    total = 0.0
    count = 0
    for other_key, ref_distance in track.struct_refs.items():
        other_track = tracks.get(other_key)
        if other_track is not None and (
            other_track.misses > 0 or other_track.seeded_occluded
        ):
            continue
        other_pos = previous_positions.get(other_key)
        if other_pos is None or ref_distance <= 1e-6:
            continue
        current_distance = math.hypot(
            candidate_xy[0] - other_pos[0],
            candidate_xy[1] - other_pos[1],
        )
        ratio = abs(current_distance - ref_distance) / ref_distance
        total += ratio
        count += 1
    if count == 0:
        return 0.0
    return weight * (total / count)


def symmetry_penalty(
    track: KeypointTrack,
    candidate_xy: Tuple[float, float],
    *,
    penalty: float,
    is_fresh_start: bool,
) -> float:
    """Penalize left/right keypoints that cross their symmetry axis midpoint."""
    penalty = float(max(0.0, penalty))
    if penalty <= 0.0:
        return 0.0
    if track.misses > 0:
        return 0.0
    if is_fresh_start:
        return 0.0

    axis = track.symmetry_axis
    midpoint = track.symmetry_midpoint
    if axis is None or midpoint is None:
        return 0.0
    vec = (
        candidate_xy[0] - midpoint[0],
        candidate_xy[1] - midpoint[1],
    )
    magnitude = math.hypot(vec[0], vec[1])
    if magnitude <= 1e-6:
        return 0.0
    dot = vec[0] * axis[0] + vec[1] * axis[1]
    if abs(dot) < 1e-6:
        return penalty * 0.5
    sign = 1.0 if dot >= 0 else -1.0
    if sign == track.symmetry_sign:
        return 0.0
    perp = vec[0] * (-axis[1]) + vec[1] * axis[0]
    severity = min(1.0, abs(perp) / (magnitude + 1e-6))
    return penalty * (1.0 + 0.5 * severity)


def update_symmetry_midpoints(
    tracks: Mapping[str, KeypointTrack],
    runtime_config: object,
) -> None:
    """Refresh symmetry axes and midpoints for visible paired tracks."""
    pairs = getattr(runtime_config, "symmetry_pairs", ())
    symmetry_penalty_val = float(
        getattr(runtime_config, "symmetry_penalty", 0.0) or 0.0
    )
    if not pairs and symmetry_penalty_val <= 0.0:
        return
    processed: Set[str] = set()
    for track in tracks.values():
        partner_key = track.symmetry_partner
        if not partner_key or track.key in processed:
            continue
        partner = tracks.get(partner_key)
        processed.add(track.key)
        processed.add(partner_key)
        if partner is None:
            continue
        if track.misses > 0 or partner.misses > 0:
            continue
        axis = (
            track.last_position[0] - partner.last_position[0],
            track.last_position[1] - partner.last_position[1],
        )
        norm = math.hypot(axis[0], axis[1])
        if norm <= 1e-6:
            continue
        axis_unit = (axis[0] / norm, axis[1] / norm)
        prev_axis = track.symmetry_axis
        if (
            prev_axis
            and (axis_unit[0] * prev_axis[0] + axis_unit[1] * prev_axis[1]) < 0
        ):
            axis_unit = (-axis_unit[0], -axis_unit[1])
        midpoint = (
            (track.last_position[0] + partner.last_position[0]) / 2.0,
            (track.last_position[1] + partner.last_position[1]) / 2.0,
        )
        track.symmetry_axis = axis_unit
        track.symmetry_midpoint = midpoint
        partner.symmetry_axis = axis_unit
        partner.symmetry_midpoint = midpoint


def skeletal_stretch_ratio(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    candidate_xy: Tuple[float, float],
    previous_positions: Dict[str, Tuple[float, float]],
) -> Optional[float]:
    """Compute mean relative limb-length deviation against visible neighbors."""
    if not track.struct_refs:
        return None
    total = 0.0
    count = 0
    for other_key, ref_distance in track.struct_refs.items():
        if ref_distance <= 1e-6:
            continue
        other_track = tracks.get(other_key)
        if other_track is not None and (
            other_track.misses > 0 or other_track.seeded_occluded
        ):
            continue
        other_pos = previous_positions.get(other_key)
        if other_pos is None:
            continue
        current_distance = math.hypot(
            candidate_xy[0] - other_pos[0],
            candidate_xy[1] - other_pos[1],
        )
        total += abs(current_distance - ref_distance) / ref_distance
        count += 1
    if count == 0:
        return None
    return total / count


def filter_candidates_by_tracking_constraints(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    candidates: List[Candidate],
    previous_positions: Dict[str, Tuple[float, float]],
    runtime_config: object,
    *,
    skeletal_stretch_fn: Optional[
        Callable[
            [KeypointTrack, Tuple[float, float], Dict[str, Tuple[float, float]]],
            Optional[float],
        ]
    ] = None,
) -> List[Candidate]:
    """Filter candidate list by max velocity and skeletal limb stretch bounds."""
    max_vel = max(
        1.0,
        float(getattr(runtime_config, "tracking_constraint_max_velocity_px", 200.0)),
    )
    allowed_step = max_vel * max(1, int(track.misses) + 1)
    enforce_skel = bool(
        getattr(runtime_config, "tracking_enforce_skeletal_constraints", True)
    ) and bool(track.struct_refs)
    max_rel_dev = 0.25 * max(
        1.0,
        float(getattr(runtime_config, "tracking_constraint_limb_std_multiplier", 3.0)),
    )

    valid: List[Candidate] = []
    last_x, last_y = track.last_position
    for cand in candidates:
        step = math.hypot(cand.xy[0] - last_x, cand.xy[1] - last_y)
        if step > allowed_step:
            continue
        if enforce_skel:
            stretch = (
                skeletal_stretch_fn(track, cand.xy, previous_positions)
                if skeletal_stretch_fn is not None
                else skeletal_stretch_ratio(track, tracks, cand.xy, previous_positions)
            )
            if stretch is not None and stretch > max_rel_dev:
                continue
        valid.append(cand)
    return valid if valid else candidates


def satisfies_tracking_constraints(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    *,
    candidate_xy: Tuple[float, float],
    previous_positions: Dict[str, Tuple[float, float]],
    instance_context: Dict[str, Dict[str, object]],
    runtime_config: object,
    skeletal_stretch_fn: Optional[
        Callable[
            [KeypointTrack, Tuple[float, float], Dict[str, Tuple[float, float]]],
            Optional[float],
        ]
    ] = None,
) -> bool:
    """Validate final candidate position against velocity, instance, and skeletal bounds."""
    max_vel = max(
        1.0,
        float(getattr(runtime_config, "tracking_constraint_max_velocity_px", 200.0)),
    )
    allowed_step = max_vel * max(1, int(track.misses) + 1)
    step_dist = math.hypot(
        candidate_xy[0] - track.last_position[0],
        candidate_xy[1] - track.last_position[1],
    )
    if step_dist > allowed_step:
        return False

    ctx = instance_context.get(track.instance_label)
    if ctx and (bool(ctx.get("has_mask")) or int(ctx.get("num_tracks", 1)) >= 2):  # type: ignore[arg-type]
        target_cx, target_cy = ctx["target_centroid"]  # type: ignore[misc]
        offsets_norm: Dict[str, float] = ctx["offsets_norm"]  # type: ignore[assignment]
        match_dist = max(
            1.0,
            float(
                getattr(
                    runtime_config,
                    "tracking_instance_match_distance_px",
                    150.0,
                )
            ),
        )
        allowed_inst = max(match_dist, offsets_norm.get(track.key, 0.0) * 1.5) * (
            1.0 + 0.25 * max(0, int(track.misses))
        )
        if (
            math.hypot(candidate_xy[0] - target_cx, candidate_xy[1] - target_cy)
            > allowed_inst
        ):
            return False

    if bool(
        getattr(runtime_config, "tracking_enforce_skeletal_constraints", True)
    ) and bool(track.struct_refs):
        max_rel_dev = 0.25 * max(
            1.0,
            float(
                getattr(
                    runtime_config,
                    "tracking_constraint_limb_std_multiplier",
                    3.0,
                )
            ),
        )
        stretch = (
            skeletal_stretch_fn(track, candidate_xy, previous_positions)
            if skeletal_stretch_fn is not None
            else skeletal_stretch_ratio(track, tracks, candidate_xy, previous_positions)
        )
        if stretch is not None and stretch > max_rel_dev:
            return False

    return True


def handle_track_miss_limits(
    track: KeypointTrack,
    *,
    max_misses: int,
    tracking_enabled: bool,
    runtime_config: object,
) -> None:
    """Zero stale velocity and restore reference descriptor on prolonged track misses."""
    if track.misses > max_misses:
        track.velocity = (0.0, 0.0)
    if tracking_enabled:
        dropout_timeout = max(
            1,
            int(
                getattr(
                    runtime_config,
                    "tracking_instance_dropout_timeout_frames",
                    30,
                )
            ),
        )
        if track.misses >= dropout_timeout:
            track.velocity = (0.0, 0.0)
            track.descriptor = track.reference_descriptor.detach().clone()


def resolve_track_motion_and_prior(
    *,
    track: KeypointTrack,
    base_x: float,
    base_y: float,
    mask_pixels: Optional[np.ndarray],
    collapsed_masks: Set[str],
    previous_positions: Dict[str, Tuple[float, float]],
    prev_gray: Optional[np.ndarray],
    frame_gray: np.ndarray,
    dense_flow_provider: Callable[[], Optional[np.ndarray]],
    batched_lk_by_track: Optional[Dict[str, Optional[PixelFlowEstimate]]],
    scale_x: float,
    scale_y: float,
    grid_hw: Tuple[int, int],
    predict_constellation_fn: Callable[
        [KeypointTrack, Dict[str, Tuple[float, float]]], Optional[Tuple[float, float]]
    ],
    estimate_frame_motion_fn: Callable[..., FrameMotionEstimate],
    snap_point_to_mask_fn: Callable[..., Tuple[float, float, bool]],
    pixel_to_patch_fn: Callable[
        [float, float, float, float, Tuple[int, int]], Tuple[int, int]
    ],
    prepare_motion_prior_fn: Callable[..., MotionPrior],
) -> Tuple[float, float, Optional[PixelFlowEstimate], MotionPrior]:
    """Resolve predicted position, gated LK flow, and search-window MotionPrior for a track."""
    constellation_pred = (
        predict_constellation_fn(track, previous_positions)
        if (track.seeded_occluded or track.misses >= 2)
        else None
    )
    if constellation_pred is not None:
        predicted_x, predicted_y = constellation_pred
        base_x, base_y = constellation_pred
        flow_vec: Optional[Tuple[float, float]] = (
            float(predicted_x - track.last_position[0]),
            float(predicted_y - track.last_position[1]),
        )
        pflow: Optional[PixelFlowEstimate] = None
    else:
        motion_kwargs: Dict[str, object] = {
            "prev_gray": prev_gray,
            "frame_gray": frame_gray,
            "dense_flow": None,
            "dense_flow_provider": dense_flow_provider,
        }
        if batched_lk_by_track is not None:
            motion_kwargs["precomputed_pixel_flow"] = (
                True,
                batched_lk_by_track.get(track.key),
            )
        motion = estimate_frame_motion_fn(track, **motion_kwargs)
        pflow = motion.pixel_flow
        predicted_x, predicted_y = motion.predicted_xy
        flow_vec = motion.flow_vec
        if (
            pflow is not None
            and mask_pixels is not None
            and mask_pixels.size > 0
            and bool(np.any(mask_pixels))
            and track.instance_label not in collapsed_masks
        ):
            _, _, flow_near_mask = snap_point_to_mask_fn(
                pflow.xy[0], pflow.xy[1], mask_pixels, search_radius=2
            )
            if not flow_near_mask:
                pflow = None
                alt_const = predict_constellation_fn(track, previous_positions)
                if alt_const is not None:
                    predicted_x, predicted_y = alt_const
                    flow_vec = (
                        float(predicted_x - track.last_position[0]),
                        float(predicted_y - track.last_position[1]),
                    )
                else:
                    predicted_x = float(track.last_position[0] + track.velocity[0])
                    predicted_y = float(track.last_position[1] + track.velocity[1])
                    flow_vec = None

    predicted_r, predicted_c = pixel_to_patch_fn(
        predicted_x,
        predicted_y,
        scale_x,
        scale_y,
        grid_hw,
    )
    prior = prepare_motion_prior_fn(
        track,
        base_xy=(base_x, base_y),
        predicted_xy=(predicted_x, predicted_y),
        predicted_rc=(predicted_r, predicted_c),
        flow_vec=flow_vec,
        scale_x=scale_x,
        scale_y=scale_y,
    )
    return float(base_x), float(base_y), pflow, prior


def refine_assigned_keypoint(
    *,
    track: KeypointTrack,
    assignment: Candidate,
    quality: float,
    keypoint_refine_radius: int,
    use_cluster_refine: bool,
    use_pixel_region: bool,
    refine_region: Optional[RefineRegion],
    patch_centers_x: np.ndarray,
    patch_centers_y: np.ndarray,
    pixel_flow: Optional[PixelFlowEstimate],
    assignment_prior: Optional[MotionPrior],
    frame_gray: np.ndarray,
    instance_angle_rad: Optional[float],
    refine_from_region_fn: Callable[..., Tuple[float, float, float]],
    refine_from_connected_peak_fn: Callable[..., Tuple[float, float, float]],
    apply_pixel_flow_fn: Callable[..., Tuple[float, float, float]],
    apply_pixel_template_fn: Callable[..., Tuple[float, float, float]],
) -> Tuple[float, float, float]:
    """Run Gaussian, connected-peak, optical-flow, and template sub-pixel refinements."""
    x, y = assignment.xy
    refine_confidence = 0.0
    cluster_refine_confidence = 0.0
    if keypoint_refine_radius > 0:
        x, y, refine_confidence = refine_from_region_fn(
            center_rc=assignment.rc,
            fallback_xy=(x, y),
            refine_region=refine_region,
            patch_centers_x=patch_centers_x,
            patch_centers_y=patch_centers_y,
        )
    if use_cluster_refine:
        refined_x, refined_y, cluster_refine_confidence = refine_from_connected_peak_fn(
            center_rc=assignment.rc,
            fallback_xy=(x, y),
            refine_region=refine_region,
            patch_centers_x=patch_centers_x,
            patch_centers_y=patch_centers_y,
        )
        if keypoint_refine_radius > 0 and refine_confidence > 0.0:
            x = 0.65 * float(x) + 0.35 * float(refined_x)
            y = 0.65 * float(y) + 0.35 * float(refined_y)
        else:
            x, y = refined_x, refined_y

    pixel_refine_confidence = 0.0
    if pixel_flow is not None:
        x, y, pixel_refine_confidence = apply_pixel_flow_fn(
            dino_xy=(x, y),
            flow_estimate=pixel_flow,
            patch_px=(
                assignment_prior.radius_px if assignment_prior is not None else 0.0
            ),
            similarity=float(quality),
        )
    if use_pixel_region and track.pixel_template is not None:
        tpl_x, tpl_y, tpl_conf = apply_pixel_template_fn(
            frame_gray=frame_gray,
            template=track.pixel_template,
            current_xy=(x, y),
            track=track,
            instance_angle_rad=instance_angle_rad,
        )
        x, y = tpl_x, tpl_y
        pixel_refine_confidence = max(float(pixel_refine_confidence), float(tpl_conf))

    aux_conf = max(
        float(refine_confidence),
        float(cluster_refine_confidence),
        float(pixel_refine_confidence),
    )
    return float(x), float(y), float(aux_conf)


def handle_rejected_track_update(
    *,
    track: KeypointTrack,
    body_prior_rejected: bool,
    current_visible_positions: Dict[str, Tuple[float, float]],
    mask_pixels: Optional[np.ndarray],
    other_excl: Optional[np.ndarray],
    tracking_enabled: bool,
    predict_constellation_fn: Callable[
        [KeypointTrack, Dict[str, Tuple[float, float]]], Optional[Tuple[float, float]]
    ],
    point_in_mask_fn: Callable[[float, float, Optional[np.ndarray]], bool],
    snap_point_to_mask_fn: Callable[..., Tuple[float, float, bool]],
    handle_miss_limits_fn: Callable[..., None],
    pixel_to_patch_fn: Optional[
        Callable[[float, float, float, float, Tuple[int, int]], Tuple[int, int]]
    ] = None,
    scale_x: Optional[float] = None,
    scale_y: Optional[float] = None,
    grid_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[float, float, bool, float]:
    """Resolve fallback coordinates, visibility, and quality when a candidate is rejected."""
    if body_prior_rejected:
        const_xy = predict_constellation_fn(track, current_visible_positions)
        chosen_xy: Optional[Tuple[float, float]] = None
        if const_xy is not None and not point_in_mask_fn(
            const_xy[0], const_xy[1], other_excl
        ):
            if mask_pixels is None or not np.any(mask_pixels):
                chosen_xy = const_xy
            else:
                sx, sy, snapped_ok = snap_point_to_mask_fn(
                    const_xy[0],
                    const_xy[1],
                    mask_pixels,
                    search_radius=6,
                )
                if snapped_ok and not point_in_mask_fn(sx, sy, other_excl):
                    chosen_xy = (float(sx), float(sy))
        if chosen_xy is not None:
            x, y = chosen_xy
        else:
            x, y = track.last_position
        return float(x), float(y), True, float(track.quality)

    track.misses += 1
    const_xy = predict_constellation_fn(track, current_visible_positions)
    if const_xy is not None and (track.seeded_occluded or track.misses >= 1):
        x, y = const_xy
        track.last_position = (float(x), float(y))
        if (
            pixel_to_patch_fn is not None
            and scale_x is not None
            and scale_y is not None
            and grid_hw is not None
        ):
            track.patch_rc = pixel_to_patch_fn(
                float(x), float(y), scale_x, scale_y, grid_hw
            )
    else:
        x, y = track.last_position
    handle_miss_limits_fn(track, tracking_enabled=tracking_enabled)
    return float(x), float(y), False, 0.0
