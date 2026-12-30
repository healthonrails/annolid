"""Optical flow, constellation displacement, and motion-prior helpers for DINO keypoint tracking."""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import cv2
import numpy as np

from annolid.tracking.dino_keypoint_types import (
    Candidate,
    FrameMotionEstimate,
    KeypointTrack,
    MotionPrior,
    PixelFlowEstimate,
    PixelRefineOptions,
)

if TYPE_CHECKING:
    from annolid.tracking.gaussian_region import GaussianPixelTemplate

__all__ = [
    "apply_pixel_flow_refinement",
    "apply_pixel_region_template_refinement",
    "compute_dense_optical_flow",
    "compute_procrustes_angle",
    "estimate_frame_motion",
    "estimate_instance_constellation_rotations",
    "intra_instance_crowding_penalty",
    "motion_prior_penalty",
    "predict_constellation_xy",
    "prepare_motion_prior",
    "procrustes_rotation_for_instance",
    "should_accept_jump",
    "track_pixel_flow",
    "track_pixel_flow_batch",
]


def compute_dense_optical_flow(
    prev_gray: Optional[np.ndarray],
    frame_gray: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Compute Farneback dense optical flow between two matching grayscale frames."""
    if (
        prev_gray is None
        or frame_gray is None
        or prev_gray.ndim != 2
        or frame_gray.ndim != 2
        or prev_gray.size == 0
        or prev_gray.shape != frame_gray.shape
    ):
        return None
    from annolid.motion.optical_flow import compute_optical_flow_field

    return compute_optical_flow_field(
        prev_gray,
        frame_gray,
        prefer_cuda=False,
        use_umat=False,
        farneback_pyr_scale=0.5,
        farneback_levels=3,
        farneback_winsize=15,
        farneback_iterations=3,
        farneback_poly_n=5,
        farneback_poly_sigma=1.2,
    )


def _run_lk_pixel_flow(
    prev_gray: Optional[np.ndarray],
    frame_gray: Optional[np.ndarray],
    points_xy: Sequence[Tuple[float, float]],
    options: PixelRefineOptions,
) -> List[Optional[PixelFlowEstimate]]:
    """Run Lucas-Kanade optical flow over one or more `(x, y)` points with gating."""
    results: List[Optional[PixelFlowEstimate]] = [None] * len(points_xy)
    if (
        not options.enabled
        or prev_gray is None
        or frame_gray is None
        or prev_gray.ndim != 2
        or frame_gray.ndim != 2
        or prev_gray.size == 0
        or prev_gray.shape != frame_gray.shape
        or not points_xy
    ):
        return results

    height, width = frame_gray.shape[:2]
    valid_entries: List[Tuple[int, float, float]] = []
    for idx, (raw_x, raw_y) in enumerate(points_xy):
        x, y = float(raw_x), float(raw_y)
        if (
            math.isfinite(x)
            and math.isfinite(y)
            and 0.0 <= x < width
            and 0.0 <= y < height
        ):
            valid_entries.append((idx, x, y))
    if not valid_entries:
        return results

    win = max(3, int(options.window))
    prev_pts = np.array([[[x, y]] for _, x, y in valid_entries], dtype=np.float32)
    next_pts, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        frame_gray,
        prev_pts,
        None,
        winSize=(win, win),
        maxLevel=2,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            20,
            0.03,
        ),
    )
    if next_pts is None or status is None:
        return results

    next_xy = next_pts.reshape(-1, 2)
    status_flat = status.reshape(-1)
    err_flat = err.reshape(-1) if err is not None else None
    for out_pos, (orig_idx, x, y) in enumerate(valid_entries):
        if int(status_flat[out_pos]) != 1:
            continue
        nx = float(next_xy[out_pos, 0])
        ny = float(next_xy[out_pos, 1])
        if not (math.isfinite(nx) and math.isfinite(ny)):
            continue
        if not (0.0 <= nx < width and 0.0 <= ny < height):
            continue
        jump = math.hypot(nx - x, ny - y)
        if options.max_jump_px > 0.0 and jump > options.max_jump_px:
            continue
        error = 0.0
        if err_flat is not None:
            error = float(err_flat[out_pos])
            if not math.isfinite(error):
                continue
            if options.max_error > 0.0 and error > options.max_error:
                continue
        results[orig_idx] = PixelFlowEstimate(xy=(nx, ny), error=error)
    return results


def track_pixel_flow_batch(
    prev_gray: Optional[np.ndarray],
    frame_gray: Optional[np.ndarray],
    tracks: Sequence[KeypointTrack],
    options: PixelRefineOptions,
) -> Dict[str, Optional[PixelFlowEstimate]]:
    """Run batched Lucas-Kanade optical flow across all active keypoint tracks."""
    estimates = _run_lk_pixel_flow(
        prev_gray,
        frame_gray,
        [(float(t.last_position[0]), float(t.last_position[1])) for t in tracks],
        options,
    )
    return {trk.key: est for trk, est in zip(tracks, estimates)}


def track_pixel_flow(
    prev_gray: Optional[np.ndarray],
    frame_gray: Optional[np.ndarray],
    xy: Tuple[float, float],
    options: PixelRefineOptions,
) -> Optional[PixelFlowEstimate]:
    """Run single-point Lucas-Kanade optical flow from ``prev_gray`` to ``frame_gray``."""
    return _run_lk_pixel_flow(prev_gray, frame_gray, [xy], options)[0]


def estimate_frame_motion(
    track: KeypointTrack,
    *,
    prev_gray: Optional[np.ndarray],
    frame_gray: np.ndarray,
    pixel_flow_fn: Callable[
        [Optional[np.ndarray], np.ndarray, Tuple[float, float]],
        Optional[PixelFlowEstimate],
    ],
    dense_flow: Optional[np.ndarray] = None,
    dense_flow_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
    precomputed_pixel_flow: Optional[Tuple[bool, Optional[PixelFlowEstimate]]] = None,
) -> FrameMotionEstimate:
    """Estimate current point without double-counting LK, dense flow, and velocity."""
    last_x, last_y = (float(value) for value in track.last_position)
    if not (math.isfinite(last_x) and math.isfinite(last_y)):
        return FrameMotionEstimate(
            predicted_xy=(0.0, 0.0),
            flow_vec=None,
            pixel_flow=None,
        )
    if precomputed_pixel_flow is not None and precomputed_pixel_flow[0]:
        pixel_flow = precomputed_pixel_flow[1]
    else:
        pixel_flow = pixel_flow_fn(
            prev_gray,
            frame_gray,
            (last_x, last_y),
        )
    if pixel_flow is not None:
        px, py = float(pixel_flow.xy[0]), float(pixel_flow.xy[1])
        if math.isfinite(px) and math.isfinite(py):
            flow_vec = (px - last_x, py - last_y)
            return FrameMotionEstimate(
                predicted_xy=(px, py),
                flow_vec=flow_vec,
                pixel_flow=pixel_flow,
            )

    if dense_flow is None and dense_flow_provider is not None:
        dense_flow = dense_flow_provider()
    if dense_flow is not None and dense_flow.ndim >= 3 and dense_flow.shape[2] >= 2:
        height, width = dense_flow.shape[:2]
        sample_x = math.floor(last_x)
        sample_y = math.floor(last_y)
        if 0 <= sample_x < width and 0 <= sample_y < height:
            flow_dx = float(dense_flow[sample_y, sample_x, 0])
            flow_dy = float(dense_flow[sample_y, sample_x, 1])
            if math.isfinite(flow_dx) and math.isfinite(flow_dy):
                return FrameMotionEstimate(
                    predicted_xy=(last_x + flow_dx, last_y + flow_dy),
                    flow_vec=(flow_dx, flow_dy),
                    pixel_flow=None,
                )

    raw_vx, raw_vy = (float(value) for value in track.velocity)
    velocity_dx = raw_vx if math.isfinite(raw_vx) else 0.0
    velocity_dy = raw_vy if math.isfinite(raw_vy) else 0.0
    return FrameMotionEstimate(
        predicted_xy=(last_x + velocity_dx, last_y + velocity_dy),
        flow_vec=None,
        pixel_flow=None,
    )


def apply_pixel_flow_refinement(
    *,
    dino_xy: Tuple[float, float],
    flow_estimate: PixelFlowEstimate,
    patch_px: float,
    similarity: float,
    options: PixelRefineOptions,
) -> Tuple[float, float, float]:
    """Blend DINO patch match with LK pixel flow inside a gated neighborhood."""
    weight_raw = float(options.weight)
    weight = float(np.clip(weight_raw, 0.0, 1.0)) if math.isfinite(weight_raw) else 0.0
    dino_x, dino_y = float(dino_xy[0]), float(dino_xy[1])
    if weight <= 0.0 or not (math.isfinite(dino_x) and math.isfinite(dino_y)):
        return dino_x, dino_y, 0.0

    flow_x, flow_y = float(flow_estimate.xy[0]), float(flow_estimate.xy[1])
    if not (math.isfinite(flow_x) and math.isfinite(flow_y)):
        return dino_x, dino_y, 0.0
    dist = math.hypot(flow_x - dino_x, flow_y - dino_y)
    eff_patch_px = float(patch_px) if math.isfinite(float(patch_px)) else 0.0
    gate = max(3.0, eff_patch_px * 1.5)
    if dist > gate:
        return dino_x, dino_y, 0.0

    sim_val = float(similarity) if math.isfinite(float(similarity)) else 0.0
    similarity_conf = float(np.clip((sim_val + 1.0) * 0.5, 0.0, 1.0))
    error_conf = options.error_confidence(flow_estimate.error)
    confidence = max(0.0, min(1.0, 0.5 * (similarity_conf + error_conf)))
    alpha = weight * confidence
    refined_x = (1.0 - alpha) * dino_x + alpha * flow_x
    refined_y = (1.0 - alpha) * dino_y + alpha * flow_y
    return float(refined_x), float(refined_y), float(confidence)


def compute_procrustes_angle(
    pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> Optional[float]:
    """Compute 2D rigid constellation rotation ``angle_rad`` from seed -> current."""
    finite_pairs = [
        ((float(s[0]), float(s[1])), (float(c[0]), float(c[1])))
        for s, c in pairs
        if math.isfinite(float(s[0]))
        and math.isfinite(float(s[1]))
        and math.isfinite(float(c[0]))
        and math.isfinite(float(c[1]))
    ]
    if len(finite_pairs) < 2:
        return None
    s_pts = np.asarray([p[0] for p in finite_pairs], dtype=np.float64)
    c_pts = np.asarray([p[1] for p in finite_pairs], dtype=np.float64)
    u = s_pts - s_pts.mean(axis=0, keepdims=True)
    v = c_pts - c_pts.mean(axis=0, keepdims=True)
    if float(np.sum(u * u)) < 4.0 or float(np.sum(v * v)) < 4.0:
        return None
    cross = float(np.sum(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]))
    dot = float(np.sum(u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]))
    if not (math.isfinite(cross) and math.isfinite(dot)):
        return None
    if abs(cross) < 1e-9 and abs(dot) < 1e-9:
        return None
    return float(math.atan2(cross, dot))


def procrustes_rotation_for_instance(
    tracks: Mapping[str, KeypointTrack],
    instance_label: str,
) -> Optional[float]:
    """Estimate current rigid rotation for one instance from visible tracks."""
    pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for trk in tracks.values():
        if (
            trk.instance_label == instance_label
            and trk.seed_position is not None
            and trk.misses == 0
        ):
            pairs.append((trk.seed_position, trk.last_position))
    return compute_procrustes_angle(pairs)


def estimate_instance_constellation_rotations(
    tracks: Mapping[str, KeypointTrack],
    assignments: Dict[str, Candidate],
    min_similarity: float,
) -> Dict[str, float]:
    """Estimate per-instance 2D body rotation relative to seed constellation."""
    by_instance: Dict[str, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
    for trk in tracks.values():
        if trk.seed_position is None:
            continue
        cand = assignments.get(trk.key)
        if cand is not None and float(cand.similarity) >= float(min_similarity):
            cur_xy = cand.xy
        elif trk.misses == 0:
            cur_xy = trk.last_position
        else:
            continue
        by_instance.setdefault(trk.instance_label, []).append(
            (trk.seed_position, cur_xy)
        )

    rotations: Dict[str, float] = {}
    for inst_label, pairs in by_instance.items():
        angle = compute_procrustes_angle(pairs)
        if angle is not None:
            rotations[inst_label] = angle
    return rotations


def apply_pixel_region_template_refinement(
    *,
    frame_gray: np.ndarray,
    template: GaussianPixelTemplate,
    current_xy: Tuple[float, float],
    runtime_config: object,
    track: Optional[KeypointTrack] = None,
    instance_angle_rad: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Refine a keypoint using oriented Gaussian ZNCC pixel template matching."""
    weight = float(
        np.clip(getattr(runtime_config, "pixel_region_weight", 0.35), 0.0, 1.0)
    )
    if weight <= 0.0:
        return float(current_xy[0]), float(current_xy[1]), 0.0
    search_r = max(1, int(getattr(runtime_config, "pixel_region_search_radius_px", 4)))
    min_zncc = float(
        np.clip(getattr(runtime_config, "pixel_region_min_zncc", 0.45), 0.0, 0.99)
    )
    preferred_angle: Optional[float] = None
    angle_penalty = 0.04
    if instance_angle_rad is not None and track is not None:
        preferred_angle = float(instance_angle_rad) - float(track.template_heading_rad)
    elif track is not None:
        preferred_angle = float(track.last_template_angle_rad)
        angle_penalty = 0.025

    from annolid.tracking.gaussian_region import (
        match_gaussian_pixel_template_oriented,
    )

    match = match_gaussian_pixel_template_oriented(
        frame_gray,
        template,
        center_xy=current_xy,
        search_radius_px=search_r,
        preferred_angle_rad=preferred_angle,
        angle_prior_penalty=angle_penalty,
    )
    if match is None:
        return float(current_xy[0]), float(current_xy[1]), 0.0
    zncc_x, zncc_y, peak_zncc, matched_angle = match
    if peak_zncc < min_zncc:
        return float(current_xy[0]), float(current_xy[1]), 0.0
    if track is not None:
        track.last_template_angle_rad = float(matched_angle)
    conf = float(np.clip((peak_zncc - min_zncc) / max(1e-6, 1.0 - min_zncc), 0.0, 1.0))
    alpha = weight * (0.4 + 0.6 * conf)
    out_x = (1.0 - alpha) * float(current_xy[0]) + alpha * float(zncc_x)
    out_y = (1.0 - alpha) * float(current_xy[1]) + alpha * float(zncc_y)
    return float(out_x), float(out_y), float(conf)


def predict_constellation_xy(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    positions: Dict[str, Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """Predict keypoint position from its nearest visible intra-instance anchors."""
    if track.seed_position is None:
        return None
    sx, sy = float(track.seed_position[0]), float(track.seed_position[1])
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    anchors: List[Tuple[float, Tuple[float, float], Tuple[float, float]]] = []
    for other in tracks.values():
        if (
            other.key == track.key
            or other.instance_label != track.instance_label
            or other.seeded_occluded
            or other.misses > 0
            or other.seed_position is None
        ):
            continue
        cur_pos = positions.get(other.key)
        if cur_pos is None:
            continue
        osx, osy = float(other.seed_position[0]), float(other.seed_position[1])
        ocx, ocy = float(cur_pos[0]), float(cur_pos[1])
        if not (
            math.isfinite(osx)
            and math.isfinite(osy)
            and math.isfinite(ocx)
            and math.isfinite(ocy)
        ):
            continue
        s_dist = math.hypot(osx - sx, osy - sy)
        anchors.append((s_dist, (osx, osy), (ocx, ocy)))

    if not anchors:
        return None
    anchors.sort(key=lambda item: item[0])
    local_anchors = anchors[:4]
    if len(local_anchors) == 1:
        _, s0, c0 = local_anchors[0]
        return (
            sx + (float(c0[0]) - float(s0[0])),
            sy + (float(c0[1]) - float(s0[1])),
        )

    pairs = [(s_pt, c_pt) for _, s_pt, c_pt in local_anchors]
    s_arr = np.asarray([p[0] for p in pairs], dtype=np.float64)
    c_arr = np.asarray([p[1] for p in pairs], dtype=np.float64)
    s_mean = s_arr.mean(axis=0)
    c_mean = c_arr.mean(axis=0)
    angle = compute_procrustes_angle(pairs) or 0.0
    s_var = float(np.sum((s_arr - s_mean) ** 2))
    c_var = float(np.sum((c_arr - c_mean) ** 2))
    scale = (
        float(np.clip(math.sqrt(c_var / s_var), 0.65, 1.35))
        if s_var > 4.0 and c_var > 1.0
        else 1.0
    )
    rel_x = sx - float(s_mean[0])
    rel_y = sy - float(s_mean[1])
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    pred_x = float(c_mean[0]) + scale * (cos_a * rel_x - sin_a * rel_y)
    pred_y = float(c_mean[1]) + scale * (sin_a * rel_x + cos_a * rel_y)
    if not (math.isfinite(pred_x) and math.isfinite(pred_y)):
        return None
    return (pred_x, pred_y)


def should_accept_jump(
    track: KeypointTrack,
    *,
    candidate_xy: Tuple[float, float],
    prior: Optional[MotionPrior],
    similarity_confidence: float,
    runtime_config: object,
) -> bool:
    """Gate large motion jumps unless appearance confidence is strongly decisive."""
    cx, cy = float(candidate_xy[0]), float(candidate_xy[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return False
    if prior is None:
        return True
    px, py = float(prior.predicted_xy[0]), float(prior.predicted_xy[1])
    if not (math.isfinite(px) and math.isfinite(py)):
        return True

    soft_radius_px = float(getattr(runtime_config, "motion_prior_soft_radius_px"))
    radius_factor = float(getattr(runtime_config, "motion_prior_radius_factor"))
    hard_limit = max(soft_radius_px, 1.0) * max(radius_factor, 1.0)
    hard_limit *= 1.0 + 0.5 * max(0, int(track.misses))

    dx = cx - px
    dy = cy - py
    dist = math.hypot(dx, dy)

    if dist <= hard_limit:
        return True
    sim_conf = float(similarity_confidence)
    if math.isfinite(sim_conf) and sim_conf >= 0.75:
        return True
    return False


def intra_instance_crowding_penalty(
    track: KeypointTrack,
    tracks: Mapping[str, KeypointTrack],
    candidate_xy: Tuple[float, float],
    previous_positions: Dict[str, Tuple[float, float]],
) -> float:
    """Discourage distinct anatomical landmarks from collapsing onto occupied siblings."""
    if track.seed_position is None:
        return 0.0
    sx, sy = float(track.seed_position[0]), float(track.seed_position[1])
    cx, cy = float(candidate_xy[0]), float(candidate_xy[1])
    penalty = 0.0
    for other in tracks.values():
        if (
            other.key == track.key
            or other.instance_label != track.instance_label
            or other.seeded_occluded
            or other.misses > 0
            or other.seed_position is None
        ):
            continue
        seed_dist = math.hypot(
            float(other.seed_position[0]) - sx,
            float(other.seed_position[1]) - sy,
        )
        if seed_dist < 16.0:
            continue
        other_pos = previous_positions.get(other.key, other.last_position)
        other_pred_x = float(other_pos[0] + other.velocity[0])
        other_pred_y = float(other_pos[1] + other.velocity[1])
        min_sep = min(11.0, 0.35 * seed_dist)
        dist = min(
            math.hypot(cx - float(other_pos[0]), cy - float(other_pos[1])),
            math.hypot(cx - other_pred_x, cy - other_pred_y),
        )
        if dist < min_sep:
            penalty = max(penalty, 0.45 * (1.0 - dist / max(min_sep, 1e-6)))
    return penalty


def prepare_motion_prior(
    track: KeypointTrack,
    *,
    base_xy: Tuple[float, float],
    predicted_xy: Tuple[float, float],
    predicted_rc: Tuple[int, int],
    flow_vec: Optional[Tuple[float, float]],
    scale_x: float,
    scale_y: float,
    search_radius: int,
    patch_size: int,
    runtime_config: object,
) -> MotionPrior:
    """Compute adaptive patch search radius and motion-prior confidence for one track."""
    min_radius = max(1.0, float(getattr(runtime_config, "motion_search_min_radius")))
    max_radius = max(
        min_radius, float(getattr(runtime_config, "motion_search_max_radius"))
    )
    tighten = float(np.clip(getattr(runtime_config, "motion_search_tighten"), 0.1, 2.0))
    base_radius = max(min_radius, float(search_radius) * tighten)

    patch_px_x = max(1, int(patch_size)) / max(
        float(scale_x) if math.isfinite(float(scale_x)) else 0.0, 1e-6
    )
    patch_px_y = max(1, int(patch_size)) / max(
        float(scale_y) if math.isfinite(float(scale_y)) else 0.0, 1e-6
    )
    patch_px = max(1.0, 0.5 * (patch_px_x + patch_px_y))

    flow_dx = (
        float(flow_vec[0]) if flow_vec and math.isfinite(float(flow_vec[0])) else 0.0
    )
    flow_dy = (
        float(flow_vec[1]) if flow_vec and math.isfinite(float(flow_vec[1])) else 0.0
    )
    flow_speed = math.hypot(flow_dx, flow_dy)
    vx = float(track.velocity[0]) if math.isfinite(float(track.velocity[0])) else 0.0
    vy = float(track.velocity[1]) if math.isfinite(float(track.velocity[1])) else 0.0
    velocity_speed = math.hypot(vx, vy)
    flow_gain = max(0.0, float(getattr(runtime_config, "motion_search_flow_gain")))
    velocity_gain = max(0.0, float(getattr(runtime_config, "motion_search_gain")))
    motion_px = (flow_speed * flow_gain) + (velocity_speed * velocity_gain)
    effective_patch_px = max(patch_px, 1e-6)
    radius_f = base_radius + (motion_px / effective_patch_px)

    miss_boost = max(0.0, float(getattr(runtime_config, "motion_search_miss_boost")))
    radius_f += miss_boost * max(0, int(track.misses))
    if not math.isfinite(radius_f):
        radius_f = max_radius
    radius_f = max(min_radius, min(max_radius, radius_f))

    radius = max(1, int(math.ceil(radius_f)))
    radius_px = max(patch_px, radius_f * patch_px)

    confidence = 1.0 / (1.0 + max(0, int(track.misses)))
    if flow_vec is None:
        confidence *= 0.5
    quality_val = float(track.quality) if math.isfinite(float(track.quality)) else 0.0
    confidence *= 0.5 + 0.5 * quality_val
    confidence = float(np.clip(confidence, 0.1, 1.0))

    return MotionPrior(
        predicted_xy=predicted_xy,
        predicted_rc=(int(predicted_rc[0]), int(predicted_rc[1])),
        base_xy=base_xy,
        flow_vec=flow_vec,
        flow_speed=float(flow_speed),
        velocity_speed=float(velocity_speed),
        radius=radius,
        radius_px=radius_px,
        confidence=confidence,
    )


def motion_prior_penalty(
    track: KeypointTrack,
    candidate_xy: Tuple[float, float],
    prior: Optional[MotionPrior],
    *,
    runtime_config: object,
    similarity: Optional[float] = None,
) -> float:
    """Compute smooth distance penalty relative to the predicted motion prior."""
    weight = float(max(0.0, getattr(runtime_config, "motion_prior_penalty_weight")))
    if weight <= 0.0 or prior is None:
        return 0.0
    soft_radius_px = max(
        1.0,
        float(getattr(runtime_config, "motion_prior_soft_radius_px")),
    )
    radius_factor = max(
        1.0, float(getattr(runtime_config, "motion_prior_radius_factor"))
    )
    soft_radius_px = max(soft_radius_px, prior.radius_px * radius_factor)

    dx = float(candidate_xy[0]) - float(prior.predicted_xy[0])
    dy = float(candidate_xy[1]) - float(prior.predicted_xy[1])
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return weight
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        return 0.0

    scaled = dist / soft_radius_px
    distance_factor = 1.0 - math.exp(-scaled * scaled)

    feature_factor = 1.0
    if similarity is not None and math.isfinite(float(similarity)):
        similarity_clamped = float(np.clip(similarity, -1.0, 1.0))
        feature_distance = float(np.clip(1.0 - similarity_clamped, 0.0, 2.0))
        feature_factor = 0.5 + 0.25 * feature_distance

    penalty = weight * distance_factor * feature_factor

    miss_relief = 1.0 / (
        1.0
        + track.misses
        * max(0.0, float(getattr(runtime_config, "motion_prior_miss_relief")))
    )
    combined = 0.5 * (prior.confidence + miss_relief)

    flow_relief_gain = max(
        0.0, float(getattr(runtime_config, "motion_prior_flow_relief", 0.0))
    )
    if flow_relief_gain > 0.0:
        flow_speed = getattr(prior, "flow_speed", 0.0)
        velocity_speed = getattr(prior, "velocity_speed", 0.0)
        speed_sum = max(0.0, float(flow_speed + velocity_speed))
        combined *= 1.0 / (1.0 + speed_sum * flow_relief_gain)

    combined = float(np.clip(combined, 0.1, 1.0))
    return penalty * combined
