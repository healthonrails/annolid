"""Motion-stratified zero-context visual paradigm discovery and Q1-Q4 router bridge.

Samples keyframes using combined temporal coverage and motion-energy peaks,
builds a single annotated contact sheet for optional multimodal VLM inspection,
outputs a typed cross-species :class:`ParadigmSpec`, and bridges directly into
Annolid's Q1-Q4 Dual-System Perception Router.

This module keeps top-level imports lean (stdlib + NumPy only) so lean
``annolid[gui]`` installations and frozen bundles stay unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from annolid.domain.behavior_agent import (
    ParadigmSpec,
    VideoRef,
    VisualMotionTelemetry,
)
from annolid.services.perception_router import (
    PerceptionTaskSpec,
    recommend_perception_representation,
)

logger = logging.getLogger(__name__)

VLMParadigmCallable = Callable[[Any, str], str | Mapping[str, Any]]

_DEFAULT_CONFIRMATION_THRESHOLD = 0.70
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ParadigmTemplate:
    """Canonical cross-species behavioral paradigm metadata."""

    assay_type: str
    domain_taxa: str
    camera_view: str
    subject_count_estimate: int
    has_arena_objects: bool
    requires_metric_kinematics: bool
    requires_environmental_context: bool
    occlusion_risk: str
    temporal_regime: str
    objectives: tuple[str, ...]
    target_features: tuple[str, ...]
    candidate_behaviors: tuple[str, ...]
    pattern: re.Pattern[str]
    base_confidence: float


PARADIGM_TAXONOMY: tuple[ParadigmTemplate, ...] = (
    ParadigmTemplate(
        assay_type="novel_object_recognition",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=1,
        has_arena_objects=True,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="episodic_behavioral",
        objectives=(
            "measure investigation time",
            "compare novel vs familiar object",
        ),
        target_features=(
            "nose_tip",
            "object_center_left",
            "object_center_right",
            "investigation_bouts",
        ),
        candidate_behaviors=(
            "novel_object_investigation",
            "familiar_object_investigation",
            "arena_exploration",
            "thigmotaxis",
            "grooming",
            "immobility",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:novel[\s_-]+object|nor|object[\s_-]+recognition)(?![a-z0-9])"
        ),
        base_confidence=0.90,
    ),
    ParadigmTemplate(
        assay_type="open_field",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=1,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="episodic_behavioral",
        objectives=(
            "measure locomotion and occupancy",
            "quantify center vs periphery behavior",
        ),
        target_features=(
            "centroid",
            "speed",
            "center_occupancy",
            "periphery_occupancy",
        ),
        candidate_behaviors=(
            "locomotion",
            "thigmotaxis",
            "center_exploration",
            "supported_rearing",
            "unsupported_rearing",
            "grooming",
            "freezing",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:open[\s_-]+field|oft|center[\s_-]+periphery|thigmotaxis)(?![a-z0-9])"
        ),
        base_confidence=0.88,
    ),
    ParadigmTemplate(
        assay_type="morris_water_maze",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=1,
        has_arena_objects=True,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="fast_kinematic",
        objectives=(
            "measure escape latency and swim path",
            "quantify spatial search strategy across quadrants",
        ),
        target_features=(
            "centroid",
            "head_direction",
            "platform_zone",
            "swim_speed",
            "quadrant_occupancy",
        ),
        candidate_behaviors=(
            "directed_swimming",
            "thigmotaxis_swim",
            "scanning",
            "platform_mount",
            "floating",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:morris[\s_-]+water[\s_-]+maze|water[\s_-]+maze|mwm)(?![a-z0-9])"
        ),
        base_confidence=0.90,
    ),
    ParadigmTemplate(
        assay_type="elevated_plus_maze",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=1,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="episodic_behavioral",
        objectives=(
            "compare open-arm vs closed-arm occupancy",
            "quantify head-dip and stretch-attend risk assessment",
        ),
        target_features=(
            "centroid",
            "nose_tip",
            "open_arm_occupancy",
            "closed_arm_occupancy",
        ),
        candidate_behaviors=(
            "open_arm_entry",
            "closed_arm_entry",
            "head_dip",
            "stretch_attend",
            "grooming",
            "immobility",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:elevated[\s_-]+plus[\s_-]+maze|epm|plus[\s_-]+maze)(?![a-z0-9])"
        ),
        base_confidence=0.89,
    ),
    ParadigmTemplate(
        assay_type="social_interaction",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=2,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="high",
        temporal_regime="episodic_behavioral",
        objectives=(
            "measure reciprocal interaction",
            "quantify social proximity and orientation",
        ),
        target_features=(
            "nose_to_nose",
            "body_distance",
            "orientation",
            "contact_bouts",
        ),
        candidate_behaviors=(
            "approach",
            "nose_to_nose_sniffing",
            "anogenital_sniffing",
            "following",
            "huddling",
            "withdrawal",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:social[\s_-]+interaction|nose[\s_-]+to[\s_-]+nose|"
            r"resident[\s_-]+intruder|social)(?![a-z0-9])"
        ),
        base_confidence=0.86,
    ),
    ParadigmTemplate(
        assay_type="insect_courtship",
        domain_taxa="insect",
        camera_view="top",
        subject_count_estimate=2,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=False,
        occlusion_risk="medium",
        temporal_regime="fast_kinematic",
        objectives=(
            "quantify inter-individual distance and heading",
            "detect wing-extension and pursuit bouts",
        ),
        target_features=(
            "thorax_centroid",
            "heading_angle",
            "wing_angle",
            "inter_fly_distance",
        ),
        candidate_behaviors=(
            "orientation",
            "tapping",
            "wing_extension",
            "pursuit",
            "attempted_copulation",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:fruit[\s_-]+fly|drosophila|insect[\s_-]+courtship|wing[\s_-]+extension)(?![a-z0-9])"
        ),
        base_confidence=0.86,
    ),
    ParadigmTemplate(
        assay_type="courtship",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=2,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="high",
        temporal_regime="fast_kinematic",
        objectives=(
            "measure pursuit and contact",
            "quantify courtship transition sequence",
        ),
        target_features=(
            "distance",
            "mount_events",
            "follow_events",
            "interaction_bouts",
        ),
        candidate_behaviors=(
            "pursuit",
            "orientation",
            "mounting",
            "copulation",
            "withdrawal",
        ),
        pattern=re.compile(r"(?<![a-z0-9])(?:courtship|mounting|mating)(?![a-z0-9])"),
        base_confidence=0.84,
    ),
    ParadigmTemplate(
        assay_type="aggression",
        domain_taxa="rodent",
        camera_view="top",
        subject_count_estimate=2,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="high",
        temporal_regime="fast_kinematic",
        objectives=(
            "count aggression bouts",
            "identify initiator and retreats",
        ),
        target_features=(
            "slap_face",
            "run_away",
            "fight_initiation",
            "bout_boundaries",
        ),
        candidate_behaviors=(
            "attack",
            "chase",
            "threat",
            "defensive_posture",
            "retreat",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:aggression|fight|fighting|attack|attacking|agonistic)(?![a-z0-9])"
        ),
        base_confidence=0.86,
    ),
    ParadigmTemplate(
        assay_type="plant_growth_dynamics",
        domain_taxa="plant",
        camera_view="side",
        subject_count_estimate=1,
        has_arena_objects=True,
        requires_metric_kinematics=False,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="slow_morphological",
        objectives=(
            "quantify morphological expansion and stem elongation",
            "track leaf orientation and nutation over time",
        ),
        target_features=(
            "canopy_mask_area",
            "stem_tip",
            "leaf_angle",
            "morphological_state_transitions",
        ),
        candidate_behaviors=(
            "steady_growth",
            "leaf_expansion",
            "phototropic_bending",
            "circumnutation",
            "wilting",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:plant[\s_-]+growth|seedling|phototropism|leaf[\s_-]+expansion|sunflower|basil)(?![a-z0-9])"
        ),
        base_confidence=0.87,
    ),
    ParadigmTemplate(
        assay_type="primate_manipulation",
        domain_taxa="primate",
        camera_view="front",
        subject_count_estimate=1,
        has_arena_objects=True,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="medium",
        temporal_regime="episodic_behavioral",
        objectives=(
            "quantify object manipulation dexterity and reach trajectories",
            "track grasp transitions and visual engagement",
        ),
        target_features=(
            "hand_position",
            "object_mask",
            "gaze_orientation",
            "manipulation_bouts",
        ),
        candidate_behaviors=(
            "reaching",
            "grasping",
            "object_manipulation",
            "visual_inspection",
            "disengagement",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:primate|macaque|monkey|object[\s_-]+manipulation|reach[\s_-]+to[\s_-]+grasp)(?![a-z0-9])"
        ),
        base_confidence=0.85,
    ),
    ParadigmTemplate(
        assay_type="avian_foraging",
        domain_taxa="avian",
        camera_view="oblique",
        subject_count_estimate=1,
        has_arena_objects=True,
        requires_metric_kinematics=False,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="episodic_behavioral",
        objectives=(
            "quantify apparatus interaction and beak-contact sequences",
            "measure problem-solving latency and strategy transitions",
        ),
        target_features=(
            "beak_tip",
            "head_orientation",
            "apparatus_mask",
            "contact_bouts",
        ),
        candidate_behaviors=(
            "approach",
            "pecking",
            "tool_or_latch_manipulation",
            "foraging",
            "vigilance",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:corvid|avian|bird|puzzle[\s_-]+box|foraging)(?![a-z0-9])"
        ),
        base_confidence=0.84,
    ),
    ParadigmTemplate(
        assay_type="aquatic_locomotion",
        domain_taxa="aquatic",
        camera_view="top",
        subject_count_estimate=2,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=False,
        occlusion_risk="medium",
        temporal_regime="fast_kinematic",
        objectives=(
            "quantify swim kinematics, polarization, and nearest-neighbor distance",
            "detect shoaling, darting, and freezing bouts",
        ),
        target_features=(
            "centroid",
            "heading",
            "tail_curvature",
            "nearest_neighbor_distance",
        ),
        candidate_behaviors=(
            "cruising",
            "darting",
            "shoaling",
            "freezing",
            "surface_approach",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:zebrafish|fish|shoaling|schooling|aquatic)(?![a-z0-9])"
        ),
        base_confidence=0.85,
    ),
    ParadigmTemplate(
        assay_type="human_facial_dynamics",
        domain_taxa="human",
        camera_view="front",
        subject_count_estimate=1,
        has_arena_objects=False,
        requires_metric_kinematics=True,
        requires_environmental_context=True,
        occlusion_risk="low",
        temporal_regime="episodic_behavioral",
        objectives=(
            "track facial landmark dynamics and action-unit transitions",
            "segment expression onset, apex, and offset phases",
        ),
        target_features=(
            "eye_landmarks",
            "brow_landmarks",
            "mouth_corners",
            "expression_segments",
        ),
        candidate_behaviors=(
            "neutral_baseline",
            "expression_onset",
            "expression_apex",
            "expression_offset",
        ),
        pattern=re.compile(
            r"(?<![a-z0-9])(?:facial[\s_-]+expression|human[\s_-]+face|action[\s_-]+unit)(?![a-z0-9])"
        ),
        base_confidence=0.85,
    ),
)

PARADIGM_BY_ASSAY: dict[str, ParadigmTemplate] = {
    item.assay_type: item for item in PARADIGM_TAXONOMY
}


def normalize_paradigm_slug(raw: str) -> str:
    """Normalize a free-form assay/paradigm label to a deterministic snake_case slug."""
    cleaned = _SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("_")
    return cleaned or "unknown"


def _downsample_gray(frame: np.ndarray, *, target_w: int = 64) -> np.ndarray:
    """Fast pure-NumPy grayscale thumbnail for deterministic motion energy."""
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = (
            0.299 * arr[..., 0].astype(np.float32)
            + 0.587 * arr[..., 1].astype(np.float32)
            + 0.114 * arr[..., 2].astype(np.float32)
        )
    elif arr.ndim == 2:
        gray = arr.astype(np.float32)
    else:
        return np.zeros((1, 1), dtype=np.float32)

    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((1, 1), dtype=np.float32)
    step = max(1, int(round(w / float(max(8, target_w)))))
    return gray[::step, ::step]


def _classify_temporal_regime(
    *,
    mean_energy: float,
    peak_energy: float,
    active_fraction: float,
    fps: float,
) -> str:
    if peak_energy <= 0.0 and mean_energy <= 0.0:
        return "unknown"
    if mean_energy < 0.008 and peak_energy < 0.025:
        return "slow_morphological"
    if mean_energy >= 0.06 or (fps >= 45.0 and active_fraction >= 0.5):
        return "fast_kinematic"
    return "episodic_behavioral"


def select_motion_stratified_indices(
    probe_indices: Sequence[int],
    motion_energies: Sequence[float],
    *,
    max_samples: int = 6,
) -> list[int]:
    """Select keyframes combining temporal anchors, motion peaks, and low-motion baseline.

    Always preserves temporal endpoints when available, allocates remaining slots
    to separated motion-energy peaks plus one representative low-motion baseline
    frame, and returns sorted unique frame indices.
    """
    indices = [int(i) for i in probe_indices]
    if not indices:
        return []
    k = max(1, int(max_samples))
    if len(indices) <= k:
        return sorted(set(indices))
    if k == 1:
        return [indices[len(indices) // 2]]

    energies = [float(e) for e in motion_energies]
    if len(energies) != len(indices):
        energies = [0.0] * len(indices)

    n = len(indices)
    selected_pos: list[int] = [0, n - 1]
    min_pos_gap = max(1, int(math.floor(n / float(max(k + 1, 2)))))

    # Pick one low-motion interior anchor when k >= 4 so static context is visible.
    if k >= 4 and n > 2:
        interior = list(range(1, n - 1))
        low_pos = min(interior, key=lambda pos: (energies[pos], abs(pos - n // 2)))
        selected_pos.append(low_pos)

    # Greedily add highest-energy peaks respecting temporal spacing.
    ranked = sorted(range(1, n - 1), key=lambda pos: (-energies[pos], pos))
    for pos in ranked:
        if len(selected_pos) >= k:
            break
        if all(abs(pos - existing) >= min_pos_gap for existing in selected_pos):
            selected_pos.append(pos)

    # Fill any remaining slots with evenly spaced anchors.
    if len(selected_pos) < k:
        uniform_pos = [int(round(i * (n - 1) / float(max(k - 1, 1)))) for i in range(k)]
        for pos in uniform_pos:
            if len(selected_pos) >= k:
                break
            if pos not in selected_pos:
                selected_pos.append(pos)

    # Last fallback if duplicates existed in uniform_pos.
    for pos in range(n):
        if len(selected_pos) >= k:
            break
        if pos not in selected_pos:
            selected_pos.append(pos)

    return sorted({indices[pos] for pos in selected_pos[:k]})


def extract_visual_motion_telemetry(
    video: VideoRef | None = None,
    *,
    frames: Sequence[np.ndarray] | None = None,
    frame_indices: Sequence[int] | None = None,
    fps: float | None = None,
    total_frames: int | None = None,
    probe_count: int = 24,
    max_samples: int = 6,
) -> tuple[VisualMotionTelemetry, list[np.ndarray]]:
    """Compute motion-stratified keyframe telemetry from a video or frame sequence.

    Returns ``(telemetry, selected_rgb_frames)``. Never fails on missing or
    unreadable video files; returns zeroed/fallback telemetry instead.
    """
    sampled_rgb: list[np.ndarray] = []
    probe_frames: list[np.ndarray] = []
    probe_ids: list[int] = []
    resolved_fps = float(fps or 0.0)
    resolved_total = int(total_frames or 0)
    width = 0
    height = 0

    if frames is not None and len(frames) > 0:
        all_frames = [np.asarray(f) for f in frames]
        resolved_total = max(resolved_total, len(all_frames))
        if frame_indices is not None and len(frame_indices) == len(all_frames):
            all_ids = [int(i) for i in frame_indices]
        else:
            all_ids = list(range(len(all_frames)))
        step_count = min(len(all_frames), max(2, int(probe_count)))
        if len(all_frames) <= step_count:
            chosen = list(range(len(all_frames)))
        else:
            chosen = sorted(
                {
                    int(round(i * (len(all_frames) - 1) / float(step_count - 1)))
                    for i in range(step_count)
                }
            )
        probe_frames = [all_frames[i] for i in chosen]
        probe_ids = [all_ids[i] for i in chosen]
        if probe_frames:
            height, width = probe_frames[0].shape[:2]
    elif video is not None:
        video_path = Path(video).expanduser()
        if video_path.is_file():
            try:
                from annolid.core.media.video import CV2Video

                reader = CV2Video(video_path)
                try:
                    reader_total = int(reader.total_frames() or 0)
                    reader_fps = float(reader.get_fps() or 0.0)
                    if reader_total > 0:
                        resolved_total = reader_total
                    if reader_fps > 0.0:
                        resolved_fps = reader_fps
                    if resolved_total > 0:
                        k_probe = min(resolved_total, max(2, int(probe_count)))
                        if k_probe == 1:
                            probe_ids = [0]
                        else:
                            probe_ids = sorted(
                                {
                                    int(
                                        round(
                                            i
                                            * (resolved_total - 1)
                                            / float(k_probe - 1)
                                        )
                                    )
                                    for i in range(k_probe)
                                }
                            )
                        loaded_frames: list[np.ndarray] = []
                        loaded_ids: list[int] = []
                        for fid in probe_ids:
                            frame_arr = reader.load_frame(fid)
                            if frame_arr is not None:
                                loaded_frames.append(np.asarray(frame_arr))
                                loaded_ids.append(int(fid))
                        probe_frames = loaded_frames
                        probe_ids = loaded_ids
                        if probe_frames:
                            height, width = probe_frames[0].shape[:2]
                finally:
                    reader.release()
            except Exception as exc:
                logger.debug("Visual motion telemetry skipped for %s: %s", video, exc)

    if not probe_frames:
        # Pure metadata fallback when no frame pixels are readable.
        fallback_indices = _uniform_indices(resolved_total, max_samples)
        duration = (
            float(resolved_total) / resolved_fps
            if resolved_total > 0 and resolved_fps > 0.0
            else 0.0
        )
        return (
            VisualMotionTelemetry(
                total_frames=resolved_total,
                fps=resolved_fps,
                duration_sec=round(duration, 3),
                sampled_frame_indices=fallback_indices,
                temporal_regime="unknown",
                frame_width=width,
                frame_height=height,
            ),
            [],
        )

    thumbs = [_downsample_gray(f) for f in probe_frames]
    energies: list[float] = [0.0] * len(thumbs)
    diffs: list[float] = []
    for idx in range(1, len(thumbs)):
        prev_t = thumbs[idx - 1]
        curr_t = thumbs[idx]
        if prev_t.shape == curr_t.shape and prev_t.size > 0:
            diff_val = float(np.mean(np.abs(curr_t - prev_t)) / 255.0)
        else:
            diff_val = 0.0
        energies[idx] = diff_val
        diffs.append(diff_val)
    if len(energies) > 1:
        energies[0] = energies[1]

    mean_e = float(np.mean(diffs)) if diffs else 0.0
    peak_e = float(np.max(diffs)) if diffs else 0.0
    burstiness = float(peak_e / (mean_e + 1e-6)) if peak_e > 0.0 else 0.0
    active_thresh = max(0.015, mean_e * 1.15)
    active_frac = (
        float(sum(1 for val in diffs if val >= active_thresh) / len(diffs))
        if diffs
        else 0.0
    )

    selected_ids = select_motion_stratified_indices(
        probe_ids,
        energies,
        max_samples=max_samples,
    )
    frame_by_id = {fid: arr for fid, arr in zip(probe_ids, probe_frames)}
    sampled_rgb = [frame_by_id[fid] for fid in selected_ids if fid in frame_by_id]

    regime = _classify_temporal_regime(
        mean_energy=mean_e,
        peak_energy=peak_e,
        active_fraction=active_frac,
        fps=resolved_fps,
    )
    duration = (
        float(resolved_total) / resolved_fps
        if resolved_total > 0 and resolved_fps > 0.0
        else 0.0
    )

    telemetry = VisualMotionTelemetry(
        total_frames=int(resolved_total),
        fps=round(resolved_fps, 3),
        duration_sec=round(duration, 3),
        sampled_frame_indices=list(selected_ids),
        mean_motion_energy=round(mean_e, 6),
        peak_motion_energy=round(peak_e, 6),
        motion_burstiness=round(burstiness, 3),
        active_frame_fraction=round(active_frac, 3),
        temporal_regime=regime,  # type: ignore[arg-type]
        frame_width=int(width),
        frame_height=int(height),
    )
    return telemetry, sampled_rgb


def _uniform_indices(total_frames: int, max_samples: int) -> list[int]:
    total = max(0, int(total_frames))
    k = max(1, int(max_samples))
    if total <= 0:
        return []
    if total <= k:
        return list(range(total))
    if k == 1:
        return [0]
    step = (total - 1) / float(k - 1)
    return sorted({int(round(i * step)) for i in range(k)})[:k]


def build_paradigm_contact_sheet(
    frames_rgb: Sequence[np.ndarray],
    *,
    frame_indices: Sequence[int],
    fps: float = 0.0,
    tile_width: int = 256,
) -> np.ndarray | None:
    """Pack sampled keyframes into a single chronological contact-sheet image."""
    if not frames_rgb:
        return None
    timestamps = (
        [float(idx) / float(fps) for idx in frame_indices]
        if fps and fps > 0.0
        else None
    )
    try:
        from annolid.core.media.video import build_frame_grid_image

        grid, _, _ = build_frame_grid_image(
            frames_rgb,
            frame_indices=frame_indices,
            timestamps_sec=timestamps,
            tile_width=tile_width,
            annotate=True,
            annotation_position="header",
        )
        return grid
    except Exception:
        # Pure-NumPy fallback without OpenCV (nearest-neighbor resize & tile).
        first = np.asarray(frames_rgb[0])
        h, w = first.shape[:2]
        if h <= 0 or w <= 0:
            return None
        tw = max(32, int(tile_width))
        th = max(32, int(round(tw * (h / float(w)))))
        cols = max(1, min(len(frames_rgb), int(math.ceil(math.sqrt(len(frames_rgb))))))
        rows = int(math.ceil(len(frames_rgb) / float(cols)))
        grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for i, arr in enumerate(frames_rgb):
            rgb = np.asarray(arr)
            if rgb.ndim == 2:
                rgb = np.stack([rgb, rgb, rgb], axis=-1)
            ys = np.linspace(0, rgb.shape[0] - 1, th).astype(int)
            xs = np.linspace(0, rgb.shape[1] - 1, tw).astype(int)
            tile = rgb[np.ix_(ys, xs)][..., :3].astype(np.uint8)
            r, c = divmod(i, cols)
            grid[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
        return grid


def build_paradigm_discovery_prompt(
    telemetry: VisualMotionTelemetry,
    *,
    context_hint: str = "",
) -> str:
    """Build a strict JSON-output prompt for zero-context visual paradigm discovery."""
    known_assays = ", ".join(item.assay_type for item in PARADIGM_TAXONOMY)
    lines = [
        "Inspect this chronological contact sheet of motion-stratified frames from a behavioral recording.",
        "Return ONLY valid JSON with these keys:",
        '  "assay_type": one of ['
        + known_assays
        + '] OR "open_domain:<snake_case_slug>" for any novel cross-species paradigm,',
        '  "domain_taxa": one of ["rodent","insect","avian","primate","plant","aquatic","human","generic"],',
        '  "camera_view": one of ["top","side","front","bottom","oblique"],',
        '  "subject_count_estimate": integer >= 1,',
        '  "has_arena_objects": boolean,',
        '  "objectives": list of 1-3 concise measurable analysis objectives,',
        '  "target_features": list of 2-6 trackable anatomical/object features,',
        '  "candidate_behaviors": list of 2-8 ethogram behavior codes in snake_case,',
        '  "confidence": float in [0.0, 1.0],',
        '  "rationale": concise 1-2 sentence visual justification.',
        "",
        "Measured motion telemetry:",
        f"- sampled_frames: {telemetry.sampled_frame_indices}",
        f"- fps: {telemetry.fps}, duration_sec: {telemetry.duration_sec}",
        f"- mean_motion_energy: {telemetry.mean_motion_energy}, burstiness: {telemetry.motion_burstiness}",
        f"- temporal_regime: {telemetry.temporal_regime}",
    ]
    if context_hint.strip():
        lines.append(f"- optional_context_hint: {context_hint.strip()}")
    return "\n".join(lines)


def _parse_vlm_paradigm_response(
    raw: str | Mapping[str, Any],
) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    text = str(raw or "").strip()
    if not text:
        return None
    fenced = _JSON_FENCE_RE.findall(text)
    candidates = [*fenced, text]
    for cand in candidates:
        stripped = cand.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start != -1 and end > start:
                try:
                    parsed = json.loads(stripped[start : end + 1])
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    continue
    return None


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def paradigm_spec_to_perception_task_spec(
    spec: ParadigmSpec,
    telemetry: VisualMotionTelemetry | None = None,
    *,
    manual_label_budget: int = 0,
    coat_identical: bool = False,
    has_cranial_implant_or_tether: bool = False,
) -> PerceptionTaskSpec:
    """Bridge a discovered :class:`ParadigmSpec` directly into Annolid's Q1-Q4 router."""
    template = PARADIGM_BY_ASSAY.get(spec.assay_type)
    duration_sec = (
        float(telemetry.duration_sec)
        if telemetry is not None and telemetry.duration_sec > 0.0
        else 600.0
    )
    fps = (
        float(telemetry.fps) if telemetry is not None and telemetry.fps > 0.0 else 30.0
    )

    if template is not None:
        requires_kin = template.requires_metric_kinematics
        requires_ctx = template.requires_environmental_context
        occ_risk = template.occlusion_risk
    else:
        requires_kin = spec.temporal_regime == "fast_kinematic"
        requires_ctx = bool(spec.has_arena_objects) or (
            spec.temporal_regime == "slow_morphological"
        )
        occ_risk = "medium" if spec.subject_count_estimate >= 2 else "low"

    if spec.subject_count_estimate >= 2 and occ_risk == "low":
        occ_risk = "medium"

    if spec.subject_count_estimate >= 2 and not requires_ctx:
        task_goal = "social_contact"
    elif requires_kin and requires_ctx:
        task_goal = "hybrid"
    elif requires_kin:
        task_goal = "kinematics"
    else:
        task_goal = "ethogram"

    camera = (
        spec.camera_view
        if spec.camera_view in {"top", "side", "front", "bottom"}
        else "top"
    )
    return PerceptionTaskSpec(
        task_goal=task_goal,
        requires_metric_kinematics=bool(requires_kin),
        requires_environmental_context=bool(requires_ctx),
        num_animals=max(1, int(spec.subject_count_estimate)),
        occlusion_or_huddle_risk=occ_risk,
        has_cranial_implant_or_tether=bool(has_cranial_implant_or_tether),
        coat_identical=bool(coat_identical),
        recording_minutes=max(0.1, duration_sec / 60.0),
        manual_label_budget=max(0, int(manual_label_budget)),
        target_fps=max(1.0, fps),
        window_seconds=2.0 if spec.temporal_regime == "slow_morphological" else 1.0,
        requires_object_interaction=bool(spec.has_arena_objects),
        camera_view=camera,
    )


def discover_visual_paradigm(
    video: VideoRef | None = None,
    *,
    context: Mapping[str, Any] | None = None,
    frames: Sequence[np.ndarray] | None = None,
    frame_indices: Sequence[int] | None = None,
    max_samples: int = 6,
    probe_count: int = 24,
    vlm_callable: VLMParadigmCallable | None = None,
    confirmation_threshold: float = _DEFAULT_CONFIRMATION_THRESHOLD,
) -> ParadigmSpec:
    """Discover behavioral paradigm, taxonomy metadata, and Q1-Q4 routing plan.

    Combines metadata/prompt priors, deterministic motion-stratified visual
    telemetry, and optional single-call contact-sheet VLM discovery.
    """
    payload = dict(context or {})
    fps_hint = _safe_float(payload.get("fps"), default=0.0)
    total_hint = _safe_int(payload.get("total_frames"), default=0)

    telemetry, sampled_frames = extract_visual_motion_telemetry(
        video,
        frames=frames,
        frame_indices=frame_indices,
        fps=fps_hint if fps_hint > 0 else None,
        total_frames=total_hint if total_hint > 0 else None,
        probe_count=probe_count,
        max_samples=max_samples,
    )

    # Match against video basename (never arbitrary ancestor directory names) + context.
    video_name = (
        Path(str(video)).name if video is not None and str(video).strip() else ""
    )
    explicit_assay = str(payload.get("assay") or "").strip().lower()
    text = " ".join(
        [
            explicit_assay,
            str(payload.get("prompt") or ""),
            video_name,
            str(payload.get("metadata") or ""),
        ]
    ).lower()

    matched_template: ParadigmTemplate | None = None
    if explicit_assay:
        matched_template = PARADIGM_BY_ASSAY.get(
            normalize_paradigm_slug(explicit_assay)
        )
    if matched_template is None:
        for template in PARADIGM_TAXONOMY:
            if template.pattern.search(text):
                matched_template = template
                break

    # Optional single-call VLM inspection on the motion-stratified contact sheet.
    vlm_parsed: dict[str, Any] | None = None
    if vlm_callable is not None and sampled_frames:
        contact_sheet = build_paradigm_contact_sheet(
            sampled_frames,
            frame_indices=telemetry.sampled_frame_indices,
            fps=telemetry.fps,
        )
        if contact_sheet is not None:
            prompt = build_paradigm_discovery_prompt(
                telemetry,
                context_hint=str(payload.get("prompt") or ""),
            )
            try:
                raw_resp = vlm_callable(contact_sheet, prompt)
                vlm_parsed = _parse_vlm_paradigm_response(raw_resp)
            except Exception as exc:
                logger.warning("Visual paradigm VLM callback failed: %s", exc)
                vlm_parsed = None

    if vlm_parsed is not None:
        raw_assay = str(vlm_parsed.get("assay_type") or "").strip()
        if raw_assay.lower().startswith("open_domain:"):
            suffix = normalize_paradigm_slug(raw_assay.split(":", 1)[1])
            assay_type = f"open_domain:{suffix}"
        else:
            norm = normalize_paradigm_slug(raw_assay)
            assay_type = (
                norm
                if norm in PARADIGM_BY_ASSAY or norm == "unknown"
                else f"open_domain:{norm}"
            )

        vlm_template = PARADIGM_BY_ASSAY.get(assay_type)
        vlm_conf = _clamp01(_safe_float(vlm_parsed.get("confidence"), default=0.75))
        # Agreement bonus or conflict moderation with metadata prior.
        if matched_template is not None:
            if matched_template.assay_type == assay_type:
                confidence = min(0.98, max(vlm_conf, matched_template.base_confidence))
                source = "visual_vlm_and_metadata_consensus"
            else:
                confidence = round(0.75 * vlm_conf, 3)
                source = "visual_vlm_override"
        else:
            confidence = round(vlm_conf, 3)
            source = "visual_vlm_contact_sheet"

        domain_taxa = (
            str(
                vlm_parsed.get("domain_taxa")
                or (vlm_template.domain_taxa if vlm_template else "generic")
            )
            .strip()
            .lower()
        )
        camera_view = (
            str(
                vlm_parsed.get("camera_view")
                or (vlm_template.camera_view if vlm_template else "top")
            )
            .strip()
            .lower()
        )
        subject_count = max(
            1,
            _safe_int(
                vlm_parsed.get("subject_count_estimate"),
                default=(vlm_template.subject_count_estimate if vlm_template else 1),
            ),
        )
        has_objects = _coerce_bool(
            vlm_parsed.get("has_arena_objects"),
            default=(vlm_template.has_arena_objects if vlm_template else False),
        )
        objectives = _clean_str_list(vlm_parsed.get("objectives")) or (
            list(vlm_template.objectives)
            if vlm_template
            else [f"quantify {assay_type.replace('open_domain:', '')} behavior"]
        )
        target_features = _clean_str_list(vlm_parsed.get("target_features")) or (
            list(vlm_template.target_features)
            if vlm_template
            else ["subject_centroid", "motion_energy"]
        )
        candidate_behaviors = _clean_str_list(
            vlm_parsed.get("candidate_behaviors")
        ) or (
            list(vlm_template.candidate_behaviors)
            if vlm_template
            else ["active_bout", "quiescence"]
        )
        temporal_regime = (
            telemetry.temporal_regime
            if telemetry.temporal_regime != "unknown"
            else (
                vlm_template.temporal_regime if vlm_template else "episodic_behavioral"
            )
        )
        rationale = str(
            vlm_parsed.get("rationale")
            or "Inferred from motion-stratified visual contact sheet."
        ).strip()
    elif matched_template is not None:
        assay_type = matched_template.assay_type
        confidence = matched_template.base_confidence
        domain_taxa = matched_template.domain_taxa
        camera_view = matched_template.camera_view
        subject_count = matched_template.subject_count_estimate
        has_objects = matched_template.has_arena_objects
        objectives = list(matched_template.objectives)
        target_features = list(matched_template.target_features)
        candidate_behaviors = list(matched_template.candidate_behaviors)
        temporal_regime = (
            telemetry.temporal_regime
            if telemetry.temporal_regime != "unknown"
            else matched_template.temporal_regime
        )
        source = (
            "metadata_and_motion_telemetry"
            if telemetry.temporal_regime != "unknown"
            else "metadata_keyword"
        )
        rationale = (
            f"Matched canonical paradigm '{assay_type}' ({domain_taxa}) "
            f"with temporal regime '{temporal_regime}'."
        )
    else:
        # Pure zero-context offline fallback guided by measured motion telemetry.
        if telemetry.temporal_regime == "slow_morphological":
            assay_type = "open_domain:slow_morphological_dynamics"
            confidence = 0.58
            objectives = [
                "track morphological state evolution and deformation over time",
                "quantify shape area and contour changes",
            ]
            target_features = [
                "object_mask",
                "solidity",
                "aspect_ratio",
                "morphological_state_transitions",
            ]
            candidate_behaviors = ["uniform_state", "morphological_change"]
            rationale = (
                "No paradigm metadata provided; low continuous motion energy "
                "indicates a slow morphological or static-deformation recording."
            )
            source = "motion_telemetry_only"
        else:
            assay_type = "unknown"
            confidence = 0.45
            objectives = ["summarize dominant behaviors"]
            target_features = ["track_presence", "motion_energy"]
            candidate_behaviors = ["active_bout", "immobility"]
            rationale = (
                "Insufficient context or visual paradigm confirmation; "
                "human confirmation or visual VLM discovery recommended."
            )
            source = (
                "motion_telemetry_only"
                if telemetry.temporal_regime != "unknown"
                else "fallback_unknown"
            )
        domain_taxa = "generic"
        camera_view = "top"
        subject_count = max(1, _safe_int(payload.get("num_animals"), default=1))
        has_objects = bool(payload.get("has_arena_objects", False))
        temporal_regime = (
            telemetry.temporal_regime
            if telemetry.temporal_regime != "unknown"
            else "episodic_behavioral"
        )

    needs_confirm = assay_type == "unknown" or float(confidence) < float(
        confirmation_threshold
    )

    preliminary = ParadigmSpec(
        assay_type=assay_type,
        confidence=round(float(confidence), 3),
        domain_taxa=domain_taxa,
        camera_view=camera_view,
        subject_count_estimate=int(subject_count),
        has_arena_objects=bool(has_objects),
        temporal_regime=temporal_regime,
        objectives=objectives,
        target_features=target_features,
        candidate_behaviors=candidate_behaviors,
        needs_user_confirmation=bool(needs_confirm),
        discovery_source=source,
        rationale=rationale,
        motion_telemetry=telemetry.to_dict(),
    )

    router_task = paradigm_spec_to_perception_task_spec(
        preliminary,
        telemetry,
        manual_label_budget=_safe_int(payload.get("manual_label_budget"), default=0),
        coat_identical=bool(payload.get("coat_identical", False)),
        has_cranial_implant_or_tether=bool(
            payload.get("has_cranial_implant_or_tether", False)
        ),
    )
    routing_plan = recommend_perception_representation(router_task)

    return ParadigmSpec(
        assay_type=preliminary.assay_type,
        confidence=preliminary.confidence,
        domain_taxa=preliminary.domain_taxa,
        camera_view=preliminary.camera_view,
        subject_count_estimate=preliminary.subject_count_estimate,
        has_arena_objects=preliminary.has_arena_objects,
        temporal_regime=preliminary.temporal_regime,
        objectives=preliminary.objectives,
        target_features=preliminary.target_features,
        candidate_behaviors=preliminary.candidate_behaviors,
        needs_user_confirmation=preliminary.needs_user_confirmation,
        discovery_source=preliminary.discovery_source,
        rationale=preliminary.rationale,
        routing_plan=routing_plan.to_dict(),
        motion_telemetry=preliminary.motion_telemetry,
    )


def _clean_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def _safe_int(value: Any, *, default: int) -> int:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    parsed = _coerce_safe_int(value, None, reject_bool=False)
    return parsed if parsed is not None and parsed >= 0 else default


def _safe_float(value: Any, *, default: float) -> float:
    from annolid.utils.coerce import safe_float as _coerce_safe_float

    return _coerce_safe_float(value, default, reject_bool=False)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


__all__ = [
    "PARADIGM_BY_ASSAY",
    "PARADIGM_TAXONOMY",
    "ParadigmTemplate",
    "VLMParadigmCallable",
    "build_paradigm_contact_sheet",
    "build_paradigm_discovery_prompt",
    "discover_visual_paradigm",
    "extract_visual_motion_telemetry",
    "normalize_paradigm_slug",
    "paradigm_spec_to_perception_task_spec",
    "select_motion_stratified_indices",
]
