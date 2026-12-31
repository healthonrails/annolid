"""Uncertainty-gated adaptive-scale boundary refinement and lossless ethogram hierarchy.

Addresses two recurring problems in automated behavioral timeline construction:
1. Fixed temporal refinement windows fail across disparate behavioral timescales
   (rapid sub-second strikes vs. slow morphological shifts) and waste VLM budget
   on sharp, unambiguous kinematic transitions.
2. Unconstrained semantic label merging silently destroys biologically critical
   contrasts (e.g., supported vs. unsupported rearing, novel vs. familiar object
   investigation, or agonistic vs. investigative social bouts).

This module provides:
- Adaptive timescale half-window estimation scaled to bout durations and regime.
- Deterministic local step-contrast boundary refinement with sharpness-gated
  optional VLM escalation and strict non-overlap / monotonicity invariants.
- Lossless two-level ethogram hierarchy with word-boundary taxonomy matching,
  protected biological contrast guardrails, and exact frame-conservation proofs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from annolid.domain.behavior_agent import (
    BehaviorSegment,
    BoundaryRefinementRecord,
    EthogramHierarchySummary,
    TrackArtifact,
)

logger = logging.getLogger(__name__)

VLMBoundaryCallable = Callable[
    [BehaviorSegment, str, list[int], np.ndarray | None],
    int | Mapping[str, Any] | None,
]
SemanticGrouperCallable = Callable[[list[str], str], Mapping[str, str]]

_COARSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "social_agonistic",
        re.compile(
            r"(?<![a-z0-9])(?:attack|attacking|aggression|aggression_bout|agonistic|"
            r"fight|fighting|fight_initiation|threat|bite|biting|slap_face|slap|lunge|"
            r"defensive_posture|chase|chasing)(?![a-z0-9])"
        ),
    ),
    (
        "social_reproductive",
        re.compile(
            r"(?<![a-z0-9])(?:mount|mounting|courtship|mating|copulation|"
            r"attempted_copulation|wing_extension|lordosis|intromission)(?![a-z0-9])"
        ),
    ),
    (
        "social_investigative",
        re.compile(
            r"(?<![a-z0-9])(?:sniff|sniffing|nose_to_nose|nose_to_nose_sniffing|"
            r"anogenital|anogenital_sniffing|nose_to_flank|approach|approaching|"
            r"follow|following|huddle|huddling|social_interaction|social_contact|"
            r"contact|pursuit|orientation|tapping)(?![a-z0-9])"
        ),
    ),
    (
        "postural_rearing",
        re.compile(
            r"(?<![a-z0-9])(?:rear|rearing|supported_rear|supported_rearing|"
            r"unsupported_rear|unsupported_rearing|wall_rear|wall_rearing|"
            r"stretch_attend|head_dip)(?![a-z0-9])"
        ),
    ),
    (
        "object_interaction",
        re.compile(
            r"(?<![a-z0-9])(?:novel_object|novel_object_investigation|"
            r"familiar_object|familiar_object_investigation|object_investigation|"
            r"object_interaction|object_manipulation|dig|digging|pecking|"
            r"reaching|grasping|tool_or_latch_manipulation)(?![a-z0-9])"
        ),
    ),
    (
        "self_maintenance",
        re.compile(
            r"(?<![a-z0-9])(?:groom|grooming|self_grooming|scratch|scratching|"
            r"eat|eating|drink|drinking|nesting)(?![a-z0-9])"
        ),
    ),
    (
        "immobility_rest",
        re.compile(
            r"(?<![a-z0-9])(?:freeze|freezing|immobile|immobility|still|rest|"
            r"resting|sleep|sleeping|idle|stationary|quiescence|floating|"
            r"disengagement|transient_disengagement)(?![a-z0-9])"
        ),
    ),
    (
        "locomotion_exploration",
        re.compile(
            r"(?<![a-z0-9])(?:walk|walking|run|running|run_away|retreat|withdrawal|"
            r"locomotion|explore|exploration|arena_exploration|center_exploration|"
            r"thigmotaxis|swim|swimming|directed_swimming|thigmotaxis_swim|"
            r"cruising|darting|shoaling|open_arm_entry|closed_arm_entry|"
            r"foraging|vigilance)(?![a-z0-9])"
        ),
    ),
    (
        "morphological_dynamics",
        re.compile(
            r"(?<![a-z0-9])(?:growth|steady_growth|leaf_expansion|phototropic_bending|"
            r"circumnutation|wilting|indented|indented_deformed|elongated|expanded|"
            r"morphological_change|uniform_static|compact_uniform|"
            r"expression_onset|expression_apex|expression_offset|neutral_baseline)(?![a-z0-9])"
        ),
    ),
)

# Biologically critical contrasts that must never be silently collapsed into one
# undifferentiated coarse bucket by an automated or LLM semantic grouper.
DEFAULT_PROTECTED_CONTRASTS: tuple[
    tuple[str, re.Pattern[str], re.Pattern[str]], ...
] = (
    (
        "agonistic_vs_investigative",
        re.compile(
            r"(?<![a-z0-9])(?:attack|aggression|fight|agonistic|bite|slap)(?![a-z0-9])"
        ),
        re.compile(
            r"(?<![a-z0-9])(?:sniff|sniffing|investigat|investigation|approach|huddle)(?![a-z0-9])"
        ),
    ),
    (
        "supported_vs_unsupported_rearing",
        re.compile(
            r"(?<![a-z0-9])(?:supported_rear|supported_rearing|wall_rear)(?![a-z0-9])"
        ),
        re.compile(
            r"(?<![a-z0-9])(?:unsupported_rear|unsupported_rearing|free_rear)(?![a-z0-9])"
        ),
    ),
    (
        "novel_vs_familiar_object",
        re.compile(r"(?<![a-z0-9])(?:novel_object|novel)(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])(?:familiar_object|familiar)(?![a-z0-9])"),
    ),
    (
        "open_vs_closed_arm",
        re.compile(r"(?<![a-z0-9])(?:open_arm|open_arm_entry)(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])(?:closed_arm|closed_arm_entry)(?![a-z0-9])"),
    ),
    (
        "reproductive_vs_agonistic",
        re.compile(
            r"(?<![a-z0-9])(?:mount|mounting|courtship|mating|copulation)(?![a-z0-9])"
        ),
        re.compile(r"(?<![a-z0-9])(?:attack|aggression|fight|agonistic)(?![a-z0-9])"),
    ),
)


@dataclass(frozen=True)
class BoundaryRefinementResult:
    segments: list[BehaviorSegment]
    records: list[BoundaryRefinementRecord]
    adaptive_half_window_frames: int
    escalated_count: int
    refined_boundary_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "segments": [seg.to_dict() for seg in self.segments],
            "records": [rec.to_dict() for rec in self.records],
            "adaptive_half_window_frames": int(self.adaptive_half_window_frames),
            "escalated_count": int(self.escalated_count),
            "refined_boundary_count": int(self.refined_boundary_count),
        }


def compute_adaptive_half_window(
    segments: Sequence[BehaviorSegment],
    *,
    fps: float = 30.0,
    temporal_regime: str = "episodic_behavioral",
    scale_fraction: float = 0.35,
) -> int:
    """Compute a timescale-adaptive refinement half-window in frames."""
    safe_fps = float(fps) if fps and fps > 0.0 else 30.0
    regime = str(temporal_regime or "episodic_behavioral").strip().lower()
    if regime == "fast_kinematic":
        min_f = max(2, int(round(0.15 * safe_fps)))
        max_f = max(min_f, int(round(0.60 * safe_fps)))
    elif regime == "slow_morphological":
        min_f = max(5, int(round(1.0 * safe_fps)))
        max_f = max(min_f, int(round(5.0 * safe_fps)))
    else:
        min_f = max(3, int(round(0.25 * safe_fps)))
        max_f = max(min_f, int(round(1.50 * safe_fps)))

    durations = [
        max(1, int(seg.end_frame) - int(seg.start_frame) + 1) for seg in segments
    ]
    if not durations:
        return min_f
    median_dur = float(np.median(durations))
    raw = int(round(max(0.05, float(scale_fraction)) * median_dur))
    return max(min_f, min(max_f, raw))


def compute_artifact_activity_signal(
    artifacts: Sequence[TrackArtifact],
    *,
    max_gap_frames: int = 5,
) -> dict[int, float]:
    """Derive a per-frame kinematic & event activity signal from track artifacts.

    Splits velocity/area deltas cleanly across non-contiguous frame gaps so
    missing frames never create false motion spikes.
    """
    if not artifacts:
        return {}

    per_frame: dict[int, float] = defaultdict(float)
    by_track: dict[str, list[TrackArtifact]] = defaultdict(list)

    for art in artifacts:
        fidx = int(art.frame_index)
        # Event/score contribution guarantees non-empty signal on event-only artifacts.
        base_pulse = 0.0
        if isinstance(art.meta, dict):
            if "motion_energy" in art.meta:
                base_pulse += max(0.0, _safe_float(art.meta.get("motion_energy"), 0.0))
            if "activity" in art.meta:
                base_pulse += max(0.0, _safe_float(art.meta.get("activity"), 0.0))
            if "count" in art.meta:
                base_pulse += max(0.0, _safe_float(art.meta.get("count"), 0.0))
        if art.score is not None:
            base_pulse += max(0.0, float(art.score))
        per_frame[fidx] = per_frame[fidx] + base_pulse

        track_key = str(art.track_id or art.label or "__default__")
        by_track[track_key].append(art)

    gap_limit = max(1, int(max_gap_frames))
    for track_rows in by_track.values():
        ordered = sorted(track_rows, key=lambda row: int(row.frame_index))
        prev_frame: int | None = None
        prev_centroid: tuple[float, float] | None = None
        prev_area: float | None = None
        for row in ordered:
            fidx = int(row.frame_index)
            centroid, area = _artifact_geometry(row)
            if (
                prev_frame is not None
                and 0 < (fidx - prev_frame) <= gap_limit
                and centroid is not None
                and prev_centroid is not None
            ):
                dt = float(fidx - prev_frame)
                dx = centroid[0] - prev_centroid[0]
                dy = centroid[1] - prev_centroid[1]
                speed = math.hypot(dx, dy) / dt
                scale = math.sqrt(max(area or prev_area or 100.0, 1.0))
                norm_speed = speed / scale
                area_delta = (
                    abs(area - prev_area) / (max(prev_area, 1.0) * dt)
                    if area is not None and prev_area is not None
                    else 0.0
                )
                per_frame[fidx] = per_frame[fidx] + norm_speed + area_delta
            prev_frame = fidx
            prev_centroid = centroid
            prev_area = area

    return dict(sorted(per_frame.items()))


def _artifact_geometry(
    artifact: TrackArtifact,
) -> tuple[tuple[float, float] | None, float | None]:
    if artifact.bbox_xyxy and len(artifact.bbox_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in artifact.bbox_xyxy]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = max(0.0, (x2 - x1) * (y2 - y1))
        return (cx, cy), area
    if isinstance(artifact.meta, dict) and isinstance(
        artifact.meta.get("polygon"), list
    ):
        pts = artifact.meta["polygon"]
        if len(pts) >= 3:
            xs = [
                float(p[0]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
            ys = [
                float(p[1]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
            if len(xs) >= 3:
                cx = float(np.mean(xs))
                cy = float(np.mean(ys))
                # Shoelace area
                x_arr = np.asarray(xs, dtype=np.float64)
                y_arr = np.asarray(ys, dtype=np.float64)
                area = 0.5 * abs(
                    float(
                        np.dot(x_arr, np.roll(y_arr, -1))
                        - np.dot(y_arr, np.roll(x_arr, -1))
                    )
                )
                return (cx, cy), area
    if artifact.keypoints:
        xs = [float(v[0]) for v in artifact.keypoints.values() if len(v) >= 2]
        ys = [float(v[1]) for v in artifact.keypoints.values() if len(v) >= 2]
        if xs:
            return (float(np.mean(xs)), float(np.mean(ys))), None
    return None, None


def _local_signal_window(
    signal_map: Mapping[int, float],
    *,
    win_lo: int,
    win_hi: int,
) -> np.ndarray:
    """Build a bounded O(window) signal slice without allocating full-recording arrays."""
    length = max(1, int(win_hi) - int(win_lo) + 1)
    arr = np.zeros(length, dtype=np.float64)
    for offset in range(length):
        val = signal_map.get(win_lo + offset)
        if val is not None and math.isfinite(float(val)):
            arr[offset] = float(val)
    return arr


def _infer_segment_signal_polarity(
    signal_map: Mapping[int, float],
    *,
    orig_start: int,
    orig_end: int,
    flank_frames: int,
) -> int:
    """Return ``-1`` for immobility/freezing dips (interior < exterior), else ``+1``."""
    flank = max(1, int(flank_frames))
    interior = [
        float(signal_map[f])
        for f in range(int(orig_start), int(orig_end) + 1)
        if f in signal_map and math.isfinite(float(signal_map[f]))
    ]
    exterior = [
        float(signal_map[f])
        for f in (
            *range(int(orig_start) - flank, int(orig_start)),
            *range(int(orig_end) + 1, int(orig_end) + flank + 1),
        )
        if f in signal_map and math.isfinite(float(signal_map[f]))
    ]
    if not interior or not exterior:
        return 1
    int_mean = float(np.mean(interior))
    ext_mean = float(np.mean(exterior))
    return -1 if int_mean < ext_mean else 1


def _step_contrast_for_boundary(
    signal_map: Mapping[int, float],
    *,
    candidate_lo: int,
    candidate_hi: int,
    boundary_type: str,
    contrast_radius: int,
    global_scale: float,
    polarity: int | None = None,
) -> tuple[int, float]:
    """Find best local step-contrast frame and normalized sharpness in [0, 1] in O(W)."""
    radius = max(1, int(contrast_radius))
    win_lo = int(candidate_lo) - radius
    win_hi = int(candidate_hi) + radius + 1
    local_arr = _local_signal_window(signal_map, win_lo=win_lo, win_hi=win_hi)
    n = len(local_arr)
    if not np.any(local_arr > 0.0):
        return int(candidate_lo), 0.0

    scores: list[tuple[int, float]] = []
    for frame in range(int(candidate_lo), int(candidate_hi) + 1):
        idx = frame - win_lo
        if idx < 0 or idx >= n:
            continue
        if boundary_type == "onset":
            left_slice = local_arr[max(0, idx - radius) : idx]
            right_slice = local_arr[idx : min(n, idx + radius)]
            left_mean = float(np.mean(left_slice)) if left_slice.size > 0 else 0.0
            right_mean = float(np.mean(right_slice)) if right_slice.size > 0 else 0.0
            contrast = right_mean - left_mean
        else:
            # Offset: frame is inclusive end of active bout, so activity drops after idx.
            pre_slice = local_arr[max(0, idx + 1 - radius) : idx + 1]
            post_slice = local_arr[min(n, idx + 1) : min(n, idx + 1 + radius)]
            pre_mean = float(np.mean(pre_slice)) if pre_slice.size > 0 else 0.0
            post_mean = float(np.mean(post_slice)) if post_slice.size > 0 else 0.0
            contrast = pre_mean - post_mean
        scores.append((frame, contrast))

    if not scores:
        return int(candidate_lo), 0.0

    mid_frame = (int(candidate_lo) + int(candidate_hi)) // 2
    if polarity is None:
        pos_frame, pos_val = max(
            scores,
            key=lambda item: (item[1], -abs(item[0] - mid_frame)),
        )
        neg_frame, neg_raw = min(
            scores,
            key=lambda item: (item[1], abs(item[0] - mid_frame)),
        )
        neg_val = -neg_raw
        if neg_val > pos_val and neg_val > 0.0:
            best_frame, best_val = neg_frame, neg_val
            vals = np.asarray([-s[1] for s in scores], dtype=np.float64)
        else:
            best_frame, best_val = pos_frame, pos_val
            vals = np.asarray([s[1] for s in scores], dtype=np.float64)
    else:
        sign = -1.0 if int(polarity) < 0 else 1.0
        signed = [(f, sign * c) for f, c in scores]
        best_frame, best_val = max(
            signed,
            key=lambda item: (item[1], -abs(item[0] - mid_frame)),
        )
        vals = np.asarray([s[1] for s in signed], dtype=np.float64)
    med = float(np.median(vals))
    std = float(np.std(vals))
    local_scale = max(float(np.std(local_arr)), float(global_scale), 1e-6)
    if best_val <= 0.0:
        return int(best_frame), 0.0
    snr = (best_val - med) / max(std, local_scale * 0.25, 1e-6)
    sharpness = float(1.0 - math.exp(-max(0.0, snr) * 0.65))
    return int(best_frame), round(max(0.0, min(1.0, sharpness)), 4)


def refine_segment_boundaries(
    segments: Sequence[BehaviorSegment],
    *,
    artifacts: Sequence[TrackArtifact] = (),
    frame_signal: Mapping[int, float] | Sequence[float] | None = None,
    fps: float = 30.0,
    temporal_regime: str = "episodic_behavioral",
    half_window_frames: int | None = None,
    sharpness_threshold: float = 0.55,
    confidence_threshold: float = 0.70,
    min_frame: int | None = None,
    max_frame: int | None = None,
    vlm_boundary_callable: VLMBoundaryCallable | None = None,
    boundary_frame_loader: Callable[[list[int]], np.ndarray | None] | None = None,
) -> BoundaryRefinementResult:
    """Refine onset/offset boundaries via adaptive signal step-contrast and optional VLM gating.

    Guarantees:
    - O(W) bounded memory per boundary regardless of video length or sparse frame gaps.
    - Monotonic bounds (``start_frame <= end_frame``) within valid frame range.
    - Symmetric non-overlapping bounds for originally disjoint same-label segments.
    - Complete audit trail via :class:`BoundaryRefinementRecord`.
    """
    if not segments:
        return BoundaryRefinementResult(
            segments=[],
            records=[],
            adaptive_half_window_frames=0,
            escalated_count=0,
            refined_boundary_count=0,
        )

    signal_map: dict[int, float] = {}
    if frame_signal is not None:
        if isinstance(frame_signal, Mapping):
            for k, v in frame_signal.items():
                val = _safe_float(v, math.nan)
                if math.isfinite(val):
                    try:
                        signal_map[int(k)] = val
                    except Exception:
                        continue
        else:
            for idx, v in enumerate(frame_signal):
                val = _safe_float(v, math.nan)
                if math.isfinite(val):
                    signal_map[idx] = val
    elif artifacts:
        signal_map = compute_artifact_activity_signal(artifacts)

    half_win = (
        max(1, int(half_window_frames))
        if half_window_frames is not None
        else compute_adaptive_half_window(
            segments, fps=fps, temporal_regime=temporal_regime
        )
    )

    # Normalize inverted start/end bounds up front without mutating caller inputs.
    norm_bounds: list[tuple[int, int]] = []
    for seg in segments:
        s_f = int(seg.start_frame)
        e_f = int(seg.end_frame)
        if e_f < s_f:
            s_f, e_f = e_f, s_f
        norm_bounds.append((s_f, e_f))

    all_frames = [
        *(b[0] for b in norm_bounds),
        *(b[1] for b in norm_bounds),
        *(int(k) for k in signal_map.keys()),
    ]
    global_lo = (
        int(min_frame) if min_frame is not None else max(0, min(all_frames) - half_win)
    )
    global_hi = int(max_frame) if max_frame is not None else max(all_frames) + half_win
    if global_hi < global_lo:
        global_hi = global_lo

    signal_vals = [v for v in signal_map.values() if v > 0.0]
    has_signal = bool(signal_vals)
    global_scale = float(np.std(signal_vals)) if len(signal_vals) >= 2 else 0.0
    contrast_radius = max(1, min(half_win, max(2, half_win // 2)))

    ordered_indices = sorted(
        range(len(segments)),
        key=lambda i: (norm_bounds[i][0], norm_bounds[i][1], i),
    )

    # Precompute next disjoint same-label onset so earlier bouts cannot encroach on later ones.
    next_disjoint_start: dict[int, int] = {}
    positions_by_label: dict[str, list[int]] = defaultdict(list)
    for pos in ordered_indices:
        label_key = str(segments[pos].label or "").strip().lower()
        positions_by_label[label_key].append(pos)
    for pos_list in positions_by_label.values():
        for idx, pos in enumerate(pos_list[:-1]):
            cur_end = norm_bounds[pos][1]
            for nxt_pos in pos_list[idx + 1 :]:
                nxt_start = norm_bounds[nxt_pos][0]
                if nxt_start > cur_end:
                    next_disjoint_start[pos] = nxt_start
                    break

    last_end_by_label: dict[str, int] = {}
    orig_last_end_by_label: dict[str, int] = {}
    refined_by_pos: dict[int, BehaviorSegment] = {}
    records: list[BoundaryRefinementRecord] = []
    escalated_count = 0
    refined_count = 0

    for pos in ordered_indices:
        seg = segments[pos]
        orig_start, orig_end = norm_bounds[pos]
        seg_conf = float(seg.confidence) if seg.confidence is not None else 0.5
        label_key = str(seg.label or "").strip().lower()

        was_disjoint_from_prev = (
            label_key in orig_last_end_by_label
            and orig_start > orig_last_end_by_label[label_key]
        )
        orig_last_end_by_label[label_key] = max(
            orig_last_end_by_label.get(label_key, orig_end), orig_end
        )

        # Compute symmetric non-overlapping legal search ranges.
        start_lo = max(global_lo, orig_start - half_win)
        if was_disjoint_from_prev and label_key in last_end_by_label:
            start_lo = max(start_lo, last_end_by_label[label_key] + 1)
        start_hi = min(global_hi, orig_end, orig_start + half_win)
        if start_lo > start_hi:
            start_lo = start_hi = max(global_lo, min(global_hi, orig_start))

        seg_polarity = (
            _infer_segment_signal_polarity(
                signal_map,
                orig_start=orig_start,
                orig_end=orig_end,
                flank_frames=max(contrast_radius, half_win),
            )
            if has_signal
            else 1
        )

        new_start, start_rec, start_esc = _refine_single_boundary(
            seg=seg,
            boundary_type="onset",
            original_frame=orig_start,
            cand_lo=start_lo,
            cand_hi=start_hi,
            signal_map=signal_map,
            has_signal=has_signal,
            global_scale=global_scale,
            contrast_radius=contrast_radius,
            half_win=half_win,
            seg_conf=seg_conf,
            sharpness_threshold=sharpness_threshold,
            confidence_threshold=confidence_threshold,
            vlm_boundary_callable=vlm_boundary_callable,
            boundary_frame_loader=boundary_frame_loader,
            polarity=seg_polarity,
        )

        end_lo = max(global_lo, new_start, orig_end - half_win)
        end_hi = min(global_hi, orig_end + half_win)
        if pos in next_disjoint_start:
            nxt_start = next_disjoint_start[pos]
            # Symmetric midpoint guard prevents earlier bout from crushing later bout.
            midpoint_cap = (orig_end + nxt_start - 1) // 2
            end_hi = min(end_hi, max(orig_end, midpoint_cap), nxt_start - 1)
        if end_lo > end_hi:
            end_lo = end_hi = max(new_start, min(global_hi, orig_end))

        new_end, end_rec, end_esc = _refine_single_boundary(
            seg=seg,
            boundary_type="offset",
            original_frame=orig_end,
            cand_lo=end_lo,
            cand_hi=end_hi,
            signal_map=signal_map,
            has_signal=has_signal,
            global_scale=global_scale,
            contrast_radius=contrast_radius,
            half_win=half_win,
            seg_conf=seg_conf,
            sharpness_threshold=sharpness_threshold,
            confidence_threshold=confidence_threshold,
            vlm_boundary_callable=vlm_boundary_callable,
            boundary_frame_loader=boundary_frame_loader,
            polarity=seg_polarity,
        )

        # Final hard safety clamp.
        new_start = max(global_lo, min(global_hi, int(new_start)))
        new_end = max(new_start, min(global_hi, int(new_end)))
        last_end_by_label[label_key] = max(
            last_end_by_label.get(label_key, new_end), new_end
        )

        if start_esc:
            escalated_count += 1
        if end_esc:
            escalated_count += 1
        if new_start != orig_start:
            refined_count += 1
        if new_end != orig_end:
            refined_count += 1

        records.extend([start_rec, end_rec])
        merged_meta = dict(seg.meta)
        merged_meta["boundary_refinement"] = {
            "original_start_frame": orig_start,
            "original_end_frame": orig_end,
            "delta_start_frames": new_start - orig_start,
            "delta_end_frames": new_end - orig_end,
            "onset_sharpness": start_rec.sharpness_score,
            "offset_sharpness": end_rec.sharpness_score,
            "onset_method": start_rec.method,
            "offset_method": end_rec.method,
        }
        refined_by_pos[pos] = BehaviorSegment(
            segment_id=seg.segment_id,
            label=seg.label,
            start_frame=new_start,
            end_frame=new_end,
            confidence=seg.confidence,
            rationale=seg.rationale,
            sub_events=list(seg.sub_events),
            meta=merged_meta,
        )

    refined_segments = [refined_by_pos[i] for i in range(len(segments))]
    return BoundaryRefinementResult(
        segments=refined_segments,
        records=records,
        adaptive_half_window_frames=int(half_win),
        escalated_count=int(escalated_count),
        refined_boundary_count=int(refined_count),
    )


def _refine_single_boundary(
    *,
    seg: BehaviorSegment,
    boundary_type: str,
    original_frame: int,
    cand_lo: int,
    cand_hi: int,
    signal_map: Mapping[int, float],
    has_signal: bool,
    global_scale: float,
    contrast_radius: int,
    half_win: int,
    seg_conf: float,
    sharpness_threshold: float,
    confidence_threshold: float,
    vlm_boundary_callable: VLMBoundaryCallable | None,
    boundary_frame_loader: Callable[[list[int]], np.ndarray | None] | None,
    polarity: int = 1,
) -> tuple[int, BoundaryRefinementRecord, bool]:
    if has_signal:
        best_frame, sharpness = _step_contrast_for_boundary(
            signal_map,
            candidate_lo=cand_lo,
            candidate_hi=cand_hi,
            boundary_type=boundary_type,
            contrast_radius=contrast_radius,
            global_scale=global_scale,
            polarity=polarity,
        )
    else:
        best_frame, sharpness = original_frame, 0.0

    needs_escalation = sharpness < float(sharpness_threshold) or seg_conf < float(
        confidence_threshold
    )
    escalated = False
    chosen_frame = original_frame
    method = "unchanged_no_signal"
    rationale = "No sharp signal step found; kept original boundary."

    if has_signal and not needs_escalation:
        chosen_frame = best_frame
        method = "local_step_contrast"
        rationale = (
            f"Snapped {boundary_type} via local step contrast "
            f"(sharpness={sharpness:.3f} >= {sharpness_threshold:.2f}, "
            f"conf={seg_conf:.2f} >= {confidence_threshold:.2f})."
        )
    elif needs_escalation and vlm_boundary_callable is not None:
        escalated = True
        window_frames = _sample_window_frames(cand_lo, cand_hi, max_frames=6)
        grid = boundary_frame_loader(window_frames) if boundary_frame_loader else None
        try:
            raw_vlm = vlm_boundary_callable(seg, boundary_type, window_frames, grid)
            vlm_frame, vlm_rationale = _parse_vlm_boundary(raw_vlm)
            if vlm_frame is not None:
                chosen_frame = max(cand_lo, min(cand_hi, int(vlm_frame)))
                method = "vlm_transition_filmstrip"
                rationale = (
                    vlm_rationale
                    or f"Refined {boundary_type} via uncertainty-gated VLM inspection."
                )
            else:
                chosen_frame = (
                    best_frame if has_signal and sharpness > 0.25 else original_frame
                )
                method = "vlm_abstained_local_fallback"
                rationale = "VLM callback returned no frame; kept local fallback."
        except Exception as exc:
            chosen_frame = (
                best_frame if has_signal and sharpness > 0.25 else original_frame
            )
            method = "vlm_error_local_fallback"
            rationale = f"VLM callback failed ({exc}); kept local fallback."
    elif has_signal and sharpness >= float(sharpness_threshold):
        chosen_frame = best_frame
        method = "local_step_contrast_offline"
        rationale = (
            f"Snapped {boundary_type} offline via sharp step contrast "
            f"(sharpness={sharpness:.3f}, no VLM attached for low-confidence check)."
        )
    elif has_signal and sharpness >= 0.35:
        chosen_frame = best_frame
        method = "local_step_contrast_low_snr"
        rationale = (
            f"Adjusted {boundary_type} offline via step contrast "
            f"(sharpness={sharpness:.3f}, no VLM attached)."
        )

    chosen_frame = max(cand_lo, min(cand_hi, int(chosen_frame)))
    record = BoundaryRefinementRecord(
        segment_id=seg.segment_id,
        boundary_type=boundary_type,  # type: ignore[arg-type]
        original_frame=int(original_frame),
        refined_frame=int(chosen_frame),
        delta_frames=int(chosen_frame - original_frame),
        search_half_window_frames=int(half_win),
        sharpness_score=float(sharpness),
        method=method,
        escalated_to_vlm=bool(escalated),
        rationale=rationale,
    )
    return chosen_frame, record, escalated


def _sample_window_frames(lo: int, hi: int, *, max_frames: int = 6) -> list[int]:
    if hi <= lo:
        return [int(lo)]
    total = hi - lo + 1
    k = max(2, min(int(max_frames), total))
    return sorted({lo + int(round(i * (total - 1) / float(k - 1))) for i in range(k)})


def _parse_vlm_boundary(
    raw: int | Mapping[str, Any] | None,
) -> tuple[int | None, str]:
    if raw is None:
        return None, ""
    if isinstance(raw, (int, np.integer)):
        return int(raw), ""
    if isinstance(raw, Mapping):
        frame_val = raw.get("refined_frame", raw.get("frame"))
        rationale = str(raw.get("rationale") or "").strip()
        try:
            return (int(frame_val) if frame_val is not None else None), rationale
        except Exception:
            return None, rationale
    return None, ""


def classify_coarse_ethogram_domain(fine_label: str) -> str:
    """Map a fine behavior label to a canonical coarse ethological domain."""
    normalized = re.sub(r"[\s\-]+", "_", str(fine_label or "").strip().lower()).strip(
        "_"
    )
    if not normalized:
        return "other"
    for domain, pattern in _COARSE_PATTERNS:
        if pattern.search(normalized):
            return domain
    return "other"


def _violates_protected_contrast(
    label_a: str,
    label_b: str,
    protected_contrasts: Sequence[tuple[str, re.Pattern[str], re.Pattern[str]]],
) -> str | None:
    na = re.sub(r"[\s\-]+", "_", label_a.strip().lower())
    nb = re.sub(r"[\s\-]+", "_", label_b.strip().lower())
    if na == nb:
        return None
    for contrast_name, pat_left, pat_right in protected_contrasts:
        a_left = bool(pat_left.search(na))
        a_right = bool(pat_right.search(na))
        b_left = bool(pat_left.search(nb))
        b_right = bool(pat_right.search(nb))
        if (a_left and b_right and not a_right and not b_left) or (
            a_right and b_left and not a_left and not b_right
        ):
            return contrast_name
    return None


def build_ethogram_hierarchy(
    segments: Sequence[BehaviorSegment],
    *,
    assay_type: str = "unknown",
    custom_mapping: Mapping[str, str] | None = None,
    semantic_grouper: SemanticGrouperCallable | None = None,
    enforce_protected_contrasts: bool = True,
    protected_contrasts: Sequence[tuple[str, re.Pattern[str], re.Pattern[str]]] = (
        DEFAULT_PROTECTED_CONTRASTS
    ),
) -> tuple[list[BehaviorSegment], EthogramHierarchySummary]:
    """Build a lossless two-level ethogram hierarchy with biological contrast guardrails.

    Preserves every segment's original ``label`` (fine level), attaches
    ``meta["ethogram_hierarchy"] = {"fine_label": ..., "coarse_category": ...}``,
    validates any proposed grouping against ``protected_contrasts``, and verifies
    exact frame conservation between fine and coarse totals.
    """
    if not segments:
        return [], EthogramHierarchySummary(conservation_verified=True)

    unique_labels = sorted(
        {str(seg.label or "unknown").strip() or "unknown" for seg in segments}
    )
    proposed: dict[str, str] = {
        lbl: classify_coarse_ethogram_domain(lbl) for lbl in unique_labels
    }

    if semantic_grouper is not None:
        try:
            llm_map = semantic_grouper(list(unique_labels), str(assay_type))
            if isinstance(llm_map, Mapping):
                for lbl in unique_labels:
                    cand = str(llm_map.get(lbl) or "").strip()
                    if cand:
                        proposed[lbl] = re.sub(r"[\s\-]+", "_", cand.lower()).strip("_")
        except Exception:
            logger.debug(
                "Semantic ethogram grouper failed; falling back to lexical taxonomy.",
                exc_info=True,
            )

    if custom_mapping:
        lower_lookup = {lbl.lower(): lbl for lbl in proposed}
        for lbl, coarse in custom_mapping.items():
            key = str(lbl or "").strip()
            resolved_key = key if key in proposed else lower_lookup.get(key.lower(), "")
            val = re.sub(r"[\s\-]+", "_", str(coarse or "").strip().lower()).strip("_")
            if resolved_key and val:
                proposed[resolved_key] = val

    override_labels: set[str] = set()
    if semantic_grouper is not None:
        override_labels.update(unique_labels)
    if custom_mapping:
        lower_lookup = {lbl.lower(): lbl for lbl in proposed}
        for lbl in custom_mapping:
            key = str(lbl or "").strip()
            resolved_key = key if key in proposed else lower_lookup.get(key.lower(), "")
            if resolved_key:
                override_labels.add(resolved_key)

    rejected_merges: list[dict[str, Any]] = []
    if enforce_protected_contrasts:
        # Check every coarse bucket for colliding protected contrast pairs.
        by_coarse: dict[str, list[str]] = defaultdict(list)
        for lbl, coarse in proposed.items():
            by_coarse[coarse].append(lbl)

        for coarse, members in sorted(by_coarse.items()):
            if len(members) < 2:
                continue
            colliding_labels: set[str] = set()
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    contrast = _violates_protected_contrast(
                        members[i], members[j], protected_contrasts
                    )
                    if contrast is not None:
                        colliding_labels.add(members[i])
                        colliding_labels.add(members[j])
                        source_kind = (
                            "proposed_override"
                            if (
                                members[i] in override_labels
                                or members[j] in override_labels
                            )
                            else "default_taxonomy_guard"
                        )
                        rejected_merges.append(
                            {
                                "contrast": contrast,
                                "proposed_coarse": coarse,
                                "labels": [members[i], members[j]],
                                "source": source_kind,
                                "action": "split_preserved_fine_subcategories",
                            }
                        )
            used_sub: dict[str, int] = defaultdict(int)
            for lbl in sorted(colliding_labels):
                slug = re.sub(r"[^a-z0-9]+", "_", lbl.lower()).strip("_") or "fine"
                used_sub[slug] += 1
                unique_slug = (
                    slug if used_sub[slug] == 1 else f"{slug}_{used_sub[slug]}"
                )
                proposed[lbl] = f"{coarse}:{unique_slug}"

    fine_totals: dict[str, int] = defaultdict(int)
    coarse_totals: dict[str, int] = defaultdict(int)
    coarse_bouts: dict[str, int] = defaultdict(int)
    annotated_segments: list[BehaviorSegment] = []

    for seg in segments:
        fine_lbl = str(seg.label or "unknown").strip() or "unknown"
        coarse_lbl = proposed.get(fine_lbl, "other")
        s_f = int(seg.start_frame)
        e_f = int(seg.end_frame)
        if e_f < s_f:
            s_f, e_f = e_f, s_f
        dur = e_f - s_f + 1
        fine_totals[fine_lbl] += dur
        coarse_totals[coarse_lbl] += dur
        coarse_bouts[coarse_lbl] += 1

        meta = dict(seg.meta)
        meta["ethogram_hierarchy"] = {
            "fine_label": fine_lbl,
            "coarse_category": coarse_lbl,
        }
        annotated_segments.append(
            BehaviorSegment(
                segment_id=seg.segment_id,
                label=seg.label,
                start_frame=s_f,
                end_frame=e_f,
                confidence=seg.confidence,
                rationale=seg.rationale,
                sub_events=list(seg.sub_events),
                meta=meta,
            )
        )

    total_fine = sum(fine_totals.values())
    total_coarse = sum(coarse_totals.values())
    conservation_ok = total_fine == total_coarse
    coarse_fractions = (
        {
            k: round(float(v) / float(total_coarse), 4)
            for k, v in sorted(coarse_totals.items())
        }
        if total_coarse > 0
        else {}
    )

    summary = EthogramHierarchySummary(
        fine_to_coarse=dict(sorted(proposed.items())),
        fine_frame_totals=dict(sorted(fine_totals.items())),
        coarse_frame_totals=dict(sorted(coarse_totals.items())),
        coarse_bout_counts=dict(sorted(coarse_bouts.items())),
        coarse_fractions=coarse_fractions,
        conservation_verified=conservation_ok,
        rejected_merges=rejected_merges,
    )
    return annotated_segments, summary


def load_behavior_segments_from_file(path: str | Path) -> list[BehaviorSegment]:
    """Load behavior segments from a JSON list, ``{"segments": [...]}`` object, or NDJSON."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Segments file not found: {resolved}")

    raw_text = resolved.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    raw_rows: list[dict[str, Any]] = []
    if raw_text.startswith("["):
        loaded = json.loads(raw_text)
        if not isinstance(loaded, list):
            raise ValueError("Expected JSON array of behavior segments.")
        raw_rows = [row for row in loaded if isinstance(row, dict)]
    elif raw_text.startswith("{"):
        loaded = json.loads(raw_text)
        if isinstance(loaded, dict) and isinstance(loaded.get("segments"), list):
            raw_rows = [row for row in loaded["segments"] if isinstance(row, dict)]
        elif isinstance(loaded, dict) and "start_frame" in loaded:
            raw_rows = [loaded]
        else:
            raise ValueError(
                "JSON object must contain a 'segments' list or a single segment payload."
            )
    else:
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid NDJSON on line {lineno}: {exc}") from exc
            if isinstance(parsed, dict):
                raw_rows.append(parsed)

    return parse_behavior_segment_dicts(raw_rows)


def parse_behavior_segment_dicts(
    raw_rows: Sequence[Mapping[str, Any]],
) -> list[BehaviorSegment]:
    """Convert raw dict payloads into validated :class:`BehaviorSegment` objects."""
    segments: list[BehaviorSegment] = []
    for idx, row in enumerate(raw_rows, start=1):
        start_f = int(row.get("start_frame", 0))
        end_f = int(row.get("end_frame", start_f))
        if end_f < start_f:
            start_f, end_f = end_f, start_f
        conf_val = row.get("confidence")
        conf = _safe_float(conf_val, math.nan) if conf_val is not None else None
        if conf is not None and not math.isfinite(conf):
            conf = None
        segments.append(
            BehaviorSegment(
                segment_id=str(row.get("segment_id") or f"seg_{idx:04d}"),
                label=str(row.get("label") or "unknown").strip() or "unknown",
                start_frame=start_f,
                end_frame=end_f,
                confidence=conf,
                rationale=(
                    str(row["rationale"]) if row.get("rationale") is not None else None
                ),
                meta=(dict(row["meta"]) if isinstance(row.get("meta"), dict) else {}),
            )
        )
    return segments


def _safe_float(value: Any, default: float) -> float:
    from annolid.utils.coerce import safe_float as _coerce_safe_float

    return _coerce_safe_float(value, default, reject_bool=False)


__all__ = [
    "BoundaryRefinementResult",
    "DEFAULT_PROTECTED_CONTRASTS",
    "SemanticGrouperCallable",
    "VLMBoundaryCallable",
    "build_ethogram_hierarchy",
    "classify_coarse_ethogram_domain",
    "compute_adaptive_half_window",
    "compute_artifact_activity_signal",
    "load_behavior_segments_from_file",
    "parse_behavior_segment_dicts",
    "refine_segment_boundaries",
]
