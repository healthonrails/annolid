from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from annolid.postprocessing._identity_common import (
    TRACK_ID_KEYS,
    ShapeGeometry,
    angle_delta,
    bbox_iou,
    compute_shape_geometry,
    distance,
    frame_number_from_name,
    is_whole_instance_shape,
    load_annotation_frames,
    normalize_frame_bounds,
    normalize_id,
    normalize_text,
    partition_parent_remaps,
    persist_updated_frames,
    point_xy,
    polygon_area,
    remap_child_shapes,
    safe_float,
    shape_instance_label,
    shape_points,
    shape_track_id,
    shift_bbox,
    write_json_atomic,
)
from annolid.postprocessing.identity_governor import (
    IdentityCorrection,
    IdentityGovernorResult,
    merge_contiguous_corrections,
)


_TRACK_ID_KEYS = TRACK_ID_KEYS
_DISTANCE_WEIGHT = 0.35
_VELOCITY_WEIGHT = 0.25
_OVERLAP_WEIGHT = 0.20
_AREA_WEIGHT = 0.12
_ORIENTATION_WEIGHT = 0.08
_MATCH_COST_CAP = 3.0
_MAX_OBSERVED_HISTORY = 16
_CUTIE_RECOVERY_NOTE_TOKENS = (
    "recovered",
    "filled_from_previous",
    "fallback_previous_mask",
    "repaired_bad_shape",
    "frame_sized_artifact",
    "recovery_backoff",
)


# Backward-compatible internal helper aliases.
_normalize_text = normalize_text
_frame_number_from_name = frame_number_from_name
_safe_float = safe_float
_point_xy = point_xy
_shape_points = shape_points
_polygon_area = polygon_area
_distance = distance
_bbox_iou = bbox_iou
_shift_bbox = shift_bbox
_angle_delta = angle_delta
_shape_instance_label = shape_instance_label
_write_json_atomic = write_json_atomic


@dataclass(frozen=True)
class _ShapeFeatures:
    centroid: tuple[float, float] | None
    area: float
    bbox: tuple[float, float, float, float] | None
    orientation: float | None

    @classmethod
    def from_geometry(cls, geom: ShapeGeometry) -> "_ShapeFeatures":
        return cls(
            centroid=geom.centroid,
            area=geom.area,
            bbox=geom.bbox,
            orientation=geom.orientation,
        )


@dataclass(frozen=True)
class _TrackState:
    track_id: str
    previous: _ShapeFeatures
    predicted_centroid: tuple[float, float] | None
    motion_bbox: tuple[float, float, float, float] | None


def _shape_centroid(shape: Mapping[str, Any]) -> tuple[float, float] | None:
    return compute_shape_geometry(shape).centroid


def _shape_features(shape: Mapping[str, Any]) -> _ShapeFeatures:
    return _ShapeFeatures.from_geometry(compute_shape_geometry(shape))


def _shape_track_id(shape: Mapping[str, Any]) -> str:
    return shape_track_id(shape, fallback_to_label=True)


def _shape_source(shape: Mapping[str, Any]) -> str:
    source = shape.get("annotation_source")
    if source is not None:
        return normalize_text(source).lower()
    other = shape.get("other_data")
    if isinstance(other, Mapping) and other.get("annotation_source") is not None:
        return normalize_text(other.get("annotation_source")).lower()
    description = shape.get("description")
    if isinstance(description, str) and description.strip():
        token = description.split(";", 1)[0].split(":", 1)[0].strip().lower()
        if token in {
            "grounding_sam",
            "cutie",
            "cutie_vos",
            "cutie_vos_segment",
            "dinokpseg",
            "sam3",
        }:
            return token
    flags = shape.get("flags")
    if isinstance(flags, Mapping) and any(
        normalize_id(flags.get(key)) for key in TRACK_ID_KEYS
    ):
        return "propagated_instance"
    return ""


def _shape_note(shape: Mapping[str, Any]) -> str:
    notes: list[str] = []
    description = shape.get("description")
    if isinstance(description, str) and description.strip():
        notes.append(description.strip())
    other = shape.get("other_data")
    if isinstance(other, Mapping):
        note = other.get("note")
        if isinstance(note, str) and note.strip():
            notes.append(note.strip())
    flags = shape.get("flags")
    if isinstance(flags, Mapping):
        note = flags.get("note")
        if isinstance(note, str) and note.strip():
            notes.append(note.strip())
    return "; ".join(notes)


def _has_cutie_recovery_note(shape: Mapping[str, Any]) -> bool:
    note = _shape_note(shape).lower()
    return any(token in note for token in _CUTIE_RECOVERY_NOTE_TOKENS)


def _is_temporal_track_shape(shape: Mapping[str, Any]) -> bool:
    if not is_whole_instance_shape(shape, allow_point=False):
        return False
    if _shape_centroid(shape) is None:
        return False
    if not _shape_track_id(shape):
        return False
    if _shape_source(shape):
        return True
    shape_type = normalize_text(shape.get("shape_type")).lower()
    return shape_type in {"polygon", "rectangle", "circle", "mask"}


@dataclass(frozen=True)
class _TrackTemplate:
    track_id: str
    label: str
    instance_label: str
    group_id: Any
    top_level_ids: dict[str, Any] = field(default_factory=dict)
    flag_ids: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, Any] = field(default_factory=dict)


def _track_template_from_shape(shape: Mapping[str, Any]) -> _TrackTemplate:
    flags = (
        dict(shape.get("flags") or {})
        if isinstance(shape.get("flags"), Mapping)
        else {}
    )
    return _TrackTemplate(
        track_id=_shape_track_id(shape),
        label=normalize_text(shape.get("label")),
        instance_label=shape_instance_label(shape),
        group_id=shape.get("group_id"),
        top_level_ids={
            key: shape.get(key)
            for key in TRACK_ID_KEYS
            if normalize_id(shape.get(key)) != ""
        },
        flag_ids={
            key: flags.get(key)
            for key in TRACK_ID_KEYS
            if normalize_id(flags.get(key)) != ""
        },
        flags=flags,
    )


def _track_template_with_id(shape: Mapping[str, Any], track_id: str) -> _TrackTemplate:
    template = _track_template_from_shape(shape)
    flags = dict(template.flags)
    flags.setdefault("track_id", track_id)
    return _TrackTemplate(
        track_id=track_id,
        label=template.label,
        instance_label=template.instance_label or track_id,
        group_id=template.group_id,
        top_level_ids=dict(template.top_level_ids),
        flag_ids={**template.flag_ids, "track_id": track_id},
        flags=flags,
    )


def _apply_track_template(
    shape: Mapping[str, Any],
    template: _TrackTemplate,
    *,
    reason: str,
) -> dict[str, Any]:
    updated = dict(shape)
    if template.label:
        updated["label"] = template.label
    if template.instance_label:
        if "instance_label" in updated or "instance_name" not in updated:
            updated["instance_label"] = template.instance_label
        if normalize_text(updated.get("instance_name")):
            updated["instance_name"] = template.instance_label
    if template.group_id is not None:
        updated["group_id"] = template.group_id
    for key, value in template.top_level_ids.items():
        updated[key] = value

    flags = (
        dict(updated.get("flags") or {})
        if isinstance(updated.get("flags"), Mapping)
        else {}
    )
    for key, value in template.flag_ids.items():
        flags[key] = value
    if template.track_id:
        flags.setdefault("track_id", template.track_id)
    if template.instance_label:
        flags["instance_label"] = template.instance_label
    flags["annolid_correction"] = reason
    updated["flags"] = flags
    return updated


def _candidate_shapes(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    shapes = record.get("shapes")
    if not isinstance(shapes, list):
        return []
    return [dict(shape) for shape in shapes if isinstance(shape, dict)]


def _temporal_track_shapes(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        shape for shape in _candidate_shapes(record) if _is_temporal_track_shape(shape)
    ]


def _deduplicate_shapes_by_id(shapes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for shape in shapes:
        tid = _shape_track_id(shape)
        if not tid or tid in seen:
            continue
        seen.add(tid)
        unique.append(shape)
    return unique


def _choose_reference_templates(
    records: Sequence[tuple[int, Path, dict[str, Any]]],
    *,
    start_frame: int,
    expected_instance_count: int | None,
) -> dict[str, _TrackTemplate]:
    """Select the earliest clean reference frame to anchor known track identities."""
    ordered = sorted(records, key=lambda item: item[0])
    clean_no_recovery: list[dict[str, Any]] | None = None
    clean_any: list[dict[str, Any]] | None = None
    fallback_best: list[dict[str, Any]] = []
    fallback_unique_best: list[dict[str, Any]] = []

    for frame, _path, record in ordered:
        if frame < start_frame:
            continue
        shapes = _temporal_track_shapes(record)
        if not shapes:
            continue
        raw_ids = [_shape_track_id(shape) for shape in shapes]
        unique_shapes = _deduplicate_shapes_by_id(shapes)
        has_duplicates = len(unique_shapes) != len(shapes)
        has_recovery = any(_has_cutie_recovery_note(shape) for shape in shapes)
        meets_expected = expected_instance_count is None or (
            len(unique_shapes) >= expected_instance_count
        )

        if meets_expected and not has_duplicates:
            selected = (
                unique_shapes[:expected_instance_count]
                if expected_instance_count
                else unique_shapes
            )
            if not has_recovery:
                clean_no_recovery = selected
                break
            if clean_any is None:
                clean_any = selected

        if len(unique_shapes) > len(fallback_unique_best):
            fallback_unique_best = (
                unique_shapes[:expected_instance_count]
                if expected_instance_count
                else unique_shapes
            )
        if (
            expected_instance_count is not None
            and len(shapes) >= expected_instance_count
        ):
            if not fallback_best or len(fallback_best) < expected_instance_count:
                fallback_best = shapes[:expected_instance_count]
        elif len(shapes) > len(fallback_best):
            fallback_best = shapes

    chosen = clean_no_recovery or clean_any
    if chosen is None:
        if (
            expected_instance_count is not None
            and len(fallback_unique_best) < expected_instance_count
            and len(fallback_best) >= expected_instance_count
        ):
            chosen = fallback_best
        else:
            chosen = fallback_unique_best or fallback_best

    templates: dict[str, _TrackTemplate] = {}
    raw_ids = [_shape_track_id(shape) for shape in chosen]
    id_counts = Counter(raw_ids)
    duplicate_ids = {tid for tid, cnt in id_counts.items() if cnt > 1}
    for idx, shape in enumerate(chosen):
        raw_id = _shape_track_id(shape)
        if not raw_id or raw_id in duplicate_ids:
            template = _track_template_with_id(shape, f"track_{idx + 1}")
        else:
            template = _track_template_from_shape(shape)
        if template.track_id:
            templates[template.track_id] = template
    return templates


def _predict_centroid(
    history: Sequence[tuple[int, _ShapeFeatures]],
    *,
    frame_number: int,
    max_extrapolation_frames: int | None = None,
) -> tuple[float, float] | None:
    if not history:
        return None
    last_frame, last_features = history[-1]
    last_centroid = last_features.centroid
    if last_centroid is None:
        return None

    for idx in range(len(history) - 2, -1, -1):
        prev_frame, prev_features = history[idx]
        prev_centroid = prev_features.centroid
        frame_delta = int(last_frame) - int(prev_frame)
        if prev_centroid is None or frame_delta <= 0:
            continue
        step_x = (last_centroid[0] - prev_centroid[0]) / float(frame_delta)
        step_y = (last_centroid[1] - prev_centroid[1]) / float(frame_delta)
        current_delta = max(0, int(frame_number) - int(last_frame))
        if (
            max_extrapolation_frames is not None
            and current_delta > max_extrapolation_frames
        ):
            current_delta = max_extrapolation_frames
        return (
            last_centroid[0] + step_x * float(current_delta),
            last_centroid[1] + step_y * float(current_delta),
        )
    return last_centroid


def _build_track_state(
    track_id: str,
    history: Sequence[tuple[int, _ShapeFeatures]],
    *,
    frame_number: int,
    max_extrapolation_frames: int | None = None,
) -> _TrackState | None:
    if not history:
        return None
    _last_frame, previous = history[-1]
    predicted_centroid = _predict_centroid(
        history,
        frame_number=frame_number,
        max_extrapolation_frames=max_extrapolation_frames,
    )
    motion_bbox = previous.bbox
    if (
        previous.bbox is not None
        and previous.centroid is not None
        and predicted_centroid is not None
    ):
        motion_bbox = shift_bbox(
            previous.bbox,
            dx=predicted_centroid[0] - previous.centroid[0],
            dy=predicted_centroid[1] - previous.centroid[1],
        )
    return _TrackState(
        track_id=str(track_id),
        previous=previous,
        predicted_centroid=predicted_centroid,
        motion_bbox=motion_bbox,
    )


def _normalized_distance(
    distance_val: float | None, max_match_distance: float
) -> float:
    if distance_val is None:
        return _MATCH_COST_CAP
    if distance_val == 0.0:
        return 0.0
    if max_match_distance <= 0.0:
        return _MATCH_COST_CAP
    return min(float(distance_val) / float(max_match_distance), _MATCH_COST_CAP)


def _area_penalty(current_area: float, previous_area: float) -> float:
    if current_area <= 0.0 or previous_area <= 0.0:
        return 1.0
    return min(abs(math.log(current_area / previous_area)), _MATCH_COST_CAP)


def _match_cost(
    current: _ShapeFeatures,
    state: _TrackState,
    *,
    max_match_distance: float,
) -> float | None:
    distance_to_last = distance(current.centroid, state.previous.centroid)
    distance_to_prediction = distance(current.centroid, state.predicted_centroid)

    distances = [
        value
        for value in (distance_to_last, distance_to_prediction)
        if value is not None
    ]
    if not distances:
        return None
    if min(distances) > max_match_distance:
        return None

    overlap = bbox_iou(current.bbox, state.motion_bbox)
    overlap_penalty = 1.0 if overlap is None else 1.0 - overlap
    angle_penalty = angle_delta(current.orientation, state.previous.orientation)
    orientation_penalty = (
        1.0 if angle_penalty is None else min(angle_penalty / (math.pi * 0.5), 1.0)
    )

    return float(
        _DISTANCE_WEIGHT * _normalized_distance(distance_to_last, max_match_distance)
        + _VELOCITY_WEIGHT
        * _normalized_distance(distance_to_prediction, max_match_distance)
        + _OVERLAP_WEIGHT * min(max(overlap_penalty, 0.0), 1.0)
        + _AREA_WEIGHT * _area_penalty(current.area, state.previous.area)
        + _ORIENTATION_WEIGHT * orientation_penalty
    )


def _solve_global_assignment(
    cost_matrix: Sequence[Sequence[float | None]],
) -> list[tuple[int, int]]:
    """Return optimal ``(track_idx, shape_idx)`` pairs maximizing match count, then minimizing cost.

    Uses a polynomial-time ``O(T^2 * (S + T))`` pure-Python Kuhn-Munkres (Hungarian)
    solver with zero external dependencies, scaling cleanly to arbitrary animal counts.
    """
    n_tracks = len(cost_matrix)
    if n_tracks == 0:
        return []
    n_shapes = max((len(row) for row in cost_matrix), default=0)
    if n_shapes <= 0:
        return []

    min_finite_cost = math.inf
    max_finite_cost = -math.inf
    for row in cost_matrix:
        for val in row:
            if val is not None:
                fval = float(val)
                if fval < min_finite_cost:
                    min_finite_cost = fval
                if fval > max_finite_cost:
                    max_finite_cost = fval
    if not math.isfinite(min_finite_cost):
        return []
    shift = -min_finite_cost if min_finite_cost < 0.0 else 0.0
    shifted_max = max(0.0, max_finite_cost + shift)

    # Transpose when n_tracks > n_shapes so the outer loop runs over min(T, S).
    transposed = n_tracks > n_shapes
    if transposed:
        n_rows, n_cols_real = n_shapes, n_tracks
    else:
        n_rows, n_cols_real = n_tracks, n_shapes

    # Any real match strictly beats leaving a row unmatched, while dummy unmatched
    # columns strictly beat forbidden (None) edges.
    unmatched_cost = (n_rows + 1) * (shifted_max + 1.0) + 1.0
    forbidden_cost = (n_rows + 2) * unmatched_cost * 10.0
    m_cols = n_cols_real + n_rows

    # 1-indexed cost table: real columns 1..n_cols_real, dummy columns n_cols_real+1..m_cols.
    table: list[list[float]] = [[0.0] * (m_cols + 1)]
    for r in range(n_rows):
        row_costs = [0.0] + [forbidden_cost] * n_cols_real + [unmatched_cost] * n_rows
        for c in range(n_cols_real):
            raw = (
                cost_matrix[c][r]
                if transposed
                else (cost_matrix[r][c] if c < len(cost_matrix[r]) else None)
            )
            if raw is not None:
                row_costs[c + 1] = float(raw) + shift
        table.append(row_costs)

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (m_cols + 1)
    p = [0] * (m_cols + 1)
    way = [0] * (m_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m_cols + 1)
        used = [False] * (m_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = table[i0]
            for j in range(1, m_cols + 1):
                if not used[j]:
                    cur = row_i0[j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    selected: list[tuple[int, int]] = []
    for col_1 in range(1, n_cols_real + 1):
        row_1 = p[col_1]
        if row_1 <= 0:
            continue
        r_idx = row_1 - 1
        c_idx = col_1 - 1
        track_idx, shape_idx = (c_idx, r_idx) if transposed else (r_idx, c_idx)
        if (
            track_idx < len(cost_matrix)
            and shape_idx < len(cost_matrix[track_idx])
            and cost_matrix[track_idx][shape_idx] is not None
        ):
            selected.append((track_idx, shape_idx))
    selected.sort()
    return selected


def _match_shapes_to_tracks(
    shape_features: Sequence[_ShapeFeatures],
    track_history: Mapping[str, Sequence[tuple[int, _ShapeFeatures]]],
    *,
    frame_number: int,
    max_match_distance: float,
    max_extrapolation_frames: int | None = None,
) -> dict[int, str]:
    track_states = [
        state
        for track_id, history in track_history.items()
        if history and history[-1][0] < frame_number
        for state in (
            _build_track_state(
                track_id,
                history,
                frame_number=frame_number,
                max_extrapolation_frames=max_extrapolation_frames,
            ),
        )
        if state is not None
    ]
    if not shape_features or not track_states:
        return {}

    cost_matrix: list[list[float | None]] = [
        [
            _match_cost(
                shape_features[shape_idx],
                state,
                max_match_distance=max_match_distance,
            )
            for shape_idx in range(len(shape_features))
        ]
        for state in track_states
    ]

    selected = _solve_global_assignment(cost_matrix)
    return {
        shape_idx: track_states[track_idx].track_id for track_idx, shape_idx in selected
    }


def _translate_shape(
    shape: Mapping[str, Any],
    *,
    dx: float,
    dy: float,
    reason: str,
) -> dict[str, Any]:
    filled = dict(shape)
    points: list[list[float]] = []
    for point in shape.get("points") or []:
        x, y = point_xy(point)
        if x is None or y is None:
            continue
        points.append([float(x) + float(dx), float(y) + float(dy)])
    if points:
        filled["points"] = points
    flags = (
        dict(filled.get("flags") or {})
        if isinstance(filled.get("flags"), Mapping)
        else {}
    )
    flags["annolid_correction"] = reason
    flags["occlusion_fill"] = True
    filled["flags"] = flags
    return filled


def _interpolate_missing_shape(
    *,
    track_id: str,
    frame: int,
    prev_seen: tuple[int, dict[str, Any]],
    next_seen: tuple[int, dict[str, Any]] | None,
    predicted_centroid: tuple[float, float] | None = None,
    template: _TrackTemplate,
) -> dict[str, Any]:
    prev_frame, prev_shape = prev_seen
    base = dict(prev_shape)
    reason = (
        "occlusion_gap_interpolated"
        if next_seen is not None
        else "occlusion_gap_carried"
    )
    base_centroid = _shape_centroid(base)
    if next_seen is not None and next_seen[0] != prev_frame:
        next_frame, next_shape = next_seen
        prev_centroid = _shape_centroid(prev_shape)
        next_centroid = _shape_centroid(next_shape)
        if (
            prev_centroid is not None
            and next_centroid is not None
            and base_centroid is not None
        ):
            ratio = float(frame - prev_frame) / float(next_frame - prev_frame)
            target_x = prev_centroid[0] + (next_centroid[0] - prev_centroid[0]) * ratio
            target_y = prev_centroid[1] + (next_centroid[1] - prev_centroid[1]) * ratio
            base = _translate_shape(
                base,
                dx=target_x - base_centroid[0],
                dy=target_y - base_centroid[1],
                reason=reason,
            )
        else:
            base = _translate_shape(base, dx=0.0, dy=0.0, reason=reason)
    elif base_centroid is not None and predicted_centroid is not None:
        base = _translate_shape(
            base,
            dx=predicted_centroid[0] - base_centroid[0],
            dy=predicted_centroid[1] - base_centroid[1],
            reason=reason,
        )
    else:
        base = _translate_shape(base, dx=0.0, dy=0.0, reason=reason)

    base = _apply_track_template(base, template, reason=reason)
    flags = dict(base.get("flags") or {})
    flags["filled_missing_track_id"] = track_id
    base["flags"] = flags
    return base


def _find_next_seen(
    records_by_frame: Mapping[int, Mapping[str, Any]],
    *,
    current_frame: int,
    track_id: str,
    max_gap_frames: int,
    prev_seen: tuple[int, dict[str, Any]] | None = None,
    max_match_distance: float | None = None,
) -> tuple[int, dict[str, Any]] | None:
    """Find the next unambiguous whole-instance occurrence of ``track_id`` within ``max_gap_frames``."""
    prev_frame = int(prev_seen[0]) if prev_seen is not None else None
    prev_centroid = _shape_centroid(prev_seen[1]) if prev_seen is not None else None

    for frame in range(current_frame + 1, current_frame + max_gap_frames + 1):
        record = records_by_frame.get(frame)
        if not record:
            continue
        temporal_shapes = _temporal_track_shapes(record)
        matches = [
            shape for shape in temporal_shapes if _shape_track_id(shape) == track_id
        ]
        # Skip ambiguous frames where track_id is duplicated.
        if len(matches) != 1:
            continue
        candidate = matches[0]
        if (
            prev_centroid is not None
            and prev_frame is not None
            and max_match_distance is not None
            and max_match_distance > 0.0
        ):
            cand_centroid = _shape_centroid(candidate)
            step_dist = distance(prev_centroid, cand_centroid)
            span = max(1, int(frame) - prev_frame)
            if step_dist is not None and step_dist > max_match_distance * float(span):
                continue
        return frame, candidate
    return None


def _quality_event(
    *,
    frame: int,
    issue: str,
    **details: Any,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "frame": int(frame),
        "issue": str(issue),
    }
    for key, value in details.items():
        if value is None:
            continue
        if isinstance(value, set):
            event[key] = sorted(str(item) for item in value)
        elif isinstance(value, tuple):
            event[key] = list(value)
        else:
            event[key] = value
    return event


def _quality_event_counts(
    quality_events: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    frames_by_issue: dict[str, set[int]] = {}
    for event in quality_events:
        issue = normalize_text(event.get("issue"))
        frame_value = event.get("frame")
        if not issue:
            continue
        try:
            frame = int(frame_value)
        except (TypeError, ValueError):
            continue
        frames_by_issue.setdefault(issue, set()).add(frame)
    return {
        str(issue): int(len(frames))
        for issue, frames in sorted(frames_by_issue.items())
    }


def _suspicious_same_id_motion(
    *,
    current: _ShapeFeatures,
    track_id: str,
    history: Sequence[tuple[int, _ShapeFeatures]],
    frame_number: int,
    max_match_distance: float,
    max_extrapolation_frames: int | None = None,
) -> dict[str, float] | None:
    state = _build_track_state(
        track_id,
        history,
        frame_number=frame_number,
        max_extrapolation_frames=max_extrapolation_frames,
    )
    if state is None:
        return None
    distance_to_last = distance(current.centroid, state.previous.centroid)
    distance_to_prediction = distance(current.centroid, state.predicted_centroid)
    distances = [
        value
        for value in (distance_to_last, distance_to_prediction)
        if value is not None
    ]
    if not distances or min(distances) <= max_match_distance:
        return None
    details: dict[str, float] = {}
    if distance_to_last is not None:
        details["distance_to_last"] = round(float(distance_to_last), 3)
    if distance_to_prediction is not None:
        details["distance_to_prediction"] = round(float(distance_to_prediction), 3)
    return details


def _write_report(
    *,
    report_path: Path,
    annotation_dir: Path,
    dry_run: bool,
    scanned_files: int,
    scanned_observations: int,
    corrections: Sequence[IdentityCorrection],
    updated_files: int,
    updated_shapes: int,
    stats: Mapping[str, int],
    quality_events: Sequence[Mapping[str, Any]] = (),
    warnings: Sequence[str] = (),
    provenance: Mapping[str, Any] | None = None,
) -> None:
    quality_counts = _quality_event_counts(quality_events)
    payload: dict[str, Any] = {
        "annotation_dir": str(annotation_dir),
        "mode": "temporal_identity_repair",
        "dry_run": bool(dry_run),
        "scanned_files": int(scanned_files),
        "scanned_observations": int(scanned_observations),
        "updated_files": int(updated_files),
        "updated_shapes": int(updated_shapes),
        **{key: int(value) for key, value in stats.items()},
        "warnings": list(warnings),
        "quality_event_counts": quality_counts,
        "quality_events": [dict(event) for event in quality_events],
        "corrections": [correction.to_dict() for correction in corrections],
    }
    if provenance is not None:
        payload["provenance"] = dict(provenance)
    write_json_atomic(report_path, payload)


def run_temporal_identity_repair(
    annotation_dir: str | Path,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    expected_instance_count: int | None = None,
    max_gap_frames: int = 5,
    max_match_distance: float = 80.0,
    apply_changes: bool = False,
    report_path: str | Path | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> IdentityGovernorResult:
    """Repair LabelMe frame JSON / AnnotationStore identities by temporal multi-cue continuity.

    Intended for CUTIE/SAM-style frame annotations where each animal has one
    stable unique identity in a reference frame. Never mutates files in dry-run mode.
    """
    resolved_dir = Path(annotation_dir).expanduser().resolve()
    norm_start, end_idx = normalize_frame_bounds(
        start_frame, end_frame, default_start=0
    )
    start_idx = 0 if norm_start is None else norm_start
    expected_count = (
        None
        if expected_instance_count is None or int(expected_instance_count) <= 0
        else int(expected_instance_count)
    )
    max_gap = max(0, int(max_gap_frames))
    max_distance = max(0.0, float(max_match_distance))
    max_extrapolation = max(2, max_gap)

    loaded_records, store_backed = load_annotation_frames(
        resolved_dir,
        start_frame=start_idx,
        end_frame=end_idx,
    )
    records = [(rec.frame_number, rec.json_path, rec.payload) for rec in loaded_records]
    scanned_observations = sum(
        len(_temporal_track_shapes(payload)) for _f, _p, payload in records
    )

    templates = _choose_reference_templates(
        records,
        start_frame=start_idx,
        expected_instance_count=expected_count,
    )

    records_by_frame = {frame: record for frame, _path, record in records}
    observed_history: dict[str, deque[tuple[int, _ShapeFeatures]]] = {}
    last_observed_shape: dict[str, tuple[int, dict[str, Any]]] = {}
    updated_payloads: dict[Path, dict[str, Any]] = {}
    raw_corrections: list[IdentityCorrection] = []
    quality_events: list[dict[str, Any]] = []
    warnings_list: list[str] = []
    template_ids = list(templates)
    id_switches = 0
    missing = 0
    total_modified_shapes = 0

    if not templates and records:
        warnings_list.append(
            "No trackable whole-instance shapes were found at or after "
            f"start_frame={start_idx}."
        )

    for frame, json_path, record in records:
        if frame < start_idx:
            continue
        all_shapes = _candidate_shapes(record)
        temporal_pairs = [
            (idx, shape)
            for idx, shape in enumerate(all_shapes)
            if _is_temporal_track_shape(shape)
        ]
        shapes = [shape for _idx, shape in temporal_pairs]
        shape_feats = [_shape_features(shape) for shape in shapes]
        raw_current_ids = [_shape_track_id(shape) for shape in shapes]
        raw_id_counts = Counter(track_id for track_id in raw_current_ids if track_id)
        duplicate_current_ids = {
            track_id for track_id, count in raw_id_counts.items() if count > 1
        }
        raw_id_set = set(raw_current_ids)
        known_id_set = set(templates)
        unexpected_ids = sorted(
            track_id for track_id in raw_id_set - known_id_set if track_id
        )
        raw_missing_ids = sorted(track_id for track_id in known_id_set - raw_id_set)

        if expected_count is not None and len(shapes) != expected_count:
            quality_events.append(
                _quality_event(
                    frame=int(frame),
                    issue="count_mismatch_before_repair",
                    observed_count=int(len(shapes)),
                    expected_count=int(expected_count),
                )
            )
        if duplicate_current_ids:
            quality_events.append(
                _quality_event(
                    frame=int(frame),
                    issue="duplicate_id_before_repair",
                    track_ids=duplicate_current_ids,
                )
            )
        if unexpected_ids:
            quality_events.append(
                _quality_event(
                    frame=int(frame),
                    issue="unexpected_id_before_repair",
                    track_ids=unexpected_ids,
                )
            )
        if raw_missing_ids and observed_history:
            quality_events.append(
                _quality_event(
                    frame=int(frame),
                    issue="missing_id_before_repair",
                    track_ids=raw_missing_ids,
                )
            )

        for shape, feats in zip(shapes, shape_feats):
            current_id = _shape_track_id(shape)
            if _has_cutie_recovery_note(shape):
                quality_events.append(
                    _quality_event(
                        frame=int(frame),
                        issue="cutie_recovery_note",
                        track_id=current_id,
                        note=_shape_note(shape),
                    )
                )
            if current_id in templates and current_id not in duplicate_current_ids:
                motion_details = _suspicious_same_id_motion(
                    current=feats,
                    track_id=current_id,
                    history=observed_history.get(current_id) or (),
                    frame_number=int(frame),
                    max_match_distance=max_distance,
                    max_extrapolation_frames=max_extrapolation,
                )
                if motion_details:
                    quality_events.append(
                        _quality_event(
                            frame=int(frame),
                            issue="implausible_same_id_motion",
                            track_id=current_id,
                            **motion_details,
                        )
                    )

        assignments = _match_shapes_to_tracks(
            shape_feats,
            observed_history,
            frame_number=int(frame),
            max_match_distance=max_distance,
            max_extrapolation_frames=max_extrapolation,
        )
        initializing_frame = not observed_history
        updated_shapes_for_frame: list[dict[str, Any]] = []
        present_tracks: set[str] = set()
        frame_modified_shapes = 0

        for idx, (shape, feats) in enumerate(zip(shapes, shape_feats)):
            current_id = _shape_track_id(shape)
            orig_label = shape_instance_label(shape) or current_id
            assigned_id = assignments.get(idx)
            initializing_track_id = False
            if (
                initializing_frame
                and current_id not in templates
                and idx < len(template_ids)
            ):
                assigned_id = template_ids[idx]
                initializing_track_id = True
            if assigned_id and assigned_id in templates and assigned_id != current_id:
                target_tmpl = templates[assigned_id]
                reason = (
                    "track_id_initialized"
                    if initializing_track_id
                    else "temporal_identity_switch_corrected"
                )
                shape = _apply_track_template(
                    shape,
                    target_tmpl,
                    reason=reason,
                )
                frame_modified_shapes += 1
                if not initializing_track_id:
                    id_switches += 1
                    corrected_lbl = (
                        target_tmpl.instance_label
                        or target_tmpl.label
                        or str(assigned_id)
                    )
                    raw_corrections.append(
                        IdentityCorrection(
                            track_id=str(assigned_id),
                            frame_start=int(frame),
                            frame_end=int(frame),
                            observed_label=str(orig_label),
                            corrected_label=str(corrected_lbl),
                            rule_name="temporal_continuity",
                            rule_frame_start=int(frame),
                            rule_frame_end=int(frame),
                            observation_count=1,
                        )
                    )
                    quality_events.append(
                        _quality_event(
                            frame=int(frame),
                            issue="id_switch_corrected",
                            observed_track_id=str(current_id),
                            corrected_track_id=str(assigned_id),
                        )
                    )
                current_id = assigned_id
            should_update_history = bool(
                current_id in templates
                and current_id not in present_tracks
                and (assigned_id is not None or current_id not in duplicate_current_ids)
            )
            if should_update_history:
                present_tracks.add(current_id)
                hist = observed_history.setdefault(
                    current_id, deque(maxlen=_MAX_OBSERVED_HISTORY)
                )
                hist.append((int(frame), feats))
                last_observed_shape[current_id] = (int(frame), dict(shape))
            elif current_id in templates and current_id in duplicate_current_ids:
                quality_events.append(
                    _quality_event(
                        frame=int(frame),
                        issue="ambiguous_duplicate_not_used_for_history",
                        track_id=current_id,
                    )
                )
            updated_shapes_for_frame.append(shape)

        repaired_all_shapes = list(all_shapes)
        id_field_overrides: dict[str, dict[str, Any]] = {}
        flag_id_overrides: dict[str, dict[str, Any]] = {}
        group_id_by_label: dict[str, Any] = {}
        frame_transitions: list[tuple[str, str, str, str, Mapping[str, Any]]] = []

        for (original_idx, orig_shape), updated_shape in zip(
            temporal_pairs, updated_shapes_for_frame
        ):
            repaired_all_shapes[original_idx] = updated_shape
            old_explicit_tid = shape_track_id(orig_shape, fallback_to_label=False)
            new_explicit_tid = shape_track_id(updated_shape, fallback_to_label=False)
            old_inst = shape_instance_label(orig_shape) or normalize_text(
                orig_shape.get("label")
            )
            new_tid = _shape_track_id(updated_shape)
            if new_tid in templates:
                tmpl = templates[new_tid]
                new_inst = tmpl.instance_label or tmpl.label or new_tid
                id_field_overrides[new_inst] = dict(tmpl.top_level_ids)
                flag_id_overrides[new_inst] = dict(tmpl.flag_ids)
                group_id_by_label[new_inst] = tmpl.group_id
            else:
                new_inst = shape_instance_label(updated_shape) or normalize_text(
                    updated_shape.get("label")
                )
            frame_transitions.append(
                (
                    old_inst,
                    new_inst,
                    old_explicit_tid,
                    new_explicit_tid,
                    updated_shape,
                )
            )

        # Synchronize BOTH child body-part polygons AND pose keypoints simultaneously,
        # disambiguating duplicate parent labels by explicit ID and spatial ownership.
        label_remap_for_frame, id_to_parent_remap, ambiguous_parent_shapes = (
            partition_parent_remaps(frame_transitions)
        )
        if label_remap_for_frame or id_to_parent_remap or ambiguous_parent_shapes:
            parent_indices = {original_idx for original_idx, _ in temporal_pairs}
            for shape_idx, candidate_shape in enumerate(repaired_all_shapes):
                if shape_idx in parent_indices or not isinstance(candidate_shape, dict):
                    continue
                cloned = dict(candidate_shape)
                for nested_key in ("flags", "other_data", "otherData"):
                    if isinstance(cloned.get(nested_key), dict):
                        cloned[nested_key] = dict(cloned[nested_key])
                repaired_all_shapes[shape_idx] = cloned
            child_updated = remap_child_shapes(
                repaired_all_shapes,
                label_remap=label_remap_for_frame,
                id_to_parent_remap=id_to_parent_remap,
                ambiguous_parent_shapes=ambiguous_parent_shapes,
                id_field_overrides_by_label=id_field_overrides,
                flag_id_overrides_by_label=flag_id_overrides,
                group_id_by_label=group_id_by_label,
            )
            frame_modified_shapes += child_updated

        existing_ids_after_match = {
            _shape_track_id(shape) for shape in updated_shapes_for_frame
        }
        for track_id, template in templates.items():
            if track_id in present_tracks or track_id in existing_ids_after_match:
                continue
            prev_seen = last_observed_shape.get(track_id)
            if prev_seen is None:
                continue
            # Strictly enforce max_gap_frames against the last REAL observed frame.
            if int(frame) - int(prev_seen[0]) > max_gap:
                continue
            next_seen = _find_next_seen(
                records_by_frame,
                current_frame=int(frame),
                track_id=track_id,
                max_gap_frames=max_gap,
                prev_seen=prev_seen,
                max_match_distance=max_distance,
            )
            filled = _interpolate_missing_shape(
                track_id=track_id,
                frame=int(frame),
                prev_seen=prev_seen,
                next_seen=next_seen,
                predicted_centroid=_predict_centroid(
                    observed_history.get(track_id) or (),
                    frame_number=int(frame),
                    max_extrapolation_frames=max_extrapolation,
                ),
                template=template,
            )
            repaired_all_shapes.append(filled)
            missing += 1
            frame_modified_shapes += 1
            corrected_lbl = template.instance_label or template.label or str(track_id)
            raw_corrections.append(
                IdentityCorrection(
                    track_id=str(track_id),
                    frame_start=int(frame),
                    frame_end=int(frame),
                    observed_label="",
                    corrected_label=str(corrected_lbl),
                    rule_name="temporal_occlusion_gap",
                    rule_frame_start=int(frame),
                    rule_frame_end=int(frame),
                    observation_count=1,
                )
            )
            quality_events.append(
                _quality_event(
                    frame=int(frame),
                    issue="missing_id_filled",
                    track_id=str(track_id),
                    fill_mode=(
                        "interpolated_to_next_seen"
                        if next_seen is not None
                        else "predicted_or_carried"
                    ),
                )
            )

        if repaired_all_shapes != all_shapes:
            updated_record = dict(record)
            updated_record["shapes"] = repaired_all_shapes
            updated_payloads[json_path] = updated_record
            total_modified_shapes += frame_modified_shapes

    corrections = merge_contiguous_corrections(raw_corrections)

    if report_path is None or not str(report_path).strip():
        report_path = resolved_dir / "temporal_identity_repair_report.json"
    resolved_report = Path(report_path).expanduser().resolve()
    quality_counts = _quality_event_counts(quality_events)
    stats = {
        "temporal_reference_instances": int(len(templates)),
        "id_switches_corrected": int(id_switches),
        "missing_shapes_filled": int(missing),
        "problematic_prediction_frames": int(
            len(
                {
                    int(event["frame"])
                    for event in quality_events
                    if event.get("issue")
                    not in {"id_switch_corrected", "missing_id_filled"}
                }
            )
        ),
    }

    updated_files = 0
    updated_shapes = 0
    if apply_changes and updated_payloads:
        updated_files = persist_updated_frames(updated_payloads, store_backed)
        updated_shapes = int(total_modified_shapes)

    _write_report(
        report_path=resolved_report,
        annotation_dir=resolved_dir,
        dry_run=not apply_changes,
        scanned_files=len(records),
        scanned_observations=scanned_observations,
        corrections=corrections,
        updated_files=updated_files,
        updated_shapes=updated_shapes,
        stats=stats,
        quality_events=quality_events,
        warnings=warnings_list,
        provenance=provenance,
    )
    return IdentityGovernorResult(
        annotation_dir=resolved_dir,
        dry_run=not apply_changes,
        scanned_files=len(records),
        scanned_observations=int(scanned_observations),
        proposed_corrections=tuple(corrections),
        updated_files=updated_files,
        updated_shapes=updated_shapes,
        report_path=resolved_report,
        mode="temporal",
        warnings=tuple(warnings_list),
        quality_event_counts=quality_counts,
        quality_events=tuple(quality_events),
        stats=stats,
    )
