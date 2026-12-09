"""Multi-animal track quality control and active-learning review queue scoring.

Evaluates LabelMe frame JSON directories (and AnnotationStore sidecars) or
Annolid tracking CSV exports (`*_tracking.csv` / `*_tracked.csv`) for:

- duplicate instance assignments in the same frame,
- missing-instance gaps and frame-level instance count mismatches,
- centroid velocity / teleportation spikes,
- abrupt mask or bounding-box area jumps (merges / fragmentations),
- close-contact spatial overlaps and trajectory-crossing identity swaps,
- anatomical keypoint bone-length outliers against an optional ``PoseSchema``,
- low prediction confidence or Cutie recovery markers.

Contiguous frame anomalies are aggregated into ranked ``ReviewBout`` items so
researchers and downstream GUI/CLI workflows can jump straight to the highest-risk
interaction frames first.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.core.behavior.spec import ProjectSchema
from annolid.postprocessing.track_qc_checks import (
    _InstanceObservation,
    _ShapelyPolygon as _ShapelyPolygon,
    _bbox_iou as _bbox_iou,
    _build_ambiguous_keypoint_issues,
    _evaluate_anatomical_edge_outliers,
    _evaluate_count_mismatches,
    _evaluate_frame_body_part_issues,
    _evaluate_frame_level_anomalies,
    _evaluate_identity_swaps,
    _evaluate_instance_trajectories,
    _evaluate_keypoint_velocity_spikes,
    _extract_group_id_key,
    _extract_shape_geometry,
    _group_contiguous_frames as _group_contiguous_frames,
    _infer_frame_step,
    _observation_iou as _observation_iou,
    _polygon_area as _polygon_area,
    _register_shapely_polygon_namespace,
    _robust_speed_threshold as _robust_speed_threshold,
    _safe_float,
    _safe_int,
    _shape_score,
    _valid_shapely_polygon as _valid_shapely_polygon,
)
from annolid.postprocessing.track_qc_report import (
    InstanceTrackSummary,
    ReviewBout,
    TrackQCIssue,
    TrackQCReport,
    _RECOMMENDED_ACTION_BY_CODE as _RECOMMENDED_ACTION_BY_CODE,
    _SEVERITY_RANK,
    _build_review_queue,
    format_track_qc_report_table,
    write_review_queue_csv,
    write_track_qc_issues_csv,
    write_track_qc_report_json,
)
from annolid.tracking.overlap_assignment import (
    OverlappingPointCandidate,
    build_local_polygon_raster,
    containing_instances_for_point,
    match_instance_prefix,
    resolve_overlapping_point_instances,
)
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    load_labelme_json,
)
from annolid.utils.body_part_shapes import is_body_part_shape_payload
from annolid.utils.zone_shapes import is_zone_shape_payload

_register_shapely_polygon_namespace(globals())

__all__ = [
    "TrackQCComputationError",
    "TrackQCIssue",
    "InstanceTrackSummary",
    "ReviewBout",
    "TrackQCReport",
    "evaluate_track_qc",
    "resolve_pose_schema",
    "format_track_qc_report_table",
    "write_track_qc_report_json",
    "write_track_qc_issues_csv",
    "write_review_queue_csv",
]

_RECOVERY_NOTE_TOKENS = (
    "recovered",
    "filled_from_previous",
    "fallback_previous_mask",
    "repaired_bad_shape",
    "frame_sized_artifact",
    "recovery_backoff",
)
_NON_ANNOTATION_JSON_NAMES = frozenset(
    {
        "project.annolid.json",
        "pose_schema.json",
        "pose_label_qc.json",
        "identity_governor_report.json",
        "temporal_identity_repair_report.json",
    }
)
_NON_ANNOTATION_JSON_SUFFIXES = (
    "_tracking_stats.json",
    "_zones.json",
    ".segments.json",
)


class TrackQCComputationError(Exception):
    """Raised when tracking QC input cannot be parsed or validated."""


def _is_annotation_frame_json_name(name: str) -> bool:
    low = str(name or "").lower()
    if not low.endswith(".json"):
        return False
    if low in _NON_ANNOTATION_JSON_NAMES:
        return False
    return not any(low.endswith(suffix) for suffix in _NON_ANNOTATION_JSON_SUFFIXES)


def _frame_number_from_filename(name: str) -> Optional[int]:
    match = re.search(r"(\d+)(?=\.json$)", name)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def resolve_pose_schema(
    *,
    pose_schema: Optional[PoseSchema] = None,
    pose_schema_path: Optional[Path | str] = None,
    project_schema: Optional[ProjectSchema] = None,
    project_schema_dir: Optional[Path] = None,
) -> Optional[PoseSchema]:
    """Resolve an optional ``PoseSchema`` from explicit path or ``ProjectSchema``."""
    if pose_schema is not None:
        return pose_schema
    if pose_schema_path is not None:
        resolved = Path(pose_schema_path).expanduser()
        if not resolved.exists():
            raise FileNotFoundError(f"Pose schema file not found: {resolved}")
        return PoseSchema.load(resolved)
    if project_schema is not None:
        if (
            isinstance(project_schema.pose_schema, Mapping)
            and project_schema.pose_schema
        ):
            return PoseSchema.from_dict(dict(project_schema.pose_schema))
        if project_schema.pose_schema_path:
            candidate = Path(project_schema.pose_schema_path).expanduser()
            if not candidate.is_absolute() and project_schema_dir is not None:
                candidate = project_schema_dir / candidate
            if candidate.exists():
                return PoseSchema.load(candidate)
    return None


def _shape_recovery_note(shape: Mapping[str, Any]) -> str:
    texts: List[str] = [str(shape.get("description") or "")]
    for key in ("flags", "other_data", "otherData"):
        payload = shape.get(key)
        if isinstance(payload, Mapping):
            for sub_val in payload.values():
                if isinstance(sub_val, str):
                    texts.append(sub_val)
            for flag_key, flag_val in payload.items():
                if flag_val is True:
                    texts.append(str(flag_key))
    joined = " ".join(t for t in texts if t).lower()
    for token in _RECOVERY_NOTE_TOKENS:
        if token in joined:
            return token
    return ""


def _resolve_instance_label(shape: Mapping[str, Any]) -> str:
    for key in ("instance_label", "instance_name"):
        val = str(shape.get(key) or "").strip()
        if val:
            return val
    for container_key in ("flags", "other_data", "otherData"):
        container = shape.get(container_key)
        if isinstance(container, Mapping):
            for key in ("instance_label", "instance_name"):
                val = str(container.get(key) or "").strip()
                if val:
                    return val
    raw_label = str(shape.get("label") or "").strip()
    if ":" in raw_label:
        prefix = raw_label.split(":", 1)[0].strip()
        if prefix:
            return prefix
    group_id = None
    for id_key in ("track_id", "tracking_id", "group_id"):
        candidate_id = shape.get(id_key)
        if candidate_id is not None and not isinstance(candidate_id, bool):
            if str(candidate_id).strip():
                group_id = candidate_id
                break
    if raw_label and group_id is not None and str(group_id).strip():
        gid = str(group_id).strip()
        if not raw_label.endswith(f"_{gid}") and raw_label != gid:
            return f"{raw_label}_{gid}"
    if raw_label:
        return raw_label
    if group_id is not None and str(group_id).strip():
        return str(group_id).strip()
    return ""


def _parse_keypoint_identity(
    raw_label: str,
    *,
    explicit_instance: str = "",
    explicit_keypoint: str = "",
    pose_schema: Optional[PoseSchema] = None,
) -> Optional[Tuple[str, str]]:
    """Map a point label onto ``(instance, keypoint_name)``."""
    inst = explicit_instance.strip()
    kpt = explicit_keypoint.strip()
    label = raw_label.strip()
    if inst and kpt:
        return inst, kpt
    if ":" in label:
        left, right = label.split(":", 1)
        if left.strip() and right.strip():
            return left.strip(), right.strip()

    if pose_schema is not None and pose_schema.keypoints:
        sep = pose_schema.instance_separator or "_"
        # Prefer longest keypoint match first (e.g. "tail_base" before "base").
        sorted_kpts = sorted(pose_schema.keypoints, key=len, reverse=True)
        if pose_schema.instances:
            for candidate_inst in sorted(pose_schema.instances, key=len, reverse=True):
                prefix = pose_schema.instance_prefix(candidate_inst)
                if prefix and label.startswith(prefix):
                    remainder = label[len(prefix) :]
                    if remainder in pose_schema.keypoints:
                        return candidate_inst, remainder
        for candidate_kpt in sorted_kpts:
            if label == candidate_kpt:
                return (inst or "__single__"), candidate_kpt
            token = f"{sep}{candidate_kpt}"
            if label.endswith(token) and len(label) > len(token):
                inferred_inst = label[: -len(token)].strip()
                if inferred_inst:
                    return inferred_inst, candidate_kpt
        return None

    if inst and label and label != inst:
        return inst, label
    return None


def _iter_dual_storage_frame_payloads(
    annotation_dir: Path,
) -> List[Tuple[int, Mapping[str, Any]]]:
    """Load frame payloads from per-frame JSON files and any AnnotationStore NDJSON sidecars.

    Per-frame disk JSON files take precedence over AnnotationStore entries for the
    same frame number so dual-storage directories never double-count a frame.
    """
    frames_by_num: Dict[int, Mapping[str, Any]] = {}

    for name in sorted(os.listdir(annotation_dir)):
        if not _is_annotation_frame_json_name(name):
            continue
        frame_num = _frame_number_from_filename(name)
        if frame_num is None:
            continue
        frame_path = annotation_dir / name
        if not frame_path.is_file():
            continue
        try:
            payload = load_labelme_json(frame_path)
        except (FileNotFoundError, AnnotationStoreError, ValueError, OSError):
            continue
        if isinstance(payload, Mapping):
            frames_by_num[frame_num] = payload

    store_paths: List[Path] = sorted(annotation_dir.glob("*_annotations.ndjson"))
    default_store = AnnotationStore.for_frame_path(
        annotation_dir / f"{annotation_dir.name}_000000000.json"
    )
    if (
        default_store.store_path.is_file()
        and default_store.store_path not in store_paths
    ):
        store_paths.append(default_store.store_path)

    for store_path in store_paths:
        try:
            store = AnnotationStore(store_path)
            records = store.iter_records()
        except (AnnotationStoreError, ValueError, OSError):
            continue
        for raw_fno, payload in records.items():
            try:
                frame_num = int(raw_fno)
            except (TypeError, ValueError):
                continue
            if frame_num in frames_by_num:
                continue
            if isinstance(payload, Mapping):
                frames_by_num[frame_num] = payload

    return sorted(frames_by_num.items(), key=lambda item: item[0])


def _load_labelme_dir_observations(
    annotation_dir: Path,
    *,
    pose_schema: Optional[PoseSchema],
) -> Tuple[
    List[_InstanceObservation],
    Dict[int, Dict[str, Dict[str, Tuple[float, float]]]],
    List[int],
    Dict[int, List[Dict[str, Any]]],
    List[TrackQCIssue],
]:
    observations: List[_InstanceObservation] = []
    keypoints_by_frame: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = (
        defaultdict(lambda: defaultdict(dict))
    )
    ambiguous_by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    body_part_issues: List[TrackQCIssue] = []
    seen_frames: List[int] = []
    deferred_overlaps: List[
        Tuple[
            int,
            List[Tuple[str, Any]],
            Dict[str, List[Tuple[str, float, float]]],
            List[OverlappingPointCandidate],
            Dict[int, Tuple[str, float, float]],
            Dict[int, str],
            float,
            float,
            float,
        ]
    ] = []

    for frame_num, payload in _iter_dual_storage_frame_payloads(annotation_dir):
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        seen_frames.append(frame_num)

        frame_group_instances: Dict[str, Optional[str]] = {}
        point_shapes: List[Mapping[str, Any]] = []
        body_part_shapes: List[Mapping[str, Any]] = []
        frame_obs: List[_InstanceObservation] = []

        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            shape_type = str(shape.get("shape_type") or "").strip().lower()
            if shape_type == "point":
                point_shapes.append(shape)
                continue
            if is_body_part_shape_payload(shape):
                body_part_shapes.append(shape)
                continue

            geom = _extract_shape_geometry(shape)
            if geom is None:
                continue
            instance = _resolve_instance_label(shape)
            if not instance:
                continue
            gid_key = _extract_group_id_key(shape, include_track_id=True)
            if gid_key:
                if gid_key not in frame_group_instances:
                    frame_group_instances[gid_key] = instance
                elif frame_group_instances[gid_key] != instance:
                    frame_group_instances[gid_key] = None

            centroid, area, bbox, poly = geom
            obs = _InstanceObservation(
                frame=frame_num,
                instance=instance,
                centroid=centroid,
                area=area,
                bbox=bbox,
                polygon=poly,
                score=_shape_score(shape),
                recovery_note=_shape_recovery_note(shape),
            )
            observations.append(obs)
            frame_obs.append(obs)

        if body_part_shapes:
            body_part_issues.extend(
                _evaluate_frame_body_part_issues(
                    frame_num,
                    frame_obs,
                    frame_group_instances,
                    body_part_shapes,
                )
            )

        if not point_shapes:
            continue

        frame_instance_names = list(dict.fromkeys(o.instance for o in frame_obs))
        img_h = _safe_int(payload.get("imageHeight")) or 0
        img_w = _safe_int(payload.get("imageWidth")) or 0
        frame_hw = (img_h, img_w) if img_h > 0 and img_w > 0 else None

        extracted_points: List[Tuple[Mapping[str, Any], float, float]] = []
        for shape in point_shapes:
            if shape.get("visible") is False:
                continue
            kp_vis = visibility_from_labelme_shape(shape)
            if kp_vis is not None and int(kp_vis) != int(KeypointVisibility.VISIBLE):
                continue
            pts = shape.get("points")
            if not isinstance(pts, list) or not pts:
                continue
            first = pts[0]
            if not isinstance(first, (list, tuple)) or len(first) < 2:
                continue
            px, py = _safe_float(first[0]), _safe_float(first[1])
            if px is None or py is None:
                continue
            extracted_points.append((shape, px, py))

        if not extracted_points:
            continue

        obs_inst_counts: Dict[str, int] = defaultdict(int)
        for obs in frame_obs:
            obs_inst_counts[obs.instance] += 1
        obs_inst_seen: Dict[str, int] = defaultdict(int)
        obs_kp_keys: List[str] = []
        used_kp_keys = set(frame_instance_names)
        for obs in frame_obs:
            if obs_inst_counts[obs.instance] <= 1:
                obs_kp_keys.append(obs.instance)
            else:
                suffix = obs_inst_seen[obs.instance]
                obs_inst_seen[obs.instance] += 1
                cand_key = f"{obs.instance}_{suffix}"
                while cand_key in used_kp_keys:
                    suffix += 1
                    cand_key = f"{obs.instance}_{suffix}"
                used_kp_keys.add(cand_key)
                obs_kp_keys.append(cand_key)

        poly_specs: List[Tuple[str, Sequence[Tuple[float, float]]]] = []
        if len(frame_obs) >= 2:
            for kp_key, obs in zip(obs_kp_keys, frame_obs):
                if len(obs.polygon) >= 3:
                    poly_specs.append((kp_key, obs.polygon))
                elif obs.bbox is not None:
                    rx = max(1.0, 0.5 * (obs.bbox[2] - obs.bbox[0]))
                    ry = max(1.0, 0.5 * (obs.bbox[3] - obs.bbox[1]))
                    circle_poly = [
                        (
                            obs.centroid[0] + rx * math.cos(2.0 * math.pi * k / 24.0),
                            obs.centroid[1] + ry * math.sin(2.0 * math.pi * k / 24.0),
                        )
                        for k in range(24)
                    ]
                    poly_specs.append((kp_key, circle_poly))

        raster_masks, off_x, off_y, r_scale = (
            build_local_polygon_raster(
                poly_specs,
                [(px, py) for _s, px, py in extracted_points],
                image_hw=frame_hw,
            )
            if poly_specs
            else ([], 0.0, 0.0, 1.0)
        )
        assigned_scaled: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
        overlap_candidates: List[OverlappingPointCandidate] = []
        orig_by_cand: Dict[int, Tuple[str, float, float]] = {}

        for shape, px, py in extracted_points:
            raw_label = str(shape.get("label") or "")
            explicit_inst = ""
            explicit_kpt = str(shape.get("display_label") or "").strip()
            for key in ("instance_label", "instance_name"):
                if str(shape.get(key) or "").strip():
                    explicit_inst = str(shape.get(key)).strip()
                    break
            for container_key in ("flags", "other_data", "otherData"):
                container = shape.get(container_key)
                if isinstance(container, Mapping):
                    if not explicit_inst:
                        explicit_inst = str(
                            container.get("instance_label")
                            or container.get("instance_name")
                            or ""
                        ).strip()
                    if not explicit_kpt:
                        explicit_kpt = str(
                            container.get("display_label")
                            or container.get("keypoint_label")
                            or ""
                        ).strip()
            if not explicit_inst:
                gid_key = _extract_group_id_key(shape)
                if gid_key:
                    mapped_inst = frame_group_instances.get(gid_key)
                    explicit_inst = mapped_inst if mapped_inst else f"group_{gid_key}"

            if not explicit_inst and frame_instance_names:
                prefixed = match_instance_prefix(raw_label, frame_instance_names)
                if prefixed is not None:
                    explicit_inst, remainder = prefixed
                    if not explicit_kpt:
                        explicit_kpt = remainder

            parsed_kp = _parse_keypoint_identity(
                raw_label,
                explicit_instance=explicit_inst,
                explicit_keypoint=explicit_kpt,
                pose_schema=pose_schema,
            )
            if parsed_kp is None and pose_schema is None:
                fallback_kpt = (explicit_kpt or raw_label).strip()
                if fallback_kpt:
                    if explicit_inst:
                        parsed_kp = (explicit_inst, fallback_kpt)
                    elif frame_obs:
                        parsed_kp = ("__single__", fallback_kpt)

            if parsed_kp is None:
                continue

            kp_inst, kp_name = parsed_kp
            sx = (px - off_x) * r_scale
            sy = (py - off_y) * r_scale

            if kp_inst != "__single__" or not frame_obs:
                keypoints_by_frame[frame_num][kp_inst][kp_name] = (px, py)
                if kp_inst != "__single__":
                    assigned_scaled[kp_inst].append((kp_name, sx, sy))
                continue

            if len(frame_obs) == 1:
                only_inst = obs_kp_keys[0]
                keypoints_by_frame[frame_num][only_inst][kp_name] = (px, py)
                continue

            containing = (
                containing_instances_for_point(sx, sy, raster_masks)
                if raster_masks
                else []
            )
            if len(containing) == 1:
                chosen_inst = containing[0]
                keypoints_by_frame[frame_num][chosen_inst][kp_name] = (px, py)
                assigned_scaled[chosen_inst].append((kp_name, sx, sy))
            elif len(containing) == 0:
                nearest_idx = min(
                    range(len(frame_obs)),
                    key=lambda idx_o: math.hypot(
                        px - frame_obs[idx_o].centroid[0],
                        py - frame_obs[idx_o].centroid[1],
                    ),
                )
                chosen_inst = obs_kp_keys[nearest_idx]
                keypoints_by_frame[frame_num][chosen_inst][kp_name] = (px, py)
                assigned_scaled[chosen_inst].append((kp_name, sx, sy))
            else:
                cand_idx = len(overlap_candidates)
                overlap_candidates.append(
                    OverlappingPointCandidate(
                        index=cand_idx,
                        keypoint_label=kp_name,
                        x=sx,
                        y=sy,
                        containing_instances=tuple(containing),
                    )
                )
                orig_by_cand[cand_idx] = (kp_name, px, py)

        if overlap_candidates:
            resolved_static = resolve_overlapping_point_instances(
                polygon_masks=raster_masks,
                assigned_keypoints=assigned_scaled,
                candidates=overlap_candidates,
            )
            for idx, chosen_inst in resolved_static.items():
                kp_name, px, py = orig_by_cand[idx]
                keypoints_by_frame[frame_num][chosen_inst][kp_name] = (px, py)
            if len(resolved_static) < len(overlap_candidates):
                deferred_overlaps.append(
                    (
                        frame_num,
                        raster_masks,
                        assigned_scaled,
                        overlap_candidates,
                        orig_by_cand,
                        dict(resolved_static),
                        off_x,
                        off_y,
                        r_scale,
                    )
                )

    for (
        frame_num,
        raster_masks,
        assigned_scaled,
        overlap_candidates,
        orig_by_cand,
        resolved_static,
        off_x,
        off_y,
        r_scale,
    ) in deferred_overlaps:
        best_resolved = dict(resolved_static)
        other_frames = sorted(
            (f for f in keypoints_by_frame if f != frame_num and keypoints_by_frame[f]),
            key=lambda f: (abs(f - frame_num), 0 if f < frame_num else 1, f),
        )
        for neighbor_f in other_frames[:2]:
            prior_scaled: Dict[str, List[Tuple[str, float, float]]] = {}
            for inst_name, kp_map in keypoints_by_frame[neighbor_f].items():
                pts_scaled = [
                    (k_lbl, (kx - off_x) * r_scale, (ky - off_y) * r_scale)
                    for k_lbl, (kx, ky) in kp_map.items()
                ]
                if pts_scaled:
                    prior_scaled[inst_name] = pts_scaled
            if not prior_scaled:
                continue
            cand_resolved = resolve_overlapping_point_instances(
                polygon_masks=raster_masks,
                assigned_keypoints=assigned_scaled,
                candidates=overlap_candidates,
                prior_keypoints=prior_scaled,
            )
            if len(cand_resolved) > len(best_resolved):
                best_resolved = cand_resolved
                if len(best_resolved) == len(overlap_candidates):
                    break

        # Clear any stale static assignment whose owner changed in temporal re-resolution.
        for cand_idx, old_inst in resolved_static.items():
            if best_resolved.get(cand_idx) != old_inst:
                kp_name, px, py = orig_by_cand[cand_idx]
                old_map = keypoints_by_frame[frame_num].get(old_inst)
                if old_map is not None and old_map.get(kp_name) == (px, py):
                    del old_map[kp_name]

        for cand in overlap_candidates:
            kp_name, px, py = orig_by_cand[cand.index]
            if cand.index in best_resolved:
                keypoints_by_frame[frame_num][best_resolved[cand.index]][kp_name] = (
                    px,
                    py,
                )
            else:
                ambiguous_by_frame[frame_num].append(
                    {
                        "keypoint_label": kp_name,
                        "x": float(px),
                        "y": float(py),
                        "containing_instances": list(cand.containing_instances),
                    }
                )

    return (
        observations,
        keypoints_by_frame,
        sorted(set(seen_frames)),
        dict(ambiguous_by_frame),
        body_part_issues,
    )


def _resolve_csv_column(
    fieldnames: Sequence[str], candidates: Sequence[str]
) -> Optional[str]:
    lower_map = {col.strip().lower(): col for col in fieldnames if col}
    for cand in candidates:
        if cand in fieldnames:
            return cand
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _load_tracking_csv_observations(
    csv_path: Path,
    *,
    pose_schema: Optional[PoseSchema],
) -> Tuple[
    List[_InstanceObservation],
    Dict[int, Dict[str, Dict[str, Tuple[float, float]]]],
    List[int],
]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise TrackQCComputationError(
                f"Tracking CSV '{csv_path}' is empty or missing a header row."
            )
        fields = list(reader.fieldnames)
        frame_col = _resolve_csv_column(
            fields, ("frame_number", "frame", "frame_idx", "frame_index")
        )
        inst_col = _resolve_csv_column(
            fields, ("instance_name", "instance_label", "instance", "track_id", "label")
        )
        cx_col = _resolve_csv_column(fields, ("cx", "cx_tracked", "cx_tracking", "x"))
        cy_col = _resolve_csv_column(fields, ("cy", "cy_tracked", "cy_tracking", "y"))
        if frame_col is None or inst_col is None:
            raise TrackQCComputationError(
                f"Tracking CSV '{csv_path}' must contain frame_number and instance_name columns."
            )

        x1_col = _resolve_csv_column(fields, ("x1", "xmin", "left"))
        y1_col = _resolve_csv_column(fields, ("y1", "ymin", "top"))
        x2_col = _resolve_csv_column(fields, ("x2", "xmax", "right"))
        y2_col = _resolve_csv_column(fields, ("y2", "ymax", "bottom"))
        score_col = _resolve_csv_column(fields, ("class_score", "score", "confidence"))
        area_col = _resolve_csv_column(fields, ("area", "mask_area"))

        observations: List[_InstanceObservation] = []
        keypoints_by_frame: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = (
            defaultdict(lambda: defaultdict(dict))
        )
        seen_frames: List[int] = []

        for row in reader:
            frame_num = _safe_int(row.get(frame_col))
            if frame_num is None:
                continue
            raw_inst = str(row.get(inst_col) or "").strip()
            if not raw_inst:
                continue

            x1 = _safe_float(row.get(x1_col)) if x1_col else None
            y1 = _safe_float(row.get(y1_col)) if y1_col else None
            x2 = _safe_float(row.get(x2_col)) if x2_col else None
            y2 = _safe_float(row.get(y2_col)) if y2_col else None
            cx = _safe_float(row.get(cx_col)) if cx_col else None
            cy = _safe_float(row.get(cy_col)) if cy_col else None
            if cx is None and x1 is not None and x2 is not None:
                cx = 0.5 * (x1 + x2)
            if cy is None and y1 is not None and y2 is not None:
                cy = 0.5 * (y1 + y2)
            if cx is None or cy is None:
                continue

            seen_frames.append(frame_num)

            is_point_like_bbox = (
                x1 is not None
                and x2 is not None
                and y1 is not None
                and y2 is not None
                and abs(x2 - x1) <= 1e-6
                and abs(y2 - y1) <= 1e-6
            )
            if pose_schema is not None and (x1_col is None or is_point_like_bbox):
                parsed_kp = _parse_keypoint_identity(raw_inst, pose_schema=pose_schema)
                if parsed_kp is not None:
                    kp_inst, kp_name = parsed_kp
                    keypoints_by_frame[frame_num][kp_inst][kp_name] = (cx, cy)
                    continue

            bbox: Optional[Tuple[float, float, float, float]] = None
            area = _safe_float(row.get(area_col)) if area_col else None
            if (
                x1 is not None
                and y1 is not None
                and x2 is not None
                and y2 is not None
                and (abs(x2 - x1) > 1e-6 or abs(y2 - y1) > 1e-6)
            ):
                left, right = min(x1, x2), max(x1, x2)
                top, bottom = min(y1, y2), max(y1, y2)
                bbox = (left, top, right, bottom)
                if area is None:
                    area = max(0.0, (right - left) * (bottom - top))
            if area is None:
                area = 0.0

            score = _safe_float(row.get(score_col)) if score_col else None
            observations.append(
                _InstanceObservation(
                    frame=frame_num,
                    instance=raw_inst,
                    centroid=(cx, cy),
                    area=float(area),
                    bbox=bbox,
                    polygon=(),
                    score=score,
                    recovery_note="",
                )
            )

        # When bbox columns exist and real non-degenerate animal boxes/polygons are present,
        # zero-area point rows (x1 == x2 and y1 == y2 from labelme2csv point shapes) are
        # keypoints/landmarks rather than whole-animal instances even without a PoseSchema.
        if x1_col is not None and any(obs.bbox is not None for obs in observations):
            observations = [
                obs
                for obs in observations
                if not (obs.bbox is None and obs.area <= 0.0)
            ]

        # Exclude hierarchical child rows ("<parent>:<part>") from top-level instance
        # counts and overlap checks when their parent instance is tracked in the same CSV.
        base_instances = {
            obs.instance for obs in observations if ":" not in obs.instance
        }
        if base_instances:
            observations = [
                obs
                for obs in observations
                if ":" not in obs.instance
                or obs.instance.split(":", 1)[0].strip() not in base_instances
            ]

    return observations, keypoints_by_frame, sorted(set(seen_frames))


def evaluate_track_qc(
    input_path: Path | str,
    *,
    pose_schema: Optional[PoseSchema] = None,
    project_schema: Optional[ProjectSchema] = None,
    expected_instances: Optional[int] = None,
    fps: Optional[float] = None,
    max_speed_px_per_frame: Optional[float] = None,
    speed_mad_z: float = 6.0,
    min_jump_px: float = 25.0,
    max_area_ratio: float = 2.5,
    min_area_px: float = 16.0,
    overlap_iou_threshold: float = 0.25,
    close_contact_px: float = 80.0,
    swap_margin_px: float = 10.0,
    max_swap_lookahead_frames: int = 10,
    max_edge_stretch_ratio: float = 2.5,
    min_edge_shrink_ratio: float = 0.30,
    min_edge_baseline_px: float = 5.0,
    min_score: float = 0.35,
    bout_merge_gap_frames: int = 5,
    top_k_review: Optional[int] = 25,
    frame_step: Optional[int] = None,
) -> TrackQCReport:
    """Evaluate tracking quality and build a prioritized active-learning review queue."""
    resolved = Path(input_path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Tracking input not found: {resolved}")

    effective_pose_schema = resolve_pose_schema(
        pose_schema=pose_schema,
        project_schema=project_schema,
    )

    ambiguous_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    extra_issues: List[TrackQCIssue] = []
    if resolved.is_dir():
        source_kind = "labelme_dir"
        (
            observations,
            keypoints_by_frame,
            seen_frames,
            ambiguous_by_frame,
            extra_issues,
        ) = _load_labelme_dir_observations(
            resolved,
            pose_schema=effective_pose_schema,
        )
    elif resolved.is_file():
        source_kind = "tracking_csv"
        observations, keypoints_by_frame, seen_frames = _load_tracking_csv_observations(
            resolved,
            pose_schema=effective_pose_schema,
        )
    else:
        raise TrackQCComputationError(f"Unsupported tracking input path: {resolved}")

    all_frames = sorted(
        set(seen_frames)
        | {obs.frame for obs in observations}
        | set(keypoints_by_frame.keys())
        | set(ambiguous_by_frame.keys())
    )
    if not all_frames:
        return TrackQCReport(
            source_path=str(resolved),
            source_kind=source_kind,
            frame_min=None,
            frame_max=None,
            total_frame_span=0,
            observed_frame_count=0,
            expected_instances=int(expected_instances or 0),
            fps=fps,
            instances=(),
            issues=(),
            review_queue=(),
        )

    frame_min = int(all_frames[0])
    frame_max = int(all_frames[-1])
    total_span = frame_max - frame_min + 1

    obs_by_frame: Dict[int, List[_InstanceObservation]] = defaultdict(list)
    for obs in observations:
        obs_by_frame[obs.frame].append(obs)

    known_instances = sorted({obs.instance for obs in observations})
    inferred_expected = (
        int(expected_instances)
        if expected_instances is not None and int(expected_instances) > 0
        else len(known_instances)
    )

    issues: List[TrackQCIssue] = list(extra_issues)
    issues.extend(_build_ambiguous_keypoint_issues(ambiguous_by_frame))

    frame_issues, duplicate_frames_by_inst, canonical_by_inst = (
        _evaluate_frame_level_anomalies(
            obs_by_frame,
            min_score=min_score,
            overlap_iou_threshold=overlap_iou_threshold,
        )
    )
    issues.extend(frame_issues)
    issues.extend(
        _evaluate_count_mismatches(
            obs_by_frame,
            expected_instances=expected_instances,
        )
    )

    effective_frame_step = _infer_frame_step(all_frames, frame_step)

    traj_issues, instance_summaries = _evaluate_instance_trajectories(
        known_instances,
        canonical_by_inst,
        duplicate_frames_by_inst,
        frame_min=frame_min,
        frame_max=frame_max,
        frame_step=effective_frame_step,
        max_speed_px_per_frame=max_speed_px_per_frame,
        speed_mad_z=speed_mad_z,
        min_jump_px=min_jump_px,
        max_area_ratio=max_area_ratio,
        min_area_px=min_area_px,
    )
    issues.extend(traj_issues)
    issues.extend(
        _evaluate_identity_swaps(
            known_instances,
            canonical_by_inst,
            close_contact_px=close_contact_px,
            min_jump_px=min_jump_px,
            swap_margin_px=swap_margin_px,
            max_swap_lookahead_frames=max_swap_lookahead_frames,
        )
    )
    issues.extend(
        _evaluate_anatomical_edge_outliers(
            keypoints_by_frame,
            pose_schema=effective_pose_schema,
            max_edge_stretch_ratio=max_edge_stretch_ratio,
            min_edge_shrink_ratio=min_edge_shrink_ratio,
            min_edge_baseline_px=min_edge_baseline_px,
        )
    )
    issues.extend(
        _evaluate_keypoint_velocity_spikes(
            keypoints_by_frame,
            min_jump_px=min_jump_px,
            speed_mad_z=speed_mad_z,
        )
    )

    issues.sort(
        key=lambda item: (
            -_SEVERITY_RANK.get(item.severity, 0),
            -item.score,
            item.frame_start,
            item.code,
        )
    )
    review_queue = _build_review_queue(
        issues,
        merge_gap_frames=bout_merge_gap_frames,
        top_k=top_k_review,
    )

    return TrackQCReport(
        source_path=str(resolved),
        source_kind=source_kind,
        frame_min=frame_min,
        frame_max=frame_max,
        total_frame_span=total_span,
        observed_frame_count=len(all_frames),
        expected_instances=inferred_expected,
        fps=fps,
        instances=tuple(instance_summaries),
        issues=tuple(issues),
        review_queue=review_queue,
    )
