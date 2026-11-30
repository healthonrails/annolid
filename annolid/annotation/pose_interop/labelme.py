"""Bidirectional bridge between Annolid LabelMe / Tracking CSV / COCO and ``PoseDataset``."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
    dedup_pairs,
    dedup_preserve_order,
    is_finite_number,
    normalize_shape_mode,
)
from annolid.annotation.pose_schema import POSE_SCHEMA_PRESETS, PoseSchema
from annolid.utils.annotation_compat import __version__ as LABELME_VERSION
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.body_part_shapes import (
    extract_body_part_label,
    extract_body_part_parent_instance,
    is_anatomical_body_part_label,
    is_body_part_shape_payload,
    split_body_part_csv_instance_name,
)
from annolid.utils.zone_shapes import is_zone_shape_payload

_NON_LABELME_JSON_NAMES = frozenset(
    {
        "pose_schema.json",
        "pose_schema_user.json",
        "project.annolid.json",
        "manifest.json",
        "cohort_manifest.json",
    }
)
_FRAME_NUM_RE = re.compile(r"(\d+)$")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _extract_frame_index_from_stem(stem: str) -> Optional[int]:
    match = _FRAME_NUM_RE.search(stem)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _is_non_frame_metadata_json(path: Path) -> bool:
    lower = path.name.lower()
    if lower in _NON_LABELME_JSON_NAMES:
        return True
    if lower.startswith("pose_schema") and lower.endswith(".json"):
        return True
    if lower.endswith(("_zones.json", "_tracking_stats.json", "_gap_report.json")):
        return True
    return False


def _find_sidecar_image(json_path: Path, payload: Mapping[str, Any]) -> Optional[Path]:
    image_path_raw = payload.get("imagePath")
    if isinstance(image_path_raw, str) and image_path_raw.strip():
        cand = Path(image_path_raw.strip())
        if not cand.is_absolute():
            cand = json_path.parent / cand
        if cand.is_file():
            return cand
    base = json_path.with_suffix("")
    for ext in _IMAGE_EXTS:
        cand = base.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def _extract_shape_score(shape: Mapping[str, Any]) -> Optional[float]:
    for key in ("score", "class_score", "confidence", "likelihood"):
        val = shape.get(key)
        if is_finite_number(val):
            return float(val)
    return None


def _polygon_centroid(points: Sequence[Any]) -> Optional[Tuple[float, float]]:
    """Compute planar polygon centroid via shoelace formula with vertex-mean fallback."""
    pts: List[Tuple[float, float]] = []
    for pt in points:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            if is_finite_number(pt[0]) and is_finite_number(pt[1]):
                pts.append((float(pt[0]), float(pt[1])))
    n = len(pts)
    if n == 0:
        return None
    if n == 1:
        return pts[0]
    if n == 2:
        return (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))

    area2 = 0.0
    cx_num = 0.0
    cy_num = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx_num += (x0 + x1) * cross
        cy_num += (y0 + y1) * cross
    if abs(area2) > 1e-9:
        cx = cx_num / (3.0 * area2)
        cy = cy_num / (3.0 * area2)
        if math.isfinite(cx) and math.isfinite(cy):
            return (cx, cy)

    cx = sum(p[0] for p in pts) / float(n)
    cy = sum(p[1] for p in pts) / float(n)
    if math.isfinite(cx) and math.isfinite(cy):
        return (cx, cy)
    return None


def _extract_shape_centroid(
    shape: Mapping[str, Any],
    *,
    img_hw: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[float, float]]:
    """Extract a 2D ``(x, y)`` centroid from any non-zone LabelMe shape."""
    stype = str(shape.get("shape_type") or "").strip().lower()
    points = shape.get("points")
    pts_list = points if isinstance(points, list) else []

    if stype in ("point", "circle"):
        if pts_list:
            pt0 = pts_list[0]
            if (
                isinstance(pt0, (list, tuple))
                and len(pt0) >= 2
                and is_finite_number(pt0[0])
                and is_finite_number(pt0[1])
            ):
                return (float(pt0[0]), float(pt0[1]))
        return None

    if stype == "rectangle":
        valid: List[Tuple[float, float]] = []
        for pt in pts_list[:2]:
            if (
                isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and is_finite_number(pt[0])
                and is_finite_number(pt[1])
            ):
                valid.append((float(pt[0]), float(pt[1])))
        if len(valid) >= 2:
            return (
                0.5 * (valid[0][0] + valid[1][0]),
                0.5 * (valid[0][1] + valid[1][1]),
            )
        return None

    if stype == "mask" and shape.get("mask") is not None:
        if img_hw is not None and img_hw[0] > 0 and img_hw[1] > 0:
            try:
                import numpy as np
                from annolid.utils.annotation_compat import shape_to_mask

                mask_arr = shape_to_mask(
                    img_hw,
                    pts_list,
                    shape_type="mask",
                    mask=shape.get("mask"),
                )
                ys, xs = np.nonzero(mask_arr)
                if xs.size > 0:
                    return (float(np.mean(xs)), float(np.mean(ys)))
            except Exception:
                pass
        return _polygon_centroid(pts_list)

    if stype in ("line", "linestrip"):
        valid_pts = [
            (float(pt[0]), float(pt[1]))
            for pt in pts_list
            if isinstance(pt, (list, tuple))
            and len(pt) >= 2
            and is_finite_number(pt[0])
            and is_finite_number(pt[1])
        ]
        if not valid_pts:
            return None
        return (
            sum(p[0] for p in valid_pts) / float(len(valid_pts)),
            sum(p[1] for p in valid_pts) / float(len(valid_pts)),
        )

    # Polygon or unspecified multi-vertex shape
    if len(pts_list) >= 2:
        return _polygon_centroid(pts_list)
    return None


_NON_INSTANCE_PREFIX_TOKENS = frozenset(
    {
        "left",
        "right",
        "l",
        "r",
        "front",
        "back",
        "rear",
        "fore",
        "hind",
        "upper",
        "lower",
        "mid",
        "middle",
        "top",
        "bottom",
        "inner",
        "outer",
        "distal",
        "proximal",
        "anterior",
        "posterior",
        "dorsal",
        "ventral",
        "head",
        "tail",
        "body",
        "spine",
        "neck",
        "ear",
        "eye",
        "paw",
        "leg",
        "arm",
        "wing",
        "fin",
        "hip",
        "shoulder",
        "nose",
        "snout",
        "base",
        "tip",
    }
)


def _is_directional_or_anatomical_prefix(prefix: str) -> bool:
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", prefix.strip().lower()) if tok]
    if not tokens:
        return True
    return all(tok in _NON_INSTANCE_PREFIX_TOKENS for tok in tokens)


def _infer_underscore_instance_splits(
    raw_names: Sequence[str],
    *,
    schema_obj: Optional[PoseSchema] = None,
) -> Dict[str, Tuple[str, str]]:
    """Infer ``raw_name -> (instance, keypoint)`` when multiple animal prefixes share anatomical suffixes.

    Safely avoids splitting single-animal lateral/directional names such as ``left_ear`` or
    ``front_left_paw``.
    """
    unique_names = dedup_preserve_order(raw_names)
    if len(unique_names) < 2:
        return {}

    schema_kps = (
        {str(k).strip().lower() for k in schema_obj.keypoints if str(k).strip()}
        if schema_obj is not None
        else set()
    )
    candidates: Dict[str, Tuple[str, str]] = {}
    suffix_to_prefixes: Dict[str, set[str]] = {}

    for name in unique_names:
        if ":" in name or "_" not in name:
            continue
        parts = name.split("_")
        # Prefer the longest clean anatomical suffix (e.g. "mouse_1_left_ear" -> ("mouse_1", "left_ear")),
        # requiring the suffix to start with an anatomical/directional token (or exact schema keypoint)
        # rather than an animal/index token such as "1" in "mouse_1_nose".
        best: Optional[Tuple[str, str]] = None
        for split_idx in range(1, len(parts)):
            prefix = "_".join(parts[:split_idx]).strip()
            suffix = "_".join(parts[split_idx:]).strip()
            if not prefix or not suffix:
                continue
            if _is_directional_or_anatomical_prefix(prefix):
                continue
            suffix_low = suffix.lower()
            if suffix_low in schema_kps:
                best = (prefix, suffix)
                break
            first_suffix_tok = parts[split_idx].strip().lower()
            if (
                first_suffix_tok
                and (
                    first_suffix_tok in _NON_INSTANCE_PREFIX_TOKENS
                    or is_anatomical_body_part_label(first_suffix_tok)
                )
                and is_anatomical_body_part_label(suffix)
            ):
                best = (prefix, suffix)
                break
        if best is not None:
            candidates[name] = best
            suffix_to_prefixes.setdefault(best[1].lower(), set()).add(best[0])

    shared_prefixes: set[str] = set()
    for prefixes in suffix_to_prefixes.values():
        if len(prefixes) >= 2:
            shared_prefixes.update(prefixes)

    if len(shared_prefixes) < 2:
        return {}
    return {
        name: pair for name, pair in candidates.items() if pair[0] in shared_prefixes
    }


def _resolve_unprefixed_entity_plan(
    entries: Sequence[Tuple[str, Optional[int]]],
    *,
    schema_obj: Optional[PoseSchema],
    default_instance: str,
    tid_prefix: str,
) -> Dict[Tuple[str, Optional[int]], Tuple[str, str]]:
    """Disambiguate unprefixed ``(raw_name, tid)`` pairs into ``(instance_name, keypoint_name)``.

    Prevents sparse Cartesian products when whole-animal masks/tracks carry distinct
    tracker IDs (``mouse_1``/tid=1, ``mouse_2``/tid=2) or when body-part masks on a
    single animal receive distinct VOS object IDs (``nose``/tid=1, ``tail_base``/tid=2).
    """
    unique_pairs = list(dict.fromkeys(entries))
    if not unique_pairs:
        return {}

    schema_kps = (
        {str(k).strip().lower() for k in schema_obj.keypoints if str(k).strip()}
        if schema_obj is not None
        else set()
    )
    distinct_tids = {tid for _, tid in unique_pairs if tid is not None}

    if len(distinct_tids) <= 1:
        return {
            (raw_name, tid): (default_instance, raw_name)
            for raw_name, tid in unique_pairs
        }

    names_per_tid: Dict[int, set[str]] = {}
    tids_per_name: Dict[str, set[int]] = {}
    for raw_name, tid in unique_pairs:
        if tid is None:
            continue
        names_per_tid.setdefault(tid, set()).add(raw_name)
        tids_per_name.setdefault(raw_name, set()).add(tid)

    # Multi-animal keypoints grouped by shared track_id (e.g. tid=0 has nose+tail, tid=1 has nose+tail).
    if any(len(names) > 1 for names in names_per_tid.values()):
        return {
            (raw_name, tid): (
                f"{tid_prefix}_{tid}" if tid is not None else default_instance,
                raw_name,
            )
            for raw_name, tid in unique_pairs
        }

    # Same class repeated across multiple track IDs (e.g. "mouse" tid=1 and "mouse" tid=2).
    if any(len(tids) > 1 for tids in tids_per_name.values()):
        mapping: Dict[Tuple[str, Optional[int]], Tuple[str, str]] = {}
        for raw_name, tid in unique_pairs:
            if tid is None:
                mapping[(raw_name, tid)] = (raw_name, "centroid")
            elif len(tids_per_name.get(raw_name, ())) > 1:
                mapping[(raw_name, tid)] = (f"{raw_name}_{tid}", "centroid")
            else:
                mapping[(raw_name, tid)] = (raw_name, "centroid")
        return mapping

    # Strict 1-to-1 bijection between track ID and label name:
    # - All anatomical body parts (e.g. Cutie VOS tracking nose=1, ear=2, tail=3) -> single animal
    # - Distinct animal labels (e.g. mouse_1=1, mouse_2=2 or resident=0, intruder=1) -> multi-animal centroids
    unique_names = [raw_name for raw_name, _ in unique_pairs]
    all_body_parts = bool(unique_names) and all(
        (n.lower() in schema_kps) or is_anatomical_body_part_label(n)
        for n in unique_names
    )
    if all_body_parts:
        return {
            (raw_name, tid): (default_instance, raw_name)
            for raw_name, tid in unique_pairs
        }
    return {(raw_name, tid): (raw_name, "centroid") for raw_name, tid in unique_pairs}


def _discover_pose_schema_for_path(target: Path) -> Optional[PoseSchema]:
    """Auto-discover a sibling or frame-folder ``pose_schema.{json,yaml,yml}``."""
    candidates: List[Path] = []
    if target.is_dir():
        search_dirs = [target, target.parent]
    else:
        stem = target.stem
        for suffix in ("_tracking", "_tracked"):
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[: -len(suffix)]
                break
        search_dirs = [target.parent, target.parent / stem]

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for fname in ("pose_schema.json", "pose_schema.yaml", "pose_schema.yml"):
            candidates.append(folder / fname)

    for candidate in candidates:
        if candidate.is_file():
            try:
                return PoseSchema.load(candidate)
            except Exception:
                continue
    return None


def _resolve_point_instance_and_keypoint(
    shape: Mapping[str, Any],
    *,
    payload_instance: str,
    pose_schema: Optional[PoseSchema],
) -> Tuple[str, str, Optional[int]]:
    """Resolve ``(instance_name, keypoint_name, group_id)`` from a LabelMe point shape."""
    raw_gid = shape.get("group_id")
    gid: Optional[int] = None
    if raw_gid is not None and not isinstance(raw_gid, bool):
        try:
            gid = int(raw_gid)
        except (TypeError, ValueError):
            gid = None

    flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
    raw_label = str(shape.get("label") or "").strip()

    explicit_instance = ""
    for key in ("instance_label", "parent_instance", "instance_name"):
        val = shape.get(key)
        if isinstance(val, str) and val.strip():
            explicit_instance = val.strip()
            break
        fval = flags.get(key)
        if isinstance(fval, str) and fval.strip():
            explicit_instance = fval.strip()
            break

    explicit_kp = ""
    for key in ("display_label", "part_label", "body_part"):
        val = shape.get(key)
        if isinstance(val, str) and val.strip():
            explicit_kp = val.strip()
            break
        fval = flags.get(key)
        if isinstance(fval, str) and fval.strip():
            explicit_kp = fval.strip()
            break

    if explicit_instance and explicit_kp:
        return explicit_instance, explicit_kp, gid

    # Check PoseSchema instance prefix stripping (e.g., "mouse1_nose" -> ("mouse1", "nose"))
    if pose_schema is not None and raw_label:
        stripped_inst, stripped_kp = pose_schema.strip_instance_prefix(raw_label)
        if stripped_inst and stripped_kp:
            return explicit_instance or stripped_inst, explicit_kp or stripped_kp, gid

    # Check hierarchical ":" separator (e.g., "mouse_1:nose")
    if ":" in raw_label:
        prefix, rest = raw_label.split(":", 1)
        if prefix.strip() and rest.strip():
            return explicit_instance or prefix.strip(), explicit_kp or rest.strip(), gid

    # Check explicit_instance prefix inside raw_label (e.g., "mouse_nose" with instance="mouse")
    inst_hint = explicit_instance or payload_instance
    if inst_hint and raw_label and not explicit_kp:
        if raw_label.lower().startswith(inst_hint.lower()) and len(raw_label) > len(
            inst_hint
        ):
            suffix = raw_label[len(inst_hint) :]
            if suffix and suffix[0] in ("_", "-", ":", "|", " "):
                trimmed = suffix.lstrip("_-:| ").strip()
                if trimmed:
                    return inst_hint, trimmed, gid

    # Fallback: use group_id or payload_instance or body_part helper
    resolved_inst = explicit_instance
    if not resolved_inst:
        bp_parent = extract_body_part_parent_instance(shape)
        if bp_parent:
            resolved_inst = bp_parent
    if not resolved_inst and gid is not None:
        resolved_inst = f"instance_{gid}"
    if not resolved_inst and payload_instance:
        resolved_inst = payload_instance
    if not resolved_inst:
        resolved_inst = "instance_0"

    resolved_kp = explicit_kp or extract_body_part_label(shape) or raw_label
    return resolved_inst, resolved_kp, gid


def _parse_labelme_payload_to_frame(
    payload: Mapping[str, Any],
    *,
    frame_index: int,
    pose_schema: Optional[PoseSchema],
    source_json_path: Optional[Path] = None,
    video_name: str = "",
) -> PoseFrame:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        shapes = []

    payload_instance = str(payload.get("instance_label") or "").strip()
    if not payload_instance and isinstance(payload.get("annolid_flags_meta"), Mapping):
        payload_instance = str(
            payload["annolid_flags_meta"].get("instance_label") or ""
        ).strip()

    # Group point shapes by (instance_name, group_id) while preserving order
    grouped: Dict[Tuple[str, Optional[int]], PoseInstance] = {}
    instance_order: List[Tuple[str, Optional[int]]] = []

    for shape in shapes:
        if not isinstance(shape, Mapping):
            continue
        if is_zone_shape_payload(shape):
            continue
        if str(shape.get("shape_type") or "").strip().lower() != "point":
            continue
        points = shape.get("points")
        if not isinstance(points, list) or not points:
            continue
        pt0 = points[0]
        if not isinstance(pt0, (list, tuple)) or len(pt0) < 2:
            continue
        if not (is_finite_number(pt0[0]) and is_finite_number(pt0[1])):
            continue

        inst_name, kp_name, gid = _resolve_point_instance_and_keypoint(
            shape,
            payload_instance=payload_instance,
            pose_schema=pose_schema,
        )
        if not kp_name:
            continue

        vis = visibility_from_labelme_shape(shape)
        vis_code = int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
        if vis_code <= int(KeypointVisibility.MISSING):
            continue

        score = _extract_shape_score(shape)
        flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
        is_pred = bool(flags.get("predicted", False))

        key = (inst_name, gid)
        if key not in grouped:
            grouped[key] = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=gid,
                is_predicted=is_pred,
            )
            instance_order.append(key)
        inst_obj = grouped[key]
        inst_obj.keypoints[kp_name] = PosePoint(
            x=float(pt0[0]),
            y=float(pt0[1]),
            score=score,
            visibility=vis_code,
        )
        if is_pred:
            inst_obj.is_predicted = True

    instances = [grouped[k] for k in instance_order if grouped[k].keypoints]
    for inst_obj in instances:
        scores = [
            pt.score
            for pt in inst_obj.keypoints.values()
            if pt.score is not None and math.isfinite(pt.score)
        ]
        if scores and inst_obj.score is None:
            inst_obj.score = sum(scores) / len(scores)

    img_w = payload.get("imageWidth")
    img_h = payload.get("imageHeight")
    src_img = (
        _find_sidecar_image(source_json_path, payload)
        if source_json_path is not None
        else None
    )

    return PoseFrame(
        frame_index=int(frame_index),
        instances=instances,
        image_path=str(payload.get("imagePath") or (src_img.name if src_img else "")),
        image_width=int(img_w) if is_finite_number(img_w) and int(img_w) > 0 else None,
        image_height=int(img_h) if is_finite_number(img_h) and int(img_h) > 0 else None,
        video_index=0,
        video_name=video_name,
        source_json_path=str(source_json_path) if source_json_path else None,
        source_image_path=str(src_img) if src_img else None,
    )


def _has_any_valid_point_shape(
    ordered_payloads: Sequence[Tuple[int, Mapping[str, Any], Optional[Path], str]],
) -> bool:
    for _fidx, payload, _jpath, _vname in ordered_payloads:
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            continue
        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            if str(shape.get("shape_type") or "").strip().lower() != "point":
                continue
            points = shape.get("points")
            if (
                isinstance(points, list)
                and points
                and isinstance(points[0], (list, tuple))
                and len(points[0]) >= 2
                and is_finite_number(points[0][0])
                and is_finite_number(points[0][1])
            ):
                return True
    return False


def _extract_explicit_shape_identity(
    shape: Mapping[str, Any],
    *,
    payload_instance: str,
    pose_schema: Optional[PoseSchema],
) -> Tuple[str, str, Optional[int], str]:
    """Return ``(explicit_inst, explicit_kp, gid, raw_label)`` without guessing fallback inst."""
    raw_gid = shape.get("group_id")
    gid: Optional[int] = None
    if raw_gid is not None and not isinstance(raw_gid, bool):
        try:
            gid = int(raw_gid)
        except (TypeError, ValueError):
            gid = None

    flags = shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
    raw_label = str(shape.get("label") or "").strip()

    explicit_instance = ""
    for key in ("instance_label", "parent_instance", "instance_name"):
        val = shape.get(key)
        if isinstance(val, str) and val.strip():
            explicit_instance = val.strip()
            break
        fval = flags.get(key)
        if isinstance(fval, str) and fval.strip():
            explicit_instance = fval.strip()
            break

    explicit_kp = ""
    for key in ("display_label", "part_label", "body_part"):
        val = shape.get(key)
        if isinstance(val, str) and val.strip():
            explicit_kp = val.strip()
            break
        fval = flags.get(key)
        if isinstance(fval, str) and fval.strip():
            explicit_kp = fval.strip()
            break

    if explicit_instance and explicit_kp:
        return explicit_instance, explicit_kp, gid, raw_label

    if pose_schema is not None and raw_label:
        stripped_inst, stripped_kp = pose_schema.strip_instance_prefix(raw_label)
        if stripped_inst and stripped_kp:
            return (
                explicit_instance or stripped_inst,
                explicit_kp or stripped_kp,
                gid,
                raw_label,
            )

    if ":" in raw_label:
        prefix, rest = raw_label.split(":", 1)
        if prefix.strip() and rest.strip():
            return (
                explicit_instance or prefix.strip(),
                explicit_kp or rest.strip(),
                gid,
                raw_label,
            )

    inst_hint = explicit_instance or payload_instance
    if inst_hint and raw_label and not explicit_kp:
        if raw_label.lower().startswith(inst_hint.lower()) and len(raw_label) > len(
            inst_hint
        ):
            suffix = raw_label[len(inst_hint) :]
            if suffix and suffix[0] in ("_", "-", ":", "|", " "):
                trimmed = suffix.lstrip("_-:| ").strip()
                if trimmed:
                    return inst_hint, trimmed, gid, raw_label

    if is_body_part_shape_payload(shape):
        bp_parent = explicit_instance or extract_body_part_parent_instance(shape)
        bp_part = explicit_kp or extract_body_part_label(shape) or raw_label
        if bp_parent and bp_part:
            return bp_parent, bp_part, gid, raw_label

    return explicit_instance, explicit_kp, gid, raw_label


def _build_shape_pose_frames(
    ordered_payloads: Sequence[Tuple[int, Mapping[str, Any], Optional[Path], str]],
    *,
    pose_schema: Optional[PoseSchema],
    mode: str,
    default_instance: str = "instance_0",
) -> List[PoseFrame]:
    """Build ``PoseFrame`` list from LabelMe payloads in ``centroids`` or ``all`` mode."""
    raw_obs: List[Dict[str, Any]] = []
    frame_meta: Dict[int, Dict[str, Any]] = {}

    for fidx, payload, jpath, vname in ordered_payloads:
        shapes = payload.get("shapes")
        if not isinstance(shapes, list):
            shapes = []

        img_w_raw = payload.get("imageWidth")
        img_h_raw = payload.get("imageHeight")
        img_w = (
            int(img_w_raw)
            if is_finite_number(img_w_raw) and int(img_w_raw) > 0
            else None
        )
        img_h = (
            int(img_h_raw)
            if is_finite_number(img_h_raw) and int(img_h_raw) > 0
            else None
        )
        img_hw = (img_h, img_w) if (img_h and img_w) else None
        src_img = _find_sidecar_image(jpath, payload) if jpath is not None else None
        payload_instance = str(payload.get("instance_label") or "").strip()
        if not payload_instance and isinstance(
            payload.get("annolid_flags_meta"), Mapping
        ):
            payload_instance = str(
                payload["annolid_flags_meta"].get("instance_label") or ""
            ).strip()

        frame_meta[fidx] = {
            "image_path": str(
                payload.get("imagePath") or (src_img.name if src_img else "")
            ),
            "image_width": img_w,
            "image_height": img_h,
            "video_name": vname,
            "source_json_path": str(jpath) if jpath else None,
            "source_image_path": str(src_img) if src_img else None,
        }

        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            stype = str(shape.get("shape_type") or "").strip().lower()
            is_point = stype == "point"
            if mode == "centroids" and is_point:
                continue
            if mode == "points" and not is_point:
                continue

            xy = _extract_shape_centroid(shape, img_hw=img_hw)
            if xy is None:
                continue

            vis = visibility_from_labelme_shape(shape)
            vis_code = int(vis) if vis is not None else int(KeypointVisibility.VISIBLE)
            if vis_code <= int(KeypointVisibility.MISSING):
                continue

            explicit_inst, explicit_kp, gid, raw_label = (
                _extract_explicit_shape_identity(
                    shape,
                    payload_instance=payload_instance,
                    pose_schema=pose_schema,
                )
            )
            if not (explicit_kp or raw_label):
                continue

            flags = (
                shape.get("flags") if isinstance(shape.get("flags"), Mapping) else {}
            )
            raw_obs.append(
                {
                    "frame_index": int(fidx),
                    "x": float(xy[0]),
                    "y": float(xy[1]),
                    "score": _extract_shape_score(shape),
                    "visibility": vis_code,
                    "is_predicted": bool(flags.get("predicted", False)),
                    "is_point": is_point,
                    "explicit_inst": explicit_inst,
                    "explicit_kp": explicit_kp,
                    "gid": gid,
                    "raw_label": raw_label,
                    "payload_instance": payload_instance,
                }
            )

    if not raw_obs:
        return []

    # Infer multi-animal prefix splits (e.g. mouse_1_nose / mouse_2_nose) for unprefixed shapes.
    unprefixed_labels = [
        o["raw_label"]
        for o in raw_obs
        if not (o["explicit_inst"] and o["explicit_kp"]) and o["raw_label"]
    ]
    inferred_splits = _infer_underscore_instance_splits(
        unprefixed_labels, schema_obj=pose_schema
    )

    known_parents: set[str] = set()
    for o in raw_obs:
        if o["explicit_inst"] and o["explicit_kp"]:
            known_parents.add(o["explicit_inst"])
        elif o["raw_label"] in inferred_splits:
            known_parents.add(inferred_splits[o["raw_label"]][0])

    # Collect remaining unprefixed entries for dataset-wide entity resolution.
    unprefixed_entries: List[Tuple[str, Optional[int]]] = []
    for o in raw_obs:
        if o["explicit_inst"] and o["explicit_kp"]:
            continue
        if o["raw_label"] in inferred_splits:
            continue
        if o["raw_label"] in known_parents:
            continue
        if o["explicit_inst"] and o["raw_label"] == o["explicit_inst"]:
            continue
        unprefixed_entries.append((o["raw_label"], o["gid"]))

    entity_plan = _resolve_unprefixed_entity_plan(
        unprefixed_entries,
        schema_obj=pose_schema,
        default_instance=default_instance,
        tid_prefix="instance",
    )

    by_frame: Dict[int, Dict[Tuple[str, Optional[int]], PoseInstance]] = {}
    order_by_frame: Dict[int, List[Tuple[str, Optional[int]]]] = {}
    kp_meta_by_slot: Dict[Tuple[int, str, Optional[int], str], Tuple[bool, float]] = {}

    for o in raw_obs:
        fidx = o["frame_index"]
        gid = o["gid"]
        raw_label = o["raw_label"]

        if o["explicit_inst"] and o["explicit_kp"]:
            inst_name = o["explicit_inst"]
            kp_name = o["explicit_kp"]
        elif raw_label in inferred_splits:
            inst_name, kp_name = inferred_splits[raw_label]
        elif raw_label in known_parents:
            inst_name = raw_label
            kp_name = "centroid"
        elif o["explicit_inst"] and raw_label == o["explicit_inst"]:
            inst_name = o["explicit_inst"]
            kp_name = "centroid"
        else:
            inst_name, kp_name = entity_plan.get(
                (raw_label, gid),
                (o["payload_instance"] or default_instance, raw_label),
            )
            if inst_name == default_instance and o["payload_instance"]:
                inst_name = o["payload_instance"]

        # When multiple observations resolve to the same named instance (e.g. parent + parts),
        # merge them under a single per-frame PoseInstance key.
        key = (inst_name, gid if inst_name.startswith("instance_") else None)
        fmap = by_frame.setdefault(fidx, {})
        if key not in fmap:
            fmap[key] = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=gid,
                is_predicted=bool(o["is_predicted"]),
            )
            order_by_frame.setdefault(fidx, []).append(key)
        inst_obj = fmap[key]
        if inst_obj.track_id is None and gid is not None:
            inst_obj.track_id = gid

        slot = (fidx, key[0], key[1], kp_name)
        new_score = float(o["score"]) if o["score"] is not None else -1.0
        prev_meta = kp_meta_by_slot.get(slot)
        if prev_meta is not None:
            prev_is_point, prev_score = prev_meta
            # Points take precedence over polygon centroids; otherwise keep higher confidence.
            if prev_is_point and not o["is_point"]:
                continue
            if prev_is_point == o["is_point"] and prev_score > new_score:
                continue

        kp_meta_by_slot[slot] = (bool(o["is_point"]), new_score)
        inst_obj.keypoints[kp_name] = PosePoint(
            x=o["x"],
            y=o["y"],
            score=o["score"],
            visibility=o["visibility"],
        )
        if o["is_predicted"]:
            inst_obj.is_predicted = True

    frames: List[PoseFrame] = []
    for fidx in sorted(by_frame.keys()):
        instances = [
            by_frame[fidx][k]
            for k in order_by_frame.get(fidx, [])
            if by_frame[fidx][k].keypoints
        ]
        if not instances:
            continue
        for inst_obj in instances:
            scores = [
                pt.score
                for pt in inst_obj.keypoints.values()
                if pt.score is not None and math.isfinite(pt.score)
            ]
            if scores and inst_obj.score is None:
                inst_obj.score = sum(scores) / len(scores)
        meta = frame_meta[fidx]
        frames.append(
            PoseFrame(
                frame_index=int(fidx),
                instances=instances,
                image_path=meta["image_path"],
                image_width=meta["image_width"],
                image_height=meta["image_height"],
                video_index=0,
                video_name=meta["video_name"],
                source_json_path=meta["source_json_path"],
                source_image_path=meta["source_image_path"],
            )
        )
    return frames


_MOUSE_BODY_PART_ALIASES: Dict[str, str] = {
    "head": "head",
    "skull": "head",
    "snout": "snout",
    "nose": "snout",
    "rostrum": "snout",
    "muzzle": "snout",
    "ear": "ear",
    "ears": "ear",
    "left_ear": "ear",
    "right_ear": "ear",
    "torso": "torso",
    "body": "torso",
    "trunk": "torso",
    "back": "torso",
    "abdomen": "torso",
    "tail": "tail",
    "tail_base": "tail",
    "tail_tip": "tail",
}

_INSECT_BODY_PART_ALIASES: Dict[str, str] = {
    "head": "head",
    "thorax": "thorax",
    "abdomen": "abdomen",
}


def _infer_frame_hw(
    payload: Mapping[str, Any],
    source_json_path: Optional[Path],
) -> Tuple[int, int]:
    img_w = payload.get("imageWidth")
    img_h = payload.get("imageHeight")
    if (
        is_finite_number(img_w)
        and is_finite_number(img_h)
        and int(img_w) > 0
        and int(img_h) > 0
    ):
        return int(img_h), int(img_w)
    if source_json_path is not None:
        sidecar = _find_sidecar_image(source_json_path, payload)
        if sidecar is not None:
            try:
                from PIL import Image

                with Image.open(sidecar) as im:
                    if im.width > 0 and im.height > 0:
                        return int(im.height), int(im.width)
            except Exception:
                pass
    max_x = 0.0
    max_y = 0.0
    for shape in payload.get("shapes") or []:
        if not isinstance(shape, Mapping):
            continue
        for pt in shape.get("points") or []:
            if (
                isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and is_finite_number(pt[0])
                and is_finite_number(pt[1])
            ):
                max_x = max(max_x, float(pt[0]))
                max_y = max(max_y, float(pt[1]))
    return max(64, int(math.ceil(max_y)) + 16), max(64, int(math.ceil(max_x)) + 16)


def _load_body_part_pose_helpers():
    try:
        import numpy as np
        from annolid.postprocessing.body_part_to_pose import (
            CALMS7_KEYPOINTS,
            INSECT_3TAGMA_KEYPOINTS,
            extract_insect_pose_from_part_masks,
            extract_pose_from_part_masks,
            group_part_detections_to_pose_frame,
        )
    except ImportError as exc:
        raise ImportError(
            "shape_mode='body_parts' requires 'numpy' and 'opencv-python' (cv2). "
            "Install OpenCV or use shape_mode='centroids' / 'auto'."
        ) from exc
    return (
        np,
        CALMS7_KEYPOINTS,
        INSECT_3TAGMA_KEYPOINTS,
        extract_insect_pose_from_part_masks,
        extract_pose_from_part_masks,
        group_part_detections_to_pose_frame,
    )


def _decode_coco_rle_mask(raw_seg: Any) -> Optional[Any]:
    """Safely decode a COCO RLE dict or stringified dict into a 2D float32 mask."""
    if raw_seg is None:
        return None
    rle: Optional[Mapping[str, Any]] = None
    if isinstance(raw_seg, Mapping):
        rle = raw_seg
    elif isinstance(raw_seg, str):
        text = raw_seg.strip()
        if not text or text.lower() in {"none", "nan", "null", "{}"}:
            return None
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError, TypeError):
                return None
        if isinstance(parsed, Mapping):
            rle = parsed
    if not rle or "counts" not in rle or "size" not in rle:
        return None

    try:
        import numpy as np
        import pycocotools.mask as mask_util
    except ImportError as exc:
        raise ImportError(
            "Decoding COCO RLE masks from tracking CSV for shape_mode='body_parts' "
            "requires 'pycocotools' and 'numpy'."
        ) from exc

    rle_payload = dict(rle)
    counts = rle_payload.get("counts")
    size = rle_payload.get("size")
    if isinstance(counts, list) and isinstance(size, (list, tuple)) and len(size) == 2:
        try:
            rle_payload = mask_util.frPyObjects(rle_payload, int(size[0]), int(size[1]))
        except Exception:
            return None
    elif isinstance(counts, str):
        rle_payload["counts"] = counts.encode("utf-8")

    try:
        decoded = mask_util.decode(rle_payload)
    except Exception:
        return None
    arr = np.asarray(decoded, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    return arr


def _strip_part_query_suffix(label: str) -> str:
    return str(label or "").split("#", 1)[0].strip()


def _solve_body_part_frame_instances(
    *,
    fidx: int,
    rasterized: Sequence[Mapping[str, Any]],
    image_hw: Tuple[int, int],
    insect_mode: bool,
    prev_headings: Dict[str, Any],
    payload_instance: str,
    default_instance: str,
    np_mod: Any,
    extract_insect_fn: Any,
    extract_mouse_fn: Any,
    group_mouse_fn: Any,
) -> Tuple[List[PoseInstance], Dict[str, Any]]:
    """Derive per-frame ``PoseInstance`` skeletons from rasterized part/parent masks."""
    h, w = image_hw
    part_aliases = (
        _INSECT_BODY_PART_ALIASES if insect_mode else _MOUSE_BODY_PART_ALIASES
    )
    has_explicit_parents = any(
        item["explicit_inst"] and item["explicit_kp"] for item in rasterized
    )

    frame_instances: List[PoseInstance] = []
    if has_explicit_parents:
        by_parent: Dict[str, Dict[str, Any]] = {}
        parent_order: List[str] = []
        for item in rasterized:
            if item["explicit_inst"] and item["explicit_kp"]:
                pname = item["explicit_inst"]
                kp_clean = _strip_part_query_suffix(item["explicit_kp"]).lower()
                p_chan = part_aliases.get(kp_clean)
                if pname not in by_parent:
                    by_parent[pname] = {
                        "parent_mask": None,
                        "parts": {},
                        "ears": [],
                        "score": item["score"],
                        "gid": item["gid"],
                    }
                    parent_order.append(pname)
                bucket = by_parent[pname]
                if p_chan == "ear" and not insect_mode:
                    bucket["ears"].append(item["mask"])
                elif p_chan is not None:
                    existing_m = bucket["parts"].get(p_chan)
                    bucket["parts"][p_chan] = (
                        item["mask"]
                        if existing_m is None
                        else np_mod.maximum(existing_m, item["mask"])
                    )
        # Attach matching whole-animal parent masks if present.
        for item in rasterized:
            if item["explicit_inst"] and item["explicit_kp"]:
                continue
            pname = item["explicit_inst"] or item["raw_label"]
            if pname in by_parent:
                existing_pm = by_parent[pname]["parent_mask"]
                by_parent[pname]["parent_mask"] = (
                    item["mask"]
                    if existing_pm is None
                    else np_mod.maximum(existing_pm, item["mask"])
                )
                by_parent[pname]["score"] = item["score"]

        for idx_p, pname in enumerate(parent_order):
            bucket = by_parent[pname]
            if insect_mode:
                kps, heading_u = extract_insect_fn(
                    bucket["parts"],
                    prev_heading_u=prev_headings.get(pname),
                )
                skel_name = "insect_3tagma_5kp"
            else:
                kps, heading_u = extract_mouse_fn(
                    bucket["parts"],
                    instance_mask=bucket["parent_mask"],
                    ear_masks=bucket["ears"] or None,
                    prev_heading_u=prev_headings.get(pname),
                )
                skel_name = "mouse_calms21_7kp"
            if heading_u is not None:
                prev_headings[pname] = heading_u
            if kps:
                frame_instances.append(
                    PoseInstance(
                        instance_name=pname,
                        keypoints=kps,
                        track_id=(
                            bucket["gid"] if bucket["gid"] is not None else idx_p
                        ),
                        skeleton_name=skel_name,
                        score=float(bucket["score"]),
                        is_predicted=True,
                    )
                )
        return frame_instances, prev_headings

    if insect_mode:
        parts: Dict[str, Any] = {}
        for item in rasterized:
            chan = _INSECT_BODY_PART_ALIASES.get(
                _strip_part_query_suffix(item["raw_label"]).lower()
            )
            if chan is not None:
                parts[chan] = (
                    item["mask"]
                    if chan not in parts
                    else np_mod.maximum(parts[chan], item["mask"])
                )
        inst_name = payload_instance or default_instance or "fly"
        kps, heading_u = extract_insect_fn(
            parts,
            prev_heading_u=prev_headings.get(inst_name),
        )
        if heading_u is not None:
            prev_headings[inst_name] = heading_u
        if kps:
            frame_instances.append(
                PoseInstance(
                    instance_name=inst_name,
                    keypoints=kps,
                    track_id=0,
                    skeleton_name="insect_3tagma_5kp",
                    score=1.0,
                    is_predicted=True,
                )
            )
        return frame_instances, prev_headings

    parent_classes: List[str] = []
    detections: List[Dict[str, Any]] = []
    for item in rasterized:
        raw_lbl = _strip_part_query_suffix(item["raw_label"])
        mapped_part = _MOUSE_BODY_PART_ALIASES.get(raw_lbl.lower())
        if mapped_part is not None:
            detections.append(
                {
                    "class_name": mapped_part,
                    "score": float(item["score"]),
                    "mask": item["mask"],
                }
            )
        else:
            if raw_lbl and raw_lbl not in parent_classes:
                parent_classes.append(raw_lbl)
            detections.append(
                {
                    "class_name": raw_lbl or default_instance,
                    "score": float(item["score"]),
                    "mask": item["mask"],
                }
            )

    if parent_classes:
        pose_frame, prev_headings = group_mouse_fn(
            detections,
            frame_index=int(fidx),
            image_hw=(h, w),
            parent_classes=parent_classes,
            prev_headings=prev_headings,
            dedup_parents=False,
        )
        return list(pose_frame.instances), prev_headings

    parts = {}
    ears: List[Any] = []
    for det in detections:
        cname = det["class_name"]
        if cname == "ear":
            ears.append(det["mask"])
        else:
            parts[cname] = (
                det["mask"]
                if cname not in parts
                else np_mod.maximum(parts[cname], det["mask"])
            )
    inst_name = payload_instance or default_instance or "mouse"
    kps, heading_u = extract_mouse_fn(
        parts,
        ear_masks=ears or None,
        prev_heading_u=prev_headings.get(inst_name),
    )
    if heading_u is not None:
        prev_headings[inst_name] = heading_u
    if kps:
        frame_instances.append(
            PoseInstance(
                instance_name=inst_name,
                keypoints=kps,
                track_id=0,
                skeleton_name="mouse_calms21_7kp",
                score=1.0,
                is_predicted=True,
            )
        )
    return frame_instances, prev_headings


def _finalize_body_part_pose_dataset(
    frames: List[PoseFrame],
    *,
    insect_mode: bool,
    source_path: Path,
    source_format: str,
    calms7_keypoints: Sequence[str],
    insect_keypoints: Sequence[str],
) -> PoseDataset:
    if insect_mode:
        kps_order = list(insect_keypoints)
        edges = [
            ("head_tip", "neck_joint"),
            ("neck_joint", "thorax_center"),
            ("thorax_center", "thorax_abdomen_joint"),
            ("thorax_abdomen_joint", "abdomen_tip"),
        ]
        sym_pairs: List[Tuple[str, str]] = []
    else:
        preset = POSE_SCHEMA_PRESETS["Mouse CalMS21 / MARS (7 keypoints)"]
        kps_order = list(calms7_keypoints)
        edges = list(preset["edges"])
        sym_pairs = list(preset["symmetry_pairs"])

    dataset = PoseDataset(
        frames=frames,
        keypoints=kps_order,
        edges=edges,
        symmetry_pairs=sym_pairs,
        instances=[],
        scorer="annolid",
        source_format=source_format,
        metadata={
            "source_path": str(source_path),
            "shape_mode_used": "body_parts",
        },
    )
    dataset.instances = dataset.resolved_instances()
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def _build_body_part_pose_dataset(
    ordered_payloads: Sequence[Tuple[int, Mapping[str, Any], Optional[Path], str]],
    *,
    source_path: Path,
    source_format: str,
    pose_schema: Optional[PoseSchema],
    default_instance: str = "mouse",
) -> PoseDataset:
    """Derive canonical pose keypoints from Annolid body-part polygon/mask annotations."""
    (
        np_mod,
        calms7_keypoints,
        insect_keypoints,
        extract_insect_fn,
        extract_mouse_fn,
        group_mouse_fn,
    ) = _load_body_part_pose_helpers()
    from annolid.utils.annotation_compat import shape_to_mask

    # Detect whether any frame contains insect tagmata ("thorax") to select insect vs mouse geometry.
    observed_part_tokens: set[str] = set()
    for _fidx, payload, _jpath, _vname in ordered_payloads:
        for shape in payload.get("shapes") or []:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            part_lbl = extract_body_part_label(shape) or str(shape.get("label") or "")
            tok = _strip_part_query_suffix(part_lbl).lower()
            if tok:
                observed_part_tokens.add(tok)
    insect_mode = "thorax" in observed_part_tokens

    frames: List[PoseFrame] = []
    prev_headings: Dict[str, Any] = {}

    for fidx, payload, jpath, vname in sorted(
        ordered_payloads, key=lambda item: item[0]
    ):
        shapes = payload.get("shapes")
        if not isinstance(shapes, list) or not shapes:
            continue
        h, w = _infer_frame_hw(payload, jpath)
        src_img = _find_sidecar_image(jpath, payload) if jpath is not None else None
        payload_instance = str(payload.get("instance_label") or "").strip()

        rasterized: List[Dict[str, Any]] = []
        for shape in shapes:
            if not isinstance(shape, Mapping) or is_zone_shape_payload(shape):
                continue
            stype = str(shape.get("shape_type") or "polygon").strip().lower()
            if stype == "point":
                continue
            pts = shape.get("points") or []
            if stype != "mask" and (not isinstance(pts, list) or len(pts) < 2):
                continue
            try:
                mask_bool = shape_to_mask(
                    (h, w),
                    pts,
                    shape_type=stype,
                    mask=shape.get("mask"),
                )
            except Exception:
                continue
            mask_f32 = np_mod.asarray(mask_bool, dtype=np_mod.float32)
            if int(np_mod.count_nonzero(mask_f32 > 0.35)) < 3:
                continue

            explicit_inst, explicit_kp, gid, raw_label = (
                _extract_explicit_shape_identity(
                    shape,
                    payload_instance=payload_instance,
                    pose_schema=pose_schema,
                )
            )
            rasterized.append(
                {
                    "mask": mask_f32,
                    "score": _extract_shape_score(shape) or 1.0,
                    "raw_label": raw_label,
                    "explicit_inst": explicit_inst,
                    "explicit_kp": explicit_kp,
                    "gid": gid,
                    "is_part": is_body_part_shape_payload(shape)
                    or bool(explicit_inst and explicit_kp),
                }
            )

        if not rasterized:
            continue

        frame_instances, prev_headings = _solve_body_part_frame_instances(
            fidx=int(fidx),
            rasterized=rasterized,
            image_hw=(h, w),
            insect_mode=insect_mode,
            prev_headings=prev_headings,
            payload_instance=payload_instance,
            default_instance=default_instance,
            np_mod=np_mod,
            extract_insect_fn=extract_insect_fn,
            extract_mouse_fn=extract_mouse_fn,
            group_mouse_fn=group_mouse_fn,
        )
        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=int(fidx),
                    instances=frame_instances,
                    image_path=str(
                        payload.get("imagePath") or (src_img.name if src_img else "")
                    ),
                    image_width=w,
                    image_height=h,
                    video_index=0,
                    video_name=vname,
                    source_json_path=str(jpath) if jpath else None,
                    source_image_path=str(src_img) if src_img else None,
                )
            )

    return _finalize_body_part_pose_dataset(
        frames,
        insect_mode=insect_mode,
        source_path=source_path,
        source_format=source_format,
        calms7_keypoints=calms7_keypoints,
        insect_keypoints=insect_keypoints,
    )


def _read_body_part_pose_from_tracking_csv(
    csv_path: Path,
    *,
    schema_obj: Optional[PoseSchema],
    default_instance: str = "mouse",
) -> PoseDataset:
    """Derive canonical pose keypoints from COCO RLE masks stored in ``*_tracking.csv``."""
    (
        np_mod,
        calms7_keypoints,
        insect_keypoints,
        extract_insect_fn,
        extract_mouse_fn,
        group_mouse_fn,
    ) = _load_body_part_pose_helpers()

    raw_mask_rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty tracking CSV: {csv_path}")
        fields = list(reader.fieldnames)
        frame_col = _resolve_csv_header_column(
            fields, ("frame_number", "frame", "frame_idx", "frame_index")
        )
        inst_col = _resolve_csv_header_column(
            fields, ("instance_name", "instance_label", "label")
        )
        seg_col = _resolve_csv_header_column(fields, ("segmentation", "mask", "rle"))
        score_col = _resolve_csv_header_column(
            fields, ("class_score", "score", "confidence", "likelihood")
        )
        tid_col = _resolve_csv_header_column(
            fields, ("tracking_id", "track_id", "group_id")
        )
        if frame_col is None or inst_col is None:
            raise ValueError(
                f"Tracking CSV '{csv_path.name}' must contain frame_number and instance_name columns."
            )
        if seg_col is None:
            raise ValueError(
                f"shape_mode='body_parts' requires a 'segmentation' column with COCO RLE masks "
                f"(or a LabelMe/AnnotationStore directory with polygon/mask shapes): {csv_path.name}"
            )

        for row in reader:
            raw_frame = row.get(frame_col)
            raw_name = str(row.get(inst_col) or "").strip()
            if not raw_name or not is_finite_number(raw_frame):
                continue
            mask_f32 = _decode_coco_rle_mask(row.get(seg_col))
            if mask_f32 is None or int(np_mod.count_nonzero(mask_f32 > 0.35)) < 3:
                continue
            raw_score = row.get(score_col) if score_col else None
            score = float(raw_score) if is_finite_number(raw_score) else 1.0
            raw_tid = row.get(tid_col) if tid_col else None
            tid = int(float(raw_tid)) if is_finite_number(raw_tid) else None
            raw_mask_rows.append(
                {
                    "frame_index": int(float(raw_frame)),
                    "raw_label": raw_name,
                    "mask": mask_f32,
                    "score": score,
                    "gid": tid,
                }
            )

    if not raw_mask_rows:
        raise ValueError(
            f"shape_mode='body_parts' found no decodable COCO RLE masks in '{csv_path.name}'. "
            "Supply a LabelMe/AnnotationStore folder with polygon/mask shapes or a tracking CSV with RLE segmentations."
        )

    unprefixed = [r["raw_label"] for r in raw_mask_rows if ":" not in r["raw_label"]]
    inferred_splits = _infer_underscore_instance_splits(
        unprefixed, schema_obj=schema_obj
    )

    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    observed_tokens: set[str] = set()
    for r in raw_mask_rows:
        raw_name = r["raw_label"]
        explicit_inst = ""
        explicit_kp = ""
        if ":" in raw_name:
            parent, part = split_body_part_csv_instance_name(raw_name)
            if parent and part:
                explicit_inst, explicit_kp = parent, part
        if not explicit_kp and schema_obj is not None:
            stripped_inst, stripped_kp = schema_obj.strip_instance_prefix(raw_name)
            if stripped_inst and stripped_kp:
                explicit_inst, explicit_kp = stripped_inst, stripped_kp
        if not explicit_kp and raw_name in inferred_splits:
            explicit_inst, explicit_kp = inferred_splits[raw_name]

        tok = _strip_part_query_suffix(explicit_kp or raw_name).lower()
        if tok:
            observed_tokens.add(tok)

        by_frame.setdefault(r["frame_index"], []).append(
            {
                "mask": r["mask"],
                "score": r["score"],
                "raw_label": raw_name,
                "explicit_inst": explicit_inst,
                "explicit_kp": explicit_kp,
                "gid": r["gid"],
                "is_part": bool(explicit_inst and explicit_kp),
            }
        )

    insect_mode = "thorax" in observed_tokens
    frames: List[PoseFrame] = []
    prev_headings: Dict[str, Any] = {}
    for fidx in sorted(by_frame.keys()):
        items = by_frame[fidx]
        h, w = int(items[0]["mask"].shape[0]), int(items[0]["mask"].shape[1])
        frame_instances, prev_headings = _solve_body_part_frame_instances(
            fidx=fidx,
            rasterized=items,
            image_hw=(h, w),
            insect_mode=insect_mode,
            prev_headings=prev_headings,
            payload_instance="",
            default_instance=default_instance,
            np_mod=np_mod,
            extract_insect_fn=extract_insect_fn,
            extract_mouse_fn=extract_mouse_fn,
            group_mouse_fn=group_mouse_fn,
        )
        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=fidx,
                    instances=frame_instances,
                    image_width=w,
                    image_height=h,
                    video_index=0,
                    video_name=csv_path.stem,
                )
            )

    return _finalize_body_part_pose_dataset(
        frames,
        insect_mode=insect_mode,
        source_path=csv_path,
        source_format="annolid_tracking_csv",
        calms7_keypoints=calms7_keypoints,
        insect_keypoints=insect_keypoints,
    )


def read_pose_from_labelme_dir(
    source_dir: str | Path,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    recursive: bool = False,
    include_annotation_store: bool = True,
    shape_mode: str = "auto",
    default_instance: str = "instance_0",
) -> PoseDataset:
    """Read pose observations from a LabelMe JSON directory (and AnnotationStore).

    Parameters
    ----------
    shape_mode:
        - ``"auto"`` (default): reads ``point`` shapes when present; otherwise
          automatically extracts centroids from non-zone Annolid model shapes
          (polygons, masks, rectangles, circles).
        - ``"points"``: strictly ``point`` shapes only.
        - ``"centroids"``: centroids of non-zone polygon/mask/rectangle/circle shapes.
        - ``"all"``: both ``point`` shapes and non-point shape centroids.
        - ``"body_parts"``: derives canonical 7-keypoint mouse (or 5-keypoint insect)
          pose skeletons from body-part segmentation polygons/masks.
    """
    mode = normalize_shape_mode(shape_mode)
    root = Path(source_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"LabelMe directory not found: {root}")

    schema_obj: Optional[PoseSchema]
    if isinstance(pose_schema, PoseSchema):
        schema_obj = pose_schema
    elif isinstance(pose_schema, (str, Path)):
        schema_obj = PoseSchema.load(pose_schema)
    else:
        schema_obj = _discover_pose_schema_for_path(root)

    if root.is_file() and root.suffix.lower() == ".json":
        payload = load_labelme_json(root)
        fidx = _extract_frame_index_from_stem(root.stem) or 0
        ordered_payloads = [(fidx, payload, root, root.parent.name)]
        if mode == "body_parts":
            return _build_body_part_pose_dataset(
                ordered_payloads,
                source_path=root,
                source_format="labelme_json",
                pose_schema=schema_obj,
                default_instance=default_instance,
            )
        effective_mode = (
            "points"
            if (
                mode == "points"
                or (mode == "auto" and _has_any_valid_point_shape(ordered_payloads))
            )
            else ("all" if mode == "all" else "centroids")
        )
        if effective_mode == "points":
            frames = [
                _parse_labelme_payload_to_frame(
                    payload,
                    frame_index=fidx,
                    pose_schema=schema_obj,
                    source_json_path=root,
                    video_name=root.parent.name,
                )
            ]
        else:
            frames = _build_shape_pose_frames(
                ordered_payloads,
                pose_schema=schema_obj,
                mode=effective_mode,
                default_instance=default_instance,
            )
        dataset = PoseDataset(
            frames=frames,
            keypoints=list(schema_obj.keypoints) if schema_obj else [],
            edges=list(schema_obj.edges) if schema_obj else [],
            symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
            instances=list(schema_obj.instances) if schema_obj else [],
            scorer="annolid",
            source_format="labelme_json",
            metadata={
                "source_path": str(root),
                "shape_mode_used": effective_mode,
            },
        )
        dataset.keypoints = dataset.resolved_keypoints()
        dataset.instances = dataset.resolved_instances()
        dataset.multi_animal = dataset.is_multi_animal()
        return dataset

    # Collect per-frame payloads from AnnotationStore(s) first, then override with manual JSONs.
    # Scope by parent directory so recursive multi-video reads never collide on frame index.
    frame_payloads_by_dir: Dict[
        Path, Dict[int, Tuple[Mapping[str, Any], Optional[Path]]]
    ] = {}
    ordered_non_numeric: List[Tuple[Path, Mapping[str, Any]]] = []

    if include_annotation_store:
        store_files = sorted(
            root.rglob("*_annotations.ndjson")
            if recursive
            else root.glob("*_annotations.ndjson")
        )
        for store_path in store_files:
            store_dir = store_path.parent.resolve() if recursive else root.resolve()
            bucket = frame_payloads_by_dir.setdefault(store_dir, {})
            store = AnnotationStore(store_path)
            for fidx in sorted(store.iter_frames()):
                rec = store.get_frame(fidx)
                if isinstance(rec, Mapping):
                    bucket[int(fidx)] = (rec, None)

    json_iter = root.rglob("*.json") if recursive else root.glob("*.json")
    for json_path in sorted(json_iter):
        if not json_path.is_file() or _is_non_frame_metadata_json(json_path):
            continue
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            continue
        if not isinstance(payload, Mapping) or "shapes" not in payload:
            continue
        fidx = _extract_frame_index_from_stem(json_path.stem)
        if fidx is not None:
            dir_key = json_path.parent.resolve() if recursive else root.resolve()
            frame_payloads_by_dir.setdefault(dir_key, {})[fidx] = (payload, json_path)
        else:
            ordered_non_numeric.append((json_path, payload))

    ordered_payloads: List[Tuple[int, Mapping[str, Any], Optional[Path], str]] = []
    if recursive and len(frame_payloads_by_dir) > 1:
        seq_idx = 0
        for dir_key in sorted(frame_payloads_by_dir.keys()):
            bucket = frame_payloads_by_dir[dir_key]
            for _fidx in sorted(bucket.keys()):
                payload, jpath = bucket[_fidx]
                ordered_payloads.append((seq_idx, payload, jpath, dir_key.name))
                seq_idx += 1
        next_idx = seq_idx
    else:
        single_bucket = (
            next(iter(frame_payloads_by_dir.values())) if frame_payloads_by_dir else {}
        )
        single_group = (
            next(iter(frame_payloads_by_dir.keys())).name
            if frame_payloads_by_dir
            else root.name
        )
        for fidx in sorted(single_bucket.keys()):
            payload, jpath = single_bucket[fidx]
            ordered_payloads.append((fidx, payload, jpath, single_group))
        next_idx = (max(single_bucket.keys()) + 1) if single_bucket else 0

    for jpath, payload in ordered_non_numeric:
        ordered_payloads.append((next_idx, payload, jpath, jpath.parent.name))
        next_idx += 1

    if mode == "body_parts":
        return _build_body_part_pose_dataset(
            ordered_payloads,
            source_path=root,
            source_format="labelme_dir",
            pose_schema=schema_obj,
            default_instance=default_instance,
        )

    effective_mode = (
        "points"
        if (
            mode == "points"
            or (mode == "auto" and _has_any_valid_point_shape(ordered_payloads))
        )
        else ("all" if mode == "all" else "centroids")
    )

    if effective_mode == "points":
        frames = []
        for fidx, payload, jpath, vname in ordered_payloads:
            frame = _parse_labelme_payload_to_frame(
                payload,
                frame_index=fidx,
                pose_schema=schema_obj,
                source_json_path=jpath,
                video_name=vname,
            )
            if frame.instances:
                frames.append(frame)
    else:
        frames = _build_shape_pose_frames(
            ordered_payloads,
            pose_schema=schema_obj,
            mode=effective_mode,
            default_instance=default_instance,
        )

    dataset = PoseDataset(
        frames=frames,
        keypoints=list(schema_obj.keypoints) if schema_obj else [],
        edges=list(schema_obj.edges) if schema_obj else [],
        symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
        instances=list(schema_obj.instances) if schema_obj else [],
        scorer="annolid",
        source_format="labelme_dir",
        metadata={
            "source_path": str(root),
            "shape_mode_used": effective_mode,
        },
    )
    dataset.keypoints = dataset.resolved_keypoints()
    dataset.instances = dataset.resolved_instances()
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def _resolve_csv_header_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
) -> Optional[str]:
    lowered = {str(col).strip().lower(): col for col in fieldnames}
    for cand in candidates:
        hit = lowered.get(cand.lower())
        if hit is not None:
            return hit
    return None


def read_pose_from_tracking_csv(
    csv_path: str | Path,
    *,
    pose_schema: Optional[PoseSchema | str | Path] = None,
    default_instance: str = "instance_0",
    shape_mode: str = "auto",
) -> PoseDataset:
    """Read keypoint or object-centroid trajectories from an Annolid ``*_tracking.csv`` or ``*_tracked.csv``."""
    mode = normalize_shape_mode(shape_mode)
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {path}")

    schema_obj: Optional[PoseSchema]
    if isinstance(pose_schema, PoseSchema):
        schema_obj = pose_schema
    elif isinstance(pose_schema, (str, Path)):
        schema_obj = PoseSchema.load(pose_schema)
    else:
        schema_obj = _discover_pose_schema_for_path(path)

    if mode == "body_parts":
        return _read_body_part_pose_from_tracking_csv(
            path,
            schema_obj=schema_obj,
            default_instance=default_instance,
        )

    raw_rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty tracking CSV: {path}")
        fields = list(reader.fieldnames)
        frame_col = _resolve_csv_header_column(
            fields, ("frame_number", "frame", "frame_idx", "frame_index")
        )
        inst_col = _resolve_csv_header_column(
            fields, ("instance_name", "instance_label", "label")
        )
        cx_col = _resolve_csv_header_column(fields, ("cx", "cx_tracked", "cx_tracking"))
        cy_col = _resolve_csv_header_column(fields, ("cy", "cy_tracked", "cy_tracking"))
        x1_col = _resolve_csv_header_column(fields, ("x1", "xmin", "left"))
        y1_col = _resolve_csv_header_column(fields, ("y1", "ymin", "top"))
        x2_col = _resolve_csv_header_column(fields, ("x2", "xmax", "right"))
        y2_col = _resolve_csv_header_column(fields, ("y2", "ymax", "bottom"))
        score_col = _resolve_csv_header_column(
            fields, ("class_score", "score", "confidence", "likelihood")
        )
        tid_col = _resolve_csv_header_column(
            fields, ("tracking_id", "track_id", "group_id")
        )
        if frame_col is None or inst_col is None:
            raise ValueError(
                f"Tracking CSV '{path.name}' must contain frame_number and instance_name columns."
            )

        for row in reader:
            raw_frame = row.get(frame_col)
            raw_name = str(row.get(inst_col) or "").strip()
            if not raw_name or not is_finite_number(raw_frame):
                continue

            raw_x1 = row.get(x1_col) if x1_col else None
            raw_y1 = row.get(y1_col) if y1_col else None
            raw_x2 = row.get(x2_col) if x2_col else None
            raw_y2 = row.get(y2_col) if y2_col else None
            has_bbox = (
                is_finite_number(raw_x1)
                and is_finite_number(raw_y1)
                and is_finite_number(raw_x2)
                and is_finite_number(raw_y2)
            )
            raw_cx = row.get(cx_col) if cx_col else None
            raw_cy = row.get(cy_col) if cy_col else None
            if is_finite_number(raw_cx) and is_finite_number(raw_cy):
                x_val = float(raw_cx)
                y_val = float(raw_cy)
            elif has_bbox:
                x_val = 0.5 * (float(raw_x1) + float(raw_x2))
                y_val = 0.5 * (float(raw_y1) + float(raw_y2))
            else:
                continue

            is_point_row: Optional[bool] = None
            if has_bbox:
                is_point_row = (
                    abs(float(raw_x2) - float(raw_x1)) <= 1e-6
                    and abs(float(raw_y2) - float(raw_y1)) <= 1e-6
                )

            raw_score = row.get(score_col) if score_col else None
            score = float(raw_score) if is_finite_number(raw_score) else None

            raw_tid = row.get(tid_col) if tid_col else None
            tid: Optional[int] = None
            if is_finite_number(raw_tid):
                tid = int(float(raw_tid))

            raw_rows.append(
                {
                    "frame_index": int(float(raw_frame)),
                    "raw_name": raw_name,
                    "x": x_val,
                    "y": y_val,
                    "score": score,
                    "tid": tid,
                    "is_point_row": is_point_row,
                }
            )

    if not raw_rows:
        return PoseDataset(
            frames=[],
            keypoints=list(schema_obj.keypoints) if schema_obj else [],
            edges=list(schema_obj.edges) if schema_obj else [],
            symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
            instances=list(schema_obj.instances) if schema_obj else [],
            scorer="annolid",
            source_format="annolid_tracking_csv",
            metadata={"source_path": str(path), "shape_mode_used": mode},
        )

    has_point_rows = any(r["is_point_row"] is True for r in raw_rows)
    has_region_rows = any(r["is_point_row"] is False for r in raw_rows)
    if mode == "points":
        filtered_rows = [r for r in raw_rows if r["is_point_row"] is not False]
        effective_mode = "points"
    elif mode == "centroids":
        filtered_rows = [r for r in raw_rows if r["is_point_row"] is not True]
        effective_mode = "centroids"
    elif mode == "all":
        filtered_rows = raw_rows
        effective_mode = "all"
    else:
        # "auto": when a tracking CSV mixes point keypoints and parent bounding polygons,
        # keep the point keypoints cleanly; otherwise preserve all tracked centroids/points.
        if has_point_rows and has_region_rows:
            filtered_rows = [r for r in raw_rows if r["is_point_row"] is True]
            effective_mode = "points"
        else:
            filtered_rows = raw_rows
            effective_mode = "points" if has_point_rows else "centroids"

    # First resolve explicit ":" / PoseSchema / inferred multi-animal prefix splits.
    explicit_pairs: Dict[int, Tuple[str, str]] = {}
    unprefixed_names: List[str] = []
    for idx, r in enumerate(filtered_rows):
        raw_name = r["raw_name"]
        if ":" in raw_name:
            parent, part = split_body_part_csv_instance_name(raw_name)
            if parent and part:
                explicit_pairs[idx] = (parent, part)
                continue
        if schema_obj is not None:
            stripped_inst, stripped_kp = schema_obj.strip_instance_prefix(raw_name)
            if stripped_inst and stripped_kp:
                explicit_pairs[idx] = (stripped_inst, stripped_kp)
                continue
        unprefixed_names.append(raw_name)

    inferred_splits = _infer_underscore_instance_splits(
        unprefixed_names, schema_obj=schema_obj
    )
    for idx, r in enumerate(filtered_rows):
        if idx in explicit_pairs:
            continue
        if r["raw_name"] in inferred_splits:
            explicit_pairs[idx] = inferred_splits[r["raw_name"]]

    known_parents = {inst for inst, _kp in explicit_pairs.values()}
    unprefixed_entries: List[Tuple[str, Optional[int]]] = [
        (r["raw_name"], r["tid"])
        for idx, r in enumerate(filtered_rows)
        if idx not in explicit_pairs and r["raw_name"] not in known_parents
    ]
    entity_plan = _resolve_unprefixed_entity_plan(
        unprefixed_entries,
        schema_obj=schema_obj,
        default_instance=default_instance,
        tid_prefix="track",
    )

    by_frame: Dict[int, Dict[str, PoseInstance]] = {}
    slot_priority: Dict[Tuple[int, str, str], Tuple[bool, float]] = {}

    for idx, r in enumerate(filtered_rows):
        fidx = r["frame_index"]
        raw_name = r["raw_name"]
        tid = r["tid"]

        if idx in explicit_pairs:
            inst_name, kp_name = explicit_pairs[idx]
        elif raw_name in known_parents:
            inst_name = raw_name
            kp_name = "centroid"
        else:
            inst_name, kp_name = entity_plan.get(
                (raw_name, tid),
                (f"track_{tid}" if tid is not None else default_instance, raw_name),
            )

        frame_map = by_frame.setdefault(fidx, {})
        inst_obj = frame_map.get(inst_name)
        if inst_obj is None:
            inst_obj = PoseInstance(
                instance_name=inst_name,
                keypoints={},
                track_id=tid,
                is_predicted=True,
            )
            frame_map[inst_name] = inst_obj
        elif inst_obj.track_id is None and tid is not None:
            inst_obj.track_id = tid

        slot = (fidx, inst_name, kp_name)
        new_is_pt = bool(r["is_point_row"] is True)
        new_score = float(r["score"]) if r["score"] is not None else -1.0
        prev = slot_priority.get(slot)
        if prev is not None:
            prev_is_pt, prev_score = prev
            if prev_is_pt and not new_is_pt:
                continue
            if prev_is_pt == new_is_pt and prev_score > new_score:
                continue

        slot_priority[slot] = (new_is_pt, new_score)
        inst_obj.keypoints[kp_name] = PosePoint(
            x=r["x"],
            y=r["y"],
            score=r["score"],
            visibility=int(KeypointVisibility.VISIBLE),
        )

    frames: List[PoseFrame] = []
    for fidx in sorted(by_frame.keys()):
        instances = [inst for inst in by_frame[fidx].values() if inst.keypoints]
        for inst_obj in instances:
            scores = [
                pt.score
                for pt in inst_obj.keypoints.values()
                if pt.score is not None and math.isfinite(pt.score)
            ]
            if scores and inst_obj.score is None:
                inst_obj.score = sum(scores) / len(scores)
        if instances:
            frames.append(
                PoseFrame(
                    frame_index=fidx,
                    instances=instances,
                    video_name=path.stem,
                )
            )

    dataset = PoseDataset(
        frames=frames,
        keypoints=list(schema_obj.keypoints) if schema_obj else [],
        edges=list(schema_obj.edges) if schema_obj else [],
        symmetry_pairs=list(schema_obj.symmetry_pairs) if schema_obj else [],
        instances=list(schema_obj.instances) if schema_obj else [],
        scorer="annolid",
        source_format="annolid_tracking_csv",
        metadata={
            "source_path": str(path),
            "shape_mode_used": effective_mode,
        },
    )
    dataset.keypoints = dataset.resolved_keypoints()
    dataset.instances = dataset.resolved_instances()
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def read_pose_from_coco_json(coco_path: str | Path) -> PoseDataset:
    """Read COCO keypoint (or bbox-center fallback) annotations into a ``PoseDataset``."""
    path = Path(coco_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid COCO JSON payload: {path}")

    images = {
        int(img["id"]): img
        for img in (payload.get("images") or [])
        if isinstance(img, dict) and "id" in img
    }
    categories = {
        int(cat["id"]): cat
        for cat in (payload.get("categories") or [])
        if isinstance(cat, dict) and "id" in cat
    }

    all_kp_names: List[str] = []
    all_edges: List[Tuple[str, str]] = []
    for cat in categories.values():
        kps = cat.get("keypoints")
        if isinstance(kps, list) and kps:
            cat_kps = [str(k).strip() for k in kps if str(k).strip()]
            all_kp_names.extend(cat_kps)
            skel = cat.get("skeleton")
            if isinstance(skel, list):
                for pair in skel:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            ia, ib = int(pair[0]) - 1, int(pair[1]) - 1
                        except (TypeError, ValueError):
                            continue
                        if 0 <= ia < len(cat_kps) and 0 <= ib < len(cat_kps):
                            all_edges.append((cat_kps[ia], cat_kps[ib]))

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    for ann in payload.get("annotations") or []:
        if not isinstance(ann, dict) or "image_id" not in ann:
            continue
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    frames: List[PoseFrame] = []
    img_ids = sorted(set(images.keys()) | set(anns_by_img.keys()))
    for order_idx, img_id in enumerate(img_ids):
        img_meta = images.get(img_id, {})
        file_name = str(img_meta.get("file_name") or "")
        frame_idx = (
            _extract_frame_index_from_stem(Path(file_name).stem) if file_name else None
        )
        if frame_idx is None:
            frame_idx = int(img_id)

        anns = anns_by_img.get(img_id, [])
        frame_instances: List[PoseInstance] = []
        per_cat_count: Dict[str, int] = {}

        for ann in anns:
            cat_id = int(ann.get("category_id", 0))
            cat = categories.get(cat_id, {})
            cat_name = str(cat.get("name") or f"class_{cat_id}").strip()
            cat_kps = (
                [str(k).strip() for k in cat.get("keypoints", [])]
                if isinstance(cat.get("keypoints"), list)
                else []
            )
            track_id_raw = ann.get("track_id", ann.get("instance_id"))
            if track_id_raw is not None and is_finite_number(track_id_raw):
                tid = int(track_id_raw)
                inst_name = f"{cat_name}_{tid}"
            else:
                idx_for_cat = per_cat_count.get(cat_name, 0)
                per_cat_count[cat_name] = idx_for_cat + 1
                tid = idx_for_cat
                inst_name = f"{cat_name}_{idx_for_cat}" if len(anns) > 1 else cat_name

            raw_kps = ann.get("keypoints")
            kps: Dict[str, PosePoint] = {}
            if isinstance(raw_kps, list) and len(raw_kps) >= 3:
                n_kps = len(raw_kps) // 3
                for k_i in range(n_kps):
                    x = raw_kps[3 * k_i]
                    y = raw_kps[3 * k_i + 1]
                    v = raw_kps[3 * k_i + 2]
                    if not (
                        is_finite_number(x)
                        and is_finite_number(y)
                        and is_finite_number(v)
                    ):
                        continue
                    vf = float(v)
                    if vf <= 0:
                        continue
                    vis_code = (
                        int(KeypointVisibility.OCCLUDED)
                        if int(round(vf)) == 1
                        else int(KeypointVisibility.VISIBLE)
                    )
                    kp_label = cat_kps[k_i] if k_i < len(cat_kps) else f"kp_{k_i}"
                    kps[kp_label] = PosePoint(
                        x=float(x),
                        y=float(y),
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else 1.0,
                        visibility=vis_code,
                    )
            elif isinstance(ann.get("bbox"), list) and len(ann["bbox"]) >= 4:
                bx, by, bw, bh = ann["bbox"][:4]
                if all(is_finite_number(v) for v in (bx, by, bw, bh)):
                    cx = float(bx) + float(bw) / 2.0
                    cy = float(by) + float(bh) / 2.0
                    kps[cat_name] = PosePoint(
                        x=cx,
                        y=cy,
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else 1.0,
                        visibility=int(KeypointVisibility.VISIBLE),
                    )
                    inst_name = "centroid"

            if kps:
                frame_instances.append(
                    PoseInstance(
                        instance_name=inst_name,
                        keypoints=kps,
                        track_id=tid,
                        score=float(ann["score"])
                        if is_finite_number(ann.get("score"))
                        else None,
                    )
                )

        if frame_instances:
            frames.append(
                PoseFrame(
                    frame_index=int(frame_idx),
                    instances=frame_instances,
                    image_path=file_name,
                    image_width=int(img_meta["width"])
                    if is_finite_number(img_meta.get("width"))
                    else None,
                    image_height=int(img_meta["height"])
                    if is_finite_number(img_meta.get("height"))
                    else None,
                    video_name=path.stem,
                )
            )

    dataset = PoseDataset(
        frames=frames,
        keypoints=dedup_preserve_order(all_kp_names),
        edges=dedup_pairs(all_edges),
        scorer="coco",
        source_format="coco_json",
        metadata={"source_path": str(path)},
    )
    dataset.keypoints = dataset.resolved_keypoints()
    dataset.instances = dataset.resolved_instances()
    dataset.multi_animal = dataset.is_multi_animal()
    return dataset


def build_label_mapper(
    source_names: Sequence[str],
    pose_schema: Optional[PoseSchema],
) -> Dict[str, str]:
    """Map source keypoint names to canonical ``PoseSchema`` names (case-insensitive)."""
    mapper: Dict[str, str] = {}
    if pose_schema is None or not getattr(pose_schema, "keypoints", None):
        return {name: name for name in source_names}
    try:
        pose_schema.normalize_prefixed_keypoints()
    except Exception:
        pass
    canonical = {
        str(kp).strip().lower(): str(kp).strip() for kp in pose_schema.keypoints
    }
    for name in source_names:
        mapper[name] = canonical.get(str(name).strip().lower(), name)
    return mapper


def build_labelme_point_shape(
    *,
    keypoint_label: str,
    x: float,
    y: float,
    instance_label: Optional[str] = None,
    group_id: Optional[int] = None,
    visibility: int = int(KeypointVisibility.VISIBLE),
    score: Optional[float] = None,
    is_predicted: bool = False,
    prefix_with_instance: bool = False,
    instance_separator: str = "_",
) -> Dict[str, Any]:
    """Construct a LabelMe-safe point shape dict (boolean-only ``flags``)."""
    kp_clean = str(keypoint_label).strip()
    inst_clean = str(instance_label or "").strip()
    sep = str(instance_separator or "_")
    if prefix_with_instance and inst_clean:
        label = f"{inst_clean}{sep}{kp_clean}"
    else:
        label = kp_clean

    vis_int = (
        int(KeypointVisibility.OCCLUDED)
        if int(visibility) == int(KeypointVisibility.OCCLUDED)
        else int(KeypointVisibility.VISIBLE)
    )
    flags: Dict[str, bool] = {
        "kp_visible": bool(vis_int == int(KeypointVisibility.VISIBLE)),
    }
    if is_predicted:
        flags["predicted"] = True

    shape: Dict[str, Any] = {
        "label": label,
        "points": [[float(x), float(y)]],
        "group_id": int(group_id)
        if group_id is not None and int(group_id) >= 0
        else None,
        "shape_type": "point",
        "flags": flags,
        "visible": True,
        "kp_visibility": vis_int,
    }
    if inst_clean:
        shape["instance_label"] = inst_clean
        shape["display_label"] = kp_clean
    if score is not None and math.isfinite(float(score)):
        shape["score"] = round(float(score), 6)
    return shape


def write_pose_to_labelme_dir(
    dataset: PoseDataset,
    out_dir: str | Path,
    *,
    overwrite: bool = True,
    write_pose_schema: bool = True,
    pose_schema_out: Optional[str | Path] = None,
    pose_schema_override: Optional[PoseSchema | str | Path] = None,
    pose_schema_preset: Optional[str] = "auto",
    filename_prefix: Optional[str] = None,
    prefix_labels_with_instance: bool = False,
    instance_separator: str = "_",
    include_occluded: bool = True,
    frame_to_image: Optional[Dict[Tuple[int, int], str]] = None,
    frame_to_wh: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None,
    prefix_multi_video: bool = True,
) -> Dict[str, Any]:
    """Write a ``PoseDataset`` to LabelMe JSON files (+ optional ``pose_schema.json``)."""
    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    user_schema: Optional[PoseSchema]
    if isinstance(pose_schema_override, PoseSchema):
        user_schema = pose_schema_override
    elif isinstance(pose_schema_override, (str, Path)):
        user_schema = PoseSchema.load(pose_schema_override)
    else:
        user_schema = None

    label_map = build_label_mapper(dataset.resolved_keypoints(), user_schema)
    instances_order = dataset.resolved_instances()
    inst_to_gid = {name: idx for idx, name in enumerate(instances_order)}
    is_multi = dataset.is_multi_animal()

    used_video_indices = sorted({int(f.video_index) for f in dataset.frames})
    multi_video = prefix_multi_video and len(used_video_indices) > 1

    written = 0
    skipped = 0
    total_points = 0
    written_files: List[str] = []

    for frame in sorted(dataset.frames, key=lambda f: (f.video_index, f.frame_index)):
        key = (int(frame.video_index), int(frame.frame_index))
        shapes: List[Dict[str, Any]] = []

        for local_idx, inst in enumerate(frame.instances):
            inst_name = str(inst.instance_name or "").strip()
            if inst.track_id is not None and int(inst.track_id) >= 0:
                gid: Optional[int] = int(inst.track_id)
            elif is_multi:
                gid = inst_to_gid.get(inst_name, local_idx)
            else:
                gid = None

            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid:
                    continue
                if not include_occluded and int(pt.visibility) == int(
                    KeypointVisibility.OCCLUDED
                ):
                    continue
                mapped_kp = label_map.get(kp_name, kp_name)
                shapes.append(
                    build_labelme_point_shape(
                        keypoint_label=mapped_kp,
                        x=pt.x,
                        y=pt.y,
                        instance_label=inst_name or None,
                        group_id=gid,
                        visibility=pt.visibility,
                        score=pt.score,
                        is_predicted=inst.is_predicted,
                        prefix_with_instance=prefix_labels_with_instance,
                        instance_separator=instance_separator,
                    )
                )
                total_points += 1

        if filename_prefix:
            json_name = f"{filename_prefix}_{int(frame.frame_index):09d}.json"
        elif multi_video:
            vprefix = frame.video_name or f"video{int(frame.video_index)}"
            json_name = f"{vprefix}_{int(frame.frame_index):09d}.json"
        else:
            json_name = f"{int(frame.frame_index):09d}.json"

        out_json = out_root / json_name
        if out_json.exists() and not overwrite:
            skipped += 1
            continue

        img_rel = (
            frame_to_image.get(key, "")
            if frame_to_image is not None
            else (frame.image_path or "")
        )
        if frame_to_wh is not None and key in frame_to_wh:
            w, h = frame_to_wh[key]
        else:
            w = int(frame.image_width or 0)
            h = int(frame.image_height or 0)

        payload: Dict[str, Any] = {
            "version": LABELME_VERSION,
            "flags": {},
            "shapes": shapes,
            "imagePath": img_rel,
            "imageData": None,
            "imageHeight": int(h),
            "imageWidth": int(w),
        }
        if not is_multi and len(instances_order) == 1:
            payload["instance_label"] = instances_order[0]

        atomic_write_json(out_json, payload, indent=2)
        written += 1
        written_files.append(str(out_json))

    schema_written: Optional[str] = None
    if write_pose_schema and dataset.resolved_keypoints():
        schema = dataset.to_pose_schema(
            preset=pose_schema_preset,
            instance_separator=instance_separator,
        )
        schema_target = (
            Path(pose_schema_out).expanduser()
            if pose_schema_out is not None
            else (out_root / "pose_schema.json")
        )
        if not schema_target.is_absolute():
            schema_target = out_root / schema_target
        schema.save(schema_target)
        schema_written = str(schema_target.resolve())

    if user_schema is not None:
        try:
            user_schema.normalize_prefixed_keypoints()
        except Exception:
            pass
        user_schema.save(out_root / "pose_schema_user.json")

    return {
        "output_dir": str(out_root),
        "source_format": dataset.source_format,
        "frames_total": len(dataset.frames),
        "json_written": written,
        "json_skipped_existing": skipped,
        "points_written": total_points,
        "multi_animal": is_multi,
        "keypoints": dataset.resolved_keypoints(),
        "instances": instances_order,
        "pose_schema": schema_written,
        "warnings": list(dataset.warnings),
    }


def write_pose_to_coco_json(
    dataset: PoseDataset,
    output_path: str | Path,
    *,
    category_name: str = "animal",
    pose_schema_preset: str = "auto",
) -> Dict[str, Any]:
    """Export a ``PoseDataset`` to a COCO Keypoints JSON file."""
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    schema = dataset.to_pose_schema(preset=pose_schema_preset)
    keypoints = list(schema.keypoints)
    kp_to_1based = {name: idx + 1 for idx, name in enumerate(keypoints)}
    skeleton_1based = [
        [kp_to_1based[a], kp_to_1based[b]]
        for a, b in schema.base_edges()
        if a in kp_to_1based and b in kp_to_1based
    ]

    categories = [
        {
            "id": 1,
            "name": str(category_name or "animal").strip() or "animal",
            "supercategory": "animal",
            "keypoints": keypoints,
            "skeleton": skeleton_1based,
        }
    ]
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    ann_id = 1

    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )
    for img_idx, frame in enumerate(sorted_frames, start=1):
        fname = (
            str(frame.image_path)
            if frame.image_path
            else f"{frame.video_name or 'frame'}_{int(frame.frame_index):09d}.png"
        )
        width = int(frame.image_width or 0)
        height = int(frame.image_height or 0)
        images.append(
            {
                "id": img_idx,
                "file_name": fname,
                "width": width,
                "height": height,
                "frame_index": int(frame.frame_index),
                "video_index": int(frame.video_index),
            }
        )
        for inst in frame.instances:
            flat_kps: List[float] = []
            xs: List[float] = []
            ys: List[float] = []
            num_kps = 0
            for kp_name in keypoints:
                pt = inst.keypoints.get(kp_name)
                if pt is not None and pt.is_valid and int(pt.visibility) > 0:
                    vis = (
                        int(KeypointVisibility.OCCLUDED)
                        if int(pt.visibility) == int(KeypointVisibility.OCCLUDED)
                        else int(KeypointVisibility.VISIBLE)
                    )
                    flat_kps.extend([round(float(pt.x), 4), round(float(pt.y), 4), vis])
                    xs.append(float(pt.x))
                    ys.append(float(pt.y))
                    num_kps += 1
                else:
                    flat_kps.extend([0.0, 0.0, 0])

            if num_kps == 0:
                continue

            inst_bbox = getattr(inst, "bbox", None)
            if inst_bbox is not None and len(inst_bbox) == 4:
                bx1, by1, bx2, by2 = [float(v) for v in inst_bbox]
                bw = max(1.0, bx2 - bx1)
                bh = max(1.0, by2 - by1)
                bbox = [round(bx1, 4), round(by1, 4), round(bw, 4), round(bh, 4)]
            else:
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                pad = max(4.0, 0.05 * max(max_x - min_x, max_y - min_y, 1.0))
                bx1 = max(0.0, min_x - pad)
                by1 = max(0.0, min_y - pad)
                bw = max(1.0, (max_x - min_x) + 2.0 * pad)
                bh = max(1.0, (max_y - min_y) + 2.0 * pad)
                bbox = [round(bx1, 4), round(by1, 4), round(bw, 4), round(bh, 4)]

            ann_record: Dict[str, Any] = {
                "id": ann_id,
                "image_id": img_idx,
                "category_id": 1,
                "keypoints": flat_kps,
                "num_keypoints": int(num_kps),
                "bbox": bbox,
                "area": round(float(bbox[2] * bbox[3]), 4),
                "iscrowd": 0,
                "instance_name": str(inst.instance_name or ""),
            }
            if inst.track_id is not None:
                ann_record["track_id"] = int(inst.track_id)
            if inst.score is not None and math.isfinite(float(inst.score)):
                ann_record["score"] = round(float(inst.score), 6)
            annotations.append(ann_record)
            ann_id += 1

    payload = {
        "info": {"description": "Annolid Pose Keypoints Export", "version": "1.0"},
        "licenses": [],
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    atomic_write_json(out_path, payload, indent=2)
    return {
        "target_format": "coco_json",
        "output_path": str(out_path),
        "frames_exported": len(images),
        "annotations_exported": len(annotations),
        "keypoints": keypoints,
        "instances": dataset.resolved_instances(),
    }


def write_pose_to_tracking_csv(
    dataset: PoseDataset,
    output_csv: str | Path,
    *,
    default_score: float = 1.0,
) -> Dict[str, Any]:
    """Export a ``PoseDataset`` to Annolid's canonical ``*_tracking.csv`` format.

    Enables running Annolid tracking/zone/kinematics/QC post-processing on outputs
    originating from external pose models (DeepLabCut, Lightning Pose, SLEAP, COCO).
    """
    out_path = Path(output_csv).expanduser().resolve()
    keypoints = dataset.resolved_keypoints()
    if not keypoints:
        raise ValueError(
            "Cannot export Annolid tracking CSV: dataset contains no keypoints."
        )

    instances = dataset.resolved_instances() or ["instance_0"]
    inst_to_tid = {name: idx for idx, name in enumerate(instances)}
    single_centroid_only = keypoints == ["centroid"]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "frame_number",
            "x1",
            "y1",
            "x2",
            "y2",
            "cx",
            "cy",
            "instance_name",
            "class_score",
            "segmentation",
            "tracking_id",
        ]
    )

    sorted_frames = sorted(
        dataset.frames, key=lambda f: (int(f.video_index), int(f.frame_index))
    )
    rows_exported = 0
    frames_with_rows = 0

    for frame in sorted_frames:
        fidx = int(frame.frame_index)
        frame_had_row = False
        for inst in frame.instances:
            inst_name = str(inst.instance_name or "").strip() or instances[0]
            tid = (
                int(inst.track_id)
                if inst.track_id is not None and int(inst.track_id) >= 0
                else inst_to_tid.get(inst_name, 0)
            )
            for kp_name in keypoints:
                pt = inst.keypoints.get(kp_name)
                if pt is None or not pt.is_valid:
                    continue
                x_val = round(float(pt.x), 4)
                y_val = round(float(pt.y), 4)
                if pt.score is not None and math.isfinite(float(pt.score)):
                    score = round(float(pt.score), 6)
                elif inst.score is not None and math.isfinite(float(inst.score)):
                    score = round(float(inst.score), 6)
                else:
                    score = round(float(default_score), 6)
                csv_name = (
                    inst_name
                    if single_centroid_only and inst_name
                    else (f"{inst_name}:{kp_name}" if inst_name else kp_name)
                )
                writer.writerow(
                    [
                        fidx,
                        x_val,
                        y_val,
                        x_val,
                        y_val,
                        x_val,
                        y_val,
                        csv_name,
                        score,
                        "",
                        tid,
                    ]
                )
                rows_exported += 1
                frame_had_row = True
        if frame_had_row:
            frames_with_rows += 1

    atomic_write_text(out_path, buf.getvalue(), encoding="utf-8")
    return {
        "target_format": "annolid_tracking_csv",
        "output_path": str(out_path),
        "frames_exported": frames_with_rows,
        "rows_exported": rows_exported,
        "multi_animal": dataset.is_multi_animal(),
        "keypoints": keypoints,
        "instances": instances,
    }
