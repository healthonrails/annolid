"""Pure shape-materialization and frame-candidate helpers for GUI annotation loading."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from numbers import Number
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Mapping, Optional

from qtpy import QtCore

from annolid.annotation.shape_io import deserialize_shape_record
from annolid.gui.shape import Shape
from annolid.utils.logger import logger

STORE_STANDARD_RECORD_KEYS = frozenset(
    {
        "version",
        "imageData",
        "imagePath",
        "shapes",
        "flags",
        "imageHeight",
        "imageWidth",
        "caption",
        "frame",
        "otherData",
    }
)

_OPEN_SHAPE_TYPES = frozenset({"line", "linestrip", "points"})


def materialize_label_shapes(
    shapes: Iterable[Mapping],
    *,
    label_flags: Optional[Mapping[str, Iterable[str]]] = None,
) -> list[Shape]:
    """Convert LabelMe/AnnotationStore shape dict payloads into `Shape` objects."""
    result: list[Shape] = []
    for shape_data in shapes:
        label = shape_data["label"]
        points = shape_data["points"]
        shape_type = shape_data.get("shape_type", "polygon")
        flags = dict(shape_data.get("flags") or {})
        group_id = shape_data.get("group_id")
        description = shape_data.get("description", "")
        other_data = dict(shape_data.get("other_data") or {})
        if "visible" in shape_data:
            visible = shape_data["visible"]
        else:
            visible = True

        if not points:
            continue

        shape = Shape(
            label=label,
            shape_type=shape_type,
            group_id=group_id,
            description=description,
            mask=shape_data.get("mask"),
            visible=visible,
            locked=bool(shape_data.get("locked", False)),
        )
        # Assign points directly rather than via addPoint() so closed linestrips
        # (where final point == points[0]) and duplicate prompt points are preserved.
        qpoints: list[QtCore.QPointF] = []
        raw_point_labels = list(shape_data.get("point_labels") or [])
        normalized_point_labels: list[int] = []
        for idx, pt in enumerate(points):
            if hasattr(pt, "x") and hasattr(pt, "y"):
                qx, qy = float(pt.x()), float(pt.y())
            else:
                qx, qy = float(pt[0]), float(pt[1])
            qpoints.append(QtCore.QPointF(qx, qy))
            pt_label = raw_point_labels[idx] if idx < len(raw_point_labels) else 1
            normalized_point_labels.append(int(pt_label))
        shape.points = qpoints
        shape.point_labels = normalized_point_labels
        if raw_point_labels:
            shape._has_explicit_point_labels = True
        shared_ids = list(shape_data.get("shared_vertex_ids") or [])
        if shared_ids:
            normalized_ids = [str(value or "") for value in shared_ids]
            if len(normalized_ids) < len(shape.points):
                normalized_ids.extend([""] * (len(shape.points) - len(normalized_ids)))
            shape.shared_vertex_ids = normalized_ids[: len(shape.points)]
        shared_edge_ids = list(shape_data.get("shared_edge_ids") or [])
        if shared_edge_ids:
            normalized_edge_ids = [str(value or "") for value in shared_edge_ids]
            if len(normalized_edge_ids) < len(shape.points):
                normalized_edge_ids.extend(
                    [""] * (len(shape.points) - len(normalized_edge_ids))
                )
            shape.shared_edge_ids = normalized_edge_ids[: len(shape.points)]

        if str(shape_type or "polygon").strip().lower() not in _OPEN_SHAPE_TYPES:
            shape.close()

        default_flags = {}
        if label_flags:
            for pattern, keys in label_flags.items():
                if re.match(pattern, label):
                    for key in keys:
                        default_flags[key] = False
        shape.flags = default_flags
        shape.flags.update(flags)
        shape.other_data = other_data
        result.append(shape)
    return result


def build_store_backed_label_file(
    record: Mapping,
    candidate: Path,
    *,
    frame_number: Optional[int] = None,
    standard_record_keys: frozenset[str] = STORE_STANDARD_RECORD_KEYS,
) -> SimpleNamespace:
    """Hydrate an `AnnotationStore` NDJSON frame dict into a LabelFile-like namespace."""
    shapes = []
    for idx, raw_shape in enumerate(record.get("shapes") or []):
        if not isinstance(raw_shape, dict):
            continue
        try:
            shapes.append(deserialize_shape_record(raw_shape))
        except Exception as shape_exc:
            logger.warning(
                "Skipping malformed shape #%d in store frame %s (%s): %s",
                idx,
                frame_number,
                candidate,
                shape_exc,
            )
    flags = dict(record.get("flags") or {})
    caption = record.get("caption")
    other_data: dict = {}
    if isinstance(record.get("otherData"), dict):
        other_data.update(record["otherData"])
    for key, value in record.items():
        if key not in standard_record_keys:
            other_data[key] = value
    return SimpleNamespace(
        shapes=shapes,
        flags=flags,
        otherData=other_data,
        imagePath=record.get("imagePath"),
        imageHeight=record.get("imageHeight"),
        imageWidth=record.get("imageWidth"),
        imageData=None,
        filename=str(candidate),
        caption=caption,
        get_caption=(lambda value=caption: value),
    )


def normalize_tracking_row(row: Mapping) -> dict:
    """Normalize a tracking CSV row to include bbox/instance fallback fields."""
    normalized = dict(row)
    if "x1" not in normalized:
        try:
            instance_names = [
                col
                for col, value in row.items()
                if col != "frame_number" and isinstance(value, Number) and value > 0
            ]
            normalized["instance_name"] = (
                "_".join(instance_names) if instance_names else "unknown"
            )
        except Exception:
            normalized["instance_name"] = "unknown"
        normalized["x1"] = 2
        normalized["y1"] = 2
        normalized["x2"] = 4
        normalized["y2"] = 4
        normalized["class_score"] = 1
        normalized["segmentation"] = None
    return normalized


def build_fast_tracking_bbox_shape(row: Mapping) -> Optional[Shape]:
    """Build a lightweight rectangle `Shape` from a tracking row without mask decode."""
    try:
        x1 = float(row.get("x1"))
        y1 = float(row.get("y1"))
        x2 = float(row.get("x2"))
        y2 = float(row.get("y2"))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) and value >= 0.0 for value in (x1, y1, x2, y2)):
        return None
    label_name = str(row.get("instance_name") or "unknown")
    tracking_id = row.get("tracking_id")
    try:
        tracking_id_int = int(tracking_id)
    except (TypeError, ValueError):
        tracking_id_int = -1
    if tracking_id_int >= 0:
        label_name = f"{label_name}_{tracking_id_int}"
    rect_shape = Shape(
        label=label_name,
        shape_type="rectangle",
        flags={},
    )
    rect_shape.points = [QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2)]
    rect_shape.point_labels = [1, 1]
    rect_shape.close()
    return rect_shape


def nearest_frame_at_or_before(
    frame_number: int,
    candidate_frames: list[int],
) -> Optional[int]:
    """Return the largest frame in sorted `candidate_frames` that is <= `frame_number`."""
    if not candidate_frames:
        return None
    try:
        target = int(frame_number)
    except (TypeError, ValueError):
        return None
    idx = bisect_right(candidate_frames, target) - 1
    if idx < 0:
        return None
    return int(candidate_frames[idx])


def generated_store_candidate_path(directory: Path, frame_number: int) -> Path:
    """Return the canonical generated frame JSON path for an annotation directory."""
    return directory / f"{directory.name}_{int(frame_number):09}.json"


__all__ = [
    "STORE_STANDARD_RECORD_KEYS",
    "build_fast_tracking_bbox_shape",
    "build_store_backed_label_file",
    "generated_store_candidate_path",
    "materialize_label_shapes",
    "nearest_frame_at_or_before",
    "normalize_tracking_row",
]
