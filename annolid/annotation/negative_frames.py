"""Helpers for explicit negative (background) frame annotations.

A negative frame is an empty frame explicitly marked by a user as containing no
target animals/objects (``flags["negative_frame"] = True``). Marking negative
frames lets object-detection, segmentation, and pose training pipelines include
verified background examples to reduce false positives, while keeping labeling
progress, active-learning queues, and Label QC consistent across both per-frame
LabelMe JSON files and NDJSON ``AnnotationStore`` records.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple

from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

__all__ = [
    "NEGATIVE_FRAME_FLAG",
    "is_negative_frame_flags",
    "is_negative_frame_payload",
    "has_non_zone_shapes",
    "is_labeled_frame_payload",
    "set_negative_frame_flag",
    "strip_system_frame_flags",
    "discover_negative_frame_indices",
]

NEGATIVE_FRAME_FLAG = "negative_frame"

# Frame-level metadata flags that should not be rendered as behavior pills.
_SYSTEM_FRAME_FLAGS = frozenset({NEGATIVE_FRAME_FLAG})


def _coerce_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return math.isfinite(value) and bool(value)
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def is_negative_frame_flags(flags: Optional[Mapping[str, Any]]) -> bool:
    """Return True when a LabelMe ``flags`` dict marks a negative/background frame."""
    if not isinstance(flags, Mapping):
        return False
    return _coerce_bool_flag(flags.get(NEGATIVE_FRAME_FLAG))


def is_negative_frame_payload(payload: Optional[Mapping[str, Any]]) -> bool:
    """Return True when a LabelMe JSON or AnnotationStore record is a negative frame."""
    if not isinstance(payload, Mapping):
        return False
    if is_negative_frame_flags(payload.get("flags")):
        return True
    # Also tolerate explicit top-level boolean if written by external tools.
    return _coerce_bool_flag(payload.get(NEGATIVE_FRAME_FLAG))


def has_non_zone_shapes(payload: Optional[Mapping[str, Any]]) -> bool:
    """Return True when ``payload`` contains at least one non-zone annotation shape."""
    if not isinstance(payload, Mapping):
        return False
    shapes = payload.get("shapes")
    if not isinstance(shapes, Sequence) or isinstance(shapes, (str, bytes)):
        return False
    for shape in shapes:
        if not isinstance(shape, Mapping):
            continue
        if is_zone_shape_payload(shape):
            continue
        return True
    return False


def is_labeled_frame_payload(
    payload: Optional[Mapping[str, Any]],
    *,
    include_negative: bool = True,
) -> bool:
    """Return True when a LabelMe payload has non-zone shapes OR is marked as a negative frame."""
    if not isinstance(payload, Mapping):
        return False
    if has_non_zone_shapes(payload):
        return True
    if include_negative and is_negative_frame_payload(payload):
        return True
    return False


def set_negative_frame_flag(
    flags: Optional[Mapping[str, Any]],
    enabled: bool,
) -> Dict[str, Any]:
    """Return a copy of ``flags`` with ``negative_frame`` set or removed cleanly."""
    updated = dict(flags or {})
    if enabled:
        updated[NEGATIVE_FRAME_FLAG] = True
    else:
        updated.pop(NEGATIVE_FRAME_FLAG, None)
    return updated


def strip_system_frame_flags(flags: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return ``flags`` without system metadata keys like ``negative_frame``."""
    if not isinstance(flags, Mapping):
        return {}
    return {
        str(k): v
        for k, v in flags.items()
        if str(k).strip() and str(k).strip() not in _SYSTEM_FRAME_FLAGS
    }


def discover_negative_frame_indices(
    annotation_dir: Optional[str | Path],
) -> Tuple[Set[int], Set[int]]:
    """Scan dual annotation storage for negative frames.

    Returns ``(negative_frames, conflicting_negative_frames)`` where
    ``conflicting_negative_frames`` is the subset of negative frames that still
    contain non-zone shapes (surfaced by Label QC).
    """
    if annotation_dir is None:
        return set(), set()
    folder = Path(annotation_dir).expanduser()
    if not folder.is_dir():
        return set(), set()

    from annolid.datasets.labelme_collection import is_non_labelme_json
    from annolid.infrastructure import (
        AnnotationStore,
        AnnotationStoreError,
        load_labelme_json,
    )
    from annolid.utils.annotation_store import iter_annotation_stores_in_dir

    negatives: Set[int] = set()
    conflicts: Set[int] = set()
    disk_frames: Set[int] = set()

    ignored_names = {
        "pose_schema.json",
        "project_schema.json",
        "frame_selection_queue.json",
        "frame_selection_manifest.json",
        "outlier_frames_manifest.json",
    }

    # 1. Per-frame disk LabelMe JSONs (take precedence over AnnotationStore).
    for json_path in sorted(folder.glob("*.json")):
        name_lower = json_path.name.lower()
        if (
            name_lower in ignored_names
            or is_non_labelme_json(json_path)
            or name_lower.endswith(
                ("_tracking_stats.json", "_zones.json", "_gap_report.json")
            )
        ):
            continue
        fidx = AnnotationStore.frame_number_from_path(json_path)
        if fidx is None:
            continue
        try:
            payload = load_labelme_json(json_path)
        except Exception:
            continue
        if not isinstance(payload, Mapping):
            continue
        frame_int = int(fidx)
        disk_frames.add(frame_int)
        if is_negative_frame_payload(payload):
            negatives.add(frame_int)
            if has_non_zone_shapes(payload):
                conflicts.add(frame_int)

    # 2. All NDJSON AnnotationStores (streaming binary filter avoids parsing non-negative frames).
    stores_to_scan: list[AnnotationStore] = []
    seen_store_paths: Set[Path] = set()
    try:
        stub = folder / f"{folder.name}_000000000.json"
        canonical_store = AnnotationStore.for_frame_path(stub)
        stores_to_scan.append(canonical_store)
        seen_store_paths.add(canonical_store.store_path.resolve())
    except (AnnotationStoreError, OSError, ValueError):
        pass
    for extra_path in iter_annotation_stores_in_dir(folder):
        resolved_extra = extra_path.resolve()
        if resolved_extra not in seen_store_paths:
            seen_store_paths.add(resolved_extra)
            try:
                stores_to_scan.append(AnnotationStore(extra_path))
            except (AnnotationStoreError, OSError, ValueError):
                continue

    for store in stores_to_scan:
        try:
            has_buffered = (
                hasattr(store, "buffered_mtime_ns") and store.buffered_mtime_ns() >= 0
            )
            if store.store_path.is_file() or has_buffered:
                if hasattr(store, "scan_records_containing_bytes"):
                    matched_records = store.scan_records_containing_bytes(
                        (NEGATIVE_FRAME_FLAG.encode("utf-8"),),
                        record_predicate=is_negative_frame_payload,
                    )
                    for fidx, record in matched_records.items():
                        frame_int = int(fidx)
                        if frame_int in disk_frames:
                            continue
                        negatives.add(frame_int)
                        if has_non_zone_shapes(record):
                            conflicts.add(frame_int)
                else:
                    for fidx in store.iter_frames():
                        frame_int = int(fidx)
                        if frame_int in disk_frames:
                            continue
                        record = store.get_frame(frame_int)
                        if is_negative_frame_payload(record):
                            negatives.add(frame_int)
                            if has_non_zone_shapes(record):
                                conflicts.add(frame_int)
        except (AnnotationStoreError, OSError, ValueError, TypeError, RuntimeError):
            logger.debug(
                "Failed scanning AnnotationStore for negative frames in %s",
                folder,
                exc_info=True,
            )

    return negatives, conflicts
