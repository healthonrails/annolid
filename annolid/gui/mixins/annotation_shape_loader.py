"""Backward-compatible re-exports for ``annolid.gui.annotation_shape_loader``."""

from __future__ import annotations

from annolid.gui.annotation_shape_loader import (
    STORE_STANDARD_RECORD_KEYS,
    build_fast_tracking_bbox_shape,
    build_store_backed_label_file,
    generated_store_candidate_path,
    materialize_label_shapes,
    nearest_frame_at_or_before,
    normalize_tracking_row,
)

__all__ = [
    "STORE_STANDARD_RECORD_KEYS",
    "build_fast_tracking_bbox_shape",
    "build_store_backed_label_file",
    "generated_store_candidate_path",
    "materialize_label_shapes",
    "nearest_frame_at_or_before",
    "normalize_tracking_row",
]
