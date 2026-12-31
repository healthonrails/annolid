"""Detector-agnostic overlapping tiled inference and detection summary utilities.

Shared across ``GroundingDINO``, ``ObjectCounter`` (CountGD), and any
:class:`~annolid.detector.base.BaseBoxDetector` implementation so dense-scene
tiling, coordinate remapping, seam NMS deduplication, and JSON count summaries
have one single implementation.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from annolid.utils.cancellation import is_stop_requested
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    sanitize_and_nms_box_candidates,
)

__all__ = [
    "compute_tile_windows",
    "crop_image_tile",
    "offset_tile_candidates",
    "run_tiled_detections",
    "summarize_detections",
]


def compute_tile_windows(
    image_width: int,
    image_height: int,
    tile_grid: tuple[int, int] | Sequence[int] | None,
    *,
    overlap: float = 0.15,
) -> list[tuple[int, int, int, int]]:
    """Partition an image into deterministic overlapping ``(x0, y0, x1, y1)`` tiles."""
    w = int(image_width)
    h = int(image_height)
    if w <= 0 or h <= 0:
        return []
    if tile_grid is None:
        return [(0, 0, w, h)]

    try:
        rows, cols = int(tile_grid[0]), int(tile_grid[1])
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            f"tile_grid must be a (rows, cols) pair of positive integers, got {tile_grid!r}."
        ) from exc
    if rows < 1 or cols < 1:
        raise ValueError(f"tile_grid dimensions must be >= 1, got ({rows}, {cols}).")
    if rows == 1 and cols == 1:
        return [(0, 0, w, h)]

    overlap_clamped = min(0.45, max(0.0, float(overlap)))

    def _axis_spans(length: int, count: int) -> list[tuple[int, int]]:
        if count <= 1:
            return [(0, length)]
        base_step = float(length) / float(count)
        pad = int(round(base_step * overlap_clamped * 0.5))
        spans: list[tuple[int, int]] = []
        for idx in range(count):
            raw_start = int(round(idx * base_step))
            raw_end = int(round((idx + 1) * base_step))
            start = max(0, raw_start - pad)
            end = min(length, raw_end + pad)
            if end <= start:
                end = min(length, start + 1)
            spans.append((start, end))
        return spans

    y_spans = _axis_spans(h, rows)
    x_spans = _axis_spans(w, cols)
    windows: list[tuple[int, int, int, int]] = []
    for y0, y1 in y_spans:
        for x0, x1 in x_spans:
            windows.append((x0, y0, x1, y1))
    return windows


def offset_tile_candidates(
    candidates: Sequence[DetectionBoxCandidate],
    *,
    offset_x: int,
    offset_y: int,
) -> list[DetectionBoxCandidate]:
    """Translate tile-local :class:`DetectionBoxCandidate` boxes into full-frame space."""
    ox = float(offset_x)
    oy = float(offset_y)
    return [
        DetectionBoxCandidate(
            bbox=(
                float(cand.bbox[0]) + ox,
                float(cand.bbox[1]) + oy,
                float(cand.bbox[2]) + ox,
                float(cand.bbox[3]) + oy,
            ),
            label=cand.label,
            score=float(cand.score),
            source=cand.source,
        )
        for cand in candidates
    ]


def crop_image_tile(image: Any, window: tuple[int, int, int, int]) -> Any:
    """Crop ``(x0, y0, x1, y1)`` from a PIL image or NumPy array."""
    x0, y0, x1, y1 = (int(window[0]), int(window[1]), int(window[2]), int(window[3]))
    crop_fn = getattr(image, "crop", None)
    if callable(crop_fn):
        return crop_fn((x0, y0, x1, y1))
    return image[y0:y1, x0:x1]


def run_tiled_detections(
    image: Any,
    detect_tile_fn: Callable[[Any], Sequence[DetectionBoxCandidate]],
    *,
    image_width: int,
    image_height: int,
    tile_grid: tuple[int, int] | Sequence[int] | None,
    tile_overlap: float = 0.15,
    nms_iou_threshold: float = 0.50,
    stop_event: Any = None,
) -> list[DetectionBoxCandidate]:
    """Run ``detect_tile_fn`` across overlapping tiles and deduplicate seams via NMS."""
    if is_stop_requested(stop_event):
        return []

    windows = compute_tile_windows(
        image_width,
        image_height,
        tile_grid,
        overlap=tile_overlap,
    )
    if not windows:
        return []

    all_candidates: list[DetectionBoxCandidate] = []
    for x0, y0, x1, y1 in windows:
        if is_stop_requested(stop_event):
            return []
        tile_img = (
            image
            if (x0 == 0 and y0 == 0 and x1 == image_width and y1 == image_height)
            else crop_image_tile(image, (x0, y0, x1, y1))
        )
        tile_cands = list(detect_tile_fn(tile_img) or ())
        if x0 != 0 or y0 != 0:
            tile_cands = offset_tile_candidates(tile_cands, offset_x=x0, offset_y=y0)
        all_candidates.extend(tile_cands)

    return sanitize_and_nms_box_candidates(
        all_candidates,
        image_shape=(int(image_height), int(image_width)),
        same_label_iou_threshold=float(nms_iou_threshold),
    )


def summarize_detections(
    candidates: Sequence[DetectionBoxCandidate],
) -> dict[str, Any]:
    """Convert :class:`DetectionBoxCandidate` items into a JSON-serializable summary."""
    counts_by_label: dict[str, int] = {}
    detections: list[dict[str, Any]] = []
    for cand in candidates:
        counts_by_label[cand.label] = counts_by_label.get(cand.label, 0) + 1
        detections.append(
            {
                "bbox": [float(v) for v in cand.bbox],
                "label": cand.label,
                "score": round(float(cand.score), 6),
                "source": cand.source,
            }
        )
    return {
        "total_count": len(candidates),
        "counts_by_label": counts_by_label,
        "detections": detections,
    }
