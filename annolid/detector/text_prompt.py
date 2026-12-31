"""GUI-free GroundingDINO / CountGD / open-vocabulary text-prompt helpers.

Centralizes candidate conversion, prompt box extraction/normalization,
rectangle shape materialization, and unified detector dispatch across
``predict_detections``, ``count_objects``, and legacy ``predict_bboxes`` so
GUI canvases, CLI tools, and detector adapters share one single implementation
without importing Qt eagerly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import inspect
import math
from typing import Any

import numpy as np

from annolid.detector.base import call_with_optional_stop
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    ParsedTextPrompt,
    assign_instance_labels,
    match_predicted_phrase_to_label,
    parse_text_prompt,
)

__all__ = [
    "bboxes_output_to_candidates",
    "boxes_to_candidates",
    "candidates_to_rectangle_shapes",
    "collect_detector_candidates",
    "extract_box_from_shape",
    "extract_boxes_from_shapes",
    "normalize_prompt_boxes",
    "normalize_prompt_output_mode",
    "resolve_prompt_default_label",
    "scored_boxes_to_candidates",
]


def normalize_prompt_output_mode(
    output_mode: str | None,
    *,
    is_polygon_output: bool = True,
) -> str:
    """Normalize prompt output mode strings to ``'polygon'``, ``'mask'``, or ``'rectangle'``."""
    resolved = str(output_mode or "").strip().lower()
    if resolved in {"box", "boxes", "bbox"}:
        return "rectangle"
    if resolved in {"polygon", "mask", "rectangle"}:
        return resolved
    return "polygon" if is_polygon_output else "mask"


def resolve_prompt_default_label(
    parsed_prompt: ParsedTextPrompt,
    raw_prompt: str | None,
    *,
    fallback: str = "object",
) -> str:
    """Return the fallback annotation label for a parsed text prompt."""
    if not parsed_prompt.is_empty:
        return parsed_prompt.phrases[0].label
    return str(raw_prompt or "").strip() or fallback


def _parse_xyxy_box(box: Any) -> tuple[float, float, float, float] | None:
    """Extract a finite ``(x1, y1, x2, y2)`` tuple or return ``None`` if malformed."""
    try:
        x1 = float(box[0])
        y1 = float(box[1])
        x2 = float(box[2])
        y2 = float(box[3])
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    return (x1, y1, x2, y2)


def extract_box_from_shape(
    shape: Any,
    *,
    as_int: bool = False,
    min_box_size: float = 1.0,
) -> list[int] | list[float] | None:
    """Extract a finite, non-degenerate ``[x1, y1, x2, y2]`` box from a canvas Shape."""
    points = getattr(shape, "points", None)
    if not points or len(points) < 2:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for pt in points:
        try:
            px = float(pt.x() if hasattr(pt, "x") else pt[0])
            py = float(pt.y() if hasattr(pt, "y") else pt[1])
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        xs.append(px)
        ys.append(py)
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    if as_int:
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        if (ix2 - ix1) < min_box_size or (iy2 - iy1) < min_box_size:
            return None
        return [ix1, iy1, ix2, iy2]
    if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
        return None
    return [x1, y1, x2, y2]


def extract_boxes_from_shapes(
    shapes: Iterable[Any] | None,
    *,
    as_int: bool = False,
    shape_type: str | None = None,
    min_box_size: float = 1.0,
) -> list[list[int]] | list[list[float]]:
    """Extract valid bounding boxes from an iterable of canvas Shape objects."""
    boxes: list[Any] = []
    for shape in shapes or ():
        if shape_type is not None and getattr(shape, "shape_type", None) != shape_type:
            continue
        box = extract_box_from_shape(shape, as_int=as_int, min_box_size=min_box_size)
        if box is not None:
            boxes.append(box)
    return boxes


def normalize_prompt_boxes(
    boxes: Iterable[Sequence[Any]] | None,
    image_width: int | float,
    image_height: int | float,
    *,
    min_box_size: float = 1.0,
) -> list[list[float]]:
    """Sanitize pixel prompt/exemplar boxes into clamped ``[x1, y1, x2, y2]`` float lists.

    Accepts both standard 4-value ``[x1, y1, x2, y2]`` boxes and legacy 6-value
    CountGD prompt tuples ``[x1, y1, 2.0, x2, y2, 3.0]``.
    """
    if not boxes:
        return []
    width = max(0.0, float(image_width))
    height = max(0.0, float(image_height))
    if width <= 0.0 or height <= 0.0:
        return []

    normalized: list[list[float]] = []
    for raw in boxes:
        try:
            seq = list(raw)
        except TypeError:
            continue
        if len(seq) == 6:
            try:
                if float(seq[2]) != 2.0 or float(seq[5]) != 3.0:
                    continue
                coords = (float(seq[0]), float(seq[1]), float(seq[3]), float(seq[4]))
            except (TypeError, ValueError):
                continue
        elif len(seq) >= 4:
            try:
                coords = (float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3]))
            except (TypeError, ValueError):
                continue
        else:
            continue

        x1, y1, x2, y2 = coords
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        x1 = min(max(0.0, x1), width)
        x2 = min(max(0.0, x2), width)
        y1 = min(max(0.0, y1), height)
        y2 = min(max(0.0, y2), height)
        if (x2 - x1) < float(min_box_size) or (y2 - y1) < float(min_box_size):
            continue
        normalized.append([x1, y1, x2, y2])
    return normalized


def boxes_to_candidates(
    boxes: Iterable[Sequence[float]] | None,
    *,
    label: str,
    score: float,
    source: str = "detector",
) -> list[DetectionBoxCandidate]:
    """Convert raw ``[x1, y1, x2, y2]`` sequences into :class:`DetectionBoxCandidate` items."""
    candidates: list[DetectionBoxCandidate] = []
    score_f = float(score)
    if not math.isfinite(score_f):
        score_f = 0.0
    for box in boxes or []:
        parsed_box = _parse_xyxy_box(box)
        if parsed_box is None:
            continue
        candidates.append(
            DetectionBoxCandidate(
                bbox=parsed_box,
                label=label,
                score=score_f,
                source=source,
            )
        )
    return candidates


def scored_boxes_to_candidates(
    scored_boxes: Iterable[tuple[Sequence[float], Any]] | None,
    *,
    label: str = "object",
    source: str = "detector",
) -> list[DetectionBoxCandidate]:
    """Convert ``(xyxy_box, score)`` pairs into :class:`DetectionBoxCandidate` items."""
    candidates: list[DetectionBoxCandidate] = []
    for entry in scored_boxes or ():
        try:
            box, raw_score = entry
        except (TypeError, ValueError):
            continue
        parsed_box = _parse_xyxy_box(box)
        if parsed_box is None:
            continue
        try:
            score_f = float(raw_score)
        except (TypeError, ValueError):
            score_f = 0.0
        if not math.isfinite(score_f):
            score_f = 0.0
        candidates.append(
            DetectionBoxCandidate(
                bbox=parsed_box,
                label=label,
                score=score_f,
                source=source,
            )
        )
    return candidates


def bboxes_output_to_candidates(
    bboxes: Iterable[tuple[Sequence[float], Any]] | None,
    parsed_prompt: ParsedTextPrompt | str | None,
    *,
    default_label: str = "object",
    source: str = "grounding_dino",
) -> list[DetectionBoxCandidate]:
    """Adapt legacy ``predict_bboxes`` ``(box, meta)`` pairs into candidates.

    ``meta`` may be either a numeric confidence score or a decoded phrase string.
    """
    parsed = (
        parsed_prompt
        if isinstance(parsed_prompt, ParsedTextPrompt)
        else parse_text_prompt(parsed_prompt)
    )
    candidates: list[DetectionBoxCandidate] = []
    for entry in bboxes or []:
        try:
            box, meta = entry
        except (TypeError, ValueError):
            continue
        parsed_box = _parse_xyxy_box(box)
        if parsed_box is None:
            continue
        if isinstance(meta, (int, float, np.floating, np.integer)) and not isinstance(
            meta, bool
        ):
            cand_label = default_label
            cand_score = float(meta)
            if not math.isfinite(cand_score):
                cand_score = 0.0
        else:
            cand_label = match_predicted_phrase_to_label(
                str(meta or ""),
                parsed,
                fallback_label=default_label,
            )
            cand_score = 1.0
        candidates.append(
            DetectionBoxCandidate(
                bbox=parsed_box,
                label=cand_label,
                score=cand_score,
                source=source,
            )
        )
    return candidates


def collect_detector_candidates(
    detector: Any,
    image_data: Any,
    prompt: str | None,
    *,
    parsed_prompt: ParsedTextPrompt | None = None,
    default_label: str | None = None,
    box_threshold: float | None = None,
    iou_threshold: float = 0.50,
    source: str = "grounding_dino",
    exemplar_image: Any = None,
    exemplar_boxes: Sequence[Any] | None = None,
    fallback_score: float = 0.45,
    override_label: str | None = None,
    override_source: str | None = None,
    stop_event: Any = None,
) -> list[DetectionBoxCandidate]:
    """Run any Annolid box detector (``predict_detections``, ``count_objects``, or ``predict_bboxes``).

    Forwards ``stop_event`` and optional visual exemplar arguments only when
    supported, preserves real per-box confidence scores from modern detectors,
    and falls back cleanly to legacy detector interfaces.
    """
    if detector is None:
        return []

    parsed = parsed_prompt if parsed_prompt is not None else parse_text_prompt(prompt)
    fallback_label = (
        override_label
        if override_label is not None
        else (
            default_label
            if default_label is not None
            else resolve_prompt_default_label(parsed, prompt)
        )
    )
    resolved_source = override_source if override_source is not None else source

    detect_fn = getattr(detector, "predict_detections", None)
    if callable(detect_fn):
        extra_kwargs: dict[str, Any] = {}
        if exemplar_boxes is not None or exemplar_image is not None:
            accepts_boxes = False
            accepts_image = False
            try:
                params = inspect.signature(detect_fn).parameters
            except (TypeError, ValueError):
                params = {}
            else:
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                accepts_boxes = has_var_kw or "exemplar_boxes" in params
                accepts_image = has_var_kw or "exemplar_image" in params
            if exemplar_boxes is not None and accepts_boxes:
                extra_kwargs["exemplar_boxes"] = list(exemplar_boxes)
            if exemplar_image is not None and accepts_image:
                extra_kwargs["exemplar_image"] = exemplar_image
        raw_cands = list(
            call_with_optional_stop(
                detect_fn,
                image_data,
                prompt,
                box_threshold=box_threshold,
                nms_iou_threshold=iou_threshold,
                stop_event=stop_event,
                **extra_kwargs,
            )
            or []
        )
        if override_label is None and override_source is None:
            return raw_cands
        return [
            DetectionBoxCandidate(
                bbox=cand.bbox,
                label=override_label if override_label is not None else cand.label,
                score=float(cand.score),
                source=(
                    override_source if override_source is not None else cand.source
                ),
            )
            for cand in raw_cands
        ]

    count_fn = getattr(detector, "count_objects", None)
    if callable(count_fn):
        prompt_text = str(prompt or "").strip() or fallback_label or "object"
        count_kwargs: dict[str, Any] = {
            "text_prompt": prompt_text,
            "exemplar_image": exemplar_image,
            "exemplar_boxes": list(exemplar_boxes)
            if exemplar_boxes is not None
            else [],
        }
        if box_threshold is not None:
            count_kwargs["confidence_threshold"] = float(box_threshold)
        detected_boxes = call_with_optional_stop(
            count_fn,
            image_data,
            stop_event=stop_event,
            **count_kwargs,
        )
        return boxes_to_candidates(
            detected_boxes,
            label=fallback_label,
            score=float(fallback_score),
            source=resolved_source,
        )

    bboxes = call_with_optional_stop(
        detector.predict_bboxes,
        image_data,
        prompt,
        stop_event=stop_event,
    )
    return bboxes_output_to_candidates(
        bboxes,
        parsed,
        default_label=fallback_label,
        source=resolved_source,
    )


def candidates_to_rectangle_shapes(
    candidates: Sequence[DetectionBoxCandidate],
    *,
    assign_instances: bool = False,
    use_group_id: bool = False,
    description: str | None = None,
    use_qpointf: bool = False,
) -> list[Any]:
    """Convert :class:`DetectionBoxCandidate` items into GUI ``Shape`` rectangles lazily."""
    from annolid.gui.shape import Shape

    if not candidates:
        return []

    point_factory: Any = None
    if use_qpointf:
        from qtpy import QtCore

        point_factory = QtCore.QPointF

    if assign_instances:
        label_specs = assign_instance_labels(
            [cand.label for cand in candidates],
            use_group_id=use_group_id,
        )
    else:
        label_specs = [(str(cand.label), None) for cand in candidates]

    shapes: list[Any] = []
    for cand, (inst_label, inst_group_id) in zip(candidates, label_specs):
        x1, y1, x2, y2 = cand.bbox
        shape_kwargs: dict[str, Any] = {
            "label": inst_label,
            "shape_type": "rectangle",
            "flags": {},
        }
        if inst_group_id is not None:
            shape_kwargs["group_id"] = inst_group_id
        if description is not None:
            shape_kwargs["description"] = description
        shape = Shape(**shape_kwargs)
        if point_factory is not None:
            shape.addPoint(point_factory(x1, y1))
            shape.addPoint(point_factory(x2, y2))
        else:
            shape.addPoint((x1, y1))
            shape.addPoint((x2, y2))
        shape.other_data["score"] = str(cand.score)
        shape.other_data["detector_score"] = str(cand.score)
        shape.other_data["source"] = cand.source
        shapes.append(shape)
    return shapes
