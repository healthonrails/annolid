"""GUI-free GroundingDINO / CountGD text-prompt candidate normalization helpers.

Centralizes candidate conversion, legacy ``predict_bboxes`` compatibility
bridging, and prompt output-mode normalization so GUI canvases, CLI tools,
and detector adapters share one single implementation without importing Qt.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from typing import Any

import numpy as np

from annolid.detector.base import call_with_optional_stop
from annolid.utils.prompts import (
    DetectionBoxCandidate,
    ParsedTextPrompt,
    match_predicted_phrase_to_label,
    parse_text_prompt,
)

__all__ = [
    "bboxes_output_to_candidates",
    "boxes_to_candidates",
    "collect_detector_candidates",
    "normalize_prompt_output_mode",
    "resolve_prompt_default_label",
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
    image_data: np.ndarray,
    prompt: str,
    *,
    parsed_prompt: ParsedTextPrompt | None = None,
    default_label: str | None = None,
    box_threshold: float | None = None,
    iou_threshold: float = 0.50,
    source: str = "grounding_dino",
    stop_event: Any = None,
) -> list[DetectionBoxCandidate]:
    """Run ``detector.predict_detections`` (or legacy ``predict_bboxes``) with stop forwarding."""
    if detector is None:
        return []
    detect_fn = getattr(detector, "predict_detections", None)
    if callable(detect_fn):
        return list(
            call_with_optional_stop(
                detect_fn,
                image_data,
                prompt,
                box_threshold=box_threshold,
                nms_iou_threshold=iou_threshold,
                stop_event=stop_event,
            )
            or []
        )

    parsed = parsed_prompt if parsed_prompt is not None else parse_text_prompt(prompt)
    fallback_label = (
        default_label
        if default_label is not None
        else resolve_prompt_default_label(parsed, prompt)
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
        source=source,
    )
