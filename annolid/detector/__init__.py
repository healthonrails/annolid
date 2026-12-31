"""Annolid detector package with PEP 562 lazy exports for lean installs."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseBoxDetector": ("annolid.detector.base", "BaseBoxDetector"),
    "DEFAULT_COUNTGD_CONF_THRESH": (
        "annolid.detector.countgd_runtime",
        "DEFAULT_CONF_THRESH",
    ),
    "DetectionBoxCandidate": ("annolid.utils.prompts", "DetectionBoxCandidate"),
    "GROUNDING_DINO_SPECIAL_TOKEN_IDS": (
        "annolid.detector.checkpoints",
        "GROUNDING_DINO_SPECIAL_TOKEN_IDS",
    ),
    "GroundingDINO": ("annolid.detector.grounding_dino", "GroundingDINO"),
    "ObjectCounter": ("annolid.detector.countgd.predict", "ObjectCounter"),
    "TextPromptDetector": ("annolid.detector.base", "TextPromptDetector"),
    "bboxes_output_to_candidates": (
        "annolid.detector.text_prompt",
        "bboxes_output_to_candidates",
    ),
    "boxes_to_candidates": (
        "annolid.detector.text_prompt",
        "boxes_to_candidates",
    ),
    "bundled_bert_tokenizer_path": (
        "annolid.detector.checkpoints",
        "bundled_bert_tokenizer_path",
    ),
    "candidates_to_rectangle_shapes": (
        "annolid.detector.text_prompt",
        "candidates_to_rectangle_shapes",
    ),
    "collect_detector_candidates": (
        "annolid.detector.text_prompt",
        "collect_detector_candidates",
    ),
    "compute_tile_windows": (
        "annolid.detector.tiling",
        "compute_tile_windows",
    ),
    "extract_box_from_shape": (
        "annolid.detector.text_prompt",
        "extract_box_from_shape",
    ),
    "extract_boxes_from_shapes": (
        "annolid.detector.text_prompt",
        "extract_boxes_from_shapes",
    ),
    "image_hw": ("annolid.detector.base", "image_hw"),
    "load_image_pil_rgb": ("annolid.detector.base", "load_image_pil_rgb"),
    "load_image_rgb_array": ("annolid.detector.base", "load_image_rgb_array"),
    "normalize_exemplar_boxes": (
        "annolid.detector.text_prompt",
        "normalize_prompt_boxes",
    ),
    "normalize_prompt_boxes": (
        "annolid.detector.text_prompt",
        "normalize_prompt_boxes",
    ),
    "normalize_prompt_output_mode": (
        "annolid.detector.text_prompt",
        "normalize_prompt_output_mode",
    ),
    "offset_tile_candidates": (
        "annolid.detector.tiling",
        "offset_tile_candidates",
    ),
    "resolve_countgd_checkpoint_path": (
        "annolid.detector.countgd_runtime",
        "resolve_countgd_checkpoint_path",
    ),
    "resolve_detector_checkpoint": (
        "annolid.detector.checkpoints",
        "resolve_detector_checkpoint",
    ),
    "resolve_prompt_default_label": (
        "annolid.detector.text_prompt",
        "resolve_prompt_default_label",
    ),
    "run_tiled_detections": (
        "annolid.detector.tiling",
        "run_tiled_detections",
    ),
    "scored_boxes_to_candidates": (
        "annolid.detector.text_prompt",
        "scored_boxes_to_candidates",
    ),
    "summarize_detections": (
        "annolid.detector.tiling",
        "summarize_detections",
    ),
}

__all__ = [
    "BaseBoxDetector",
    "DEFAULT_COUNTGD_CONF_THRESH",
    "DetectionBoxCandidate",
    "GROUNDING_DINO_SPECIAL_TOKEN_IDS",
    "GroundingDINO",
    "ObjectCounter",
    "TextPromptDetector",
    "bboxes_output_to_candidates",
    "boxes_to_candidates",
    "build_detector",
    "bundled_bert_tokenizer_path",
    "candidates_to_rectangle_shapes",
    "collect_detector_candidates",
    "compute_tile_windows",
    "extract_box_from_shape",
    "extract_boxes_from_shapes",
    "image_hw",
    "load_image_pil_rgb",
    "load_image_rgb_array",
    "normalize_exemplar_boxes",
    "normalize_prompt_boxes",
    "normalize_prompt_output_mode",
    "offset_tile_candidates",
    "resolve_countgd_checkpoint_path",
    "resolve_detector_checkpoint",
    "resolve_prompt_default_label",
    "run_tiled_detections",
    "scored_boxes_to_candidates",
    "summarize_detections",
]


def build_detector(*args: Any, **kwargs: Any) -> Any:
    """Deprecated legacy factory for removed built-in YOLOv3/v5/v7 detectors."""
    del args, kwargs
    raise NotImplementedError(
        "Built-in YOLO detectors (v3/v5/v7) have been removed from Annolid. "
        "Use annolid.yolo for Ultralytics YOLO or GroundingDINO / ObjectCounter "
        "for open-vocabulary detection."
    )


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
