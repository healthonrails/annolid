"""Annolid detector package with PEP 562 lazy exports for lean installs."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseBoxDetector": ("annolid.detector.base", "BaseBoxDetector"),
    "DetectionBoxCandidate": ("annolid.utils.prompts", "DetectionBoxCandidate"),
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
    "collect_detector_candidates": (
        "annolid.detector.text_prompt",
        "collect_detector_candidates",
    ),
    "normalize_prompt_output_mode": (
        "annolid.detector.text_prompt",
        "normalize_prompt_output_mode",
    ),
    "resolve_prompt_default_label": (
        "annolid.detector.text_prompt",
        "resolve_prompt_default_label",
    ),
}

__all__ = [
    "BaseBoxDetector",
    "DetectionBoxCandidate",
    "GroundingDINO",
    "ObjectCounter",
    "TextPromptDetector",
    "bboxes_output_to_candidates",
    "boxes_to_candidates",
    "build_detector",
    "collect_detector_candidates",
    "normalize_prompt_output_mode",
    "resolve_prompt_default_label",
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
