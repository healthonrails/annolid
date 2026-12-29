"""Segmentation backends and intra-instance body-part segmentation APIs.

Exports are resolved lazily via PEP 562 so importing lightweight submodules
such as ``annolid.segmentation.SAM.common`` never eagerly loads heavy atlas,
body-part, or registration modules.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ANTsMouseAtlasRegistrar": (
        "annolid.segmentation.ants_registration",
        "ANTsMouseAtlasRegistrar",
    ),
    "ANTsRegistrationConfig": (
        "annolid.segmentation.ants_registration",
        "ANTsRegistrationConfig",
    ),
    "AtlasRegistrationResult": (
        "annolid.segmentation.ants_registration",
        "AtlasRegistrationResult",
    ),
    "BodyFramePose": ("annolid.segmentation.body_parts", "BodyFramePose"),
    "BodyPartPrototype": ("annolid.segmentation.body_parts", "BodyPartPrototype"),
    "BodyPartSegmentationConfig": (
        "annolid.segmentation.body_parts",
        "BodyPartSegmentationConfig",
    ),
    "InstanceBodyPartSegmenter": (
        "annolid.segmentation.body_parts",
        "InstanceBodyPartSegmenter",
    ),
    "InstanceBodyPartVideoProcessor": (
        "annolid.segmentation.body_parts",
        "InstanceBodyPartVideoProcessor",
    ),
    "Mouse3DAtlas": ("annolid.segmentation.mouse_3d_atlas", "Mouse3DAtlas"),
    "Mouse3DPose": ("annolid.segmentation.mouse_3d_atlas", "Mouse3DPose"),
    "PartPrediction": ("annolid.segmentation.body_parts", "PartPrediction"),
    "RegistrationMetrics": (
        "annolid.segmentation.ants_registration",
        "RegistrationMetrics",
    ),
    "RenderedMouseAtlas": (
        "annolid.segmentation.mouse_3d_atlas",
        "RenderedMouseAtlas",
    ),
    "compute_masked_geodesic_distances": (
        "annolid.segmentation.body_parts",
        "compute_masked_geodesic_distances",
    ),
    "estimate_body_frame_pose": (
        "annolid.segmentation.body_parts",
        "estimate_body_frame_pose",
    ),
    "guided_filter_probabilities": (
        "annolid.segmentation.body_parts",
        "guided_filter_probabilities",
    ),
    "parse_frame_instances_and_seed_parts": (
        "annolid.segmentation.body_parts",
        "parse_frame_instances_and_seed_parts",
    ),
}

__all__ = [
    "ANTsMouseAtlasRegistrar",
    "ANTsRegistrationConfig",
    "AtlasRegistrationResult",
    "BodyFramePose",
    "BodyPartPrototype",
    "BodyPartSegmentationConfig",
    "InstanceBodyPartSegmenter",
    "InstanceBodyPartVideoProcessor",
    "Mouse3DAtlas",
    "Mouse3DPose",
    "PartPrediction",
    "RegistrationMetrics",
    "RenderedMouseAtlas",
    "compute_masked_geodesic_distances",
    "estimate_body_frame_pose",
    "guided_filter_probabilities",
    "parse_frame_instances_and_seed_parts",
]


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
