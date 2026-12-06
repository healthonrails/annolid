"""Segmentation backends and intra-instance body-part segmentation APIs."""

from __future__ import annotations

from annolid.segmentation.ants_registration import (
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    AtlasRegistrationResult,
    RegistrationMetrics,
)
from annolid.segmentation.body_parts import (
    BodyFramePose,
    BodyPartPrototype,
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
    InstanceBodyPartVideoProcessor,
    PartPrediction,
    compute_masked_geodesic_distances,
    estimate_body_frame_pose,
    guided_filter_probabilities,
    parse_frame_instances_and_seed_parts,
)
from annolid.segmentation.mouse_3d_atlas import (
    Mouse3DAtlas,
    Mouse3DPose,
    RenderedMouseAtlas,
)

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
