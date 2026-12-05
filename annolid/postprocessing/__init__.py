"""Lazy postprocessing exports.

GUI startup imports lightweight zone helpers from this package; pandas-backed
analysis policies should load only when those workflows are used.
"""

from __future__ import annotations

from typing import Any


_EXPORTS = {
    "BehaviorAnalyzer": ("annolid.postprocessing.glitter", "BehaviorAnalyzer"),
    "CompiledZone": ("annolid.postprocessing.glitter", "CompiledZone"),
    "EvidenceRule": ("annolid.postprocessing.identity_governor", "EvidenceRule"),
    "FolderInspectionSummary": (
        "annolid.postprocessing.identity_governor",
        "FolderInspectionSummary",
    ),
    "GlitterExportResult": ("annolid.postprocessing.glitter", "GlitterExportResult"),
    "GlitterNixExporter": ("annolid.postprocessing.glitter", "GlitterNixExporter"),
    "GovernorPolicy": ("annolid.postprocessing.identity_governor", "GovernorPolicy"),
    "IdentityCorrection": (
        "annolid.postprocessing.identity_governor",
        "IdentityCorrection",
    ),
    "IdentityGovernor": (
        "annolid.postprocessing.identity_governor",
        "IdentityGovernor",
    ),
    "IdentityGovernorResult": (
        "annolid.postprocessing.identity_governor",
        "IdentityGovernorResult",
    ),
    "MetricCondition": ("annolid.postprocessing.identity_governor", "MetricCondition"),
    "PolicyValidationReport": (
        "annolid.postprocessing.identity_governor",
        "PolicyValidationReport",
    ),
    "SUPPORTED_OPERATORS": (
        "annolid.postprocessing.identity_governor",
        "SUPPORTED_OPERATORS",
    ),
    "correction_to_dict": (
        "annolid.postprocessing.identity_governor",
        "correction_to_dict",
    ),
    "inspect_annotation_folder": (
        "annolid.postprocessing.identity_governor",
        "inspect_annotation_folder",
    ),
    "merge_contiguous_corrections": (
        "annolid.postprocessing.identity_governor",
        "merge_contiguous_corrections",
    ),
    "run_identity_governor": (
        "annolid.postprocessing.identity_governor",
        "run_identity_governor",
    ),
    "validate_governor_policy": (
        "annolid.postprocessing.identity_governor",
        "validate_governor_policy",
    ),
    "run_temporal_identity_repair": (
        "annolid.postprocessing.temporal_identity_repair",
        "run_temporal_identity_repair",
    ),
    "BidirectionalVerificationError": (
        "annolid.postprocessing.bidirectional_verification",
        "BidirectionalVerificationError",
    ),
    "BidirectionalVerificationResult": (
        "annolid.postprocessing.bidirectional_verification",
        "BidirectionalVerificationResult",
    ),
    "DisagreementSpan": (
        "annolid.postprocessing.bidirectional_verification",
        "DisagreementSpan",
    ),
    "FrameBidirectionalCheck": (
        "annolid.postprocessing.bidirectional_verification",
        "FrameBidirectionalCheck",
    ),
    "compare_bidirectional_tracks": (
        "annolid.postprocessing.bidirectional_verification",
        "compare_bidirectional_tracks",
    ),
    "format_bidirectional_summary": (
        "annolid.postprocessing.bidirectional_verification",
        "format_bidirectional_summary",
    ),
    "resolve_disagreement_span": (
        "annolid.postprocessing.bidirectional_verification",
        "resolve_disagreement_span",
    ),
    "InstanceTrackSummary": (
        "annolid.postprocessing.track_qc",
        "InstanceTrackSummary",
    ),
    "ReviewBout": ("annolid.postprocessing.track_qc", "ReviewBout"),
    "TrackQCComputationError": (
        "annolid.postprocessing.track_qc",
        "TrackQCComputationError",
    ),
    "TrackQCIssue": ("annolid.postprocessing.track_qc", "TrackQCIssue"),
    "TrackQCReport": ("annolid.postprocessing.track_qc", "TrackQCReport"),
    "evaluate_track_qc": (
        "annolid.postprocessing.track_qc",
        "evaluate_track_qc",
    ),
    "ZoneOccupancyPolicyResult": (
        "annolid.postprocessing.zone_occupancy_policy",
        "ZoneOccupancyPolicyResult",
    ),
    "apply_zone_occupancy_policy": (
        "annolid.postprocessing.zone_occupancy_policy",
        "apply_zone_occupancy_policy",
    ),
    "apply_zone_occupancy_policy_file": (
        "annolid.postprocessing.zone_occupancy_policy",
        "apply_zone_occupancy_policy_file",
    ),
    "load_zone_occupancy_policy": (
        "annolid.postprocessing.zone_occupancy_policy",
        "load_zone_occupancy_policy",
    ),
    "tracks2nix": ("annolid.postprocessing.glitter", "tracks2nix"),
    "validate_nix_csv": ("annolid.postprocessing.glitter", "validate_nix_csv"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module 'annolid.postprocessing' has no attribute {name!r}"
        ) from exc

    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
