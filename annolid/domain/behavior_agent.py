"""Typed contracts for the behavior-agent pipeline.

These contracts are additive and do not change existing GUI/CLI annotation behavior.
They provide a stable schema for replayable behavior-agent analysis runs.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = "1.0"
VideoRef = str | Path

AggressionSubEventType = Literal[
    "slap_face",
    "run_away",
    "fight_initiation",
]


@dataclass(frozen=True)
class Episode:
    episode_id: str
    video_path: str
    fps: float | None = None
    total_frames: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskPlan:
    assay_type: str
    confidence: float | None = None
    objectives: list[str] = field(default_factory=list)
    target_features: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrackArtifact:
    artifact_id: str
    frame_index: int
    track_id: str | None = None
    label: str | None = None
    bbox_xyxy: list[float] | None = None
    keypoints: dict[str, list[float]] = field(default_factory=dict)
    score: float | None = None
    source: str = "unknown"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BehaviorSubEvent:
    event_type: AggressionSubEventType
    frame_index: int
    count: int = 1
    actor_id: str | None = None
    target_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BehaviorSegment:
    segment_id: str
    label: str
    start_frame: int
    end_frame: int
    confidence: float | None = None
    rationale: str | None = None
    sub_events: list[BehaviorSubEvent] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "label": self.label,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "sub_events": [event.to_dict() for event in self.sub_events],
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class AnalysisRun:
    run_id: str
    episode_id: str
    status: Literal["pending", "running", "completed", "failed"]
    model_policy: str
    annolid_version: str | None = None
    created_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VisualMotionTelemetry:
    """Lightweight motion and structural telemetry sampled from a video."""

    total_frames: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    sampled_frame_indices: list[int] = field(default_factory=list)
    mean_motion_energy: float = 0.0
    peak_motion_energy: float = 0.0
    motion_burstiness: float = 0.0
    active_frame_fraction: float = 0.0
    temporal_regime: Literal[
        "fast_kinematic",
        "episodic_behavioral",
        "slow_morphological",
        "unknown",
    ] = "unknown"
    frame_width: int = 0
    frame_height: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParadigmSpec:
    """Structured cross-species behavioral paradigm discovery specification."""

    assay_type: str
    confidence: float
    domain_taxa: str = "generic"
    camera_view: str = "top"
    subject_count_estimate: int = 1
    has_arena_objects: bool = False
    temporal_regime: str = "episodic_behavioral"
    objectives: list[str] = field(default_factory=list)
    target_features: list[str] = field(default_factory=list)
    candidate_behaviors: list[str] = field(default_factory=list)
    needs_user_confirmation: bool = False
    discovery_source: str = "metadata_motion"
    rationale: str = ""
    routing_plan: dict[str, Any] = field(default_factory=dict)
    motion_telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundaryRefinementRecord:
    """Auditable record of a single behavior boundary onset/offset refinement."""

    segment_id: str
    boundary_type: Literal["onset", "offset"]
    original_frame: int
    refined_frame: int
    delta_frames: int
    search_half_window_frames: int
    sharpness_score: float
    method: str
    escalated_to_vlm: bool = False
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EthogramHierarchySummary:
    """Lossless two-level ethogram summary preserving fine and coarse categories."""

    fine_to_coarse: dict[str, str] = field(default_factory=dict)
    fine_frame_totals: dict[str, int] = field(default_factory=dict)
    coarse_frame_totals: dict[str, int] = field(default_factory=dict)
    coarse_bout_counts: dict[str, int] = field(default_factory=dict)
    coarse_fractions: dict[str, float] = field(default_factory=dict)
    conservation_verified: bool = True
    rejected_merges: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MorphologyStateSummary:
    """Summary of discovered morphological/deformation states for a tracked entity."""

    entity_id: str
    frame_count: int
    state_count: int
    state_change_detected: bool
    null_gate_metric: float
    selection_criterion: str
    silhouette_score: float | None = None
    states: list[dict[str, Any]] = field(default_factory=list)
    timeline_segments: list[dict[str, Any]] = field(default_factory=list)
    transition_matrix: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    value: str
    namespace: str
    source: str | None = None
    created_at: str | None = None
    evidence_refs: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "SCHEMA_VERSION",
    "VideoRef",
    "AggressionSubEventType",
    "Episode",
    "TaskPlan",
    "TrackArtifact",
    "BehaviorSubEvent",
    "BehaviorSegment",
    "AnalysisRun",
    "VisualMotionTelemetry",
    "ParadigmSpec",
    "BoundaryRefinementRecord",
    "EthogramHierarchySummary",
    "MorphologyStateSummary",
    "MemoryRecord",
]
