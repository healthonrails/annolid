"""Behavior segmentation agent with adaptive boundary refinement and lossless hierarchy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from annolid.domain.behavior_agent import (
    BehaviorSegment,
    BehaviorSubEvent,
    BoundaryRefinementRecord,
    EthogramHierarchySummary,
    TaskPlan,
    TrackArtifact,
)
from annolid.services.behavior_agent.boundary_refinement import (
    SemanticGrouperCallable,
    VLMBoundaryCallable,
    build_ethogram_hierarchy,
    refine_segment_boundaries,
)
from annolid.services.behavior_agent.bout_scoring import (
    normalize_aggression_sub_event_type,
)


@dataclass(frozen=True)
class SegmentationResult:
    segments: list[BehaviorSegment]
    evidence: list[dict[str, object]] = field(default_factory=list)
    refinement_records: list[BoundaryRefinementRecord] = field(default_factory=list)
    hierarchy: EthogramHierarchySummary | None = None


class BehaviorSegmentationAgent:
    """Generate timeline segments, refine boundaries adaptively, and preserve hierarchy."""

    def __init__(
        self,
        *,
        enable_boundary_refinement: bool = True,
        enable_hierarchy: bool = True,
        vlm_boundary_callable: VLMBoundaryCallable | None = None,
        semantic_grouper: SemanticGrouperCallable | None = None,
    ) -> None:
        self._enable_boundary_refinement = bool(enable_boundary_refinement)
        self._enable_hierarchy = bool(enable_hierarchy)
        self._vlm_boundary_callable = vlm_boundary_callable
        self._semantic_grouper = semantic_grouper

    def segment(
        self,
        *,
        plan: TaskPlan,
        artifacts: list[TrackArtifact],
        frame_signal: Mapping[int, float] | Sequence[float] | None = None,
        fps: float = 30.0,
        temporal_regime: str = "episodic_behavioral",
        refine_boundaries: bool | None = None,
        build_hierarchy: bool | None = None,
    ) -> SegmentationResult:
        assay = str(plan.assay_type or "unknown").strip().lower()
        if assay == "aggression":
            segments = self._segment_aggression(artifacts)
        else:
            segments = self._segment_generic(plan, artifacts)

        do_refine = (
            self._enable_boundary_refinement
            if refine_boundaries is None
            else bool(refine_boundaries)
        )
        do_hierarchy = (
            self._enable_hierarchy if build_hierarchy is None else bool(build_hierarchy)
        )

        refinement_records: list[BoundaryRefinementRecord] = []
        escalated_count = 0
        refined_boundary_count = 0
        adaptive_half_win = 0
        if do_refine and segments and (frame_signal is not None or len(artifacts) >= 4):
            ref_result = refine_segment_boundaries(
                segments,
                artifacts=artifacts,
                frame_signal=frame_signal,
                fps=fps,
                temporal_regime=temporal_regime,
                vlm_boundary_callable=self._vlm_boundary_callable,
            )
            segments = ref_result.segments
            refinement_records = ref_result.records
            escalated_count = ref_result.escalated_count
            refined_boundary_count = ref_result.refined_boundary_count
            adaptive_half_win = ref_result.adaptive_half_window_frames

        hierarchy: EthogramHierarchySummary | None = None
        if do_hierarchy and segments:
            segments, hierarchy = build_ethogram_hierarchy(
                segments,
                assay_type=assay,
                semantic_grouper=self._semantic_grouper,
            )

        evidence: list[dict[str, object]] = [
            {
                "stage": "behavior_segmentation",
                "assay_type": assay,
                "segment_count": len(segments),
                "artifact_count": len(artifacts),
                "adaptive_half_window_frames": adaptive_half_win,
                "refined_boundary_count": refined_boundary_count,
                "vlm_escalated_boundaries": escalated_count,
                "hierarchy_coarse_categories": (
                    sorted(hierarchy.coarse_frame_totals.keys())
                    if hierarchy is not None
                    else []
                ),
                "hierarchy_conservation_verified": (
                    hierarchy.conservation_verified if hierarchy is not None else True
                ),
            }
        ]
        return SegmentationResult(
            segments=segments,
            evidence=evidence,
            refinement_records=refinement_records,
            hierarchy=hierarchy,
        )

    def _segment_aggression(
        self, artifacts: list[TrackArtifact]
    ) -> list[BehaviorSegment]:
        events: list[BehaviorSubEvent] = []
        for artifact in artifacts:
            labels = [str(artifact.label or "")]
            meta_event = (
                artifact.meta.get("event_type")
                if isinstance(artifact.meta, dict)
                else None
            )
            if isinstance(meta_event, str):
                labels.append(meta_event)
            for raw in labels:
                normalized = normalize_aggression_sub_event_type(raw)
                if normalized is None:
                    continue
                count = (
                    int(artifact.meta.get("count", 1))
                    if isinstance(artifact.meta, dict)
                    else 1
                )
                if count < 0:
                    continue
                events.append(
                    BehaviorSubEvent(
                        event_type=normalized,
                        frame_index=int(artifact.frame_index),
                        count=count,
                        actor_id=str(artifact.track_id) if artifact.track_id else None,
                        meta={"artifact_id": artifact.artifact_id},
                    )
                )
                break

        if not events:
            return []
        events.sort(key=lambda item: (item.frame_index, item.event_type))

        gap = 20
        groups: list[list[BehaviorSubEvent]] = []
        current: list[BehaviorSubEvent] = [events[0]]
        for event in events[1:]:
            if event.frame_index - current[-1].frame_index <= gap:
                current.append(event)
            else:
                groups.append(current)
                current = [event]
        groups.append(current)

        segments: list[BehaviorSegment] = []
        for idx, group in enumerate(groups, start=1):
            segments.append(
                BehaviorSegment(
                    segment_id=f"aggr_seg_{idx:04d}",
                    label="aggression_bout",
                    start_frame=min(item.frame_index for item in group),
                    end_frame=max(item.frame_index for item in group),
                    confidence=1.0,
                    rationale="Multistage temporal grouping from aggression sub-events",
                    sub_events=list(group),
                    meta={"method": "event_gap_grouping"},
                )
            )
        return segments

    def _segment_generic(
        self, plan: TaskPlan, artifacts: list[TrackArtifact]
    ) -> list[BehaviorSegment]:
        if not artifacts:
            return []
        ordered = sorted(artifacts, key=lambda item: int(item.frame_index))
        start = int(ordered[0].frame_index)
        end = int(ordered[-1].frame_index)
        return [
            BehaviorSegment(
                segment_id="generic_seg_0001",
                label=f"{plan.assay_type}_timeline",
                start_frame=start,
                end_frame=end,
                confidence=0.7,
                rationale="Single-pass timeline from available track artifacts",
                sub_events=[],
                meta={"method": "range_cover"},
            )
        ]


__all__ = ["BehaviorSegmentationAgent", "SegmentationResult"]
