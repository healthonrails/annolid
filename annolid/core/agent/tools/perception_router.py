"""Annolid Bot function tool for task-adaptive and Dual-System perception routing."""

from __future__ import annotations

import json
from typing import Any, List

from annolid.services.perception_router import (
    PerceptionTaskSpec,
    SegmentTelemetry,
    recommend_perception_representation,
    route_segments_dual_system,
)

from .function_base import FunctionTool


class PerceptionRouterTool(FunctionTool):
    """Recommend representation paradigm and route segments between System-1 and System-2."""

    @property
    def name(self) -> str:
        return "perception_router"

    @property
    def description(self) -> str:
        return (
            "Decide whether a behavioral neuroscience task needs sparse keypoints, "
            "chirality-free body-part segmentation, direct pose-free VLM frame-grid "
            "labeling, or an uncertainty-gated Dual-System cascade (System-1 fast local "
            "geometry + System-2 telemetry-grounded VLM agent), and optionally route "
            "video segments under a target VLM call budget."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["recommend", "route_segments"],
                    "description": "Choose 'recommend' for task-level representation selection or 'route_segments' for Dual-System escalation.",
                },
                "task_goal": {
                    "type": "string",
                    "enum": ["kinematics", "social_contact", "ethogram", "hybrid"],
                },
                "requires_metric_kinematics": {"type": "boolean"},
                "requires_environmental_context": {"type": "boolean"},
                "num_animals": {"type": "integer"},
                "occlusion_or_huddle_risk": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                },
                "has_cranial_implant_or_tether": {"type": "boolean"},
                "recording_minutes": {"type": "number"},
                "manual_label_budget": {"type": "integer"},
                "segments": {
                    "type": "array",
                    "description": "List of per-segment telemetry dicts for 'route_segments'.",
                    "items": {"type": "object"},
                },
                "max_vlm_fraction": {"type": "number"},
                "confidence_threshold": {"type": "number"},
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "recommend").strip().lower()
        if action == "recommend":
            spec = PerceptionTaskSpec(
                task_goal=str(kwargs.get("task_goal") or "ethogram"),
                requires_metric_kinematics=bool(
                    kwargs.get("requires_metric_kinematics", False)
                ),
                requires_environmental_context=bool(
                    kwargs.get("requires_environmental_context", False)
                ),
                num_animals=max(1, int(kwargs.get("num_animals", 1))),
                occlusion_or_huddle_risk=str(
                    kwargs.get("occlusion_or_huddle_risk") or "low"
                ),
                has_cranial_implant_or_tether=bool(
                    kwargs.get("has_cranial_implant_or_tether", False)
                ),
                recording_minutes=float(kwargs.get("recording_minutes", 10.0)),
                manual_label_budget=max(0, int(kwargs.get("manual_label_budget", 0))),
            )
            plan = recommend_perception_representation(spec)
            return json.dumps(
                {"spec": spec.to_dict(), "plan": plan.to_dict()}, indent=2
            )

        if action == "route_segments":
            raw_segs = kwargs.get("segments") or []
            segs: List[SegmentTelemetry] = []
            for idx, item in enumerate(raw_segs):
                if not isinstance(item, dict):
                    continue
                segs.append(
                    SegmentTelemetry(
                        segment_id=str(item.get("segment_id") or f"seg_{idx}"),
                        start_frame=int(item.get("start_frame", 0)),
                        end_frame=int(item.get("end_frame", 0)),
                        system1_label=str(item.get("system1_label") or "unknown"),
                        system1_confidence=float(item.get("system1_confidence", 0.5)),
                        mean_speed_px=float(item.get("mean_speed_px", 0.0)),
                        mean_body_length_px=(
                            float(item["mean_body_length_px"])
                            if item.get("mean_body_length_px") is not None
                            else None
                        ),
                        median_body_length_ref_px=(
                            float(item["median_body_length_ref_px"])
                            if item.get("median_body_length_ref_px") is not None
                            else None
                        ),
                        mean_motion_delta=float(item.get("mean_motion_delta", 0.0)),
                        min_inter_animal_dist_px=(
                            float(item["min_inter_animal_dist_px"])
                            if item.get("min_inter_animal_dist_px") is not None
                            else None
                        ),
                        mask_overlap_ratio=float(item.get("mask_overlap_ratio", 0.0)),
                        id_swap_risk=float(item.get("id_swap_risk", 0.0)),
                    )
                )
            decisions, summary = route_segments_dual_system(
                segs,
                confidence_threshold=float(kwargs.get("confidence_threshold", 0.78)),
                max_vlm_fraction=(
                    float(kwargs["max_vlm_fraction"])
                    if kwargs.get("max_vlm_fraction") is not None
                    else None
                ),
            )
            return json.dumps(
                {
                    "summary": summary,
                    "decisions": [d.to_dict() for d in decisions],
                },
                indent=2,
            )

        return json.dumps({"error": f"Unknown perception_router action: {action}"})


__all__ = ["PerceptionRouterTool"]
