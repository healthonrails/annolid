"""Annolid Bot function tool for task-adaptive and Dual-System perception routing."""

from __future__ import annotations

import json
from typing import Any, List, Optional

from annolid.services.perception_router import (
    PerceptionTaskSpec,
    SegmentTelemetry,
    recommend_perception_representation,
    route_segments_dual_system,
)

from .function_base import FunctionTool


def _opt_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


class PerceptionRouterTool(FunctionTool):
    """Recommend representation paradigm and route segments between System-1 and System-2."""

    @property
    def name(self) -> str:
        return "perception_router"

    @property
    def description(self) -> str:
        return (
            "Decide whether a behavioral neuroscience task needs pose-free VLM frame grids "
            "(Q1), VLM-bootstrapped sparse keypoints (Q2), chirality-free body-part regions "
            "with Cutie VOS (Q3), or a Dual-System uncertainty-gated cascade (Q4), and route "
            "video segments under a target VLM call budget with recall-gated dropout handling."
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
                "coat_identical": {"type": "boolean"},
                "recording_minutes": {"type": "number"},
                "manual_label_budget": {"type": "integer"},
                "target_fps": {"type": "number"},
                "window_seconds": {"type": "number"},
                "segments": {
                    "type": "array",
                    "description": "List of per-segment telemetry dicts for 'route_segments'.",
                    "items": {"type": "object"},
                },
                "max_vlm_fraction": {"type": "number"},
                "confidence_threshold": {"type": "number"},
                "foreshortening_threshold": {"type": "number"},
                "contact_dist_threshold_px": {"type": "number"},
                "contact_dist_body_lengths": {"type": "number"},
                "mask_overlap_threshold": {"type": "number"},
                "dropout_threshold": {"type": "number"},
                "context_sensitive_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                },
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
                coat_identical=bool(kwargs.get("coat_identical", False)),
                recording_minutes=float(kwargs.get("recording_minutes", 10.0)),
                manual_label_budget=max(0, int(kwargs.get("manual_label_budget", 0))),
                target_fps=float(kwargs.get("target_fps", 30.0)),
                window_seconds=float(kwargs.get("window_seconds", 1.0)),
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
                extra = item.get("extra")
                segs.append(
                    SegmentTelemetry(
                        segment_id=str(item.get("segment_id") or f"seg_{idx}"),
                        start_frame=int(item.get("start_frame", 0)),
                        end_frame=int(item.get("end_frame", 0)),
                        system1_label=str(item.get("system1_label") or "unknown"),
                        system1_confidence=float(item.get("system1_confidence", 0.5)),
                        mean_speed_px=_opt_float(item.get("mean_speed_px")),
                        mean_body_length_px=_opt_float(item.get("mean_body_length_px")),
                        median_body_length_ref_px=_opt_float(
                            item.get("median_body_length_ref_px")
                        ),
                        mean_aspect_ratio=_opt_float(item.get("mean_aspect_ratio")),
                        mean_motion_delta=_opt_float(item.get("mean_motion_delta")),
                        min_inter_animal_dist_px=_opt_float(
                            item.get("min_inter_animal_dist_px")
                        ),
                        nose_to_nose_dist_px=_opt_float(
                            item.get("nose_to_nose_dist_px")
                        ),
                        res_nose_to_int_tail_px=_opt_float(
                            item.get("res_nose_to_int_tail_px")
                        ),
                        int_nose_to_res_tail_px=_opt_float(
                            item.get("int_nose_to_res_tail_px")
                        ),
                        mask_overlap_ratio=float(item.get("mask_overlap_ratio", 0.0)),
                        id_swap_risk=float(item.get("id_swap_risk", 0.0)),
                        detection_recall=float(item.get("detection_recall", 1.0)),
                        extra=dict(extra) if isinstance(extra, dict) else {},
                    )
                )

            route_kwargs: dict[str, Any] = {
                "confidence_threshold": float(kwargs.get("confidence_threshold", 0.78)),
                "foreshortening_threshold": float(
                    kwargs.get("foreshortening_threshold", 0.72)
                ),
                "contact_dist_threshold_px": float(
                    kwargs.get("contact_dist_threshold_px", 95.0)
                ),
                "contact_dist_body_lengths": _opt_float(
                    kwargs.get("contact_dist_body_lengths")
                ),
                "mask_overlap_threshold": float(
                    kwargs.get("mask_overlap_threshold", 0.03)
                ),
                "dropout_threshold": float(kwargs.get("dropout_threshold", 0.05)),
                "max_vlm_fraction": _opt_float(kwargs.get("max_vlm_fraction")),
            }
            if kwargs.get("context_sensitive_labels") is not None:
                route_kwargs["context_sensitive_labels"] = [
                    str(x) for x in kwargs["context_sensitive_labels"]
                ]

            decisions, summary = route_segments_dual_system(segs, **route_kwargs)
            return json.dumps(
                {
                    "summary": summary,
                    "decisions": [d.to_dict() for d in decisions],
                },
                indent=2,
            )

        return json.dumps({"error": f"Unknown perception_router action: {action}"})


__all__ = ["PerceptionRouterTool"]
