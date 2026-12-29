"""Feature planning agent for cross-species assay-specific target selection."""

from __future__ import annotations

from dataclasses import dataclass, field

from annolid.domain.behavior_agent import ParadigmSpec
from annolid.services.behavior_agent.visual_paradigm import PARADIGM_BY_ASSAY


@dataclass(frozen=True)
class FeaturePlanningResult:
    objectives: list[str]
    target_features: list[str]
    evidence: list[dict[str, object]] = field(default_factory=list)


class FeaturePlanningAgent:
    """Map canonical or visually discovered paradigms to measurable objectives and features."""

    def plan(
        self,
        assay_type: str,
        context: dict | None = None,
        *,
        paradigm_spec: ParadigmSpec | None = None,
    ) -> FeaturePlanningResult:
        normalized = str(assay_type or "unknown").strip().lower()
        template = PARADIGM_BY_ASSAY.get(normalized)

        if paradigm_spec is not None and (
            paradigm_spec.objectives or paradigm_spec.target_features
        ):
            objectives = list(paradigm_spec.objectives) or (
                list(template.objectives)
                if template is not None
                else ["summarize dominant behaviors"]
            )
            features = list(paradigm_spec.target_features) or (
                list(template.target_features)
                if template is not None
                else ["track_presence", "motion_energy"]
            )
            source = "paradigm_spec"
        elif template is not None:
            objectives = list(template.objectives)
            features = list(template.target_features)
            source = "canonical_taxonomy"
        else:
            objectives = ["summarize dominant behaviors"]
            features = ["track_presence", "motion_energy"]
            source = "default_fallback"

        evidence = [
            {
                "stage": "feature_planning",
                "assay_type": normalized,
                "source": source,
                "objective_count": len(objectives),
                "feature_count": len(features),
                "context_keys": sorted(list((context or {}).keys())),
            }
        ]
        return FeaturePlanningResult(
            objectives=objectives,
            target_features=features,
            evidence=evidence,
        )


__all__ = ["FeaturePlanningAgent", "FeaturePlanningResult"]
