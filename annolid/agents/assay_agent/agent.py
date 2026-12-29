"""Assay inference agent with motion-stratified visual paradigm discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from annolid.domain.behavior_agent import ParadigmSpec
from annolid.services.behavior_agent.visual_paradigm import (
    VLMParadigmCallable,
    discover_visual_paradigm,
)


@dataclass(frozen=True)
class AssayInferenceResult:
    assay_type: str
    confidence: float
    sampled_frame_indices: list[int] = field(default_factory=list)
    evidence: list[dict[str, object]] = field(default_factory=list)
    paradigm_spec: ParadigmSpec | None = None


class AssayInferenceAgent:
    """Infer behavioral paradigm from motion-stratified visual evidence and context."""

    def __init__(
        self,
        *,
        vlm_callable: VLMParadigmCallable | None = None,
        max_samples: int = 8,
        probe_count: int = 24,
        confirmation_threshold: float = 0.70,
    ) -> None:
        self._vlm_callable = vlm_callable
        self._max_samples = max(1, int(max_samples))
        self._probe_count = max(2, int(probe_count))
        self._confirmation_threshold = float(confirmation_threshold)

    def infer(
        self,
        video: str | Path,
        context: dict | None = None,
        *,
        frames: Sequence[Any] | None = None,
        vlm_callable: VLMParadigmCallable | None = None,
    ) -> AssayInferenceResult:
        payload = dict(context or {})
        effective_vlm = vlm_callable if vlm_callable is not None else self._vlm_callable
        max_samples = int(payload.get("max_samples") or self._max_samples)
        spec = discover_visual_paradigm(
            video,
            context=payload,
            frames=frames,
            max_samples=max_samples,
            probe_count=self._probe_count,
            vlm_callable=effective_vlm,
            confirmation_threshold=self._confirmation_threshold,
        )
        sampled = list(spec.motion_telemetry.get("sampled_frame_indices") or [])
        evidence: list[dict[str, object]] = [
            {
                "stage": "assay_inference",
                "signal": spec.discovery_source,
                "assay_type": spec.assay_type,
                "domain_taxa": spec.domain_taxa,
                "confidence": spec.confidence,
                "temporal_regime": spec.temporal_regime,
                "needs_user_confirmation": spec.needs_user_confirmation,
                "recommended_quadrant": spec.routing_plan.get("quadrant"),
                "sampled_frame_indices": list(sampled),
                "rationale": spec.rationale,
            }
        ]
        return AssayInferenceResult(
            assay_type=spec.assay_type,
            confidence=float(spec.confidence),
            sampled_frame_indices=sampled,
            evidence=evidence,
            paradigm_spec=spec,
        )


__all__ = ["AssayInferenceAgent", "AssayInferenceResult"]
