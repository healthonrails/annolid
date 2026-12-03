"""Assay inference agent for coarse task identification."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

_ASSAY_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "novel_object_recognition",
        0.9,
        re.compile(
            r"(?<![a-z0-9])(?:novel[\s_-]+object|nor|object[\s_-]+recognition)(?![a-z0-9])"
        ),
    ),
    (
        "open_field",
        0.88,
        re.compile(
            r"(?<![a-z0-9])(?:open[\s_-]+field|center[\s_-]+periphery)(?![a-z0-9])"
        ),
    ),
    (
        "social_interaction",
        0.86,
        re.compile(
            r"(?<![a-z0-9])(?:social[\s_-]+interaction|nose[\s_-]+to[\s_-]+nose|"
            r"resident[\s_-]+intruder|social)(?![a-z0-9])"
        ),
    ),
    (
        "courtship",
        0.84,
        re.compile(r"(?<![a-z0-9])(?:courtship|mounting|mating)(?![a-z0-9])"),
    ),
    (
        "aggression",
        0.86,
        re.compile(
            r"(?<![a-z0-9])(?:aggression|fight|fighting|attack|attacking)(?![a-z0-9])"
        ),
    ),
)


@dataclass(frozen=True)
class AssayInferenceResult:
    assay_type: str
    confidence: float
    sampled_frame_indices: list[int] = field(default_factory=list)
    evidence: list[dict[str, object]] = field(default_factory=list)


class AssayInferenceAgent:
    """Infer assay type from lightweight context and sampled frame metadata."""

    def infer(
        self, video: str | Path, context: dict | None = None
    ) -> AssayInferenceResult:
        payload = dict(context or {})
        text = " ".join(
            [
                str(video),
                str(payload.get("prompt") or ""),
                str(payload.get("assay") or ""),
                str(payload.get("metadata") or ""),
            ]
        ).lower()

        total_frames = _to_int(payload.get("total_frames"), default=0)
        sampled = _sample_frame_indices(total_frames=total_frames, max_samples=8)

        assay = "unknown"
        confidence = 0.45
        for assay_name, assay_confidence, pattern in _ASSAY_PATTERNS:
            if pattern.search(text):
                assay = assay_name
                confidence = assay_confidence
                break

        evidence = [
            {
                "stage": "assay_inference",
                "signal": "keyword_match",
                "assay_type": assay,
                "confidence": confidence,
                "sampled_frame_indices": list(sampled),
            }
        ]
        return AssayInferenceResult(
            assay_type=assay,
            confidence=float(confidence),
            sampled_frame_indices=sampled,
            evidence=evidence,
        )


def _to_int(value: object, *, default: int) -> int:
    try:
        parsed = int(value)  # type: ignore[arg-type]
        return parsed if parsed >= 0 else default
    except Exception:
        return default


def _sample_frame_indices(*, total_frames: int, max_samples: int) -> list[int]:
    total = max(0, int(total_frames))
    k = max(1, int(max_samples))
    if total <= 0:
        return []
    if total <= k:
        return list(range(total))
    if k == 1:
        return [0]
    step = (total - 1) / float(k - 1)
    values = sorted({int(round(i * step)) for i in range(k)})
    return values[:k]


__all__ = ["AssayInferenceAgent", "AssayInferenceResult"]
