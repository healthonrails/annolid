"""Data models and constants for zero-shot VLM Keypoint Draft (Kawakita 2026)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Tuple

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_schema import default_keypoint_descriptions
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.coerce import utc_now_iso as _coerce_utc_now_iso
from annolid.utils.llm_settings import normalize_reasoning_effort

SESSION_FILENAME = "vlm_keypoint_draft_session.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_DISAGREEMENT_CUTOFF = 0.05
DEFAULT_CROP_PADDING_RATIO = 0.15
DEFAULT_VLM_TIMEOUT_SECONDS = 120.0

SUPPORTED_COORD_SCALES: Tuple[str, ...] = ("auto", "norm_1000", "pixels")
SUPPORTED_OCCLUSION_POLICIES: Tuple[str, ...] = (
    "estimate_occluded",
    "visible_or_out_of_frame",
    "visible_occluded_unknown",
)
SUPPORTED_CONSENSUS_MODES: Tuple[str, ...] = ("primary", "median")
SUPPORTED_IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
SUPPORTED_VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"})

_NORM_1000_MODEL_HINTS: Tuple[str, ...] = (
    "gemini",
    "gemma",
    "qwen",
    "molmo",
    "internvl",
)


class VLMKeypointDraftCancelledError(RuntimeError):
    """Raised when a VLM keypoint drafting run is cancelled cooperatively."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeypointDefinition:
    """Plain-language anatomical specification for a single keypoint."""

    name: str
    description: str = ""

    def resolved_description(self) -> str:
        desc = str(self.description or "").strip()
        if desc:
            return desc
        return default_keypoint_descriptions([self.name]).get(
            self.name, f"Anatomical landmark: {self.name}."
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "name": str(self.name).strip(),
            "description": self.resolved_description(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeypointDefinition":
        name = str(data.get("name") or "").strip()
        desc = str(data.get("description") or "").strip()
        return cls(name=name, description=desc)


@dataclass(frozen=True)
class TargetAnimalSpec:
    """Description (and optional crop bounding box) for a target animal."""

    instance_label: str = "animal"
    description: str = ""
    group_id: Optional[int] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # x1, y1, x2, y2

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "instance_label": str(self.instance_label or "animal").strip() or "animal",
            "description": str(self.description or "").strip(),
        }
        if self.group_id is not None:
            payload["group_id"] = int(self.group_id)
        if self.bbox is not None and len(self.bbox) == 4:
            payload["bbox"] = [float(v) for v in self.bbox]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetAnimalSpec":
        raw_bbox = data.get("bbox")
        bbox: Optional[Tuple[float, float, float, float]] = None
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            try:
                bbox = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                bbox = None
        raw_gid = data.get("group_id")
        gid = (
            int(raw_gid)
            if isinstance(raw_gid, int) and not isinstance(raw_gid, bool)
            else None
        )
        return cls(
            instance_label=str(data.get("instance_label") or "animal").strip()
            or "animal",
            description=str(data.get("description") or "").strip(),
            group_id=gid,
            bbox=bbox,
        )


@dataclass(frozen=True)
class VLMModelSpec:
    """Provider + model identifier used for primary or verifier VLM calls."""

    provider: str
    model: str
    reasoning_effort: str = ""
    coord_scale: str = "auto"

    def label(self) -> str:
        eff = f" [{self.reasoning_effort}]" if self.reasoning_effort else ""
        return f"{self.provider}:{self.model}{eff}"

    def to_dict(self) -> Dict[str, str]:
        return {
            "provider": str(self.provider or "").strip().lower(),
            "model": str(self.model or "").strip(),
            "reasoning_effort": normalize_reasoning_effort(self.reasoning_effort),
            "coord_scale": str(self.coord_scale or "auto").strip().lower(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VLMModelSpec":
        return cls(
            provider=str(data.get("provider") or "").strip().lower(),
            model=str(data.get("model") or "").strip(),
            reasoning_effort=normalize_reasoning_effort(data.get("reasoning_effort")),
            coord_scale=str(data.get("coord_scale") or "auto").strip().lower(),
        )

    @classmethod
    def parse(
        cls, spec_text: str, *, default_provider: str = "gemini"
    ) -> "VLMModelSpec":
        text = str(spec_text or "").strip()
        if not text:
            raise ValueError("Empty VLM model specification.")
        if ":" in text:
            prov, mod = text.split(":", 1)
            return cls(provider=prov.strip().lower(), model=mod.strip())
        return cls(
            provider=str(default_provider or "gemini").strip().lower(), model=text
        )


@dataclass
class VLMCallUsage:
    """Token counts, latency, and estimated USD cost for a VLM request."""

    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: Optional[int] = None
    estimated_cost_usd: float = 0.0
    latency_s: float = 0.0
    usage_source: str = "estimated"  # "api" | "estimated"
    pricing_source: str = (
        "table"  # "local_free" | "override" | "user_file" | "table" | "unknown"
    )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "estimated_cost_usd": round(float(self.estimated_cost_usd), 6),
            "latency_s": round(float(self.latency_s), 4),
            "usage_source": self.usage_source,
            "pricing_source": self.pricing_source,
        }
        if self.thinking_tokens is not None:
            payload["thinking_tokens"] = int(self.thinking_tokens)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VLMCallUsage":
        raw_think = data.get("thinking_tokens")
        return cls(
            provider=str(data.get("provider") or ""),
            model=str(data.get("model") or ""),
            input_tokens=int(data.get("input_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            thinking_tokens=int(raw_think) if raw_think is not None else None,
            estimated_cost_usd=float(data.get("estimated_cost_usd") or 0.0),
            latency_s=float(data.get("latency_s") or 0.0),
            usage_source=str(data.get("usage_source") or "estimated"),
            pricing_source=str(data.get("pricing_source") or "table"),
        )


@dataclass
class VLMKeypointPrediction:
    """Parsed zero-shot VLM prediction for a single anatomical keypoint."""

    name: str
    x: Optional[float] = None
    y: Optional[float] = None
    confidence: Optional[float] = None
    visibility: int = int(KeypointVisibility.VISIBLE)
    status: str = (
        "visible"  # "visible" | "occluded" | "unknown" | "out_of_frame" | "missing"
    )
    notes: str = ""
    needs_review: bool = False
    review_reasons: List[str] = field(default_factory=list)
    manual_verified: bool = False
    disagreement_norm: Optional[float] = None
    multiscale_disagreement: Optional[float] = None
    composite_uncertainty: Optional[float] = None
    verifier_distances_norm: Dict[str, Optional[float]] = field(default_factory=dict)
    raw_x: Optional[float] = None
    raw_y: Optional[float] = None

    @property
    def has_coords(self) -> bool:
        return (
            self.x is not None
            and self.y is not None
            and math.isfinite(float(self.x))
            and math.isfinite(float(self.y))
            and int(self.visibility) > int(KeypointVisibility.MISSING)
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "x": round(float(self.x), 3)
            if self.x is not None and math.isfinite(self.x)
            else None,
            "y": round(float(self.y), 3)
            if self.y is not None and math.isfinite(self.y)
            else None,
            "confidence": (
                round(float(self.confidence), 4)
                if self.confidence is not None and math.isfinite(self.confidence)
                else None
            ),
            "visibility": int(self.visibility),
            "status": str(self.status or "visible"),
            "needs_review": bool(self.needs_review),
            "review_reasons": list(self.review_reasons),
            "manual_verified": bool(self.manual_verified),
        }
        if self.notes:
            payload["notes"] = self.notes
        if self.disagreement_norm is not None and math.isfinite(self.disagreement_norm):
            payload["disagreement_norm"] = round(float(self.disagreement_norm), 6)
        if self.multiscale_disagreement is not None and math.isfinite(
            self.multiscale_disagreement
        ):
            payload["multiscale_disagreement"] = round(
                float(self.multiscale_disagreement), 6
            )
        if self.composite_uncertainty is not None and math.isfinite(
            self.composite_uncertainty
        ):
            payload["composite_uncertainty"] = round(
                float(self.composite_uncertainty), 6
            )
        if self.verifier_distances_norm:
            payload["verifier_distances_norm"] = {
                str(k): (
                    round(float(v), 6) if v is not None and math.isfinite(v) else None
                )
                for k, v in self.verifier_distances_norm.items()
            }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VLMKeypointPrediction":
        raw_x = data.get("x")
        raw_y = data.get("y")
        raw_conf = data.get("confidence")
        raw_dis = data.get("disagreement_norm")
        raw_ms_dis = data.get("multiscale_disagreement")
        raw_comp_unc = data.get("composite_uncertainty")
        return cls(
            name=str(data.get("name") or "").strip(),
            x=float(raw_x) if raw_x is not None else None,
            y=float(raw_y) if raw_y is not None else None,
            confidence=float(raw_conf) if raw_conf is not None else None,
            visibility=int(data.get("visibility", KeypointVisibility.VISIBLE)),
            status=str(data.get("status") or "visible"),
            notes=str(data.get("notes") or ""),
            needs_review=bool(data.get("needs_review", False)),
            review_reasons=[
                str(r) for r in (data.get("review_reasons") or []) if str(r).strip()
            ],
            manual_verified=bool(data.get("manual_verified", False)),
            disagreement_norm=float(raw_dis) if raw_dis is not None else None,
            multiscale_disagreement=(
                float(raw_ms_dis) if raw_ms_dis is not None else None
            ),
            composite_uncertainty=(
                float(raw_comp_unc) if raw_comp_unc is not None else None
            ),
            verifier_distances_norm={
                str(k): (float(v) if v is not None else None)
                for k, v in (data.get("verifier_distances_norm") or {}).items()
            },
        )


@dataclass
class InstanceKeypointDraft:
    """Drafted keypoint set for one animal instance in one frame."""

    instance_label: str
    group_id: Optional[int] = None
    target_description: str = ""
    crop_bbox: Optional[Tuple[float, float, float, float]] = None
    keypoints: Dict[str, VLMKeypointPrediction] = field(default_factory=dict)
    primary_model: str = ""
    verifier_models: List[str] = field(default_factory=list)
    prompt_hash: str = ""
    raw_response: str = ""
    parse_warnings: List[str] = field(default_factory=list)

    @property
    def valid_count(self) -> int:
        return sum(1 for kp in self.keypoints.values() if kp.has_coords)

    @property
    def flagged_count(self) -> int:
        return sum(
            1
            for kp in self.keypoints.values()
            if kp.needs_review and not kp.manual_verified
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "instance_label": self.instance_label,
            "group_id": self.group_id,
            "target_description": self.target_description,
            "crop_bbox": list(self.crop_bbox) if self.crop_bbox is not None else None,
            "keypoints": {k: v.to_dict() for k, v in self.keypoints.items()},
            "primary_model": self.primary_model,
            "verifier_models": list(self.verifier_models),
            "prompt_hash": self.prompt_hash,
            "parse_warnings": list(self.parse_warnings),
        }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstanceKeypointDraft":
        raw_bbox = data.get("crop_bbox")
        crop_bbox = (
            (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4
            else None
        )
        kps: Dict[str, VLMKeypointPrediction] = {}
        raw_kps = data.get("keypoints") or {}
        if isinstance(raw_kps, Mapping):
            for name, entry in raw_kps.items():
                if isinstance(entry, Mapping):
                    pred = VLMKeypointPrediction.from_dict(entry)
                    kps[pred.name or str(name)] = pred
        return cls(
            instance_label=str(data.get("instance_label") or "animal"),
            group_id=data.get("group_id"),
            target_description=str(data.get("target_description") or ""),
            crop_bbox=crop_bbox,
            keypoints=kps,
            primary_model=str(data.get("primary_model") or ""),
            verifier_models=[str(m) for m in (data.get("verifier_models") or [])],
            prompt_hash=str(data.get("prompt_hash") or ""),
            parse_warnings=[str(w) for w in (data.get("parse_warnings") or [])],
        )


@dataclass
class FrameKeypointDraft:
    """Drafted VLM keypoint predictions for a single video frame or image."""

    frame_index: int
    image_path: str
    json_path: str = ""
    image_width: int = 0
    image_height: int = 0
    instances: List[InstanceKeypointDraft] = field(default_factory=list)
    usages: List[VLMCallUsage] = field(default_factory=list)
    status: str = "completed"  # "completed" | "failed" | "skipped"
    error: str = ""
    preserved_manual_keypoints: int = 0
    updated_at: str = ""

    @property
    def flagged_count(self) -> int:
        return sum(inst.flagged_count for inst in self.instances)

    @property
    def valid_count(self) -> int:
        return sum(inst.valid_count for inst in self.instances)

    @property
    def estimated_cost_usd(self) -> float:
        return sum(float(u.estimated_cost_usd) for u in self.usages)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "image_path": str(self.image_path),
            "json_path": str(self.json_path),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "instances": [inst.to_dict() for inst in self.instances],
            "usages": [u.to_dict() for u in self.usages],
            "status": str(self.status),
            "error": str(self.error),
            "preserved_manual_keypoints": int(self.preserved_manual_keypoints),
            "updated_at": str(self.updated_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FrameKeypointDraft":
        return cls(
            frame_index=int(data.get("frame_index") or 0),
            image_path=str(data.get("image_path") or ""),
            json_path=str(data.get("json_path") or ""),
            image_width=int(data.get("image_width") or 0),
            image_height=int(data.get("image_height") or 0),
            instances=[
                InstanceKeypointDraft.from_dict(item)
                for item in (data.get("instances") or [])
                if isinstance(item, Mapping)
            ],
            usages=[
                VLMCallUsage.from_dict(u)
                for u in (data.get("usages") or [])
                if isinstance(u, Mapping)
            ],
            status=str(data.get("status") or "completed"),
            error=str(data.get("error") or ""),
            preserved_manual_keypoints=int(data.get("preserved_manual_keypoints") or 0),
            updated_at=str(data.get("updated_at") or ""),
        )


@dataclass
class KeypointDraftConfig:
    """Configuration for zero-shot VLM keypoint drafting & selective review."""

    keypoints: List[KeypointDefinition]
    primary_model: VLMModelSpec
    verifiers: List[VLMModelSpec] = field(default_factory=list)
    targets: List[TargetAnimalSpec] = field(default_factory=list)
    view_context: str = ""
    extra_instructions: str = ""
    occlusion_policy: str = "estimate_occluded"
    coord_scale: str = "auto"
    request_confidence: bool = True
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    disagreement_cutoff: float = DEFAULT_DISAGREEMENT_CUTOFF
    consensus_mode: str = "primary"
    flag_occluded: bool = False
    crop_from_shapes: bool = False
    crop_padding_ratio: float = DEFAULT_CROP_PADDING_RATIO
    crop_upscale_factor: int = 1
    crop_enhance_clahe: bool = False
    multiscale_fusion: bool = False
    preserve_manual_edits: bool = True
    redraft_flagged_only: bool = False
    prefix_labels_with_instance: bool = False
    instance_separator: str = "_"
    timeout_s: float = DEFAULT_VLM_TIMEOUT_SECONDS
    pricing_overrides: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def resolved_targets(self) -> List[TargetAnimalSpec]:
        if self.targets:
            return list(self.targets)
        return [TargetAnimalSpec(instance_label="animal", description="")]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keypoints": [kp.to_dict() for kp in self.keypoints],
            "primary_model": self.primary_model.to_dict(),
            "verifiers": [v.to_dict() for v in self.verifiers],
            "targets": [t.to_dict() for t in self.targets],
            "view_context": self.view_context,
            "extra_instructions": self.extra_instructions,
            "occlusion_policy": self.occlusion_policy,
            "coord_scale": self.coord_scale,
            "request_confidence": bool(self.request_confidence),
            "confidence_threshold": float(self.confidence_threshold),
            "disagreement_cutoff": float(self.disagreement_cutoff),
            "consensus_mode": self.consensus_mode,
            "flag_occluded": bool(self.flag_occluded),
            "crop_from_shapes": bool(self.crop_from_shapes),
            "crop_padding_ratio": float(self.crop_padding_ratio),
            "crop_upscale_factor": max(1, int(self.crop_upscale_factor)),
            "crop_enhance_clahe": bool(self.crop_enhance_clahe),
            "multiscale_fusion": bool(self.multiscale_fusion),
            "preserve_manual_edits": bool(self.preserve_manual_edits),
            "redraft_flagged_only": bool(self.redraft_flagged_only),
            "prefix_labels_with_instance": bool(self.prefix_labels_with_instance),
            "instance_separator": self.instance_separator,
            "timeout_s": float(self.timeout_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KeypointDraftConfig":
        kps = [
            KeypointDefinition.from_dict(item)
            for item in (data.get("keypoints") or [])
            if isinstance(item, Mapping) and str(item.get("name") or "").strip()
        ]
        primary = VLMModelSpec.from_dict(data.get("primary_model") or {})
        verifiers = [
            VLMModelSpec.from_dict(item)
            for item in (data.get("verifiers") or [])
            if isinstance(item, Mapping) and str(item.get("model") or "").strip()
        ]
        targets = [
            TargetAnimalSpec.from_dict(item)
            for item in (data.get("targets") or [])
            if isinstance(item, Mapping)
        ]
        return cls(
            keypoints=kps,
            primary_model=primary,
            verifiers=verifiers,
            targets=targets,
            view_context=str(data.get("view_context") or ""),
            extra_instructions=str(data.get("extra_instructions") or ""),
            occlusion_policy=str(data.get("occlusion_policy") or "estimate_occluded"),
            coord_scale=str(data.get("coord_scale") or "auto"),
            request_confidence=bool(data.get("request_confidence", True)),
            confidence_threshold=float(
                data.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)
            ),
            disagreement_cutoff=float(
                data.get("disagreement_cutoff", DEFAULT_DISAGREEMENT_CUTOFF)
            ),
            consensus_mode=str(data.get("consensus_mode") or "primary"),
            flag_occluded=bool(data.get("flag_occluded", False)),
            crop_from_shapes=bool(data.get("crop_from_shapes", False)),
            crop_padding_ratio=float(
                data.get("crop_padding_ratio", DEFAULT_CROP_PADDING_RATIO)
            ),
            crop_upscale_factor=max(1, int(data.get("crop_upscale_factor", 1))),
            crop_enhance_clahe=bool(data.get("crop_enhance_clahe", False)),
            multiscale_fusion=bool(data.get("multiscale_fusion", False)),
            preserve_manual_edits=bool(data.get("preserve_manual_edits", True)),
            redraft_flagged_only=bool(data.get("redraft_flagged_only", False)),
            prefix_labels_with_instance=bool(
                data.get("prefix_labels_with_instance", False)
            ),
            instance_separator=str(data.get("instance_separator") or "_"),
            timeout_s=float(data.get("timeout_s", DEFAULT_VLM_TIMEOUT_SECONDS)),
        )


@dataclass(frozen=True)
class DraftCostSummary:
    """Aggregated token usage and USD cost projections (per 100 / 1,000 frames)."""

    frames_completed: int
    total_requests: int
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    cost_per_100_frames_usd: float
    cost_per_1000_frames_usd: float
    mean_latency_s: float
    has_unknown_pricing: bool = False
    total_thinking_tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frames_completed": int(self.frames_completed),
            "total_requests": int(self.total_requests),
            "total_input_tokens": int(self.total_input_tokens),
            "total_output_tokens": int(self.total_output_tokens),
            "total_thinking_tokens": int(self.total_thinking_tokens),
            "total_cost_usd": round(float(self.total_cost_usd), 6),
            "cost_per_100_frames_usd": round(float(self.cost_per_100_frames_usd), 4),
            "cost_per_1000_frames_usd": round(float(self.cost_per_1000_frames_usd), 4),
            "mean_latency_s": round(float(self.mean_latency_s), 3),
            "has_unknown_pricing": bool(self.has_unknown_pricing),
        }


@dataclass(frozen=True)
class ReviewQueueItem:
    """Single prioritized keypoint entry for selective human review."""

    frame_index: int
    image_path: str
    json_path: str
    instance_label: str
    keypoint_name: str
    x: Optional[float]
    y: Optional[float]
    confidence: Optional[float]
    disagreement_norm: Optional[float]
    visibility: int
    status: str
    needs_review: bool
    manual_verified: bool
    review_reasons: Tuple[str, ...]
    priority_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "image_path": self.image_path,
            "json_path": self.json_path,
            "instance_label": self.instance_label,
            "keypoint_name": self.keypoint_name,
            "x": round(float(self.x), 3) if self.x is not None else None,
            "y": round(float(self.y), 3) if self.y is not None else None,
            "confidence": round(float(self.confidence), 4)
            if self.confidence is not None
            else None,
            "disagreement_norm": round(float(self.disagreement_norm), 6)
            if self.disagreement_norm is not None
            else None,
            "visibility": int(self.visibility),
            "status": self.status,
            "needs_review": bool(self.needs_review),
            "manual_verified": bool(self.manual_verified),
            "review_reasons": list(self.review_reasons),
            "priority_score": round(float(self.priority_score), 6),
        }


@dataclass
class KeypointDraftSession:
    """Resumable batch drafting state persisted to ``vlm_keypoint_draft_session.json``."""

    output_dir: str
    source_path: str
    config: KeypointDraftConfig
    frames: Dict[str, FrameKeypointDraft] = field(default_factory=dict)
    pose_schema_path: str = ""
    created_at: str = ""
    updated_at: str = ""

    def cost_summary(self) -> DraftCostSummary:
        from annolid.services.vlm_keypoint_draft_providers import summarize_draft_costs

        return summarize_draft_costs(self.frames.values())

    def review_queue(
        self,
        *,
        confidence_threshold: Optional[float] = None,
        disagreement_cutoff: Optional[float] = None,
        only_flagged: bool = True,
        include_verified: bool = False,
    ) -> List[ReviewQueueItem]:
        from annolid.services.vlm_keypoint_draft_eval import build_review_queue

        return build_review_queue(
            self.frames.values(),
            confidence_threshold=(
                float(confidence_threshold)
                if confidence_threshold is not None
                else float(self.config.confidence_threshold)
            ),
            disagreement_cutoff=(
                float(disagreement_cutoff)
                if disagreement_cutoff is not None
                else float(self.config.disagreement_cutoff)
            ),
            only_flagged=only_flagged,
            include_verified=include_verified,
        )

    def summary_stats(self) -> Dict[str, Any]:
        total_frames = len(self.frames)
        completed = sum(1 for f in self.frames.values() if f.status == "completed")
        failed = sum(1 for f in self.frames.values() if f.status == "failed")
        total_kps = 0
        valid_kps = 0
        flagged_kps = 0
        verified_kps = 0
        preserved_manual = 0
        for f in self.frames.values():
            preserved_manual += int(f.preserved_manual_keypoints)
            for inst in f.instances:
                for kp in inst.keypoints.values():
                    total_kps += 1
                    if kp.has_coords:
                        valid_kps += 1
                    if kp.manual_verified:
                        verified_kps += 1
                    elif kp.needs_review:
                        flagged_kps += 1
        return {
            "frames_total": total_frames,
            "frames_completed": completed,
            "frames_failed": failed,
            "keypoints_total": total_kps,
            "keypoints_valid": valid_kps,
            "valid_rate": round(valid_kps / total_kps, 4) if total_kps > 0 else 0.0,
            "keypoints_flagged": flagged_kps,
            "keypoints_verified": verified_kps,
            "preserved_manual_keypoints": preserved_manual,
            "cost": self.cost_summary().to_dict(),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": "1.0",
            "output_dir": self.output_dir,
            "source_path": self.source_path,
            "pose_schema_path": self.pose_schema_path,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "config": self.config.to_dict(),
            "frames": {k: v.to_dict() for k, v in self.frames.items()},
        }

    def save(self, path: Optional[str | Path] = None) -> Path:
        target = (
            Path(path) if path is not None else Path(self.output_dir) / SESSION_FILENAME
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        self.updated_at = _utc_now_iso()
        if not self.created_at:
            self.created_at = self.updated_at
        atomic_write_json(target, self.to_dict(), indent=2)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "KeypointDraftSession":
        p = Path(path).expanduser().resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Invalid keypoint draft session file: {p}")
        frames: Dict[str, FrameKeypointDraft] = {}
        raw_frames = data.get("frames") or {}
        if isinstance(raw_frames, Mapping):
            for k, v in raw_frames.items():
                if isinstance(v, Mapping):
                    frames[str(k)] = FrameKeypointDraft.from_dict(v)
        return cls(
            output_dir=str(data.get("output_dir") or p.parent),
            source_path=str(data.get("source_path") or ""),
            config=KeypointDraftConfig.from_dict(data.get("config") or {}),
            frames=frames,
            pose_schema_path=str(data.get("pose_schema_path") or ""),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


@dataclass(frozen=True)
class DisagreementCalibrationResult:
    """Result of calibrating inter-model disagreement cutoff on reference labels."""

    calibrated_cutoff: Optional[float]
    target_precision: float
    achieved_precision: float
    accepted_count: int
    total_eligible: int
    coverage: float
    min_accepted_required: int
    qualified: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calibrated_cutoff": (
                round(float(self.calibrated_cutoff), 6)
                if self.calibrated_cutoff is not None
                else None
            ),
            "target_precision": round(float(self.target_precision), 4),
            "achieved_precision": round(float(self.achieved_precision), 4),
            "accepted_count": int(self.accepted_count),
            "total_eligible": int(self.total_eligible),
            "coverage": round(float(self.coverage), 4),
            "min_accepted_required": int(self.min_accepted_required),
            "qualified": bool(self.qualified),
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# Lightweight image helpers (lean-install safe)
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return _coerce_utc_now_iso(timespec="seconds")


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise VLMKeypointDraftCancelledError("VLM keypoint drafting cancelled by user.")
