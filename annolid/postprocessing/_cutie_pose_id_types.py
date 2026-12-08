"""Dataclasses and constants for Cutie mask-guided pose ID correction and audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from annolid.annotation.pose_interop.model import PosePoint
from annolid.postprocessing._identity_common import normalize_frame_bounds

AUDIT_ACTION_CHOICES: Tuple[str, ...] = (
    "approve",
    "revert",
    "swap",
    "override",
    "rescue_chimera",
    "skip",
)

_MAX_RLE_PIXELS = 100_000_000

_CUTIE_RECOVERY_NOTE_TOKENS: Tuple[str, ...] = (
    "recovered",
    "filled_from_previous",
    "fallback_previous_mask",
    "repaired_bad_shape",
    "frame_sized_artifact",
    "recovery_backoff",
)

_TRAILING_INT_RE = re.compile(r"(\d+)$")

_ISSUE_SEVERITY: Dict[str, str] = {
    "cutie_mask_swap_suspect": "error",
    "chimera_pose": "error",
    "chimera_rescue_collision": "warning",
    "ambiguous_mask_overlap": "warning",
    "low_assignment_margin": "warning",
    "low_containment": "warning",
    "cutie_mask_recovery": "warning",
    "cutie_mask_area_jump": "warning",
    "duplicate_cutie_mask": "warning",
    "pose_unmatched": "warning",
    "mask_missing_pose": "warning",
    "rapid_id_flicker": "warning",
    "auto_id_switch": "info",
}

_ISSUE_PRIORITY: Dict[str, int] = {
    "cutie_mask_swap_suspect": 100,
    "chimera_pose": 95,
    "chimera_rescue_collision": 92,
    "ambiguous_mask_overlap": 85,
    "low_assignment_margin": 80,
    "rapid_id_flicker": 75,
    "cutie_mask_recovery": 70,
    "duplicate_cutie_mask": 68,
    "pose_unmatched": 65,
    "low_containment": 60,
    "cutie_mask_area_jump": 55,
    "mask_missing_pose": 45,
    "auto_id_switch": 10,
}

_RECOMMENDED_ACTION_BY_ISSUE: Dict[str, str] = {
    "cutie_mask_swap_suspect": "verify_cutie_mask_or_swap_forward",
    "chimera_pose": "inspect_chimera_keypoints",
    "chimera_rescue_collision": "inspect_chimera_keypoints",
    "ambiguous_mask_overlap": "verify_overlap_or_swap",
    "low_assignment_margin": "verify_overlap_or_swap",
    "rapid_id_flicker": "approve_stabilized_or_override",
    "cutie_mask_recovery": "verify_cutie_mask_or_revert",
    "duplicate_cutie_mask": "verify_cutie_mask_or_revert",
    "pose_unmatched": "inspect_unmatched_pose",
    "low_containment": "inspect_pose_alignment",
    "cutie_mask_area_jump": "verify_cutie_mask_or_revert",
    "mask_missing_pose": "check_missing_pose",
    "auto_id_switch": "spot_check_switch_boundary",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CutiePoseIDConfig:
    """Configuration for Cutie mask-guided pose ID auto-correction & audit triage."""

    min_containment_fraction: float = 0.50
    min_assignment_margin: float = 0.25
    max_boundary_distance_px: float = 40.0
    mask_overlap_iou_threshold: float = 0.20
    chimera_foreign_fraction: float = 0.25
    chimera_min_foreign_keypoints: int = 2
    auto_rescue_chimeras: bool = False
    stabilize_flicker: bool = True
    flicker_max_frames: int = 2
    check_cutie_mask_health: bool = True
    max_mask_area_ratio: float = 2.5
    swap_occlusion_max_gap_frames: int = 12
    exclude_occluded_keypoints: bool = True
    span_merge_gap_frames: int = 3
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    keypoint_naming_style: str = "preserve"  # "preserve" | "prefixed" | "plain"
    preserve_original_id_metadata: bool = True
    min_switch_bout_frames: int = 1
    flag_missing_pose_for_mask: bool = False

    def validated(self) -> "CutiePoseIDConfig":
        naming = str(self.keypoint_naming_style or "preserve").strip().lower()
        if naming not in {"preserve", "prefixed", "plain"}:
            raise ValueError(
                f"Unsupported keypoint_naming_style {self.keypoint_naming_style!r}. "
                "Choose one of: preserve, prefixed, plain."
            )
        start_norm, end_norm = normalize_frame_bounds(self.start_frame, self.end_frame)
        return CutiePoseIDConfig(
            min_containment_fraction=max(
                0.0, min(1.0, float(self.min_containment_fraction))
            ),
            min_assignment_margin=max(0.0, min(1.0, float(self.min_assignment_margin))),
            max_boundary_distance_px=max(0.0, float(self.max_boundary_distance_px)),
            mask_overlap_iou_threshold=max(
                0.01, min(1.0, float(self.mask_overlap_iou_threshold))
            ),
            chimera_foreign_fraction=max(
                0.05, min(1.0, float(self.chimera_foreign_fraction))
            ),
            chimera_min_foreign_keypoints=max(
                1, int(self.chimera_min_foreign_keypoints)
            ),
            auto_rescue_chimeras=bool(self.auto_rescue_chimeras),
            stabilize_flicker=bool(self.stabilize_flicker),
            flicker_max_frames=max(0, int(self.flicker_max_frames)),
            check_cutie_mask_health=bool(self.check_cutie_mask_health),
            max_mask_area_ratio=max(1.2, float(self.max_mask_area_ratio)),
            swap_occlusion_max_gap_frames=max(
                1, int(self.swap_occlusion_max_gap_frames)
            ),
            exclude_occluded_keypoints=bool(self.exclude_occluded_keypoints),
            span_merge_gap_frames=max(0, int(self.span_merge_gap_frames)),
            start_frame=start_norm,
            end_frame=end_norm,
            keypoint_naming_style=naming,
            preserve_original_id_metadata=bool(self.preserve_original_id_metadata),
            min_switch_bout_frames=max(1, int(self.min_switch_bout_frames)),
            flag_missing_pose_for_mask=bool(self.flag_missing_pose_for_mask),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_containment_fraction": float(self.min_containment_fraction),
            "min_assignment_margin": float(self.min_assignment_margin),
            "max_boundary_distance_px": float(self.max_boundary_distance_px),
            "mask_overlap_iou_threshold": float(self.mask_overlap_iou_threshold),
            "chimera_foreign_fraction": float(self.chimera_foreign_fraction),
            "chimera_min_foreign_keypoints": int(self.chimera_min_foreign_keypoints),
            "auto_rescue_chimeras": bool(self.auto_rescue_chimeras),
            "stabilize_flicker": bool(self.stabilize_flicker),
            "flicker_max_frames": int(self.flicker_max_frames),
            "check_cutie_mask_health": bool(self.check_cutie_mask_health),
            "max_mask_area_ratio": float(self.max_mask_area_ratio),
            "swap_occlusion_max_gap_frames": int(self.swap_occlusion_max_gap_frames),
            "exclude_occluded_keypoints": bool(self.exclude_occluded_keypoints),
            "span_merge_gap_frames": int(self.span_merge_gap_frames),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "keypoint_naming_style": self.keypoint_naming_style,
            "preserve_original_id_metadata": bool(self.preserve_original_id_metadata),
            "min_switch_bout_frames": int(self.min_switch_bout_frames),
            "flag_missing_pose_for_mask": bool(self.flag_missing_pose_for_mask),
        }


@dataclass
class MaskInstanceGeometry:
    """Normalized Cutie tracked whole-animal mask geometry on one frame."""

    mask_id: str
    group_id: Optional[int]
    track_id: Optional[str]
    polygon: Tuple[Tuple[float, float], ...]
    bbox: Tuple[float, float, float, float]
    centroid: Tuple[float, float]
    area: float
    shape_type: str = "polygon"
    circle_radius: Optional[float] = None
    has_recovery_note: bool = False
    recovery_note: str = ""
    annotation_source: str = ""
    mask_bitmap: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    mask_origin: Tuple[int, int] = (0, 0)
    boundary_xy: Optional[Tuple[np.ndarray, np.ndarray]] = field(
        default=None, repr=False, compare=False
    )

    @property
    def diagonal(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(math.hypot(max(0.0, x2 - x1), max(0.0, y2 - y1)))


@dataclass
class PoseAssignmentDetail:
    """Per-pose assignment & confidence breakdown on a single frame."""

    pose_index: int
    observed_pose_id: str
    observed_group_id: Optional[int]
    assigned_mask_id: Optional[str]
    assigned_group_id: Optional[int]
    changed: bool
    affinity_score: float
    containment_fraction: float
    exclusive_containment_fraction: float
    margin: float
    mean_boundary_distance_px: float
    runner_up_mask_id: Optional[str] = None
    runner_up_score: float = 0.0
    valid_keypoint_count: int = 0
    inside_keypoint_count: int = 0
    foreign_keypoints: Dict[str, str] = field(default_factory=dict)
    keypoint_reassignments: Dict[str, str] = field(default_factory=dict)
    valid_keypoints: Tuple[str, ...] = ()
    issues: Tuple[str, ...] = ()
    decision_source: str = "cutie_mask"  # "cutie_mask" | "cutie_chimera_rescue" | "flicker_stabilized" | "human_approve" | "human_revert" | "human_swap" | "human_override" | "human_rescue_chimera"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pose_index": int(self.pose_index),
            "observed_pose_id": self.observed_pose_id,
            "observed_group_id": self.observed_group_id,
            "assigned_mask_id": self.assigned_mask_id,
            "assigned_group_id": self.assigned_group_id,
            "changed": bool(self.changed),
            "affinity_score": round(float(self.affinity_score), 4),
            "containment_fraction": round(float(self.containment_fraction), 4),
            "exclusive_containment_fraction": round(
                float(self.exclusive_containment_fraction), 4
            ),
            "margin": round(float(self.margin), 4),
            "mean_boundary_distance_px": round(
                float(self.mean_boundary_distance_px), 3
            ),
            "runner_up_mask_id": self.runner_up_mask_id,
            "runner_up_score": round(float(self.runner_up_score), 4),
            "valid_keypoint_count": int(self.valid_keypoint_count),
            "inside_keypoint_count": int(self.inside_keypoint_count),
            "foreign_keypoints": dict(self.foreign_keypoints),
            "keypoint_reassignments": dict(self.keypoint_reassignments),
            "issues": list(self.issues),
            "decision_source": self.decision_source,
        }


@dataclass
class FrameCorrectionRecord:
    """Frame-level alignment result, tier classification, and diagnostic issues."""

    frame_number: int
    tier: str  # "auto_verified" | "auto_corrected" | "needs_review" | "no_mask_frame" | "no_pose_frame"
    mask_ids: Tuple[str, ...]
    assignments: Tuple[PoseAssignmentDetail, ...]
    unmatched_mask_ids: Tuple[str, ...] = ()
    issues: Tuple[str, ...] = ()
    min_margin: float = 1.0
    min_containment: float = 1.0
    mapping: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_number": int(self.frame_number),
            "tier": self.tier,
            "mask_ids": list(self.mask_ids),
            "unmatched_mask_ids": list(self.unmatched_mask_ids),
            "issues": list(self.issues),
            "min_margin": round(float(self.min_margin), 4),
            "min_containment": round(float(self.min_containment), 4),
            "mapping": dict(self.mapping),
            "assignments": [a.to_dict() for a in self.assignments],
        }


@dataclass
class AuditSpan:
    """Contiguous frame window compressed into a single auditable human decision."""

    span_id: str
    rank: int
    frame_start: int
    frame_end: int
    key_frame: int
    frame_count: int
    kind: str  # "needs_review" | "auto_corrected_switch"
    severity: str  # "error" | "warning" | "info"
    risk_score: float
    primary_issue: str
    issue_codes: Tuple[str, ...]
    affected_mask_ids: Tuple[str, ...]
    observed_pose_ids: Tuple[str, ...]
    proposed_mapping: Dict[str, str]
    min_margin: float
    min_containment: float
    recommended_action: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "rank": int(self.rank),
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "key_frame": int(self.key_frame),
            "frame_count": int(self.frame_count),
            "kind": self.kind,
            "severity": self.severity,
            "risk_score": round(float(self.risk_score), 3),
            "primary_issue": self.primary_issue,
            "issue_codes": list(self.issue_codes),
            "affected_mask_ids": list(self.affected_mask_ids),
            "observed_pose_ids": list(self.observed_pose_ids),
            "proposed_mapping": dict(self.proposed_mapping),
            "min_margin": round(float(self.min_margin), 4),
            "min_containment": round(float(self.min_containment), 4),
            "recommended_action": self.recommended_action,
            "summary": self.summary,
        }


@dataclass
class AuditDecision:
    """Human audit decision recorded for one ``AuditSpan`` (resumable & reproducible)."""

    span_id: str
    frame_start: int
    frame_end: int
    action: (
        str  # "approve" | "revert" | "swap" | "override" | "rescue_chimera" | "skip"
    )
    swap_pair: Optional[Tuple[str, str]] = None
    override_mapping: Dict[str, str] = field(default_factory=dict)
    propagate_forward: bool = False
    note: str = ""
    decided_at_utc: str = ""

    def validated(self) -> "AuditDecision":
        act = str(self.action or "").strip().lower()
        if act not in AUDIT_ACTION_CHOICES:
            raise ValueError(
                f"Unsupported audit decision action {self.action!r}. "
                f"Choose one of: {', '.join(AUDIT_ACTION_CHOICES)}."
            )
        f_start = int(self.frame_start)
        f_end = int(self.frame_end)
        if f_end < f_start:
            f_start, f_end = f_end, f_start
        pair: Optional[Tuple[str, str]] = None
        if act == "swap":
            if (
                not self.swap_pair
                or len(self.swap_pair) != 2
                or not str(self.swap_pair[0]).strip()
                or not str(self.swap_pair[1]).strip()
                or str(self.swap_pair[0]).strip() == str(self.swap_pair[1]).strip()
            ):
                raise ValueError(
                    "AuditDecision with action='swap' requires two distinct swap_pair IDs."
                )
            pair = (str(self.swap_pair[0]).strip(), str(self.swap_pair[1]).strip())
        clean_override = {
            str(k).strip(): str(v).strip()
            for k, v in (self.override_mapping or {}).items()
            if str(k).strip() and str(v).strip()
        }
        return AuditDecision(
            span_id=str(self.span_id or f"span_f{f_start}_{f_end}").strip(),
            frame_start=f_start,
            frame_end=f_end,
            action=act,
            swap_pair=pair,
            override_mapping=clean_override,
            propagate_forward=bool(self.propagate_forward),
            note=str(self.note or "").strip(),
            decided_at_utc=str(self.decided_at_utc or _utc_now_iso()),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "frame_start": int(self.frame_start),
            "frame_end": int(self.frame_end),
            "action": self.action,
            "swap_pair": list(self.swap_pair) if self.swap_pair is not None else None,
            "override_mapping": dict(self.override_mapping),
            "propagate_forward": bool(self.propagate_forward),
            "note": self.note,
            "decided_at_utc": self.decided_at_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AuditDecision":
        raw_pair = payload.get("swap_pair")
        pair: Optional[Tuple[str, str]] = None
        if isinstance(raw_pair, (list, tuple)) and len(raw_pair) == 2:
            pair = (str(raw_pair[0]).strip(), str(raw_pair[1]).strip())
        raw_override = payload.get("override_mapping") or {}
        override_map = (
            {str(k): str(v) for k, v in raw_override.items()}
            if isinstance(raw_override, Mapping)
            else {}
        )
        return cls(
            span_id=str(payload.get("span_id") or "").strip(),
            frame_start=int(payload.get("frame_start", 0)),
            frame_end=int(payload.get("frame_end", payload.get("frame_start", 0))),
            action=str(payload.get("action") or "approve").strip().lower(),
            swap_pair=pair,
            override_mapping=override_map,
            propagate_forward=bool(payload.get("propagate_forward", False)),
            note=str(payload.get("note") or ""),
            decided_at_utc=str(payload.get("decided_at_utc") or ""),
        ).validated()


@dataclass
class CutiePoseIDCorrectionResult:
    """Complete summary, audit queue, and framewise trace of Cutie mask-to-pose ID correction."""

    mask_source: str
    pose_source: str
    output_path: Optional[str]
    dry_run: bool
    co_located: bool
    config: CutiePoseIDConfig
    total_frames_scanned: int
    frames_with_masks: int
    frames_with_poses: int
    frames_aligned: int
    auto_verified_frames: int
    auto_corrected_frames: int
    needs_review_frames: int
    auto_handled_pct: float
    review_burden_pct: float
    audit_decisions_needed: int
    review_compression_ratio: float
    pose_instances_scanned: int
    pose_instances_reassigned: int
    id_switch_bouts_corrected: int
    chimera_instances_flagged: int
    issue_counts: Dict[str, int]
    canonical_mask_ids: Tuple[str, ...]
    audit_spans: Tuple[AuditSpan, ...]
    frame_records: Tuple[FrameCorrectionRecord, ...]
    decisions_applied: Tuple[AuditDecision, ...] = ()
    updated_files: int = 0
    updated_shapes: int = 0
    report_path: Optional[str] = None
    warnings: Tuple[str, ...] = ()
    chimera_keypoints_rescued: int = 0

    @property
    def needs_review_spans(self) -> Tuple[AuditSpan, ...]:
        return tuple(s for s in self.audit_spans if s.kind == "needs_review")

    @property
    def switch_bout_spans(self) -> Tuple[AuditSpan, ...]:
        return tuple(s for s in self.audit_spans if s.kind == "auto_corrected_switch")

    def to_dict(self, *, include_frame_records: bool = False) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema": "cutie_pose_id_audit/v1",
            "mask_source": self.mask_source,
            "pose_source": self.pose_source,
            "output_path": self.output_path,
            "dry_run": bool(self.dry_run),
            "co_located": bool(self.co_located),
            "config": self.config.to_dict(),
            "total_frames_scanned": int(self.total_frames_scanned),
            "frames_with_masks": int(self.frames_with_masks),
            "frames_with_poses": int(self.frames_with_poses),
            "frames_aligned": int(self.frames_aligned),
            "auto_verified_frames": int(self.auto_verified_frames),
            "auto_corrected_frames": int(self.auto_corrected_frames),
            "needs_review_frames": int(self.needs_review_frames),
            "auto_handled_pct": round(float(self.auto_handled_pct), 4),
            "review_burden_pct": round(float(self.review_burden_pct), 4),
            "audit_decisions_needed": int(self.audit_decisions_needed),
            "review_compression_ratio": round(float(self.review_compression_ratio), 2),
            "pose_instances_scanned": int(self.pose_instances_scanned),
            "pose_instances_reassigned": int(self.pose_instances_reassigned),
            "id_switch_bouts_corrected": int(self.id_switch_bouts_corrected),
            "chimera_instances_flagged": int(self.chimera_instances_flagged),
            "chimera_keypoints_rescued": int(self.chimera_keypoints_rescued),
            "issue_counts": {k: int(v) for k, v in sorted(self.issue_counts.items())},
            "canonical_mask_ids": list(self.canonical_mask_ids),
            "updated_files": int(self.updated_files),
            "updated_shapes": int(self.updated_shapes),
            "report_path": self.report_path,
            "warnings": list(self.warnings),
            "decisions_applied": [d.to_dict() for d in self.decisions_applied],
            "audit_spans": [s.to_dict() for s in self.audit_spans],
        }
        if include_frame_records:
            payload["frame_records"] = [fr.to_dict() for fr in self.frame_records]
        return payload


@dataclass
class FrameOverlayPreview:
    """Lightweight geometry snapshot of one frame for Before/After GUI inspection."""

    frame_number: int
    image_size: Tuple[float, float]
    masks: Tuple[Tuple[str, Tuple[Tuple[float, float], ...]], ...]
    original_poses: Tuple[
        Tuple[str, Dict[str, Tuple[float, float]], Tuple[Tuple[str, str], ...]], ...
    ]
    corrected_poses: Tuple[
        Tuple[str, Dict[str, Tuple[float, float]], Tuple[Tuple[str, str], ...]], ...
    ]
    foreign_keypoints: Tuple[
        Tuple[float, float, str, str], ...
    ]  # (x, y, kp, foreign_mask_id)
    issues: Tuple[str, ...]
    edges: Tuple[Tuple[str, str], ...] = ()
    corrected_foreign_keypoints: Tuple[Tuple[float, float, str, str], ...] = ()
    rescued_keypoints: Tuple[
        Tuple[float, float, str, str, str], ...
    ] = ()  # (x, y, kp, from_id, to_id)


@dataclass
class _PoseRecord:
    """One pose instance on a single frame (with optional LabelMe shape indices)."""

    pose_index: int
    observed_pose_id: str
    observed_group_id: Optional[int]
    keypoints: Dict[str, PosePoint]
    shape_indices: List[int] = field(default_factory=list)
    shape_keypoint_names: Dict[int, str] = field(default_factory=dict)
    is_predicted: bool = False
    score: Optional[float] = None


@dataclass
class _PairMetrics:
    affinity: float
    containment: float
    exclusive_containment: float
    proximity: float
    centroid_score: float
    mean_boundary_dist: float
    min_boundary_dist: float
    inside_count: int
    valid_count: int
    allowed: bool
