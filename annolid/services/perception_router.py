"""Task-adaptive and uncertainty-gated Dual-System Perception Router for Annolid Agents.

Operationalizes the central question: *When should an animal-behavior workflow estimate
sparse 2D keypoints at all, versus using chirality-free body-part regions, direct
pose-free multimodal VLM frame-grid labeling, or an uncertainty-gated Dual-System
cascade (System-1 fast local geometry + System-2 telemetry-grounded multimodal agent)?*

This module is framework-agnostic and avoids eager ML/CV/Qt imports so lean
``annolid[gui]`` installations and frozen desktop bundles stay unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PARADIGM_SPARSE_KEYPOINTS = "sparse_keypoints_zero_shot_bootstrap"
PARADIGM_BODY_PART_REGIONS = "body_part_regions_vos"
PARADIGM_POSE_FREE_VLM = "pose_free_vlm_frame_grid"
PARADIGM_DUAL_SYSTEM_HYBRID = "dual_system_hybrid_cascade"


@dataclass(frozen=True)
class PerceptionTaskSpec:
    """Declarative specification of a behavioral neuroscience perception task."""

    task_goal: str = (
        "ethogram"  # "kinematics" | "social_contact" | "ethogram" | "hybrid"
    )
    requires_metric_kinematics: bool = False
    requires_environmental_context: bool = False
    num_animals: int = 1
    occlusion_or_huddle_risk: str = "low"  # "low" | "medium" | "high"
    has_cranial_implant_or_tether: bool = False
    recording_minutes: float = 10.0
    manual_label_budget: int = 0
    target_fps: float = 30.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_goal": self.task_goal,
            "requires_metric_kinematics": bool(self.requires_metric_kinematics),
            "requires_environmental_context": bool(self.requires_environmental_context),
            "num_animals": int(self.num_animals),
            "occlusion_or_huddle_risk": self.occlusion_or_huddle_risk,
            "has_cranial_implant_or_tether": bool(self.has_cranial_implant_or_tether),
            "recording_minutes": float(self.recording_minutes),
            "manual_label_budget": int(self.manual_label_budget),
            "target_fps": float(self.target_fps),
        }


@dataclass(frozen=True)
class PerceptionRoutingPlan:
    """Actionable representation and backend plan returned by the router."""

    paradigm: str
    should_estimate_keypoints: bool
    system1_backend: str
    system2_backend: Optional[str]
    recommended_vlm_escalation_budget: float
    rationale: Tuple[str, ...]
    annolid_steps: Tuple[str, ...]
    expected_bottlenecks_avoided: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paradigm": self.paradigm,
            "should_estimate_keypoints": bool(self.should_estimate_keypoints),
            "system1_backend": self.system1_backend,
            "system2_backend": self.system2_backend,
            "recommended_vlm_escalation_budget": round(
                float(self.recommended_vlm_escalation_budget), 3
            ),
            "rationale": list(self.rationale),
            "annolid_steps": list(self.annolid_steps),
            "expected_bottlenecks_avoided": list(self.expected_bottlenecks_avoided),
        }


def recommend_perception_representation(
    spec: PerceptionTaskSpec,
) -> PerceptionRoutingPlan:
    """Select the lightest sufficient representation paradigm for a behavior study.

    Implements the 4-quadrant Representation-Task Phase Diagram:
    1. Pure semantic / environmental-context ethograms on short-to-medium clips
       without continuous metric kinematics -> **Skip pose estimation entirely**
       (``pose_free_vlm_frame_grid``).
    2. Continuous high-FPS metric kinematics / neural regression with low-to-medium
       occlusion -> **Zero-shot VLM Multi-Scale Keypoint Draft + FastPose-SuperMouse**
       (``sparse_keypoints_zero_shot_bootstrap``).
    3. Multi-animal huddles, severe occlusions, or cranial-implant identity/contact
       tracking without open-ended environmental semantics -> **Chirality-free
       Body-Part Segmentation + Cutie VOS** (``body_part_regions_vos``).
    4. Joint continuous kinematics + environmental/semantic ethograms OR long
       recordings (>15 min) needing semantic behavior labeling -> **Dual-System
       Uncertainty-Gated Cascade** (``dual_system_hybrid_cascade``).
    """
    occ = str(spec.occlusion_or_huddle_risk or "low").strip().lower()
    goal = str(spec.task_goal or "ethogram").strip().lower()
    multi = int(spec.num_animals) >= 2
    long_rec = float(spec.recording_minutes) > 15.0
    needs_kin = bool(spec.requires_metric_kinematics) or goal == "kinematics"
    needs_ctx = bool(spec.requires_environmental_context) or goal in {
        "ethogram",
        "hybrid",
    }

    # Quadrant 1: Pure semantic / environmental context on short clips -> SKIP POSE!
    if needs_ctx and not needs_kin and not long_rec and occ != "high":
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_POSE_FREE_VLM,
            should_estimate_keypoints=False,
            system1_backend="none (pose-free chronological frame grids)",
            system2_backend="behavior_vlm_labeling (3x3 frame grids + thinking_tokens audit)",
            recommended_vlm_escalation_budget=1.0,
            rationale=(
                "Task requires semantic/environmental context (e.g., wall bracing, grooming, "
                "object contact) without continuous high-FPS joint kinematics.",
                "Compressing frames into sparse 2D keypoints discards arena context and introduces "
                "foreshortening degeneracy during rearing or curling.",
            ),
            annolid_steps=(
                "Run `gui_label_behavior_segments` on 1.0 s 3x3 chronological frame grids.",
                "Rank uncertain segments via verbalized confidence + `thinking_tokens` side-channel.",
                "Export BORIS-compatible timestamps and audit inter-rater reliability.",
            ),
            expected_bottlenecks_avoided=(
                "keypoint_coordinate_bottleneck",
                "manual_pose_annotation_overhead",
                "foreshortening_degeneracy",
            ),
        )

    # Quadrant 2: High-FPS kinematics + low/moderate occlusion without semantic context
    if (
        needs_kin
        and not needs_ctx
        and (not multi or occ == "low")
        and not spec.has_cranial_implant_or_tether
    ):
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_SPARSE_KEYPOINTS,
            should_estimate_keypoints=True,
            system1_backend="FastPose-SuperMouse (80+ FPS ONNX/MPS)",
            system2_backend="VLMKeypointDraft (mask-free multi-scale bootstrap on 20 frames)",
            recommended_vlm_escalation_budget=0.05,
            rationale=(
                "Task requires continuous high-FPS metric landmark trajectories (e.g., velocity, "
                "gait, heading, neural regression) in a clean low-occlusion regime.",
                "Zero-shot mask-free multi-scale VLM drafting on 20 frames + SuperMouse transfer "
                "recovers 98-100% of human-supervised downstream accuracy without manual labeling.",
            ),
            annolid_steps=(
                "Sample 20 diverse frames and run `vlm_keypoint_draft` with `multiscale_fusion=True`.",
                "Optionally review only the top 20% composite-uncertainty keypoints.",
                "Fine-tune Annolid FastPose-SuperMouse and deploy at 80+ FPS across the full cohort.",
            ),
            expected_bottlenecks_avoided=(
                "dense_vlm_runtime_cost",
                "manual_200_frame_click_labor",
            ),
        )

    # Quadrant 3: Dense contact / multi-animal occlusion / cranial implant geometry
    if (
        (multi and occ == "high") or spec.has_cranial_implant_or_tether
    ) and not needs_ctx:
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_BODY_PART_REGIONS,
            should_estimate_keypoints=False,
            system1_backend="Cutie-BodyPartSeg v2 (581 KB) + Cutie-Pose ID Guard",
            system2_backend="VLMKeypointDraft (optional weak keypoint-to-part adaptation)",
            recommended_vlm_escalation_budget=0.10,
            rationale=(
                "High social occlusion or cranial headstage/tether hardware causes chirality swaps "
                "and identity chimeras in pure keypoint detectors.",
                "Chirality-free body-part segmentation resolves left/right analytically from the "
                "spine vector and measures direct surface contact without brittle distance thresholds.",
            ),
            annolid_steps=(
                "Track instance and anatomical part masks (`head`, `snout`, `ear`, `torso`, `tail`) with Cutie-BodyPartSeg v2.",
                "Compute part-to-part contact ethograms and analytically lifted keypoints where needed.",
                "Apply Cutie-Pose ID Guard to prevent resident/intruder identity swaps during huddles.",
            ),
            expected_bottlenecks_avoided=(
                "chirality_entanglement",
                "resident_intruder_id_swaps",
                "headstage_local_texture_overfitting",
            ),
        )

    # Quadrant 4: Joint kinematics + semantic ethogram OR long recordings -> Dual-System Cascade!
    esc_budget = 0.25 if long_rec else 0.40
    sys1 = (
        "FastPose-SuperMouse + Cutie-BodyPartSeg v2 + Cutie ID Guard"
        if (multi or spec.has_cranial_implant_or_tether)
        else "FastPose-SuperMouse / Mask Kinematics (System 1, >80 FPS)"
    )
    return PerceptionRoutingPlan(
        paradigm=PARADIGM_DUAL_SYSTEM_HYBRID,
        should_estimate_keypoints=True,
        system1_backend=sys1,
        system2_backend="Telemetry-Grounded VLM Agent (System 2, escalated on uncertain windows only)",
        recommended_vlm_escalation_budget=esc_budget,
        rationale=(
            "Task spans both continuous high-FPS tracking/kinematics and semantic or context-dependent "
            "behavioral states (or long recordings where dense VLM inference is cost-prohibitive).",
            "System 1 handles high-confidence kinematic windows at zero API cost (>80 FPS), while "
            "uncertainty-gated escalation routes only foreshortened, occluded, or ambiguous windows "
            "to a telemetry-grounded multimodal VLM agent.",
        ),
        annolid_steps=(
            "Bootstrap System 1 via 20-frame mask-free multi-scale VLM drafting + FastPose-SuperMouse (+ Cutie masks for multi-animal ID stability).",
            "Extract per-segment System-1 kinematics, foreshortening ratios, and mask/part contact telemetry.",
            "Call `route_segments_dual_system` to escalate only ambiguous/context-sensitive windows to System-2 telemetry-grounded VLM labeling.",
            "Audit System-2 calls using composite uncertainty (`confidence + disagreement + thinking_tokens`).",
        ),
        expected_bottlenecks_avoided=(
            "keypoint_coordinate_bottleneck",
            "dense_vlm_runtime_cost",
            "resident_intruder_id_swaps",
            "overconfident_single_modal_errors",
        ),
    )


@dataclass(frozen=True)
class SegmentTelemetry:
    """Compact System-1 physical/geometric summary for one video segment."""

    segment_id: str
    start_frame: int
    end_frame: int
    system1_label: str = "unknown"
    system1_confidence: float = 0.5
    mean_speed_px: float = 0.0
    mean_body_length_px: Optional[float] = None
    median_body_length_ref_px: Optional[float] = None
    mean_aspect_ratio: Optional[float] = None
    mean_motion_delta: float = 0.0
    min_inter_animal_dist_px: Optional[float] = None
    nose_to_nose_dist_px: Optional[float] = None
    res_nose_to_int_tail_px: Optional[float] = None
    int_nose_to_res_tail_px: Optional[float] = None
    mask_overlap_ratio: float = 0.0
    id_swap_risk: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def foreshortening_ratio(self) -> Optional[float]:
        if (
            self.mean_body_length_px is not None
            and self.median_body_length_ref_px is not None
            and self.median_body_length_ref_px > 1.0
        ):
            return float(self.mean_body_length_px) / float(
                self.median_body_length_ref_px
            )
        return None


@dataclass(frozen=True)
class SegmentRoutingDecision:
    """Per-segment Dual-System routing decision."""

    segment_id: str
    route: str  # "system1_fast" | "system2_vlm"
    escalation_score: float
    reasons: Tuple[str, ...]
    system1_label: str
    system1_confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "route": self.route,
            "escalation_score": round(float(self.escalation_score), 4),
            "reasons": list(self.reasons),
            "system1_label": self.system1_label,
            "system1_confidence": round(float(self.system1_confidence), 4),
        }


def route_segments_dual_system(
    segments: Sequence[SegmentTelemetry],
    *,
    confidence_threshold: float = 0.78,
    foreshortening_threshold: float = 0.72,
    contact_dist_threshold_px: float = 95.0,
    mask_overlap_threshold: float = 0.03,
    context_sensitive_labels: Sequence[str] = (
        "supported_rearing",
        "unsupported_rearing",
        "grooming",
        "mount",
        "mounting",
        "attack",
        "chase_attack",
        "huddle",
    ),
    max_vlm_fraction: Optional[float] = None,
) -> Tuple[List[SegmentRoutingDecision], Dict[str, Any]]:
    """Route video segments between fast System-1 perception and System-2 VLM agent.

    Computes a transparent escalation score per segment from:
    - System-1 classifier uncertainty (``1 - system1_confidence``)
    - Body foreshortening (``L / L_ref < foreshortening_threshold`` -> rearing/curling!)
    - Close social contact / mask overlap (``min_inter_animal_dist`` or ``mask_overlap_ratio``)
    - Identity-swap risk (``id_swap_risk``)
    - Context-sensitive predicted label (e.g., rearing/grooming/mounting where environmental
      context outside keypoints is decisive)

    When ``max_vlm_fraction`` is set (e.g. ``0.40``), escalates at most that fraction of
    segments ranked by highest ``escalation_score``; otherwise escalates all flagged segments.
    """
    if not segments:
        return [], {
            "total_segments": 0,
            "system1_count": 0,
            "system2_count": 0,
            "vlm_calls_saved_pct": 0.0,
        }

    ctx_labels = {str(lbl).strip().lower() for lbl in context_sensitive_labels}
    scored: List[Tuple[SegmentTelemetry, float, List[str]]] = []

    for seg in segments:
        reasons: List[str] = []
        conf = max(0.0, min(1.0, float(seg.system1_confidence)))
        score = 1.0 - conf
        if conf < float(confidence_threshold):
            reasons.append("low_system1_confidence")
        f_ratio = seg.foreshortening_ratio
        if f_ratio is not None and f_ratio < float(foreshortening_threshold):
            reasons.append("foreshortened_posture")
            score += min(0.6, float(foreshortening_threshold) - f_ratio + 0.25)
        if (
            seg.min_inter_animal_dist_px is not None
            and math.isfinite(seg.min_inter_animal_dist_px)
            and float(seg.min_inter_animal_dist_px) < float(contact_dist_threshold_px)
        ):
            reasons.append("close_social_contact")
            score += 0.35
        if float(seg.mask_overlap_ratio) >= float(mask_overlap_threshold):
            reasons.append("mask_overlap_occlusion")
            score += 0.45
        if float(seg.id_swap_risk) > 0.20:
            reasons.append("identity_swap_risk")
            score += min(0.6, float(seg.id_swap_risk))
        if str(seg.system1_label or "").strip().lower() in ctx_labels:
            reasons.append("context_sensitive_behavior")
            score += 0.30
        scored.append((seg, score, reasons))

    escalate_ids: set[str] = set()
    if max_vlm_fraction is not None:
        frac = max(0.0, min(1.0, float(max_vlm_fraction)))
        k_max = int(round(frac * len(scored)))
        if k_max > 0:
            ordered = sorted(scored, key=lambda x: x[1], reverse=True)
            for seg, sc, rsn in ordered[:k_max]:
                if rsn or sc > (1.0 - float(confidence_threshold)):
                    escalate_ids.add(seg.segment_id)
    else:
        for seg, _sc, rsn in scored:
            if rsn:
                escalate_ids.add(seg.segment_id)

    decisions: List[SegmentRoutingDecision] = []
    for seg, sc, rsn in scored:
        route = "system2_vlm" if seg.segment_id in escalate_ids else "system1_fast"
        decisions.append(
            SegmentRoutingDecision(
                segment_id=seg.segment_id,
                route=route,
                escalation_score=sc,
                reasons=tuple(rsn),
                system1_label=seg.system1_label,
                system1_confidence=seg.system1_confidence,
            )
        )

    n_sys2 = sum(1 for d in decisions if d.route == "system2_vlm")
    n_sys1 = len(decisions) - n_sys2
    summary = {
        "total_segments": len(decisions),
        "system1_count": n_sys1,
        "system2_count": n_sys2,
        "vlm_escalation_pct": round(100.0 * n_sys2 / len(decisions), 2),
        "vlm_calls_saved_pct": round(100.0 * n_sys1 / len(decisions), 2),
    }
    return decisions, summary


def build_telemetry_grounded_behavior_prompt(
    *,
    allowed_labels: Sequence[str],
    behavior_definitions: Mapping[str, str],
    telemetry: SegmentTelemetry,
    scene_context: str = "",
    extra_instructions: str = "",
) -> str:
    """Build a System-2 VLM prompt grounded in System-1 Annolid physical telemetry."""
    lbl_list = ", ".join(f'"{lbl}"' for lbl in allowed_labels)
    def_lines = "\n".join(f"- {k}: {v}" for k, v in behavior_definitions.items())

    t_lines: List[str] = [
        f"- Segment frames: {telemetry.start_frame}..{telemetry.end_frame}",
        f"- Mean centroid/motion speed: {telemetry.mean_speed_px:.1f} px/frame (pixel delta={telemetry.mean_motion_delta:.1f})",
    ]
    if telemetry.mean_body_length_px is not None:
        fr = telemetry.foreshortening_ratio
        fr_txt = f" ({fr:.2f}x session median)" if fr is not None else ""
        t_lines.append(
            f"- Projected body length (nose-to-tail-base): {telemetry.mean_body_length_px:.1f} px{fr_txt}"
        )
    if telemetry.mean_aspect_ratio is not None:
        t_lines.append(
            f"- Mask/body elongation ratio (major/minor): {telemetry.mean_aspect_ratio:.2f}"
        )
    if telemetry.min_inter_animal_dist_px is not None:
        t_lines.append(
            f"- Minimum inter-animal centroid distance: {telemetry.min_inter_animal_dist_px:.1f} px"
        )
    if telemetry.nose_to_nose_dist_px is not None:
        t_lines.append(
            f"- Minimum nose-to-nose distance: {telemetry.nose_to_nose_dist_px:.1f} px"
        )
    if telemetry.res_nose_to_int_tail_px is not None:
        t_lines.append(
            f"- Min resident(black)-nose to intruder(white)-tail_base distance: {telemetry.res_nose_to_int_tail_px:.1f} px"
        )
    if telemetry.int_nose_to_res_tail_px is not None:
        t_lines.append(
            f"- Min intruder(white)-nose to resident(black)-tail_base distance: {telemetry.int_nose_to_res_tail_px:.1f} px"
        )
    if telemetry.mask_overlap_ratio > 0.0:
        t_lines.append(
            f"- Inter-animal mask overlap / contact ratio: {telemetry.mask_overlap_ratio:.3f}"
        )
    for k, v in telemetry.extra.items():
        t_lines.append(f"- {k}: {v}")

    parts = [
        "You are an expert computational ethologist analyzing an animal behavior video segment.",
    ]
    if scene_context:
        parts.append(f"Scene context: {scene_context}")
    parts.append(
        "Quantitative Annolid System-1 physical telemetry measured over this exact window "
        "(use together with visual inspection of the chronological frame grid; trust visual "
        "evidence if pixels contradict noisy geometry):\n" + "\n".join(t_lines)
    )
    parts.append(f"Allowed behavior labels: [{lbl_list}]\nDefinitions:\n{def_lines}")
    if extra_instructions:
        parts.append(extra_instructions)
    parts.append(
        'Reply ONLY with valid JSON: {"label": "<one allowed label>", '
        '"confidence": 0.85, "initiator": "<resident|intruder|mutual|single|none>", '
        '"evidence": "<concise 1-sentence visual+kinematic justification>"}'
    )
    return "\n\n".join(parts)


__all__ = [
    "PARADIGM_BODY_PART_REGIONS",
    "PARADIGM_DUAL_SYSTEM_HYBRID",
    "PARADIGM_POSE_FREE_VLM",
    "PARADIGM_SPARSE_KEYPOINTS",
    "PerceptionRoutingPlan",
    "PerceptionTaskSpec",
    "SegmentRoutingDecision",
    "SegmentTelemetry",
    "build_telemetry_grounded_behavior_prompt",
    "recommend_perception_representation",
    "route_segments_dual_system",
]
