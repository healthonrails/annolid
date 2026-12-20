"""Task-adaptive and uncertainty-gated Dual-System Perception Router for Annolid Agents.

Operationalizes the central question: *When should an animal-behavior workflow estimate
sparse 2D keypoints at all, versus using chirality-free body-part regions, direct
pose-free multimodal VLM frame-grid labeling, or an uncertainty-gated Dual-System
cascade (System-1 fast local geometry + System-2 recall-gated multimodal agent)?*

Canonical 4-Quadrant Representation-Task Phase Diagram (aligned across paper, figures,
router, and tests):
- ``Q1`` (``pose_free_vlm_frame_grid``): High extrinsic visual/apparatus context, low
  metric precision demand, short-to-moderate clip budget.
- ``Q2`` (``sparse_keypoints_zero_shot_bootstrap``): High metric precision / throughput
  demand, low extrinsic context, low-to-moderate occlusion without cranial hardware.
- ``Q3`` (``body_part_regions_vos``): High occlusion / multi-animal identity tracking
  or cranial headstage/tether hardware, low extrinsic scene-semantics demand.
- ``Q4`` (``dual_system_hybrid_cascade``): Joint high extrinsic context AND high
  throughput / kinematic precision / occlusion — runs local System-1 everywhere and
  escalates uncertain, foreshortened, close-contact, dropout, or context-sensitive
  segments to System-2 (with student distillation recommended on multi-hour cohorts).

This module is framework-agnostic and avoids eager ML/CV/Qt imports so lean
``annolid[gui]`` installations and frozen desktop bundles stay unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PARADIGM_POSE_FREE_VLM = "pose_free_vlm_frame_grid"
PARADIGM_SPARSE_KEYPOINTS = "sparse_keypoints_zero_shot_bootstrap"
PARADIGM_BODY_PART_REGIONS = "body_part_regions_vos"
PARADIGM_DUAL_SYSTEM_HYBRID = "dual_system_hybrid_cascade"

QUADRANT_Q1 = "Q1"
QUADRANT_Q2 = "Q2"
QUADRANT_Q3 = "Q3"
QUADRANT_Q4 = "Q4"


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
    coat_identical: bool = False
    recording_minutes: float = 10.0
    manual_label_budget: int = 0
    target_fps: float = 30.0
    window_seconds: float = 1.0
    requires_object_interaction: bool = False
    has_transparent_barrier: bool = False
    camera_view: str = "top"  # "top" | "side" | "front" | "bottom"

    @property
    def estimated_total_frames(self) -> int:
        return max(
            1,
            int(
                round(
                    max(0.1, float(self.recording_minutes))
                    * 60.0
                    * max(1.0, float(self.target_fps))
                )
            ),
        )

    @property
    def estimated_total_windows(self) -> int:
        return max(
            1,
            int(
                math.ceil(
                    max(0.1, float(self.recording_minutes))
                    * 60.0
                    / max(0.1, float(self.window_seconds))
                )
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_goal": self.task_goal,
            "requires_metric_kinematics": bool(self.requires_metric_kinematics),
            "requires_environmental_context": bool(self.requires_environmental_context),
            "num_animals": int(self.num_animals),
            "occlusion_or_huddle_risk": self.occlusion_or_huddle_risk,
            "has_cranial_implant_or_tether": bool(self.has_cranial_implant_or_tether),
            "coat_identical": bool(self.coat_identical),
            "recording_minutes": float(self.recording_minutes),
            "manual_label_budget": int(self.manual_label_budget),
            "target_fps": float(self.target_fps),
            "window_seconds": float(self.window_seconds),
            "requires_object_interaction": bool(self.requires_object_interaction),
            "has_transparent_barrier": bool(self.has_transparent_barrier),
            "camera_view": str(self.camera_view),
            "estimated_total_frames": self.estimated_total_frames,
            "estimated_total_windows": self.estimated_total_windows,
        }


@dataclass(frozen=True)
class PerceptionRoutingPlan:
    """Actionable representation and backend plan returned by the router."""

    paradigm: str
    quadrant: str
    should_estimate_keypoints: bool
    system1_backend: str
    system2_backend: Optional[str]
    recommended_vlm_escalation_budget: float
    estimated_vlm_calls: int
    distillation_recommended: bool
    rationale: Tuple[str, ...]
    annolid_steps: Tuple[str, ...]
    expected_bottlenecks_avoided: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paradigm": self.paradigm,
            "quadrant": self.quadrant,
            "should_estimate_keypoints": bool(self.should_estimate_keypoints),
            "system1_backend": self.system1_backend,
            "system2_backend": self.system2_backend,
            "recommended_vlm_escalation_budget": round(
                float(self.recommended_vlm_escalation_budget), 3
            ),
            "estimated_vlm_calls": int(self.estimated_vlm_calls),
            "distillation_recommended": bool(self.distillation_recommended),
            "rationale": list(self.rationale),
            "annolid_steps": list(self.annolid_steps),
            "expected_bottlenecks_avoided": list(self.expected_bottlenecks_avoided),
        }


def recommend_perception_representation(
    spec: PerceptionTaskSpec,
    *,
    max_dense_vlm_windows: int = 900,
    distillation_window_threshold: int = 1800,
) -> PerceptionRoutingPlan:
    """Select the lightest sufficient representation paradigm via cost & sufficiency analysis.

    Uses both information-sufficiency demands (extrinsic visual context ``Delta_ctx``,
    kinematic precision, and occlusion/identity risk ``Delta_est``) and compute
    economics (total frames ``FPS * T``, total decision windows ``N_win``, and
    ``manual_label_budget``) to route into the canonical four quadrants (Q1-Q4):

    - ``Q1`` (``pose_free_vlm_frame_grid``): High extrinsic context, no continuous
      high-FPS kinematic demand, and affordable dense window count
      (``N_win <= max_dense_vlm_windows``, default ``900`` windows = ``15 min`` at 1-s
      windows, and ``occ != "high"``).
    - ``Q2`` (``sparse_keypoints_zero_shot_bootstrap``): Intrinsic kinematics or
      low-occlusion contact without extrinsic context, no cranial hardware, non-identical
      coats (or single animal), and low occlusion risk.
    - ``Q3`` (``body_part_regions_vos``): High/moderate multi-animal occlusion,
      coat-identical multi-animal cohorts (``num_animals >= 2`` and ``coat_identical=True``),
      or cranial headstage/tether hardware without extrinsic scene-semantics demand.
    - ``Q4`` (``dual_system_hybrid_cascade``): Joint extrinsic context AND high
      throughput / kinematics / occlusion — flags ``distillation_recommended=True``
      when ``N_win >= distillation_window_threshold`` (default ``1800`` windows =
      ``30 min`` at 1-s windows) because adaptive reasoning VLMs exhibit the
      Call-Savings vs. Token-Savings Mirage.
    """
    occ = str(spec.occlusion_or_huddle_risk or "low").strip().lower()
    goal = str(spec.task_goal or "ethogram").strip().lower()
    multi = int(spec.num_animals) >= 2
    n_win = spec.estimated_total_windows
    n_frames = spec.estimated_total_frames
    label_budget = max(0, int(spec.manual_label_budget))
    high_throughput = n_win > int(max_dense_vlm_windows) or n_frames > 36000
    needs_distill = n_win >= int(distillation_window_threshold)
    needs_kin = bool(spec.requires_metric_kinematics) or goal == "kinematics"
    needs_ctx = (
        bool(spec.requires_environmental_context)
        or bool(spec.requires_object_interaction)
        or bool(spec.has_transparent_barrier)
        or goal in {"ethogram", "hybrid"}
    )
    needs_vos_identity = (
        multi and (occ in {"medium", "high"} or bool(spec.coat_identical))
    ) or bool(spec.has_cranial_implant_or_tether)

    # Q1: High extrinsic context, low kinematic/throughput demand -> SKIP POSE!
    if needs_ctx and not needs_kin and not high_throughput and occ != "high":
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_POSE_FREE_VLM,
            quadrant=QUADRANT_Q1,
            should_estimate_keypoints=False,
            system1_backend="none (pose-free chronological frame grids)",
            system2_backend="behavior_vlm_labeling (3x3 frame grids + thinking_tokens audit)",
            recommended_vlm_escalation_budget=1.0,
            estimated_vlm_calls=n_win,
            distillation_recommended=False,
            rationale=(
                f"Task requires extrinsic visual/apparatus context without high-FPS joint kinematics "
                f"(estimated {n_win} windows <= {max_dense_vlm_windows} dense-VLM threshold).",
                "Projecting pixels to sparse 2D keypoints incurs an irreversible Coordinate Bottleneck "
                "(Delta_ctx > 0) for wall contact, apparatus, or nesting cues.",
            ),
            annolid_steps=(
                "Run `gui_label_behavior_segments` on 1.0 s 3x3 chronological frame grids.",
                "Audit uncertain predictions via verbalized confidence + `thinking_tokens` side-channel.",
                "Export BORIS-compatible timestamps and inspect active-review top 20%.",
            ),
            expected_bottlenecks_avoided=(
                "keypoint_coordinate_bottleneck",
                "manual_pose_annotation_overhead",
                "foreshortening_degeneracy",
            ),
        )

    # Q2: Intrinsic kinematics or low-occlusion contact without extrinsic context or VOS-identity risk
    if not needs_ctx and not needs_vos_identity:
        bootstrap_frames = max(20, min(label_budget, 200)) if label_budget > 0 else 20
        sys2 = (
            f"Human-supervised FastPose training ({bootstrap_frames} labeled frames)"
            if label_budget >= 100
            else f"VLMKeypointDraft (mask-free multi-scale bootstrap on {bootstrap_frames} frames)"
        )
        vlm_calls = (
            0
            if label_budget >= 100
            else bootstrap_frames * max(1, int(spec.num_animals)) * 2
        )
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_SPARSE_KEYPOINTS,
            quadrant=QUADRANT_Q2,
            should_estimate_keypoints=True,
            system1_backend=f"FastPose-SuperMouse ({int(round(max(23.0, spec.target_fps)))}+ FPS CPU/MPS)",
            system2_backend=sys2,
            recommended_vlm_escalation_budget=0.0 if label_budget >= 100 else 0.05,
            estimated_vlm_calls=vlm_calls,
            distillation_recommended=False,
            rationale=(
                f"Task demands intrinsic kinematics/contact over {n_frames:,} frames without extrinsic "
                f"scene-semantics dependence (low occlusion, no cranial hardware).",
                (
                    f"Manual label budget ({label_budget} frames) is sufficient for direct supervised training."
                    if label_budget >= 100
                    else "One-time mask-free multi-scale VLM drafting on 20 frames + SuperMouse transfer "
                    "amortizes cost across arbitrary cohort lengths (<$1/hr at 100-hr scale)."
                ),
            ),
            annolid_steps=(
                (
                    f"Train Annolid FastPose-SuperMouse directly on {bootstrap_frames} labeled frames."
                    if label_budget >= 100
                    else "Sample 20 diverse frames and run `vlm_keypoint_draft` with `multiscale_fusion=True`."
                ),
                "Optionally review only the top 20% composite-uncertainty keypoints.",
                "Deploy FastPose locally at 23-54+ FPS CPU (80+ FPS MPS) across the full cohort.",
            ),
            expected_bottlenecks_avoided=(
                "dense_vlm_runtime_cost",
                "manual_200_frame_click_labor",
            ),
        )

    # Q3: High/moderate multi-animal occlusion or cranial implant hardware without extrinsic scene semantics
    if not needs_ctx and needs_vos_identity:
        return PerceptionRoutingPlan(
            paradigm=PARADIGM_BODY_PART_REGIONS,
            quadrant=QUADRANT_Q3,
            should_estimate_keypoints=bool(needs_kin),
            system1_backend=(
                "Cutie VOS Masks + Cutie-BodyPartSeg v2 (581 KB) + FastPose + Cutie ID Guard"
                if needs_kin
                else "Cutie VOS Masks + Cutie-BodyPartSeg v2 (581 KB) + Mask-Contact Fallback"
            ),
            system2_backend=(
                "VLMKeypointDraft (optional weak keypoint-to-part adaptation)"
                if label_budget == 0
                else f"Weak keypoint-to-part supervision ({label_budget} frames, 0 part polygons)"
            ),
            recommended_vlm_escalation_budget=0.0,
            estimated_vlm_calls=0,
            distillation_recommended=False,
            rationale=(
                "Multi-animal occlusion or cranial headstage/tether hardware causes chirality swaps "
                "and contact-conditional identity switches (attenuating directional asymmetry as 1 - 2*eps_contact).",
                "Chirality-free body-part masks + Cutie VOS mask-touch fallback preserve 98-99% IDF1 "
                "and resolve close-huddle contact locally without cloud VLM calls.",
            ),
            annolid_steps=(
                "Seed Cutie VOS masks on Frame 0 and propagate instance + body-part regions (`head`, `snout`, `ear`, `torso`, `tail`).",
                "Anchor FastPose trajectories with Cutie-Pose ID Guard and enable mask-boundary-contact fallback on detector dropouts.",
                "Audit directional social metrics and residual ID-guard spans.",
            ),
            expected_bottlenecks_avoided=(
                "chirality_entanglement",
                "resident_intruder_id_swaps",
                "close_huddle_detector_dropouts",
                "headstage_local_texture_overfitting",
            ),
        )

    # Q4: Joint extrinsic context AND high throughput / kinematics / occlusion -> Dual-System Cascade!
    esc_budget = 0.25 if needs_distill else (0.35 if high_throughput else 0.45)
    est_calls = (
        min(200, max(50, int(round(0.05 * n_win))))
        if needs_distill
        else int(round(esc_budget * n_win))
    )
    sys1 = (
        "FastPose-SuperMouse + Cutie VOS Masks + Mask-Touch Fallback + Cutie ID Guard"
        if needs_vos_identity or multi
        else "FastPose-SuperMouse / Mask Kinematics (System 1, local CPU/MPS)"
    )
    sys2 = (
        "System-2 VLM Agent on 100-200 escalated calibration clips -> Distill into local System-1 student"
        if needs_distill
        else "Recall-Gated Telemetry VLM Agent (System 2, escalated on uncertain/context windows only)"
    )
    steps = [
        "Run fast local System-1 tracking (FastPose + Cutie VOS masks for multi-animal ID stability and mask-contact fallback).",
        "Extract per-segment kinematics, foreshortening ratio, mask overlap, and detection_recall (r_drop = 1 - recall).",
        "Call `route_segments_dual_system` to escalate only uncertain, foreshortened, dropout, or context-sensitive windows.",
        "Gate System-2 telemetry strictly on detection_recall >= 0.95 (never inject sentinel dropout distances) and monitor `thinking_tokens` spikes.",
    ]
    if needs_distill:
        steps.append(
            f"Cohort spans {n_win:,} windows (>= {distillation_window_threshold}): distill System-2 labels from 100-200 escalated clips into a local temporal student to avoid the Call-Savings vs. Token-Savings Mirage."
        )
    return PerceptionRoutingPlan(
        paradigm=PARADIGM_DUAL_SYSTEM_HYBRID,
        quadrant=QUADRANT_Q4,
        should_estimate_keypoints=True,
        system1_backend=sys1,
        system2_backend=sys2,
        recommended_vlm_escalation_budget=esc_budget,
        estimated_vlm_calls=est_calls,
        distillation_recommended=needs_distill,
        rationale=(
            f"Task requires both extrinsic visual/semantic context and high-throughput kinematics/ID stability "
            f"across {n_win:,} windows ({n_frames:,} frames).",
            "Dual-System routing keeps confident routine segments on local System-1 and restricts "
            "System-2 VLM queries strictly to ambiguous, foreshortened, dropout, or context-sensitive bouts.",
        ),
        annolid_steps=tuple(steps),
        expected_bottlenecks_avoided=(
            "keypoint_coordinate_bottleneck",
            "dense_vlm_runtime_cost",
            "resident_intruder_id_swaps",
            "dropout_telemetry_poisoning",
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
    mean_speed_px: Optional[float] = None
    mean_body_length_px: Optional[float] = None
    median_body_length_ref_px: Optional[float] = None
    mean_aspect_ratio: Optional[float] = None
    mean_motion_delta: Optional[float] = None
    min_inter_animal_dist_px: Optional[float] = None
    nose_to_nose_dist_px: Optional[float] = None
    res_nose_to_int_tail_px: Optional[float] = None
    int_nose_to_res_tail_px: Optional[float] = None
    mask_overlap_ratio: float = 0.0
    id_swap_risk: float = 0.0
    detection_recall: float = 1.0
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

    @property
    def dropout_rate(self) -> float:
        """Fraction of frames missing >=1 expected animal detection (``r_drop``)."""
        return max(0.0, min(1.0, 1.0 - float(self.detection_recall)))

    @property
    def normalized_inter_animal_dist(self) -> Optional[float]:
        """Inter-animal centroid distance normalized by session median body length."""
        if (
            self.min_inter_animal_dist_px is not None
            and self.median_body_length_ref_px is not None
            and self.median_body_length_ref_px > 1.0
        ):
            return float(self.min_inter_animal_dist_px) / float(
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
    contact_dist_body_lengths: Optional[float] = None,
    mask_overlap_threshold: float = 0.03,
    dropout_threshold: float = 0.05,
    alpha_foreshortening: float = 0.35,
    alpha_context: float = 0.30,
    alpha_social_or_dropout: float = 0.45,
    context_sensitive_labels: Sequence[str] = (
        "supported_rearing",
        "unsupported_rearing",
        "grooming",
        "mount",
        "mounting",
        "attack",
        "chase_attack",
        "huddle",
        "close_huddle",
        "resident_anogenital_sniff",
        "nose_to_nose_investigation",
    ),
    max_vlm_fraction: Optional[float] = None,
) -> Tuple[List[SegmentRoutingDecision], Dict[str, Any]]:
    """Route video segments between fast System-1 perception and System-2 VLM agent.

    Implements Equation (4) of the Dual-System Uncertainty-Gated Cascade verbatim:
    ``s(w) = (1 - p_sys1) + alpha_fs * I[L_w/L_med < tau_fs]
             + alpha_ctx * I[y_sys1 in C_ctx]
             + alpha_soc * I[contact_or_overlap or id_swap >= 0.25 or r_drop > tau_drop]``

    Note on ``foreshortening_threshold``: the default ``0.72`` is calibrated for
    side-view or deeply compressed rearing postures. Strict overhead top-down
    cameras (e.g., Sturman OFT, where unsupported rearing median nose-to-tailbase
    length is ~0.99x session median) exhibit weak 2D foreshortening and should
    calibrate ``foreshortening_threshold`` on assay-specific reference bouts or
    set ``alpha_foreshortening=0.0`` to avoid missing overhead rears.

    When ``max_vlm_fraction`` is set in ``(0, 1)``, escalates up to
    ``round(max_vlm_fraction * N)`` flagged segments ranked by highest
    ``escalation_score``; ``max_vlm_fraction >= 1.0`` escalates all segments,
    and ``max_vlm_fraction <= 0.0`` routes all segments to System-1.
    """
    if not segments:
        return [], {
            "total_segments": 0,
            "system1_count": 0,
            "system2_count": 0,
            "vlm_escalation_pct": 0.0,
            "vlm_calls_saved_pct": 0.0,
        }

    ctx_set = {str(lbl).strip().lower() for lbl in context_sensitive_labels}
    scored: List[Tuple[int, SegmentTelemetry, float, Tuple[str, ...]]] = []

    for idx, seg in enumerate(segments):
        conf = max(0.0, min(1.0, float(seg.system1_confidence)))
        score = 1.0 - conf
        reasons: List[str] = []

        if conf < float(confidence_threshold):
            reasons.append("low_system1_confidence")

        f_ratio = seg.foreshortening_ratio
        if f_ratio is not None and f_ratio < float(foreshortening_threshold):
            score += float(alpha_foreshortening)
            reasons.append("foreshortened_posture")

        soc_or_drop_triggered = False
        if (
            contact_dist_body_lengths is not None
            and seg.normalized_inter_animal_dist is not None
        ):
            if seg.normalized_inter_animal_dist < float(contact_dist_body_lengths):
                soc_or_drop_triggered = True
                reasons.append("close_social_contact")
        elif seg.min_inter_animal_dist_px is not None and float(
            seg.min_inter_animal_dist_px
        ) < float(contact_dist_threshold_px):
            soc_or_drop_triggered = True
            reasons.append("close_social_contact")

        if float(seg.mask_overlap_ratio) >= float(mask_overlap_threshold):
            soc_or_drop_triggered = True
            reasons.append("mask_overlap_occlusion")

        if float(seg.id_swap_risk) >= 0.25:
            soc_or_drop_triggered = True
            reasons.append("id_swap_risk")

        if seg.dropout_rate > float(dropout_threshold):
            soc_or_drop_triggered = True
            reasons.append("detection_dropout")

        if soc_or_drop_triggered:
            score += float(alpha_social_or_dropout)

        if str(seg.system1_label or "").strip().lower() in ctx_set:
            score += float(alpha_context)
            reasons.append("context_sensitive_label")

        scored.append((idx, seg, score, tuple(reasons)))

    n_total = len(scored)
    escalate_indices: set[int] = set()
    if max_vlm_fraction is not None:
        frac = float(max_vlm_fraction)
        if frac <= 0.0:
            escalate_indices = set()
        elif frac >= 1.0:
            escalate_indices = set(range(n_total))
        else:
            k_cap = max(1, min(n_total, int(round(frac * n_total))))
            ranked = sorted(scored, key=lambda t: (-t[2], t[0]))
            for idx, _seg, sc, rsn in ranked:
                if len(escalate_indices) >= k_cap:
                    break
                if rsn or sc > (1.0 - float(confidence_threshold)):
                    escalate_indices.add(idx)
    else:
        for idx, _seg, _sc, rsn in scored:
            if rsn:
                escalate_indices.add(idx)

    decisions: List[SegmentRoutingDecision] = []
    for idx, seg, sc, rsn in scored:
        route = "system2_vlm" if idx in escalate_indices else "system1_fast"
        decisions.append(
            SegmentRoutingDecision(
                segment_id=seg.segment_id,
                route=route,
                escalation_score=sc,
                reasons=rsn,
                system1_label=seg.system1_label,
                system1_confidence=seg.system1_confidence,
            )
        )

    n_sys2 = sum(1 for d in decisions if d.route == "system2_vlm")
    n_sys1 = n_total - n_sys2
    summary = {
        "total_segments": n_total,
        "system1_count": n_sys1,
        "system2_count": n_sys2,
        "vlm_escalation_pct": round(100.0 * n_sys2 / float(n_total), 2),
        "vlm_calls_saved_pct": round(100.0 * n_sys1 / float(n_total), 2),
    }
    return decisions, summary


def build_telemetry_grounded_behavior_prompt(
    *,
    allowed_labels: Sequence[str],
    behavior_definitions: Mapping[str, str],
    telemetry: SegmentTelemetry,
    scene_context: str = "",
    extra_instructions: str = "",
    min_recall_for_distances: float = 0.95,
) -> str:
    """Build a System-2 VLM prompt grounded in verified System-1 Annolid telemetry.

    Enforces the Recall-Gated Telemetry Design Law:
    - Never injects fabricated ``0.0 px/frame`` speeds when ``mean_speed_px is None``.
    - When ``telemetry.detection_recall < min_recall_for_distances`` (tracker dropout),
      withholds unverified inter-animal keypoint distances and emits an explicit
      occlusion warning instructing the VLM to judge contact strictly from visual pixels.
    """
    lbl_list = ", ".join(f'"{lbl}"' for lbl in allowed_labels)
    def_lines = "\n".join(f"- {k}: {v}" for k, v in behavior_definitions.items())

    t_lines: List[str] = [
        f"- Segment frames: {telemetry.start_frame}..{telemetry.end_frame}",
    ]
    if telemetry.mean_speed_px is not None or telemetry.mean_motion_delta is not None:
        spd_part = (
            f"{telemetry.mean_speed_px:.1f} px/frame"
            if telemetry.mean_speed_px is not None
            else "unmeasured"
        )
        delta_part = (
            f" (pixel delta={telemetry.mean_motion_delta:.1f})"
            if telemetry.mean_motion_delta is not None
            else ""
        )
        t_lines.append(f"- Mean centroid/motion speed: {spd_part}{delta_part}")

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

    recall_ok = float(telemetry.detection_recall) >= float(min_recall_for_distances)
    if not recall_ok:
        t_lines.append(
            f"- [RECALL GATE TRIGGERED] Two-animal pose detection recall in this window is "
            f"{telemetry.detection_recall:.0%} (dropout={telemetry.dropout_rate:.0%}, often caused by "
            f"tight mounting/huddling occlusion). Pose-derived inter-animal distances are omitted to "
            f"prevent sentinel poisoning — judge spatial proximity and mounting strictly from the image grid!"
        )
    else:
        if telemetry.min_inter_animal_dist_px is not None:
            norm_d = telemetry.normalized_inter_animal_dist
            norm_txt = f" ({norm_d:.2f} body lengths)" if norm_d is not None else ""
            t_lines.append(
                f"- Minimum inter-animal centroid distance: {telemetry.min_inter_animal_dist_px:.1f} px{norm_txt}"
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
        "Verified Annolid System-1 physical telemetry measured over this exact window "
        "(use together with visual inspection of the chronological frame grid; trust visual "
        "pixels if geometry appears noisy or occluded):\n" + "\n".join(t_lines)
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
    "QUADRANT_Q1",
    "QUADRANT_Q2",
    "QUADRANT_Q3",
    "QUADRANT_Q4",
    "PerceptionRoutingPlan",
    "PerceptionTaskSpec",
    "SegmentRoutingDecision",
    "SegmentTelemetry",
    "build_telemetry_grounded_behavior_prompt",
    "recommend_perception_representation",
    "route_segments_dual_system",
]
