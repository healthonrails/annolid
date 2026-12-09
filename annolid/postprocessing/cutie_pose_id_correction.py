"""Cutie tracked instance mask-guided pose ID auto-correction and minimal-effort audit.

Uses Cutie VOS tracked whole-animal masks/polygons as identity anchors to
automatically correct multi-animal pose instance IDs across LabelMe JSON,
``AnnotationStore`` NDJSON, DeepLabCut, SLEAP, COCO, and Annolid tracking CSV
pose sources, while compressing uncertain or risky frames into a small,
prioritized queue of contiguous ``AuditSpan`` decisions to minimize human
proofreading effort.

Design invariants:
- Pure Python + NumPy only (lean ``annolid[gui]`` and frozen-bundle safe).
- Dry-run by default (``apply_changes=False`` never mutates annotations).
- Preserves LabelMe polygons, body parts, zones, keypoint visibility,
  confidence scores, ``imagePath``, ``imageData``, and ``otherData``.
- Supports co-located (single folder) and dual-source (mask source + pose
  source) workflows, plus resumable human audit decisions (approve, revert,
  swap span / swap forward, custom override, skip).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.converters import (
    normalize_pose_format,
    read_pose_dataset,
)
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PosePoint,
    detect_pose_source_format,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.postprocessing._cutie_pose_id_geometry import (
    _evaluate_cutie_mask_health,
    _extract_labelme_pose_records,
    _load_masks_from_source,
    _point_to_mask_boundary_distance,
    _resolve_canonical_mask_group_ids,
    _usable_pose_keypoints,
)
from annolid.postprocessing._cutie_pose_id_io import (
    _apply_to_labelme_pose_dir,
    _export_corrected_pose_dataset,
    _resolve_optional_pose_schema,
    format_cutie_pose_audit_summary,
    load_audit_decisions,
    load_frame_overlay_preview,
    save_audit_decisions,
    write_cutie_pose_audit_report,
    write_cutie_pose_review_csv,
)
from annolid.postprocessing._cutie_pose_id_types import (
    AUDIT_ACTION_CHOICES,
    _ISSUE_PRIORITY,
    _ISSUE_SEVERITY,
    _RECOMMENDED_ACTION_BY_ISSUE,
    _TRAILING_INT_RE,
    AuditDecision,
    AuditSpan,
    CutiePoseIDConfig,
    CutiePoseIDCorrectionResult,
    FrameCorrectionRecord,
    FrameOverlayPreview,
    MaskInstanceGeometry,
    PoseAssignmentDetail,
    _PairMetrics,
    _PoseRecord,
)
from annolid.postprocessing._identity_common import load_annotation_frames
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.atomic_io import atomic_write_json

__all__ = [
    "AUDIT_ACTION_CHOICES",
    "CutiePoseIDConfig",
    "MaskInstanceGeometry",
    "PoseAssignmentDetail",
    "FrameCorrectionRecord",
    "AuditSpan",
    "AuditDecision",
    "CutiePoseIDCorrectionResult",
    "FrameOverlayPreview",
    "correct_pose_ids_with_cutie_masks",
    "recompute_result_with_decisions",
    "save_audit_decisions",
    "load_audit_decisions",
    "write_cutie_pose_audit_report",
    "write_cutie_pose_review_csv",
    "format_cutie_pose_audit_summary",
    "load_frame_overlay_preview",
]


def _compute_pose_mask_metrics(
    poses: Sequence[_PoseRecord],
    masks: Sequence[MaskInstanceGeometry],
    cfg: CutiePoseIDConfig,
) -> Tuple[List[List[_PairMetrics]], List[Dict[str, str]]]:
    """Compute pairwise pose-to-mask affinity matrix and per-pose keypoint ownership."""
    n_poses = len(poses)
    matrix: List[List[_PairMetrics]] = []
    # For each pose, map kp_name -> list of masks strictly containing that keypoint.
    kp_containment_per_pose: List[Dict[str, List[int]]] = []

    pose_usable: List[List[Tuple[str, float, float, float]]] = [
        _usable_pose_keypoints(p, exclude_occluded=cfg.exclude_occluded_keypoints)
        for p in poses
    ]

    # Precompute point-in-mask & boundary distance for every (pose, kp, mask).
    per_pose_kp_inside: List[List[List[bool]]] = []
    per_pose_kp_dist: List[List[List[float]]] = []
    for pts in pose_usable:
        p_in: List[List[bool]] = []
        p_dist: List[List[float]] = []
        kp_map: Dict[str, List[int]] = {}
        for kp_name, px, py, _w in pts:
            row_in: List[bool] = []
            row_d: List[float] = []
            owners: List[int] = []
            for m_idx, mask in enumerate(masks):
                inside, bdist = _point_to_mask_boundary_distance(px, py, mask)
                row_in.append(inside)
                row_d.append(bdist)
                if inside:
                    owners.append(m_idx)
            p_in.append(row_in)
            p_dist.append(row_d)
            kp_map[kp_name] = owners
        per_pose_kp_inside.append(p_in)
        per_pose_kp_dist.append(p_dist)
        kp_containment_per_pose.append(kp_map)

    for p_idx, pts in enumerate(pose_usable):
        row_metrics: List[_PairMetrics] = []
        total_w = sum(w for _, _, _, w in pts)
        if pts:
            pose_cx = sum(x * w for _, x, _, w in pts) / max(total_w, 1e-9)
            pose_cy = sum(y * w for _, _, y, w in pts) / max(total_w, 1e-9)
        else:
            pose_cx, pose_cy = 0.0, 0.0

        for m_idx, mask in enumerate(masks):
            if not pts or total_w <= 1e-9:
                row_metrics.append(
                    _PairMetrics(
                        0.0, 0.0, 0.0, 0.0, 0.0, math.inf, math.inf, 0, 0, False
                    )
                )
                continue

            sigma_edge = max(15.0, 0.35 * mask.diagonal)
            sigma_cent = max(25.0, 0.60 * mask.diagonal)
            w_in = 0.0
            w_excl = 0.0
            w_prox = 0.0
            inside_cnt = 0
            sum_dist = 0.0
            min_dist = math.inf

            for kp_i, (kp_name, _px, _py, w) in enumerate(pts):
                inside = per_pose_kp_inside[p_idx][kp_i][m_idx]
                bdist = per_pose_kp_dist[p_idx][kp_i][m_idx]
                sum_dist += bdist
                if bdist < min_dist:
                    min_dist = bdist
                if inside:
                    inside_cnt += 1
                    w_in += w
                    if len(kp_containment_per_pose[p_idx][kp_name]) == 1:
                        w_excl += w
                    w_prox += w
                else:
                    w_prox += w * math.exp(-bdist / sigma_edge)

            f_in = w_in / total_w
            f_excl = w_excl / total_w
            f_prox = w_prox / total_w
            c_dist = math.hypot(pose_cx - mask.centroid[0], pose_cy - mask.centroid[1])
            f_cent = math.exp(-c_dist / sigma_cent)
            mean_dist = sum_dist / float(len(pts))

            affinity = 0.50 * f_in + 0.15 * f_excl + 0.25 * f_prox + 0.10 * f_cent
            allowed = (inside_cnt > 0) or (
                min_dist <= float(cfg.max_boundary_distance_px)
            )
            row_metrics.append(
                _PairMetrics(
                    affinity=float(affinity),
                    containment=float(f_in),
                    exclusive_containment=float(f_excl),
                    proximity=float(f_prox),
                    centroid_score=float(f_cent),
                    mean_boundary_dist=float(mean_dist),
                    min_boundary_dist=float(min_dist),
                    inside_count=int(inside_cnt),
                    valid_count=len(pts),
                    allowed=bool(allowed),
                )
            )
        matrix.append(row_metrics)

    # Also store exclusive-owner mask_id for each keypoint of each pose (for chimera detection).
    exclusive_kp_owner_per_pose: List[Dict[str, str]] = []
    for p_idx in range(n_poses):
        excl_map: Dict[str, str] = {}
        for kp_name, owners in kp_containment_per_pose[p_idx].items():
            if len(owners) == 1:
                excl_map[kp_name] = masks[owners[0]].mask_id
        exclusive_kp_owner_per_pose.append(excl_map)

    return matrix, exclusive_kp_owner_per_pose


def _match_frame_poses_to_masks(
    frame_number: int,
    poses: Sequence[_PoseRecord],
    masks: Sequence[MaskInstanceGeometry],
    *,
    cfg: CutiePoseIDConfig,
    explicit_mask_gids: Mapping[str, Optional[int]],
    fallback_mask_gids: Mapping[str, int],
    mask_health: Optional[Mapping[str, Any]],
) -> FrameCorrectionRecord:
    if not masks and not poses:
        return FrameCorrectionRecord(
            frame_number=frame_number,
            tier="no_pose_frame",
            mask_ids=(),
            assignments=(),
        )
    if not masks:
        unmatched = tuple(
            PoseAssignmentDetail(
                pose_index=p.pose_index,
                observed_pose_id=p.observed_pose_id,
                observed_group_id=p.observed_group_id,
                assigned_mask_id=None,
                assigned_group_id=p.observed_group_id,
                changed=False,
                affinity_score=0.0,
                containment_fraction=0.0,
                exclusive_containment_fraction=0.0,
                margin=0.0,
                mean_boundary_distance_px=0.0,
                valid_keypoint_count=len(p.keypoints),
                inside_keypoint_count=0,
                valid_keypoints=tuple(
                    sorted(
                        kp
                        for kp, pt in p.keypoints.items()
                        if pt.is_valid
                        and int(pt.visibility) > int(KeypointVisibility.MISSING)
                    )
                ),
            )
            for p in poses
        )
        return FrameCorrectionRecord(
            frame_number=frame_number,
            tier="no_mask_frame",
            mask_ids=(),
            assignments=unmatched,
        )
    if not poses:
        return FrameCorrectionRecord(
            frame_number=frame_number,
            tier="no_pose_frame",
            mask_ids=tuple(m.mask_id for m in masks),
            assignments=(),
            unmatched_mask_ids=tuple(m.mask_id for m in masks),
        )

    matrix, exclusive_owners = _compute_pose_mask_metrics(poses, masks, cfg)
    n_poses = len(poses)
    n_masks = len(masks)

    cost_matrix: List[List[Optional[float]]] = [
        [
            (1.0 - matrix[p_i][m_i].affinity) if matrix[p_i][m_i].allowed else None
            for m_i in range(n_masks)
        ]
        for p_i in range(n_poses)
    ]
    matched_pairs = solve_linear_assignment(cost_matrix)
    pose_to_mask_idx: Dict[int, int] = {p_i: m_i for p_i, m_i in matched_pairs}
    matched_mask_indices = set(pose_to_mask_idx.values())

    overlapping_pairs = list((mask_health or {}).get("overlapping_pairs") or ())
    overlapping_mask_ids = {
        mid for ma, mb, _ov in overlapping_pairs for mid in (ma, mb)
    }
    health_issues = list((mask_health or {}).get("issues") or ())
    suspect_masks = set((mask_health or {}).get("suspect_masks") or ())

    details: List[PoseAssignmentDetail] = []
    frame_issues: List[str] = list(health_issues)
    mapping: Dict[str, str] = {}

    for p_i, pose in enumerate(poses):
        pose_valid_kps = tuple(
            sorted(
                kp
                for kp, pt in pose.keypoints.items()
                if pt.is_valid and int(pt.visibility) > int(KeypointVisibility.MISSING)
            )
        )
        m_i = pose_to_mask_idx.get(p_i)
        if m_i is None:
            # Find best disallowed mask for diagnostics.
            best_m = max(range(n_masks), key=lambda idx: matrix[p_i][idx].affinity)
            bm = matrix[p_i][best_m]
            p_issues = ("pose_unmatched",)
            frame_issues.append("pose_unmatched")
            details.append(
                PoseAssignmentDetail(
                    pose_index=pose.pose_index,
                    observed_pose_id=pose.observed_pose_id,
                    observed_group_id=pose.observed_group_id,
                    assigned_mask_id=None,
                    assigned_group_id=pose.observed_group_id,
                    changed=False,
                    affinity_score=bm.affinity,
                    containment_fraction=bm.containment,
                    exclusive_containment_fraction=bm.exclusive_containment,
                    margin=0.0,
                    mean_boundary_distance_px=(
                        bm.mean_boundary_dist
                        if math.isfinite(bm.mean_boundary_dist)
                        else 0.0
                    ),
                    runner_up_mask_id=masks[best_m].mask_id,
                    runner_up_score=bm.affinity,
                    valid_keypoint_count=bm.valid_count,
                    inside_keypoint_count=bm.inside_count,
                    valid_keypoints=pose_valid_kps,
                    issues=p_issues,
                )
            )
            continue

        assigned_mask = masks[m_i]
        pm = matrix[p_i][m_i]

        # Compute local runner-up score against every other mask.
        runner_up_id: Optional[str] = None
        runner_up_score = 0.0
        for other_m in range(n_masks):
            if other_m == m_i:
                continue
            sc = matrix[p_i][other_m].affinity
            if sc > runner_up_score:
                runner_up_score = sc
                runner_up_id = masks[other_m].mask_id

        local_margin = max(0.0, pm.affinity - runner_up_score)
        # Also compute global pairwise swap margin against every other matched pose.
        swap_margin = local_margin
        for other_p, other_m in pose_to_mask_idx.items():
            if other_p == p_i:
                continue
            current_sum = pm.affinity + matrix[other_p][other_m].affinity
            swapped_sum = matrix[p_i][other_m].affinity + matrix[other_p][m_i].affinity
            pair_delta = max(0.0, current_sum - swapped_sum)
            if pair_delta < swap_margin:
                swap_margin = pair_delta
        eff_margin = min(local_margin, swap_margin)

        # Chimera check: keypoints exclusively inside a DIFFERENT Cutie mask.
        foreign_kps: Dict[str, str] = {}
        for kp_name, owner_mask_id in exclusive_owners[p_i].items():
            if owner_mask_id != assigned_mask.mask_id:
                foreign_kps[kp_name] = owner_mask_id

        p_issues_list: List[str] = []
        if (
            len(foreign_kps) >= int(cfg.chimera_min_foreign_keypoints)
            and pm.valid_count > 0
            and (float(len(foreign_kps)) / float(pm.valid_count))
            >= float(cfg.chimera_foreign_fraction)
        ):
            p_issues_list.append("chimera_pose")

        if pm.containment < float(cfg.min_containment_fraction):
            p_issues_list.append("low_containment")

        if n_masks >= 2 and eff_margin < float(cfg.min_assignment_margin):
            if assigned_mask.mask_id in overlapping_mask_ids or (
                runner_up_id in overlapping_mask_ids
            ):
                p_issues_list.append("ambiguous_mask_overlap")
            else:
                p_issues_list.append("low_assignment_margin")
        elif (
            assigned_mask.mask_id in overlapping_mask_ids
            and pm.exclusive_containment < 0.35
        ):
            p_issues_list.append("ambiguous_mask_overlap")

        if assigned_mask.mask_id in suspect_masks:
            for hi in health_issues:
                if hi not in p_issues_list:
                    p_issues_list.append(hi)

        # Preserve existing group_id if pose ID already matched cleanly and Cutie had no explicit group_id.
        changed = pose.observed_pose_id != assigned_mask.mask_id
        if explicit_mask_gids.get(assigned_mask.mask_id) is not None:
            target_gid: Optional[int] = explicit_mask_gids[assigned_mask.mask_id]
        elif not changed:
            target_gid = pose.observed_group_id
        else:
            target_gid = fallback_mask_gids.get(assigned_mask.mask_id)

        frame_issues.extend(p_issues_list)
        mapping[pose.observed_pose_id] = assigned_mask.mask_id
        details.append(
            PoseAssignmentDetail(
                pose_index=pose.pose_index,
                observed_pose_id=pose.observed_pose_id,
                observed_group_id=pose.observed_group_id,
                assigned_mask_id=assigned_mask.mask_id,
                assigned_group_id=target_gid,
                changed=changed,
                affinity_score=pm.affinity,
                containment_fraction=pm.containment,
                exclusive_containment_fraction=pm.exclusive_containment,
                margin=eff_margin,
                mean_boundary_distance_px=(
                    pm.mean_boundary_dist
                    if math.isfinite(pm.mean_boundary_dist)
                    else 0.0
                ),
                runner_up_mask_id=runner_up_id,
                runner_up_score=runner_up_score,
                valid_keypoint_count=pm.valid_count,
                inside_keypoint_count=pm.inside_count,
                foreign_keypoints=foreign_kps,
                valid_keypoints=pose_valid_kps,
                issues=tuple(sorted(set(p_issues_list))),
            )
        )

    unmatched_masks = tuple(
        masks[m_i].mask_id for m_i in range(n_masks) if m_i not in matched_mask_indices
    )
    if unmatched_masks and cfg.flag_missing_pose_for_mask:
        frame_issues.append("mask_missing_pose")

    unique_issues = tuple(sorted(set(frame_issues)))
    min_margin = min((d.margin for d in details), default=1.0)
    min_cont = min((d.containment_fraction for d in details), default=1.0)

    if unique_issues:
        tier = "needs_review"
    elif any(d.changed for d in details):
        tier = "auto_corrected"
    else:
        tier = "auto_verified"

    record = FrameCorrectionRecord(
        frame_number=frame_number,
        tier=tier,
        mask_ids=tuple(m.mask_id for m in masks),
        assignments=tuple(details),
        unmatched_mask_ids=unmatched_masks,
        issues=unique_issues,
        min_margin=float(min_margin),
        min_containment=float(min_cont),
        mapping=mapping,
    )
    if cfg.auto_rescue_chimeras and "chimera_pose" in record.issues:
        record = _apply_auto_chimera_rescue_with_rescore(
            record,
            poses=poses,
            masks=masks,
            pose_to_mask_idx=pose_to_mask_idx,
            cfg=cfg,
            overlapping_mask_ids=overlapping_mask_ids,
            health_issues=health_issues,
            suspect_masks=suspect_masks,
            unmatched_masks=unmatched_masks,
        )
    return record


def _apply_auto_chimera_rescue_with_rescore(
    record: FrameCorrectionRecord,
    *,
    poses: Sequence[_PoseRecord],
    masks: Sequence[MaskInstanceGeometry],
    pose_to_mask_idx: Mapping[int, int],
    cfg: CutiePoseIDConfig,
    overlapping_mask_ids: set[str],
    health_issues: Sequence[str],
    suspect_masks: set[str],
    unmatched_masks: Tuple[str, ...],
) -> FrameCorrectionRecord:
    """Apply collision-safe chimera rescue and re-score post-rescue skeleton metrics."""
    safe_moves, collisions = _plan_frame_chimera_rescue(
        record.assignments, only_chimera_flagged=True
    )
    if not safe_moves and not collisions:
        return record
    if not safe_moves:
        rescued_rec, _cnt, _coll = _apply_chimera_rescue_to_record(
            record,
            only_chimera_flagged=True,
            decision_source="cutie_chimera_rescue",
        )
        return rescued_rec

    # Build post-rescue pose copies to recompute true containment & margin after rescue.
    asgn_by_idx = {a.pose_index: a for a in record.assignments}
    pose_idx_by_mask_id: Dict[str, int] = {
        a.assigned_mask_id: a.pose_index
        for a in record.assignments
        if a.assigned_mask_id is not None
    }
    post_kps_by_pose_idx: Dict[int, Dict[str, PosePoint]] = {}
    incoming: List[Tuple[str, str, PosePoint]] = []
    for pose in poses:
        moves = safe_moves.get(pose.pose_index, {})
        kept: Dict[str, PosePoint] = {}
        for kp_name, pt in pose.keypoints.items():
            if kp_name in moves:
                incoming.append((moves[kp_name], kp_name, pt))
            else:
                kept[kp_name] = pt
        post_kps_by_pose_idx[pose.pose_index] = kept

    for target_mid, kp_name, pt in incoming:
        dest_p_idx = pose_idx_by_mask_id.get(target_mid)
        if dest_p_idx is not None:
            post_kps_by_pose_idx[dest_p_idx][kp_name] = pt

    rescued_poses = [
        _PoseRecord(
            pose_index=pose.pose_index,
            observed_pose_id=pose.observed_pose_id,
            observed_group_id=pose.observed_group_id,
            keypoints=post_kps_by_pose_idx[pose.pose_index],
            shape_indices=list(pose.shape_indices),
            shape_keypoint_names=dict(pose.shape_keypoint_names),
            is_predicted=pose.is_predicted,
            score=pose.score,
        )
        for pose in poses
    ]

    post_matrix, _post_excl = _compute_pose_mask_metrics(rescued_poses, masks, cfg)
    n_masks = len(masks)
    frame_issues: List[str] = list(health_issues)
    new_details: List[PoseAssignmentDetail] = []

    for p_i, pose in enumerate(poses):
        orig_asgn = asgn_by_idx[pose.pose_index]
        m_i = pose_to_mask_idx.get(p_i)
        if m_i is None:
            frame_issues.extend(orig_asgn.issues)
            new_details.append(orig_asgn)
            continue

        assigned_mask = masks[m_i]
        pm = post_matrix[p_i][m_i]
        moves = safe_moves.get(pose.pose_index, {})
        colls = collisions.get(pose.pose_index, {})

        runner_up_id: Optional[str] = None
        runner_up_score = 0.0
        for other_m in range(n_masks):
            if other_m == m_i:
                continue
            sc = post_matrix[p_i][other_m].affinity
            if sc > runner_up_score:
                runner_up_score = sc
                runner_up_id = masks[other_m].mask_id

        local_margin = max(0.0, pm.affinity - runner_up_score)
        swap_margin = local_margin
        for other_p, other_m in pose_to_mask_idx.items():
            if other_p == p_i:
                continue
            cur_sum = pm.affinity + post_matrix[other_p][other_m].affinity
            swp_sum = (
                post_matrix[p_i][other_m].affinity + post_matrix[other_p][m_i].affinity
            )
            pair_delta = max(0.0, cur_sum - swp_sum)
            if pair_delta < swap_margin:
                swap_margin = pair_delta
        eff_margin = min(local_margin, swap_margin)

        remaining_foreign = {
            kp: mid
            for kp, mid in orig_asgn.foreign_keypoints.items()
            if kp not in moves and mid != assigned_mask.mask_id
        }
        p_issues_list: List[str] = []
        if colls:
            p_issues_list.append("chimera_rescue_collision")
        if (
            len(remaining_foreign) >= int(cfg.chimera_min_foreign_keypoints)
            and pm.valid_count > 0
            and (float(len(remaining_foreign)) / float(pm.valid_count))
            >= float(cfg.chimera_foreign_fraction)
        ):
            p_issues_list.append("chimera_pose")
        if pm.valid_count > 0 and pm.containment < float(cfg.min_containment_fraction):
            p_issues_list.append("low_containment")
        if n_masks >= 2 and eff_margin < float(cfg.min_assignment_margin):
            if assigned_mask.mask_id in overlapping_mask_ids or (
                runner_up_id in overlapping_mask_ids
            ):
                p_issues_list.append("ambiguous_mask_overlap")
            else:
                p_issues_list.append("low_assignment_margin")
        elif (
            assigned_mask.mask_id in overlapping_mask_ids
            and pm.exclusive_containment < 0.35
        ):
            p_issues_list.append("ambiguous_mask_overlap")
        if assigned_mask.mask_id in suspect_masks:
            for hi in health_issues:
                if hi not in p_issues_list:
                    p_issues_list.append(hi)

        frame_issues.extend(p_issues_list)
        new_details.append(
            PoseAssignmentDetail(
                **{
                    **orig_asgn.__dict__,
                    "affinity_score": pm.affinity,
                    "containment_fraction": pm.containment,
                    "exclusive_containment_fraction": pm.exclusive_containment,
                    "margin": eff_margin,
                    "mean_boundary_distance_px": (
                        pm.mean_boundary_dist
                        if math.isfinite(pm.mean_boundary_dist)
                        else 0.0
                    ),
                    "runner_up_mask_id": runner_up_id,
                    "runner_up_score": runner_up_score,
                    "valid_keypoint_count": pm.valid_count,
                    "inside_keypoint_count": pm.inside_count,
                    "keypoint_reassignments": dict(moves),
                    "issues": tuple(sorted(set(p_issues_list))),
                    "decision_source": (
                        "cutie_chimera_rescue" if moves else orig_asgn.decision_source
                    ),
                }
            )
        )

    if unmatched_masks and cfg.flag_missing_pose_for_mask:
        frame_issues.append("mask_missing_pose")

    unique_issues = tuple(sorted(set(frame_issues)))
    min_margin = min((d.margin for d in new_details), default=1.0)
    min_cont = min((d.containment_fraction for d in new_details), default=1.0)
    if unique_issues:
        tier = "needs_review"
    elif any(d.changed or bool(d.keypoint_reassignments) for d in new_details):
        tier = "auto_corrected"
    else:
        tier = "auto_verified"

    return FrameCorrectionRecord(
        frame_number=record.frame_number,
        tier=tier,
        mask_ids=record.mask_ids,
        assignments=tuple(new_details),
        unmatched_mask_ids=unmatched_masks,
        issues=unique_issues,
        min_margin=float(min_margin),
        min_containment=float(min_cont),
        mapping=dict(record.mapping),
    )


def _plan_frame_chimera_rescue(
    assignments: Sequence[PoseAssignmentDetail],
    *,
    only_chimera_flagged: bool = True,
) -> Tuple[Dict[int, Dict[str, str]], Dict[int, Dict[str, str]]]:
    """Compute non-colliding per-keypoint chimera transfers/swaps and any blocked collisions.

    Safety invariants:
    - Never overwrites an existing valid non-foreign keypoint on the target animal.
    - Never places duplicate keypoints of the same name onto the same target mask.
    - Never spawns a partial orphan pose instance on a mask that has no matched pose
      on that frame (holds as a collision/review item instead).
    - Supports single-sided transfer (when target pose exists and lacks the keypoint),
      mutual pairwise swaps (A <-> B), and multi-animal permutation cycles/chains.
    """
    safe_moves: Dict[int, Dict[str, str]] = {}
    collisions: Dict[int, Dict[str, str]] = {}

    if not assignments:
        return safe_moves, collisions

    by_pose_idx = {a.pose_index: a for a in assignments}
    assigned_mask_ids = {
        a.assigned_mask_id for a in assignments if a.assigned_mask_id is not None
    }
    seed_pose_indices = {
        a.pose_index
        for a in assignments
        if a.assigned_mask_id is not None
        and (
            ("chimera_pose" in a.issues)
            or (not only_chimera_flagged and bool(a.foreign_keypoints))
        )
    }
    if not seed_pose_indices:
        return safe_moves, collisions

    # Gather all keypoint names mentioned as foreign on any candidate pose.
    all_foreign_kps: set[str] = set()
    for p_idx in seed_pose_indices:
        a = by_pose_idx[p_idx]
        for kp_name, target_mid in a.foreign_keypoints.items():
            if target_mid and target_mid != a.assigned_mask_id:
                all_foreign_kps.add(kp_name)

    for kp_name in sorted(all_foreign_kps):
        # Determine which masks currently hold a valid `kp_name` (detect duplicate-mask ambiguity).
        occupant_by_mask: Dict[str, int] = {}
        contested_masks: set[str] = set()
        for a in assignments:
            mid = a.assigned_mask_id
            if mid is None:
                continue
            has_kp = (
                (kp_name in a.valid_keypoints)
                if a.valid_keypoints
                else (kp_name in a.foreign_keypoints)
            )
            if not has_kp:
                continue
            if mid in occupant_by_mask:
                contested_masks.add(mid)
            else:
                occupant_by_mask[mid] = a.pose_index

        # Start with desired moves for seed poses, then include swap/cycle partners whose
        # foreign `kp_name` targets a mask that is itself vacating `kp_name`.
        desired: Dict[int, str] = {}
        for p_idx in seed_pose_indices:
            a = by_pose_idx[p_idx]
            target_mid = a.foreign_keypoints.get(kp_name)
            if target_mid and target_mid != a.assigned_mask_id:
                if not a.valid_keypoints or kp_name in a.valid_keypoints:
                    desired[p_idx] = target_mid

        # Iteratively include partner poses participating in a mutual swap / cycle / chain.
        added_partner = True
        while added_partner:
            added_partner = False
            vacating_masks = {
                by_pose_idx[p_i].assigned_mask_id
                for p_i in desired
                if by_pose_idx[p_i].assigned_mask_id is not None
            }
            for a in assignments:
                if a.pose_index in desired or a.assigned_mask_id is None:
                    continue
                target_mid = a.foreign_keypoints.get(kp_name)
                if (
                    target_mid
                    and target_mid != a.assigned_mask_id
                    and target_mid in vacating_masks
                    and (not a.valid_keypoints or kp_name in a.valid_keypoints)
                ):
                    desired[a.pose_index] = target_mid
                    added_partner = True

        original_desired = dict(desired)

        # Iteratively prune any move that targets an unmatched mask (which would spawn
        # a partial orphan skeleton), targets a contested mask, has multiple donors,
        # or targets a mask whose current occupant is NOT vacating `kp_name`.
        changed = True
        while changed and desired:
            changed = False
            target_counts = Counter(desired.values())
            to_drop: List[int] = []
            for p_idx, target_mid in desired.items():
                if (
                    target_mid not in assigned_mask_ids
                    or target_counts[target_mid] > 1
                    or target_mid in contested_masks
                ):
                    to_drop.append(p_idx)
                    continue
                occ_pose = occupant_by_mask.get(target_mid)
                if occ_pose is not None and occ_pose not in desired:
                    to_drop.append(p_idx)
            if to_drop:
                for p_idx in to_drop:
                    desired.pop(p_idx, None)
                changed = True

        for p_idx, target_mid in original_desired.items():
            if p_idx in desired:
                safe_moves.setdefault(p_idx, {})[kp_name] = target_mid
            elif p_idx in seed_pose_indices:
                collisions.setdefault(p_idx, {})[kp_name] = target_mid

    return safe_moves, collisions


def _apply_chimera_rescue_to_record(
    rec: FrameCorrectionRecord,
    *,
    only_chimera_flagged: bool,
    decision_source: str,
) -> Tuple[FrameCorrectionRecord, int, bool]:
    """Apply collision-safe chimera keypoint reassignments onto one ``FrameCorrectionRecord``."""
    safe_moves, collisions = _plan_frame_chimera_rescue(
        rec.assignments, only_chimera_flagged=only_chimera_flagged
    )
    if not safe_moves and not collisions:
        return rec, 0, False

    rescued_count = 0
    had_collision = bool(collisions)
    new_assignments: List[PoseAssignmentDetail] = []
    remaining_frame_issues: set[str] = set(rec.issues)
    remaining_frame_issues.discard("chimera_pose")
    remaining_frame_issues.discard("chimera_rescue_collision")

    for a in rec.assignments:
        moves = safe_moves.get(a.pose_index, {})
        colls = collisions.get(a.pose_index, {})
        if not moves and not colls:
            new_assignments.append(a)
            remaining_frame_issues.update(a.issues)
            continue

        merged_reassignments = dict(a.keypoint_reassignments)
        merged_reassignments.update(moves)
        rescued_count += len(moves)

        a_issues = set(a.issues)
        if colls:
            a_issues.add("chimera_rescue_collision")
            # Keep chimera_pose if foreign keypoints could not all be safely rescued.
            if "chimera_pose" in a.issues:
                a_issues.add("chimera_pose")
        else:
            a_issues.discard("chimera_pose")
            a_issues.discard("chimera_rescue_collision")

        remaining_frame_issues.update(a_issues)
        new_source = decision_source if moves else a.decision_source
        new_assignments.append(
            PoseAssignmentDetail(
                **{
                    **a.__dict__,
                    "keypoint_reassignments": merged_reassignments,
                    "issues": tuple(sorted(a_issues)),
                    "decision_source": new_source,
                }
            )
        )

    unique_issues = tuple(sorted(remaining_frame_issues))
    if unique_issues:
        new_tier = "needs_review"
    elif any(a.changed or bool(a.keypoint_reassignments) for a in new_assignments):
        new_tier = "auto_corrected"
    else:
        new_tier = "auto_verified"

    updated_rec = FrameCorrectionRecord(
        frame_number=rec.frame_number,
        tier=new_tier,
        mask_ids=rec.mask_ids,
        assignments=tuple(new_assignments),
        unmatched_mask_ids=rec.unmatched_mask_ids,
        issues=unique_issues,
        min_margin=rec.min_margin,
        min_containment=rec.min_containment,
        mapping=dict(rec.mapping),
    )
    return updated_rec, rescued_count, had_collision


def _stabilize_short_flickers(
    records: List[FrameCorrectionRecord],
    *,
    cfg: CutiePoseIDConfig,
    explicit_mask_gids: Mapping[str, Optional[int]],
    fallback_mask_gids: Mapping[str, int],
) -> List[FrameCorrectionRecord]:
    """Detect and optionally stabilize short low-margin ``A -> B -> A`` ID flickers."""
    max_len = int(cfg.flicker_max_frames)
    if max_len <= 0 or len(records) < 3:
        return records

    # Track per-observed-pose-ID sequence of (record_idx, assignment_idx, assigned_mask_id, margin)
    seq_by_obs: Dict[str, List[Tuple[int, int, str, float]]] = defaultdict(list)
    for r_idx, rec in enumerate(records):
        if rec.tier in ("no_mask_frame", "no_pose_frame"):
            continue
        for a_idx, asgn in enumerate(rec.assignments):
            if asgn.assigned_mask_id is not None:
                seq_by_obs[asgn.observed_pose_id].append(
                    (r_idx, a_idx, asgn.assigned_mask_id, asgn.margin)
                )

    flicker_overrides: Dict[Tuple[int, int], Tuple[str, bool]] = {}
    for _obs_id, seq in seq_by_obs.items():
        if len(seq) < 3:
            continue
        # Compress into runs of identical assigned_mask_id
        runs: List[Tuple[str, int, int]] = []
        run_start = 0
        for i in range(1, len(seq)):
            if seq[i][2] != seq[run_start][2]:
                runs.append((seq[run_start][2], run_start, i - 1))
                run_start = i
        runs.append((seq[run_start][2], run_start, len(seq) - 1))

        for k in range(1, len(runs) - 1):
            prev_mid, _ps, _pe = runs[k - 1]
            cur_mid, cs, ce = runs[k]
            next_mid, _ns, _ne = runs[k + 1]
            run_len = ce - cs + 1
            if prev_mid != next_mid or cur_mid == prev_mid or run_len > max_len:
                continue
            # Check frame gap is small on both ends
            f_prev = records[seq[cs - 1][0]].frame_number
            f_first = records[seq[cs][0]].frame_number
            f_last = records[seq[ce][0]].frame_number
            f_next = records[seq[ce + 1][0]].frame_number
            if (f_first - f_prev) > 3 or (f_next - f_last) > 3:
                continue
            max_blip_margin = max(seq[idx][3] for idx in range(cs, ce + 1))
            should_replace = bool(
                cfg.stabilize_flicker
                and max_blip_margin < max(0.45, float(cfg.min_assignment_margin) * 1.5)
                and not any(
                    "chimera_pose"
                    in records[seq[idx][0]].assignments[seq[idx][1]].issues
                    for idx in range(cs, ce + 1)
                )
            )
            for idx in range(cs, ce + 1):
                r_i, a_i, _mid, _mgn = seq[idx]
                flicker_overrides[(r_i, a_i)] = (prev_mid, should_replace)

    if not flicker_overrides:
        return records

    out: List[FrameCorrectionRecord] = []
    for r_idx, rec in enumerate(records):
        touched = any(
            (r_idx, a_i) in flicker_overrides for a_i in range(len(rec.assignments))
        )
        if not touched:
            out.append(rec)
            continue

        # Ensure replacing doesn't create duplicate mask_ids on the same frame unless swapped cleanly.
        proposed_ids = [a.assigned_mask_id for a in rec.assignments]
        replaced_indices: set[int] = set()
        for a_i, _asgn in enumerate(rec.assignments):
            ov = flicker_overrides.get((r_idx, a_i))
            if ov is not None and ov[1]:
                proposed_ids[a_i] = ov[0]
                replaced_indices.add(a_i)
        valid_ids = [mid for mid in proposed_ids if mid is not None]
        allow_replace = len(valid_ids) == len(set(valid_ids))

        new_assignments: List[PoseAssignmentDetail] = []
        new_mapping: Dict[str, str] = {}
        new_issues = set(rec.issues)
        new_issues.add("rapid_id_flicker")

        for a_i, asgn in enumerate(rec.assignments):
            ov = flicker_overrides.get((r_idx, a_i))
            if ov is None:
                new_assignments.append(asgn)
                if asgn.assigned_mask_id is not None:
                    new_mapping[asgn.observed_pose_id] = asgn.assigned_mask_id
                continue
            target_mid, want_replace = ov
            a_issues = tuple(sorted(set(asgn.issues) | {"rapid_id_flicker"}))
            if want_replace and allow_replace:
                gid = (
                    explicit_mask_gids.get(target_mid)
                    if explicit_mask_gids.get(target_mid) is not None
                    else fallback_mask_gids.get(target_mid, asgn.assigned_group_id)
                )
                updated = PoseAssignmentDetail(
                    pose_index=asgn.pose_index,
                    observed_pose_id=asgn.observed_pose_id,
                    observed_group_id=asgn.observed_group_id,
                    assigned_mask_id=target_mid,
                    assigned_group_id=gid,
                    changed=(asgn.observed_pose_id != target_mid),
                    affinity_score=asgn.affinity_score,
                    containment_fraction=asgn.containment_fraction,
                    exclusive_containment_fraction=asgn.exclusive_containment_fraction,
                    margin=asgn.margin,
                    mean_boundary_distance_px=asgn.mean_boundary_distance_px,
                    runner_up_mask_id=asgn.assigned_mask_id,
                    runner_up_score=asgn.affinity_score,
                    valid_keypoint_count=asgn.valid_keypoint_count,
                    inside_keypoint_count=asgn.inside_keypoint_count,
                    foreign_keypoints=dict(asgn.foreign_keypoints),
                    keypoint_reassignments=dict(asgn.keypoint_reassignments),
                    valid_keypoints=asgn.valid_keypoints,
                    issues=a_issues,
                    decision_source="flicker_stabilized",
                )
            else:
                updated = PoseAssignmentDetail(**{**asgn.__dict__, "issues": a_issues})
            new_assignments.append(updated)
            if updated.assigned_mask_id is not None:
                new_mapping[updated.observed_pose_id] = updated.assigned_mask_id

        out.append(
            FrameCorrectionRecord(
                frame_number=rec.frame_number,
                tier="needs_review",
                mask_ids=rec.mask_ids,
                assignments=tuple(new_assignments),
                unmatched_mask_ids=rec.unmatched_mask_ids,
                issues=tuple(sorted(new_issues)),
                min_margin=rec.min_margin,
                min_containment=rec.min_containment,
                mapping=new_mapping,
            )
        )
    return out


def _compose_human_decisions(
    records: List[FrameCorrectionRecord],
    decisions: Sequence[AuditDecision],
    *,
    explicit_mask_gids: Mapping[str, Optional[int]],
    fallback_mask_gids: Mapping[str, int],
) -> Tuple[List[FrameCorrectionRecord], Tuple[AuditDecision, ...]]:
    """Apply chronological human ``AuditDecision`` overrides cleanly onto frame records."""
    validated = [d.validated() for d in decisions]
    if not validated:
        return records, ()

    ordered_decisions = sorted(
        validated, key=lambda d: (int(d.frame_start), int(d.frame_end), d.span_id)
    )

    out: List[FrameCorrectionRecord] = []
    for rec in records:
        fnum = int(rec.frame_number)
        active = [
            d
            for d in ordered_decisions
            if (
                (d.propagate_forward and d.action == "swap" and fnum >= d.frame_start)
                or (d.frame_start <= fnum <= d.frame_end)
            )
        ]
        if not active or not rec.assignments:
            out.append(rec)
            continue

        cur_assignments = list(rec.assignments)
        cur_issues = tuple(rec.issues)
        resolved_by_human = False
        had_rescue_collision = False

        for dec in active:
            if dec.action == "skip":
                continue
            if dec.action == "approve":
                resolved_by_human = True
                cur_assignments = [
                    PoseAssignmentDetail(
                        **{**a.__dict__, "decision_source": "human_approve"}
                    )
                    for a in cur_assignments
                ]
            elif dec.action == "revert":
                resolved_by_human = True
                reverted: List[PoseAssignmentDetail] = []
                for a in cur_assignments:
                    reverted.append(
                        PoseAssignmentDetail(
                            **{
                                **a.__dict__,
                                "assigned_mask_id": a.observed_pose_id,
                                "assigned_group_id": a.observed_group_id,
                                "changed": False,
                                "keypoint_reassignments": {},
                                "decision_source": "human_revert",
                            }
                        )
                    )
                cur_assignments = reverted
            elif dec.action == "swap" and dec.swap_pair is not None:
                id_a, id_b = dec.swap_pair
                swapped_list: List[PoseAssignmentDetail] = []
                for a in cur_assignments:
                    cur_id = a.assigned_mask_id or a.observed_pose_id
                    if cur_id == id_a:
                        new_id = id_b
                    elif cur_id == id_b:
                        new_id = id_a
                    else:
                        new_id = cur_id
                    remapped_kps: Dict[str, str] = {}
                    for kp_k, kp_v in a.keypoint_reassignments.items():
                        nv = id_b if kp_v == id_a else (id_a if kp_v == id_b else kp_v)
                        if nv != new_id:
                            remapped_kps[kp_k] = nv
                    if new_id == cur_id and remapped_kps == a.keypoint_reassignments:
                        swapped_list.append(a)
                        continue
                    new_gid = (
                        explicit_mask_gids.get(new_id)
                        if explicit_mask_gids.get(new_id) is not None
                        else fallback_mask_gids.get(new_id, a.assigned_group_id)
                    )
                    swapped_list.append(
                        PoseAssignmentDetail(
                            **{
                                **a.__dict__,
                                "assigned_mask_id": new_id,
                                "assigned_group_id": new_gid,
                                "changed": (a.observed_pose_id != new_id),
                                "keypoint_reassignments": remapped_kps,
                                "decision_source": "human_swap",
                            }
                        )
                    )
                cur_assignments = swapped_list
                if dec.frame_start <= fnum <= dec.frame_end:
                    resolved_by_human = True
            elif dec.action == "override" and dec.override_mapping:
                resolved_by_human = True
                overridden: List[PoseAssignmentDetail] = []
                for a in cur_assignments:
                    target = dec.override_mapping.get(a.observed_pose_id)
                    if target is None and a.assigned_mask_id is not None:
                        target = dec.override_mapping.get(a.assigned_mask_id)
                    if target is None:
                        overridden.append(a)
                        continue
                    new_gid = (
                        explicit_mask_gids.get(target)
                        if explicit_mask_gids.get(target) is not None
                        else fallback_mask_gids.get(target, a.assigned_group_id)
                    )
                    overridden.append(
                        PoseAssignmentDetail(
                            **{
                                **a.__dict__,
                                "assigned_mask_id": target,
                                "assigned_group_id": new_gid,
                                "changed": (a.observed_pose_id != target),
                                "keypoint_reassignments": {},
                                "decision_source": "human_override",
                            }
                        )
                    )
                cur_assignments = overridden
            elif dec.action == "rescue_chimera":
                temp_rec = FrameCorrectionRecord(
                    frame_number=rec.frame_number,
                    tier=rec.tier,
                    mask_ids=rec.mask_ids,
                    assignments=tuple(cur_assignments),
                    unmatched_mask_ids=rec.unmatched_mask_ids,
                    issues=cur_issues,
                    min_margin=rec.min_margin,
                    min_containment=rec.min_containment,
                    mapping=dict(rec.mapping),
                )
                rescued_rec, rescued_cnt, collided = _apply_chimera_rescue_to_record(
                    temp_rec,
                    only_chimera_flagged=False,
                    decision_source="human_rescue_chimera",
                )
                cur_assignments = list(rescued_rec.assignments)
                cur_issues = rescued_rec.issues
                if collided:
                    had_rescue_collision = True
                elif rescued_cnt > 0 or "chimera_pose" not in cur_issues:
                    resolved_by_human = True

        new_mapping = {
            a.observed_pose_id: a.assigned_mask_id
            for a in cur_assignments
            if a.assigned_mask_id is not None
        }
        new_tier = rec.tier
        if had_rescue_collision:
            new_tier = "needs_review"
        elif resolved_by_human and rec.tier == "needs_review":
            new_tier = (
                "auto_corrected"
                if any(
                    a.changed or bool(a.keypoint_reassignments) for a in cur_assignments
                )
                else "auto_verified"
            )
        out.append(
            FrameCorrectionRecord(
                frame_number=rec.frame_number,
                tier=new_tier,
                mask_ids=rec.mask_ids,
                assignments=tuple(cur_assignments),
                unmatched_mask_ids=rec.unmatched_mask_ids,
                issues=cur_issues,
                min_margin=rec.min_margin,
                min_containment=rec.min_containment,
                mapping=new_mapping,
            )
        )

    return out, tuple(ordered_decisions)


def _build_audit_spans(
    records: Sequence[FrameCorrectionRecord],
    *,
    cfg: CutiePoseIDConfig,
) -> Tuple[Tuple[AuditSpan, ...], int]:
    """Compress risky frames into minimal ranked ``AuditSpan``s + switch spot-check bouts."""
    gap = int(cfg.span_merge_gap_frames)
    review_groups: List[List[FrameCorrectionRecord]] = []

    for rec in records:
        if rec.tier != "needs_review":
            continue
        if review_groups and (
            rec.frame_number - review_groups[-1][-1].frame_number
        ) <= (gap + 1):
            review_groups[-1].append(rec)
        else:
            review_groups.append([rec])

    raw_spans: List[Tuple[float, Dict[str, Any]]] = []
    for grp in review_groups:
        f_start = int(grp[0].frame_number)
        f_end = int(grp[-1].frame_number)
        issue_counts = Counter(code for r in grp for code in r.issues)
        all_codes = tuple(
            sorted(
                issue_counts.keys(),
                key=lambda c: (-_ISSUE_PRIORITY.get(c, 50), c),
            )
        )
        primary = all_codes[0] if all_codes else "low_assignment_margin"
        severity = _ISSUE_SEVERITY.get(primary, "warning")

        # Choose the single most informative key frame (highest chimera count, then lowest margin, then lowest containment).
        def _frame_informativeness(
            r: FrameCorrectionRecord,
            *,
            _primary: str = primary,
        ) -> Tuple[int, int, float, float, int]:
            has_primary = 1 if _primary in r.issues else 0
            chimera_cnt = sum(len(a.foreign_keypoints) for a in r.assignments)
            return (
                has_primary,
                chimera_cnt,
                -float(r.min_margin),
                -float(r.min_containment),
                -int(r.frame_number),
            )

        best_rec = max(grp, key=_frame_informativeness)
        key_frame = int(best_rec.frame_number)
        min_margin = min(r.min_margin for r in grp)
        min_cont = min(r.min_containment for r in grp)

        # Prefer only issue-bearing poses and their conflicting masks so 3+ animal
        # scenes focus Swap/Override on the actually conflicting animals.
        conflict_masks: set[str] = set()
        conflict_obs: set[str] = set()
        foreign_kp_notes: List[str] = []
        for r in grp:
            for a in r.assignments:
                if a.issues:
                    if a.observed_pose_id:
                        conflict_obs.add(a.observed_pose_id)
                    if a.assigned_mask_id is not None:
                        conflict_masks.add(a.assigned_mask_id)
                    if a.runner_up_mask_id is not None and (
                        "ambiguous_mask_overlap" in a.issues
                        or "low_assignment_margin" in a.issues
                        or "rapid_id_flicker" in a.issues
                    ):
                        conflict_masks.add(a.runner_up_mask_id)
                    for fk, fmask in sorted(a.foreign_keypoints.items()):
                        if fk in a.keypoint_reassignments:
                            continue
                        conflict_masks.add(fmask)
                        note = f"{fk}->{fmask}"
                        if note not in foreign_kp_notes:
                            foreign_kp_notes.append(note)
            if "mask_missing_pose" in r.issues:
                conflict_masks.update(r.unmatched_mask_ids)

        if not conflict_masks:
            conflict_masks = {
                m
                for r in grp
                for m in (
                    list(r.mask_ids)
                    + [
                        a.assigned_mask_id
                        for a in r.assignments
                        if a.assigned_mask_id is not None
                    ]
                )
            }
        if not conflict_obs:
            conflict_obs = {
                a.observed_pose_id
                for r in grp
                for a in r.assignments
                if a.observed_pose_id
            }

        affected_masks = sorted(conflict_masks)
        obs_poses = sorted(conflict_obs)
        mapping_votes: Dict[str, Counter[str]] = defaultdict(Counter)
        for r in grp:
            for obs_id, mask_id in r.mapping.items():
                if obs_id in conflict_obs:
                    mapping_votes[obs_id][mask_id] += 1
        dominant_mapping = {
            obs_id: votes.most_common(1)[0][0]
            for obs_id, votes in sorted(mapping_votes.items())
            if votes
        }

        base_prio = float(_ISSUE_PRIORITY.get(primary, 50))
        span_boost = min(25.0, 4.0 * math.log1p(len(grp)))
        margin_boost = (1.0 - max(0.0, min(1.0, min_margin))) * 15.0
        risk_score = base_prio + span_boost + margin_boost

        map_desc = (
            ", ".join(f"{k}->{v}" for k, v in dominant_mapping.items()) or "unmatched"
        )
        foreign_suffix = (
            f", foreign: {', '.join(foreign_kp_notes[:4])}" if foreign_kp_notes else ""
        )
        summary = (
            f"{primary.replace('_', ' ')} on frames {f_start}-{f_end} "
            f"({len(grp)}f, key={key_frame}, margin={min_margin:.2f}, "
            f"in-mask={min_cont * 100:.0f}%, map: {map_desc}{foreign_suffix})"
        )

        raw_spans.append(
            (
                risk_score,
                {
                    "span_id": f"review_f{f_start}_{f_end}",
                    "frame_start": f_start,
                    "frame_end": f_end,
                    "key_frame": key_frame,
                    "frame_count": len(grp),
                    "kind": "needs_review",
                    "severity": severity,
                    "risk_score": risk_score,
                    "primary_issue": primary,
                    "issue_codes": all_codes,
                    "affected_mask_ids": tuple(affected_masks),
                    "observed_pose_ids": tuple(obs_poses),
                    "proposed_mapping": dominant_mapping,
                    "min_margin": min_margin,
                    "min_containment": min_cont,
                    "recommended_action": _RECOMMENDED_ACTION_BY_ISSUE.get(
                        primary, "verify_overlap_or_swap"
                    ),
                    "summary": summary,
                },
            )
        )

    # Also build compact 1-key-frame spot-check bouts for high-confidence auto-corrected ID switches!
    switch_groups: List[
        Tuple[Tuple[Tuple[str, str], ...], List[FrameCorrectionRecord]]
    ] = []
    for rec in records:
        if rec.tier != "auto_corrected":
            continue
        changed_sig = tuple(
            sorted(
                (a.observed_pose_id, a.assigned_mask_id)
                for a in rec.assignments
                if a.changed and a.assigned_mask_id is not None
            )
        )
        if not changed_sig:
            continue
        if (
            switch_groups
            and switch_groups[-1][0] == changed_sig
            and (rec.frame_number - switch_groups[-1][1][-1].frame_number) <= (gap + 1)
        ):
            switch_groups[-1][1].append(rec)
        else:
            switch_groups.append((changed_sig, [rec]))

    switch_bouts_count = 0
    switch_span_payloads: List[Dict[str, Any]] = []
    for sig, grp in switch_groups:
        if len(grp) < int(cfg.min_switch_bout_frames):
            continue
        switch_bouts_count += 1
        f_start = int(grp[0].frame_number)
        f_end = int(grp[-1].frame_number)
        key_frame = f_start  # Switch onset frame is the single best spot-check!
        min_margin = min(r.min_margin for r in grp)
        min_cont = min(r.min_containment for r in grp)
        proposed_map = dict(sig)
        affected_masks = tuple(sorted({v for _, v in sig}))
        obs_poses = tuple(sorted({k for k, _ in sig}))
        map_desc = ", ".join(f"{k}->{v}" for k, v in sig)
        switch_span_payloads.append(
            {
                "span_id": f"switch_f{f_start}_{f_end}",
                "frame_start": f_start,
                "frame_end": f_end,
                "key_frame": key_frame,
                "frame_count": len(grp),
                "kind": "auto_corrected_switch",
                "severity": "info",
                "risk_score": 10.0 + min(10.0, math.log1p(len(grp))),
                "primary_issue": "auto_id_switch",
                "issue_codes": ("auto_id_switch",),
                "affected_mask_ids": affected_masks,
                "observed_pose_ids": obs_poses,
                "proposed_mapping": proposed_map,
                "min_margin": min_margin,
                "min_containment": min_cont,
                "recommended_action": "spot_check_switch_boundary",
                "summary": (
                    f"Auto-corrected pose ID switch ({map_desc}) across frames "
                    f"{f_start}-{f_end} ({len(grp)}f, min margin={min_margin:.2f}, "
                    f"min in-mask={min_cont * 100:.0f}%)"
                ),
            }
        )

    raw_spans.sort(key=lambda item: (-item[0], item[1]["frame_start"]))
    ranked: List[AuditSpan] = []
    for idx, (_score, payload) in enumerate(raw_spans, start=1):
        ranked.append(AuditSpan(rank=idx, **payload))
    for offset, payload in enumerate(
        sorted(switch_span_payloads, key=lambda d: d["frame_start"]),
        start=len(ranked) + 1,
    ):
        ranked.append(AuditSpan(rank=offset, **payload))
    return tuple(ranked), switch_bouts_count


def correct_pose_ids_with_cutie_masks(
    mask_source: str | Path,
    pose_source: Optional[str | Path] = None,
    *,
    pose_format: str = "auto",
    pose_schema: Optional[PoseSchema | str | Path] = None,
    config: Optional[CutiePoseIDConfig] = None,
    decisions: Optional[Sequence[AuditDecision]] = None,
    apply_changes: bool = False,
    output_path: Optional[str | Path] = None,
    output_format: str = "auto",
    video_path: Optional[str | Path] = None,
    report_path: Optional[str | Path] = None,
    provenance: Optional[Mapping[str, Any]] = None,
) -> CutiePoseIDCorrectionResult:
    """Auto-correct multi-animal pose IDs from Cutie tracked instance masks and produce a minimal audit queue.

    Parameters
    ----------
    mask_source:
        Cutie-tracked LabelMe / AnnotationStore directory or Annolid ``*_tracking.csv``.
    pose_source:
        Optional separate pose source (LabelMe dir, SLEAP ``.slp``/``.h5``, DLC CSV/H5,
        COCO JSON, or tracking CSV). When ``None``, operates in co-located mode using
        ``mask_source`` for both Cutie masks and pose keypoints.
    decisions:
        Optional sequence of human :class:`AuditDecision` objects (``approve``,
        ``revert``, ``swap``, ``override``, ``skip``) composed on top of Cutie
        auto-corrections.
    apply_changes:
        Defaults to ``False`` (safe non-mutating dry-run audit). When ``True``,
        writes corrected pose annotations atomically.
    """
    cfg = (config or CutiePoseIDConfig()).validated()
    mask_root = Path(mask_source).expanduser().resolve()
    if not mask_root.exists():
        raise FileNotFoundError(f"Cutie mask source not found: {mask_root}")

    if pose_source is None or not str(pose_source).strip():
        pose_root = mask_root
    else:
        pose_root = Path(pose_source).expanduser().resolve()
        if not pose_root.exists():
            raise FileNotFoundError(f"Pose source not found: {pose_root}")

    co_located = pose_root == mask_root
    schema_obj = _resolve_optional_pose_schema(
        pose_schema,
        pose_root if pose_root.is_dir() else pose_root.parent,
        mask_root if mask_root.is_dir() else mask_root.parent,
    )

    warnings_list: List[str] = []
    masks_by_frame, _image_sizes, mask_warnings = _load_masks_from_source(
        mask_root, start_frame=cfg.start_frame, end_frame=cfg.end_frame
    )
    warnings_list.extend(mask_warnings)

    # Load pose source (preserving LabelMe record handles when reading a LabelMe dir!).
    pose_fmt = normalize_pose_format(pose_format)
    if pose_fmt == "auto":
        pose_fmt = detect_pose_source_format(pose_root)

    is_labelme_pose = pose_root.is_dir() and pose_fmt in ("labelme_dir", "unknown")
    loaded_pose_records: List[Any] = []
    pose_store_backed: Dict[Path, Any] = {}
    external_pose_dataset: Optional[PoseDataset] = None
    poses_by_frame: Dict[int, List[_PoseRecord]] = {}

    if is_labelme_pose:
        loaded_pose_records, pose_store_backed = load_annotation_frames(
            pose_root, start_frame=cfg.start_frame, end_frame=cfg.end_frame
        )
        for rec in loaded_pose_records:
            f_poses = _extract_labelme_pose_records(rec.payload, pose_schema=schema_obj)
            if f_poses:
                poses_by_frame[int(rec.frame_number)] = f_poses
    else:
        external_pose_dataset = read_pose_dataset(
            pose_root,
            source_format=pose_fmt,
            video_path=video_path,
            pose_schema=schema_obj,
            shape_mode="points",
        )
        for fr in external_pose_dataset.frames:
            fnum = int(fr.frame_index)
            if cfg.start_frame is not None and fnum < cfg.start_frame:
                continue
            if cfg.end_frame is not None and fnum > cfg.end_frame:
                continue
            f_poses = [
                _PoseRecord(
                    pose_index=idx,
                    observed_pose_id=str(inst.instance_name or f"instance_{idx}"),
                    observed_group_id=inst.track_id,
                    keypoints=dict(inst.keypoints),
                    is_predicted=bool(inst.is_predicted),
                    score=inst.score,
                )
                for idx, inst in enumerate(fr.instances)
                if inst.keypoints
            ]
            if f_poses:
                poses_by_frame[fnum] = f_poses

    if not masks_by_frame:
        warnings_list.append(f"No Cutie whole-instance masks found in '{mask_root}'.")
    if not poses_by_frame:
        warnings_list.append(f"No pose keypoint instances found in '{pose_root}'.")

    canonical_mask_ids, explicit_mask_gids, fallback_mask_gids = (
        _resolve_canonical_mask_group_ids(masks_by_frame)
    )
    mask_health = _evaluate_cutie_mask_health(masks_by_frame, cfg)

    all_frames = sorted(set(masks_by_frame.keys()) | set(poses_by_frame.keys()))
    frame_records: List[FrameCorrectionRecord] = []
    for fnum in all_frames:
        frame_records.append(
            _match_frame_poses_to_masks(
                fnum,
                poses_by_frame.get(fnum, ()),
                masks_by_frame.get(fnum, ()),
                cfg=cfg,
                explicit_mask_gids=explicit_mask_gids,
                fallback_mask_gids=fallback_mask_gids,
                mask_health=mask_health.get(fnum),
            )
        )

    # Temporal flicker check & optional stabilization.
    frame_records = _stabilize_short_flickers(
        frame_records,
        cfg=cfg,
        explicit_mask_gids=explicit_mask_gids,
        fallback_mask_gids=fallback_mask_gids,
    )

    # Compose explicit human audit decisions (if any).
    applied_decisions: Tuple[AuditDecision, ...] = ()
    if decisions:
        frame_records, applied_decisions = _compose_human_decisions(
            frame_records,
            decisions,
            explicit_mask_gids=explicit_mask_gids,
            fallback_mask_gids=fallback_mask_gids,
        )

    audit_spans, switch_bouts_count = _build_audit_spans(frame_records, cfg=cfg)
    needs_review_spans = [s for s in audit_spans if s.kind == "needs_review"]

    # Summary statistics & review-burden quantification
    aligned_records = [
        r for r in frame_records if r.tier not in ("no_mask_frame", "no_pose_frame")
    ]
    frames_aligned = len(aligned_records)
    auto_verified = sum(1 for r in aligned_records if r.tier == "auto_verified")
    auto_corrected = sum(1 for r in aligned_records if r.tier == "auto_corrected")
    needs_review = sum(1 for r in aligned_records if r.tier == "needs_review")
    auto_handled = auto_verified + auto_corrected
    auto_handled_pct = (
        100.0 * float(auto_handled) / float(frames_aligned)
        if frames_aligned > 0
        else 100.0
    )
    review_burden_pct = (
        100.0 * float(needs_review) / float(frames_aligned)
        if frames_aligned > 0
        else 0.0
    )
    decisions_needed = len(needs_review_spans)
    compression_ratio = (
        float(frames_aligned) / float(max(1, decisions_needed))
        if frames_aligned > 0
        else 1.0
    )

    poses_scanned = sum(len(r.assignments) for r in aligned_records)
    poses_reassigned = sum(
        1 for r in aligned_records for a in r.assignments if a.changed
    )
    chimeras_flagged = sum(
        1 for r in aligned_records for a in r.assignments if "chimera_pose" in a.issues
    )
    chimeras_rescued = sum(
        len(a.keypoint_reassignments) for r in aligned_records for a in r.assignments
    )
    issue_counts: Counter[str] = Counter()
    for r in aligned_records:
        for code in r.issues:
            issue_counts[code] += 1

    # Optional apply / export
    updated_files = 0
    updated_shapes = 0
    resolved_output_str: Optional[str] = (
        str(Path(output_path).expanduser().resolve())
        if output_path is not None and str(output_path).strip()
        else None
    )
    frame_records_by_num = {r.frame_number: r for r in frame_records}

    if apply_changes:
        if is_labelme_pose:
            out_dir_path = (
                Path(output_path).expanduser().resolve()
                if output_path is not None and str(output_path).strip()
                else None
            )
            updated_files, updated_shapes = _apply_to_labelme_pose_dir(
                pose_root,
                frame_records_by_num,
                poses_by_frame,
                loaded_records=loaded_pose_records,
                store_backed=pose_store_backed,
                output_dir=out_dir_path,
                pose_schema=schema_obj,
                cfg=cfg,
                explicit_mask_gids=explicit_mask_gids,
                fallback_mask_gids=fallback_mask_gids,
            )
            resolved_output_str = str(out_dir_path or pose_root)
        elif external_pose_dataset is not None:
            if output_path is not None and str(output_path).strip():
                target_out = Path(output_path).expanduser().resolve()
            else:
                target_out = pose_root.with_name(f"{pose_root.stem}_cutie_corrected")
            updated_files, updated_shapes, resolved_output_str = (
                _export_corrected_pose_dataset(
                    external_pose_dataset,
                    frame_records_by_num,
                    output_path=target_out,
                    output_format=output_format,
                    pose_schema=schema_obj,
                    video_path=video_path,
                    cfg=cfg,
                    explicit_mask_gids=explicit_mask_gids,
                    fallback_mask_gids=fallback_mask_gids,
                )
            )

    resolved_report_str: Optional[str] = None
    result = CutiePoseIDCorrectionResult(
        mask_source=str(mask_root),
        pose_source=str(pose_root),
        output_path=resolved_output_str,
        dry_run=not apply_changes,
        co_located=co_located,
        config=cfg,
        total_frames_scanned=len(all_frames),
        frames_with_masks=len(masks_by_frame),
        frames_with_poses=len(poses_by_frame),
        frames_aligned=frames_aligned,
        auto_verified_frames=auto_verified,
        auto_corrected_frames=auto_corrected,
        needs_review_frames=needs_review,
        auto_handled_pct=auto_handled_pct,
        review_burden_pct=review_burden_pct,
        audit_decisions_needed=decisions_needed,
        review_compression_ratio=compression_ratio,
        pose_instances_scanned=poses_scanned,
        pose_instances_reassigned=poses_reassigned,
        id_switch_bouts_corrected=switch_bouts_count,
        chimera_instances_flagged=chimeras_flagged,
        issue_counts=dict(sorted(issue_counts.items())),
        canonical_mask_ids=canonical_mask_ids,
        audit_spans=audit_spans,
        frame_records=tuple(frame_records),
        decisions_applied=applied_decisions,
        updated_files=updated_files,
        updated_shapes=updated_shapes,
        report_path=None,
        warnings=tuple(warnings_list),
        chimera_keypoints_rescued=chimeras_rescued,
    )

    if report_path is not None and str(report_path).strip():
        rp = Path(report_path).expanduser().resolve()
        resolved_report_str = str(rp)
        payload = result.to_dict(include_frame_records=False)
        payload["report_path"] = resolved_report_str
        if provenance is not None:
            payload["provenance"] = dict(provenance)
        atomic_write_json(
            rp, payload, indent=2, ensure_ascii=False, trailing_newline=True
        )
        result = CutiePoseIDCorrectionResult(
            **{**result.__dict__, "report_path": resolved_report_str}
        )

    return result


def recompute_result_with_decisions(
    base_result: CutiePoseIDCorrectionResult,
    decisions: Sequence[AuditDecision],
) -> CutiePoseIDCorrectionResult:
    """Recompute effective frame records and summary counters in memory for live GUI audit previews.

    Note: ``base_result`` should be an unmodified dry-run result (without prior decisions baked in).
    """
    gid_votes: Dict[str, Counter[int]] = defaultdict(Counter)
    for rec in base_result.frame_records:
        for a in rec.assignments:
            if a.assigned_mask_id is not None and a.assigned_group_id is not None:
                gid_votes[a.assigned_mask_id][int(a.assigned_group_id)] += 1

    explicit_gids: Dict[str, Optional[int]] = {}
    used: set[int] = set()
    for mid in base_result.canonical_mask_ids:
        votes = gid_votes.get(mid)
        if votes:
            chosen = votes.most_common(1)[0][0]
            explicit_gids[mid] = int(chosen)
            used.add(int(chosen))
        else:
            explicit_gids[mid] = None

    fallback_gids: Dict[str, int] = {}
    next_gid = 1
    for mid in base_result.canonical_mask_ids:
        if explicit_gids[mid] is not None:
            fallback_gids[mid] = int(explicit_gids[mid])  # type: ignore[arg-type]
            continue
        m = _TRAILING_INT_RE.search(mid)
        if m is not None:
            cand = int(m.group(1))
            if cand >= 0 and cand not in used:
                fallback_gids[mid] = cand
                used.add(cand)
                continue
        while next_gid in used:
            next_gid += 1
        fallback_gids[mid] = next_gid
        used.add(next_gid)
        next_gid += 1

    updated_records, applied = _compose_human_decisions(
        list(base_result.frame_records),
        decisions,
        explicit_mask_gids=explicit_gids,
        fallback_mask_gids=fallback_gids,
    )
    aligned = [
        r for r in updated_records if r.tier not in ("no_mask_frame", "no_pose_frame")
    ]
    frames_aligned = len(aligned)
    auto_verified = sum(1 for r in aligned if r.tier == "auto_verified")
    auto_corrected = sum(1 for r in aligned if r.tier == "auto_corrected")
    needs_review = sum(1 for r in aligned if r.tier == "needs_review")
    auto_handled = auto_verified + auto_corrected
    auto_handled_pct = (
        100.0 * float(auto_handled) / float(frames_aligned)
        if frames_aligned > 0
        else 100.0
    )
    review_burden_pct = (
        100.0 * float(needs_review) / float(frames_aligned)
        if frames_aligned > 0
        else 0.0
    )
    poses_reassigned = sum(1 for r in aligned for a in r.assignments if a.changed)
    chimeras_flagged = sum(
        1 for r in aligned for a in r.assignments if "chimera_pose" in a.issues
    )
    chimeras_rescued = sum(
        len(a.keypoint_reassignments) for r in aligned for a in r.assignments
    )
    issue_counts: Counter[str] = Counter()
    for r in aligned:
        for code in r.issues:
            issue_counts[code] += 1

    records_by_num = {r.frame_number: r for r in updated_records}
    decided_span_ids: set[str] = set()
    for d in applied:
        if d.action in {"approve", "revert", "swap", "override"}:
            decided_span_ids.add(d.span_id)
        elif d.action == "rescue_chimera":
            has_collision = any(
                "chimera_rescue_collision" in records_by_num[fn].issues
                for fn in range(d.frame_start, d.frame_end + 1)
                if fn in records_by_num
            )
            if not has_collision:
                decided_span_ids.add(d.span_id)

    pending_decisions = sum(
        1
        for sp in base_result.audit_spans
        if sp.kind == "needs_review" and sp.span_id not in decided_span_ids
    )
    compression_ratio = (
        float(frames_aligned) / float(max(1, pending_decisions))
        if frames_aligned > 0
        else 1.0
    )
    return CutiePoseIDCorrectionResult(
        **{
            **base_result.__dict__,
            "auto_verified_frames": auto_verified,
            "auto_corrected_frames": auto_corrected,
            "needs_review_frames": needs_review,
            "auto_handled_pct": auto_handled_pct,
            "review_burden_pct": review_burden_pct,
            "audit_decisions_needed": pending_decisions,
            "review_compression_ratio": compression_ratio,
            "pose_instances_reassigned": poses_reassigned,
            "chimera_instances_flagged": chimeras_flagged,
            "chimera_keypoints_rescued": chimeras_rescued,
            "issue_counts": dict(sorted(issue_counts.items())),
            "frame_records": tuple(updated_records),
            "decisions_applied": applied,
        }
    )
