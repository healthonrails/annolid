"""Consensus, disagreement calibration, selective review, audit, and export for VLM Keypoint Draft."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import statistics
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_schema import PoseSchema, find_pose_schema_in_dir
from annolid.annotation.shape_identity import resolve_point_shape_identity
from annolid.services.vlm_keypoint_draft_types import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_DISAGREEMENT_CUTOFF,
    DisagreementCalibrationResult,
    FrameKeypointDraft,
    KeypointDraftSession,
    ReviewQueueItem,
    SESSION_FILENAME,
    VLMKeypointPrediction,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.zone_shapes import is_zone_shape_payload

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Multi-model consensus & disagreement flagging (Kawakita 2026 Methods)
# ---------------------------------------------------------------------------


def apply_multi_model_consensus(
    primary_preds: Mapping[str, VLMKeypointPrediction],
    verifier_preds_by_model: Mapping[str, Mapping[str, VLMKeypointPrediction]],
    *,
    reference_diagonal: float,
    disagreement_cutoff: float = DEFAULT_DISAGREEMENT_CUTOFF,
    consensus_mode: str = "primary",
) -> Dict[str, VLMKeypointPrediction]:
    """Compare primary predictions against secondary verifier VLMs.

    Measures Euclidean distance from primary to each verifier normalized by
    ``reference_diagonal`` (image diagonal, or crop diagonal when cropped).
    Following arXiv:2612.13460v1 Methods ("Using agreement among models to flag
    keypoints for review"), accepts primary only if every verifier returns valid
    coordinates within ``disagreement_cutoff``; otherwise flags for review.
    """
    diag = max(1.0, float(reference_diagonal))
    cutoff = max(0.0, float(disagreement_cutoff))
    mode = str(consensus_mode or "primary").strip().lower()

    merged: Dict[str, VLMKeypointPrediction] = {}
    for kp_name, primary in primary_preds.items():
        updated = VLMKeypointPrediction(
            name=primary.name,
            x=primary.x,
            y=primary.y,
            confidence=primary.confidence,
            visibility=primary.visibility,
            status=primary.status,
            notes=primary.notes,
            needs_review=primary.needs_review,
            review_reasons=list(primary.review_reasons),
            manual_verified=primary.manual_verified,
            raw_x=primary.raw_x,
            raw_y=primary.raw_y,
        )

        if not verifier_preds_by_model:
            merged[kp_name] = updated
            continue

        dists: Dict[str, Optional[float]] = {}
        valid_xs: List[float] = (
            [float(primary.x)] if primary.has_coords and primary.x is not None else []
        )
        valid_ys: List[float] = (
            [float(primary.y)] if primary.has_coords and primary.y is not None else []
        )
        missing_verifier = False
        max_dist: Optional[float] = None

        for v_label, v_map in verifier_preds_by_model.items():
            v_pred = v_map.get(kp_name)
            if v_pred is None or not v_pred.has_coords:
                dists[v_label] = None
                if primary.has_coords:
                    missing_verifier = True
                continue
            assert v_pred.x is not None and v_pred.y is not None
            valid_xs.append(float(v_pred.x))
            valid_ys.append(float(v_pred.y))
            if primary.has_coords and primary.x is not None and primary.y is not None:
                d_norm = (
                    math.hypot(
                        float(primary.x) - float(v_pred.x),
                        float(primary.y) - float(v_pred.y),
                    )
                    / diag
                )
                dists[v_label] = d_norm
                if max_dist is None or d_norm > max_dist:
                    max_dist = d_norm
            else:
                dists[v_label] = None

        updated.verifier_distances_norm = dists
        updated.disagreement_norm = max_dist

        if primary.has_coords:
            if missing_verifier and "verifier_missing" not in updated.review_reasons:
                updated.review_reasons.append("verifier_missing")
                updated.needs_review = True
            if (
                max_dist is not None
                and cutoff > 0.0
                and max_dist > cutoff
                and "model_disagreement" not in updated.review_reasons
            ):
                updated.review_reasons.append("model_disagreement")
                updated.needs_review = True
        elif valid_xs and valid_ys:
            # Primary missed a landmark that verifier(s) found -> flag for review.
            if "verifier_found_missing_primary" not in updated.review_reasons:
                updated.review_reasons.append("verifier_found_missing_primary")
                updated.needs_review = True

        if mode == "median" and len(valid_xs) >= 2 and len(valid_ys) >= 2:
            updated.x = float(statistics.median(valid_xs))
            updated.y = float(statistics.median(valid_ys))
            if updated.visibility == int(KeypointVisibility.MISSING):
                updated.visibility = int(KeypointVisibility.VISIBLE)
                updated.status = "visible"

        merged[kp_name] = updated

    return merged


def calibrate_disagreement_cutoff(
    records: Sequence[Mapping[str, Any]],
    *,
    target_precision: float = 0.95,
    min_accepted: int = 30,
    min_groups: int = 1,
) -> DisagreementCalibrationResult:
    """Choose largest normalized disagreement cutoff achieving ``target_precision``.

    Implements the paper's cutoff selection rule (arXiv:2612.13460v1, Methods):
    each record supplies ``disagreement_norm`` (float or None if any verifier was
    missing), ``correct`` (bool or 0..1 score by PCK@10%), and optional ``group``.
    """
    target = max(0.0, min(1.0, float(target_precision)))
    eligible = [
        {
            "d": float(r["disagreement_norm"]),
            "correct": float(r["correct"]),
            "group": str(r.get("group") or "default"),
        }
        for r in records
        if r.get("disagreement_norm") is not None
        and math.isfinite(float(r["disagreement_norm"]))
        and r.get("correct") is not None
    ]
    total = len(eligible)
    if total == 0:
        return DisagreementCalibrationResult(
            calibrated_cutoff=None,
            target_precision=target,
            achieved_precision=0.0,
            accepted_count=0,
            total_eligible=0,
            coverage=0.0,
            min_accepted_required=int(min_accepted),
            qualified=False,
            note="No keypoints with complete primary + verifier predictions.",
        )

    unique_cutoffs = sorted({item["d"] for item in eligible}, reverse=True)
    for cand in unique_cutoffs:
        accepted = [item for item in eligible if item["d"] <= cand]
        n_acc = len(accepted)
        if n_acc < int(min_accepted):
            continue
        groups_present = {item["group"] for item in accepted}
        if len(groups_present) < int(min_groups):
            continue
        prec = sum(item["correct"] for item in accepted) / float(n_acc)
        if prec >= target:
            return DisagreementCalibrationResult(
                calibrated_cutoff=float(cand),
                target_precision=target,
                achieved_precision=float(prec),
                accepted_count=n_acc,
                total_eligible=total,
                coverage=n_acc / float(total),
                min_accepted_required=int(min_accepted),
                qualified=True,
                note=f"Selected cutoff {cand:.4f} retaining {n_acc}/{total} keypoints at {prec:.1%} PCK@10%.",
            )

    overall_prec = sum(item["correct"] for item in eligible) / float(total)
    return DisagreementCalibrationResult(
        calibrated_cutoff=None,
        target_precision=target,
        achieved_precision=float(overall_prec),
        accepted_count=0,
        total_eligible=total,
        coverage=0.0,
        min_accepted_required=int(min_accepted),
        qualified=False,
        note=(
            f"No cutoff met target precision {target:.1%} with >= {int(min_accepted)} "
            f"accepted keypoints across >= {int(min_groups)} group(s)."
        ),
    )


# ---------------------------------------------------------------------------
# Selective Review Queue & Verification Sync
# ---------------------------------------------------------------------------


def compute_composite_uncertainty_scores(
    frames: Iterable[FrameKeypointDraft],
    *,
    confidence_weight: float = 0.40,
    disagreement_weight: float = 0.30,
    thinking_weight: float = 0.30,
) -> Dict[Tuple[int, str, str], float]:
    """Compute percentile-rank composite uncertainty combining confidence, disagreement, and thinking tokens.

    Empirically validated on Caltech MARS with Antigravity Neon: combining the zero-cost
    ``thinking_tokens`` side-channel with verbalized confidence and multi-scale/verifier
    disagreement improves error-detection AUROC and 20%-review accuracy over any single signal.
    Mutates each eligible ``VLMKeypointPrediction.composite_uncertainty`` in place and
    returns ``{(frame_index, instance_label, keypoint_name): score}`` in ``[0, 1]``.
    """
    entries: List[
        Tuple[Tuple[int, str, str], VLMKeypointPrediction, float, float, float]
    ] = []
    for frame in frames:
        if frame.status != "completed":
            continue
        frame_thinks = [
            float(u.thinking_tokens)
            for u in frame.usages
            if getattr(u, "thinking_tokens", None) is not None
        ]
        mean_think = (
            sum(frame_thinks) / float(len(frame_thinks)) if frame_thinks else 0.0
        )
        for inst in frame.instances:
            for kp_name, pred in inst.keypoints.items():
                u_conf = (
                    1.0 - float(pred.confidence)
                    if pred.confidence is not None
                    else (1.0 if not pred.has_coords else 0.5)
                )
                dis = (
                    float(pred.disagreement_norm)
                    if pred.disagreement_norm is not None
                    else (
                        float(pred.multiscale_disagreement)
                        if pred.multiscale_disagreement is not None
                        else 0.0
                    )
                )
                entries.append(
                    (
                        (
                            int(frame.frame_index),
                            str(inst.instance_label),
                            str(kp_name),
                        ),
                        pred,
                        u_conf,
                        dis,
                        mean_think,
                    )
                )

    if not entries:
        return {}

    def _rank01(values: Sequence[float]) -> List[float]:
        n = len(values)
        if n <= 1:
            return [0.0] * n
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) / float(n - 1)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        return ranks

    has_dis = any(e[3] > 0.0 for e in entries)
    has_think = any(e[4] > 0.0 for e in entries)
    w_c = max(0.0, float(confidence_weight))
    w_d = max(0.0, float(disagreement_weight)) if has_dis else 0.0
    w_t = max(0.0, float(thinking_weight)) if has_think else 0.0
    w_sum = w_c + w_d + w_t
    if w_sum <= 0.0:
        w_c, w_d, w_t, w_sum = 1.0, 0.0, 0.0, 1.0

    r_c = _rank01([e[2] for e in entries])
    r_d = _rank01([e[3] for e in entries]) if has_dis else [0.0] * len(entries)
    r_t = _rank01([e[4] for e in entries]) if has_think else [0.0] * len(entries)

    out: Dict[Tuple[int, str, str], float] = {}
    for idx, (key, pred, _uc, _ud, _ut) in enumerate(entries):
        score = round(
            (w_c * r_c[idx] + w_d * r_d[idx] + w_t * r_t[idx]) / w_sum,
            4,
        )
        pred.composite_uncertainty = score
        out[key] = score
    return out


def build_review_queue(
    frames: Iterable[FrameKeypointDraft],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    disagreement_cutoff: float = DEFAULT_DISAGREEMENT_CUTOFF,
    only_flagged: bool = True,
    include_verified: bool = False,
) -> List[ReviewQueueItem]:
    """Build a prioritized selective-review queue (lowest confidence / highest disagreement first)."""
    thr = max(0.0, min(1.0, float(confidence_threshold)))
    cut = max(0.0, float(disagreement_cutoff))
    queue: List[ReviewQueueItem] = []

    for frame in frames:
        if frame.status != "completed":
            continue
        for inst in frame.instances:
            for kp_name, pred in inst.keypoints.items():
                if pred.manual_verified and not include_verified:
                    continue

                reasons: List[str] = [
                    r
                    for r in pred.review_reasons
                    if r not in {"low_confidence", "model_disagreement"}
                ]
                if not pred.manual_verified:
                    if pred.confidence is not None and pred.confidence < thr:
                        reasons.append("low_confidence")
                    if (
                        pred.disagreement_norm is not None
                        and cut > 0.0
                        and pred.disagreement_norm > cut
                    ):
                        reasons.append("model_disagreement")
                    if (
                        not pred.has_coords
                        and "missing_prediction" not in reasons
                        and pred.status == "missing"
                    ):
                        reasons.append("missing_prediction")

                flagged = bool(reasons) and not pred.manual_verified
                if only_flagged and not flagged:
                    continue

                # Higher priority_score -> review earlier.
                conf_risk = (
                    (1.0 - float(pred.confidence))
                    if pred.confidence is not None
                    else (1.0 if not pred.has_coords else 0.5)
                )
                dis_norm = (
                    pred.disagreement_norm
                    if pred.disagreement_norm is not None
                    else pred.multiscale_disagreement
                )
                dis_risk = (
                    min(1.0, float(dis_norm) / max(cut, 1e-4))
                    if dis_norm is not None and cut > 0.0
                    else 0.0
                )
                comp_bonus = (
                    0.5 * float(pred.composite_uncertainty)
                    if pred.composite_uncertainty is not None
                    else 0.0
                )
                missing_bonus = 0.5 if not pred.has_coords else 0.0
                priority = conf_risk + dis_risk + comp_bonus + missing_bonus
                if pred.manual_verified:
                    priority = -1.0

                queue.append(
                    ReviewQueueItem(
                        frame_index=int(frame.frame_index),
                        image_path=frame.image_path,
                        json_path=frame.json_path,
                        instance_label=inst.instance_label,
                        keypoint_name=kp_name,
                        x=pred.x,
                        y=pred.y,
                        confidence=pred.confidence,
                        disagreement_norm=pred.disagreement_norm,
                        visibility=int(pred.visibility),
                        status=pred.status,
                        needs_review=flagged,
                        manual_verified=bool(pred.manual_verified),
                        review_reasons=tuple(dict.fromkeys(reasons)),
                        priority_score=priority,
                    )
                )

    queue.sort(
        key=lambda item: (
            not item.needs_review,
            -item.priority_score,
            item.frame_index,
            item.instance_label,
            item.keypoint_name,
        )
    )
    return queue


def sync_session_with_labelme_dir(session: KeypointDraftSession) -> int:
    """Refresh session keypoint coordinates and manual-verified status from disk JSONs."""
    schema: Optional[PoseSchema] = None
    if session.pose_schema_path and Path(session.pose_schema_path).is_file():
        try:
            schema = PoseSchema.load(session.pose_schema_path)
        except Exception:
            schema = None

    updated_count = 0
    for frame in session.frames.values():
        jpath = Path(frame.json_path) if frame.json_path else None
        if jpath is None or not jpath.is_file():
            continue
        try:
            payload = load_labelme_json(jpath)
        except Exception:
            continue
        if not isinstance(payload, Mapping):
            continue
        payload_inst = str(payload.get("instance_label") or "").strip()
        disk_map: Dict[Tuple[str, str], Mapping[str, Any]] = {}
        for sh in payload.get("shapes") or []:
            if not isinstance(sh, Mapping):
                continue
            if str(sh.get("shape_type") or "").strip().lower() != "point":
                continue
            inst_name, kp_name, _gid = resolve_point_shape_identity(
                sh, payload_instance=payload_inst, pose_schema=schema
            )
            disk_map[(inst_name.strip().lower(), kp_name.strip().lower())] = sh

        for inst in frame.instances:
            inst_l = inst.instance_label.strip().lower()
            for kp_name, pred in inst.keypoints.items():
                sh = disk_map.get((inst_l, kp_name.strip().lower()))
                if sh is None and len(frame.instances) == 1:
                    for (_di, dk), candidate in disk_map.items():
                        if dk == kp_name.strip().lower():
                            sh = candidate
                            break
                if sh is None:
                    continue
                pts = sh.get("points") or []
                if (
                    isinstance(pts, list)
                    and pts
                    and isinstance(pts[0], (list, tuple))
                    and len(pts[0]) >= 2
                ):
                    nx, ny = float(pts[0][0]), float(pts[0][1])
                    if (
                        pred.x is None
                        or pred.y is None
                        or abs(nx - pred.x) > 1e-3
                        or abs(ny - pred.y) > 1e-3
                    ):
                        pred.x = nx
                        pred.y = ny
                        updated_count += 1
                vis = visibility_from_labelme_shape(sh)
                if vis is not None:
                    pred.visibility = int(vis)
                from annolid.services.vlm_keypoint_draft import (
                    is_shape_manually_verified,
                )

                if is_shape_manually_verified(sh) and not pred.manual_verified:
                    pred.manual_verified = True
                    pred.needs_review = False
                    pred.review_reasons = []
                    updated_count += 1
    return updated_count


def mark_session_keypoint_verified(
    session: KeypointDraftSession,
    *,
    frame_key_or_image: str,
    instance_label: str,
    keypoint_name: str,
    new_xy: Optional[Tuple[float, float]] = None,
) -> bool:
    """Mark one keypoint manually verified in both the session manifest and its LabelMe JSON."""
    frame = session.frames.get(frame_key_or_image)
    if frame is None:
        target_name = Path(frame_key_or_image).name
        frame = session.frames.get(target_name)
    if frame is None:
        return False

    updated = False
    for inst in frame.instances:
        if inst.instance_label.strip().lower() != instance_label.strip().lower():
            continue
        pred = inst.keypoints.get(keypoint_name)
        if pred is None:
            continue
        if new_xy is not None:
            pred.x = float(new_xy[0])
            pred.y = float(new_xy[1])
            if pred.visibility == int(KeypointVisibility.MISSING):
                pred.visibility = int(KeypointVisibility.VISIBLE)
                pred.status = "visible"
        pred.manual_verified = True
        pred.needs_review = False
        pred.review_reasons = []
        updated = True

    if updated and frame.json_path and Path(frame.json_path).is_file():
        jpath = Path(frame.json_path)
        payload = load_labelme_json(jpath)
        if isinstance(payload, dict):
            payload_inst = str(payload.get("instance_label") or "").strip()
            for sh in payload.get("shapes") or []:
                if not isinstance(sh, dict):
                    continue
                if str(sh.get("shape_type") or "").strip().lower() != "point":
                    continue
                inst_n, kp_n, _gid = resolve_point_shape_identity(
                    sh, payload_instance=payload_inst, pose_schema=None
                )
                if kp_n.strip().lower() != keypoint_name.strip().lower():
                    continue
                if (
                    len(frame.instances) > 1
                    and inst_n.strip().lower() != instance_label.strip().lower()
                ):
                    continue
                if new_xy is not None:
                    sh["points"] = [
                        [round(float(new_xy[0]), 3), round(float(new_xy[1]), 3)]
                    ]
                from annolid.services.vlm_keypoint_draft import (
                    mark_shape_manually_verified,
                )

                mark_shape_manually_verified(sh)
            atomic_write_json(jpath, payload, indent=2)
        session.save()
    return updated


# ---------------------------------------------------------------------------
# Benchmark Evaluation, Calibration & Selective-Review Simulation
# ---------------------------------------------------------------------------


def _compute_reference_length(
    ref_keypoints: Mapping[str, Tuple[float, float]],
    *,
    nose_key: str = "nose",
    tail_base_keys: Sequence[str] = ("tail_base", "root_of_tail", "root_tail"),
) -> Optional[float]:
    lower_map = {k.lower(): v for k, v in ref_keypoints.items()}
    nose_pt = lower_map.get(nose_key.lower())
    tail_pt = None
    for tk in tail_base_keys:
        if tk.lower() in lower_map:
            tail_pt = lower_map[tk.lower()]
            break
    if nose_pt is not None and tail_pt is not None:
        dist = math.hypot(nose_pt[0] - tail_pt[0], nose_pt[1] - tail_pt[1])
        if dist > 1e-3:
            return dist
    if len(ref_keypoints) >= 2:
        xs = [pt[0] for pt in ref_keypoints.values()]
        ys = [pt[1] for pt in ref_keypoints.values()]
        area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
        return math.sqrt(area)
    return None


def _extract_keypoint_records_from_payload(
    payload: Mapping[str, Any],
    *,
    pose_schema: Optional[PoseSchema],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return {}
    payload_inst = str(payload.get("instance_label") or "").strip() or "animal"
    frame_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sh in shapes:
        if not isinstance(sh, Mapping) or is_zone_shape_payload(sh):
            continue
        if str(sh.get("shape_type") or "").strip().lower() != "point":
            continue
        vis = visibility_from_labelme_shape(sh)
        if vis is not None and int(vis) <= int(KeypointVisibility.MISSING):
            continue
        pts = sh.get("points") or []
        if not pts or not isinstance(pts[0], (list, tuple)) or len(pts[0]) < 2:
            continue
        try:
            x, y = float(pts[0][0]), float(pts[0][1])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        inst_n, kp_n, _gid = resolve_point_shape_identity(
            sh, payload_instance=payload_inst, pose_schema=pose_schema
        )
        if not kp_n:
            continue
        inst_key = (inst_n or payload_inst).strip().lower()
        kp_key = kp_n.strip().lower()
        from annolid.services.vlm_keypoint_draft import _parse_confidence_value

        conf = _parse_confidence_value(
            sh.get("vlm_confidence")
            if sh.get("vlm_confidence") is not None
            else sh.get("score")
        )
        raw_dis = sh.get("vlm_disagreement_norm")
        dis = float(raw_dis) if raw_dis is not None else None
        frame_map.setdefault(inst_key, {})[kp_key] = {
            "x": x,
            "y": y,
            "kp_name": kp_n,
            "confidence": conf,
            "disagreement_norm": dis,
        }
    return frame_map


def _load_labelme_keypoint_records(
    directory: str | Path,
    *,
    pose_schema: Optional[PoseSchema] = None,
) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
    """Load ``{frame_key: {instance_lower: {kp_lower: {x, y, score, disagreement_norm}}}}``.

    Reads both ``AnnotationStore`` (``*_annotations.ndjson``) and per-frame disk
    ``.json`` files, with per-frame ``.json`` taking precedence as manual overrides.
    """
    root = Path(directory).expanduser().resolve()
    schema = pose_schema
    if schema is None:
        found = find_pose_schema_in_dir(root)
        if found is not None:
            try:
                schema = PoseSchema.load(found)
            except Exception:
                schema = None

    out: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    # 1. Load AnnotationStore (*_annotations.ndjson) records first.
    for store_path in sorted(root.glob("*_annotations.ndjson")):
        try:
            store = AnnotationStore(store_path)
            for fidx in sorted(store.iter_frames()):
                rec = store.get_frame(fidx)
                if not isinstance(rec, Mapping):
                    continue
                frame_map = _extract_keypoint_records_from_payload(
                    rec, pose_schema=schema
                )
                if frame_map:
                    out[f"{int(fidx):09d}"] = frame_map
        except Exception as exc:
            logger.warning("Could not read AnnotationStore %s: %s", store_path, exc)

    # 2. Overlay per-frame disk .json files (manual seeds / direct edits take precedence).
    for jpath in sorted(root.glob("*.json")):
        lower = jpath.name.lower()
        if lower in {
            "pose_schema.json",
            "pose_schema_user.json",
            "project.annolid.json",
            SESSION_FILENAME,
        }:
            continue
        try:
            payload = load_labelme_json(jpath)
        except Exception:
            continue
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("shapes"), list
        ):
            continue
        frame_map = _extract_keypoint_records_from_payload(payload, pose_schema=schema)
        if frame_map:
            out[jpath.stem] = frame_map
    return out


def evaluate_vlm_draft_against_reference(
    draft_dir: str | Path,
    reference_dir: str | Path,
    *,
    pose_schema: Optional[PoseSchema] = None,
    pck_thresholds: Sequence[float] = (0.05, 0.10, 0.20),
    review_fraction: float = 0.20,
    target_calibration_precision: float = 0.95,
    min_calibration_accepted: int = 10,
) -> Dict[str, Any]:
    """Evaluate VLM-drafted annotations against human reference LabelMe labels.

    Computes PCK@5%/10%/20%, mean & median pixel error overall and per keypoint,
    5-bin confidence calibration, Brier score, simulated selective-review PCK
    gains (confidence-guided vs. disagreement-guided vs. random), and optional
    disagreement-cutoff calibration.
    """
    draft_map = _load_labelme_keypoint_records(draft_dir, pose_schema=pose_schema)
    ref_map = _load_labelme_keypoint_records(reference_dir, pose_schema=pose_schema)

    comparisons: List[Dict[str, Any]] = []
    per_kp_errors: Dict[str, List[float]] = {}
    per_kp_correct10: Dict[str, List[float]] = {}

    for stem, ref_instances in sorted(ref_map.items()):
        pred_instances = draft_map.get(stem, {})
        for inst_key, ref_kps in ref_instances.items():
            ref_coords = {k: (v["x"], v["y"]) for k, v in ref_kps.items()}
            ref_len = _compute_reference_length(ref_coords)
            if ref_len is None or ref_len <= 0.0:
                continue

            pred_kps = pred_instances.get(inst_key)
            if (
                pred_kps is None
                and len(ref_instances) == 1
                and len(pred_instances) == 1
            ):
                pred_kps = next(iter(pred_instances.values()))
            pred_kps = pred_kps or {}

            for kp_key, ref_rec in ref_kps.items():
                kp_label = str(ref_rec["kp_name"])
                pred_rec = pred_kps.get(kp_key)
                if pred_rec is None:
                    comparisons.append(
                        {
                            "frame": stem,
                            "group": stem,
                            "instance": inst_key,
                            "keypoint": kp_label,
                            "valid": False,
                            "pixel_error": None,
                            "norm_error": None,
                            "correct_10": 0.0,
                            "confidence": None,
                            "disagreement_norm": None,
                        }
                    )
                    per_kp_correct10.setdefault(kp_label, []).append(0.0)
                    continue

                err_px = math.hypot(
                    float(pred_rec["x"]) - float(ref_rec["x"]),
                    float(pred_rec["y"]) - float(ref_rec["y"]),
                )
                norm_err = err_px / ref_len
                c10 = 1.0 if norm_err <= 0.10 else 0.0
                comparisons.append(
                    {
                        "frame": stem,
                        "group": stem,
                        "instance": inst_key,
                        "keypoint": kp_label,
                        "valid": True,
                        "pixel_error": err_px,
                        "norm_error": norm_err,
                        "correct_10": c10,
                        "confidence": pred_rec.get("confidence"),
                        "disagreement_norm": pred_rec.get("disagreement_norm"),
                    }
                )
                per_kp_errors.setdefault(kp_label, []).append(err_px)
                per_kp_correct10.setdefault(kp_label, []).append(c10)

    n_total = len(comparisons)
    if n_total == 0:
        return {
            "total_keypoints": 0,
            "valid_keypoints": 0,
            "valid_rate": 0.0,
            "pck": {},
            "mean_pixel_error": None,
            "median_pixel_error": None,
            "per_keypoint": {},
            "calibration_bins": [],
            "brier_score": None,
            "selective_review": {},
            "disagreement_calibration": None,
        }

    valid_items = [c for c in comparisons if c["valid"]]
    pck_scores: Dict[str, float] = {}
    for thr in pck_thresholds:
        label = f"PCK@{int(round(float(thr) * 100))}%"
        hits = sum(
            1 for c in comparisons if c["valid"] and c["norm_error"] <= float(thr)
        )
        pck_scores[label] = round(hits / float(n_total), 4)

    all_px = [float(c["pixel_error"]) for c in valid_items]
    mean_px = round(sum(all_px) / len(all_px), 3) if all_px else None
    median_px = round(float(statistics.median(all_px)), 3) if all_px else None

    per_kp_summary: Dict[str, Dict[str, Any]] = {}
    for kp_label, c_vals in sorted(per_kp_correct10.items()):
        errs = per_kp_errors.get(kp_label, [])
        per_kp_summary[kp_label] = {
            "count": len(c_vals),
            "valid_count": len(errs),
            "pck_10": round(sum(c_vals) / len(c_vals), 4) if c_vals else 0.0,
            "mean_pixel_error": round(sum(errs) / len(errs), 3) if errs else None,
            "median_pixel_error": round(float(statistics.median(errs)), 3)
            if errs
            else None,
        }

    # 5 equal-width calibration bins + Brier score (paper Fig. 2b & Methods).
    conf_items = [c for c in valid_items if c["confidence"] is not None]
    bins: List[Dict[str, Any]] = []
    brier: Optional[float] = None
    ece: Optional[float] = None
    if conf_items:
        brier = round(
            sum(
                (float(c["confidence"]) - float(c["correct_10"])) ** 2
                for c in conf_items
            )
            / float(len(conf_items)),
            5,
        )
        ece_acc = 0.0
        for b_idx in range(5):
            lo = b_idx * 0.2
            hi = (b_idx + 1) * 0.2
            if b_idx < 4:
                bucket = [c for c in conf_items if lo <= float(c["confidence"]) < hi]
            else:
                bucket = [c for c in conf_items if lo <= float(c["confidence"]) <= hi]
            if not bucket:
                continue
            mean_conf = sum(float(c["confidence"]) for c in bucket) / float(len(bucket))
            obs_acc = sum(float(c["correct_10"]) for c in bucket) / float(len(bucket))
            ece_acc += (len(bucket) / float(len(conf_items))) * abs(mean_conf - obs_acc)
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": len(bucket),
                    "share": round(len(bucket) / float(len(conf_items)), 4),
                    "mean_confidence": round(mean_conf, 4),
                    "observed_pck_10": round(obs_acc, 4),
                }
            )
        ece = round(ece_acc, 5)

    # Simulated selective review: correcting top-k% lowest confidence vs highest disagreement vs random.
    frac = max(0.0, min(1.0, float(review_fraction)))
    selective_review: Dict[str, Any] = {"review_fraction": frac}
    if conf_items:
        k = max(1, int(round(len(conf_items) * frac))) if frac > 0 else 0
        base_acc = sum(float(c["correct_10"]) for c in conf_items) / float(
            len(conf_items)
        )
        # Expected accuracy after randomly reviewing k items (fixing any error reviewed).
        random_acc = base_acc + (k / float(len(conf_items))) * (1.0 - base_acc)
        sorted_by_conf = sorted(conf_items, key=lambda c: float(c["confidence"]))
        fixed_conf = sum(1.0 - float(c["correct_10"]) for c in sorted_by_conf[:k])
        conf_acc = base_acc + fixed_conf / float(len(conf_items))
        selective_review.update(
            {
                "n_scored_confidence": len(conf_items),
                "baseline_pck_10": round(base_acc, 4),
                "random_review_pck_10": round(random_acc, 4),
                "confidence_review_pck_10": round(conf_acc, 4),
                "confidence_gain_vs_random_pp": round(
                    (conf_acc - random_acc) * 100.0, 2
                ),
            }
        )

    dis_items = [c for c in valid_items if c["disagreement_norm"] is not None]
    dis_calib = None
    if dis_items:
        k_d = max(1, int(round(len(dis_items) * frac))) if frac > 0 else 0
        base_d = sum(float(c["correct_10"]) for c in dis_items) / float(len(dis_items))
        rand_d = base_d + (k_d / float(len(dis_items))) * (1.0 - base_d)
        sorted_by_dis = sorted(
            dis_items, key=lambda c: float(c["disagreement_norm"]), reverse=True
        )
        fixed_dis = sum(1.0 - float(c["correct_10"]) for c in sorted_by_dis[:k_d])
        dis_acc = base_d + fixed_dis / float(len(dis_items))
        selective_review.update(
            {
                "n_scored_disagreement": len(dis_items),
                "disagreement_review_pck_10": round(dis_acc, 4),
                "disagreement_gain_vs_random_pp": round((dis_acc - rand_d) * 100.0, 2),
            }
        )
        dis_calib = calibrate_disagreement_cutoff(
            [
                {
                    "disagreement_norm": c["disagreement_norm"],
                    "correct": c["correct_10"],
                    "group": c["group"],
                }
                for c in dis_items
            ],
            target_precision=target_calibration_precision,
            min_accepted=min_calibration_accepted,
        ).to_dict()

    return {
        "total_keypoints": n_total,
        "valid_keypoints": len(valid_items),
        "valid_rate": round(len(valid_items) / float(n_total), 4),
        "pck": pck_scores,
        "mean_pixel_error": mean_px,
        "median_pixel_error": median_px,
        "per_keypoint": per_kp_summary,
        "calibration_bins": bins,
        "brier_score": brier,
        "ece": ece,
        "selective_review": selective_review,
        "disagreement_calibration": dis_calib,
    }


# ---------------------------------------------------------------------------
# Export bridge (DeepLabCut CSV/H5/Training Project, SLEAP .slp, COCO)
# ---------------------------------------------------------------------------


def export_keypoint_draft_dataset(
    draft_dir: str | Path,
    output_path: str | Path,
    *,
    target_format: str = "deeplabcut_project",
    pose_schema_path: Optional[str | Path] = None,
    video_path: Optional[str | Path] = None,
    scorer: str = "AnnolidVLMDraft",
    include_occluded: bool = True,
    exclude_unverified_flagged: bool = False,
    embed_images: bool = False,
    copy_images: bool = True,
) -> Dict[str, Any]:
    """Export drafted/verified LabelMe keypoints to DeepLabCut, SLEAP, or COCO."""
    from annolid.annotation.pose_interop.converters import export_pose_dataset

    fmt_raw = str(target_format or "deeplabcut_project").strip().lower()
    if fmt_raw in {
        "deeplabcut_training",
        "deeplabcut-training",
        "dlc-training",
        "dlc_training",
    }:
        fmt_raw = "deeplabcut_project"

    src = Path(draft_dir).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()

    needs_staging = bool(exclude_unverified_flagged or not include_occluded)
    if not needs_staging:
        return export_pose_dataset(
            src,
            out,
            target_format=fmt_raw,
            source_format="labelme_dir",
            pose_schema=pose_schema_path,
            video_path=video_path,
            scorer=scorer,
            copy_images=copy_images,
            embed_images=embed_images,
            shape_mode="points",
        )

    # Filter out unverified flagged VLM points (or occluded points) into a clean staging directory,
    # handling both AnnotationStore (*_annotations.ndjson) and per-frame disk .json files.
    def _filter_payload_shapes(payload_in: Mapping[str, Any]) -> Dict[str, Any]:
        out_payload = dict(payload_in)
        filtered_shapes = []
        for sh in out_payload.get("shapes") or []:
            if not isinstance(sh, Mapping):
                continue
            flags = sh.get("flags") if isinstance(sh.get("flags"), Mapping) else {}
            is_pt = str(sh.get("shape_type") or "").strip().lower() == "point"
            if (
                exclude_unverified_flagged
                and is_pt
                and bool(flags.get("vlm_needs_review"))
                and not bool(flags.get("vlm_manual_verified"))
            ):
                continue
            if not include_occluded and is_pt:
                vis = visibility_from_labelme_shape(sh)
                if vis is not None and int(vis) == int(KeypointVisibility.OCCLUDED):
                    continue
            filtered_shapes.append(dict(sh))
        out_payload["shapes"] = filtered_shapes
        return out_payload

    with tempfile.TemporaryDirectory(prefix="annolid_vlm_export_") as tmp_dir:
        stage = Path(tmp_dir)
        # 1. Materialize filtered AnnotationStore frames first (disk JSONs override below).
        for store_path in sorted(src.glob("*_annotations.ndjson")):
            try:
                store = AnnotationStore(store_path)
                for fidx in sorted(store.iter_frames()):
                    rec = store.get_frame(fidx)
                    if not isinstance(rec, Mapping):
                        continue
                    atomic_write_json(
                        stage / f"{int(fidx):09d}.json",
                        _filter_payload_shapes(rec),
                        indent=2,
                    )
            except Exception as exc:
                logger.warning(
                    "Could not read AnnotationStore %s during export: %s",
                    store_path,
                    exc,
                )

        # 2. Copy/link sidecar assets and write filtered per-frame JSONs (overriding NDJSON).
        for item in src.iterdir():
            if not item.is_file():
                continue
            if item.name == SESSION_FILENAME or item.name.endswith(
                "_annotations.ndjson"
            ):
                continue
            if item.suffix.lower() != ".json":
                # Symlink or copy sidecar images so DLC/SLEAP training export resolves them.
                dst = stage / item.name
                try:
                    dst.symlink_to(item)
                except OSError:
                    import shutil

                    shutil.copy2(item, dst)
                continue
            if item.name.lower().startswith("pose_schema"):
                atomic_write_json(
                    stage / item.name,
                    json.loads(item.read_text(encoding="utf-8")),
                    indent=2,
                )
                continue
            try:
                payload = load_labelme_json(item)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            atomic_write_json(
                stage / item.name, _filter_payload_shapes(payload), indent=2
            )

        return export_pose_dataset(
            stage,
            out,
            target_format=fmt_raw,
            source_format="labelme_dir",
            pose_schema=pose_schema_path,
            video_path=video_path,
            scorer=scorer,
            copy_images=copy_images,
            embed_images=embed_images,
            shape_mode="points",
        )
