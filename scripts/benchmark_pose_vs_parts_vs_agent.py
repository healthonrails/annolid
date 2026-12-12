#!/usr/bin/env python3
"""Empirical test of 'Should We Estimate Pose at All?' across OFT_54, Caltech MARS, and CalMS21.

Uses Annolid's extracted ``vlm_benchmark_kit`` and ``perception_router`` to compare:
1. Sparse Pose / Geometry-Only classifiers
2. Body-Part / Instance Mask geometry & Cutie-Rescued Pose
3. Direct Pose-Free Multimodal VLM Agents (Annolid 3x3 chronological frame grids)
4. Telemetry-Grounded Hybrid VLM Agents & Uncertainty-Gated Dual-System Routing

Datasets (all real footage already in Annolid):
- Experiment A: ``OFT_54.mp4`` (32 real 1-s 3x3 frame grids across walking,
  supported_rearing, unsupported_rearing, grooming).
- Experiment B: Caltech MARS ``mars_eval_400`` (200 frames / 400 mice across
  standard_separated, close_social, head_implant, curled_compact + 32-frame live
  VLM zero-shot & telemetry-grounded regime benchmark).
- Experiment C: CalMS21 ``mouse083_task1_annotator1.mp4`` (4,881 real frames of
  dyadic resident-intruder social interaction comparing raw FastPose vs Cutie-rescued
  pose ethogram corruption + 24 real 1-s 3x3 dyadic social interaction windows).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.core.media.video import build_segment_frame_grid  # noqa: E402
from annolid.services.perception_router import (  # noqa: E402
    SegmentTelemetry,
    build_telemetry_grounded_behavior_prompt,
    route_segments_dual_system,
)
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    run_agy_vision_json,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402

OFT54_WORK = Path("output/videos/agent_behavior_labeling_oft54/work")
MARS_EVAL = Path("output/caltech_mars_top/mars_eval_400")
CALMS21_WORK = Path("output/videos/calms21_fastpose_cutie_pose_id_demo/work")


def _macro_f1_and_acc(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0, "per_class_f1": {}}
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / float(n)
    per_f1: Dict[str, float] = {}
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        denom = 2 * tp + fp + fn
        per_f1[lbl] = round((2.0 * tp / denom) if denom > 0 else 0.0, 4)
    macro_f1 = sum(per_f1.values()) / float(max(1, len(labels)))
    return {
        "n": n,
        "accuracy_pct": round(100.0 * acc, 2),
        "macro_f1_pct": round(100.0 * macro_f1, 2),
        "per_class_f1": {k: round(100.0 * v, 2) for k, v in per_f1.items()},
    }


def _stratified_cv_predict(
    x_mat: np.ndarray, y_labels: Sequence[str], *, n_splits: int = 5, seed: int = 42
) -> Tuple[List[str], List[float]]:
    """5-fold stratified cross-validation with standardized LogisticRegression + RF blend."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    classes = sorted(set(y_labels))
    y_idx = np.array([classes.index(y) for y in y_labels], dtype=int)
    min_cls = min(Counter(y_idx).values())
    k = max(2, min(int(n_splits), int(min_cls)))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(seed))

    probs = np.zeros((len(y_labels), len(classes)), dtype=np.float64)
    for train_idx, val_idx in skf.split(x_mat, y_idx):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_mat[train_idx])
        x_val = scaler.transform(x_mat[val_idx])
        clf_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=int(seed))
        clf_lr.fit(x_tr, y_idx[train_idx])
        clf_rf = RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=int(seed)
        )
        clf_rf.fit(x_mat[train_idx], y_idx[train_idx])
        p_lr = clf_lr.predict_proba(x_val)
        p_rf = clf_rf.predict_proba(x_mat[val_idx])
        probs[val_idx] = 0.5 * p_lr + 0.5 * p_rf

    preds = [classes[int(np.argmax(row))] for row in probs]
    confs = [float(np.max(row)) for row in probs]
    return preds, confs


# ---------------------------------------------------------------------------
# Experiment A: OFT_54 Real Open-Field Ethogram (Coordinate Bottleneck Test)
# ---------------------------------------------------------------------------


def run_experiment_a_oft54(
    *,
    cache: ResumableVLMTaskCache,
    models: Sequence[str],
    workers: int = 8,
    skip_vlm: bool = False,
) -> Dict[str, Any]:
    print(
        "\n=== EXPERIMENT A: OFT_54 Open-Field Ethogram (Pose/Geometry vs VLM Agent vs Dual-System) ===",
        flush=True,
    )
    seg_doc = json.loads(
        (OFT54_WORK / "OFT_54_behavior_segment_labels.json").read_text(encoding="utf-8")
    )
    segs_raw = list(seg_doc.get("predictions") or [])
    labels_order = ["walking", "supported_rearing", "unsupported_rearing", "grooming"]

    # Load per-frame body geometry from OFT_54_tracking.csv (zero wall/environment context!)
    track_by_f: Dict[int, Dict[str, float]] = {}
    with (OFT54_WORK / "OFT_54_tracking.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            f = int(float(row["frame_number"]))
            x1, y1 = float(row["x1"]), float(row["y1"])
            x2, y2 = float(row["x2"]), float(row["y2"])
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            track_by_f[f] = {
                "w": w,
                "h": h,
                "area": w * h,
                "aspect": w / h,
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
            }

    # Build feature matrix & System-1 telemetry strictly from mouse body geometry + motion
    feats: List[List[float]] = []
    y_true: List[str] = []
    seg_items: List[Dict[str, Any]] = []
    ref_widths = [v["w"] for v in track_by_f.values()]
    med_w_ref = float(np.median(ref_widths)) if ref_widths else 70.0

    for idx, s in enumerate(segs_raw):
        lbl = str(s["label"])
        if lbl not in labels_order:
            continue
        sf, ef = int(s["start_frame"]), int(s["end_frame"])
        grid_p = (
            OFT54_WORK / "OFT_54_behavior_segment_grids" / str(s["grid_image_path"])
        ).resolve()
        frames_t = [track_by_f[f] for f in range(sf, ef + 1) if f in track_by_f]
        ws = [t["w"] for t in frames_t] or [70.0]
        hs = [t["h"] for t in frames_t] or [30.0]
        areas = [t["area"] for t in frames_t] or [2100.0]
        asps = [t["aspect"] for t in frames_t] or [2.0]
        speeds = [
            math.hypot(
                frames_t[i]["cx"] - frames_t[i - 1]["cx"],
                frames_t[i]["cy"] - frames_t[i - 1]["cy"],
            )
            for i in range(1, len(frames_t))
        ] or [0.0]
        vis = s.get("visual_evidence") or {}
        motion_score = float(vis.get("motion_score") or 0.0)
        mean_delta = float(vis.get("mean_delta") or 0.0)

        # Body-only geometric/kinematic feature vector (NO arena wall pixels!)
        feats.append(
            [
                float(np.mean(ws)),
                float(np.std(ws)),
                float(np.mean(hs)),
                float(np.std(hs)),
                float(np.mean(areas)),
                float(np.mean(asps)),
                float(np.min(asps)),
                float(np.mean(speeds)),
                float(np.max(speeds)),
                motion_score,
                mean_delta,
            ]
        )
        y_true.append(lbl)
        seg_items.append(
            {
                "id": f"oft54_{sf:05d}_{ef:05d}",
                "idx": idx,
                "start_frame": sf,
                "end_frame": ef,
                "gt_label": lbl,
                "grid_path": grid_p,
                "mean_w": float(np.mean(ws)),
                "med_w_ref": med_w_ref,
                "mean_aspect": float(np.mean(asps)),
                "mean_area": float(np.mean(areas)),
                "mean_speed": float(np.mean(speeds)),
                "motion_score": motion_score,
                "mean_delta": mean_delta,
            }
        )

    x_mat = np.asarray(feats, dtype=np.float64)
    sys1_preds, sys1_confs = _stratified_cv_predict(x_mat, y_true, n_splits=5, seed=42)
    sys1_metrics = _macro_f1_and_acc(y_true, sys1_preds, labels_order)
    # Also compute binary supported vs unsupported rearing accuracy for System 1!
    rear_idx = [
        i
        for i, y in enumerate(y_true)
        if y in {"supported_rearing", "unsupported_rearing"}
    ]
    sys1_rear_acc = (
        round(
            100.0
            * sum(sys1_preds[i] == y_true[i] for i in rear_idx)
            / max(1, len(rear_idx)),
            2,
        )
        if rear_idx
        else 0.0
    )
    print(
        f"  [System-1 Body Geometry/Kinematics Only (5-fold CV)]: "
        f"Acc={sys1_metrics['accuracy_pct']}% Macro-F1={sys1_metrics['macro_f1_pct']}% "
        f"Rearing(Sup vs Unsup)={sys1_rear_acc}% per_class={sys1_metrics['per_class_f1']}",
        flush=True,
    )

    # Build SegmentTelemetry for Dual-System Router
    telemetries: List[SegmentTelemetry] = []
    for item, sp, sc in zip(seg_items, sys1_preds, sys1_confs):
        telemetries.append(
            SegmentTelemetry(
                segment_id=item["id"],
                start_frame=item["start_frame"],
                end_frame=item["end_frame"],
                system1_label=sp,
                system1_confidence=sc,
                mean_speed_px=item["mean_speed"],
                mean_body_length_px=item["mean_w"],
                median_body_length_ref_px=item["med_w_ref"],
                mean_aspect_ratio=item["mean_aspect"],
                mean_motion_delta=item["mean_delta"],
                extra={
                    "bbox_area_px2": round(item["mean_area"], 1),
                    "motion_score": round(item["motion_score"], 2),
                },
            )
        )

    behavior_defs = {
        "walking": (
            "Elongated mouse body moving steadily across the open floor or along the wall "
            "(clear background/wall translation across the 9 chronological tiles)."
        ),
        "supported_rearing": (
            "Mouse stands upright against the white arena wall with a shortened/compact dorsal "
            "silhouette and forepaws braced directly on or flush against the wall."
        ),
        "unsupported_rearing": (
            "Mouse rears upright in the open arena floor AWAY from the walls, showing a compact "
            "raised torso and prominent elongated shadow on the floor without wall contact."
        ),
        "grooming": (
            "Stationary hunched or curled body posture on the arena floor (minimal wall translation) "
            "while wiping snout, head, ears, or flanks with forepaws."
        ),
    }

    out: Dict[str, Any] = {
        "n_segments": len(seg_items),
        "label_distribution": dict(Counter(y_true)),
        "system1_body_geometry_only": {
            **sys1_metrics,
            "rearing_sup_vs_unsup_acc_pct": sys1_rear_acc,
        },
        "vlm_runs": {},
        "dual_system_router": {},
    }

    if skip_vlm:
        return out

    scene_ctx = (
        "Egocentric 192x192 mouse-centered Open Field Test (OFT_54) 3x3 chronological frame grid "
        "(1.0 s window, read left-to-right top-to-bottom). The black C57BL/6 mouse stays centered "
        "facing right while the white arena floor and walls move around it."
    )

    for model in models:
        for mode in ("pose_free_vlm", "telemetry_grounded_vlm"):
            if mode == "telemetry_grounded_vlm" and model != models[-1]:
                # Run telemetry-grounded comparison on the primary high-reasoning model
                continue

            def _worker(
                pair: Tuple[Dict[str, Any], SegmentTelemetry],
                _m: str = model,
                _mode: str = mode,
            ) -> Dict[str, Any]:
                item, tel = pair
                if _mode == "pose_free_vlm":
                    defs_txt = "\n".join(
                        f"- {k}: {v}" for k, v in behavior_defs.items()
                    )
                    prompt = (
                        f"Scene context: {scene_ctx}\n"
                        f"Classify the dominant behavior in this 3x3 chronological frame grid into EXACTLY ONE of: "
                        f"{json.dumps(labels_order)}.\n"
                        f"Definitions:\n{defs_txt}\n"
                        'Reply ONLY with valid JSON: {"label": "<one allowed label>", "confidence": 0.85, "evidence": "<1 concise sentence>"}'
                    )
                else:
                    prompt = build_telemetry_grounded_behavior_prompt(
                        allowed_labels=labels_order,
                        behavior_definitions=behavior_defs,
                        telemetry=tel,
                        scene_context=scene_ctx,
                    )
                res = run_agy_vision_json(
                    prompt=prompt,
                    image_paths=[item["grid_path"]],
                    model=_m,
                    retries=1,
                    validator=lambda d: isinstance(d, dict)
                    and str(d.get("label") or "").strip().lower() in labels_order,
                )
                return {"item_id": item["id"], **res.to_dict()}

            pairs = list(zip(seg_items, telemetries))
            recs = cache.run_cached_batch(
                items=pairs,
                item_id_fn=lambda p: p[0]["id"],
                worker_fn=_worker,
                model=model,
                condition=f"oft54_{mode}",
                max_workers=workers,
            )

            v_preds: List[str] = []
            v_confs: List[float] = []
            v_thinks: List[float] = []
            v_lats: List[float] = []
            for item in seg_items:
                rec = recs[item["id"]]
                pj = rec.get("parsed_json") or {}
                lbl = str(pj.get("label") or "walking").strip().lower()
                if lbl not in labels_order:
                    lbl = "walking"
                v_preds.append(lbl)
                c = pj.get("confidence")
                v_confs.append(float(c) if c is not None else 0.5)
                th = (rec.get("usage") or {}).get("thinking_tokens")
                v_thinks.append(float(th) if th is not None else 0.0)
                v_lats.append(float(rec.get("elapsed_s") or 0.0))

            met = _macro_f1_and_acc(y_true, v_preds, labels_order)
            rear_acc = round(
                100.0
                * sum(v_preds[i] == y_true[i] for i in rear_idx)
                / max(1, len(rear_idx)),
                2,
            )
            correct_bin = [int(a == b) for a, b in zip(y_true, v_preds)]
            u_conf = [1.0 - c for c in v_confs]
            u_comp = combine_uncertainty_ranks(
                {"conf": (u_conf, 0.5), "think": (v_thinks, 0.5)}
            )
            unc_audit = audit_uncertainty_signals(
                is_correct=correct_bin,
                uncertainties={
                    "verbalized_conf": u_conf,
                    "thinking_tokens": v_thinks,
                    "composite": u_comp,
                },
                review_fraction=0.20,
            )
            key = f"{model}::{mode}"
            out["vlm_runs"][key] = {
                **met,
                "rearing_sup_vs_unsup_acc_pct": rear_acc,
                "mean_elapsed_s": round(float(np.mean(v_lats)), 2),
                "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
                "uncertainty_audit": unc_audit,
            }
            print(
                f"  [{key:45s}]: Acc={met['accuracy_pct']}% Macro-F1={met['macro_f1_pct']}% "
                f"Rearing(Sup/Unsup)={rear_acc}% think={np.mean(v_thinks):.0f} "
                f"AUROC(conf/think/comp)={(unc_audit.get('verbalized_conf') or {}).get('auroc')}/"
                f"{(unc_audit.get('thinking_tokens') or {}).get('auroc')}/"
                f"{(unc_audit.get('composite') or {}).get('auroc')}",
                flush=True,
            )

            # Evaluate Dual-System Uncertainty-Gated Router Pareto budget sweep!
            pareto_rows: List[Dict[str, Any]] = []
            for frac in (0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 1.0):
                if frac <= 0.0:
                    hyb_preds = list(sys1_preds)
                    r_summary = {
                        "total_segments": len(seg_items),
                        "system1_count": len(seg_items),
                        "system2_count": 0,
                        "vlm_calls_saved_pct": 100.0,
                    }
                elif frac >= 1.0:
                    hyb_preds = list(v_preds)
                    r_summary = {
                        "total_segments": len(seg_items),
                        "system1_count": 0,
                        "system2_count": len(seg_items),
                        "vlm_calls_saved_pct": 0.0,
                    }
                else:
                    decisions, r_summary = route_segments_dual_system(
                        telemetries,
                        confidence_threshold=0.55,
                        foreshortening_threshold=0.72,
                        context_sensitive_labels=(
                            "supported_rearing",
                            "unsupported_rearing",
                            "grooming",
                        ),
                        max_vlm_fraction=frac,
                    )
                    hyb_preds = [
                        v_preds[i]
                        if decisions[i].route == "system2_vlm"
                        else sys1_preds[i]
                        for i in range(len(seg_items))
                    ]
                hyb_met = _macro_f1_and_acc(y_true, hyb_preds, labels_order)
                hyb_rear = round(
                    100.0
                    * sum(hyb_preds[i] == y_true[i] for i in rear_idx)
                    / max(1, len(rear_idx)),
                    2,
                )
                pareto_rows.append(
                    {
                        "max_vlm_fraction": frac,
                        "vlm_calls_saved_pct": round(
                            float(r_summary["vlm_calls_saved_pct"]), 2
                        ),
                        **hyb_met,
                        "rearing_sup_vs_unsup_acc_pct": hyb_rear,
                        "routing_summary": r_summary,
                    }
                )
            p50 = next(
                r for r in pareto_rows if abs(r["max_vlm_fraction"] - 0.50) < 1e-6
            )
            out["dual_system_router"][key] = {
                "at_50pct_budget": p50,
                "pareto_sweep": pareto_rows,
            }
            print(
                f"    -> Dual-System Router @ 50% VLM budget ({p50['vlm_calls_saved_pct']:.1f}% SAVED): "
                f"Acc={p50['accuracy_pct']}% Macro-F1={p50['macro_f1_pct']}% Rearing={p50['rearing_sup_vs_unsup_acc_pct']}%",
                flush=True,
            )

    return out


# ---------------------------------------------------------------------------
# Experiment B: Caltech MARS Representation Information Bottleneck (200f CV + 32f Live VLM)
# ---------------------------------------------------------------------------


def run_experiment_b_mars_regimes(
    *,
    cache: ResumableVLMTaskCache,
    model: str = "gemini-4-neon-high",
    frames_per_regime: int = 8,
    workers: int = 8,
    skip_vlm: bool = False,
) -> Dict[str, Any]:
    print(
        "\n=== EXPERIMENT B: Caltech MARS Representation Bottleneck (Pose vs Masks vs VLM Agent) ===",
        flush=True,
    )
    manifest = json.loads((MARS_EVAL / "manifest.json").read_text(encoding="utf-8"))
    regimes = ["standard_separated", "close_social", "head_implant", "curled_compact"]

    by_frame: Dict[str, List[Dict[str, Any]]] = {}
    for inst in manifest["instances"]:
        by_frame.setdefault(str(inst["filename"]), []).append(inst)

    kp_feats: List[List[float]] = []
    mask_feats: List[List[float]] = []
    y_all: List[str] = []
    frame_records: List[Dict[str, Any]] = []

    for fn in sorted(by_frame.keys()):
        pair = sorted(by_frame[fn], key=lambda d: str(d["mouse_key"]))
        if len(pair) != 2:
            continue
        reg = str(pair[0]["regime"])
        if reg not in regimes:
            continue
        b_inst, w_inst = pair[0], pair[1]
        bk, wk = b_inst["gt_keypoints"], w_inst["gt_keypoints"]
        # Pure 7-keypoint features (ORACLE human GT keypoints!)
        b_len = float(b_inst["body_len_px"])
        w_len = float(w_inst["body_len_px"])
        inter_d = float(b_inst["inter_mouse_dist_px"])
        nn_d = math.hypot(bk["nose"][0] - wk["nose"][0], bk["nose"][1] - wk["nose"][1])
        nt_bw = math.hypot(
            bk["nose"][0] - wk["tail_base"][0], bk["nose"][1] - wk["tail_base"][1]
        )
        nt_wb = math.hypot(
            wk["nose"][0] - bk["tail_base"][0], wk["nose"][1] - bk["tail_base"][1]
        )
        b_ear_w = math.hypot(
            bk["left_ear"][0] - bk["right_ear"][0],
            bk["left_ear"][1] - bk["right_ear"][1],
        )
        w_ear_w = math.hypot(
            wk["left_ear"][0] - wk["right_ear"][0],
            wk["left_ear"][1] - wk["right_ear"][1],
        )
        b_hip_w = math.hypot(
            bk["left_hip"][0] - bk["right_hip"][0],
            bk["left_hip"][1] - bk["right_hip"][1],
        )
        w_hip_w = math.hypot(
            wk["left_hip"][0] - wk["right_hip"][0],
            wk["left_hip"][1] - wk["right_hip"][1],
        )
        kp_feats.append(
            [
                b_len,
                w_len,
                min(b_len, w_len),
                inter_d,
                nn_d,
                min(nt_bw, nt_wb),
                b_ear_w / max(b_len, 1.0),
                w_ear_w / max(w_len, 1.0),
                b_hip_w / max(b_len, 1.0),
                w_hip_w / max(w_len, 1.0),
            ]
        )

        # Instance / body-part mask geometry features (SAM 2.1 masks)
        masks = np.load(MARS_EVAL / "masks" / fn.replace(".jpg", ".npz"))
        mb = (masks["black"] > 0).astype(np.uint8)
        mw = (masks["white"] > 0).astype(np.uint8)

        def _shape_stats(m: np.ndarray) -> Tuple[float, float, float]:
            area = float(m.sum())
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return area, 1.0, 1.0
            c = max(cnts, key=cv2.contourArea)
            perim = max(1.0, float(cv2.arcLength(c, True)))
            hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
            compact = (4.0 * math.pi * area) / (perim * perim)
            solidity = area / hull_area
            return area, compact, solidity

        ab, cb, sb = _shape_stats(mb)
        aw, cw_, sw = _shape_stats(mw)
        kernel = np.ones((9, 9), np.uint8)
        contact_px = float((cv2.dilate(mb, kernel) & mw).sum())
        mask_feats.append(
            [ab, cb, sb, aw, cw_, sw, min(ab, aw), max(cb, cw_), contact_px]
        )

        y_all.append(reg)
        frame_records.append(
            {
                "filename": fn,
                "regime": reg,
                "image_path": (MARS_EVAL / "images" / fn).resolve(),
                "b_len": b_len,
                "w_len": w_len,
                "min_len": min(b_len, w_len),
                "inter_d": inter_d,
                "nn_d": nn_d,
                "contact_px": contact_px,
            }
        )

    kp_preds, _ = _stratified_cv_predict(
        np.asarray(kp_feats), y_all, n_splits=5, seed=42
    )
    mask_preds, _ = _stratified_cv_predict(
        np.asarray(mask_feats), y_all, n_splits=5, seed=42
    )
    comb_preds, _ = _stratified_cv_predict(
        np.hstack([np.asarray(kp_feats), np.asarray(mask_feats)]),
        y_all,
        n_splits=5,
        seed=42,
    )
    kp_met = _macro_f1_and_acc(y_all, kp_preds, regimes)
    mask_met = _macro_f1_and_acc(y_all, mask_preds, regimes)
    comb_met = _macro_f1_and_acc(y_all, comb_preds, regimes)

    print(
        f"  [Oracle 7-KP Pose Only (200f CV)]   : Acc={kp_met['accuracy_pct']}% Macro-F1={kp_met['macro_f1_pct']}% "
        f"head_implant_F1={kp_met['per_class_f1']['head_implant']}% per_class={kp_met['per_class_f1']}",
        flush=True,
    )
    print(
        f"  [SAM Mask Geometry Only (200f CV)]  : Acc={mask_met['accuracy_pct']}% Macro-F1={mask_met['macro_f1_pct']}% "
        f"head_implant_F1={mask_met['per_class_f1']['head_implant']}% per_class={mask_met['per_class_f1']}",
        flush=True,
    )
    print(
        f"  [Oracle KP + Mask Geometry (200f)]  : Acc={comb_met['accuracy_pct']}% Macro-F1={comb_met['macro_f1_pct']}% "
        f"head_implant_F1={comb_met['per_class_f1']['head_implant']}%",
        flush=True,
    )

    out: Dict[str, Any] = {
        "n_frames_cv": len(y_all),
        "oracle_keypoints_only_200f_cv": kp_met,
        "sam_mask_geometry_only_200f_cv": mask_met,
        "oracle_kp_plus_mask_200f_cv": comb_met,
        "vlm_zero_shot_32f": {},
    }
    if skip_vlm:
        return out

    # Select deterministic stratified 32-frame subset (8 per regime) for live VLM evaluation
    rng = np.random.default_rng(42)
    sub_records: List[Dict[str, Any]] = []
    for reg in regimes:
        pool = [r for r in frame_records if r["regime"] == reg]
        idxs = sorted(
            rng.choice(
                len(pool), size=min(frames_per_regime, len(pool)), replace=False
            ).tolist()
        )
        sub_records.extend(pool[i] for i in idxs)
    y_sub = [r["regime"] for r in sub_records]

    # Also compute Oracle KP-only score on the exact same 32 frames for apples-to-apples pairing!
    fn_to_kp_pred = {r["filename"]: p for r, p in zip(frame_records, kp_preds)}
    fn_to_mask_pred = {r["filename"]: p for r, p in zip(frame_records, mask_preds)}
    out["oracle_kp_only_on_same_32f"] = _macro_f1_and_acc(
        y_sub, [fn_to_kp_pred[r["filename"]] for r in sub_records], regimes
    )
    out["mask_geom_only_on_same_32f"] = _macro_f1_and_acc(
        y_sub, [fn_to_mask_pred[r["filename"]] for r in sub_records], regimes
    )

    regime_defs = {
        "head_implant": (
            "The black resident mouse wears a cranial headstage/fiber-optic implant with a visible "
            "dark tether cable or white/bright headmount extending from its head (takes priority if present!)."
        ),
        "close_social": (
            "No head implant cable; the black and white mice are in close social interaction, "
            "touching, sniffing closely, huddling, or overlapping (inter-mouse distance very small)."
        ),
        "curled_compact": (
            "No head implant cable and mice are NOT primarily separated elongated walking; at least one "
            "mouse is tightly curled into a ball, rearing upright, or strongly foreshortened."
        ),
        "standard_separated": (
            "No head implant cable; both mice are clearly separated in the arena with normal elongated "
            "body postures (not huddled together and not tightly curled into a compact ball)."
        ),
    }

    for mode in ("pose_free_vlm", "telemetry_grounded_vlm"):

        def _worker(rec: Dict[str, Any], _mode: str = mode) -> Dict[str, Any]:
            defs_txt = "\n".join(f"- {k}: {v}" for k, v in regime_defs.items())
            if _mode == "pose_free_vlm":
                prompt = (
                    "This is a Caltech MARS overhead home-cage frame (1024x570) showing one black and one white mouse.\n"
                    f"Classify this frame into EXACTLY ONE experimental/behavioral regime from {json.dumps(regimes)}:\n"
                    f"{defs_txt}\n"
                    'Reply ONLY with valid JSON: {"label": "<one allowed regime>", "confidence": 0.85, "evidence": "<1 concise sentence>"}'
                )
            else:
                tel = SegmentTelemetry(
                    segment_id=rec["filename"],
                    start_frame=0,
                    end_frame=0,
                    mean_body_length_px=rec["min_len"],
                    median_body_length_ref_px=165.0,
                    min_inter_animal_dist_px=rec["inter_d"],
                    nose_to_nose_dist_px=rec["nn_d"],
                    extra={
                        "black_body_len_px": round(rec["b_len"], 1),
                        "white_body_len_px": round(rec["w_len"], 1),
                        "mask_boundary_contact_px": int(rec["contact_px"]),
                    },
                )
                prompt = build_telemetry_grounded_behavior_prompt(
                    allowed_labels=regimes,
                    behavior_definitions=regime_defs,
                    telemetry=tel,
                    scene_context="Caltech MARS overhead home-cage frame (1024x570) with one black and one white mouse.",
                )
            res = run_agy_vision_json(
                prompt=prompt,
                image_paths=[rec["image_path"]],
                model=model,
                retries=1,
                validator=lambda d: isinstance(d, dict)
                and str(d.get("label") or "").strip().lower() in regimes,
            )
            return {"item_id": rec["filename"], **res.to_dict()}

        recs = cache.run_cached_batch(
            items=sub_records,
            item_id_fn=lambda r: r["filename"],
            worker_fn=_worker,
            model=model,
            condition=f"mars_regime_{mode}",
            max_workers=workers,
        )
        v_preds = [
            str(
                (recs[r["filename"]].get("parsed_json") or {}).get("label")
                or "standard_separated"
            )
            .strip()
            .lower()
            for r in sub_records
        ]
        v_confs = [
            float(
                (recs[r["filename"]].get("parsed_json") or {}).get("confidence") or 0.5
            )
            for r in sub_records
        ]
        v_thinks = [
            float(
                ((recs[r["filename"]].get("usage") or {}).get("thinking_tokens")) or 0.0
            )
            for r in sub_records
        ]
        met = _macro_f1_and_acc(y_sub, v_preds, regimes)
        unc = audit_uncertainty_signals(
            is_correct=[int(a == b) for a, b in zip(y_sub, v_preds)],
            uncertainties={
                "verbalized_conf": [1.0 - c for c in v_confs],
                "thinking_tokens": v_thinks,
                "composite": combine_uncertainty_ranks(
                    {
                        "conf": ([1.0 - c for c in v_confs], 0.5),
                        "think": (v_thinks, 0.5),
                    }
                ),
            },
            review_fraction=0.20,
        )
        out["vlm_zero_shot_32f"][f"{model}::{mode}"] = {
            **met,
            "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
            "uncertainty_audit": unc,
            "pred_head_implant_flags": {
                r["filename"]: int(p == "head_implant")
                for r, p in zip(sub_records, v_preds)
            },
        }
        print(
            f"  [MARS 32f {model}::{mode:22s}]: Acc={met['accuracy_pct']}% Macro-F1={met['macro_f1_pct']}% "
            f"head_implant_F1={met['per_class_f1']['head_implant']}% per_class={met['per_class_f1']}",
            flush=True,
        )

    # Pixel-verified cranial implant ground truth audit (if visual audit JSON exists)
    audit_gt_path = Path(
        "output/beyond_point_clicking_bench/mars_32f_visual_audit_gt.json"
    )
    if audit_gt_path.is_file():
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            f1_score,
            roc_auc_score,
        )
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        vis_gt = json.loads(audit_gt_path.read_text(encoding="utf-8"))
        sub_fns = [r["filename"] for r in sub_records if r["filename"] in vis_gt]
        y_bin = np.array([int(vis_gt[fn]) for fn in sub_fns], dtype=int)
        fn_to_idx = {r["filename"]: i for i, r in enumerate(frame_records)}
        x_kp_32 = np.asarray([kp_feats[fn_to_idx[fn]] for fn in sub_fns], dtype=float)
        x_mk_32 = np.asarray([mask_feats[fn_to_idx[fn]] for fn in sub_fns], dtype=float)
        audit_summary: Dict[str, Any] = {
            "n_frames": len(sub_fns),
            "n_true_implant": int(y_bin.sum()),
            "n_true_untethered": int((1 - y_bin).sum()),
        }
        for label_k, x_mat_sub in (
            ("oracle_7kp_pose_5fold_cv", x_kp_32),
            ("sam_mask_geom_5fold_cv", x_mk_32),
            ("oracle_kp_plus_mask_5fold_cv", np.hstack([x_kp_32, x_mk_32])),
        ):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            probs = np.zeros(len(y_bin), dtype=float)
            for train_idx, val_idx in skf.split(x_mat_sub, y_bin):
                sc = StandardScaler().fit(x_mat_sub[train_idx])
                lr = LogisticRegression(max_iter=1000, random_state=42).fit(
                    sc.transform(x_mat_sub[train_idx]), y_bin[train_idx]
                )
                rf = RandomForestClassifier(
                    n_estimators=200, max_depth=5, random_state=42
                ).fit(x_mat_sub[train_idx], y_bin[train_idx])
                probs[val_idx] = (
                    0.5 * lr.predict_proba(sc.transform(x_mat_sub[val_idx]))[:, 1]
                    + 0.5 * rf.predict_proba(x_mat_sub[val_idx])[:, 1]
                )
            p_bin = (probs >= 0.5).astype(int)
            audit_summary[label_k] = {
                "accuracy_pct": round(100.0 * float(accuracy_score(y_bin, p_bin)), 2),
                "balanced_accuracy_pct": round(
                    100.0 * float(balanced_accuracy_score(y_bin, p_bin)), 2
                ),
                "f1_pct": round(100.0 * float(f1_score(y_bin, p_bin)), 2),
                "auroc": round(float(roc_auc_score(y_bin, probs)), 4),
            }
        m_bin = np.array(
            [
                int(frame_records[fn_to_idx[fn]]["regime"] == "head_implant")
                for fn in sub_fns
            ],
            dtype=int,
        )
        audit_summary["manifest_heuristic_metadata"] = {
            "accuracy_pct": round(100.0 * float(accuracy_score(y_bin, m_bin)), 2),
            "balanced_accuracy_pct": round(
                100.0 * float(balanced_accuracy_score(y_bin, m_bin)), 2
            ),
            "f1_pct": round(100.0 * float(f1_score(y_bin, m_bin)), 2),
        }
        for vkey, vdoc in out["vlm_zero_shot_32f"].items():
            flags = vdoc.get("pred_head_implant_flags") or {}
            v_bin = np.array([int(flags.get(fn, 0)) for fn in sub_fns], dtype=int)
            audit_summary[vkey] = {
                "accuracy_pct": round(100.0 * float(accuracy_score(y_bin, v_bin)), 2),
                "balanced_accuracy_pct": round(
                    100.0 * float(balanced_accuracy_score(y_bin, v_bin)), 2
                ),
                "f1_pct": round(100.0 * float(f1_score(y_bin, v_bin)), 2),
            }
        out["pixel_verified_cranial_implant_audit_32f"] = audit_summary
        print(
            "  [MARS 32f Pixel-Verified Cranial Implant Audit]:",
            {k: v for k, v in audit_summary.items() if isinstance(v, dict)},
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Experiment C: Real 4,881-Frame CalMS21 mouse083 Social Ethogram & ID-Swap Study
# ---------------------------------------------------------------------------


def _load_labelme_pose_dir(
    pose_dir: Path,
) -> Dict[int, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Load per-frame resident/intruder keypoints from an Annolid LabelMe directory."""
    by_frame: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    for jp in sorted(pose_dir.glob("*.json")):
        stem = jp.stem
        digits = "".join(ch for ch in stem.split("_")[-1] if ch.isdigit())
        if not digits:
            continue
        fidx = int(digits)
        data = json.loads(jp.read_text(encoding="utf-8"))
        insts: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for sh in data.get("shapes") or []:
            if str(sh.get("shape_type") or "") != "point":
                continue
            pts = sh.get("points") or []
            if not pts:
                continue
            lbl = str(sh.get("label") or "")
            gid = sh.get("group_id")
            if lbl.startswith("resident_"):
                role, kp = "resident", lbl[len("resident_") :]
            elif lbl.startswith("intruder_"):
                role, kp = "intruder", lbl[len("intruder_") :]
            elif lbl.startswith("black_"):
                role, kp = "resident", lbl[len("black_") :]
            elif lbl.startswith("white_"):
                role, kp = "intruder", lbl[len("white_") :]
            elif lbl.startswith("mouse_1_"):
                role, kp = "resident", lbl[len("mouse_1_") :]
            elif lbl.startswith("mouse_2_"):
                role, kp = "intruder", lbl[len("mouse_2_") :]
            elif lbl.startswith("mouse_") and len(lbl.split("_")) >= 3:
                parts = lbl.split("_", 2)
                role = "resident" if parts[1] == "1" else "intruder"
                kp = parts[2]
            else:
                role = "resident" if gid in (0, 1, None) else "intruder"
                kp = lbl
            insts.setdefault(role, {})[kp] = (float(pts[0][0]), float(pts[0][1]))
        by_frame[fidx] = insts
    return by_frame


def _classify_dyadic_frame_from_pose(
    frame_pose: Mapping[str, Mapping[str, Tuple[float, float]]],
) -> Tuple[str, Dict[str, Optional[float]]]:
    """Deterministic dyadic social state from resident (black) & intruder (white) keypoints."""
    res = frame_pose.get("resident") or {}
    intr = frame_pose.get("intruder") or {}
    if not res or not intr:
        return "separated", {"inter_dist": None, "nn": None, "r_ag": None, "i_ag": None}

    rc = np.mean(list(res.values()), axis=0)
    ic = np.mean(list(intr.values()), axis=0)
    inter_d = float(np.linalg.norm(rc - ic))
    nn = (
        math.hypot(res["nose"][0] - intr["nose"][0], res["nose"][1] - intr["nose"][1])
        if ("nose" in res and "nose" in intr)
        else None
    )
    r_ag = (
        math.hypot(
            res["nose"][0] - intr["tail_base"][0], res["nose"][1] - intr["tail_base"][1]
        )
        if ("nose" in res and "tail_base" in intr)
        else None
    )
    i_ag = (
        math.hypot(
            intr["nose"][0] - res["tail_base"][0], intr["nose"][1] - res["tail_base"][1]
        )
        if ("nose" in intr and "tail_base" in res)
        else None
    )

    stats = {"inter_dist": inter_d, "nn": nn, "r_ag": r_ag, "i_ag": i_ag}
    if inter_d < 85.0:
        return "close_huddle", stats
    if r_ag is not None and r_ag < 75.0 and (i_ag is None or r_ag <= i_ag):
        return "resident_anogenital_sniff", stats
    if i_ag is not None and i_ag < 75.0:
        return "intruder_anogenital_sniff", stats
    if nn is not None and nn < 75.0:
        return "nose_to_nose_investigation", stats
    if inter_d < 155.0:
        return "social_approach", stats
    return "separated", stats


def run_experiment_c_calms21(
    *,
    cache: ResumableVLMTaskCache,
    work_dir: Path,
    model: str = "gemini-4-neon-high",
    workers: int = 8,
    skip_vlm: bool = False,
) -> Dict[str, Any]:
    print(
        "\n=== EXPERIMENT C: CalMS21 mouse083 (4,881f ID-Swap Ethogram Audit + 24 Real Video Windows) ===",
        flush=True,
    )
    gt_raw = json.loads(
        (CALMS21_WORK / "source" / "calms21_gt_keypoints.json").read_text(
            encoding="utf-8"
        )
    )
    gt_by_f: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    for k, v in gt_raw.items():
        fidx = int(k)
        gt_by_f[fidx] = {
            role: {kp: (float(xy[0]), float(xy[1])) for kp, xy in kdict.items()}
            for role, kdict in v.items()
        }

    raw_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_raw")
    cutie_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_cutie_rescued_v2")
    common_frames = sorted(
        set(gt_by_f.keys()) & set(raw_by_f.keys()) & set(cutie_by_f.keys())
    )
    social_classes = [
        "close_huddle",
        "resident_anogenital_sniff",
        "intruder_anogenital_sniff",
        "nose_to_nose_investigation",
        "social_approach",
        "separated",
    ]

    gt_states: Dict[int, str] = {}
    gt_stats: Dict[int, Dict[str, Optional[float]]] = {}
    raw_states: Dict[int, str] = {}
    cutie_states: Dict[int, str] = {}
    cutie_stats: Dict[int, Dict[str, Optional[float]]] = {}

    for f in common_frames:
        gs, gst = _classify_dyadic_frame_from_pose(gt_by_f[f])
        rs, _ = _classify_dyadic_frame_from_pose(raw_by_f[f])
        cs, cst = _classify_dyadic_frame_from_pose(cutie_by_f[f])
        gt_states[f], gt_stats[f] = gs, gst
        raw_states[f] = rs
        cutie_states[f], cutie_stats[f] = cs, cst

    y_gt_all = [gt_states[f] for f in common_frames]
    y_raw_all = [raw_states[f] for f in common_frames]
    y_cutie_all = [cutie_states[f] for f in common_frames]

    raw_met = _macro_f1_and_acc(y_gt_all, y_raw_all, social_classes)
    cutie_met = _macro_f1_and_acc(y_gt_all, y_cutie_all, social_classes)

    # Initiator Asymmetry Index: (res_ag - int_ag) / (res_ag + int_ag)
    def _asym(states: Sequence[str]) -> Dict[str, Any]:
        r_n = sum(1 for s in states if s == "resident_anogenital_sniff")
        i_n = sum(1 for s in states if s == "intruder_anogenital_sniff")
        return {
            "resident_ag_frames": r_n,
            "intruder_ag_frames": i_n,
            "asymmetry_index": round((r_n - i_n) / float(max(1, r_n + i_n)), 4),
        }

    gt_asym = _asym(y_gt_all)
    raw_asym = _asym(y_raw_all)
    cutie_asym = _asym(y_cutie_all)

    print(
        f"  [Full 4,881-Frame Social Ethogram Audit]:\n"
        f"    GT Initiator Asymmetry    : {gt_asym}\n"
        f"    Raw FastPose (unrescued)  : Acc={raw_met['accuracy_pct']}% Macro-F1={raw_met['macro_f1_pct']}% Asym={raw_asym}\n"
        f"    Cutie-Rescued FastPose    : Acc={cutie_met['accuracy_pct']}% Macro-F1={cutie_met['macro_f1_pct']}% Asym={cutie_asym}",
        flush=True,
    )

    out: Dict[str, Any] = {
        "n_frames_full_session": len(common_frames),
        "gt_state_distribution": dict(Counter(y_gt_all)),
        "gt_initiator_asymmetry": gt_asym,
        "fastpose_raw_full_session": {**raw_met, "initiator_asymmetry": raw_asym},
        "fastpose_cutie_rescued_full_session": {
            **cutie_met,
            "initiator_asymmetry": cutie_asym,
        },
        "live_24_windows": {},
    }
    if skip_vlm:
        return out

    # Sample 24 balanced 1-second (30-frame) chronological 3x3 video windows across 4 canonical dyadic behaviors:
    # close_huddle, resident_anogenital_sniff, nose_to_nose_investigation, separated
    target_4 = [
        "close_huddle",
        "resident_anogenital_sniff",
        "nose_to_nose_investigation",
        "separated",
    ]
    win_candidates: Dict[str, List[Tuple[int, int]]] = {c: [] for c in target_4}
    for sf in range(0, max(common_frames) - 30, 30):
        ef = sf + 29
        w_states = [gt_states[f] for f in range(sf, ef + 1) if f in gt_states]
        if len(w_states) < 20:
            continue
        dom, cnt = Counter(w_states).most_common(1)[0]
        if dom in win_candidates and cnt >= 18:
            win_candidates[dom].append((sf, ef))

    selected_windows: List[Dict[str, Any]] = []
    grid_dir = work_dir / "calms21_grids"
    grid_dir.mkdir(parents=True, exist_ok=True)
    video_p = CALMS21_WORK / "source" / "mouse083_task1_annotator1.mp4"

    rng = np.random.default_rng(42)
    for cls in target_4:
        pool = win_candidates[cls]
        n_pick = min(6, len(pool))
        if n_pick == 0:
            continue
        idxs = sorted(rng.choice(len(pool), size=n_pick, replace=False).tolist())
        for i in idxs:
            sf, ef = pool[i]
            grid_p = (grid_dir / f"mouse083_{sf:04d}_{ef:04d}.png").resolve()
            if not grid_p.is_file():
                grid_res = build_segment_frame_grid(
                    str(video_p),
                    start_frame=sf,
                    end_frame=ef,
                    sample_count=9,
                    columns=3,
                    tile_width=320,
                    annotate=True,
                )
                cv2.imwrite(
                    str(grid_p), cv2.cvtColor(grid_res.image, cv2.COLOR_RGB2BGR)
                )

            # Compute Cutie-rescued & raw pose window summaries
            c_st = [cutie_states[f] for f in range(sf, ef + 1) if f in cutie_states]
            r_st = [raw_states[f] for f in range(sf, ef + 1) if f in raw_states]
            c_dom = Counter(c_st).most_common(1)[0][0] if c_st else "separated"
            r_dom = Counter(r_st).most_common(1)[0][0] if r_st else "separated"
            c_conf = (
                (Counter(c_st).most_common(1)[0][1] / float(len(c_st))) if c_st else 0.5
            )

            # Map social_approach / intruder_anogenital into closest 4-class evaluation bucket for pose baseline
            def _collapse(lbl: str) -> str:
                if lbl in target_4:
                    return lbl
                if lbl == "intruder_anogenital_sniff":
                    return "resident_anogenital_sniff"
                return "separated"

            inter_vals = [
                cutie_stats[f]["inter_dist"]
                for f in range(sf, ef + 1)
                if f in cutie_stats and cutie_stats[f]["inter_dist"] is not None
            ]
            nn_vals = [
                cutie_stats[f]["nn"]
                for f in range(sf, ef + 1)
                if f in cutie_stats and cutie_stats[f]["nn"] is not None
            ]
            rag_vals = [
                cutie_stats[f]["r_ag"]
                for f in range(sf, ef + 1)
                if f in cutie_stats and cutie_stats[f]["r_ag"] is not None
            ]
            iag_vals = [
                cutie_stats[f]["i_ag"]
                for f in range(sf, ef + 1)
                if f in cutie_stats and cutie_stats[f]["i_ag"] is not None
            ]
            selected_windows.append(
                {
                    "id": f"m083_{sf:04d}_{ef:04d}",
                    "start_frame": sf,
                    "end_frame": ef,
                    "gt_label": cls,
                    "grid_path": grid_p,
                    "raw_pose_pred": _collapse(r_dom),
                    "cutie_pose_pred": _collapse(c_dom),
                    "cutie_pose_conf": round(c_conf, 3),
                    "min_inter_d": float(np.min(inter_vals)) if inter_vals else 300.0,
                    "min_nn": float(np.min(nn_vals)) if nn_vals else 300.0,
                    "min_rag": float(np.min(rag_vals)) if rag_vals else 300.0,
                    "min_iag": float(np.min(iag_vals)) if iag_vals else 300.0,
                }
            )

    y_win = [w["gt_label"] for w in selected_windows]
    raw_win_met = _macro_f1_and_acc(
        y_win, [w["raw_pose_pred"] for w in selected_windows], target_4
    )
    cutie_win_met = _macro_f1_and_acc(
        y_win, [w["cutie_pose_pred"] for w in selected_windows], target_4
    )
    out["live_24_windows"]["n_windows"] = len(selected_windows)
    out["live_24_windows"]["pose_raw_fastpose"] = raw_win_met
    out["live_24_windows"]["pose_cutie_rescued"] = cutie_win_met
    print(
        f"  [CalMS21 24w Pose Raw FastPose]     : Acc={raw_win_met['accuracy_pct']}% Macro-F1={raw_win_met['macro_f1_pct']}% per_class={raw_win_met['per_class_f1']}\n"
        f"  [CalMS21 24w Pose Cutie-Rescued]    : Acc={cutie_win_met['accuracy_pct']}% Macro-F1={cutie_win_met['macro_f1_pct']}% per_class={cutie_win_met['per_class_f1']}",
        flush=True,
    )

    beh_defs = {
        "close_huddle": (
            "The two mice are in very tight body-to-body contact, overlapping, mounting, or "
            "pressed side-by-side (body centroids < ~85 px apart)."
        ),
        "resident_anogenital_sniff": (
            "The BLACK resident mouse (wearing the dark/tethered headstage) follows or sniffs "
            "the rear / tail-base anogenital region of the WHITE intruder mouse."
        ),
        "nose_to_nose_investigation": (
            "The black resident mouse and white intruder mouse face each other head-to-head with "
            "snouts closely approaching or touching (nose-to-nose contact)."
        ),
        "separated": (
            "The two mice are clearly separated in different parts of the cage with no direct "
            "snout-to-body or body-to-body contact."
        ),
    }

    telems = [
        SegmentTelemetry(
            segment_id=w["id"],
            start_frame=w["start_frame"],
            end_frame=w["end_frame"],
            system1_label=w["cutie_pose_pred"],
            system1_confidence=w["cutie_pose_conf"],
            min_inter_animal_dist_px=w["min_inter_d"],
            nose_to_nose_dist_px=w["min_nn"],
            res_nose_to_int_tail_px=w["min_rag"],
            int_nose_to_res_tail_px=w["min_iag"],
        )
        for w in selected_windows
    ]

    for mode in ("pose_free_vlm", "telemetry_grounded_vlm"):

        def _worker(
            pair: Tuple[Dict[str, Any], SegmentTelemetry], _mode: str = mode
        ) -> Dict[str, Any]:
            w, tel = pair
            if _mode == "pose_free_vlm":
                defs_txt = "\n".join(f"- {k}: {v}" for k, v in beh_defs.items())
                prompt = (
                    "This is a 3x3 chronological frame grid (1.0 s @ 30 FPS, read left-to-right top-to-bottom) "
                    "from a CalMS21 resident-intruder assay showing one BLACK tethered resident mouse and one WHITE intruder mouse.\n"
                    f"Classify the dominant dyadic social interaction into EXACTLY ONE of {json.dumps(target_4)}:\n"
                    f"{defs_txt}\n"
                    'Reply ONLY with valid JSON: {"label": "<one allowed label>", "confidence": 0.85, "initiator": "<resident|intruder|mutual|none>", "evidence": "<1 concise sentence>"}'
                )
            else:
                prompt = build_telemetry_grounded_behavior_prompt(
                    allowed_labels=target_4,
                    behavior_definitions=beh_defs,
                    telemetry=tel,
                    scene_context="CalMS21 resident-intruder 3x3 chronological frame grid (1.0 s @ 30 FPS): BLACK tethered resident mouse vs WHITE intruder mouse.",
                )
            res = run_agy_vision_json(
                prompt=prompt,
                image_paths=[w["grid_path"]],
                model=model,
                retries=1,
                validator=lambda d: isinstance(d, dict)
                and str(d.get("label") or "").strip().lower() in target_4,
            )
            return {"item_id": w["id"], **res.to_dict()}

        recs = cache.run_cached_batch(
            items=list(zip(selected_windows, telems)),
            item_id_fn=lambda p: p[0]["id"],
            worker_fn=_worker,
            model=model,
            condition=f"calms21_{mode}",
            max_workers=workers,
        )
        v_preds = [
            str((recs[w["id"]].get("parsed_json") or {}).get("label") or "separated")
            .strip()
            .lower()
            for w in selected_windows
        ]
        v_confs = [
            float((recs[w["id"]].get("parsed_json") or {}).get("confidence") or 0.5)
            for w in selected_windows
        ]
        v_thinks = [
            float(((recs[w["id"]].get("usage") or {}).get("thinking_tokens")) or 0.0)
            for w in selected_windows
        ]
        v_lats = [
            float(recs[w["id"]].get("elapsed_s") or 0.0) for w in selected_windows
        ]
        met = _macro_f1_and_acc(y_win, v_preds, target_4)
        correct_bin = [int(a == b) for a, b in zip(y_win, v_preds)]
        u_conf = [1.0 - c for c in v_confs]
        u_comp = combine_uncertainty_ranks(
            {"conf": (u_conf, 0.5), "think": (v_thinks, 0.5)}
        )
        unc_audit = audit_uncertainty_signals(
            is_correct=correct_bin,
            uncertainties={
                "verbalized_conf": u_conf,
                "thinking_tokens": v_thinks,
                "composite": u_comp,
            },
            review_fraction=0.20,
        )
        decisions, r_sum = route_segments_dual_system(
            telems,
            confidence_threshold=0.80,
            contact_dist_threshold_px=130.0,
            context_sensitive_labels=(
                "close_huddle",
                "resident_anogenital_sniff",
                "nose_to_nose_investigation",
            ),
        )
        hyb_preds = [
            v_preds[i]
            if decisions[i].route == "system2_vlm"
            else selected_windows[i]["cutie_pose_pred"]
            for i in range(len(selected_windows))
        ]
        hyb_met = _macro_f1_and_acc(y_win, hyb_preds, target_4)
        out["live_24_windows"][f"{model}::{mode}"] = {
            **met,
            "mean_elapsed_s": round(float(np.mean(v_lats)), 2),
            "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
            "uncertainty_audit": unc_audit,
            "dual_system_router": {**hyb_met, "routing_summary": r_sum},
        }
        print(
            f"  [CalMS21 24w {model}::{mode:22s}]: Acc={met['accuracy_pct']}% Macro-F1={met['macro_f1_pct']}% "
            f"AUROC(conf/think/comp)={(unc_audit.get('verbalized_conf') or {}).get('auroc')}/"
            f"{(unc_audit.get('thinking_tokens') or {}).get('auroc')}/"
            f"{(unc_audit.get('composite') or {}).get('auroc')} "
            f"| Dual-System ({r_sum['vlm_calls_saved_pct']:.1f}% saved): Acc={hyb_met['accuracy_pct']}% Macro-F1={hyb_met['macro_f1_pct']}%",
            flush=True,
        )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pose vs Body-Part Regions vs Multimodal VLM Agent benchmark."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/beyond_point_clicking_bench"),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cache = ResumableVLMTaskCache(args.work_dir / "cache")

    results: Dict[str, Any] = {
        "experiment_a_oft54": run_experiment_a_oft54(
            cache=cache,
            models=("gemini-4-neon-medium", "gemini-4-neon-high"),
            workers=args.workers,
            skip_vlm=args.skip_vlm,
        ),
        "experiment_b_mars_regimes": run_experiment_b_mars_regimes(
            cache=cache,
            model="gemini-4-neon-high",
            frames_per_regime=8,
            workers=args.workers,
            skip_vlm=args.skip_vlm,
        ),
        "experiment_c_calms21": run_experiment_c_calms21(
            cache=cache,
            work_dir=args.work_dir,
            model="gemini-4-neon-high",
            workers=args.workers,
            skip_vlm=args.skip_vlm,
        ),
    }

    out_p = args.work_dir / "pose_vs_parts_vs_agent_results.json"
    atomic_write_json(out_p, results)
    print(f"\nSaved complete benchmark results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
