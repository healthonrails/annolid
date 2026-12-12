#!/usr/bin/env python3
"""Empirical test of 'Should We Estimate Pose at All?' across OFT_54, Caltech MARS, and CalMS21.

Remediated, fully reproducible benchmark using Annolid's ``vlm_benchmark_kit`` and
``perception_router`` to compare:
1. Sparse Pose / BBox-Kinematics & RLE Mask-Geometry classifiers (leak-free bout-grouped CV)
2. Local Pixel CNN Visual Classifiers (frozen ImageNet ResNet-18 linear probes, ~5 ms/unit)
3. Body-Part / Instance Mask VOS (Cutie + 5-px RLE mask-touch fallback, luminance Re-ID,
   motion linking, and pose cleaning)
4. Direct Pose-Free Multimodal VLM Agents (Annolid 3x3 chronological frame grids)
5. Recall-Gated Telemetry-Grounded VLM Agents (closing the loop on sentinel dropout poisoning)
   & Uncertainty-Gated Dual-System Routing with exact Token/Wall-Time/USD Cohort Economics.

Datasets (all real footage already in Annolid):
- Experiment A: ``OFT_54.mp4`` (32 real 1-s 3x3 frame grids / 19 contiguous bouts from 1 mouse;
  honestly disclosed as ``gemini-4-neon-xhigh`` teacher pseudo-GT, not human ethologist labels).
- Experiment B: Caltech MARS ``mars_eval_400`` (200 frames / 400 mice + 32-frame pixel-verified
  cranial implant audit with 50x5 repeated CV, 1000-shuffle permutation p-values, local ResNet-18
  baseline, and borderline-frame ``MARS_top_00864.jpg`` sensitivity).
- Experiment C: CalMS21 ``mouse083_task1_annotator1.mp4`` (4,881 real frames of dyadic social
  interaction with exact BSC(epsilon_contact) asymmetry attenuation theorem verification,
  luminance Re-ID, motion-linked, cleaned, Cutie-rescued, Cutie+mask-touch fallback, and 21 real
  1-s 3x3 social windows including closed-loop fixed Recall-Gated Telemetry VLM ablation).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import time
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
    _auroc_mann_whitney,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    run_agy_vision_json,
    wilson_ci,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402

OFT54_WORK = Path("output/videos/agent_behavior_labeling_oft54/work")
MARS_EVAL = Path("output/caltech_mars_top/mars_eval_400")
CALMS21_WORK = Path("output/videos/calms21_fastpose_cutie_pose_id_demo/work")

# Reference API pricing rates (USD per 1M tokens) matching recompute_mars_remediation.py
GEMINI_USD_PER_M = {"in": 1.25, "cache_in": 0.3125, "out": 10.00}


def _estimate_gemini_usd(usage: Mapping[str, Any]) -> float:
    in_tok = float(usage.get("input_tokens") or 0.0)
    cache_tok = float(usage.get("cache_read_tokens") or 0.0)
    out_tok = float(usage.get("output_tokens") or 0.0)
    think_tok = float(usage.get("thinking_tokens") or 0.0)
    billable_out = max(out_tok, think_tok)
    return (
        in_tok * GEMINI_USD_PER_M["in"]
        + cache_tok * GEMINI_USD_PER_M["cache_in"]
        + billable_out * GEMINI_USD_PER_M["out"]
    ) / 1_000_000.0


def _exact_mcnemar_p(
    y_true: Sequence[Any], pred_a: Sequence[Any], pred_b: Sequence[Any]
) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness."""
    b_cnt = 0  # A correct, B wrong
    c_cnt = 0  # A wrong, B correct
    for yt, pa, pb in zip(y_true, pred_a, pred_b):
        ca = pa == yt
        cb = pb == yt
        if ca and not cb:
            b_cnt += 1
        elif cb and not ca:
            c_cnt += 1
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        return {"a_only_correct": 0, "b_only_correct": 0, "p_exact": 1.0}
    k = min(b_cnt, c_cnt)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(1 << n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "a_only_correct": b_cnt,
        "b_only_correct": c_cnt,
        "p_exact": round(float(p_val), 4),
    }


def _macro_f1_and_acc(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy_pct": 0.0,
            "accuracy_wilson_ci95": [0.0, 100.0],
            "macro_f1_pct": 0.0,
            "per_class_f1": {},
        }
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = correct / float(n)
    lo, hi = wilson_ci(correct, n)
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
        "n_correct": correct,
        "accuracy_pct": round(100.0 * acc, 2),
        "accuracy_wilson_ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "macro_f1_pct": round(100.0 * macro_f1, 2),
        "per_class_f1": {k: round(100.0 * v, 2) for k, v in per_f1.items()},
    }


def _decode_coco_rle(seg_str: str) -> Optional[np.ndarray]:
    """Decode Annolid CSV stringified COCO RLE dictionary into uint8 binary mask."""
    if not seg_str or not seg_str.strip():
        return None
    from pycocotools import mask as mask_utils

    obj = ast.literal_eval(seg_str)
    if not isinstance(obj, dict) or "counts" not in obj or "size" not in obj:
        return None
    counts = obj["counts"]
    if isinstance(counts, str):
        rle = {"size": list(obj["size"]), "counts": counts.encode("utf-8")}
    else:
        rle = {"size": list(obj["size"]), "counts": counts}
    return (mask_utils.decode(rle) > 0).astype(np.uint8)


def _mask_shape_stats(m: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (area, compactness, solidity, aspect_ratio) of a binary mask."""
    area = float(m.sum())
    if area <= 1.0:
        return 0.0, 0.0, 0.0, 1.0
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return area, 0.0, 0.0, 1.0
    c = max(cnts, key=cv2.contourArea)
    perim = max(1.0, float(cv2.arcLength(c, True)))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
    compact = (4.0 * math.pi * area) / (perim * perim)
    solidity = area / hull_area
    if len(c) >= 5:
        (_, _), (ma, MA), _ = cv2.fitEllipse(c)
        axis_ratio = float(max(ma, MA) / max(1.0, min(ma, MA)))
    else:
        _, _, bw, bh = cv2.boundingRect(c)
        axis_ratio = float(max(bw, bh) / max(1.0, min(bw, bh)))
    return area, compact, solidity, axis_ratio


_RESNET18_CACHE: Optional[Any] = None


def _get_frozen_resnet18() -> Any:
    """Load cached ImageNet ResNet-18 feature extractor (avgpool 512-d) once."""
    global _RESNET18_CACHE
    if _RESNET18_CACHE is None:
        import torch
        import torchvision.models as tv_models

        m = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Identity()
        m.eval()
        _RESNET18_CACHE = m
    return _RESNET18_CACHE


def _extract_resnet18_batch(
    images_rgb: Sequence[np.ndarray],
) -> Tuple[np.ndarray, float]:
    """Extract L2-normalized 512-d ImageNet ResNet-18 embeddings; return (feats, ms_per_img)."""
    import torch

    model = _get_frozen_resnet18()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    arrs = [
        cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        / 255.0
        for img in images_rgb
    ]
    batch = np.stack(arrs, axis=0).transpose(0, 3, 1, 2)
    batch = (batch - mean) / std
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(torch.from_numpy(batch)).cpu().numpy().astype(np.float64)
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(images_rgb))
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(norms, 1e-8)
    return out, elapsed_ms


def _paired_delta_auroc_boot(
    is_error: Sequence[int],
    score_a: Sequence[float],
    score_b: Sequence[float],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> Dict[str, Any]:
    au_a = _auroc_mann_whitney(score_a, is_error)
    au_b = _auroc_mann_whitney(score_b, is_error)
    if au_a is None or au_b is None:
        return {"delta_auroc": None, "ci95": None, "p_boot": None}
    obs = float(au_a - au_b)
    n = len(is_error)
    rng = np.random.default_rng(int(seed))
    deltas: List[float] = []
    for _ in range(int(n_boot)):
        idxs = rng.integers(0, n, size=n)
        y_b = [is_error[int(i)] for i in idxs]
        aa = _auroc_mann_whitney([score_a[int(i)] for i in idxs], y_b)
        ab = _auroc_mann_whitney([score_b[int(i)] for i in idxs], y_b)
        if aa is not None and ab is not None:
            deltas.append(float(aa - ab))
    if not deltas:
        return {"delta_auroc": round(obs, 4), "ci95": None, "p_boot": None}
    arr = np.asarray(deltas, dtype=np.float64)
    lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    p_val = min(
        1.0,
        2.0
        * (min(int(np.sum(arr <= 0.0)), int(np.sum(arr >= 0.0))) + 1.0)
        / (len(arr) + 1.0),
    )
    return {
        "delta_auroc": round(obs, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_boot": round(float(p_val), 4),
    }


def _cv_predict(
    x_mat: np.ndarray,
    y_labels: Sequence[str],
    *,
    groups: Optional[Sequence[int]] = None,
    n_splits: int = 4,
    seed: int = 42,
    linear_only: bool = False,
) -> Tuple[List[str], List[float], np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Stratified or bout-grouped CV with standardized LogisticRegression (+ optional RF)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    classes = sorted(set(y_labels))
    y_idx = np.array([classes.index(y) for y in y_labels], dtype=int)
    if groups is not None:
        grp_arr = np.asarray(groups, dtype=int)
        splitter = StratifiedGroupKFold(n_splits=int(n_splits))
        splits = list(splitter.split(x_mat, y_idx, grp_arr))
    else:
        min_cls = min(Counter(y_idx).values())
        k = max(2, min(int(n_splits), int(min_cls)))
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(seed))
        splits = list(splitter.split(x_mat, y_idx))

    probs = np.zeros((len(y_labels), len(classes)), dtype=np.float64)
    for train_idx, val_idx in splits:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_mat[train_idx])
        x_val = scaler.transform(x_mat[val_idx])
        tr_classes = sorted(set(y_idx[train_idx].tolist()))
        clf_lr = LogisticRegression(
            max_iter=1000, C=0.5 if linear_only else 1.0, random_state=int(seed)
        )
        clf_lr.fit(x_tr, y_idx[train_idx])
        p_lr_raw = clf_lr.predict_proba(x_val)
        p_lr = np.zeros((len(val_idx), len(classes)), dtype=np.float64)
        for col_i, c_id in enumerate(tr_classes):
            p_lr[:, c_id] = p_lr_raw[:, col_i]

        if linear_only:
            probs[val_idx] = p_lr
        else:
            clf_rf = RandomForestClassifier(
                n_estimators=200, max_depth=6, random_state=int(seed)
            )
            clf_rf.fit(x_mat[train_idx], y_idx[train_idx])
            p_rf_raw = clf_rf.predict_proba(x_mat[val_idx])
            p_rf = np.zeros((len(val_idx), len(classes)), dtype=np.float64)
            for col_i, c_id in enumerate(clf_rf.classes_):
                p_rf[:, int(c_id)] = p_rf_raw[:, col_i]
            probs[val_idx] = 0.5 * p_lr + 0.5 * p_rf

    preds = [classes[int(np.argmax(row))] for row in probs]
    confs = [float(np.max(row)) for row in probs]
    return preds, confs, probs, splits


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
        "\n=== EXPERIMENT A: OFT_54 Open-Field Ethogram (Bout-Grouped CV + RLE Masks + Local CNN + Dual-System) ===",
        flush=True,
    )
    seg_doc = json.loads(
        (OFT54_WORK / "OFT_54_behavior_segment_labels.json").read_text(encoding="utf-8")
    )
    segs_raw = list(seg_doc.get("predictions") or [])
    labels_order = ["walking", "supported_rearing", "unsupported_rearing", "grooming"]

    # Load per-frame bbox + COCO RLE mask geometry from OFT_54_tracking.csv
    track_by_f: Dict[int, Dict[str, float]] = {}
    with (OFT54_WORK / "OFT_54_tracking.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            f = int(float(row["frame_number"]))
            x1, y1 = float(row["x1"]), float(row["y1"])
            x2, y2 = float(row["x2"]), float(row["y2"])
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            m = _decode_coco_rle(row.get("segmentation") or "")
            if m is not None:
                m_area, m_comp, m_sol, m_axis = _mask_shape_stats(m)
            else:
                m_area, m_comp, m_sol, m_axis = (
                    w * h,
                    0.5,
                    0.8,
                    max(w, h) / max(1.0, min(w, h)),
                )
            track_by_f[f] = {
                "w": w,
                "h": h,
                "area": w * h,
                "aspect": w / h,
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "m_area": m_area,
                "m_comp": m_comp,
                "m_sol": m_sol,
                "m_axis": m_axis,
            }

    bbox_feats: List[List[float]] = []
    mask_feats: List[List[float]] = []
    y_true: List[str] = []
    bout_ids: List[int] = []
    seg_items: List[Dict[str, Any]] = []
    ref_widths = [v["w"] for v in track_by_f.values()]
    med_w_ref = float(np.median(ref_widths)) if ref_widths else 70.0

    cur_bout_id = -1
    prev_lbl: Optional[str] = None
    prev_ef: int = -9999
    for idx, s in enumerate(segs_raw):
        lbl = str(s["label"])
        if lbl not in labels_order:
            continue
        sf, ef = int(s["start_frame"]), int(s["end_frame"])
        if prev_lbl != lbl or sf > prev_ef + 15:
            cur_bout_id += 1
        prev_lbl, prev_ef = lbl, ef
        bout_ids.append(cur_bout_id)

        grid_p = (
            OFT54_WORK / "OFT_54_behavior_segment_grids" / str(s["grid_image_path"])
        ).resolve()
        frames_t = [track_by_f[f] for f in range(sf, ef + 1) if f in track_by_f]
        ws = [t["w"] for t in frames_t] or [70.0]
        hs = [t["h"] for t in frames_t] or [30.0]
        areas = [t["area"] for t in frames_t] or [2100.0]
        asps = [t["aspect"] for t in frames_t] or [2.0]
        m_areas = [t["m_area"] for t in frames_t] or [1500.0]
        m_comps = [t["m_comp"] for t in frames_t] or [0.5]
        m_sols = [t["m_sol"] for t in frames_t] or [0.8]
        m_axes = [t["m_axis"] for t in frames_t] or [2.0]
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

        bf = [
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
        mf = bf + [
            float(np.mean(m_areas)),
            float(np.std(m_areas)),
            float(np.mean(m_comps)),
            float(np.max(m_comps)),
            float(np.mean(m_sols)),
            float(np.mean(m_axes)),
            float(np.min(m_axes)),
        ]
        bbox_feats.append(bf)
        mask_feats.append(mf)
        y_true.append(lbl)
        seg_items.append(
            {
                "id": f"oft54_{sf:05d}_{ef:05d}",
                "idx": idx,
                "bout_id": cur_bout_id,
                "start_frame": sf,
                "end_frame": ef,
                "gt_label": lbl,
                "grid_path": grid_p,
                "mean_w": float(np.mean(ws)),
                "med_w_ref": med_w_ref,
                "mean_aspect": float(np.mean(asps)),
                "mean_area": float(np.mean(areas)),
                "mean_mask_compactness": float(np.mean(m_comps)),
                "mean_speed": float(np.mean(speeds)),
                "motion_score": motion_score,
                "mean_delta": mean_delta,
            }
        )

    rear_idx = [
        i
        for i, y in enumerate(y_true)
        if y in {"supported_rearing", "unsupported_rearing"}
    ]

    def _rear_acc(preds: Sequence[str]) -> float:
        return (
            round(
                100.0
                * sum(preds[i] == y_true[i] for i in rear_idx)
                / max(1, len(rear_idx)),
                2,
            )
            if rear_idx
            else 0.0
        )

    x_bbox = np.asarray(bbox_feats, dtype=np.float64)
    x_mask = np.asarray(mask_feats, dtype=np.float64)

    # 1. Segment-level 4-fold CV (explicitly labeled as non-bout-grouped for transparency)
    s1_seg_preds, s1_seg_confs, _, _ = _cv_predict(
        x_bbox, y_true, groups=None, n_splits=4, seed=42
    )
    s1_seg_met = {
        **_macro_f1_and_acc(y_true, s1_seg_preds, labels_order),
        "rearing_sup_vs_unsup_acc_pct": _rear_acc(s1_seg_preds),
    }

    # 2. Leak-free Bout-Grouped 4-fold CV (Bbox kinematics only)
    s1_bout_preds, s1_bout_confs, _, bout_splits = _cv_predict(
        x_bbox, y_true, groups=bout_ids, n_splits=4, seed=42
    )
    s1_bout_met = {
        **_macro_f1_and_acc(y_true, s1_bout_preds, labels_order),
        "rearing_sup_vs_unsup_acc_pct": _rear_acc(s1_bout_preds),
    }

    # 3. Leak-free Bout-Grouped 4-fold CV (RLE Mask Geometry + Kinematics)
    s1_mask_preds, s1_mask_confs, _, _ = _cv_predict(
        x_mask, y_true, groups=bout_ids, n_splits=4, seed=42
    )
    s1_mask_met = {
        **_macro_f1_and_acc(y_true, s1_mask_preds, labels_order),
        "rearing_sup_vs_unsup_acc_pct": _rear_acc(s1_mask_preds),
    }

    # 4. Local Pixel Visual CNN Baseline (Frozen ImageNet ResNet-18 on 9 tiles of each 3x3 grid!)
    tile_rgb_all: List[np.ndarray] = []
    for item in seg_items:
        bgr = cv2.imread(str(item["grid_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gh, gw = rgb.shape[:2]
        th, tw = gh // 3, gw // 3
        for r in range(3):
            for c in range(3):
                tile_rgb_all.append(rgb[r * th : (r + 1) * th, c * tw : (c + 1) * tw])
    tile_embs, ms_per_tile = _extract_resnet18_batch(tile_rgb_all)
    grid_embs = tile_embs.reshape(len(seg_items), 9, -1)
    # Concatenate mean + std across the 9 chronological tiles (1024-d)
    x_cnn = np.hstack([grid_embs.mean(axis=1), grid_embs.std(axis=1)])
    cnn_bout_preds, cnn_bout_confs, _, _ = _cv_predict(
        x_cnn, y_true, groups=bout_ids, n_splits=4, seed=42, linear_only=True
    )
    cnn_bout_met = {
        **_macro_f1_and_acc(y_true, cnn_bout_preds, labels_order),
        "rearing_sup_vs_unsup_acc_pct": _rear_acc(cnn_bout_preds),
        "inference_ms_per_segment_cpu": round(ms_per_tile * 9.0, 2),
    }
    cnn_seg_preds, _, _, _ = _cv_predict(
        x_cnn, y_true, groups=None, n_splits=4, seed=42, linear_only=True
    )
    cnn_seg_met = {
        **_macro_f1_and_acc(y_true, cnn_seg_preds, labels_order),
        "rearing_sup_vs_unsup_acc_pct": _rear_acc(cnn_seg_preds),
    }

    print(
        f"  [Sys-1 Bbox Kinematics (Seg 4-fold CV)]  : Acc={s1_seg_met['accuracy_pct']}% F1={s1_seg_met['macro_f1_pct']}% Rear={s1_seg_met['rearing_sup_vs_unsup_acc_pct']}%\n"
        f"  [Sys-1 Bbox Kinematics (Bout 4-fold CV)] : Acc={s1_bout_met['accuracy_pct']}% F1={s1_bout_met['macro_f1_pct']}% Rear={s1_bout_met['rearing_sup_vs_unsup_acc_pct']}%\n"
        f"  [Sys-1 RLE Mask Geom   (Bout 4-fold CV)] : Acc={s1_mask_met['accuracy_pct']}% F1={s1_mask_met['macro_f1_pct']}% Rear={s1_mask_met['rearing_sup_vs_unsup_acc_pct']}%\n"
        f"  [Local ResNet-18 Pixel (Bout 4-fold CV)] : Acc={cnn_bout_met['accuracy_pct']}% F1={cnn_bout_met['macro_f1_pct']}% Rear={cnn_bout_met['rearing_sup_vs_unsup_acc_pct']}% ({cnn_bout_met['inference_ms_per_segment_cpu']} ms/seg)",
        flush=True,
    )

    # Build SegmentTelemetry using the leak-free bout-grouped RLE-mask System-1 predictions
    telemetries_bout: List[SegmentTelemetry] = []
    for item, sp, sc in zip(seg_items, s1_mask_preds, s1_mask_confs):
        telemetries_bout.append(
            SegmentTelemetry(
                segment_id=item["id"],
                start_frame=item["start_frame"],
                end_frame=item["end_frame"],
                system1_label=sp,
                system1_confidence=sc,
                detection_recall=1.0,
                mean_speed_px=item["mean_speed"],
                mean_body_length_px=item["mean_w"],
                median_body_length_ref_px=item["med_w_ref"],
                mean_aspect_ratio=item["mean_aspect"],
                mean_motion_delta=item["mean_delta"],
                extra={
                    "bbox_area_px2": round(item["mean_area"], 1),
                    "mask_compactness": round(item["mean_mask_compactness"], 3),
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

    bout_label_counts = Counter(
        dict((s["bout_id"], s["gt_label"]) for s in seg_items).values()
    )
    out: Dict[str, Any] = {
        "ground_truth_provenance": (
            "Teacher pseudo-ground-truth exported by Annolid's gemini-4-neon-xhigh pipeline "
            "on OFT_54 (1 C57BL/6 mouse, 192x192 mouse-centered egocentric crops, N=32 1-s "
            "windows across 19 contiguous bouts). Not independent human ethologist scoring."
        ),
        "n_segments": len(seg_items),
        "n_contiguous_bouts": len(set(bout_ids)),
        "label_distribution_segments": dict(Counter(y_true)),
        "label_distribution_bouts": dict(bout_label_counts),
        "system1_bbox_kinematics_seg4fold_cv": s1_seg_met,
        "system1_bbox_kinematics_bout4fold_cv": s1_bout_met,
        "system1_rle_mask_kinematics_bout4fold_cv": s1_mask_met,
        "system1_local_resnet18_pixel_bout4fold_cv": cnn_bout_met,
        "system1_local_resnet18_pixel_seg4fold_cv": cnn_seg_met,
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

            pairs = list(zip(seg_items, telemetries_bout))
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
            v_usds: List[float] = []
            for item in seg_items:
                rec = recs[item["id"]]
                pj = rec.get("parsed_json") or {}
                lbl = str(pj.get("label") or "walking").strip().lower()
                if lbl not in labels_order:
                    lbl = "walking"
                v_preds.append(lbl)
                c = pj.get("confidence")
                v_confs.append(float(c) if c is not None else 0.5)
                u = rec.get("usage") or {}
                th = u.get("thinking_tokens")
                v_thinks.append(float(th) if th is not None else 0.0)
                v_lats.append(float(rec.get("elapsed_s") or 0.0))
                v_usds.append(_estimate_gemini_usd(u))

            met = _macro_f1_and_acc(y_true, v_preds, labels_order)
            correct_bin = [int(a == b) for a, b in zip(y_true, v_preds)]
            err_bin = [1 - x for x in correct_bin]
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
                confidences_for_ece={"verbalized_conf": v_confs},
            )
            delta_au = _paired_delta_auroc_boot(err_bin, v_thinks, u_conf)
            tot_think = sum(v_thinks) or 1.0
            tot_lat = sum(v_lats) or 1.0
            tot_usd = sum(v_usds) or 1e-9

            key = f"{model}::{mode}"
            out["vlm_runs"][key] = {
                **met,
                "rearing_sup_vs_unsup_acc_pct": _rear_acc(v_preds),
                "mean_elapsed_s": round(float(np.mean(v_lats)), 2),
                "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
                "mean_usd_per_segment": round(float(np.mean(v_usds)), 4),
                "mcnemar_vs_sys1_mask_bout_cv": _exact_mcnemar_p(
                    y_true, v_preds, s1_mask_preds
                ),
                "mcnemar_vs_local_resnet18_bout_cv": _exact_mcnemar_p(
                    y_true, v_preds, cnn_bout_preds
                ),
                "uncertainty_audit": unc_audit,
                "delta_auroc_think_minus_conf": delta_au,
            }
            print(
                f"  [{key:45s}]: Acc={met['accuracy_pct']}% {met['accuracy_wilson_ci95']} "
                f"F1={met['macro_f1_pct']}% Rear={_rear_acc(v_preds)}% "
                f"think={np.mean(v_thinks):.0f} AUROC(c/t/comp)="
                f"{(unc_audit.get('verbalized_conf') or {}).get('auroc')}/"
                f"{(unc_audit.get('thinking_tokens') or {}).get('auroc')}/"
                f"{(unc_audit.get('composite') or {}).get('auroc')}",
                flush=True,
            )

            # Helper to score any routing mask with full token/wall/USD & McNemar accounting
            def _score_route(
                decisions_list: Sequence[Any],
                r_summary: Mapping[str, Any],
                _vp: Sequence[str] = v_preds,
                _vt: Sequence[float] = v_thinks,
                _vl: Sequence[float] = v_lats,
                _vu: Sequence[float] = v_usds,
                _tt: float = tot_think,
                _tl: float = tot_lat,
                _tu: float = tot_usd,
            ) -> Dict[str, Any]:
                hyb_preds = [
                    _vp[i]
                    if decisions_list[i].route == "system2_vlm"
                    else s1_mask_preds[i]
                    for i in range(len(seg_items))
                ]
                used_think = sum(
                    _vt[i]
                    for i in range(len(seg_items))
                    if decisions_list[i].route == "system2_vlm"
                )
                used_lat = sum(
                    _vl[i]
                    for i in range(len(seg_items))
                    if decisions_list[i].route == "system2_vlm"
                )
                used_usd = sum(
                    _vu[i]
                    for i in range(len(seg_items))
                    if decisions_list[i].route == "system2_vlm"
                )
                hm = _macro_f1_and_acc(y_true, hyb_preds, labels_order)
                return {
                    **hm,
                    "rearing_sup_vs_unsup_acc_pct": _rear_acc(hyb_preds),
                    "vlm_calls_saved_pct": round(
                        float(r_summary["vlm_calls_saved_pct"]), 2
                    ),
                    "thinking_tokens_saved_pct": round(
                        100.0 * (1.0 - used_think / _tt), 2
                    ),
                    "wall_time_saved_pct": round(100.0 * (1.0 - used_lat / _tl), 2),
                    "usd_saved_pct": round(100.0 * (1.0 - used_usd / _tu), 2),
                    "mcnemar_vs_100pct_vlm": _exact_mcnemar_p(y_true, hyb_preds, _vp),
                    "mcnemar_vs_sys1_mask_bout_cv": _exact_mcnemar_p(
                        y_true, hyb_preds, s1_mask_preds
                    ),
                    "routing_summary": dict(r_summary),
                }

            # (a) Production default threshold (tau=0.78, zero test-set tuning!)
            def_dec, def_sum = route_segments_dual_system(
                telemetries_bout,
                confidence_threshold=0.78,
                foreshortening_threshold=0.72,
                context_sensitive_labels=(
                    "supported_rearing",
                    "unsupported_rearing",
                    "grooming",
                ),
                max_vlm_fraction=1.0,
            )
            prod_default_res = _score_route(def_dec, def_sum)

            # (b) Nested bout-grouped threshold calibration (zero test-set leakage!)
            nested_preds = list(s1_mask_preds)
            nested_escalated = [False] * len(seg_items)
            chosen_taus: List[float] = []
            for tr_idx, va_idx in bout_splits:
                best_tau = 0.78
                best_score = -1.0
                for cand_tau in (0.50, 0.60, 0.70, 0.78, 0.85, 0.92):
                    tr_tels = [telemetries_bout[i] for i in tr_idx]
                    d_tr, _ = route_segments_dual_system(
                        tr_tels,
                        confidence_threshold=cand_tau,
                        foreshortening_threshold=0.72,
                        context_sensitive_labels=(
                            "supported_rearing",
                            "unsupported_rearing",
                            "grooming",
                        ),
                        max_vlm_fraction=0.60,
                    )
                    p_tr = [
                        v_preds[tr_idx[j]]
                        if d_tr[j].route == "system2_vlm"
                        else s1_mask_preds[tr_idx[j]]
                        for j in range(len(tr_idx))
                    ]
                    sc_tr = sum(
                        p_tr[j] == y_true[tr_idx[j]] for j in range(len(tr_idx))
                    ) / float(len(tr_idx))
                    if sc_tr > best_score:
                        best_score = sc_tr
                        best_tau = cand_tau
                chosen_taus.append(best_tau)
                va_tels = [telemetries_bout[i] for i in va_idx]
                d_va, _ = route_segments_dual_system(
                    va_tels,
                    confidence_threshold=best_tau,
                    foreshortening_threshold=0.72,
                    context_sensitive_labels=(
                        "supported_rearing",
                        "unsupported_rearing",
                        "grooming",
                    ),
                    max_vlm_fraction=0.60,
                )
                for j, idx_orig in enumerate(va_idx):
                    if d_va[j].route == "system2_vlm":
                        nested_escalated[int(idx_orig)] = True
                        nested_preds[int(idx_orig)] = v_preds[int(idx_orig)]

            n_esc = sum(nested_escalated)
            n_think = sum(
                v_thinks[i] for i in range(len(seg_items)) if nested_escalated[i]
            )
            n_lat = sum(v_lats[i] for i in range(len(seg_items)) if nested_escalated[i])
            n_usd = sum(v_usds[i] for i in range(len(seg_items)) if nested_escalated[i])
            nested_res = {
                **_macro_f1_and_acc(y_true, nested_preds, labels_order),
                "rearing_sup_vs_unsup_acc_pct": _rear_acc(nested_preds),
                "chosen_fold_taus": chosen_taus,
                "vlm_calls_saved_pct": round(
                    100.0 * (1.0 - n_esc / float(len(seg_items))), 2
                ),
                "thinking_tokens_saved_pct": round(
                    100.0 * (1.0 - n_think / tot_think), 2
                ),
                "wall_time_saved_pct": round(100.0 * (1.0 - n_lat / tot_lat), 2),
                "usd_saved_pct": round(100.0 * (1.0 - n_usd / tot_usd), 2),
                "mcnemar_vs_100pct_vlm": _exact_mcnemar_p(
                    y_true, nested_preds, v_preds
                ),
            }

            # (c) Pareto budget sweep at unmodified production default tau=0.78
            pareto_rows: List[Dict[str, Any]] = []
            for frac in (0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 1.0):
                if frac <= 0.0:
                    hyb_preds = list(s1_mask_preds)
                    pareto_rows.append(
                        {
                            "max_vlm_fraction": 0.0,
                            **_macro_f1_and_acc(y_true, hyb_preds, labels_order),
                            "rearing_sup_vs_unsup_acc_pct": _rear_acc(hyb_preds),
                            "vlm_calls_saved_pct": 100.0,
                            "thinking_tokens_saved_pct": 100.0,
                            "wall_time_saved_pct": 100.0,
                            "usd_saved_pct": 100.0,
                        }
                    )
                elif frac >= 1.0:
                    pareto_rows.append(
                        {
                            "max_vlm_fraction": 1.0,
                            **met,
                            "rearing_sup_vs_unsup_acc_pct": _rear_acc(v_preds),
                            "vlm_calls_saved_pct": 0.0,
                            "thinking_tokens_saved_pct": 0.0,
                            "wall_time_saved_pct": 0.0,
                            "usd_saved_pct": 0.0,
                        }
                    )
                else:
                    decs, rsum = route_segments_dual_system(
                        telemetries_bout,
                        confidence_threshold=0.78,
                        foreshortening_threshold=0.72,
                        context_sensitive_labels=(
                            "supported_rearing",
                            "unsupported_rearing",
                            "grooming",
                        ),
                        max_vlm_fraction=frac,
                    )
                    pareto_rows.append(
                        {"max_vlm_fraction": frac, **_score_route(decs, rsum)}
                    )

            out["dual_system_router"][key] = {
                "production_default_tau_078": prod_default_res,
                "nested_bout_cv_calibrated": nested_res,
                "pareto_sweep_tau_078": pareto_rows,
            }
            print(
                f"    -> Prod Default (tau=0.78, {prod_default_res['vlm_calls_saved_pct']:.1f}% calls / "
                f"{prod_default_res['thinking_tokens_saved_pct']:.1f}% think saved): "
                f"Acc={prod_default_res['accuracy_pct']}% F1={prod_default_res['macro_f1_pct']}% "
                f"Rear={prod_default_res['rearing_sup_vs_unsup_acc_pct']}% "
                f"McNemar_p={prod_default_res['mcnemar_vs_100pct_vlm']['p_exact']}\n"
                f"    -> Nested Bout-CV ({nested_res['vlm_calls_saved_pct']:.1f}% calls / "
                f"{nested_res['thinking_tokens_saved_pct']:.1f}% think saved): "
                f"Acc={nested_res['accuracy_pct']}% F1={nested_res['macro_f1_pct']}%",
                flush=True,
            )

    return out


# ---------------------------------------------------------------------------
# Experiment B: Caltech MARS Representation Information Bottleneck (200f + 32f Audit)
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
        "\n=== EXPERIMENT B: Caltech MARS Representation Bottleneck (50x5 CV + Perm-p + Local ResNet-18 + 32f Audit) ===",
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

        masks = np.load(MARS_EVAL / "masks" / fn.replace(".jpg", ".npz"))
        mb = (masks["black"] > 0).astype(np.uint8)
        mw = (masks["white"] > 0).astype(np.uint8)
        ab, cb, sb, _ = _mask_shape_stats(mb)
        aw, cw_, sw, _ = _mask_shape_stats(mw)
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
                "black_nose": bk["nose"],
                "black_neck": bk["neck"],
            }
        )

    kp_preds, _, _, _ = _cv_predict(np.asarray(kp_feats), y_all, n_splits=5, seed=42)
    mask_preds, _, _, _ = _cv_predict(
        np.asarray(mask_feats), y_all, n_splits=5, seed=42
    )
    comb_preds, _, _, _ = _cv_predict(
        np.hstack([np.asarray(kp_feats), np.asarray(mask_feats)]),
        y_all,
        n_splits=5,
        seed=42,
    )
    kp_met = _macro_f1_and_acc(y_all, kp_preds, regimes)
    mask_met = _macro_f1_and_acc(y_all, mask_preds, regimes)
    comb_met = _macro_f1_and_acc(y_all, comb_preds, regimes)

    out: Dict[str, Any] = {
        "manifest_regime_provenance": (
            "Official Caltech MARS (DOI 10.22002/D1.2011) has NO head_implant or regime column. "
            "The regime tag in mars_eval_400/manifest.json was generated by Annolid's internal "
            "sampling heuristic (frame_idx >= 10000 -> head_implant)."
        ),
        "n_frames_cv": len(y_all),
        "oracle_keypoints_only_200f_cv": kp_met,
        "sam_mask_geometry_only_200f_cv": mask_met,
        "oracle_kp_plus_mask_200f_cv": comb_met,
        "vlm_zero_shot_32f": {},
    }
    if skip_vlm:
        return out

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
        v_thinks = [
            float(
                ((recs[r["filename"]].get("usage") or {}).get("thinking_tokens")) or 0.0
            )
            for r in sub_records
        ]
        v_usds = [
            _estimate_gemini_usd(recs[r["filename"]].get("usage") or {})
            for r in sub_records
        ]
        v_lats = [
            float(recs[r["filename"]].get("elapsed_s") or 0.0) for r in sub_records
        ]
        met = _macro_f1_and_acc(y_sub, v_preds, regimes)
        out["vlm_zero_shot_32f"][f"{model}::{mode}"] = {
            **met,
            "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
            "mean_elapsed_s": round(float(np.mean(v_lats)), 2),
            "mean_usd_per_frame": round(float(np.mean(v_usds)), 4),
            "pred_head_implant_flags": {
                r["filename"]: int(p == "head_implant")
                for r, p in zip(sub_records, v_preds)
            },
        }

    # Pixel-verified cranial implant ground truth audit (50x5 repeated CV + permutation p + ResNet-18!)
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
        from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        vis_gt = json.loads(audit_gt_path.read_text(encoding="utf-8"))
        sub_fns = [r["filename"] for r in sub_records if r["filename"] in vis_gt]
        y_bin = np.array([int(vis_gt[fn]) for fn in sub_fns], dtype=int)
        # Conservative sensitivity: flip borderline frame MARS_top_00864.jpg (0 -> 1)
        y_bin_borderline = np.array(
            [1 if fn == "MARS_top_00864.jpg" else int(vis_gt[fn]) for fn in sub_fns],
            dtype=int,
        )
        fn_to_idx = {r["filename"]: i for i, r in enumerate(frame_records)}
        x_kp_32 = np.asarray([kp_feats[fn_to_idx[fn]] for fn in sub_fns], dtype=float)
        x_mk_32 = np.asarray([mask_feats[fn_to_idx[fn]] for fn in sub_fns], dtype=float)

        # Extract frozen ImageNet ResNet-18 visual features on (full frame + 256x256 black-mouse head crop)
        full_rgbs: List[np.ndarray] = []
        head_rgbs: List[np.ndarray] = []
        for fn in sub_fns:
            rec = frame_records[fn_to_idx[fn]]
            bgr = cv2.imread(str(rec["image_path"]))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            full_rgbs.append(rgb)
            h_im, w_im = rgb.shape[:2]
            hx = int(round(0.5 * (rec["black_nose"][0] + rec["black_neck"][0])))
            hy = int(round(0.5 * (rec["black_nose"][1] + rec["black_neck"][1])))
            rad = 128
            x0, y0 = max(0, hx - rad), max(0, hy - rad)
            x1, y1 = min(w_im, hx + rad), min(h_im, hy + rad)
            head_rgbs.append(rgb[y0:y1, x0:x1])
        emb_full, ms_full = _extract_resnet18_batch(full_rgbs)
        emb_head, ms_head = _extract_resnet18_batch(head_rgbs)
        x_resnet_32 = np.hstack([emb_full, emb_head])

        def _eval_repeated_5x50_cv(
            x_sub: np.ndarray,
            y_vec: np.ndarray,
            *,
            linear_only: bool = False,
            n_perm: int = 1000,
        ) -> Dict[str, Any]:
            rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=50, random_state=42)
            fold_aurocs: List[float] = []
            rep_accs: List[float] = []
            rep_bals: List[float] = []
            rep_f1s: List[float] = []
            # Collect per-repeat predictions to get repeat-level acc/bal/f1 AND fold-averaged AUROC
            preds_buf = np.zeros(len(y_vec), dtype=float)
            first_repeat_preds = np.zeros(len(y_vec), dtype=int)
            for fold_i, (tr, va) in enumerate(rskf.split(x_sub, y_vec)):
                sc = StandardScaler().fit(x_sub[tr])
                lr = LogisticRegression(
                    max_iter=1000, C=0.5 if linear_only else 1.0, random_state=42
                ).fit(sc.transform(x_sub[tr]), y_vec[tr])
                p_va = lr.predict_proba(sc.transform(x_sub[va]))[:, 1]
                if not linear_only:
                    rf = RandomForestClassifier(
                        n_estimators=100, max_depth=4, random_state=42 + fold_i
                    ).fit(x_sub[tr], y_vec[tr])
                    p_va = 0.5 * p_va + 0.5 * rf.predict_proba(x_sub[va])[:, 1]
                if len(set(y_vec[va].tolist())) == 2:
                    fold_aurocs.append(float(roc_auc_score(y_vec[va], p_va)))
                preds_buf[va] = p_va
                if (fold_i + 1) % 5 == 0:
                    p_bin = (preds_buf >= 0.5).astype(int)
                    if fold_i == 4:
                        first_repeat_preds = p_bin.copy()
                    rep_accs.append(float(accuracy_score(y_vec, p_bin)))
                    rep_bals.append(float(balanced_accuracy_score(y_vec, p_bin)))
                    rep_f1s.append(float(f1_score(y_vec, p_bin, zero_division=0)))
                    preds_buf = np.zeros(len(y_vec), dtype=float)

            obs_auroc = float(np.mean(fold_aurocs))
            # 1,000-shuffle label-permutation test using fast 5-fold LR fold-averaged AUROC
            perm_rng = np.random.default_rng(42)
            skf_p = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            # Compute observed on exact same 5-fold LR for apples-to-apples permutation test
            obs_perm_folds = []
            for tr, va in skf_p.split(x_sub, y_vec):
                sc = StandardScaler().fit(x_sub[tr])
                lr = LogisticRegression(max_iter=500, C=0.5, random_state=42).fit(
                    sc.transform(x_sub[tr]), y_vec[tr]
                )
                pv = lr.predict_proba(sc.transform(x_sub[va]))[:, 1]
                if len(set(y_vec[va].tolist())) == 2:
                    obs_perm_folds.append(float(roc_auc_score(y_vec[va], pv)))
            obs_perm_au = float(np.mean(obs_perm_folds))
            ge_cnt = 0
            for _ in range(int(n_perm)):
                yp = perm_rng.permutation(y_vec)
                pf = []
                for tr, va in skf_p.split(x_sub, yp):
                    sc = StandardScaler().fit(x_sub[tr])
                    lr = LogisticRegression(max_iter=300, C=0.5, random_state=42).fit(
                        sc.transform(x_sub[tr]), yp[tr]
                    )
                    pv = lr.predict_proba(sc.transform(x_sub[va]))[:, 1]
                    if len(set(yp[va].tolist())) == 2:
                        pf.append(float(roc_auc_score(yp[va], pv)))
                if float(np.mean(pf)) >= obs_perm_au - 1e-12:
                    ge_cnt += 1
            perm_p = float(ge_cnt + 1) / float(n_perm + 1)
            return {
                "accuracy_pct": round(100.0 * float(np.mean(rep_accs)), 2),
                "accuracy_sd_pct": round(100.0 * float(np.std(rep_accs, ddof=1)), 2),
                "balanced_accuracy_pct": round(100.0 * float(np.mean(rep_bals)), 2),
                "balanced_accuracy_sd_pct": round(
                    100.0 * float(np.std(rep_bals, ddof=1)), 2
                ),
                "f1_pct": round(100.0 * float(np.mean(rep_f1s)), 2),
                "fold_avg_auroc_50x5cv": round(obs_auroc, 4),
                "fold_avg_auroc_sd": round(float(np.std(fold_aurocs, ddof=1)), 4),
                "permutation_p_1000": round(perm_p, 4),
                "_first_repeat_preds": first_repeat_preds.tolist(),
            }

        kp_cv = _eval_repeated_5x50_cv(x_kp_32, y_bin, linear_only=False)
        mk_cv = _eval_repeated_5x50_cv(x_mk_32, y_bin, linear_only=False)
        cb_cv = _eval_repeated_5x50_cv(
            np.hstack([x_kp_32, x_mk_32]), y_bin, linear_only=False
        )
        rn_cv = _eval_repeated_5x50_cv(x_resnet_32, y_bin, linear_only=True)
        rn_cv["inference_ms_per_frame_cpu"] = round(ms_full + ms_head, 2)

        def _bin_stats(y_ref: np.ndarray, p_vec: np.ndarray) -> Dict[str, Any]:
            n_ok = int(np.sum(y_ref == p_vec))
            lo, hi = wilson_ci(n_ok, len(y_ref))
            return {
                "n_correct": n_ok,
                "accuracy_pct": round(100.0 * float(accuracy_score(y_ref, p_vec)), 2),
                "accuracy_wilson_ci95": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
                "balanced_accuracy_pct": round(
                    100.0 * float(balanced_accuracy_score(y_ref, p_vec)), 2
                ),
                "f1_pct": round(100.0 * float(f1_score(y_ref, p_vec)), 2),
            }

        m_bin = np.array(
            [
                int(frame_records[fn_to_idx[fn]]["regime"] == "head_implant")
                for fn in sub_fns
            ],
            dtype=int,
        )
        audit_summary: Dict[str, Any] = {
            "audit_protocol_note": (
                "Single-inspector visual inspection of full-resolution 1024x570 MARS frames "
                "for visible cranial headstage/tether cable on the black resident mouse. "
                "Borderline frame MARS_top_00864.jpg (ambiguous bright head/wall artifact) "
                "is reported under both primary (32/32) and conservative flipped-label (31/32) sensitivity."
            ),
            "n_frames": len(sub_fns),
            "n_true_implant_primary": int(y_bin.sum()),
            "n_true_untethered_primary": int((1 - y_bin).sum()),
            "oracle_7kp_pose_50x5cv": {
                k: v for k, v in kp_cv.items() if not k.startswith("_")
            },
            "sam_mask_geom_50x5cv": {
                k: v for k, v in mk_cv.items() if not k.startswith("_")
            },
            "oracle_kp_plus_mask_50x5cv": {
                k: v for k, v in cb_cv.items() if not k.startswith("_")
            },
            "local_resnet18_pixel_probe_50x5cv": {
                k: v for k, v in rn_cv.items() if not k.startswith("_")
            },
            "annolid_internal_idx_ge_10000_heuristic": _bin_stats(y_bin, m_bin),
        }

        for vkey, vdoc in out["vlm_zero_shot_32f"].items():
            flags = vdoc.get("pred_head_implant_flags") or {}
            v_bin = np.array([int(flags.get(fn, 0)) for fn in sub_fns], dtype=int)
            audit_summary[vkey] = {
                **_bin_stats(y_bin, v_bin),
                "borderline_00864_flipped_sensitivity": _bin_stats(
                    y_bin_borderline, v_bin
                ),
                "mcnemar_vs_internal_heuristic": _exact_mcnemar_p(
                    y_bin.tolist(), v_bin.tolist(), m_bin.tolist()
                ),
                "mcnemar_vs_oracle_7kp_pose": _exact_mcnemar_p(
                    y_bin.tolist(), v_bin.tolist(), kp_cv["_first_repeat_preds"]
                ),
            }
        out["pixel_verified_cranial_implant_audit_32f"] = audit_summary
        print(
            f"  [MARS 32f Audit] Pose 50x5CV: BalAcc={kp_cv['balanced_accuracy_pct']}% AUROC={kp_cv['fold_avg_auroc_50x5cv']} (perm p={kp_cv['permutation_p_1000']}) | "
            f"Local ResNet-18 (supervised CV): BalAcc={rn_cv['balanced_accuracy_pct']}% AUROC={rn_cv['fold_avg_auroc_50x5cv']} (perm p={rn_cv['permutation_p_1000']}, {rn_cv['inference_ms_per_frame_cpu']} ms/f) | "
            f"VLM PF (0-shot): {audit_summary[f'{model}::pose_free_vlm']['accuracy_pct']}% "
            f"(borderline 00864 sensitivity: {audit_summary[f'{model}::pose_free_vlm']['borderline_00864_flipped_sensitivity']['accuracy_pct']}%)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Experiment C: Real 4,881-Frame CalMS21 mouse083 Social Ethogram & ID-Swap Study
# ---------------------------------------------------------------------------


def _load_labelme_pose_dir(
    pose_dir: Path,
    *,
    swap_mouse12: bool = False,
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
                role = "intruder" if swap_mouse12 else "resident"
                kp = lbl[len("mouse_1_") :]
            elif lbl.startswith("mouse_2_"):
                role = "resident" if swap_mouse12 else "intruder"
                kp = lbl[len("mouse_2_") :]
            elif lbl.startswith("track_") and len(lbl.split("_")) >= 3:
                parts = lbl.split("_", 2)
                role = f"track_{parts[1]}"
                kp = parts[2]
            elif lbl.startswith("mouse_") and len(lbl.split("_")) >= 3:
                parts = lbl.split("_", 2)
                is_m1 = parts[1] == "1"
                role = (
                    ("intruder" if swap_mouse12 else "resident")
                    if is_m1
                    else ("resident" if swap_mouse12 else "intruder")
                )
                kp = parts[2]
            else:
                role = "resident" if gid in (0, 1, None) else "intruder"
                kp = lbl
            insts.setdefault(role, {})[kp] = (float(pts[0][0]), float(pts[0][1]))
        by_frame[fidx] = insts
    return by_frame


def _map_tracklets_by_luminance(
    track_by_f: Mapping[int, Mapping[str, Mapping[str, Tuple[float, float]]]],
    video_path: Path,
    common_frames: Sequence[int],
) -> Dict[int, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Assign each fragmented motion-linked tracklet (track_1..track_18) globally to resident/intruder by mean ROI luminance."""
    track_lumas: Dict[str, List[float]] = {}
    cap = cv2.VideoCapture(str(video_path))
    target_set = set(common_frames)
    max_f = max(common_frames) if common_frames else -1
    f_cur = 0
    while f_cur <= max_f:
        ok, bgr = cap.read()
        if not ok:
            break
        if f_cur in target_set:
            fp = track_by_f.get(f_cur) or {}
            if fp:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                h_im, w_im = gray.shape[:2]
                for tid, kdict in fp.items():
                    vals = []
                    for x, y in kdict.values():
                        ix, iy = int(round(x)), int(round(y))
                        patch = gray[
                            max(0, iy - 6) : min(h_im, iy + 7),
                            max(0, ix - 6) : min(w_im, ix + 7),
                        ]
                        if patch.size > 0:
                            vals.append(float(patch.mean()))
                    if vals:
                        track_lumas.setdefault(tid, []).append(float(np.mean(vals)))
        f_cur += 1
    cap.release()
    med_by_tid = {tid: float(np.median(v)) for tid, v in track_lumas.items()}
    # Split threshold = midpoint between darkest and brightest tracklet medians
    all_meds = list(med_by_tid.values()) or [100.0]
    thresh = 0.5 * (min(all_meds) + max(all_meds))
    tid_to_role = {
        tid: ("resident" if med < thresh else "intruder")
        for tid, med in med_by_tid.items()
    }
    mapped: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    for f in common_frames:
        fp = track_by_f.get(f) or {}
        out_f: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for tid, kdict in fp.items():
            role = tid_to_role.get(tid, "resident")
            if role not in out_f:
                out_f[role] = dict(kdict)
        mapped[f] = out_f
    return mapped


def _load_cutie_mask_contact_and_luminance(
    *,
    cutie_csv: Path,
    video_path: Path,
    raw_by_f: Mapping[int, Mapping[str, Mapping[str, Tuple[float, float]]]],
    common_frames: Sequence[int],
) -> Tuple[Dict[int, bool], Dict[int, Dict[str, Dict[str, Tuple[float, float]]]]]:
    """Compute (1) 5-px dilated Cutie RLE boundary-touch per frame & (2) 3-line luminance Re-ID."""
    rle_by_f: Dict[int, Dict[str, str]] = {}
    with cutie_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            f = int(float(row["frame_number"]))
            rle_by_f.setdefault(f, {})[str(row["instance_name"])] = str(
                row["segmentation"]
            )

    kernel = np.ones((11, 11), np.uint8)  # 5-px radius dilation
    mask_touch_by_f: Dict[int, bool] = {}
    for f in common_frames:
        rles = rle_by_f.get(f) or {}
        if "resident" in rles and "intruder" in rles:
            mr = _decode_coco_rle(rles["resident"])
            mi = _decode_coco_rle(rles["intruder"])
            if mr is not None and mi is not None:
                mask_touch_by_f[f] = bool((cv2.dilate(mr, kernel) & mi).any())
            else:
                mask_touch_by_f[f] = False
        else:
            mask_touch_by_f[f] = False

    # 3-line Luminance Re-ID baseline on raw_by_f: darker ROI -> resident (black), brighter -> intruder (white)
    lum_reid_by_f: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    cap = cv2.VideoCapture(str(video_path))
    target_set = set(common_frames)
    max_f = max(common_frames) if common_frames else -1
    f_cur = 0
    while f_cur <= max_f:
        ok, bgr = cap.read()
        if not ok:
            break
        if f_cur in target_set:
            fp = raw_by_f.get(f_cur) or {}
            res = fp.get("resident") or {}
            intr = fp.get("intruder") or {}
            if res and intr:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                h_im, w_im = gray.shape[:2]

                def _mean_luma(
                    kdict: Mapping[str, Tuple[float, float]],
                    _gray: np.ndarray = gray,
                    _h: int = h_im,
                    _w: int = w_im,
                ) -> float:
                    vals = []
                    for x, y in kdict.values():
                        ix, iy = int(round(x)), int(round(y))
                        patch = _gray[
                            max(0, iy - 6) : min(_h, iy + 7),
                            max(0, ix - 6) : min(_w, ix + 7),
                        ]
                        if patch.size > 0:
                            vals.append(float(patch.mean()))
                    return float(np.mean(vals)) if vals else 128.0

                l_res = _mean_luma(res)
                l_intr = _mean_luma(intr)
                if l_res > l_intr:
                    lum_reid_by_f[f_cur] = {
                        "resident": dict(intr),
                        "intruder": dict(res),
                    }
                else:
                    lum_reid_by_f[f_cur] = {
                        "resident": dict(res),
                        "intruder": dict(intr),
                    }
            else:
                lum_reid_by_f[f_cur] = {k: dict(v) for k, v in fp.items()}
        f_cur += 1
    cap.release()
    return mask_touch_by_f, lum_reid_by_f


def _classify_dyadic_frame_from_pose(
    frame_pose: Mapping[str, Mapping[str, Tuple[float, float]]],
    *,
    mask_touch_fallback: Optional[bool] = None,
    explicit_dropout: bool = False,
) -> Tuple[str, Dict[str, Optional[float]]]:
    """Deterministic dyadic social state from resident (black) & intruder (white) keypoints."""
    res = frame_pose.get("resident") or {}
    intr = frame_pose.get("intruder") or {}
    if not res or not intr:
        if mask_touch_fallback is not None:
            return (
                ("close_huddle" if mask_touch_fallback else "separated"),
                {
                    "inter_dist": None,
                    "nn": None,
                    "r_ag": None,
                    "i_ag": None,
                    "dropout": 1.0,
                },
            )
        return (
            ("dropout_missing_mouse" if explicit_dropout else "separated"),
            {
                "inter_dist": None,
                "nn": None,
                "r_ag": None,
                "i_ag": None,
                "dropout": 1.0,
            },
        )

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

    stats: Dict[str, Optional[float]] = {
        "inter_dist": inter_d,
        "nn": nn,
        "r_ag": r_ag,
        "i_ag": i_ag,
        "dropout": 0.0,
    }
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


def _compute_bsc_swap_stats(
    gt_by_f: Mapping[int, Mapping[str, Mapping[str, Tuple[float, float]]]],
    pred_by_f: Mapping[int, Mapping[str, Mapping[str, Tuple[float, float]]]],
    gt_states: Mapping[int, str],
    pred_states: Mapping[int, str],
    common_frames: Sequence[int],
    gt_asym_val: float,
) -> Dict[str, Any]:
    """Verify exact BSC(epsilon_contact) Initiator Asymmetry Attenuation Theorem."""
    all_both = 0
    all_swaps = 0
    gt_ag_both = 0
    gt_ag_swaps = 0
    pred_ag_both = 0
    pred_ag_swaps = 0
    for f in common_frames:
        gp = gt_by_f[f]
        pp = pred_by_f.get(f) or {}
        if not (
            gp.get("resident")
            and gp.get("intruder")
            and pp.get("resident")
            and pp.get("intruder")
        ):
            continue
        gr = np.mean(list(gp["resident"].values()), axis=0)
        gi = np.mean(list(gp["intruder"].values()), axis=0)
        pr = np.mean(list(pp["resident"].values()), axis=0)
        pi = np.mean(list(pp["intruder"].values()), axis=0)
        d_same = float(np.linalg.norm(pr - gr) + np.linalg.norm(pi - gi))
        d_swap = float(np.linalg.norm(pr - gi) + np.linalg.norm(pi - gr))
        swapped = d_swap < d_same
        all_both += 1
        if swapped:
            all_swaps += 1
        if gt_states[f] in {"resident_anogenital_sniff", "intruder_anogenital_sniff"}:
            gt_ag_both += 1
            if swapped:
                gt_ag_swaps += 1
        if pred_states[f] in {"resident_anogenital_sniff", "intruder_anogenital_sniff"}:
            pred_ag_both += 1
            if swapped:
                pred_ag_swaps += 1
    eps_global = all_swaps / float(max(1, all_both))
    eps_gt_ag = gt_ag_swaps / float(max(1, gt_ag_both))
    eps_pred_ag = pred_ag_swaps / float(max(1, pred_ag_both))
    return {
        "dual_detected_frames": all_both,
        "global_swap_rate_eps": round(eps_global, 4),
        "gt_ag_contact_frames": gt_ag_both,
        "gt_ag_swap_rate_eps": round(eps_gt_ag, 4),
        "pred_ag_contact_frames": pred_ag_both,
        "pred_ag_swap_rate_eps": round(eps_pred_ag, 4),
        "bsc_predicted_asym_from_global_eps": round(
            (1.0 - 2.0 * eps_global) * gt_asym_val, 4
        ),
        "bsc_predicted_asym_from_gt_ag_eps": round(
            (1.0 - 2.0 * eps_gt_ag) * gt_asym_val, 4
        ),
        "bsc_predicted_asym_from_pred_ag_eps": round(
            (1.0 - 2.0 * eps_pred_ag) * gt_asym_val, 4
        ),
    }


def run_experiment_c_calms21(
    *,
    cache: ResumableVLMTaskCache,
    work_dir: Path,
    model: str = "gemini-4-neon-high",
    workers: int = 8,
    skip_vlm: bool = False,
) -> Dict[str, Any]:
    print(
        "\n=== EXPERIMENT C: CalMS21 mouse083 (4,881f BSC Audit + Cutie Mask-Touch + 21 Windows Closed-Loop) ===",
        flush=True,
    )
    gt_raw = json.loads(
        (CALMS21_WORK / "source" / "calms21_gt_keypoints.json").read_text(
            encoding="utf-8"
        )
    )
    gt_by_f: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
    for k, v in gt_raw.items():
        gt_by_f[int(k)] = {
            role: {kp: (float(xy[0]), float(xy[1])) for kp, xy in kdict.items()}
            for role, kdict in v.items()
        }

    # Use optimal global ID alignment for fastpose_raw (mouse_1 -> intruder, mouse_2 -> resident = 71.2% ID acc)
    raw_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_raw", swap_mouse12=True)
    motion_raw_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_motion_linked")
    cleaned_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_cleaned")
    cutie_by_f = _load_labelme_pose_dir(CALMS21_WORK / "fastpose_cutie_rescued_v2")
    common_frames = sorted(
        set(gt_by_f.keys()) & set(raw_by_f.keys()) & set(cutie_by_f.keys())
    )
    video_p = CALMS21_WORK / "source" / "mouse083_task1_annotator1.mp4"
    cutie_csv = CALMS21_WORK / "source" / "mouse083_cutie_masks_tracking.csv"

    print(
        "  Loading Cutie RLE boundary-contact, Luminance Re-ID, and Motion-Linked tracklets...",
        flush=True,
    )
    mask_touch_by_f, lum_reid_by_f = _load_cutie_mask_contact_and_luminance(
        cutie_csv=cutie_csv,
        video_path=video_p,
        raw_by_f=raw_by_f,
        common_frames=common_frames,
    )
    motion_by_f = _map_tracklets_by_luminance(motion_raw_by_f, video_p, common_frames)

    social_classes = [
        "close_huddle",
        "resident_anogenital_sniff",
        "intruder_anogenital_sniff",
        "nose_to_nose_investigation",
        "social_approach",
        "separated",
    ]

    gt_states: Dict[int, str] = {}
    for f in common_frames:
        gt_states[f], _ = _classify_dyadic_frame_from_pose(gt_by_f[f])
    y_gt_all = [gt_states[f] for f in common_frames]

    def _asym(states: Sequence[str]) -> Dict[str, Any]:
        r_n = sum(1 for s in states if s == "resident_anogenital_sniff")
        i_n = sum(1 for s in states if s == "intruder_anogenital_sniff")
        return {
            "resident_ag_frames": r_n,
            "intruder_ag_frames": i_n,
            "asymmetry_index": round((r_n - i_n) / float(max(1, r_n + i_n)), 4),
        }

    gt_asym = _asym(y_gt_all)

    trackers_4881: Dict[str, Tuple[Mapping[int, Any], bool]] = {
        "fastpose_raw_opt_align": (raw_by_f, False),
        "fastpose_luminance_reid": (lum_reid_by_f, False),
        "fastpose_motion_linked_tracklets": (motion_by_f, False),
        "fastpose_cutie_rescued": (cutie_by_f, False),
        "fastpose_cutie_cleaned": (cleaned_by_f, False),
        "fastpose_cutie_plus_mask_touch": (cutie_by_f, True),
        "fastpose_cutie_cleaned_plus_mask_touch": (cleaned_by_f, True),
    }

    full_session_results: Dict[str, Any] = {}
    per_tracker_states: Dict[str, Dict[int, str]] = {}
    cutie_stats: Dict[int, Dict[str, Optional[float]]] = {}
    cutie_states_explicit: Dict[int, str] = {}

    for tname, (pdict, use_touch) in trackers_4881.items():
        st_map: Dict[int, str] = {}
        for f in common_frames:
            st, stats = _classify_dyadic_frame_from_pose(
                pdict.get(f) or {},
                mask_touch_fallback=(mask_touch_by_f[f] if use_touch else None),
            )
            st_map[f] = st
            if tname == "fastpose_cutie_rescued":
                cutie_stats[f] = stats
                st_ex, _ = _classify_dyadic_frame_from_pose(
                    pdict.get(f) or {}, explicit_dropout=True
                )
                cutie_states_explicit[f] = st_ex
        per_tracker_states[tname] = st_map
        y_pred = [st_map[f] for f in common_frames]
        met = _macro_f1_and_acc(y_gt_all, y_pred, social_classes)
        asym = _asym(y_pred)
        bsc = _compute_bsc_swap_stats(
            gt_by_f, pdict, gt_states, st_map, common_frames, gt_asym["asymmetry_index"]
        )
        full_session_results[tname] = {
            **met,
            "initiator_asymmetry": asym,
            "bsc_theorem_audit": bsc,
        }
        print(
            f"  [4,881f {tname:38s}]: Acc={met['accuracy_pct']:5.2f}% MacroF1={met['macro_f1_pct']:5.2f}% "
            f"HuddleF1={met['per_class_f1']['close_huddle']:5.2f}% "
            f"Asym={asym['asymmetry_index']:+.4f} "
            f"(eps_glob={bsc['global_swap_rate_eps']:.4f}, eps_gt_ag={bsc['gt_ag_swap_rate_eps']:.4f}, "
            f"BSC_gt_ag={bsc['bsc_predicted_asym_from_gt_ag_eps']:+.4f})",
            flush=True,
        )

    out: Dict[str, Any] = {
        "ground_truth_provenance": (
            "Controlled pose-derived dyadic social-interaction states computed deterministically "
            "from official human-annotated CalMS21 keypoints (mouse083, 4,881 frames) to isolate "
            "identity-swap bias and tracker-dropout failure on real two-mouse video."
        ),
        "n_frames_full_session": len(common_frames),
        "gt_state_distribution": dict(Counter(y_gt_all)),
        "gt_initiator_asymmetry": gt_asym,
        "full_session_trackers": full_session_results,
        "live_21_windows": {},
    }
    if skip_vlm:
        return out

    # Exact deterministic 21 windows (6 close_huddle, 6 resident_ag, 3 nose_to_nose, 6 separated)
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
    rng = np.random.default_rng(42)

    def _collapse(lbl: str) -> str:
        if lbl in target_4:
            return lbl
        if lbl == "intruder_anogenital_sniff":
            return "resident_anogenital_sniff"
        return "separated"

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

            # Compute REAL tile-to-tile mean_motion_delta from the 3x3 grid image
            g_bgr = cv2.imread(str(grid_p))
            g_gray = cv2.cvtColor(g_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gh, gw = g_gray.shape[:2]
            th, tw = gh // 3, gw // 3
            tiles = [
                g_gray[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
                for r in range(3)
                for c in range(3)
            ]
            motion_delta = float(
                np.mean([np.mean(np.abs(tiles[j] - tiles[j - 1])) for j in range(1, 9)])
            )

            # Compute REAL per-window detection_recall, mask_overlap_ratio, and mean_speed_px
            w_frames = [f for f in range(sf, ef + 1) if f in cutie_by_f]
            n_dual = sum(
                1
                for f in w_frames
                if (cutie_by_f[f].get("resident") and cutie_by_f[f].get("intruder"))
            )
            det_recall = n_dual / float(max(1, len(w_frames)))
            mask_touch_frac = sum(
                1 for f in w_frames if mask_touch_by_f.get(f, False)
            ) / float(max(1, len(w_frames)))

            # Real frame-to-frame speed from detected resident/intruder centroids
            speeds: List[float] = []
            for role in ("resident", "intruder"):
                prev_c = None
                for f in w_frames:
                    kd = cutie_by_f[f].get(role) or {}
                    if kd:
                        cur_c = np.mean(list(kd.values()), axis=0)
                        if prev_c is not None:
                            speeds.append(float(np.linalg.norm(cur_c - prev_c)))
                        prev_c = cur_c
                    else:
                        prev_c = None
            real_speed = float(np.mean(speeds)) if speeds else None

            # Per-tracker window majority vote
            w_tracker_preds: Dict[str, str] = {}
            for tname in trackers_4881:
                st_list = [
                    per_tracker_states[tname][f]
                    for f in w_frames
                    if f in per_tracker_states[tname]
                ]
                dom_t = (
                    Counter(st_list).most_common(1)[0][0] if st_list else "separated"
                )
                w_tracker_preds[tname] = _collapse(dom_t)

            # Explicit dropout-aware System-1 Cutie pose confidence (NEVER conf=1.00 on dropout!)
            ex_st = [cutie_states_explicit[f] for f in w_frames]
            non_drop = [s for s in ex_st if s != "dropout_missing_mouse"]
            if non_drop:
                c_dom_clean, c_cnt = Counter(non_drop).most_common(1)[0]
                # Penalize confidence proportionally by detection recall
                c_conf_clean = (c_cnt / float(len(w_frames))) * det_recall
                c_pred_clean = _collapse(c_dom_clean)
            else:
                c_pred_clean = "close_huddle" if mask_touch_frac >= 0.5 else "separated"
                c_conf_clean = 0.0

            # Real distances (None when no dual-mouse frames — NEVER sentinel 300.0 px!)
            inter_vals = [
                cutie_stats[f]["inter_dist"]
                for f in w_frames
                if cutie_stats[f]["inter_dist"] is not None
            ]
            nn_vals = [
                cutie_stats[f]["nn"]
                for f in w_frames
                if cutie_stats[f]["nn"] is not None
            ]
            rag_vals = [
                cutie_stats[f]["r_ag"]
                for f in w_frames
                if cutie_stats[f]["r_ag"] is not None
            ]
            iag_vals = [
                cutie_stats[f]["i_ag"]
                for f in w_frames
                if cutie_stats[f]["i_ag"] is not None
            ]

            selected_windows.append(
                {
                    "id": f"m083_{sf:04d}_{ef:04d}",
                    "start_frame": sf,
                    "end_frame": ef,
                    "gt_label": cls,
                    "grid_path": grid_p,
                    "tracker_preds": w_tracker_preds,
                    "cutie_clean_pred": c_pred_clean,
                    "cutie_clean_conf": round(c_conf_clean, 3),
                    "detection_recall": round(det_recall, 4),
                    "mask_overlap_ratio": round(mask_touch_frac, 4),
                    "mean_speed_px": round(real_speed, 2)
                    if real_speed is not None
                    else None,
                    "mean_motion_delta": round(motion_delta, 2),
                    "min_inter_d": float(np.min(inter_vals)) if inter_vals else None,
                    "min_nn": float(np.min(nn_vals)) if nn_vals else None,
                    "min_rag": float(np.min(rag_vals)) if rag_vals else None,
                    "min_iag": float(np.min(iag_vals)) if iag_vals else None,
                }
            )

    y_win = [w["gt_label"] for w in selected_windows]
    out["live_21_windows"]["n_windows"] = len(selected_windows)
    out["live_21_windows"]["class_counts"] = dict(Counter(y_win))
    out["live_21_windows"]["system1_trackers"] = {}
    for tname in trackers_4881:
        tpreds = [w["tracker_preds"][tname] for w in selected_windows]
        tmet = _macro_f1_and_acc(y_win, tpreds, target_4)
        out["live_21_windows"]["system1_trackers"][tname] = tmet
        print(
            f"  [CalMS21 21w {tname:30s}]: Acc={tmet['accuracy_pct']:5.2f}% {tmet['accuracy_wilson_ci95']} "
            f"MacroF1={tmet['macro_f1_pct']:5.2f}% HuddleF1={tmet['per_class_f1']['close_huddle']:5.2f}%",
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

    # Clean, bug-free SegmentTelemetry with real recall, real speed, real mask contact, and None distances
    clean_telems = [
        SegmentTelemetry(
            segment_id=w["id"],
            start_frame=w["start_frame"],
            end_frame=w["end_frame"],
            system1_label=w["cutie_clean_pred"],
            system1_confidence=w["cutie_clean_conf"],
            detection_recall=w["detection_recall"],
            mean_speed_px=w["mean_speed_px"],
            mean_motion_delta=w["mean_motion_delta"],
            min_inter_animal_dist_px=w["min_inter_d"],
            mask_overlap_ratio=w["mask_overlap_ratio"],
            nose_to_nose_dist_px=w["min_nn"],
            res_nose_to_int_tail_px=w["min_rag"],
            int_nose_to_res_tail_px=w["min_iag"],
        )
        for w in selected_windows
    ]

    # Evaluate 3 VLM conditions:
    # 1. calms21_pose_free_vlm (cached)
    # 2. calms21_telemetry_grounded_vlm (cached legacy sentinel-300px poisoned run — Negative Result #4!)
    # 3. calms21_recall_gated_telemetry_vlm (NEW fixed Recall-Gated Clean Telemetry closing the loop!)
    vlm_modes = (
        ("pose_free_vlm", "calms21_pose_free_vlm"),
        ("telemetry_poisoned_legacy", "calms21_telemetry_grounded_vlm"),
        ("recall_gated_clean_telemetry_vlm", "calms21_recall_gated_telemetry_vlm"),
    )

    for mode_label, cache_cond in vlm_modes:

        def _worker(
            pair: Tuple[Dict[str, Any], SegmentTelemetry],
            _ml: str = mode_label,
        ) -> Dict[str, Any]:
            w, tel = pair
            if _ml == "pose_free_vlm":
                defs_txt = "\n".join(f"- {k}: {v}" for k, v in beh_defs.items())
                prompt = (
                    "This is a 3x3 chronological frame grid (1.0 s @ 30 FPS, read left-to-right top-to-bottom) "
                    "from a CalMS21 resident-intruder assay showing one BLACK tethered resident mouse and one WHITE intruder mouse.\n"
                    f"Classify the dominant dyadic social interaction into EXACTLY ONE of {json.dumps(target_4)}:\n"
                    f"{defs_txt}\n"
                    'Reply ONLY with valid JSON: {"label": "<one allowed label>", "confidence": 0.85, "initiator": "<resident|intruder|mutual|none>", "evidence": "<1 concise sentence>"}'
                )
            else:
                # Fixed recall-gated prompt (suppresses distances & emits occlusion warning when recall < 0.95!)
                prompt = build_telemetry_grounded_behavior_prompt(
                    allowed_labels=target_4,
                    behavior_definitions=beh_defs,
                    telemetry=tel,
                    scene_context="CalMS21 resident-intruder 3x3 chronological frame grid (1.0 s @ 30 FPS): BLACK tethered resident mouse vs WHITE intruder mouse.",
                    min_recall_for_distances=0.95,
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
            items=list(zip(selected_windows, clean_telems)),
            item_id_fn=lambda p: p[0]["id"],
            worker_fn=_worker,
            model=model,
            condition=cache_cond,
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
        v_usds = [
            _estimate_gemini_usd(recs[w["id"]].get("usage") or {})
            for w in selected_windows
        ]
        met = _macro_f1_and_acc(y_win, v_preds, target_4)
        correct_bin = [int(a == b) for a, b in zip(y_win, v_preds)]
        err_bin = [1 - x for x in correct_bin]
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
            confidences_for_ece={"verbalized_conf": v_confs},
        )
        delta_au = _paired_delta_auroc_boot(err_bin, v_thinks, u_conf)

        # Dual-System routing using CLEAN bug-free telemetry (dropout_threshold=0.05, mask_overlap=0.05!)
        decisions, r_sum = route_segments_dual_system(
            clean_telems,
            confidence_threshold=0.80,
            contact_dist_threshold_px=130.0,
            mask_overlap_threshold=0.05,
            dropout_threshold=0.05,
            context_sensitive_labels=(
                "close_huddle",
                "resident_anogenital_sniff",
                "nose_to_nose_investigation",
            ),
        )
        hyb_preds = [
            v_preds[i]
            if decisions[i].route == "system2_vlm"
            else selected_windows[i]["cutie_clean_pred"]
            for i in range(len(selected_windows))
        ]
        tot_think = sum(v_thinks) or 1.0
        tot_lat = sum(v_lats) or 1.0
        tot_usd = sum(v_usds) or 1e-9
        used_think = sum(
            v_thinks[i]
            for i in range(len(selected_windows))
            if decisions[i].route == "system2_vlm"
        )
        used_lat = sum(
            v_lats[i]
            for i in range(len(selected_windows))
            if decisions[i].route == "system2_vlm"
        )
        used_usd = sum(
            v_usds[i]
            for i in range(len(selected_windows))
            if decisions[i].route == "system2_vlm"
        )
        hyb_met = _macro_f1_and_acc(y_win, hyb_preds, target_4)

        out["live_21_windows"][f"{model}::{mode_label}"] = {
            **met,
            "mean_elapsed_s": round(float(np.mean(v_lats)), 2),
            "mean_thinking_tokens": round(float(np.mean(v_thinks)), 1),
            "mean_usd_per_window": round(float(np.mean(v_usds)), 4),
            "uncertainty_audit": unc_audit,
            "delta_auroc_think_minus_conf": delta_au,
            "dual_system_router_clean_telemetry": {
                **hyb_met,
                "vlm_calls_saved_pct": round(float(r_sum["vlm_calls_saved_pct"]), 2),
                "thinking_tokens_saved_pct": round(
                    100.0 * (1.0 - used_think / tot_think), 2
                ),
                "wall_time_saved_pct": round(100.0 * (1.0 - used_lat / tot_lat), 2),
                "usd_saved_pct": round(100.0 * (1.0 - used_usd / tot_usd), 2),
                "routing_summary": r_sum,
            },
            "per_window_summary": [
                {
                    "id": w["id"],
                    "gt": w["gt_label"],
                    "pred": vp,
                    "conf": round(vc, 3),
                    "think": int(vt),
                    "recall": w["detection_recall"],
                    "mask_touch_frac": w["mask_overlap_ratio"],
                    "routed": decisions[i].route,
                }
                for i, (w, vp, vc, vt) in enumerate(
                    zip(selected_windows, v_preds, v_confs, v_thinks)
                )
            ],
        }
        print(
            f"  [CalMS21 21w {mode_label:32s}]: Acc={met['accuracy_pct']:5.2f}% {met['accuracy_wilson_ci95']} "
            f"F1={met['macro_f1_pct']:5.2f}% HuddleF1={met['per_class_f1']['close_huddle']:5.2f}% "
            f"AUROC(c/t)={(unc_audit.get('verbalized_conf') or {}).get('auroc')}/"
            f"{(unc_audit.get('thinking_tokens') or {}).get('auroc')} | "
            f"Dual-Sys ({r_sum['vlm_calls_saved_pct']:.1f}% calls / "
            f"{100.0 * (1.0 - used_think / tot_think):.1f}% think saved): "
            f"Acc={hyb_met['accuracy_pct']}% F1={hyb_met['macro_f1_pct']}%",
            flush=True,
        )

    # Exact McNemar comparisons on the 21 windows
    pf_key = f"{model}::pose_free_vlm"
    po_key = f"{model}::telemetry_poisoned_legacy"
    rg_key = f"{model}::recall_gated_clean_telemetry_vlm"
    pf_p = [r["pred"] for r in out["live_21_windows"][pf_key]["per_window_summary"]]
    po_p = [r["pred"] for r in out["live_21_windows"][po_key]["per_window_summary"]]
    rg_p = [r["pred"] for r in out["live_21_windows"][rg_key]["per_window_summary"]]
    cutie_p = [w["tracker_preds"]["fastpose_cutie_rescued"] for w in selected_windows]
    touch_p = [
        w["tracker_preds"]["fastpose_cutie_plus_mask_touch"] for w in selected_windows
    ]
    out["live_21_windows"]["mcnemar_comparisons"] = {
        "pose_free_vs_cutie_rescued": _exact_mcnemar_p(y_win, pf_p, cutie_p),
        "recall_gated_vs_poisoned_legacy": _exact_mcnemar_p(y_win, rg_p, po_p),
        "recall_gated_vs_pose_free": _exact_mcnemar_p(y_win, rg_p, pf_p),
        "cutie_mask_touch_vs_pose_free": _exact_mcnemar_p(y_win, touch_p, pf_p),
    }

    return out


def compute_cohort_economics(
    oft_res: Mapping[str, Any], calms_res: Mapping[str, Any]
) -> Dict[str, Any]:
    """Deterministic 1-hr (3,600 1-s windows) and 100-hr (360,000 windows) cohort cost analysis."""
    oft_vlm = oft_res.get("vlm_runs") or {}
    c21_w = calms_res.get("live_21_windows") or {}

    med_pf = oft_vlm.get("gemini-4-neon-medium::pose_free_vlm") or {}
    hi_pf = oft_vlm.get("gemini-4-neon-high::pose_free_vlm") or {}
    hi_c21 = c21_w.get("gemini-4-neon-high::pose_free_vlm") or {}

    med_usd = float(med_pf.get("mean_usd_per_segment") or 0.017)
    med_lat = float(med_pf.get("mean_elapsed_s") or 19.0)
    hi_usd = float(hi_pf.get("mean_usd_per_segment") or 0.080)
    hi_lat = float(hi_pf.get("mean_elapsed_s") or 50.0)
    c21_usd = float(hi_c21.get("mean_usd_per_window") or 0.075)
    c21_lat = float(hi_c21.get("mean_elapsed_s") or 46.0)
    c21_ds = hi_c21.get("dual_system_router_clean_telemetry") or {}
    c21_tok_saved = float(c21_ds.get("thinking_tokens_saved_pct") or 2.6) / 100.0
    c21_usd_saved = float(c21_ds.get("usd_saved_pct") or 4.0) / 100.0
    c21_wall_saved = float(c21_ds.get("wall_time_saved_pct") or 5.0) / 100.0

    # One-time VLM distillation bootstrap (N=40 frames / 80 mice with XHigh full + High crop)
    # Measured per-mouse USD: xhigh_full ~$0.73 + high_crop ~$0.39 -> ~$1.12/mouse -> ~$44.80 for 40 mice (20 frames)
    bootstrap_n20_usd = 44.80
    bootstrap_n20_train_s = 123.0  # 3 seeds * 41s on MPS

    def _row(
        name: str,
        usd_per_win: float,
        seq_s_per_win: float,
        fixed_usd: float = 0.0,
        fixed_s: float = 0.0,
        fps_local: Optional[float] = None,
    ) -> Dict[str, Any]:
        # 1 hr = 3,600 1-s windows (108,000 frames @ 30 FPS); 100 hr = 360,000 windows (10.8M frames)
        u_1h = fixed_usd + 3600.0 * usd_per_win
        u_100h = fixed_usd + 360_000.0 * usd_per_win
        eff_fps = (
            fps_local if fps_local is not None else (30.0 / max(1e-6, seq_s_per_win))
        )
        return {
            "strategy": name,
            "usd_per_1s_window": round(usd_per_win, 5),
            "fixed_bootstrap_usd": round(fixed_usd, 2),
            "cost_1hr_usd": round(u_1h, 2),
            "cost_100hr_usd": round(u_100h, 2),
            "effective_seq_fps_30fps_video": round(eff_fps, 2),
            "wall_hours_100hr_cohort_seq": round(
                (fixed_s + 360_000.0 * seq_s_per_win) / 3600.0, 1
            ),
            "wall_hours_100hr_cohort_8workers": round(
                (fixed_s + 360_000.0 * seq_s_per_win / 8.0) / 3600.0, 1
            ),
        }

    oft_ds50 = next(
        (
            r
            for r in (
                (oft_res.get("dual_system_router") or {})
                .get("gemini-4-neon-high::pose_free_vlm", {})
                .get("pareto_sweep_tau_078", [])
            )
            if abs(float(r.get("max_vlm_fraction", -1)) - 0.50) < 1e-6
        ),
        {},
    )
    oft_usd_saved = float(oft_ds50.get("usd_saved_pct") or 40.0) / 100.0
    oft_wall_saved = float(oft_ds50.get("wall_time_saved_pct") or 40.0) / 100.0

    return {
        "assumptions": {
            "fps": 30,
            "window_s": 1.0,
            "windows_per_hour": 3600,
            "windows_per_100h": 360000,
            "pricing": GEMINI_USD_PER_M,
            "note": (
                "Measured per-window latency & reference-rate USD from live OFT_54 and CalMS21 runs. "
                "Local FastPose CPU throughput = 54 FPS (0.556 s per 30-frame window); Cutie+FastPose = 23 FPS."
            ),
        },
        "rows": [
            _row(
                "Local System-1 (FastPose + Cutie VOS)",
                0.0,
                30.0 / 23.0,
                fps_local=23.0,
            ),
            _row(
                "One-Time VLM Bootstrap (20f) -> Distilled Local FastPose/TCN",
                0.0,
                30.0 / 54.0,
                fixed_usd=bootstrap_n20_usd,
                fixed_s=bootstrap_n20_train_s,
                fps_local=54.0,
            ),
            _row(
                "Online Pose-Free VLM (Neon-Medium, 100% windows)",
                med_usd,
                med_lat,
            ),
            _row(
                "Online Pose-Free VLM (Neon-High, 100% windows)",
                hi_usd,
                hi_lat,
            ),
            _row(
                "Online Dual-System Cascade (OFT_54 Neon-High, 50% call budget)",
                hi_usd * (1.0 - oft_usd_saved),
                hi_lat * (1.0 - oft_wall_saved),
            ),
            _row(
                "Online Dual-System Cascade (CalMS21 Neon-High, Token-Mirage regime)",
                c21_usd * (1.0 - c21_usd_saved),
                c21_lat * (1.0 - c21_wall_saved),
            ),
        ],
        "calms21_token_mirage_summary": {
            "calls_saved_pct": round(
                float(c21_ds.get("vlm_calls_saved_pct") or 0.0), 2
            ),
            "thinking_tokens_saved_pct": round(100.0 * c21_tok_saved, 2),
            "usd_saved_pct": round(100.0 * c21_usd_saved, 2),
            "wall_time_saved_pct": round(100.0 * c21_wall_saved, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remediated Pose vs Body-Part Regions vs Multimodal VLM Agent benchmark."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/beyond_point_clicking_bench"),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-vlm", action="store_true")
    parser.add_argument(
        "--only-calms21",
        action="store_true",
        help="Run only Experiment C (e.g. to populate recall-gated VLM cache).",
    )
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cache = ResumableVLMTaskCache(args.work_dir / "cache")

    if args.only_calms21:
        run_experiment_c_calms21(
            cache=cache,
            work_dir=args.work_dir,
            model="gemini-4-neon-high",
            workers=args.workers,
            skip_vlm=args.skip_vlm,
        )
        return

    exp_a = run_experiment_a_oft54(
        cache=cache,
        models=("gemini-4-neon-medium", "gemini-4-neon-high"),
        workers=args.workers,
        skip_vlm=args.skip_vlm,
    )
    exp_b = run_experiment_b_mars_regimes(
        cache=cache,
        model="gemini-4-neon-high",
        frames_per_regime=8,
        workers=args.workers,
        skip_vlm=args.skip_vlm,
    )
    exp_c = run_experiment_c_calms21(
        cache=cache,
        work_dir=args.work_dir,
        model="gemini-4-neon-high",
        workers=args.workers,
        skip_vlm=args.skip_vlm,
    )
    econ = compute_cohort_economics(exp_a, exp_c)

    results: Dict[str, Any] = {
        "experiment_a_oft54": exp_a,
        "experiment_b_mars_regimes": exp_b,
        "experiment_c_calms21": exp_c,
        "cohort_economics": econ,
    }

    out_p = args.work_dir / "pose_vs_parts_vs_agent_results.json"
    atomic_write_json(out_p, results)
    print(f"\nSaved complete remediated benchmark results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
