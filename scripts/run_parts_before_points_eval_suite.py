#!/usr/bin/env python3
"""Comprehensive cross-laboratory evaluation suite for Parts Before Points.

Executes the unified evaluation, baseline, backbone-fairness, latency,
geometric-audit, statistical, ethology, streaming-VOS, and pure-synthetic
ablation suites:
  1. ``external_baselines``: Zero-shot & few-shot lightweight FastPose-R18
     baselines (FastPose-TVM5K R18 on 3,950 LOO images, FastPose-TVM5K + MARS
     N in {10, 50}, ImageNet-R18 MARS N in {10, 50, 200}) on MARS-400,
     TVM5K-13Labs, and TriMouse (8v & 7unt).
  2. ``auto_mask_latency``: Zero-GT-box/centroid evaluation on MARS-400
     (YOLO11n-seg / P2P-Distill auto-boxes -> SAM 2.1 -> Cutie-BPS v2 &
     MorphNet-v3), per-part recall audit of zero-shot YOLO11n-seg vs.
     YOLO11n-pose, and end-to-end latency breakdown (CPU & MPS).
  3. ``fair_cutie_backbone``: 3-seed Cutie-BPS v2 heads trained from scratch
     on untouched upstream ``cutie-base-mega.orig.pth`` (35.0M) vs. compressed
     ``cutie-sam3-bodyparts.pth`` (15.76M) across MARS-400 (exact .npz masks),
     TVM5K-245, TriMouse-328, and DT-v4 Val.
  4. ``morphnet_and_hybrid``: Winning-orientation unrotated forward-difference
     Jacobian folding + gate-weight audit across ``svf_only``, ``direct_only``,
     and ``dual_gated`` MorphNet-v3 checkpoints (incl. native-crop MARS .npz);
     plus zero-real-label synthetic-val calibrated polarity-gated logarithmic
     opinion pooling with commensurable ``H(P_pool; M) + I[disagree]`` QC.
  5. ``e1b_3seed_clusters``: True independent end-to-end 3-seed E1 + E1b
     (s42->s42, s123->s123, s777->s777), unbiased sample SD (ddof=1),
     cluster-level paired Wilcoxon & frame-cluster block bootstrap 95% CIs,
     Holm-Bonferroni correction, plus balanced-val, single-scale, and JPEG
     controls.
  6. ``sturman_oft``: Uniform fp32 evaluation of all models across static and
     continuous-window (+/-12-frame) temporal DLC kinematics (Sturman et al.
     2020), Silhouette+DLC, Parts-Only+DLC, Sil+Parts+DLC, 8-video LOVO mean
     +/- SD (ddof=1), paired 8-video Wilcoxon tests, and 6-untouched sensitivity.
  7. ``calms21_streaming``: True streaming VOS (persistent InferenceCore +
     warped ``prev_part_probs``) and absolute-threshold temporal polarity lock
     across all 3 prolonged-mounting episodes and 2 untouched episodes, with
     explicit VOS-to-SAM2 mask-fallback telemetry.
  8. ``qualitative_panels``: Real-lab qualitative overlays (MARS, TVM5K,
     TriMouse, Sturman OFT).
  9. ``ablations``: 3-seed iso-budget (N=450) pure-synthetic DT-v4 ablations
     (homecage_uniform, adts_pure_syn, core_cones, core_loco).
 10. ``supplement``: Upstream 35M Cutie streaming latency + cold double-step
     E2E accounting, uniform 200-frame cluster block-bootstrap CIs across all
     Table 6 rows, consistent instance-pooled 7-untouched TriMouse PCK, and
     3-seed averaged per-instance E1b cluster Wilcoxon tests.

Results are merged atomically into
``paper/parts_before_points/parts_before_points_eval_suite.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.postprocessing.body_part_to_pose import (  # noqa: E402
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation.body_part_benchmark_metrics import (  # noqa: E402
    compute_failure_detection_auroc,
)
from annolid.segmentation.cutie_vos.engine import unwrap_cutie_state_dict  # noqa: E402
from annolid.segmentation.cutie_vos.inference.inference_core import (  # noqa: E402
    InferenceCore,
)
from annolid.segmentation.cutie_vos.interactive_utils import (  # noqa: E402
    image_to_torch,
)
from annolid.segmentation.cutie_vos.model.cutie import CUTIE  # noqa: E402
from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (  # noqa: E402
    CutieBodyPartSegConfig,
    CutieBodyPartSegHead,
    load_cutie_body_part_seg_checkpoint,
    predict_cutie_body_part_probs,
    save_cutie_body_part_seg_checkpoint,
)
from annolid.segmentation.cutie_vos.model.cutie_pose import (  # noqa: E402
    CutieDecoderFeatureTap,
    compute_square_roi_from_mask,
    sample_roi_tensor,
)
from annolid.segmentation.mouse_part_network import (  # noqa: E402
    MousePartMorphNetPredictor,
)
from annolid.sim2real import (  # noqa: E402
    apply_bidirectional_temporal_polarity_lock,
    extract_unlabeled_silhouette_features,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402

from benchmark_digital_twin_v4_bodyparts import (  # noqa: E402
    BENCH_ROOT,
    CACHE_ROOT,
    CKPT_ROOT,
    KP_NAMES,
    MARS_STUDY_DIR,
    MORPHNET_ZS_PT,
    _augment_cutie_batch,
    _batched_predict_probs,
    _ensure_calms_chirality,
    _holm_bonferroni,
    _paired_wilcoxon_p,
    _score_visible_keypoints,
    _stratified_iso_sample,
    _strip_raw,
    eval_cutie_head_on_dense,
    eval_cutie_head_on_pose_cache,
    resolve_device,
    set_seed,
    train_cutie_v2_head,
)
from build_multilab_real_eval_caches import (  # noqa: E402
    CALMS21_ROOT,
    CUTIE_CFG_DIR,
    SAM2_WEIGHTS,
    STURMAN_ROOT,
    TRIMOUSE_ROOT,
    TVM5K_ROOT,
    _sam2_masks_from_boxes,
    build_dt_v4_split_cache,
    extract_cutie_rois_for_frame,
    load_cutie_backbone,
)

OUT_JSON = (
    REPO_ROOT / "paper" / "parts_before_points" / "parts_before_points_eval_suite.json"
)
MARS_EVAL_ROOT = REPO_ROOT / "output" / "caltech_mars_top" / "mars_eval_400"


def _load_mars_full_mask(
    meta: Mapping[str, Any],
    sample: Optional[Mapping[str, Any]],
    h: int,
    w: int,
) -> np.ndarray:
    """Load exact full-frame SAM 2.1 mask from ``mars_eval_400/masks/{stem}.npz``."""
    fn = str(meta.get("filename", ""))
    mkey = str(meta.get("mouse_key", ""))
    if not mkey:
        iid = str(meta.get("instance_id", ""))
        mkey = "white" if iid.endswith("_white") else "black"
    npz_path = MARS_EVAL_ROOT / "masks" / f"{Path(fn).stem}.npz"
    if npz_path.is_file():
        with np.load(npz_path) as z:
            if mkey in z:
                return np.asarray(z[mkey], dtype=np.uint8) > 0
    # Properly bounds-sliced ROI fallback if .npz is unavailable
    m = np.zeros((h, w), dtype=bool)
    if sample is not None and "roi" in sample and "mask" in sample:
        x0, y0, x1, y1 = [float(v) for v in sample["roi"]]
        mw = max(2, int(round(x1 - x0)))
        mh = max(2, int(round(y1 - y0)))
        mr = (
            cv2.resize(
                sample["mask"].float()[0].numpy(),
                (mw, mh),
                interpolation=cv2.INTER_LINEAR,
            )
            > 0.35
        )
        rx0, ry0 = int(round(x0)), int(round(y0))
        dx0, dy0 = max(0, rx0), max(0, ry0)
        dx1, dy1 = min(w, rx0 + mw), min(h, ry0 + mh)
        sx0, sy0 = dx0 - rx0, dy0 - ry0
        if dx1 > dx0 and dy1 > dy0:
            m[dy0:dy1, dx0:dx1] = mr[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    return m


CUTIE_ORIG_WEIGHTS = (
    REPO_ROOT
    / "annolid"
    / "segmentation"
    / "cutie_vos"
    / "weights"
    / "cutie-base-mega.orig.pth"
)
FASTPOSE_BENCH_ROOT = REPO_ROOT / "output" / "fastpose_superanimal_bench"
YOLO_SEG_SIM_V3 = (
    REPO_ROOT
    / "output"
    / "sim2real_mouse083_pose"
    / "runs"
    / "yolo11n_seg_sim_v3_bodyparts"
    / "weights"
    / "best.pt"
)
YOLO_POSE_P2P = (
    REPO_ROOT
    / "output"
    / "sim2real_mouse083_pose"
    / "runs"
    / "yolo11n_pose_p2p_distill_gated"
    / "weights"
    / "best.pt"
)
MORPH_BENCH_CKPTS = (
    REPO_ROOT / "output" / "mouse_3d_body_part_paper_benchmark" / "checkpoints"
)
QUAL_DIR = BENCH_ROOT / "qualitative_panels"


# ─────────────────────────────────────────────────────────────────────────────
# Statistical Helpers (Cluster-Level Inference & Block Bootstrap)
# ─────────────────────────────────────────────────────────────────────────────


def cluster_block_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Cluster-level block bootstrap 95% CI (resamples whole frames/videos/labs)."""
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    by_cl: Dict[str, List[float]] = {}
    for v, cid in zip(vals.tolist(), cluster_ids):
        by_cl.setdefault(str(cid), []).append(float(v))
    cl_arrays = [np.asarray(vs, dtype=np.float64) for vs in by_cl.values()]
    n_cl = len(cl_arrays)
    mean_obs = float(np.mean(vals))
    if n_cl < 2:
        return mean_obs, mean_obs, mean_obs
    cl_sums = np.array([float(a.sum()) for a in cl_arrays], dtype=np.float64)
    cl_lens = np.array([float(a.size) for a in cl_arrays], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot_means = cl_sums[idx].sum(axis=1) / np.maximum(cl_lens[idx].sum(axis=1), 1.0)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_obs, lo, hi


def cluster_paired_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    exclude_clusters: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Paired Wilcoxon test on cluster-averaged metrics (frames / videos / labs)."""
    excl = set(exclude_clusters or ())
    a_by: Dict[str, List[float]] = {}
    b_by: Dict[str, List[float]] = {}
    for va, vb, cid in zip(vals_a, vals_b, cluster_ids):
        sc = str(cid)
        if sc in excl:
            continue
        a_by.setdefault(sc, []).append(float(va))
        b_by.setdefault(sc, []).append(float(vb))
    keys = sorted(a_by.keys())
    ca = np.array([float(np.mean(a_by[k])) for k in keys], dtype=np.float64)
    cb = np.array([float(np.mean(b_by[k])) for k in keys], dtype=np.float64)
    diff = ca - cb
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(keys) - wins - losses)
    pval = _paired_wilcoxon_p(ca, cb)
    return {
        "n_clusters": len(keys),
        "mean_a_pct": round(float(np.mean(ca)) * 100.0, 2) if len(keys) else 0.0,
        "mean_b_pct": round(float(np.mean(cb)) * 100.0, 2) if len(keys) else 0.0,
        "delta_cluster_pts": round(float(np.mean(diff)) * 100.0, 2)
        if len(keys)
        else 0.0,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_wilcoxon_cluster": pval,
    }


def _mean_sd_ddof1(vals: Sequence[float], decimals: int = 2) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {
        "mean": round(float(np.mean(arr)), decimals),
        "sd": round(float(np.std(arr, ddof=ddof)), decimals),
        "per_seed": [round(float(x), decimals) for x in arr.tolist()],
    }


def _load_or_init_results() -> Dict[str, Any]:
    if OUT_JSON.is_file():
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    return {"created_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def _save_results(payload: Mapping[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT_JSON, payload)
    print(f"[SAVE] Updated {OUT_JSON}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: External Baselines (SuperMouse-TVM5K R18 + ImageNet-R18 N=10/50/200)
# ─────────────────────────────────────────────────────────────────────────────


def _score_fastpose_instance_strict(
    pred_kps: Mapping[str, Tuple[float, float]],
    gt_kps: Mapping[str, Sequence[float]],
    body_len: float,
) -> Dict[str, Any]:
    """Score a predicted pose instance against GT, penalizing missing keypoints as errors."""
    vis_gt = [k for k in KP_NAMES if k in gt_kps]
    errs_px: List[float] = []
    for k in vis_gt:
        if (
            k in pred_kps
            and math.isfinite(pred_kps[k][0])
            and math.isfinite(pred_kps[k][1])
        ):
            errs_px.append(
                float(
                    np.hypot(
                        pred_kps[k][0] - float(gt_kps[k][0]),
                        pred_kps[k][1] - float(gt_kps[k][1]),
                    )
                )
            )
        else:
            errs_px.append(float(body_len) * 10.0)
    errs_arr = np.asarray(errs_px, dtype=np.float64)
    bl = max(1.0, float(body_len))
    errs_norm = errs_arr / bl
    pol = False
    if (
        "nose" in gt_kps
        and "tail_base" in gt_kps
        and "nose" in pred_kps
        and "tail_base" in pred_kps
        and math.isfinite(pred_kps["nose"][0])
        and math.isfinite(pred_kps["tail_base"][0])
    ):
        gt_v = np.array(gt_kps["nose"], dtype=np.float64) - np.array(
            gt_kps["tail_base"], dtype=np.float64
        )
        pr_v = np.array(pred_kps["nose"], dtype=np.float64) - np.array(
            pred_kps["tail_base"], dtype=np.float64
        )
        pol = bool(float(np.dot(gt_v, pr_v)) > 0.0)
    swap = False
    if (
        "left_ear" in gt_kps
        and "right_ear" in gt_kps
        and "left_ear" in pred_kps
        and "right_ear" in pred_kps
        and math.isfinite(pred_kps["left_ear"][0])
        and math.isfinite(pred_kps["right_ear"][0])
    ):

        def _d(pk: str, gk: str) -> float:
            return float(
                np.hypot(
                    pred_kps[pk][0] - float(gt_kps[gk][0]),
                    pred_kps[pk][1] - float(gt_kps[gk][1]),
                )
            )

        eu = _d("left_ear", "left_ear") + _d("right_ear", "right_ear")
        es = _d("right_ear", "left_ear") + _d("left_ear", "right_ear")
        if (
            "left_hip" in gt_kps
            and "right_hip" in gt_kps
            and "left_hip" in pred_kps
            and "right_hip" in pred_kps
            and math.isfinite(pred_kps["left_hip"][0])
            and math.isfinite(pred_kps["right_hip"][0])
        ):
            eu += _d("left_hip", "left_hip") + _d("right_hip", "right_hip")
            es += _d("right_hip", "left_hip") + _d("left_hip", "right_hip")
        swap = bool(es + 2.0 < eu)
    return {
        "pck020": float((errs_norm <= 0.20).mean()) if errs_norm.size else 0.0,
        "pck010": float((errs_norm <= 0.10).mean()) if errs_norm.size else 0.0,
        "p50_norm": float(np.median(errs_norm)) if errs_norm.size else 1.0,
        "pol": pol,
        "swap": swap,
    }


def _eval_fastpose_on_grouped_frames(
    predictor: FastPosePredictor,
    frame_items: Sequence[Tuple[Path, str, List[Dict[str, Any]]]],
    *,
    kp_field: str,
    bl_field: str,
    group_key: str,
    strain_key: Optional[str] = None,
    swap_lr_pred: bool = False,
) -> Dict[str, Any]:
    """Evaluate a multi-animal FastPosePredictor on full images with Hungarian matching."""
    uncond_pck20: List[float] = []
    matched_pck20: List[float] = []
    matched_pol: List[bool] = []
    matched_swap: List[bool] = []
    matched_p50: List[float] = []
    cluster_ids: List[str] = []
    groups: List[str] = []
    strains: List[str] = []
    pred_dets: List[float] = []
    gt_dets: List[float] = []
    n_total = 0
    n_matched = 0

    for img_path, cl_id, gt_list in frame_items:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        preds = predictor.predict_image(rgb)
        pred_dicts: List[Dict[str, Tuple[float, float]]] = []
        for inst in preds:
            d: Dict[str, Tuple[float, float]] = {}
            for k in KP_NAMES:
                pt = inst.keypoints.get(k)
                if pt is not None and pt.is_valid:
                    d[k] = (float(pt.x), float(pt.y))
            if swap_lr_pred:
                if "left_ear" in d and "right_ear" in d:
                    d["left_ear"], d["right_ear"] = d["right_ear"], d["left_ear"]
                if "left_hip" in d and "right_hip" in d:
                    d["left_hip"], d["right_hip"] = d["right_hip"], d["left_hip"]
            if all(k in d for k in ("nose", "neck", "left_ear", "right_ear")):
                hv = np.array(d["nose"]) - np.array(d["neck"])
                lr = np.array(d["left_ear"]) - np.array(d["right_ear"])
                pred_dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))
            if d:
                pred_dicts.append(d)

        # Build cost matrix (n_gt x n_pred) on shared visible keypoints
        n_gt = len(gt_list)
        n_pr = len(pred_dicts)
        matched_map: Dict[int, int] = {}
        if n_gt > 0 and n_pr > 0:
            cost = np.full((n_gt, n_pr), 1e6, dtype=np.float64)
            for gi, meta in enumerate(gt_list):
                gk = meta[kp_field]
                bl = max(15.0, float(meta[bl_field]))
                g_pts = np.array(
                    [[float(gk[k][0]), float(gk[k][1])] for k in KP_NAMES if k in gk]
                )
                g_c = g_pts.mean(axis=0)
                for pi, pd in enumerate(pred_dicts):
                    shared = [k for k in KP_NAMES if k in gk and k in pd]
                    if len(shared) >= 2:
                        ds = [
                            math.hypot(
                                pd[k][0] - float(gk[k][0]), pd[k][1] - float(gk[k][1])
                            )
                            for k in shared
                        ]
                        d_norm = float(np.mean(ds)) / bl
                    else:
                        p_c = np.array(list(pd.values())).mean(axis=0)
                        d_norm = float(np.hypot(p_c[0] - g_c[0], p_c[1] - g_c[1])) / bl
                    cost[gi, pi] = d_norm
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, ci in zip(r_ind, c_ind):
                if cost[ri, ci] <= 1.25:
                    matched_map[int(ri)] = int(ci)

        for gi, meta in enumerate(gt_list):
            n_total += 1
            gk = meta[kp_field]
            if all(k in gk for k in ("nose", "neck", "left_ear", "right_ear")):
                hv = np.array(gk["nose"]) - np.array(gk["neck"])
                lr = np.array(gk["left_ear"]) - np.array(gk["right_ear"])
                gt_dets.append(float(hv[0] * lr[1] - hv[1] * lr[0]))
            bl = max(15.0, float(meta[bl_field]))
            cluster_ids.append(cl_id)
            groups.append(str(meta.get(group_key, "all")))
            if strain_key is not None:
                strains.append(str(meta.get(strain_key, "unknown")))
            if gi in matched_map:
                n_matched += 1
                sc = _score_fastpose_instance_strict(
                    pred_dicts[matched_map[gi]], gk, bl
                )
                uncond_pck20.append(sc["pck020"])
                matched_pck20.append(sc["pck020"])
                matched_pol.append(sc["pol"])
                matched_swap.append(sc["swap"])
                matched_p50.append(sc["p50_norm"])
            else:
                uncond_pck20.append(0.0)

    m_obs, ci_lo, ci_hi = cluster_block_bootstrap_ci(uncond_pck20, cluster_ids)
    by_group: Dict[str, Dict[str, Any]] = {}
    for g in sorted(set(groups)):
        gi = [i for i, x in enumerate(groups) if x == g]
        by_group[g] = {
            "n": len(gi),
            "uncond_pck020": round(
                float(np.mean([uncond_pck20[i] for i in gi])) * 100.0, 2
            ),
        }
    by_strain: Dict[str, float] = {}
    if strain_key is not None:
        for st in sorted(set(strains)):
            si = [i for i, x in enumerate(strains) if x == st]
            by_strain[st] = round(
                float(np.mean([uncond_pck20[i] for i in si])) * 100.0, 2
            )

    return {
        "n_total": n_total,
        "n_matched": n_matched,
        "recall_pct": round(100.0 * n_matched / max(1, n_total), 2),
        "uncond_pck020": round(m_obs * 100.0, 2),
        "uncond_pck020_ci95_cluster": [
            round(ci_lo * 100.0, 2),
            round(ci_hi * 100.0, 2),
        ],
        "matched_pck020": round(float(np.mean(matched_pck20)) * 100.0, 2)
        if matched_pck20
        else 0.0,
        "matched_p50_norm": round(float(np.median(matched_p50)), 4)
        if matched_p50
        else 1.0,
        "matched_polarity": round(float(np.mean(matched_pol)) * 100.0, 2)
        if matched_pol
        else 0.0,
        "matched_swap": round(float(np.mean(matched_swap)) * 100.0, 2)
        if matched_swap
        else 0.0,
        "median_pred_det": round(float(np.median(pred_dets)), 2) if pred_dets else 0.0,
        "median_gt_det": round(float(np.median(gt_dets)), 2) if gt_dets else 0.0,
        "by_group": by_group,
        "by_strain": by_strain if by_strain else None,
        "_raw_uncond": uncond_pck20,
        "_clusters": cluster_ids,
    }


def run_external_baselines(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 1: External Baselines (SuperMouse-TVM5K R18 & ImageNet-R18) ===",
        flush=True,
    )
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]

    # Index TVM5K image paths by filename
    tvm5k_img_map: Dict[str, Path] = {}
    for p in TVM5K_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            tvm5k_img_map[p.name] = p

    def _group_mars() -> List[Tuple[Path, str, List[Dict[str, Any]]]]:
        by_fn: Dict[str, List[Dict[str, Any]]] = {}
        for s in mars_eval:
            fn = str(s["meta"]["filename"])
            by_fn.setdefault(fn, []).append(s["meta"])
        return [
            (MARS_EVAL_ROOT / "images" / fn, fn, metas)
            for fn, metas in sorted(by_fn.items())
        ]

    def _group_tvm5k() -> List[Tuple[Path, str, List[Dict[str, Any]]]]:
        by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for s in tvm5k_eval:
            m = s["meta"]
            by_key.setdefault(
                (str(m["source_dataset"]), str(m["file_name"])), []
            ).append(m)
        items = []
        for (lab, fn), metas in sorted(by_key.items()):
            p = tvm5k_img_map.get(fn)
            if p is not None and p.is_file():
                items.append((p, lab, metas))
        return items

    def _group_trimouse() -> List[Tuple[Path, str, List[Dict[str, Any]]]]:
        by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for s in trimouse_eval:
            m = s["meta"]
            by_key.setdefault((str(m["video"]), str(m["file_name"])), []).append(m)
        items = []
        for (vid, fn), metas in sorted(by_key.items()):
            p = TRIMOUSE_ROOT / vid / fn
            if p.is_file():
                items.append((p, vid, metas))
        return items

    mars_frames = _group_mars()
    tvm5k_frames = _group_tvm5k()
    trimouse_frames = _group_trimouse()
    print(
        f"  Grouped frames: MARS={len(mars_frames)}, TVM5K={len(tvm5k_frames)}, TriMouse={len(trimouse_frames)}",
        flush=True,
    )

    models = {
        "supermouse_tvm5k_r18": FASTPOSE_BENCH_ROOT / "supermouse_v23_r18" / "best.pt",
        "fastpose_tvm5k_mars_n10": FASTPOSE_BENCH_ROOT
        / "mars_transfer_n10_supermouse_sliced7kp"
        / "best.pt",
        "fastpose_tvm5k_mars_n50": FASTPOSE_BENCH_ROOT
        / "mars_transfer_n50_supermouse_sliced7kp"
        / "best.pt",
        "imagenet_r18_mars_n10": FASTPOSE_BENCH_ROOT
        / "mars_transfer_n10_imagenet_v22"
        / "best.pt",
        "imagenet_r18_mars_n50": FASTPOSE_BENCH_ROOT
        / "mars_transfer_n50_imagenet_v22"
        / "best.pt",
        "imagenet_r18_mars_n200": FASTPOSE_BENCH_ROOT
        / "mars_transfer_n200_imagenet_v22"
        / "best.pt",
    }

    out: Dict[str, Any] = {}
    for name, ckpt in models.items():
        if not ckpt.is_file():
            print(f"  [SKIP] Missing {ckpt}", flush=True)
            continue
        pred = FastPosePredictor(
            ckpt,
            device=device,
            center_threshold=0.22,
            kp_threshold=0.10,
            max_instances=6,
        )
        r_mars = _eval_fastpose_on_grouped_frames(
            pred,
            mars_frames,
            kp_field="gt_keypoints",
            bl_field="body_len_px",
            group_key="regime",
            strain_key="mouse_strain",
        )
        # Check chirality consistency automatically; if opposite sign from GT on a 7-KP MARS model, log it!
        r_tvm = _eval_fastpose_on_grouped_frames(
            pred,
            tvm5k_frames,
            kp_field="gt_kps",
            bl_field="body_len",
            group_key="source_dataset",
        )
        r_tri = _eval_fastpose_on_grouped_frames(
            pred,
            trimouse_frames,
            kp_field="gt_kps",
            bl_field="body_len",
            group_key="video",
        )
        # Instance-pooled 7-untouched TriMouse PCK (excluding videocompressed0)
        unt_idx = [
            i for i, c in enumerate(r_tri["_clusters"]) if c != "videocompressed0"
        ]
        r_tri["untouched_7vid_pooled_pck020"] = (
            round(float(np.mean([r_tri["_raw_uncond"][i] for i in unt_idx])) * 100.0, 2)
            if unt_idx
            else 0.0
        )
        # For SuperMouse-TVM5K, split TVM5K into 11 in-domain labs vs. 2 held-out OOD labs
        if name == "supermouse_tvm5k_r18":
            ood_labs = {"openfield-Pranav-2018-08-20", "TriMouse", "DLC-Openfield"}
            iid_vals = [
                v["uncond_pck020"]
                for k, v in r_tvm["by_group"].items()
                if k not in ood_labs
            ]
            ood_vals = [
                v["uncond_pck020"]
                for k, v in r_tvm["by_group"].items()
                if k in ood_labs
            ]
            r_tvm["iid_labs_macro_pck020"] = (
                round(float(np.mean(iid_vals)), 2) if iid_vals else None
            )
            r_tvm["ood_labs_macro_pck020"] = (
                round(float(np.mean(ood_vals)), 2) if ood_vals else None
            )
        out[name] = {
            "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            "mars_400": {k: v for k, v in r_mars.items() if not k.startswith("_")},
            "tvm5k_13labs": {k: v for k, v in r_tvm.items() if not k.startswith("_")},
            "trimouse_3mice": {k: v for k, v in r_tri.items() if not k.startswith("_")},
        }
        print(
            f"  {name:24s} | MARS={r_mars['uncond_pck020']:.1f}% (rec={r_mars['recall_pct']:.1f}%, mPCK={r_mars['matched_pck020']:.1f}%, swap={r_mars['matched_swap']:.1f}%) "
            f"| TVM5K={r_tvm['uncond_pck020']:.1f}% (rec={r_tvm['recall_pct']:.1f}%) "
            f"| TriMouse={r_tri['uncond_pck020']:.1f}% (rec={r_tri['recall_pct']:.1f}%, mPCK={r_tri['matched_pck020']:.1f}%)",
            flush=True,
        )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Part 2: End-to-End Auto-Detected Masks (0 GT Boxes) + YOLO11n-seg Diagnostic + Latency
# ─────────────────────────────────────────────────────────────────────────────


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _eval_auto_boxes_on_mars400(
    box_source: str,
    detector: Any,
    sam_model: Any,
    cutie: Any,
    cutie_cfg: Any,
    tap: CutieDecoderFeatureTap,
    head: CutieBodyPartSegHead,
    morphnet: MousePartMorphNetPredictor,
    mars_eval: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> Dict[str, Any]:
    """Run ZERO-GT-box / ZERO-GT-centroid auto-detected masks on all 200 MARS-400 frames."""
    by_fn: Dict[str, List[Mapping[str, Any]]] = {}
    for s in mars_eval:
        by_fn.setdefault(str(s["meta"]["filename"]), []).append(s)

    cutie_uncond: List[float] = []
    cutie_matched: List[float] = []
    cutie_pol: List[bool] = []
    cutie_swap: List[bool] = []
    morph_uncond: List[float] = []
    morph_matched: List[float] = []
    morph_pol: List[bool] = []
    morph_swap: List[bool] = []
    cl_ids: List[str] = []
    strains: List[str] = []
    regimes: List[str] = []
    n_total = 0
    n_det = 0

    # Diagnostic per-part recall for zero-shot YOLO11n-seg
    part_hits_by_strain: Dict[str, Dict[str, int]] = {
        "black_c57": {p: 0 for p in ("head", "snout", "ear", "torso", "tail", "n")},
        "white_balbc": {p: 0 for p in ("head", "snout", "ear", "torso", "tail", "n")},
    }

    head_dev = head.to(device).eval()
    sorted_items = sorted(by_fn.items())
    t_loop = time.perf_counter()
    for f_i, (fn, s_list) in enumerate(sorted_items):
        if (f_i + 1) % 40 == 0:
            print(
                f"    [{box_source}] {f_i + 1}/{len(sorted_items)} frames ({time.perf_counter() - t_loop:.1f}s)",
                flush=True,
            )
        img_path = MARS_EVAL_ROOT / "images" / fn
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        auto_boxes: List[Tuple[float, float, float, float]] = []
        auto_centers: List[Tuple[float, float]] = []

        if box_source == "yolo_pose_p2p":
            res = detector.predict(bgr, conf=0.18, device=device, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                order = np.argsort(-confs)[:3]
                for idx in order:
                    x0, y0, x1, y1 = [float(v) for v in xyxy[idx]]
                    auto_boxes.append((x0, y0, x1, y1))
                    auto_centers.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        else:
            # Zero-shot YOLO11n-seg: group part polygons into whole-mouse instances
            res = detector.predict(bgr, conf=0.15, device=device, verbose=False)[0]
            names = res.names or {}
            det_list: List[Dict[str, Any]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                masks_np = (
                    res.masks.data.cpu().numpy() if res.masks is not None else None
                )
                for di in range(len(clss)):
                    cname = str(names.get(int(clss[di]), "")).lower()
                    x0, y0, x1, y1 = [float(v) for v in xyxy[di]]
                    m_bin = None
                    if masks_np is not None and di < masks_np.shape[0]:
                        m_bin = (
                            cv2.resize(
                                masks_np[di], (w, h), interpolation=cv2.INTER_NEAREST
                            )
                            > 0.5
                        )
                    det_list.append(
                        {
                            "label": cname,
                            "bbox": (x0, y0, x1, y1),
                            "conf": float(confs[di]),
                            "mask": m_bin,
                        }
                    )

            # Diagnostic: per-part recall inside each GT mouse bbox
            for s in s_list:
                meta = s["meta"]
                st = str(meta.get("mouse_strain", "black_c57"))
                if st in part_hits_by_strain:
                    part_hits_by_strain[st]["n"] += 1
                    gk = meta["gt_keypoints"]
                    gxs = [float(v[0]) for v in gk.values()]
                    gys = [float(v[1]) for v in gk.values()]
                    gx0, gx1 = min(gxs) - 25.0, max(gxs) + 25.0
                    gy0, gy1 = min(gys) - 25.0, max(gys) + 25.0
                    seen_parts = set()
                    for det in det_list:
                        cx = 0.5 * (det["bbox"][0] + det["bbox"][2])
                        cy = 0.5 * (det["bbox"][1] + det["bbox"][3])
                        if gx0 <= cx <= gx1 and gy0 <= cy <= gy1:
                            for pn in ("head", "snout", "ear", "torso", "tail"):
                                if pn in det["label"]:
                                    seen_parts.add(pn)
                    for pn in seen_parts:
                        part_hits_by_strain[st][pn] += 1

            # Group detected parts into animal-level bounding boxes using torso/head seeds
            # (zero GT boxes/centroids!)
            seeds = [d for d in det_list if "torso" in d["label"]]
            if len(seeds) < 2:
                seeds = sorted(det_list, key=lambda d: -d["conf"])[:2]
            else:
                seeds = sorted(seeds, key=lambda d: -d["conf"])[:3]
            for sd in seeds:
                sx0, sy0, sx1, sy1 = sd["bbox"]
                scx, scy = 0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1)
                rad = max(75.0, 0.85 * math.hypot(sx1 - sx0, sy1 - sy0))
                bx0, by0, bx1, by1 = sx0, sy0, sx1, sy1
                for det in det_list:
                    dx0, dy0, dx1, dy1 = det["bbox"]
                    dcx, dcy = 0.5 * (dx0 + dx1), 0.5 * (dy0 + dy1)
                    if math.hypot(dcx - scx, dcy - scy) <= rad:
                        bx0 = min(bx0, dx0)
                        by0 = min(by0, dy0)
                        bx1 = max(bx1, dx1)
                        by1 = max(by1, dy1)
                auto_boxes.append(
                    (
                        max(0.0, bx0 - 8.0),
                        max(0.0, by0 - 8.0),
                        min(float(w - 1), bx1 + 8.0),
                        min(float(h - 1), by1 + 8.0),
                    )
                )
                auto_centers.append((scx, scy))

        # Produce SAM 2.1 masks strictly from automatic detector boxes/centers on MPS
        auto_masks: List[np.ndarray] = []
        if auto_boxes:
            from build_multilab_real_eval_caches import _resolve_mutual_exclusion

            boxes_arr = np.asarray(auto_boxes, dtype=np.float32)
            sres = sam_model.predict(
                bgr, bboxes=boxes_arr, device=device, verbose=False
            )
            pmasks = (
                sres[0].masks.data.cpu().numpy()
                if (sres and sres[0].masks is not None)
                else None
            )
            for bi, (bx0, by0, bx1, by1) in enumerate(auto_boxes):
                m_bin = None
                if pmasks is not None and bi < pmasks.shape[0]:
                    cand = pmasks[bi] > 0.5
                    if cand.shape != (h, w):
                        cand = (
                            cv2.resize(
                                cand.astype(np.uint8),
                                (w, h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            > 0
                        )
                    if int(cand.sum()) >= 24:
                        m_bin = cand
                if m_bin is None:
                    m_bin = np.zeros((h, w), dtype=bool)
                    cv2.ellipse(
                        m_bin.view(np.uint8),
                        (int(round(0.5 * (bx0 + bx1))), int(round(0.5 * (by0 + by1)))),
                        (
                            max(6, int(0.35 * (bx1 - bx0))),
                            max(6, int(0.35 * (by1 - by0))),
                        ),
                        0.0,
                        0.0,
                        360.0,
                        1,
                        -1,
                    )
                auto_masks.append(m_bin)
            auto_masks = _resolve_mutual_exclusion(auto_masks, auto_centers)
        auto_rois = (
            extract_cutie_rois_for_frame(
                cutie, cutie_cfg, tap, rgb, auto_masks, device=device
            )
            if auto_masks
            else []
        )
        valid_auto = [r for r in auto_rois if r is not None]

        # Predict Cutie-BPS v2 and MorphNet-v3 poses on every auto-detected ROI
        cutie_preds: List[Dict[str, Tuple[float, float]]] = []
        morph_preds: List[Dict[str, Tuple[float, float]]] = []
        if valid_auto:
            probs_all, _ = _batched_predict_probs(
                head_dev, valid_auto, device=device, batch_size=16, d4_tta=False
            )
            for ri, r_item in enumerate(valid_auto):
                pr = probs_all[ri]
                mk = r_item["mask"].float()[0].numpy()
                x0, y0, x1, y1 = r_item["roi"]
                sc_r = (x1 - x0) / float(head.cfg.roi_size - 1)
                pm = {
                    "head": pr[1] + pr[2] + pr[3],
                    "snout": pr[2],
                    "ear": pr[3],
                    "torso": pr[4],
                    "tail": pr[5],
                }
                kps_r, _ = extract_pose_from_part_masks(
                    pm,
                    instance_mask=mk,
                    config=BodyPartPoseConfig(
                        chirality="anatomical", min_part_area_px=2
                    ),
                )
                cutie_preds.append(
                    {
                        k: (
                            x0 + float(kps_r[k].x) * sc_r,
                            y0 + float(kps_r[k].y) * sc_r,
                        )
                        for k in KP_NAMES
                    }
                )

                morphnet.reset_temporal_state()
                m_out = morphnet.predict_instance(
                    r_item["rgb_crop"],
                    np.asarray(r_item["mask_crop"], dtype=bool),
                    camera_view="top",
                )
                if m_out is not None:
                    crop_o, res_o = m_out
                    cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
                    ox0, oy0 = (
                        float(r_item["crop_bbox"][0]),
                        float(r_item["crop_bbox"][1]),
                    )
                    wp = res_o.work_part_probs.astype(np.float32)
                    ch, cw = cy1 - cy0, cx1 - cx0
                    if wp.shape[1:] != (ch, cw):
                        wp = np.stack(
                            [
                                cv2.resize(
                                    wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR
                                )
                                for c in range(5)
                            ],
                            axis=0,
                        )
                    fg_sub = np.asarray(r_item["mask_crop"], dtype=bool)[
                        cy0:cy1, cx0:cx1
                    ]
                    pm_m = {
                        "head": wp[0] + wp[1] + wp[2],
                        "snout": wp[1],
                        "ear": wp[2],
                        "torso": wp[3],
                        "tail": wp[4],
                    }
                    km_r, _ = extract_pose_from_part_masks(
                        pm_m,
                        instance_mask=fg_sub.astype(np.float32),
                        config=BodyPartPoseConfig(
                            chirality="anatomical", min_part_area_px=2
                        ),
                    )
                    morph_preds.append(
                        {
                            k: (
                                ox0 + float(cx0) + float(km_r[k].x),
                                oy0 + float(cy0) + float(km_r[k].y),
                            )
                            for k in KP_NAMES
                        }
                    )
                else:
                    morph_preds.append({})

        # Match auto-detected ROIs to the 2 GT mice using ROI centroid distance
        n_gt = len(s_list)
        n_pr = len(valid_auto)
        match_map: Dict[int, int] = {}
        if n_gt > 0 and n_pr > 0:
            cost = np.full((n_gt, n_pr), 1e6, dtype=np.float64)
            for gi, s in enumerate(s_list):
                gk = s["meta"]["gt_keypoints"]
                bl = max(15.0, float(s["meta"]["body_len_px"]))
                gc = np.array(list(gk.values()), dtype=np.float64).mean(axis=0)
                for pi, r_item in enumerate(valid_auto):
                    rx0, ry0, rx1, ry1 = r_item["roi"]
                    pc = np.array([0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1)])
                    cost[gi, pi] = float(np.hypot(pc[0] - gc[0], pc[1] - gc[1])) / bl
            ri_arr, ci_arr = linear_sum_assignment(cost)
            for ri, ci in zip(ri_arr, ci_arr):
                if cost[ri, ci] <= 1.0:
                    match_map[int(ri)] = int(ci)

        for gi, s in enumerate(s_list):
            n_total += 1
            meta = s["meta"]
            cl_ids.append(fn)
            strains.append(str(meta.get("mouse_strain", "unknown")))
            regimes.append(str(meta.get("regime", "all")))
            if gi in match_map:
                n_det += 1
                pi = match_map[gi]
                sc_c = _score_visible_keypoints(
                    cutie_preds[pi], meta["gt_keypoints"], float(meta["body_len_px"])
                )
                cutie_uncond.append(sc_c["pck020"])
                cutie_matched.append(sc_c["pck020"])
                cutie_pol.append(bool(sc_c["pol"]))
                cutie_swap.append(bool(sc_c["swap"]))
                if morph_preds[pi]:
                    sc_m = _score_visible_keypoints(
                        morph_preds[pi],
                        meta["gt_keypoints"],
                        float(meta["body_len_px"]),
                    )
                    morph_uncond.append(sc_m["pck020"])
                    morph_matched.append(sc_m["pck020"])
                    morph_pol.append(bool(sc_m["pol"]))
                    morph_swap.append(bool(sc_m["swap"]))
                else:
                    morph_uncond.append(0.0)
            else:
                cutie_uncond.append(0.0)
                morph_uncond.append(0.0)

    head_dev.to("cpu")
    cm, clo, chi = cluster_block_bootstrap_ci(cutie_uncond, cl_ids)
    mm, mlo, mhi = cluster_block_bootstrap_ci(morph_uncond, cl_ids)
    out: Dict[str, Any] = {
        "box_source": box_source,
        "n_total": n_total,
        "n_detected": n_det,
        "recall_pct": round(100.0 * n_det / max(1, n_total), 2),
        "cutie_v2_dt_v4_full0L": {
            "uncond_pck020": round(cm * 100.0, 2),
            "uncond_ci95_cluster": [round(clo * 100.0, 2), round(chi * 100.0, 2)],
            "matched_pck020": round(float(np.mean(cutie_matched)) * 100.0, 2)
            if cutie_matched
            else 0.0,
            "matched_polarity": round(float(np.mean(cutie_pol)) * 100.0, 2)
            if cutie_pol
            else 0.0,
            "matched_swap": round(float(np.mean(cutie_swap)) * 100.0, 2)
            if cutie_swap
            else 0.0,
            "by_strain_uncond": {
                st: round(
                    float(
                        np.mean(
                            [
                                cutie_uncond[i]
                                for i, s_v in enumerate(strains)
                                if s_v == st
                            ]
                        )
                    )
                    * 100.0,
                    2,
                )
                for st in sorted(set(strains))
            },
        },
        "morphnet_v3_dt_v4_0shot": {
            "uncond_pck020": round(mm * 100.0, 2),
            "uncond_ci95_cluster": [round(mlo * 100.0, 2), round(mhi * 100.0, 2)],
            "matched_pck020": round(float(np.mean(morph_matched)) * 100.0, 2)
            if morph_matched
            else 0.0,
            "matched_polarity": round(float(np.mean(morph_pol)) * 100.0, 2)
            if morph_pol
            else 0.0,
            "matched_swap": round(float(np.mean(morph_swap)) * 100.0, 2)
            if morph_swap
            else 0.0,
        },
    }
    if box_source == "yolo_seg_sim_v3":
        diag_rates = {}
        for st, d in part_hits_by_strain.items():
            n_st = max(1, d["n"])
            diag_rates[st] = {
                pn: round(100.0 * d[pn] / n_st, 2)
                for pn in ("head", "snout", "ear", "torso", "tail")
            }
        out["yolo11n_seg_per_part_recall_by_strain"] = diag_rates
    return out


def _measure_full_latency_breakdown(
    mars_eval: Sequence[Mapping[str, Any]],
    *,
    accel_device: str,
) -> Dict[str, Any]:
    """Measure complete end-to-end latency breakdown on 20 real 1024x570 MARS frames (CPU & MPS)."""
    from ultralytics import SAM, YOLO

    by_fn: Dict[str, List[Mapping[str, Any]]] = {}
    for s in mars_eval:
        by_fn.setdefault(str(s["meta"]["filename"]), []).append(s)
    frame_fns = sorted(by_fn.keys())[:25]
    frames_bgr = [
        cv2.imread(str(MARS_EVAL_ROOT / "images" / fn), cv2.IMREAD_COLOR)
        for fn in frame_fns
    ]
    frames_bgr = [b for b in frames_bgr if b is not None]
    frames_rgb = [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in frames_bgr]

    yolo_pose = YOLO(str(YOLO_POSE_P2P))
    yolo_seg = YOLO(str(YOLO_SEG_SIM_V3))
    sam_model = SAM(str(SAM2_WEIGHTS))
    head, _ = load_cutie_body_part_seg_checkpoint(
        CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )

    # Pre-generate 2 boxes/frame and 2 masks/frame for steady-state benchmarking
    sample_boxes = [(180.0, 120.0, 420.0, 340.0), (540.0, 180.0, 780.0, 410.0)]
    sample_masks = _sam2_masks_from_boxes(
        sam_model, frames_bgr[0], sample_boxes, [(300.0, 230.0), (660.0, 295.0)]
    )
    n_warmup = 3
    n_bench = min(15, len(frames_bgr) - n_warmup)

    out: Dict[str, Any] = {
        "frame_hw": list(frames_rgb[0].shape[:2]),
        "mice_per_frame": 2,
    }
    devices_to_test = ["cpu"] + ([accel_device] if accel_device != "cpu" else [])
    for dev in devices_to_test:
        print(f"  [Latency] Benchmarking full pipeline on device={dev}...", flush=True)
        # 1. YOLO11n-pose (Parts2Points-Distill standalone student)
        for i in range(n_warmup):
            yolo_pose.predict(frames_bgr[i], device=dev, verbose=False)
        _sync_device(dev)
        t0 = time.perf_counter()
        for i in range(n_warmup, n_warmup + n_bench):
            yolo_pose.predict(frames_bgr[i], device=dev, verbose=False)
        _sync_device(dev)
        yolo_pose_ms = 1000.0 * (time.perf_counter() - t0) / n_bench

        # 2. YOLO11n-seg detector
        for i in range(n_warmup):
            yolo_seg.predict(frames_bgr[i], device=dev, verbose=False)
        _sync_device(dev)
        t0 = time.perf_counter()
        for i in range(n_warmup, n_warmup + n_bench):
            yolo_seg.predict(frames_bgr[i], device=dev, verbose=False)
        _sync_device(dev)
        yolo_seg_ms = 1000.0 * (time.perf_counter() - t0) / n_bench

        # 3. SAM 2.1 Base (2 boxes)
        boxes_arr = np.asarray(sample_boxes, dtype=np.float32)
        for i in range(n_warmup):
            sam_model.predict(
                frames_bgr[i], bboxes=boxes_arr, device=dev, verbose=False
            )
        _sync_device(dev)
        t0 = time.perf_counter()
        for i in range(n_warmup, n_warmup + n_bench):
            sam_model.predict(
                frames_bgr[i], bboxes=boxes_arr, device=dev, verbose=False
            )
        _sync_device(dev)
        sam2_ms = 1000.0 * (time.perf_counter() - t0) / n_bench

        # 4. Cutie streaming step (compressed 15.76M vs. orig 35.0M)
        cutie_s, cfg_s, tap_s = load_cutie_backbone(dev)
        h_f, w_f = frames_rgb[0].shape[:2]
        lbl = np.zeros((h_f, w_f), dtype=np.int32)
        for mi, m in enumerate(sample_masks, start=1):
            lbl[np.asarray(m, dtype=bool)] = mi
        with tap_s, torch.inference_mode():
            proc = InferenceCore(cutie_s, cfg=cfg_s)
            proc.step(
                image_to_torch(frames_rgb[0], device=dev),
                torch.from_numpy(lbl).to(dev),
                objects=[1, 2],
                idx_mask=True,
            )
            for i in range(1, n_warmup + 1):
                proc.step(image_to_torch(frames_rgb[i], device=dev))
            _sync_device(dev)
            t0 = time.perf_counter()
            for i in range(n_warmup, n_warmup + n_bench):
                proc.step(image_to_torch(frames_rgb[i], device=dev))
            _sync_device(dev)
            cutie_sam3_stream_ms = 1000.0 * (time.perf_counter() - t0) / n_bench
        del cutie_s

        # 5. Cutie-BPS v2 Head (batch of 2 ROIs) + Pose Solver (2 ROIs)
        sub2 = list(mars_eval[:2])
        p4_b = torch.stack([s["p4"].float() for s in sub2], dim=0).to(dev)
        p8_b = torch.stack([s["p8"].float() for s in sub2], dim=0).to(dev)
        mk_b = torch.stack([s["mask"].float() for s in sub2], dim=0).to(dev)
        im_b = torch.stack([s["img"].float() for s in sub2], dim=0).to(dev)
        hd_d = head.to(dev).eval()
        with torch.inference_mode():
            for _ in range(5):
                predict_cutie_body_part_probs(hd_d, p4_b, p8_b, mk_b, im_b, None)
            _sync_device(dev)
            t0 = time.perf_counter()
            for _ in range(30):
                pr_out, _ = predict_cutie_body_part_probs(
                    hd_d, p4_b, p8_b, mk_b, im_b, None
                )
            _sync_device(dev)
            head_2roi_ms = 1000.0 * (time.perf_counter() - t0) / 30.0
        pr_np = pr_out.cpu().numpy()
        mk_np = mk_b[:, 0].cpu().numpy()
        hd_d.to("cpu")

        # 6. Geometric pose solver (2 ROIs, always CPU NumPy)
        t0 = time.perf_counter()
        for _ in range(30):
            for ri in range(2):
                pm = {
                    "head": pr_np[ri, 1] + pr_np[ri, 2] + pr_np[ri, 3],
                    "snout": pr_np[ri, 2],
                    "ear": pr_np[ri, 3],
                    "torso": pr_np[ri, 4],
                    "tail": pr_np[ri, 5],
                }
                extract_pose_from_part_masks(
                    pm,
                    instance_mask=mk_np[ri],
                    config=BodyPartPoseConfig(
                        chirality="anatomical", min_part_area_px=2
                    ),
                )
        solver_2roi_ms = 1000.0 * (time.perf_counter() - t0) / 30.0

        # 7. MorphNet-v3 (2 ROIs; falls back to CPU on MPS because F.grid_sample border padding is unsupported on MPS)
        rgb_crop0 = np.clip(
            sub2[0]["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
        ).astype(np.uint8)
        msk_crop0 = sub2[0]["mask"].float()[0].numpy() > 0.35
        mn_run_dev = "cpu" if dev == "mps" else dev
        mn_dev = MousePartMorphNetPredictor.from_checkpoint(
            CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device=mn_run_dev
        )
        for _ in range(3):
            mn_dev.reset_temporal_state()
            mn_dev.predict_instance(rgb_crop0, msk_crop0, camera_view="top")
        _sync_device(mn_run_dev)
        t0 = time.perf_counter()
        for _ in range(15):
            for _m in range(2):
                mn_dev.reset_temporal_state()
                mn_dev.predict_instance(rgb_crop0, msk_crop0, camera_view="top")
        _sync_device(mn_run_dev)
        morph_2roi_ms = 1000.0 * (time.perf_counter() - t0) / 15.0

        streaming_total_ms = cutie_sam3_stream_ms + head_2roi_ms + solver_2roi_ms
        cold_e2e_ms = (
            yolo_seg_ms + sam2_ms + cutie_sam3_stream_ms + head_2roi_ms + solver_2roi_ms
        )
        out[dev] = {
            "yolo11n_pose_p2p_ms_per_frame": round(yolo_pose_ms, 2),
            "yolo11n_pose_p2p_fps": round(1000.0 / max(0.01, yolo_pose_ms), 1),
            "yolo11n_seg_ms_per_frame": round(yolo_seg_ms, 2),
            "sam2_base_2box_ms_per_frame": round(sam2_ms, 2),
            "cutie_sam3_streaming_ms_per_frame": round(cutie_sam3_stream_ms, 2),
            "cutie_bps_v2_head_2roi_ms": round(head_2roi_ms, 2),
            "cutie_bps_v2_head_per_roi_ms": round(head_2roi_ms * 0.5, 2),
            "pose_solver_2roi_ms": round(solver_2roi_ms, 2),
            "morphnet_v3_2roi_ms": round(morph_2roi_ms, 2),
            "streaming_vos_total_ms": round(streaming_total_ms, 2),
            "streaming_vos_fps": round(1000.0 / max(0.01, streaming_total_ms), 2),
            "cold_auto_detect_total_ms": round(cold_e2e_ms, 2),
            "cold_auto_detect_fps": round(1000.0 / max(0.01, cold_e2e_ms), 2),
        }
        print(
            f"  [Latency {dev}] P2P-Distill={out[dev]['yolo11n_pose_p2p_fps']:.1f} FPS ({yolo_pose_ms:.1f}ms) | "
            f"StreamVOS={out[dev]['streaming_vos_fps']:.2f} FPS ({streaming_total_ms:.1f}ms: Cutie={cutie_sam3_stream_ms:.1f} + Head={head_2roi_ms:.1f} + Solver={solver_2roi_ms:.1f}) | "
            f"ColdE2E={out[dev]['cold_auto_detect_fps']:.2f} FPS ({cold_e2e_ms:.1f}ms)",
            flush=True,
        )
    return out


def run_auto_mask_and_latency(device: str) -> Dict[str, Any]:
    from ultralytics import SAM, YOLO

    print(
        "\n=== PART 2: End-to-End Auto-Detected Masks (0 GT Boxes) + Full Latency ===",
        flush=True,
    )
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    sam_model = SAM(str(SAM2_WEIGHTS))
    cutie, cutie_cfg, tap = load_cutie_backbone(device)
    head, _ = load_cutie_body_part_seg_checkpoint(
        CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    mn_dt = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )

    yolo_seg = YOLO(str(YOLO_SEG_SIM_V3))
    yolo_pose = YOLO(str(YOLO_POSE_P2P))

    with tap:
        res_seg = _eval_auto_boxes_on_mars400(
            "yolo_seg_sim_v3",
            yolo_seg,
            sam_model,
            cutie,
            cutie_cfg,
            tap,
            head,
            mn_dt,
            mars_eval,
            device=device,
        )
        print(
            f"  [Auto YOLO11n-seg -> SAM2] rec={res_seg['recall_pct']:.1f}% | "
            f"Cutie-v2 uncond={res_seg['cutie_v2_dt_v4_full0L']['uncond_pck020']:.1f}% (matched={res_seg['cutie_v2_dt_v4_full0L']['matched_pck020']:.1f}%) | "
            f"MorphNet uncond={res_seg['morphnet_v3_dt_v4_0shot']['uncond_pck020']:.1f}% | "
            f"PartRecall={res_seg.get('yolo11n_seg_per_part_recall_by_strain')}",
            flush=True,
        )
        res_p2p = _eval_auto_boxes_on_mars400(
            "yolo_pose_p2p",
            yolo_pose,
            sam_model,
            cutie,
            cutie_cfg,
            tap,
            head,
            mn_dt,
            mars_eval,
            device=device,
        )
        print(
            f"  [Auto P2P-Distill boxes -> SAM2] rec={res_p2p['recall_pct']:.1f}% | "
            f"Cutie-v2 uncond={res_p2p['cutie_v2_dt_v4_full0L']['uncond_pck020']:.1f}% (matched={res_p2p['cutie_v2_dt_v4_full0L']['matched_pck020']:.1f}%) | "
            f"MorphNet uncond={res_p2p['morphnet_v3_dt_v4_0shot']['uncond_pck020']:.1f}%",
            flush=True,
        )
    del cutie

    latency = _measure_full_latency_breakdown(mars_eval, accel_device=device)
    return {
        "auto_yolo_seg_sam2_mars400": res_seg,
        "auto_p2p_boxes_sam2_mars400": res_p2p,
        "full_latency_breakdown": latency,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Part 3: Fair Retrained Upstream Cutie-Base-Mega Comparison (35.0M vs 15.76M)
# ─────────────────────────────────────────────────────────────────────────────


def _load_cutie_from_weights(
    weights_path: Path, device: str
) -> Tuple[Any, Any, CutieDecoderFeatureTap]:
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3.2", config_dir=str(CUTIE_CFG_DIR)):
        cfg = compose(config_name="eval_config")
    with open_dict(cfg):
        cfg.weights = str(weights_path)
        cfg.mem_every = 3
        cfg.max_mem_frames = 5
        cfg.max_internal_size = 480
        cfg.use_long_term = False
        cfg.amp = False
        cfg.chunk_size = -1
        cfg.top_k = 30
        cfg.stagger_updates = 3
    model = CUTIE(cfg, pretrained_backbone=False).to(device).eval()
    state = unwrap_cutie_state_dict(safe_torch_load(weights_path, map_location=device))
    model.load_weights(state)
    tap = CutieDecoderFeatureTap(model)
    return model, cfg, tap


def run_fair_cutie_backbone(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 3: Fair Retrained Upstream cutie-base-mega.orig.pth (35.0M vs 15.76M) ===",
        flush=True,
    )
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    dt_core_sam3 = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_core.pt", map_location="cpu"
    )["samples"]
    dt_val_sam3 = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu"
    )["samples"]

    orig_cache_path = CACHE_ROOT / "cache_orig_backbone_fair_study.pt"
    if orig_cache_path.is_file():
        print(f"  [CACHE HIT] Loading {orig_cache_path}", flush=True)
        orig_data = safe_torch_load(orig_cache_path, map_location="cpu")
    else:
        orig_data = {}

    need_core_tri = not all(
        k in orig_data for k in ("dt_core", "dt_val", "trimouse_eval")
    )
    need_mars_exact = not bool(orig_data.get("mars_npz_exact", False))
    need_tvm5k = "tvm5k_eval" not in orig_data

    if need_core_tri or need_mars_exact or need_tvm5k:
        cutie_orig, cfg_orig, tap_orig = _load_cutie_from_weights(
            CUTIE_ORIG_WEIGHTS, device
        )
        t0 = time.perf_counter()
        orig_dt_core: List[Dict[str, Any]] = list(orig_data.get("dt_core", []))
        orig_dt_val: List[Dict[str, Any]] = list(orig_data.get("dt_val", []))
        orig_trimouse: List[Dict[str, Any]] = list(orig_data.get("trimouse_eval", []))
        orig_mars: List[Dict[str, Any]] = (
            [] if need_mars_exact else list(orig_data.get("mars_eval", []))
        )
        orig_tvm5k: List[Dict[str, Any]] = (
            [] if need_tvm5k else list(orig_data.get("tvm5k_eval", []))
        )
        with tap_orig:
            if need_core_tri:
                orig_dt_core, orig_dt_val, orig_trimouse = [], [], []
                # 1. Extract dt_v4_core and dt_v4_val
                for sp_name, tgt_list in (("core", orig_dt_core), ("val", orig_dt_val)):
                    man = json.loads(
                        (
                            REPO_ROOT
                            / "output"
                            / "digital_twin_v4_bodyparts"
                            / f"dt_v4_{sp_name}"
                            / "manifest.json"
                        ).read_text(encoding="utf-8")
                    )
                    for rec in man["records"]:
                        bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
                        tmap = cv2.imread(
                            str(rec["track_mask_path"]), cv2.IMREAD_GRAYSCALE
                        )
                        smap = cv2.imread(
                            str(rec["semantic_mask_path"]), cv2.IMREAD_GRAYSCALE
                        )
                        if bgr is None or tmap is None or smap is None:
                            continue
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        tids = [int(t) for t in np.unique(tmap) if int(t) > 0]
                        inst_masks = [tmap == tid for tid in tids]
                        sem_masks = [
                            np.where(tmap == tid, smap, 0).astype(np.uint8)
                            for tid in tids
                        ]
                        rois = extract_cutie_rois_for_frame(
                            cutie_orig,
                            cfg_orig,
                            tap_orig,
                            rgb,
                            inst_masks,
                            device=device,
                            target_sem_masks=sem_masks,
                        )
                        for tid, rd in zip(tids, rois):
                            if rd is not None and "sem" in rd:
                                rd["meta"] = {
                                    "scenario": rec["scenario"],
                                    "track_id": tid,
                                }
                                rd.pop("rgb_crop", None)
                                rd.pop("mask_crop", None)
                                rd.pop("sem_crop", None)
                                tgt_list.append(rd)

                # 3. Extract trimouse_eval using exact cached mask_crop pasted into full frame
                tri_by_key: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
                for s in trimouse_eval:
                    m = s["meta"]
                    tri_by_key.setdefault(
                        (str(m["video"]), str(m["file_name"])), []
                    ).append(s)
                for (vid, fn), s_list in sorted(tri_by_key.items()):
                    bgr = cv2.imread(str(TRIMOUSE_ROOT / vid / fn), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    inst_masks = []
                    metas = []
                    for s in s_list:
                        cx0, cy0, cx1, cy1 = [int(v) for v in s["crop_bbox"]]
                        m = np.zeros((h, w), dtype=bool)
                        mc = np.asarray(s["mask_crop"], dtype=bool)
                        m[cy0:cy1, cx0:cx1] = mc[: cy1 - cy0, : cx1 - cx0]
                        inst_masks.append(m)
                        metas.append(s["meta"])
                    rois = extract_cutie_rois_for_frame(
                        cutie_orig, cfg_orig, tap_orig, rgb, inst_masks, device=device
                    )
                    for rd, mt in zip(rois, metas):
                        if rd is not None:
                            rd.pop("rgb_crop", None)
                            rd.pop("mask_crop", None)
                            rd["meta"] = mt
                            orig_trimouse.append(rd)

            if need_mars_exact:
                # 2. Extract mars_eval_400 using exact full-frame .npz SAM2 masks (400/400)
                mars_by_fn: Dict[str, List[Mapping[str, Any]]] = {}
                for s in mars_eval:
                    mars_by_fn.setdefault(str(s["meta"]["filename"]), []).append(s)
                for fn, s_list in sorted(mars_by_fn.items()):
                    bgr = cv2.imread(
                        str(MARS_EVAL_ROOT / "images" / fn), cv2.IMREAD_COLOR
                    )
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    inst_masks = [
                        _load_mars_full_mask(s["meta"], s, h, w) for s in s_list
                    ]
                    metas = [s["meta"] for s in s_list]
                    rois = extract_cutie_rois_for_frame(
                        cutie_orig, cfg_orig, tap_orig, rgb, inst_masks, device=device
                    )
                    for rd, mt in zip(rois, metas):
                        if rd is not None:
                            rd.pop("rgb_crop", None)
                            rd.pop("mask_crop", None)
                            rd["meta"] = mt
                            orig_mars.append(rd)

            if need_tvm5k:
                # 4. Extract tvm5k_eval (245 mice across 13 real labs)
                tvm_img_map: Dict[str, Path] = {}
                for p in TVM5K_ROOT.rglob("*"):
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                        tvm_img_map[p.name] = p
                tvm_by_key: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
                for s in tvm5k_eval:
                    m = s["meta"]
                    tvm_by_key.setdefault(
                        (str(m["source_dataset"]), str(m["file_name"])), []
                    ).append(s)
                for (_lab, fn), s_list in sorted(tvm_by_key.items()):
                    img_p = tvm_img_map.get(fn)
                    if img_p is None or not img_p.is_file():
                        continue
                    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h, w = rgb.shape[:2]
                    inst_masks = []
                    metas = []
                    for s in s_list:
                        cx0, cy0, cx1, cy1 = [int(v) for v in s["crop_bbox"]]
                        m = np.zeros((h, w), dtype=bool)
                        mc = np.asarray(s["mask_crop"], dtype=bool)
                        m[cy0:cy1, cx0:cx1] = mc[: cy1 - cy0, : cx1 - cx0]
                        inst_masks.append(m)
                        metas.append(s["meta"])
                    rois = extract_cutie_rois_for_frame(
                        cutie_orig, cfg_orig, tap_orig, rgb, inst_masks, device=device
                    )
                    for rd, mt in zip(rois, metas):
                        if rd is not None:
                            rd.pop("rgb_crop", None)
                            rd.pop("mask_crop", None)
                            rd["meta"] = mt
                            orig_tvm5k.append(rd)

        del cutie_orig
        orig_data = {
            "dt_core": orig_dt_core,
            "dt_val": orig_dt_val,
            "mars_eval": orig_mars,
            "tvm5k_eval": orig_tvm5k,
            "trimouse_eval": orig_trimouse,
            "mars_npz_exact": True,
            "extract_sec": round(time.perf_counter() - t0, 1),
        }
        torch.save(orig_data, orig_cache_path)
        print(
            f"  Updated upstream cutie-base-mega cache in {orig_data['extract_sec']}s: "
            f"core={len(orig_dt_core)}, val={len(orig_dt_val)}, mars={len(orig_mars)}, "
            f"tvm5k={len(orig_tvm5k)}, tri={len(orig_trimouse)}",
            flush=True,
        )

    # Train/evaluate 3-seed Cutie-BPS v2 heads from scratch on BOTH backbones on exact iso-budget N=450 dt_v4_core
    seeds = [42, 123, 777]
    results: Dict[str, Any] = {}
    for label, tr_all, va_all, ev_mars, ev_tvm, ev_tri, n_params_m, mb_size in (
        (
            "cutie_base_mega_orig_retrained",
            orig_data["dt_core"],
            orig_data["dt_val"],
            orig_data["mars_eval"],
            orig_data["tvm5k_eval"],
            orig_data["trimouse_eval"],
            35.0,
            133.9,
        ),
        (
            "cutie_sam3_bodyparts_retrained",
            dt_core_sam3,
            dt_val_sam3,
            mars_eval,
            tvm5k_eval,
            trimouse_eval,
            15.76,
            30.3,
        ),
    ):
        pool = _stratified_iso_sample(tr_all, 450, seed=42)
        va_tl = [
            {**s["tailless_view"], "meta": s.get("meta", {})}
            for s in va_all
            if "tailless_view" in s
        ]
        val_pool = list(va_all) + va_tl
        mars_pcks, tvm_pcks, tri_pcks, val_mious = [], [], [], []
        seed0_raw_m, seed0_raw_v, seed0_raw_t = None, None, None
        remed_ckpt_dir = CKPT_ROOT / "remediation_v2"
        remed_ckpt_dir.mkdir(parents=True, exist_ok=True)
        for si, sd in enumerate(seeds):
            ck_p = remed_ckpt_dir / f"backbone_{label}_s{sd}.pt"
            if ck_p.is_file():
                hd, _ = load_cutie_body_part_seg_checkpoint(ck_p, device="cpu")
                hd = hd.float().eval()
            else:
                hd, _ = train_cutie_v2_head(
                    pool,
                    val_pool,
                    epochs=28,
                    batch_size=48,
                    lr=2.4e-3,
                    seed=sd,
                    device=device,
                )
                save_cutie_body_part_seg_checkpoint(hd, ck_p)
            rm = eval_cutie_head_on_pose_cache(
                hd,
                ev_mars,
                group_key="regime",
                strain_key="mouse_strain",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                device=device,
            )
            rv_tvm = eval_cutie_head_on_pose_cache(
                hd, ev_tvm, group_key="source_dataset", device=device
            )
            rt = eval_cutie_head_on_pose_cache(
                hd, ev_tri, group_key="video", device=device
            )
            rv = eval_cutie_head_on_dense(hd, va_all, device=device)
            mars_pcks.append(rm["pck020"])
            tvm_pcks.append(rv_tvm["pck020"])
            tri_pcks.append(rt["pck020"])
            val_mious.append(rv["sem5_miou"])
            if si == 0:
                seed0_raw_m = rm
                seed0_raw_v = rv_tvm
                seed0_raw_t = rt
        results[label] = {
            "backbone_params_m": n_params_m,
            "backbone_size_mb": mb_size,
            "n_train": len(pool),
            "mars_400_pck020": _mean_sd_ddof1(mars_pcks, 2),
            "tvm5k_13labs_pck020": _mean_sd_ddof1(tvm_pcks, 2),
            "trimouse_pck020": _mean_sd_ddof1(tri_pcks, 2),
            "dt_v4_val_sem5_miou": _mean_sd_ddof1(val_mious, 4),
            "seed42_mars_detail": _strip_raw(seed0_raw_m),
            "seed42_tvm5k_detail": _strip_raw(seed0_raw_v),
            "seed42_trimouse_detail": _strip_raw(seed0_raw_t),
        }
        print(
            f"  {label:32s} | MARS={results[label]['mars_400_pck020']['mean']:.2f}±{results[label]['mars_400_pck020']['sd']:.2f}% "
            f"| TVM5K={results[label]['tvm5k_13labs_pck020']['mean']:.2f}±{results[label]['tvm5k_13labs_pck020']['sd']:.2f}% "
            f"| TriMouse={results[label]['trimouse_pck020']['mean']:.2f}±{results[label]['trimouse_pck020']['sd']:.2f}% "
            f"| DTv4-Val mIoU={results[label]['dt_v4_val_sem5_miou']['mean']:.4f}",
            flush=True,
        )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Part 4: MorphNet-v3 Unrotated Forward-Diff Jacobian + Mode Audit + Calibrated Pooling
# ─────────────────────────────────────────────────────────────────────────────


def _eval_morphnet_with_exact_jacobian(
    ckpt_path: Path,
    samples: Sequence[Mapping[str, Any]],
    *,
    group_key: str,
    kp_field: str = "gt_kps",
    bl_field: str = "body_len",
    mars_full_res: bool = False,
) -> Dict[str, Any]:
    """Evaluate a MorphNet-v3 checkpoint recording exact unrotated forward-diff Jacobian folding and gate mass."""
    pred = MousePartMorphNetPredictor.from_checkpoint(ckpt_path, device="cpu")
    model = pred.model
    cfg = pred.cfg

    fwd_folds: List[float] = []
    min_dets: List[float] = []
    work_folds: List[float] = []
    gate_means: List[float] = []
    rows: List[Dict[str, Any]] = []
    cl_ids: List[str] = []

    # Intercept exact unrotated canonical forward pass and fusion_gate output via hook
    captured_raw: List[Tuple[np.ndarray, np.ndarray]] = []
    captured_gates: List[np.ndarray] = []
    orig_raw_forward = pred._run_raw_forward

    def _spy_raw_forward(x_np: np.ndarray):
        probs_full, warped_m, disp_n, pol_prob = orig_raw_forward(x_np)
        captured_raw.append((x_np, disp_n))
        return probs_full, warped_m, disp_n, pol_prob

    pred._run_raw_forward = _spy_raw_forward  # type: ignore[method-assign]
    gate_hook = None
    if model is not None and hasattr(model, "fusion_gate"):

        def _gate_hook_fn(_mod, _inp, out_t):
            captured_gates.append(torch.sigmoid(out_t).detach().cpu().numpy())

        gate_hook = model.fusion_gate.register_forward_hook(_gate_hook_fn)

    for s in samples:
        if mars_full_res and "filename" in s["meta"]:
            fn = str(s["meta"]["filename"])
            bgr = cv2.imread(str(MARS_EVAL_ROOT / "images" / fn), cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h_f, w_f = rgb_full.shape[:2]
                m_full = _load_mars_full_mask(s["meta"], s, h_f, w_f)
                ys, xs = np.nonzero(m_full)
                if ys.size >= 20:
                    x0, x1 = int(xs.min()), int(xs.max()) + 1
                    y0, y1 = int(ys.min()), int(ys.max()) + 1
                    pad = max(10, int(round(max(x1 - x0, y1 - y0) * 0.28)))
                    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
                    cx1, cy1 = min(w_f, x1 + pad), min(h_f, y1 + pad)
                    rgb_c = rgb_full[cy0:cy1, cx0:cx1]
                    msk_c = m_full[cy0:cy1, cx0:cx1]
                    ox0, oy0, sx_m, sy_m = float(cx0), float(cy0), 1.0, 1.0
                else:
                    continue
            else:
                continue
        elif "rgb_crop" in s and "mask_crop" in s:
            rgb_c = s["rgb_crop"]
            msk_c = np.asarray(s["mask_crop"], dtype=bool)
            ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
            sx_m, sy_m = 1.0, 1.0
        else:
            rgb_c = np.clip(
                s["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
            ).astype(np.uint8)
            msk_c = s["mask"].float()[0].numpy() > 0.35
            rx0, ry0, rx1, ry1 = s["roi"]
            ox0, oy0 = rx0, ry0
            sx_m = (rx1 - rx0) / float(rgb_c.shape[1] - 1)
            sy_m = (ry1 - ry0) / float(rgb_c.shape[0] - 1)

        captured_raw.clear()
        captured_gates.clear()
        pred.reset_temporal_state()
        out = pred.predict_instance(rgb_c, msk_c, camera_view="top")
        if out is None:
            continue
        crop_o, res_o = out
        work_folds.append(float(res_o.metrics.folded_pixel_ratio))

        # Exact unrotated canonical forward-diff Jacobian & mean fusion gate from the WINNING orientation pass
        if model is not None and captured_raw:
            win_idx = min(
                max(0, int(getattr(pred, "_last_winning_candidate_idx", 0))),
                len(captured_raw) - 1,
            )
            x_np_last, disp_np_last = captured_raw[win_idx]
            disp = torch.from_numpy(disp_np_last).unsqueeze(0).float()
            h_v, w_v = int(disp.shape[-2]), int(disp.shape[-1])
            ux = disp[:, 0] * (0.5 * float(w_v - 1))
            uy = disp[:, 1] * (0.5 * float(h_v - 1))
            dux_dx = ux[:, :-1, 1:] - ux[:, :-1, :-1]
            dux_dy = ux[:, 1:, :-1] - ux[:, :-1, :-1]
            duy_dx = uy[:, :-1, 1:] - uy[:, :-1, :-1]
            duy_dy = uy[:, 1:, :-1] - uy[:, :-1, :-1]
            det_j = (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx
            fwd_folds.append(float((det_j <= 0.0).float().mean().item()))
            min_dets.append(float(det_j.min().item()))
            if captured_gates:
                g_idx = min(win_idx, len(captured_gates) - 1)
                g_np = captured_gates[g_idx][0]  # (C, H, W)
                fg_can = x_np_last[0] > 0.35
                if np.any(fg_can):
                    gate_means.append(float(g_np[:, fg_can].mean()))

        cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
        wp = res_o.work_part_probs.astype(np.float32)
        ch, cw = cy1 - cy0, cx1 - cx0
        if wp.shape[1:] != (ch, cw):
            wp = np.stack(
                [
                    cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                    for c in range(5)
                ],
                axis=0,
            )
        fg_sub = msk_c[cy0:cy1, cx0:cx1]
        pm = {
            "head": wp[0] + wp[1] + wp[2],
            "snout": wp[1],
            "ear": wp[2],
            "torso": wp[3],
            "tail": wp[4],
        }
        kps_s, _ = extract_pose_from_part_masks(
            pm,
            instance_mask=fg_sub.astype(np.float32),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        pred_d = {
            k: (
                ox0 + (float(cx0) + float(kps_s[k].x)) * sx_m,
                oy0 + (float(cy0) + float(kps_s[k].y)) * sy_m,
            )
            for k in KP_NAMES
        }
        meta = s["meta"]
        rows.append(
            _score_visible_keypoints(pred_d, meta[kp_field], float(meta[bl_field]))
        )
        cl_ids.append(
            str(
                meta.get("filename")
                if "filename" in meta
                else meta.get(group_key, "all")
            )
        )

    if gate_hook is not None:
        gate_hook.remove()
    pred._run_raw_forward = orig_raw_forward  # type: ignore[method-assign]

    pcks = [r["pck020"] for r in rows]
    m_o, lo_o, hi_o = cluster_block_bootstrap_ci(pcks, cl_ids)
    return {
        "n": len(rows),
        "head_mode": str(cfg.head_mode),
        "params": int(sum(p.numel() for p in model.parameters())) if model else 0,
        "pck020": round(m_o * 100.0, 2),
        "pck020_ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
        "polarity": round(float(np.mean([r["pol"] for r in rows])) * 100.0, 2)
        if rows
        else 0.0,
        "swap": round(float(np.mean([r["swap"] for r in rows])) * 100.0, 2)
        if rows
        else 0.0,
        "exact_fwd_diff_folding_pct": round(float(np.mean(fwd_folds)) * 100.0, 4)
        if fwd_folds
        else 0.0,
        "min_det_j_overall": round(float(np.min(min_dets)), 4) if min_dets else 1.0,
        "work_central_diff_folding_pct": round(float(np.mean(work_folds)) * 100.0, 4)
        if work_folds
        else 0.0,
        "mean_fg_fusion_gate": round(float(np.mean(gate_means)), 4)
        if gate_means
        else 0.0,
    }


def _polarity_unit_vec(probs5: np.ndarray, fg_mask: np.ndarray) -> Optional[np.ndarray]:
    """Compute unit head-minus-posterior vector inside 64x64 ROI."""
    h_w = (probs5[0] + probs5[1] + probs5[2]) * fg_mask
    t_w = (probs5[3] + probs5[4]) * fg_mask
    sh = float(h_w.sum())
    st = float(t_w.sum())
    if sh < 1e-4 or st < 1e-4:
        return None
    yy, xx = np.mgrid[0 : probs5.shape[1], 0 : probs5.shape[2]].astype(np.float32)
    hx, hy = float((xx * h_w).sum() / sh), float((yy * h_w).sum() / sh)
    tx, ty = float((xx * t_w).sum() / st), float((yy * t_w).sum() / st)
    v = np.array([hx - tx, hy - ty], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-5:
        return None
    return v / n


def _extract_expert_probs_pair(
    head: CutieBodyPartSegHead,
    predictor: MousePartMorphNetPredictor,
    samples: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> List[Dict[str, Any]]:
    """Run Cutie-BPS v2 and MorphNet-v3 once on a cache and align MorphNet into Cutie's 64x64 ROI."""
    all_probs, all_uncs = _batched_predict_probs(
        head, samples, device=device, batch_size=64, d4_tta=False
    )
    items: List[Dict[str, Any]] = []
    for idx_s, s in enumerate(samples):
        mk = s["mask"].float()[0].numpy()
        fg_m = mk > 0.35
        p_c = all_probs[idx_s].copy()  # (6, 64, 64)
        h_c = float(all_uncs[idx_s])

        if "rgb_crop" in s and "mask_crop" in s:
            m_rgb = s["rgb_crop"]
            m_msk = np.asarray(s["mask_crop"], dtype=bool)
            ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
            sx_m, sy_m = 1.0, 1.0
        else:
            m_rgb = np.clip(
                s["img"].float().permute(1, 2, 0).numpy() * 255.0, 0, 255
            ).astype(np.uint8)
            m_msk = fg_m.copy()
            rx0_0, ry0_0, rx1_0, ry1_0 = s["roi"]
            ox0, oy0 = float(rx0_0), float(ry0_0)
            sx_m = (rx1_0 - rx0_0) / float(m_rgb.shape[1] - 1)
            sy_m = (ry1_0 - ry0_0) / float(m_rgb.shape[0] - 1)

        predictor.reset_temporal_state()
        m_out = predictor.predict_instance(m_rgb, m_msk, camera_view="top")
        mp_norm = None
        valid = None
        h_m = None
        if m_out is not None:
            crop_o, res_o = m_out
            cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
            wp = res_o.work_part_probs.astype(np.float32)
            ch, cw = cy1 - cy0, cx1 - cx0
            if wp.shape[1:] != (ch, cw):
                wp = np.stack(
                    [
                        cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                        for c in range(5)
                    ],
                    axis=0,
                )
            rx0, ry0, rx1, ry1 = s["roi"]
            xs = (
                np.linspace(rx0, rx1, head.cfg.roi_size, dtype=np.float32) - ox0
            ) / max(1e-6, sx_m) - float(cx0)
            ys = (
                np.linspace(ry0, ry1, head.cfg.roi_size, dtype=np.float32) - oy0
            ) / max(1e-6, sy_m) - float(cy0)
            gx, gy = np.meshgrid(xs, ys)
            mp_roi = np.stack(
                [
                    cv2.remap(
                        wp[c],
                        gx,
                        gy,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0.0,
                    )
                    for c in range(5)
                ],
                axis=0,
            )
            mp_sum = np.sum(mp_roi, axis=0, keepdims=True)
            valid = (mp_sum[0] > 0.05) & fg_m
            if np.any(valid):
                mp_norm = np.zeros_like(mp_roi)
                mp_norm[:, valid] = mp_roi[:, valid] / np.maximum(
                    mp_sum[:, valid], 1e-6
                )
                fg_pm = np.clip(mp_norm[:, valid], 1e-6, 1.0)
                h_m = float(
                    np.mean(-np.sum(fg_pm * np.log(fg_pm), axis=0) / math.log(5.0))
                )
        items.append(
            {
                "p_c": p_c,
                "h_c": h_c,
                "mp_norm": mp_norm,
                "valid": valid,
                "h_m": h_m,
                "mk": mk,
                "fg_m": fg_m,
                "roi": s["roi"],
                "meta": s["meta"],
            }
        )
    return items


def run_morphnet_and_calibrated_hybrid(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 4: MorphNet-v3 Jacobian/Mode Audit + Synthetic-Val Calibrated Log-Opinion Pool ===",
        flush=True,
    )
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    dt_val = safe_torch_load(CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu")[
        "samples"
    ]

    # 4A. Exact unrotated forward-diff Jacobian + mode ablation across all 4 checkpoints
    morph_audit: Dict[str, Any] = {}
    ckpt_list = [
        ("morphnet_v3_svf_only", MORPH_BENCH_CKPTS / "morphnet_v3_svf_only.pt"),
        ("morphnet_v3_direct_only", MORPH_BENCH_CKPTS / "morphnet_v3_direct_only.pt"),
        ("morphnet_v3_atlas_dual_gated", MORPHNET_ZS_PT),
        ("morphnet_v3_dt_v4_dual_gated", CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt"),
    ]
    for name, cp in ckpt_list:
        if not cp.is_file():
            continue
        r_m = _eval_morphnet_with_exact_jacobian(
            cp,
            mars_eval,
            group_key="regime",
            kp_field="gt_keypoints",
            bl_field="body_len_px",
            mars_full_res=False,
        )
        r_m_hr = _eval_morphnet_with_exact_jacobian(
            cp,
            mars_eval,
            group_key="regime",
            kp_field="gt_keypoints",
            bl_field="body_len_px",
            mars_full_res=True,
        )
        r_t = _eval_morphnet_with_exact_jacobian(
            cp, tvm5k_eval, group_key="source_dataset"
        )
        r_tri = _eval_morphnet_with_exact_jacobian(cp, trimouse_eval, group_key="video")
        morph_audit[name] = {
            "mars_400_roi64": r_m,
            "mars_400_native_crop": r_m_hr,
            "tvm5k_13labs": r_t,
            "trimouse_3mice": r_tri,
        }
        print(
            f"  [MorphAudit] {name:30s} ({r_tri['head_mode']:11s}) | "
            f"MARS64={r_m['pck020']:.1f}% (Nat={r_m_hr['pck020']:.1f}%) | "
            f"TVM5K={r_t['pck020']:.1f}% | Tri={r_tri['pck020']:.1f}% | "
            f"fwdFold={r_tri['exact_fwd_diff_folding_pct']:.4f}% (minDetJ={r_tri['min_det_j_overall']:.3f}) | "
            f"gate={r_tri['mean_fg_fusion_gate']:.3f}",
            flush=True,
        )

    # 4B. Fit ZERO-REAL-LABEL entropy calibration strictly on synthetic dt_v4_val!
    head, _ = load_cutie_body_part_seg_checkpoint(
        CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    mn_dt = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )
    val_pairs = _extract_expert_probs_pair(head, mn_dt, dt_val, device=device)
    hc_val = np.array(
        [it["h_c"] for it in val_pairs if it["h_m"] is not None], dtype=np.float64
    )
    hm_val = np.array(
        [it["h_m"] for it in val_pairs if it["h_m"] is not None], dtype=np.float64
    )
    mu_c, sd_c = float(np.mean(hc_val)), max(1e-4, float(np.std(hc_val, ddof=1)))
    mu_m, sd_m = float(np.mean(hm_val)), max(1e-4, float(np.std(hm_val, ddof=1)))
    calib_info = {
        "calibration_split": "synthetic_dt_v4_val_0_real_labels",
        "n_val": int(hc_val.size),
        "cutie_val_mean_H": round(mu_c, 4),
        "cutie_val_sd_H": round(sd_c, 4),
        "morph_val_mean_H": round(mu_m, 4),
        "morph_val_sd_H": round(sd_m, 4),
    }
    print(
        f"  [Syn-Val Calibration] Cutie H={mu_c:.4f}±{sd_c:.4f} vs MorphNet H={mu_m:.4f}±{sd_m:.4f} (n={len(hc_val)})",
        flush=True,
    )

    hybrid_out: Dict[str, Any] = {"calibration": calib_info, "benchmarks": {}}
    beta_cal = 1.5
    for bk, ss, gk, kf, bf, cl_key in (
        ("mars_400", mars_eval, "regime", "gt_keypoints", "body_len_px", "filename"),
        (
            "tvm5k_13labs",
            tvm5k_eval,
            "source_dataset",
            "gt_kps",
            "body_len",
            "source_dataset",
        ),
        ("trimouse_3mice", trimouse_eval, "video", "gt_kps", "body_len", "video"),
    ):
        pairs = _extract_expert_probs_pair(head, mn_dt, ss, device=device)
        modes = (
            "cutie_only",
            "morph_only",
            "uncal_linear_blend",
            "uncal_min_entropy_router",
            "cal_min_entropy_router",
            "cal_polarity_gated_log_pool",
        )
        rows_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
        cl_ids: List[str] = []
        route_counts = {"uncal_morph": 0, "cal_morph": 0, "pol_disagree": 0}
        mean_hc = float(np.mean([it["h_c"] for it in pairs]))
        mean_hm = float(np.mean([it["h_m"] for it in pairs if it["h_m"] is not None]))

        for it in pairs:
            p_c = it["p_c"]
            h_c = it["h_c"]
            mp_norm = it["mp_norm"]
            valid = it["valid"]
            h_m = it["h_m"]
            mk = it["mk"]
            fg_m = it["fg_m"]
            x0, y0, x1, y1 = it["roi"]
            scale = (x1 - x0) / float(head.cfg.roi_size - 1)
            meta = it["meta"]
            cl_ids.append(str(meta.get(cl_key, "all")))

            def _make_p_from_5(
                p5: np.ndarray,
                _pc: np.ndarray = p_c,
                _fg: np.ndarray = fg_m,
                _valid: np.ndarray = valid,
            ) -> np.ndarray:
                out6 = np.zeros_like(_pc)
                out6[0, ~_fg] = 1.0
                out6[1:, _valid] = p5[:, _valid]
                miss = _fg & (~_valid)
                if np.any(miss):
                    out6[1:, miss] = _pc[1:, miss]
                return out6

            def _ent6(p6: np.ndarray, _fg: np.ndarray = fg_m) -> float:
                fp = np.clip(p6[1:, _fg], 1e-6, 1.0)
                fp = fp / np.maximum(fp.sum(axis=0, keepdims=True), 1e-6)
                return float(np.mean(-np.sum(fp * np.log(fp), axis=0) / math.log(5.0)))

            p_modes: Dict[str, Tuple[np.ndarray, float]] = {
                "cutie_only": (p_c, h_c),
            }
            if mp_norm is not None and valid is not None and h_m is not None:
                p_m_full = _make_p_from_5(mp_norm)
                p_modes["morph_only"] = (p_m_full, h_m)

                # Uncalibrated linear blend (baseline)
                wc0 = math.exp(-6.0 * h_c)
                wm0 = math.exp(-6.0 * h_m)
                a0 = wc0 / max(1e-9, wc0 + wm0)
                pb0 = p_c.copy()
                pb0[1:, valid] = a0 * p_c[1:, valid] + (1.0 - a0) * mp_norm[:, valid]
                pb0[1:, valid] /= np.maximum(
                    pb0[1:, valid].sum(axis=0, keepdims=True), 1e-6
                )
                p_modes["uncal_linear_blend"] = (pb0, _ent6(pb0))

                # Uncalibrated min-entropy router (baseline)
                if h_m < h_c:
                    route_counts["uncal_morph"] += 1
                    p_modes["uncal_min_entropy_router"] = (p_m_full, h_m)
                else:
                    p_modes["uncal_min_entropy_router"] = (p_c, h_c)

                # Synthetic-val calibrated z-scores
                zc = (h_c - mu_c) / sd_c
                zm = (h_m - mu_m) / sd_m
                if zm < zc:
                    route_counts["cal_morph"] += 1
                    p_cal_r = (p_m_full, zm)
                else:
                    p_cal_r = (p_c, zc)
                p_modes["cal_min_entropy_router"] = p_cal_r

                # Synthetic-val calibrated polarity-gated true logarithmic opinion pool
                uc = _polarity_unit_vec(p_c[1:], fg_m)
                um = _polarity_unit_vec(mp_norm, fg_m)
                agree = (
                    True
                    if (uc is None or um is None)
                    else bool(float(np.dot(uc, um)) > 0.0)
                )
                if not agree:
                    route_counts["pol_disagree"] += 1
                    # Never average opposite-polarity blobs; route to lower calibrated z-entropy
                    # Commensurable QC score: H(P_pool; M) + I[disagree] in [0, 2]
                    p_modes["cal_polarity_gated_log_pool"] = (
                        p_cal_r[0],
                        _ent6(p_cal_r[0]) + 1.0,
                    )
                else:
                    wc = math.exp(-beta_cal * max(-4.0, min(4.0, zc)))
                    wm = math.exp(-beta_cal * max(-4.0, min(4.0, zm)))
                    ac = wc / max(1e-9, wc + wm)
                    log_p = ac * np.log(np.clip(p_c[1:, valid], 1e-6, 1.0)) + (
                        1.0 - ac
                    ) * np.log(np.clip(mp_norm[:, valid], 1e-6, 1.0))
                    log_p = log_p - np.max(log_p, axis=0, keepdims=True)
                    ep = np.exp(log_p)
                    ep = ep / np.maximum(ep.sum(axis=0, keepdims=True), 1e-6)
                    p_log = p_c.copy()
                    p_log[1:, valid] = ep
                    p_modes["cal_polarity_gated_log_pool"] = (p_log, _ent6(p_log))
            else:
                for m_k in modes[1:]:
                    p_modes[m_k] = (p_c, h_c)

            for m_k in modes:
                pr_cur, u_cur = p_modes[m_k]
                pm = {
                    "head": pr_cur[1] + pr_cur[2] + pr_cur[3],
                    "snout": pr_cur[2],
                    "ear": pr_cur[3],
                    "torso": pr_cur[4],
                    "tail": pr_cur[5],
                }
                kps_r, _ = extract_pose_from_part_masks(
                    pm,
                    instance_mask=mk,
                    config=BodyPartPoseConfig(
                        chirality="anatomical", min_part_area_px=2
                    ),
                )
                pred_d = {
                    k: (x0 + float(kps_r[k].x) * scale, y0 + float(kps_r[k].y) * scale)
                    for k in KP_NAMES
                }
                sc = _score_visible_keypoints(pred_d, meta[kf], float(meta[bf]))
                sc["unc"] = float(u_cur)
                rows_by_mode[m_k].append(sc)

        b_res: Dict[str, Any] = {
            "mean_H_cutie": round(mean_hc, 4),
            "mean_H_morph": round(mean_hm, 4),
            "uncal_routed_to_morph_frac": round(
                route_counts["uncal_morph"] / max(1, len(pairs)), 4
            ),
            "cal_routed_to_morph_frac": round(
                route_counts["cal_morph"] / max(1, len(pairs)), 4
            ),
            "polarity_disagree_frac": round(
                route_counts["pol_disagree"] / max(1, len(pairs)), 4
            ),
            "modes": {},
        }
        raw_pck: Dict[str, List[float]] = {}
        for m_k in modes:
            rs = rows_by_mode[m_k]
            pcks = [r["pck020"] for r in rs]
            uncs = [r["unc"] for r in rs]
            raw_pck[m_k] = pcks
            mo, lo, hi = cluster_block_bootstrap_ci(pcks, cl_ids)
            au = compute_failure_detection_auroc(uncs, pcks)
            k80 = max(1, int(round(0.80 * len(rs))))
            pck80 = float(np.mean(np.asarray(pcks)[np.argsort(uncs)[:k80]]))
            b_res["modes"][m_k] = {
                "pck020": round(mo * 100.0, 2),
                "ci95_cluster": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
                "polarity": round(float(np.mean([r["pol"] for r in rs])) * 100.0, 2),
                "swap": round(float(np.mean([r["swap"] for r in rs])) * 100.0, 2),
                "auroc": round(float(au) if au is not None else 0.5, 4),
                "pck020_at_80cov": round(pck80 * 100.0, 2),
            }
        # Cluster-level comparisons of cal_polarity_gated_log_pool vs both single experts
        b_res["cluster_tests"] = {
            "cal_log_pool_vs_cutie": cluster_paired_wilcoxon(
                raw_pck["cal_polarity_gated_log_pool"], raw_pck["cutie_only"], cl_ids
            ),
            "cal_log_pool_vs_morph": cluster_paired_wilcoxon(
                raw_pck["cal_polarity_gated_log_pool"], raw_pck["morph_only"], cl_ids
            ),
            "cal_router_vs_cutie": cluster_paired_wilcoxon(
                raw_pck["cal_min_entropy_router"], raw_pck["cutie_only"], cl_ids
            ),
            "cal_router_vs_morph": cluster_paired_wilcoxon(
                raw_pck["cal_min_entropy_router"], raw_pck["morph_only"], cl_ids
            ),
        }
        hybrid_out["benchmarks"][bk] = b_res
        print(
            f"  [CalHybrid {bk:14s}] Cutie={b_res['modes']['cutie_only']['pck020']:.1f}% | "
            f"Morph={b_res['modes']['morph_only']['pck020']:.1f}% | "
            f"UncalLin={b_res['modes']['uncal_linear_blend']['pck020']:.1f}% | "
            f"UncalRt={b_res['modes']['uncal_min_entropy_router']['pck020']:.1f}% (m%={b_res['uncal_routed_to_morph_frac'] * 100:.0f}%) | "
            f"CalRt={b_res['modes']['cal_min_entropy_router']['pck020']:.1f}% (m%={b_res['cal_routed_to_morph_frac'] * 100:.0f}%) | "
            f"CalLogPool={b_res['modes']['cal_polarity_gated_log_pool']['pck020']:.1f}% (AUROC={b_res['modes']['cal_polarity_gated_log_pool']['auroc']:.3f})",
            flush=True,
        )

    return {"morphnet_audit": morph_audit, "calibrated_hybrid": hybrid_out}


# ─────────────────────────────────────────────────────────────────────────────
# Part 5: True End-to-End 3-Seed E1 + E1b, ddof=1, Cluster Stats, Component Ablations
# ─────────────────────────────────────────────────────────────────────────────


def _train_cutie_v2_custom(
    train_samples: Sequence[Mapping[str, Any]],
    val_samples: Sequence[Mapping[str, Any]],
    *,
    init_state_dict: Optional[Mapping[str, torch.Tensor]] = None,
    epochs: int = 28,
    batch_size: int = 48,
    lr: float = 2.4e-3,
    anchor_lambda: float = 0.0,
    seed: int = 42,
    device: str = "cpu",
    tail_drop_p: float = 0.50,
    extra_jpeg_p: float = 0.0,
) -> CutieBodyPartSegHead:
    """Train Cutie-BPS v2 with configurable tail_drop_p (single-scale vs dual-scale ablation)."""
    set_seed(seed)
    cfg = CutieBodyPartSegConfig(
        roi_size=64, feat_size=32, use_fg_norm_rgb=True, use_mask_geometry=True
    )
    head = CutieBodyPartSegHead(cfg).to(device)
    anchor_params: Dict[str, torch.Tensor] = {}
    if init_state_dict is not None:
        head.load_state_dict(
            {
                k: (v.float() if v.is_floating_point() else v).to(device)
                for k, v in init_state_dict.items()
            },
            strict=True,
        )
        if anchor_lambda > 0.0:
            anchor_params = {
                k: p.detach().clone()
                for k, p in head.named_parameters()
                if p.requires_grad
            }

    from annolid.segmentation.cutie_vos.model.cutie_body_part_seg import (
        compute_body_part_seg_loss,
    )

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    p4_tr = torch.stack([s["p4"].float() for s in train_samples], dim=0)
    p8_tr = torch.stack([s["p8"].float() for s in train_samples], dim=0)
    mk_tr = torch.stack([s["mask"].float() for s in train_samples], dim=0)
    im_tr = torch.stack([s["img"].float() for s in train_samples], dim=0)
    sm_tr = torch.stack([s["sem"].long() for s in train_samples], dim=0)
    has_tl_tr = torch.tensor(
        [bool("tailless_view" in s) for s in train_samples], dtype=torch.bool
    )
    if bool(has_tl_tr.any().item()) and tail_drop_p > 0.0:
        p4_tl_tr = torch.stack(
            [
                (s["tailless_view"]["p4"] if "tailless_view" in s else s["p4"]).float()
                for s in train_samples
            ],
            dim=0,
        )
        p8_tl_tr = torch.stack(
            [
                (s["tailless_view"]["p8"] if "tailless_view" in s else s["p8"]).float()
                for s in train_samples
            ],
            dim=0,
        )
        mk_tl_tr = torch.stack(
            [
                (
                    s["tailless_view"]["mask"] if "tailless_view" in s else s["mask"]
                ).float()
                for s in train_samples
            ],
            dim=0,
        )
        im_tl_tr = torch.stack(
            [
                (
                    s["tailless_view"]["img"] if "tailless_view" in s else s["img"]
                ).float()
                for s in train_samples
            ],
            dim=0,
        )
        sm_tl_tr = torch.stack(
            [
                (s["tailless_view"]["sem"] if "tailless_view" in s else s["sem"]).long()
                for s in train_samples
            ],
            dim=0,
        )
    else:
        p4_tl_tr = p8_tl_tr = mk_tl_tr = im_tl_tr = sm_tl_tr = None

    p4_va = torch.stack([s["p4"].float() for s in val_samples], dim=0)
    p8_va = torch.stack([s["p8"].float() for s in val_samples], dim=0)
    mk_va = torch.stack([s["mask"].float() for s in val_samples], dim=0)
    im_va = torch.stack([s["img"].float() for s in val_samples], dim=0)
    sm_va = torch.stack([s["sem"].long() for s in val_samples], dim=0)

    n_tr = p4_tr.shape[0]
    best_dice = -1.0
    best_sd: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            bp4, bp8, bmk, bim, bpr, bsm = _augment_cutie_batch(
                p4_tr[idx],
                p8_tr[idx],
                mk_tr[idx],
                im_tr[idx],
                sm_tr[idx],
                has_tl=has_tl_tr[idx] if tail_drop_p > 0.0 else None,
                p4_tl=p4_tl_tr[idx] if p4_tl_tr is not None else None,
                p8_tl=p8_tl_tr[idx] if p8_tl_tr is not None else None,
                msk_tl=mk_tl_tr[idx] if mk_tl_tr is not None else None,
                img_tl=im_tl_tr[idx] if im_tl_tr is not None else None,
                sem_tl=sm_tl_tr[idx] if sm_tl_tr is not None else None,
                tail_drop_p=tail_drop_p,
            )
            if extra_jpeg_p > 0.0:
                # Apply online JPEG compression artifact simulation to ROI images
                for bi in range(bim.shape[0]):
                    if np.random.random() < extra_jpeg_p:
                        u8 = np.clip(
                            bim[bi].permute(1, 2, 0).numpy() * 255.0, 0, 255
                        ).astype(np.uint8)
                        q = int(np.random.randint(25, 55))
                        ok, enc = cv2.imencode(
                            ".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), q]
                        )
                        if ok:
                            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                            if dec is not None:
                                bim[bi] = (
                                    torch.from_numpy(dec)
                                    .permute(2, 0, 1)
                                    .float()
                                    .div(255.0)
                                )
            opt.zero_grad(set_to_none=True)
            logits = head(
                bp4.to(device),
                bp8.to(device),
                bmk.to(device),
                bim.to(device),
                bpr.to(device),
            )
            loss, _ = compute_body_part_seg_loss(
                logits, bsm.to(device), use_boundary_tversky=True
            )
            if anchor_lambda > 0.0 and anchor_params:
                reg = logits.new_tensor(0.0)
                for pname, p in head.named_parameters():
                    if pname in anchor_params:
                        reg = reg + ((p - anchor_params[pname]) ** 2).mean()
                loss = loss + float(anchor_lambda) * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
            head.eval()
            val_dices = []
            with torch.inference_mode():
                for vs in range(0, p4_va.shape[0], 64):
                    ve = min(p4_va.shape[0], vs + 64)
                    vl = head(
                        p4_va[vs:ve].to(device),
                        p8_va[vs:ve].to(device),
                        mk_va[vs:ve].to(device),
                        im_va[vs:ve].to(device),
                        None,
                    )
                    _, vm = compute_body_part_seg_loss(
                        vl, sm_va[vs:ve].to(device), use_boundary_tversky=True
                    )
                    val_dices.append(float(vm["fg_dice"]))
            mean_vd = float(np.mean(val_dices)) if val_dices else 0.0
            if mean_vd > best_dice:
                best_dice = mean_vd
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }

    head = head.to("cpu")
    if best_sd is not None:
        head.load_state_dict(best_sd)
    head.eval()
    return head


def _summarize_3seed_tier(
    seed_runs: Sequence[Mapping[str, Any]],
    mars_clusters: Sequence[str],
    tvm_clusters: Sequence[str],
    tri_clusters: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_seeds": len(seed_runs),
        "seeds": [int(r["seed"]) for r in seed_runs],
    }
    for bk, cl in (
        ("mars_400", mars_clusters),
        ("tvm5k_13labs", tvm_clusters),
        ("trimouse_3mice", tri_clusters),
    ):
        # Cluster block-bootstrap 95% CI on seed-0 (and seed-averaged per-instance scores)
        avg_inst = np.mean([r[bk]["_raw_pck020"] for r in seed_runs], axis=0)
        m_o, lo_o, hi_o = cluster_block_bootstrap_ci(avg_inst, cl)
        entry: Dict[str, Any] = {
            "pck020": _mean_sd_ddof1([r[bk]["pck020"] for r in seed_runs], 2),
            "pck020_ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
            "polarity": _mean_sd_ddof1([r[bk]["polarity"] for r in seed_runs], 2),
            "swap": _mean_sd_ddof1([r[bk]["swap"] for r in seed_runs], 2),
            "p50_norm": _mean_sd_ddof1([r[bk]["p50_norm"] for r in seed_runs], 4),
            "auroc": _mean_sd_ddof1([r[bk]["auroc"] for r in seed_runs], 4),
            "pck020_at_80cov": _mean_sd_ddof1(
                [r[bk]["pck020_at_80cov"] for r in seed_runs], 2
            ),
            "per_seed_by_group": [r[bk]["by_group"] for r in seed_runs],
        }
        if bk == "mars_400":
            entry["by_strain_mean_sd"] = {
                st: _mean_sd_ddof1([r[bk]["by_strain"][st] for r in seed_runs], 2)
                for st in ("black_c57", "white_balbc")
            }
        if bk == "trimouse_3mice":
            # 7 untouched videos (excluding videocompressed0)
            unt_vals = []
            for r in seed_runs:
                vs = [
                    v["pck020"]
                    for k, v in r[bk]["by_group"].items()
                    if k != "videocompressed0"
                ]
                unt_vals.append(float(np.mean(vs)))
            entry["untouched_7vid_macro_pck020"] = _mean_sd_ddof1(unt_vals, 2)
        out[bk] = entry
    for dk in ("threejs_9scen", "dt_v4_val"):
        if dk in seed_runs[0]:
            out[dk] = {
                "sem5_miou": _mean_sd_ddof1([r[dk]["sem5_miou"] for r in seed_runs], 4),
                "ood_macro_miou": _mean_sd_ddof1(
                    [r[dk]["ood_macro_miou"] for r in seed_runs], 4
                ),
            }
    return out


def run_e1b_3seed_and_cluster_stats(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 5: True End-to-End 3-Seed E1+E1b, ddof=1, Cluster Stats & Controls ===",
        flush=True,
    )
    sim_v3 = safe_torch_load(MARS_STUDY_DIR / "cache_sim_v3.pt", map_location="cpu")
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    mars_unlab = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_unlabeled_distill.pt", map_location="cpu"
    )["samples"]
    threejs_9 = safe_torch_load(
        MARS_STUDY_DIR / "cache_threejs_9scen.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    dt_core = safe_torch_load(CACHE_ROOT / "cache_dt_v4_core.pt", map_location="cpu")[
        "samples"
    ]
    dt_val = safe_torch_load(CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu")[
        "samples"
    ]
    dt_adts = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_adts_mars.pt", map_location="cpu"
    )["samples"]
    dt_multi = safe_torch_load(
        CACHE_ROOT / "cache_dt_v4_multilab.pt", map_location="cpu"
    )["samples"]

    mars_cl = [str(s["meta"]["filename"]) for s in mars_eval]
    tvm_cl = [str(s["meta"]["source_dataset"]) for s in tvm5k_eval]
    tri_cl = [str(s["meta"]["video"]) for s in trimouse_eval]

    dt_val_tl = [
        {**s["tailless_view"], "meta": s.get("meta", {})}
        for s in dt_val
        if "tailless_view" in s
    ]
    val_pool = list(sim_v3["val"]) + list(dt_val) + dt_val_tl
    # Balanced 50/50 validation pool (96 Sim v3 + 96 DT-v4) to test validation bias
    bal_val_pool = list(sim_v3["val"]) + _stratified_iso_sample(
        list(dt_val) + dt_val_tl, len(sim_v3["val"]), seed=42
    )

    budget = 450
    seeds = [42, 123, 777]
    pools = {
        "sim_v3": _stratified_iso_sample(sim_v3["train"], budget, seed=42),
        "dt_v4_core": _stratified_iso_sample(dt_core, budget, seed=42),
        "dt_v4_adts_mars": _stratified_iso_sample(dt_adts, budget, seed=42),
        "dt_v4_multilab": _stratified_iso_sample(dt_multi, budget, seed=42),
        "dt_v4_all_iso": _stratified_iso_sample(
            _stratified_iso_sample(dt_core, budget // 3, seed=42)
            + _stratified_iso_sample(dt_adts, budget // 3, seed=43)
            + _stratified_iso_sample(dt_multi, budget - 2 * (budget // 3), seed=44),
            budget,
            seed=45,
        ),
        "dt_v4_full": list(dt_core) + list(dt_adts) + list(dt_multi),
    }

    def _eval_one(hd: CutieBodyPartSegHead) -> Dict[str, Any]:
        return {
            "mars_400": eval_cutie_head_on_pose_cache(
                hd,
                mars_eval,
                group_key="regime",
                strain_key="mouse_strain",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                device=device,
            ),
            "tvm5k_13labs": eval_cutie_head_on_pose_cache(
                hd, tvm5k_eval, group_key="source_dataset", device=device
            ),
            "trimouse_3mice": eval_cutie_head_on_pose_cache(
                hd, trimouse_eval, group_key="video", device=device
            ),
            "threejs_9scen": eval_cutie_head_on_dense(hd, threejs_9, device=device),
            "dt_v4_val": eval_cutie_head_on_dense(hd, dt_val, device=device),
        }

    e1_heads_by_seed: Dict[str, Dict[int, CutieBodyPartSegHead]] = {}
    s42_raw: Dict[str, Dict[str, np.ndarray]] = {}
    s42_summaries: Dict[str, Any] = {}

    # 1. Instant cluster-level inference & block-bootstrap CIs across ALL 10 saved s42 checkpoints!
    all_saved_names = (
        "sim_v3",
        "dt_v4_core",
        "dt_v4_adts_mars",
        "dt_v4_multilab",
        "dt_v4_all_iso",
        "dt_v4_full",
        "sim_v3_distill0",
        "dt_v4_adts_mars_distill0",
        "dt_v4_all_iso_distill0",
        "dt_v4_full_distill0",
    )
    for tname in all_saved_names:
        hd, _ = load_cutie_body_part_seg_checkpoint(
            CKPT_ROOT / f"cutie_v2_{tname}_s42.pt", device="cpu"
        )
        hd = hd.float().eval()
        e1_heads_by_seed.setdefault(tname, {})[42] = hd
        ev = _eval_one(hd)
        ev["seed"] = 42
        s42_raw[tname] = {
            bk: np.asarray(ev[bk]["_raw_pck020"], dtype=np.float64)
            for bk in ("mars_400", "tvm5k_13labs", "trimouse_3mice")
        }
        # Store cluster block-bootstrap 95% CIs + untouched 7-video TriMouse
        entry: Dict[str, Any] = {}
        for bk, cl in (
            ("mars_400", mars_cl),
            ("tvm5k_13labs", tvm_cl),
            ("trimouse_3mice", tri_cl),
        ):
            m_o, lo_o, hi_o = cluster_block_bootstrap_ci(ev[bk]["_raw_pck020"], cl)
            entry[bk] = {
                "pck020": round(m_o * 100.0, 2),
                "ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
                "polarity": ev[bk]["polarity"],
                "swap": ev[bk]["swap"],
                "by_group": ev[bk]["by_group"],
            }
            if bk == "mars_400":
                entry[bk]["by_strain"] = ev[bk].get("by_strain")
            if bk == "trimouse_3mice":
                unt = [
                    v["pck020"]
                    for k, v in ev[bk]["by_group"].items()
                    if k != "videocompressed0"
                ]
                entry[bk]["untouched_7vid_macro_pck020"] = round(float(np.mean(unt)), 2)
        s42_summaries[tname] = entry
        print(
            f"  [Saved s42 {tname:24s}] MARS={entry['mars_400']['pck020']:.1f}% {entry['mars_400']['ci95_cluster']} | "
            f"TVM5K={entry['tvm5k_13labs']['pck020']:.1f}% | Tri={entry['trimouse_3mice']['pck020']:.1f}% "
            f"(7unt={entry['trimouse_3mice']['untouched_7vid_macro_pck020']:.1f}%)",
            flush=True,
        )

    # 2. Exact unbiased ddof=1 conversion from existing 3-seed E1 JSON (sqrt(3/2))
    orig_json = json.loads(
        (
            REPO_ROOT
            / "paper"
            / "parts_before_points"
            / "digital_twin_v4_benchmark_results.json"
        ).read_text(encoding="utf-8")
    )
    e1_ddof1_converted: Dict[str, Any] = {}
    c_fac = math.sqrt(3.0 / 2.0)
    for tname, td in orig_json["experiment_1_fidelity_ladder"].items():
        e1_ddof1_converted[tname] = {}
        for bk in ("mars_400", "tvm5k_13labs", "trimouse_3mice"):
            e1_ddof1_converted[tname][bk] = {
                "pck020_mean": td[bk]["pck020"]["mean"],
                "pck020_sd_ddof1": round(float(td[bk]["pck020"]["sd"]) * c_fac, 2),
                "polarity_mean": td[bk]["polarity"]["mean"],
                "polarity_sd_ddof1": round(float(td[bk]["polarity"]["sd"]) * c_fac, 2),
            }
        for dk in ("threejs_9scen", "dt_v4_val"):
            e1_ddof1_converted[tname][dk] = {
                "sem5_miou_mean": td[dk]["sem5_miou"]["mean"],
                "sem5_miou_sd_ddof1": round(
                    float(td[dk]["sem5_miou"]["sd"]) * c_fac, 4
                ),
                "ood_macro_miou_mean": td[dk]["ood_macro_miou"]["mean"],
                "ood_macro_miou_sd_ddof1": round(
                    float(td[dk]["ood_macro_miou"]["sd"]) * c_fac, 4
                ),
            }

    # 3. True independent end-to-end 3-seed E1 -> E1b (s42->s42, s123->s123, s777->s777) for sim_v3 & dt_v4_full
    remed_ckpt_dir = CKPT_ROOT / "remediation_v2"
    remed_ckpt_dir.mkdir(parents=True, exist_ok=True)
    e1b_true3s: Dict[str, Any] = {}
    for base_name in ("sim_v3", "dt_v4_full"):
        replay_sub = _stratified_iso_sample(pools[base_name], 300, seed=99)
        comb_pool = list(mars_unlab) + replay_sub
        runs_e1b = []
        for sd in seeds:
            ck_p = remed_ckpt_dir / f"e1b_true3s_{base_name}_s{sd}.pt"
            if sd == 42:
                hd_e1b = e1_heads_by_seed[f"{base_name}_distill0"][42]
            elif ck_p.is_file():
                hd_e1b, _ = load_cutie_body_part_seg_checkpoint(ck_p, device="cpu")
                hd_e1b = hd_e1b.float().eval()
            else:
                hd_e1, _ = train_cutie_v2_head(
                    pools[base_name],
                    val_pool,
                    epochs=28,
                    batch_size=48,
                    lr=2.4e-3,
                    seed=sd,
                    device=device,
                )
                init_sd = {
                    k: v.detach().cpu().clone() for k, v in hd_e1.state_dict().items()
                }
                hd_e1b, _ = train_cutie_v2_head(
                    comb_pool,
                    val_pool,
                    init_state_dict=init_sd,
                    epochs=20,
                    batch_size=48,
                    lr=1.2e-3,
                    anchor_lambda=5e-4,
                    seed=sd,
                    device=device,
                )
                save_cutie_body_part_seg_checkpoint(hd_e1b, ck_p)
            ev = _eval_one(hd_e1b)
            ev["seed"] = sd
            runs_e1b.append(ev)
        dkey = f"{base_name}_distill0"
        e1b_true3s[dkey] = _summarize_3seed_tier(runs_e1b, mars_cl, tvm_cl, tri_cl)
        print(
            f"  [E1b True3S {dkey:24s}] MARS={e1b_true3s[dkey]['mars_400']['pck020']['mean']:.2f}±{e1b_true3s[dkey]['mars_400']['pck020']['sd']:.2f}% | "
            f"TVM5K={e1b_true3s[dkey]['tvm5k_13labs']['pck020']['mean']:.2f}±{e1b_true3s[dkey]['tvm5k_13labs']['pck020']['sd']:.2f}% | "
            f"Tri={e1b_true3s[dkey]['trimouse_3mice']['pck020']['mean']:.2f}±{e1b_true3s[dkey]['trimouse_3mice']['pck020']['sd']:.2f}%",
            flush=True,
        )

    # 4. Component controls: single-scale p_tailless=0 (3 seeds!), extra JPEG, balanced 50/50 val split
    controls_out: Dict[str, Any] = {}
    for cname, pool, vp, tdp, jpgp, c_seeds in (
        (
            "dt_v4_core_single_scale_p0",
            pools["dt_v4_core"],
            val_pool,
            0.0,
            0.0,
            [42, 123, 777],
        ),
        ("dt_v4_core_extra_jpeg", pools["dt_v4_core"], val_pool, 0.50, 0.50, [42]),
        ("sim_v3_balanced_val", pools["sim_v3"], bal_val_pool, 0.50, 0.0, [42]),
        ("dt_v4_core_balanced_val", pools["dt_v4_core"], bal_val_pool, 0.50, 0.0, [42]),
    ):
        runs = []
        for sd in c_seeds:
            ck_p = remed_ckpt_dir / f"ctrl_{cname}_s{sd}.pt"
            if ck_p.is_file():
                hd, _ = load_cutie_body_part_seg_checkpoint(ck_p, device="cpu")
                hd = hd.float().eval()
            else:
                hd = _train_cutie_v2_custom(
                    pool,
                    vp,
                    epochs=28,
                    batch_size=48,
                    lr=2.4e-3,
                    seed=sd,
                    device=device,
                    tail_drop_p=tdp,
                    extra_jpeg_p=jpgp,
                )
                save_cutie_body_part_seg_checkpoint(hd, ck_p)
            ev = _eval_one(hd)
            ev["seed"] = sd
            runs.append(ev)
        controls_out[cname] = _summarize_3seed_tier(runs, mars_cl, tvm_cl, tri_cl)
        print(
            f"  [Control {cname:28s}] MARS={controls_out[cname]['mars_400']['pck020']['mean']:.2f}±{controls_out[cname]['mars_400']['pck020']['sd']:.2f}% | "
            f"TVM5K={controls_out[cname]['tvm5k_13labs']['pck020']['mean']:.2f}±{controls_out[cname]['tvm5k_13labs']['pck020']['sd']:.2f}% | "
            f"Tri={controls_out[cname]['trimouse_3mice']['pck020']['mean']:.2f}±{controls_out[cname]['trimouse_3mice']['pck020']['sd']:.2f}%",
            flush=True,
        )

    # 5. Cluster-level paired Wilcoxon tests on saved s42 models (Holm-Bonferroni per benchmark)
    cluster_tests: Dict[str, Any] = {}
    comps = [
        ("dt_v4_core", "sim_v3"),
        ("dt_v4_adts_mars", "sim_v3"),
        ("dt_v4_all_iso", "sim_v3"),
        ("dt_v4_full", "sim_v3"),
        ("dt_v4_all_iso_distill0", "sim_v3_distill0"),
        ("dt_v4_full_distill0", "sim_v3_distill0"),
        ("dt_v4_full_distill0", "sim_v3"),
    ]
    for bk, cl, excl in (
        ("mars_400", mars_cl, None),
        ("tvm5k_13labs", tvm_cl, None),
        ("trimouse_3mice", tri_cl, None),
        ("trimouse_7untouched", tri_cl, ["videocompressed0"]),
    ):
        src_bk = "trimouse_3mice" if bk == "trimouse_7untouched" else bk
        raw_ps = []
        entries = []
        for a, b in comps:
            res = cluster_paired_wilcoxon(
                s42_raw[a][src_bk], s42_raw[b][src_bk], cl, exclude_clusters=excl
            )
            res["comparison"] = f"{a}_vs_{b}"
            raw_ps.append(res["p_wilcoxon_cluster"])
            entries.append(res)
        for e, ph in zip(entries, _holm_bonferroni(raw_ps)):
            e["p_wilcoxon_cluster_holm"] = ph
        cluster_tests[bk] = entries

    # Table 1 Holm-Bonferroni adjustment loaded directly from verified mouse083 JSON
    t1_json = json.loads(
        (
            REPO_ROOT
            / "paper"
            / "parts_before_points"
            / "paper_stats_and_kinematics.json"
        ).read_text(encoding="utf-8")
    )
    t1_raw_p = {
        k: float(v["p_value"]) for k, v in t1_json["wilcoxon_signed_rank_200f"].items()
    }
    t1_keys = list(t1_raw_p.keys())
    t1_holm = {
        k: {"raw_p": t1_raw_p[k], "holm_p": ph}
        for k, ph in zip(t1_keys, _holm_bonferroni([t1_raw_p[k] for k in t1_keys]))
    }

    return {
        "saved_s42_cluster_summaries": s42_summaries,
        "e1_3seed_ddof1_converted": e1_ddof1_converted,
        "e1b_true_end2end_3seed_ddof1": e1b_true3s,
        "component_controls": controls_out,
        "cluster_level_wilcoxon": cluster_tests,
        "table1_holm_bonferroni": t1_holm,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Part 6: De-Confounded Sturman OFT (Uniform fp32 + Sil+DLC + Temporal DLC + 8-vid p)
# ─────────────────────────────────────────────────────────────────────────────


def _load_sturman_full_dlc() -> Dict[str, Dict[str, np.ndarray]]:
    eth_csv = STURMAN_ROOT / "AllLabDataOFT_final.csv"
    dlc_by_vid: Dict[str, str] = {}
    with eth_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            vid_id = str(row.get("ID", "")).strip()
            if row.get("DLCFile"):
                dlc_by_vid[vid_id] = str(row["DLCFile"]).strip()
    out_all: Dict[str, Dict[str, np.ndarray]] = {}
    for vid_id, fn in dlc_by_vid.items():
        p = STURMAN_ROOT / "dlc_csvs" / fn
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) < 4:
            continue
        bps = rows[1][1:]
        crds = rows[2][1:]
        idx_map = {
            (bp.strip(), crd.strip()): ci
            for ci, (bp, crd) in enumerate(zip(bps, crds), start=1)
        }
        n_cols = len(bps)
        parsed = []
        for r in rows[3:]:
            if len(r) < n_cols + 1:
                continue
            vals = []
            for cell in r[1 : n_cols + 1]:
                try:
                    vals.append(float(cell))
                except ValueError:
                    vals.append(float("nan"))
            parsed.append(vals)
        data = np.asarray(parsed, dtype=np.float32)
        d_vid: Dict[str, np.ndarray] = {}
        for bp in (
            "nose",
            "headcentre",
            "neck",
            "earl",
            "earr",
            "bodycentre",
            "hipl",
            "hipr",
            "tailbase",
            "tailcentre",
            "tailtip",
            "tl",
            "tr",
            "bl",
            "br",
        ):
            ix, iy, il = (
                idx_map.get((bp, "x")),
                idx_map.get((bp, "y")),
                idx_map.get((bp, "likelihood")),
            )
            if ix is not None and iy is not None and il is not None:
                d_vid[bp] = np.stack(
                    [data[:, ix - 1], data[:, iy - 1], data[:, il - 1]], axis=-1
                )
        out_all[vid_id] = d_vid
    return out_all


def _extract_temporal_dlc_kinematics(
    dlc_vid: Mapping[str, np.ndarray], fidx: int, corners: Mapping[str, Sequence[float]]
) -> List[float]:
    """Compute Sturman et al. (2020) continuous-window (+/-12f = +/-0.48s) DLC temporal kinematics."""
    t_len = int(dlc_vid["bodycentre"].shape[0])
    w12_0, w12_1 = max(0, fidx - 12), min(t_len, fidx + 13)
    w5_0, w5_1 = max(0, fidx - 5), min(t_len, fidx + 6)

    def _xy(bp: str, s0: int, s1: int) -> np.ndarray:
        return dlc_vid[bp][s0:s1, :2].astype(np.float64)

    bc12 = _xy("bodycentre", w12_0, w12_1)
    ns12 = _xy("nose", w12_0, w12_1)
    hc12 = _xy("headcentre", w12_0, w12_1)
    nk12 = _xy("neck", w12_0, w12_1)
    tb12 = _xy("tailbase", w12_0, w12_1)
    el12 = _xy("earl", w12_0, w12_1)
    er12 = _xy("earr", w12_0, w12_1)

    def _speed_stats(pts: np.ndarray) -> Tuple[float, float, float]:
        if pts.shape[0] < 2:
            return 0.0, 0.0, 0.0
        d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        d = d[np.isfinite(d)]
        if d.size == 0:
            return 0.0, 0.0, 0.0
        return float(np.mean(d)), float(np.std(d)), float(np.max(d))

    bc_sp_m, bc_sp_s, bc_sp_max = _speed_stats(bc12)
    ns_sp_m, ns_sp_s, _ = _speed_stats(ns12)
    hc_sp_m, _, _ = _speed_stats(hc12)
    tb_sp_m, _, _ = _speed_stats(tb12)

    # Net displacement over +/-12 and +/-5 frames
    bc_disp12 = (
        float(np.hypot(bc12[-1, 0] - bc12[0, 0], bc12[-1, 1] - bc12[0, 1]))
        if bc12.shape[0] >= 2
        else 0.0
    )
    bc5 = _xy("bodycentre", w5_0, w5_1)
    bc_disp5 = (
        float(np.hypot(bc5[-1, 0] - bc5[0, 0], bc5[-1, 1] - bc5[0, 1]))
        if bc5.shape[0] >= 2
        else 0.0
    )
    ns_disp12 = (
        float(np.hypot(ns12[-1, 0] - ns12[0, 0], ns12[-1, 1] - ns12[0, 1]))
        if ns12.shape[0] >= 2
        else 0.0
    )

    # Rolling posture length & angular head velocity
    bl12 = np.hypot(ns12[:, 0] - tb12[:, 0], ns12[:, 1] - tb12[:, 1])
    hl12 = np.hypot(ns12[:, 0] - nk12[:, 0], ns12[:, 1] - nk12[:, 1])
    es12 = np.hypot(el12[:, 0] - er12[:, 0], el12[:, 1] - er12[:, 1])
    ang = np.arctan2(ns12[:, 1] - nk12[:, 1], ns12[:, 0] - nk12[:, 0])
    dang = np.abs(np.arctan2(np.sin(np.diff(ang)), np.cos(np.diff(ang))))
    ang_vel_m = float(np.nanmean(dang)) if dang.size else 0.0
    ang_vel_s = float(np.nanstd(dang)) if dang.size else 0.0

    # Body-length & nose-wall temporal slopes (rearing compresses bl & moves nose toward wall)
    bl_delta = float(bl12[-1] - bl12[0]) if bl12.size >= 2 else 0.0
    if all(c in corners for c in ("tl", "tr", "bl", "br")):
        ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
        ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
        ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
        ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
        aw, ah = max(40.0, abs(ax1 - ax0)), max(40.0, abs(ay1 - ay0))
        nw12 = np.minimum.reduce(
            [
                np.abs(ns12[:, 0] - ax0) / aw,
                np.abs(ax1 - ns12[:, 0]) / aw,
                np.abs(ns12[:, 1] - ay0) / ah,
                np.abs(ay1 - ns12[:, 1]) / ah,
            ]
        )
        nw_mean = float(np.nanmean(nw12))
        nw_std = float(np.nanstd(nw12))
        nw_min = float(np.nanmin(nw12))
    else:
        nw_mean = nw_std = nw_min = 0.25

    # Nose-to-bodycentre speed ratio (high during grooming/head-scanning, ~1 during locomotion)
    ns_bc_ratio = ns_sp_m / max(0.25, bc_sp_m)
    feats = [
        bc_sp_m,
        bc_sp_s,
        bc_sp_max,
        ns_sp_m,
        ns_sp_s,
        hc_sp_m,
        tb_sp_m,
        bc_disp12,
        bc_disp5,
        ns_disp12,
        ns_bc_ratio,
        float(np.nanmean(bl12)),
        float(np.nanstd(bl12)),
        float(np.nanmin(bl12)),
        bl_delta,
        float(np.nanmean(hl12)),
        float(np.nanstd(hl12)),
        float(np.nanmean(es12)),
        float(np.nanstd(es12)),
        ang_vel_m,
        ang_vel_s,
        nw_mean,
        nw_std,
        nw_min,
    ]
    return [0.0 if not math.isfinite(v) else float(v) for v in feats]


def run_sturman_oft_deconfounded(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 6: De-Confounded Sturman OFT (Uniform fp32 + Sil+DLC + Temporal DLC + 8-vid Stats) ===",
        flush=True,
    )
    sturman_oft = safe_torch_load(
        CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )["samples"]
    full_dlc = _load_sturman_full_dlc()
    class_names = ["Exploring", "Grooming", "Supported", "Unsupported"]
    cls_to_id = {c: i for i, c in enumerate(class_names)}

    # Load ALL models uniformly in fp32
    heads_fp32: Dict[str, CutieBodyPartSegHead] = {}
    for name in (
        "sim_v3",
        "dt_v4_all_iso",
        "dt_v4_multilab",
        "dt_v4_full",
        "dt_v4_full_distill0",
    ):
        hd, _ = load_cutie_body_part_seg_checkpoint(
            CKPT_ROOT / f"cutie_v2_{name}_s42.pt", device="cpu"
        )
        heads_fp32[name] = hd.float().eval()
    mn_dt = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )

    # Extract static shared features: sil_vec, static dlc_vec, temporal dlc_vec
    x_sil_list, x_dlc_static_list, x_dlc_temp_list = [], [], []
    y_all, vids = [], []
    valid_samples = []

    for s in sturman_oft:
        meta = s["meta"]
        beh = str(meta.get("behavior", ""))
        if beh not in cls_to_id:
            continue
        valid_samples.append(s)
        mk_bool = s["mask"].float()[0].numpy() > 0.35
        fg_area = max(1.0, float(np.count_nonzero(mk_bool)))
        x0, y0, x1, y1 = s["roi"]
        h_f, w_f = s["frame_hw"]
        corners = meta.get("arena_corners") or {}
        cx_full, cy_full = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if all(c in corners for c in ("tl", "tr", "bl", "br")):
            ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
            ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
            ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
            ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
            aw, ah = max(40.0, abs(ax1 - ax0)), max(40.0, abs(ay1 - ay0))
            wall_d = min(
                abs(cx_full - ax0) / aw,
                abs(ax1 - cx_full) / aw,
                abs(cy_full - ay0) / ah,
                abs(ay1 - cy_full) / ah,
            )
        else:
            ax0 = ax1 = ay0 = ay1 = aw = ah = 0.0
            wall_d = min(
                cx_full / w_f,
                (w_f - cx_full) / w_f,
                cy_full / h_f,
                (h_f - cy_full) / h_f,
            )

        sf = extract_unlabeled_silhouette_features(mk_bool)
        sil_vec = [
            sf["compactness"],
            sf["aspect_ratio"],
            fg_area / float(64 * 64),
            float(x1 - x0) / float(max(w_f, h_f)),
            float(wall_d),
        ]
        dk = meta["dlc_kps"]
        d_bl = math.hypot(
            dk["nose"][0] - dk["tailbase"][0], dk["nose"][1] - dk["tailbase"][1]
        )
        d_hl = math.hypot(dk["nose"][0] - dk["neck"][0], dk["nose"][1] - dk["neck"][1])
        d_es = math.hypot(dk["earl"][0] - dk["earr"][0], dk["earl"][1] - dk["earr"][1])
        d_hw = math.hypot(dk["hipl"][0] - dk["hipr"][0], dk["hipl"][1] - dk["hipr"][1])
        d_tl = math.hypot(
            dk["tailbase"][0] - dk["tailtip"][0], dk["tailbase"][1] - dk["tailtip"][1]
        )
        if all(c in corners for c in ("tl", "tr", "bl", "br")):
            d_nw = min(
                abs(dk["nose"][0] - ax0) / aw,
                abs(ax1 - dk["nose"][0]) / aw,
                abs(dk["nose"][1] - ay0) / ah,
                abs(ay1 - dk["nose"][1]) / ah,
            )
            d_bw = min(
                abs(dk["bodycentre"][0] - ax0) / aw,
                abs(ax1 - dk["bodycentre"][0]) / aw,
                abs(dk["bodycentre"][1] - ay0) / ah,
                abs(ay1 - dk["bodycentre"][1]) / ah,
            )
        else:
            d_nw, d_bw = wall_d, wall_d
        dlc_static = [
            d_bl,
            d_hl,
            d_hl / max(10.0, d_bl),
            d_es / max(10.0, d_bl),
            d_hw / max(10.0, d_bl),
            d_tl / max(10.0, d_bl),
            d_nw,
            d_bw,
            d_nw - d_bw,
            dk["nose"][2],
            dk["earl"][2],
            dk["earr"][2],
        ]
        vid_id = str(meta["video"])
        fidx = int(meta["frame_index"])
        dlc_temp_kin = (
            _extract_temporal_dlc_kinematics(full_dlc[vid_id], fidx, corners)
            if vid_id in full_dlc
            else [0.0] * 24
        )

        x_sil_list.append(sil_vec)
        x_dlc_static_list.append(dlc_static)
        x_dlc_temp_list.append(dlc_static + dlc_temp_kin)
        y_all.append(cls_to_id[beh])
        vids.append(vid_id)

    arr_y = np.asarray(y_all, dtype=np.int64)
    arr_v = np.asarray(vids)
    unique_vids = sorted(set(vids))
    untouched_vids = [v for v in unique_vids if v not in {"OFT_12", "OFT_14"}]

    x_sil = np.asarray(x_sil_list, dtype=np.float32)
    x_dlc_st = np.asarray(x_dlc_static_list, dtype=np.float32)
    x_dlc_tm = np.asarray(x_dlc_temp_list, dtype=np.float32)

    def _lovo_eval(X: np.ndarray) -> Dict[str, Any]:
        preds = np.zeros_like(arr_y)
        per_vid_f1: Dict[str, float] = {}
        for v in unique_vids:
            tm = arr_v == v
            clf = HistGradientBoostingClassifier(
                max_iter=120, max_depth=4, learning_rate=0.06, random_state=42
            )
            clf.fit(X[~tm], arr_y[~tm])
            preds[tm] = clf.predict(X[tm])
            per_vid_f1[v] = round(
                float(f1_score(arr_y[tm], preds[tm], average="macro")) * 100.0, 2
            )
        pooled_f1 = float(f1_score(arr_y, preds, average="macro")) * 100.0
        bal_acc = float(balanced_accuracy_score(arr_y, preds)) * 100.0
        per_cls = f1_score(
            arr_y, preds, average=None, labels=list(range(len(class_names)))
        )
        v_scores = [per_vid_f1[v] for v in unique_vids]
        unt_scores = [per_vid_f1[v] for v in untouched_vids]
        return {
            "pooled_macro_f1": round(pooled_f1, 2),
            "balanced_acc": round(bal_acc, 2),
            "vid8_mean_f1": round(float(np.mean(v_scores)), 2),
            "vid8_sd_f1": round(float(np.std(v_scores, ddof=1)), 2),
            "untouched6_mean_f1": round(float(np.mean(unt_scores)), 2),
            "untouched6_sd_f1": round(float(np.std(unt_scores, ddof=1)), 2),
            "per_class_f1": {
                c: round(float(per_cls[i]) * 100.0, 2)
                for i, c in enumerate(class_names)
            },
            "per_video_f1": per_vid_f1,
        }

    # Extract 14-dim Parts-Only feature vectors for each head + MorphNet-v3
    def _extract_parts_only(head: CutieBodyPartSegHead) -> np.ndarray:
        probs_all, uncs_all = _batched_predict_probs(
            head, valid_samples, device="cpu", batch_size=64, d4_tta=False
        )
        vecs = []
        for idx_s, s in enumerate(valid_samples):
            probs = probs_all[idx_s]
            unc = float(uncs_all[idx_s])
            mk_bool = s["mask"].float()[0].numpy() > 0.35
            fg_area = max(1.0, float(np.count_nonzero(mk_bool)))
            x0, y0, x1, y1 = s["roi"]
            h_f, w_f = s["frame_hw"]
            scale = (x1 - x0) / float(head.cfg.roi_size - 1)
            corners = s["meta"].get("arena_corners") or {}
            cx_full, cy_full = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            if all(c in corners for c in ("tl", "tr", "bl", "br")):
                ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
                ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
                ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
                ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
                aw, ah = max(40.0, abs(ax1 - ax0)), max(40.0, abs(ay1 - ay0))
                wall_d = min(
                    abs(cx_full - ax0) / aw,
                    abs(ax1 - cx_full) / aw,
                    abs(cy_full - ay0) / ah,
                    abs(ay1 - cy_full) / ah,
                )
            else:
                wall_d = min(
                    cx_full / w_f,
                    (w_f - cx_full) / w_f,
                    cy_full / h_f,
                    (h_f - cy_full) / h_f,
                )
            p_mass = [float(np.sum(probs[c, mk_bool])) / fg_area for c in range(1, 6)]
            pm = {
                "head": probs[1] + probs[2] + probs[3],
                "snout": probs[2],
                "ear": probs[3],
                "torso": probs[4],
                "tail": probs[5],
            }
            kps_r, _ = extract_pose_from_part_masks(
                pm,
                instance_mask=mk_bool.astype(np.float32),
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            nx, ny = (
                x0 + float(kps_r["nose"].x) * scale,
                y0 + float(kps_r["nose"].y) * scale,
            )
            tx, ty = (
                x0 + float(kps_r["tail_base"].x) * scale,
                y0 + float(kps_r["tail_base"].y) * scale,
            )
            kx, ky = (
                x0 + float(kps_r["neck"].x) * scale,
                y0 + float(kps_r["neck"].y) * scale,
            )
            lx, ly = (
                x0 + float(kps_r["left_ear"].x) * scale,
                y0 + float(kps_r["left_ear"].y) * scale,
            )
            rx, ry = (
                x0 + float(kps_r["right_ear"].x) * scale,
                y0 + float(kps_r["right_ear"].y) * scale,
            )
            bl_p = math.hypot(nx - tx, ny - ty)
            hl_p = math.hypot(nx - kx, ny - ky)
            es_p = math.hypot(lx - rx, ly - ry)
            if all(c in corners for c in ("tl", "tr", "bl", "br")):
                nw_p = min(
                    abs(nx - ax0) / aw,
                    abs(ax1 - nx) / aw,
                    abs(ny - ay0) / ah,
                    abs(ay1 - ny) / ah,
                )
            else:
                nw_p = wall_d
            vecs.append(
                p_mass
                + [
                    p_mass[0] / max(0.05, p_mass[3]),
                    p_mass[1] / max(0.05, p_mass[0]),
                    p_mass[2] / max(0.05, p_mass[0]),
                    bl_p / max(20.0, float(x1 - x0)),
                    hl_p / max(10.0, bl_p),
                    es_p / max(10.0, bl_p),
                    float(nw_p),
                    float(nw_p - wall_d),
                    unc,
                ]
            )
        return np.asarray(vecs, dtype=np.float32)

    res_table: Dict[str, Any] = {}
    res_table["silhouette_only"] = _lovo_eval(x_sil)
    res_table["static_dlc_12d"] = _lovo_eval(x_dlc_st)
    res_table["temporal_dlc_36d"] = _lovo_eval(x_dlc_tm)
    res_table["sil_plus_static_dlc"] = _lovo_eval(
        np.concatenate([x_sil, x_dlc_st], axis=1)
    )
    res_table["sil_plus_temporal_dlc"] = _lovo_eval(
        np.concatenate([x_sil, x_dlc_tm], axis=1)
    )

    for mname, hd in heads_fp32.items():
        xp_only = _extract_parts_only(hd)
        xp_sil = np.concatenate([x_sil, xp_only], axis=1)
        res_table[f"{mname}_parts_only"] = _lovo_eval(xp_only)
        res_table[f"{mname}_sil_plus_parts"] = _lovo_eval(xp_sil)
        res_table[f"{mname}_parts_only_plus_static_dlc"] = _lovo_eval(
            np.concatenate([xp_only, x_dlc_st], axis=1)
        )
        res_table[f"{mname}_sil_parts_plus_static_dlc"] = _lovo_eval(
            np.concatenate([xp_sil, x_dlc_st], axis=1)
        )
        res_table[f"{mname}_parts_only_plus_temporal_dlc"] = _lovo_eval(
            np.concatenate([xp_only, x_dlc_tm], axis=1)
        )
        res_table[f"{mname}_sil_parts_plus_temporal_dlc"] = _lovo_eval(
            np.concatenate([xp_sil, x_dlc_tm], axis=1)
        )

    # Also compute MorphNet-v3 DT-v4 parts features on Sturman OFT!
    mn_vecs = []
    for s in valid_samples:
        mn_dt.reset_temporal_state()
        m_out = mn_dt.predict_instance(
            s["rgb_crop"], np.asarray(s["mask_crop"], dtype=bool), camera_view="top"
        )
        if m_out is None:
            mn_vecs.append([0.0] * 14)
            continue
        crop_o, res_o = m_out
        cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
        wp = res_o.work_part_probs.astype(np.float32)
        ch, cw = cy1 - cy0, cx1 - cx0
        if wp.shape[1:] != (ch, cw):
            wp = np.stack(
                [
                    cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                    for c in range(5)
                ],
                axis=0,
            )
        fg_sub = np.asarray(s["mask_crop"], dtype=bool)[cy0:cy1, cx0:cx1]
        fg_area = max(1.0, float(np.count_nonzero(fg_sub)))
        p_mass = [float(np.sum(wp[c, fg_sub])) / fg_area for c in range(5)]
        fp = np.clip(wp[:, fg_sub], 1e-6, 1.0)
        fp = fp / np.maximum(fp.sum(axis=0, keepdims=True), 1e-6)
        unc_m = float(np.mean(-np.sum(fp * np.log(fp), axis=0) / math.log(5.0)))
        pm = {
            "head": wp[0] + wp[1] + wp[2],
            "snout": wp[1],
            "ear": wp[2],
            "torso": wp[3],
            "tail": wp[4],
        }
        kps_s, _ = extract_pose_from_part_masks(
            pm,
            instance_mask=fg_sub.astype(np.float32),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
        nx, ny = ox0 + cx0 + float(kps_s["nose"].x), oy0 + cy0 + float(kps_s["nose"].y)
        tx, ty = (
            ox0 + cx0 + float(kps_s["tail_base"].x),
            oy0 + cy0 + float(kps_s["tail_base"].y),
        )
        kx, ky = ox0 + cx0 + float(kps_s["neck"].x), oy0 + cy0 + float(kps_s["neck"].y)
        lx, ly = (
            ox0 + cx0 + float(kps_s["left_ear"].x),
            oy0 + cy0 + float(kps_s["left_ear"].y),
        )
        rx, ry = (
            ox0 + cx0 + float(kps_s["right_ear"].x),
            oy0 + cy0 + float(kps_s["right_ear"].y),
        )
        bl_p = math.hypot(nx - tx, ny - ty)
        hl_p = math.hypot(nx - kx, ny - ky)
        es_p = math.hypot(lx - rx, ly - ry)
        corners = s["meta"].get("arena_corners") or {}
        if all(c in corners for c in ("tl", "tr", "bl", "br")):
            ax0 = 0.5 * (corners["tl"][0] + corners["bl"][0])
            ax1 = 0.5 * (corners["tr"][0] + corners["br"][0])
            ay0 = 0.5 * (corners["tl"][1] + corners["tr"][1])
            ay1 = 0.5 * (corners["bl"][1] + corners["br"][1])
            aw, ah = max(40.0, abs(ax1 - ax0)), max(40.0, abs(ay1 - ay0))
            nw_p = min(
                abs(nx - ax0) / aw,
                abs(ax1 - nx) / aw,
                abs(ny - ay0) / ah,
                abs(ay1 - ny) / ah,
            )
            cx_f, cy_f = (
                0.5 * (s["roi"][0] + s["roi"][2]),
                0.5 * (s["roi"][1] + s["roi"][3]),
            )
            wd_p = min(
                abs(cx_f - ax0) / aw,
                abs(ax1 - cx_f) / aw,
                abs(cy_f - ay0) / ah,
                abs(ay1 - cy_f) / ah,
            )
        else:
            nw_p = wd_p = 0.25
        mn_vecs.append(
            p_mass
            + [
                p_mass[0] / max(0.05, p_mass[3]),
                p_mass[1] / max(0.05, p_mass[0]),
                p_mass[2] / max(0.05, p_mass[0]),
                bl_p / max(20.0, float(s["roi"][2] - s["roi"][0])),
                hl_p / max(10.0, bl_p),
                es_p / max(10.0, bl_p),
                float(nw_p),
                float(nw_p - wd_p),
                unc_m,
            ]
        )
    x_mn = np.asarray(mn_vecs, dtype=np.float32)
    res_table["morphnet_dt_v4_sil_parts_plus_static_dlc"] = _lovo_eval(
        np.concatenate([x_sil, x_mn, x_dlc_st], axis=1)
    )
    res_table["morphnet_dt_v4_sil_parts_plus_temporal_dlc"] = _lovo_eval(
        np.concatenate([x_sil, x_mn, x_dlc_tm], axis=1)
    )

    # Compute paired 8-video Wilcoxon p-values for all key ethology comparisons
    def _vid8_p(k_a: str, k_b: str) -> Dict[str, Any]:
        va = [res_table[k_a]["per_video_f1"][v] for v in unique_vids]
        vb = [res_table[k_b]["per_video_f1"][v] for v in unique_vids]
        wins = int(sum(1 for a, b in zip(va, vb) if a > b + 1e-6))
        return {
            "pooled_a": res_table[k_a]["pooled_macro_f1"],
            "pooled_b": res_table[k_b]["pooled_macro_f1"],
            "vid8_mean_a": res_table[k_a]["vid8_mean_f1"],
            "vid8_mean_b": res_table[k_b]["vid8_mean_f1"],
            "wins_of_8": wins,
            "p_wilcoxon_8vid": _paired_wilcoxon_p(va, vb),
        }

    paired_tests = {
        "dt_v4_full0L_sil_parts_static_vs_static_dlc": _vid8_p(
            "dt_v4_full_distill0_sil_parts_plus_static_dlc", "static_dlc_12d"
        ),
        "dt_v4_full0L_sil_parts_static_vs_sil_static_dlc": _vid8_p(
            "dt_v4_full_distill0_sil_parts_plus_static_dlc", "sil_plus_static_dlc"
        ),
        "dt_v4_full0L_parts_only_static_vs_static_dlc": _vid8_p(
            "dt_v4_full_distill0_parts_only_plus_static_dlc", "static_dlc_12d"
        ),
        "dt_v4_full0L_static_vs_sim_v3_static_fp32": _vid8_p(
            "dt_v4_full_distill0_sil_parts_plus_static_dlc",
            "sim_v3_sil_parts_plus_static_dlc",
        ),
        "temporal_dlc_vs_static_dlc": _vid8_p("temporal_dlc_36d", "static_dlc_12d"),
        "dt_v4_full0L_sil_parts_temporal_vs_temporal_dlc": _vid8_p(
            "dt_v4_full_distill0_sil_parts_plus_temporal_dlc", "temporal_dlc_36d"
        ),
        "dt_v4_full0L_sil_parts_temporal_vs_sil_temporal_dlc": _vid8_p(
            "dt_v4_full_distill0_sil_parts_plus_temporal_dlc", "sil_plus_temporal_dlc"
        ),
        "morphnet_temporal_vs_temporal_dlc": _vid8_p(
            "morphnet_dt_v4_sil_parts_plus_temporal_dlc", "temporal_dlc_36d"
        ),
    }

    for k in (
        "silhouette_only",
        "static_dlc_12d",
        "sil_plus_static_dlc",
        "dt_v4_full_distill0_parts_only_plus_static_dlc",
        "sim_v3_sil_parts_plus_static_dlc",
        "dt_v4_full_distill0_sil_parts_plus_static_dlc",
        "temporal_dlc_36d",
        "sil_plus_temporal_dlc",
        "dt_v4_full_distill0_sil_parts_plus_temporal_dlc",
        "morphnet_dt_v4_sil_parts_plus_temporal_dlc",
    ):
        r = res_table[k]
        print(
            f"  [Sturman] {k:48s} pooled={r['pooled_macro_f1']:.2f}% | "
            f"8vid={r['vid8_mean_f1']:.2f}±{r['vid8_sd_f1']:.2f}% | 6unt={r['untouched6_mean_f1']:.2f}%",
            flush=True,
        )
    for k, pt in paired_tests.items():
        print(
            f"  [Sturman p8] {k:50s} {pt['pooled_b']:.2f}->{pt['pooled_a']:.2f}% (wins={pt['wins_of_8']}/8, p={pt['p_wilcoxon_8vid']:.4f})",
            flush=True,
        )
    return {
        "n_frames": int(len(arr_y)),
        "n_videos": int(len(unique_vids)),
        "uniform_precision": "fp32",
        "ablation_table": res_table,
        "paired_8vid_tests": paired_tests,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Part 7: True Streaming VOS + Fixed Absolute-Threshold Lock on CalMS21-Temporal
# ─────────────────────────────────────────────────────────────────────────────


def _warp_prev_probs_between_rois(
    prev_probs: np.ndarray,
    prev_roi: Tuple[float, float, float, float],
    cur_roi: Tuple[float, float, float, float],
    roi_size: int = 64,
) -> np.ndarray:
    """Warp frame t-1's 6-channel part probabilities into frame t's square ROI coordinates."""
    px0, py0, px1, py1 = prev_roi
    cx0, cy0, cx1, cy1 = cur_roi
    xs = np.linspace(cx0, cx1, roi_size, dtype=np.float32)
    ys = np.linspace(cy0, cy1, roi_size, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    map_x = (gx - px0) / max(1e-5, px1 - px0) * float(roi_size - 1)
    map_y = (gy - py0) / max(1e-5, py1 - py0) * float(roi_size - 1)
    out = np.stack(
        [
            cv2.remap(
                prev_probs[c].astype(np.float32),
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=1.0 if c == 0 else 0.0,
            )
            for c in range(6)
        ],
        axis=0,
    )
    out = np.clip(out, 0.0, 1.0)
    out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-6)
    return out


def run_calms21_streaming_vos(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 7: True Streaming VOS & Fixed Absolute-Threshold Lock on CalMS21-Temporal ===",
        flush=True,
    )
    calms_temp = safe_torch_load(
        CACHE_ROOT / "cache_calms21_temporal.pt", map_location="cpu"
    )["episodes"]
    _ensure_calms_chirality(calms_temp)

    head, _ = load_cutie_body_part_seg_checkpoint(
        CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    head_dev = head.to(device).eval()
    cutie, cfg, tap = load_cutie_backbone(device)

    # Compare 3 modes:
    # (A) cold_single_frame (cached per-frame Cutie reset, prev_part_probs=None)
    # (B) true_streaming_vos (single persistent InferenceCore seeded ONLY on frame 0 + propagated prev_part_probs!)
    # (C) streaming_vos_plus_abs_lock (true streaming VOS + absolute entropy lock anchor<=0.14, unc>=0.20, 180-deg canonical flip re-inference)
    mode_rows: Dict[str, List[Dict[str, Any]]] = {
        "cold_single_frame": [],
        "true_streaming_vos_only": [],
        "true_streaming_vos_abs_lock": [],
    }
    ep_tags: List[str] = []
    curled_tags: List[bool] = []
    stream_stats = {
        "total_anchors": 0,
        "total_corrected": 0,
        "vos_mask_fallbacks": 0,
        "vos_total_instances": 0,
        "per_episode": {},
    }

    with tap, torch.inference_mode():
        for ep in calms_temp:
            vname = str(ep["video"])
            vpath = CALMS21_ROOT / "videos" / f"{vname}.mp4"
            frames = ep["frames"]
            if not vpath.is_file() or not frames:
                continue

            # Open video and read exact frame sequence
            cap = cv2.VideoCapture(str(vpath))
            rgb_seq: Dict[int, np.ndarray] = {}
            try:
                for fr in frames:
                    fi = int(fr["frame_index"])
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        rgb_seq[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()

            # Build frame-0 initial mask from cached frame-0 mice
            f0 = frames[0]
            fi0 = int(f0["frame_index"])
            if fi0 not in rgb_seq:
                continue
            h_f, w_f = rgb_seq[fi0].shape[:2]
            lbl0 = np.zeros((h_f, w_f), dtype=np.int32)
            tids0 = []
            for m in f0["mice"]:
                tid = int(m["meta"]["track_id"])
                cx0, cy0, cx1, cy1 = [int(v) for v in m["crop_bbox"]]
                mc = np.asarray(m["mask_crop"], dtype=bool)
                lbl0[cy0:cy1, cx0:cx1] = np.where(
                    mc[: cy1 - cy0, : cx1 - cx0], tid, lbl0[cy0:cy1, cx0:cx1]
                )
                tids0.append(tid)
            tids0 = sorted(set(tids0))

            # Run ONE persistent InferenceCore over all 60 frames (ZERO per-frame resets!)
            proc = InferenceCore(cutie, cfg=cfg)
            stream_by_tid: Dict[int, List[Dict[str, Any]]] = {t: [] for t in tids0}
            prev_probs_by_tid: Dict[int, np.ndarray] = {}
            prev_roi_by_tid: Dict[int, Tuple[float, float, float, float]] = {}

            max_int = int(cfg.max_internal_size)
            for t_idx, fr in enumerate(frames):
                fi = int(fr["frame_index"])
                if fi not in rgb_seq:
                    continue
                rgb = rgb_seq[fi]
                img_t = image_to_torch(rgb, device=device)
                tap.clear()
                if t_idx == 0:
                    proc.step(
                        img_t,
                        torch.from_numpy(lbl0).to(device),
                        objects=tids0,
                        idx_mask=True,
                    )
                    tap.clear()
                    out_prob = proc.step(img_t)
                else:
                    out_prob = proc.step(img_t)

                p4_all = tap.p4.detach().cpu().float()
                p8_all = tap.p8.detach().cpu().float()
                pred_lbl = proc.output_prob_to_mask(out_prob).detach().cpu().numpy()
                img_f = image_to_torch(rgb, device="cpu").unsqueeze(0).float()

                for m in fr["mice"]:
                    tid = int(m["meta"]["track_id"])
                    if tid not in tids0:
                        continue
                    oi = tids0.index(tid)
                    # Use propagated streaming VOS mask when non-empty, else fallback to cached mask
                    m_vos = pred_lbl == tid
                    stream_stats["vos_total_instances"] += 1
                    if int(m_vos.sum()) < 40:
                        stream_stats["vos_mask_fallbacks"] += 1
                        cx0, cy0, cx1, cy1 = [int(v) for v in m["crop_bbox"]]
                        m_vos = np.zeros((h_f, w_f), dtype=bool)
                        mc = np.asarray(m["mask_crop"], dtype=bool)
                        m_vos[cy0:cy1, cx0:cx1] = mc[: cy1 - cy0, : cx1 - cx0]

                    mk_f = m_vos.astype(np.float32)
                    roi = compute_square_roi_from_mask(
                        mk_f, pad_scale=1.50, min_size=64.0
                    )
                    if roi is None:
                        continue
                    p4_obj = p4_all[:, oi] if p4_all.ndim == 5 else p4_all
                    p8_obj = p8_all[:, oi] if p8_all.ndim == 5 else p8_all
                    p4_r = sample_roi_tensor(
                        p4_obj,
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=32,
                        max_internal_size=max_int,
                        feat_stride=4,
                    )
                    p8_r = sample_roi_tensor(
                        p8_obj,
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=16,
                        max_internal_size=max_int,
                        feat_stride=8,
                    )
                    mk_r = sample_roi_tensor(
                        torch.from_numpy(mk_f).view(1, 1, h_f, w_f),
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                    )
                    im_r = sample_roi_tensor(
                        img_f, roi, frame_hw=(h_f, w_f), out_size=64
                    )
                    prev_t = None
                    if tid in prev_probs_by_tid:
                        warped_prev = _warp_prev_probs_between_rois(
                            prev_probs_by_tid[tid],
                            prev_roi_by_tid[tid],
                            roi,
                            roi_size=64,
                        )
                        prev_t = torch.from_numpy(warped_prev).unsqueeze(0).to(device)

                    pr_s, u_s = predict_cutie_body_part_probs(
                        head_dev,
                        p4_r.to(device),
                        p8_r.to(device),
                        mk_r.to(device),
                        im_r.to(device),
                        prev_t,
                        d4_tta=False,
                        clamp_to_mask=True,
                    )
                    pr_s_np = pr_s[0].cpu().numpy()
                    u_s_val = float(u_s[0].item())
                    prev_probs_by_tid[tid] = pr_s_np
                    prev_roi_by_tid[tid] = roi

                    # Also run cold-start cached frame for exact paired comparison
                    pr_c, _ = predict_cutie_body_part_probs(
                        head_dev,
                        m["p4"].float().unsqueeze(0).to(device),
                        m["p8"].float().unsqueeze(0).to(device),
                        m["mask"].float().unsqueeze(0).to(device),
                        m["img"].float().unsqueeze(0).to(device),
                        None,
                        d4_tta=False,
                        clamp_to_mask=True,
                    )
                    stream_by_tid[tid].append(
                        {
                            "cold_probs": pr_c[0].cpu().numpy(),
                            "cold_mask": m["mask"].float()[0].numpy(),
                            "cold_roi": m["roi"],
                            "stream_probs": pr_s_np,
                            "stream_mask": mk_r[0, 0].numpy(),
                            "stream_roi": roi,
                            "stream_ent": u_s_val,
                            "p4": p4_r,
                            "p8": p8_r,
                            "mk": mk_r,
                            "im": im_r,
                            "meta": m["meta"],
                        }
                    )

            # Apply FIXED absolute-threshold lock (no p65 quantile bug!)
            ep_corr = 0
            ep_anch = 0
            for tid, traj in sorted(stream_by_tid.items()):
                if len(traj) < 2:
                    continue
                locked = apply_bidirectional_temporal_polarity_lock(
                    [x["stream_probs"] for x in traj],
                    [x["stream_mask"] > 0.35 for x in traj],
                    [x["stream_ent"] for x in traj],
                    anchor_entropy_max=0.14,
                    uncertain_entropy_min=0.20,
                    max_temporal_gap=18,
                    decay_frames=6.0,
                    flip_cos_threshold=-0.20,
                )
                ep_corr += len(locked["corrected_indices"])
                ep_anch += int(locked["anchor_count"])
                corr_set = set(locked["corrected_indices"])

                for idx, x in enumerate(traj):
                    meta = x["meta"]
                    ep_tags.append(vname)
                    curled_tags.append(bool(meta.get("is_curled", False)))

                    # For corrected frames, use canonical 180-deg rotated ROI re-inference
                    # (true rotational equivariance instead of naive centroid inversion!)
                    if idx in corr_set:
                        pr_rot, _ = predict_cutie_body_part_probs(
                            head_dev,
                            torch.rot90(x["p4"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["p8"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["mk"], k=2, dims=(-2, -1)).to(device),
                            torch.rot90(x["im"], k=2, dims=(-2, -1)).to(device),
                            None,
                            d4_tta=False,
                            clamp_to_mask=True,
                        )
                        # Check if rotated re-inference agrees better with locked polarity, else use locked
                        pr_unrot = (
                            torch.rot90(pr_rot, k=2, dims=(-2, -1))[0].cpu().numpy()
                        )
                        u_lk = _polarity_unit_vec(
                            locked["part_probs_seq"][idx][1:], x["stream_mask"] > 0.35
                        )
                        u_rt = _polarity_unit_vec(pr_unrot[1:], x["stream_mask"] > 0.35)
                        pr_lock_cur = (
                            pr_unrot
                            if (
                                u_lk is not None
                                and u_rt is not None
                                and float(np.dot(u_lk, u_rt)) > 0.2
                            )
                            else locked["part_probs_seq"][idx]
                        )
                    else:
                        pr_lock_cur = x["stream_probs"]

                    for mname, pr_cur, mk_cur, roi_cur in (
                        (
                            "cold_single_frame",
                            x["cold_probs"],
                            x["cold_mask"],
                            x["cold_roi"],
                        ),
                        (
                            "true_streaming_vos_only",
                            x["stream_probs"],
                            x["stream_mask"],
                            x["stream_roi"],
                        ),
                        (
                            "true_streaming_vos_abs_lock",
                            pr_lock_cur,
                            x["stream_mask"],
                            x["stream_roi"],
                        ),
                    ):
                        rx0, ry0, rx1, ry1 = roi_cur
                        sc_r = (rx1 - rx0) / 63.0
                        pm = {
                            "head": pr_cur[1] + pr_cur[2] + pr_cur[3],
                            "snout": pr_cur[2],
                            "ear": pr_cur[3],
                            "torso": pr_cur[4],
                            "tail": pr_cur[5],
                        }
                        kps_r, _ = extract_pose_from_part_masks(
                            pm,
                            instance_mask=mk_cur.astype(np.float32),
                            config=BodyPartPoseConfig(
                                chirality="anatomical", min_part_area_px=2
                            ),
                        )
                        pred_d = {
                            k: (
                                rx0 + float(kps_r[k].x) * sc_r,
                                ry0 + float(kps_r[k].y) * sc_r,
                            )
                            for k in KP_NAMES
                        }
                        mode_rows[mname].append(
                            _score_visible_keypoints(
                                pred_d, meta["gt_kps"], float(meta["body_len"])
                            )
                        )
            stream_stats["total_anchors"] += ep_anch
            stream_stats["total_corrected"] += ep_corr
            stream_stats["per_episode"][vname] = {
                "anchors": ep_anch,
                "corrected": ep_corr,
            }

    head_dev.to("cpu")
    del cutie

    def _sum_rows(
        rs: Sequence[Dict[str, Any]], idx_filter: Sequence[int]
    ) -> Dict[str, Any]:
        sub = [rs[i] for i in idx_filter]
        if not sub:
            return {"n": 0, "pck020": 0.0, "polarity": 0.0, "swap": 0.0}
        return {
            "n": len(sub),
            "pck020": round(float(np.mean([r["pck020"] for r in sub])) * 100.0, 2),
            "polarity": round(float(np.mean([r["pol"] for r in sub])) * 100.0, 2),
            "swap": round(float(np.mean([r["swap"] for r in sub])) * 100.0, 2),
        }

    all_idx = list(range(len(ep_tags)))
    unt_idx = [i for i, e in enumerate(ep_tags) if "mouse075" not in e]
    curled_idx = [i for i, c in enumerate(curled_tags) if c]
    out: Dict[str, Any] = {
        "n_instances_all": len(all_idx),
        "n_instances_2untouched": len(unt_idx),
        "n_curled": len(curled_idx),
        "abs_lock_anchors": stream_stats["total_anchors"],
        "abs_lock_anchor_frac": round(
            stream_stats["total_anchors"] / max(1, len(all_idx)), 4
        ),
        "abs_lock_corrected": stream_stats["total_corrected"],
        "vos_mask_fallbacks": stream_stats["vos_mask_fallbacks"],
        "vos_total_instances": stream_stats["vos_total_instances"],
        "per_episode_lock": stream_stats["per_episode"],
        "modes": {},
    }
    for mname, rs in mode_rows.items():
        out["modes"][mname] = {
            "all_3ep": _sum_rows(rs, all_idx),
            "untouched_2ep": _sum_rows(rs, unt_idx),
            "curled_all": _sum_rows(rs, curled_idx),
        }
        print(
            f"  [CalMS21-Stream] {mname:30s} | All3={out['modes'][mname]['all_3ep']['pck020']:.1f}% (pol={out['modes'][mname]['all_3ep']['polarity']:.1f}%) "
            f"| 2Unt={out['modes'][mname]['untouched_2ep']['pck020']:.1f}% (pol={out['modes'][mname]['untouched_2ep']['polarity']:.1f}%) "
            f"| Curled={out['modes'][mname]['curled_all']['pck020']:.1f}%",
            flush=True,
        )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Part 8: Real-Lab Qualitative Visual Overlays (MARS, TVM5K, TriMouse, Sturman)
# ─────────────────────────────────────────────────────────────────────────────


def run_qualitative_panels(device: str) -> Dict[str, Any]:
    print("\n=== PART 8: Exporting Real-Lab Qualitative Overlay Panels ===", flush=True)
    QUAL_DIR.mkdir(parents=True, exist_ok=True)
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    sturman_oft = safe_torch_load(
        CACHE_ROOT / "cache_sturman_oft_ethology.pt", map_location="cpu"
    )["samples"]

    head, _ = load_cutie_body_part_seg_checkpoint(
        CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt", device="cpu"
    )
    mn_dt = MousePartMorphNetPredictor.from_checkpoint(
        CKPT_ROOT / "morphnet_v3_dt_v4_0shot.pt", device="cpu"
    )

    # Part palette RGB: 1=head(orange), 2=snout(red), 3=ear(blue), 4=torso(teal), 5=tail(amber)
    PART_RGB = {
        1: np.array([230, 159, 0], dtype=np.float32),
        2: np.array([213, 94, 0], dtype=np.float32),
        3: np.array([0, 114, 178], dtype=np.float32),
        4: np.array([0, 158, 115], dtype=np.float32),
        5: np.array([204, 121, 167], dtype=np.float32),
    }

    def _blend_part_overlay(
        rgb: np.ndarray, part_ids: np.ndarray, alpha: float = 0.48
    ) -> np.ndarray:
        out = rgb.astype(np.float32).copy()
        for cid, col in PART_RGB.items():
            m = part_ids == cid
            if np.any(m):
                out[m] = (1.0 - alpha) * out[m] + alpha * col
        return np.clip(out, 0, 255).astype(np.uint8)

    saved: Dict[str, Any] = {}

    # 1. Real Caltech MARS: pick a clean close-social or head-implant frame with both black + white mice
    mars_by_fn: Dict[str, List[Mapping[str, Any]]] = {}
    for s in mars_eval:
        mars_by_fn.setdefault(str(s["meta"]["filename"]), []).append(s)
    best_mars_fn = None
    best_mars_score = -1.0
    probs_m, _ = _batched_predict_probs(head, mars_eval, device=device, batch_size=64)
    idx_map_m = {id(s): i for i, s in enumerate(mars_eval)}
    for fn, s_list in sorted(mars_by_fn.items()):
        if len(s_list) != 2:
            continue
        reg = str(s_list[0]["meta"]["regime"])
        if reg not in {"head_implant", "close_social"}:
            continue
        pcks = []
        for s in s_list:
            pr = probs_m[idx_map_m[id(s)]]
            mk = s["mask"].float()[0].numpy()
            x0, y0, x1, y1 = s["roi"]
            sc_r = (x1 - x0) / 63.0
            pm = {
                "head": pr[1] + pr[2] + pr[3],
                "snout": pr[2],
                "ear": pr[3],
                "torso": pr[4],
                "tail": pr[5],
            }
            kps_r, _ = extract_pose_from_part_masks(
                pm,
                instance_mask=mk,
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            pd = {
                k: (x0 + float(kps_r[k].x) * sc_r, y0 + float(kps_r[k].y) * sc_r)
                for k in KP_NAMES
            }
            sc = _score_visible_keypoints(
                pd, s["meta"]["gt_keypoints"], float(s["meta"]["body_len_px"])
            )
            pcks.append(sc["pck020"])
        avg_p = float(np.mean(pcks))
        if avg_p > best_mars_score:
            best_mars_score = avg_p
            best_mars_fn = fn

    if best_mars_fn is not None:
        s_list = mars_by_fn[best_mars_fn]
        bgr = cv2.imread(
            str(MARS_EVAL_ROOT / "images" / best_mars_fn), cv2.IMREAD_COLOR
        )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_f, w_f = rgb.shape[:2]
        full_part = np.zeros((h_f, w_f), dtype=np.uint8)
        pred_kps_all, gt_kps_all = [], []
        xs_all, ys_all = [], []
        for s in s_list:
            pr = probs_m[idx_map_m[id(s)]]
            mk = s["mask"].float()[0].numpy()
            pid64 = np.where(mk > 0.35, np.argmax(pr[1:], axis=0) + 1, 0).astype(
                np.uint8
            )
            x0, y0, x1, y1 = s["roi"]
            ix0, iy0 = max(0, int(round(x0))), max(0, int(round(y0)))
            ix1, iy1 = min(w_f, int(round(x1))), min(h_f, int(round(y1)))
            if ix1 > ix0 and iy1 > iy0:
                p_res = cv2.resize(
                    pid64, (ix1 - ix0, iy1 - iy0), interpolation=cv2.INTER_NEAREST
                )
                sub = full_part[iy0:iy1, ix0:ix1]
                full_part[iy0:iy1, ix0:ix1] = np.where(p_res > 0, p_res, sub)
                xs_all.extend([ix0, ix1])
                ys_all.extend([iy0, iy1])
            sc_r = (x1 - x0) / 63.0
            pm = {
                "head": pr[1] + pr[2] + pr[3],
                "snout": pr[2],
                "ear": pr[3],
                "torso": pr[4],
                "tail": pr[5],
            }
            kps_r, _ = extract_pose_from_part_masks(
                pm,
                instance_mask=mk,
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            pred_kps_all.append(
                {
                    k: [x0 + float(kps_r[k].x) * sc_r, y0 + float(kps_r[k].y) * sc_r]
                    for k in KP_NAMES
                }
            )
            gt_kps_all.append(
                {
                    k: [float(v[0]), float(v[1])]
                    for k, v in s["meta"]["gt_keypoints"].items()
                }
            )
        pad = 35
        cx0, cy0 = max(0, min(xs_all) - pad), max(0, min(ys_all) - pad)
        cx1, cy1 = min(w_f, max(xs_all) + pad), min(h_f, max(ys_all) + pad)
        ov = _blend_part_overlay(rgb[cy0:cy1, cx0:cx1], full_part[cy0:cy1, cx0:cx1])
        cv2.imwrite(
            str(QUAL_DIR / "real_mars_overlay.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR)
        )
        saved["mars"] = {
            "filename": best_mars_fn,
            "regime": str(s_list[0]["meta"]["regime"]),
            "pck020_pct": round(best_mars_score * 100.0, 1),
            "crop_xyxy": [cx0, cy0, cx1, cy1],
            "pred_kps": pred_kps_all,
            "gt_kps": gt_kps_all,
            "image": str((QUAL_DIR / "real_mars_overlay.png").relative_to(REPO_ROOT)),
        }

    # 2. Real TVM5K external lab (use MorphNet-v3 DT-v4 on a bright unseen open-field lab)
    best_tvm = None
    best_tvm_pck = -1.0
    for s in tvm5k_eval:
        lab = str(s["meta"]["source_dataset"])
        if (
            lab
            not in {"openfield-Pranav-2018-08-20", "DLC-Openfield", "Mouse_openfield"}
            and "Open" not in lab
            and "Arena" not in lab
        ):
            continue
        mn_dt.reset_temporal_state()
        out_m = mn_dt.predict_instance(
            s["rgb_crop"], np.asarray(s["mask_crop"], dtype=bool), camera_view="top"
        )
        if out_m is None:
            continue
        crop_o, res_o = out_m
        cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
        wp = res_o.work_part_probs.astype(np.float32)
        ch, cw = cy1 - cy0, cx1 - cx0
        if wp.shape[1:] != (ch, cw):
            wp = np.stack(
                [
                    cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                    for c in range(5)
                ],
                axis=0,
            )
        fg = np.asarray(s["mask_crop"], dtype=bool)[cy0:cy1, cx0:cx1]
        pm = {
            "head": wp[0] + wp[1] + wp[2],
            "snout": wp[1],
            "ear": wp[2],
            "torso": wp[3],
            "tail": wp[4],
        }
        kps_s, _ = extract_pose_from_part_masks(
            pm,
            instance_mask=fg.astype(np.float32),
            config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
        )
        ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
        pd = {
            k: (ox0 + cx0 + float(kps_s[k].x), oy0 + cy0 + float(kps_s[k].y))
            for k in KP_NAMES
        }
        sc = _score_visible_keypoints(
            pd, s["meta"]["gt_kps"], float(s["meta"]["body_len"])
        )
        if sc["pck020"] > best_tvm_pck and s["rgb_crop"].shape[0] >= 120:
            best_tvm_pck = sc["pck020"]
            pid_c = np.zeros(s["rgb_crop"].shape[:2], dtype=np.uint8)
            pid_c[cy0:cy1, cx0:cx1] = np.where(fg, np.argmax(wp, axis=0) + 1, 0).astype(
                np.uint8
            )
            best_tvm = (s, pid_c, pd, sc["pck020"])
    if best_tvm is not None:
        s, pid_c, pd, pck_v = best_tvm
        ov = _blend_part_overlay(s["rgb_crop"], pid_c)
        cv2.imwrite(
            str(QUAL_DIR / "real_tvm5k_overlay.png"),
            cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
        )
        ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
        saved["tvm5k"] = {
            "lab": str(s["meta"]["source_dataset"]),
            "file_name": str(s["meta"]["file_name"]),
            "pck020_pct": round(pck_v * 100.0, 1),
            "crop_xyxy": [int(v) for v in s["crop_bbox"]],
            "pred_kps": [{k: [float(v[0]), float(v[1])] for k, v in pd.items()}],
            "gt_kps": [
                {k: [float(v[0]), float(v[1])] for k, v in s["meta"]["gt_kps"].items()}
            ],
            "image": str((QUAL_DIR / "real_tvm5k_overlay.png").relative_to(REPO_ROOT)),
        }

    # 3. Real maDLC TriMouse: 3 crowded identical black mice (MorphNet-v3 DT-v4)
    tri_by_key: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for s in trimouse_eval:
        m = s["meta"]
        if str(m["video"]) == "videocompressed0":
            continue  # Strictly untouched video!
        tri_by_key.setdefault((str(m["video"]), str(m["file_name"])), []).append(s)
    best_tri = None
    best_tri_pck = -1.0
    for (vid, fn), s_list in sorted(tri_by_key.items()):
        if len(s_list) < 3:
            continue
        pcks, preds_f, pids_f = [], [], []
        for s in s_list:
            mn_dt.reset_temporal_state()
            out_m = mn_dt.predict_instance(
                s["rgb_crop"], np.asarray(s["mask_crop"], dtype=bool), camera_view="top"
            )
            if out_m is None:
                continue
            crop_o, res_o = out_m
            cx0, cy0, cx1, cy1 = [int(v) for v in crop_o.crop_bbox]
            wp = res_o.work_part_probs.astype(np.float32)
            ch, cw = cy1 - cy0, cx1 - cx0
            if wp.shape[1:] != (ch, cw):
                wp = np.stack(
                    [
                        cv2.resize(wp[c], (cw, ch), interpolation=cv2.INTER_LINEAR)
                        for c in range(5)
                    ],
                    axis=0,
                )
            fg = np.asarray(s["mask_crop"], dtype=bool)[cy0:cy1, cx0:cx1]
            pm = {
                "head": wp[0] + wp[1] + wp[2],
                "snout": wp[1],
                "ear": wp[2],
                "torso": wp[3],
                "tail": wp[4],
            }
            kps_s, _ = extract_pose_from_part_masks(
                pm,
                instance_mask=fg.astype(np.float32),
                config=BodyPartPoseConfig(chirality="anatomical", min_part_area_px=2),
            )
            ox0, oy0 = float(s["crop_bbox"][0]), float(s["crop_bbox"][1])
            pd = {
                k: (ox0 + cx0 + float(kps_s[k].x), oy0 + cy0 + float(kps_s[k].y))
                for k in KP_NAMES
            }
            sc = _score_visible_keypoints(
                pd, s["meta"]["gt_kps"], float(s["meta"]["body_len"])
            )
            pcks.append(sc["pck020"])
            preds_f.append(pd)
            pid_c = np.zeros(s["rgb_crop"].shape[:2], dtype=np.uint8)
            pid_c[cy0:cy1, cx0:cx1] = np.where(fg, np.argmax(wp, axis=0) + 1, 0).astype(
                np.uint8
            )
            pids_f.append((s["crop_bbox"], pid_c))
        if len(pcks) == 3 and float(np.mean(pcks)) > best_tri_pck:
            best_tri_pck = float(np.mean(pcks))
            best_tri = (vid, fn, s_list, preds_f, pids_f, best_tri_pck)
    if best_tri is not None:
        vid, fn, s_list, preds_f, pids_f, pck_v = best_tri
        bgr = cv2.imread(str(TRIMOUSE_ROOT / vid / fn), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_f, w_f = rgb.shape[:2]
        full_part = np.zeros((h_f, w_f), dtype=np.uint8)
        xs_all, ys_all = [], []
        for (bx0, by0, bx1, by1), pid_c in pids_f:
            sub = full_part[by0:by1, bx0:bx1]
            full_part[by0:by1, bx0:bx1] = np.where(pid_c > 0, pid_c, sub)
            xs_all.extend([bx0, bx1])
            ys_all.extend([by0, by1])
        pad = 24
        cx0, cy0 = max(0, min(xs_all) - pad), max(0, min(ys_all) - pad)
        cx1, cy1 = min(w_f, max(xs_all) + pad), min(h_f, max(ys_all) + pad)
        ov = _blend_part_overlay(rgb[cy0:cy1, cx0:cx1], full_part[cy0:cy1, cx0:cx1])
        cv2.imwrite(
            str(QUAL_DIR / "real_trimouse_overlay.png"),
            cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
        )
        saved["trimouse"] = {
            "video": vid,
            "file_name": fn,
            "pck020_pct": round(pck_v * 100.0, 1),
            "crop_xyxy": [cx0, cy0, cx1, cy1],
            "pred_kps": [
                {k: [float(v[0]), float(v[1])] for k, v in pd.items()} for pd in preds_f
            ],
            "gt_kps": [
                {k: [float(v[0]), float(v[1])] for k, v in s["meta"]["gt_kps"].items()}
                for s in s_list
            ],
            "image": str(
                (QUAL_DIR / "real_trimouse_overlay.png").relative_to(REPO_ROOT)
            ),
        }

    # 4. Real Sturman OFT (Supported Rearing frame from untouched video OFT_51)
    for s in sturman_oft:
        if (
            str(s["meta"]["video"]) == "OFT_51"
            and str(s["meta"]["behavior"]) == "Supported"
        ):
            pr, _ = _batched_predict_probs(head, [s], device=device, batch_size=1)
            mk = s["mask"].float()[0].numpy()
            pid64 = np.where(mk > 0.35, np.argmax(pr[0, 1:], axis=0) + 1, 0).astype(
                np.uint8
            )
            rgb_c = s["rgb_crop"]
            pid_c = cv2.resize(
                pid64, (rgb_c.shape[1], rgb_c.shape[0]), interpolation=cv2.INTER_NEAREST
            )
            # Restrict to actual mask_crop
            pid_c = np.where(np.asarray(s["mask_crop"], dtype=bool), pid_c, 0).astype(
                np.uint8
            )
            ov = _blend_part_overlay(rgb_c, pid_c)
            cv2.imwrite(
                str(QUAL_DIR / "real_sturman_overlay.png"),
                cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
            )
            saved["sturman_oft"] = {
                "video": str(s["meta"]["video"]),
                "behavior": str(s["meta"]["behavior"]),
                "frame_index": int(s["meta"]["frame_index"]),
                "image": str(
                    (QUAL_DIR / "real_sturman_overlay.png").relative_to(REPO_ROOT)
                ),
            }
            break

    print(
        f"  Exported {len(saved)} real-lab qualitative panels -> {QUAL_DIR}", flush=True
    )
    return saved


# ─────────────────────────────────────────────────────────────────────────────
# Part 9: Pure-Synthetic DT-v4 Ablations (De-Confounded ADTS, Gaussian vs Cones, Articulated vs Loco)
# ─────────────────────────────────────────────────────────────────────────────


def run_dt_v4_pure_syn_ablations(device: str) -> Dict[str, Any]:
    print(
        "\n=== PART 9: De-Confounded Pure-Synthetic ADTS & DT-v4 Component Ablations ===",
        flush=True,
    )
    ablation_splits = (
        "homecage_uniform",
        "adts_pure_syn",
        "core_cones",
        "core_loco",
    )
    # 1. Cache any newly rendered splits with Cutie + native tailless_view
    need_cache = [
        sp
        for sp in ablation_splits
        if not (CACHE_ROOT / f"cache_dt_v4_{sp}.pt").is_file()
    ]
    if need_cache:
        cutie, cfg, tap = load_cutie_backbone(device)
        with tap:
            for sp in need_cache:
                build_dt_v4_split_cache(cutie, cfg, tap, sp, device=device, force=False)
        del cutie

    # 2. Load eval sets and val pool
    sim_v3 = safe_torch_load(MARS_STUDY_DIR / "cache_sim_v3.pt", map_location="cpu")
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    threejs_9 = safe_torch_load(
        MARS_STUDY_DIR / "cache_threejs_9scen.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]
    dt_core = safe_torch_load(CACHE_ROOT / "cache_dt_v4_core.pt", map_location="cpu")[
        "samples"
    ]
    dt_val = safe_torch_load(CACHE_ROOT / "cache_dt_v4_val.pt", map_location="cpu")[
        "samples"
    ]
    mars_cl = [str(s["meta"]["filename"]) for s in mars_eval]
    tvm_cl = [str(s["meta"]["source_dataset"]) for s in tvm5k_eval]
    tri_cl = [str(s["meta"]["video"]) for s in trimouse_eval]
    dt_val_tl = [
        {**s["tailless_view"], "meta": s.get("meta", {})}
        for s in dt_val
        if "tailless_view" in s
    ]
    val_pool = list(sim_v3["val"]) + list(dt_val) + dt_val_tl

    seeds = [42, 123, 777]
    budget = 450
    pools_map: Dict[str, List[Mapping[str, Any]]] = {
        "dt_v4_core": _stratified_iso_sample(dt_core, budget, seed=42),
    }
    for sp in ablation_splits:
        cp = CACHE_ROOT / f"cache_dt_v4_{sp}.pt"
        if not cp.is_file():
            print(f"  [MISSING] {cp} — split not rendered yet!", flush=True)
            continue
        samps = safe_torch_load(cp, map_location="cpu")["samples"]
        pools_map[f"dt_v4_{sp}"] = _stratified_iso_sample(samps, budget, seed=42)

    out_tiers: Dict[str, Any] = {}
    avg_raw: Dict[str, Dict[str, np.ndarray]] = {}
    remed_ckpt_dir = CKPT_ROOT / "remediation_v2"
    remed_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for tname, pool in pools_map.items():
        runs = []
        for sd in seeds:
            ck_p = remed_ckpt_dir / f"ablation_{tname}_s{sd}.pt"
            if ck_p.is_file():
                hd, _ = load_cutie_body_part_seg_checkpoint(ck_p, device="cpu")
                hd = hd.float().eval()
            else:
                hd, _ = train_cutie_v2_head(
                    pool,
                    val_pool,
                    epochs=28,
                    batch_size=48,
                    lr=2.4e-3,
                    seed=sd,
                    device=device,
                )
                save_cutie_body_part_seg_checkpoint(hd, ck_p)
            ev = {
                "seed": sd,
                "mars_400": eval_cutie_head_on_pose_cache(
                    hd,
                    mars_eval,
                    group_key="regime",
                    strain_key="mouse_strain",
                    kp_field="gt_keypoints",
                    bl_field="body_len_px",
                    device=device,
                ),
                "tvm5k_13labs": eval_cutie_head_on_pose_cache(
                    hd, tvm5k_eval, group_key="source_dataset", device=device
                ),
                "trimouse_3mice": eval_cutie_head_on_pose_cache(
                    hd, trimouse_eval, group_key="video", device=device
                ),
                "threejs_9scen": eval_cutie_head_on_dense(hd, threejs_9, device=device),
                "dt_v4_val": eval_cutie_head_on_dense(hd, dt_val, device=device),
            }
            runs.append(ev)
        out_tiers[tname] = _summarize_3seed_tier(runs, mars_cl, tvm_cl, tri_cl)
        avg_raw[tname] = {
            bk: np.mean([r[bk]["_raw_pck020"] for r in runs], axis=0)
            for bk in ("mars_400", "tvm5k_13labs", "trimouse_3mice")
        }
        print(
            f"  [Ablation {tname:24s} N={len(pool)}] MARS={out_tiers[tname]['mars_400']['pck020']['mean']:.2f}±{out_tiers[tname]['mars_400']['pck020']['sd']:.2f}% | "
            f"TVM5K={out_tiers[tname]['tvm5k_13labs']['pck020']['mean']:.2f}±{out_tiers[tname]['tvm5k_13labs']['pck020']['sd']:.2f}% | "
            f"Tri={out_tiers[tname]['trimouse_3mice']['pck020']['mean']:.2f}±{out_tiers[tname]['trimouse_3mice']['pck020']['sd']:.2f}% | "
            f"3D-OOD={out_tiers[tname]['threejs_9scen']['ood_macro_miou']['mean']:.4f}",
            flush=True,
        )

    # Paired cluster-level contrasts
    contrasts: Dict[str, Any] = {}
    pairs_to_test = [
        (
            "adts_pure_syn_vs_homecage_uniform",
            "dt_v4_adts_pure_syn",
            "dt_v4_homecage_uniform",
        ),
        ("gaussian_fur_vs_cones", "dt_v4_core", "dt_v4_core_cones"),
        ("articulated_ethogram_vs_loco_only", "dt_v4_core", "dt_v4_core_loco"),
    ]
    for cname, a, b in pairs_to_test:
        if a in avg_raw and b in avg_raw:
            contrasts[cname] = {
                "mars_400": cluster_paired_wilcoxon(
                    avg_raw[a]["mars_400"], avg_raw[b]["mars_400"], mars_cl
                ),
                "tvm5k_13labs": cluster_paired_wilcoxon(
                    avg_raw[a]["tvm5k_13labs"], avg_raw[b]["tvm5k_13labs"], tvm_cl
                ),
                "trimouse_3mice": cluster_paired_wilcoxon(
                    avg_raw[a]["trimouse_3mice"], avg_raw[b]["trimouse_3mice"], tri_cl
                ),
            }
            print(
                f"  [Contrast {cname:35s}] MARS Δ={contrasts[cname]['mars_400']['delta_cluster_pts']:+.2f} (p={contrasts[cname]['mars_400']['p_wilcoxon_cluster']:.4f}) | "
                f"TVM5K Δ={contrasts[cname]['tvm5k_13labs']['delta_cluster_pts']:+.2f} (p={contrasts[cname]['tvm5k_13labs']['p_wilcoxon_cluster']:.4f}) | "
                f"Tri Δ={contrasts[cname]['trimouse_3mice']['delta_cluster_pts']:+.2f} (p={contrasts[cname]['trimouse_3mice']['p_wilcoxon_cluster']:.4f})",
                flush=True,
            )

    # Include pure-syn ADTS allocation plan if present
    plan_p = (
        REPO_ROOT
        / "output"
        / "digital_twin_v4_bodyparts"
        / "dt_v4_adts_pure_syn"
        / "adts_plan_pure_syn.json"
    )
    plan_json = (
        json.loads(plan_p.read_text(encoding="utf-8")) if plan_p.is_file() else None
    )
    return {
        "tiers_3seed_ddof1": out_tiers,
        "cluster_contrasts": contrasts,
        "adts_pure_syn_plan": plan_json,
    }


def run_supplemental_audits(device: str) -> Dict[str, Any]:
    """Fast zero-retraining supplemental audits:
    1. Upstream 35.0M Cutie streaming latency (CPU & MPS) + ROI/warp glue + double-step cold E2E.
    2. Uniform 200-frame cluster block-bootstrap 95% CIs across ALL legacy Table 6 rows.
    3. Consistent instance-pooled 7-untouched TriMouse PCK & 3-seed averaged E1b cluster Wilcoxon.
    """
    print(
        "\n=== PART 10: Supplemental Audits (35M Latency, Table 6 Cluster CIs, Uniform 7unt & 3-Seed Wilcoxon) ===",
        flush=True,
    )
    mars_eval = safe_torch_load(
        MARS_STUDY_DIR / "cache_mars_eval_400.pt", map_location="cpu"
    )["samples"]
    tvm5k_eval = safe_torch_load(
        CACHE_ROOT / "cache_tvm5k_test.pt", map_location="cpu"
    )["samples"]
    trimouse_eval = safe_torch_load(
        CACHE_ROOT / "cache_trimouse_eval.pt", map_location="cpu"
    )["samples"]

    # 10A. Upstream 35.0M Cutie streaming latency + ROI-crop/warp glue (CPU & MPS)
    lat_35m: Dict[str, Any] = {}
    mars_fns = sorted({str(s["meta"]["filename"]) for s in mars_eval})[:20]
    frames_rgb = []
    for fn in mars_fns:
        bgr = cv2.imread(str(MARS_EVAL_ROOT / "images" / fn), cv2.IMREAD_COLOR)
        if bgr is not None:
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h_f, w_f = frames_rgb[0].shape[:2]
    s0_list = [s for s in mars_eval if str(s["meta"]["filename"]) == mars_fns[0]]
    lbl0 = np.zeros((h_f, w_f), dtype=np.int32)
    for mi, s in enumerate(s0_list[:2], start=1):
        m_full = _load_mars_full_mask(s["meta"], s, h_f, w_f)
        lbl0[m_full] = mi
    n_warmup = 3
    n_bench = min(15, len(frames_rgb) - n_warmup)
    devices_to_test = ["cpu"] + ([device] if device != "cpu" else [])
    for dev in devices_to_test:
        cutie_o, cfg_o, tap_o = _load_cutie_from_weights(CUTIE_ORIG_WEIGHTS, dev)
        with tap_o, torch.inference_mode():
            proc = InferenceCore(cutie_o, cfg=cfg_o)
            proc.step(
                image_to_torch(frames_rgb[0], device=dev),
                torch.from_numpy(lbl0).to(dev),
                objects=[1, 2],
                idx_mask=True,
            )
            for i in range(1, n_warmup + 1):
                proc.step(image_to_torch(frames_rgb[i], device=dev))
            _sync_device(dev)
            t0 = time.perf_counter()
            for i in range(n_warmup, n_warmup + n_bench):
                out_p = proc.step(image_to_torch(frames_rgb[i], device=dev))
            _sync_device(dev)
            orig_stream_ms = 1000.0 * (time.perf_counter() - t0) / n_bench
            # Measure ROI-crop + prev-prob warp glue for 2 mice
            p4_s = tap_o.p4.detach().cpu().float()
            p8_s = tap_o.p8.detach().cpu().float()
            img_cpu = (
                image_to_torch(frames_rgb[n_warmup], device="cpu").unsqueeze(0).float()
            )
            dummy_prev = np.full((6, 64, 64), 1.0 / 6.0, dtype=np.float32)
            max_int = int(cfg_o.max_internal_size)
            t0 = time.perf_counter()
            for _ in range(20):
                pred_lbl = proc.output_prob_to_mask(out_p).detach().cpu().numpy()
                for oi, tid in enumerate((1, 2)):
                    mk = (pred_lbl == tid).astype(np.float32)
                    if mk.sum() < 10:
                        mk = (lbl0 == tid).astype(np.float32)
                    roi = compute_square_roi_from_mask(
                        mk, pad_scale=1.50, min_size=64.0
                    )
                    if roi is None:
                        continue
                    _ = sample_roi_tensor(
                        p4_s[:, oi],
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=32,
                        max_internal_size=max_int,
                        feat_stride=4,
                    )
                    _ = sample_roi_tensor(
                        p8_s[:, oi],
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=16,
                        max_internal_size=max_int,
                        feat_stride=8,
                    )
                    _ = sample_roi_tensor(
                        torch.from_numpy(mk)[None, None],
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                        max_internal_size=-1,
                        feat_stride=1,
                    )
                    _ = sample_roi_tensor(
                        img_cpu,
                        roi,
                        frame_hw=(h_f, w_f),
                        out_size=64,
                        max_internal_size=-1,
                        feat_stride=1,
                    )
                    _ = _warp_prev_probs_between_rois(dummy_prev, roi, roi, roi_size=64)
            roi_glue_2roi_ms = 1000.0 * (time.perf_counter() - t0) / 20.0
        del cutie_o
        lat_35m[dev] = {
            "cutie_orig_35m_streaming_ms": round(orig_stream_ms, 2),
            "roi_crop_and_warp_glue_2roi_ms": round(roi_glue_2roi_ms, 2),
        }
        print(
            f"  [Latency-35M {dev:3s}] Cutie-35M={orig_stream_ms:.1f}ms | ROI+Warp glue (2 ROIs)={roi_glue_2roi_ms:.1f}ms",
            flush=True,
        )

    # 10B. Uniform 200-frame cluster block-bootstrap 95% CIs across ALL legacy Table 6 rows
    from benchmark_cutie_bodypart_mars import (
        eval_cutie_bps_on_mars,
        eval_cutie_pose_v1_on_mars,
    )

    mars_cl_ids = [str(s["meta"]["filename"]) for s in mars_eval]
    tab6_cis: Dict[str, Any] = {}
    yolo_cache = json.loads(
        (MARS_STUDY_DIR / "cache_yolo_oracle_mars400.json").read_text(encoding="utf-8")
    )
    for row in yolo_cache:
        vec = [float(x) for x in row["_pck20_all_vec"]]
        m_o, lo_o, hi_o = cluster_block_bootstrap_ci(vec, mars_cl_ids)
        tab6_cis[str(row["name"])] = {
            "pck020": round(m_o * 100.0, 2),
            "ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
        }

    # Cutie-Pose v1 & Cutie-BPS v1 & 5 Cutie-BPS v2 checkpoints
    cp_v1 = eval_cutie_pose_v1_on_mars(mars_eval)
    m_o, lo_o, hi_o = cluster_block_bootstrap_ci(
        [float(x) for x in cp_v1["_pck20_all_vec"]], mars_cl_ids
    )
    tab6_cis["Cutie-Pose v1 (582KB, Sim v3)"] = {
        "pck020": round(m_o * 100.0, 2),
        "ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
    }

    bps_v1_path = (
        REPO_ROOT
        / "output"
        / "sim2real_mouse083_pose"
        / "cutie_bodypart_seg"
        / "cutie_bodypart_seg_head_sim_v3.pt"
    )
    if bps_v1_path.is_file():
        hd_v1, _ = load_cutie_body_part_seg_checkpoint(bps_v1_path, device="cpu")
        r_v1 = eval_cutie_bps_on_mars(
            hd_v1, mars_eval, name="Cutie-BPS v1", d4_tta=False, clamp_to_mask=False
        )
        m_o, lo_o, hi_o = cluster_block_bootstrap_ci(
            [float(x) for x in r_v1["_pck20_all_vec"]], mars_cl_ids
        )
        tab6_cis["Cutie-BPS v1 (580KB, Sim v3)"] = {
            "pck020": round(m_o * 100.0, 2),
            "ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
        }

    mars_ckpt_dir = MARS_STUDY_DIR / "checkpoints"
    for ck_name, ck_file, use_d4 in (
        ("Cutie-BPS v2 (Sim3, 1x)", "cutie_bodypart_seg_v2_sim_v3.pt", False),
        (
            "Cutie-BPS v2+0L (1x)",
            "cutie_bodypart_seg_v2_zero_label_mars_distill.pt",
            False,
        ),
        ("Cutie-v2+Weak N=50 (D4)", "cutie_bodypart_seg_v2_weak_kp_mars_n50.pt", True),
        (
            "Cutie-v2+Weak N=200 (D4)",
            "cutie_bodypart_seg_v2_weak_kp_mars_n200.pt",
            True,
        ),
        (
            "Cutie-v2+Weak N=600 (D4)",
            "cutie_bodypart_seg_v2_weak_kp_mars_n600.pt",
            True,
        ),
    ):
        ck_p = mars_ckpt_dir / ck_file
        if ck_p.is_file():
            hd_c, _ = load_cutie_body_part_seg_checkpoint(ck_p, device="cpu")
            rc = eval_cutie_bps_on_mars(
                hd_c, mars_eval, name=ck_name, d4_tta=use_d4, clamp_to_mask=True
            )
            m_o, lo_o, hi_o = cluster_block_bootstrap_ci(
                [float(x) for x in rc["_pck20_all_vec"]], mars_cl_ids
            )
            tab6_cis[ck_name] = {
                "pck020": round(m_o * 100.0, 2),
                "ci95_cluster": [round(lo_o * 100.0, 2), round(hi_o * 100.0, 2)],
            }
    print(
        f"  [Table 6 Cluster CIs] Computed uniform 200-frame cluster CIs for {len(tab6_cis)} legacy rows.",
        flush=True,
    )

    # 10C. Consistent instance-pooled 7-untouched TriMouse PCK & 3-seed averaged E1b cluster Wilcoxon
    tri_vids = [str(s["meta"]["video"]) for s in trimouse_eval]
    tri_unt_mask = [v != "videocompressed0" for v in tri_vids]
    tri_unt_vids = [v for v, u in zip(tri_vids, tri_unt_mask) if u]
    mars_fids = [str(s["meta"]["filename"]) for s in mars_eval]
    tvm_labs = [str(s["meta"]["source_dataset"]) for s in tvm5k_eval]

    def _pooled_7unt(raw_vec: Sequence[float]) -> float:
        vals = [float(x) for x, u in zip(raw_vec, tri_unt_mask) if u]
        return float(np.mean(vals)) * 100.0 if vals else 0.0

    # E1 seed-42 saved checkpoints (all 6 tiers)
    e1_7unt_pooled: Dict[str, Any] = {}
    for tier_name, ck_path in (
        ("sim_v3", CKPT_ROOT / "cutie_v2_sim_v3_s42.pt"),
        ("dt_v4_core", CKPT_ROOT / "cutie_v2_dt_v4_core_s42.pt"),
        ("dt_v4_multilab", CKPT_ROOT / "cutie_v2_dt_v4_multilab_s42.pt"),
        ("dt_v4_adts_mars", CKPT_ROOT / "cutie_v2_dt_v4_adts_mars_s42.pt"),
        ("dt_v4_all_iso", CKPT_ROOT / "cutie_v2_dt_v4_all_iso_s42.pt"),
        ("dt_v4_full", CKPT_ROOT / "cutie_v2_dt_v4_full_s42.pt"),
    ):
        if ck_path.is_file():
            hd, _ = load_cutie_body_part_seg_checkpoint(ck_path, device="cpu")
            rt = eval_cutie_head_on_pose_cache(
                hd.float().eval(), trimouse_eval, group_key="video", device=device
            )
            e1_7unt_pooled[tier_name] = {
                "s42_8v_pooled": round(float(rt["pck020"]), 2),
                "s42_7unt_pooled": round(_pooled_7unt(rt["_raw_pck020"]), 2),
            }

    # True 3-seed E1b (s42, s123, s777) -> pooled 7unt (mean±sd ddof=1) AND 3-seed averaged cluster Wilcoxon!
    remed_ckpt_dir = CKPT_ROOT / "remediation_v2"
    e1b_ckpts = {
        "sim_v3_distill0": [
            CKPT_ROOT / "cutie_v2_sim_v3_distill0_s42.pt",
            remed_ckpt_dir / "e1b_true3s_sim_v3_s123.pt",
            remed_ckpt_dir / "e1b_true3s_sim_v3_s777.pt",
        ],
        "dt_v4_full_distill0": [
            CKPT_ROOT / "cutie_v2_dt_v4_full_distill0_s42.pt",
            remed_ckpt_dir / "e1b_true3s_dt_v4_full_s123.pt",
            remed_ckpt_dir / "e1b_true3s_dt_v4_full_s777.pt",
        ],
    }
    e1b_3seed_raw: Dict[str, Dict[str, List[np.ndarray]]] = {}
    e1b_7unt_3seed: Dict[str, Any] = {}
    for k_e1b, paths in e1b_ckpts.items():
        m_vecs, t_vecs, tri_vecs, unt_pcks = [], [], [], []
        for cp in paths:
            hd, _ = load_cutie_body_part_seg_checkpoint(cp, device="cpu")
            hd = hd.float().eval()
            rm = eval_cutie_head_on_pose_cache(
                hd,
                mars_eval,
                group_key="regime",
                strain_key="mouse_strain",
                kp_field="gt_keypoints",
                bl_field="body_len_px",
                device=device,
            )
            rtv = eval_cutie_head_on_pose_cache(
                hd, tvm5k_eval, group_key="source_dataset", device=device
            )
            rtr = eval_cutie_head_on_pose_cache(
                hd, trimouse_eval, group_key="video", device=device
            )
            m_vecs.append(np.asarray(rm["_raw_pck020"], dtype=np.float64))
            t_vecs.append(np.asarray(rtv["_raw_pck020"], dtype=np.float64))
            tri_vecs.append(np.asarray(rtr["_raw_pck020"], dtype=np.float64))
            unt_pcks.append(_pooled_7unt(rtr["_raw_pck020"]))
        e1b_3seed_raw[k_e1b] = {
            "mars": m_vecs,
            "tvm5k": t_vecs,
            "trimouse": tri_vecs,
        }
        e1b_7unt_3seed[k_e1b] = _mean_sd_ddof1(unt_pcks, 2)

    # 3-seed averaged per-instance cluster Wilcoxon for E1b (DT-v4 Full+0L vs Sim v3+0L)
    m_dt = np.mean(e1b_3seed_raw["dt_v4_full_distill0"]["mars"], axis=0).tolist()
    m_s3 = np.mean(e1b_3seed_raw["sim_v3_distill0"]["mars"], axis=0).tolist()
    v_dt = np.mean(e1b_3seed_raw["dt_v4_full_distill0"]["tvm5k"], axis=0).tolist()
    v_s3 = np.mean(e1b_3seed_raw["sim_v3_distill0"]["tvm5k"], axis=0).tolist()
    r_dt = np.mean(e1b_3seed_raw["dt_v4_full_distill0"]["trimouse"], axis=0).tolist()
    r_s3 = np.mean(e1b_3seed_raw["sim_v3_distill0"]["trimouse"], axis=0).tolist()
    r_dt_unt = [x for x, u in zip(r_dt, tri_unt_mask) if u]
    r_s3_unt = [x for x, u in zip(r_s3, tri_unt_mask) if u]

    e1b_3seed_wilcoxon = {
        "mars_200frames": cluster_paired_wilcoxon(m_dt, m_s3, mars_fids),
        "tvm5k_13labs": cluster_paired_wilcoxon(v_dt, v_s3, tvm_labs),
        "trimouse_8videos": cluster_paired_wilcoxon(r_dt, r_s3, tri_vids),
        "trimouse_7untouched": cluster_paired_wilcoxon(
            r_dt_unt, r_s3_unt, tri_unt_vids
        ),
    }
    print(
        f"  [E1b 3-Seed Avg Cluster Wilcoxon] MARS p={e1b_3seed_wilcoxon['mars_200frames']['p_wilcoxon_cluster']:.4g} "
        f"| TVM5K p={e1b_3seed_wilcoxon['tvm5k_13labs']['p_wilcoxon_cluster']:.4g} ({e1b_3seed_wilcoxon['tvm5k_13labs']['wins']}/13) "
        f"| TriM8 p={e1b_3seed_wilcoxon['trimouse_8videos']['p_wilcoxon_cluster']:.4g} ({e1b_3seed_wilcoxon['trimouse_8videos']['wins']}/8) "
        f"| TriM7unt p={e1b_3seed_wilcoxon['trimouse_7untouched']['p_wilcoxon_cluster']:.4g}",
        flush=True,
    )
    print(
        f"  [E1b 7unt Pooled 3-Seed] Sim v3+0L={e1b_7unt_3seed['sim_v3_distill0']['mean']:.2f}±{e1b_7unt_3seed['sim_v3_distill0']['sd']:.2f}% "
        f"| DT-v4+0L={e1b_7unt_3seed['dt_v4_full_distill0']['mean']:.2f}±{e1b_7unt_3seed['dt_v4_full_distill0']['sd']:.2f}%",
        flush=True,
    )
    return {
        "cutie_orig_35m_latency": lat_35m,
        "table6_uniform_cluster_cis": tab6_cis,
        "e1_s42_7unt_pooled": e1_7unt_pooled,
        "e1b_3seed_7unt_pooled": e1b_7unt_3seed,
        "e1b_3seed_avg_cluster_wilcoxon": e1b_3seed_wilcoxon,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts",
        nargs="+",
        default=["core"],
        choices=[
            "core",
            "all",
            "external_baselines",
            "auto_mask_latency",
            "fair_cutie_backbone",
            "morphnet_and_hybrid",
            "e1b_3seed_clusters",
            "sturman_oft",
            "calms21_streaming",
            "qualitative_panels",
            "ablations",
            "supplement",
        ],
    )
    args = parser.parse_args()
    device = resolve_device()
    print(f"[eval-suite] device={device}, parts={args.parts}", flush=True)

    core_list = [
        "external_baselines",
        "auto_mask_latency",
        "fair_cutie_backbone",
        "morphnet_and_hybrid",
        "e1b_3seed_clusters",
        "sturman_oft",
        "calms21_streaming",
        "qualitative_panels",
    ]
    selected: List[str] = []
    for p in args.parts:
        if p == "core":
            selected.extend(core_list)
        elif p == "all":
            selected.extend(core_list + ["ablations", "supplement"])
        else:
            selected.append(p)
    # Deduplicate preserving order
    selected = list(dict.fromkeys(selected))

    master = _load_or_init_results()
    master["device"] = device

    dispatch = {
        "external_baselines": run_external_baselines,
        "auto_mask_latency": run_auto_mask_and_latency,
        "fair_cutie_backbone": run_fair_cutie_backbone,
        "morphnet_and_hybrid": run_morphnet_and_calibrated_hybrid,
        "e1b_3seed_clusters": run_e1b_3seed_and_cluster_stats,
        "sturman_oft": run_sturman_oft_deconfounded,
        "calms21_streaming": run_calms21_streaming_vos,
        "qualitative_panels": run_qualitative_panels,
        "ablations": run_dt_v4_pure_syn_ablations,
        "supplement": run_supplemental_audits,
    }

    for part_name in selected:
        t0 = time.perf_counter()
        master[part_name] = dispatch[part_name](device)
        master.setdefault("timings_sec", {})[part_name] = round(
            time.perf_counter() - t0, 1
        )
        _save_results(master)

    print("\n[DONE] All requested evaluation suite parts completed.", flush=True)


if __name__ == "__main__":
    main()
