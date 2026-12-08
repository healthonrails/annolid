#!/usr/bin/env python3
"""Reproducible multi-session Caltech MARS external benchmark for Annolid FastPose v2.2.

Evaluates FastPose v2.1 vs. FastPose v2.2 across backbones (ResNet-18, ShuffleNetV2,
MobileNetV3-Small, RepRes), sample-efficiency budgets (N=100, 200, 400), fair
two-stage SLEAP-TopDown baseline, decoder ablations (channels_last bugfix, Hungarian
bipartite snap, Pose-OKS NMS), per-regime / per-strain stratification, confidence
calibration (Spearman rho & AUROC), and ONNX CPU FP32 / QDQ INT8 / A16W8 latency.

All training and validation frames are sampled strictly from the 15,000-frame
Caltech MARS Top-View dataset (DOI: 10.22002/D1.2011) with a +-15 frame guard band
excluding all 200 held-out frames (400 mice) in ``mars_eval_400``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import cv2
import numpy as np
import torch

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.baselines import train_and_eval_sleap_topdown
from annolid.pose.dataset import (
    PoseAugmentConfig,
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
)
from annolid.pose.export import export_fastpose_onnx, quantize_fastpose_onnx_int8
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose
from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions
from annolid.utils.atomic_io import atomic_write_text

CANON_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
# MARS JSON coords order: 0:nose, 1:r_ear, 2:l_ear, 3:neck, 4:r_hip, 5:l_hip, 6:tail_base
MARS_TO_CANON_IDX: Tuple[int, ...] = (0, 2, 1, 3, 5, 4, 6)
CANON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("nose", "neck"),
    ("left_ear", "neck"),
    ("right_ear", "neck"),
    ("neck", "left_hip"),
    ("neck", "right_hip"),
    ("neck", "tail_base"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
)
CANON_SYMS: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_hip", "right_hip"),
)
REGIMES: Tuple[str, ...] = (
    "standard_separated",
    "close_social",
    "head_implant",
    "curled_compact",
)


def make_mars_schema() -> PoseSchema:
    return PoseSchema(
        version="1.0",
        keypoints=list(CANON_KPS),
        edges=list(CANON_EDGES),
        symmetry_pairs=list(CANON_SYMS),
    )


def load_mars_eval_400(
    mars_root: Path,
) -> Tuple[List[PoseSample], PoseDataset, Dict[int, Dict[str, Any]]]:
    """Load the standardized 200-frame / 400-mouse held-out Caltech MARS test set."""
    eval_dir = mars_root / "mars_eval_400"
    manifest = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for inst in manifest["instances"]:
        by_frame.setdefault(int(inst["frame_index"]), []).append(inst)

    samples: List[PoseSample] = []
    frames: List[PoseFrame] = []
    frame_meta: Dict[int, Dict[str, Any]] = {}

    for fidx in sorted(by_frame.keys()):
        insts_meta = sorted(by_frame[fidx], key=lambda d: str(d["mouse_key"]))
        fname = str(insts_meta[0]["filename"])
        img_path = eval_dir / "images" / fname
        regime = str(insts_meta[0]["regime"])
        arr = np.zeros((len(insts_meta), len(CANON_KPS), 3), dtype=np.float32)
        pose_insts: List[PoseInstance] = []
        inst_names: List[str] = []
        for ii, im in enumerate(insts_meta):
            mkey = str(im["mouse_key"])
            inst_names.append(mkey)
            kp_dict: Dict[str, PosePoint] = {}
            for ki, kname in enumerate(CANON_KPS):
                x, y = im["gt_keypoints"][kname]
                arr[ii, ki, 0] = float(x)
                arr[ii, ki, 1] = float(y)
                arr[ii, ki, 2] = float(KeypointVisibility.VISIBLE)
                kp_dict[kname] = PosePoint(
                    x=float(x),
                    y=float(y),
                    visibility=int(KeypointVisibility.VISIBLE),
                    score=1.0,
                )
            pose_insts.append(
                PoseInstance(
                    instance_name=mkey,
                    keypoints=kp_dict,
                    track_id=ii + 1,
                    score=1.0,
                    is_predicted=False,
                )
            )
        b_pts = arr[0, :, :2]
        w_pts = arr[1, :, :2]
        bbox_dist = float(
            np.linalg.norm(
                0.5 * (b_pts.min(axis=0) + b_pts.max(axis=0))
                - 0.5 * (w_pts.min(axis=0) + w_pts.max(axis=0))
            )
        )
        centroid_dist = float(np.linalg.norm(b_pts.mean(axis=0) - w_pts.mean(axis=0)))
        frame_meta[fidx] = {
            "regime": regime,
            "bbox_dist_px": round(bbox_dist, 2),
            "centroid_dist_px": round(centroid_dist, 2),
        }
        samples.append(
            PoseSample(
                image_path=img_path,
                frame_index=fidx,
                keypoints_xyv=arr,
                is_negative=False,
                source_group=regime,
                instance_names=tuple(inst_names),
                metadata=frame_meta[fidx],
            )
        )
        frames.append(
            PoseFrame(
                frame_index=fidx,
                instances=pose_insts,
                image_path=fname,
                image_width=1024,
                image_height=570,
                source_image_path=str(img_path),
            )
        )

    gt_ds = PoseDataset(
        frames=frames,
        keypoints=list(CANON_KPS),
        edges=list(CANON_EDGES),
        symmetry_pairs=list(CANON_SYMS),
        multi_animal=True,
        source_format="caltech_mars",
    )
    return samples, gt_ds, frame_meta


def sample_leakfree_mars_pool(
    mars_root: Path,
    *,
    n_total: int,
    eval_indices: set[int],
    guard_band: int = 15,
    seed: int = 42,
) -> List[PoseSample]:
    """Sample leak-free multi-session MARS frames outside +-guard_band of eval_indices."""
    mars_json = json.loads(
        (mars_root / "MARS_keypoints_top.json").read_text(encoding="utf-8")
    )
    blocked: set[int] = set()
    for ei in eval_indices:
        for d in range(-int(guard_band), int(guard_band) + 1):
            blocked.add(ei + d)

    std_pool = [i for i in range(10000) if i not in blocked]
    imp_pool = [i for i in range(10000, len(mars_json)) if i not in blocked]
    rng = np.random.default_rng(int(seed))
    n_imp = int(n_total) // 3
    n_std = int(n_total) - n_imp
    chosen_std = rng.choice(std_pool, size=n_std, replace=False).tolist()
    chosen_imp = rng.choice(imp_pool, size=n_imp, replace=False).tolist()
    chosen = list(chosen_std) + list(chosen_imp)
    rng.shuffle(chosen)

    # Verify strict guard-band separation programmatically.
    for idx in chosen:
        assert idx not in blocked, f"Guard-band violation on MARS index {idx}"

    samples: List[PoseSample] = []
    with zipfile.ZipFile(mars_root / "raw_images_top.zip", "r") as zf:
        for idx in chosen:
            rec = mars_json[int(idx)]
            zname = f"raw_images_top/{rec['filename']}"
            buf = np.frombuffer(zf.read(zname), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            arr = np.zeros((2, len(CANON_KPS), 3), dtype=np.float32)
            for ii, mk in enumerate(("black", "white")):
                xs = rec["coords"][mk]["x"]
                ys = rec["coords"][mk]["y"]
                for ki, mi in enumerate(MARS_TO_CANON_IDX):
                    arr[ii, ki, 0] = float(xs[mi])
                    arr[ii, ki, 1] = float(ys[mi])
                    arr[ii, ki, 2] = float(KeypointVisibility.VISIBLE)
            samples.append(
                PoseSample(
                    image_path=None,
                    frame_index=int(idx),
                    keypoints_xyv=arr,
                    is_negative=False,
                    source_group="implant" if int(idx) >= 10000 else "standard",
                    image_rgb=rgb,
                    instance_names=("black", "white"),
                )
            )
    return samples


def _spearman_and_auroc(
    scores: Sequence[float], errors: Sequence[float], err_thresh: float = 12.0
) -> Tuple[Optional[float], Optional[float]]:
    if len(scores) < 10:
        return None, None
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    # Spearman rank correlation via rankdata
    rs = np.argsort(np.argsort(s)).astype(np.float64)
    re = np.argsort(np.argsort(e)).astype(np.float64)
    rs -= rs.mean()
    re -= re.mean()
    denom = float(np.sqrt(np.sum(rs * rs) * np.sum(re * re)))
    rho = float(np.sum(rs * re) / denom) if denom > 1e-12 else 0.0

    # AUROC for flagging high-error keypoints (error > err_thresh) using uncertainty (-score)
    pos = e > float(err_thresh)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return round(rho, 4), None
    unc = -s
    order = np.argsort(unc)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(unc) + 1, dtype=np.float64)
    auc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    return round(rho, 4), round(auc, 4)


def evaluate_mars_predictions(
    gt_ds: PoseDataset,
    pred_ds: PoseDataset,
    frame_meta: Dict[int, Dict[str, Any]],
    schema: PoseSchema,
    *,
    pcutoff: float = 0.15,
) -> Dict[str, Any]:
    """Compute overall, per-regime, close-contact (<100px), per-strain, per-kp & calibration metrics."""

    def _eval_subset(
        sub_gt: PoseDataset, sub_pr: PoseDataset, *, oks_sigma: float = 0.05
    ) -> Dict[str, Any]:
        ev = evaluate_pose_predictions(
            sub_gt,
            sub_pr,
            pose_schema=schema,
            pcutoff=pcutoff,
            oks_sigma=oks_sigma,
            pck_thresholds_px=(4.0, 8.0, 12.0, 16.0),
        )
        rec = (
            float(ev.matched_instances_total) / float(ev.gt_instances_total)
            if ev.gt_instances_total > 0
            else 0.0
        )
        prec = (
            float(ev.matched_instances_total) / float(ev.pred_instances_total)
            if ev.pred_instances_total > 0
            else 0.0
        )
        return {
            "rmse_px": round(float(ev.rmse_px), 3) if ev.rmse_px is not None else None,
            "mae_px": round(float(ev.mae_px), 3) if ev.mae_px is not None else None,
            "p50_px": round(float(ev.p50_px), 3) if ev.p50_px is not None else None,
            "p90_px": round(float(ev.p90_px), 3) if ev.p90_px is not None else None,
            "p95_px": round(float(ev.p95_px), 3) if ev.p95_px is not None else None,
            "pck_8px": round(float(ev.pck_px.get("8", ev.pck_px.get("8px")) or 0.0), 4),
            "pck_12px": round(
                float(ev.pck_px.get("12", ev.pck_px.get("12px")) or 0.0), 4
            ),
            "pck_16px": round(
                float(ev.pck_px.get("16", ev.pck_px.get("16px")) or 0.0), 4
            ),
            "oks_map": round(float(ev.oks_map), 4),
            "oks_ap50": round(float(ev.oks_ap50), 4),
            "keypoint_f1": round(float(ev.keypoint_f1), 4),
            "instance_recall": round(rec, 4),
            "instance_precision": round(prec, 4),
            "swap_rate": round(float(ev.swap_rate), 4)
            if ev.swap_rate is not None
            else None,
            "per_keypoint_rmse": {
                str(m.keypoint): round(float(m.rmse_px), 3)
                for m in ev.per_keypoint
                if m.rmse_px is not None
            },
            "per_keypoint_p50": {
                str(m.keypoint): round(float(m.p50_px), 3)
                for m in ev.per_keypoint
                if m.p50_px is not None
            },
        }

    overall = _eval_subset(gt_ds, pred_ds, oks_sigma=0.05)
    overall_s10 = _eval_subset(gt_ds, pred_ds, oks_sigma=0.10)
    overall["oks_map_sigma10"] = overall_s10["oks_map"]
    overall["oks_ap50_sigma10"] = overall_s10["oks_ap50"]

    pred_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    by_regime: Dict[str, Any] = {}
    for reg in REGIMES:
        sub_gt_frames = [
            f for f in gt_ds.frames if frame_meta[int(f.frame_index)]["regime"] == reg
        ]
        sub_pr_frames = [pred_by_f[int(f.frame_index)] for f in sub_gt_frames]
        sub_gt = PoseDataset(
            frames=sub_gt_frames,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        sub_pr = PoseDataset(
            frames=sub_pr_frames,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        by_regime[reg] = _eval_subset(sub_gt, sub_pr, oks_sigma=0.05)

    # Also stratify by inter-mouse centroid distance (<100 px vs >=100 px) to match Table 4 of paper
    by_contact: Dict[str, Any] = {}
    for label, cond in [
        ("close_lt_100px", lambda d: d < 100.0),
        ("separated_ge_100px", lambda d: d >= 100.0),
    ]:
        sub_gt_frames = [
            f
            for f in gt_ds.frames
            if cond(float(frame_meta[int(f.frame_index)]["centroid_dist_px"]))
        ]
        sub_pr_frames = [pred_by_f[int(f.frame_index)] for f in sub_gt_frames]
        sub_gt = PoseDataset(
            frames=sub_gt_frames,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        sub_pr = PoseDataset(
            frames=sub_pr_frames,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        res_c = _eval_subset(sub_gt, sub_pr, oks_sigma=0.05)
        res_c["num_frames"] = len(sub_gt_frames)
        by_contact[label] = res_c

    # Per-strain error (optimal 2-to-M frame matching) + confidence calibration + per-frame mean error
    strain_errs: Dict[str, List[float]] = {"black": [], "white": []}
    all_kp_scores: List[float] = []
    all_kp_errs: List[float] = []
    frame_mean_err: Dict[int, float] = {}
    frame_recall: Dict[int, float] = {}
    for fgt in gt_ds.frames:
        pred_frame = pred_by_f[int(fgt.frame_index)]
        gt_list = list(fgt.instances)
        pr_list = list(pred_frame.instances)
        if not pr_list:
            frame_mean_err[int(fgt.frame_index)] = 100.0
            frame_recall[int(fgt.frame_index)] = 0.0
            continue
        # Match GT instances to predicted instances greedily/optimally via mean kp dist
        cost = np.full((len(gt_list), len(pr_list)), 1e6, dtype=np.float64)
        for gi, g_inst in enumerate(gt_list):
            for pi, p_inst in enumerate(pr_list):
                ds = [
                    math.hypot(
                        g_inst.keypoints[k].x - p_inst.keypoints[k].x,
                        g_inst.keypoints[k].y - p_inst.keypoints[k].y,
                    )
                    for k in CANON_KPS
                    if k in g_inst.keypoints and k in p_inst.keypoints
                ]
                if ds:
                    cost[gi, pi] = float(np.mean(ds))
        from annolid.utils.assignment import solve_linear_assignment

        pairs = solve_linear_assignment(cost)
        f_errs: List[float] = []
        matched = 0
        for gi, pi in pairs:
            if cost[gi, pi] >= 1e5:
                continue
            matched += 1
            g_inst = gt_list[gi]
            p_inst = pr_list[pi]
            mk = str(g_inst.instance_name)
            for k in CANON_KPS:
                if k in g_inst.keypoints and k in p_inst.keypoints:
                    d = math.hypot(
                        g_inst.keypoints[k].x - p_inst.keypoints[k].x,
                        g_inst.keypoints[k].y - p_inst.keypoints[k].y,
                    )
                    if mk in strain_errs:
                        strain_errs[mk].append(d)
                    f_errs.append(d)
                    sc = float(p_inst.keypoints[k].score or 0.0)
                    all_kp_scores.append(sc)
                    all_kp_errs.append(d)
        frame_mean_err[int(fgt.frame_index)] = (
            float(np.mean(f_errs)) if f_errs else 100.0
        )
        frame_recall[int(fgt.frame_index)] = float(matched) / float(
            max(1, len(gt_list))
        )

    by_strain: Dict[str, Any] = {}
    for mk, vals in strain_errs.items():
        if vals:
            a = np.asarray(vals, dtype=np.float64)
            by_strain[mk] = {
                "rmse_px": round(float(np.sqrt(np.mean(a * a))), 3),
                "p50_px": round(float(np.median(a)), 3),
                "p95_px": round(float(np.percentile(a, 95)), 3),
            }

    rho, auroc12 = _spearman_and_auroc(all_kp_scores, all_kp_errs, err_thresh=12.0)
    _, auroc16 = _spearman_and_auroc(all_kp_scores, all_kp_errs, err_thresh=16.0)
    calibration = {
        "spearman_score_vs_err": rho,
        "auroc_err_gt12px": auroc12,
        "auroc_err_gt16px": auroc16,
    }

    return {
        "overall": overall,
        "by_regime": by_regime,
        "by_contact": by_contact,
        "by_strain": by_strain,
        "calibration": calibration,
        "per_frame_mean_err": {
            str(k): round(v, 3) for k, v in sorted(frame_mean_err.items())
        },
        "per_frame_recall": {
            str(k): round(v, 4) for k, v in sorted(frame_recall.items())
        },
    }


def paired_bootstrap_ci(
    errs_a: Dict[str, float],
    errs_b: Dict[str, float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI and Wilcoxon signed-rank p-value for (B - A) on shared frames."""
    keys = sorted(set(errs_a.keys()) & set(errs_b.keys()))
    a = np.array([float(errs_a[k]) for k in keys], dtype=np.float64)
    b = np.array([float(errs_b[k]) for k in keys], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(diff), size=(int(n_resamples), len(diff)))
    boot = diff[idx].mean(axis=1)
    p_val: Optional[float] = None
    try:
        from scipy.stats import wilcoxon

        nonzero = diff[np.abs(diff) > 1e-9]
        if len(nonzero) >= 6:
            p_val = float(wilcoxon(nonzero).pvalue)
    except Exception:
        p_val = None
    return {
        "n_frames": len(keys),
        "mean_delta": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(boot, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boot, 97.5)), 4),
        "wilcoxon_p": p_val,
    }


def profile_stage_latency(
    predictor: FastPosePredictor,
    images_rgb: Sequence[np.ndarray],
    *,
    repeats: int = 3,
    n_frames: int = 40,
) -> Dict[str, Any]:
    """Measure Preprocess / Forward / Decode stage latency (ms) and b=1 / b=8 FPS."""
    imgs = list(images_rgb[:n_frames])
    empty_kps = np.zeros((0, len(predictor.keypoint_names), 3), dtype=np.float32)
    # Warmup
    _ = predictor.predict_batch_rgb(imgs[:1])

    pre_ms_runs: List[float] = []
    fwd_ms_runs: List[float] = []
    dec_ms_runs: List[float] = []
    fps_b1_runs: List[float] = []
    fps_b8_runs: List[float] = []

    from annolid.pose.predictor import _decode_multi_np

    for _ in range(int(repeats)):
        t_pre = 0.0
        t_fwd = 0.0
        t_dec = 0.0
        for img in imgs:
            t0 = time.perf_counter()
            lb, _k, _meta = letterbox_image_and_keypoints(
                img, empty_kps, predictor.input_size
            )
            x_np = normalize_rgb_to_chw(lb)[None].astype(np.float32, copy=False)
            t1 = time.perf_counter()
            outs = predictor._forward_numpy_batch(x_np)
            t2 = time.perf_counter()
            _ = _decode_multi_np(
                outs,
                input_hw=predictor.input_size,
                center_threshold=predictor.center_threshold,
                kp_threshold=predictor.kp_threshold,
                snap_radius_px=predictor.snap_radius_px,
                max_instances=predictor.max_instances,
                nms_radius_px=predictor.nms_radius_px,
                claim_penalty=predictor.claim_penalty,
                use_kp_snap=predictor.use_kp_snap,
                exclusive_assignment=predictor.exclusive_assignment,
                pose_nms_oks=predictor.pose_nms_oks,
            )
            t3 = time.perf_counter()
            t_pre += t1 - t0
            t_fwd += t2 - t1
            t_dec += t3 - t2
        n = float(len(imgs))
        pre_ms_runs.append(1000.0 * t_pre / n)
        fwd_ms_runs.append(1000.0 * t_fwd / n)
        dec_ms_runs.append(1000.0 * t_dec / n)
        fps_b1_runs.append(n / max(1e-9, t_pre + t_fwd + t_dec))

        t_b8_0 = time.perf_counter()
        for start in range(0, len(imgs), 8):
            _ = predictor.predict_batch_rgb(imgs[start : start + 8])
        fps_b8_runs.append(n / max(1e-9, time.perf_counter() - t_b8_0))

    return {
        "pre_ms": round(float(np.mean(pre_ms_runs)), 2),
        "fwd_ms": round(float(np.mean(fwd_ms_runs)), 2),
        "dec_ms": round(float(np.mean(dec_ms_runs)), 2),
        "fps_b1_mean": round(float(np.mean(fps_b1_runs)), 2),
        "fps_b1_std": round(float(np.std(fps_b1_runs)), 2),
        "fps_b8_mean": round(float(np.mean(fps_b8_runs)), 2),
        "fps_b8_std": round(float(np.std(fps_b8_runs)), 2),
    }


def save_json_clean(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=True) + "\n"
    atomic_write_text(path, text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Caltech MARS FastPose v2.2 benchmark")
    parser.add_argument(
        "--mars-root",
        type=Path,
        default=Path("output/caltech_mars_top"),
        help="Path to Caltech MARS top-view root directory.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/fastpose_mars_bench"),
        help="Working directory for checkpoints and ONNX artifacts.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("paper/annolid_fastpose/caltech_mars_fastpose_results.json"),
        help="Output path for sanitized benchmark results JSON.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="full",
        choices=("ab_check", "full"),
        help="Run quick v2.1 vs v2.2 A/B check or full benchmark matrix.",
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    torch.set_num_threads(int(args.threads))
    schema = make_mars_schema()
    eval_samples, gt_eval, frame_meta = load_mars_eval_400(args.mars_root)
    eval_indices = {int(s.frame_index) for s in eval_samples}
    eval_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in eval_samples
    ]

    # Sample one deterministic 448-frame pool strictly disjoint (+-15 guard band) from mars_eval_400:
    # first 48 frames -> internal val split for best-epoch selection; next 400 -> nested N=100, 200, 400 train splits.
    pool = sample_leakfree_mars_pool(
        args.mars_root, n_total=448, eval_indices=eval_indices, guard_band=15, seed=42
    )
    val_samples = pool[:48]
    train_pool = pool[48:]
    calib_rgbs = [s.image_rgb for s in val_samples[:32] if s.image_rgb is not None]

    results_path = args.out_json
    results: Dict[str, Any] = {}
    if results_path.is_file():
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    results["protocol"] = {
        "dataset": "Caltech MARS Pose Annotation Data (Top-View)",
        "doi": "10.22002/D1.2011",
        "eval_split": "mars_eval_400",
        "eval_frames": len(eval_samples),
        "eval_instances": 400,
        "regimes": {
            reg: sum(1 for m in frame_meta.values() if m["regime"] == reg)
            for reg in REGIMES
        },
        "guard_band_frames": 15,
        "internal_val_frames": len(val_samples),
        "cpu_threads": int(args.threads),
    }
    results.setdefault("models", {})
    results.setdefault("ablation_v21_vs_v22", {})
    results.setdefault("sample_efficiency", {})
    results.setdefault("quantization_study", {})
    results.setdefault("statistical_tests", {})

    def _run_fastpose_experiment(
        key: str,
        *,
        n_train: int,
        backbone: str,
        variant: str,
        pretrained: bool,
        input_size: Tuple[int, int],
        epochs: int,
        batch_size: int,
        v21_mode: bool = False,
        kp_stride: int = 2,
        run_quant: bool = True,
        run_a16w8: bool = False,
        run_decoder_ablation: bool = False,
        seed: int = 42,
    ) -> Dict[str, Any]:
        run_dir = args.work_dir / key
        ckpt_p = run_dir / "best.pt"
        onnx_p = run_dir / "best.onnx"
        summary_p = run_dir / "train_summary.json"

        if ckpt_p.is_file() and summary_p.is_file():
            summ = json.loads(summary_p.read_text(encoding="utf-8"))
            train_s = float(summ["train_seconds"])
            n_params = int(summ["num_parameters"])
            best_ep = int(summ["best_epoch"])
            if not onnx_p.is_file():
                export_fastpose_onnx(ckpt_p, onnx_p)
            print(
                f"[CACHE] Reusing trained checkpoint for {key} ({train_s:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"\n[TRAIN] {key}: bb={backbone} var={variant} pretr={pretrained} "
                f"N={n_train} hw={input_size} ep={epochs} bs={batch_size} v21={v21_mode}",
                flush=True,
            )
            aug = (
                PoseAugmentConfig(gamma_jitter=0.0)
                if v21_mode
                else PoseAugmentConfig(gamma_jitter=0.25)
            )
            cfg = FastPoseTrainConfig(
                variant=variant,
                backbone=backbone,
                pretrained=pretrained,
                mode="multi",
                input_size=input_size,
                kp_stride=kp_stride,
                epochs=epochs,
                batch_size=batch_size,
                device="cpu",
                seed=seed,
                augment=aug,
                export_onnx=True,
                sigma_center=2.0 if v21_mode else 1.6,
                sigma_kp=2.0 if v21_mode else None,
                adaptive_target_sigma=not v21_mode,
                kp_offset_radius=0 if v21_mode else 1,
                center_offset_beta=0.03 if v21_mode else 0.012,
            )
            res = train_fastpose(
                None,
                run_dir,
                config=cfg,
                pose_schema=schema,
                train_samples=train_pool[:n_train],
                val_samples=val_samples,
            )
            train_s = float(res.train_seconds)
            n_params = int(res.num_parameters)
            best_ep = int(res.best_epoch)
            if res.onnx_path is None or not res.onnx_path.is_file():
                export_fastpose_onnx(ckpt_p, onnx_p)

        # Evaluate ONNX FP32 with appropriate decoder defaults (v2.1 greedy/nms=6.5 vs v2.2 Hungarian/Pose-OKS NMS)
        dec_kwargs = (
            dict(
                kp_threshold=0.20,
                nms_radius_px=6.5,
                exclusive_assignment="greedy",
                pose_nms_oks=0.0,
            )
            if v21_mode
            else dict(
                kp_threshold=0.15,
                nms_radius_px=4.5,
                exclusive_assignment="hungarian",
                pose_nms_oks=0.70,
            )
        )
        pred_fp32 = FastPosePredictor(
            onnx_p, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
        )
        pds_fp32, _ = pred_fp32.predict_samples(eval_samples, batch_size=8)
        eval_fp32 = evaluate_mars_predictions(
            gt_eval, pds_fp32, frame_meta, schema, pcutoff=dec_kwargs["kp_threshold"]
        )
        stage_fp32 = profile_stage_latency(pred_fp32, eval_rgbs, repeats=3, n_frames=40)
        size_fp32 = round(float(onnx_p.stat().st_size) / (1024.0 * 1024.0), 3)

        # Verify PyTorch CPU channels_last parity after our v2.2 bugfix
        pred_pt = FastPosePredictor(ckpt_p, backend="torch", device="cpu", **dec_kwargs)
        pds_pt, t_pt = pred_pt.predict_samples(eval_samples, batch_size=8)
        eval_pt = evaluate_mars_predictions(
            gt_eval, pds_pt, frame_meta, schema, pcutoff=dec_kwargs["kp_threshold"]
        )

        # Optional Flip-TTA evaluation on ONNX FP32
        pred_tta = FastPosePredictor(
            onnx_p,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            flip_tta=True,
            **dec_kwargs,
        )
        pds_tta, _ = pred_tta.predict_samples(eval_samples, batch_size=8)
        eval_tta = evaluate_mars_predictions(
            gt_eval, pds_tta, frame_meta, schema, pcutoff=dec_kwargs["kp_threshold"]
        )

        entry: Dict[str, Any] = {
            "key": key,
            "backbone": backbone,
            "variant": variant,
            "pretrained": pretrained,
            "version": "v2.1" if v21_mode else "v2.2",
            "n_train": n_train,
            "input_size": list(input_size),
            "kp_stride": kp_stride,
            "epochs": epochs,
            "batch_size": batch_size,
            "num_parameters": n_params,
            "best_epoch": best_ep,
            "train_seconds": round(train_s, 2),
            "onnx_fp32_size_mb": size_fp32,
            "onnx_fp32_eval": eval_fp32,
            "onnx_fp32_stage": stage_fp32,
            "torch_cpu_channels_last_eval_overall": eval_pt["overall"],
            "torch_cpu_fps_b8": round(float(t_pt["fps"]), 2),
            "flip_tta_eval": {
                "overall": eval_tta["overall"],
                "by_regime": eval_tta["by_regime"],
                "by_contact": eval_tta["by_contact"],
            },
        }

        if run_decoder_ablation:
            dec_abl: Dict[str, Any] = {}
            for dname, dkw in [
                (
                    "v21_greedy_nms65_kp20",
                    dict(
                        kp_threshold=0.20,
                        nms_radius_px=6.5,
                        exclusive_assignment="greedy",
                        pose_nms_oks=0.0,
                    ),
                ),
                (
                    "v22_hungarian_no_posenms",
                    dict(
                        kp_threshold=0.15,
                        nms_radius_px=4.5,
                        exclusive_assignment="hungarian",
                        pose_nms_oks=0.0,
                    ),
                ),
                (
                    "v22_greedy_posenms",
                    dict(
                        kp_threshold=0.15,
                        nms_radius_px=4.5,
                        exclusive_assignment="greedy",
                        pose_nms_oks=0.70,
                    ),
                ),
                (
                    "v22_full_hungarian_posenms",
                    dict(
                        kp_threshold=0.15,
                        nms_radius_px=4.5,
                        exclusive_assignment="hungarian",
                        pose_nms_oks=0.70,
                    ),
                ),
                (
                    "v22_full_cth25",
                    dict(
                        center_threshold=0.25,
                        kp_threshold=0.15,
                        nms_radius_px=4.5,
                        exclusive_assignment="hungarian",
                        pose_nms_oks=0.70,
                    ),
                ),
            ]:
                p_d = FastPosePredictor(
                    onnx_p, backend="onnx", device="cpu", ort_provider="cpu", **dkw
                )
                pds_d, _ = p_d.predict_samples(eval_samples, batch_size=8)
                ev_d = evaluate_mars_predictions(
                    gt_eval, pds_d, frame_meta, schema, pcutoff=dkw["kp_threshold"]
                )
                dec_abl[dname] = {
                    "overall": ev_d["overall"],
                    "close_social": ev_d["by_regime"]["close_social"],
                    "close_lt_100px": ev_d["by_contact"]["close_lt_100px"],
                }
            entry["decoder_ablation"] = dec_abl

        if run_quant:
            # Static QDQ INT8 (per_channel=True, A8W8)
            i8_p = run_dir / "best_int8_pc.onnx"
            quantize_fastpose_onnx_int8(
                onnx_p,
                i8_p,
                calibration_images_rgb=calib_rgbs,
                max_calibration_samples=32,
                per_channel=True,
                activation_bits=8,
            )
            p_i8 = FastPosePredictor(
                i8_p, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
            )
            pds_i8, _ = p_i8.predict_samples(eval_samples, batch_size=8)
            ev_i8 = evaluate_mars_predictions(
                gt_eval, pds_i8, frame_meta, schema, pcutoff=dec_kwargs["kp_threshold"]
            )
            st_i8 = profile_stage_latency(p_i8, eval_rgbs, repeats=3, n_frames=40)
            entry["onnx_int8_pc"] = {
                "size_mb": round(float(i8_p.stat().st_size) / (1024.0 * 1024.0), 3),
                "eval": {
                    "overall": ev_i8["overall"],
                    "by_regime": ev_i8["by_regime"],
                    "by_contact": ev_i8["by_contact"],
                },
                "stage": st_i8,
            }

            # Compare legacy per_channel=False A8W8 for quantization study
            if run_a16w8:
                i8_pt_p = run_dir / "best_int8_pertensor.onnx"
                quantize_fastpose_onnx_int8(
                    onnx_p,
                    i8_pt_p,
                    calibration_images_rgb=calib_rgbs,
                    max_calibration_samples=32,
                    per_channel=False,
                    activation_bits=8,
                )
                p_pt8 = FastPosePredictor(
                    i8_pt_p,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    **dec_kwargs,
                )
                pds_pt8, _ = p_pt8.predict_samples(eval_samples, batch_size=8)
                ev_pt8 = evaluate_mars_predictions(
                    gt_eval,
                    pds_pt8,
                    frame_meta,
                    schema,
                    pcutoff=dec_kwargs["kp_threshold"],
                )
                st_pt8 = profile_stage_latency(p_pt8, eval_rgbs, repeats=3, n_frames=40)
                entry["onnx_int8_pertensor"] = {
                    "size_mb": round(
                        float(i8_pt_p.stat().st_size) / (1024.0 * 1024.0), 3
                    ),
                    "eval_overall": ev_pt8["overall"],
                    "stage": st_pt8,
                }

                # A16W8 (per_channel=True, activation_bits=16, exclude_sensitive_ops=True)
                a16_p = run_dir / "best_a16w8_pc.onnx"
                quantize_fastpose_onnx_int8(
                    onnx_p,
                    a16_p,
                    calibration_images_rgb=calib_rgbs,
                    max_calibration_samples=32,
                    exclude_sensitive_ops=True,
                    per_channel=True,
                    activation_bits=16,
                )
                p_a16 = FastPosePredictor(
                    a16_p,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    **dec_kwargs,
                )
                pds_a16, _ = p_a16.predict_samples(eval_samples, batch_size=8)
                ev_a16 = evaluate_mars_predictions(
                    gt_eval,
                    pds_a16,
                    frame_meta,
                    schema,
                    pcutoff=dec_kwargs["kp_threshold"],
                )
                st_a16 = profile_stage_latency(p_a16, eval_rgbs, repeats=3, n_frames=40)
                entry["onnx_a16w8_pc"] = {
                    "size_mb": round(
                        float(a16_p.stat().st_size) / (1024.0 * 1024.0), 3
                    ),
                    "eval_overall": ev_a16["overall"],
                    "stage": st_a16,
                }

        ov = eval_fp32["overall"]
        cs = eval_fp32["by_regime"]["close_social"]
        print(
            f"[RESULT] {key}: RMSE={ov['rmse_px']:.2f} p50={ov['p50_px']:.2f} "
            f"mAP={ov['oks_map']:.4f} AP50={ov['oks_ap50']:.4f} Rec={ov['instance_recall']:.4f} "
            f"Swap={ov['swap_rate']:.4f} | close_social: RMSE={cs['rmse_px']:.2f} "
            f"AP50={cs['oks_ap50']:.4f} Rec={cs['instance_recall']:.4f} | "
            f"FP32 FPS(b1/b8)={stage_fp32['fps_b1_mean']:.1f}/{stage_fp32['fps_b8_mean']:.1f}",
            flush=True,
        )
        if "onnx_int8_pc" in entry:
            i8o = entry["onnx_int8_pc"]["eval"]["overall"]
            i8s = entry["onnx_int8_pc"]["stage"]
            print(
                f"         INT8(pc): RMSE={i8o['rmse_px']:.2f} mAP={i8o['oks_map']:.4f} "
                f"AP50={i8o['oks_ap50']:.4f} FPS(b1/b8)={i8s['fps_b1_mean']:.1f}/{i8s['fps_b8_mean']:.1f} "
                f"size={entry['onnx_int8_pc']['size_mb']:.2f}MB",
                flush=True,
            )
        if "onnx_a16w8_pc" in entry:
            a16o = entry["onnx_a16w8_pc"]["eval_overall"]
            a16s = entry["onnx_a16w8_pc"]["stage"]
            print(
                f"         A16W8(pc): RMSE={a16o['rmse_px']:.2f} mAP={a16o['oks_map']:.4f} "
                f"AP50={a16o['oks_ap50']:.4f} FPS(b1/b8)={a16s['fps_b1_mean']:.1f}/{a16s['fps_b8_mean']:.1f} "
                f"size={entry['onnx_a16w8_pc']['size_mb']:.2f}MB",
                flush=True,
            )
        return entry

    # 1. Core Controlled A/B: FastPose v2.1 vs FastPose v2.2 on identical N=200, 192x320, 25 ep, bs=8
    e_v21 = _run_fastpose_experiment(
        "v21_r18_n200_192",
        n_train=200,
        backbone="resnet18",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=True,
        run_quant=True,
        run_decoder_ablation=True,
    )
    results["ablation_v21_vs_v22"]["v21_r18_n200_192"] = e_v21
    save_json_clean(results_path, results)

    e_v22 = _run_fastpose_experiment(
        "v22_r18_n200_192",
        n_train=200,
        backbone="resnet18",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=False,
        run_quant=True,
        run_decoder_ablation=True,
    )
    results["ablation_v21_vs_v22"]["v22_r18_n200_192"] = e_v22
    results["statistical_tests"]["v22_minus_v21_r18_n200_192_err"] = (
        paired_bootstrap_ci(
            e_v21["onnx_fp32_eval"]["per_frame_mean_err"],
            e_v22["onnx_fp32_eval"]["per_frame_mean_err"],
        )
    )
    results["statistical_tests"]["v22_minus_v21_r18_n200_192_recall"] = (
        paired_bootstrap_ci(
            e_v21["onnx_fp32_eval"]["per_frame_recall"],
            e_v22["onnx_fp32_eval"]["per_frame_recall"],
        )
    )
    save_json_clean(results_path, results)

    if args.suite == "ab_check":
        print("\n[DONE] ab_check suite completed cleanly.", flush=True)
        return

    # 2. Full Backbone Matrix on N=200 (192x320, 25 ep, bs=8) + High-Res ResNet-18 (224x384, N=400)
    results["models"]["v21_r18_n200_192"] = e_v21
    results["models"]["v22_r18_n200_192"] = e_v22

    # ShuffleNetV2 (fast CPU multi-animal)
    e_shuf = _run_fastpose_experiment(
        "v22_shufflenet_n200_192",
        n_train=200,
        backbone="shufflenet_v2",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=False,
        run_quant=True,
    )
    results["models"]["v22_shufflenet_n200_192"] = e_shuf
    save_json_clean(results_path, results)

    # MobileNetV3-Small (ultra-compact + A16W8 quantization breakthrough!)
    e_mv3 = _run_fastpose_experiment(
        "v22_mv3small_n200_192",
        n_train=200,
        backbone="mobilenet_v3_small",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=False,
        run_quant=True,
        run_a16w8=True,
    )
    results["models"]["v22_mv3small_n200_192"] = e_mv3
    results["quantization_study"]["mv3small_multi_mars"] = {
        "fp32": {
            "size_mb": e_mv3["onnx_fp32_size_mb"],
            "overall": e_mv3["onnx_fp32_eval"]["overall"],
            "stage": e_mv3["onnx_fp32_stage"],
        },
        "int8_pertensor_v21": e_mv3.get("onnx_int8_pertensor"),
        "int8_perchannel_a8w8": e_mv3.get("onnx_int8_pc"),
        "int8_perchannel_a16w8_v22": e_mv3.get("onnx_a16w8_pc"),
    }
    save_json_clean(results_path, results)

    # RepRes-nano (offline scratch baseline, zero pretrained weights)
    e_rep = _run_fastpose_experiment(
        "v22_repres_nano_n200_192",
        n_train=200,
        backbone="repres",
        variant="nano",
        pretrained=False,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=False,
        run_quant=True,
    )
    results["models"]["v22_repres_nano_n200_192"] = e_rep
    save_json_clean(results_path, results)

    # 3. Sample-Efficiency Scaling (N=100, 200, 400) + High-Res 224x384 Flagship ResNet-18 (N=400)
    e_n100 = _run_fastpose_experiment(
        "v22_r18_n100_192",
        n_train=100,
        backbone="resnet18",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=8,
        v21_mode=False,
        run_quant=False,
    )
    results["sample_efficiency"]["n100_192"] = e_n100
    results["sample_efficiency"]["n200_192"] = e_v22
    save_json_clean(results_path, results)

    e_n400 = _run_fastpose_experiment(
        "v22_r18_n400_192",
        n_train=400,
        backbone="resnet18",
        variant="small",
        pretrained=True,
        input_size=(192, 320),
        epochs=25,
        batch_size=16,
        v21_mode=False,
        run_quant=True,
    )
    results["sample_efficiency"]["n400_192"] = e_n400
    results["models"]["v22_r18_n400_192"] = e_n400
    save_json_clean(results_path, results)

    # Flagship high-resolution 224x384 ResNet-18 (N=400, kp_stride=2)
    e_flag = _run_fastpose_experiment(
        "v22_r18_n400_224",
        n_train=400,
        backbone="resnet18",
        variant="small",
        pretrained=True,
        input_size=(224, 384),
        epochs=25,
        batch_size=16,
        v21_mode=False,
        run_quant=True,
        run_decoder_ablation=True,
    )
    results["models"]["v22_r18_n400_224"] = e_flag
    results["statistical_tests"]["flagship_224_int8_minus_fp32_err"] = (
        paired_bootstrap_ci(
            e_flag["onnx_fp32_eval"]["per_frame_mean_err"],
            evaluate_mars_predictions(
                gt_eval,
                FastPosePredictor(
                    args.work_dir / "v22_r18_n400_224" / "best_int8_pc.onnx",
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                ).predict_samples(eval_samples, batch_size=8)[0],
                frame_meta,
                schema,
                pcutoff=0.15,
            )["per_frame_mean_err"],
        )
    )
    save_json_clean(results_path, results)

    # 4. Fair Two-Stage SLEAP-TopDown Baseline on N=200, 192x320 (40 epochs, matched auto-aug, leak-free val-best)
    if "sleap_topdown_n200_192" not in results["models"]:
        print(
            "\n[TRAIN] sleap_topdown_n200_192 (40 ep, matched 192x320, tight NMS, leak-free val-best)...",
            flush=True,
        )
        from annolid.pose.baselines import (
            _crop_centered_patch,
            _subpixel_peak_from_hm,
        )
        from annolid.pose.dataset import unletterbox_keypoints

        sl = train_and_eval_sleap_topdown(
            train_pool[:200],
            val_samples,
            schema,
            input_size=(192, 320),
            crop_size=128,
            epochs=40,
            batch_size=16,
            base_filters=24,
            device_name="cpu",
            seed=42,
            centroid_threshold=0.25,
            kp_threshold=0.10,
            auto_orient_augment=True,
            val_best_checkpoint=True,
            tight_nms=True,
            return_models=True,
        )
        c_net = sl["centroid_net"].eval()
        i_net = sl["inst_net"].eval()
        crop_window_px = int(sl["crop_window_px"])
        center_nms_px = float(sl["center_nms_px"])
        crop_size = 128
        crop_scale = float(crop_size) / float(max(1, crop_window_px))
        inv_crop_scale = 1.0 / max(crop_scale, 1e-6)
        empty_kps = np.zeros((0, len(CANON_KPS), 3), dtype=np.float32)

        def _eval_sleap_on_mars(bs: int) -> Tuple[PoseDataset, float]:
            import torch.nn.functional as F_nn

            preds_all: List[List[PoseInstance]] = []
            # Warmup
            lb0, _, _ = letterbox_image_and_keypoints(
                eval_rgbs[0], empty_kps, (192, 320)
            )
            with torch.inference_mode():
                _ = c_net(torch.from_numpy(normalize_rgb_to_chw(lb0))[None])
                _ = i_net(torch.zeros((1, 3, crop_size, crop_size)))
            t_inf = time.perf_counter()
            with torch.inference_mode():
                for start in range(0, len(eval_rgbs), max(1, bs)):
                    chunk = eval_rgbs[start : start + max(1, bs)]
                    xs_l, metas = [], []
                    for rgb in chunk:
                        lb, _, meta = letterbox_image_and_keypoints(
                            rgb, empty_kps, (192, 320)
                        )
                        xs_l.append(normalize_rgb_to_chw(lb))
                        metas.append(meta)
                    c_t = c_net(torch.from_numpy(np.stack(xs_l, axis=0)))
                    c_max = F_nn.max_pool2d(c_t, kernel_size=3, stride=1, padding=1)
                    c_peaks = (
                        (c_t * (c_t == c_max).to(c_t.dtype))[:, 0]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    for bi, (rgb, meta) in enumerate(zip(chunk, metas)):
                        cmap = c_peaks[bi]
                        ys, xs_p = (cmap >= 0.25).nonzero()
                        if len(ys) == 0:
                            preds_all.append([])
                            continue
                        order = sorted(
                            range(len(ys)),
                            key=lambda idx: float(cmap[ys[idx], xs_p[idx]]),
                            reverse=True,
                        )
                        centers_orig: List[Tuple[float, float, float]] = []
                        for oi in order:
                            if len(centers_orig) >= 12:
                                break
                            gx, gy = float(xs_p[oi]), float(ys[oi])
                            sc = float(cmap[int(gy), int(gx)])
                            c_lb = np.array(
                                [[(gx + 0.5) * 4.0, (gy + 0.5) * 4.0]], dtype=np.float32
                            )
                            c_orig = unletterbox_keypoints(c_lb, meta)[0]
                            cx_o, cy_o = float(c_orig[0]), float(c_orig[1])
                            if any(
                                math.hypot(cx_o - px, cy_o - py) < center_nms_px
                                for px, py, _ in centers_orig
                            ):
                                continue
                            centers_orig.append((cx_o, cy_o, sc))
                        if not centers_orig:
                            preds_all.append([])
                            continue
                        crops_np, origins = [], []
                        for cx_o, cy_o, _ in centers_orig:
                            crop, x0, y0 = _crop_centered_patch(
                                rgb, cx_o, cy_o, crop_window_px
                            )
                            if crop_window_px != crop_size:
                                crop = cv2.resize(
                                    crop,
                                    (crop_size, crop_size),
                                    interpolation=cv2.INTER_AREA
                                    if crop_scale < 1.0
                                    else cv2.INTER_LINEAR,
                                )
                            crops_np.append(normalize_rgb_to_chw(crop))
                            origins.append((x0, y0))
                        k_hms = (
                            i_net(torch.from_numpy(np.stack(crops_np, axis=0)))
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        f_insts: List[PoseInstance] = []
                        for ci, ((_cx, _cy, c_sc), (x0, y0)) in enumerate(
                            zip(centers_orig, origins)
                        ):
                            kp_d: Dict[str, PosePoint] = {}
                            for ki, name in enumerate(CANON_KPS):
                                lx, ly, ksc = _subpixel_peak_from_hm(
                                    k_hms[ci, ki], stride=2.0
                                )
                                if ksc >= 0.10:
                                    kp_d[name] = PosePoint(
                                        x=float(lx * inv_crop_scale + x0),
                                        y=float(ly * inv_crop_scale + y0),
                                        score=float(ksc),
                                        visibility=int(KeypointVisibility.VISIBLE),
                                    )
                            if kp_d:
                                f_insts.append(
                                    PoseInstance(
                                        instance_name=f"mouse_{ci + 1}",
                                        keypoints=kp_d,
                                        track_id=ci + 1,
                                        score=float(c_sc),
                                        is_predicted=True,
                                    )
                                )
                        preds_all.append(f_insts)
            elapsed = max(1e-9, time.perf_counter() - t_inf)
            frames = [
                PoseFrame(
                    frame_index=int(s.frame_index),
                    instances=insts,
                    image_path=s.image_path.name if s.image_path else "",
                    image_width=1024,
                    image_height=570,
                )
                for s, insts in zip(eval_samples, preds_all)
            ]
            ds = PoseDataset(
                frames=frames,
                keypoints=list(CANON_KPS),
                edges=list(CANON_EDGES),
                symmetry_pairs=list(CANON_SYMS),
                multi_animal=True,
                source_format="sleap_topdown_baseline",
            )
            return ds, float(len(eval_rgbs) / elapsed)

        sl_pred_ds, sl_fps_b1 = _eval_sleap_on_mars(1)
        _, sl_fps_b8 = _eval_sleap_on_mars(8)
        sl_eval = evaluate_mars_predictions(
            gt_eval, sl_pred_ds, frame_meta, schema, pcutoff=0.10
        )
        results["models"]["sleap_topdown_n200_192"] = {
            "key": "sleap_topdown_n200_192",
            "backbone": "sleap_unet_2stage",
            "n_train": 200,
            "input_size": [192, 320],
            "epochs": 40,
            "num_parameters": int(sl["num_parameters"]),
            "model_size_mb": round(float(sl["model_size_mb"]), 3),
            "train_seconds": round(float(sl["train_seconds"]), 2),
            "fps_b1": round(float(sl_fps_b1), 2),
            "fps_b8": round(float(sl_fps_b8), 2),
            "eval": sl_eval,
        }
        results["statistical_tests"]["v22_r18_minus_sleap_n200_192_err"] = (
            paired_bootstrap_ci(
                sl_eval["per_frame_mean_err"],
                e_v22["onnx_fp32_eval"]["per_frame_mean_err"],
            )
        )
        save_json_clean(results_path, results)
        ov = sl_eval["overall"]
        print(
            f"[RESULT] sleap_topdown_n200_192: RMSE={ov['rmse_px']:.2f} p50={ov['p50_px']:.2f} "
            f"mAP={ov['oks_map']:.4f} AP50={ov['oks_ap50']:.4f} Rec={ov['instance_recall']:.4f} "
            f"FPS(b1/b8)={sl_fps_b1:.1f}/{sl_fps_b8:.1f}",
            flush=True,
        )

    print("\n[DONE] Full Caltech MARS FastPose benchmark complete!", flush=True)


if __name__ == "__main__":
    main()
