#!/usr/bin/env python3
"""Reproducible SuperAnimal-TopViewMouse-5K + Caltech MARS benchmark for Annolid FastPose v2.3.

Implements the exact leave-one-out panoptic benchmark protocol from Ye et al. (2024,
Nature Communications / arXiv:2203.07436) on SuperAnimal-TopViewMouse-5K
(DOI: 10.5281/zenodo.13757509, 5,377 images / 5,737 mice across 13 laboratories)
plus cross-dataset zero-shot and few-shot transfer to Caltech MARS (DOI: 10.22002/D1.2011):

1. Leave-One-Out Panoptic Pretraining (excluding DLC-Openfield & TriMouse):
   - FastPose-v2.3-SuperMouse (ResNet-18, 3.33M) WITH Keypoint Gradient Masking
   - Controlled ablation: FastPose-NoGradMask (ResNet-18, 3.33M) WITHOUT Gradient Masking
   - Edge-ultra-compact: FastPose-v2.3-SuperMouse-ShuffleNet (0.56M) WITH Gradient Masking
2. Zero-Shot OOD Evaluation on:
   - IID 11-lab held-out test set (200 frames, 27 keypoints)
   - OOD 1: DLC-Openfield (54 test frames, 4 keypoints)
   - OOD 2: TriMouse (9 official test frames = 27 mice + full 161 frames = 483 mice, 3 mice/frame, 11 kps)
   - OOD 3: Caltech MARS external 14th dataset (mars_eval_400: 200 frames / 400 mice, 7 kps, 4 regimes)
3. Automatic Two-Stage Hungarian Keypoint Vocabulary Matching (anonymized names -> 27-kp superset).
4. Test-Time Spatial-Pyramid Search & One-Shot Scale Auto-Calibration (O(1) speed recovery).
5. Few-Shot Data Efficiency & Catastrophic Forgetting (Memory-Replay vs. Naive FT vs. ImageNet):
   - DLC-Openfield (N in {10, 50, 101}) + 23-kp unannotated Keypoint Drop Rate + IID 27-kp retention
   - TriMouse (N in {7, 15, 76}, 3-mouse multi-animal)
   - Caltech MARS (N in {10, 25, 50, 100, 200}) comparing SuperMouse vs. ImageNet v2.2
6. Unsupervised Test-Time Video / Domain Adaptation (frozen BN stats + confidence masking).
7. Per-Channel Static QDQ INT8 Quantization & Apple M2 CPU 4P-core FPS vs. SuperAnimal baselines.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.domain.pose_metrics import oks_from_squared_error
from annolid.pose.dataset import PoseAugmentConfig, PoseSample
from annolid.pose.export import export_fastpose_onnx, quantize_fastpose_onnx_int8
from annolid.pose.panoptic import (
    TOPVIEW_MOUSE_27_KEYPOINTS,
    TOPVIEW_MOUSE_CORE_CENTER_INDICES,
    adapt_fastpose_to_video,
    load_panoptic_coco_samples,
    match_keypoint_vocabulary,
    project_samples_to_vocabulary,
)
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.temporal import (
    compute_convex_hull_area_stability,
    compute_keypoint_drop_rate,
    compute_pose_jitter_score,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose
from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions
from annolid.utils.assignment import solve_linear_assignment
from annolid.utils.atomic_io import atomic_write_text

# Held-out SuperAnimal OOD benchmark datasets inside TopViewMouse-5K:
OOD_OPENFIELD = "openfield-Pranav-2018-08-20"
OOD_TRIMOUSE = "TriMouse"
EXCLUDED_OOD = (OOD_OPENFIELD, OOD_TRIMOUSE)

OPENFIELD_KPS: Tuple[str, ...] = ("nose", "left_ear", "right_ear", "tail_base")
TRIMOUSE_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "mid_back",
    "mouse_center",
    "mid_backend",
    "tail_base",
    "tail1",
    "tail2",
    "tail_end",
)
MARS_CANON_KPS: Tuple[str, ...] = (
    "nose",
    "left_ear",
    "right_ear",
    "neck",
    "left_hip",
    "right_hip",
    "tail_base",
)
MARS_CANON_EDGES: Tuple[Tuple[str, str], ...] = (
    ("nose", "left_ear"),
    ("nose", "right_ear"),
    ("left_ear", "neck"),
    ("right_ear", "neck"),
    ("neck", "left_hip"),
    ("neck", "right_hip"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
)
MARS_CANON_SYMS: Tuple[Tuple[str, str], ...] = (
    ("left_ear", "right_ear"),
    ("left_hip", "right_hip"),
)


def save_json_clean(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    try:
        path.chmod(0o644)
    except OSError:
        pass


def project_pose_dataset_keypoints(
    dataset: PoseDataset,
    target_kps: Sequence[str],
    *,
    edges: Sequence[Tuple[str, str]] = (),
    symmetry_pairs: Sequence[Tuple[str, str]] = (),
    keypoint_conversion: Optional[Dict[str, str]] = None,
) -> PoseDataset:
    """Subset (and optionally remap via ``{target_kp: source_kp}``) a PoseDataset."""
    out_frames: List[PoseFrame] = []
    for fr in dataset.frames:
        new_insts: List[PoseInstance] = []
        for inst in fr.instances:
            sub_kps: Dict[str, Any] = {}
            for tk in target_kps:
                sk = keypoint_conversion.get(tk, tk) if keypoint_conversion else tk
                pt = inst.keypoints.get(sk)
                if pt is not None and pt.is_valid:
                    sub_kps[tk] = pt
            if sub_kps:
                new_insts.append(
                    PoseInstance(
                        instance_name=inst.instance_name,
                        keypoints=sub_kps,
                        track_id=inst.track_id,
                        skeleton_name=inst.skeleton_name,
                        score=inst.score,
                        is_predicted=inst.is_predicted,
                    )
                )
        out_frames.append(
            PoseFrame(
                frame_index=fr.frame_index,
                instances=new_insts,
                image_path=fr.image_path,
                image_width=fr.image_width,
                image_height=fr.image_height,
                video_name=fr.video_name,
                source_image_path=fr.source_image_path,
            )
        )
    return PoseDataset(
        frames=out_frames,
        keypoints=list(target_kps),
        edges=list(edges),
        symmetry_pairs=list(symmetry_pairs),
        multi_animal=dataset.multi_animal,
        source_format=dataset.source_format,
    )


def evaluate_panoptic_subset(
    gt_ds: PoseDataset,
    pred_ds: PoseDataset,
    *,
    eval_keypoints: Sequence[str],
    symmetry_pairs: Sequence[Tuple[str, str]] = (),
    bbox_areas_by_frame: Optional[Dict[int, List[float]]] = None,
    pcutoff: float = 0.0,
    keypoint_conversion: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute exact SuperAnimal metrics (OKS mAP @ sigma=0.10 + strict 0.05, RMSE, p50, recall, swaps).

    Matches SuperAnimal Methods p. 19 and official ``pycocotools`` OKS
    (``exp(-d^2 / (2 * area * (2 * sigma)^2))`` with ``sigma = 0.10``):
    - OKS with per-keypoint sigma=0.10 (standard mouse protocol) AND strict sigma=0.05.
    - Evaluates strictly over visible ground-truth keypoints in ``eval_keypoints``.
    - Computes per-frame mean Euclidean error for paired statistical tests.
    """
    sub_gt = project_pose_dataset_keypoints(
        gt_ds, eval_keypoints, symmetry_pairs=symmetry_pairs
    )
    sub_pr = project_pose_dataset_keypoints(
        pred_ds,
        eval_keypoints,
        symmetry_pairs=symmetry_pairs,
        keypoint_conversion=keypoint_conversion,
    )
    schema = PoseSchema(
        version="1.0",
        keypoints=list(eval_keypoints),
        symmetry_pairs=list(symmetry_pairs),
    )

    rep_010 = evaluate_pose_predictions(
        sub_gt,
        sub_pr,
        pose_schema=schema,
        pcutoff=float(pcutoff),
        oks_sigma=0.10,
        pck_thresholds_px=(10.0,),
    )
    rep_005 = evaluate_pose_predictions(
        sub_gt,
        sub_pr,
        pose_schema=schema,
        pcutoff=float(pcutoff),
        oks_sigma=0.05,
        pck_thresholds_px=(10.0,),
    )

    # Compute exact COCO OKS mAP @ sigma=0.10 using official GT bbox areas when supplied,
    # plus per-frame Euclidean error vectors for Wilcoxon/bootstrap statistical tests.
    pred_by_f = {int(f.frame_index): f for f in sub_pr.frames}
    kp_sq_errs: List[float] = []
    kp_abs_errs: List[float] = []
    per_frame_err: Dict[str, float] = {}
    oks_scores_bbox: List[Tuple[float, float]] = []  # (pred_score, best_oks)
    total_gt_inst = 0
    matched_gt_inst = 0

    for fgt in sub_gt.frames:
        fi = int(fgt.frame_index)
        gt_list = list(fgt.instances)
        if not gt_list:
            continue
        total_gt_inst += len(gt_list)
        pred_frame = pred_by_f.get(fi)
        pr_list = list(pred_frame.instances) if pred_frame is not None else []
        areas = (
            bbox_areas_by_frame.get(fi, []) if bbox_areas_by_frame is not None else []
        )

        if not pr_list:
            per_frame_err[str(fi)] = 150.0
            continue

        # Match GT <-> Pred instances via Hungarian on mean shared keypoint distance.
        cost: List[List[Optional[float]]] = [
            [None] * len(pr_list) for _ in range(len(gt_list))
        ]
        for gi, g_inst in enumerate(gt_list):
            for pi, p_inst in enumerate(pr_list):
                ds = [
                    math.hypot(
                        float(g_inst.keypoints[k].x) - float(p_inst.keypoints[k].x),
                        float(g_inst.keypoints[k].y) - float(p_inst.keypoints[k].y),
                    )
                    for k in eval_keypoints
                    if k in g_inst.keypoints and k in p_inst.keypoints
                ]
                if ds:
                    cost[gi][pi] = float(np.mean(ds))

        pairs = solve_linear_assignment(cost)
        f_errs: List[float] = []
        matched_gt_set = set()
        for gi, pi in pairs:
            if cost[gi][pi] is None:
                continue
            matched_gt_set.add(gi)
            matched_gt_inst += 1
            g_inst = gt_list[gi]
            p_inst = pr_list[pi]
            area = (
                float(areas[gi])
                if gi < len(areas) and areas[gi] and float(areas[gi]) > 16.0
                else 0.0
            )
            if area <= 0.0:
                xs = [float(pt.x) for pt in g_inst.keypoints.values()]
                ys = [float(pt.y) for pt in g_inst.keypoints.values()]
                bw = max(16.0, (max(xs) - min(xs)) * 1.2)
                bh = max(16.0, (max(ys) - min(ys)) * 1.2)
                area = bw * bh

            oks_terms: List[float] = []
            for k in eval_keypoints:
                gpt = g_inst.keypoints.get(k)
                if gpt is None or not gpt.is_valid:
                    continue
                ppt = p_inst.keypoints.get(k)
                if ppt is None or not ppt.is_valid:
                    oks_terms.append(0.0)
                    continue
                d = math.hypot(float(gpt.x) - float(ppt.x), float(gpt.y) - float(ppt.y))
                kp_sq_errs.append(d * d)
                kp_abs_errs.append(d)
                f_errs.append(d)
                oks_terms.append(oks_from_squared_error(d * d, area, 0.10))
            if oks_terms:
                oks_scores_bbox.append(
                    (float(p_inst.score or 1.0), float(np.mean(oks_terms)))
                )

        if f_errs:
            per_frame_err[str(fi)] = round(float(np.mean(f_errs)), 4)
        else:
            per_frame_err[str(fi)] = 150.0

    # COCO AP across thresholds 0.50:0.05:0.95 using official GT bbox areas:
    bbox_ap_vals: List[float] = []
    bbox_ap50 = 0.0
    if total_gt_inst > 0 and oks_scores_bbox:
        oks_sorted = sorted(oks_scores_bbox, key=lambda item: item[0], reverse=True)
        for th in np.linspace(0.50, 0.95, 10):
            tps = np.array(
                [1.0 if oks_v >= float(th) else 0.0 for _sc, oks_v in oks_sorted],
                dtype=np.float64,
            )
            fps = 1.0 - tps
            tp_c = np.cumsum(tps)
            fp_c = np.cumsum(fps)
            rec = tp_c / float(total_gt_inst)
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
            # 101-point COCO interpolation
            ap_t = float(
                np.mean(
                    [
                        float(prec[rec >= r].max()) if np.any(rec >= r) else 0.0
                        for r in np.linspace(0.0, 1.0, 101)
                    ]
                )
            )
            bbox_ap_vals.append(ap_t)
            if abs(float(th) - 0.50) < 1e-4:
                bbox_ap50 = ap_t

    rmse_px = float(math.sqrt(np.mean(kp_sq_errs))) if kp_sq_errs else 999.0
    p50_px = float(np.median(kp_abs_errs)) if kp_abs_errs else 999.0
    p90_px = float(np.percentile(kp_abs_errs, 90)) if kp_abs_errs else 999.0
    pck10 = (
        float(np.mean([1.0 if e <= 10.0 else 0.0 for e in kp_abs_errs]))
        if kp_abs_errs
        else 0.0
    )

    return {
        "num_frames": len(sub_gt.frames),
        "total_gt_instances": int(total_gt_inst),
        "matched_gt_instances": int(matched_gt_inst),
        "instance_recall": round(
            float(matched_gt_inst) / float(max(1, total_gt_inst)), 4
        ),
        "rmse_px": round(rmse_px, 3),
        "p50_px": round(p50_px, 3),
        "p90_px": round(p90_px, 3),
        "pck10": round(pck10, 4),
        "oks_map_010": round(float(rep_010.oks_map), 4),
        "oks_ap50_010": round(float(rep_010.oks_ap50), 4),
        "bbox_oks_map_010": round(float(np.mean(bbox_ap_vals)), 4)
        if bbox_ap_vals
        else 0.0,
        "bbox_oks_ap50_010": round(float(bbox_ap50), 4),
        "oks_map_005": round(float(rep_005.oks_map), 4),
        "oks_ap50_005": round(float(rep_005.oks_ap50), 4),
        "swap_rate": round(float(rep_010.swap_rate), 4)
        if rep_010.swap_rate is not None
        else None,
        "per_frame_err": per_frame_err,
    }


def paired_bootstrap_ci(
    errs_a: Dict[str, float],
    errs_b: Dict[str, float],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap CI + Wilcoxon signed-rank p-value for ``errs_b - errs_a``."""
    keys = sorted(set(errs_a.keys()) & set(errs_b.keys()))
    if not keys:
        return {"n_pairs": 0}
    a = np.array([errs_a[k] for k in keys], dtype=np.float64)
    b = np.array([errs_b[k] for k in keys], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot,), dtype=np.float64)
    n = len(diff)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(np.mean(diff[idx]))
    p_val: Optional[float] = None
    try:
        from scipy.stats import wilcoxon

        nz = diff[np.abs(diff) > 1e-9]
        if len(nz) >= 5:
            p_val = float(wilcoxon(nz).pvalue)
    except Exception:
        p_val = None
    return {
        "n_pairs": int(n),
        "mean_delta_px": round(float(np.mean(diff)), 4),
        "median_delta_px": round(float(np.median(diff)), 4),
        "ci95_low_px": round(float(np.percentile(boots, 2.5)), 4),
        "ci95_high_px": round(float(np.percentile(boots, 97.5)), 4),
        "wilcoxon_p": None if p_val is None else float(f"{p_val:.4e}"),
    }


def strip_defined_masks(samples: Sequence[PoseSample]) -> List[PoseSample]:
    """Create a NoGradMask ablation copy where all 27 keypoints are treated as defined."""
    out: List[PoseSample] = []
    for s in samples:
        k_cnt = int(s.keypoints_xyv.shape[1])
        out.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=s.frame_index,
                keypoints_xyv=s.keypoints_xyv.copy(),
                is_negative=s.is_negative,
                source_group=s.source_group,
                image_rgb=s.image_rgb,
                instance_names=s.instance_names,
                metadata=dict(s.metadata),
                defined_mask=np.ones((k_cnt,), dtype=np.float32),
            )
        )
    return out


def make_bbox_area_lookup(samples: Sequence[PoseSample]) -> Dict[int, List[float]]:
    out: Dict[int, List[float]] = {}
    for s in samples:
        areas = s.metadata.get("areas") or []
        out[int(s.frame_index)] = [float(a or 0.0) for a in areas]
    return out


def run_cached_training(
    run_dir: Path,
    *,
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    schema: PoseSchema,
    config: FastPoseTrainConfig,
    label: str,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Train or load cached FastPose checkpoint + ONNX export."""
    ckpt_p = run_dir / "best.pt"
    onnx_p = run_dir / "best.onnx"
    summary_p = run_dir / "train_summary.json"
    if ckpt_p.is_file() and summary_p.is_file():
        summ = json.loads(summary_p.read_text(encoding="utf-8"))
        if not onnx_p.is_file():
            try:
                export_fastpose_onnx(ckpt_p, onnx_p)
            except Exception:
                pass
        print(
            f"[CACHE] {label}: reused {ckpt_p.name} ({summ.get('train_seconds', 0):.1f}s)",
            flush=True,
        )
        return ckpt_p, onnx_p, summ

    print(
        f"\n[TRAIN] {label}: n_tr={len(train_samples)} n_va={len(val_samples)} "
        f"bb={config.backbone} ep={config.epochs} bs={config.batch_size} "
        f"init={Path(config.init_weights).parent.name if config.init_weights else None} "
        f"replay={config.memory_replay}",
        flush=True,
    )
    t_run = time.perf_counter()

    def _log_ep(ep: int, total_ep: int, row: Dict[str, float]) -> None:
        dt = time.perf_counter() - t_run
        vl = row.get("val_loss")
        vr = row.get("val_rmse_px")
        extra = (
            f" val_loss={vl:.4f}" + (f" val_rmse={vr:.2f}px" if vr is not None else "")
            if vl is not None
            else ""
        )
        print(
            f"  [{label}] ep {ep:2d}/{total_ep} ({dt:5.1f}s) "
            f"lr={row['lr']:.2e} tr_loss={row['train_loss']:.4f}{extra}",
            flush=True,
        )

    res = train_fastpose(
        None,
        run_dir,
        config=config,
        pose_schema=schema,
        train_samples=train_samples,
        val_samples=val_samples,
        progress_callback=_log_ep,
    )
    summ = res.to_dict()
    print(
        f"[DONE ] {label}: {res.train_seconds:.1f}s | best_ep={res.best_epoch} "
        f"val_loss={res.best_val_loss:.4f} val_rmse={res.best_val_rmse_px}",
        flush=True,
    )
    return res.best_checkpoint, (res.onnx_path or onnx_p), summ


def evaluate_model_suite(
    weights_path: Path,
    *,
    backend: str,
    device: str,
    iid_samples: Sequence[PoseSample],
    iid_gt: PoseDataset,
    iid_areas: Dict[int, List[float]],
    of_samples: Sequence[PoseSample],
    of_gt: PoseDataset,
    of_areas: Dict[int, List[float]],
    tm_test_samples: Sequence[PoseSample],
    tm_test_gt: PoseDataset,
    tm_test_areas: Dict[int, List[float]],
    tm_all_samples: Sequence[PoseSample],
    tm_all_gt: PoseDataset,
    tm_all_areas: Dict[int, List[float]],
    mars_eval_samples: Optional[Sequence[PoseSample]] = None,
    mars_eval_gt: Optional[PoseDataset] = None,
    mars_frame_meta: Optional[Dict[int, Dict[str, Any]]] = None,
    spatial_pyramid_scales: Optional[Sequence[float]] = None,
    inference_scale: float = 1.0,
    center_threshold: float = 0.25,
    kp_threshold: float = 0.10,
    eval_mars_fn=None,
    mars_schema: Optional[PoseSchema] = None,
) -> Dict[str, Any]:
    """Run zero-shot / fine-tuned evaluation across IID, DLC-Openfield, TriMouse, and Caltech MARS."""
    pred = FastPosePredictor(
        weights_path,
        backend=backend,
        device=device,
        ort_provider="cpu" if backend == "onnx" else "auto",
        center_threshold=center_threshold,
        kp_threshold=kp_threshold,
        nms_radius_px=4.5,
        exclusive_assignment="hungarian",
        pose_nms_oks=0.70,
        spatial_pyramid_scales=spatial_pyramid_scales,
        inference_scale=inference_scale,
    )
    out: Dict[str, Any] = {}

    # 1. IID 11-dataset test (200 frames, 27 kps)
    iid_pds, iid_t = pred.predict_samples(iid_samples, batch_size=8)
    out["iid_11lab_27kp"] = evaluate_panoptic_subset(
        iid_gt,
        iid_pds,
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        bbox_areas_by_frame=iid_areas,
    )
    out["iid_fps_b8"] = round(float(iid_t["fps"]), 2)

    # 2. OOD 1: DLC-Openfield (54 test frames, 4 kps + 23 unannotated drop rate)
    of_pds, of_t = pred.predict_samples(of_samples, batch_size=8)
    out["ood_dlc_openfield"] = evaluate_panoptic_subset(
        of_gt,
        of_pds,
        eval_keypoints=OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    unann_23 = [k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(OPENFIELD_KPS)]
    out["ood_dlc_openfield_unann23_drop"] = compute_keypoint_drop_rate(
        of_pds, score_threshold=0.10, keypoints=unann_23
    )
    out["ood_dlc_openfield_fps_b8"] = round(float(of_t["fps"]), 2)

    # 3. OOD 2: TriMouse (official 9 test frames = 27 mice + full 161 frames = 483 mice)
    tm_test_pds, _ = pred.predict_samples(tm_test_samples, batch_size=8)
    out["ood_trimouse_test9"] = evaluate_panoptic_subset(
        tm_test_gt,
        tm_test_pds,
        eval_keypoints=TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_test_areas,
    )
    tm_all_pds, tm_t = pred.predict_samples(tm_all_samples, batch_size=8)
    out["ood_trimouse_all161"] = evaluate_panoptic_subset(
        tm_all_gt,
        tm_all_pds,
        eval_keypoints=TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_all_areas,
    )
    out["ood_trimouse_fps_b8"] = round(float(tm_t["fps"]), 2)

    # 4. OOD 3: Caltech MARS (mars_eval_400: 200 frames / 400 mice, 7 kps)
    if (
        mars_eval_samples is not None
        and mars_eval_gt is not None
        and mars_frame_meta is not None
        and eval_mars_fn is not None
        and mars_schema is not None
    ):
        mars_pds_27, mars_t = pred.predict_samples(mars_eval_samples, batch_size=8)
        mars_pds_7 = project_pose_dataset_keypoints(
            mars_pds_27,
            MARS_CANON_KPS,
            edges=MARS_CANON_EDGES,
            symmetry_pairs=MARS_CANON_SYMS,
        )
        m_ev = eval_mars_fn(
            mars_eval_gt, mars_pds_7, mars_frame_meta, mars_schema, pcutoff=kp_threshold
        )
        m_ev_010 = evaluate_panoptic_subset(
            mars_eval_gt,
            mars_pds_7,
            eval_keypoints=MARS_CANON_KPS,
            symmetry_pairs=MARS_CANON_SYMS,
        )
        unann_20 = [
            k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(MARS_CANON_KPS)
        ]
        out["ood_caltech_mars_400"] = {
            "overall_strict_005": m_ev["overall"],
            "overall_010": {k: v for k, v in m_ev_010.items() if k != "per_frame_err"},
            "by_regime": m_ev["by_regime"],
            "by_contact": m_ev["by_contact"],
            "by_strain": m_ev["by_strain"],
            "per_frame_mean_err": m_ev["per_frame_mean_err"],
            "unann20_drop": compute_keypoint_drop_rate(
                mars_pds_27, score_threshold=0.10, keypoints=unann_20
            ),
            "fps_b8": round(float(mars_t["fps"]), 2),
        }

    return out


def strip_per_frame_for_summary(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        k: v for k, v in d.items() if k not in {"per_frame_err", "per_frame_mean_err"}
    }


def anonymize_gt_dataset(
    gt_ds: PoseDataset, target_kps: Sequence[str]
) -> Tuple[PoseDataset, Dict[str, str]]:
    """Replace keypoint names with anonymous labels ``anon_0..anon_K`` to test auto vocab matching."""
    anon_map = {f"anon_{i}": kp for i, kp in enumerate(target_kps)}
    rev = {kp: f"anon_{i}" for i, kp in enumerate(target_kps)}
    frames: List[PoseFrame] = []
    for fr in gt_ds.frames:
        insts: List[PoseInstance] = []
        for inst in fr.instances:
            akps = {
                rev[k]: pt
                for k, pt in inst.keypoints.items()
                if k in rev and pt.is_valid
            }
            if akps:
                insts.append(
                    PoseInstance(
                        instance_name=inst.instance_name,
                        keypoints=akps,
                        track_id=inst.track_id,
                        is_predicted=False,
                    )
                )
        frames.append(
            PoseFrame(
                frame_index=fr.frame_index,
                instances=insts,
                image_path=fr.image_path,
                image_width=fr.image_width,
                image_height=fr.image_height,
            )
        )
    return (
        PoseDataset(
            frames=frames,
            keypoints=[f"anon_{i}" for i in range(len(target_kps))],
            multi_animal=gt_ds.multi_animal,
        ),
        anon_map,
    )


def profile_ort_cpu_fps(
    onnx_path: Path, rgbs: Sequence[np.ndarray], *, repeats: int = 3
) -> Dict[str, Any]:
    """Measure 4 P-core ONNX Runtime CPU b=1 and b=8 FPS."""
    pred = FastPosePredictor(
        onnx_path,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        center_threshold=0.25,
        kp_threshold=0.10,
    )
    sample_rgbs = list(rgbs[:40])
    _ = pred.predict_batch_rgb(sample_rgbs[:1])
    b1_runs: List[float] = []
    b8_runs: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for img in sample_rgbs:
            _ = pred.predict_batch_rgb([img])
        b1_runs.append(len(sample_rgbs) / max(1e-9, time.perf_counter() - t0))

        t1 = time.perf_counter()
        for s in range(0, len(sample_rgbs), 8):
            _ = pred.predict_batch_rgb(sample_rgbs[s : s + 8])
        b8_runs.append(len(sample_rgbs) / max(1e-9, time.perf_counter() - t1))
    return {
        "size_mb": round(float(onnx_path.stat().st_size) / (1024.0 * 1024.0), 3),
        "fps_b1_mean": round(float(np.mean(b1_runs)), 2),
        "fps_b1_std": round(float(np.std(b1_runs)), 2),
        "fps_b8_mean": round(float(np.mean(b8_runs)), 2),
        "fps_b8_std": round(float(np.std(b8_runs)), 2),
    }


def run_video_adaptation_experiments(
    *,
    work_dir: Path,
    sm_r18_ckpt: Path,
    sm_r18_onnx: Path,
    zs_r18: Dict[str, Any],
    of_tr_shuf: Sequence[PoseSample],
    of_te: Sequence[PoseSample],
    of_te_gt: PoseDataset,
    of_areas: Dict[int, List[float]],
    unann_23: Sequence[str],
    mars_train_pool: Optional[Sequence[PoseSample]],
    mars_eval_samples: Optional[Sequence[PoseSample]],
    mars_eval_gt: Optional[PoseDataset],
    mars_frame_meta: Optional[Dict[int, Dict[str, Any]]],
    eval_mars_fn: Optional[Any],
    mars_schema: Optional[PoseSchema],
    train_device: str,
) -> Dict[str, Any]:
    """Experiment E: Unsupervised Test-Time Video / Domain Adaptation (Zero Target Labels)."""
    print(
        "\n[EVAL] Experiment E: Unsupervised Test-Time Adaptation (Zero Target Labels)...",
        flush=True,
    )
    va_results: Dict[str, Any] = {}

    # E1: Unsupervised domain adaptation on 150 unlabeled DLC-Openfield train frames -> eval on held-out 54 test frames!
    of_unlab_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in of_tr_shuf[:150]
    ]
    of_adapt_dir = work_dir / "video_adapt_openfield"
    if not (of_adapt_dir / "adapted.onnx").is_file():
        of_ad_summ = adapt_fastpose_to_video(
            sm_r18_ckpt,
            of_unlab_rgbs,
            of_adapt_dir,
            conf_threshold=0.55,
            center_threshold=0.45,
            kp_threshold=0.10,
            epochs=3,
            max_steps=200,
            batch_size=8,
            lr=3.0e-5,
            anchor_weight=0.05,
            flip_tta=True,
            calibrate_scale=True,
            device=train_device,
            export_onnx=True,
            seed=42,
        )
    else:
        of_ad_summ = json.loads(
            (of_adapt_dir / "adapt_summary.json").read_text(encoding="utf-8")
        )
    p_of_ad = FastPosePredictor(
        of_adapt_dir / "adapted.onnx",
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        center_threshold=0.25,
        kp_threshold=0.10,
    )
    pds_of_ad, _ = p_of_ad.predict_samples(of_te, batch_size=8)
    ev_of_ad = evaluate_panoptic_subset(
        of_te_gt,
        pds_of_ad,
        eval_keypoints=OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    drop_of_ad = compute_keypoint_drop_rate(
        pds_of_ad, score_threshold=0.10, keypoints=unann_23
    )
    va_results["dlc_openfield_unsupervised"] = {
        "adapt_summary": {
            k: v
            for k, v in of_ad_summ.items()
            if "checkpoint" not in k and "onnx" not in k
        },
        "before_zero_shot": strip_per_frame_for_summary(zs_r18["ood_dlc_openfield"]),
        "after_unsupervised_adapt": strip_per_frame_for_summary(ev_of_ad),
        "after_unann23_drop": drop_of_ad,
        "stat": paired_bootstrap_ci(
            zs_r18["ood_dlc_openfield"]["per_frame_err"], ev_of_ad["per_frame_err"]
        ),
    }
    print(
        f"[VADAPT OF] Before RMSE={zs_r18['ood_dlc_openfield']['rmse_px']:.2f} mAP10={zs_r18['ood_dlc_openfield']['bbox_oks_map_010']:.3f} -> "
        f"After RMSE={ev_of_ad['rmse_px']:.2f} mAP10={ev_of_ad['bbox_oks_map_010']:.3f} "
        f"(scale={of_ad_summ.get('calibrated_teacher_scale')}, drop23={drop_of_ad['mean_dropped_per_instance']:.2f}, {of_ad_summ['adapt_seconds']:.1f}s)",
        flush=True,
    )

    # E2: Unsupervised multi-animal domain adaptation on 150 unlabeled Caltech MARS pool frames -> eval on mars_eval_400!
    if (
        mars_train_pool is not None
        and mars_eval_samples is not None
        and mars_eval_gt is not None
        and mars_frame_meta is not None
        and eval_mars_fn is not None
        and mars_schema is not None
    ):
        mars_unlab_rgbs = [
            (
                np.asarray(s.image_rgb, dtype=np.uint8)
                if s.image_rgb is not None
                else cv2.cvtColor(
                    cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
                )
            )
            for s in mars_train_pool[:150]
        ]
        mars_adapt_dir = work_dir / "video_adapt_mars"
        if not (mars_adapt_dir / "adapted.onnx").is_file():
            mars_ad_summ = adapt_fastpose_to_video(
                sm_r18_ckpt,
                mars_unlab_rgbs,
                mars_adapt_dir,
                conf_threshold=0.55,
                center_threshold=0.45,
                kp_threshold=0.10,
                epochs=3,
                max_steps=200,
                batch_size=8,
                lr=3.0e-5,
                anchor_weight=0.05,
                flip_tta=True,
                calibrate_scale=True,
                device=train_device,
                export_onnx=True,
                seed=42,
            )
        else:
            mars_ad_summ = json.loads(
                (mars_adapt_dir / "adapt_summary.json").read_text(encoding="utf-8")
            )
        p_mars_ad = FastPosePredictor(
            mars_adapt_dir / "adapted.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            center_threshold=0.25,
            kp_threshold=0.10,
        )
        pds_m_ad27, _ = p_mars_ad.predict_samples(mars_eval_samples, batch_size=8)
        pds_m_ad7 = project_pose_dataset_keypoints(
            pds_m_ad27,
            MARS_CANON_KPS,
            edges=MARS_CANON_EDGES,
            symmetry_pairs=MARS_CANON_SYMS,
        )
        ev_m_ad = eval_mars_fn(
            mars_eval_gt, pds_m_ad7, mars_frame_meta, mars_schema, pcutoff=0.10
        )
        ev_m_ad_010 = evaluate_pose_predictions(
            mars_eval_gt,
            pds_m_ad7,
            oks_sigma=0.10,
            pck_thresholds_px=(10.0,),
            pcutoff=0.10,
        )
        va_results["caltech_mars_unsupervised"] = {
            "adapt_summary": {
                k: v
                for k, v in mars_ad_summ.items()
                if "checkpoint" not in k and "onnx" not in k
            },
            "before_zero_shot": {
                "overall_strict_005": zs_r18["ood_caltech_mars_400"][
                    "overall_strict_005"
                ],
                "overall_010": zs_r18["ood_caltech_mars_400"]["overall_010"],
            },
            "after_unsupervised_adapt": {
                "overall_strict_005": ev_m_ad["overall"],
                "overall_010": {
                    "oks_map_010": round(float(ev_m_ad_010.oks_map), 4),
                    "oks_ap50_010": round(float(ev_m_ad_010.oks_ap50), 4),
                    "swap_rate": round(float(ev_m_ad_010.swap_rate), 4),
                },
            },
            "stat": paired_bootstrap_ci(
                {
                    str(k): v
                    for k, v in zs_r18["ood_caltech_mars_400"][
                        "per_frame_mean_err"
                    ].items()
                },
                {str(k): v for k, v in ev_m_ad["per_frame_mean_err"].items()},
            ),
        }
        print(
            f"[VADAPT MARS] Before RMSE={zs_r18['ood_caltech_mars_400']['overall_strict_005']['rmse_px']:.2f} "
            f"AP50(0.10)={zs_r18['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f} -> "
            f"After RMSE={ev_m_ad['overall']['rmse_px']:.2f} AP50(0.10)={float(ev_m_ad_010.oks_ap50):.3f} "
            f"(scale={mars_ad_summ.get('calibrated_teacher_scale')}, {mars_ad_summ['adapt_seconds']:.1f}s)",
            flush=True,
        )

    # E3: Unsupervised video smoothness (Jitter & Convex Hull CV) on continuous real video!
    vid_clip = Path(
        "output/two_mice_keypoint_tracking_eval/arena_explore/arena_explore.mp4"
    )
    if vid_clip.is_file():
        cap = cv2.VideoCapture(str(vid_clip))
        clip_rgbs: List[np.ndarray] = []
        while len(clip_rgbs) < 120:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            clip_rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(clip_rgbs) >= 20:
            clip_samples = [
                PoseSample(
                    image_path=None,
                    frame_index=i,
                    keypoints_xyv=np.zeros((0, 27, 3), dtype=np.float32),
                    image_rgb=rgb,
                )
                for i, rgb in enumerate(clip_rgbs)
            ]
            p_raw = FastPosePredictor(
                sm_r18_onnx,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.25,
                kp_threshold=0.10,
            )
            pds_clip_before, _ = p_raw.predict_samples(clip_samples, batch_size=8)
            jit_before = compute_pose_jitter_score(
                pds_clip_before, score_threshold=0.10
            )
            hull_before = compute_convex_hull_area_stability(
                pds_clip_before, score_threshold=0.10
            )

            clip_adapt_dir = work_dir / "video_adapt_arena_clip"
            if not (clip_adapt_dir / "adapted.onnx").is_file():
                clip_ad_summ = adapt_fastpose_to_video(
                    sm_r18_ckpt,
                    clip_rgbs,
                    clip_adapt_dir,
                    conf_threshold=0.50,
                    center_threshold=0.40,
                    kp_threshold=0.10,
                    epochs=3,
                    max_steps=150,
                    batch_size=8,
                    lr=3.0e-5,
                    anchor_weight=0.05,
                    flip_tta=True,
                    calibrate_scale=True,
                    device=train_device,
                    export_onnx=True,
                    seed=42,
                )
            else:
                clip_ad_summ = json.loads(
                    (clip_adapt_dir / "adapt_summary.json").read_text(encoding="utf-8")
                )
            p_clip_ad = FastPosePredictor(
                clip_adapt_dir / "adapted.onnx",
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.25,
                kp_threshold=0.10,
            )
            pds_clip_after, _ = p_clip_ad.predict_samples(clip_samples, batch_size=8)
            jit_after = compute_pose_jitter_score(pds_clip_after, score_threshold=0.10)
            hull_after = compute_convex_hull_area_stability(
                pds_clip_after, score_threshold=0.10
            )
            va_results["arena_explore_video_smoothness"] = {
                "num_frames": len(clip_rgbs),
                "adapt_seconds": clip_ad_summ["adapt_seconds"],
                "calibrated_teacher_scale": clip_ad_summ.get(
                    "calibrated_teacher_scale"
                ),
                "before_jitter": jit_before,
                "after_jitter": jit_after,
                "before_convex_hull": hull_before,
                "after_convex_hull": hull_after,
            }
            print(
                f"[VADAPT CLIP] Jitter {jit_before['jitter_mean_px']:.3f} -> {jit_after['jitter_mean_px']:.3f} px | "
                f"Hull CV {hull_before['area_cv']:.4f} -> {hull_after['area_cv']:.4f}",
                flush=True,
            )

    return va_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SuperAnimal-TopViewMouse-5K + Caltech MARS FastPose v2.3 benchmark"
    )
    parser.add_argument(
        "--tvm-root",
        type=Path,
        default=Path("output/superanimal_tvm5k/TopViewMouse5K_20240913"),
    )
    parser.add_argument(
        "--mars-root",
        type=Path,
        default=Path("output/caltech_mars_top"),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("output/fastpose_superanimal_bench"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("paper/annolid_fastpose/superanimal_tvm5k_fastpose_results.json"),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs-pretrain", type=int, default=10)
    parser.add_argument("--kp-stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--only-video-adapt",
        action="store_true",
        help="Skip cached Experiments A-D & F and only re-run Experiment E (video adaptation).",
    )
    args = parser.parse_args()

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    if args.device == "auto":
        train_device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        train_device = str(args.device)
    print(
        f"[INFO] SuperAnimal FastPose v2.3 benchmark | train_device={train_device}",
        flush=True,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    if args.out_json.is_file():
        try:
            results = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    # ------------------------------------------------------------------
    # 0. Load TopViewMouse-5K exact leave-one-out splits + Caltech MARS
    # ------------------------------------------------------------------
    tr_json = args.tvm_root / "annotations" / "train.json"
    te_json = args.tvm_root / "annotations" / "test.json"
    im_dir = args.tvm_root / "images"

    loo_tr, schema_27, _ = load_panoptic_coco_samples(
        tr_json, im_dir, exclude_datasets=EXCLUDED_OOD
    )
    loo_te, _, loo_te_gt = load_panoptic_coco_samples(
        te_json, im_dir, exclude_datasets=EXCLUDED_OOD
    )
    of_tr, _, _ = load_panoptic_coco_samples(
        tr_json, im_dir, include_datasets=[OOD_OPENFIELD]
    )
    of_te, _, of_te_gt = load_panoptic_coco_samples(
        te_json, im_dir, include_datasets=[OOD_OPENFIELD]
    )
    tm_tr, _, _ = load_panoptic_coco_samples(
        tr_json, im_dir, include_datasets=[OOD_TRIMOUSE]
    )
    tm_te, _, tm_te_gt = load_panoptic_coco_samples(
        te_json, im_dir, include_datasets=[OOD_TRIMOUSE]
    )
    # Combined 161-frame TriMouse OOD evaluation set (483 mice!) for zero-shot statistical power:
    tm_all_samples = list(tm_tr) + list(tm_te)
    tm_all_gt = PoseDataset(
        frames=list(
            load_panoptic_coco_samples(
                tr_json, im_dir, include_datasets=[OOD_TRIMOUSE]
            )[2].frames
        )
        + list(tm_te_gt.frames),
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )

    iid_areas = make_bbox_area_lookup(loo_te)
    of_areas = make_bbox_area_lookup(of_te)
    tm_test_areas = make_bbox_area_lookup(tm_te)
    tm_all_areas = make_bbox_area_lookup(tm_all_samples)

    # Optional external 14th dataset: Caltech MARS (mars_eval_400 + leak-free train pool)
    mars_eval_samples = None
    mars_eval_gt = None
    mars_frame_meta = None
    mars_train_pool = None
    mars_val_samples = None
    mars_schema = None
    eval_mars_fn = None
    if (args.mars_root / "mars_eval_400").is_dir():
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import benchmark_fastpose_mars as mars_mod

        mars_schema = mars_mod.make_mars_schema()
        mars_eval_samples, mars_eval_gt, mars_frame_meta = mars_mod.load_mars_eval_400(
            args.mars_root
        )
        eval_idx = {int(s.frame_index) for s in mars_eval_samples}
        pool = mars_mod.sample_leakfree_mars_pool(
            args.mars_root, n_total=448, eval_indices=eval_idx, guard_band=15, seed=42
        )
        mars_val_samples = pool[:48]
        mars_train_pool = pool[48:]
        eval_mars_fn = mars_mod.evaluate_mars_predictions
        print(
            f"[INFO] Loaded external Caltech MARS: eval={len(mars_eval_samples)} "
            f"pool_train={len(mars_train_pool)} pool_val={len(mars_val_samples)}",
            flush=True,
        )

    if args.only_video_adapt:
        sm_r18_ckpt = args.work_dir / "supermouse_v23_r18" / "best.pt"
        sm_r18_onnx = args.work_dir / "supermouse_v23_r18" / "best.onnx"
        zs_r18 = results["zero_shot"]["supermouse_v23_r18"]
        rng_of = random.Random(42)
        of_tr_shuf = list(of_tr)
        rng_of.shuffle(of_tr_shuf)
        unann_23 = [
            k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(OPENFIELD_KPS)
        ]
        results["video_adaptation"] = run_video_adaptation_experiments(
            work_dir=args.work_dir,
            sm_r18_ckpt=sm_r18_ckpt,
            sm_r18_onnx=sm_r18_onnx,
            zs_r18=zs_r18,
            of_tr_shuf=of_tr_shuf,
            of_te=of_te,
            of_te_gt=of_te_gt,
            of_areas=of_areas,
            unann_23=unann_23,
            mars_train_pool=mars_train_pool,
            mars_eval_samples=mars_eval_samples,
            mars_eval_gt=mars_eval_gt,
            mars_frame_meta=mars_frame_meta,
            eval_mars_fn=eval_mars_fn,
            mars_schema=mars_schema,
            train_device=train_device,
        )
        save_json_clean(args.out_json, results)
        print("\n[DONE] Experiment E (video adaptation) updated!", flush=True)
        return

    results["protocol"] = {
        "dataset": "SuperAnimal-TopViewMouse-5K (V2, 2024-09-13)",
        "doi": "10.5281/zenodo.13757509",
        "paper_ref": "Ye et al., Nature Communications 2024 (arXiv:2203.07436)",
        "pretrain_corpus_loo": {
            "num_datasets": 11,
            "excluded_ood": list(EXCLUDED_OOD),
            "train_images": len(loo_tr),
            "iid_test_images": len(loo_te),
            "num_keypoints": 27,
        },
        "ood_benchmarks": {
            "dlc_openfield": {"train": len(of_tr), "test": len(of_te), "kps": 4},
            "trimouse": {
                "train": len(tm_tr),
                "test": len(tm_te),
                "all_ood": len(tm_all_samples),
                "kps": 11,
                "mice_per_frame": 3,
            },
            "caltech_mars_external": {
                "eval_frames": len(mars_eval_samples) if mars_eval_samples else 0,
                "eval_mice": 400 if mars_eval_samples else 0,
                "kps": 7,
                "mice_per_frame": 2,
            },
        },
        "input_size": [192, 256],
        "kp_stride": int(args.kp_stride),
        "epochs_pretrain": int(args.epochs_pretrain),
        "train_device": train_device,
    }
    results.setdefault("pretraining", {})
    results.setdefault("zero_shot", {})
    results.setdefault("vocab_matching", {})
    results.setdefault("spatial_pyramid", {})
    results.setdefault("few_shot_openfield", {})
    results.setdefault("few_shot_trimouse", {})
    results.setdefault("few_shot_mars", {})
    results.setdefault("video_adaptation", {})
    results.setdefault("quantization_edge", {})
    results.setdefault("statistical_tests", {})
    save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment A: Panoptic Pretraining + Keypoint Gradient Masking Ablation
    # ------------------------------------------------------------------
    panoptic_aug = PoseAugmentConfig(
        enabled=True,
        auto_orient=False,
        rotation_deg=180.0,
        scale_range=(0.72, 1.32),
        translate_frac=0.10,
        hflip_prob=0.5,
        vflip_prob=0.5,
        brightness_jitter=0.25,
        contrast_jitter=0.25,
        gamma_jitter=0.25,
        noise_std=6.0,
        blur_prob=0.15,
        cutout_prob=0.18,
    )

    sm_r18_ckpt, sm_r18_onnx, sm_r18_summ = run_cached_training(
        args.work_dir / "supermouse_v23_r18",
        train_samples=loo_tr,
        val_samples=loo_te,
        schema=schema_27,
        config=FastPoseTrainConfig(
            variant="small",
            backbone="resnet18",
            pretrained=True,
            mode="multi",
            input_size=(192, 256),
            kp_stride=int(args.kp_stride),
            epochs=int(args.epochs_pretrain),
            batch_size=int(args.batch_size),
            lr=2.0e-3,
            backbone_lr_mult=0.30,
            warmup_epochs=2,
            ema_decay=0.99,
            ema_every=2,
            device=train_device,
            seed=int(args.seed),
            augment=panoptic_aug,
            auto_orient_augment=False,
            balanced_group_sampling=True,
            balanced_group_power=0.5,
            center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
            val_interval=max(1, int(args.epochs_pretrain) // 4),
        ),
        label="SuperMouse-v2.3-r18 (GradMask=ON)",
    )

    nogm_tr = strip_defined_masks(loo_tr)
    nogm_te = strip_defined_masks(loo_te)
    nogm_ckpt, nogm_onnx, nogm_summ = run_cached_training(
        args.work_dir / "supermouse_v23_r18_nogradmask",
        train_samples=nogm_tr,
        val_samples=nogm_te,
        schema=schema_27,
        config=FastPoseTrainConfig(
            variant="small",
            backbone="resnet18",
            pretrained=True,
            mode="multi",
            input_size=(192, 256),
            kp_stride=int(args.kp_stride),
            epochs=int(args.epochs_pretrain),
            batch_size=int(args.batch_size),
            lr=2.0e-3,
            backbone_lr_mult=0.30,
            warmup_epochs=2,
            ema_decay=0.99,
            ema_every=2,
            device=train_device,
            seed=int(args.seed),
            augment=panoptic_aug,
            auto_orient_augment=False,
            balanced_group_sampling=True,
            balanced_group_power=0.5,
            center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
            val_interval=max(1, int(args.epochs_pretrain) // 4),
        ),
        label="SuperMouse-NoGradMask-r18 (GradMask=OFF)",
    )

    sm_sn_ckpt, sm_sn_onnx, sm_sn_summ = run_cached_training(
        args.work_dir / "supermouse_v23_shufflenet",
        train_samples=loo_tr,
        val_samples=loo_te,
        schema=schema_27,
        config=FastPoseTrainConfig(
            variant="nano",
            backbone="shufflenet_v2",
            pretrained=True,
            mode="multi",
            input_size=(192, 256),
            kp_stride=int(args.kp_stride),
            epochs=int(args.epochs_pretrain),
            batch_size=int(args.batch_size),
            lr=2.5e-3,
            backbone_lr_mult=0.40,
            warmup_epochs=2,
            ema_decay=0.99,
            ema_every=2,
            device=train_device,
            seed=int(args.seed),
            augment=panoptic_aug,
            auto_orient_augment=False,
            balanced_group_sampling=True,
            balanced_group_power=0.5,
            center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
            val_interval=max(1, int(args.epochs_pretrain) // 4),
        ),
        label="SuperMouse-v2.3-shufflenet (0.56M, GradMask=ON)",
    )

    results["pretraining"] = {
        "supermouse_v23_r18": {
            "num_parameters": int(sm_r18_summ["num_parameters"]),
            "train_seconds": round(float(sm_r18_summ["train_seconds"]), 2),
            "best_epoch": int(sm_r18_summ["best_epoch"]),
            "grad_mask": True,
        },
        "supermouse_v23_r18_nogradmask": {
            "num_parameters": int(nogm_summ["num_parameters"]),
            "train_seconds": round(float(nogm_summ["train_seconds"]), 2),
            "best_epoch": int(nogm_summ["best_epoch"]),
            "grad_mask": False,
        },
        "supermouse_v23_shufflenet": {
            "num_parameters": int(sm_sn_summ["num_parameters"]),
            "train_seconds": round(float(sm_sn_summ["train_seconds"]), 2),
            "best_epoch": int(sm_sn_summ["best_epoch"]),
            "grad_mask": True,
        },
    }
    save_json_clean(args.out_json, results)

    # Zero-shot evaluation for all 3 panoptic models (ONNX FP32 on CPU for exact parity)
    print(
        "\n[EVAL] Zero-shot OOD evaluation across IID + DLC-Openfield + TriMouse + Caltech MARS...",
        flush=True,
    )
    zs_r18 = evaluate_model_suite(
        sm_r18_onnx,
        backend="onnx",
        device="cpu",
        iid_samples=loo_te,
        iid_gt=loo_te_gt,
        iid_areas=iid_areas,
        of_samples=of_te,
        of_gt=of_te_gt,
        of_areas=of_areas,
        tm_test_samples=tm_te,
        tm_test_gt=tm_te_gt,
        tm_test_areas=tm_test_areas,
        tm_all_samples=tm_all_samples,
        tm_all_gt=tm_all_gt,
        tm_all_areas=tm_all_areas,
        mars_eval_samples=mars_eval_samples,
        mars_eval_gt=mars_eval_gt,
        mars_frame_meta=mars_frame_meta,
        eval_mars_fn=eval_mars_fn,
        mars_schema=mars_schema,
    )
    zs_nogm = evaluate_model_suite(
        nogm_onnx,
        backend="onnx",
        device="cpu",
        iid_samples=loo_te,
        iid_gt=loo_te_gt,
        iid_areas=iid_areas,
        of_samples=of_te,
        of_gt=of_te_gt,
        of_areas=of_areas,
        tm_test_samples=tm_te,
        tm_test_gt=tm_te_gt,
        tm_test_areas=tm_test_areas,
        tm_all_samples=tm_all_samples,
        tm_all_gt=tm_all_gt,
        tm_all_areas=tm_all_areas,
        mars_eval_samples=mars_eval_samples,
        mars_eval_gt=mars_eval_gt,
        mars_frame_meta=mars_frame_meta,
        eval_mars_fn=eval_mars_fn,
        mars_schema=mars_schema,
    )
    zs_sn = evaluate_model_suite(
        sm_sn_onnx,
        backend="onnx",
        device="cpu",
        iid_samples=loo_te,
        iid_gt=loo_te_gt,
        iid_areas=iid_areas,
        of_samples=of_te,
        of_gt=of_te_gt,
        of_areas=of_areas,
        tm_test_samples=tm_te,
        tm_test_gt=tm_te_gt,
        tm_test_areas=tm_test_areas,
        tm_all_samples=tm_all_samples,
        tm_all_gt=tm_all_gt,
        tm_all_areas=tm_all_areas,
        mars_eval_samples=mars_eval_samples,
        mars_eval_gt=mars_eval_gt,
        mars_frame_meta=mars_frame_meta,
        eval_mars_fn=eval_mars_fn,
        mars_schema=mars_schema,
    )

    results["zero_shot"] = {
        "supermouse_v23_r18": zs_r18,
        "supermouse_v23_r18_nogradmask": zs_nogm,
        "supermouse_v23_shufflenet": zs_sn,
    }
    results["statistical_tests"]["gradmask_vs_nogradmask_iid"] = paired_bootstrap_ci(
        zs_nogm["iid_11lab_27kp"]["per_frame_err"],
        zs_r18["iid_11lab_27kp"]["per_frame_err"],
    )
    results["statistical_tests"]["gradmask_vs_nogradmask_openfield"] = (
        paired_bootstrap_ci(
            zs_nogm["ood_dlc_openfield"]["per_frame_err"],
            zs_r18["ood_dlc_openfield"]["per_frame_err"],
        )
    )
    results["statistical_tests"]["gradmask_vs_nogradmask_trimouse161"] = (
        paired_bootstrap_ci(
            zs_nogm["ood_trimouse_all161"]["per_frame_err"],
            zs_r18["ood_trimouse_all161"]["per_frame_err"],
        )
    )
    if "ood_caltech_mars_400" in zs_r18 and "ood_caltech_mars_400" in zs_nogm:
        results["statistical_tests"]["gradmask_vs_nogradmask_mars400"] = (
            paired_bootstrap_ci(
                {
                    str(k): v
                    for k, v in zs_nogm["ood_caltech_mars_400"][
                        "per_frame_mean_err"
                    ].items()
                },
                {
                    str(k): v
                    for k, v in zs_r18["ood_caltech_mars_400"][
                        "per_frame_mean_err"
                    ].items()
                },
            )
        )
    save_json_clean(args.out_json, results)

    for tag, d in [("r18+GM", zs_r18), ("r18-noGM", zs_nogm), ("shuff+GM", zs_sn)]:
        print(
            f"[ZS {tag:8s}] IID RMSE={d['iid_11lab_27kp']['rmse_px']:.2f} mAP10={d['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
            f"OF RMSE={d['ood_dlc_openfield']['rmse_px']:.2f} mAP10={d['ood_dlc_openfield']['bbox_oks_map_010']:.3f} | "
            f"Tri161 RMSE={d['ood_trimouse_all161']['rmse_px']:.2f} mAP10={d['ood_trimouse_all161']['bbox_oks_map_010']:.3f} Rec={d['ood_trimouse_all161']['instance_recall']:.3f}"
            + (
                f" | MARS400 RMSE={d['ood_caltech_mars_400']['overall_strict_005']['rmse_px']:.2f} "
                f"AP50(0.10)={d['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f}"
                if "ood_caltech_mars_400" in d
                else ""
            ),
            flush=True,
        )

    # ------------------------------------------------------------------
    # Experiment B: Automatic Two-Stage Hungarian Keypoint Vocabulary Matching
    # ------------------------------------------------------------------
    print(
        "\n[EVAL] Experiment B: Automatic Keypoint Vocabulary Matching...", flush=True
    )
    pred_zs_pt = FastPosePredictor(
        sm_r18_ckpt,
        backend="torch",
        device=train_device,
        center_threshold=0.25,
        kp_threshold=0.10,
    )
    vocab_results: Dict[str, Any] = {}
    for ds_key, samples_v, gt_v, true_kps in [
        ("dlc_openfield_4kp", of_te, of_te_gt, OPENFIELD_KPS),
        (
            "trimouse_11kp",
            tm_all_samples[:60],
            PoseDataset(
                frames=tm_all_gt.frames[:60],
                keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
                multi_animal=True,
            ),
            TRIMOUSE_KPS,
        ),
    ] + (
        [
            (
                "caltech_mars_7kp",
                mars_eval_samples[:60],
                PoseDataset(
                    frames=mars_eval_gt.frames[:60],
                    keypoints=list(MARS_CANON_KPS),
                    multi_animal=True,
                ),
                MARS_CANON_KPS,
            )
        ]
        if mars_eval_samples is not None and mars_eval_gt is not None
        else []
    ):
        pds_v, _ = pred_zs_pt.predict_samples(samples_v, batch_size=8)
        anon_gt, truth_map = anonymize_gt_dataset(gt_v, true_kps)
        m_res = match_keypoint_vocabulary(pds_v, anon_gt)
        exact_correct = sum(
            1
            for anon_k, true_k in truth_map.items()
            if m_res["mapping"].get(anon_k) == true_k
        )
        vocab_results[ds_key] = {
            "num_keypoints": len(true_kps),
            "exact_matches": int(exact_correct),
            "accuracy": round(float(exact_correct) / float(len(true_kps)), 4),
            "mean_agreement": round(
                float(np.mean(list(m_res["per_keypoint_agreement"].values()))), 4
            )
            if m_res["per_keypoint_agreement"]
            else 0.0,
            "recovered_map": {
                truth_map[ak]: pk
                for ak, pk in m_res["mapping"].items()
                if ak in truth_map
            },
            "matched_instances": int(m_res["matched_instances"]),
        }
        print(
            f"[VOCAB] {ds_key}: {exact_correct}/{len(true_kps)} exact "
            f"(acc={vocab_results[ds_key]['accuracy']:.3f}, mean_agree={vocab_results[ds_key]['mean_agreement']:.3f})",
            flush=True,
        )
    results["vocab_matching"] = vocab_results
    save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment C: Test-Time Spatial-Pyramid Search & One-Shot Scale Calibration
    # ------------------------------------------------------------------
    print(
        "\n[EVAL] Experiment C: Spatial-Pyramid & One-Shot Scale Auto-Calibration...",
        flush=True,
    )
    pyr_out: Dict[str, Any] = {}
    pyr_targets = [
        (
            "dlc_openfield",
            of_te,
            of_te_gt,
            OPENFIELD_KPS,
            of_areas,
            (("left_ear", "right_ear"),),
        ),
        (
            "trimouse_all161",
            tm_all_samples,
            tm_all_gt,
            TRIMOUSE_KPS,
            tm_all_areas,
            (("left_ear", "right_ear"),),
        ),
    ]
    if mars_eval_samples is not None and mars_eval_gt is not None:
        pyr_targets.append(
            (
                "caltech_mars_400",
                mars_eval_samples,
                mars_eval_gt,
                MARS_CANON_KPS,
                None,
                MARS_CANON_SYMS,
            )
        )

    for ds_name, samps_p, gt_p, kps_p, areas_p, syms_p in pyr_targets:
        # 1. Single-scale 1.0x PyTorch CPU baseline
        p_base = FastPosePredictor(
            sm_r18_ckpt,
            backend="torch",
            device="cpu",
            center_threshold=0.25,
            kp_threshold=0.10,
        )
        pds_b, tb = p_base.predict_samples(samps_p, batch_size=8)
        ev_b = evaluate_panoptic_subset(
            gt_p,
            pds_b,
            eval_keypoints=kps_p,
            symmetry_pairs=syms_p,
            bbox_areas_by_frame=areas_p,
        )

        # 2. Full 3-scale Spatial-Pyramid (0.75, 1.0, 1.25)
        p_pyr = FastPosePredictor(
            sm_r18_ckpt,
            backend="torch",
            device="cpu",
            center_threshold=0.25,
            kp_threshold=0.10,
            spatial_pyramid_scales=(0.75, 1.0, 1.25),
        )
        pds_pyr, tpyr = p_pyr.predict_samples(samps_p, batch_size=8)
        ev_pyr = evaluate_panoptic_subset(
            gt_p,
            pds_pyr,
            eval_keypoints=kps_p,
            symmetry_pairs=syms_p,
            bbox_areas_by_frame=areas_p,
        )

        # 3. FastPose One-Shot Scale Auto-Calibration (probe 12 unlabeled frames -> lock single O(1) scale!)
        probe_rgbs = [
            cv2.cvtColor(
                cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            for s in samps_p[:12]
        ]
        p_cal = FastPosePredictor(
            sm_r18_ckpt,
            backend="torch",
            device="cpu",
            center_threshold=0.25,
            kp_threshold=0.10,
        )
        cal_info = p_cal.calibrate_optimal_scale(
            probe_rgbs, scales=(0.75, 1.0, 1.25), lock_scale=True
        )
        pds_cal, tcal = p_cal.predict_samples(samps_p, batch_size=8)
        ev_cal = evaluate_panoptic_subset(
            gt_p,
            pds_cal,
            eval_keypoints=kps_p,
            symmetry_pairs=syms_p,
            bbox_areas_by_frame=areas_p,
        )

        pyr_out[ds_name] = {
            "single_scale_1x": {
                **strip_per_frame_for_summary(ev_b),
                "fps_b8": round(float(tb["fps"]), 2),
            },
            "spatial_pyramid_3scale": {
                **strip_per_frame_for_summary(ev_pyr),
                "fps_b8": round(float(tpyr["fps"]), 2),
            },
            "oneshot_calibrated": {
                **strip_per_frame_for_summary(ev_cal),
                "chosen_scale": float(cal_info["best_scale"]),
                "fps_b8": round(float(tcal["fps"]), 2),
                "calibration": cal_info,
            },
            "pyramid_vs_1x_stat": paired_bootstrap_ci(
                ev_b["per_frame_err"], ev_pyr["per_frame_err"]
            ),
            "calibrated_vs_1x_stat": paired_bootstrap_ci(
                ev_b["per_frame_err"], ev_cal["per_frame_err"]
            ),
        }
        print(
            f"[PYR {ds_name:16s}] 1.0x RMSE={ev_b['rmse_px']:.2f} ({tb['fps']:.1f} FPS) | "
            f"3-scale Pyr RMSE={ev_pyr['rmse_px']:.2f} ({tpyr['fps']:.1f} FPS) | "
            f"1-shot Cal(s={cal_info['best_scale']:.2f}) RMSE={ev_cal['rmse_px']:.2f} ({tcal['fps']:.1f} FPS)",
            flush=True,
        )
    results["spatial_pyramid"] = pyr_out
    save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment D1: Few-Shot Data Efficiency & Catastrophic Forgetting on DLC-Openfield (4 kp)
    # ------------------------------------------------------------------
    print(
        "\n[EVAL] Experiment D1: DLC-Openfield Few-Shot & Catastrophic Forgetting...",
        flush=True,
    )
    rng_of = random.Random(42)
    of_tr_shuf = list(of_tr)
    rng_of.shuffle(of_tr_shuf)
    unann_23 = [k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(OPENFIELD_KPS)]

    of_aug = PoseAugmentConfig(
        enabled=True,
        auto_orient=False,
        rotation_deg=180.0,
        scale_range=(0.82, 1.18),
        translate_frac=0.08,
        hflip_prob=0.5,
        vflip_prob=0.5,
        brightness_jitter=0.22,
        contrast_jitter=0.22,
        gamma_jitter=0.25,
        noise_std=5.0,
        blur_prob=0.10,
        cutout_prob=0.15,
    )

    for n_shot in (10, 50, 101):
        sub_tr = of_tr_shuf[:n_shot]
        # Internal val from remaining train frames (strictly disjoint from of_te!)
        sub_va = of_tr_shuf[n_shot : n_shot + 32]
        ep_ft = 30 if n_shot <= 50 else 25
        bs_ft = min(16, max(4, n_shot // 2))
        entry_n: Dict[str, Any] = {}

        for m_name, init_w, use_replay, lr_val, bb_mult in [
            ("imagenet_transfer", None, False, 2.0e-3, 0.25),
            ("supermouse_naive_ft", str(sm_r18_ckpt), False, 5.0e-4, 0.50),
            ("supermouse_memory_replay", str(sm_r18_ckpt), True, 5.0e-4, 0.50),
        ]:
            # For naive FT ablation without replay, evaluate WITH all-1s mask? NO — wait:
            # In SuperAnimal, naive fine-tuning trains on the 4-kp target dataset with
            # standard loss (unmasked on the other 23 channels OR masked); let's test BOTH:
            # standard naive FT on a 4-kp dataset treats missing 23 channels as unannotated (0)
            # just like standard DLC/FastPose fine-tuning without memory replay!
            tr_use = (
                strip_defined_masks(sub_tr)
                if m_name == "supermouse_naive_ft"
                else sub_tr
            )
            va_use = (
                strip_defined_masks(sub_va)
                if m_name == "supermouse_naive_ft"
                else sub_va
            )
            ckpt_f, onnx_f, summ_f = run_cached_training(
                args.work_dir / f"fewshot_openfield_n{n_shot}_{m_name}",
                train_samples=tr_use,
                val_samples=va_use,
                schema=schema_27,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=(init_w is None),
                    mode="multi",
                    input_size=(192, 256),
                    kp_stride=int(args.kp_stride),
                    epochs=ep_ft,
                    batch_size=bs_ft,
                    lr=lr_val,
                    backbone_lr_mult=bb_mult,
                    warmup_epochs=2,
                    device=train_device,
                    seed=42,
                    augment=of_aug,
                    auto_orient_augment=False,
                    init_weights=init_w,
                    init_mode="finetune",
                    memory_replay=use_replay,
                    replay_threshold=0.55,
                    center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                    val_interval=max(1, ep_ft // 5),
                ),
                label=f"OpenField N={n_shot} {m_name}",
            )
            pred_f = FastPosePredictor(
                onnx_f,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.25,
                kp_threshold=0.10,
            )
            pds_of, _ = pred_f.predict_samples(of_te, batch_size=8)
            ev_of = evaluate_panoptic_subset(
                of_te_gt,
                pds_of,
                eval_keypoints=OPENFIELD_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=of_areas,
            )
            drop_23 = compute_keypoint_drop_rate(
                pds_of, score_threshold=0.10, keypoints=unann_23
            )
            # Measure retention on the 11-lab IID 27-kp test set!
            pds_iid, _ = pred_f.predict_samples(loo_te, batch_size=8)
            ev_iid = evaluate_panoptic_subset(
                loo_te_gt,
                pds_iid,
                eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
                bbox_areas_by_frame=iid_areas,
            )
            entry_n[m_name] = {
                "train_seconds": round(float(summ_f["train_seconds"]), 2),
                "openfield_eval": ev_of,
                "unann23_keypoint_drop": drop_23,
                "iid_27kp_retention": strip_per_frame_for_summary(ev_iid),
            }
            print(
                f"[OF N={n_shot:3d} {m_name:24s}] RMSE={ev_of['rmse_px']:.2f} p50={ev_of['p50_px']:.2f} "
                f"mAP10={ev_of['bbox_oks_map_010']:.3f} | 23kp_drop={drop_23['mean_dropped_per_instance']:.2f}/23 "
                f"| IID27_mAP={ev_iid['bbox_oks_map_010']:.3f}",
                flush=True,
            )

        entry_n["replay_vs_imagenet_stat"] = paired_bootstrap_ci(
            entry_n["imagenet_transfer"]["openfield_eval"]["per_frame_err"],
            entry_n["supermouse_memory_replay"]["openfield_eval"]["per_frame_err"],
        )
        results["few_shot_openfield"][f"n{n_shot}"] = entry_n
        save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment D2: Few-Shot Multi-Animal (3 mice/frame) on TriMouse (11 kp)
    # ------------------------------------------------------------------
    print("\n[EVAL] Experiment D2: TriMouse (3 mice/frame) Few-Shot...", flush=True)
    rng_tm = random.Random(42)
    tm_tr_shuf = list(tm_tr)
    rng_tm.shuffle(tm_tr_shuf)
    unann_16 = [k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(TRIMOUSE_KPS)]

    # Use 36 held-out frames from tm_tr tail + 9 official test frames = 45 test frames (135 mice)
    # when N <= 76, while ALSO reporting exact official test9 (27 mice)!
    tm_eval45_samples = list(tm_te) + list(tm_tr_shuf[116:152])
    tm_tr_all_gt_by_id = {
        int(f.frame_index): f
        for f in load_panoptic_coco_samples(
            tr_json, im_dir, include_datasets=[OOD_TRIMOUSE]
        )[2].frames
    }
    tm_eval45_gt = PoseDataset(
        frames=list(tm_te_gt.frames)
        + [tm_tr_all_gt_by_id[int(s.frame_index)] for s in tm_tr_shuf[116:152]],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    tm_eval45_areas = make_bbox_area_lookup(tm_eval45_samples)

    for n_shot in (7, 15, 76):
        sub_tr = tm_tr_shuf[:n_shot]
        sub_va = tm_tr_shuf[
            92:116
        ]  # 24 internal val frames disjoint from eval45 & train!
        ep_ft = 35 if n_shot <= 15 else 25
        bs_ft = min(12, max(4, n_shot))
        entry_t: Dict[str, Any] = {}
        for m_name, init_w, use_replay, lr_val, bb_mult in [
            ("imagenet_transfer", None, False, 2.0e-3, 0.25),
            ("supermouse_memory_replay", str(sm_r18_ckpt), True, 5.0e-4, 0.50),
        ]:
            ckpt_f, onnx_f, summ_f = run_cached_training(
                args.work_dir / f"fewshot_trimouse_n{n_shot}_{m_name}",
                train_samples=sub_tr,
                val_samples=sub_va,
                schema=schema_27,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=(init_w is None),
                    mode="multi",
                    input_size=(192, 256),
                    kp_stride=int(args.kp_stride),
                    epochs=ep_ft,
                    batch_size=bs_ft,
                    lr=lr_val,
                    backbone_lr_mult=bb_mult,
                    warmup_epochs=2,
                    device=train_device,
                    seed=42,
                    augment=of_aug,
                    auto_orient_augment=False,
                    init_weights=init_w,
                    init_mode="finetune",
                    memory_replay=use_replay,
                    replay_threshold=0.55,
                    center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                    val_interval=max(1, ep_ft // 5),
                ),
                label=f"TriMouse N={n_shot} {m_name}",
            )
            pred_f = FastPosePredictor(
                onnx_f,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.25,
                kp_threshold=0.10,
            )
            pds_t9, _ = pred_f.predict_samples(tm_te, batch_size=8)
            ev_t9 = evaluate_panoptic_subset(
                tm_te_gt,
                pds_t9,
                eval_keypoints=TRIMOUSE_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=tm_test_areas,
            )
            pds_t45, _ = pred_f.predict_samples(tm_eval45_samples, batch_size=8)
            ev_t45 = evaluate_panoptic_subset(
                tm_eval45_gt,
                pds_t45,
                eval_keypoints=TRIMOUSE_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=tm_eval45_areas,
            )
            drop_16 = compute_keypoint_drop_rate(
                pds_t45, score_threshold=0.10, keypoints=unann_16
            )
            entry_t[m_name] = {
                "train_seconds": round(float(summ_f["train_seconds"]), 2),
                "trimouse_test9": strip_per_frame_for_summary(ev_t9),
                "trimouse_eval45": ev_t45,
                "unann16_keypoint_drop": drop_16,
            }
            print(
                f"[TM N={n_shot:2d} {m_name:24s}] Test9 RMSE={ev_t9['rmse_px']:.2f} mAP10={ev_t9['bbox_oks_map_010']:.3f} | "
                f"Eval45(135m) RMSE={ev_t45['rmse_px']:.2f} mAP10={ev_t45['bbox_oks_map_010']:.3f} Rec={ev_t45['instance_recall']:.3f}",
                flush=True,
            )
        entry_t["replay_vs_imagenet_eval45_stat"] = paired_bootstrap_ci(
            entry_t["imagenet_transfer"]["trimouse_eval45"]["per_frame_err"],
            entry_t["supermouse_memory_replay"]["trimouse_eval45"]["per_frame_err"],
        )
        results["few_shot_trimouse"][f"n{n_shot}"] = entry_t
        save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment D3: Cross-Dataset Few-Shot Transfer to Caltech MARS (mars_eval_400)
    # ------------------------------------------------------------------
    if (
        mars_train_pool is not None
        and mars_val_samples is not None
        and mars_eval_samples is not None
        and mars_eval_gt is not None
        and mars_frame_meta is not None
        and eval_mars_fn is not None
        and mars_schema is not None
    ):
        print(
            "\n[EVAL] Experiment D3: Caltech MARS External Transfer (N=10, 25, 50, 100, 200)...",
            flush=True,
        )
        mars_val_27, _ = project_samples_to_vocabulary(
            mars_val_samples, MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
        )
        mars_pool_27, _ = project_samples_to_vocabulary(
            mars_train_pool, MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
        )
        unann_20 = [
            k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(MARS_CANON_KPS)
        ]

        for n_shot in (10, 25, 50, 100, 200):
            sub_7 = mars_train_pool[:n_shot]
            sub_27 = mars_pool_27[:n_shot]
            ep_m = 30 if n_shot <= 100 else 25
            bs_m = min(16, max(4, n_shot // 2))
            entry_m: Dict[str, Any] = {}

            # 1. ImageNet FastPose-v2.2-r18 (7 kp, 192x320)
            ckpt_im, onnx_im, summ_im = run_cached_training(
                args.work_dir / f"mars_transfer_n{n_shot}_imagenet_v22",
                train_samples=sub_7,
                val_samples=mars_val_samples,
                schema=mars_schema,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=True,
                    mode="multi",
                    input_size=(192, 320),
                    kp_stride=int(args.kp_stride),
                    epochs=ep_m,
                    batch_size=bs_m,
                    lr=2.0e-3,
                    backbone_lr_mult=0.25,
                    warmup_epochs=2,
                    device=train_device,
                    seed=42,
                    augment=of_aug,
                    auto_orient_augment=False,
                    val_interval=max(1, ep_m // 5),
                ),
                label=f"MARS N={n_shot} ImageNet-v2.2",
            )
            p_im = FastPosePredictor(
                onnx_im,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.35,
                kp_threshold=0.15,
            )
            pds_im, _ = p_im.predict_samples(mars_eval_samples, batch_size=8)
            ev_im = eval_mars_fn(
                mars_eval_gt, pds_im, mars_frame_meta, mars_schema, pcutoff=0.15
            )
            entry_m["imagenet_v22_7kp"] = {
                "train_seconds": round(float(summ_im["train_seconds"]), 2),
                "overall": ev_im["overall"],
                "by_regime": ev_im["by_regime"],
                "by_contact": ev_im["by_contact"],
                "by_strain": ev_im["by_strain"],
                "per_frame_mean_err": ev_im["per_frame_mean_err"],
            }

            # 2. SuperMouse-v2.3 Channel-Sliced 7-kp Fine-Tuning (compact 7-kp deployable model!)
            ckpt_sl, onnx_sl, summ_sl = run_cached_training(
                args.work_dir / f"mars_transfer_n{n_shot}_supermouse_sliced7kp",
                train_samples=sub_7,
                val_samples=mars_val_samples,
                schema=mars_schema,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=False,
                    mode="multi",
                    input_size=(192, 320),
                    kp_stride=int(args.kp_stride),
                    epochs=ep_m,
                    batch_size=bs_m,
                    lr=8.0e-4,
                    backbone_lr_mult=0.50,
                    warmup_epochs=2,
                    device=train_device,
                    seed=42,
                    augment=of_aug,
                    auto_orient_augment=False,
                    init_weights=str(sm_r18_ckpt),
                    init_mode="finetune",
                    val_interval=max(1, ep_m // 5),
                ),
                label=f"MARS N={n_shot} SuperMouse-Sliced-7kp",
            )
            p_sl = FastPosePredictor(
                onnx_sl,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.35,
                kp_threshold=0.15,
            )
            pds_sl, _ = p_sl.predict_samples(mars_eval_samples, batch_size=8)
            ev_sl = eval_mars_fn(
                mars_eval_gt, pds_sl, mars_frame_meta, mars_schema, pcutoff=0.15
            )
            entry_m["supermouse_sliced_7kp"] = {
                "train_seconds": round(float(summ_sl["train_seconds"]), 2),
                "overall": ev_sl["overall"],
                "by_regime": ev_sl["by_regime"],
                "by_contact": ev_sl["by_contact"],
                "by_strain": ev_sl["by_strain"],
                "per_frame_mean_err": ev_sl["per_frame_mean_err"],
            }

            # 3. SuperMouse-v2.3 Full 27-kp Memory-Replay Continual Fine-Tuning (retains all 27 kps!)
            if n_shot in (10, 50, 200):
                ckpt_mr, onnx_mr, summ_mr = run_cached_training(
                    args.work_dir / f"mars_transfer_n{n_shot}_supermouse_replay27kp",
                    train_samples=sub_27,
                    val_samples=mars_val_27,
                    schema=schema_27,
                    config=FastPoseTrainConfig(
                        variant="small",
                        backbone="resnet18",
                        pretrained=False,
                        mode="multi",
                        input_size=(192, 320),
                        kp_stride=int(args.kp_stride),
                        epochs=ep_m,
                        batch_size=bs_m,
                        lr=8.0e-4,
                        backbone_lr_mult=0.50,
                        warmup_epochs=2,
                        device=train_device,
                        seed=42,
                        augment=of_aug,
                        auto_orient_augment=False,
                        init_weights=str(sm_r18_ckpt),
                        init_mode="finetune",
                        memory_replay=True,
                        replay_threshold=0.55,
                        center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                        val_interval=max(1, ep_m // 5),
                    ),
                    label=f"MARS N={n_shot} SuperMouse-Replay-27kp",
                )
                p_mr = FastPosePredictor(
                    onnx_mr,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    center_threshold=0.30,
                    kp_threshold=0.12,
                )
                pds_mr27, _ = p_mr.predict_samples(mars_eval_samples, batch_size=8)
                pds_mr7 = project_pose_dataset_keypoints(
                    pds_mr27,
                    MARS_CANON_KPS,
                    edges=MARS_CANON_EDGES,
                    symmetry_pairs=MARS_CANON_SYMS,
                )
                ev_mr = eval_mars_fn(
                    mars_eval_gt, pds_mr7, mars_frame_meta, mars_schema, pcutoff=0.12
                )
                drop_20 = compute_keypoint_drop_rate(
                    pds_mr27, score_threshold=0.10, keypoints=unann_20
                )
                entry_m["supermouse_replay_27kp"] = {
                    "train_seconds": round(float(summ_mr["train_seconds"]), 2),
                    "overall": ev_mr["overall"],
                    "by_regime": ev_mr["by_regime"],
                    "by_contact": ev_mr["by_contact"],
                    "by_strain": ev_mr["by_strain"],
                    "unann20_drop": drop_20,
                    "per_frame_mean_err": ev_mr["per_frame_mean_err"],
                }

            entry_m["sliced_vs_imagenet_stat"] = paired_bootstrap_ci(
                {str(k): v for k, v in ev_im["per_frame_mean_err"].items()},
                {str(k): v for k, v in ev_sl["per_frame_mean_err"].items()},
            )
            results["few_shot_mars"][f"n{n_shot}"] = entry_m
            save_json_clean(args.out_json, results)
            print(
                f"[MARS N={n_shot:3d}] ImageNet RMSE={ev_im['overall']['rmse_px']:.2f} AP50={ev_im['overall']['oks_ap50']:.3f} | "
                f"SuperMouse-Sliced7 RMSE={ev_sl['overall']['rmse_px']:.2f} AP50={ev_sl['overall']['oks_ap50']:.3f} "
                f"(delta={entry_m['sliced_vs_imagenet_stat']['mean_delta_px']:+.2f} px, p={entry_m['sliced_vs_imagenet_stat']['wilcoxon_p']})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Experiment E: Unsupervised Test-Time Video / Domain Adaptation (Zero Target Labels!)
    # ------------------------------------------------------------------
    results["video_adaptation"] = run_video_adaptation_experiments(
        work_dir=args.work_dir,
        sm_r18_ckpt=sm_r18_ckpt,
        sm_r18_onnx=sm_r18_onnx,
        zs_r18=zs_r18,
        of_tr_shuf=of_tr_shuf,
        of_te=of_te,
        of_te_gt=of_te_gt,
        of_areas=of_areas,
        unann_23=unann_23,
        mars_train_pool=mars_train_pool,
        mars_eval_samples=mars_eval_samples,
        mars_eval_gt=mars_eval_gt,
        mars_frame_meta=mars_frame_meta,
        eval_mars_fn=eval_mars_fn,
        mars_schema=mars_schema,
        train_device=train_device,
    )
    save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment F: Per-Channel Static QDQ INT8 Quantization & Edge Speed
    # ------------------------------------------------------------------
    print(
        "\n[EVAL] Experiment F: Per-Channel QDQ INT8 Quantization & Apple M2 CPU Speed...",
        flush=True,
    )
    calib_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in loo_tr[:: max(1, len(loo_tr) // 64)][:64]
    ]
    eval_prof_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for s in of_te[:40]
    ]

    quant_out: Dict[str, Any] = {}
    for m_key, onnx_fp32 in [
        ("supermouse_v23_r18", sm_r18_onnx),
        ("supermouse_v23_shufflenet", sm_sn_onnx),
    ]:
        onnx_i8 = onnx_fp32.with_name("best_int8_pc.onnx")
        if not onnx_i8.is_file():
            quantize_fastpose_onnx_int8(
                onnx_fp32,
                onnx_i8,
                calibration_images_rgb=calib_rgbs,
                per_channel=True,
            )
        fp32_prof = profile_ort_cpu_fps(onnx_fp32, eval_prof_rgbs)
        i8_prof = profile_ort_cpu_fps(onnx_i8, eval_prof_rgbs)
        i8_eval = evaluate_model_suite(
            onnx_i8,
            backend="onnx",
            device="cpu",
            iid_samples=loo_te,
            iid_gt=loo_te_gt,
            iid_areas=iid_areas,
            of_samples=of_te,
            of_gt=of_te_gt,
            of_areas=of_areas,
            tm_test_samples=tm_te,
            tm_test_gt=tm_te_gt,
            tm_test_areas=tm_test_areas,
            tm_all_samples=tm_all_samples,
            tm_all_gt=tm_all_gt,
            tm_all_areas=tm_all_areas,
            mars_eval_samples=mars_eval_samples,
            mars_eval_gt=mars_eval_gt,
            mars_frame_meta=mars_frame_meta,
            eval_mars_fn=eval_mars_fn,
            mars_schema=mars_schema,
        )
        quant_out[m_key] = {
            "fp32_cpu": fp32_prof,
            "int8_cpu": i8_prof,
            "int8_iid": strip_per_frame_for_summary(i8_eval["iid_11lab_27kp"]),
            "int8_openfield": strip_per_frame_for_summary(i8_eval["ood_dlc_openfield"]),
            "int8_trimouse_all161": strip_per_frame_for_summary(
                i8_eval["ood_trimouse_all161"]
            ),
            "int8_mars400": (
                {
                    "overall_strict_005": i8_eval["ood_caltech_mars_400"][
                        "overall_strict_005"
                    ],
                    "overall_010": i8_eval["ood_caltech_mars_400"]["overall_010"],
                }
                if "ood_caltech_mars_400" in i8_eval
                else None
            ),
        }
        print(
            f"[QUANT {m_key}] FP32 {fp32_prof['size_mb']:.2f}MB ({fp32_prof['fps_b1_mean']:.1f}/{fp32_prof['fps_b8_mean']:.1f} FPS) -> "
            f"INT8 {i8_prof['size_mb']:.2f}MB ({i8_prof['fps_b1_mean']:.1f}/{i8_prof['fps_b8_mean']:.1f} FPS) | "
            f"INT8 IID mAP10={i8_eval['iid_11lab_27kp']['bbox_oks_map_010']:.3f} OF RMSE={i8_eval['ood_dlc_openfield']['rmse_px']:.2f}",
            flush=True,
        )
    results["quantization_edge"] = quant_out
    save_json_clean(args.out_json, results)
    print(
        "\n[DONE] Full SuperAnimal-TopViewMouse-5K + Caltech MARS benchmark complete!",
        flush=True,
    )


if __name__ == "__main__":
    main()
