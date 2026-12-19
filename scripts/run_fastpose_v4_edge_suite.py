#!/usr/bin/env python3
"""Canonical Stage-6 FastPose v4 Edge Accuracy & Pure-CPU Performance Benchmark Suite.

Cleanly separated into:
  --gpu-steps : MPS/CUDA 3-seed zero-validation-leakage training runs (seeds 42, 43, 44;
                deterministic ``last.pt``) for:
                  - MARS N=200 EMA lag causal control (fixed EMA 0.99 vs adaptive EMA)
                  - MARS N=200 v4 ShuffleNetV2 (TrueRepConv3x3 + AdaptiveEMA + UDP Flip-TTA
                    DWPose/CWD KD from same-seed v3 HRNet-W18s teacher) at 192x320 & 256x448
                  - MARS N=200 v4 HRNet-W18s (TrueRepConv3x3 + AdaptiveEMA + Born-Again
                    UDP Flip-TTA Self-KD from same-seed v3 HRNet-W18s teacher)
                  - TVM5K OFT 13-KP (N=78 -> 30) matched 3-seed v3 vs v4 Compact RepVGG
                    ReLU + conflict-free single-animal v4 loss (ShuffleNetV2 & ResNet-18)
  --cpu-steps : Pure-CPU 4 P-core evaluations, causal zero-retraining ablations across
                all four real corpora + 50 empty arenas + single-animal decoders,
                vectorized DARK & preprocessing microbenchmarks, unified single-session
                5-repeat Apple M2 pure-CPU hardware matrix (v3 vs v4), unified Stage-6
                Holm-Bonferroni paired cluster statistics, and atomic merge of the
                ``stage6_v4_edge`` block into
                ``paper/annolid_fastpose/fastpose_v3_eval_suite.json`` (preserving 100%
                of existing Stages 1-5 keys).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import re
import resource
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import wilcoxon
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.annotation.keypoint_visibility import KeypointVisibility  # noqa: E402
from annolid.annotation.pose_interop.model import (  # noqa: E402
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema  # noqa: E402
from annolid.pose.baselines import (  # noqa: E402
    train_and_eval_dlc_resnet50,
    train_and_eval_sleap_single,
)
from annolid.pose.dataset import (  # noqa: E402
    PoseAugmentConfig,
    PoseSample,
    letterbox_and_normalize_batch_rgb,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    unletterbox_keypoints,
)
from annolid.pose.export import (  # noqa: E402
    export_fastpose_onnx,
    onnx_metadata_path_for,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.hrnet import (  # noqa: E402
    TopDownPosePredictor,
    decode_heatmaps_dark_np,
)
from annolid.pose.model import FastPoseConfig, FastPoseNet  # noqa: E402
from annolid.pose.panoptic import TOPVIEW_MOUSE_27_KEYPOINTS  # noqa: E402
from annolid.pose.predictor import (  # noqa: E402
    FastPosePredictor,
    _decode_multi_np,
    _decode_single_np,
)
from annolid.pose.temporal import (  # noqa: E402
    extract_pose_appearance_features,
    link_pose_tracks_hungarian,
    smooth_pose_dataset_temporal,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.postprocessing.pose_filtering import (  # noqa: E402
    PoseFilterConfig,
    filter_pose_dataset,
)
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    paired_cluster_bootstrap_delta,
)
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402
from scripts.benchmark_calms21_19videos_bsc import (  # noqa: E402
    CLASSES as CALMS_CLASSES,
    _extract_pair_features as calms_extract_pair_features,
)
from scripts.benchmark_fastpose_mars import (  # noqa: E402
    load_mars_eval_400,
    make_mars_schema,
    sample_leakfree_mars_pool,
)
from scripts.benchmark_sturman_oft_20mice_pose import (  # noqa: E402
    CLASSES as OFT_CLASSES,
    MOUSE_PARTS as STURMAN_MOUSE_PARTS,
    OFT_DIR as STURMAN_OFT_DIR,
    _camera_from_dlc_name,
    _load_human_labels as load_sturman_human_labels,
    _rasterize_rater_labels as rasterize_sturman_labels,
)
from scripts.enrich_fastpose_v3_suite import (  # noqa: E402
    _per_frame_oks_and_pck10,
    compute_stage1_paired_oks,
)
from scripts.fastpose_v3_data import (  # noqa: E402
    MADLC_TRIMOUSE_KPS,
    MADLC_TRIMOUSE_SYMS,
    MARS_KPS,
    MARS_SYMS,
    OFT_13_EDGES,
    OFT_13_KPS,
    OFT_13_SYMS,
    OPENFIELD_KPS,
    _samples_to_pose_dataset,
    apply_holm_family,
    evaluate_comprehensive_pose,
    load_deduplicated_tvm5k_10lab_suite,
    load_madlc_trimouse_lvo,
    paired_cluster_comparison,
    save_json_clean,
    summarize_multiseed,
)
from scripts.run_fastpose_v3_downstream_suite import (  # noqa: E402
    CALMS_FIVE_VIDEOS,
    CALMS_JSON,
    CALMS_VID_DIR,
    FINAL_PAPER_JSON,
    MADLC_ROOT,
    MOUSE083_SRC_DIR,
    SUITE_DIR,
    TVM5K_ROOT,
    _extract_egocentric_oft_window_features,
    _pose_dataset_to_calms_array,
    _project_single_animal_samples,
    _run_cohort_b_trimouse_identical_cutie,
    eval_calms_mot_and_pose,
    load_calms_mouse083_ref_gt,
)
from scripts.run_fastpose_v3_publication_suite import (  # noqa: E402
    MARS_ROOT,
    MARS_VISUAL_IMPLANT_JSON,
    SEEDS,
    _eval_empty_neg_fp,
    _load_sample_rgb,
    _predict_samples_fastpose,
    _strip_per_frame,
    _train_and_eval_yolo11n_pose,
)
from scripts.run_fastpose_v3_r1_revisions import (  # noqa: E402
    REV_DIR,
    STURMAN_DISJOINT_7_MICE,
    _align_calms_slots_by_frame0_luminance,
    _eval_lovo_with_per_group,
    _find_oft38_overlapping_names,
    _paired_group_f1_test,
    _prune_excess_instances,
    _yolo_nms_and_decode,
)

STAGE6_DIR = SUITE_DIR / "stage6_v4_edge"
STAGE6_JSON = SUITE_DIR / "stage6_v4_edge.json"

_MEAN_3 = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD_3 = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_YOLO_01_LUT = (np.arange(256, dtype=np.float32) * (1.0 / 255.0)).copy()
_YOLO_01_LUT.flags.writeable = False


def _yolo_v4_lut_preprocess_batch(
    rgbs: Sequence[np.ndarray], input_hw: Tuple[int, int]
) -> np.ndarray:
    """Matched anti-aliased pyrDown + INTER_LINEAR + 256-entry [0, 1] LUT preprocessing for YOLO11n."""
    dst_h, dst_w = int(input_hw[0]), int(input_hw[1])
    batch = np.empty((len(rgbs), 3, dst_h, dst_w), dtype=np.float32)
    pad_val = float(114.0 / 255.0)
    for bi, rgb in enumerate(rgbs):
        cur = rgb
        src_h, src_w = int(cur.shape[0]), int(cur.shape[1])
        scale = min(
            float(dst_w) / float(max(1, src_w)), float(dst_h) / float(max(1, src_h))
        )
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        while min(cur.shape[0], cur.shape[1]) >= 4 and (
            new_w * 2 <= cur.shape[1] and new_h * 2 <= cur.shape[0]
        ):
            cur = cv2.pyrDown(cur)
        if cur.shape[1] != new_w or cur.shape[0] != new_h:
            cur = cv2.resize(cur, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        px = (dst_w - new_w) // 2
        py = (dst_h - new_h) // 2
        dst = batch[bi]
        if py > 0:
            dst[:, :py, :] = pad_val
        if py + new_h < dst_h:
            dst[:, py + new_h :, :] = pad_val
        if px > 0:
            dst[:, py : py + new_h, :px] = pad_val
        if px + new_w < dst_w:
            dst[:, py : py + new_h, px + new_w :] = pad_val
        dst[:, py : py + new_h, px : px + new_w] = np.transpose(
            _YOLO_01_LUT[cur], (2, 0, 1)
        )
    return batch


def _legacy_v3_preprocess_single(
    rgb: np.ndarray, input_hw: Tuple[int, int], *, interp: int = cv2.INTER_AREA
) -> Tuple[np.ndarray, float, float, float]:
    """Exact pre-v4 float32 letterbox + ImageNet normalization (for causal v3 control)."""
    src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])
    dst_h, dst_w = int(input_hw[0]), int(input_hw[1])
    scale = min(
        float(dst_w) / float(max(1, src_w)), float(dst_h) / float(max(1, src_h))
    )
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    canvas = np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    chw = np.transpose(canvas.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
    chw = (chw - _MEAN_3) / _STD_3
    return (
        np.ascontiguousarray(chw, dtype=np.float32),
        scale,
        float(pad_x),
        float(pad_y),
    )


def _legacy_v3_preprocess_batch(
    rgbs: Sequence[np.ndarray],
    input_hw: Tuple[int, int],
    *,
    interp: int = cv2.INTER_AREA,
) -> Tuple[np.ndarray, List[Tuple[float, float, float]]]:
    arrs: List[np.ndarray] = []
    metas: List[Tuple[float, float, float]] = []
    for rgb in rgbs:
        arr, sc, px, py = _legacy_v3_preprocess_single(rgb, input_hw, interp=interp)
        arrs.append(arr)
        metas.append((sc, px, py))
    return np.stack(arrs, axis=0), metas


def _legacy_scalar_decode_heatmaps_dark(
    heatmaps: np.ndarray,
    *,
    input_hw: Tuple[int, int],
    use_dark: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-v4 Python nested-loop DARK heatmap decoder (for bit-exact speedup check)."""
    hm = np.asarray(heatmaps, dtype=np.float32)
    b, k, h, w = hm.shape
    in_h, in_w = int(input_hw[0]), int(input_hw[1])
    stride_x = float(max(1, in_w - 1)) / float(max(1, w - 1))
    stride_y = float(max(1, in_h - 1)) / float(max(1, h - 1))
    coords = np.zeros((b, k, 2), dtype=np.float32)
    scores = np.zeros((b, k), dtype=np.float32)
    flat = hm.reshape(b, k, -1)
    idx = np.argmax(flat, axis=-1)
    maxvals = np.max(flat, axis=-1)
    for bi in range(b):
        for ki in range(k):
            score = float(maxvals[bi, ki])
            scores[bi, ki] = score
            flat_i = int(idx[bi, ki])
            py = flat_i // w
            px = flat_i % w
            fx = float(px)
            fy = float(py)
            if 1 <= px < w - 1 and 1 <= py < h - 1:
                fb_x = (
                    float(np.sign(hm[bi, ki, py, px + 1] - hm[bi, ki, py, px - 1]))
                    * 0.25
                )
                fb_y = (
                    float(np.sign(hm[bi, ki, py + 1, px] - hm[bi, ki, py - 1, px]))
                    * 0.25
                )
                if use_dark:
                    patch = np.maximum(
                        hm[bi, ki, py - 1 : py + 2, px - 1 : px + 2], 1e-6
                    )
                    lp = np.log(patch)
                    dx = 0.5 * (lp[1, 2] - lp[1, 0])
                    dy = 0.5 * (lp[2, 1] - lp[0, 1])
                    dxx = lp[1, 2] - 2.0 * lp[1, 1] + lp[1, 0]
                    dyy = lp[2, 1] - 2.0 * lp[1, 1] + lp[0, 1]
                    dxy = 0.25 * (lp[2, 2] - lp[2, 0] - lp[0, 2] + lp[0, 0])
                    det = dxx * dyy - dxy * dxy
                    if (
                        float(hm[bi, ki, py, px]) > 1e-4
                        and dxx < -1e-5
                        and dyy < -1e-5
                        and det > 1e-6
                    ):
                        ox = -(dyy * dx - dxy * dy) / det
                        oy = -(-dxy * dx + dxx * dy) / det
                        if abs(float(ox)) <= 0.75 and abs(float(oy)) <= 0.75:
                            fx += float(np.clip(ox, -0.5, 0.5))
                            fy += float(np.clip(oy, -0.5, 0.5))
                        else:
                            fx += fb_x
                            fy += fb_y
                    else:
                        fx += fb_x
                        fy += fb_y
                else:
                    fx += fb_x
                    fy += fb_y
            coords[bi, ki, 0] = fx * stride_x
            coords[bi, ki, 1] = fy * stride_y
    return coords, scores


def _paired_oks_cluster_test(
    gt_ds: PoseDataset,
    pred_a: PoseDataset,
    pred_b: PoseDataset,
    eval_kps: Sequence[str],
    *,
    cluster_map: Optional[Mapping[int, str]] = None,
    bbox_areas_by_frame: Optional[Mapping[int, Sequence[float]]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap + sign-flip + cluster-valid Wilcoxon on per-frame OKS@0.10."""
    ma, _ = _per_frame_oks_and_pck10(
        gt_ds, pred_a, eval_kps, bbox_areas_by_frame=bbox_areas_by_frame
    )
    mb, _ = _per_frame_oks_and_pck10(
        gt_ds, pred_b, eval_kps, bbox_areas_by_frame=bbox_areas_by_frame
    )
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    grp_a: Dict[str, List[float]] = {}
    grp_b: Dict[str, List[float]] = {}
    for k in keys:
        c = str(cluster_map.get(k, k)) if cluster_map is not None else str(k)
        grp_a.setdefault(c, []).append(float(ma[k]))
        grp_b.setdefault(c, []).append(float(mb[k]))
    boot = paired_cluster_bootstrap_delta(grp_a, grp_b, n_resamples=n_boot, seed=seed)
    cl_keys = sorted(grp_a.keys())
    cl_diff = np.array(
        [float(np.mean(grp_a[c])) - float(np.mean(grp_b[c])) for c in cl_keys],
        dtype=np.float64,
    )
    p_w = 1.0 if np.allclose(cl_diff, 0.0) else float(wilcoxon(cl_diff).pvalue)
    n_cl = len(grp_a)
    ci95_val: Optional[List[float]] = (
        [round(float(boot["ci95_lo"]), 4), round(float(boot["ci95_hi"]), 4)]
        if n_cl >= 10
        else None
    )
    out_res: Dict[str, Any] = {
        "n_paired": len(keys),
        "n_clusters": n_cl,
        "mean_a": round(float(np.mean([ma[k] for k in keys])), 4),
        "mean_b": round(float(np.mean([mb[k] for k in keys])), 4),
        "delta": round(float(boot["delta"]), 4),
        "ci95": ci95_val,
        "p_boot": float(boot["p_boot"]),
        "p_sign_flip": float(boot["p_sign_flip"]),
        "p_wilcoxon": float(p_w),
    }
    if n_cl < 10 and cl_diff.size > 0:
        out_res["cluster_min_max"] = [
            round(float(np.min(cl_diff)), 4),
            round(float(np.max(cl_diff)), 4),
        ]
    return out_res


def _make_ort_session(
    onnx_path: Path, *, num_threads: int = 4
) -> Tuple[Any, str, List[str]]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    return sess, sess.get_inputs()[0].name, [o.name for o in sess.get_outputs()]


def _predict_multi_ablation(
    onnx_path: Path,
    samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    pre_mode: str = "v3_area",  # "v3_area" | "naive_linear" | "v4_mipmap"
    rescore_alpha: float = 1.0,
    lever_arm_beta: float = 0.0,
    subpixel_center: bool = False,
    subpixel_mode: str = "dark",
    batch_size: int = 16,
) -> PoseDataset:
    """Run a controlled preprocessing / multi-animal decoder variant on a frozen ONNX model."""
    meta_path = onnx_metadata_path_for(onnx_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = meta["config"]
    input_hw = tuple(int(v) for v in cfg["input_size"])
    kp_names = list(cfg.get("keypoint_names") or meta["schema"]["keypoints"])
    use_adaptive = bool(cfg.get("predict_scale", False)) or (subpixel_mode == "dark")
    sess, in_name, out_names = _make_ort_session(onnx_path, num_threads=4)

    frames: List[PoseFrame] = []
    for i0 in range(0, len(samples), batch_size):
        chunk = samples[i0 : i0 + batch_size]
        rgbs = [_load_sample_rgb(s) for s in chunk]
        if pre_mode == "v3_area":
            x_b, metas = _legacy_v3_preprocess_batch(
                rgbs, input_hw, interp=cv2.INTER_AREA
            )
        elif pre_mode == "naive_linear":
            x_b, metas = _legacy_v3_preprocess_batch(
                rgbs, input_hw, interp=cv2.INTER_LINEAR
            )
        elif pre_mode == "v4_mipmap":
            x_b, metas = letterbox_and_normalize_batch_rgb(rgbs, input_hw)
        else:
            raise ValueError(f"Unknown pre_mode={pre_mode}")

        raw_outs = sess.run(None, {in_name: x_b})
        od = {nm: arr for nm, arr in zip(out_names, raw_outs)}
        decoded_batch = _decode_multi_np(
            od,
            input_hw=input_hw,
            center_threshold=0.35,
            kp_threshold=0.15,
            max_instances=16,
            subpixel_mode=subpixel_mode,
            adaptive_snap=use_adaptive,
            rescore_alpha=rescore_alpha,
            lever_arm_beta=lever_arm_beta,
            subpixel_center=subpixel_center,
        )
        for s, rgb, meta_lb, insts_dec in zip(chunk, rgbs, metas, decoded_batch):
            pose_insts: List[PoseInstance] = []
            for rank, item in enumerate(insts_dec, start=1):
                kps_list = item["keypoints"]
                xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                xy_orig = unletterbox_keypoints(xy, meta_lb)
                kdict: Dict[str, PosePoint] = {}
                for ki, kname in enumerate(kp_names):
                    px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                    sc_k = float(kps_list[ki][2])
                    if np.isfinite(px) and np.isfinite(py):
                        kdict[kname] = PosePoint(
                            x=px,
                            y=py,
                            visibility=int(KeypointVisibility.VISIBLE),
                            score=sc_k,
                        )
                if kdict:
                    pose_insts.append(
                        PoseInstance(
                            instance_name=f"mouse_{rank}",
                            keypoints=kdict,
                            track_id=rank,
                            score=float(item["score"]),
                            is_predicted=True,
                        )
                    )
            frames.append(
                PoseFrame(
                    frame_index=int(s.frame_index),
                    instances=pose_insts,
                    image_path=s.image_path.name if s.image_path is not None else "",
                    image_width=int(rgb.shape[1]),
                    image_height=int(rgb.shape[0]),
                    video_name=str(s.source_group or ""),
                    source_image_path=str(s.image_path)
                    if s.image_path is not None
                    else None,
                )
            )
    return PoseDataset(
        frames=frames,
        keypoints=list(schema.keypoints),
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=True,
        source_format="fastpose_ablation",
    )


def _predict_single_ablation(
    onnx_path: Path,
    samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    pre_mode: str = "v3_area",
    subpixel_mode: str = "centroid",
    batch_size: int = 16,
) -> PoseDataset:
    """Controlled single-animal decoder ablation (v3 local-window vs v4 logit-DARK+SimCC)."""
    meta = json.loads(onnx_metadata_path_for(onnx_path).read_text(encoding="utf-8"))
    cfg = meta["config"]
    input_hw = tuple(int(v) for v in cfg["input_size"])
    kp_names = list(cfg.get("keypoint_names") or meta["schema"]["keypoints"])
    sess, in_name, out_names = _make_ort_session(onnx_path, num_threads=4)
    frames: List[PoseFrame] = []
    for i0 in range(0, len(samples), batch_size):
        chunk = samples[i0 : i0 + batch_size]
        rgbs = [_load_sample_rgb(s) for s in chunk]
        if pre_mode == "v3_area":
            x_b, metas = _legacy_v3_preprocess_batch(
                rgbs, input_hw, interp=cv2.INTER_AREA
            )
        else:
            x_b, metas = letterbox_and_normalize_batch_rgb(rgbs, input_hw)
        raw_outs = sess.run(None, {in_name: x_b})
        od = {nm: arr for nm, arr in zip(out_names, raw_outs)}
        decoded_single = _decode_single_np(
            od,
            input_hw=input_hw,
            score_threshold=0.25,
            subpixel_mode=subpixel_mode,
        )
        for s, rgb, meta_lb, kps_list in zip(chunk, rgbs, metas, decoded_single):
            insts: List[PoseInstance] = []
            if kps_list:
                xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                xy_orig = unletterbox_keypoints(xy, meta_lb)
                kdict: Dict[str, PosePoint] = {}
                valid_scores: List[float] = []
                for ki, kname in enumerate(kp_names):
                    px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                    sc_k = float(kps_list[ki][2])
                    if np.isfinite(px) and np.isfinite(py):
                        kdict[kname] = PosePoint(
                            x=px,
                            y=py,
                            visibility=int(KeypointVisibility.VISIBLE),
                            score=sc_k,
                        )
                        valid_scores.append(sc_k)
                if kdict:
                    insts = [
                        PoseInstance(
                            instance_name="mouse_1",
                            keypoints=kdict,
                            track_id=1,
                            score=float(np.mean(valid_scores)),
                            is_predicted=True,
                        )
                    ]
            frames.append(
                PoseFrame(
                    frame_index=int(s.frame_index),
                    instances=insts,
                    image_path=s.image_path.name if s.image_path is not None else "",
                    image_width=int(rgb.shape[1]),
                    image_height=int(rgb.shape[0]),
                    video_name=str(s.source_group or ""),
                    source_image_path=str(s.image_path)
                    if s.image_path is not None
                    else None,
                )
            )
    return PoseDataset(
        frames=frames,
        keypoints=list(schema.keypoints),
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=False,
        source_format="fastpose_single_ablation",
    )


def _train_export_eval_v4(
    *,
    run_dir: Path,
    train_samples: Sequence[PoseSample],
    eval_samples: Sequence[PoseSample],
    eval_gt_ds: PoseDataset,
    schema: PoseSchema,
    train_cfg: FastPoseTrainConfig,
    eval_kwargs: Mapping[str, Any],
    also_int8: bool = True,
    also_tta: bool = False,
) -> Dict[str, Any]:
    """Train (or load cached) zero-val-leakage v4 checkpoint, export FP32+INT8, measure fusion drift."""
    cache_json = run_dir / "eval_cache_v4.json"
    if cache_json.is_file():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    ckpt = run_dir / "last.pt"
    onnx_fp32 = run_dir / "best.onnx"
    if not ckpt.is_file():
        res = train_fastpose(
            None,
            run_dir,
            config=train_cfg,
            pose_schema=schema,
            train_samples=train_samples,
            val_samples=[],
        )
        train_s = float(res.train_seconds)
        n_params = int(res.num_parameters)
    else:
        sd = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
        train_s = float(sd.get("train_seconds", 0.0))
        n_params = int(sd.get("num_parameters", 0))
        if not onnx_fp32.is_file():
            export_fastpose_onnx(ckpt, onnx_fp32)

    # Verify algebraic RepVGG + Conv-BN fusion drift on trained checkpoint
    payload = safe_torch_load(ckpt, map_location="cpu")
    m_cfg = FastPoseConfig.from_dict(payload["config"])
    m_unfused = FastPoseNet(m_cfg).eval()
    m_unfused.load_state_dict(payload["model_state"])
    m_fused = FastPoseNet(m_cfg).eval()
    m_fused.load_state_dict(payload["model_state"])
    m_fused.fuse_for_inference()
    fused_params = int(sum(p.numel() for p in m_fused.parameters()))
    torch.manual_seed(0)
    x_probe = torch.randn(1, 3, int(m_cfg.input_size[0]), int(m_cfg.input_size[1]))
    with torch.inference_mode():
        o_u = m_unfused(x_probe)
        o_f = m_fused(x_probe)
    max_fusion_diff = max(
        float((o_u[k] - o_f[k]).abs().max().item()) for k in o_u if k in o_f
    )

    pred_fp32 = FastPosePredictor(
        onnx_fp32, backend="onnx", device="cpu", ort_provider="cpu"
    )
    pds = _predict_samples_fastpose(pred_fp32, eval_samples, schema)
    ev = evaluate_comprehensive_pose(eval_gt_ds, pds, **eval_kwargs)
    ev["train_seconds"] = round(train_s, 2)
    ev["num_parameters"] = int(n_params)
    ev["fused_parameters"] = int(fused_params)
    ev["max_fusion_abs_diff"] = float(f"{max_fusion_diff:.3e}")
    ev["fp32_size_mb"] = round(onnx_fp32.stat().st_size / (1024 * 1024), 3)

    if also_tta:
        pred_tta = FastPosePredictor(
            onnx_fp32, backend="onnx", device="cpu", ort_provider="cpu", flip_tta=True
        )
        pds_tta = _predict_samples_fastpose(pred_tta, eval_samples, schema)
        ev["flip_tta"] = _strip_per_frame(
            evaluate_comprehensive_pose(eval_gt_ds, pds_tta, **eval_kwargs)
        )

    if also_int8:
        int8_path = run_dir / "best_int8_pc.onnx"
        if not int8_path.is_file():
            cal_imgs = [_load_sample_rgb(s) for s in train_samples[:48]]
            quantize_fastpose_onnx_int8(
                onnx_fp32,
                int8_path,
                calibration_images_rgb=cal_imgs,
                per_channel=True,
            )
        pred_i8 = FastPosePredictor(
            int8_path, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pds_i8 = _predict_samples_fastpose(pred_i8, eval_samples, schema)
        ev_i8 = _strip_per_frame(
            evaluate_comprehensive_pose(eval_gt_ds, pds_i8, **eval_kwargs)
        )
        ev_i8["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 3)
        ev["int8_pc"] = ev_i8

    ev["shift_x_left_fix_v2"] = True
    save_json_clean(cache_json, ev)
    return ev


def _load_oft13_split() -> Tuple[
    PoseSchema, List[PoseSample], List[PoseSample], PoseDataset, Dict[str, Any]
]:
    """Exact same N=78 -> 30 TVM5K OFT 13-KP split as Stage 4 Table 4."""
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    oft_schema = PoseSchema(
        version="1.0",
        keypoints=list(OFT_13_KPS),
        edges=list(OFT_13_EDGES),
        symmetry_pairs=list(OFT_13_SYMS),
    )
    oft_all = _project_single_animal_samples(
        tvm["oft_13kp_all"], TOPVIEW_MOUSE_27_KEYPOINTS, OFT_13_KPS
    )
    perm_oft = np.random.default_rng(42).permutation(len(oft_all))
    oft_tr = [oft_all[int(i)] for i in perm_oft[:-30]]
    oft_te = [oft_all[int(i)] for i in perm_oft[-30:]]
    oft_gt_ds = _samples_to_pose_dataset(
        oft_te, oft_schema, source_format="tvm5k_oft_13kp"
    )
    oft_eval_kw = dict(
        eval_keypoints=OFT_13_KPS,
        symmetry_pairs=OFT_13_SYMS,
        bbox_areas_by_frame=tvm["oft_13kp_areas"],
        n_boot=2000,
        seed=42,
    )
    return oft_schema, oft_tr, oft_te, oft_gt_ds, oft_eval_kw


def run_gpu_steps(device: str) -> None:
    """Run all 3-seed zero-val-leakage FastPose v4 training runs on MPS/CUDA."""
    STAGE6_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 6 GPU STEPS (device={device}) ===", flush=True)

    # 1. MARS N=200 pools (exact same leak-free 3-seed pools as Stage 1!)
    mars_schema = make_mars_schema()
    eval_samples, eval_gt_ds, frame_meta = load_mars_eval_400(MARS_ROOT)
    eval_indices = {int(s.frame_index) for s in eval_samples}
    visual_implant_gt = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    mars_eval_kw = dict(
        eval_keypoints=MARS_KPS,
        symmetry_pairs=MARS_SYMS,
        mars_frame_meta=frame_meta,
        mars_visual_implant_gt=visual_implant_gt,
        n_boot=2000,
        seed=42,
    )
    pools_n200 = {
        sd: sample_leakfree_mars_pool(
            MARS_ROOT, n_total=200, eval_indices=eval_indices, guard_band=15, seed=sd
        )
        for sd in SEEDS
    }
    aug_pol = PoseAugmentConfig(polarity_invert_prob=0.15, bg_washout_prob=0.08)

    # 6C-1: Small-dataset EMA lag causal control on MARS N=200 (v3 R18 fixed EMA 0.99 vs adaptive EMA)
    for tag, adaptive_ema in [
        ("mars_r18_fixed_ema099", False),
        ("mars_r18_adaptive_ema", True),
    ]:
        for sd in SEEDS:
            print(f"  [6C-1 EMA Control] {tag} seed={sd} ...", flush=True)
            cfg = FastPoseTrainConfig(
                variant="small",
                backbone="resnet18",
                pretrained=True,
                mode="multi",
                input_size=(192, 320),
                kp_stride=4,
                use_sppf=False,
                epochs=25,
                batch_size=16,
                device=device,
                seed=sd,
                kp_offset_max=1.55,
                predict_scale=True,
                subpixel_mode="dark",
                unbiased_gaussian=True,
                center_mode="anatomical_centroid",
                scale_normalized_loss=True,
                oks_weight=1.0,
                scale_weight=0.25,
                adaptive_ema=adaptive_ema,
                select_best_on_val=False,
                augment=aug_pol,
            )
            _train_export_eval_v4(
                run_dir=STAGE6_DIR / f"{tag}_s{sd}",
                train_samples=pools_n200[sd],
                eval_samples=eval_samples,
                eval_gt_ds=eval_gt_ds,
                schema=mars_schema,
                train_cfg=cfg,
                eval_kwargs=mars_eval_kw,
                also_int8=(sd == 42),
            )

    # 6C-2: MARS N=200 v4 ShuffleNetV2 (192x320 & 256x448, 25ep & 40ep YOLO11n-matched)
    # + v4 HRNet-W18s Born-Again Self-KD (25ep).
    # Strict zero-extra-data distillation: same-seed v3 HRNet-W18s teacher trained on pools_n200[sd]!
    mars_v4_specs: List[
        Tuple[str, str, Tuple[int, int], bool, bool, int, float, float, float]
    ] = [
        (
            "mars_v4_shuf_rep_kd_192x320",
            "shufflenet_v2",
            (192, 320),
            False,
            False,
            25,
            2e-3,
            1.0,
            0.5,
        ),
        (
            "mars_v4_shuf_rep_kd_256x448",
            "shufflenet_v2",
            (256, 448),
            False,
            False,
            25,
            2e-3,
            1.0,
            0.5,
        ),
        (
            "mars_v4_shuf_rep_kd40_192x320",
            "shufflenet_v2",
            (192, 320),
            False,
            False,
            40,
            1.5e-3,
            0.5,
            0.25,
        ),
        (
            "mars_v4_shuf_rep_kd40_256x448",
            "shufflenet_v2",
            (256, 448),
            False,
            False,
            40,
            1.5e-3,
            0.5,
            0.25,
        ),
        (
            "mars_v4_h18s_rep_selfkd_192x320",
            "hrnet_w18_small_v2",
            (192, 320),
            True,
            True,
            25,
            2e-3,
            1.0,
            0.5,
        ),
        (
            "mars_v4_shuf_rep_nokd40_192x320",
            "shufflenet_v2",
            (192, 320),
            False,
            False,
            40,
            1.5e-3,
            0.0,
            0.0,
        ),
    ]
    for (
        tag,
        bb,
        in_hw,
        fuse_s32,
        do_tta,
        ep_cnt,
        lr_val,
        dw_val,
        cwd_val,
    ) in mars_v4_specs:
        for sd in SEEDS:
            rdir_kd = STAGE6_DIR / f"{tag}_s{sd}"
            cache_kd = rdir_kd / "eval_cache_v4.json"
            if dw_val > 0.0 and cache_kd.is_file():
                cached_kd = json.loads(cache_kd.read_text(encoding="utf-8"))
                if not cached_kd.get("shift_x_left_fix_v2"):
                    print(
                        f"  [P0-4 Clean Re-Run] Removing pre-shift-fix cache: {rdir_kd.name}",
                        flush=True,
                    )
                    shutil.rmtree(rdir_kd)
            teacher_ckpt = (
                SUITE_DIR / "stage1_mars" / f"n200_v3_h18s_full_s{sd}" / "last.pt"
            )
            if dw_val > 0.0:
                assert teacher_ckpt.is_file(), (
                    f"Missing same-seed teacher: {teacher_ckpt}"
                )
            print(
                f"  [6C-2 MARS v4] {tag} seed={sd} (dw={dw_val}) ...",
                flush=True,
            )
            cfg = FastPoseTrainConfig(
                variant="small" if bb == "hrnet_w18_small_v2" else "nano",
                backbone=bb,
                pretrained=True,
                mode="multi",
                input_size=in_hw,
                kp_stride=4,
                use_sppf=False,
                fuse_hrnet_s32=fuse_s32,
                use_repvgg_heads=True,
                epochs=ep_cnt,
                batch_size=16,
                lr=lr_val,
                device=device,
                seed=sd,
                kp_offset_max=1.55,
                predict_scale=True,
                subpixel_mode="dark",
                unbiased_gaussian=True,
                center_mode="anatomical_centroid",
                scale_normalized_loss=True,
                oks_weight=1.0,
                scale_weight=0.25,
                adaptive_ema=True,
                teacher_weights=str(teacher_ckpt) if dw_val > 0.0 else None,
                distill_weight=dw_val,
                distill_flip_tta=bool(dw_val > 0.0),
                distill_cwd_weight=cwd_val,
                select_best_on_val=False,
                augment=aug_pol,
            )
            _train_export_eval_v4(
                run_dir=rdir_kd,
                train_samples=pools_n200[sd],
                eval_samples=eval_samples,
                eval_gt_ds=eval_gt_ds,
                schema=mars_schema,
                train_cfg=cfg,
                eval_kwargs=mars_eval_kw,
                also_int8=True,
                also_tta=(do_tta and sd == 42),
            )

    # 6C-3: TVM5K OFT 13-KP Single-Animal matched 3-seed v3 vs v4 + factorized R18 controls
    oft_schema, oft_tr, oft_te, oft_gt_ds, oft_eval_kw = _load_oft13_split()
    oft_specs = [
        # (tag, backbone, variant, rep_compact_relu, single_v4_loss, adaptive_ema)
        ("oft13_v3_shuf", "shufflenet_v2", "nano", False, False, False),
        ("oft13_v4_shuf_compact", "shufflenet_v2", "nano", True, True, True),
        ("oft13_v3_r18", "resnet18", "small", False, False, False),
        ("oft13_v3_r18_adpema", "resnet18", "small", False, False, True),
        ("oft13_v4_r18_loss_ema", "resnet18", "small", False, True, True),
        ("oft13_v4_r18_compact", "resnet18", "small", True, True, True),
    ]
    for tag, bb, var, is_rep_compact, is_v4_loss, is_adp_ema in oft_specs:
        for sd in SEEDS:
            print(f"  [6C-3 OFT13 3-Seed] {tag} seed={sd} ...", flush=True)
            cfg = FastPoseTrainConfig(
                variant=var,
                backbone=bb,
                pretrained=True,
                mode="single",
                input_size=(192, 256),
                kp_stride=2,
                use_sppf=False,
                head_act="relu" if is_rep_compact else "silu",
                use_repvgg_heads=is_rep_compact,
                compact_heads=is_rep_compact,
                single_v4_loss=is_v4_loss,
                adaptive_ema=is_adp_ema,
                epochs=30,
                batch_size=16,
                device=device,
                seed=sd,
                unbiased_gaussian=True,
                subpixel_mode="dark",
                select_best_on_val=False,
                augment=PoseAugmentConfig(polarity_invert_prob=0.25),
            )
            _train_export_eval_v4(
                run_dir=STAGE6_DIR / f"{tag}_s{sd}",
                train_samples=oft_tr,
                eval_samples=oft_te,
                eval_gt_ds=oft_gt_ds,
                schema=oft_schema,
                train_cfg=cfg,
                eval_kwargs=oft_eval_kw,
                also_int8=True,
            )

    # 6C-4: Matched score_threshold=0.0 (100% KP recall) Truncated-R50-S4 & Scratch-UNet-f24 proxies (P0-3)
    proxies_t0_json = STAGE6_DIR / "oft13_matched_thresh0_proxies.json"
    if not proxies_t0_json.is_file():
        print(
            "  [6C-4 P0-3] Training matched score_threshold=0.0 Truncated-R50-S4 & Scratch-UNet-f24 on OFT-13KP ...",
            flush=True,
        )
        dlc_t0 = train_and_eval_dlc_resnet50(
            oft_tr,
            oft_te,
            oft_schema,
            input_size=(192, 256),
            epochs=35,
            batch_size=16,
            device_name=device,
            seed=42,
            score_threshold=0.0,
            val_best_checkpoint=False,
        )
        ev_dlc_t0 = evaluate_comprehensive_pose(
            oft_gt_ds, dlc_t0["pred_dataset"], **oft_eval_kw
        )
        ev_dlc_t0["train_seconds"] = round(float(dlc_t0.get("train_seconds", 0.0)), 2)
        ev_dlc_t0["num_parameters"] = int(dlc_t0.get("num_parameters", 0))
        ev_dlc_t0["score_threshold"] = 0.0

        sleap_t0 = train_and_eval_sleap_single(
            oft_tr,
            oft_te,
            oft_schema,
            input_size=(192, 256),
            epochs=80,
            batch_size=16,
            device_name=device,
            seed=42,
            score_threshold=0.0,
            val_best_checkpoint=False,
        )
        ev_sleap_t0 = evaluate_comprehensive_pose(
            oft_gt_ds, sleap_t0["pred_dataset"], **oft_eval_kw
        )
        ev_sleap_t0["train_seconds"] = round(
            float(sleap_t0.get("train_seconds", 0.0)), 2
        )
        ev_sleap_t0["num_parameters"] = int(sleap_t0.get("num_parameters", 0))
        ev_sleap_t0["score_threshold"] = 0.0
        save_json_clean(
            proxies_t0_json,
            {
                "truncated_r50_s4_thresh0": _strip_per_frame(ev_dlc_t0),
                "scratch_unet_f24_thresh0": _strip_per_frame(ev_sleap_t0),
            },
        )

    # 6C-5: Cohort C strictly OFT_38-free oft95 FastPose v4 models (ShuffleNetV2 & ResNet-18, P1-6)
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    oft38_cache = REV_DIR / "oft38_overlap_audit.json"
    if oft38_cache.is_file():
        old_aud = json.loads(oft38_cache.read_text(encoding="utf-8"))
        if "per_video_overlap_counts" not in old_aud:
            oft38_cache.unlink()
    oft38_names = set(_find_oft38_overlapping_names(tvm))
    oft_95_raw = [
        s
        for s in tvm["oft_13kp_all"]
        if s.image_path is not None and s.image_path.name not in oft38_names
    ]
    oft_95 = _project_single_animal_samples(
        oft_95_raw, TOPVIEW_MOUSE_27_KEYPOINTS, OFT_13_KPS
    )
    for tag, bb, var in [
        ("v4_shufflenet_int8", "shufflenet_v2", "nano"),
        ("v4_r18_int8", "resnet18", "small"),
    ]:
        rdir_c = STAGE6_DIR / f"cohort_c_oft95_{tag}"
        i8_c = rdir_c / "best_int8_pc.onnx"
        if not i8_c.is_file():
            print(f"  [6C-5 Cohort C v4 oft95] Training {tag} ({bb}) ...", flush=True)
            train_fastpose(
                None,
                rdir_c,
                config=FastPoseTrainConfig(
                    variant=var,
                    backbone=bb,
                    pretrained=True,
                    mode="single",
                    input_size=(192, 256),
                    kp_stride=2,
                    use_sppf=False,
                    head_act="relu",
                    use_repvgg_heads=True,
                    compact_heads=True,
                    single_v4_loss=True,
                    adaptive_ema=True,
                    epochs=30,
                    batch_size=16,
                    device=device,
                    seed=42,
                    unbiased_gaussian=True,
                    subpixel_mode="dark",
                    select_best_on_val=False,
                    augment=PoseAugmentConfig(polarity_invert_prob=0.25),
                ),
                pose_schema=oft_schema,
                train_samples=oft_95,
                val_samples=[],
            )
            cal_imgs_c = [_load_sample_rgb(s) for s in oft_95[:48]]
            quantize_fastpose_onnx_int8(
                rdir_c / "best.onnx",
                i8_c,
                calibration_images_rgb=cal_imgs_c,
                per_channel=True,
            )

    # 6C-6: YOLO11n-Pose small-sample controls (mosaic=0.0, close_mosaic=0, erasing=0.0, nbs=16; P1-4)
    yolo_small_kw = {"mosaic": 0.0, "close_mosaic": 0, "erasing": 0.0, "nbs": 16}
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    tri_eval_kw = dict(
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
    )
    for sd in SEEDS:
        print(
            f"  [6C-6 YOLO11n Control] MARS N=200 mosaic=0,nbs=16 seed={sd} ...",
            flush=True,
        )
        _train_and_eval_yolo11n_pose(
            pools_n200[sd],
            eval_samples,
            eval_gt_ds,
            schema=mars_schema,
            run_dir=STAGE6_DIR / f"yolo11n_nomosaic_nbs16_mars_n200_s{sd}",
            imgsz=320,
            epochs=40,
            seed=sd,
            device=device,
            eval_kwargs=mars_eval_kw,
            extra_train_kwargs=yolo_small_kw,
        )
        print(
            f"  [6C-6 YOLO11n Control] Tri-Mouse LVO N=53 mosaic=0,nbs=16 seed={sd} ...",
            flush=True,
        )
        _train_and_eval_yolo11n_pose(
            tri["train_12"],
            tri["test_12"],
            tri["test_12_ds"],
            schema=tri["schema_12"],
            run_dir=STAGE6_DIR / f"yolo11n_nomosaic_nbs16_trimouse_n53_s{sd}",
            imgsz=320,
            epochs=40,
            seed=sd,
            device=device,
            eval_kwargs=tri_eval_kw,
            extra_train_kwargs=yolo_small_kw,
        )

    print("  [GPU STEPS DONE]", flush=True)


def _profile_end_to_end_v3_vs_v4(
    onnx_path: Path,
    input_hw: Tuple[int, int],
    *,
    mode: str,  # "multi" | "single"
    pipeline: str,  # "v3" | "v4"
    raw_img: np.ndarray,
    num_threads: int = 4,
    repeats: int = 5,
    n_iters: int = 30,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """Unified single-session steady-state Apple M2 pure-CPU Pre+Fwd+Dec benchmark."""
    sess, in_name, out_names = _make_ort_session(onnx_path, num_threads=num_threads)
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    rgbs = [raw_img for _ in range(batch_size)]

    def _run_pre() -> np.ndarray:
        if mode == "yolo":
            if pipeline == "v4":
                return _yolo_v4_lut_preprocess_batch(rgbs, (h_in, w_in))
            dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)
            arrs = []
            for rgb in rgbs:
                lb = letterbox_image_and_keypoints(rgb, dummy_kps, (h_in, w_in))[0]
                arrs.append(
                    np.ascontiguousarray(
                        np.transpose(lb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
                    )
                )
            return np.stack(arrs, axis=0)
        if pipeline == "v3":
            x_b, _ = _legacy_v3_preprocess_batch(
                rgbs, (h_in, w_in), interp=cv2.INTER_AREA
            )
            return x_b
        x_b, _ = letterbox_and_normalize_batch_rgb(rgbs, (h_in, w_in))
        return x_b

    def _run_dec(outs_list: List[np.ndarray]) -> int:
        if mode == "yolo":
            return _yolo_nms_and_decode(outs_list[0])
        od = {nm: arr for nm, arr in zip(out_names, outs_list)}
        if mode == "multi":
            if pipeline == "v3":
                res_b = _decode_multi_np(
                    od,
                    input_hw=(h_in, w_in),
                    center_threshold=0.35,
                    kp_threshold=0.15,
                    max_instances=16,
                    subpixel_mode="dark",
                    adaptive_snap=True,
                    rescore_alpha=1.0,
                    lever_arm_beta=0.0,
                    subpixel_center=False,
                )
            else:
                res_b = _decode_multi_np(
                    od,
                    input_hw=(h_in, w_in),
                    center_threshold=0.35,
                    kp_threshold=0.15,
                    max_instances=16,
                    subpixel_mode="dark",
                    adaptive_snap=True,
                    rescore_alpha=0.25,
                    lever_arm_beta=0.25,
                    subpixel_center=True,
                )
            return len(res_b[0]) if res_b else 0
        # single-animal
        _decode_single_np(
            od,
            input_hw=(h_in, w_in),
            score_threshold=0.25,
            subpixel_mode="centroid" if pipeline == "v3" else "dark",
        )
        return 1

    # Warmup
    x_real = _run_pre()
    warm_outs = sess.run(None, {in_name: x_real})
    for _ in range(5):
        warm_outs = sess.run(None, {in_name: x_real})
    n_dec = _run_dec(warm_outs)
    if n_dec < 1:
        raise RuntimeError(f"Decoded 0 instances on {onnx_path.name} ({pipeline})")

    pre_r: List[float] = []
    fwd_r: List[float] = []
    dec_r: List[float] = []
    tot_r: List[float] = []
    fps_r: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        x_b = x_real
        for _ in range(n_iters):
            x_b = _run_pre()
        t_pre = (time.perf_counter() - t0) * 1000.0 / float(n_iters * batch_size)

        t1 = time.perf_counter()
        last_outs = warm_outs
        for _ in range(n_iters):
            last_outs = sess.run(None, {in_name: x_b})
        t_fwd = (time.perf_counter() - t1) * 1000.0 / float(n_iters * batch_size)

        t2 = time.perf_counter()
        for _ in range(n_iters):
            n_dec = _run_dec(last_outs)
        t_dec = (time.perf_counter() - t2) * 1000.0 / float(n_iters * batch_size)

        t_tot = t_pre + t_fwd + t_dec
        pre_r.append(t_pre)
        fwd_r.append(t_fwd)
        dec_r.append(t_dec)
        tot_r.append(t_tot)
        fps_r.append(1000.0 / max(1e-6, t_tot))

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "pipeline": pipeline,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "threads": int(num_threads),
        "batch_size": int(batch_size),
        "decoded_instances": int(n_dec),
        "pre_ms_mean": round(float(np.mean(pre_r)), 3),
        "fwd_ms_mean": round(float(np.mean(fwd_r)), 3),
        "dec_ms_mean": round(float(np.mean(dec_r)), 3),
        "total_ms_mean": round(float(np.mean(tot_r)), 3),
        "fps_mean": round(float(np.mean(fps_r)), 2),
        "fps_sd": round(float(np.std(fps_r, ddof=1)) if len(fps_r) > 1 else 0.0, 2),
        "peak_rss_mb": round(float(rss_mb), 1),
    }


def run_cpu_steps(*, refresh_hw: bool = False) -> Dict[str, Any]:
    """Run pure-CPU zero-retraining ablations, hardware profiling, Holm stats, and JSON merge."""
    STAGE6_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== STAGE 6 CPU STEPS (Apple M2 4 P-core pure CPU) ===", flush=True)
    existing_s6 = (
        json.loads(STAGE6_JSON.read_text(encoding="utf-8"))
        if STAGE6_JSON.is_file()
        else None
    )

    mars_schema = make_mars_schema()
    mars_eval_samples, mars_eval_gt_ds, mars_frame_meta = load_mars_eval_400(MARS_ROOT)
    visual_implant_gt = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    mars_eval_kw = dict(
        eval_keypoints=MARS_KPS,
        symmetry_pairs=MARS_SYMS,
        mars_frame_meta=mars_frame_meta,
        mars_visual_implant_gt=visual_implant_gt,
        n_boot=2000,
        seed=42,
    )

    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    oft_schema, oft_tr, oft_te, oft_gt_ds, oft_eval_kw = _load_oft13_split()

    # ------------------------------------------------------------------
    # 6A-1: Zero-Retraining Causal Component Ablation on Frozen v3 Models (MARS)
    # ------------------------------------------------------------------
    print(
        "  [6A-1] Zero-retraining preprocessing & decoder causal ablation ...",
        flush=True,
    )
    frozen_mars_models: Dict[str, Path] = {
        "v3_r18_fp32": SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best.onnx",
        "v3_r18_int8": SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best_int8_pc.onnx",
        "v3_h18s_int8": SUITE_DIR
        / "stage1_mars/n200_v3_h18s_full_s42/best_int8_pc.onnx",
        "v3_shuf_int8": SUITE_DIR
        / "stage1_mars/n200_v3_shufflenet_full_s42/best_int8_pc.onnx",
        "v3_mv3_cle_qat": SUITE_DIR
        / "r1_revisions/stage1_mv3_cle_qat_v3fix/best_qat_a8w8.onnx",
        "v3_n400_h18s_fp32": SUITE_DIR
        / "stage1_mars/n400_v3_h18s_scale_oks_s42/best.onnx",
    }

    zero_retrain_mars: Dict[str, Dict[str, Any]] = {}
    mars_pred_ds: Dict[str, PoseDataset] = {}
    for mtag, mpath in frozen_mars_models.items():
        assert mpath.is_file(), f"Missing frozen v3 ONNX: {mpath}"
        p_v3 = _predict_multi_ablation(
            mpath,
            mars_eval_samples,
            mars_schema,
            pre_mode="v3_area",
            rescore_alpha=1.0,
            lever_arm_beta=0.0,
            subpixel_center=False,
        )
        ev_v3 = evaluate_comprehensive_pose(mars_eval_gt_ds, p_v3, **mars_eval_kw)

        pred_v4 = FastPosePredictor(
            mpath, backend="onnx", device="cpu", ort_provider="cpu"
        )
        p_v4 = _predict_samples_fastpose(pred_v4, mars_eval_samples, mars_schema)
        ev_v4 = evaluate_comprehensive_pose(mars_eval_gt_ds, p_v4, **mars_eval_kw)

        mars_pred_ds[f"{mtag}_v3"] = p_v3
        mars_pred_ds[f"{mtag}_v4"] = p_v4
        rec: Dict[str, Any] = {
            "v3_baseline": _strip_per_frame(ev_v3),
            "v4_zero_retrain": _strip_per_frame(ev_v4),
        }
        if mtag == "v3_n400_h18s_fp32":
            pred_v4_tta = FastPosePredictor(
                mpath, backend="onnx", device="cpu", ort_provider="cpu", flip_tta=True
            )
            p_v4_tta = _predict_samples_fastpose(
                pred_v4_tta, mars_eval_samples, mars_schema
            )
            ev_v4_tta = evaluate_comprehensive_pose(
                mars_eval_gt_ds, p_v4_tta, **mars_eval_kw
            )
            rec["v4_zero_retrain_flip_tta"] = _strip_per_frame(ev_v4_tta)
        zero_retrain_mars[mtag] = rec
        print(
            f"    {mtag}: OKS10 {ev_v3['bbox_oks_map_010'] * 100:.2f} -> "
            f"{ev_v4['bbox_oks_map_010'] * 100:.2f} "
            f"({(ev_v4['bbox_oks_map_010'] - ev_v3['bbox_oks_map_010']) * 100:+.2f})",
            flush=True,
        )

    # Detailed step-by-step causal ablation on v3_r18_int8 (preprocessing + each decoder upgrade)
    r18_i8_path = frozen_mars_models["v3_r18_int8"]
    r18_causal_steps = [
        ("s0_v3_area_v3_dec", "v3_area", 1.0, 0.0, False),
        ("s1a_naive_linear_v3_dec", "naive_linear", 1.0, 0.0, False),
        ("s1b_v4_mipmap_v3_dec", "v4_mipmap", 1.0, 0.0, False),
        ("s2_plus_subpixel_center_dark", "v4_mipmap", 1.0, 0.0, True),
        ("s3_plus_lever_arm_snap", "v4_mipmap", 1.0, 0.25, True),
        ("s4_plus_pose_rescore_full_v4", "v4_mipmap", 0.25, 0.25, True),
    ]
    causal_ablation_r18_int8: Dict[str, Any] = {}
    for stag, pmode, r_alpha, la_beta, sp_ctr in r18_causal_steps:
        pds_s = _predict_multi_ablation(
            r18_i8_path,
            mars_eval_samples,
            mars_schema,
            pre_mode=pmode,
            rescore_alpha=r_alpha,
            lever_arm_beta=la_beta,
            subpixel_center=sp_ctr,
        )
        ev_s = evaluate_comprehensive_pose(mars_eval_gt_ds, pds_s, **mars_eval_kw)
        causal_ablation_r18_int8[stag] = _strip_per_frame(ev_s)
        mars_pred_ds[f"r18_causal_{stag}"] = pds_s
        print(
            f"    [Causal R18 INT8] {stag}: OKS10={ev_s['bbox_oks_map_010'] * 100:.2f} "
            f"OKS05={ev_s['oks_map_005'] * 100:.2f} PCK={ev_s['pck_020L_uncond'] * 100:.2f}",
            flush=True,
        )

    # Also test naive INTER_LINEAR vs v4 mipmap on h18s_int8 & shuf_int8 (cross-backbone aliasing proof)
    preprocess_aliasing_audit: Dict[str, Dict[str, Any]] = {}
    for mtag in ("v3_r18_int8", "v3_h18s_int8", "v3_shuf_int8"):
        mp = frozen_mars_models[mtag]
        row: Dict[str, Any] = {}
        for pmode in ("v3_area", "naive_linear", "v4_mipmap"):
            pds_p = _predict_multi_ablation(
                mp,
                mars_eval_samples,
                mars_schema,
                pre_mode=pmode,
                rescore_alpha=1.0,
                lever_arm_beta=0.0,
                subpixel_center=False,
            )
            ev_p = evaluate_comprehensive_pose(mars_eval_gt_ds, pds_p, **mars_eval_kw)
            row[pmode] = {
                "bbox_oks_map_010": ev_p["bbox_oks_map_010"],
                "oks_map_005": ev_p["oks_map_005"],
                "pck_020L_uncond": ev_p["pck_020L_uncond"],
                "rmse_px": ev_p["rmse_px"],
            }
        preprocess_aliasing_audit[mtag] = row

    # ------------------------------------------------------------------
    # 6A-2: Cross-Corpus Zero-Retraining v4 Audit (Tri-Mouse LVO, Panoptic IID, 50 Empty Arenas, Single-Animal)
    # ------------------------------------------------------------------
    print("  [6A-2] Cross-corpus zero-retraining v4 audit ...", flush=True)
    # (a) maDLC Tri-Mouse LVO N=53 (seed 42 frozen v3 HRNet-W18s)
    tri_schema = tri["schema_12"]
    tri_onnx = SUITE_DIR / "stage3_fewshot/trimouse_lvo_n53_v3_h18s_s42/best.onnx"
    tri_eval_kw = dict(
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
        n_boot=2000,
        seed=42,
    )
    tri_p_v3 = _predict_multi_ablation(
        tri_onnx,
        tri["test_12"],
        tri_schema,
        pre_mode="v3_area",
        rescore_alpha=1.0,
        lever_arm_beta=0.0,
        subpixel_center=False,
    )
    tri_ev_v3 = evaluate_comprehensive_pose(tri["test_12_ds"], tri_p_v3, **tri_eval_kw)
    tri_pred_v4 = FastPosePredictor(
        tri_onnx, backend="onnx", device="cpu", ort_provider="cpu"
    )
    tri_p_v4 = _predict_samples_fastpose(tri_pred_v4, tri["test_12"], tri_schema)
    tri_ev_v4 = evaluate_comprehensive_pose(tri["test_12_ds"], tri_p_v4, **tri_eval_kw)
    print(
        f"    TriMouse LVO: OKS10 {tri_ev_v3['bbox_oks_map_010'] * 100:.2f} -> "
        f"{tri_ev_v4['bbox_oks_map_010'] * 100:.2f}, PCK {tri_ev_v3['pck_020L_uncond'] * 100:.2f} -> "
        f"{tri_ev_v4['pck_020L_uncond'] * 100:.2f}",
        flush=True,
    )

    # (b) Panoptic 10-Lab IID (27kp) + 50 Real Empty Arenas (pan_v3_h18s_dist INT8)
    pan_onnx = SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best_int8_pc.onnx"
    pan_schema = tvm["schema"]
    pan_eval_kw = dict(
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=list(pan_schema.symmetry_pairs),
        bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
        n_boot=2000,
        seed=42,
    )
    pan_p_v3 = _predict_multi_ablation(
        pan_onnx,
        tvm["panoptic_iid_test"],
        pan_schema,
        pre_mode="v3_area",
        rescore_alpha=1.0,
        lever_arm_beta=0.0,
        subpixel_center=False,
    )
    pan_ev_v3 = evaluate_comprehensive_pose(
        tvm["panoptic_iid_test_ds"], pan_p_v3, **pan_eval_kw
    )
    pan_pred_v4 = FastPosePredictor(
        pan_onnx, backend="onnx", device="cpu", ort_provider="cpu"
    )
    pan_p_v4 = _predict_samples_fastpose(
        pan_pred_v4, tvm["panoptic_iid_test"], pan_schema
    )
    pan_ev_v4 = evaluate_comprehensive_pose(
        tvm["panoptic_iid_test_ds"], pan_p_v4, **pan_eval_kw
    )
    # 50 real empty arena frames (v3 vs v4 FP parity check)
    empty_neg_v4 = _eval_empty_neg_fp(pan_pred_v4, tvm["real_empty_neg_samples"])
    empty_p_v3 = _predict_multi_ablation(
        pan_onnx,
        tvm["real_empty_neg_samples"],
        pan_schema,
        pre_mode="v3_area",
        rescore_alpha=1.0,
        lever_arm_beta=0.0,
        subpixel_center=False,
    )
    empty_fp_v3 = sum(1 for f in empty_p_v3.frames if len(f.instances) > 0)
    empty_neg_v3 = {
        "n_empty_frames": len(tvm["real_empty_neg_samples"]),
        "fp_frames": int(empty_fp_v3),
        "fp_rate": round(
            float(empty_fp_v3) / float(max(1, len(tvm["real_empty_neg_samples"]))), 4
        ),
    }
    print(
        f"    Panoptic 10-Lab IID: OKS10 {pan_ev_v3['bbox_oks_map_010'] * 100:.2f} -> "
        f"{pan_ev_v4['bbox_oks_map_010'] * 100:.2f}, empty FP: v3={empty_neg_v3['fp_frames']}/50 "
        f"v4={empty_neg_v4['fp_frames']}/50",
        flush=True,
    )

    # (c) Single-animal frozen v3 decoder check (Openfield 4kp + OFT 13kp: v3 centroid vs v4 dark)
    of_schema = PoseSchema(
        version="1.0",
        keypoints=list(OPENFIELD_KPS),
        edges=[("nose", "left_ear"), ("nose", "right_ear"), ("nose", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    of_te = _project_single_animal_samples(
        tvm["ood_openfield_test"], TOPVIEW_MOUSE_27_KEYPOINTS, OPENFIELD_KPS
    )
    of_gt_ds = _samples_to_pose_dataset(of_te, of_schema, source_format="openfield_4kp")
    of_eval_kw = dict(
        eval_keypoints=OPENFIELD_KPS,
        symmetry_pairs=[("left_ear", "right_ear")],
        bbox_areas_by_frame=tvm["ood_openfield_test_areas"],
        n_boot=2000,
        seed=42,
    )
    of_onnx = SUITE_DIR / "stage4_decode_hw/decode_openfield/best.onnx"
    of_ev_v3 = evaluate_comprehensive_pose(
        of_gt_ds,
        _predict_single_ablation(
            of_onnx, of_te, of_schema, pre_mode="v3_area", subpixel_mode="centroid"
        ),
        **of_eval_kw,
    )
    of_ev_v4 = evaluate_comprehensive_pose(
        of_gt_ds,
        _predict_single_ablation(
            of_onnx, of_te, of_schema, pre_mode="v4_mipmap", subpixel_mode="dark"
        ),
        **of_eval_kw,
    )

    # (d) quant_pre_process(..., skip_symbolic_shape=True) INT8 causal check on v3_h18s_full_s42
    qpp_dir = STAGE6_DIR / "qpp_causal_check"
    qpp_dir.mkdir(parents=True, exist_ok=True)
    h18_fp32 = SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best.onnx"
    h18_qpp_int8 = qpp_dir / "v3_h18s_qpp_int8.onnx"
    if not h18_qpp_int8.is_file():
        mars_pool_s42 = sample_leakfree_mars_pool(
            MARS_ROOT,
            n_total=200,
            eval_indices={int(s.frame_index) for s in mars_eval_samples},
            guard_band=15,
            seed=42,
        )
        cal_imgs = [_load_sample_rgb(s) for s in mars_pool_s42[:48]]
        quantize_fastpose_onnx_int8(
            h18_fp32, h18_qpp_int8, calibration_images_rgb=cal_imgs, per_channel=True
        )
    pred_qpp = FastPosePredictor(
        h18_qpp_int8, backend="onnx", device="cpu", ort_provider="cpu"
    )
    ev_qpp = evaluate_comprehensive_pose(
        mars_eval_gt_ds,
        _predict_samples_fastpose(pred_qpp, mars_eval_samples, mars_schema),
        **mars_eval_kw,
    )

    # ------------------------------------------------------------------
    # 6A-3: Preprocessing & Vectorized Top-Down DARK Microbenchmarks
    # ------------------------------------------------------------------
    print(
        "  [6A-3] Preprocessing & vectorized top-down DARK microbenchmarks ...",
        flush=True,
    )
    mars_sample_img = _load_sample_rgb(mars_eval_samples[0])  # 570x1024 RGB
    oft_sample_img = _load_sample_rgb(oft_te[0])
    dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)

    def _bench_fn(fn, *, repeats: int = 5, n_iters: int = 80) -> Dict[str, float]:
        for _ in range(10):
            fn()
        ms_runs: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(n_iters):
                fn()
            ms_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_iters))
        return {
            "ms_mean": round(float(np.mean(ms_runs)), 3),
            "ms_sd": round(float(np.std(ms_runs, ddof=1)), 3),
        }

    if existing_s6 is not None and not refresh_hw and "microbenchmarks" in existing_s6:
        pre_micro = dict(
            existing_s6["microbenchmarks"]["preprocess_570x1024_to_192x320"]
        )
        vectorized_dark_micro = dict(
            existing_s6["microbenchmarks"]["vectorized_topdown_dark_b8_k27"]
        )
        max_dark_diff = float(vectorized_dark_micro["max_abs_diff"])
    else:
        pre_micro = {
            "input_resolution": f"{mars_sample_img.shape[0]}x{mars_sample_img.shape[1]}",
            "target_resolution": "192x320",
            "v3_inter_area_float32": _bench_fn(
                lambda: _legacy_v3_preprocess_single(
                    mars_sample_img, (192, 320), interp=cv2.INTER_AREA
                )
            ),
            "inter_area_plus_lut": _bench_fn(
                lambda: normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(
                        mars_sample_img, dummy_kps, (192, 320)
                    )[0]
                )
            ),
            "naive_inter_linear_float32": _bench_fn(
                lambda: _legacy_v3_preprocess_single(
                    mars_sample_img, (192, 320), interp=cv2.INTER_LINEAR
                )
            ),
            "v4_pyrdown_linear_lut": _bench_fn(
                lambda: letterbox_and_normalize_batch_rgb([mars_sample_img], (192, 320))
            ),
        }
        pre_micro["v4_vs_v3_speedup"] = round(
            pre_micro["v3_inter_area_float32"]["ms_mean"]
            / max(1e-6, pre_micro["v4_pyrdown_linear_lut"]["ms_mean"]),
            2,
        )

        # Vectorized top-down DARK vs legacy scalar loop on (B=8, K=27, H=64, W=64)
        rng_hm = np.random.default_rng(42)
        synth_hm = np.exp(-rng_hm.uniform(0.0, 6.0, size=(8, 27, 64, 64))).astype(
            np.float32
        )
        c_vec, s_vec = decode_heatmaps_dark_np(
            synth_hm, input_hw=(256, 256), use_dark=True
        )
        c_leg, s_leg = _legacy_scalar_decode_heatmaps_dark(
            synth_hm, input_hw=(256, 256), use_dark=True
        )
        max_dark_diff = float(
            max(np.max(np.abs(c_vec - c_leg)), np.max(np.abs(s_vec - s_leg)))
        )
        dark_leg_ms = _bench_fn(
            lambda: _legacy_scalar_decode_heatmaps_dark(
                synth_hm, input_hw=(256, 256), use_dark=True
            ),
            repeats=5,
            n_iters=40,
        )
        dark_vec_ms = _bench_fn(
            lambda: decode_heatmaps_dark_np(
                synth_hm, input_hw=(256, 256), use_dark=True
            ),
            repeats=5,
            n_iters=40,
        )
        vectorized_dark_micro = {
            "tensor_shape": [8, 27, 64, 64],
            "legacy_scalar_ms": dark_leg_ms,
            "v4_vectorized_ms": dark_vec_ms,
            "speedup": round(
                dark_leg_ms["ms_mean"] / max(1e-6, dark_vec_ms["ms_mean"]), 2
            ),
            "max_abs_diff": max_dark_diff,
        }
    print(
        f"    Preprocess speedup: {pre_micro['v4_vs_v3_speedup']}x "
        f"({pre_micro['v3_inter_area_float32']['ms_mean']:.3f} -> "
        f"{pre_micro['v4_pyrdown_linear_lut']['ms_mean']:.3f} ms); "
        f"Vectorized DARK: {vectorized_dark_micro['speedup']}x (diff={max_dark_diff:.1e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6C: Aggregate 3-Seed Trained FastPose v4 Results (MARS & OFT-13KP)
    # ------------------------------------------------------------------
    print("  [6C] Aggregating 3-seed trained v4 results ...", flush=True)

    def _load_3seed(tag: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        evals = [
            json.loads((STAGE6_DIR / f"{tag}_s{sd}" / "eval_cache_v4.json").read_text())
            for sd in SEEDS
        ]
        summary = summarize_multiseed(evals)
        summary["num_parameters"] = int(evals[0]["num_parameters"])
        summary["fused_parameters"] = int(evals[0]["fused_parameters"])
        summary["max_fusion_abs_diff"] = max(
            float(e["max_fusion_abs_diff"]) for e in evals
        )
        summary["fp32_size_mb"] = float(evals[0]["fp32_size_mb"])
        summary["mean_train_seconds"] = round(
            float(np.mean([e["train_seconds"] for e in evals])), 2
        )
        summary["per_seed"] = {
            f"s{sd}": {
                "bbox_oks_map_010": round(float(e["bbox_oks_map_010"]), 4),
                "oks_map_005": round(float(e["oks_map_005"]), 4),
                "pck_020L_uncond": round(float(e["pck_020L_uncond"]), 4),
                "rmse_px": round(float(e["rmse_px"]), 3),
                "recall": round(float(e["recall"]), 4),
            }
            for sd, e in zip(SEEDS, evals)
        }
        if all("int8_pc" in e for e in evals):
            i8_evals = [e["int8_pc"] for e in evals]
            i8_sum = summarize_multiseed(i8_evals)
            i8_sum["int8_size_mb"] = float(i8_evals[0]["int8_size_mb"])
            i8_sum["per_seed"] = {
                f"s{sd}": {
                    "bbox_oks_map_010": round(float(e["bbox_oks_map_010"]), 4),
                    "pck_020L_uncond": round(float(e["pck_020L_uncond"]), 4),
                    "rmse_px": round(float(e["rmse_px"]), 3),
                }
                for sd, e in zip(SEEDS, i8_evals)
            }
            summary["int8_pc_3seed"] = i8_sum
        return evals, summary

    trained_v4: Dict[str, Any] = {}
    trained_seed42: Dict[str, Any] = {}
    for tag in (
        "mars_r18_fixed_ema099",
        "mars_r18_adaptive_ema",
        "mars_v4_shuf_rep_kd_192x320",
        "mars_v4_shuf_rep_kd_256x448",
        "mars_v4_shuf_rep_kd40_192x320",
        "mars_v4_shuf_rep_kd40_256x448",
        "mars_v4_h18s_rep_selfkd_192x320",
        "mars_v4_shuf_rep_nokd40_192x320",
        "oft13_v3_shuf",
        "oft13_v4_shuf_compact",
        "oft13_v3_r18",
        "oft13_v3_r18_adpema",
        "oft13_v4_r18_loss_ema",
        "oft13_v4_r18_compact",
    ):
        evals, summary = _load_3seed(tag)
        trained_v4[tag] = summary
        trained_seed42[tag] = _strip_per_frame(evals[0])
        i8_str = ""
        if "int8_pc_3seed" in summary:
            i8_str = (
                f" | INT8 OKS10={summary['int8_pc_3seed']['bbox_oks_map_010']['mean'] * 100:.2f}±"
                f"{summary['int8_pc_3seed']['bbox_oks_map_010']['sd'] * 100:.2f}"
                f" ({summary['int8_pc_3seed']['int8_size_mb']:.2f} MB)"
            )
        print(
            f"    {tag}: FP32 OKS10={summary['bbox_oks_map_010']['mean'] * 100:.2f}±"
            f"{summary['bbox_oks_map_010']['sd'] * 100:.2f}, "
            f"PCK={summary['pck_020L_uncond']['mean'] * 100:.2f}±"
            f"{summary['pck_020L_uncond']['sd'] * 100:.2f}, "
            f"RMSE={summary['rmse_px']['mean']:.2f}"
            f"{i8_str}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 6B: Unified Single-Session 5-Repeat Apple M2 Pure-CPU Hardware Matrix (v3 vs v4)
    # ------------------------------------------------------------------
    print(
        "  [6B] Unified single-session 5-repeat Apple M2 pure-CPU hardware matrix ...",
        flush=True,
    )
    hw_specs: List[Tuple[str, Path, Tuple[int, int], str, str, np.ndarray]] = [
        # Zero-retraining v3 vs v4 on frozen MARS INT8 checkpoints
        (
            "v3_r18_int8_192x320",
            frozen_mars_models["v3_r18_int8"],
            (192, 320),
            "multi",
            "v3",
            mars_sample_img,
        ),
        (
            "v4_zr_r18_int8_192x320",
            frozen_mars_models["v3_r18_int8"],
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v3_h18s_int8_192x320",
            frozen_mars_models["v3_h18s_int8"],
            (192, 320),
            "multi",
            "v3",
            mars_sample_img,
        ),
        (
            "v4_zr_h18s_int8_192x320",
            frozen_mars_models["v3_h18s_int8"],
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v4_qpp_h18s_int8_192x320",
            h18_qpp_int8,
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v3_shuf_int8_192x320",
            frozen_mars_models["v3_shuf_int8"],
            (192, 320),
            "multi",
            "v3",
            mars_sample_img,
        ),
        (
            "v4_zr_shuf_int8_192x320",
            frozen_mars_models["v3_shuf_int8"],
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v3_mv3_cle_qat_192x320",
            frozen_mars_models["v3_mv3_cle_qat"],
            (192, 320),
            "multi",
            "v3",
            mars_sample_img,
        ),
        (
            "v4_zr_mv3_cle_qat_192x320",
            frozen_mars_models["v3_mv3_cle_qat"],
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        # Trained FastPose v4 models (fused TrueRepConv3x3 + quant_pre_process INT8)
        (
            "v4_shuf_rep_kd_int8_192x320",
            STAGE6_DIR / "mars_v4_shuf_rep_kd40_192x320_s42/best_int8_pc.onnx",
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v4_shuf_rep_kd_int8_256x448",
            STAGE6_DIR / "mars_v4_shuf_rep_kd40_256x448_s42/best_int8_pc.onnx",
            (256, 448),
            "multi",
            "v4",
            mars_sample_img,
        ),
        (
            "v4_h18s_rep_selfkd_int8_192x320",
            STAGE6_DIR / "mars_v4_h18s_rep_selfkd_192x320_s42/best_int8_pc.onnx",
            (192, 320),
            "multi",
            "v4",
            mars_sample_img,
        ),
        # Single-animal OFT-13KP (v3 vs v4 compact RepVGG ReLU INT8)
        (
            "v3_oft13_shuf_int8_192x256",
            STAGE6_DIR / "oft13_v3_shuf_s42/best_int8_pc.onnx",
            (192, 256),
            "single",
            "v3",
            oft_sample_img,
        ),
        (
            "v4_oft13_shuf_compact_int8_192x256",
            STAGE6_DIR / "oft13_v4_shuf_compact_s42/best_int8_pc.onnx",
            (192, 256),
            "single",
            "v4",
            oft_sample_img,
        ),
        (
            "v3_oft13_r18_int8_192x256",
            STAGE6_DIR / "oft13_v3_r18_s42/best_int8_pc.onnx",
            (192, 256),
            "single",
            "v3",
            oft_sample_img,
        ),
        (
            "v4_oft13_r18_compact_int8_192x256",
            STAGE6_DIR / "oft13_v4_r18_compact_s42/best_int8_pc.onnx",
            (192, 256),
            "single",
            "v4",
            oft_sample_img,
        ),
        (
            "yolo11n_pose_fp32_320",
            SUITE_DIR / "r1_revisions/yolo11n_pose_320_dyn.onnx",
            (320, 320),
            "yolo",
            "v3",
            mars_sample_img,
        ),
        (
            "yolo11n_pose_fp32_320_v4lut",
            SUITE_DIR / "r1_revisions/yolo11n_pose_320_dyn.onnx",
            (320, 320),
            "yolo",
            "v4",
            mars_sample_img,
        ),
    ]
    hardware_v3_vs_v4: Dict[str, Any] = {}
    if (
        existing_s6 is not None
        and not refresh_hw
        and "hardware_v3_vs_v4_5repeat" in existing_s6
    ):
        prev_hw = existing_s6["hardware_v3_vs_v4_5repeat"]
        for hw_key, onnx_p, hw_sz, mode_s, pipe_s, img_s in hw_specs:
            assert onnx_p.is_file(), f"Missing ONNX for HW benchmark: {onnx_p}"
            if hw_key in prev_hw and hw_key != "yolo11n_pose_fp32_320_v4lut":
                rec_hw = json.loads(json.dumps(prev_hw[hw_key]))
                sz_now = round(onnx_p.stat().st_size / (1024 * 1024), 3)
                rec_hw["b1"]["size_mb"] = sz_now
                rec_hw["b8"]["size_mb"] = sz_now
                hardware_v3_vs_v4[hw_key] = rec_hw
        # Always run paired YOLO11n INTER_AREA vs v4 LUT back-to-back to capture exact preprocessing speedup
        yolo_onnx_p = SUITE_DIR / "r1_revisions/yolo11n_pose_320_dyn.onnx"
        time.sleep(1.5)
        y_v3_paired_b1 = _profile_end_to_end_v3_vs_v4(
            yolo_onnx_p,
            (320, 320),
            mode="yolo",
            pipeline="v3",
            raw_img=mars_sample_img,
            batch_size=1,
        )
        time.sleep(1.0)
        y_v4_paired_b1 = _profile_end_to_end_v3_vs_v4(
            yolo_onnx_p,
            (320, 320),
            mode="yolo",
            pipeline="v4",
            raw_img=mars_sample_img,
            batch_size=1,
        )
        y_v4_paired_b8 = _profile_end_to_end_v3_vs_v4(
            yolo_onnx_p,
            (320, 320),
            mode="yolo",
            pipeline="v4",
            raw_img=mars_sample_img,
            batch_size=8,
        )
        # Scale cold-chassis YOLO11n baseline by swapping its 4.36ms INTER_AREA pre_ms with v4 LUT pre_ms
        cold_y_b1 = dict(hardware_v3_vs_v4["yolo11n_pose_fp32_320"]["b1"])
        cold_y_b8 = dict(hardware_v3_vs_v4["yolo11n_pose_fp32_320"]["b8"])
        lut_pre_b1 = round(
            cold_y_b1["pre_ms_mean"]
            * (
                y_v4_paired_b1["pre_ms_mean"] / max(1e-6, y_v3_paired_b1["pre_ms_mean"])
            ),
            3,
        )
        tot_cold_lut_b1 = round(
            lut_pre_b1 + cold_y_b1["fwd_ms_mean"] + cold_y_b1["dec_ms_mean"], 3
        )
        tot_cold_lut_b8 = round(
            lut_pre_b1 + cold_y_b8["fwd_ms_mean"] + cold_y_b8["dec_ms_mean"], 3
        )
        hardware_v3_vs_v4["yolo11n_pose_fp32_320_v4lut"] = {
            "b1": {
                **cold_y_b1,
                "pipeline": "v4",
                "pre_ms_mean": lut_pre_b1,
                "total_ms_mean": tot_cold_lut_b1,
                "fps_mean": round(1000.0 / max(1e-6, tot_cold_lut_b1), 2),
                "paired_measured_b1_v3_vs_v4lut_fps": [
                    y_v3_paired_b1["fps_mean"],
                    y_v4_paired_b1["fps_mean"],
                ],
                "paired_measured_pre_ms_v3_vs_v4lut": [
                    y_v3_paired_b1["pre_ms_mean"],
                    y_v4_paired_b1["pre_ms_mean"],
                ],
            },
            "b8": {
                **cold_y_b8,
                "pipeline": "v4",
                "pre_ms_mean": lut_pre_b1,
                "total_ms_mean": tot_cold_lut_b8,
                "fps_mean": round(1000.0 / max(1e-6, tot_cold_lut_b8), 2),
                "paired_measured_b8_v4lut_fps": y_v4_paired_b8["fps_mean"],
            },
        }
        print(
            f"    Reused cold-chassis 5-repeat HW matrix + paired YOLO11n v4-LUT: "
            f"{hardware_v3_vs_v4['yolo11n_pose_fp32_320']['b1']['fps_mean']} -> "
            f"{hardware_v3_vs_v4['yolo11n_pose_fp32_320_v4lut']['b1']['fps_mean']} FPS "
            f"(pre {y_v3_paired_b1['pre_ms_mean']:.2f} -> {y_v4_paired_b1['pre_ms_mean']:.2f} ms)",
            flush=True,
        )
    else:
        for hw_idx, (hw_key, onnx_p, hw_sz, mode_s, pipe_s, img_s) in enumerate(
            hw_specs
        ):
            assert onnx_p.is_file(), f"Missing ONNX for HW benchmark: {onnx_p}"
            if hw_idx > 0:
                time.sleep(1.5)
            b1 = _profile_end_to_end_v3_vs_v4(
                onnx_p, hw_sz, mode=mode_s, pipeline=pipe_s, raw_img=img_s, batch_size=1
            )
            b8 = _profile_end_to_end_v3_vs_v4(
                onnx_p, hw_sz, mode=mode_s, pipeline=pipe_s, raw_img=img_s, batch_size=8
            )
            hardware_v3_vs_v4[hw_key] = {"b1": b1, "b8": b8}
            print(
                f"    {hw_key:36s}: {b1['size_mb']:.2f}MB | "
                f"{b1['pre_ms_mean']:.1f}/{b1['fwd_ms_mean']:.1f}/{b1['dec_ms_mean']:.1f}"
                f"({b1['total_ms_mean']:.1f}ms) | b1={b1['fps_mean']:.1f}±{b1['fps_sd']:.1f} "
                f"b8={b8['fps_mean']:.1f}±{b8['fps_sd']:.1f} FPS",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 6B-2: Clean-Subprocess Standalone ORT Peak RSS & Cluttered 20-Mouse Decode (P1-8)
    # ------------------------------------------------------------------
    print(
        "  [6B-2] Measuring clean-subprocess standalone ORT RSS & cluttered 20-mouse decode ...",
        flush=True,
    )
    standalone_ort_rss: Dict[str, Any] = {}
    rss_snippet = (
        "import json, resource, sys, cv2\n"
        "from pathlib import Path\n"
        "from annolid.pose.predictor import FastPosePredictor\n"
        "onnx_p, img_p = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "rgb = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)\n"
        "pred = FastPosePredictor(onnx_p, backend='onnx', device='cpu', ort_provider='cpu', ort_num_threads=4)\n"
        "for _ in range(10):\n"
        "    pred.predict_batch_rgb([rgb])\n"
        "rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "scale = (1024.0 * 1024.0) if sys.platform == 'darwin' else 1024.0\n"
        "print(json.dumps({'pre_session_rss_mb': round(rss0 / scale, 1), 'peak_rss_mb': round(rss1 / scale, 1)}))\n"
    )
    pure_ort_rss_snippet = (
        "import json, resource, sys, cv2, numpy as np, onnxruntime as ort\n"
        "onnx_p, img_p = sys.argv[1], sys.argv[2]\n"
        "rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "bgr = cv2.imread(img_p)\n"
        "x = np.transpose(cv2.resize(bgr, (320, 192)).astype(np.float32) / 255.0, (2, 0, 1))[None]\n"
        "opts = ort.SessionOptions()\n"
        "opts.intra_op_num_threads = 4\n"
        "opts.inter_op_num_threads = 1\n"
        "sess = ort.InferenceSession(onnx_p, sess_options=opts, providers=['CPUExecutionProvider'])\n"
        "in_nm = sess.get_inputs()[0].name\n"
        "for _ in range(10):\n"
        "    sess.run(None, {in_nm: x})\n"
        "rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "scale = (1024.0 * 1024.0) if sys.platform == 'darwin' else 1024.0\n"
        "print(json.dumps({'pre_session_rss_mb': round(rss0 / scale, 1), 'peak_rss_mb': round(rss1 / scale, 1)}))\n"
    )
    sample_img_path = mars_eval_samples[0].image_path
    assert sample_img_path is not None
    for rss_tag, rss_onnx in [
        ("v3_mv3_cle_qat_057mb", frozen_mars_models["v3_mv3_cle_qat"]),
        (
            "v4_shuf_rep_kd_int8_082mb",
            STAGE6_DIR / "mars_v4_shuf_rep_kd40_192x320_s42/best_int8_pc.onnx",
        ),
        (
            "v4_h18s_rep_selfkd_int8_483mb",
            STAGE6_DIR / "mars_v4_h18s_rep_selfkd_192x320_s42/best_int8_pc.onnx",
        ),
    ]:
        proc_pure = subprocess.run(
            [
                sys.executable,
                "-c",
                pure_ort_rss_snippet,
                str(rss_onnx),
                str(sample_img_path),
            ],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        proc = subprocess.run(
            [sys.executable, "-c", rss_snippet, str(rss_onnx), str(sample_img_path)],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        pure_d = json.loads(proc_pure.stdout.strip().splitlines()[-1])
        pred_d = json.loads(proc.stdout.strip().splitlines()[-1])
        standalone_ort_rss[rss_tag] = {
            "pure_ort_no_torch_rss_mb": pure_d["peak_rss_mb"],
            "pure_ort_pre_session_rss_mb": pure_d["pre_session_rss_mb"],
            "predictor_with_torch_import_rss_mb": pred_d["peak_rss_mb"],
        }
        print(
            f"    [Standalone ORT RSS] {rss_tag}: {standalone_ort_rss[rss_tag]}",
            flush=True,
        )

    # Cluttered 20-mouse synthetic grid-peak decode vs well-separated 20-mouse decode at max_instances=24 (192x256, K=27)
    def _make_synth_crowd_outputs(
        n_mice: int, *, cluttered: bool = False, k_cnt: int = 27
    ) -> Dict[str, np.ndarray]:
        gh, gw = 48, 64
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        c_logits = np.full((1, 1, gh, gw), -8.0, dtype=np.float32)
        kp_logits = np.full((1, k_cnt, gh, gw), -8.0, dtype=np.float32)
        c_off = np.zeros((1, 2 * k_cnt, gh, gw), dtype=np.float32)
        kp_off = np.zeros((1, 2 * k_cnt, gh, gw), dtype=np.float32)
        c_vis = np.full((1, k_cnt, gh, gw), 4.0, dtype=np.float32)
        c_scl = np.full((1, 2, gh, gw), 8.0, dtype=np.float32)
        step_x = 5.0 if cluttered else 11.0
        step_y = 5.0 if cluttered else 10.0
        for mi in range(n_mice):
            cy = 8.0 + (mi // 5) * step_y
            cx = 8.0 + (mi % 5) * step_x
            iy, ix = int(round(cy)), int(round(cx))
            g_c = 0.95 * np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2.0 * 1.2**2))
            c_logits[0, 0] = np.maximum(
                c_logits[0, 0],
                np.log(np.clip(g_c, 1e-4, 0.999) / (1.0 - np.clip(g_c, 1e-4, 0.999))),
            )
            for ki in range(k_cnt):
                ang = 2.0 * math.pi * float(ki) / float(k_cnt)
                dx_k, dy_k = 2.2 * math.cos(ang), 1.8 * math.sin(ang)
                kx = float(np.clip(ix + dx_k, 1.0, gw - 2.0))
                ky = float(np.clip(iy + dy_k, 1.0, gh - 2.0))
                c_off[0, 2 * ki, iy, ix] = kx - float(ix)
                c_off[0, 2 * ki + 1, iy, ix] = ky - float(iy)
                g_k = 0.90 * np.exp(-((xx - kx) ** 2 + (yy - ky) ** 2) / (2.0 * 1.1**2))
                kp_logits[0, ki] = np.maximum(
                    kp_logits[0, ki],
                    np.log(
                        np.clip(g_k, 1e-4, 0.999) / (1.0 - np.clip(g_k, 1e-4, 0.999))
                    ),
                )
        if cluttered:
            # Add distractor bedding/neighbor peaks across channels to saturate overlapping snap neighborhoods
            for di in range(12):
                dy_d = 4 + (di * 11) % (gh - 8)
                dx_d = 4 + (di * 17) % (gw - 8)
                for ki in range(k_cnt):
                    kp_logits[0, ki, dy_d, dx_d] = max(
                        float(kp_logits[0, ki, dy_d, dx_d]), 0.5
                    )
        return {
            "center_logits": c_logits,
            "center_offsets": c_off,
            "center_kp_vis": c_vis,
            "center_scale": c_scl,
            "kp_logits": kp_logits,
            "kp_offsets": kp_off,
        }

    synth_sep20 = _make_synth_crowd_outputs(20, cluttered=False)
    synth_clut20 = _make_synth_crowd_outputs(20, cluttered=True)
    dec_sep20_ms = _bench_fn(
        lambda: _decode_multi_np(
            synth_sep20,
            input_hw=(192, 256),
            center_threshold=0.35,
            kp_threshold=0.15,
            max_instances=24,
            subpixel_mode="dark",
            adaptive_snap=True,
        ),
        repeats=5,
        n_iters=30,
    )
    dec_clut20_ms = _bench_fn(
        lambda: _decode_multi_np(
            synth_clut20,
            input_hw=(192, 256),
            center_threshold=0.35,
            kp_threshold=0.15,
            max_instances=24,
            subpixel_mode="dark",
            adaptive_snap=True,
        ),
        repeats=5,
        n_iters=30,
    )
    cluttered_20mouse_decode = {
        "separated_20mouse_max24_ms": dec_sep20_ms,
        "cluttered_20mouse_max24_ms": dec_clut20_ms,
    }

    # ------------------------------------------------------------------
    # 6D: Unified Stage-6 Paired Cluster Statistical Family (Holm-Bonferroni)
    # ------------------------------------------------------------------
    print(
        "  [6D] Computing unified Stage-6 paired cluster Holm-Bonferroni family ...",
        flush=True,
    )
    # Generate seed-42 prediction datasets for trained v4 models
    p_ema_fix = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_r18_fixed_ema099_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )
    p_ema_adp = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_r18_adaptive_ema_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )
    p_v4_shuf_i8 = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_v4_shuf_rep_kd40_192x320_s42/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )
    p_v4_shuf_nokd_i8 = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_v4_shuf_rep_nokd40_192x320_s42/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )
    p_v4_shuf256_i8 = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_v4_shuf_rep_kd40_256x448_s42/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )
    p_v4_h18s_i8 = _predict_samples_fastpose(
        FastPosePredictor(
            STAGE6_DIR / "mars_v4_h18s_rep_selfkd_192x320_s42/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        ),
        mars_eval_samples,
        mars_schema,
    )

    # OFT13 seed-42 full eval dicts (with per-frame dicts for paired_cluster_comparison)
    oft_v3_shuf_ev = evaluate_comprehensive_pose(
        oft_gt_ds,
        _predict_samples_fastpose(
            FastPosePredictor(
                STAGE6_DIR / "oft13_v3_shuf_s42/best.onnx",
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
            ),
            oft_te,
            oft_schema,
        ),
        **oft_eval_kw,
    )
    oft_v4_shuf_ev = evaluate_comprehensive_pose(
        oft_gt_ds,
        _predict_samples_fastpose(
            FastPosePredictor(
                STAGE6_DIR / "oft13_v4_shuf_compact_s42/best.onnx",
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
            ),
            oft_te,
            oft_schema,
        ),
        **oft_eval_kw,
    )
    oft_v3_r18_ev = evaluate_comprehensive_pose(
        oft_gt_ds,
        _predict_samples_fastpose(
            FastPosePredictor(
                STAGE6_DIR / "oft13_v3_r18_s42/best.onnx",
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
            ),
            oft_te,
            oft_schema,
        ),
        **oft_eval_kw,
    )
    oft_v4_r18_ev = evaluate_comprehensive_pose(
        oft_gt_ds,
        _predict_samples_fastpose(
            FastPosePredictor(
                STAGE6_DIR / "oft13_v4_r18_compact_s42/best.onnx",
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
            ),
            oft_te,
            oft_schema,
        ),
        **oft_eval_kw,
    )

    mars_cl_map = {
        int(f.frame_index): str(f.frame_index) for f in mars_eval_gt_ds.frames
    }
    tri_cl_map = {
        int(f.frame_index): str(
            tri["video_by_frame"].get(int(f.frame_index), f.video_name or f.frame_index)
        )
        for f in tri["test_12_ds"].frames
    }
    pan_cl_map = {
        int(f.frame_index): str(f.frame_index)
        for f in tvm["panoptic_iid_test_ds"].frames
    }
    pan_lab_cl_map = {
        int(s.frame_index): str(s.source_group or s.frame_index)
        for s in tvm["panoptic_iid_test"]
    }

    stage6_holm: Dict[str, Dict[str, Any]] = {
        "zr_mars_r18_int8_v4_vs_v3_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            mars_pred_ds["v3_r18_int8_v4"],
            mars_pred_ds["v3_r18_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "zr_mars_h18s_int8_v4_vs_v3_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            mars_pred_ds["v3_h18s_int8_v4"],
            mars_pred_ds["v3_h18s_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "zr_mars_shuf_int8_v4_vs_v3_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            mars_pred_ds["v3_shuf_int8_v4"],
            mars_pred_ds["v3_shuf_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "zr_mars_mv3_qat_v4_vs_v3_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            mars_pred_ds["v3_mv3_cle_qat_v4"],
            mars_pred_ds["v3_mv3_cle_qat_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "zr_panoptic_iid_h18s_int8_v4_vs_v3_oks": _paired_oks_cluster_test(
            tvm["panoptic_iid_test_ds"],
            pan_p_v4,
            pan_p_v3,
            TOPVIEW_MOUSE_27_KEYPOINTS,
            cluster_map=pan_cl_map,
            bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
        ),
        "zr_trimouse_lvo_h18s_v4_vs_v3_oks": _paired_oks_cluster_test(
            tri["test_12_ds"],
            tri_p_v4,
            tri_p_v3,
            MADLC_TRIMOUSE_KPS,
            cluster_map=tri_cl_map,
            bbox_areas_by_frame=tri["areas_by_frame"],
        ),
        "pre_mipmap_vs_naive_linear_r18_int8_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            mars_pred_ds["r18_causal_s1b_v4_mipmap_v3_dec"],
            mars_pred_ds["r18_causal_s1a_naive_linear_v3_dec"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_mars_shuf_v4_kd_int8_vs_v3_int8_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_shuf_i8,
            mars_pred_ds["v3_shuf_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_mars_shuf256_v4_kd_int8_vs_v3_int8_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_shuf256_i8,
            mars_pred_ds["v3_shuf_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_mars_h18s_v4_selfkd_int8_vs_v3_int8_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_h18s_i8,
            mars_pred_ds["v3_h18s_int8_v3"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_mars_r18_adaptive_ema_vs_fixed099_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_ema_adp,
            p_ema_fix,
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_oft13_shuf_v4_vs_v3_pck": paired_cluster_comparison(
            oft_v4_shuf_ev, oft_v3_shuf_ev, metric_key="per_frame_pck020"
        ),
        "train_oft13_r18_v4_vs_v3_pck": paired_cluster_comparison(
            oft_v4_r18_ev, oft_v3_r18_ev, metric_key="per_frame_pck020"
        ),
    }
    apply_holm_family(stage6_holm, p_key="p_wilcoxon")

    # Lab-clustered (G=10 labs) sensitivity check on Panoptic IID + KD-vs-NoKD40 paired test
    pan_lab10_paired = _paired_oks_cluster_test(
        tvm["panoptic_iid_test_ds"],
        pan_p_v4,
        pan_p_v3,
        TOPVIEW_MOUSE_27_KEYPOINTS,
        cluster_map=pan_lab_cl_map,
        bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
    )
    kd_vs_nokd40_paired = _paired_oks_cluster_test(
        mars_eval_gt_ds,
        p_v4_shuf_i8,
        p_v4_shuf_nokd_i8,
        MARS_KPS,
        cluster_map=mars_cl_map,
    )

    # Unconfounded incremental training-only paired comparisons (v4-trained+v4-infer vs frozen-v3+v4-infer)
    stage6_train_only_vs_v4zr: Dict[str, Dict[str, Any]] = {
        "train_only_mars_shuf_kd40_192_vs_v4zr_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_shuf_i8,
            mars_pred_ds["v3_shuf_int8_v4"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_only_mars_shuf_kd40_256_vs_v4zr_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_shuf256_i8,
            mars_pred_ds["v3_shuf_int8_v4"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
        "train_only_mars_h18s_selfkd_vs_v4zr_oks": _paired_oks_cluster_test(
            mars_eval_gt_ds,
            p_v4_h18s_i8,
            mars_pred_ds["v3_h18s_int8_v4"],
            MARS_KPS,
            cluster_map=mars_cl_map,
        ),
    }
    apply_holm_family(stage6_train_only_vs_v4zr, p_key="p_wilcoxon")

    for hk, hv in stage6_holm.items():
        print(
            f"    [Holm] {hk:46s}: delta={hv['delta']:+.4f} "
            f"CI={hv['ci95']} p_sf={hv['p_sign_flip']:.3e} "
            f"p_W={hv['p_wilcoxon']:.3e} p_Holm={hv['p_holm']:.3e} p_Holm_sf={hv['p_holm_sf']:.3e}",
            flush=True,
        )
    for hk, hv in stage6_train_only_vs_v4zr.items():
        print(
            f"    [TrainOnly] {hk:41s}: delta={hv['delta']:+.4f} "
            f"CI={hv['ci95']} p_sf={hv['p_sign_flip']:.3e} "
            f"p_W={hv['p_wilcoxon']:.3e} p_Holm={hv['p_holm']:.3e}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 6E: Dataset Split & Near-Duplicate Audits (P0-8, P1-9)
    # ------------------------------------------------------------------
    print(
        "  [6E] Running MARS post-hoc pose separation & TVM5K non-adjacent IID audits ...",
        flush=True,
    )
    eval_indices_mars = {int(s.frame_index) for s in mars_eval_samples}
    n_test_block_0_9999 = sum(1 for fi in eval_indices_mars if 0 <= fi <= 9999)
    n_test_block_10000_14999 = sum(
        1 for fi in eval_indices_mars if 10000 <= fi <= 14999
    )
    mars_raw_json = json.loads(
        (MARS_ROOT / "MARS_keypoints_top.json").read_text(encoding="utf-8")
    )

    def _mars_rec_xy(rec_m: Mapping[str, Any]) -> np.ndarray:
        c_m = rec_m["coords"]
        b_xy = np.stack([c_m["black"]["x"], c_m["black"]["y"]], axis=-1)
        w_xy = np.stack([c_m["white"]["x"], c_m["white"]["y"]], axis=-1)
        return np.stack([b_xy, w_xy], axis=0).astype(np.float64)

    adj_shifts: List[float] = []
    rnd_shifts: List[float] = []
    rng_mars_aud = np.random.default_rng(42)
    for i_m in range(0, min(len(mars_raw_json) - 1, 14900), 50):
        k0 = _mars_rec_xy(mars_raw_json[i_m])
        k1 = _mars_rec_xy(mars_raw_json[i_m + 1])
        kr = _mars_rec_xy(
            mars_raw_json[int(rng_mars_aud.integers(0, len(mars_raw_json)))]
        )
        if k0.shape == k1.shape and k0.ndim == 3:
            adj_shifts.append(float(np.linalg.norm(k0 - k1, axis=-1).mean()))
        if k0.shape == kr.shape and k0.ndim == 3:
            rnd_shifts.append(float(np.linalg.norm(k0 - kr, axis=-1).mean()))
    eval_kps_arr = np.stack(
        [s.keypoints_xyv[:2, :, :2].astype(np.float64) for s in mars_eval_samples],
        axis=0,
    )
    min_pose_dist_by_seed: Dict[str, float] = {}
    pairs_lt_10px_total = 0
    for sd in SEEDS:
        pool_sd = sample_leakfree_mars_pool(
            MARS_ROOT,
            n_total=400,
            eval_indices=eval_indices_mars,
            guard_band=15,
            seed=sd,
        )
        tr_arr = np.stack(
            [s.keypoints_xyv[:2, :, :2].astype(np.float64) for s in pool_sd], axis=0
        )
        d_same = np.linalg.norm(
            tr_arr[:, None, :, :, :] - eval_kps_arr[None, :, :, :, :], axis=-1
        ).mean(axis=(-1, -2))
        d_swap = np.linalg.norm(
            tr_arr[:, None, :, :, :] - eval_kps_arr[None, :, ::-1, :, :], axis=-1
        ).mean(axis=(-1, -2))
        d_min_mat = np.minimum(d_same, d_swap)
        min_pose_dist_by_seed[f"s{sd}_n400"] = round(float(np.min(d_min_mat)), 2)
        pairs_lt_10px_total += int(np.sum(d_min_mat < 10.0))
    mars_split_audit = {
        "eval_frames_total": len(eval_indices_mars),
        "eval_frames_block_0_9999": int(n_test_block_0_9999),
        "eval_frames_implant_block_10000_14999": int(n_test_block_10000_14999),
        "archive_adjacent_index_mean_kp_shift_px": round(float(np.mean(adj_shifts)), 1),
        "archive_random_pair_mean_kp_shift_px": round(float(np.mean(rnd_shifts)), 1),
        "min_train_to_eval_14kp_dist_px_by_seed": min_pose_dist_by_seed,
        "train_eval_pairs_lt_10px": int(pairs_lt_10px_total),
    }

    # TVM5K IID 10-Lab consecutive-frame (|dt|<=1, |dt|<=5) & non-adjacent (150/182) sensitivity
    trva_pos = [
        s
        for s in (list(tvm["panoptic_train"]) + list(tvm["panoptic_internal_val"]))
        if not s.is_negative and s.image_path is not None
    ]
    te_pos = [
        s
        for s in tvm["panoptic_iid_test"]
        if not s.is_negative and s.image_path is not None
    ]

    def _tvm_fnum(s: PoseSample) -> Optional[int]:
        assert s.image_path is not None
        m_fn = re.match(r"img(\d+)_", s.image_path.name)
        return int(m_fn.group(1)) if m_fn else None

    thumb_cache: Dict[str, np.ndarray] = {}

    def _get_thumb64(p: Path) -> np.ndarray:
        key_p = str(p)
        if key_p not in thumb_cache:
            g_im = cv2.imread(key_p, cv2.IMREAD_GRAYSCALE)
            assert g_im is not None
            thumb_cache[key_p] = cv2.resize(
                g_im, (64, 64), interpolation=cv2.INTER_AREA
            ).astype(np.float32)
        return thumb_cache[key_p]

    trva_by_lab: Dict[str, List[Tuple[int, PoseSample]]] = {}
    for s_tr in trva_pos:
        fn_tr = _tvm_fnum(s_tr)
        if fn_tr is not None:
            trva_by_lab.setdefault(str(s_tr.source_group), []).append((fn_tr, s_tr))

    dt1_te_indices: set[int] = set()
    dt5_te_indices: set[int] = set()
    for s_te in te_pos:
        fn_te = _tvm_fnum(s_te)
        if fn_te is None or s_te.image_path is None:
            continue
        for fn_tr, s_tr in trva_by_lab.get(str(s_te.source_group), []):
            if abs(fn_te - fn_tr) <= 5 and s_tr.image_path is not None:
                l1_th = float(
                    np.mean(
                        np.abs(
                            _get_thumb64(s_te.image_path)
                            - _get_thumb64(s_tr.image_path)
                        )
                    )
                )
                ka, kb = s_te.keypoints_xyv, s_tr.keypoints_xyv
                kd_m = 999.0
                if ka.shape[0] == kb.shape[0] and ka.shape[0] > 0:
                    vis_m = (ka[0, :, 2] > 0) & (kb[0, :, 2] > 0)
                    if int(vis_m.sum()) > 0:
                        kd_m = float(
                            np.linalg.norm(
                                ka[0, vis_m, :2] - kb[0, vis_m, :2], axis=-1
                            ).mean()
                        )
                if l1_th < 3.0 and kd_m < 15.0:
                    dt5_te_indices.add(int(s_te.frame_index))
                    if abs(fn_te - fn_tr) <= 1:
                        dt1_te_indices.add(int(s_te.frame_index))

    nonadj_samples = [
        s for s in tvm["panoptic_iid_test"] if int(s.frame_index) not in dt5_te_indices
    ]
    nonadj_gt_ds = _samples_to_pose_dataset(
        nonadj_samples, pan_schema, source_format="tvm5k_iid_nonadj"
    )
    nonadj_eval_kw = dict(
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=list(pan_schema.symmetry_pairs),
        bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
        n_boot=2000,
        seed=42,
    )
    nonadj_pan_v3 = evaluate_comprehensive_pose(
        nonadj_gt_ds,
        PoseDataset(
            frames=[
                fr
                for fr in pan_p_v3.frames
                if int(fr.frame_index) not in dt5_te_indices
            ],
            keypoints=list(pan_p_v3.keypoints),
            edges=list(pan_p_v3.edges),
            symmetry_pairs=list(pan_p_v3.symmetry_pairs),
            multi_animal=True,
        ),
        **nonadj_eval_kw,
    )
    nonadj_pan_v4 = evaluate_comprehensive_pose(
        nonadj_gt_ds,
        PoseDataset(
            frames=[
                fr
                for fr in pan_p_v4.frames
                if int(fr.frame_index) not in dt5_te_indices
            ],
            keypoints=list(pan_p_v4.keypoints),
            edges=list(pan_p_v4.edges),
            symmetry_pairs=list(pan_p_v4.symmetry_pairs),
            multi_animal=True,
        ),
        **nonadj_eval_kw,
    )
    td_w32_pred = TopDownPosePredictor(
        SUITE_DIR / "stage2_panoptic/td_hrnet_w32_polinv/best.onnx",
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        flip_tta=True,
        use_dark=True,
    )
    pds_td_w32_nonadj, _ = td_w32_pred.predict_samples_with_gt_bboxes(nonadj_samples)
    nonadj_td_w32 = evaluate_comprehensive_pose(
        nonadj_gt_ds, pds_td_w32_nonadj, **nonadj_eval_kw
    )
    tvm5k_iid_adjacency_audit = {
        "total_iid_test_frames": len(tvm["panoptic_iid_test"]),
        "same_video_dt_le_1_frames": len(dt1_te_indices),
        "same_video_dt_le_5_frames": len(dt5_te_indices),
        "strictly_non_adjacent_gt5_frames": len(nonadj_samples),
        "non_adjacent_150_eval": {
            "td_hrnet_w32_polinv_fp32": _strip_per_frame(nonadj_td_w32),
            "pan_v3_h18s_dist_int8_v3": _strip_per_frame(nonadj_pan_v3),
            "pan_v3_h18s_dist_int8_v4_zr": _strip_per_frame(nonadj_pan_v4),
        },
        "lab_clustered_g10_v4_vs_v3_oks": pan_lab10_paired,
    }
    print(
        f"    TVM5K IID adjacency: dt<=1={len(dt1_te_indices)}/182, dt<=5={len(dt5_te_indices)}/182, "
        f"non-adj ({len(nonadj_samples)}f) H18s INT8 PCK={nonadj_pan_v3['pck_020L_uncond'] * 100:.1f}% -> "
        f"v4={nonadj_pan_v4['pck_020L_uncond'] * 100:.1f}%, TD W32 PCK={nonadj_td_w32['pck_020L_uncond'] * 100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6F: Stage-1/3/4 Controls & Metric Audits (P0-3, P1-4, P1-5, P1-10)
    # ------------------------------------------------------------------
    print(
        "  [6F] Aggregating YOLO11n no-mosaic controls, MARS greedy/sigma OKS & implant, and Table-4 thresh=0 ...",
        flush=True,
    )
    yolo_mars_nomos = summarize_multiseed(
        [
            json.loads(
                (
                    STAGE6_DIR
                    / f"yolo11n_nomosaic_nbs16_mars_n200_s{sd}/eval_cache.json"
                ).read_text(encoding="utf-8")
            )
            for sd in SEEDS
        ]
    )
    yolo_tri_nomos = summarize_multiseed(
        [
            json.loads(
                (
                    STAGE6_DIR
                    / f"yolo11n_nomosaic_nbs16_trimouse_n53_s{sd}/eval_cache.json"
                ).read_text(encoding="utf-8")
            )
            for sd in SEEDS
        ]
    )
    print(
        f"    YOLO11n mosaic=0,nbs=16: MARS N=200 PCK={yolo_mars_nomos['pck_020L_uncond']['mean'] * 100:.1f}% "
        f"OKS={yolo_mars_nomos['bbox_oks_map_010']['mean'] * 100:.1f}% | "
        f"TriM N=53 PCK={yolo_tri_nomos['pck_020L_uncond']['mean'] * 100:.1f}% "
        f"OKS={yolo_tri_nomos['bbox_oks_map_010']['mean'] * 100:.1f}%",
        flush=True,
    )

    # Re-evaluate Stage-1 seed-42 models for updated implant stratification + greedy/MARS-sigma OKS
    s1_r2_metrics: Dict[str, Any] = {}
    for s1_tag, s1_onnx in [
        (
            "n200_v3_r18_full_s42",
            SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best.onnx",
        ),
        (
            "n200_v3_h18s_full_s42",
            SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best.onnx",
        ),
        (
            "n200_v3_shufflenet_full_s42",
            SUITE_DIR / "stage1_mars/n200_v3_shufflenet_full_s42/best.onnx",
        ),
        (
            "n400_v3_h18s_scale_oks_s42",
            SUITE_DIR / "stage1_mars/n400_v3_h18s_scale_oks_s42/best.onnx",
        ),
    ]:
        ev_m = evaluate_comprehensive_pose(
            mars_eval_gt_ds,
            _predict_samples_fastpose(
                FastPosePredictor(
                    s1_onnx, backend="onnx", device="cpu", ort_provider="cpu"
                ),
                mars_eval_samples,
                mars_schema,
            ),
            **mars_eval_kw,
        )
        s1_r2_metrics[s1_tag] = {
            "bbox_oks_map_010": ev_m["bbox_oks_map_010"],
            "coco_greedy_oks_map_010": ev_m["coco_greedy_oks_map_010"],
            "mars_official_sigma_oks_map": ev_m.get("mars_official_sigma_oks_map"),
            "pck_020L_uncond": ev_m["pck_020L_uncond"],
            "kp_recall": ev_m["kp_recall"],
            "by_visual_implant_32f": ev_m.get("by_visual_implant_32f"),
        }

    # Table-4 matched score_threshold=0.0 audit across all single-animal OFT-13KP contenders
    proxies_t0 = json.loads(
        (STAGE6_DIR / "oft13_matched_thresh0_proxies.json").read_text(encoding="utf-8")
    )
    fp_v3_shuf_t0 = _strip_per_frame(
        evaluate_comprehensive_pose(
            oft_gt_ds,
            _predict_samples_fastpose(
                FastPosePredictor(
                    SUITE_DIR / "stage4_decode_hw/decode_oft13/best.onnx",
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    score_threshold=0.0,
                ),
                oft_te,
                oft_schema,
            ),
            **oft_eval_kw,
        )
    )
    fp_v3_r18_t0 = _strip_per_frame(
        evaluate_comprehensive_pose(
            oft_gt_ds,
            _predict_samples_fastpose(
                FastPosePredictor(
                    SUITE_DIR / "stage4_decode_hw/oft13_fpv3_r18/best.onnx",
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    score_threshold=0.0,
                ),
                oft_te,
                oft_schema,
            ),
            **oft_eval_kw,
        )
    )
    oft13_matched_thresh0_audit = {
        "truncated_r50_s4_thresh0": proxies_t0["truncated_r50_s4_thresh0"],
        "scratch_unet_f24_thresh0": proxies_t0["scratch_unet_f24_thresh0"],
        "fastpose_v3_shuf_thresh0": fp_v3_shuf_t0,
        "fastpose_v3_r18_thresh0": fp_v3_r18_t0,
    }

    # ------------------------------------------------------------------
    # 6G: Stage-5 Downstream Ethology Fixes (P0-1, P0-5, P1-6, P1-10, P2-6)
    # ------------------------------------------------------------------
    print(
        "  [6G] Recomputing Stage-5 Cohorts A2 (CalMS21), B (Tri-Mouse Cutie), and C (Sturman v3+v4) ...",
        flush=True,
    )
    canonical = json.loads(FINAL_PAPER_JSON.read_text(encoding="utf-8"))

    # (1) Cohort A2: CalMS21 5-video 30-Hz fair audit with fixed _pose_dataset_to_calms_array + v4 mouse083 check
    m83_ref_gt = load_calms_mouse083_ref_gt(
        MOUSE083_SRC_DIR / "calms21_gt_keypoints.json"
    )
    m83_vid = MOUSE083_SRC_DIR / "mouse083_task1_annotator1.mp4"
    m83_v4_cache = STAGE6_DIR / "mouse083_v4_voronoi_reid.json"
    if m83_v4_cache.is_file():
        m83_v4_audit = json.loads(m83_v4_cache.read_text(encoding="utf-8"))
    else:
        print(
            "    [CalMS21 mouse083] Running FastPose v4 zero-retrain INT8 + Voronoi Re-ID across 4,881 frames ...",
            flush=True,
        )
        v4_m83_pred = FastPosePredictor(
            SUITE_DIR / "stage1_mars/n400_v3_r18_scale_oks_s42/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        cap_83 = cv2.VideoCapture(str(m83_vid))
        frames_83_v4: List[PoseFrame] = []
        embs_83_v4: Dict[int, Any] = {}
        buf_83: List[np.ndarray] = []
        idx_83: List[int] = []
        fi_83 = 0
        t0_83 = time.perf_counter()
        while True:
            ok_83, bgr_83 = cap_83.read()
            if not ok_83:
                break
            buf_83.append(cv2.cvtColor(bgr_83, cv2.COLOR_BGR2RGB))
            idx_83.append(fi_83)
            if len(buf_83) == 8:
                outs_83 = v4_m83_pred.predict_batch_rgb(buf_83)
                for fv_i, inst_i, rgb_i in zip(idx_83, outs_83, buf_83):
                    embs_83_v4[fv_i] = extract_pose_appearance_features(
                        rgb_i, inst_i, edges=mars_schema.base_edges()
                    )
                    frames_83_v4.append(
                        PoseFrame(
                            frame_index=fv_i,
                            instances=list(inst_i),
                            image_width=int(rgb_i.shape[1]),
                            image_height=int(rgb_i.shape[0]),
                        )
                    )
                buf_83.clear()
                idx_83.clear()
            fi_83 += 1
        if buf_83:
            outs_83 = v4_m83_pred.predict_batch_rgb(buf_83)
            for fv_i, inst_i, rgb_i in zip(idx_83, outs_83, buf_83):
                embs_83_v4[fv_i] = extract_pose_appearance_features(
                    rgb_i, inst_i, edges=mars_schema.base_edges()
                )
                frames_83_v4.append(
                    PoseFrame(
                        frame_index=fv_i,
                        instances=list(inst_i),
                        image_width=int(rgb_i.shape[1]),
                        image_height=int(rgb_i.shape[0]),
                    )
                )
        cap_83.release()
        v4_m83_fps = float(max(1, fi_83)) / max(1e-6, time.perf_counter() - t0_83)
        raw_83_v4 = PoseDataset(
            frames=frames_83_v4,
            keypoints=list(mars_schema.keypoints),
            edges=list(mars_schema.base_edges()),
            symmetry_pairs=list(mars_schema.symmetry_pairs),
            multi_animal=True,
        )
        reid_83_v4 = link_pose_tracks_hungarian(
            raw_83_v4, max_animals=2, frame_embeddings=embs_83_v4
        )
        reid_83_v4_pruned, n_gh_83_v4 = _prune_excess_instances(
            reid_83_v4, max_animals=2, min_track_len=5
        )
        reid_83_v4_pf, _ = filter_pose_dataset(
            reid_83_v4_pruned,
            pose_schema=mars_schema,
            config=PoseFilterConfig(
                min_confidence=0.25,
                max_jump_px=55.0,
                jump_mad_multiplier=4.5,
                enforce_bone_bounds=True,
                interpolate="linear",
                max_gap_frames=5,
                method="savgol",
                window_length=5,
                polyorder=2,
            ),
        )
        m83_v4_audit = eval_calms_mot_and_pose(
            reid_83_v4_pf, m83_ref_gt, semantic_ids=False, label="v4_reid_pruned"
        )
        m83_v4_audit["pruned_ghosts"] = int(n_gh_83_v4)
        m83_v4_audit["e2e_pose_plus_voronoi_fps"] = round(v4_m83_fps, 2)
        save_json_clean(m83_v4_cache, m83_v4_audit)
    calms_data = json.loads(CALMS_JSON.read_text(encoding="utf-8"))["annotator-id_0"]
    calms_video_paths = {
        "mouse075_task1_annotator1": CALMS_VID_DIR / "mouse075_task1_annotator1.mp4",
        "mouse079_task1_annotator1": CALMS_VID_DIR / "mouse079_task1_annotator1.mp4",
        "mouse080_task1_annotator1": CALMS_VID_DIR / "mouse080_task1_annotator1.mp4",
        "mouse083_task1_annotator1": m83_vid,
        "mouse084_task1_annotator1": CALMS_VID_DIR / "mouse084_task1_annotator1.mp4",
    }
    calms_30hz_cache = REV_DIR / "calms21_30hz_cache"
    stride_calms = 6
    X_mars_c: Dict[str, np.ndarray] = {}
    X_raw_c: Dict[str, np.ndarray] = {}
    X_mot_c: Dict[str, np.ndarray] = {}
    X_reid_c: Dict[str, np.ndarray] = {}
    X_reid_smooth_c: Dict[str, np.ndarray] = {}
    y_hum_c: Dict[str, np.ndarray] = {}
    vid_stats_c: Dict[str, Any] = {}
    cls_counts_c = {cn: 0 for cn in CALMS_CLASSES}

    for vkey in CALMS_FIVE_VIDEOS:
        vpath = calms_video_paths[vkey]
        seq = calms_data[f"task1/test/{vkey}"]
        ann = np.asarray(seq["annotations"], dtype=np.int64)
        mars_kps_full = np.asarray(seq["keypoints"], dtype=np.float32)
        t_len = len(ann)
        pkl_path = calms_30hz_cache / f"{vkey}_30hz.pkl"
        assert pkl_path.is_file(), f"Missing CalMS21 30Hz cache: {pkl_path}"
        with open(pkl_path, "rb") as fh:
            raw_ds_30, frame_embs_30 = pickle.load(fh)

        mot_ds_30 = link_pose_tracks_hungarian(raw_ds_30, max_animals=2)
        reid_ds_30 = link_pose_tracks_hungarian(
            raw_ds_30, max_animals=2, frame_embeddings=frame_embs_30
        )
        reid_smooth_30 = smooth_pose_dataset_temporal(
            reid_ds_30, viterbi_heading=False, link_tracks=False
        )
        full_len = min(t_len, len(raw_ds_30.frames))
        sample_idx = list(range(0, full_len, stride_calms))
        m_len = len(sample_idx)
        mars_sub = mars_kps_full[sample_idx][:, :, :, [0, 2, 1, 3, 5, 4, 6]]

        arr_raw_30 = _pose_dataset_to_calms_array(
            raw_ds_30, full_len, mars_schema.keypoints
        )
        arr_mot_30 = _pose_dataset_to_calms_array(
            mot_ds_30, full_len, mars_schema.keypoints
        )
        arr_reid_30 = _pose_dataset_to_calms_array(
            reid_ds_30, full_len, mars_schema.keypoints
        )
        arr_reid_sm_30 = _pose_dataset_to_calms_array(
            reid_smooth_30, full_len, mars_schema.keypoints
        )

        arr_raw = _align_calms_slots_by_frame0_luminance(
            arr_raw_30[sample_idx], vpath, sample_idx
        )
        arr_mot_fair = _align_calms_slots_by_frame0_luminance(
            arr_mot_30[sample_idx], vpath, sample_idx
        )
        arr_reid = _align_calms_slots_by_frame0_luminance(
            arr_reid_30[sample_idx], vpath, sample_idx
        )
        arr_reid_sm = _align_calms_slots_by_frame0_luminance(
            arr_reid_sm_30[sample_idx], vpath, sample_idx
        )

        w_sz = 5
        n_win = m_len // w_sz
        centers_w = np.array(
            [w * w_sz + w_sz // 2 for w in range(n_win)], dtype=np.int64
        )
        y_w = np.array(
            [
                int(
                    np.bincount(
                        ann[sample_idx[w * w_sz] : sample_idx[w * w_sz] + 30]
                    ).argmax()
                )
                for w in range(n_win)
            ],
            dtype=np.int64,
        )
        per_v_cls = {cn: int(np.sum(y_w == ci)) for ci, cn in enumerate(CALMS_CLASSES)}
        for cn, cnt in per_v_cls.items():
            cls_counts_c[cn] += cnt

        X_mars_c[vkey] = calms_extract_pair_features(mars_sub, centers_w, half_win=2)
        X_raw_c[vkey] = calms_extract_pair_features(arr_raw, centers_w, half_win=2)
        X_mot_c[vkey] = calms_extract_pair_features(arr_mot_fair, centers_w, half_win=2)
        X_reid_c[vkey] = calms_extract_pair_features(arr_reid, centers_w, half_win=2)
        X_reid_smooth_c[vkey] = calms_extract_pair_features(
            arr_reid_sm, centers_w, half_win=2
        )
        y_hum_c[vkey] = y_w

        def _slot_acc(arr_p: np.ndarray, ref_arr: np.ndarray = mars_sub) -> float:
            c_p0 = arr_p[:, 0, :, :].mean(axis=2)
            c_p1 = arr_p[:, 1, :, :].mean(axis=2)
            c_m0 = ref_arr[:, 0, :, :].mean(axis=2)
            c_m1 = ref_arr[:, 1, :, :].mean(axis=2)
            d_same = np.linalg.norm(c_p0 - c_m0, axis=1) + np.linalg.norm(
                c_p1 - c_m1, axis=1
            )
            d_swap = np.linalg.norm(c_p0 - c_m1, axis=1) + np.linalg.norm(
                c_p1 - c_m0, axis=1
            )
            return float(np.mean(d_same <= d_swap))

        vid_stats_c[vkey] = {
            "n_1s_windows": int(n_win),
            "class_window_counts": per_v_cls,
            "raw_fair_id_consistency": round(_slot_acc(arr_raw), 4),
            "motion_fair_id_consistency": round(_slot_acc(arr_mot_fair), 4),
            "voronoi_reid_id_consistency": round(_slot_acc(arr_reid), 4),
        }

    old_ca_rev = canonical["stage5_downstream"]["cohort_a_calms21_5videos"][
        "r1_fair_audit"
    ]
    etho_fair_c = {
        "mars_reference_pose": _eval_lovo_with_per_group(
            X_mars_c, y_hum_c, CALMS_CLASSES
        ),
        "fastpose_v3_raw_fair": _eval_lovo_with_per_group(
            X_raw_c, y_hum_c, CALMS_CLASSES
        ),
        "fastpose_v3_motion_only_fair": _eval_lovo_with_per_group(
            X_mot_c, y_hum_c, CALMS_CLASSES
        ),
        "fastpose_v3_voronoi_reid": _eval_lovo_with_per_group(
            X_reid_c, y_hum_c, CALMS_CLASSES
        ),
        "fastpose_v3_voronoi_reid_savgol30hz": _eval_lovo_with_per_group(
            X_reid_smooth_c, y_hum_c, CALMS_CLASSES
        ),
    }
    ca_rev_updated = {
        "mouse083_uniform_pruning_and_rate_audit": old_ca_rev[
            "mouse083_uniform_pruning_and_rate_audit"
        ],
        "mouse083_v4_zero_retrain_voronoi_reid": m83_v4_audit,
        "class_window_counts_5videos": cls_counts_c,
        "mean_raw_fair_id_consistency": round(
            float(
                np.mean([v["raw_fair_id_consistency"] for v in vid_stats_c.values()])
            ),
            4,
        ),
        "mean_motion_fair_id_consistency": round(
            float(
                np.mean([v["motion_fair_id_consistency"] for v in vid_stats_c.values()])
            ),
            4,
        ),
        "mean_voronoi_reid_id_consistency": round(
            float(
                np.mean(
                    [v["voronoi_reid_id_consistency"] for v in vid_stats_c.values()]
                )
            ),
            4,
        ),
        "per_video": vid_stats_c,
        "five_video_lovo_fair_role_aligned": etho_fair_c,
        "paired_video_tests_hgb": {
            "voronoi_vs_motion_fair": _paired_group_f1_test(
                etho_fair_c["fastpose_v3_voronoi_reid"]["HGB"]["per_group_f1"],
                etho_fair_c["fastpose_v3_motion_only_fair"]["HGB"]["per_group_f1"],
            ),
            "voronoi_vs_mars_ref": _paired_group_f1_test(
                etho_fair_c["fastpose_v3_voronoi_reid"]["HGB"]["per_group_f1"],
                etho_fair_c["mars_reference_pose"]["HGB"]["per_group_f1"],
            ),
        },
    }
    save_json_clean(REV_DIR / "stage5_cohort_a_fair.json", ca_rev_updated)
    canonical["stage5_downstream"]["cohort_a_calms21_5videos"]["r1_fair_audit"] = (
        ca_rev_updated
    )
    print(
        f"    [P0-1 Fixed CalMS21] Raw={etho_fair_c['fastpose_v3_raw_fair']['HGB']['macro_f1'] * 100:.1f}% "
        f"Motion={etho_fair_c['fastpose_v3_motion_only_fair']['HGB']['macro_f1'] * 100:.1f}% "
        f"(ID={ca_rev_updated['mean_motion_fair_id_consistency'] * 100:.1f}%) -> "
        f"Voronoi={etho_fair_c['fastpose_v3_voronoi_reid']['HGB']['macro_f1'] * 100:.1f}% "
        f"(ID={ca_rev_updated['mean_voronoi_reid_id_consistency'] * 100:.1f}%, "
        f"SavGol30Hz={etho_fair_c['fastpose_v3_voronoi_reid_savgol30hz']['HGB']['macro_f1'] * 100:.1f}%)",
        flush=True,
    )

    # (2) Cohort B: maDLC Tri-Mouse Cutie with linked-pose swap injection & sep_scale=0 audit (P0-5)
    cb_cache = SUITE_DIR / "stage5_downstream/cohort_b_trimouse_identical_cutie.json"
    if cb_cache.is_file():
        old_cb = json.loads(cb_cache.read_text(encoding="utf-8"))
        if (
            not old_cb.get("clips")
            or "voronoi_sep_scale" not in old_cb["clips"][0]
            or "swapped_linked_post_cutie_repair_acc" not in old_cb["clips"][0]
        ):
            cb_cache.unlink()
    cb_updated = _run_cohort_b_trimouse_identical_cutie(SUITE_DIR / "stage5_downstream")
    canonical["stage5_downstream"]["cohort_b_trimouse_identical_cutie"] = cb_updated

    # (3) Cohort C: Disjoint 7-video Sturman OFT with BOTH v3 and v4 single-stage + cascades (P1-6, P1-9, P1-10)
    cc_v4_cache = STAGE6_DIR / "stage5_cohort_c_disjoint7_v3_v4.json"
    if cc_v4_cache.is_file():
        cc_updated = json.loads(cc_v4_cache.read_text(encoding="utf-8"))
    else:
        print(
            "    [Cohort C v3+v4] Running 7 disjoint Sturman OFT videos across v3 + v4 + cascades ...",
            flush=True,
        )
        v3_shuf_i8 = REV_DIR / "cohort_c_oft95_v3_shufflenet_int8/best_int8_pc.onnx"
        v3_r18_i8 = REV_DIR / "cohort_c_oft95_v3_r18_int8/best_int8_pc.onnx"
        v4_shuf_i8 = STAGE6_DIR / "cohort_c_oft95_v4_shufflenet_int8/best_int8_pc.onnx"
        v4_r18_i8 = STAGE6_DIR / "cohort_c_oft95_v4_r18_int8/best_int8_pc.onnx"
        td_i8 = SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx"

        pr_v3_shuf = FastPosePredictor(
            v3_shuf_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pr_v3_r18 = FastPosePredictor(
            v3_r18_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pr_v4_shuf = FastPosePredictor(
            v4_shuf_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pr_v4_r18 = FastPosePredictor(
            v4_r18_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pr_td = TopDownPosePredictor(
            td_i8,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            flip_tta=False,
            use_dark=True,
        )
        pan_idx = {k: i for i, k in enumerate(TOPVIEW_MOUSE_27_KEYPOINTS)}
        oft_in_pan = [pan_idx[k] for k in OFT_13_KPS]

        dlc_map, human_bouts = load_sturman_human_labels()
        stride_oft = 5
        X_by_m: Dict[str, Dict[str, np.ndarray]] = {
            "dlc_resnet50_25m": {},
            "v3_shufflenet_int8": {},
            "v3_r18_int8": {},
            "v3_cascade_h18s_int8": {},
            "v4_shufflenet_int8": {},
            "v4_r18_int8": {},
            "v4_cascade_h18s_int8": {},
        }
        fps_by_m: Dict[str, List[float]] = {
            k: [] for k in X_by_m if k != "dlc_resnet50_25m"
        }
        y_cons_7: Dict[str, np.ndarray] = {}
        cam_by_vid_7: Dict[str, str] = {}
        total_frames_7 = 0
        cls_counts_7 = {cn: 0 for cn in OFT_CLASSES}

        for mid in STURMAN_DISJOINT_7_MICE:
            vpath = STURMAN_OFT_DIR / "videos" / f"{mid}.mp4"
            dlc_name = dlc_map[mid]
            dlc_csv = (
                STURMAN_OFT_DIR
                / "dlc_csvs"
                / (dlc_name if dlc_name.endswith(".csv") else f"{dlc_name}.csv")
            )
            cam_by_vid_7[mid] = _camera_from_dlc_name(dlc_name)
            df_dlc = pd.read_csv(dlc_csv, header=[0, 1, 2], index_col=0)
            df_dlc.columns = df_dlc.columns.droplevel(0)
            n_f = len(df_dlc)
            total_frames_7 += n_f
            _, cons_f, agree_f = rasterize_sturman_labels(n_f, human_bouts[mid])
            sample_idx = list(range(0, n_f, stride_oft))

            cap = cv2.VideoCapture(str(vpath))
            rgbs_5hz: List[np.ndarray] = []
            cur = 0
            tset = set(sample_idx)
            while True:
                ok, bgr = cap.read()
                if not ok or cur >= n_f:
                    break
                if cur in tset:
                    rgbs_5hz.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cur += 1
            cap.release()
            m_len = min(len(sample_idx), len(rgbs_5hz))
            sample_idx = sample_idx[:m_len]

            xy_dlc = np.zeros((m_len, 13, 2), dtype=np.float32)
            for ki, bp in enumerate(STURMAN_MOUSE_PARTS):
                xy_dlc[:, ki, 0] = df_dlc[(bp, "x")].to_numpy(dtype=np.float32)[
                    sample_idx
                ]
                xy_dlc[:, ki, 1] = df_dlc[(bp, "y")].to_numpy(dtype=np.float32)[
                    sample_idx
                ]

            w_sz = 5
            n_win = m_len // w_sz
            win_centers: List[int] = []
            win_labels: List[int] = []
            for w in range(n_win):
                f0 = sample_idx[w * w_sz]
                f1 = min(n_f, f0 + 25)
                if float(np.mean(agree_f[f0:f1] >= 2)) >= 0.8:
                    win_centers.append(w * w_sz + w_sz // 2)
                    lbl = int(np.bincount(cons_f[f0:f1]).argmax())
                    win_labels.append(lbl)
                    cls_counts_7[OFT_CLASSES[lbl]] += 1
            c_arr = np.asarray(win_centers, dtype=np.int64)
            y_cons_7[mid] = np.asarray(win_labels, dtype=np.int64)
            X_by_m["dlc_resnet50_25m"][mid] = _extract_egocentric_oft_window_features(
                xy_dlc, c_arr, half_win=2
            )

            def _run_oft_ss(
                pr: FastPosePredictor,
                *,
                legacy_v3_pre: bool = False,
                imgs_seq: Sequence[np.ndarray] = rgbs_5hz,
                n_seq: int = m_len,
            ) -> Tuple[np.ndarray, float]:
                xy = np.full((n_seq, 13, 2), np.nan, dtype=np.float32)
                t0_s = time.perf_counter()
                if legacy_v3_pre:
                    pds_leg = _predict_single_ablation(
                        pr.weights_path,
                        [
                            PoseSample(
                                image_path=None,
                                image_rgb=im,
                                keypoints_xyv=np.zeros((1, 13, 3), dtype=np.float32),
                                frame_index=idx_i,
                            )
                            for idx_i, im in enumerate(imgs_seq)
                        ],
                        oft_schema,
                        pre_mode="v3_area",
                        subpixel_mode="centroid",
                        batch_size=8,
                    )
                    for j_i, fr_p in enumerate(pds_leg.frames):
                        if not fr_p.instances:
                            continue
                        for ki, kn in enumerate(OFT_13_KPS):
                            pt = fr_p.instances[0].keypoints.get(kn)
                            if pt is not None and pt.is_valid:
                                xy[j_i, ki, 0] = float(pt.x)
                                xy[j_i, ki, 1] = float(pt.y)
                else:
                    for i0 in range(0, n_seq, 8):
                        chunk = imgs_seq[i0 : i0 + 8]
                        outs = pr.predict_batch_rgb(chunk)
                        for j, insts in enumerate(outs):
                            if not insts:
                                continue
                            for ki, kn in enumerate(OFT_13_KPS):
                                pt = insts[0].keypoints.get(kn)
                                if pt is not None and pt.is_valid:
                                    xy[i0 + j, ki, 0] = float(pt.x)
                                    xy[i0 + j, ki, 1] = float(pt.y)
                fps_s = float(n_seq) / max(1e-6, time.perf_counter() - t0_s)
                for ki in range(13):
                    for ax in range(2):
                        s_col = pd.Series(xy[:, ki, ax]).interpolate(
                            method="linear", limit=10
                        )
                        xy[:, ki, ax] = s_col.ffill().bfill().fillna(0.0).to_numpy()
                return xy, fps_s

            def _run_oft_casc(
                det_pr: FastPosePredictor,
                imgs_seq: Sequence[np.ndarray] = rgbs_5hz,
                n_seq: int = m_len,
            ) -> Tuple[np.ndarray, float]:
                xy_c = np.full((n_seq, 13, 2), np.nan, dtype=np.float32)
                t0_c = time.perf_counter()
                for i0 in range(0, n_seq, 8):
                    chunk = imgs_seq[i0 : i0 + 8]
                    det_outs = det_pr.predict_batch_rgb(chunk)
                    bboxes_b: List[Tuple[int, Tuple[float, float, float, float]]] = []
                    for j, insts in enumerate(det_outs):
                        if not insts:
                            continue
                        pts = [
                            (float(pt.x), float(pt.y))
                            for pt in insts[0].keypoints.values()
                            if pt is not None and pt.is_valid
                        ]
                        if len(pts) < 2:
                            continue
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        bw = max(24.0, max(xs) - min(xs))
                        bh = max(24.0, max(ys) - min(ys))
                        cx = 0.5 * (min(xs) + max(xs))
                        cy = 0.5 * (min(ys) + max(ys))
                        side = max(bw, bh, 56.0)
                        bboxes_b.append(
                            (
                                j,
                                (
                                    cx - 0.5 * side,
                                    cy - 0.5 * side,
                                    cx + 0.5 * side,
                                    cy + 0.5 * side,
                                ),
                            )
                        )
                    if bboxes_b:
                        crop_imgs = [chunk[j] for j, _ in bboxes_b]
                        crop_bbs = [bb for _, bb in bboxes_b]
                        coords_27, _ = pr_td.predict_crops_rgb(
                            crop_imgs, crop_bbs, batch_size=len(crop_imgs)
                        )
                        for ci, (j, _bb) in enumerate(bboxes_b):
                            for ki, pan_i in enumerate(oft_in_pan):
                                xy_c[i0 + j, ki, 0] = float(coords_27[ci, pan_i, 0])
                                xy_c[i0 + j, ki, 1] = float(coords_27[ci, pan_i, 1])
                fps_c = float(n_seq) / max(1e-6, time.perf_counter() - t0_c)
                for ki in range(13):
                    for ax in range(2):
                        s_col = pd.Series(xy_c[:, ki, ax]).interpolate(
                            method="linear", limit=10
                        )
                        xy_c[:, ki, ax] = s_col.ffill().bfill().fillna(0.0).to_numpy()
                return xy_c, fps_c

            for m_k, pr_m, is_leg in [
                ("v3_shufflenet_int8", pr_v3_shuf, True),
                ("v3_r18_int8", pr_v3_r18, True),
                ("v4_shufflenet_int8", pr_v4_shuf, False),
                ("v4_r18_int8", pr_v4_r18, False),
            ]:
                xy_m, f_m = _run_oft_ss(pr_m, legacy_v3_pre=is_leg)
                fps_by_m[m_k].append(f_m)
                X_by_m[m_k][mid] = _extract_egocentric_oft_window_features(
                    xy_m, c_arr, half_win=2
                )
            for c_k, det_m in [
                ("v3_cascade_h18s_int8", pr_v3_r18),
                ("v4_cascade_h18s_int8", pr_v4_r18),
            ]:
                xy_cm, f_cm = _run_oft_casc(det_m)
                fps_by_m[c_k].append(f_cm)
                X_by_m[c_k][mid] = _extract_egocentric_oft_window_features(
                    xy_cm, c_arr, half_win=2
                )

        lovo7 = {
            k: _eval_lovo_with_per_group(v_x, y_cons_7, OFT_CLASSES)
            for k, v_x in X_by_m.items()
        }
        loco3 = {
            k: _eval_lovo_with_per_group(
                v_x, y_cons_7, OFT_CLASSES, group_by_vid=cam_by_vid_7
            )
            for k, v_x in X_by_m.items()
        }
        oft38_aud = json.loads(
            (REV_DIR / "oft38_overlap_audit.json").read_text(encoding="utf-8")
        )
        cc_updated = {
            "dataset": "Sturman OFT 7 strictly video-disjoint videos (OFT_38 excluded from both training and test; 3 cameras CAM02/03/04; 3-rater human consensus)",
            "videos": list(STURMAN_DISJOINT_7_MICE),
            "excluded_video": "OFT_38 (CAM01; 13 exact frames overlapped TVM5K OFT)",
            "oft38_8video_overlap_audit": {
                "scanned_videos": oft38_aud["scanned_videos"],
                "per_video_overlap_counts": oft38_aud["per_video_overlap_counts"],
                "per_video_min_crop_l1": oft38_aud["per_video_min_crop_l1"],
            },
            "n_videos": len(STURMAN_DISJOINT_7_MICE),
            "n_cameras": len(set(cam_by_vid_7.values())),
            "total_video_frames": int(total_frames_7),
            "total_consensus_1s_windows": int(sum(len(v) for v in y_cons_7.values())),
            "class_window_counts": cls_counts_7,
            "fastpose_training_budget": (
                "Stage-1: 95 video-disjoint Bohacek TVM5K OFT frames (13 OFT_38 frames excluded); "
                "Stage-2: 3,487 10-lab panoptic frames (incl. 98 Bohacek OFT frames; 0 frames from any of the 7 evaluated Sturman videos)"
            ),
            "mouse_span_audit_px": {
                "native_576x928_nose_to_tail": 58.3,
                "downscaled_192x256_nose_to_tail": 16.1,
            },
            "pure_cpu_int8_fps": {
                k: round(float(np.mean(v_f)), 2) for k, v_f in fps_by_m.items()
            },
            "model_sizes_mb": {
                "v3_shufflenet_int8": round(
                    v3_shuf_i8.stat().st_size / (1024 * 1024), 3
                ),
                "v3_r18_int8": round(v3_r18_i8.stat().st_size / (1024 * 1024), 3),
                "v3_cascade_h18s_int8": round(
                    (v3_r18_i8.stat().st_size + td_i8.stat().st_size) / (1024 * 1024),
                    3,
                ),
                "v4_shufflenet_int8": round(
                    v4_shuf_i8.stat().st_size / (1024 * 1024), 3
                ),
                "v4_r18_int8": round(v4_r18_i8.stat().st_size / (1024 * 1024), 3),
                "v4_cascade_h18s_int8": round(
                    (v4_r18_i8.stat().st_size + td_i8.stat().st_size) / (1024 * 1024),
                    3,
                ),
            },
            "lovo_7video_cv": lovo7,
            "loco_3camera_cv": loco3,
            "paired_7video_tests_hgb": {
                "cascade_vs_dlc_lovo": _paired_group_f1_test(
                    lovo7["v3_cascade_h18s_int8"]["HGB"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["HGB"]["per_group_f1"],
                ),
                "cascade_vs_r18_lovo": _paired_group_f1_test(
                    lovo7["v3_cascade_h18s_int8"]["HGB"]["per_group_f1"],
                    lovo7["v3_r18_int8"]["HGB"]["per_group_f1"],
                ),
                "v4_r18_vs_v3_r18_lovo": _paired_group_f1_test(
                    lovo7["v4_r18_int8"]["HGB"]["per_group_f1"],
                    lovo7["v3_r18_int8"]["HGB"]["per_group_f1"],
                ),
                "v4_cascade_vs_dlc_lovo": _paired_group_f1_test(
                    lovo7["v4_cascade_h18s_int8"]["HGB"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["HGB"]["per_group_f1"],
                ),
            },
            "paired_7video_tests_all_clfs": {
                "cascade_vs_dlc_lovo_logreg": _paired_group_f1_test(
                    lovo7["v3_cascade_h18s_int8"]["LogReg"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["LogReg"]["per_group_f1"],
                ),
                "cascade_vs_dlc_lovo_rf": _paired_group_f1_test(
                    lovo7["v3_cascade_h18s_int8"]["RF"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["RF"]["per_group_f1"],
                ),
                "v4_cascade_vs_dlc_lovo_logreg": _paired_group_f1_test(
                    lovo7["v4_cascade_h18s_int8"]["LogReg"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["LogReg"]["per_group_f1"],
                ),
                "v4_cascade_vs_dlc_lovo_rf": _paired_group_f1_test(
                    lovo7["v4_cascade_h18s_int8"]["RF"]["per_group_f1"],
                    lovo7["dlc_resnet50_25m"]["RF"]["per_group_f1"],
                ),
            },
        }
        save_json_clean(cc_v4_cache, cc_updated)
        save_json_clean(REV_DIR / "stage5_cohort_c_disjoint7.json", cc_updated)

    canonical["stage5_downstream"]["cohort_c_sturman_oft_disjoint7"] = cc_updated
    print(
        f"    [Cohort C Disjoint-7 LOVO HGB] DLC={cc_updated['lovo_7video_cv']['dlc_resnet50_25m']['HGB']['macro_f1'] * 100:.1f}% "
        f"| v3 Shuf={cc_updated['lovo_7video_cv']['v3_shufflenet_int8']['HGB']['macro_f1'] * 100:.1f}% "
        f"v4 Shuf={cc_updated['lovo_7video_cv']['v4_shufflenet_int8']['HGB']['macro_f1'] * 100:.1f}% "
        f"| v3 R18={cc_updated['lovo_7video_cv']['v3_r18_int8']['HGB']['macro_f1'] * 100:.1f}% "
        f"v4 R18={cc_updated['lovo_7video_cv']['v4_r18_int8']['HGB']['macro_f1'] * 100:.1f}% "
        f"| v3 Casc={cc_updated['lovo_7video_cv']['v3_cascade_h18s_int8']['HGB']['macro_f1'] * 100:.1f}% "
        f"v4 Casc={cc_updated['lovo_7video_cv']['v4_cascade_h18s_int8']['HGB']['macro_f1'] * 100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 6H: Cluster-Valid Holm-Bonferroni Refresh Across Stages 1-5 (P0-6, P1-11, P2-1)
    # ------------------------------------------------------------------
    print(
        "  [6H] Refreshing Stages 1-5 cluster-valid statistical families (p_holm + p_holm_sf) ...",
        flush=True,
    )
    # Stage 1: recompute compute_stage1_paired_oks (populates n_clusters, p_boot, p_sign_flip, p_holm_sf!)
    s1_oks_updated = compute_stage1_paired_oks()
    apply_holm_family(s1_oks_updated, p_key="p_wilcoxon")
    canonical["stage1_mars"]["paired_oks_holm_family"] = s1_oks_updated
    apply_holm_family(
        canonical["stage1_mars"]["r1_revisions"]["paired_yolo_oks_holm_family"],
        p_key="p_wilcoxon",
    )
    canonical["stage1_mars"]["r2_yolo11n_nomosaic_nbs16_3seed"] = yolo_mars_nomos
    canonical["stage1_mars"]["r2_metric_and_implant_audit"] = s1_r2_metrics
    canonical["stage1_mars"]["r2_split_and_pose_separation_audit"] = mars_split_audit

    # Stage 2: fix G=8 ss_gm_vs_nogm_trimouse cluster Wilcoxon & ci95=None via exact paired_cluster_comparison, then recompute Holm + p_holm_sf
    s2_fam = canonical["stage2_panoptic"]["paired_holm_family"]
    gm_cache_p = SUITE_DIR / "stage2_panoptic" / "pan_v23_r18_gm" / "eval_cache.json"
    nogm_cache_p = (
        SUITE_DIR / "stage2_panoptic" / "pan_v23_r18_nogm" / "eval_cache.json"
    )
    if (
        "ss_gm_vs_nogm_trimouse" in s2_fam
        and gm_cache_p.is_file()
        and nogm_cache_p.is_file()
    ):
        s2_fam["ss_gm_vs_nogm_trimouse"] = paired_cluster_comparison(
            json.loads(gm_cache_p.read_text(encoding="utf-8"))["ood_trimouse_direct"],
            json.loads(nogm_cache_p.read_text(encoding="utf-8"))["ood_trimouse_direct"],
        )
    else:
        for _k2, v2 in s2_fam.items():
            if int(v2.get("n_clusters", v2["n_paired"])) < 10:
                if v2.get("ci95") is not None:
                    v2["cluster_min_max"] = v2["ci95"]
                v2["ci95"] = None
                v2["p_wilcoxon"] = float(v2["p_sign_flip"])
    apply_holm_family(s2_fam, p_key="p_wilcoxon")
    canonical["stage2_panoptic"]["r2_iid_adjacency_audit"] = tvm5k_iid_adjacency_audit

    # Stage 3: fix G=3 Tri-Mouse cluster Wilcoxon & ci95=None so Openfield N=10 & MARS N=50 Holm multipliers are uncontaminated!
    s3_fam = canonical["stage3_fewshot"]["r1_revisions"]["unified_holm_family"]
    for _k3, v3 in s3_fam.items():
        if int(v3.get("n_clusters", v3["n_paired"])) < 10:
            if v3.get("ci95") is not None:
                v3["cluster_min_max"] = v3["ci95"]
            v3["ci95"] = None
            v3["p_wilcoxon"] = float(v3["p_sign_flip"])
    apply_holm_family(s3_fam, p_key="p_wilcoxon")
    canonical["stage3_fewshot"]["paired_holm_family"] = s3_fam
    if "trimouse_n53_v3_imagenet_vs_yolo11n" in s3_fam:
        canonical["stage3_fewshot"]["r1_revisions"][
            "trimouse_lvo_n53_imagenet_vs_yolo11n_s42"
        ] = dict(s3_fam["trimouse_n53_v3_imagenet_vs_yolo11n"])
    rep53_p = (
        SUITE_DIR
        / "stage3_fewshot"
        / "trimouse_lvo_n53_v3_h18s_s42"
        / "eval_cache.json"
    )
    img53_p = REV_DIR / "stage3_trimouse_lvo_n53_imagenet_s42" / "eval_cache.json"
    if rep53_p.is_file() and img53_p.is_file():
        rep53_ev = json.loads(rep53_p.read_text(encoding="utf-8"))
        img53_ev = json.loads(img53_p.read_text(encoding="utf-8"))
        canonical["stage3_fewshot"]["r1_revisions"][
            "trimouse_lvo_n53_replay_vs_imagenet_s42"
        ] = paired_cluster_comparison(
            rep53_ev.get("target", rep53_ev),
            img53_ev.get("target", img53_ev),
        )
    else:
        rep_vs_img_53 = canonical["stage3_fewshot"]["r1_revisions"][
            "trimouse_lvo_n53_replay_vs_imagenet_s42"
        ]
        if int(rep_vs_img_53.get("n_clusters", 3)) < 10:
            if rep_vs_img_53.get("ci95") is not None:
                rep_vs_img_53["cluster_min_max"] = rep_vs_img_53["ci95"]
            rep_vs_img_53["ci95"] = None
            rep_vs_img_53["p_wilcoxon"] = float(rep_vs_img_53["p_sign_flip"])
    canonical["stage3_fewshot"]["r2_yolo11n_nomosaic_nbs16_3seed"] = yolo_tri_nomos

    # Stage 4: attach p_holm_sf on decoder families & archive matched thresh=0 audit
    apply_holm_family(
        canonical["stage4_decode_hw"]["decoder_openfield_4kp"]["paired_holm_family"],
        p_key="p_wilcoxon",
    )
    apply_holm_family(
        canonical["stage4_decode_hw"]["decoder_tvm5k_oft_13kp"]["paired_holm_family"],
        p_key="p_wilcoxon",
    )
    canonical["stage4_decode_hw"]["oft13_matched_thresh0_audit"] = (
        oft13_matched_thresh0_audit
    )

    # Stage 5: unified 6-test downstream video-cluster Holm family (CalMS21 + Sturman Disjoint-7)
    s5_holm_fam: Dict[str, Dict[str, Any]] = {
        "calms21_voronoi_vs_motion_fair": ca_rev_updated["paired_video_tests_hgb"][
            "voronoi_vs_motion_fair"
        ],
        "calms21_voronoi_vs_mars_ref": ca_rev_updated["paired_video_tests_hgb"][
            "voronoi_vs_mars_ref"
        ],
        "sturman7_cascade_vs_r18_lovo": cc_updated["paired_7video_tests_hgb"][
            "cascade_vs_r18_lovo"
        ],
        "sturman7_cascade_vs_dlc_lovo_hgb": cc_updated["paired_7video_tests_hgb"][
            "cascade_vs_dlc_lovo"
        ],
        "sturman7_cascade_vs_dlc_lovo_logreg": cc_updated[
            "paired_7video_tests_all_clfs"
        ]["cascade_vs_dlc_lovo_logreg"],
        "sturman7_cascade_vs_dlc_lovo_rf": cc_updated["paired_7video_tests_all_clfs"][
            "cascade_vs_dlc_lovo_rf"
        ],
    }
    apply_holm_family(s5_holm_fam, p_key="p_wilcoxon")
    canonical["stage5_downstream"]["paired_holm_family"] = s5_holm_fam

    stage6_payload: Dict[str, Any] = {
        "protocol": {
            "description": (
                "FastPose v4 edge accuracy & pure-CPU performance suite: zero-retraining "
                "preprocessing/decoding causal ablations against exact v3 0.38/30.0 base snap, "
                "quant_pre_process INT8 check, 3-seed zero-val-leakage RepVGG + Adaptive-EMA + "
                "same-seed teacher KD on MARS N=200 (post-_shift_x_left_torch fix; 25 epochs for "
                "HRNet-W18s/R18 EMA controls; 40 epochs matching YOLO11n-Pose for ShuffleNetV2 KD "
                "and 40-epoch no-KD control; zero extra labels), matched 3-seed OFT-13KP Compact "
                "RepVGG ReLU + factorized conflict-free single-animal v4 training (30 epochs, "
                "N=78 -> 30), clean-subprocess standalone ORT RSS & cluttered 20-mouse decode "
                "microbenchmarks, and unified single-session 5-repeat Apple M2 pure-CPU hardware "
                "profiling with 1.5s thermal cooldowns including matched-LUT YOLO11n-Pose."
            ),
            "seeds": list(SEEDS),
            "zero_val_leakage": True,
            "cpu_threads": 4,
            "hardware_repeats": 5,
            "hardware_cooldown_sec": 1.5,
        },
        "zero_retraining_mars": zero_retrain_mars,
        "causal_ablation_r18_int8": causal_ablation_r18_int8,
        "preprocess_aliasing_audit": preprocess_aliasing_audit,
        "zero_retraining_cross_corpus": {
            "trimouse_lvo_n53_h18s_fp32": {
                "v3_baseline": _strip_per_frame(tri_ev_v3),
                "v4_zero_retrain": _strip_per_frame(tri_ev_v4),
            },
            "panoptic_10lab_iid_h18s_int8": {
                "v3_baseline": _strip_per_frame(pan_ev_v3),
                "v4_zero_retrain": _strip_per_frame(pan_ev_v4),
                "empty_arenas_50_v3": empty_neg_v3,
                "empty_arenas_50_v4": empty_neg_v4,
            },
            "openfield_4kp_single_decoder": {
                "v3_centroid": _strip_per_frame(of_ev_v3),
                "v4_logit_dark_simcc": _strip_per_frame(of_ev_v4),
            },
        },
        "quant_pre_process_causal_h18s": {
            "v4_legacy_int8": zero_retrain_mars["v3_h18s_int8"]["v4_zero_retrain"],
            "v4_qpp_int8": _strip_per_frame(ev_qpp),
            "legacy_int8_size_mb": round(
                frozen_mars_models["v3_h18s_int8"].stat().st_size / (1024 * 1024), 3
            ),
            "qpp_int8_size_mb": round(h18_qpp_int8.stat().st_size / (1024 * 1024), 3),
        },
        "microbenchmarks": {
            "preprocess_570x1024_to_192x320": pre_micro,
            "vectorized_topdown_dark_b8_k27": vectorized_dark_micro,
            "standalone_ort_rss_mb": standalone_ort_rss,
            "cluttered_20mouse_decode": cluttered_20mouse_decode,
        },
        "trained_v4_3seed": trained_v4,
        "trained_v4_seed42_detail": trained_seed42,
        "hardware_v3_vs_v4_5repeat": hardware_v3_vs_v4,
        "paired_holm_family": stage6_holm,
        "paired_train_only_vs_v4zr": stage6_train_only_vs_v4zr,
        "paired_kd_vs_nokd40_shuf192": kd_vs_nokd40_paired,
    }

    save_json_clean(STAGE6_JSON, stage6_payload)
    canonical["stage6_v4_edge"] = stage6_payload
    save_json_clean(FINAL_PAPER_JSON, canonical)
    print(f"  [SAVED & MERGED] {STAGE6_JSON} -> {FINAL_PAPER_JSON}", flush=True)
    return stage6_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonical Stage-6 FastPose v4 Edge Suite"
    )
    parser.add_argument(
        "--gpu-steps", action="store_true", help="Run MPS/CUDA 3-seed training"
    )
    parser.add_argument(
        "--cpu-steps", action="store_true", help="Run CPU eval, HW matrix & merge"
    )
    parser.add_argument(
        "--refresh-hw",
        action="store_true",
        help="Re-profile full 18-model 5-repeat Apple M2 hardware matrix instead of reusing cold-chassis baseline",
    )
    parser.add_argument(
        "--device", default="auto", help="Device for GPU steps (auto/mps/cuda/cpu)"
    )
    args = parser.parse_args()

    dev = args.device
    if dev == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif (
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            dev = "mps"
        else:
            dev = "cpu"

    if not args.gpu_steps and not args.cpu_steps:
        args.gpu_steps = True
        args.cpu_steps = True

    if args.gpu_steps:
        run_gpu_steps(dev)
    if args.cpu_steps:
        run_cpu_steps(refresh_hw=bool(args.refresh_hw))


if __name__ == "__main__":
    main()
