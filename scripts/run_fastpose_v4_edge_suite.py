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
from pathlib import Path
import resource
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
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
from annolid.pose.hrnet import decode_heatmaps_dark_np  # noqa: E402
from annolid.pose.model import FastPoseConfig, FastPoseNet  # noqa: E402
from annolid.pose.panoptic import TOPVIEW_MOUSE_27_KEYPOINTS  # noqa: E402
from annolid.pose.predictor import (  # noqa: E402
    FastPosePredictor,
    _decode_multi_np,
    _decode_single_np,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    holm_bonferroni_adjust,
    paired_cluster_bootstrap_delta,
)
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402
from scripts.benchmark_fastpose_mars import (  # noqa: E402
    load_mars_eval_400,
    make_mars_schema,
    sample_leakfree_mars_pool,
)
from scripts.enrich_fastpose_v3_suite import _per_frame_oks_and_pck10  # noqa: E402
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
    FINAL_PAPER_JSON,
    MADLC_ROOT,
    SUITE_DIR,
    TVM5K_ROOT,
    _project_single_animal_samples,
)
from scripts.run_fastpose_v3_publication_suite import (  # noqa: E402
    MARS_ROOT,
    MARS_VISUAL_IMPLANT_JSON,
    SEEDS,
    _eval_empty_neg_fp,
    _load_sample_rgb,
    _predict_samples_fastpose,
    _strip_per_frame,
)
from scripts.run_fastpose_v3_r1_revisions import _yolo_nms_and_decode  # noqa: E402

STAGE6_DIR = SUITE_DIR / "stage6_v4_edge"
STAGE6_JSON = SUITE_DIR / "stage6_v4_edge.json"

_MEAN_3 = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD_3 = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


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
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap + sign-flip + Wilcoxon on per-frame OKS@0.10."""
    ma, _ = _per_frame_oks_and_pck10(gt_ds, pred_a, eval_kps)
    mb, _ = _per_frame_oks_and_pck10(gt_ds, pred_b, eval_kps)
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    grp_a: Dict[str, List[float]] = {}
    grp_b: Dict[str, List[float]] = {}
    for k in keys:
        c = str(cluster_map.get(k, k)) if cluster_map is not None else str(k)
        grp_a.setdefault(c, []).append(float(ma[k]))
        grp_b.setdefault(c, []).append(float(mb[k]))
    boot = paired_cluster_bootstrap_delta(grp_a, grp_b, n_resamples=n_boot, seed=seed)
    diff = np.array([float(ma[k]) - float(mb[k]) for k in keys], dtype=np.float64)
    p_w = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
    return {
        "n_paired": len(keys),
        "n_clusters": len(grp_a),
        "mean_a": round(float(np.mean([ma[k] for k in keys])), 4),
        "mean_b": round(float(np.mean([mb[k] for k in keys])), 4),
        "delta": round(float(boot["delta"]), 4),
        "ci95": [round(float(boot["ci95_lo"]), 4), round(float(boot["ci95_hi"]), 4)],
        "p_boot": float(boot["p_boot"]),
        "p_sign_flip": float(boot["p_sign_flip"]),
        "p_wilcoxon": float(p_w),
    }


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
            teacher_ckpt = (
                SUITE_DIR / "stage1_mars" / f"n200_v3_h18s_full_s{sd}" / "last.pt"
            )
            assert teacher_ckpt.is_file(), f"Missing same-seed teacher: {teacher_ckpt}"
            print(
                f"  [6C-2 MARS v4 KD] {tag} seed={sd} (teacher={teacher_ckpt.parent.name}) ...",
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
                teacher_weights=str(teacher_ckpt),
                distill_weight=dw_val,
                distill_flip_tta=True,
                distill_cwd_weight=cwd_val,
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
                also_int8=True,
                also_tta=(do_tta and sd == 42),
            )

    # 6C-3: TVM5K OFT 13-KP Single-Animal matched 3-seed v3 vs v4 Compact RepVGG ReLU + Single v4 Loss
    oft_schema, oft_tr, oft_te, oft_gt_ds, oft_eval_kw = _load_oft13_split()
    oft_specs = [
        ("oft13_v3_shuf", "shufflenet_v2", "nano", False),
        ("oft13_v4_shuf_compact", "shufflenet_v2", "nano", True),
        ("oft13_v3_r18", "resnet18", "small", False),
        ("oft13_v4_r18_compact", "resnet18", "small", True),
    ]
    for tag, bb, var, is_v4 in oft_specs:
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
                head_act="relu" if is_v4 else "silu",
                use_repvgg_heads=is_v4,
                compact_heads=is_v4,
                single_v4_loss=is_v4,
                adaptive_ema=is_v4,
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


def run_cpu_steps() -> Dict[str, Any]:
    """Run pure-CPU zero-retraining ablations, hardware profiling, Holm stats, and JSON merge."""
    STAGE6_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== STAGE 6 CPU STEPS (Apple M2 4 P-core pure CPU) ===", flush=True)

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
                letterbox_image_and_keypoints(mars_sample_img, dummy_kps, (192, 320))[0]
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
    c_vec, s_vec = decode_heatmaps_dark_np(synth_hm, input_hw=(256, 256), use_dark=True)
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
        lambda: decode_heatmaps_dark_np(synth_hm, input_hw=(256, 256), use_dark=True),
        repeats=5,
        n_iters=40,
    )
    vectorized_dark_micro = {
        "tensor_shape": [8, 27, 64, 64],
        "legacy_scalar_ms": dark_leg_ms,
        "v4_vectorized_ms": dark_vec_ms,
        "speedup": round(dark_leg_ms["ms_mean"] / max(1e-6, dark_vec_ms["ms_mean"]), 2),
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
        "oft13_v3_shuf",
        "oft13_v4_shuf_compact",
        "oft13_v3_r18",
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
    ]
    hardware_v3_vs_v4: Dict[str, Any] = {}
    for hw_idx, (hw_key, onnx_p, hw_sz, mode_s, pipe_s, img_s) in enumerate(hw_specs):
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
        ),
        "zr_trimouse_lvo_h18s_v4_vs_v3_oks": _paired_oks_cluster_test(
            tri["test_12_ds"],
            tri_p_v4,
            tri_p_v3,
            MADLC_TRIMOUSE_KPS,
            cluster_map=tri_cl_map,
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
    # Also attach cluster-valid sign-flip Holm-adjusted p-values transparently!
    sf_names = list(stage6_holm.keys())
    sf_adj = holm_bonferroni_adjust(
        [float(stage6_holm[n]["p_sign_flip"]) for n in sf_names]
    )
    for n, p_hsf in zip(sf_names, sf_adj):
        stage6_holm[n]["p_holm_sf"] = float(p_hsf)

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
    to_names = list(stage6_train_only_vs_v4zr.keys())
    for n, p_hsf in zip(
        to_names,
        holm_bonferroni_adjust(
            [float(stage6_train_only_vs_v4zr[k]["p_sign_flip"]) for k in to_names]
        ),
    ):
        stage6_train_only_vs_v4zr[n]["p_holm_sf"] = float(p_hsf)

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

    stage6_payload: Dict[str, Any] = {
        "protocol": {
            "description": (
                "FastPose v4 edge accuracy & pure-CPU performance suite: zero-retraining "
                "preprocessing/decoding causal ablations against exact v3 0.38/30.0 base snap, "
                "quant_pre_process INT8 check, 3-seed zero-val-leakage RepVGG + Adaptive-EMA + "
                "same-seed teacher KD on MARS N=200 (25 epochs for HRNet-W18s/R18 EMA controls; "
                "40 epochs matching YOLO11n-Pose for ShuffleNetV2 KD; zero extra labels), "
                "matched 3-seed OFT-13KP Compact RepVGG ReLU + conflict-free single-animal v4 "
                "training (30 epochs, N=78 -> 30), and unified single-session 5-repeat Apple M2 "
                "pure-CPU hardware profiling with 1.5s thermal cooldowns including YOLO11n-Pose."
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
        },
        "trained_v4_3seed": trained_v4,
        "trained_v4_seed42_detail": trained_seed42,
        "hardware_v3_vs_v4_5repeat": hardware_v3_vs_v4,
        "paired_holm_family": stage6_holm,
        "paired_train_only_vs_v4zr": stage6_train_only_vs_v4zr,
    }

    save_json_clean(STAGE6_JSON, stage6_payload)

    # Atomically merge stage6_v4_edge into canonical paper JSON (preserving Stages 1-5!)
    canonical = json.loads(FINAL_PAPER_JSON.read_text(encoding="utf-8"))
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
        run_cpu_steps()


if __name__ == "__main__":
    main()
