#!/usr/bin/env python3
"""Peer-review hardening benchmark suite for Annolid FastPose.

Runs three complementary verification studies addressing top-venue review criteria:

1. ``softargmax``: Zero-retraining decoding ablation (v1 Global Soft-Argmax vs.
   Hard Argmax vs. v2.1+ Local-Window Peak Soft-Argmax) evaluated directly on
   **human-annotated** ``DLC-Openfield`` (54 official test frames), verifying
   that the local-window soft-argmax accuracy leap holds on human ground truth
   rather than only silhouette-proxy targets.
2. ``fewshot``: 3-seed (``seeds = 42, 43, 44``) independent frame-sampling and
   optimization variance on tiny few-shot transfer splits (``DLC-Openfield`` 1%
   ``N=10``, ``TriMouse`` 5% ``N=7``, and ``TriMouse`` ~1.3% ``N=2`` matching
   Ye et al.'s 1% budget) comparing ``SuperMouse-r18`` Memory-Replay vs.
   ImageNet Transfer (plus ``HRNet-W32`` Hungarian-Aligned Replay on ``TriMouse``
   ``N=2``).
3. ``identical_coat``: Multi-mouse identical-coat and real tracker-merger audit
   benchmarks on ``same_strain_c57_huddle`` (two visually identical C57BL/6
   black mice huddling with zero coat-albedo contrast) and ``social_huddle``
   paired with a real ``merged_tracker_failure_run_tracking.csv`` COCO RLE
   mask-merger trace.

Results are written atomically to ``paper/annolid_fastpose/review_hardening_results.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_fastpose_superanimal as sa_mod  # noqa: E402
from annolid.annotation.pose_interop.converters import (  # noqa: E402
    read_pose_dataset,
)
from annolid.annotation.pose_interop.labelme import (  # noqa: E402
    write_pose_to_labelme_dir,
)
from annolid.annotation.pose_schema import PoseSchema  # noqa: E402
from annolid.annotation.keypoint_visibility import KeypointVisibility  # noqa: E402
from annolid.annotation.pose_interop.model import (  # noqa: E402
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.pose.dataset import (  # noqa: E402
    PoseAugmentConfig,
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    unletterbox_keypoints,
)
from annolid.pose.hrnet import (  # noqa: E402
    TopDownPosePredictor,
    TopDownTrainConfig,
    train_topdown_pose,
)
from annolid.pose.panoptic import (  # noqa: E402
    TOPVIEW_MOUSE_27_KEYPOINTS,
    TOPVIEW_MOUSE_CORE_CENTER_INDICES,
    load_panoptic_coco_samples,
)
from annolid.pose.temporal import compute_keypoint_drop_rate  # noqa: E402
from annolid.pose.predictor import (  # noqa: E402
    FastPosePredictor,
    _decode_single_np,
    _sigmoid_np,
    _softmax_np,
)
from annolid.pose.trainer import FastPoseTrainConfig  # noqa: E402
from annolid.postprocessing.cutie_pose_id_correction import (  # noqa: E402
    AuditDecision,
    CutiePoseIDConfig,
    correct_pose_ids_with_cutie_masks,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for Experiment 1: Human-GT Local-Window vs. Global Soft-Argmax
# ---------------------------------------------------------------------------


def _project_samples_to_kps(
    samples: Sequence[PoseSample],
    source_kps: Sequence[str],
    target_kps: Sequence[str],
) -> List[PoseSample]:
    """Slice panoptic PoseSamples down to a compact single-animal keypoint list."""
    src_idx = {k: i for i, k in enumerate(source_kps)}
    keep = [src_idx[k] for k in target_kps]
    projected: List[PoseSample] = []
    for s in samples:
        kps = np.asarray(s.keypoints_xyv, dtype=np.float32)
        if kps.ndim == 2:
            kps = kps[None, ...]
        kps_sub = kps[:1, keep, :].copy()
        projected.append(
            PoseSample(
                image_path=s.image_path,
                frame_index=int(s.frame_index),
                keypoints_xyv=kps_sub,
                is_negative=bool(s.is_negative),
                source_group=s.source_group,
                instance_names=tuple(s.instance_names[:1]) if s.instance_names else (),
                metadata=dict(s.metadata),
                defined_mask=np.ones(len(target_kps), dtype=np.float32),
            )
        )
    return projected


def _decode_single_variant(
    outputs: Dict[str, np.ndarray],
    *,
    input_hw: Tuple[int, int],
    mode: str,
    score_threshold: float = 0.10,
) -> List[List[Tuple[float, float, float]]]:
    """Decode single-animal logits under global soft-argmax, hard argmax, or local-window."""
    if mode == "local_window_soft_argmax_v21":
        return _decode_single_np(
            outputs,
            input_hw=input_hw,
            score_threshold=score_threshold,
            min_present_keypoints=1,
        )

    hm_logits = outputs["hm_logits"]
    simcc_x = outputs["simcc_x"]
    simcc_y = outputs["simcc_y"]
    vis_logits = outputs["vis_logits"]

    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    b, k, hk, wk = hm_logits.shape
    st_x = float(w_in) / float(max(1, wk))
    st_y = float(h_in) / float(max(1, hk))

    hm_peak = _sigmoid_np(hm_logits.max(axis=(2, 3)))
    vis_prob = _sigmoid_np(vis_logits)
    sc = np.sqrt(np.maximum(hm_peak * vis_prob, 0.0))

    grid_x = (np.arange(wk, dtype=np.float32) + 0.5) * st_x
    grid_y = (np.arange(hk, dtype=np.float32) + 0.5) * st_y
    axis_x = np.arange(w_in, dtype=np.float32) + 0.5
    axis_y = np.arange(h_in, dtype=np.float32) + 0.5

    results: List[List[Tuple[float, float, float]]] = []
    for bi in range(b):
        kps: List[Tuple[float, float, float]] = []
        for ki in range(k):
            score_val = float(sc[bi, ki])
            if score_val < float(score_threshold):
                kps.append((float("nan"), float("nan"), score_val))
                continue
            hmap = hm_logits[bi, ki]
            sx_row = simcc_x[bi, ki]
            sy_row = simcc_y[bi, ki]

            if mode == "hard_argmax":
                py, px = divmod(int(np.argmax(hmap)), wk)
                hx = (float(px) + 0.5) * st_x
                hy = (float(py) + 0.5) * st_y
                simx = float(int(np.argmax(sx_row))) + 0.5
                simy = float(int(np.argmax(sy_row))) + 0.5
                if math.hypot(simx - hx, simy - hy) <= 6.0:
                    fx, fy = 0.5 * hx + 0.5 * simx, 0.5 * hy + 0.5 * simy
                else:
                    fx, fy = hx, hy
            else:
                # Global full-grid 2D softmax + global full-axis 1D SimCC softmax (v1 bug).
                p2d = _softmax_np(hmap.reshape(-1), axis=0).reshape(hk, wk)
                hx = float((p2d * grid_x[None, :]).sum())
                hy = float((p2d * grid_y[:, None]).sum())
                px1 = _softmax_np(sx_row, axis=0)
                py1 = _softmax_np(sy_row, axis=0)
                simx = float((px1 * axis_x).sum())
                simy = float((py1 * axis_y).sum())
                if mode == "global_soft_argmax_2d_only":
                    fx, fy = hx, hy
                elif mode == "global_soft_argmax_simcc_only":
                    fx, fy = simx, simy
                elif mode == "global_soft_argmax_v1_blend":
                    fx, fy = 0.5 * hx + 0.5 * simx, 0.5 * hy + 0.5 * simy
                else:
                    raise ValueError(f"Unknown decode mode: {mode}")
            kps.append((float(fx), float(fy), score_val))
        results.append(kps)
    return results


def _outputs_to_pose_dataset(
    all_outputs: Dict[str, np.ndarray],
    metas: Sequence[Tuple[float, float, float]],
    img_whs: Sequence[Tuple[int, int]],
    samples: Sequence[PoseSample],
    keypoint_names: Sequence[str],
    input_hw: Tuple[int, int],
    *,
    mode: str,
    score_threshold: float = 0.10,
) -> PoseDataset:
    decoded = _decode_single_variant(
        all_outputs,
        input_hw=input_hw,
        mode=mode,
        score_threshold=score_threshold,
    )
    frames: List[PoseFrame] = []
    for sample, kps_list, meta, (img_w, img_h) in zip(samples, decoded, metas, img_whs):
        instances: List[PoseInstance] = []
        if kps_list:
            xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
            xy_orig = unletterbox_keypoints(xy, meta)
            kp_dict: Dict[str, PosePoint] = {}
            valid_scores: List[float] = []
            for ki, kp_name in enumerate(keypoint_names):
                px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                sc = float(kps_list[ki][2])
                if math.isfinite(px) and math.isfinite(py):
                    kp_dict[kp_name] = PosePoint(
                        x=px,
                        y=py,
                        score=sc,
                        visibility=int(KeypointVisibility.VISIBLE),
                    )
                    valid_scores.append(sc)
            if kp_dict:
                instances.append(
                    PoseInstance(
                        instance_name="mouse_1",
                        score=float(np.mean(valid_scores)),
                        keypoints=kp_dict,
                    )
                )
        frames.append(
            PoseFrame(
                frame_index=int(sample.frame_index),
                image_path=str(sample.image_path.name) if sample.image_path else "",
                image_width=int(img_w),
                image_height=int(img_h),
                instances=instances,
            )
        )
    return PoseDataset(
        frames=frames,
        keypoints=list(keypoint_names),
        symmetry_pairs=[("left_ear", "right_ear")],
        multi_animal=False,
    )


def run_softargmax_human_gt(
    *,
    of_tr: Sequence[PoseSample],
    of_te: Sequence[PoseSample],
    of_te_gt: PoseDataset,
    of_areas: Dict[int, List[float]],
    work_dir: Path,
    train_device: str,
) -> Dict[str, Any]:
    """Validate local-window vs. global soft-argmax on human-annotated DLC-Openfield."""
    print(
        "\n=== Experiment 1: Human-GT Soft-Argmax Decoding Ablation (DLC-Openfield) ===",
        flush=True,
    )
    openfield_schema = PoseSchema(
        version="1.0",
        keypoints=list(sa_mod.OPENFIELD_KPS),
        edges=[
            ("nose", "left_ear"),
            ("nose", "right_ear"),
            ("left_ear", "tail_base"),
            ("right_ear", "tail_base"),
        ],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    rng = random.Random(42)
    of_tr_shuf = list(of_tr)
    rng.shuffle(of_tr_shuf)
    tr_proj = _project_samples_to_kps(
        of_tr_shuf[:100], TOPVIEW_MOUSE_27_KEYPOINTS, sa_mod.OPENFIELD_KPS
    )
    va_proj = _project_samples_to_kps(
        of_tr_shuf[100:132], TOPVIEW_MOUSE_27_KEYPOINTS, sa_mod.OPENFIELD_KPS
    )
    te_proj = _project_samples_to_kps(
        of_te, TOPVIEW_MOUSE_27_KEYPOINTS, sa_mod.OPENFIELD_KPS
    )

    aug = PoseAugmentConfig(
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
    ckpt, onnx_p, summ = sa_mod.run_cached_training(
        work_dir / "openfield_single_shufflenet_n100",
        train_samples=tr_proj,
        val_samples=va_proj,
        schema=openfield_schema,
        config=FastPoseTrainConfig(
            variant="small",
            backbone="shufflenet_v2",
            pretrained=True,
            mode="single",
            input_size=(192, 256),
            kp_stride=4,
            epochs=30,
            batch_size=16,
            lr=2.5e-3,
            backbone_lr_mult=0.40,
            warmup_epochs=2,
            device=train_device,
            seed=42,
            augment=aug,
            auto_orient_augment=False,
            val_interval=6,
        ),
        label="Single-Animal FastPose-v2.1-shufflenet on Human DLC-Openfield (N=100)",
    )

    # Run a single forward pass on all 54 official human-annotated DLC-Openfield test frames.
    pred = FastPosePredictor(
        onnx_p if onnx_p.is_file() else ckpt,
        backend="onnx" if onnx_p.is_file() else "torch",
        device="cpu",
        ort_provider="cpu",
        score_threshold=0.10,
    )
    input_hw = tuple(pred.input_size)
    xs: List[np.ndarray] = []
    metas: List[Tuple[float, float, float]] = []
    img_whs: List[Tuple[int, int]] = []
    for s in te_proj:
        bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_whs.append((int(rgb.shape[1]), int(rgb.shape[0])))
        lb, _, meta = letterbox_image_and_keypoints(
            rgb, np.zeros((0, 0, 3), dtype=np.float32), input_hw
        )
        xs.append(normalize_rgb_to_chw(lb))
        metas.append(meta)
    x_batch = np.stack(xs, axis=0)
    raw_outputs = pred._forward_numpy_batch(np.ascontiguousarray(x_batch))

    decoders: Dict[str, Any] = {}
    per_frame_errs: Dict[str, Dict[str, float]] = {}
    for dec_mode in (
        "global_soft_argmax_v1_blend",
        "global_soft_argmax_2d_only",
        "global_soft_argmax_simcc_only",
        "hard_argmax",
        "local_window_soft_argmax_v21",
    ):
        pred_ds = _outputs_to_pose_dataset(
            raw_outputs,
            metas,
            img_whs,
            te_proj,
            sa_mod.OPENFIELD_KPS,
            input_hw,
            mode=dec_mode,
            score_threshold=0.10,
        )
        ev = sa_mod.evaluate_panoptic_subset(
            of_te_gt,
            pred_ds,
            eval_keypoints=sa_mod.OPENFIELD_KPS,
            symmetry_pairs=(("left_ear", "right_ear"),),
            bbox_areas_by_frame=of_areas,
        )
        per_frame_errs[dec_mode] = dict(ev.get("per_frame_err", {}))
        decoders[dec_mode] = sa_mod.strip_per_frame_for_summary(ev)
        print(
            f"  [{dec_mode:30s}] mAP(0.10)={ev['bbox_oks_map_010']:.3f} "
            f"AP50(0.10)={ev['bbox_oks_ap50_010']:.3f} | "
            f"mAP(0.05)={ev['oks_map_005']:.3f} | "
            f"RMSE={ev['rmse_px']:.2f} px | p50={ev['p50_px']:.2f} px",
            flush=True,
        )

    return {
        "dataset": "DLC-Openfield (openfield-Pranav-2018-08-20, 54 official human-annotated test frames, 4 keypoints)",
        "model": "FastPose-v2.1-shufflenet (0.50M, mode=single, N=100 train, 30 epochs, seed=42)",
        "num_parameters": int(summ["num_parameters"]),
        "train_seconds": round(float(summ["train_seconds"]), 2),
        "decoders": decoders,
        "local_vs_global_blend_stat": sa_mod.paired_bootstrap_ci(
            per_frame_errs["global_soft_argmax_v1_blend"],
            per_frame_errs["local_window_soft_argmax_v21"],
        ),
        "local_vs_global_2d_stat": sa_mod.paired_bootstrap_ci(
            per_frame_errs["global_soft_argmax_2d_only"],
            per_frame_errs["local_window_soft_argmax_v21"],
        ),
        "local_vs_hard_argmax_stat": sa_mod.paired_bootstrap_ci(
            per_frame_errs["hard_argmax"],
            per_frame_errs["local_window_soft_argmax_v21"],
        ),
    }


# ---------------------------------------------------------------------------
# Helpers for Experiment 2: 3-Seed Few-Shot Variance + 1% TriMouse (N=2)
# ---------------------------------------------------------------------------


def _agg_mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "values": [round(float(v), 4) for v in arr],
    }


def run_multiseed_fewshot(
    *,
    of_tr: Sequence[PoseSample],
    of_te: Sequence[PoseSample],
    of_te_gt: PoseDataset,
    of_areas: Dict[int, List[float]],
    tm_tr: Sequence[PoseSample],
    tm_te: Sequence[PoseSample],
    tm_te_gt: PoseDataset,
    tm_test_areas: Dict[int, List[float]],
    tm_tr_all_gt_by_id: Dict[int, PoseFrame],
    loo_te: Sequence[PoseSample],
    loo_te_gt: PoseDataset,
    iid_areas: Dict[int, List[float]],
    schema_27: PoseSchema,
    work_dir: Path,
    superanimal_dir: Path,
    hrnet_dir: Path,
    train_device: str,
    seeds: Sequence[int] = (42, 43, 44),
) -> Dict[str, Any]:
    """Run 3-seed few-shot variance on Openfield N=10, TriMouse N=7, and TriMouse N=2."""
    print(
        "\n=== Experiment 2: 3-Seed Few-Shot Variance & Exact 1% TriMouse (N=2) ===",
        flush=True,
    )
    sm_r18_ckpt = superanimal_dir / "supermouse_v23_r18" / "best.pt"
    assert sm_r18_ckpt.is_file(), f"Missing cached SuperMouse ckpt: {sm_r18_ckpt}"

    unann_23 = [
        k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(sa_mod.OPENFIELD_KPS)
    ]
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

    # Fixed leak-free TriMouse Eval45 and Val24 partitions matching benchmark_fastpose_superanimal.py
    rng_tm42 = random.Random(42)
    tm_tr_shuf42 = list(tm_tr)
    rng_tm42.shuffle(tm_tr_shuf42)
    tm_pool92 = list(tm_tr_shuf42[:92])
    tm_val24 = list(tm_tr_shuf42[92:116])
    tm_eval45_samples = list(tm_te) + list(tm_tr_shuf42[116:152])
    tm_eval45_gt = PoseDataset(
        frames=list(tm_te_gt.frames)
        + [tm_tr_all_gt_by_id[int(s.frame_index)] for s in tm_tr_shuf42[116:152]],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    tm_eval45_areas = sa_mod.make_bbox_area_lookup(tm_eval45_samples)

    out: Dict[str, Any] = {
        "seeds": [int(s) for s in seeds],
        "protocol_note": (
            "Each seed draws an independent random training subset and sets PyTorch/NumPy RNG "
            "seed, capturing both frame-sampling variance and optimization variance against fixed "
            "disjoint held-out test sets (Openfield Test54; TriMouse Eval45 & official Test9)."
        ),
        "openfield_n10": {},
        "trimouse_n7": {},
        "trimouse_n2_1pct": {},
    }

    # --- 2A: DLC-Openfield 1% (N=10) x 3 seeds ---
    for m_name, init_w, use_replay, lr_val, bb_mult in [
        ("imagenet_transfer", None, False, 2.0e-3, 0.25),
        ("supermouse_memory_replay", str(sm_r18_ckpt), True, 5.0e-4, 0.50),
    ]:
        seed_rows: List[Dict[str, Any]] = []
        for s in seeds:
            rng_s = random.Random(int(s))
            shuf = list(of_tr)
            rng_s.shuffle(shuf)
            sub_tr = shuf[:10]
            sub_va = shuf[10:42]
            run_dir = (
                superanimal_dir / f"fewshot_openfield_n10_{m_name}"
                if int(s) == 42
                else work_dir / f"fewshot_openfield_n10_s{s}_{m_name}"
            )
            _, onnx_f, summ_f = sa_mod.run_cached_training(
                run_dir,
                train_samples=sub_tr,
                val_samples=sub_va,
                schema=schema_27,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=(init_w is None),
                    mode="multi",
                    input_size=(192, 256),
                    kp_stride=4,
                    epochs=30,
                    batch_size=5,
                    lr=lr_val,
                    backbone_lr_mult=bb_mult,
                    warmup_epochs=2,
                    device=train_device,
                    seed=int(s),
                    augment=of_aug,
                    auto_orient_augment=False,
                    init_weights=init_w,
                    init_mode="finetune",
                    memory_replay=use_replay,
                    replay_threshold=0.55,
                    center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                    val_interval=6,
                ),
                label=f"OpenField N=10 s={s} {m_name}",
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
            ev_of = sa_mod.evaluate_panoptic_subset(
                of_te_gt,
                pds_of,
                eval_keypoints=sa_mod.OPENFIELD_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=of_areas,
            )
            drop_23 = compute_keypoint_drop_rate(
                pds_of, score_threshold=0.10, keypoints=unann_23
            )
            pds_iid, _ = pred_f.predict_samples(loo_te, batch_size=8)
            ev_iid = sa_mod.evaluate_panoptic_subset(
                loo_te_gt,
                pds_iid,
                eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
                bbox_areas_by_frame=iid_areas,
            )
            seed_rows.append(
                {
                    "seed": int(s),
                    "train_seconds": round(float(summ_f["train_seconds"]), 2),
                    "openfield_map_010": round(float(ev_of["bbox_oks_map_010"]), 4),
                    "openfield_rmse_px": round(float(ev_of["rmse_px"]), 2),
                    "openfield_p50_px": round(float(ev_of["p50_px"]), 2),
                    "unann23_drop": round(
                        float(drop_23["mean_dropped_per_instance"]), 3
                    ),
                    "iid_27kp_map_010": round(float(ev_iid["bbox_oks_map_010"]), 4),
                }
            )
            print(
                f"  [OF N=10 s={s} {m_name:24s}] mAP={ev_of['bbox_oks_map_010']:.3f} "
                f"RMSE={ev_of['rmse_px']:.2f} drop23={drop_23['mean_dropped_per_instance']:.2f} "
                f"IID={ev_iid['bbox_oks_map_010']:.3f}",
                flush=True,
            )
        out["openfield_n10"][m_name] = {
            "per_seed": seed_rows,
            "openfield_map_010": _agg_mean_std(
                [r["openfield_map_010"] for r in seed_rows]
            ),
            "openfield_rmse_px": _agg_mean_std(
                [r["openfield_rmse_px"] for r in seed_rows]
            ),
            "openfield_p50_px": _agg_mean_std(
                [r["openfield_p50_px"] for r in seed_rows]
            ),
            "unann23_drop": _agg_mean_std([r["unann23_drop"] for r in seed_rows]),
            "iid_27kp_map_010": _agg_mean_std(
                [r["iid_27kp_map_010"] for r in seed_rows]
            ),
        }

    # --- 2B: TriMouse 5% (N=7) & 1.3% (N=2) x 3 seeds ---
    for n_shot, out_key in ((7, "trimouse_n7"), (2, "trimouse_n2_1pct")):
        for m_name, init_w, use_replay, lr_val, bb_mult in [
            ("imagenet_transfer", None, False, 2.0e-3, 0.25),
            ("supermouse_memory_replay", str(sm_r18_ckpt), True, 5.0e-4, 0.50),
        ]:
            seed_rows = []
            for s in seeds:
                if int(s) == 42:
                    sub_tr = tm_pool92[:n_shot]
                else:
                    rng_s = random.Random(int(s))
                    sub_tr = rng_s.sample(tm_pool92, n_shot)
                run_dir = (
                    superanimal_dir / f"fewshot_trimouse_n{n_shot}_{m_name}"
                    if (int(s) == 42 and n_shot == 7)
                    else work_dir / f"fewshot_trimouse_n{n_shot}_s{s}_{m_name}"
                )
                _, onnx_f, summ_f = sa_mod.run_cached_training(
                    run_dir,
                    train_samples=sub_tr,
                    val_samples=tm_val24,
                    schema=schema_27,
                    config=FastPoseTrainConfig(
                        variant="small",
                        backbone="resnet18",
                        pretrained=(init_w is None),
                        mode="multi",
                        input_size=(192, 256),
                        kp_stride=4,
                        epochs=35,
                        batch_size=min(12, max(2, n_shot)),
                        lr=lr_val,
                        backbone_lr_mult=bb_mult,
                        warmup_epochs=2,
                        device=train_device,
                        seed=int(s),
                        augment=of_aug,
                        auto_orient_augment=False,
                        init_weights=init_w,
                        init_mode="finetune",
                        memory_replay=use_replay,
                        replay_threshold=0.55,
                        center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                        val_interval=7,
                    ),
                    label=f"TriMouse N={n_shot} s={s} {m_name}",
                )
                pred_f = FastPosePredictor(
                    onnx_f,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    center_threshold=0.25,
                    kp_threshold=0.10,
                )
                pds_e45, _ = pred_f.predict_samples(tm_eval45_samples, batch_size=8)
                ev_e45 = sa_mod.evaluate_panoptic_subset(
                    tm_eval45_gt,
                    pds_e45,
                    eval_keypoints=sa_mod.TRIMOUSE_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=tm_eval45_areas,
                )
                pds_t9, _ = pred_f.predict_samples(tm_te, batch_size=8)
                ev_t9 = sa_mod.evaluate_panoptic_subset(
                    tm_te_gt,
                    pds_t9,
                    eval_keypoints=sa_mod.TRIMOUSE_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=tm_test_areas,
                )
                seed_rows.append(
                    {
                        "seed": int(s),
                        "train_seconds": round(float(summ_f["train_seconds"]), 2),
                        "eval45_map_010": round(float(ev_e45["bbox_oks_map_010"]), 4),
                        "eval45_rmse_px": round(float(ev_e45["rmse_px"]), 2),
                        "eval45_p50_px": round(float(ev_e45["p50_px"]), 2),
                        "test9_map_010": round(float(ev_t9["bbox_oks_map_010"]), 4),
                        "test9_rmse_px": round(float(ev_t9["rmse_px"]), 2),
                    }
                )
                print(
                    f"  [Tri N={n_shot} s={s} {m_name:24s}] "
                    f"Eval45 mAP={ev_e45['bbox_oks_map_010']:.3f} RMSE={ev_e45['rmse_px']:.2f} | "
                    f"Test9 mAP={ev_t9['bbox_oks_map_010']:.3f}",
                    flush=True,
                )
            out[out_key][m_name] = {
                "per_seed": seed_rows,
                "eval45_map_010": _agg_mean_std(
                    [r["eval45_map_010"] for r in seed_rows]
                ),
                "eval45_rmse_px": _agg_mean_std(
                    [r["eval45_rmse_px"] for r in seed_rows]
                ),
                "eval45_p50_px": _agg_mean_std([r["eval45_p50_px"] for r in seed_rows]),
                "test9_map_010": _agg_mean_std([r["test9_map_010"] for r in seed_rows]),
            }

    # --- 2C: HRNet-W32 Hungarian-Aligned Replay on exact 1.3% TriMouse (N=2, 6 mice) x 3 seeds ---
    hr32_ckpt = hrnet_dir / "td_hrnet_w32" / "best.pt"
    hrnet_json = (
        REPO_ROOT / "paper" / "annolid_fastpose" / "hrnet_fastpose_v24_results.json"
    )
    if hr32_ckpt.is_file() and hrnet_json.is_file():
        hr_meta = json.loads(hrnet_json.read_text(encoding="utf-8"))
        tm_kmap = hr_meta["hrnet_w32_superanimal"]["zero_shot_hungarian_matched"][
            "trimouse_conversion_table"
        ]
        hr_rows: List[Dict[str, Any]] = []
        for s in seeds:
            sub_tr = (
                tm_pool92[:2]
                if int(s) == 42
                else random.Random(int(s)).sample(tm_pool92, 2)
            )
            run_dir = work_dir / f"hrnet_w32_trimouse_n2_s{s}_replay"
            ckpt_h = run_dir / "best.pt"
            summ_p = run_dir / "summary.json"
            if ckpt_h.is_file() and summ_p.is_file():
                summ_h = json.loads(summ_p.read_text(encoding="utf-8"))
            else:
                run_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.perf_counter()
                res_h = train_topdown_pose(
                    sub_tr,
                    tm_val24,
                    run_dir,
                    pose_schema=schema_27,
                    config=TopDownTrainConfig(
                        backbone="hrnet_w32",
                        pretrained=False,
                        input_size=(256, 256),
                        heatmap_stride=4,
                        heatmap_sigma=2.0,
                        epochs=30,
                        batch_size=6,
                        lr=5.0e-4,
                        backbone_lr_mult=0.5,
                        warmup_epochs=1,
                        scheduler="cosine",
                        ema_decay=0.95,
                        amp_dtype=None,
                        device=train_device,
                        seed=int(s),
                        init_weights=str(hr32_ckpt),
                        init_mode="finetune",
                        keypoint_map=tm_kmap,
                        memory_replay=True,
                        replay_threshold=0.55,
                        freeze_bn_stats=True,
                        balanced_group_sampling=False,
                        export_onnx=False,
                        save_last_checkpoint=False,
                        val_interval=10,
                    ),
                )
                summ_h = res_h.to_dict()
                summ_h["wall_seconds"] = round(time.perf_counter() - t0, 2)
                atomic_write_json(summ_p, summ_h)

            pred_h = TopDownPosePredictor(
                ckpt_h, backend="torch", device="cpu", flip_tta=True
            )
            p_e45, _ = pred_h.predict_samples_with_gt_bboxes(tm_eval45_samples)
            ev_e45 = sa_mod.evaluate_panoptic_subset(
                tm_eval45_gt,
                p_e45,
                eval_keypoints=sa_mod.TRIMOUSE_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=tm_eval45_areas,
            )
            p_t9, _ = pred_h.predict_samples_with_gt_bboxes(tm_te)
            ev_t9 = sa_mod.evaluate_panoptic_subset(
                tm_te_gt,
                p_t9,
                eval_keypoints=sa_mod.TRIMOUSE_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=tm_test_areas,
            )
            hr_rows.append(
                {
                    "seed": int(s),
                    "train_seconds": round(float(summ_h.get("train_seconds", 0.0)), 2),
                    "eval45_map_010": round(float(ev_e45["bbox_oks_map_010"]), 4),
                    "eval45_rmse_px": round(float(ev_e45["rmse_px"]), 2),
                    "eval45_p50_px": round(float(ev_e45["p50_px"]), 2),
                    "test9_map_010": round(float(ev_t9["bbox_oks_map_010"]), 4),
                    "test9_rmse_px": round(float(ev_t9["rmse_px"]), 2),
                }
            )
            print(
                f"  [HRNet-W32 Tri N=2 s={s} replay] "
                f"Eval45 mAP={ev_e45['bbox_oks_map_010']:.3f} RMSE={ev_e45['rmse_px']:.2f} | "
                f"Test9 mAP={ev_t9['bbox_oks_map_010']:.3f}",
                flush=True,
            )
        out["trimouse_n2_1pct"]["hrnet_w32_hungarian_replay"] = {
            "per_seed": hr_rows,
            "eval45_map_010": _agg_mean_std([r["eval45_map_010"] for r in hr_rows]),
            "eval45_rmse_px": _agg_mean_std([r["eval45_rmse_px"] for r in hr_rows]),
            "eval45_p50_px": _agg_mean_std([r["eval45_p50_px"] for r in hr_rows]),
            "test9_map_010": _agg_mean_std([r["test9_map_010"] for r in hr_rows]),
        }

    return out


# ---------------------------------------------------------------------------
# Helpers for Experiment 3: Identical-Coat C57 Huddle & Real Merged-Tracker Failure
# ---------------------------------------------------------------------------


def _load_sim_gt_pose_dataset(labelme_dir: Path) -> Tuple[PoseDataset, PoseSchema]:
    """Read GT multi-animal pose dataset from a two_mice_body_part_eval LabelMe folder."""
    files = sorted(labelme_dir.glob("*.json"))
    kps_ordered = [
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "spine_1",
        "spine_2",
        "tail_base",
        "left_forepaw",
        "right_forepaw",
        "left_hindpaw",
        "right_hindpaw",
        "tail_mid",
        "tail_tip",
    ]
    schema = PoseSchema(
        version="1.0",
        keypoints=kps_ordered,
        symmetry_pairs=[
            ("left_ear", "right_ear"),
            ("left_forepaw", "right_forepaw"),
            ("left_hindpaw", "right_hindpaw"),
        ],
    )
    frames: List[PoseFrame] = []
    for fidx, jf in enumerate(files):
        raw = json.loads(jf.read_text(encoding="utf-8"))
        by_inst: Dict[str, Dict[str, PosePoint]] = {}
        for sh in raw.get("shapes", []):
            if sh.get("shape_type") != "point":
                continue
            pts = sh.get("points") or []
            if not pts:
                continue
            inst_id = str(sh.get("instance_label") or f"mouse_{sh.get('group_id', 1)}")
            kp_name = str(sh.get("label") or "")
            if kp_name not in kps_ordered:
                continue
            by_inst.setdefault(inst_id, {})[kp_name] = PosePoint(
                x=float(pts[0][0]),
                y=float(pts[0][1]),
                score=1.0,
                visibility=int(KeypointVisibility.VISIBLE),
            )
        instances = [
            PoseInstance(instance_name=iid, score=1.0, keypoints=kdict)
            for iid, kdict in sorted(by_inst.items())
        ]
        frames.append(
            PoseFrame(
                frame_index=fidx,
                image_path=str(raw.get("imagePath") or jf.with_suffix(".png").name),
                image_width=int(raw.get("imageWidth") or 640),
                image_height=int(raw.get("imageHeight") or 480),
                instances=instances,
            )
        )
    return (
        PoseDataset(
            frames=frames,
            keypoints=kps_ordered,
            symmetry_pairs=list(schema.symmetry_pairs),
            multi_animal=True,
        ),
        schema,
    )


def _write_clean_mask_only_labelme(
    src_dir: Path, dst_dir: Path, *, swap_from_frame: Optional[int] = None
) -> None:
    """Copy whole-animal polygon masks only (optionally injecting an identical-coat swap)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fidx, jf in enumerate(sorted(src_dir.glob("*.json"))):
        raw = json.loads(jf.read_text(encoding="utf-8"))
        shapes = []
        for sh in raw.get("shapes", []):
            if sh.get("shape_type") == "polygon" and sh.get("label") in (
                "mouse_1",
                "mouse_2",
            ):
                s_copy = copy.deepcopy(sh)
                if swap_from_frame is not None and fidx >= swap_from_frame:
                    s_copy["label"] = (
                        "mouse_2" if sh["label"] == "mouse_1" else "mouse_1"
                    )
                    s_copy["group_id"] = 2 if s_copy["label"] == "mouse_2" else 1
                shapes.append(s_copy)
        out = {
            "version": raw.get("version", "5.0.1"),
            "flags": {},
            "shapes": shapes,
            "imagePath": raw.get("imagePath", jf.with_suffix(".png").name),
            "imageData": None,
            "imageHeight": int(raw.get("imageHeight", 480)),
            "imageWidth": int(raw.get("imageWidth", 640)),
        }
        atomic_write_json(dst_dir / jf.name, out)


def _eval_mot_multi_animal(
    pred_ds: PoseDataset, gt_ds: PoseDataset, animals: Sequence[str]
) -> Dict[str, Any]:
    """Compute global 1-to-1 MOT IDF1, CLEAR-MOT IDSW, and global ID-consistent RMSE."""
    from collections import Counter

    from annolid.utils.assignment import solve_linear_assignment

    animals_tup = tuple(animals)
    gt_by_f = {int(f.frame_index): f for f in gt_ds.frames}
    pr_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    frames = sorted(gt_by_f.keys())

    def _centroid(inst: PoseInstance) -> Optional[Tuple[float, float]]:
        xs = [pt.x for pt in inst.keypoints.values() if pt.is_valid]
        ys = [pt.y for pt in inst.keypoints.values() if pt.is_valid]
        return (float(np.mean(xs)), float(np.mean(ys))) if xs else None

    cooccur: Dict[str, Counter[str]] = {a: Counter() for a in animals_tup}
    prev_tid: Dict[str, Optional[str]] = {a: None for a in animals_tup}
    idsw = 0
    total_gt = 0
    total_pred = 0

    for fi in frames:
        g_insts = {
            inst.instance_name: inst
            for inst in gt_by_f[fi].instances
            if inst.instance_name in animals_tup
        }
        p_insts = [
            inst
            for inst in (pr_by_f[fi].instances if fi in pr_by_f else [])
            if _centroid(inst) is not None
        ]
        total_gt += len(g_insts)
        total_pred += len(p_insts)
        g_names = [a for a in animals_tup if a in g_insts]
        if not g_names or not p_insts:
            continue
        cost = np.zeros((len(g_names), len(p_insts)), dtype=np.float64)
        for gi, gn in enumerate(g_names):
            gc = _centroid(g_insts[gn])
            assert gc is not None
            for pi, pinst in enumerate(p_insts):
                pc = _centroid(pinst)
                assert pc is not None
                cost[gi, pi] = math.hypot(gc[0] - pc[0], gc[1] - pc[1])
        pairs = solve_linear_assignment(cost.tolist())
        for gi, pi in pairs:
            if cost[gi, pi] > 150.0:
                continue
            gn = g_names[gi]
            tid = str(p_insts[pi].instance_name)
            cooccur[gn][tid] += 1
            if prev_tid[gn] is not None and prev_tid[gn] != tid:
                idsw += 1
            prev_tid[gn] = tid

    all_tids = sorted({t for a in animals_tup for t in cooccur[a].keys()})
    g2t: Dict[str, str] = {}
    idtp = 0
    if all_tids:
        score_mat = np.zeros((len(animals_tup), len(all_tids)), dtype=np.float64)
        for gi, a in enumerate(animals_tup):
            for ti, tid in enumerate(all_tids):
                score_mat[gi, ti] = float(cooccur[a][tid])
        g_pairs = solve_linear_assignment((-score_mat).tolist())
        for gi, ti in g_pairs:
            if score_mat[gi, ti] > 0:
                g2t[animals_tup[gi]] = all_tids[ti]
                idtp += int(score_mat[gi, ti])
    idf1 = (
        (2.0 * idtp / float(total_gt + total_pred)) * 100.0
        if (total_gt + total_pred) > 0
        else 0.0
    )

    sq_errs: List[float] = []
    for fi in frames:
        g_insts = {
            inst.instance_name: inst
            for inst in gt_by_f[fi].instances
            if inst.instance_name in animals_tup
        }
        p_by_tid = {
            str(inst.instance_name): inst
            for inst in (pr_by_f[fi].instances if fi in pr_by_f else [])
        }
        for a, tid in g2t.items():
            gi_obj = g_insts.get(a)
            pi_obj = p_by_tid.get(tid)
            if gi_obj is None or pi_obj is None:
                continue
            for kn, gpt in gi_obj.keypoints.items():
                ppt = pi_obj.keypoints.get(kn)
                if ppt is not None and gpt.is_valid and ppt.is_valid:
                    sq_errs.append((ppt.x - gpt.x) ** 2 + (ppt.y - gpt.y) ** 2)

    rmse = float(np.sqrt(np.mean(sq_errs))) if sq_errs else float("nan")
    return {
        "idf1_pct": round(idf1, 2),
        "clear_mot_idsw": int(idsw),
        "global_id_rmse_px": round(rmse, 2) if math.isfinite(rmse) else None,
        "global_id_mapping": g2t,
    }


def _eval_mot_two_mouse(pred_ds: PoseDataset, gt_ds: PoseDataset) -> Dict[str, Any]:
    return _eval_mot_multi_animal(pred_ds, gt_ds, ("mouse_1", "mouse_2"))


def run_identical_coat_and_merger_audit(work_dir: Path) -> Dict[str, Any]:
    """Evaluate identical-coat C57BL/6 huddling and real merged-tracker RLE failure."""
    print(
        "\n=== Experiment 3: Identical-Coat C57BL/6 Huddle & Real Tracker-Merger Audit ===",
        flush=True,
    )
    eval_root = REPO_ROOT / "output" / "two_mice_body_part_eval"
    c57_lme = eval_root / "same_strain_c57_huddle" / "ground_truth" / "labelme"
    hud_lme = eval_root / "social_huddle" / "ground_truth" / "labelme"
    merger_csv = eval_root / "social_huddle" / "merged_tracker_failure_run_tracking.csv"

    assert c57_lme.is_dir(), f"Missing {c57_lme}"
    assert hud_lme.is_dir(), f"Missing {hud_lme}"
    assert merger_csv.is_file(), f"Missing {merger_csv}"

    gt_c57, schema_c57 = _load_sim_gt_pose_dataset(c57_lme)
    gt_hud, schema_hud = _load_sim_gt_pose_dataset(hud_lme)

    base = work_dir / "identical_coat_audit"
    base.mkdir(parents=True, exist_ok=True)

    # --- 3A: Identical-coat C57BL/6 huddle: swapped pose IDs + close-contact chimera ---
    c57_masks_clean = base / "c57_masks_clean"
    _write_clean_mask_only_labelme(c57_lme, c57_masks_clean, swap_from_frame=None)

    pert_c57 = copy.deepcopy(gt_c57)
    for fr in pert_c57.frames:
        if fr.frame_index >= 3:
            for inst in fr.instances:
                inst.instance_name = (
                    "mouse_2" if inst.instance_name == "mouse_1" else "mouse_1"
                )
        if fr.frame_index in (5, 6) and len(fr.instances) == 2:
            m_a, m_b = fr.instances[0], fr.instances[1]
            for kp in ("nose", "left_ear", "right_ear"):
                if kp in m_a.keypoints and kp in m_b.keypoints:
                    m_a.keypoints[kp], m_b.keypoints[kp] = (
                        m_b.keypoints[kp],
                        m_a.keypoints[kp],
                    )
    c57_pose_pert_dir = base / "c57_pose_perturbed"
    write_pose_to_labelme_dir(
        pert_c57,
        c57_pose_pert_dir,
        overwrite=True,
        prefix_labels_with_instance=True,
        pose_schema_override=schema_c57,
    )
    m_before = _eval_mot_two_mouse(pert_c57, gt_c57)

    c57_fixed_dir = base / "c57_pose_fixed_rescued"
    res_c57 = correct_pose_ids_with_cutie_masks(
        c57_masks_clean,
        pose_source=c57_pose_pert_dir,
        pose_schema=schema_c57,
        output_path=c57_fixed_dir,
        config=CutiePoseIDConfig(
            auto_rescue_chimeras=True,
            keypoint_naming_style="prefixed",
            check_cutie_mask_health=True,
        ),
        apply_changes=True,
    )
    ds_c57_fixed = read_pose_dataset(c57_fixed_dir, pose_schema=schema_c57)
    m_after = _eval_mot_two_mouse(ds_c57_fixed, gt_c57)
    print(
        f"  [C57 Identical-Coat Huddle: Swap + Chimera] "
        f"IDF1: {m_before['idf1_pct']:.1f}% -> {m_after['idf1_pct']:.1f}% | "
        f"RMSE: {m_before['global_id_rmse_px']:.2f} -> {m_after['global_id_rmse_px']:.2f} px | "
        f"Rescued kps={res_c57.chimera_keypoints_rescued} | Auto={res_c57.auto_handled_pct:.1f}%",
        flush=True,
    )

    # --- 3B: Identical-coat C57BL/6 huddle with mid-huddle mask swap (f=5) ---
    c57_masks_swapped = base / "c57_masks_swapped_f5"
    _write_clean_mask_only_labelme(c57_lme, c57_masks_swapped, swap_from_frame=5)
    c57_pose_gt_dir = base / "c57_pose_gt"
    write_pose_to_labelme_dir(
        gt_c57,
        c57_pose_gt_dir,
        overwrite=True,
        prefix_labels_with_instance=True,
        pose_schema_override=schema_c57,
    )
    c57_swap_auto_dir = base / "c57_swap_auto"
    res_c57_swap = correct_pose_ids_with_cutie_masks(
        c57_masks_swapped,
        pose_source=c57_pose_gt_dir,
        pose_schema=schema_c57,
        output_path=c57_swap_auto_dir,
        config=CutiePoseIDConfig(
            keypoint_naming_style="prefixed",
            check_cutie_mask_health=True,
        ),
        apply_changes=True,
    )
    ds_swap_auto = read_pose_dataset(c57_swap_auto_dir, pose_schema=schema_c57)
    m_swap_auto = _eval_mot_two_mouse(ds_swap_auto, gt_c57)
    swap_spans = [
        sp
        for sp in res_c57_swap.needs_review_spans
        if "cutie_mask_swap_suspect" in sp.issue_codes
    ]
    m_swap_fixed = None
    if swap_spans:
        sp0 = swap_spans[0]
        c57_swap_fixed_dir = base / "c57_swap_1click"
        dec = AuditDecision(
            span_id=sp0.span_id,
            frame_start=sp0.frame_start,
            frame_end=sp0.frame_end,
            action="swap",
            swap_pair=("mouse_1", "mouse_2"),
            propagate_forward=True,
        )
        correct_pose_ids_with_cutie_masks(
            c57_masks_swapped,
            pose_source=c57_pose_gt_dir,
            pose_schema=schema_c57,
            output_path=c57_swap_fixed_dir,
            decisions=[dec],
            config=CutiePoseIDConfig(
                keypoint_naming_style="prefixed",
                check_cutie_mask_health=True,
            ),
            apply_changes=True,
        )
        ds_swap_fixed = read_pose_dataset(c57_swap_fixed_dir, pose_schema=schema_c57)
        m_swap_fixed = _eval_mot_two_mouse(ds_swap_fixed, gt_c57)
    print(
        f"  [C57 Identical-Coat Mask Swap @ f=5] detected={bool(swap_spans)} "
        f"key_frame={swap_spans[0].key_frame if swap_spans else None} | "
        f"IDF1: {m_swap_auto['idf1_pct']:.1f}% -> "
        f"{m_swap_fixed['idf1_pct'] if m_swap_fixed else 'N/A'}%",
        flush=True,
    )

    # --- 3C: Real recorded merged_tracker_failure_run_tracking.csv on social_huddle ---
    hud_pose_gt_dir = base / "social_huddle_pose_gt"
    write_pose_to_labelme_dir(
        gt_hud,
        hud_pose_gt_dir,
        overwrite=True,
        prefix_labels_with_instance=True,
        pose_schema_override=schema_hud,
    )
    hud_merger_out = base / "social_huddle_merger_audit"
    res_merger = correct_pose_ids_with_cutie_masks(
        merger_csv,
        pose_source=hud_pose_gt_dir,
        pose_schema=schema_hud,
        output_path=hud_merger_out,
        config=CutiePoseIDConfig(
            keypoint_naming_style="prefixed",
            check_cutie_mask_health=True,
        ),
        apply_changes=True,
    )
    ds_merger = read_pose_dataset(hud_merger_out, pose_schema=schema_hud)
    m_merger = _eval_mot_two_mouse(ds_merger, gt_hud)
    print(
        f"  [Social Huddle Real Merged-Tracker CSV] "
        f"IDF1={m_merger['idf1_pct']:.1f}% IDSW={m_merger['clear_mot_idsw']} "
        f"needs_review_frames={res_merger.needs_review_frames}/{res_merger.frames_aligned} "
        f"spans={res_merger.audit_decisions_needed} issues={dict(res_merger.issue_counts)}",
        flush=True,
    )

    return {
        "c57_identical_coat_swap_and_chimera": {
            "scenario": "same_strain_c57_huddle (10 frames, two identical black C57BL/6 mice, 13 keypoints, zero coat-albedo contrast)",
            "perturbation": "Permanent pose ID swap from frame 3 onward + 3-keypoint mutual head/ear chimera injected on frames 5-6",
            "before": {
                "idf1_pct": m_before["idf1_pct"],
                "clear_mot_idsw": m_before["clear_mot_idsw"],
                "global_id_rmse_px": m_before["global_id_rmse_px"],
            },
            "after_cutie_and_chimera_rescue": {
                "idf1_pct": m_after["idf1_pct"],
                "clear_mot_idsw": m_after["clear_mot_idsw"],
                "global_id_rmse_px": m_after["global_id_rmse_px"],
                "chimera_keypoints_rescued": int(res_c57.chimera_keypoints_rescued),
                "auto_handled_pct": round(float(res_c57.auto_handled_pct), 2),
                "audit_decisions_needed": int(res_c57.audit_decisions_needed),
                "issue_counts": dict(res_c57.issue_counts),
            },
        },
        "c57_identical_coat_mask_swap_recovery": {
            "injected_mask_swap_frame": 5,
            "swap_suspect_detected": bool(swap_spans),
            "detected_key_frame": int(swap_spans[0].key_frame) if swap_spans else None,
            "audit_decisions_needed": int(res_c57_swap.audit_decisions_needed),
            "before_human_click": {
                "idf1_pct": m_swap_auto["idf1_pct"],
                "clear_mot_idsw": m_swap_auto["clear_mot_idsw"],
                "global_id_rmse_px": m_swap_auto["global_id_rmse_px"],
            },
            "after_one_click_swap_forward": (
                {
                    "idf1_pct": m_swap_fixed["idf1_pct"],
                    "clear_mot_idsw": m_swap_fixed["clear_mot_idsw"],
                    "global_id_rmse_px": m_swap_fixed["global_id_rmse_px"],
                }
                if m_swap_fixed is not None
                else None
            ),
        },
        "social_huddle_real_merged_tracker_csv": {
            "mask_source": "social_huddle/merged_tracker_failure_run_tracking.csv (14 frames, COCO RLE)",
            "total_frames": int(res_merger.frames_aligned),
            "auto_handled_pct": round(float(res_merger.auto_handled_pct), 2),
            "needs_review_frames": int(res_merger.needs_review_frames),
            "audit_decisions_needed": int(res_merger.audit_decisions_needed),
            "issue_counts": dict(res_merger.issue_counts),
            "idf1_pct": m_merger["idf1_pct"],
            "clear_mot_idsw": m_merger["clear_mot_idsw"],
            "global_id_rmse_px": m_merger["global_id_rmse_px"],
        },
    }


def run_identical_fish_cutie_benchmark(work_dir: Path) -> Dict[str, Any]:
    """Evaluate 5-animal visually identical real zebrafish Cutie tracking & 3+-animal conflict scoping."""
    print(
        "\n=== Experiment 4: 5 Visually Identical Real Zebrafish (164 Frames, 820 Instances) ===",
        flush=True,
    )
    fish_root = (
        REPO_ROOT / "output" / "videos" / "bidirectional_cutie_fish_tutorial" / "work"
    )
    clean_masks_dir = fish_root / "bidir_real" / "forward"
    swap_masks_dir = fish_root / "bidir_swap_demo" / "forward"
    assert clean_masks_dir.is_dir(), f"Missing {clean_masks_dir}"
    assert swap_masks_dir.is_dir(), f"Missing {swap_masks_dir}"

    fish_ids = ("fish_0", "fish_1", "fish_2", "fish_3", "fish_4")
    fish_kps = ("head", "midbody", "tail")
    fish_schema = PoseSchema(
        version="1.0",
        keypoints=list(fish_kps),
        edges=[("head", "midbody"), ("midbody", "tail")],
    )

    gt_frames: List[PoseFrame] = []
    for fidx, jf in enumerate(sorted(clean_masks_dir.glob("*.json"))):
        raw = json.loads(jf.read_text(encoding="utf-8"))
        w = int(raw.get("imageWidth") or 1280)
        h = int(raw.get("imageHeight") or 720)
        insts: List[PoseInstance] = []
        for sh in raw.get("shapes", []):
            lbl = str(sh.get("label") or "")
            if lbl not in fish_ids or sh.get("shape_type") != "polygon":
                continue
            pts = np.asarray(sh.get("points") or [], dtype=np.float64)
            if len(pts) < 3:
                continue
            ctr = pts.mean(axis=0)
            centered = pts - ctr
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            axis = vh[0]
            if axis[0] < 0 or (abs(axis[0]) < 1e-6 and axis[1] < 0):
                axis = -axis
            proj = centered @ axis
            p_lo, p_hi = float(np.percentile(proj, 20)), float(np.percentile(proj, 80))
            head_xy = ctr + 0.65 * p_hi * axis
            tail_xy = ctr + 0.65 * p_lo * axis
            insts.append(
                PoseInstance(
                    instance_name=lbl,
                    score=1.0,
                    keypoints={
                        "head": PosePoint(
                            x=float(head_xy[0]), y=float(head_xy[1]), score=1.0
                        ),
                        "midbody": PosePoint(
                            x=float(ctr[0]), y=float(ctr[1]), score=1.0
                        ),
                        "tail": PosePoint(
                            x=float(tail_xy[0]), y=float(tail_xy[1]), score=1.0
                        ),
                    },
                )
            )
        gt_frames.append(
            PoseFrame(
                frame_index=fidx,
                image_path=str(raw.get("imagePath") or jf.with_suffix(".png").name),
                image_width=w,
                image_height=h,
                instances=sorted(insts, key=lambda x: x.instance_name),
            )
        )

    gt_ds = PoseDataset(frames=gt_frames, keypoints=list(fish_kps), multi_animal=True)

    base = work_dir / "identical_fish_5animal"
    base.mkdir(parents=True, exist_ok=True)

    # 4A: Randomly permuted anonymous pose IDs across all 164 frames -> Cutie lock
    rng = random.Random(42)
    scram_ds = copy.deepcopy(gt_ds)
    for fr in scram_ds.frames:
        anon_ids = [f"det_{i + 1}" for i in range(len(fr.instances))]
        rng.shuffle(anon_ids)
        for inst, aid in zip(fr.instances, anon_ids):
            inst.instance_name = aid

    scram_dir = base / "fish_poses_scrambled"
    write_pose_to_labelme_dir(
        scram_ds,
        scram_dir,
        overwrite=True,
        prefix_labels_with_instance=True,
        pose_schema_override=fish_schema,
    )
    m_scram_before = _eval_mot_multi_animal(scram_ds, gt_ds, fish_ids)
    fixed_clean_dir = base / "fish_poses_locked_clean"
    res_clean = correct_pose_ids_with_cutie_masks(
        clean_masks_dir,
        pose_source=scram_dir,
        pose_schema=fish_schema,
        output_path=fixed_clean_dir,
        config=CutiePoseIDConfig(keypoint_naming_style="prefixed"),
        apply_changes=True,
    )
    ds_clean_fixed = read_pose_dataset(fixed_clean_dir, pose_schema=fish_schema)
    m_scram_after = _eval_mot_multi_animal(ds_clean_fixed, gt_ds, fish_ids)
    print(
        f"  [5 Identical Fish: Clean Cutie Lock (164f, 820 inst)] "
        f"IDF1: {m_scram_before['idf1_pct']:.1f}% -> {m_scram_after['idf1_pct']:.1f}% | "
        f"IDSW: {m_scram_before['clear_mot_idsw']} -> {m_scram_after['clear_mot_idsw']} | "
        f"Auto={res_clean.auto_handled_pct:.1f}% | Issues={dict(res_clean.issue_counts)}",
        flush=True,
    )

    # 4B: Real 5-animal Cutie swap stream (fish_2 <-> fish_4 on f=45..64) + 3+-animal scoping
    gt_pose_dir = base / "fish_poses_gt"
    write_pose_to_labelme_dir(
        gt_ds,
        gt_pose_dir,
        overwrite=True,
        prefix_labels_with_instance=True,
        pose_schema_override=fish_schema,
    )
    swap_auto_dir = base / "fish_swap_auto"
    res_swap = correct_pose_ids_with_cutie_masks(
        swap_masks_dir,
        pose_source=gt_pose_dir,
        pose_schema=fish_schema,
        output_path=swap_auto_dir,
        config=CutiePoseIDConfig(keypoint_naming_style="prefixed"),
        apply_changes=True,
    )
    ds_swap_auto = read_pose_dataset(swap_auto_dir, pose_schema=fish_schema)
    m_swap_before = _eval_mot_multi_animal(ds_swap_auto, gt_ds, fish_ids)

    swap_spans = sorted(
        [
            sp
            for sp in res_swap.needs_review_spans
            if "cutie_mask_swap_suspect" in sp.issue_codes
        ],
        key=lambda sp: sp.frame_start,
    )
    scoped_masks = [list(sp.affected_mask_ids) for sp in swap_spans]
    detected_frames = [int(sp.key_frame) for sp in swap_spans]
    decisions = [
        AuditDecision(
            span_id=sp.span_id,
            frame_start=sp.frame_start,
            frame_end=sp.frame_end,
            action="swap",
            swap_pair=("fish_2", "fish_4"),
            propagate_forward=True,
            note=f"scoped_swap_forward_f{sp.key_frame}",
        )
        for sp in swap_spans
    ]
    swap_fixed_dir = base / "fish_swap_resolved"
    res_swap_fixed = correct_pose_ids_with_cutie_masks(
        swap_masks_dir,
        pose_source=gt_pose_dir,
        pose_schema=fish_schema,
        output_path=swap_fixed_dir,
        decisions=decisions,
        config=CutiePoseIDConfig(keypoint_naming_style="prefixed"),
        apply_changes=True,
    )
    ds_swap_fixed = read_pose_dataset(swap_fixed_dir, pose_schema=fish_schema)
    m_swap_after = _eval_mot_multi_animal(ds_swap_fixed, gt_ds, fish_ids)
    print(
        f"  [5 Identical Fish: Real Cutie Swap f=45..64] detected={detected_frames} "
        f"scoped={scoped_masks} | compression={res_swap.review_compression_ratio:.1f}x | "
        f"IDF1: {m_swap_before['idf1_pct']:.1f}% -> {m_swap_after['idf1_pct']:.1f}% | "
        f"IDSW: {m_swap_before['clear_mot_idsw']} -> {m_swap_after['clear_mot_idsw']} | "
        f"RMSE: {m_swap_before['global_id_rmse_px']:.2f} -> {m_swap_after['global_id_rmse_px']:.2f} px",
        flush=True,
    )

    return {
        "dataset": "Real 5-zebrafish Cutie VOS recording (164 frames, 820 instances, 5 visually identical fish_0..fish_4)",
        "unscrambling_clean_cutie": {
            "before": m_scram_before,
            "after": {
                **m_scram_after,
                "auto_handled_pct": round(float(res_clean.auto_handled_pct), 2),
                "audit_decisions_needed": int(res_clean.audit_decisions_needed),
                "issue_counts": dict(res_clean.issue_counts),
            },
        },
        "real_swap_and_conflict_scoping": {
            "swap_window": "frames 45-64 (fish_2 <-> fish_4); bystanders fish_0, fish_1, fish_3 untouched",
            "detected_key_frames": detected_frames,
            "scoped_affected_masks_per_span": scoped_masks,
            "audit_decisions_needed": int(res_swap.audit_decisions_needed),
            "review_compression_ratio": round(
                float(res_swap.review_compression_ratio), 1
            ),
            "before_human_clicks": m_swap_before,
            "after_scoped_swap_forward_clicks": {
                "human_clicks": len(decisions),
                "remaining_review_spans": int(res_swap_fixed.audit_decisions_needed),
                **m_swap_after,
            },
        },
    }


def run_mars_multiseed_fewshot(
    *,
    mars_root: Path,
    schema_27: PoseSchema,
    work_dir: Path,
    superanimal_dir: Path,
    train_device: str,
    seeds: Sequence[int] = (42, 43, 44),
) -> Dict[str, Any]:
    """Run 3-seed resampling variance on external multi-session Caltech MARS (N=10)."""
    print(
        "\n=== Experiment 5: 3-Seed Resampling Variance on External Caltech MARS (N=10, 400 Mice) ===",
        flush=True,
    )
    import benchmark_fastpose_mars as mars_mod

    sm_r18_ckpt = superanimal_dir / "supermouse_v23_r18" / "best.pt"
    assert sm_r18_ckpt.is_file(), f"Missing {sm_r18_ckpt}"

    mars_schema = mars_mod.make_mars_schema()
    mars_eval_samples, mars_eval_gt, mars_frame_meta = mars_mod.load_mars_eval_400(
        mars_root
    )
    eval_idx = {int(s.frame_index) for s in mars_eval_samples}
    pool = mars_mod.sample_leakfree_mars_pool(
        mars_root, n_total=448, eval_indices=eval_idx, guard_band=15, seed=42
    )
    mars_val_samples = pool[:48]
    mars_train_pool = pool[48:]
    mars_val_27, _ = sa_mod.project_samples_to_vocabulary(
        mars_val_samples, sa_mod.MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
    )
    mars_pool_27, _ = sa_mod.project_samples_to_vocabulary(
        mars_train_pool, sa_mod.MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
    )
    unann_20 = [
        k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(sa_mod.MARS_CANON_KPS)
    ]

    aug = PoseAugmentConfig(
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

    out: Dict[str, Any] = {
        "dataset": "Caltech MARS external mars_eval_400 (200 frames, 400 mice, 7 kp, strict sigma=0.05 & relaxed sigma=0.10)",
        "n_train": 10,
        "seeds": [int(s) for s in seeds],
    }

    for method_key in (
        "imagenet_v22_7kp",
        "supermouse_sliced_7kp",
        "supermouse_replay_27kp",
    ):
        seed_rows: List[Dict[str, Any]] = []
        for s in seeds:
            if int(s) == 42:
                idxs = list(range(10))
            else:
                idxs = random.Random(int(s)).sample(range(len(mars_train_pool)), 10)
            sub_7 = [mars_train_pool[i] for i in idxs]
            sub_27 = [mars_pool_27[i] for i in idxs]

            if method_key == "imagenet_v22_7kp":
                run_dir = (
                    superanimal_dir / "mars_transfer_n10_imagenet_v22"
                    if int(s) == 42
                    else work_dir / f"mars_n10_s{s}_imagenet_v22"
                )
                _, onnx_p, summ = sa_mod.run_cached_training(
                    run_dir,
                    train_samples=sub_7,
                    val_samples=mars_val_samples,
                    schema=mars_schema,
                    config=FastPoseTrainConfig(
                        variant="small",
                        backbone="resnet18",
                        pretrained=True,
                        mode="multi",
                        input_size=(192, 320),
                        kp_stride=4,
                        epochs=30,
                        batch_size=5,
                        lr=2.0e-3,
                        backbone_lr_mult=0.25,
                        warmup_epochs=2,
                        device=train_device,
                        seed=int(s),
                        augment=aug,
                        auto_orient_augment=False,
                        val_interval=6,
                    ),
                    label=f"MARS N=10 s={s} ImageNet-v2.2",
                )
                pred = FastPosePredictor(
                    onnx_p,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    center_threshold=0.35,
                    kp_threshold=0.15,
                )
                pds, _ = pred.predict_samples(mars_eval_samples, batch_size=8)
                ev = mars_mod.evaluate_mars_predictions(
                    mars_eval_gt, pds, mars_frame_meta, mars_schema, pcutoff=0.15
                )
                drop_val = None
            elif method_key == "supermouse_sliced_7kp":
                run_dir = (
                    superanimal_dir / "mars_transfer_n10_supermouse_sliced7kp"
                    if int(s) == 42
                    else work_dir / f"mars_n10_s{s}_supermouse_sliced7kp"
                )
                _, onnx_p, summ = sa_mod.run_cached_training(
                    run_dir,
                    train_samples=sub_7,
                    val_samples=mars_val_samples,
                    schema=mars_schema,
                    config=FastPoseTrainConfig(
                        variant="small",
                        backbone="resnet18",
                        pretrained=False,
                        mode="multi",
                        input_size=(192, 320),
                        kp_stride=4,
                        epochs=30,
                        batch_size=5,
                        lr=8.0e-4,
                        backbone_lr_mult=0.50,
                        warmup_epochs=2,
                        device=train_device,
                        seed=int(s),
                        augment=aug,
                        auto_orient_augment=False,
                        init_weights=str(sm_r18_ckpt),
                        init_mode="finetune",
                        val_interval=6,
                    ),
                    label=f"MARS N=10 s={s} SuperMouse-Sliced-7kp",
                )
                pred = FastPosePredictor(
                    onnx_p,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    center_threshold=0.35,
                    kp_threshold=0.15,
                )
                pds, _ = pred.predict_samples(mars_eval_samples, batch_size=8)
                ev = mars_mod.evaluate_mars_predictions(
                    mars_eval_gt, pds, mars_frame_meta, mars_schema, pcutoff=0.15
                )
                drop_val = None
            else:
                run_dir = (
                    superanimal_dir / "mars_transfer_n10_supermouse_replay27kp"
                    if int(s) == 42
                    else work_dir / f"mars_n10_s{s}_supermouse_replay27kp"
                )
                _, onnx_p, summ = sa_mod.run_cached_training(
                    run_dir,
                    train_samples=sub_27,
                    val_samples=mars_val_27,
                    schema=schema_27,
                    config=FastPoseTrainConfig(
                        variant="small",
                        backbone="resnet18",
                        pretrained=False,
                        mode="multi",
                        input_size=(192, 320),
                        kp_stride=4,
                        epochs=30,
                        batch_size=5,
                        lr=8.0e-4,
                        backbone_lr_mult=0.50,
                        warmup_epochs=2,
                        device=train_device,
                        seed=int(s),
                        augment=aug,
                        auto_orient_augment=False,
                        init_weights=str(sm_r18_ckpt),
                        init_mode="finetune",
                        memory_replay=True,
                        replay_threshold=0.55,
                        center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                        val_interval=6,
                    ),
                    label=f"MARS N=10 s={s} SuperMouse-Replay-27kp",
                )
                pred = FastPosePredictor(
                    onnx_p,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    center_threshold=0.30,
                    kp_threshold=0.12,
                )
                pds27, _ = pred.predict_samples(mars_eval_samples, batch_size=8)
                pds7 = sa_mod.project_pose_dataset_keypoints(
                    pds27,
                    sa_mod.MARS_CANON_KPS,
                    edges=sa_mod.MARS_CANON_EDGES,
                    symmetry_pairs=sa_mod.MARS_CANON_SYMS,
                )
                ev = mars_mod.evaluate_mars_predictions(
                    mars_eval_gt, pds7, mars_frame_meta, mars_schema, pcutoff=0.12
                )
                drop_val = round(
                    float(
                        compute_keypoint_drop_rate(
                            pds27, score_threshold=0.10, keypoints=unann_20
                        )["mean_dropped_per_instance"]
                    ),
                    3,
                )

            ov = ev["overall"]
            seed_rows.append(
                {
                    "seed": int(s),
                    "train_seconds": round(float(summ["train_seconds"]), 2),
                    "rmse_px": round(float(ov["rmse_px"]), 2),
                    "p50_px": round(float(ov["p50_px"]), 2),
                    "strict_map_005": round(float(ov["oks_map"]), 4),
                    "strict_ap50_005": round(float(ov["oks_ap50"]), 4),
                    "map_010": round(float(ov.get("oks_map_sigma10", 0.0)), 4),
                    "ap50_010": round(float(ov.get("oks_ap50_sigma10", 0.0)), 4),
                    "recall": round(float(ov["instance_recall"]), 4),
                    "swap_rate_pct": round(float(ov["swap_rate"]) * 100.0, 2),
                    "unann20_drop": drop_val,
                }
            )
            print(
                f"  [MARS N=10 s={s} {method_key:23s}] "
                f"RMSE={ov['rmse_px']:.2f} p50={ov['p50_px']:.2f} "
                f"AP50(0.05)={ov['oks_ap50']:.3f} mAP(0.05)={ov['oks_map']:.3f} "
                f"AP50(0.10)={ov.get('oks_ap50_sigma10', 0.0):.3f} "
                f"Swaps={ov['swap_rate'] * 100:.2f}%",
                flush=True,
            )

        out[method_key] = {
            "per_seed": seed_rows,
            "rmse_px": _agg_mean_std([r["rmse_px"] for r in seed_rows]),
            "p50_px": _agg_mean_std([r["p50_px"] for r in seed_rows]),
            "strict_map_005": _agg_mean_std([r["strict_map_005"] for r in seed_rows]),
            "strict_ap50_005": _agg_mean_std([r["strict_ap50_005"] for r in seed_rows]),
            "ap50_010": _agg_mean_std([r["ap50_010"] for r in seed_rows]),
            "swap_rate_pct": _agg_mean_std([r["swap_rate_pct"] for r in seed_rows]),
        }
        if any(r["unann20_drop"] is not None for r in seed_rows):
            out[method_key]["unann20_drop"] = _agg_mean_std(
                [
                    float(r["unann20_drop"])
                    for r in seed_rows
                    if r["unann20_drop"] is not None
                ]
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run peer-review hardening benchmarks for Annolid FastPose."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=(
            "softargmax",
            "fewshot",
            "identical_coat",
            "identical_fish",
            "mars_multiseed",
        ),
        default=None,
        help="Subset of experiments to run (default: run all).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--tvm-root",
        type=Path,
        default=REPO_ROOT / "output" / "superanimal_tvm5k" / "TopViewMouse5K_20240913",
    )
    parser.add_argument(
        "--mars-root",
        type=Path,
        default=REPO_ROOT / "output" / "caltech_mars_top",
    )
    parser.add_argument(
        "--superanimal-dir",
        type=Path,
        default=REPO_ROOT / "output" / "fastpose_superanimal_bench",
    )
    parser.add_argument(
        "--hrnet-dir",
        type=Path,
        default=REPO_ROOT / "output" / "fastpose_hrnet_v24_bench",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "output" / "fastpose_review_hardening",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT
        / "paper"
        / "annolid_fastpose"
        / "review_hardening_results.json",
    )
    args = parser.parse_args()

    run_set = set(
        args.only
        or (
            "softargmax",
            "fewshot",
            "identical_coat",
            "identical_fish",
            "mars_multiseed",
        )
    )
    if args.device == "auto":
        train_device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        train_device = str(args.device)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    if args.out_json.is_file():
        try:
            results = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    results["device"] = train_device

    if "softargmax" in run_set or "fewshot" in run_set or "mars_multiseed" in run_set:
        tr_json = args.tvm_root / "annotations" / "train.json"
        te_json = args.tvm_root / "annotations" / "test.json"
        im_dir = args.tvm_root / "images"
        _, schema_27, _ = load_panoptic_coco_samples(
            tr_json, im_dir, exclude_datasets=sa_mod.EXCLUDED_OOD
        )
        if "softargmax" in run_set or "fewshot" in run_set:
            loo_te, _, loo_te_gt = load_panoptic_coco_samples(
                te_json, im_dir, exclude_datasets=sa_mod.EXCLUDED_OOD
            )
            of_tr, _, _ = load_panoptic_coco_samples(
                tr_json, im_dir, include_datasets=[sa_mod.OOD_OPENFIELD]
            )
            of_te, _, of_te_gt = load_panoptic_coco_samples(
                te_json, im_dir, include_datasets=[sa_mod.OOD_OPENFIELD]
            )
            tm_tr, _, tm_tr_gt = load_panoptic_coco_samples(
                tr_json, im_dir, include_datasets=[sa_mod.OOD_TRIMOUSE]
            )
            tm_te, _, tm_te_gt = load_panoptic_coco_samples(
                te_json, im_dir, include_datasets=[sa_mod.OOD_TRIMOUSE]
            )
            iid_areas = sa_mod.make_bbox_area_lookup(loo_te)
            of_areas = sa_mod.make_bbox_area_lookup(of_te)
            tm_test_areas = sa_mod.make_bbox_area_lookup(tm_te)
            tm_tr_all_gt_by_id = {int(f.frame_index): f for f in tm_tr_gt.frames}

            if "softargmax" in run_set:
                results["softargmax_human_gt_openfield"] = run_softargmax_human_gt(
                    of_tr=of_tr,
                    of_te=of_te,
                    of_te_gt=of_te_gt,
                    of_areas=of_areas,
                    work_dir=args.work_dir,
                    train_device=train_device,
                )
                atomic_write_json(args.out_json, results)

            if "fewshot" in run_set:
                results["multiseed_fewshot"] = run_multiseed_fewshot(
                    of_tr=of_tr,
                    of_te=of_te,
                    of_te_gt=of_te_gt,
                    of_areas=of_areas,
                    tm_tr=tm_tr,
                    tm_te=tm_te,
                    tm_te_gt=tm_te_gt,
                    tm_test_areas=tm_test_areas,
                    tm_tr_all_gt_by_id=tm_tr_all_gt_by_id,
                    loo_te=loo_te,
                    loo_te_gt=loo_te_gt,
                    iid_areas=iid_areas,
                    schema_27=schema_27,
                    work_dir=args.work_dir,
                    superanimal_dir=args.superanimal_dir,
                    hrnet_dir=args.hrnet_dir,
                    train_device=train_device,
                )
                atomic_write_json(args.out_json, results)

        if "mars_multiseed" in run_set:
            results["mars_multiseed_n10"] = run_mars_multiseed_fewshot(
                mars_root=args.mars_root,
                schema_27=schema_27,
                work_dir=args.work_dir,
                superanimal_dir=args.superanimal_dir,
                train_device=train_device,
            )
            atomic_write_json(args.out_json, results)

    if "identical_coat" in run_set:
        results["identical_coat_and_merger_audit"] = (
            run_identical_coat_and_merger_audit(args.work_dir)
        )
        atomic_write_json(args.out_json, results)

    if "identical_fish" in run_set:
        results["identical_fish_5animal_cutie"] = run_identical_fish_cutie_benchmark(
            args.work_dir
        )
        atomic_write_json(args.out_json, results)

    print(f"\n[DONE] Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
