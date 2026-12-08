#!/usr/bin/env python3
"""Reproducible benchmark suite for the three FastPose post-v2.4 technical research milestones.

Evaluates and persists sanitized results (zero machine-local absolute paths) to
``paper/annolid_fastpose/research_milestones_results.json``:

1. **Milestone A — Mask-Free Appearance-Guided Pose Re-ID & Fisher SNR Gating**
   - Full-session 4,881-frame CalMS21 ``mouse083`` (FP32 and INT8 unlinked predictions)
     comparing Motion-Only vs. Mask-Free Appearance Re-ID (zero Cutie masks, zero seed frames).
   - Identical-appearance safety stress tests on ``same_strain_c57_huddle`` (two identical
     C57BL/6 mice) and real 5-zebrafish tank video (``output/fish.mp4``, 164 frames under
     uneven tank illumination), verifying Fisher between-vs-within SNR fallback.
2. **Milestone B — Coat-Contrast Adaptive Preprocessing (CLAHE-Blend) & Curled-Posture Aug**
   - Controlled 2x2 factorial adaptation on external Caltech MARS ``mars_eval_400``
     (200 frames / 400 mice; 200 black C57BL/6 vs. 200 white BALB/c across 4 regimes)
     with matched 10-epoch control arm ``B0`` and paired Wilcoxon signed-rank tests.
3. **Milestone C — Fast A8W8 INT8 Quantization Rescue for MobileNetV3-Small**
   - Head-to-head comparison of FP32, static PTQ MinMax/Percentile A8W8, PTQ A16W8,
     zero-epoch Analytical Cross-Layer Equalization (CLE), and CLE + STE QAT A8W8
     on external Caltech MARS ``mars_eval_400`` with fused activation diagnostics and
     clean back-to-back 5-repeat pure-CPU throughput measurements.
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np
from scipy.stats import wilcoxon
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import benchmark_calms21_cutie_pose_id as cb  # noqa: E402
import benchmark_fastpose_mars as bm  # noqa: E402
import benchmark_fastpose_review_hardening as rh  # noqa: E402
from annolid.annotation.pose_interop.converters import read_pose_dataset  # noqa: E402
from annolid.annotation.pose_schema import PoseSchema  # noqa: E402
from annolid.pose.dataset import (  # noqa: E402
    FastPoseTorchDataset,
    PoseAugmentConfig,
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    preprocess_rgb_for_fastpose,
)
from annolid.pose.export import (  # noqa: E402
    export_fastpose_onnx,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.model import FastPoseConfig, FastPoseNet  # noqa: E402
from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.pose.qat import (  # noqa: E402
    FastPoseQATConfig,
    apply_cross_layer_equalization,
    finetune_fastpose_qat,
    measure_max_hidden_activation,
)
from annolid.pose.temporal import (  # noqa: E402
    extract_pose_appearance_features,
    extract_video_pose_appearance_features,
    link_pose_tracks_hungarian,
    pose_appearance_distance,
    smooth_pose_dataset_temporal,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.postprocessing.pose_filtering import (  # noqa: E402
    PoseFilterConfig,
    filter_pose_dataset,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402


def _run_milestone_a() -> Dict[str, Any]:
    work = REPO_ROOT / "output/videos/calms21_fastpose_cutie_pose_id_demo/work"
    src = work / "source"
    video_path = src / "mouse083_task1_annotator1.mp4"
    gt = cb.load_gt(src / "calms21_gt_keypoints.json")
    schema = PoseSchema.load(work / "fastpose_raw/pose_schema.json")
    raw_fp32 = read_pose_dataset(work / "fastpose_raw", pose_schema=schema)
    raw_int8 = read_pose_dataset(work / "fastpose_raw_int8", pose_schema=schema)

    filter_cfg = PoseFilterConfig(
        method="savgol",
        window_length=5,
        polyorder=2,
        interpolate="linear",
        max_gap_frames=5,
        min_confidence=0.25,
        max_jump_px=55.0,
        jump_mad_multiplier=4.5,
        enforce_bone_bounds=True,
        max_edge_stretch_ratio=1.8,
        min_edge_shrink_ratio=0.35,
        fps=30.0,
    )

    # Pure feature-extraction CPU latency (excluding video decode) on 200 frames.
    cap = cv2.VideoCapture(str(video_path))
    sample_rgbs: List[np.ndarray] = []
    for _ in range(200):
        ret, bgr = cap.read()
        if not ret or bgr is None:
            break
        sample_rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    t0 = time.perf_counter()
    for rgb, fr in zip(sample_rgbs, raw_fp32.frames[: len(sample_rgbs)]):
        _ = extract_pose_appearance_features(rgb, fr.instances, edges=raw_fp32.edges)
    pure_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(sample_rgbs)), 3)

    t_ext0 = time.perf_counter()
    embs_fp32 = extract_video_pose_appearance_features(video_path, raw_fp32)
    ext_s = round(time.perf_counter() - t_ext0, 2)
    embs_int8 = extract_video_pose_appearance_features(video_path, raw_int8)

    # Measure CalMS21 between-animal appearance distance.
    pair_mouse = []
    for fr in raw_fp32.frames:
        es = embs_fp32.get(int(fr.frame_index)) or []
        if len(es) == 2 and es[0] is not None and es[1] is not None:
            pair_mouse.append(pose_appearance_distance(es[0], es[1]))

    t_m0 = time.perf_counter()
    m_only = link_pose_tracks_hungarian(raw_fp32)
    t_m = round(time.perf_counter() - t_m0, 2)
    r_motion = cb.evaluate_mot_and_pose(
        m_only, gt, semantic_ids=False, label="Motion-Only (FP32)"
    )

    t_r0 = time.perf_counter()
    reid_auto = link_pose_tracks_hungarian(raw_fp32, frame_embeddings=embs_fp32)
    t_r = round(time.perf_counter() - t_r0, 2)
    r_reid_auto = cb.evaluate_mot_and_pose(
        reid_auto, gt, semantic_ids=False, label="Mask-Free Re-ID auto (FP32)"
    )

    reid_sm = smooth_pose_dataset_temporal(
        raw_fp32, fps=30.0, frame_embeddings=embs_fp32, max_animals=2
    )
    reid_filt, _ = filter_pose_dataset(reid_sm, config=filter_cfg, pose_schema=schema)
    r_reid_fp32_filt = cb.evaluate_mot_and_pose(
        reid_filt,
        gt,
        semantic_ids=False,
        label="Mask-Free Re-ID + smooth + filter (FP32)",
    )

    reid_i8_sm = smooth_pose_dataset_temporal(
        raw_int8, fps=30.0, frame_embeddings=embs_int8, max_animals=2
    )
    reid_i8_filt, _ = filter_pose_dataset(
        reid_i8_sm, config=filter_cfg, pose_schema=schema
    )
    r_reid_int8_filt = cb.evaluate_mot_and_pose(
        reid_i8_filt,
        gt,
        semantic_ids=False,
        label="Mask-Free Re-ID + smooth + filter (INT8)",
    )

    # Identical-coat C57BL/6 huddle safety test.
    c57_lme = (
        REPO_ROOT
        / "output/two_mice_body_part_eval/same_strain_c57_huddle/ground_truth/labelme"
    )
    gt_c57, _ = rh._load_sim_gt_pose_dataset(c57_lme)
    embs_c57: Dict[int, List[Any]] = {}
    pair_c57: List[float] = []
    for fr in gt_c57.frames:
        rgb = cv2.cvtColor(cv2.imread(str(c57_lme / fr.image_path)), cv2.COLOR_BGR2RGB)
        es = extract_pose_appearance_features(rgb, fr.instances, edges=gt_c57.edges)
        embs_c57[int(fr.frame_index)] = es
        if len(es) == 2 and es[0] is not None and es[1] is not None:
            pair_c57.append(pose_appearance_distance(es[0], es[1]))
    shuf_c57 = copy.deepcopy(gt_c57)
    shuf_c57_embs: Dict[int, List[Any]] = {}
    for fi_i, fr in enumerate(shuf_c57.frames):
        fi = int(fr.frame_index)
        es = list(embs_c57[fi])
        if fi_i % 2 == 1 and len(fr.instances) == 2:
            fr.instances = [fr.instances[1], fr.instances[0]]
            es = [es[1], es[0]]
        shuf_c57_embs[fi] = es
    c57_mot = rh._eval_mot_two_mouse(link_pose_tracks_hungarian(shuf_c57), gt_c57)
    c57_reid = rh._eval_mot_two_mouse(
        link_pose_tracks_hungarian(
            shuf_c57, frame_embeddings=shuf_c57_embs, max_animals=2
        ),
        gt_c57,
    )

    # Real 5-zebrafish uneven-lighting safety test.
    fish_root = REPO_ROOT / "output/fastpose_review_hardening/identical_fish_5animal"
    fish_schema = PoseSchema.load(fish_root / "fish_poses_gt/pose_schema.json")
    gt_fish = read_pose_dataset(fish_root / "fish_poses_gt", pose_schema=fish_schema)
    embs_fish = extract_video_pose_appearance_features(
        REPO_ROOT / "output/fish.mp4", gt_fish
    )
    pair_fish: List[float] = []
    for fr in gt_fish.frames:
        es = embs_fish.get(int(fr.frame_index)) or []
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                if es[i] is not None and es[j] is not None:
                    pair_fish.append(pose_appearance_distance(es[i], es[j]))
    shuf_fish = copy.deepcopy(gt_fish)
    shuf_fish_embs: Dict[int, List[Any]] = {}
    rng = np.random.default_rng(42)
    for fr in shuf_fish.frames:
        fi = int(fr.frame_index)
        es = embs_fish.get(fi) or []
        perm = rng.permutation(len(fr.instances)).tolist()
        fr.instances = [fr.instances[p] for p in perm]
        shuf_fish_embs[fi] = [es[p] for p in perm]
    fish_animals = tuple(
        sorted({inst.instance_name for fr in gt_fish.frames for inst in fr.instances})
    )
    fish_mot = rh._eval_mot_multi_animal(
        link_pose_tracks_hungarian(shuf_fish), gt_fish, fish_animals
    )
    fish_reid = rh._eval_mot_multi_animal(
        link_pose_tracks_hungarian(
            shuf_fish, frame_embeddings=shuf_fish_embs, max_animals=len(fish_animals)
        ),
        gt_fish,
        fish_animals,
    )

    return {
        "calms21_mouse083_4881_frames": {
            "pure_feature_extract_ms_per_frame_cpu": pure_ms,
            "decode_plus_extract_total_seconds": ext_s,
            "motion_link_seconds": t_m,
            "reid_link_seconds": t_r,
            "pairwise_between_animal_dist_median": round(
                float(np.median(pair_mouse)), 3
            ),
            "motion_only_fp32": r_motion,
            "maskfree_reid_auto_fp32": r_reid_auto,
            "maskfree_reid_smooth_filter_fp32": r_reid_fp32_filt,
            "maskfree_reid_smooth_filter_int8": r_reid_int8_filt,
        },
        "identical_appearance_safety_tests": {
            "same_strain_c57_huddle": {
                "frames": len(gt_c57.frames),
                "pairwise_dist_median": round(float(np.median(pair_c57)), 3),
                "motion_only": c57_mot,
                "maskfree_reid_fisher_gated": c57_reid,
            },
            "identical_5_zebrafish_tank": {
                "frames": len(gt_fish.frames),
                "animals": len(fish_animals),
                "pairwise_dist_median": round(float(np.median(pair_fish)), 3),
                "motion_only": fish_mot,
                "maskfree_reid_fisher_gated": fish_reid,
            },
        },
    }


def _run_milestone_b(work_root: Path) -> Dict[str, Any]:
    mars_root = REPO_ROOT / "output/caltech_mars_top"
    work_dir = work_root / "milestone_b"
    work_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = REPO_ROOT / "output/fastpose_mars_bench/v22_r18_n200_192/best.pt"
    base_onnx = REPO_ROOT / "output/fastpose_mars_bench/v22_r18_n200_192/best.onnx"

    schema = bm.make_mars_schema()
    eval_samples, gt_eval, frame_meta = bm.load_mars_eval_400(mars_root)
    eval_indices = {int(s.frame_index) for s in eval_samples}

    # CPU preprocessing overhead at 192x320.
    sample_lbs = [
        cv2.resize(
            cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB), (320, 192)
        )
        for s in eval_samples[:50]
    ]
    prep_timing: Dict[str, float] = {}
    for mode in ("standard", "clahe", "clahe_blend"):
        t0 = time.perf_counter()
        for _ in range(4):
            for lb in sample_lbs:
                _ = preprocess_rgb_for_fastpose(lb, mode=mode)
        prep_timing[mode] = round(
            (time.perf_counter() - t0) * 1000.0 / (4 * len(sample_lbs)), 4
        )

    pool = bm.sample_leakfree_mars_pool(
        mars_root, n_total=448, eval_indices=eval_indices, guard_band=15, seed=42
    )
    val_samples = pool[:48]
    train_200 = pool[48:248]

    dec_kwargs = dict(
        kp_threshold=0.15,
        nms_radius_px=4.5,
        exclusive_assignment="hungarian",
        pose_nms_oks=0.70,
    )

    def _pack(ev: Dict[str, Any]) -> Dict[str, Any]:
        st = ev["by_strain"]
        b_rmse = st["black"]["rmse_px"]
        w_rmse = st["white"]["rmse_px"]
        return {
            "overall": ev["overall"],
            "by_strain": st,
            "white_to_black_rmse_ratio": round(w_rmse / b_rmse, 3),
            "by_regime": {
                reg: {
                    k: ev["by_regime"][reg][k]
                    for k in ("rmse_px", "p50_px", "oks_map", "oks_ap50", "swap_rate")
                }
                for reg in bm.REGIMES
            },
        }

    arms_out: Dict[str, Any] = {}
    per_frame_errs: Dict[str, Dict[str, float]] = {}

    pred_base = FastPosePredictor(
        base_onnx, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
    )
    pds_base, _ = pred_base.predict_samples(eval_samples, batch_size=8)
    ev_base = bm.evaluate_mars_predictions(
        gt_eval, pds_base, frame_meta, schema, pcutoff=0.15
    )
    arms_out["baseline_25ep_standard"] = _pack(ev_base)
    per_frame_errs["baseline_25ep_standard"] = ev_base["per_frame_mean_err"]

    arm_specs = [
        ("B0_control_standard_ft10", "standard", PoseAugmentConfig(gamma_jitter=0.25)),
        ("B1_clahe_blend_ft10", "clahe_blend", PoseAugmentConfig(gamma_jitter=0.25)),
        (
            "B2_curled_contrast_aug_ft10",
            "standard",
            PoseAugmentConfig(
                gamma_jitter=0.25,
                anisotropic_scale_jitter=0.18,
                local_contrast_prob=0.35,
            ),
        ),
        (
            "B3_clahe_blend_plus_aug_ft10",
            "clahe_blend",
            PoseAugmentConfig(
                gamma_jitter=0.25,
                anisotropic_scale_jitter=0.18,
                local_contrast_prob=0.35,
            ),
        ),
    ]
    for arm_name, pmode, aug_cfg in arm_specs:
        run_dir = work_dir / arm_name
        ckpt_p = run_dir / "best.pt"
        onnx_p = run_dir / "best.onnx"
        if not ckpt_p.is_file():
            cfg = FastPoseTrainConfig(
                variant="small",
                backbone="resnet18",
                pretrained=False,
                mode="multi",
                input_size=(192, 320),
                kp_stride=2,
                epochs=10,
                batch_size=8,
                lr=1.0e-3,
                backbone_lr_mult=0.5,
                warmup_epochs=1,
                device="cpu",
                seed=42,
                augment=aug_cfg,
                export_onnx=True,
                sigma_center=1.6,
                adaptive_target_sigma=True,
                kp_offset_radius=1,
                center_offset_beta=0.012,
                init_weights=str(base_ckpt),
                init_mode="finetune",
                freeze_bn_stats=False,
                preprocess_mode=pmode,
            )
            res = train_fastpose(
                None,
                run_dir,
                config=cfg,
                pose_schema=schema,
                train_samples=train_200,
                val_samples=val_samples,
            )
            if res.onnx_path is None or not res.onnx_path.is_file():
                export_fastpose_onnx(ckpt_p, onnx_p)
        elif not onnx_p.is_file():
            export_fastpose_onnx(ckpt_p, onnx_p)

        pred = FastPosePredictor(
            onnx_p, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
        )
        pds, _ = pred.predict_samples(eval_samples, batch_size=8)
        ev = bm.evaluate_mars_predictions(
            gt_eval, pds, frame_meta, schema, pcutoff=0.15
        )
        arms_out[arm_name] = _pack(ev)
        per_frame_errs[arm_name] = ev["per_frame_mean_err"]

    # Paired Wilcoxon tests vs B0_control_standard_ft10.
    wilcoxon_out: Dict[str, Any] = {}
    ctrl_map = per_frame_errs["B0_control_standard_ft10"]
    fkeys = sorted(ctrl_map.keys())
    c_vec = np.array([ctrl_map[k] for k in fkeys], dtype=np.float64)
    for arm_name in (
        "B1_clahe_blend_ft10",
        "B2_curled_contrast_aug_ft10",
        "B3_clahe_blend_plus_aug_ft10",
    ):
        a_vec = np.array([per_frame_errs[arm_name][k] for k in fkeys], dtype=np.float64)
        diff = a_vec - c_vec
        stat, pval = wilcoxon(a_vec, c_vec)
        wilcoxon_out[arm_name] = {
            "n_frames": len(fkeys),
            "mean_delta_px": round(float(diff.mean()), 4),
            "median_delta_px": round(float(np.median(diff)), 4),
            "wilcoxon_stat": round(float(stat), 2),
            "p_value": float(f"{pval:.3e}"),
        }

    # Also record resolution ablation on existing 25-epoch baselines (192x320 vs 224x384).
    res_ablation: Dict[str, Any] = {}
    for bname in ("v22_r18_n200_192", "v22_r18_n400_192", "v22_r18_n400_224"):
        bp = REPO_ROOT / f"output/fastpose_mars_bench/{bname}/best.onnx"
        if not bp.is_file():
            continue
        bpred = FastPosePredictor(
            bp, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
        )
        bpds, _ = bpred.predict_samples(eval_samples, batch_size=8)
        bev = bm.evaluate_mars_predictions(
            gt_eval, bpds, frame_meta, schema, pcutoff=0.15
        )
        bst = bev["by_strain"]
        res_ablation[bname] = {
            "oks_map": bev["overall"]["oks_map"],
            "oks_ap50": bev["overall"]["oks_ap50"],
            "rmse_px": bev["overall"]["rmse_px"],
            "p50_px": bev["overall"]["p50_px"],
            "black_rmse_px": bst["black"]["rmse_px"],
            "white_rmse_px": bst["white"]["rmse_px"],
            "white_to_black_rmse_ratio": round(
                bst["white"]["rmse_px"] / bst["black"]["rmse_px"], 3
            ),
            "curled_swap_rate": bev["by_regime"]["curled_compact"]["swap_rate"],
        }

    # 3-seed replication (seeds 42, 43, 44) across B0, B1, and B3 (reuses cached checkpoints).
    ms_dir = work_root / "milestone_b_multiseed"
    ms_dir.mkdir(parents=True, exist_ok=True)
    ms_arms = [a for a in arm_specs if a[0] != "B2_curled_contrast_aug_ft10"]
    per_seed: Dict[str, Dict[str, Any]] = {}
    for sd in (42, 43, 44):
        sd_pool = bm.sample_leakfree_mars_pool(
            mars_root, n_total=448, eval_indices=eval_indices, guard_band=15, seed=sd
        )
        sd_val = sd_pool[:48]
        sd_tr = sd_pool[48:248]
        per_seed[str(sd)] = {}
        for arm_name, pmode, aug_cfg in ms_arms:
            rdir = work_dir / arm_name if sd == 42 else ms_dir / f"s{sd}_{arm_name}"
            ckp = rdir / "best.pt"
            oxp = rdir / "best.onnx"
            if not ckp.is_file():
                scfg = FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=False,
                    mode="multi",
                    input_size=(192, 320),
                    kp_stride=2,
                    epochs=10,
                    batch_size=8,
                    lr=1.0e-3,
                    backbone_lr_mult=0.5,
                    warmup_epochs=1,
                    device="cpu",
                    seed=sd,
                    augment=aug_cfg,
                    export_onnx=True,
                    sigma_center=1.6,
                    adaptive_target_sigma=True,
                    kp_offset_radius=1,
                    center_offset_beta=0.012,
                    init_weights=str(base_ckpt),
                    init_mode="finetune",
                    freeze_bn_stats=False,
                    preprocess_mode=pmode,
                )
                sres = train_fastpose(
                    None,
                    rdir,
                    config=scfg,
                    pose_schema=schema,
                    train_samples=sd_tr,
                    val_samples=sd_val,
                )
                if sres.onnx_path is None or not sres.onnx_path.is_file():
                    export_fastpose_onnx(ckp, oxp)
            elif not oxp.is_file():
                export_fastpose_onnx(ckp, oxp)
            seed_pred = FastPosePredictor(
                oxp, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
            )
            spds, _ = seed_pred.predict_samples(eval_samples, batch_size=8)
            sev = bm.evaluate_mars_predictions(
                gt_eval, spds, frame_meta, schema, pcutoff=0.15
            )
            sst = sev["by_strain"]
            per_seed[str(sd)][arm_name] = {
                "oks_map": sev["overall"]["oks_map"],
                "oks_ap50": sev["overall"]["oks_ap50"],
                "rmse_px": sev["overall"]["rmse_px"],
                "p50_px": sev["overall"]["p50_px"],
                "black_rmse_px": sst["black"]["rmse_px"],
                "white_rmse_px": sst["white"]["rmse_px"],
                "white_to_black_rmse_ratio": round(
                    sst["white"]["rmse_px"] / sst["black"]["rmse_px"], 3
                ),
                "curled_swap_rate": sev["by_regime"]["curled_compact"]["swap_rate"],
            }

    ms_metrics = (
        "oks_map",
        "oks_ap50",
        "rmse_px",
        "p50_px",
        "black_rmse_px",
        "white_rmse_px",
        "white_to_black_rmse_ratio",
        "curled_swap_rate",
    )
    ms_summary = {
        arm_name: {
            m: {
                "mean": round(
                    float(
                        np.mean([per_seed[str(s)][arm_name][m] for s in (42, 43, 44)])
                    ),
                    4,
                ),
                "std": round(
                    float(
                        np.std(
                            [per_seed[str(s)][arm_name][m] for s in (42, 43, 44)],
                            ddof=1,
                        )
                    ),
                    4,
                ),
            }
            for m in ms_metrics
        }
        for arm_name, _, _ in ms_arms
    }

    return {
        "protocol": {
            "backbone": "resnet18",
            "input_size": [192, 320],
            "n_train": 200,
            "n_val": 48,
            "eval_frames": len(eval_samples),
            "adaptation_epochs": 10,
            "seeds": [42, 43, 44],
        },
        "preprocess_latency_ms_cpu": prep_timing,
        "arms": arms_out,
        "paired_wilcoxon_vs_B0_control": wilcoxon_out,
        "resolution_ablation_existing_baselines": res_ablation,
        "multiseed_3seeds_summary": ms_summary,
        "multiseed_per_seed": per_seed,
    }


def _run_milestone_c(work_root: Path) -> Dict[str, Any]:
    mars_root = REPO_ROOT / "output/caltech_mars_top"
    mv3_dir = REPO_ROOT / "output/fastpose_mars_bench/v22_mv3small_n200_192"
    cle_dir = work_root / "milestone_c_cle"
    qat_dir = work_root / "milestone_c_cle_qat/mv3small_cle_qat_ep10"
    cle_dir.mkdir(parents=True, exist_ok=True)
    qat_dir.mkdir(parents=True, exist_ok=True)

    schema = bm.make_mars_schema()
    eval_samples, gt_eval, frame_meta = bm.load_mars_eval_400(mars_root)
    eval_indices = {int(s.frame_index) for s in eval_samples}
    pool = bm.sample_leakfree_mars_pool(
        mars_root, n_total=448, eval_indices=eval_indices, guard_band=15, seed=42
    )
    val_samples = pool[:48]
    train_200 = pool[48:248]
    calib_rgbs = [s.image_rgb for s in val_samples[:32] if s.image_rgb is not None]
    eval_rgbs = [
        cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB)
        for s in eval_samples[:32]
    ]

    # 1. Zero-epoch Analytical CLE checkpoint + A8W8 ONNX (reuse cached if present).
    cle_ckpt = cle_dir / "best_cle.pt"
    cle_onnx = cle_dir / "best_cle.onnx"
    cle_a8w8 = cle_dir / "cle__ptq_minmax_a8w8_all.onnx"
    if not cle_a8w8.is_file():
        pl = safe_torch_load(mv3_dir / "best.pt", map_location="cpu")
        cfg = FastPoseConfig.from_dict(pl["config"])
        m = FastPoseNet(cfg).eval()
        m.load_state_dict(pl["model_state"])
        empty_kps = np.zeros((0, 7, 3), dtype=np.float32)
        xs = [
            normalize_rgb_to_chw(
                letterbox_image_and_keypoints(img, empty_kps, cfg.input_size)[0]
            )
            for img in calib_rgbs[:16]
        ]
        apply_cross_layer_equalization(
            m, torch.from_numpy(np.stack(xs, axis=0)), target_peak=5.0
        )
        torch.save({**pl, "model_state": m.state_dict()}, cle_ckpt)
        export_fastpose_onnx(cle_ckpt, cle_onnx)
        quantize_fastpose_onnx_int8(
            cle_onnx,
            cle_a8w8,
            calibration_images_rgb=calib_rgbs,
            per_channel=True,
            activation_bits=8,
            calibration_method="minmax",
        )

    # 2. CLE + STE QAT (10 epochs) checkpoint + A8W8 ONNX (reuse cached if present).
    qat_ckpt = qat_dir / "best_qat.pt"
    qat_fp32 = qat_dir / "best_qat.onnx"
    qat_a8_heads = qat_dir / "best_qat_a8w8.onnx"
    qat_a8_all = qat_dir / "best_qat_a8w8_all.onnx"
    if not qat_ckpt.is_file():
        finetune_fastpose_qat(
            mv3_dir / "best.pt",
            qat_dir,
            train_samples=train_200,
            val_samples=val_samples,
            calibration_images_rgb=calib_rgbs,
            config=FastPoseQATConfig(
                epochs=10,
                batch_size=8,
                lr=6.0e-4,
                device="cpu",
                seed=42,
                apply_cle=True,
                cle_target_peak=5.5,
                act_clip_bound=6.0,
                act_range_weight=0.02,
                kd_weight=0.50,
                freeze_bn_last_epochs=3,
                exclude_heads_only_onnx=True,
                calibration_method="minmax",
            ),
        )
    if not qat_a8_all.is_file():
        quantize_fastpose_onnx_int8(
            qat_fp32,
            qat_a8_all,
            calibration_images_rgb=calib_rgbs,
            exclude_sensitive_ops=False,
            exclude_heads_only=False,
            per_channel=True,
            activation_bits=8,
            calibration_method="minmax",
        )

    # 3. PTQ Percentile 99.9 baseline (zero retraining).
    ptq_p999 = work_root / "milestone_c/ptq_p999_a8w8_all.onnx"
    if not ptq_p999.is_file():
        ptq_p999.parent.mkdir(parents=True, exist_ok=True)
        quantize_fastpose_onnx_int8(
            mv3_dir / "best.onnx",
            ptq_p999,
            calibration_images_rgb=calib_rgbs,
            exclude_sensitive_ops=False,
            exclude_heads_only=False,
            per_channel=True,
            activation_bits=8,
            calibration_method="percentile",
            calibration_percentile=99.9,
        )

    # Measure fused-equivalent peak hidden activations across 32 eval images.
    act_samples = [
        PoseSample(
            image_path=s.image_path,
            frame_index=s.frame_index,
            keypoints_xyv=np.zeros((0, 7, 3), dtype=np.float32),
            image_rgb=rgb,
        )
        for s, rgb in zip(eval_samples[:32], eval_rgbs)
    ]
    fused_peaks: Dict[str, float] = {}
    for k, cp in (
        ("fp32_baseline", mv3_dir / "best.pt"),
        ("cle_0ep", cle_ckpt),
        ("cle_qat_10ep", qat_ckpt),
    ):
        pl = safe_torch_load(cp, map_location="cpu")
        cfg = FastPoseConfig.from_dict(pl["config"])
        m = FastPoseNet(cfg).eval()
        m.load_state_dict(pl["model_state"])
        ds = FastPoseTorchDataset(
            act_samples,
            mode=cfg.mode,
            num_keypoints=cfg.num_keypoints,
            input_hw=cfg.input_size,
        )
        fused_peaks[k] = round(
            measure_max_hidden_activation(
                m, DataLoader(ds, batch_size=8, shuffle=False), torch.device("cpu")
            ),
            2,
        )

    dec_kwargs = dict(
        kp_threshold=0.15,
        nms_radius_px=4.5,
        exclusive_assignment="hungarian",
        pose_nms_oks=0.70,
    )

    def _eval_onnx(path: Path) -> Dict[str, Any]:
        pred = FastPosePredictor(
            path, backend="onnx", device="cpu", ort_provider="cpu", **dec_kwargs
        )
        pds, _ = pred.predict_samples(eval_samples, batch_size=8)
        ev = bm.evaluate_mars_predictions(
            gt_eval, pds, frame_meta, schema, pcutoff=0.15
        )
        ov = ev["overall"]
        _ = pred.predict_batch_rgb(eval_rgbs[:8])
        b8, b1 = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            for i in range(0, len(eval_rgbs), 8):
                _ = pred.predict_batch_rgb(eval_rgbs[i : i + 8])
            b8.append(len(eval_rgbs) / max(1e-9, time.perf_counter() - t0))
        for _ in range(3):
            t0 = time.perf_counter()
            for rgb in eval_rgbs[:24]:
                _ = pred.predict_batch_rgb([rgb])
            b1.append(24.0 / max(1e-9, time.perf_counter() - t0))
        return {
            "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
            "cpu_fps_batch8": round(float(np.median(b8)), 1),
            "cpu_fps_batch1": round(float(np.median(b1)), 1),
            "oks_map": ov["oks_map"],
            "oks_ap50": ov["oks_ap50"],
            "oks_map_sigma10": ov["oks_map_sigma10"],
            "rmse_px": ov["rmse_px"],
            "p50_px": ov["p50_px"],
            "instance_recall": ov["instance_recall"],
        }

    variants = {
        "fp32_baseline": _eval_onnx(mv3_dir / "best.onnx"),
        "ptq_minmax_a8w8_baseline": _eval_onnx(mv3_dir / "best_int8_pc.onnx"),
        "ptq_percentile999_a8w8_all": _eval_onnx(ptq_p999),
        "ptq_a16w8_baseline": _eval_onnx(mv3_dir / "best_a16w8_pc.onnx"),
        "cle_0ep_ptq_minmax_a8w8_all": _eval_onnx(cle_a8w8),
        "cle_qat_fp32": _eval_onnx(qat_fp32),
        "cle_qat_a8w8_all_minmax": _eval_onnx(qat_a8_all),
        "cle_qat_a8w8_excl_heads_minmax": _eval_onnx(qat_a8_heads),
    }

    fp32_map = variants["fp32_baseline"]["oks_map"]
    qat_fp32_map = variants["cle_qat_fp32"]["oks_map"]
    for v in variants.values():
        v["retention_vs_orig_fp32_pct"] = round(
            100.0 * v["oks_map"] / max(fp32_map, 1e-6), 1
        )
        v["retention_vs_qat_fp32_pct"] = round(
            100.0 * v["oks_map"] / max(qat_fp32_map, 1e-6), 1
        )

    return {
        "backbone": "mobilenet_v3_small",
        "input_size": [192, 320],
        "n_train": 200,
        "eval_frames": len(eval_samples),
        "fused_equivalent_max_hidden_activation": fused_peaks,
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "output/fastpose_research_milestones",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "paper/annolid_fastpose/research_milestones_results.json",
    )
    args = parser.parse_args()

    payload = {
        "milestone_a_maskfree_reid": _run_milestone_a(),
        "milestone_b_coat_contrast_and_curled_aug": _run_milestone_b(args.work_dir),
        "milestone_c_mobilenetv3_cle_qat_a8w8": _run_milestone_c(args.work_dir),
    }
    atomic_write_json(args.out_json, payload, indent=2)
    os.chmod(args.out_json, 0o644)
    print(f"Wrote sanitized research milestones report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
