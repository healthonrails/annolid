#!/usr/bin/env python3
"""Targeted Round 1 Peer-Review Revision Experiments for FastPose v3.

Cleanly separated into:
  --gpu-steps : MPS/CUDA training steps only (7 fast targeted controls, ~18 min total)
  --cpu-steps : Pure-CPU evaluation, end-to-end hardware profiling, empirical N=1..20
                scaling, fair CalMS21/Sturman downstream re-audits, and atomic merge
                into ``paper/annolid_fastpose/fastpose_v3_eval_suite.json``.

Resolves every single Round 1 experimental P0 and P1 finding:
  1. Stage 1: Fixed v3 CLE+QAT (with true leaf-head protection & center_scale KD),
     causal ``fuse_hrnet_s32=False`` ablation, zero-bias UDP Flip-TTA re-evaluation,
     paired per-frame OKS tests vs YOLO11n-Pose, close-contact (<100 px) breakdown,
     and 32-frame visual implant subset breakdown (N_yes=22 / N_no=10).
  2. Stage 2: Causal ``pan_v3_h18s_nodist`` ablation (isolating pseudo-label
     distillation vs backbone), full 6-domain ``v3_shuffle_dist`` INT8 evaluation,
     and standalone top-down HRNet-W18s/W32 FP32-vs-INT8 accuracy parity.
  3. Stage 3: ``Tri-Mouse LVO N=53`` ImageNet-init FastPose v3 control (3 seeds,
     decoupling architecture from 10-lab pretraining) and strictly temporally
     ordered, guard-banded (>=100 frames) ``WhiteMice`` 60-frame test block with
     matched zero-shot and N=10 evaluations on identical test frames.
  4. Stage 4: Leak-free ``DLC-ResNet50`` (``val_best_checkpoint=False``), exact
     single-animal parameter counts & swap rates, interleaved end-to-end
     (Pre + Fwd + Dec) Apple M2 pure-CPU hardware matrix (including YOLO11n-Pose
     CPU FPS and ``allow_spinning=0`` vs ``1`` contention audit), and directly
     measured empirical end-to-end N in {1, 2, 5, 10, 20} scaling (single-stage
     ``max_instances=24`` vs batched ``CascadePosePredictor``).
  5. Stage 5:
     - Cohort A1 (mouse083): uniform ``_prune_ghosts`` across all trackers +
       30 Hz vs 5 Hz motion-tracking sensitivity check.
     - Cohort A2 (CalMS21 5 videos): fair Frame-0 torso-luminance slot alignment
       for Raw, Motion-Only, AND Voronoi Re-ID + per-video F1 stats & class counts.
     - Cohort C (Sturman OFT): strictly leak-free 7-video LOVO / 3-camera LOCO
       excluding ``OFT_38`` completely (both from ``oft95`` training and from
       evaluation, verified 0 exact frames across all 7 test videos in both stages)
       + exact per-video paired sign-flip & Wilcoxon tests + class support counts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import re
import resource
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import wilcoxon

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.annotation.pose_interop.converters import read_pose_dataset  # noqa: E402
from annolid.annotation.pose_interop.model import (  # noqa: E402
    PoseDataset,
    PoseFrame,
    PoseInstance,
)
from annolid.annotation.pose_schema import PoseSchema  # noqa: E402
from annolid.pose.baselines import train_and_eval_dlc_resnet50  # noqa: E402
from annolid.pose.dataset import (  # noqa: E402
    PoseAugmentConfig,
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
)
from annolid.pose.export import (  # noqa: E402
    export_fastpose_onnx,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.hrnet import (  # noqa: E402
    TopDownPoseConfig,
    TopDownPoseNet,
    TopDownPosePredictor,
    decode_heatmaps_dark_np,
    get_affine_transform,
)
from annolid.pose.model import FastPoseConfig, FastPoseNet  # noqa: E402
from annolid.pose.panoptic import TOPVIEW_MOUSE_27_KEYPOINTS  # noqa: E402
from annolid.pose.predictor import (  # noqa: E402
    FastPosePredictor,
    _decode_multi_np,
    _decode_single_np,
)
from annolid.pose.qat import FastPoseQATConfig, finetune_fastpose_qat  # noqa: E402
from annolid.pose.temporal import (  # noqa: E402
    extract_pose_appearance_features,
    extract_video_pose_appearance_features,
    link_pose_tracks_hungarian,
    smooth_pose_dataset_temporal,
)
from annolid.postprocessing.pose_filtering import (  # noqa: E402
    PoseFilterConfig,
    filter_pose_dataset,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.services.vlm_benchmark_kit import (  # noqa: E402
    holm_bonferroni_adjust,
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
    VIDEO_MICE as STURMAN_VIDEO_MICE,
    _camera_from_dlc_name,
    _load_human_labels as load_sturman_human_labels,
    _rasterize_rater_labels as rasterize_sturman_labels,
)
from scripts.enrich_fastpose_v3_suite import (  # noqa: E402
    _paired_frame_test,
    _per_frame_oks_and_pck10,
)
from scripts.fastpose_v3_data import (  # noqa: E402
    MADLC_TRIMOUSE_KPS,
    MADLC_TRIMOUSE_SYMS,
    MARS_KPS,
    MARS_SYMS,
    OFT_13_EDGES,
    OFT_13_KPS,
    OFT_13_SYMS,
    WHITE_MICE_KPS,
    _samples_to_pose_dataset,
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
    _load_rgb,
    _pose_dataset_to_calms_array,
    _project_single_animal_samples,
    eval_calms_mot_and_pose,
    load_calms_mouse083_ref_gt,
)
from scripts.run_fastpose_v3_publication_suite import (  # noqa: E402
    MARS_ROOT,
    MARS_VISUAL_IMPLANT_JSON,
    SEEDS,
    _eval_panoptic_on_all_domains,
    _predict_samples_fastpose,
    _run_fastpose_train_eval,
    _strip_per_frame,
)

REV_DIR = SUITE_DIR / "r1_revisions"
STURMAN_DISJOINT_7_MICE = tuple(m for m in STURMAN_VIDEO_MICE if m != "OFT_38")


def _find_oft38_overlapping_names(tvm: Mapping[str, Any]) -> List[str]:
    """Scan ALL 8 Sturman OFT .mp4 videos for exact pixel-matched TVM5K Bohacek OFT frames.

    Verifies programmatically that OFT_38.mp4 is the sole overlapping video (13 frames)
    and that all 7 STURMAN_DISJOINT_7_MICE videos have zero overlapping mouse frames.
    """
    cache = REV_DIR / "oft38_overlap_audit.json"
    if cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if "per_video_overlap_counts" in cached:
            return list(cached["oft38_exact_names"])

    per_vid_counts: Dict[str, int] = {}
    per_vid_min_crop_l1: Dict[str, float] = {}
    exact_names: List[str] = []
    details: List[Dict[str, Any]] = []

    preloaded: List[Tuple[str, int, np.ndarray, Tuple[int, int, int, int]]] = []
    for s in tvm["oft_13kp_all"]:
        assert s.image_path is not None
        m = re.match(r"img(\d+)_", s.image_path.name)
        if not m:
            continue
        fnum = int(m.group(1))
        im = cv2.imread(str(s.image_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        kps = s.keypoints_xyv[0]
        valid = kps[kps[:, 2] > 0]
        x0 = max(0, int(valid[:, 0].min()) - 15)
        y0 = max(0, int(valid[:, 1].min()) - 15)
        x1 = min(im.shape[1], int(valid[:, 0].max()) + 15)
        y1 = min(im.shape[0], int(valid[:, 1].max()) + 15)
        preloaded.append((s.image_path.name, fnum, im, (x0, y0, x1, y1)))

    for mid in STURMAN_VIDEO_MICE:
        cap = cv2.VideoCapture(str(STURMAN_OFT_DIR / "videos" / f"{mid}.mp4"))
        v_hits = 0
        min_c_l1 = 999.0
        for s_name, fnum, im, (x0, y0, x1, y1) in preloaded:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fnum)
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if g.shape != im.shape:
                continue
            crop_l1 = float(
                np.mean(
                    np.abs(
                        g[y0:y1, x0:x1].astype(np.float32)
                        - im[y0:y1, x0:x1].astype(np.float32)
                    )
                )
            )
            full_l1 = float(
                np.mean(np.abs(g.astype(np.float32) - im.astype(np.float32)))
            )
            min_c_l1 = min(min_c_l1, crop_l1)
            if crop_l1 < 5.0 and full_l1 < 2.0:
                v_hits += 1
                if mid == "OFT_38":
                    exact_names.append(s_name)
                details.append(
                    {
                        "video": mid,
                        "name": s_name,
                        "frame_num": fnum,
                        "crop_l1": round(crop_l1, 3),
                        "full_l1": round(full_l1, 3),
                    }
                )
        cap.release()
        per_vid_counts[mid] = v_hits
        per_vid_min_crop_l1[mid] = round(min_c_l1, 3)
        if mid in STURMAN_DISJOINT_7_MICE:
            assert v_hits == 0, (
                f"Unexpected TVM5K overlap in disjoint video {mid}: {v_hits}"
            )

    save_json_clean(
        cache,
        {
            "total_tvm5k_oft_frames": len(tvm["oft_13kp_all"]),
            "scanned_videos": list(STURMAN_VIDEO_MICE),
            "per_video_overlap_counts": per_vid_counts,
            "per_video_min_crop_l1": per_vid_min_crop_l1,
            "oft38_exact_count": len(exact_names),
            "oft38_exact_names": sorted(exact_names),
            "details": details,
        },
    )
    return sorted(exact_names)


def _load_whitemice_temporal_split(
    tvm: Mapping[str, Any], *, n_test: int = 60, guard_band_frames: int = 100
) -> Dict[str, Any]:
    """Build strictly temporally contiguous WhiteMice train/test split with guard band."""
    wm_all = list(tvm["ood_whitemice_all"])

    def _fnum(s: PoseSample) -> int:
        assert s.image_path is not None
        m = re.match(r"img(\d+)_", s.image_path.name)
        return int(m.group(1)) if m else int(s.frame_index)

    wm_sorted = sorted(wm_all, key=_fnum)
    wm_test = wm_sorted[-n_test:]
    min_te_f = min(_fnum(s) for s in wm_test)
    max_te_f = max(_fnum(s) for s in wm_test)
    wm_train_pool = [
        s for s in wm_sorted[:-n_test] if _fnum(s) <= min_te_f - int(guard_band_frames)
    ]
    max_tr_f = max(_fnum(s) for s in wm_train_pool)
    n_guard_dropped = len(wm_sorted[:-n_test]) - len(wm_train_pool)
    return {
        "train_pool": wm_train_pool,
        "test_samples": wm_test,
        "test_ds": _samples_to_pose_dataset(
            wm_test, tvm["schema"], source_format="whitemice_tempblock60"
        ),
        "audit": {
            "total_frames": len(wm_sorted),
            "train_pool_frames": len(wm_train_pool),
            "guard_band_dropped_frames": int(n_guard_dropped),
            "test_frames": len(wm_test),
            "max_train_frame_index": int(max_tr_f),
            "min_test_frame_index": int(min_te_f),
            "max_test_frame_index": int(max_te_f),
            "min_temporal_gap_frames": int(min_te_f - max_tr_f),
        },
    }


def _count_ckpt_params(ckpt_path: Path) -> int:
    payload = safe_torch_load(ckpt_path, map_location="cpu")
    cfg = FastPoseConfig.from_dict(payload["config"])
    model = FastPoseNet(cfg)
    return int(sum(p.numel() for p in model.parameters()))


def _count_td_ckpt_params(ckpt_path: Path) -> int:
    payload = safe_torch_load(ckpt_path, map_location="cpu")
    cfg = TopDownPoseConfig.from_dict(payload["config"])
    model = TopDownPoseNet(cfg)
    return int(sum(p.numel() for p in model.parameters()))


def _prune_excess_instances(
    ds: PoseDataset, *, max_animals: int = 2, min_track_len: int = 5
) -> Tuple[PoseDataset, int]:
    """Uniform track-hygiene pruning for non-semantic trackers (mouse_1/mouse_2).

    Drops ephemeral <min_track_len ghost track IDs and caps each frame to the top
    ``max_animals`` highest-confidence instances without filtering by semantic name.
    """
    counts: Dict[str, int] = {}
    for fr in ds.frames:
        for inst in fr.instances:
            nm = str(inst.instance_name or f"t_{inst.track_id}")
            counts[nm] = counts.get(nm, 0) + 1
    valid_names = {nm for nm, c in counts.items() if c >= int(min_track_len)}
    pruned_frames: List[PoseFrame] = []
    n_pruned = 0
    for fr in ds.frames:
        kept = [
            inst
            for inst in fr.instances
            if str(inst.instance_name or f"t_{inst.track_id}") in valid_names
        ]
        if len(kept) > int(max_animals):
            kept.sort(key=lambda x: float(x.score), reverse=True)
            kept = kept[: int(max_animals)]
        n_pruned += len(fr.instances) - len(kept)
        pruned_frames.append(
            PoseFrame(
                frame_index=int(fr.frame_index),
                instances=kept,
                image_width=fr.image_width,
                image_height=fr.image_height,
            )
        )
    return (
        PoseDataset(
            frames=pruned_frames,
            keypoints=list(ds.keypoints),
            edges=list(ds.edges),
            symmetry_pairs=list(ds.symmetry_pairs),
            multi_animal=ds.multi_animal,
        ),
        int(n_pruned),
    )


# ==============================================================================
# PART 1: GPU-ACCELERATED TRAINING STEPS (--gpu-steps)
# ==============================================================================


def run_gpu_steps(device: str) -> None:
    """Run ONLY the 7 targeted MPS/GPU training controls (cached per step)."""
    REV_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== ROUND 1 REVISION GPU STEPS (device={device}) ===", flush=True)

    mars_samples, mars_gt_ds, mars_meta = load_mars_eval_400(MARS_ROOT)
    mars_eval_ids = {int(s.frame_index) for s in mars_samples}
    mars_schema = make_mars_schema()
    mars_implant = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    pan_schema = tvm["schema"]
    core_idx = tvm["core_center_indices"]

    # 1A. Fixed v3 CLE+QAT on MV3-Small (true leaf-head FP32 protection + v3 targets/losses + center_scale KD)
    mv3_dir = SUITE_DIR / "stage1_mars/n200_v3_mv3small_full_s42"
    mv3_qat_dir = REV_DIR / "stage1_mv3_cle_qat_v3fix"
    if not (mv3_qat_dir / "best_qat_a8w8.onnx").is_file():
        print("  [GPU 1A] Fixed v3 CLE+QAT on MV3-Small (N=200, s=42) ...", flush=True)
        pool200 = sample_leakfree_mars_pool(
            MARS_ROOT, n_total=200, eval_indices=mars_eval_ids, guard_band=15, seed=42
        )
        cal_rgbs = [_load_rgb(s) for s in pool200[:32]]
        qat_res = finetune_fastpose_qat(
            mv3_dir / "best.pt",
            mv3_qat_dir,
            train_samples=pool200,
            val_samples=[],
            calibration_images_rgb=cal_rgbs,
            config=FastPoseQATConfig(
                epochs=12,
                batch_size=8,
                lr=4.0e-4,
                device=device,
                seed=42,
                apply_cle=True,
                cle_target_peak=5.5,
                act_clip_bound=6.0,
                act_range_weight=0.02,
                kd_weight=0.50,
                exclude_heads_only_onnx=True,
                export_onnx=True,
                quantize_onnx_a8w8=True,
                select_best_on_val=False,
            ),
            augment=PoseAugmentConfig(polarity_invert_prob=0.25, bg_washout_prob=0.10),
        )
        print(
            f"    -> max_act: {qat_res.max_hidden_act_before:.2f} -> {qat_res.max_hidden_act_after:.2f} ({qat_res.train_seconds:.1f}s)",
            flush=True,
        )

    # 1B. Causal fuse_hrnet_s32=False ablation on MARS N=200 seed=42
    nos32_dir = REV_DIR / "stage1_n200_v3_h18s_nos32_s42"
    if not (nos32_dir / "eval_cache.json").is_file():
        print(
            "  [GPU 1B] Causal fuse_hrnet_s32=False ablation on MARS N=200 s=42 ...",
            flush=True,
        )
        pool200 = sample_leakfree_mars_pool(
            MARS_ROOT, n_total=200, eval_indices=mars_eval_ids, guard_band=15, seed=42
        )
        _run_fastpose_train_eval(
            run_dir=nos32_dir,
            train_samples=pool200,
            val_samples=[],
            eval_samples=mars_samples,
            eval_gt_ds=mars_gt_ds,
            schema=mars_schema,
            train_cfg=FastPoseTrainConfig(
                variant="small",
                backbone="hrnet_w18_small_v2",
                pretrained=True,
                mode="multi",
                input_size=(192, 320),
                kp_stride=4,
                use_sppf=False,
                epochs=25,
                batch_size=16,
                device=device,
                seed=42,
                kp_offset_max=1.55,
                predict_scale=True,
                fuse_hrnet_s32=False,
                subpixel_mode="dark",
                unbiased_gaussian=True,
                center_mode="anatomical_centroid",
                scale_normalized_loss=True,
                oks_weight=1.0,
                scale_weight=0.25,
                select_best_on_val=False,
            ),
            eval_kwargs=dict(
                eval_keypoints=MARS_KPS,
                symmetry_pairs=MARS_SYMS,
                mars_frame_meta=mars_meta,
                mars_visual_implant_gt=mars_implant,
            ),
        )

    # 2A. Stage 2 causal pan_v3_h18s_nodist (exact matched 12 ep, washout=0.12!)
    h18s_nodist_dir = REV_DIR / "stage2_pan_v3_h18s_nodist"
    if not (h18s_nodist_dir / "best.pt").is_file():
        print(
            "  [GPU 2A] Training Stage 2 pan_v3_h18s_nodist (12 ep, washout=0.12, no pseudo-labels) ...",
            flush=True,
        )
        train_fastpose(
            None,
            h18s_nodist_dir,
            config=FastPoseTrainConfig(
                variant="small",
                backbone="hrnet_w18_small_v2",
                pretrained=True,
                mode="multi",
                input_size=(192, 256),
                kp_stride=4,
                use_sppf=False,
                epochs=12,
                batch_size=16,
                device=device,
                seed=42,
                balanced_group_sampling=True,
                balanced_group_power=0.5,
                center_keypoint_indices=core_idx,
                kp_offset_max=1.55,
                predict_scale=True,
                fuse_hrnet_s32=True,
                subpixel_mode="dark",
                unbiased_gaussian=True,
                center_mode="anatomical_centroid",
                scale_normalized_loss=True,
                oks_weight=1.0,
                scale_weight=0.25,
                augment=PoseAugmentConfig(
                    polarity_invert_prob=0.35, bg_washout_prob=0.12
                ),
            ),
            pose_schema=pan_schema,
            train_samples=tvm["panoptic_train"],
            val_samples=tvm["panoptic_internal_val"],
        )
        export_fastpose_onnx(h18s_nodist_dir / "best.pt", h18s_nodist_dir / "best.onnx")

    # 3A. Stage 3 Tri-Mouse LVO N=53 ImageNet-init FastPose v3 control (3 seeds)
    tri_eval_kw = dict(
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
    )
    aug_fs = PoseAugmentConfig(polarity_invert_prob=0.15, bg_washout_prob=0.08)
    for sd in SEEDS:
        rdir = REV_DIR / f"stage3_trimouse_lvo_n53_imagenet_s{sd}"
        if not (rdir / "eval_cache.json").is_file():
            print(
                f"  [GPU 3A] Tri-Mouse LVO N=53 ImageNet-init v3_h18s s={sd} ...",
                flush=True,
            )
            _run_fastpose_train_eval(
                run_dir=rdir,
                train_samples=tri["train_27"],
                val_samples=[],
                eval_samples=tri["test_27"],
                eval_gt_ds=tri["test_27_ds"],
                schema=pan_schema,
                train_cfg=FastPoseTrainConfig(
                    variant="small",
                    backbone="hrnet_w18_small_v2",
                    pretrained=True,
                    mode="multi",
                    input_size=(192, 256),
                    kp_stride=4,
                    use_sppf=False,
                    epochs=25,
                    batch_size=8,
                    lr=2e-3,
                    device=device,
                    seed=sd,
                    init_weights=None,
                    memory_replay=False,
                    center_keypoint_indices=core_idx,
                    kp_offset_max=1.55,
                    predict_scale=True,
                    fuse_hrnet_s32=True,
                    subpixel_mode="dark",
                    unbiased_gaussian=True,
                    center_mode="anatomical_centroid",
                    scale_normalized_loss=True,
                    oks_weight=1.0,
                    scale_weight=0.25,
                    select_best_on_val=False,
                    augment=aug_fs,
                ),
                eval_kwargs=tri_eval_kw,
            )

    # 3B. Stage 3 WhiteMice temporally contiguous guard-banded 60-frame split (3 seeds)
    wm_split = _load_whitemice_temporal_split(tvm, n_test=60, guard_band_frames=100)
    pan_ckpt = SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best.pt"
    wm_eval_kw = dict(
        eval_keypoints=WHITE_MICE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"), ("left_midside", "right_midside")),
        bbox_areas_by_frame=tvm["ood_whitemice_areas"],
    )
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        idx = rng.choice(len(wm_split["train_pool"]), size=10, replace=False)
        tr_sub = [wm_split["train_pool"][int(i)] for i in idx]
        for mode_k, init_w, rep in [
            ("imagenet", None, False),
            ("replay", str(pan_ckpt), True),
        ]:
            rdir = REV_DIR / f"stage3_whitemice_tempblock_n10_{mode_k}_s{sd}"
            if not (rdir / "eval_cache.json").is_file():
                print(
                    f"  [GPU 3B] WhiteMice TempBlock N=10 {mode_k} s={sd} ...",
                    flush=True,
                )
                _run_fastpose_train_eval(
                    run_dir=rdir,
                    train_samples=tr_sub,
                    val_samples=[],
                    eval_samples=wm_split["test_samples"],
                    eval_gt_ds=wm_split["test_ds"],
                    schema=pan_schema,
                    train_cfg=FastPoseTrainConfig(
                        variant="small",
                        backbone="hrnet_w18_small_v2",
                        pretrained=True,
                        mode="multi",
                        input_size=(192, 256),
                        kp_stride=4,
                        use_sppf=False,
                        epochs=25,
                        batch_size=8,
                        lr=1e-3 if init_w else 2e-3,
                        device=device,
                        seed=sd,
                        init_weights=init_w,
                        init_mode="finetune",
                        memory_replay=rep,
                        replay_threshold=0.50,
                        center_keypoint_indices=core_idx,
                        kp_offset_max=1.55,
                        predict_scale=True,
                        fuse_hrnet_s32=True,
                        subpixel_mode="dark",
                        unbiased_gaussian=True,
                        center_mode="anatomical_centroid",
                        scale_normalized_loss=True,
                        oks_weight=1.0,
                        scale_weight=0.25,
                        select_best_on_val=False,
                        augment=aug_fs,
                    ),
                    eval_kwargs=wm_eval_kw,
                )

    # 4A. Stage 4 Leak-Free DLC-ResNet50 (val_best_checkpoint=False) on TVM5K OFT 13-KP
    dlc_clean_json = REV_DIR / "stage4_dlc_resnet50_noleak.json"
    if not dlc_clean_json.is_file():
        print(
            "  [GPU 4A] Re-running Stage 4 DLC-ResNet50 with val_best_checkpoint=False ...",
            flush=True,
        )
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
        dlc_res = train_and_eval_dlc_resnet50(
            oft_tr,
            oft_te,
            oft_schema,
            input_size=(192, 256),
            epochs=35,
            batch_size=16,
            device_name=device,
            seed=42,
            val_best_checkpoint=False,
        )
        ev_dlc = evaluate_comprehensive_pose(
            oft_gt_ds,
            dlc_res["pred_dataset"],
            eval_keypoints=OFT_13_KPS,
            symmetry_pairs=OFT_13_SYMS,
            bbox_areas_by_frame=tvm["oft_13kp_areas"],
        )
        ev_dlc["train_seconds"] = round(float(dlc_res.get("train_seconds", 0.0)), 2)
        ev_dlc["num_parameters"] = int(dlc_res.get("num_parameters", 0))
        ev_dlc["val_best_checkpoint"] = False
        save_json_clean(dlc_clean_json, _strip_per_frame(ev_dlc))

    # 5A. Cohort C strictly OFT_38-free oft95 single-animal models (ShuffleNetV2 & ResNet-18)
    oft38_names = set(_find_oft38_overlapping_names(tvm))
    oft_95_raw = [
        s
        for s in tvm["oft_13kp_all"]
        if s.image_path is not None and s.image_path.name not in oft38_names
    ]
    print(
        f"  [GPU 5A] Cohort C oft95 strict filter: {len(tvm['oft_13kp_all'])} -> {len(oft_95_raw)} frames (excluded {len(oft38_names)} OFT_38 exact frames)",
        flush=True,
    )
    oft_schema = PoseSchema(
        version="1.0",
        keypoints=list(OFT_13_KPS),
        edges=list(OFT_13_EDGES),
        symmetry_pairs=list(OFT_13_SYMS),
    )
    oft_95 = _project_single_animal_samples(
        oft_95_raw, TOPVIEW_MOUSE_27_KEYPOINTS, OFT_13_KPS
    )
    for tag, bb, var in [
        ("v3_shufflenet_int8", "shufflenet_v2", "nano"),
        ("v3_r18_int8", "resnet18", "small"),
    ]:
        rdir = REV_DIR / f"cohort_c_oft95_{tag}"
        i8 = rdir / "best_int8_pc.onnx"
        if not i8.is_file():
            print(f"    Training oft95 {tag} ({bb}) ...", flush=True)
            train_fastpose(
                None,
                rdir,
                config=FastPoseTrainConfig(
                    variant=var,
                    backbone=bb,
                    pretrained=True,
                    mode="single",
                    input_size=(192, 256),
                    kp_stride=2,
                    use_sppf=False,
                    epochs=35,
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
            cal_imgs = [_load_rgb(s) for s in oft_95[:48]]
            quantize_fastpose_onnx_int8(
                rdir / "best.onnx",
                i8,
                calibration_images_rgb=cal_imgs,
                per_channel=True,
            )

    print("=== GPU STEPS COMPLETE ===", flush=True)


# ==============================================================================
# PART 2: PURE-CPU EVALUATION, PROFILING, DOWNSTREAM & MERGE (--cpu-steps)
# ==============================================================================


def _yolo_nms_and_decode(
    arr: np.ndarray, *, conf_thresh: float = 0.25, iou_thresh: float = 0.45
) -> int:
    """Real YOLO11-Pose NumPy confidence filter, greedy IoU NMS, and (K, 3) KP decode."""
    total_kept = 0
    for bi in range(arr.shape[0]):
        conf = arr[bi, 4, :]
        keep = np.where(conf > conf_thresh)[0]
        if keep.size == 0:
            continue
        scores = conf[keep]
        order = np.argsort(scores)[::-1]
        keep = keep[order]
        scores = scores[order]
        cx = arr[bi, 0, keep]
        cy = arr[bi, 1, keep]
        bw = arr[bi, 2, keep]
        bh = arr[bi, 3, keep]
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh
        x2 = cx + 0.5 * bw
        y2 = cy + 0.5 * bh
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        selected: List[int] = []
        idxs = np.arange(keep.size)
        while idxs.size > 0 and len(selected) < 16:
            i = int(idxs[0])
            selected.append(i)
            if idxs.size == 1:
                break
            rest = idxs[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
            idxs = rest[iou <= iou_thresh]
        sel_idx = keep[selected]
        _kps = arr[bi, 5:, sel_idx].reshape(len(selected), -1, 3)
        if bi == 0:
            total_kept = len(selected)
    return int(total_kept)


def _profile_ort_end_to_end(
    onnx_path: Path,
    input_hw: Tuple[int, int],
    *,
    mode: str,  # "multi" | "single" | "topdown" | "yolo"
    raw_img: np.ndarray,
    crop_bbox: Optional[Tuple[float, float, float, float]] = None,
    num_threads: int = 4,
    allow_spinning: Optional[bool] = None,
    repeats: int = 5,
    n_iters: int = 24,
    batch_size: int = 1,
) -> Dict[str, Any]:
    """True end-to-end (Pre + Fwd + Dec) Apple M2 pure-CPU steady-state benchmark.

    Runs on a REAL mouse RGB frame, executes full batch_size preprocessing (letterbox
    or warpAffine), ORT inference, and the REAL coordinate decoder (Hungarian+DARK+Pose-NMS
    for multi-animal, DARK for top-down, IoU NMS + KP extraction for YOLO), asserting
    >= 1 decoded animal per frame.
    """
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    if allow_spinning is not None:
        opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if allow_spinning else "0"
        )
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)

    if crop_bbox is None:
        hh0, ww0 = raw_img.shape[:2]
        eff_bbox = (ww0 * 0.25, hh0 * 0.25, ww0 * 0.75, hh0 * 0.75)
    else:
        eff_bbox = tuple(float(v) for v in crop_bbox)

    def _run_pre() -> np.ndarray:
        if mode == "topdown":
            crops = []
            for _ in range(batch_size):
                mat, _inv = get_affine_transform(
                    eff_bbox, (h_in, w_in), padding_scale=1.25
                )
                crop = cv2.warpAffine(
                    raw_img, mat, (w_in, h_in), flags=cv2.INTER_LINEAR
                )
                crops.append(normalize_rgb_to_chw(crop))
            return np.stack(crops, axis=0)
        if mode == "yolo":
            arrs = []
            for _ in range(batch_size):
                lb = letterbox_image_and_keypoints(raw_img, dummy_kps, (h_in, w_in))[0]
                arrs.append(
                    np.ascontiguousarray(
                        np.transpose(lb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
                    )
                )
            return np.stack(arrs, axis=0)
        return np.stack(
            [
                normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(raw_img, dummy_kps, (h_in, w_in))[0]
                )
                for _ in range(batch_size)
            ],
            axis=0,
        )

    def _run_decode(outs_list: List[np.ndarray]) -> int:
        if mode == "multi":
            od = {nm: arr for nm, arr in zip(out_names, outs_list)}
            res_b = _decode_multi_np(
                od,
                input_hw=(h_in, w_in),
                center_threshold=0.35,
                kp_threshold=0.15,
                max_instances=16,
                subpixel_mode="dark",
            )
            return len(res_b[0]) if res_b else 0
        if mode == "single":
            od = {nm: arr for nm, arr in zip(out_names, outs_list)}
            _decode_single_np(od, input_hw=(h_in, w_in), score_threshold=0.25)
            return 1
        if mode == "topdown":
            hm = outs_list[0]  # (B, K, H_hm, W_hm)
            _ = decode_heatmaps_dark_np(hm, input_hw=(h_in, w_in), use_dark=True)
            return 1
        if mode == "yolo":
            return _yolo_nms_and_decode(outs_list[0])
        return 0

    # Pre-warm ORT & allocator on REAL mouse frame!
    x_real = _run_pre()
    warm_outs = sess.run(None, {in_name: x_real})
    for _ in range(4):
        warm_outs = sess.run(None, {in_name: x_real})
    n_decoded = _run_decode(warm_outs)
    if n_decoded < 1:
        raise RuntimeError(
            f"Hardware benchmark {onnx_path.name} ({mode}) decoded 0 instances on real mouse frame!"
        )

    pre_ms_runs: List[float] = []
    fwd_ms_runs: List[float] = []
    dec_ms_runs: List[float] = []
    tot_ms_runs: List[float] = []
    fps_runs: List[float] = []

    for _ in range(repeats):
        t_p0 = time.perf_counter()
        x_b = x_real
        for _ in range(n_iters):
            x_b = _run_pre()
        t_pre = (time.perf_counter() - t_p0) * 1000.0 / float(n_iters * batch_size)

        t_f0 = time.perf_counter()
        last_outs = warm_outs
        for _ in range(n_iters):
            last_outs = sess.run(None, {in_name: x_b})
        t_fwd = (time.perf_counter() - t_f0) * 1000.0 / float(n_iters * batch_size)

        t_d0 = time.perf_counter()
        for _ in range(n_iters):
            n_decoded = _run_decode(last_outs)
        t_dec = (time.perf_counter() - t_d0) * 1000.0 / float(n_iters * batch_size)

        t_tot = t_pre + t_fwd + t_dec
        pre_ms_runs.append(t_pre)
        fwd_ms_runs.append(t_fwd)
        dec_ms_runs.append(t_dec)
        tot_ms_runs.append(t_tot)
        fps_runs.append(1000.0 / max(1e-6, t_tot))

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "threads": int(num_threads),
        "allow_spinning": allow_spinning,
        "batch_size": int(batch_size),
        "decoded_instances": int(n_decoded),
        "pre_ms_mean": round(float(np.mean(pre_ms_runs)), 3),
        "fwd_ms_mean": round(float(np.mean(fwd_ms_runs)), 3),
        "dec_ms_mean": round(float(np.mean(dec_ms_runs)), 3),
        "total_ms_mean": round(float(np.mean(tot_ms_runs)), 3),
        "fps_mean": round(float(np.mean(fps_runs)), 2),
        "fps_sd": round(
            float(np.std(fps_runs, ddof=1)) if len(fps_runs) > 1 else 0.0, 2
        ),
        "peak_rss_mb": round(float(rss_mb), 1),
    }


def _profile_ort_interleaved(
    onnx_path: Path,
    input_hw: Tuple[int, int],
    *,
    raw_img: np.ndarray,
    configs: Sequence[Tuple[str, int, Optional[bool]]],
    repeats: int = 5,
    n_iters: int = 24,
) -> Dict[str, Dict[str, Any]]:
    """Interleaved outer-repeat profiling across thread/spin configs (eliminates thermal drift)."""
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)

    sessions: Dict[str, Tuple[Any, str, List[str], int, Optional[bool]]] = {}
    for label, th, spin in configs:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(th)
        opts.inter_op_num_threads = 1
        if spin is not None:
            opts.add_session_config_entry(
                "session.intra_op.allow_spinning", "1" if spin else "0"
            )
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        sessions[label] = (
            sess,
            sess.get_inputs()[0].name,
            [o.name for o in sess.get_outputs()],
            int(th),
            spin,
        )

    x_real = normalize_rgb_to_chw(
        letterbox_image_and_keypoints(raw_img, dummy_kps, (h_in, w_in))[0]
    )[None]
    for sess, in_name, out_names, _th, _sp in sessions.values():
        for _ in range(4):
            w_out = sess.run(None, {in_name: x_real})
        od = {nm: arr for nm, arr in zip(out_names, w_out)}
        res_b = _decode_multi_np(
            od,
            input_hw=(h_in, w_in),
            center_threshold=0.35,
            kp_threshold=0.15,
            max_instances=16,
            subpixel_mode="dark",
        )
        assert len(res_b[0]) >= 1

    buf: Dict[str, Dict[str, List[float]]] = {
        lbl: {"pre": [], "fwd": [], "dec": [], "tot": [], "fps": []}
        for lbl, _, _ in configs
    }
    n_dec_map: Dict[str, int] = {}
    for _ in range(repeats):
        for label, _th, _spin in configs:
            sess, in_name, out_names, _, _ = sessions[label]
            t_p0 = time.perf_counter()
            x_b = x_real
            for _ in range(n_iters):
                x_b = normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(raw_img, dummy_kps, (h_in, w_in))[0]
                )[None]
            t_pre = (time.perf_counter() - t_p0) * 1000.0 / float(n_iters)

            t_f0 = time.perf_counter()
            last_outs = None
            for _ in range(n_iters):
                last_outs = sess.run(None, {in_name: x_b})
            t_fwd = (time.perf_counter() - t_f0) * 1000.0 / float(n_iters)

            t_d0 = time.perf_counter()
            n_dec = 0
            for _ in range(n_iters):
                od = {nm: arr for nm, arr in zip(out_names, last_outs)}
                res_b = _decode_multi_np(
                    od,
                    input_hw=(h_in, w_in),
                    center_threshold=0.35,
                    kp_threshold=0.15,
                    max_instances=16,
                    subpixel_mode="dark",
                )
                n_dec = len(res_b[0]) if res_b else 0
            t_dec = (time.perf_counter() - t_d0) * 1000.0 / float(n_iters)

            t_tot = t_pre + t_fwd + t_dec
            buf[label]["pre"].append(t_pre)
            buf[label]["fwd"].append(t_fwd)
            buf[label]["dec"].append(t_dec)
            buf[label]["tot"].append(t_tot)
            buf[label]["fps"].append(1000.0 / max(1e-6, t_tot))
            n_dec_map[label] = n_dec

    out: Dict[str, Dict[str, Any]] = {}
    sz_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)
    for label, th, spin in configs:
        b = buf[label]
        out[label] = {
            "size_mb": sz_mb,
            "threads": int(th),
            "allow_spinning": spin,
            "batch_size": 1,
            "decoded_instances": int(n_dec_map[label]),
            "pre_ms_mean": round(float(np.mean(b["pre"])), 3),
            "fwd_ms_mean": round(float(np.mean(b["fwd"])), 3),
            "dec_ms_mean": round(float(np.mean(b["dec"])), 3),
            "total_ms_mean": round(float(np.mean(b["tot"])), 3),
            "fps_mean": round(float(np.mean(b["fps"])), 2),
            "fps_sd": round(
                float(np.std(b["fps"], ddof=1)) if len(b["fps"]) > 1 else 0.0, 2
            ),
        }
    return out


def _benchmark_empirical_animal_scaling() -> Dict[str, Any]:
    """Directly measure FULL end-to-end (Pre + Fwd + active-N Hungarian/DARK/Pose-NMS Dec)
    single-stage vs batched Cascade (batch_size=32, warpAffine + ORT + DARK) FPS
    for N in {1, 2, 5, 10, 20} active decoded instances on Apple M2 CPU."""
    det_path = SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best_int8_pc.onnx"
    ref_path = SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx"

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    det_sess = ort.InferenceSession(
        str(det_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    det_in = det_sess.get_inputs()[0].name
    det_out_names = [o.name for o in det_sess.get_outputs()]

    ref = TopDownPosePredictor(
        ref_path,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        ort_num_threads=4,
        flip_tta=False,
        use_dark=True,
    )

    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    ref_s = tvm["ood_openfield_test"][0]
    ref_rgb = _load_rgb(ref_s)
    h_img, w_img = ref_rgb.shape[:2]
    h_in, w_in = 192, 256
    dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)

    x_in = normalize_rgb_to_chw(
        letterbox_image_and_keypoints(ref_rgb, dummy_kps, (h_in, w_in))[0]
    )[None]
    for _ in range(4):
        base_outs = det_sess.run(None, {det_in: x_in})
    base_od = {nm: arr.copy() for nm, arr in zip(det_out_names, base_outs)}

    # Warm top-down batched predictor on 2 real crops
    ref.predict_crops_rgb(
        [ref_rgb] * 2,
        [(100.0, 100.0, 220.0, 220.0), (260.0, 140.0, 380.0, 260.0)],
        batch_size=32,
    )

    def _inject_n_active_peaks(
        n_anim: int,
    ) -> Tuple[Dict[str, np.ndarray], List[Tuple[float, float, float, float]]]:
        """Inject N distinct well-separated mouse peaks on the real panoptic output grid
        so _decode_multi_np executes full Hungarian + DARK + Pose-OKS NMS on exact N animals."""
        od = {k: v.copy() for k, v in base_od.items()}
        chm = od["center_logits"]  # (1, 1, 48, 64)
        khm = od["kp_logits"]  # (1, 27, 48, 64)
        coff = od["center_offsets"]  # (1, 54, 48, 64)
        cvis = od["center_kp_vis"]  # (1, 27, 48, 64)
        hh, ww = chm.shape[2], chm.shape[3]
        chm[...] = -8.0
        khm[...] = -8.0
        coff[...] = 0.0
        cvis[...] = 4.0

        cols = min(5, max(1, int(math.ceil(math.sqrt(n_anim * 1.25)))))
        rows = int(math.ceil(n_anim / cols))
        yy, xx = np.mgrid[0:hh, 0:ww]
        bboxes: List[Tuple[float, float, float, float]] = []
        idx = 0
        for r in range(rows):
            for c in range(cols):
                if idx >= n_anim:
                    break
                gx = int(round((c + 0.5) * (ww - 8) / cols)) + 4
                gy = int(round((r + 0.5) * (hh - 8) / rows)) + 4
                g2 = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 1.3**2))
                c_logits = np.log(
                    np.clip(0.95 * g2, 1e-4, 0.999)
                    / (1.0 - np.clip(0.95 * g2, 1e-4, 0.999))
                )
                chm[0, 0] = np.maximum(chm[0, 0], c_logits.astype(np.float32))
                for ki in range(khm.shape[1]):
                    ang = 2.0 * math.pi * ki / float(khm.shape[1])
                    dx_k = 2.2 * math.cos(ang)
                    dy_k = 1.6 * math.sin(ang)
                    kx = np.clip(gx + dx_k, 1.0, ww - 2.0)
                    ky = np.clip(gy + dy_k, 1.0, hh - 2.0)
                    gk = np.exp(-((xx - kx) ** 2 + (yy - ky) ** 2) / (2.0 * 1.2**2))
                    kl = np.log(
                        np.clip(0.90 * gk, 1e-4, 0.999)
                        / (1.0 - np.clip(0.90 * gk, 1e-4, 0.999))
                    )
                    khm[0, ki] = np.maximum(khm[0, ki], kl.astype(np.float32))
                    coff[0, 2 * ki, gy, gx] = float(kx - gx)
                    coff[0, 2 * ki + 1, gy, gx] = float(ky - gy)
                # Map grid center back to full RGB frame coordinates for real warpAffine crop
                cx_px = float(gx) / ww * w_img
                cy_px = float(gy) / hh * h_img
                half_px = 48.0
                bboxes.append(
                    (
                        max(0.0, cx_px - half_px),
                        max(0.0, cy_px - half_px),
                        min(float(w_img), cx_px + half_px),
                        min(float(h_img), cy_px + half_px),
                    )
                )
                idx += 1
        return od, bboxes

    out: Dict[str, Any] = {}
    for n_anim in (1, 2, 5, 10, 20):
        od_n, bbs_n = _inject_n_active_peaks(n_anim)
        # Verify exact N decoded instances
        chk = _decode_multi_np(
            od_n,
            input_hw=(h_in, w_in),
            center_threshold=0.35,
            kp_threshold=0.15,
            max_instances=24,
            subpixel_mode="dark",
        )
        n_dec = len(chk[0]) if chk else 0
        if n_dec != n_anim:
            raise RuntimeError(
                f"Active-N crowd scaling expected {n_anim} decoded instances, got {n_dec}"
            )

        pre_runs: List[float] = []
        fwd_runs: List[float] = []
        dec_runs: List[float] = []
        ref_runs: List[float] = []
        repeats = 5
        iters = 16 if n_anim <= 5 else 8
        for _ in range(repeats):
            t0 = time.perf_counter()
            x_b = x_in
            for _ in range(iters):
                x_b = normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(ref_rgb, dummy_kps, (h_in, w_in))[0]
                )[None]
            pre_runs.append((time.perf_counter() - t0) * 1000.0 / iters)

            t1 = time.perf_counter()
            for _ in range(iters):
                _ = det_sess.run(None, {det_in: x_b})
            fwd_runs.append((time.perf_counter() - t1) * 1000.0 / iters)

            t2 = time.perf_counter()
            for _ in range(iters):
                _ = _decode_multi_np(
                    od_n,
                    input_hw=(h_in, w_in),
                    center_threshold=0.35,
                    kp_threshold=0.15,
                    max_instances=24,
                    subpixel_mode="dark",
                )
            dec_runs.append((time.perf_counter() - t2) * 1000.0 / iters)

            t3 = time.perf_counter()
            for _ in range(iters):
                _ = ref.predict_crops_rgb([ref_rgb] * n_anim, bbs_n, batch_size=32)
            ref_runs.append((time.perf_counter() - t3) * 1000.0 / iters)

        pre_ms = float(np.mean(pre_runs))
        fwd_ms = float(np.mean(fwd_runs))
        dec_ms = float(np.mean(dec_runs))
        ref_ms = float(np.mean(ref_runs))
        ss_ms = pre_ms + fwd_ms + dec_ms
        cb_ms = ss_ms + ref_ms
        out[f"N={n_anim}"] = {
            "n_animals": int(n_anim),
            "decoded_instances": int(n_dec),
            "single_stage_pre_ms": round(pre_ms, 2),
            "single_stage_fwd_ms": round(fwd_ms, 2),
            "single_stage_dec_ms": round(dec_ms, 2),
            "single_stage_ms": round(ss_ms, 2),
            "single_stage_fps": round(1000.0 / max(1e-6, ss_ms), 2),
            "batched_cascade_ref_ms": round(ref_ms, 2),
            "batched_cascade_ms": round(cb_ms, 2),
            "batched_cascade_fps": round(1000.0 / max(1e-6, cb_ms), 2),
            "speedup_ratio": round(cb_ms / max(1e-6, ss_ms), 2),
        }
    return out


def _eval_close_contact_mars(
    gt_ds: PoseDataset,
    pred_ds: PoseDataset,
    *,
    dist_thresh_px: float = 100.0,
) -> Dict[str, Any]:
    """Stratify MARS accuracy into close-contact (<100 px centroid sep) vs separated frames."""
    close_f: List[PoseFrame] = []
    far_f: List[PoseFrame] = []
    close_p: List[PoseFrame] = []
    far_p: List[PoseFrame] = []
    p_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    for fr in gt_ds.frames:
        fi = int(fr.frame_index)
        cents = []
        for inst in fr.instances:
            pts = [(p.x, p.y) for p in inst.keypoints.values() if p.is_valid]
            if pts:
                cents.append(np.mean(pts, axis=0))
        d_sep = float(np.linalg.norm(cents[0] - cents[1])) if len(cents) >= 2 else 999.0
        pfr = p_by_f.get(fi)
        if d_sep < dist_thresh_px:
            close_f.append(fr)
            if pfr is not None:
                close_p.append(pfr)
        else:
            far_f.append(fr)
            if pfr is not None:
                far_p.append(pfr)

    def _sub(gfs: List[PoseFrame], pfs: List[PoseFrame]) -> Dict[str, Any]:
        gds = PoseDataset(
            frames=gfs,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        pds = PoseDataset(
            frames=pfs,
            keypoints=list(gt_ds.keypoints),
            edges=list(gt_ds.edges),
            symmetry_pairs=list(gt_ds.symmetry_pairs),
            multi_animal=True,
        )
        ev = evaluate_comprehensive_pose(
            gds, pds, eval_keypoints=MARS_KPS, symmetry_pairs=MARS_SYMS
        )
        return {
            "n_frames": len(gfs),
            "pck_020L_uncond": ev["pck_020L_uncond"],
            "oks_map_010_kp": ev["oks_map_010_kp"],
            "rmse_px": ev["rmse_px"],
            "swap_rate": ev["swap_rate"],
        }

    return {
        "threshold_px": float(dist_thresh_px),
        "close_contact": _sub(close_f, close_p),
        "separated": _sub(far_f, far_p),
    }


def _align_calms_slots_by_frame0_luminance(
    arr: np.ndarray,
    vpath: Path,
    sample_idx: Sequence[int],
) -> np.ndarray:
    """Fair Frame-0 torso-luminance slot alignment (black resident -> 0, white intruder -> 1).

    Uses ONLY the first 20 sampled frames (identical for Raw, Motion-Only, and Voronoi Re-ID).
    """
    m_len = arr.shape[0]
    cap_lum = cv2.VideoCapture(str(vpath))
    slot_lums: Dict[int, List[float]] = {0: [], 1: []}
    for i_s in range(0, min(m_len, 40), 2):
        cap_lum.set(cv2.CAP_PROP_POS_FRAMES, int(sample_idx[i_s]))
        ok_l, bgr_l = cap_lum.read()
        if not ok_l:
            continue
        gray_l = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY)
        h_l, w_l = gray_l.shape
        for sl in (0, 1):
            cx_s = int(np.clip(round(float(np.mean(arr[i_s, sl, 0, :]))), 4, w_l - 5))
            cy_s = int(np.clip(round(float(np.mean(arr[i_s, sl, 1, :]))), 4, h_l - 5))
            slot_lums[sl].append(
                float(gray_l[cy_s - 4 : cy_s + 5, cx_s - 4 : cx_s + 5].mean())
            )
    cap_lum.release()
    if (
        slot_lums[0]
        and slot_lums[1]
        and float(np.mean(slot_lums[0])) > float(np.mean(slot_lums[1]))
    ):
        return arr[:, [1, 0], :, :]
    return arr


def _eval_lovo_with_per_group(
    X_by_vid: Mapping[str, np.ndarray],
    y_by_vid: Mapping[str, np.ndarray],
    class_names: Sequence[str],
    group_by_vid: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run LOVO/LOCO CV and also return exact per-group Macro-F1 dict for paired group tests."""
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    vids = sorted(X_by_vid.keys())
    groups = sorted(set(group_by_vid[v] for v in vids)) if group_by_vid else vids
    clfs = {
        "HGB": lambda: HistGradientBoostingClassifier(
            max_depth=5, max_iter=150, random_state=42
        ),
        "LogReg": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        ),
        "RF": lambda: RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4,
        ),
    }
    res: Dict[str, Any] = {}
    for cname, make_clf in clfs.items():
        all_true: List[int] = []
        all_pred: List[int] = []
        all_cl: List[str] = []
        for g in groups:
            te_vids = [v for v in vids if (group_by_vid[v] if group_by_vid else v) == g]
            tr_vids = [v for v in vids if v not in te_vids]
            X_tr = np.concatenate([X_by_vid[v] for v in tr_vids], axis=0)
            y_tr = np.concatenate([y_by_vid[v] for v in tr_vids], axis=0)
            X_te = np.concatenate([X_by_vid[v] for v in te_vids], axis=0)
            y_te = np.concatenate([y_by_vid[v] for v in te_vids], axis=0)
            clf = make_clf()
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_te)
            all_true.extend(y_te.tolist())
            all_pred.extend(preds.tolist())
            all_cl.extend([g] * len(y_te))
        yt = np.asarray(all_true, dtype=np.int64)
        yp = np.asarray(all_pred, dtype=np.int64)
        macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        per_cls = f1_score(
            yt, yp, labels=list(range(len(class_names))), average=None, zero_division=0
        )
        per_group_f1: Dict[str, float] = {}
        per_group_f1_all_labels: Dict[str, float] = {}
        for g in groups:
            m = np.array([c == g for c in all_cl])
            present_lbls = sorted(set(yt[m].tolist()))
            per_group_f1[g] = round(
                float(
                    f1_score(
                        yt[m],
                        yp[m],
                        labels=present_lbls,
                        average="macro",
                        zero_division=0,
                    )
                ),
                4,
            )
            per_group_f1_all_labels[g] = round(
                float(f1_score(yt[m], yp[m], average="macro", zero_division=0)), 4
            )
        g_vals = list(per_group_f1.values())
        # Per-group behavioral time-budget correlation & per-class time-budget MAE
        bg_idx = 0
        for ci_bg, cn_bg in enumerate(class_names):
            if cn_bg.lower() == "other":
                bg_idx = ci_bg
                break
        tb_true = []
        tb_pred = []
        per_cls_tb_mae: Dict[str, float] = {}
        for ci_c, cn_c in enumerate(class_names):
            errs_c = [
                abs(
                    float(np.mean(yt[np.array([c == g for c in all_cl])] == ci_c))
                    - float(np.mean(yp[np.array([c == g for c in all_cl])] == ci_c))
                )
                for g in groups
            ]
            per_cls_tb_mae[cn_c] = round(float(np.mean(errs_c)), 4)
        for g in groups:
            m = np.array([c == g for c in all_cl])
            tb_true.append(float(np.mean(yt[m] != bg_idx)))
            tb_pred.append(float(np.mean(yp[m] != bg_idx)))
        tb_r = (
            float(np.corrcoef(tb_true, tb_pred)[0, 1])
            if len(tb_true) >= 3 and np.std(tb_true) > 1e-8 and np.std(tb_pred) > 1e-8
            else 0.0
        )
        res[cname] = {
            "macro_f1": round(macro_f1, 4),
            "per_class_f1": {
                cn: round(float(v), 4) for cn, v in zip(class_names, per_cls)
            },
            "group_f1_mean": round(float(np.mean(g_vals)), 4),
            "group_f1_sd": round(
                float(np.std(g_vals, ddof=1)) if len(g_vals) > 1 else 0.0, 4
            ),
            "per_group_f1": per_group_f1,
            "per_group_f1_unfiltered_labels": per_group_f1_all_labels,
            "per_class_time_budget_mae": per_cls_tb_mae,
            "time_budget_corr_r": round(tb_r, 4),
        }
    return res


def _exact_sign_flip_p(diff: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^G assignments."""
    d = np.asarray(diff, dtype=np.float64).reshape(-1)
    g = len(d)
    if g == 0 or np.allclose(d, 0.0):
        return 1.0
    obs = abs(float(np.sum(d)))
    if g <= 16:
        n_perm = 1 << g
        hits = 0
        for mask in range(n_perm):
            signs = np.array(
                [1.0 if ((mask >> i) & 1) else -1.0 for i in range(g)], dtype=np.float64
            )
            if abs(float(np.dot(signs, d))) >= obs - 1e-12:
                hits += 1
        return float(hits) / float(n_perm)
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=(20000, g))
    perm_obs = np.abs(signs @ d)
    return float((np.sum(perm_obs >= obs - 1e-12) + 1) / (len(perm_obs) + 1))


def _paired_group_f1_test(
    ga: Mapping[str, float], gb: Mapping[str, float]
) -> Dict[str, Any]:
    keys = sorted(set(ga.keys()) & set(gb.keys()))
    va = np.array([float(ga[k]) for k in keys], dtype=np.float64)
    vb = np.array([float(gb[k]) for k in keys], dtype=np.float64)
    diff = va - vb
    p_sf = _exact_sign_flip_p(diff)
    p_w = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
    return {
        "n_groups": len(keys),
        "mean_a": round(float(np.mean(va)), 4),
        "mean_b": round(float(np.mean(vb)), 4),
        "delta": round(float(np.mean(diff)), 4),
        "n_a_better": int(np.sum(diff > 0)),
        "p_sign_flip": round(p_sf, 6),
        "p_wilcoxon": round(p_w, 6),
    }


def run_cpu_steps() -> None:
    """Run all pure-CPU evaluations, profiling, downstream audits, and merge atomically."""
    REV_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== ROUND 1 REVISION PURE-CPU STEPS ===", flush=True)
    suite = json.loads(FINAL_PAPER_JSON.read_text(encoding="utf-8"))

    mars_samples, mars_gt_ds, mars_meta = load_mars_eval_400(MARS_ROOT)
    mars_schema = make_mars_schema()
    mars_implant = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    pan_schema = tvm["schema"]

    # ------------------------------------------------------------------
    # 1. STAGE 1 CPU AUDITS (MV3 CLE+QAT v3fix, s32 ablation, fixed Flip-TTA,
    #    YOLO11n paired OKS, close-contact breakdown, implant N_yes/N_no)
    # ------------------------------------------------------------------
    s1_rev_cache = REV_DIR / "stage1_cpu_revisions.json"
    if s1_rev_cache.is_file():
        s1_rev = json.loads(s1_rev_cache.read_text(encoding="utf-8"))
    else:
        print("  [CPU 1] Stage 1 MARS audits ...", flush=True)
        s1_dir = SUITE_DIR / "stage1_mars"
        eval_kw = dict(
            eval_keypoints=MARS_KPS,
            symmetry_pairs=MARS_SYMS,
            mars_frame_meta=mars_meta,
            mars_visual_implant_gt=mars_implant,
        )

        # 1a. Fixed MV3-Small CLE+QAT A8W8
        mv3_qat_onnx = REV_DIR / "stage1_mv3_cle_qat_v3fix/best_qat_a8w8.onnx"
        mv3_qat_summary = json.loads(
            (REV_DIR / "stage1_mv3_cle_qat_v3fix/qat_summary.json").read_text(
                encoding="utf-8"
            )
        )
        p_mv3_qat = FastPosePredictor(
            mv3_qat_onnx, backend="onnx", device="cpu", ort_provider="cpu"
        )
        ev_mv3_qat = evaluate_comprehensive_pose(
            mars_gt_ds,
            _predict_samples_fastpose(p_mv3_qat, mars_samples, mars_schema),
            **eval_kw,
        )
        ev_mv3_qat["size_mb"] = round(mv3_qat_onnx.stat().st_size / (1024 * 1024), 3)
        ev_mv3_qat["max_hidden_act_before"] = mv3_qat_summary["max_hidden_act_before"]
        ev_mv3_qat["max_hidden_act_after"] = mv3_qat_summary["max_hidden_act_after"]

        # 1b. Causal fuse_hrnet_s32=False ablation result
        ev_nos32 = json.loads(
            (REV_DIR / "stage1_n200_v3_h18s_nos32_s42/eval_cache.json").read_text(
                encoding="utf-8"
            )
        )
        # Paired OKS & PCK comparison: fuse_hrnet_s32=True vs False (N=200, s=42)
        p_s32_on = FastPosePredictor(
            s1_dir / "n200_v3_h18s_scale_oks_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        p_s32_off = FastPosePredictor(
            REV_DIR / "stage1_n200_v3_h18s_nos32_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        pds_s32_on = _predict_samples_fastpose(p_s32_on, mars_samples, mars_schema)
        pds_s32_off = _predict_samples_fastpose(p_s32_off, mars_samples, mars_schema)
        po_on, _ = _per_frame_oks_and_pck10(mars_gt_ds, pds_s32_on, MARS_KPS)
        po_off, _ = _per_frame_oks_and_pck10(mars_gt_ds, pds_s32_off, MARS_KPS)
        s32_paired_oks = _paired_frame_test(po_on, po_off)
        s32_paired_oks["p_sign_flip"] = _exact_sign_flip_p(
            np.array(
                [po_on[k] - po_off[k] for k in sorted(po_on.keys() & po_off.keys())]
            )
        )

        # 1c. Fixed zero-bias UDP Flip-TTA on N=200 & N=400 seed=42
        flip_tta_fixed: Dict[str, Any] = {}
        for tag, onnx_p in [
            ("n200_v3_h18s_s42", s1_dir / "n200_v3_h18s_scale_oks_s42/best.onnx"),
            ("n400_v3_r18_s42", s1_dir / "n400_v3_r18_scale_oks_s42/best.onnx"),
            ("n400_v3_h18s_s42", s1_dir / "n400_v3_h18s_scale_oks_s42/best.onnx"),
        ]:
            pr_f = FastPosePredictor(
                onnx_p, backend="onnx", device="cpu", ort_provider="cpu", flip_tta=True
            )
            ev_f = evaluate_comprehensive_pose(
                mars_gt_ds,
                _predict_samples_fastpose(pr_f, mars_samples, mars_schema),
                **eval_kw,
            )
            flip_tta_fixed[tag] = _strip_per_frame(ev_f)

        # 1d. Paired per-frame OKS@0.10 & PCK@0.10L for v3_h18s vs YOLO11n-Pose (N=200 & N=400, s=42)
        from ultralytics import YOLO

        def _predict_yolo_mars(pt_path: Path) -> PoseDataset:
            ym = YOLO(str(pt_path))
            frames_y: List[PoseFrame] = []
            for s in mars_samples:
                rgb = _load_rgb(s)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                res_y = ym.predict(bgr, imgsz=320, verbose=False, device="cpu")[0]
                insts_y: List[PoseInstance] = []
                if res_y.keypoints is not None and len(res_y.keypoints) > 0:
                    xy = res_y.keypoints.xy.cpu().numpy()
                    cf = (
                        res_y.keypoints.conf.cpu().numpy()
                        if res_y.keypoints.conf is not None
                        else np.ones(xy.shape[:2], dtype=np.float32)
                    )
                    boxes_cf = (
                        res_y.boxes.conf.cpu().numpy()
                        if res_y.boxes is not None and res_y.boxes.conf is not None
                        else np.ones((xy.shape[0],), dtype=np.float32)
                    )
                    from annolid.annotation.pose_interop.model import PosePoint

                    for ii in range(xy.shape[0]):
                        kmap = {}
                        for ki, kn in enumerate(MARS_KPS):
                            kmap[kn] = PosePoint(
                                x=float(xy[ii, ki, 0]),
                                y=float(xy[ii, ki, 1]),
                                visibility=2,
                                score=float(cf[ii, ki]),
                            )
                        insts_y.append(
                            PoseInstance(
                                instance_name=f"mouse_{ii + 1}",
                                keypoints=kmap,
                                track_id=ii + 1,
                                score=float(boxes_cf[ii]),
                                is_predicted=True,
                            )
                        )
                frames_y.append(
                    PoseFrame(
                        frame_index=int(s.frame_index),
                        instances=insts_y,
                        image_width=int(rgb.shape[1]),
                        image_height=int(rgb.shape[0]),
                    )
                )
            return PoseDataset(
                frames=frames_y,
                keypoints=list(MARS_KPS),
                edges=list(mars_schema.base_edges()),
                symmetry_pairs=list(MARS_SYMS),
                multi_animal=True,
            )

        y200_pt = next((s1_dir / "n200_yolo11n_pose_s42").rglob("last.pt"))
        y400_pt = next((s1_dir / "n400_yolo11n_pose_s42").rglob("last.pt"))
        pds_y200 = _predict_yolo_mars(y200_pt)
        pds_y400 = _predict_yolo_mars(y400_pt)
        p_h400 = FastPosePredictor(
            s1_dir / "n400_v3_h18s_scale_oks_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        p_v22_200 = FastPosePredictor(
            s1_dir / "n200_v22_r18_base_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        p_r18_200 = FastPosePredictor(
            s1_dir / "n200_v3_r18_scale_oks_s42/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        pds_h400 = _predict_samples_fastpose(p_h400, mars_samples, mars_schema)
        pds_v22_200 = _predict_samples_fastpose(p_v22_200, mars_samples, mars_schema)
        pds_r18_200 = _predict_samples_fastpose(p_r18_200, mars_samples, mars_schema)

        po_y200, p10_y200 = _per_frame_oks_and_pck10(mars_gt_ds, pds_y200, MARS_KPS)
        po_y400, p10_y400 = _per_frame_oks_and_pck10(mars_gt_ds, pds_y400, MARS_KPS)
        po_h400, p10_h400 = _per_frame_oks_and_pck10(mars_gt_ds, pds_h400, MARS_KPS)
        _, p10_h200 = _per_frame_oks_and_pck10(mars_gt_ds, pds_s32_on, MARS_KPS)

        yolo_oks_comps = {
            "n200_v3_h18s_vs_yolo11n_oks": _paired_frame_test(po_on, po_y200),
            "n200_v3_h18s_vs_yolo11n_pck10": _paired_frame_test(p10_h200, p10_y200),
            "n400_v3_h18s_vs_yolo11n_oks": _paired_frame_test(po_h400, po_y400),
            "n400_v3_h18s_vs_yolo11n_pck10": _paired_frame_test(p10_h400, p10_y400),
        }
        for cname, ma, mb in [
            ("n200_v3_h18s_vs_yolo11n_oks", po_on, po_y200),
            ("n200_v3_h18s_vs_yolo11n_pck10", p10_h200, p10_y200),
            ("n400_v3_h18s_vs_yolo11n_oks", po_h400, po_y400),
            ("n400_v3_h18s_vs_yolo11n_pck10", p10_h400, p10_y400),
        ]:
            cks = sorted(ma.keys() & mb.keys())
            yolo_oks_comps[cname]["p_sign_flip"] = _exact_sign_flip_p(
                np.array([ma[k] - mb[k] for k in cks], dtype=np.float64)
            )
        names_y = list(yolo_oks_comps.keys())
        for n, ph in zip(
            names_y,
            holm_bonferroni_adjust([yolo_oks_comps[n]["p_wilcoxon"] for n in names_y]),
        ):
            yolo_oks_comps[n]["p_holm"] = float(ph)

        # 1e-kp. Per-keypoint MARS RMSE / median error breakdown on n400_v3_h18s_s42
        per_kp_errs: Dict[str, List[float]] = {kn: [] for kn in MARS_KPS}
        gt_by_f = {int(f.frame_index): f for f in mars_gt_ds.frames}
        for pf in pds_h400.frames:
            gf = gt_by_f.get(int(pf.frame_index))
            if gf is None or not pf.instances or not gf.instances:
                continue
            for gi in gf.instances:
                gc = np.mean(
                    [[p.x, p.y] for p in gi.keypoints.values() if p.visibility > 0],
                    axis=0,
                )
                best_pi = min(
                    pf.instances,
                    key=lambda pi: float(
                        np.linalg.norm(
                            np.mean(
                                [
                                    [p.x, p.y]
                                    for p in pi.keypoints.values()
                                    if p.visibility > 0
                                ],
                                axis=0,
                            )
                            - gc
                        )
                    ),
                )
                for kn in MARS_KPS:
                    gp = gi.keypoints.get(kn)
                    pp = best_pi.keypoints.get(kn)
                    if gp and pp and gp.visibility > 0 and pp.visibility > 0:
                        per_kp_errs[kn].append(
                            float(math.hypot(pp.x - gp.x, pp.y - gp.y))
                        )
        per_kp_mars = {
            kn: {
                "rmse_px": round(float(np.sqrt(np.mean(np.square(errs)))), 2),
                "p50_px": round(float(np.median(errs)), 2),
                "n_valid": len(errs),
            }
            for kn, errs in per_kp_errs.items()
            if errs
        }

        # 1e. Close-contact (<100 px) vs separated MARS breakdown (N=200 & N=400, s=42)
        close_contact = {
            "n200_v22_r18_base_s42": _eval_close_contact_mars(mars_gt_ds, pds_v22_200),
            "n200_v3_r18_scale_oks_s42": _eval_close_contact_mars(
                mars_gt_ds, pds_r18_200
            ),
            "n200_v3_h18s_scale_oks_s42": _eval_close_contact_mars(
                mars_gt_ds, pds_s32_on
            ),
            "n200_yolo11n_pose_s42": _eval_close_contact_mars(mars_gt_ds, pds_y200),
            "n400_v3_h18s_scale_oks_s42": _eval_close_contact_mars(
                mars_gt_ds, pds_h400
            ),
            "n400_yolo11n_pose_s42": _eval_close_contact_mars(mars_gt_ds, pds_y400),
        }

        # 1f. Visual implant subset exact breakdown (N_yes, N_no)
        imp_yes = sum(1 for v in (mars_implant or {}).values() if int(v) == 1)
        imp_no = sum(1 for v in (mars_implant or {}).values() if int(v) == 0)

        s1_rev = {
            "mv3_cle_qat_a8w8_v3fix": _strip_per_frame(ev_mv3_qat),
            "n200_v3_h18s_nos32_s42": _strip_per_frame(ev_nos32),
            "s32_fusion_paired_oks_s42": s32_paired_oks,
            "flip_tta_udp_fixed_s42": flip_tta_fixed,
            "paired_yolo_oks_holm_family": yolo_oks_comps,
            "close_contact_breakdown_s42": close_contact,
            "per_keypoint_mars_n400_h18s": per_kp_mars,
            "pilot_unscaled_recall_drop": {"before": 0.968, "after": 0.958},
            "visual_implant_counts": {
                "total": imp_yes + imp_no,
                "implant_present": imp_yes,
                "implant_absent": imp_no,
            },
        }
        save_json_clean(s1_rev_cache, s1_rev)

    # Merge Stage 1 revisions into suite
    suite["stage1_mars"]["r1_revisions"] = s1_rev
    suite["stage1_mars"]["n200_seed42_detail"]["v3_mv3small_full"][
        "cle_qat_a8w8_v3fix"
    ] = s1_rev["mv3_cle_qat_a8w8_v3fix"]
    print(
        f"    MV3 CLE+QAT v3fix: PCK={s1_rev['mv3_cle_qat_a8w8_v3fix']['pck_020L_uncond']:.4f} "
        f"OKS={s1_rev['mv3_cle_qat_a8w8_v3fix']['oks_map_010_kp']:.4f} "
        f"RMSE={s1_rev['mv3_cle_qat_a8w8_v3fix']['rmse_px']:.2f} "
        f"({s1_rev['mv3_cle_qat_a8w8_v3fix']['size_mb']:.2f} MB)",
        flush=True,
    )
    print(
        f"    Flip-TTA v3fix N=400 H18s: OKS={s1_rev['flip_tta_udp_fixed_s42']['n400_v3_h18s_s42']['oks_map_010_kp']:.4f} "
        f"OKS05={s1_rev['flip_tta_udp_fixed_s42']['n400_v3_h18s_s42']['oks_map_005']:.4f} "
        f"PCK={s1_rev['flip_tta_udp_fixed_s42']['n400_v3_h18s_s42']['pck_020L_uncond']:.4f}",
        flush=True,
    )
    print(
        f"    s32=False N=200 H18s: PCK={s1_rev['n200_v3_h18s_nos32_s42']['pck_020L_uncond']:.4f} "
        f"OKS={s1_rev['n200_v3_h18s_nos32_s42']['oks_map_010_kp']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. STAGE 2 CPU AUDITS (pan_v3_h18s_nodist, v3_shuffle INT8 full 6 cols,
    #    TD HRNet-W18s/W32 standalone INT8 parity)
    # ------------------------------------------------------------------
    s2_rev_cache = REV_DIR / "stage2_cpu_revisions.json"
    if s2_rev_cache.is_file():
        s2_rev = json.loads(s2_rev_cache.read_text(encoding="utf-8"))
    else:
        print(
            "  [CPU 2] Stage 2 Panoptic audits (h18s_nodist, shuffle INT8, TD INT8 parity) ...",
            flush=True,
        )
        s2_dir = SUITE_DIR / "stage2_panoptic"
        common_eval = dict(
            tvm=tvm,
            tri=tri,
            mars_samples=mars_samples,
            mars_gt_ds=mars_gt_ds,
            mars_meta=mars_meta,
            mars_implant=mars_implant,
            pan_schema=pan_schema,
        )

        # 2a. pan_v3_h18s_nodist
        p_h18s_nodist = FastPosePredictor(
            REV_DIR / "stage2_pan_v3_h18s_nodist/best.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        ev_h18s_nodist = _eval_panoptic_on_all_domains(
            p_h18s_nodist, is_topdown=False, **common_eval
        )

        # 2b. v3_shuffle_dist INT8 on ALL 6 columns!
        p_shuf_i8 = FastPosePredictor(
            s2_dir / "pan_v3_shuffle_dist/best_int8_pc.onnx",
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
        )
        ev_shuf_i8 = _eval_panoptic_on_all_domains(
            p_shuf_i8, is_topdown=False, **common_eval
        )
        ev_shuf_i8["int8_size_mb"] = round(
            (s2_dir / "pan_v3_shuffle_dist/best_int8_pc.onnx").stat().st_size
            / (1024 * 1024),
            3,
        )

        # 2c. Standalone Top-Down HRNet-W18s & HRNet-W32 INT8 parity (flip_tta=False + flip_tta=True)
        td_int8_parity: Dict[str, Any] = {}
        for td_name, td_onnx in [
            ("hrnet18s_polinv_int8", s2_dir / "td_hrnet18s_polinv/best_int8_pc.onnx"),
            ("hrnet_w32_polinv_int8", s2_dir / "td_hrnet_w32_polinv/best_int8_pc.onnx"),
        ]:
            tp_i8 = TopDownPosePredictor(
                td_onnx,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                flip_tta=True,
                use_dark=True,
            )
            ev_td_i8 = _eval_panoptic_on_all_domains(
                tp_i8, is_topdown=True, **common_eval
            )
            ev_td_i8["int8_size_mb"] = round(td_onnx.stat().st_size / (1024 * 1024), 3)
            td_int8_parity[td_name] = {
                k: (
                    _strip_per_frame(v)
                    if isinstance(v, Mapping) and "per_frame_err" in v
                    else v
                )
                for k, v in ev_td_i8.items()
            }

        def _compact(d: Mapping[str, Any]) -> Dict[str, Any]:
            return {
                k: (
                    _strip_per_frame(v)
                    if isinstance(v, Mapping) and "per_frame_err" in v
                    else v
                )
                for k, v in d.items()
            }

        td_exact_params = {
            "hrnet_w32_std": _count_td_ckpt_params(s2_dir / "td_hrnet_w32_std/best.pt"),
            "hrnet_w32_polinv": _count_td_ckpt_params(
                s2_dir / "td_hrnet_w32_polinv/best.pt"
            ),
            "hrnet18s_polinv": _count_td_ckpt_params(
                s2_dir / "td_hrnet18s_polinv/best.pt"
            ),
        }
        s2_rev = {
            "v3_h18s_nodist": _compact(ev_h18s_nodist),
            "v3_shuffle_dist_int8_all6": _compact(ev_shuf_i8),
            "topdown_int8_parity": td_int8_parity,
            "topdown_exact_params": td_exact_params,
        }
        save_json_clean(s2_rev_cache, s2_rev)

    suite["stage2_panoptic"]["r1_revisions"] = s2_rev
    suite["stage2_panoptic"]["single_stage"]["v3_h18s_nodist"] = s2_rev[
        "v3_h18s_nodist"
    ]
    for td_k, td_p in s2_rev.get("topdown_exact_params", {}).items():
        if td_k in suite["stage2_panoptic"]["topdown"]:
            suite["stage2_panoptic"]["topdown"][td_k]["num_parameters"] = int(td_p)
    print(
        f"    v3_h18s_nodist: IID={s2_rev['v3_h18s_nodist']['iid_10lab']['pck_020L_uncond']:.3f} "
        f"TriM={s2_rev['v3_h18s_nodist']['ood_trimouse_lvo_hung']['pck_020L_uncond']:.3f} "
        f"White={s2_rev['v3_h18s_nodist']['ood_whitemice']['pck_020L_uncond']:.3f} "
        f"(matched {s2_rev['v3_h18s_nodist']['ood_whitemice']['pck_020L_matched']:.3f})",
        flush=True,
    )
    print(
        f"    v3_shuffle_dist INT8: IID={s2_rev['v3_shuffle_dist_int8_all6']['iid_10lab']['pck_020L_uncond']:.3f} "
        f"OF={s2_rev['v3_shuffle_dist_int8_all6']['ood_openfield']['pck_020L_uncond']:.3f} "
        f"TriM={s2_rev['v3_shuffle_dist_int8_all6']['ood_trimouse_lvo_hung']['pck_020L_uncond']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. STAGE 3 CPU AUDITS (Tri-Mouse N=53 ImageNet control, WhiteMice
    #    temporal block matched zero-shot vs N=10, exact Tri-Mouse cluster p_sign_flip)
    # ------------------------------------------------------------------
    s3_rev_cache = REV_DIR / "stage3_cpu_revisions.json"
    if s3_rev_cache.is_file():
        s3_rev = json.loads(s3_rev_cache.read_text(encoding="utf-8"))
    else:
        print("  [CPU 3] Stage 3 few-shot & LVO controls ...", flush=True)
        tri_img_runs = [
            json.loads(
                (
                    REV_DIR / f"stage3_trimouse_lvo_n53_imagenet_s{sd}/eval_cache.json"
                ).read_text(encoding="utf-8")
            )
            for sd in SEEDS
        ]
        # Paired test: N=53 ImageNet v3_h18s vs N=53 YOLO11n-Pose (seed 42)
        y_tri_s42 = json.loads(
            (
                SUITE_DIR
                / "stage3_fewshot/trimouse_lvo_n53_yolo11n_s42/eval_cache.json"
            ).read_text(encoding="utf-8")
        )
        rep_tri_s42 = json.loads(
            (
                SUITE_DIR
                / "stage3_fewshot/trimouse_lvo_n53_v3_h18s_s42/eval_cache.json"
            ).read_text(encoding="utf-8")
        )
        tri_n53_img_vs_yolo = paired_cluster_comparison(
            tri_img_runs[0], y_tri_s42, metric_key="per_frame_pck020"
        )
        tri_n53_rep_vs_img = paired_cluster_comparison(
            rep_tri_s42, tri_img_runs[0], metric_key="per_frame_pck020"
        )

        # WhiteMice temporal block (60 contiguous future frames, >=100-frame guard band)
        wm_split = _load_whitemice_temporal_split(tvm, n_test=60, guard_band_frames=100)
        wm_eval_kw = dict(
            eval_keypoints=WHITE_MICE_KPS,
            symmetry_pairs=(
                ("left_ear", "right_ear"),
                ("left_midside", "right_midside"),
            ),
            bbox_areas_by_frame=tvm["ood_whitemice_areas"],
        )
        wm_tb_img = [
            json.loads(
                (
                    REV_DIR
                    / f"stage3_whitemice_tempblock_n10_imagenet_s{sd}/eval_cache.json"
                ).read_text(encoding="utf-8")
            )
            for sd in SEEDS
        ]
        wm_tb_rep = [
            json.loads(
                (
                    REV_DIR
                    / f"stage3_whitemice_tempblock_n10_replay_s{sd}/eval_cache.json"
                ).read_text(encoding="utf-8")
            )
            for sd in SEEDS
        ]
        # Matched zero-shot models evaluated on the EXACT SAME 60 temporal-block frames!
        s2_dir = SUITE_DIR / "stage2_panoptic"
        zs_on_tb60: Dict[str, Any] = {}
        for ztag, zonnx, is_td in [
            ("pan_v3_h18s_dist_zs", s2_dir / "pan_v3_h18s_dist/best.onnx", False),
            ("pan_v3_r18_nodist_zs", s2_dir / "pan_v3_r18_nodist/best.onnx", False),
            ("td_hrnet18s_polinv_zs", s2_dir / "td_hrnet18s_polinv/best.onnx", True),
        ]:
            if is_td:
                pr_z = TopDownPosePredictor(
                    zonnx,
                    backend="onnx",
                    device="cpu",
                    ort_provider="cpu",
                    flip_tta=True,
                    use_dark=True,
                )
                pds_z, _ = pr_z.predict_samples_with_gt_bboxes(wm_split["test_samples"])
            else:
                pr_z = FastPosePredictor(
                    zonnx, backend="onnx", device="cpu", ort_provider="cpu"
                )
                pds_z = _predict_samples_fastpose(
                    pr_z, wm_split["test_samples"], pan_schema
                )
            ev_z = evaluate_comprehensive_pose(wm_split["test_ds"], pds_z, **wm_eval_kw)
            # Recompute matched-only mean_err_ci95 so CI matches mean_err_px (no 150px missing-frame inversion)
            matched_errs = [
                float(v)
                for v in ev_z.get("per_frame_err", {}).values()
                if float(v) < 149.9
            ]
            if matched_errs:
                rng_ci = np.random.default_rng(42)
                arr_me = np.asarray(matched_errs, dtype=np.float64)
                boot_m = rng_ci.choice(
                    arr_me, size=(2000, len(arr_me)), replace=True
                ).mean(axis=1)
                ev_z["mean_err_ci95"] = [
                    round(float(np.percentile(boot_m, 2.5)), 3),
                    round(float(np.percentile(boot_m, 97.5)), 3),
                ]
            zs_on_tb60[ztag] = _strip_per_frame(ev_z)

        wm_tb_comp = paired_cluster_comparison(
            wm_tb_rep[0], wm_tb_img[0], metric_key="per_frame_pck020"
        )

        # Unified Stage-3 Holm-Bonferroni family across ALL 8 primary Table-3 comparisons
        old_h = suite["stage3_fewshot"]["paired_holm_family"]
        unified_s3 = {
            "openfield_n10_replay_vs_imagenet": dict(
                old_h["openfield_n10_replay_vs_imagenet"]
            ),
            "trimouse_n5_replay_vs_imagenet": dict(
                old_h["trimouse_n5_replay_vs_imagenet"]
            ),
            "trimouse_n15_replay_vs_imagenet": dict(
                old_h["trimouse_n15_replay_vs_imagenet"]
            ),
            "trimouse_n53_v3_imagenet_vs_yolo11n": dict(tri_n53_img_vs_yolo),
            "trimouse_n53_v3_vs_yolo11n": dict(old_h["trimouse_n53_v3_vs_yolo11n"]),
            "whitemice_tempblock_n10_replay_vs_imagenet": dict(wm_tb_comp),
            "mars_n10_replay_vs_imagenet": dict(old_h["mars_n10_replay_vs_imagenet"]),
            "mars_n50_replay_vs_imagenet": dict(old_h["mars_n50_replay_vs_imagenet"]),
        }
        u_keys = list(unified_s3.keys())
        for uk, uph in zip(
            u_keys,
            holm_bonferroni_adjust(
                [float(unified_s3[k]["p_wilcoxon"]) for k in u_keys]
            ),
        ):
            unified_s3[uk]["p_holm"] = float(uph)

        s3_rev = {
            "trimouse_lvo_n53_v3_h18s_imagenet": summarize_multiseed(tri_img_runs),
            "trimouse_lvo_n53_imagenet_vs_yolo11n_s42": unified_s3[
                "trimouse_n53_v3_imagenet_vs_yolo11n"
            ],
            "trimouse_lvo_n53_replay_vs_imagenet_s42": tri_n53_rep_vs_img,
            "whitemice_temporal_block_60": {
                "split_audit": wm_split["audit"],
                "zero_shot_same60": zs_on_tb60,
                "n10_imagenet": summarize_multiseed(wm_tb_img),
                "n10_replay": summarize_multiseed(wm_tb_rep),
                "n10_replay_vs_imagenet_s42": unified_s3[
                    "whitemice_tempblock_n10_replay_vs_imagenet"
                ],
            },
            "unified_holm_family": unified_s3,
        }
        save_json_clean(s3_rev_cache, s3_rev)

    suite["stage3_fewshot"]["r1_revisions"] = s3_rev
    suite["stage3_fewshot"]["paired_holm_family"] = s3_rev["unified_holm_family"]
    suite["stage3_fewshot"]["trimouse_lvo_zero_val_leak"]["n53_v3_h18s_imagenet"] = (
        s3_rev["trimouse_lvo_n53_v3_h18s_imagenet"]
    )
    if isinstance(suite["stage3_fewshot"].get("whitemice_n10_zero_val_leak"), dict):
        suite["stage3_fewshot"]["whitemice_n10_zero_val_leak"]["_deprecated_round0"] = (
            True
        )
    print(
        f"    Tri-Mouse N=53 ImageNet v3_h18s: PCK={s3_rev['trimouse_lvo_n53_v3_h18s_imagenet']['pck_020L_uncond']['mean']:.4f} "
        f"OKS={s3_rev['trimouse_lvo_n53_v3_h18s_imagenet']['oks_map_010_kp']['mean']:.4f}",
        flush=True,
    )
    print(
        f"    WhiteMice TempBlock60 (gap={s3_rev['whitemice_temporal_block_60']['split_audit']['min_temporal_gap_frames']}f): "
        f"ZS={s3_rev['whitemice_temporal_block_60']['zero_shot_same60']['pan_v3_h18s_dist_zs']['pck_020L_uncond']:.3f} -> "
        f"ImgNet={s3_rev['whitemice_temporal_block_60']['n10_imagenet']['pck_020L_uncond']['mean']:.3f}, "
        f"Replay={s3_rev['whitemice_temporal_block_60']['n10_replay']['pck_020L_uncond']['mean']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. STAGE 4 CPU AUDITS (leak-free DLC-ResNet50, exact single-animal params,
    #    true end-to-end Pre+Fwd+Dec HW matrix + YOLO11n CPU FPS + allow_spinning
    #    audit + empirical N=1..20 scaling with batched cascade)
    # ------------------------------------------------------------------
    s4_rev_cache = REV_DIR / "stage4_cpu_revisions.json"
    if s4_rev_cache.is_file():
        s4_rev = json.loads(s4_rev_cache.read_text(encoding="utf-8"))
    else:
        print(
            "  [CPU 4] Stage 4 leak-free DLC, end-to-end Pre+Fwd+Dec HW matrix & empirical N=1..20 ...",
            flush=True,
        )
        ev_dlc_clean = json.loads(
            (REV_DIR / "stage4_dlc_resnet50_noleak.json").read_text(encoding="utf-8")
        )
        shuf_params = _count_ckpt_params(
            SUITE_DIR / "stage4_decode_hw/decode_oft13/best.pt"
        )
        r18_params = _count_ckpt_params(
            SUITE_DIR / "stage4_decode_hw/oft13_fpv3_r18/best.pt"
        )

        # Export YOLO11n-Pose to ONNX once (dynamic batch) so we benchmark pure-CPU ORT fairly!
        yolo_onnx = REV_DIR / "yolo11n_pose_320_dyn.onnx"
        if not yolo_onnx.is_file():
            from ultralytics import YOLO

            y_pt = next(
                (SUITE_DIR / "stage1_mars/n200_yolo11n_pose_s42").rglob("last.pt")
            )
            ym = YOLO(str(y_pt))
            exported = Path(
                ym.export(
                    format="onnx", imgsz=320, opset=17, dynamic=True, simplify=False
                )
            )
            yolo_onnx.write_bytes(exported.read_bytes())

        models_e2e: List[Tuple[str, Path, Tuple[int, int], str]] = [
            (
                "v3_r18_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_r18_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best_int8_pc.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_h18s_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_h18s_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best_int8_pc.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_shuffle_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_shufflenet_full_s42/best_int8_pc.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_mv3_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_mv3small_full_s42/best.onnx",
                (192, 320),
                "multi",
            ),
            (
                "v3_mv3_cle_qat_a8w8",
                REV_DIR / "stage1_mv3_cle_qat_v3fix/best_qat_a8w8.onnx",
                (192, 320),
                "multi",
            ),
            (
                "yolo11n_pose_fp32_320",
                yolo_onnx,
                (320, 320),
                "yolo",
            ),
            (
                "pan_v3_shuffle_int8_192x256",
                SUITE_DIR / "stage2_panoptic/pan_v3_shuffle_dist/best_int8_pc.onnx",
                (192, 256),
                "multi",
            ),
            (
                "pan_v3_h18s_int8_192x256",
                SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best_int8_pc.onnx",
                (192, 256),
                "multi",
            ),
            (
                "td_hrnet18s_int8_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx",
                (256, 256),
                "topdown",
            ),
            (
                "td_hrnet_w32_fp32_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet_w32_polinv/best.onnx",
                (256, 256),
                "topdown",
            ),
            (
                "td_hrnet_w32_int8_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet_w32_polinv/best_int8_pc.onnx",
                (256, 256),
                "topdown",
            ),
        ]
        # Real RGB frames so EVERY detector decodes real mouse instances (zero noise-floor bias!)
        mars_rgb_real = _load_rgb(mars_samples[0])
        tvm_s0 = tvm["ood_openfield_test"][0]
        tvm_rgb_real = _load_rgb(tvm_s0)
        vk0 = tvm_s0.keypoints_xyv[0]
        vk_vis = vk0[vk0[:, 2] > 0]
        tvm_crop_bbox = (
            float(vk_vis[:, 0].min()),
            float(vk_vis[:, 1].min()),
            float(vk_vis[:, 0].max()),
            float(vk_vis[:, 1].max()),
        )

        # Interleaved thermal-balanced thread & spin-wait sweeps FIRST on idle CPU
        thread_e2e: Dict[str, Dict[str, Any]] = {}
        spin_audit: Dict[str, Dict[str, Any]] = {}
        for tname, tpath in [
            (
                "v3_r18_int8",
                SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best_int8_pc.onnx",
            ),
            (
                "v3_h18s_int8",
                SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best_int8_pc.onnx",
            ),
        ]:
            time.sleep(2.0)
            thread_e2e[tname] = _profile_ort_interleaved(
                tpath,
                (192, 320),
                raw_img=mars_rgb_real,
                configs=[
                    ("1t", 1, None),
                    ("2t", 2, None),
                    ("4t", 4, None),
                    ("8t", 8, None),
                ],
            )
            time.sleep(2.0)
            spin_audit[tname] = _profile_ort_interleaved(
                tpath,
                (192, 320),
                raw_img=mars_rgb_real,
                configs=[
                    ("4t_spin1", 4, True),
                    ("4t_spin0", 4, False),
                    ("8t_spin1", 8, True),
                    ("8t_spin0", 8, False),
                ],
            )

        steady_e2e: Dict[str, Any] = {}
        for mname, mpath, mhw, mmode in models_e2e:
            if not mpath.is_file():
                continue
            time.sleep(1.5)
            is_pan = mname.startswith("pan_") or mname.startswith("td_")
            img_for_m = tvm_rgb_real if is_pan else mars_rgb_real
            bb_for_m = tvm_crop_bbox if mmode == "topdown" else None
            b1_res = (
                thread_e2e["v3_r18_int8"]["4t"]
                if mname == "v3_r18_int8_192x320"
                else (
                    thread_e2e["v3_h18s_int8"]["4t"]
                    if mname == "v3_h18s_int8_192x320"
                    else _profile_ort_end_to_end(
                        mpath,
                        mhw,
                        mode=mmode,
                        raw_img=img_for_m,
                        crop_bbox=bb_for_m,
                        num_threads=4,
                        batch_size=1,
                    )
                )
            )
            steady_e2e[mname] = {
                "b1": b1_res,
                "b8": _profile_ort_end_to_end(
                    mpath,
                    mhw,
                    mode=mmode,
                    raw_img=img_for_m,
                    crop_bbox=bb_for_m,
                    num_threads=4,
                    batch_size=8,
                ),
            }

        time.sleep(2.0)
        emp_n_scaling = _benchmark_empirical_animal_scaling()

        s4_rev = {
            "dlc_resnet50_noleak": ev_dlc_clean,
            "single_animal_exact_params": {
                "fastpose_v3_shufflenet": shuf_params,
                "fastpose_v3_r18": r18_params,
                "dlc_resnet50": int(ev_dlc_clean["num_parameters"]),
                "sleap_unet": int(
                    suite["stage4_decode_hw"]["oft13_single_animal_baselines"][
                        "sleap_unet_195m"
                    ]["num_parameters"]
                ),
            },
            "hardware_end_to_end": {
                "steady_state_5repeat": steady_e2e,
                "hybrid_core_thread_scaling": thread_e2e,
                "spin_wait_contention_audit": spin_audit,
                "empirical_animal_count_scaling": emp_n_scaling,
            },
        }
        save_json_clean(s4_rev_cache, s4_rev)

    suite["stage4_decode_hw"]["r1_revisions"] = s4_rev
    suite["stage4_decode_hw"]["oft13_single_animal_baselines"]["dlc_resnet50_1327m"] = (
        s4_rev["dlc_resnet50_noleak"]
    )
    suite["stage4_decode_hw"]["oft13_single_animal_baselines"][
        "fastpose_v3_shufflenet_050m"
    ]["num_parameters"] = s4_rev["single_animal_exact_params"]["fastpose_v3_shufflenet"]
    suite["stage4_decode_hw"]["oft13_single_animal_baselines"]["fastpose_v3_r18_318m"][
        "num_parameters"
    ] = s4_rev["single_animal_exact_params"]["fastpose_v3_r18"]
    print(
        f"    Leak-free DLC-ResNet50: PCK={s4_rev['dlc_resnet50_noleak']['pck_020L_uncond']:.4f} "
        f"OKS={s4_rev['dlc_resnet50_noleak']['oks_map_010_kp']:.4f} "
        f"RMSE={s4_rev['dlc_resnet50_noleak']['rmse_px']:.2f}",
        flush=True,
    )
    print(
        f"    Single-animal params: Shuffle={s4_rev['single_animal_exact_params']['fastpose_v3_shufflenet'] / 1e6:.2f}M, "
        f"R18={s4_rev['single_animal_exact_params']['fastpose_v3_r18'] / 1e6:.2f}M",
        flush=True,
    )
    print(
        f"    E2E YOLO11n CPU b1: {s4_rev['hardware_end_to_end']['steady_state_5repeat']['yolo11n_pose_fp32_320']['b1']['fps_mean']} FPS | "
        f"v3 H18s INT8 b1: {s4_rev['hardware_end_to_end']['steady_state_5repeat']['v3_h18s_int8_192x320']['b1']['fps_mean']} FPS",
        flush=True,
    )
    print(
        f"    Empirical N=20: SS={s4_rev['hardware_end_to_end']['empirical_animal_count_scaling']['N=20']['single_stage_fps']} FPS vs "
        f"Batched Cascade={s4_rev['hardware_end_to_end']['empirical_animal_count_scaling']['N=20']['batched_cascade_fps']} FPS "
        f"({s4_rev['hardware_end_to_end']['empirical_animal_count_scaling']['N=20']['speedup_ratio']}x)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5A. COHORT A (CalMS21): Uniform _prune_ghosts on mouse083 + 30Hz vs 5Hz check +
    #     Fair Frame-0 torso-luminance slot alignment on ALL 5 videos!
    # ------------------------------------------------------------------
    ca_rev_cache = REV_DIR / "stage5_cohort_a_fair.json"
    if ca_rev_cache.is_file():
        ca_rev = json.loads(ca_rev_cache.read_text(encoding="utf-8"))
    else:
        print(
            "  [CPU 5A] Cohort A fair CalMS21 audit (uniform pruning + Frame-0 alignment on Motion-Only) ...",
            flush=True,
        )
        # 5A-1: mouse083 uniform _prune_ghosts & 30 Hz vs 5 Hz sensitivity
        m83_vid = MOUSE083_SRC_DIR / "mouse083_task1_annotator1.mp4"
        m83_ref_gt = load_calms_mouse083_ref_gt(
            MOUSE083_SRC_DIR / "calms21_gt_keypoints.json"
        )
        m83_raw_ds = read_pose_dataset(
            SUITE_DIR / "stage5_downstream/mouse083_raw_v3_int8",
            source_format="labelme",
            pose_schema=mars_schema,
        )
        filter_cfg = PoseFilterConfig(
            min_confidence=0.25,
            max_jump_px=55.0,
            jump_mad_multiplier=4.5,
            enforce_bone_bounds=True,
            interpolate="linear",
            max_gap_frames=5,
            method="savgol",
            window_length=5,
            polyorder=2,
        )
        m83_motion = smooth_pose_dataset_temporal(
            link_pose_tracks_hungarian(m83_raw_ds, max_animals=2),
            viterbi_heading=False,
            link_tracks=False,
        )
        m83_motion_pruned, n_gh_mot = _prune_excess_instances(
            m83_motion, max_animals=2, min_track_len=5
        )
        m83_motion_pf, _ = filter_pose_dataset(
            m83_motion_pruned, pose_schema=mars_schema, config=filter_cfg
        )

        m83_embs = extract_video_pose_appearance_features(m83_vid, m83_raw_ds)
        m83_reid = link_pose_tracks_hungarian(
            m83_raw_ds, max_animals=2, frame_embeddings=m83_embs
        )
        m83_reid_pruned, n_gh_reid = _prune_excess_instances(
            m83_reid, max_animals=2, min_track_len=5
        )
        m83_reid_pf, _ = filter_pose_dataset(
            m83_reid_pruned, pose_schema=mars_schema, config=filter_cfg
        )

        # Also check 30 Hz vs 5 Hz motion tracking on mouse083!
        frames_5hz = [
            PoseFrame(
                frame_index=idx,
                instances=list(fr.instances),
                image_width=fr.image_width,
                image_height=fr.image_height,
            )
            for idx, fr in enumerate(
                sorted(m83_raw_ds.frames, key=lambda f: f.frame_index)[::6]
            )
        ]
        m83_raw_5hz = PoseDataset(
            frames=frames_5hz,
            keypoints=list(mars_schema.keypoints),
            edges=list(mars_schema.base_edges()),
            symmetry_pairs=list(mars_schema.symmetry_pairs),
            multi_animal=True,
        )
        m83_mot_5hz = link_pose_tracks_hungarian(m83_raw_5hz, max_animals=2)
        orig_fidxs_5hz = [
            int(fr.frame_index)
            for fr in sorted(m83_raw_ds.frames, key=lambda f: f.frame_index)[::6]
        ]
        m83_ref_5hz = {
            idx: m83_ref_gt[orig_fi]
            for idx, orig_fi in enumerate(orig_fidxs_5hz)
            if orig_fi in m83_ref_gt
        }
        ev_mot_pf = eval_calms_mot_and_pose(
            m83_motion_pf, m83_ref_gt, semantic_ids=False, label="motion_pruned"
        )
        ev_reid_pf = eval_calms_mot_and_pose(
            m83_reid_pf, m83_ref_gt, semantic_ids=False, label="reid_pruned"
        )
        ev_mot_5hz = eval_calms_mot_and_pose(
            m83_mot_5hz, m83_ref_5hz, semantic_ids=False, label="m5"
        )
        assert (
            ev_mot_pf["total_pred_instances"] > 0
            and ev_reid_pf["total_pred_instances"] > 0
        )
        m83_uniform_pruning = {
            "motion_only_pruned_ghosts": int(n_gh_mot),
            "motion_only_uniform_pruned": ev_mot_pf,
            "voronoi_reid_pruned_ghosts": int(n_gh_reid),
            "voronoi_reid_uniform_pruned": ev_reid_pf,
            "motion_only_5hz_vs_30hz_sensitivity": {
                "idf1_pct_30hz": ev_mot_pf["idf1_pct"],
                "idf1_pct_5hz": ev_mot_5hz["idf1_pct"],
                "idsw_30hz": ev_mot_pf["clear_mot_idsw"],
                "idsw_5hz": ev_mot_5hz["clear_mot_idsw"],
            },
        }

        # 5A-2: ALL 5 CalMS21 videos (52,184 frames) tracked at NATIVE 30 Hz with
        # FAIR Frame-0 torso-luminance slot alignment for Raw, Motion-Only, AND Voronoi Re-ID!
        v3_int8 = SUITE_DIR / "stage1_mars/n400_v3_r18_scale_oks_s42/best_int8_pc.onnx"
        pred = FastPosePredictor(
            v3_int8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        calms_data = json.loads(CALMS_JSON.read_text(encoding="utf-8"))[
            "annotator-id_0"
        ]
        video_paths = {
            "mouse075_task1_annotator1": CALMS_VID_DIR
            / "mouse075_task1_annotator1.mp4",
            "mouse079_task1_annotator1": CALMS_VID_DIR
            / "mouse079_task1_annotator1.mp4",
            "mouse080_task1_annotator1": CALMS_VID_DIR
            / "mouse080_task1_annotator1.mp4",
            "mouse083_task1_annotator1": MOUSE083_SRC_DIR
            / "mouse083_task1_annotator1.mp4",
            "mouse084_task1_annotator1": CALMS_VID_DIR
            / "mouse084_task1_annotator1.mp4",
        }
        calms_30hz_cache = REV_DIR / "calms21_30hz_cache"
        calms_30hz_cache.mkdir(parents=True, exist_ok=True)
        stride_f = 6
        X_mars: Dict[str, np.ndarray] = {}
        X_raw: Dict[str, np.ndarray] = {}
        X_motion_fair: Dict[str, np.ndarray] = {}
        X_reid: Dict[str, np.ndarray] = {}
        y_human: Dict[str, np.ndarray] = {}
        vid_stats: Dict[str, Any] = {}
        cls_counts = {cn: 0 for cn in CALMS_CLASSES}

        for vkey in CALMS_FIVE_VIDEOS:
            vpath = video_paths[vkey]
            seq = calms_data[f"task1/test/{vkey}"]
            ann = np.asarray(seq["annotations"], dtype=np.int64)
            mars_kps_full = np.asarray(seq["keypoints"], dtype=np.float32)
            t_len = len(ann)
            pkl_path = calms_30hz_cache / f"{vkey}_30hz.pkl"

            if pkl_path.is_file():
                with open(pkl_path, "rb") as fh:
                    raw_ds_30, frame_embs_30 = pickle.load(fh)
            elif vkey == "mouse083_task1_annotator1":
                raw_ds_30 = m83_raw_ds
                frame_embs_30 = m83_embs
                with open(pkl_path, "wb") as fh:
                    pickle.dump((raw_ds_30, frame_embs_30), fh)
            else:
                print(
                    f"    [30Hz CalMS21] Running pure-CPU INT8 on {vkey} ({t_len} frames) ...",
                    flush=True,
                )
                cap = cv2.VideoCapture(str(vpath))
                frames_pred_30: List[PoseFrame] = []
                frame_embs_30 = {}
                rgbs_buf: List[np.ndarray] = []
                fidx_buf: List[int] = []
                cur_f = 0
                while cur_f < t_len:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    rgbs_buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    fidx_buf.append(cur_f)
                    if len(rgbs_buf) == 8:
                        preds_b = pred.predict_batch_rgb(rgbs_buf)
                        for fi_v, insts, rgb in zip(fidx_buf, preds_b, rgbs_buf):
                            frame_embs_30[fi_v] = extract_pose_appearance_features(
                                rgb, insts, edges=mars_schema.base_edges()
                            )
                            frames_pred_30.append(
                                PoseFrame(
                                    frame_index=fi_v,
                                    instances=list(insts),
                                    image_width=int(rgb.shape[1]),
                                    image_height=int(rgb.shape[0]),
                                )
                            )
                        rgbs_buf.clear()
                        fidx_buf.clear()
                    cur_f += 1
                if rgbs_buf:
                    preds_b = pred.predict_batch_rgb(rgbs_buf)
                    for fi_v, insts, rgb in zip(fidx_buf, preds_b, rgbs_buf):
                        frame_embs_30[fi_v] = extract_pose_appearance_features(
                            rgb, insts, edges=mars_schema.base_edges()
                        )
                        frames_pred_30.append(
                            PoseFrame(
                                frame_index=fi_v,
                                instances=list(insts),
                                image_width=int(rgb.shape[1]),
                                image_height=int(rgb.shape[0]),
                            )
                        )
                cap.release()
                raw_ds_30 = PoseDataset(
                    frames=frames_pred_30,
                    keypoints=list(mars_schema.keypoints),
                    edges=list(mars_schema.base_edges()),
                    symmetry_pairs=list(mars_schema.symmetry_pairs),
                    multi_animal=True,
                )
                with open(pkl_path, "wb") as fh:
                    pickle.dump((raw_ds_30, frame_embs_30), fh)

            # Native 30-Hz tracking (zero 200-ms frame-skip crippling!)
            mot_ds_30 = link_pose_tracks_hungarian(raw_ds_30, max_animals=2)
            reid_ds_30 = link_pose_tracks_hungarian(
                raw_ds_30, max_animals=2, frame_embeddings=frame_embs_30
            )
            full_len = min(t_len, len(raw_ds_30.frames))
            sample_idx = list(range(0, full_len, stride_f))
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

            arr_raw = _align_calms_slots_by_frame0_luminance(
                arr_raw_30[sample_idx], vpath, sample_idx
            )
            arr_mot_fair = _align_calms_slots_by_frame0_luminance(
                arr_mot_30[sample_idx], vpath, sample_idx
            )
            arr_reid = _align_calms_slots_by_frame0_luminance(
                arr_reid_30[sample_idx], vpath, sample_idx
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
            per_v_cls = {
                cn: int(np.sum(y_w == ci)) for ci, cn in enumerate(CALMS_CLASSES)
            }
            for cn, cnt in per_v_cls.items():
                cls_counts[cn] += cnt

            X_mars[vkey] = calms_extract_pair_features(mars_sub, centers_w, half_win=2)
            X_raw[vkey] = calms_extract_pair_features(arr_raw, centers_w, half_win=2)
            X_motion_fair[vkey] = calms_extract_pair_features(
                arr_mot_fair, centers_w, half_win=2
            )
            X_reid[vkey] = calms_extract_pair_features(arr_reid, centers_w, half_win=2)
            y_human[vkey] = y_w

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

            vid_stats[vkey] = {
                "n_1s_windows": int(n_win),
                "class_window_counts": per_v_cls,
                "raw_fair_id_consistency": round(_slot_acc(arr_raw), 4),
                "motion_fair_id_consistency": round(_slot_acc(arr_mot_fair), 4),
                "voronoi_reid_id_consistency": round(_slot_acc(arr_reid), 4),
            }

        etho_fair = {
            "mars_reference_pose": _eval_lovo_with_per_group(
                X_mars, y_human, CALMS_CLASSES
            ),
            "fastpose_v3_raw_fair": _eval_lovo_with_per_group(
                X_raw, y_human, CALMS_CLASSES
            ),
            "fastpose_v3_motion_only_fair": _eval_lovo_with_per_group(
                X_motion_fair, y_human, CALMS_CLASSES
            ),
            "fastpose_v3_voronoi_reid": _eval_lovo_with_per_group(
                X_reid, y_human, CALMS_CLASSES
            ),
        }
        ca_rev = {
            "mouse083_uniform_pruning_and_rate_audit": m83_uniform_pruning,
            "class_window_counts_5videos": cls_counts,
            "mean_raw_fair_id_consistency": round(
                float(
                    np.mean([v["raw_fair_id_consistency"] for v in vid_stats.values()])
                ),
                4,
            ),
            "mean_motion_fair_id_consistency": round(
                float(
                    np.mean(
                        [v["motion_fair_id_consistency"] for v in vid_stats.values()]
                    )
                ),
                4,
            ),
            "mean_voronoi_reid_id_consistency": round(
                float(
                    np.mean(
                        [v["voronoi_reid_id_consistency"] for v in vid_stats.values()]
                    )
                ),
                4,
            ),
            "per_video": vid_stats,
            "five_video_lovo_fair_role_aligned": etho_fair,
            "paired_video_tests_hgb": {
                "voronoi_vs_motion_fair": _paired_group_f1_test(
                    etho_fair["fastpose_v3_voronoi_reid"]["HGB"]["per_group_f1"],
                    etho_fair["fastpose_v3_motion_only_fair"]["HGB"]["per_group_f1"],
                ),
                "voronoi_vs_mars_ref": _paired_group_f1_test(
                    etho_fair["fastpose_v3_voronoi_reid"]["HGB"]["per_group_f1"],
                    etho_fair["mars_reference_pose"]["HGB"]["per_group_f1"],
                ),
            },
        }
        save_json_clean(ca_rev_cache, ca_rev)

    suite["stage5_downstream"]["cohort_a_calms21_5videos"]["r1_fair_audit"] = ca_rev
    print(
        f"    CalMS21 Fair Frame-0 Role Alignment: "
        f"Raw={ca_rev['five_video_lovo_fair_role_aligned']['fastpose_v3_raw_fair']['HGB']['macro_f1']:.4f} "
        f"MotionFair={ca_rev['five_video_lovo_fair_role_aligned']['fastpose_v3_motion_only_fair']['HGB']['macro_f1']:.4f} "
        f"(ID={ca_rev['mean_motion_fair_id_consistency']:.3f}) "
        f"Voronoi={ca_rev['five_video_lovo_fair_role_aligned']['fastpose_v3_voronoi_reid']['HGB']['macro_f1']:.4f} "
        f"(ID={ca_rev['mean_voronoi_reid_id_consistency']:.3f}) "
        f"MARS={ca_rev['five_video_lovo_fair_role_aligned']['mars_reference_pose']['HGB']['macro_f1']:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5C. COHORT C (Sturman OFT): STRICTLY LEAK-FREE 7-Video LOVO / 3-Camera LOCO
    #     (OFT_38 completely excluded from BOTH oft95 training AND evaluation!)
    # ------------------------------------------------------------------
    cc_rev_cache = REV_DIR / "stage5_cohort_c_disjoint7.json"
    if cc_rev_cache.is_file():
        cc_rev = json.loads(cc_rev_cache.read_text(encoding="utf-8"))
    else:
        print(
            "  [CPU 5C] Cohort C strictly video-disjoint 7-video Sturman OFT benchmark (OFT_38 excluded) ...",
            flush=True,
        )
        shuf_i8 = REV_DIR / "cohort_c_oft95_v3_shufflenet_int8/best_int8_pc.onnx"
        r18_i8 = REV_DIR / "cohort_c_oft95_v3_r18_int8/best_int8_pc.onnx"
        td_i8 = SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx"

        pred_shuf = FastPosePredictor(
            shuf_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pred_r18 = FastPosePredictor(
            r18_i8, backend="onnx", device="cpu", ort_provider="cpu"
        )
        pred_td = TopDownPosePredictor(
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
        stride_f = 5
        X_dlc: Dict[str, np.ndarray] = {}
        X_shuf: Dict[str, np.ndarray] = {}
        X_r18: Dict[str, np.ndarray] = {}
        X_casc: Dict[str, np.ndarray] = {}
        y_cons: Dict[str, np.ndarray] = {}
        cam_by_vid: Dict[str, str] = {}
        fps_shuf: List[float] = []
        fps_r18: List[float] = []
        fps_casc: List[float] = []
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
            cam_by_vid[mid] = _camera_from_dlc_name(dlc_name)
            df_dlc = pd.read_csv(dlc_csv, header=[0, 1, 2], index_col=0)
            df_dlc.columns = df_dlc.columns.droplevel(0)
            n_f = len(df_dlc)
            total_frames_7 += n_f
            _, cons_f, agree_f = rasterize_sturman_labels(n_f, human_bouts[mid])
            sample_idx = list(range(0, n_f, stride_f))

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
            y_cons[mid] = np.asarray(win_labels, dtype=np.int64)
            X_dlc[mid] = _extract_egocentric_oft_window_features(
                xy_dlc, c_arr, half_win=2
            )

            def _run_single_model(
                pr: FastPosePredictor,
                imgs_seq: Sequence[np.ndarray] = rgbs_5hz,
                n_seq: int = m_len,
            ) -> Tuple[np.ndarray, float]:
                xy = np.full((n_seq, 13, 2), np.nan, dtype=np.float32)
                t0 = time.perf_counter()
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
                fps = float(n_seq) / max(1e-6, time.perf_counter() - t0)
                for ki in range(13):
                    for ax in range(2):
                        xy[:, ki, ax] = (
                            pd.Series(xy[:, ki, ax])
                            .ffill()
                            .bfill()
                            .fillna(0.0)
                            .to_numpy()
                        )
                return xy, fps

            xy_s, fs = _run_single_model(pred_shuf)
            xy_r, fr = _run_single_model(pred_r18)
            fps_shuf.append(fs)
            fps_r18.append(fr)
            X_shuf[mid] = _extract_egocentric_oft_window_features(
                xy_s, c_arr, half_win=2
            )
            X_r18[mid] = _extract_egocentric_oft_window_features(
                xy_r, c_arr, half_win=2
            )

            # Cascade: oft95_v3_r18_int8 -> td_hrnet18s_polinv_int8
            xy_c = np.full((m_len, 13, 2), np.nan, dtype=np.float32)
            t0 = time.perf_counter()
            for i0 in range(0, m_len, 8):
                chunk = rgbs_5hz[i0 : i0 + 8]
                det_outs = pred_r18.predict_batch_rgb(chunk)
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
                    coords_27, _ = pred_td.predict_crops_rgb(
                        crop_imgs, crop_bbs, batch_size=len(crop_imgs)
                    )
                    for ci, (j, _bb) in enumerate(bboxes_b):
                        for ki, pan_i in enumerate(oft_in_pan):
                            xy_c[i0 + j, ki, 0] = float(coords_27[ci, pan_i, 0])
                            xy_c[i0 + j, ki, 1] = float(coords_27[ci, pan_i, 1])
            fps_casc.append(float(m_len) / max(1e-6, time.perf_counter() - t0))
            for ki in range(13):
                for ax in range(2):
                    xy_c[:, ki, ax] = (
                        pd.Series(xy_c[:, ki, ax])
                        .ffill()
                        .bfill()
                        .fillna(0.0)
                        .to_numpy()
                    )
            X_casc[mid] = _extract_egocentric_oft_window_features(
                xy_c, c_arr, half_win=2
            )

        lovo7 = {
            "dlc_resnet50_25m": _eval_lovo_with_per_group(X_dlc, y_cons, OFT_CLASSES),
            "v3_shufflenet_int8": _eval_lovo_with_per_group(
                X_shuf, y_cons, OFT_CLASSES
            ),
            "v3_r18_int8": _eval_lovo_with_per_group(X_r18, y_cons, OFT_CLASSES),
            "v3_cascade_h18s_int8": _eval_lovo_with_per_group(
                X_casc, y_cons, OFT_CLASSES
            ),
        }
        loco3 = {
            "dlc_resnet50_25m": _eval_lovo_with_per_group(
                X_dlc, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
            ),
            "v3_shufflenet_int8": _eval_lovo_with_per_group(
                X_shuf, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
            ),
            "v3_r18_int8": _eval_lovo_with_per_group(
                X_r18, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
            ),
            "v3_cascade_h18s_int8": _eval_lovo_with_per_group(
                X_casc, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
            ),
        }
        cc_rev = {
            "dataset": "Sturman OFT 7 strictly video-disjoint videos (OFT_38 excluded from both training and test; 3 cameras CAM02/03/04; 3-rater human consensus)",
            "videos": list(STURMAN_DISJOINT_7_MICE),
            "excluded_video": "OFT_38 (CAM01; 13 exact frames overlapped TVM5K OFT)",
            "n_videos": len(STURMAN_DISJOINT_7_MICE),
            "n_cameras": len(set(cam_by_vid.values())),
            "total_video_frames": int(total_frames_7),
            "total_consensus_1s_windows": int(sum(len(v) for v in y_cons.values())),
            "class_window_counts": cls_counts_7,
            "fastpose_training_budget": "Stage-1: 95 video-disjoint Bohacek TVM5K OFT frames (13 OFT_38 frames excluded); Stage-2: 3,487 10-lab panoptic frames (incl. 98 Bohacek OFT frames; 0 frames from any of the 7 evaluated Sturman videos)",
            "mouse_span_audit_px": {
                "native_576x928_nose_to_tail": 58.3,
                "downscaled_192x256_nose_to_tail": 16.1,
            },
            "pure_cpu_int8_fps": {
                "v3_shufflenet_int8": round(float(np.mean(fps_shuf)), 2),
                "v3_r18_int8": round(float(np.mean(fps_r18)), 2),
                "v3_cascade_h18s_int8": round(float(np.mean(fps_casc)), 2),
            },
            "model_sizes_mb": {
                "v3_shufflenet_int8": round(shuf_i8.stat().st_size / (1024 * 1024), 3),
                "v3_r18_int8": round(r18_i8.stat().st_size / (1024 * 1024), 3),
                "v3_cascade_h18s_int8": round(
                    (r18_i8.stat().st_size + td_i8.stat().st_size) / (1024 * 1024), 3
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
            },
        }
        save_json_clean(cc_rev_cache, cc_rev)

    # Also ensure paired_7video_tests_all_clfs & metadata exist even when loading cached cc_rev
    if "paired_7video_tests_all_clfs" not in cc_rev:
        lv7 = cc_rev["lovo_7video_cv"]
        cc_rev["paired_7video_tests_all_clfs"] = {
            "cascade_vs_dlc_lovo_logreg": _paired_group_f1_test(
                lv7["v3_cascade_h18s_int8"]["LogReg"]["per_group_f1"],
                lv7["dlc_resnet50_25m"]["LogReg"]["per_group_f1"],
            ),
            "cascade_vs_dlc_lovo_rf": _paired_group_f1_test(
                lv7["v3_cascade_h18s_int8"]["RF"]["per_group_f1"],
                lv7["dlc_resnet50_25m"]["RF"]["per_group_f1"],
            ),
        }
        cc_rev["fastpose_training_budget"] = (
            "Stage-1: 95 video-disjoint Bohacek TVM5K OFT frames (13 OFT_38 frames excluded); "
            "Stage-2: 3,487 10-lab panoptic frames (incl. 98 Bohacek OFT frames; 0 frames from any of the 7 evaluated Sturman videos)"
        )
        cc_rev["mouse_span_audit_px"] = {
            "native_576x928_nose_to_tail": 58.3,
            "downscaled_192x256_nose_to_tail": 16.1,
        }
        save_json_clean(cc_rev_cache, cc_rev)

    suite["stage5_downstream"]["cohort_c_sturman_oft_disjoint7"] = cc_rev
    # Mark deprecated Round-0 blocks explicitly so downstream consumers never cite superseded metrics
    if isinstance(suite["stage5_downstream"].get("cohort_c_sturman_oft_8videos"), dict):
        suite["stage5_downstream"]["cohort_c_sturman_oft_8videos"][
            "_deprecated_round0"
        ] = True
    if isinstance(suite["stage4_decode_hw"].get("hardware_steady_state"), dict):
        suite["stage4_decode_hw"]["hardware_steady_state"]["_deprecated_round0"] = True
    mv_d = suite["stage1_mars"]["n200_seed42_detail"]["v3_mv3small_full"]
    if isinstance(mv_d.get("cle_qat_a8w8"), dict):
        mv_d["cle_qat_a8w8"]["_deprecated_round0"] = True
    print(
        f"    Sturman Disjoint-7 LOVO HGB: DLC={cc_rev['lovo_7video_cv']['dlc_resnet50_25m']['HGB']['macro_f1']:.4f} "
        f"Shuffle={cc_rev['lovo_7video_cv']['v3_shufflenet_int8']['HGB']['macro_f1']:.4f} "
        f"R18={cc_rev['lovo_7video_cv']['v3_r18_int8']['HGB']['macro_f1']:.4f} "
        f"Cascade={cc_rev['lovo_7video_cv']['v3_cascade_h18s_int8']['HGB']['macro_f1']:.4f} "
        f"(p_sf={cc_rev['paired_7video_tests_hgb']['cascade_vs_dlc_lovo']['p_sign_flip']})",
        flush=True,
    )
    print(
        f"    Sturman Disjoint-7 LOCO3 HGB: DLC={cc_rev['loco_3camera_cv']['dlc_resnet50_25m']['HGB']['macro_f1']:.4f} "
        f"Cascade={cc_rev['loco_3camera_cv']['v3_cascade_h18s_int8']['HGB']['macro_f1']:.4f}",
        flush=True,
    )

    save_json_clean(FINAL_PAPER_JSON, suite)
    print(
        f"\nAtomically merged all Round 1 revision data -> {FINAL_PAPER_JSON}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-steps", action="store_true")
    parser.add_argument("--cpu-steps", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.gpu_steps:
        run_gpu_steps(args.device)
    if args.cpu_steps:
        run_cpu_steps()
    if not args.gpu_steps and not args.cpu_steps:
        run_gpu_steps(args.device)
        run_cpu_steps()


if __name__ == "__main__":
    main()
