#!/usr/bin/env python3
"""Stages 4-5 of the Annolid FastPose v3 leak-free multi-corpus publication suite
plus canonical JSON consolidation into ``paper/annolid_fastpose/fastpose_v3_eval_suite.json``.

Stage 4 (``stage4``):
  1. Zero-retraining 5-decoder soft-argmax verification on TWO real human-GT corpora:
     - ``DLC-Openfield`` (54 official human-GT frames, 4kp)
     - ``TVM5K OFT`` (30 held-out real human-GT frames, 13kp — replaces OFT_54 silhouette proxy!)
     plus single-animal contender comparison (FastPose v3 vs DLC-ResNet50 vs SLEAP-UNet).
  2. Unified single-session steady-state Apple M2 pure-CPU hardware & O(1) scaling matrix
     (5-repeat steady-state Pre/Fwd/Dec ms, 1/2/4/8 hybrid-core threads, FP32 vs INT8 vs
     CLE+QAT A8W8, N=1..20 scaling vs two-stage top-down).

Stage 5 (``stage5``):
  1. Cohort A — Multi-Video CalMS21 Social Interaction (ALL 5 full local videos = 52,184
     frames: mouse075, 079, 080, 083, 084):
     - Full 4,881-frame mouse083 MOT IDF1 / CLEAR-MOT IDSW / Cutie RLE ID + filter-pose
       ablation (honestly labeled vs MARS tracker reference pose, NOT human clicks!).
     - Multi-video (5 videos) tracking continuity + TRUE HUMAN 4-class social ethology
       classification (attack, investigation, mount, other) under strict 5-video LOVO CV
       across 3 matched classifiers (HGB, LogReg, RF).
  2. Cohort B — Real 3-Identical-Mouse maDLC Tri-Mouse Dense Clips (47 human-labeled frames /
     141 assignments, 12 human KPs):
     - REAL Frame-0-seeded CutieEngine + LVO-trained FastPose v3 + Cutie Pose ID Correction
       + Chimera Rescue + controlled swap injection & 1-click Swap-forward recovery on
       visually identical C57BL/6 mice (non-circular!).
  3. Cohort C — Multi-Video Sturman OFT Downstream Ethology (ALL 8 full local videos:
     OFT_12/14/16/38/39/51/52/54 = 121,854 frames, 4 camera rigs, 3-rater human ethograms):
     - FastPose v3 (0.50M ShuffleNetV2 / 0.87 MB INT8 & 3.18M ResNet-18) trained strictly on
       108 human-labeled TVM5K OFT frames (ZERO frames from the 8 Sturman videos!), compared
       directly against Sturman's 25M ResNet-50 DLC on 8-video LOVO & 4-camera LOCO 3-rater
       human behavior classification (Other, Supported, Unsupported, Grooming) with matched
       egocentric 13-KP features and matched classifiers!

Note: For canonical camera-ready reproduction of disjoint-7 Sturman OFT (``OFT_38`` excluded),
fair native 30-Hz CalMS21 Cohort A2, and Stage-6 FastPose v4 results, run
``scripts/run_fastpose_v3_r1_revisions.py`` and ``scripts/run_fastpose_v4_edge_suite.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from annolid.annotation.pose_interop.converters import (  # noqa: E402
    read_pose_dataset,
    write_pose_to_labelme_dir,
)
from annolid.annotation.pose_interop.model import (  # noqa: E402
    PoseDataset,
    PoseFrame,
    PoseInstance,
)
from annolid.annotation.pose_schema import PoseSchema  # noqa: E402
from annolid.pose.baselines import (  # noqa: E402
    train_and_eval_dlc_resnet50,
    train_and_eval_sleap_single,
)
from annolid.pose.dataset import (  # noqa: E402
    PoseAugmentConfig,
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
)
from annolid.pose.export import quantize_fastpose_onnx_int8  # noqa: E402
from annolid.pose.panoptic import TOPVIEW_MOUSE_27_KEYPOINTS  # noqa: E402
from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.pose.temporal import (  # noqa: E402
    extract_pose_appearance_features,
    extract_video_pose_appearance_features,
    link_pose_tracks_hungarian,
    smooth_pose_dataset_temporal,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.postprocessing.cutie_pose_id_correction import (  # noqa: E402
    CutiePoseIDConfig,
    correct_pose_ids_with_cutie_masks,
)
from annolid.postprocessing.pose_filtering import PoseFilterConfig, filter_pose_dataset  # noqa: E402
from annolid.segmentation.cutie_vos.engine import CutieEngine  # noqa: E402
from annolid.segmentation.cutie_vos.interactive_utils import (  # noqa: E402
    image_to_torch,
    resize_frame_for_inference,
    torch_prob_to_numpy_mask,
)
from scripts.benchmark_calms21_19videos_bsc import (  # noqa: E402
    CLASSES as CALMS_CLASSES,
    FIVE_VIDEOS as CALMS_FIVE_VIDEOS,
    _extract_pair_features as calms_extract_pair_features,
)
from scripts.benchmark_calms21_cutie_pose_id import (  # noqa: E402
    _prune_ghosts,
    evaluate_mot_and_pose as eval_calms_mot_and_pose,
    load_gt as load_calms_mouse083_ref_gt,
)
from scripts.benchmark_fastpose_mars import make_mars_schema  # noqa: E402
from scripts.benchmark_fastpose_review_hardening import (  # noqa: E402
    _outputs_to_pose_dataset,
    _project_samples_to_kps as _project_single_animal_samples,
)
from scripts.benchmark_madlc_trimouse import (  # noqa: E402
    CUTIE_WEIGHTS,
    INDIVIDUALS as TRI_INDIVIDUALS,
    _build_seed_index_mask,
    _extract_gt_points,
    _parse_frame_num,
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
from scripts.fastpose_v3_data import (  # noqa: E402
    MADLC_TRIMOUSE_KPS,
    MADLC_TRIMOUSE_SYMS,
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
)

SUITE_DIR = Path("output/fastpose_v3_suite")
TVM5K_ROOT = Path("output/superanimal_tvm5k/TopViewMouse5K_20240913")
MADLC_ROOT = Path("output/open_datasets/madlc_trimouse")
CALMS_JSON = Path("output/open_datasets/calms21/calms21_task1_test.json")
CALMS_VID_DIR = Path("output/open_datasets/calms21/videos")
MOUSE083_SRC_DIR = Path("output/videos/calms21_fastpose_cutie_pose_id_demo/work/source")
FINAL_PAPER_JSON = Path("paper/annolid_fastpose/fastpose_v3_eval_suite.json")


def _strip_pf(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        k: v
        for k, v in d.items()
        if k not in ("per_frame_err", "per_frame_pck020", "per_frame_cluster")
    }


def _load_rgb(s: PoseSample) -> np.ndarray:
    if s.image_rgb is not None:
        return np.asarray(s.image_rgb, dtype=np.uint8)
    assert s.image_path is not None
    bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(s.image_path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _run_5decoder_verification(
    *,
    name: str,
    train_samples: Sequence[PoseSample],
    test_samples: Sequence[PoseSample],
    test_areas: Optional[Mapping[int, Sequence[float]]],
    schema: PoseSchema,
    input_size: Tuple[int, int],
    run_dir: Path,
    device: str,
) -> Dict[str, Any]:
    """Train one single-animal FastPose v3 shufflenet_v2 and verify all 5 zero-retraining decoders."""
    c_json = run_dir / "decoder_eval.json"
    if c_json.is_file():
        return json.loads(c_json.read_text(encoding="utf-8"))

    ckpt = run_dir / "best.pt"
    if not ckpt.is_file():
        train_fastpose(
            None,
            run_dir,
            config=FastPoseTrainConfig(
                variant="nano",
                backbone="shufflenet_v2",
                pretrained=True,
                mode="single",
                input_size=input_size,
                kp_stride=2,
                use_sppf=False,
                epochs=30,
                batch_size=16,
                device=device,
                seed=42,
                unbiased_gaussian=True,
                subpixel_mode="dark",
                select_best_on_val=False,
                augment=PoseAugmentConfig(polarity_invert_prob=0.25),
            ),
            pose_schema=schema,
            train_samples=train_samples,
            val_samples=[],
        )

    pred = FastPosePredictor(
        run_dir / "best.onnx" if (run_dir / "best.onnx").is_file() else ckpt,
        backend="onnx" if (run_dir / "best.onnx").is_file() else "torch",
        device="cpu",
        ort_provider="cpu",
    )
    xs_list: List[np.ndarray] = []
    metas: List[Tuple[float, float, float]] = []
    whs: List[Tuple[int, int]] = []
    for s in test_samples:
        rgb = _load_rgb(s)
        whs.append((int(rgb.shape[1]), int(rgb.shape[0])))
        img_lb, _, meta = letterbox_image_and_keypoints(
            rgb,
            np.zeros((0, len(schema.keypoints), 3), dtype=np.float32),
            pred.input_size,
        )
        xs_list.append(normalize_rgb_to_chw(img_lb))
        metas.append(meta)
    x_batch = np.stack(xs_list, axis=0)
    raw_outs = pred._forward_numpy_batch(x_batch)

    gt_ds = _samples_to_pose_dataset(test_samples, schema, source_format=name)
    modes = (
        "global_soft_argmax_2d_only",
        "global_soft_argmax_v1_blend",
        "hard_argmax",
        "global_soft_argmax_simcc_only",
        "local_window_soft_argmax_v21",
    )
    raw_evals: Dict[str, Dict[str, Any]] = {}
    for m in modes:
        pds = _outputs_to_pose_dataset(
            raw_outs,
            metas,
            whs,
            test_samples,
            schema.keypoints,
            pred.input_size,
            mode=m,
            score_threshold=0.05,
        )
        raw_evals[m] = evaluate_comprehensive_pose(
            gt_ds,
            pds,
            eval_keypoints=schema.keypoints,
            symmetry_pairs=schema.symmetry_pairs,
            bbox_areas_by_frame=test_areas,
        )

    comps: Dict[str, Dict[str, Any]] = {}
    for m in modes[:-1]:
        comps[f"local_vs_{m}_err"] = paired_cluster_comparison(
            raw_evals["local_window_soft_argmax_v21"],
            raw_evals[m],
            metric_key="per_frame_err",
        )
    apply_holm_family(comps, p_key="p_wilcoxon")

    out = {
        "n_train": len(train_samples),
        "n_test": len(test_samples),
        "n_keypoints": len(schema.keypoints),
        "decoders": {m: _strip_pf(ev) for m, ev in raw_evals.items()},
        "paired_holm_family": comps,
    }
    save_json_clean(c_json, out)
    return out


def _profile_ort_steady_state(
    onnx_path: Path,
    input_hw: Tuple[int, int],
    *,
    num_threads: int = 4,
    repeats: int = 5,
    n_iters: int = 24,
    batch_size: int = 1,
    is_topdown: bool = False,
) -> Dict[str, Any]:
    """Single-session steady-state Apple M2 pure-CPU ONNX Runtime profiling (5 repeats)."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    raw_img = np.random.default_rng(0).integers(
        20, 220, size=(570, 1024, 3), dtype=np.uint8
    )
    dummy_kps = np.zeros((0, 7, 3), dtype=np.float32)

    # Warmup
    x_warm = (
        np.random.default_rng(1)
        .standard_normal((batch_size, 3, h_in, w_in))
        .astype(np.float32)
    )
    for _ in range(4):
        sess.run(None, {in_name: x_warm})

    pre_ms_runs: List[float] = []
    fwd_ms_runs: List[float] = []
    fps_runs: List[float] = []
    for _ in range(repeats):
        t_pre0 = time.perf_counter()
        if is_topdown:
            x_b = np.stack(
                [
                    normalize_rgb_to_chw(cv2.resize(raw_img, (w_in, h_in)))
                    for _ in range(batch_size)
                ],
                axis=0,
            )
        else:
            x_b = np.stack(
                [
                    normalize_rgb_to_chw(
                        letterbox_image_and_keypoints(raw_img, dummy_kps, (h_in, w_in))[
                            0
                        ]
                    )
                    for _ in range(batch_size)
                ],
                axis=0,
            )
        t_pre = (time.perf_counter() - t_pre0) * 1000.0 / float(batch_size)

        t0 = time.perf_counter()
        for _ in range(n_iters):
            sess.run(None, {in_name: x_b})
        t_fwd = (time.perf_counter() - t0) * 1000.0 / float(n_iters * batch_size)
        pre_ms_runs.append(t_pre)
        fwd_ms_runs.append(t_fwd)
        fps_runs.append(1000.0 / max(1e-6, t_pre + t_fwd))

    return {
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "threads": int(num_threads),
        "batch_size": int(batch_size),
        "pre_ms_mean": round(float(np.mean(pre_ms_runs)), 3),
        "fwd_ms_mean": round(float(np.mean(fwd_ms_runs)), 3),
        "total_ms_mean": round(float(np.mean(pre_ms_runs) + np.mean(fwd_ms_runs)), 3),
        "fps_mean": round(float(np.mean(fps_runs)), 2),
        "fps_sd": round(
            float(np.std(fps_runs, ddof=1)) if len(fps_runs) > 1 else 0.0, 2
        ),
    }


def run_stage4_decoding_hardware(device: str) -> Dict[str, Any]:
    """Stage 4: Dual Human-GT 5-Decoder Verification + Single-Session Steady-State Hardware Matrix."""
    print(
        f"\n=== STAGE 4: 5-Decoder Verification & Hardware Matrix (device={device}) ==="
    )
    stage_dir = SUITE_DIR / "stage4_decode_hw"
    stage_dir.mkdir(parents=True, exist_ok=True)
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)

    # 4A-1: Human-GT DLC-Openfield (4kp, N=100 train -> 54 official test frames)
    of_schema = PoseSchema(
        version="1.0",
        keypoints=list(OPENFIELD_KPS),
        edges=[("nose", "left_ear"), ("nose", "right_ear"), ("nose", "tail_base")],
        symmetry_pairs=[("left_ear", "right_ear")],
    )
    rng = np.random.default_rng(42)
    of_idx = rng.choice(len(tvm["ood_openfield_train"]), size=100, replace=False)
    of_tr = _project_single_animal_samples(
        [tvm["ood_openfield_train"][int(i)] for i in of_idx],
        TOPVIEW_MOUSE_27_KEYPOINTS,
        OPENFIELD_KPS,
    )
    of_te = _project_single_animal_samples(
        tvm["ood_openfield_test"], TOPVIEW_MOUSE_27_KEYPOINTS, OPENFIELD_KPS
    )
    dec_openfield = _run_5decoder_verification(
        name="dlc_openfield_4kp",
        train_samples=of_tr,
        test_samples=of_te,
        test_areas=tvm["ood_openfield_test_areas"],
        schema=of_schema,
        input_size=(192, 192),
        run_dir=stage_dir / "decode_openfield",
        device=device,
    )

    # 4A-2: Human-GT TVM5K OFT (13kp Bohacek Lab, N=78 train -> 30 held-out test frames)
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
    dec_oft13 = _run_5decoder_verification(
        name="tvm5k_oft_13kp",
        train_samples=oft_tr,
        test_samples=oft_te,
        test_areas=tvm["oft_13kp_areas"],
        schema=oft_schema,
        input_size=(192, 256),
        run_dir=stage_dir / "decode_oft13",
        device=device,
    )

    # Single-animal fair baselines on real human-GT TVM5K OFT 13-KP (FastPose v3 vs DLC-ResNet50 vs SLEAP-UNet)
    oft_baselines_json = stage_dir / "oft13_single_baselines.json"
    if oft_baselines_json.is_file():
        oft_baselines = json.loads(oft_baselines_json.read_text(encoding="utf-8"))
    else:
        print(
            "  [TVM5K OFT 13-KP] Comparing FastPose v3 vs DLC-ResNet50 vs SLEAP-UNet ...",
            flush=True,
        )
        oft_gt_ds = _samples_to_pose_dataset(
            oft_te, oft_schema, source_format="tvm5k_oft_13kp"
        )
        oft_eval_kw = dict(
            eval_keypoints=OFT_13_KPS,
            symmetry_pairs=OFT_13_SYMS,
            bbox_areas_by_frame=tvm["oft_13kp_areas"],
        )
        # FastPose v3 r18 single-animal
        fp_r18_dir = stage_dir / "oft13_fpv3_r18"
        if not (fp_r18_dir / "best.pt").is_file():
            train_fastpose(
                None,
                fp_r18_dir,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=True,
                    mode="single",
                    input_size=(192, 256),
                    kp_stride=2,
                    use_sppf=False,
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
                train_samples=oft_tr,
                val_samples=[],
            )
        p_r18 = FastPosePredictor(
            fp_r18_dir / "best.onnx", backend="onnx", device="cpu", ort_provider="cpu"
        )
        from scripts.run_fastpose_v3_publication_suite import _predict_samples_fastpose

        ev_r18 = evaluate_comprehensive_pose(
            oft_gt_ds,
            _predict_samples_fastpose(p_r18, oft_te, oft_schema),
            **oft_eval_kw,
        )
        # DLC-ResNet50 (pretrained, 35 ep)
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
            oft_gt_ds, dlc_res["pred_dataset"], **oft_eval_kw
        )
        ev_dlc["train_seconds"] = round(float(dlc_res.get("train_seconds", 0.0)), 2)
        ev_dlc["num_parameters"] = int(dlc_res.get("num_parameters", 0))
        # SLEAP-UNet (fair 80 ep, zero test-set checkpoint selection)
        sleap_res = train_and_eval_sleap_single(
            oft_tr,
            oft_te,
            oft_schema,
            input_size=(192, 256),
            epochs=80,
            batch_size=16,
            device_name=device,
            seed=42,
            val_best_checkpoint=False,
        )
        ev_sleap = evaluate_comprehensive_pose(
            oft_gt_ds, sleap_res["pred_dataset"], **oft_eval_kw
        )
        ev_sleap["train_seconds"] = round(float(sleap_res.get("train_seconds", 0.0)), 2)
        ev_sleap["num_parameters"] = int(sleap_res.get("num_parameters", 0))

        oft_baselines = {
            "fastpose_v3_shufflenet_050m": dec_oft13["decoders"][
                "local_window_soft_argmax_v21"
            ],
            "fastpose_v3_r18_318m": _strip_pf(ev_r18),
            "dlc_resnet50_1327m": _strip_pf(ev_dlc),
            "sleap_unet_195m": _strip_pf(ev_sleap),
        }
        save_json_clean(oft_baselines_json, oft_baselines)

    # 4B: Unified Single-Session Steady-State Pure-CPU Hardware Matrix & Thread Scaling
    hw_json = stage_dir / "hardware_steady_state.json"
    if hw_json.is_file():
        hw_profile = json.loads(hw_json.read_text(encoding="utf-8"))
    else:
        print(
            "  [Hardware] Running single-session 5-repeat steady-state Apple M2 CPU profiling ...",
            flush=True,
        )
        models_to_profile: List[Tuple[str, Path, Tuple[int, int], bool]] = [
            (
                "v3_r18_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_r18_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_r18_full_s42/best_int8_pc.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_h18s_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_h18s_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_h18s_full_s42/best_int8_pc.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_shuffle_int8_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_shufflenet_full_s42/best_int8_pc.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_mv3_fp32_192x320",
                SUITE_DIR / "stage1_mars/n200_v3_mv3small_full_s42/best.onnx",
                (192, 320),
                False,
            ),
            (
                "v3_mv3_cle_qat_a8w8",
                SUITE_DIR
                / "stage1_mars/n200_v3_mv3small_full_s42/cle_qat/best_qat_a8w8.onnx",
                (192, 320),
                False,
            ),
            (
                "pan_v3_shuffle_int8_192x256",
                SUITE_DIR / "stage2_panoptic/pan_v3_shuffle_dist/best_int8_pc.onnx",
                (192, 256),
                False,
            ),
            (
                "pan_v3_h18s_int8_192x256",
                SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best_int8_pc.onnx",
                (192, 256),
                False,
            ),
            (
                "td_hrnet18s_int8_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet18s_polinv/best_int8_pc.onnx",
                (256, 256),
                True,
            ),
            (
                "td_hrnet_w32_fp32_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet_w32_polinv/best.onnx",
                (256, 256),
                True,
            ),
            (
                "td_hrnet_w32_int8_256x256",
                SUITE_DIR / "stage2_panoptic/td_hrnet_w32_polinv/best_int8_pc.onnx",
                (256, 256),
                True,
            ),
        ]
        steady: Dict[str, Any] = {}
        for mname, mpath, mhw, is_td in models_to_profile:
            if not mpath.is_file():
                continue
            steady[mname] = {
                "b1": _profile_ort_steady_state(
                    mpath, mhw, num_threads=4, batch_size=1, is_topdown=is_td
                ),
                "b8": _profile_ort_steady_state(
                    mpath, mhw, num_threads=4, batch_size=8, is_topdown=is_td
                ),
            }
        # Hybrid-core 1/2/4/8 thread scaling on v3_r18_int8 & v3_h18s_int8
        thread_scaling: Dict[str, Dict[str, Any]] = {}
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
            if tpath.is_file():
                thread_scaling[tname] = {
                    f"{th}t": _profile_ort_steady_state(
                        tpath, (192, 320), num_threads=th, batch_size=1
                    )
                    for th in (1, 2, 4, 8)
                }
        # O(1) vs O(1+N) scaling (N=1, 2, 5, 10, 20 animals): single-stage v3_h18s INT8 vs cascade
        n_scaling: Dict[str, Any] = {}
        if (
            "pan_v3_h18s_int8_192x256" in steady
            and "td_hrnet18s_int8_256x256" in steady
        ):
            ss_ms = steady["pan_v3_h18s_int8_192x256"]["b1"]["total_ms_mean"]
            td_ms = steady["td_hrnet18s_int8_256x256"]["b1"]["total_ms_mean"]
            for n_anim in (1, 2, 5, 10, 20):
                casc_ms = ss_ms + n_anim * td_ms
                n_scaling[f"N={n_anim}"] = {
                    "single_stage_fps": round(1000.0 / ss_ms, 2),
                    "two_stage_cascade_fps": round(1000.0 / casc_ms, 2),
                    "speedup_ratio": round(casc_ms / ss_ms, 2),
                }
        hw_profile = {
            "steady_state_5repeat": steady,
            "hybrid_core_thread_scaling": thread_scaling,
            "animal_count_scaling": n_scaling,
        }
        save_json_clean(hw_json, hw_profile)

    out = {
        "decoder_openfield_4kp": dec_openfield,
        "decoder_tvm5k_oft_13kp": dec_oft13,
        "oft13_single_animal_baselines": oft_baselines,
        "hardware_steady_state": hw_profile,
    }
    save_json_clean(SUITE_DIR / "stage4_decode_hw.json", out)
    return out


def _pose_dataset_to_calms_array(
    ds: PoseDataset, n_frames: int, mars_kps: Sequence[str]
) -> np.ndarray:
    """Convert 2-mouse PoseDataset into (T, 2, 2, 7) array for CalMS21 feature extraction.

    Maps instance 0 = resident (or first track), instance 1 = intruder (or second track).
    Forward-fills brief missed detections cleanly so behavior features have zero NaNs.
    """
    arr = np.full((n_frames, 2, 2, len(mars_kps)), np.nan, dtype=np.float32)
    by_f = {int(f.frame_index): f for f in ds.frames}
    # Classify dataset track-naming regime:
    # - explicit_roles ("resident" / "intruder"): fixed semantic role slots.
    # - unlinked_rank ("mouse_1", "mouse_2", ...): raw per-frame confidence rank slots.
    # - linked tracklets ("track_1", "track_2", ...): stateful persistent track-ID slots
    #   that wait across temporary internal gaps (t <= track_last_frame[nm]) and chain
    #   kinematically to a newly spawned tracklet only after a track permanently ends.
    name_counts: Dict[str, int] = {}
    track_last_frame: Dict[str, int] = {}
    for f in ds.frames:
        fi = int(f.frame_index)
        for inst in f.instances:
            nm = str(inst.instance_name or f"track_{inst.track_id}")
            name_counts[nm] = name_counts.get(nm, 0) + 1
            if fi > track_last_frame.get(nm, -1):
                track_last_frame[nm] = fi

    explicit_roles = "resident" in name_counts and "intruder" in name_counts
    unlinked_rank = (
        not explicit_roles
        and bool(name_counts)
        and all(nm.startswith("mouse_") for nm in name_counts)
    )
    fixed_slots: Optional[List[str]] = None
    if explicit_roles:
        fixed_slots = ["resident", "intruder"]
    elif unlinked_rank:
        fixed_slots = ["mouse_1", "mouse_2"]

    min_track_len = 5 if n_frames >= 30 else 1

    def _inst_cent(inst: PoseInstance) -> Optional[np.ndarray]:
        pts = [
            (float(pt.x), float(pt.y))
            for kname in mars_kps
            if (pt := inst.keypoints.get(kname)) is not None and pt.is_valid
        ]
        if not pts:
            return None
        return np.mean(np.asarray(pts, dtype=np.float32), axis=0)

    slot_track: List[Optional[str]] = [None, None]
    slot_last_cent: List[Optional[np.ndarray]] = [None, None]

    for t in range(n_frames):
        # Release any linked tracklet whose final frame has strictly passed.
        if fixed_slots is None:
            for s_idx in (0, 1):
                cur_nm = slot_track[s_idx]
                if cur_nm is not None and t > track_last_frame.get(cur_nm, -1):
                    slot_track[s_idx] = None

        fr = by_f.get(t)
        if fr is None or not fr.instances:
            continue
        assigned: Dict[int, PoseInstance] = {}
        unassigned: List[Tuple[str, PoseInstance]] = []

        # 1. Match instances continuing the active track/role in each slot.
        for inst in fr.instances:
            nm = str(inst.instance_name or f"track_{inst.track_id}")
            matched_slot: Optional[int] = None
            if fixed_slots is not None:
                if nm in fixed_slots:
                    s_idx = fixed_slots.index(nm)
                    if s_idx not in assigned:
                        matched_slot = s_idx
            else:
                for s_idx in (0, 1):
                    if s_idx not in assigned and slot_track[s_idx] == nm:
                        matched_slot = s_idx
                        break
            if matched_slot is not None:
                assigned[matched_slot] = inst
            else:
                unassigned.append((nm, inst))

        # 2. Chain genuine tracklets into genuinely vacated slots (slot_track[s_idx] is None)
        #    by kinematic proximity, ignoring ephemeral <min_track_len ghost blips.
        if fixed_slots is None and unassigned:
            vacated_slots = [
                s_idx
                for s_idx in (0, 1)
                if s_idx not in assigned and slot_track[s_idx] is None
            ]
            valid_unassigned = [
                (nm, inst)
                for nm, inst in unassigned
                if name_counts.get(nm, 0) >= min_track_len and nm not in slot_track
            ]
            # Sort candidates by descending track duration so dominant tracks claim first on frame 0
            valid_unassigned.sort(
                key=lambda pair: name_counts.get(pair[0], 0), reverse=True
            )
            if len(vacated_slots) == 1 and valid_unassigned:
                s_idx = vacated_slots[0]
                ref_c = slot_last_cent[s_idx]
                if ref_c is not None:
                    best_i = min(
                        range(len(valid_unassigned)),
                        key=lambda idx_u: float(
                            np.linalg.norm(c - ref_c)
                            if (c := _inst_cent(valid_unassigned[idx_u][1])) is not None
                            else 1e9
                        ),
                    )
                else:
                    best_i = 0
                nm_u, inst_u = valid_unassigned[best_i]
                assigned[s_idx] = inst_u
                slot_track[s_idx] = nm_u
            elif len(vacated_slots) == 2 and valid_unassigned:
                cand = valid_unassigned[:2]
                if (
                    len(cand) == 2
                    and slot_last_cent[0] is not None
                    and slot_last_cent[1] is not None
                ):
                    c0 = _inst_cent(cand[0][1])
                    c1 = _inst_cent(cand[1][1])
                    if c0 is not None and c1 is not None:
                        d_keep = float(
                            np.linalg.norm(c0 - slot_last_cent[0])
                            + np.linalg.norm(c1 - slot_last_cent[1])
                        )
                        d_swap = float(
                            np.linalg.norm(c1 - slot_last_cent[0])
                            + np.linalg.norm(c0 - slot_last_cent[1])
                        )
                        if d_swap < d_keep:
                            cand = [cand[1], cand[0]]
                for s_idx, (nm_u, inst_u) in zip(vacated_slots, cand):
                    assigned[s_idx] = inst_u
                    slot_track[s_idx] = nm_u

        for slot, inst in assigned.items():
            c_now = _inst_cent(inst)
            if c_now is not None:
                slot_last_cent[slot] = c_now
            for ki, kname in enumerate(mars_kps):
                pt = inst.keypoints.get(kname)
                if pt is not None and pt.is_valid:
                    arr[t, slot, 0, ki] = float(pt.x)
                    arr[t, slot, 1, ki] = float(pt.y)

    # Bounded interpolation/fill across brief missed frames per slot/keypoint
    for slot in range(2):
        for ax in range(2):
            for ki in range(len(mars_kps)):
                s = (
                    pd.Series(arr[:, slot, ax, ki])
                    .interpolate(method="linear", limit=15, limit_direction="forward")
                    .ffill()
                    .bfill()
                    .fillna(0.0)
                    .to_numpy()
                )
                arr[:, slot, ax, ki] = s
    return arr


def _eval_lovo_classifiers(
    X_by_vid: Mapping[str, np.ndarray],
    y_by_vid: Mapping[str, np.ndarray],
    class_names: Sequence[str],
    group_by_vid: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Run strict Leave-One-Video-Out (or Leave-One-Group-Out) CV across 3 matched classifiers."""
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
        # Cluster bootstrap on per-window macro-F1 proxy (binary correctness + per-group F1)
        g_f1s = []
        for g in groups:
            m = np.array([c == g for c in all_cl])
            g_f1s.append(
                float(f1_score(yt[m], yp[m], average="macro", zero_division=0))
            )
        res[cname] = {
            "macro_f1": round(macro_f1, 4),
            "per_class_f1": {
                cn: round(float(v), 4) for cn, v in zip(class_names, per_cls)
            },
            "group_f1_mean": round(float(np.mean(g_f1s)), 4),
            "group_f1_sd": round(
                float(np.std(g_f1s, ddof=1)) if len(g_f1s) > 1 else 0.0, 4
            ),
        }
    return res


def _run_cohort_a_calms21_5videos(stage_dir: Path) -> Dict[str, Any]:
    """Cohort A: 5 Full Real CalMS21 Videos (52,184 frames) — Tracking Continuity + Human Ethology."""
    c_json = stage_dir / "cohort_a_calms21_5videos.json"
    if c_json.is_file():
        return json.loads(c_json.read_text(encoding="utf-8"))

    print(
        "  [Cohort A] Running 5-video CalMS21 FastPose v3 INT8 + Re-ID + Cutie + Human Ethology ...",
        flush=True,
    )
    # Use our Stage 1 FastPose v3 ResNet-18 N=400 INT8 checkpoint (pure CPU!)
    v3_int8 = SUITE_DIR / "stage1_mars/n400_v3_r18_scale_oks_s42/best_int8_pc.onnx"
    if not v3_int8.is_file():
        v3_int8 = SUITE_DIR / "stage1_mars/n200_v3_r18_scale_oks_s42/best_int8_pc.onnx"
    mars_schema = make_mars_schema()
    pred = FastPosePredictor(v3_int8, backend="onnx", device="cpu", ort_provider="cpu")

    calms_data = json.loads(CALMS_JSON.read_text(encoding="utf-8"))["annotator-id_0"]
    video_paths = {
        "mouse075_task1_annotator1": CALMS_VID_DIR / "mouse075_task1_annotator1.mp4",
        "mouse079_task1_annotator1": CALMS_VID_DIR / "mouse079_task1_annotator1.mp4",
        "mouse080_task1_annotator1": CALMS_VID_DIR / "mouse080_task1_annotator1.mp4",
        "mouse083_task1_annotator1": MOUSE083_SRC_DIR / "mouse083_task1_annotator1.mp4",
        "mouse084_task1_annotator1": CALMS_VID_DIR / "mouse084_task1_annotator1.mp4",
    }

    # 1. Full 4,881-frame mouse083 MOT/Cutie RLE ID ablation (honestly vs MARS reference pose!)
    m83_vid = video_paths["mouse083_task1_annotator1"]
    m83_ref_gt = load_calms_mouse083_ref_gt(
        MOUSE083_SRC_DIR / "calms21_gt_keypoints.json"
    )
    m83_raw_dir = stage_dir / "mouse083_raw_v3_int8"
    if not (m83_raw_dir / "pose_schema.json").is_file():
        m83_meta = pred.predict_video(
            m83_vid,
            m83_raw_dir,
            batch_size=8,
            temporal_smooth=False,
            appearance_reid=False,
        )
        save_json_clean(m83_raw_dir / "predict_meta.json", m83_meta)
    else:
        m83_meta = json.loads(
            (m83_raw_dir / "predict_meta.json").read_text(encoding="utf-8")
        )
    m83_fps = float(m83_meta.get("fps", 0.0))
    m83_raw_ds = read_pose_dataset(
        m83_raw_dir, source_format="labelme", pose_schema=mars_schema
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
    # Isolated stages on mouse083 (4,881 frames)
    m83_motion = link_pose_tracks_hungarian(m83_raw_ds, max_animals=2)
    m83_motion = smooth_pose_dataset_temporal(
        m83_motion, viterbi_heading=False, link_tracks=False
    )
    m83_motion_filt, _ = filter_pose_dataset(
        m83_motion, pose_schema=mars_schema, config=filter_cfg
    )

    m83_embs = extract_video_pose_appearance_features(m83_vid, m83_raw_ds)
    m83_reid = link_pose_tracks_hungarian(
        m83_raw_ds, max_animals=2, frame_embeddings=m83_embs
    )
    m83_reid_filt, _ = filter_pose_dataset(
        m83_reid, pose_schema=mars_schema, config=filter_cfg
    )

    cutie_csv = MOUSE083_SRC_DIR / "mouse083_cutie_masks_tracking.csv"
    m83_cutie_dir = stage_dir / "mouse083_cutie_corrected"
    t_aud0 = time.perf_counter()
    m83_audit = correct_pose_ids_with_cutie_masks(
        cutie_csv,
        m83_raw_dir,
        pose_schema=mars_schema,
        config=CutiePoseIDConfig(auto_rescue_chimeras=False),
        apply_changes=True,
        output_path=m83_cutie_dir,
    )
    cutie_scan_s = time.perf_counter() - t_aud0
    m83_cutie_ds = read_pose_dataset(
        m83_cutie_dir, source_format="labelme", pose_schema=mars_schema
    )
    m83_cutie_pruned, _n_ghost = _prune_ghosts(m83_cutie_ds)
    m83_cutie_filt, _ = filter_pose_dataset(
        m83_cutie_pruned, pose_schema=mars_schema, config=filter_cfg
    )

    m83_ablation = {
        "note": "Reference coordinates are CalMS21 MARS automated tracker outputs (NOT human clicks); downstream behavior labels below are official human ethologist GT.",
        "v3_int8_cpu_fps": round(m83_fps, 2),
        "cutie_rle_scan_seconds": round(cutie_scan_s, 2),
        "audit_summary": {
            "auto_verified_frames": int(m83_audit.auto_verified_frames),
            "auto_corrected_frames": int(m83_audit.auto_corrected_frames),
            "needs_review_frames": int(m83_audit.needs_review_frames),
            "n_audit_spans": len(m83_audit.audit_spans),
            "review_compression_ratio": round(
                float(m83_audit.review_compression_ratio), 2
            ),
        },
        "raw_v3_int8": eval_calms_mot_and_pose(
            m83_raw_ds, m83_ref_gt, semantic_ids=False, label="raw_v3_int8"
        ),
        "motion_only_plus_filter": eval_calms_mot_and_pose(
            m83_motion_filt,
            m83_ref_gt,
            semantic_ids=False,
            label="motion_only_plus_filter",
        ),
        "maskfree_voronoi_reid_plus_filter": eval_calms_mot_and_pose(
            m83_reid_filt,
            m83_ref_gt,
            semantic_ids=False,
            label="maskfree_voronoi_reid_plus_filter",
        ),
        "cutie_rle_id_plus_filter": eval_calms_mot_and_pose(
            m83_cutie_filt,
            m83_ref_gt,
            semantic_ids=True,
            label="cutie_rle_id_plus_filter",
        ),
    }

    # 2. Multi-Video (ALL 5 videos, 52,184 frames -> 1,739 1-s windows) Human Ethology Benchmark!
    # Run FastPose v3 INT8 at 5 Hz (every 6th frame = 8,697 frames across 5 videos, ~2.5 min CPU!)
    # and compare exact matched-rate 5-Hz kinematics against MARS reference pose at 5 Hz.
    stride_f = 6  # 30 FPS / 6 = 5 Hz (5 samples per 1-second window)
    X_mars: Dict[str, np.ndarray] = {}
    X_raw: Dict[str, np.ndarray] = {}
    X_motion: Dict[str, np.ndarray] = {}
    X_reid: Dict[str, np.ndarray] = {}
    y_human: Dict[str, np.ndarray] = {}
    vid_track_stats: Dict[str, Any] = {}

    for vkey in CALMS_FIVE_VIDEOS:
        vpath = video_paths[vkey]
        seq = calms_data[f"task1/test/{vkey}"]
        ann = np.asarray(seq["annotations"], dtype=np.int64)
        mars_kps_full = np.asarray(seq["keypoints"], dtype=np.float32)  # (T, 2, 2, 7)
        t_len = len(ann)
        sample_idx = list(range(0, t_len, stride_f))

        # Predict strided frames with FastPose v3 INT8 + extract Voronoi appearance features
        cap = cv2.VideoCapture(str(vpath))
        frames_pred: List[PoseFrame] = []
        frame_embs: Dict[int, List[Optional[np.ndarray]]] = {}
        rgbs_buf: List[np.ndarray] = []
        fidx_buf: List[int] = []
        cur_f = 0
        target_set = set(sample_idx)
        while True:
            ok, bgr = cap.read()
            if not ok or cur_f >= t_len:
                break
            if cur_f in target_set:
                rgbs_buf.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                fidx_buf.append(cur_f)
                if len(rgbs_buf) == 8:
                    preds_b = pred.predict_batch_rgb(rgbs_buf)
                    for fi, insts, rgb in zip(fidx_buf, preds_b, rgbs_buf):
                        dense_i = len(frames_pred)
                        frame_embs[dense_i] = extract_pose_appearance_features(
                            rgb, insts, edges=mars_schema.base_edges()
                        )
                        frames_pred.append(
                            PoseFrame(
                                frame_index=dense_i,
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
            for fi, insts, rgb in zip(fidx_buf, preds_b, rgbs_buf):
                dense_i = len(frames_pred)
                frame_embs[dense_i] = extract_pose_appearance_features(
                    rgb, insts, edges=mars_schema.base_edges()
                )
                frames_pred.append(
                    PoseFrame(
                        frame_index=dense_i,
                        instances=list(insts),
                        image_width=int(rgb.shape[1]),
                        image_height=int(rgb.shape[0]),
                    )
                )
        cap.release()

        raw_ds_v = PoseDataset(
            frames=frames_pred,
            keypoints=list(mars_schema.keypoints),
            edges=list(mars_schema.base_edges()),
            symmetry_pairs=list(mars_schema.symmetry_pairs),
            multi_animal=True,
        )
        mot_ds_v = link_pose_tracks_hungarian(raw_ds_v, max_animals=2)
        reid_ds_v = link_pose_tracks_hungarian(
            raw_ds_v, max_animals=2, frame_embeddings=frame_embs
        )

        # Count unique tracks and build (M, 2, 2, 7) arrays (reordering MARS to canonical keypoint order)
        m_len = len(frames_pred)
        # Align MARS keypoints order (0:nose,1:r_ear,2:l_ear,3:neck,4:r_hip,5:l_hip,6:tb) -> canon
        mars_sub = mars_kps_full[sample_idx[:m_len]][:, :, :, [0, 2, 1, 3, 5, 4, 6]]
        arr_raw = _pose_dataset_to_calms_array(raw_ds_v, m_len, mars_schema.keypoints)
        arr_mot = _pose_dataset_to_calms_array(mot_ds_v, m_len, mars_schema.keypoints)
        arr_reid = _pose_dataset_to_calms_array(reid_ds_v, m_len, mars_schema.keypoints)

        # Align track slot 0/1 of arr_reid to black/white resident/intruder by mean luminance at torso
        cap_lum = cv2.VideoCapture(str(vpath))
        slot_lums: Dict[int, List[float]] = {0: [], 1: []}
        for i_s in range(0, min(m_len, 40), 2):
            cap_lum.set(cv2.CAP_PROP_POS_FRAMES, sample_idx[i_s])
            ok_l, bgr_l = cap_lum.read()
            if not ok_l:
                continue
            gray_l = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY)
            h_l, w_l = gray_l.shape
            for sl in (0, 1):
                cx_s = int(
                    np.clip(round(float(np.mean(arr_reid[i_s, sl, 0, :]))), 4, w_l - 5)
                )
                cy_s = int(
                    np.clip(round(float(np.mean(arr_reid[i_s, sl, 1, :]))), 4, h_l - 5)
                )
                slot_lums[sl].append(
                    float(gray_l[cy_s - 4 : cy_s + 5, cx_s - 4 : cx_s + 5].mean())
                )
        cap_lum.release()
        if (
            slot_lums[0]
            and slot_lums[1]
            and float(np.mean(slot_lums[0])) > float(np.mean(slot_lums[1]))
        ):
            arr_reid = arr_reid[:, [1, 0], :, :]

        # Build 1-second windows (5 frames at 5 Hz) matching official human ethologist annotations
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
        X_mars[vkey] = calms_extract_pair_features(mars_sub, centers_w, half_win=2)
        X_raw[vkey] = calms_extract_pair_features(arr_raw, centers_w, half_win=2)
        X_motion[vkey] = calms_extract_pair_features(arr_mot, centers_w, half_win=2)
        X_reid[vkey] = calms_extract_pair_features(arr_reid, centers_w, half_win=2)
        y_human[vkey] = y_w

        mot_ids = len(
            {inst.instance_name for fr in mot_ds_v.frames for inst in fr.instances}
        )
        reid_ids = len(
            {inst.instance_name for fr in reid_ds_v.frames for inst in fr.instances}
        )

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

        vid_track_stats[vkey] = {
            "total_video_frames": int(t_len),
            "sampled_frames_5hz": int(m_len),
            "n_1s_windows": int(n_win),
            "motion_only_track_fragments": int(mot_ids),
            "voronoi_reid_track_fragments": int(reid_ids),
            "raw_id_consistency_vs_mars": round(_slot_acc(arr_raw), 4),
            "motion_id_consistency_vs_mars": round(_slot_acc(arr_mot), 4),
            "voronoi_reid_id_consistency_vs_mars": round(_slot_acc(arr_reid), 4),
        }

    etho_lovo = {
        "mars_reference_pose": _eval_lovo_classifiers(X_mars, y_human, CALMS_CLASSES),
        "fastpose_v3_raw": _eval_lovo_classifiers(X_raw, y_human, CALMS_CLASSES),
        "fastpose_v3_motion_only": _eval_lovo_classifiers(
            X_motion, y_human, CALMS_CLASSES
        ),
        "fastpose_v3_voronoi_reid": _eval_lovo_classifiers(
            X_reid, y_human, CALMS_CLASSES
        ),
    }

    out = {
        "mouse083_full_4881f_ablation": m83_ablation,
        "five_videos_summary": {
            "n_videos": len(CALMS_FIVE_VIDEOS),
            "total_frames": sum(
                v["total_video_frames"] for v in vid_track_stats.values()
            ),
            "total_1s_windows": sum(
                v["n_1s_windows"] for v in vid_track_stats.values()
            ),
            "mean_motion_fragments": round(
                float(
                    np.mean(
                        [
                            v["motion_only_track_fragments"]
                            for v in vid_track_stats.values()
                        ]
                    )
                ),
                2,
            ),
            "mean_reid_fragments": round(
                float(
                    np.mean(
                        [
                            v["voronoi_reid_track_fragments"]
                            for v in vid_track_stats.values()
                        ]
                    )
                ),
                2,
            ),
            "mean_reid_id_consistency": round(
                float(
                    np.mean(
                        [
                            v["voronoi_reid_id_consistency_vs_mars"]
                            for v in vid_track_stats.values()
                        ]
                    )
                ),
                4,
            ),
            "mean_motion_id_consistency": round(
                float(
                    np.mean(
                        [
                            v["motion_id_consistency_vs_mars"]
                            for v in vid_track_stats.values()
                        ]
                    )
                ),
                4,
            ),
            "per_video": vid_track_stats,
        },
        "five_video_lovo_human_ethology": etho_lovo,
    }
    save_json_clean(c_json, out)
    return out


def _run_cohort_b_trimouse_identical_cutie(stage_dir: Path) -> Dict[str, Any]:
    """Cohort B: Non-circular Real 3-Identical-Mouse maDLC Tri-Mouse Dense Clips with
    Frame-0-Seeded Cutie VOS + LVO FastPose v3 + Cutie Pose ID Correction."""
    c_json = stage_dir / "cohort_b_trimouse_identical_cutie.json"
    if c_json.is_file():
        return json.loads(c_json.read_text(encoding="utf-8"))

    print(
        "  [Cohort B] Running REAL Frame-0 Cutie VOS + LVO FastPose v3 on 3-identical-mouse maDLC Tri-Mouse ...",
        flush=True,
    )
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    # Use LVO-trained FastPose v3 (trained strictly on the 5 OTHER videos -> unseen dense clips!)
    lvo_ckpt = SUITE_DIR / "stage3_fewshot/trimouse_lvo_n53_v3_h18s_s42/best.onnx"
    if not lvo_ckpt.is_file():
        lvo_ckpt = SUITE_DIR / "stage2_panoptic/pan_v3_h18s_dist/best.onnx"
    pred = FastPosePredictor(lvo_ckpt, backend="onnx", device="cpu", ort_provider="cpu")
    tri_schema = tri["schema_12"]

    # Dense clips in the held-out test videos (videocompressed11short & videocompressed06short)
    dense_vids = ("videocompressed11short", "videocompressed06short")
    labeled_dir = MADLC_ROOT / "trimice-dlc-2021-06-22" / "labeled-data"
    engine = CutieEngine(device="cpu", model_weights_path=str(CUTIE_WEIGHTS))
    max_internal_size = int(getattr(engine.cfg, "max_internal_size", 480) or 480)

    clip_reports: List[Dict[str, Any]] = []
    tot_assign = 0
    raw_id_ok = 0
    motion_id_ok = 0
    cutie_id_ok = 0
    swap_detected_count = 0

    for vname in dense_vids:
        vdir = labeled_dir / vname
        df = pd.read_csv(
            vdir / "CollectedData_dlc.csv", header=[0, 1, 2, 3], index_col=0
        )
        df.columns = df.columns.droplevel(0)  # (ind, bp, coord)
        rows_sorted = sorted(df.index, key=lambda r: _parse_frame_num(str(r)))
        # Split into contiguous sub-clips (dt <= 20 frames) matching vlm-research-bench rule
        sub_clips: List[List[str]] = []
        for r in rows_sorted:
            fnum = _parse_frame_num(str(r))
            if not sub_clips or (fnum - _parse_frame_num(str(sub_clips[-1][-1])) > 20):
                sub_clips.append([str(r)])
            else:
                sub_clips[-1].append(str(r))

        for ci, clip_rows in enumerate(sub_clips):
            if len(clip_rows) < 5:
                continue
            # 1. Seed real CutieEngine ONCE on Frame 0 and propagate autonomously!
            engine.reset_inference_core()
            cutie_masks_by_f: Dict[int, Dict[str, np.ndarray]] = {}
            gt_cents_by_f: Dict[int, Dict[str, np.ndarray]] = {}
            pred_frames: List[PoseFrame] = []
            for fi, r_idx in enumerate(clip_rows):
                img_p = vdir / Path(r_idx).name
                bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                pts_by_m, cent_by_m = _extract_gt_points(df, r_idx)
                gt_cents_by_f[fi] = cent_by_m

                out_size = tuple(rgb.shape[:2])
                img_res = resize_frame_for_inference(rgb, max_internal_size)
                img_t = image_to_torch(img_res, device=engine.device)
                with torch.inference_mode():
                    if fi == 0:
                        seed_m, _ = _build_seed_index_mask(gray, pts_by_m)
                        prob = engine.inference_core.step(
                            img_t,
                            torch.from_numpy(np.ascontiguousarray(seed_m)),
                            objects=[1, 2, 3],
                            idx_mask=True,
                            force_permanent=True,
                            return_index_mask=True,
                            output_size=out_size,
                        )
                    else:
                        prob = engine.inference_core.step(
                            img_t,
                            return_index_mask=True,
                            output_size=out_size,
                        )
                idx_m = torch_prob_to_numpy_mask(prob)
                if idx_m.shape != gray.shape:
                    idx_m = cv2.resize(
                        idx_m.astype(np.uint8),
                        (gray.shape[1], gray.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                cutie_masks_by_f[fi] = {
                    TRI_INDIVIDUALS[oi - 1]: (idx_m == oi) for oi in (1, 2, 3)
                }

                # Predict with LVO FastPose v3 (strictly unseen video!)
                insts_27 = pred.predict_image(rgb)
                insts_12: List[PoseInstance] = []
                for ii, inst in enumerate(insts_27):
                    k12 = {
                        k: inst.keypoints[k]
                        for k in MADLC_TRIMOUSE_KPS
                        if k in inst.keypoints and inst.keypoints[k].is_valid
                    }
                    if k12:
                        insts_12.append(
                            PoseInstance(
                                instance_name=f"mouse_{ii + 1}",
                                keypoints=k12,
                                track_id=ii + 1,
                                score=inst.score,
                                is_predicted=True,
                            )
                        )
                pred_frames.append(
                    PoseFrame(
                        frame_index=fi,
                        instances=insts_12,
                        image_width=int(rgb.shape[1]),
                        image_height=int(rgb.shape[0]),
                    )
                )

            raw_fnums = [_parse_frame_num(str(r)) for r in clip_rows]
            dts = [
                int(raw_fnums[i + 1] - raw_fnums[i]) for i in range(len(raw_fnums) - 1)
            ]
            clip_rgbs: List[np.ndarray] = []
            for r_idx in clip_rows:
                bgr_c = cv2.imread(str(vdir / Path(r_idx).name), cv2.IMREAD_COLOR)
                clip_rgbs.append(cv2.cvtColor(bgr_c, cv2.COLOR_BGR2RGB))

            raw_ds = PoseDataset(
                frames=pred_frames,
                keypoints=list(MADLC_TRIMOUSE_KPS),
                edges=list(tri_schema.base_edges()),
                symmetry_pairs=list(MADLC_TRIMOUSE_SYMS),
                multi_animal=True,
            )
            mot_ds = link_pose_tracks_hungarian(raw_ds, max_animals=3)
            from annolid.pose.temporal import (
                _compute_cooccur_separability,
                extract_pose_appearance_features,
                pose_appearance_distance,
            )

            vor_embs: Dict[int, List[Optional[np.ndarray]]] = {
                int(fr_f.frame_index): extract_pose_appearance_features(
                    rgb_f, fr_f.instances, edges=tri_schema.base_edges()
                )
                for rgb_f, fr_f in zip(clip_rgbs, raw_ds.frames)
            }
            cooccur_dists_b: List[float] = []
            for fr_f in raw_ds.frames:
                embs_f = vor_embs.get(int(fr_f.frame_index), [])
                cents_v: List[Optional[Tuple[float, float]]] = []
                for inst_v in fr_f.instances:
                    pts_v = [
                        (float(p.x), float(p.y))
                        for p in inst_v.keypoints.values()
                        if p is not None and p.is_valid
                    ]
                    cents_v.append(
                        (
                            float(np.mean([p[0] for p in pts_v])),
                            float(np.mean([p[1] for p in pts_v])),
                        )
                        if pts_v
                        else None
                    )
                for i_v in range(len(embs_f)):
                    for j_v in range(i_v + 1, len(embs_f)):
                        ci_v, cj_v = cents_v[i_v], cents_v[j_v]
                        ei_v, ej_v = embs_f[i_v], embs_f[j_v]
                        if (
                            ci_v is not None
                            and cj_v is not None
                            and ei_v is not None
                            and ej_v is not None
                            and float(np.hypot(ci_v[0] - cj_v[0], ci_v[1] - cj_v[1]))
                            >= 90.0
                        ):
                            cooccur_dists_b.append(pose_appearance_distance(ei_v, ej_v))
            vor_med_dist, vor_sep_scale = _compute_cooccur_separability(cooccur_dists_b)
            vor_ds = link_pose_tracks_hungarian(
                raw_ds, max_animals=3, frame_embeddings=vor_embs
            )
            # Persist clip poses + Cutie polygon masks to exercise exact production CutiePoseID code!
            clip_work = stage_dir / f"tri_clip_{vname}_{ci}"
            raw_dir = clip_work / "poses_raw"
            mask_dir = clip_work / "masks_cutie"
            corr_dir = clip_work / "poses_corrected"
            raw_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            write_pose_to_labelme_dir(
                raw_ds,
                raw_dir,
                overwrite=True,
                pose_schema_override=tri_schema,
                prefix_labels_with_instance=True,
            )

            def _write_cutie_mask_dir(
                m_by_f: Mapping[int, Mapping[str, np.ndarray]], dst: Path
            ) -> None:
                dst.mkdir(parents=True, exist_ok=True)
                for f_i, mdict in m_by_f.items():
                    shapes = []
                    h_m, w_m = 480, 640
                    for mname, bmask in mdict.items():
                        h_m, w_m = int(bmask.shape[0]), int(bmask.shape[1])
                        if int(bmask.sum()) < 20:
                            continue
                        cnts, _ = cv2.findContours(
                            bmask.astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        if not cnts:
                            continue
                        big = max(cnts, key=cv2.contourArea)
                        if len(big) >= 3:
                            pts = [[float(p[0][0]), float(p[0][1])] for p in big]
                            shapes.append(
                                {
                                    "label": mname,
                                    "points": pts,
                                    "group_id": None,
                                    "shape_type": "polygon",
                                    "flags": {},
                                }
                            )
                    payload = {
                        "version": "5.0.1",
                        "flags": {},
                        "shapes": shapes,
                        "imagePath": f"{f_i:09d}.png",
                        "imageData": None,
                        "imageHeight": h_m,
                        "imageWidth": w_m,
                    }
                    save_json_clean(dst / f"{f_i:09d}.json", payload)

            _write_cutie_mask_dir(cutie_masks_by_f, mask_dir)
            audit_rep = correct_pose_ids_with_cutie_masks(
                mask_dir,
                raw_dir,
                pose_schema=tri_schema,
                config=CutiePoseIDConfig(auto_rescue_chimeras=False),
                apply_changes=True,
                output_path=corr_dir,
            )
            cutie_corr_ds = read_pose_dataset(
                corr_dir, source_format="labelme", pose_schema=tri_schema
            )

            # Evaluate semantic identity accuracy (matching Frame-0 mus1/mus2/mus3 GT centroids)
            def _clip_id_acc(
                ds_eval: PoseDataset,
                use_semantic_names: bool,
                cents_map: Mapping[int, Mapping[str, np.ndarray]] = gt_cents_by_f,
                n_rows: int = len(clip_rows),
            ) -> Tuple[int, int]:
                id_to_mus_votes: Dict[Tuple[str, str], int] = {}
                frame_matches: List[Tuple[int, str, str]] = []
                for fr in ds_eval.frames:
                    fi = int(fr.frame_index)
                    gt_c = cents_map.get(fi) or {}
                    for inst in fr.instances:
                        pts = [
                            (p.x, p.y) for p in inst.keypoints.values() if p.is_valid
                        ]
                        if not pts or not gt_c:
                            continue
                        pc = np.mean(pts, axis=0)
                        best_m = min(
                            gt_c.keys(),
                            key=lambda m: float(np.linalg.norm(pc - gt_c[m])),
                        )
                        best_d = float(np.linalg.norm(pc - gt_c[best_m]))
                        if best_d <= 80.0:
                            pname = str(inst.instance_name)
                            frame_matches.append((fi, pname, best_m))
                            id_to_mus_votes[(pname, best_m)] = (
                                id_to_mus_votes.get((pname, best_m), 0) + 1
                            )
                if use_semantic_names:
                    ok = sum(1 for _fi, pn, bm in frame_matches if pn == bm)
                else:
                    pnames = sorted({pn for _, pn, _ in frame_matches})
                    used_m: set[str] = set()
                    pmap: Dict[str, str] = {}
                    for pn in sorted(
                        pnames,
                        key=lambda p: max(
                            (id_to_mus_votes.get((p, m), 0) for m in TRI_INDIVIDUALS),
                            default=0,
                        ),
                        reverse=True,
                    ):
                        best_m = max(
                            (m for m in TRI_INDIVIDUALS if m not in used_m),
                            key=lambda m: id_to_mus_votes.get((pn, m), 0),
                            default=None,
                        )
                        if best_m is not None:
                            pmap[pn] = best_m
                            used_m.add(best_m)
                    ok = sum(1 for _fi, pn, bm in frame_matches if pmap.get(pn) == bm)
                return ok, n_rows * 3

            r_ok, n_a = _clip_id_acc(raw_ds, use_semantic_names=False)
            m_ok, _ = _clip_id_acc(mot_ds, use_semantic_names=False)
            v_ok, _ = _clip_id_acc(vor_ds, use_semantic_names=False)
            c_ok, _ = _clip_id_acc(cutie_corr_ds, use_semantic_names=True)
            tot_assign += n_a
            raw_id_ok += r_ok
            motion_id_ok += m_ok
            cutie_id_ok += c_ok

            # Ecologically valid pose-track swap injection against intact Cutie masks:
            # Find the closest-contact frame in interior [2, len-2] and swap the two closest
            # linked pose tracks from swap_f onward, then test tight onset localization
            # (|frame_start - swap_f| <= 2) and post-audit pose auto-repair to 100%!
            cand_frames = list(range(2, max(3, len(clip_rows) - 2)))
            best_pair_by_f: Dict[int, Tuple[float, str, str]] = {}
            for f_idx in cand_frames:
                insts_f = mot_ds.frames[f_idx].instances
                cents_f: List[Tuple[str, np.ndarray]] = []
                for inst_f in insts_f:
                    pts_f = [
                        (p.x, p.y)
                        for p in inst_f.keypoints.values()
                        if p is not None and p.is_valid
                    ]
                    if pts_f:
                        cents_f.append(
                            (
                                str(inst_f.instance_name or f"track_{inst_f.track_id}"),
                                np.mean(pts_f, axis=0),
                            )
                        )
                if len(cents_f) >= 2:
                    min_d = 1e9
                    pair_nm = (cents_f[0][0], cents_f[1][0])
                    for a_i in range(len(cents_f)):
                        for b_i in range(a_i + 1, len(cents_f)):
                            d_ab = float(
                                np.linalg.norm(cents_f[a_i][1] - cents_f[b_i][1])
                            )
                            if d_ab < min_d:
                                min_d = d_ab
                                pair_nm = (cents_f[a_i][0], cents_f[b_i][0])
                    best_pair_by_f[f_idx] = (min_d, pair_nm[0], pair_nm[1])

            if best_pair_by_f:
                swap_f = min(best_pair_by_f.keys(), key=lambda k: best_pair_by_f[k][0])
                swap_min_dist_px, sw_a, sw_b = best_pair_by_f[swap_f]
            else:
                swap_f = len(clip_rows) // 2
                swap_min_dist_px, sw_a, sw_b = 0.0, "track_1", "track_2"

            swapped_pose_frames: List[PoseFrame] = []
            for fr_m in mot_ds.frames:
                f_i = int(fr_m.frame_index)
                if f_i < swap_f:
                    swapped_pose_frames.append(fr_m)
                else:
                    new_insts: List[PoseInstance] = []
                    for inst_m in fr_m.instances:
                        nm_m = str(inst_m.instance_name or f"track_{inst_m.track_id}")
                        if nm_m == sw_a:
                            new_nm = sw_b
                        elif nm_m == sw_b:
                            new_nm = sw_a
                        else:
                            new_nm = nm_m
                        new_insts.append(
                            PoseInstance(
                                instance_name=new_nm,
                                keypoints=dict(inst_m.keypoints),
                                track_id=inst_m.track_id,
                                score=inst_m.score,
                                is_predicted=True,
                            )
                        )
                    swapped_pose_frames.append(
                        PoseFrame(
                            frame_index=f_i,
                            instances=new_insts,
                            image_width=fr_m.image_width,
                            image_height=fr_m.image_height,
                        )
                    )
            swapped_mot_ds = PoseDataset(
                frames=swapped_pose_frames,
                keypoints=list(MADLC_TRIMOUSE_KPS),
                edges=list(tri_schema.base_edges()),
                symmetry_pairs=list(MADLC_TRIMOUSE_SYMS),
                multi_animal=True,
            )
            pre_repair_ok, _ = _clip_id_acc(swapped_mot_ds, use_semantic_names=False)
            sw_pose_dir = clip_work / "poses_swapped_linked"
            sw_repaired_dir = clip_work / "poses_swapped_repaired"
            write_pose_to_labelme_dir(
                swapped_mot_ds,
                sw_pose_dir,
                overwrite=True,
                pose_schema_override=tri_schema,
                prefix_labels_with_instance=True,
            )
            sw_audit = correct_pose_ids_with_cutie_masks(
                mask_dir,
                sw_pose_dir,
                pose_schema=tri_schema,
                config=CutiePoseIDConfig(auto_rescue_chimeras=False),
                apply_changes=True,
                output_path=sw_repaired_dir,
            )
            repaired_ds = read_pose_dataset(
                sw_repaired_dir, source_format="labelme", pose_schema=tri_schema
            )
            repaired_ok, _ = _clip_id_acc(repaired_ds, use_semantic_names=True)
            sw_onset_hit = any(
                abs(int(sp.frame_start) - int(swap_f)) <= 2
                for sp in sw_audit.audit_spans
            )
            sw_repaired_100 = bool(repaired_ok == n_a and pre_repair_ok < n_a)
            sw_hit = bool(sw_onset_hit and sw_repaired_100)
            if sw_hit:
                swap_detected_count += 1

            clip_reports.append(
                {
                    "clip": f"{vname}_clip{ci}",
                    "n_frames": len(clip_rows),
                    "n_assignments": n_a,
                    "raw_frame_span": [int(raw_fnums[0]), int(raw_fnums[-1])],
                    "inter_frame_dts": dts,
                    "max_dt_frames": max(dts) if dts else 1,
                    "is_strictly_contiguous_dt1": bool(all(d == 1 for d in dts)),
                    "raw_id_acc": round(r_ok / max(1, n_a), 4),
                    "motion_id_acc": round(m_ok / max(1, n_a), 4),
                    "voronoi_reid_id_acc": round(v_ok / max(1, n_a), 4),
                    "voronoi_cooccur_median_dist": round(float(vor_med_dist), 4),
                    "voronoi_sep_scale": round(float(vor_sep_scale), 4),
                    "cutie_pose_id_acc": round(c_ok / max(1, n_a), 4),
                    "n_audit_spans": len(audit_rep.audit_spans),
                    "swap_injected_frame": int(swap_f),
                    "swap_min_pair_dist_px": round(float(swap_min_dist_px), 1),
                    "swapped_linked_pre_repair_acc": round(
                        pre_repair_ok / max(1, n_a), 4
                    ),
                    "swapped_linked_post_cutie_repair_acc": round(
                        repaired_ok / max(1, n_a), 4
                    ),
                    "swap_onset_within_2f": bool(sw_onset_hit),
                    "swap_auto_repaired_to_100pct": bool(sw_repaired_100),
                    "injected_swap_detected_at_mid": bool(sw_hit),
                }
            )

    out = {
        "dataset": "Official maDLC Tri-Mouse dense clips (3 coat-identical dark C57BL/6 mice, 12 human KPs)",
        "n_clips": len(clip_reports),
        "total_frames": sum(c["n_frames"] for c in clip_reports),
        "total_assignments": int(tot_assign),
        "raw_fastpose_id_acc": round(raw_id_ok / max(1, tot_assign), 4),
        "motion_only_id_acc": round(motion_id_ok / max(1, tot_assign), 4),
        "cutie_pose_id_acc": round(cutie_id_ok / max(1, tot_assign), 4),
        "injected_swap_detection_rate": round(
            swap_detected_count / max(1, len(clip_reports)), 4
        ),
        "clips": clip_reports,
    }
    save_json_clean(c_json, out)
    return out


def _extract_egocentric_oft_window_features(
    xy_13: np.ndarray,  # (T_5hz, 13, 2) ordered as STURMAN_MOUSE_PARTS
    win_centers: np.ndarray,
    half_win: int = 2,
) -> np.ndarray:
    """Extract strictly egocentric 13-KP mouse kinematics (zero arena coordinates) per 1-s window."""
    # STURMAN_MOUSE_PARTS: 0:nose, 1:headcentre, 2:neck, 3:earl, 4:earr, 5:bodycentre,
    # 6:bcl, 7:bcr, 8:hipl, 9:hipr, 10:tailbase, 11:tailcentre, 12:tailtip
    t_len = xy_13.shape[0]
    nose = xy_13[:, 0]
    neck = xy_13[:, 2]
    earl = xy_13[:, 3]
    earr = xy_13[:, 4]
    bc = xy_13[:, 5]
    bcl = xy_13[:, 6]
    bcr = xy_13[:, 7]
    hipl = xy_13[:, 8]
    hipr = xy_13[:, 9]
    tb = xy_13[:, 10]
    tt = xy_13[:, 12]

    body_len = np.linalg.norm(nose - tb, axis=1)
    med_bl = max(25.0, float(np.nanmedian(body_len)))
    head_len = np.linalg.norm(nose - neck, axis=1) / med_bl
    trunk_len = np.linalg.norm(neck - tb, axis=1) / med_bl
    ear_span = np.linalg.norm(earl - earr, axis=1) / med_bl
    body_w = np.linalg.norm(bcl - bcr, axis=1) / med_bl
    hip_w = np.linalg.norm(hipl - hipr, axis=1) / med_bl
    tail_len = np.linalg.norm(tb - tt, axis=1) / med_bl
    nose_bc = np.linalg.norm(nose - bc, axis=1) / med_bl
    body_ratio = body_len / med_bl
    # Head-to-trunk angle cosine (grooming / rearing curl)
    v_h = nose - neck
    v_t = neck - tb
    cos_ht = np.sum(v_h * v_t, axis=1) / (
        np.linalg.norm(v_h, axis=1) * np.linalg.norm(v_t, axis=1) + 1e-4
    )
    # Speeds
    sp_bc = np.zeros(t_len, dtype=np.float32)
    sp_nose = np.zeros(t_len, dtype=np.float32)
    sp_bc[1:] = np.linalg.norm(np.diff(bc, axis=0), axis=1) / med_bl
    sp_nose[1:] = np.linalg.norm(np.diff(nose, axis=0), axis=1) / med_bl
    # Heading angular speed
    ang = np.arctan2(v_t[:, 1], v_t[:, 0])
    ang_sp = np.zeros(t_len, dtype=np.float32)
    d_ang = np.diff(ang)
    d_ang = (d_ang + np.pi) % (2 * np.pi) - np.pi
    ang_sp[1:] = np.abs(d_ang)

    frame_feats = np.stack(
        [
            body_ratio,
            head_len,
            trunk_len,
            ear_span,
            body_w,
            hip_w,
            tail_len,
            nose_bc,
            cos_ht,
            sp_bc,
            sp_nose,
            ang_sp,
        ],
        axis=1,
    )
    frame_feats = np.nan_to_num(frame_feats, nan=0.0, posinf=0.0, neginf=0.0)
    rows: List[np.ndarray] = []
    for c in win_centers:
        i0 = max(0, int(c) - half_win)
        i1 = min(t_len, int(c) + half_win + 1)
        seg = frame_feats[i0:i1]
        rows.append(
            np.concatenate(
                [seg.mean(axis=0), seg.std(axis=0), seg.min(axis=0), seg.max(axis=0)]
            )
        )
    return np.asarray(rows, dtype=np.float32)


def _run_cohort_c_sturman_oft_8videos(stage_dir: Path, device: str) -> Dict[str, Any]:
    """Cohort C: 8 Full Real Sturman OFT Videos (121,854 frames, 4 cameras, 3-rater human GT).
    Trains FastPose v3 strictly on 108 human-labeled TVM5K OFT frames (0 frames from Sturman videos!)
    and benchmarks 8-video LOVO + 4-camera LOCO 3-rater human behavior classification vs 25M DLC ResNet-50."""
    c_json = stage_dir / "cohort_c_sturman_oft_8videos.json"
    if c_json.is_file():
        return json.loads(c_json.read_text(encoding="utf-8"))

    print(
        "  [Cohort C] Training FastPose v3 on 108 TVM5K OFT frames -> 8 Sturman OFT videos (3-rater ethology) ...",
        flush=True,
    )
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    oft_schema = PoseSchema(
        version="1.0",
        keypoints=list(OFT_13_KPS),
        edges=list(OFT_13_EDGES),
        symmetry_pairs=list(OFT_13_SYMS),
    )
    oft_108 = _project_single_animal_samples(
        tvm["oft_13kp_all"], TOPVIEW_MOUSE_27_KEYPOINTS, OFT_13_KPS
    )
    # Train compact 0.50M ShuffleNetV2 (0.87 MB INT8) AND 3.18M ResNet-18 strictly on 108 TVM5K OFT frames!
    models_oft: Dict[str, Path] = {}
    for tag, bb, var in [
        ("v3_shufflenet_int8", "shufflenet_v2", "nano"),
        ("v3_r18_int8", "resnet18", "small"),
    ]:
        rdir = stage_dir / f"oft108_{tag}"
        i8 = rdir / "best_int8_pc.onnx"
        if not i8.is_file():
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
                train_samples=oft_108,
                val_samples=[],
            )
            cal_imgs = [_load_rgb(s) for s in oft_108[:48]]
            quantize_fastpose_onnx_int8(
                rdir / "best.onnx",
                i8,
                calibration_images_rgb=cal_imgs,
                per_channel=True,
            )
        models_oft[tag] = i8

    # Load 3-rater human behavior labels and Sturman's DLC ResNet-50 CSVs for the 8 videos
    dlc_map, human_bouts = load_sturman_human_labels()
    stride_f = 5  # 25 FPS / 5 = 5 Hz (5 frames per 1-second window)
    # Exact 1-to-1 order mapping from OFT_13_KPS -> STURMAN_MOUSE_PARTS
    # OFT_13_KPS is already aligned to STURMAN_MOUSE_PARTS order!
    assert len(OFT_13_KPS) == len(STURMAN_MOUSE_PARTS) == 13

    X_dlc: Dict[str, np.ndarray] = {}
    X_fp: Dict[str, Dict[str, np.ndarray]] = {tag: {} for tag in models_oft}
    y_cons: Dict[str, np.ndarray] = {}
    cam_by_vid: Dict[str, str] = {}
    fps_by_model: Dict[str, List[float]] = {tag: [] for tag in models_oft}
    total_frames = 0

    predictors = {
        tag: FastPosePredictor(p, backend="onnx", device="cpu", ort_provider="cpu")
        for tag, p in models_oft.items()
    }

    for mid in STURMAN_VIDEO_MICE:
        vpath = STURMAN_OFT_DIR / "videos" / f"{mid}.mp4"
        dlc_name = dlc_map[mid]
        dlc_csv = (
            STURMAN_OFT_DIR
            / "dlc_csvs"
            / (dlc_name if dlc_name.endswith(".csv") else f"{dlc_name}.csv")
        )
        cam_by_vid[mid] = _camera_from_dlc_name(dlc_map[mid])

        # Load DLC ResNet-50 CSV
        df_dlc = pd.read_csv(dlc_csv, header=[0, 1, 2], index_col=0)
        df_dlc.columns = df_dlc.columns.droplevel(0)  # (bp, coord)
        n_f = len(df_dlc)
        total_frames += n_f
        _, cons_f, agree_f = rasterize_sturman_labels(n_f, human_bouts[mid])

        sample_idx = list(range(0, n_f, stride_f))
        m_len = len(sample_idx)
        xy_dlc = np.zeros((m_len, 13, 2), dtype=np.float32)
        for ki, bp in enumerate(STURMAN_MOUSE_PARTS):
            xy_dlc[:, ki, 0] = df_dlc[(bp, "x")].to_numpy(dtype=np.float32)[sample_idx]
            xy_dlc[:, ki, 1] = df_dlc[(bp, "y")].to_numpy(dtype=np.float32)[sample_idx]

        # Read strided RGB frames once and run both INT8 FastPose v3 models
        cap = cv2.VideoCapture(str(vpath))
        rgbs_5hz: List[np.ndarray] = []
        cur = 0
        target_set = set(sample_idx)
        while True:
            ok, bgr = cap.read()
            if not ok or cur >= n_f:
                break
            if cur in target_set:
                rgbs_5hz.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cur += 1
        cap.release()
        m_len = min(m_len, len(rgbs_5hz))
        xy_dlc = xy_dlc[:m_len]

        # 1-second windows (5 samples at 5 Hz) where 2-of-3 raters agree
        w_sz = 5
        n_win = m_len // w_sz
        win_centers: List[int] = []
        win_labels: List[int] = []
        for w in range(n_win):
            f0 = sample_idx[w * w_sz]
            f1 = min(n_f, f0 + 25)
            seg_c = cons_f[f0:f1]
            seg_a = agree_f[f0:f1]
            if float(np.mean(seg_a >= 2)) >= 0.8:
                win_centers.append(w * w_sz + w_sz // 2)
                win_labels.append(int(np.bincount(seg_c).argmax()))
        c_arr = np.asarray(win_centers, dtype=np.int64)
        y_cons[mid] = np.asarray(win_labels, dtype=np.int64)
        X_dlc[mid] = _extract_egocentric_oft_window_features(xy_dlc, c_arr, half_win=2)

        for tag, pr in predictors.items():
            xy_p = np.full((m_len, 13, 2), np.nan, dtype=np.float32)
            t0 = time.perf_counter()
            for i0 in range(0, m_len, 8):
                chunk = rgbs_5hz[i0 : i0 + 8]
                outs = pr.predict_batch_rgb(chunk)
                for j, insts in enumerate(outs):
                    if not insts:
                        continue
                    kdict = insts[0].keypoints
                    for ki, kname in enumerate(OFT_13_KPS):
                        pt = kdict.get(kname)
                        if pt is not None and pt.is_valid:
                            xy_p[i0 + j, ki, 0] = float(pt.x)
                            xy_p[i0 + j, ki, 1] = float(pt.y)
            dt = time.perf_counter() - t0
            fps_by_model[tag].append(float(m_len) / max(1e-6, dt))
            for ki in range(13):
                for ax in range(2):
                    xy_p[:, ki, ax] = (
                        pd.Series(xy_p[:, ki, ax])
                        .ffill()
                        .bfill()
                        .fillna(0.0)
                        .to_numpy()
                    )
            X_fp[tag][mid] = _extract_egocentric_oft_window_features(
                xy_p, c_arr, half_win=2
            )

    out = {
        "dataset": "Sturman et al. (2020) Open Field Test (8 full videos, 4 cameras, 3-rater human GT)",
        "n_videos": len(STURMAN_VIDEO_MICE),
        "n_cameras": len(set(cam_by_vid.values())),
        "total_video_frames": int(total_frames),
        "total_consensus_1s_windows": int(sum(len(v) for v in y_cons.values())),
        "fastpose_training_budget": "108 human-labeled TVM5K OFT frames (0 frames from Sturman videos)",
        "pure_cpu_int8_fps": {
            tag: round(float(np.mean(v)), 2) for tag, v in fps_by_model.items()
        },
        "model_sizes_mb": {
            tag: round(p.stat().st_size / (1024 * 1024), 3)
            for tag, p in models_oft.items()
        },
        "lovo_8video_cv": {
            "dlc_resnet50_25m": _eval_lovo_classifiers(X_dlc, y_cons, OFT_CLASSES),
            **{
                tag: _eval_lovo_classifiers(X_fp[tag], y_cons, OFT_CLASSES)
                for tag in models_oft
            },
        },
        "loco_4camera_cv": {
            "dlc_resnet50_25m": _eval_lovo_classifiers(
                X_dlc, y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
            ),
            **{
                tag: _eval_lovo_classifiers(
                    X_fp[tag], y_cons, OFT_CLASSES, group_by_vid=cam_by_vid
                )
                for tag in models_oft
            },
        },
    }
    save_json_clean(c_json, out)
    return out


def run_stage5_downstream(device: str) -> Dict[str, Any]:
    print(
        "\n=== STAGE 5: Multi-Video Tracking, Real Identical-Coat Cutie ID & Human Ethology ==="
    )
    stage_dir = SUITE_DIR / "stage5_downstream"
    stage_dir.mkdir(parents=True, exist_ok=True)
    cohort_a = _run_cohort_a_calms21_5videos(stage_dir)
    cohort_b = _run_cohort_b_trimouse_identical_cutie(stage_dir)
    cohort_c = _run_cohort_c_sturman_oft_8videos(stage_dir, device)
    out = {
        "cohort_a_calms21_5videos": cohort_a,
        "cohort_b_trimouse_identical_cutie": cohort_b,
        "cohort_c_sturman_oft_8videos": cohort_c,
    }
    save_json_clean(SUITE_DIR / "stage5_downstream.json", out)
    return out


def merge_canonical_suite_json() -> Path:
    merged: Dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for key, fname in (
        ("stage1_mars", "stage1_mars.json"),
        ("stage2_panoptic", "stage2_panoptic.json"),
        ("stage3_fewshot", "stage3_fewshot.json"),
        ("stage4_decode_hw", "stage4_decode_hw.json"),
        ("stage5_downstream", "stage5_downstream.json"),
    ):
        p = SUITE_DIR / fname
        if p.is_file():
            merged[key] = json.loads(p.read_text(encoding="utf-8"))
    save_json_clean(FINAL_PAPER_JSON, merged)
    print(f"\nMerged canonical suite JSON -> {FINAL_PAPER_JSON}", flush=True)
    return FINAL_PAPER_JSON


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("stage4", "stage5", "merge", "all"),
        default="all",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    dev = args.device
    if dev == "auto":
        dev = (
            "mps"
            if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if args.stage in ("stage4", "all"):
        run_stage4_decoding_hardware(dev)
    if args.stage in ("stage5", "all"):
        run_stage5_downstream(dev)
    if args.stage in ("merge", "all"):
        merge_canonical_suite_json()


if __name__ == "__main__":
    main()
