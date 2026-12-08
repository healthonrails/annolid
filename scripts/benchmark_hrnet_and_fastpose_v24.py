#!/usr/bin/env python3
"""SuperAnimal HRNet-W32 Reproduction & Annolid FastPose v2.4 Improvement Benchmark.

Reproduces Ye et al. (2024, Nature Communications / arXiv:2203.07436, Table S1)
Top-Down HRNet-W32 on SuperAnimal-TopViewMouse-5K (11-lab leave-one-out split holding
out DLC-Openfield & 3-mouse TriMouse, plus external Caltech MARS mars_eval_400) and
quantitatively evaluates three FastPose v2.4 upgrades:

1. Exact SuperAnimal HRNet-W32 (29.3M) reproduction (GT-bbox Flip-TTA zero-shot,
   DARK vs. argmax / Flip-TTA ablations, Memory-Replay few-shot, CPU QDQ INT8).
2. Lightweight Top-Down FastPose-TopDown-r18 (3.7M) & HRNet-W18-Small-v2 (3.9M)
   vs. HRNet-W32 (29.3M) on identical 256x256 crop splits + CPU INT8 profiling.
3. Cross-Architecture HRNet-W32 -> Single-Stage FastPose v2.4 Panoptic Distillation
   + High-Res (256x384, kp_stride=2) + native HRNet-W18-Small-v2 FastPoseNet backbone
   (controlled ablation: v2.3 baseline vs. v2.4-HR sparse vs. v2.4-Distilled dense).
4. Detector-Free FastPose -> TopDown Cascades (replacing SuperAnimal's 41M Faster R-CNN
   with 3.40 MB FastPose-v2.4 INT8 detector -> FastPose-TopDown-r18 / HRNet-W32 refiner).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_fastpose_mars as mars_mod
import benchmark_fastpose_superanimal as sa_mod
from annolid.annotation.pose_interop.model import PoseDataset
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import PoseAugmentConfig, PoseSample
from annolid.pose.export import quantize_fastpose_onnx_int8
from annolid.pose.hrnet import (
    CascadePosePredictor,
    TopDownPosePredictor,
    TopDownTrainConfig,
    distill_panoptic_samples_from_topdown,
    export_topdown_onnx,
    extract_topdown_crop_instances,
    get_affine_transform,
    quantize_topdown_onnx_int8,
    train_topdown_pose,
)
from annolid.pose.panoptic import (
    TOPVIEW_MOUSE_27_KEYPOINTS,
    TOPVIEW_MOUSE_CORE_CENTER_INDICES,
    load_panoptic_coco_samples,
    match_keypoint_vocabulary,
    project_samples_to_vocabulary,
)
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.temporal import compute_keypoint_drop_rate
from annolid.pose.trainer import FastPoseTrainConfig
from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions


def _run_cached_topdown(
    run_dir: Path,
    *,
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    schema: PoseSchema,
    config: TopDownTrainConfig,
    label: str,
) -> Tuple[Path, Optional[Path], Dict[str, Any]]:
    ckpt = run_dir / "best.pt"
    onnx_p = run_dir / "best.onnx"
    summ_p = run_dir / "train_summary.json"
    if ckpt.is_file() and summ_p.is_file():
        if config.export_onnx and not onnx_p.is_file():
            try:
                export_topdown_onnx(ckpt, onnx_p)
            except Exception:
                pass
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        print(
            f"[CACHE] Reusing {label}: {ckpt.name} ({summ.get('train_seconds', 0):.1f}s)",
            flush=True,
        )
        return ckpt, (onnx_p if onnx_p.is_file() else None), summ

    print(
        f"\n[TRAIN-TD] {label} | bb={config.backbone} sz={config.input_size} "
        f"ep={config.epochs} bs={config.batch_size} lr={config.lr} amp={config.amp_dtype} "
        f"replay={config.memory_replay}",
        flush=True,
    )

    def _cb(ep: int, tot: int, row: Dict[str, float]) -> None:
        v_str = (
            f" val={row['val_loss']:.6f} pck05={row.get('val_pck05', 0.0):.3f}"
            if "val_loss" in row
            else ""
        )
        print(
            f"  [ep {ep:2d}/{tot}] lr={row['lr']:.2e} tr={row['train_loss']:.6f}{v_str}",
            flush=True,
        )

    res = train_topdown_pose(
        train_samples,
        val_samples,
        run_dir,
        pose_schema=schema,
        config=config,
        progress_callback=_cb,
    )
    print(
        f"[TRAIN-TD DONE] {label} | {res.train_seconds:.1f}s | params={res.num_parameters / 1e6:.2f}M "
        f"| best_ep={res.best_epoch} val_pck05={res.best_val_pck_norm}",
        flush=True,
    )
    return res.best_checkpoint, res.onnx_path, res.to_dict()


def _profile_topdown_ort_cpu(
    onnx_path: Path,
    crops_rgb: Sequence[np.ndarray],
    *,
    repeats: int = 3,
) -> Dict[str, float]:
    """Profile pure 4P-core Apple Silicon CPU ONNX throughput (crops/sec at b=1 & b=8)."""
    pred = TopDownPosePredictor(
        onnx_path,
        backend="onnx",
        device="cpu",
        ort_provider="cpu",
        flip_tta=False,
    )
    h_in, w_in = pred.config.input_size
    xs = [
        cv2.resize(c, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
        for c in crops_rgb[:40]
    ]
    from annolid.pose.dataset import normalize_rgb_to_chw

    x_arr = np.stack([normalize_rgb_to_chw(c) for c in xs], axis=0).astype(np.float32)
    # Warmup
    _ = pred._forward_batch_np(x_arr[:1])
    b1_runs: List[float] = []
    b8_runs: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for i in range(len(x_arr)):
            _ = pred._forward_batch_np(x_arr[i : i + 1])
        b1_runs.append(len(x_arr) / max(1e-9, time.perf_counter() - t0))

        t1 = time.perf_counter()
        for s in range(0, len(x_arr), 8):
            _ = pred._forward_batch_np(x_arr[s : s + 8])
        b8_runs.append(len(x_arr) / max(1e-9, time.perf_counter() - t1))

    return {
        "size_mb": round(float(onnx_path.stat().st_size) / (1024.0 * 1024.0), 3),
        "crops_fps_b1_mean": round(float(np.mean(b1_runs)), 2),
        "crops_fps_b1_std": round(float(np.std(b1_runs)), 2),
        "crops_fps_b8_mean": round(float(np.mean(b8_runs)), 2),
        "crops_fps_b8_std": round(float(np.std(b8_runs)), 2),
    }


def _extract_calib_crops(
    samples: Sequence[PoseSample],
    input_hw: Tuple[int, int],
    *,
    max_crops: int = 64,
) -> List[np.ndarray]:
    crops = extract_topdown_crop_instances(samples)
    step = max(1, len(crops) // max(1, int(max_crops)))
    out: List[np.ndarray] = []
    in_h, in_w = input_hw
    for c in crops[::step][:max_crops]:
        if c.image_rgb is not None:
            rgb = np.asarray(c.image_rgb, dtype=np.uint8)
        elif c.image_path is not None:
            bgr = cv2.imread(str(c.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            continue
        mat, _ = get_affine_transform(c.bbox_xyxy, input_hw, padding_scale=1.25)
        out.append(
            cv2.warpAffine(
                rgb,
                mat,
                (in_w, in_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
        )
    return out


def _eval_topdown_suite(
    pred: TopDownPosePredictor,
    *,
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
    mars_eval_samples: Optional[Sequence[PoseSample]],
    mars_eval_gt: Optional[PoseDataset],
    mars_frame_meta: Optional[Dict[int, Dict[str, Any]]],
    mars_schema: Optional[PoseSchema],
    unann_23: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    p_iid, t_iid = pred.predict_samples_with_gt_bboxes(iid_samples)
    out["iid_11lab_27kp"] = sa_mod.evaluate_panoptic_subset(
        iid_gt,
        p_iid,
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=iid_gt.symmetry_pairs,
        bbox_areas_by_frame=iid_areas,
    )
    out["iid_crops_per_sec"] = round(float(t_iid["crops_per_second"]), 2)

    p_of, _ = pred.predict_samples_with_gt_bboxes(of_samples)
    out["ood_dlc_openfield"] = sa_mod.evaluate_panoptic_subset(
        of_gt,
        p_of,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    out["ood_dlc_openfield_unann23_drop"] = compute_keypoint_drop_rate(
        p_of, score_threshold=0.10, keypoints=unann_23
    )

    p_tm9, _ = pred.predict_samples_with_gt_bboxes(tm_test_samples)
    out["ood_trimouse_test9"] = sa_mod.evaluate_panoptic_subset(
        tm_test_gt,
        p_tm9,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_test_areas,
    )

    p_tm161, _ = pred.predict_samples_with_gt_bboxes(tm_all_samples)
    out["ood_trimouse_all161"] = sa_mod.evaluate_panoptic_subset(
        tm_all_gt,
        p_tm161,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_all_areas,
    )

    if (
        mars_eval_samples is not None
        and mars_eval_gt is not None
        and mars_frame_meta is not None
        and mars_schema is not None
    ):
        p_m27, _ = pred.predict_samples_with_gt_bboxes(mars_eval_samples)
        p_m7 = sa_mod.project_pose_dataset_keypoints(
            p_m27,
            sa_mod.MARS_CANON_KPS,
            edges=sa_mod.MARS_CANON_EDGES,
            symmetry_pairs=sa_mod.MARS_CANON_SYMS,
        )
        ev_m = mars_mod.evaluate_mars_predictions(
            mars_eval_gt, p_m7, mars_frame_meta, mars_schema, pcutoff=0.0
        )
        ev_m10 = evaluate_pose_predictions(
            mars_eval_gt,
            p_m7,
            oks_sigma=0.10,
            pck_thresholds_px=(10.0,),
            pcutoff=0.0,
        )
        out["ood_caltech_mars_400"] = {
            "overall_strict_005": ev_m["overall"],
            "overall_010": {
                "oks_map_010": round(float(ev_m10.oks_map), 4),
                "oks_ap50_010": round(float(ev_m10.oks_ap50), 4),
                "swap_rate": round(float(ev_m10.swap_rate), 4),
            },
            "by_regime": ev_m["by_regime"],
            "per_frame_mean_err": ev_m["per_frame_mean_err"],
        }
    return out


def _eval_cascade_suite(
    cascade: CascadePosePredictor,
    *,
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
    mars_eval_samples: Optional[Sequence[PoseSample]],
    mars_eval_gt: Optional[PoseDataset],
    mars_frame_meta: Optional[Dict[int, Dict[str, Any]]],
    mars_schema: Optional[PoseSchema],
    tm_kmap: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    p_iid, t_iid = cascade.predict_samples(iid_samples)
    out["iid_11lab_27kp"] = sa_mod.evaluate_panoptic_subset(
        iid_gt,
        p_iid,
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=iid_gt.symmetry_pairs,
        bbox_areas_by_frame=iid_areas,
    )
    out["iid_fps"] = round(float(t_iid["fps"]), 2)

    p_of, t_of = cascade.predict_samples(of_samples)
    out["ood_dlc_openfield"] = sa_mod.evaluate_panoptic_subset(
        of_gt,
        p_of,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    out["of_fps"] = round(float(t_of["fps"]), 2)

    p_tm9, _ = cascade.predict_samples(tm_test_samples)
    out["ood_trimouse_test9"] = sa_mod.evaluate_panoptic_subset(
        tm_test_gt,
        p_tm9,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_test_areas,
    )

    p_tm161, t_tm = cascade.predict_samples(tm_all_samples)
    out["ood_trimouse_all161"] = sa_mod.evaluate_panoptic_subset(
        tm_all_gt,
        p_tm161,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_all_areas,
    )
    if tm_kmap:
        out["ood_trimouse_all161_hungarian"] = sa_mod.evaluate_panoptic_subset(
            tm_all_gt,
            p_tm161,
            eval_keypoints=sa_mod.TRIMOUSE_KPS,
            symmetry_pairs=(("left_ear", "right_ear"),),
            bbox_areas_by_frame=tm_all_areas,
            keypoint_conversion=tm_kmap,
        )
    out["trimouse_fps"] = round(float(t_tm["fps"]), 2)

    if (
        mars_eval_samples is not None
        and mars_eval_gt is not None
        and mars_frame_meta is not None
        and mars_schema is not None
    ):
        p_m27, t_m = cascade.predict_samples(mars_eval_samples)
        p_m7 = sa_mod.project_pose_dataset_keypoints(
            p_m27,
            sa_mod.MARS_CANON_KPS,
            edges=sa_mod.MARS_CANON_EDGES,
            symmetry_pairs=sa_mod.MARS_CANON_SYMS,
        )
        ev_m = mars_mod.evaluate_mars_predictions(
            mars_eval_gt, p_m7, mars_frame_meta, mars_schema, pcutoff=0.0
        )
        ev_m10 = evaluate_pose_predictions(
            mars_eval_gt,
            p_m7,
            oks_sigma=0.10,
            pck_thresholds_px=(10.0,),
            pcutoff=0.0,
        )
        out["ood_caltech_mars_400"] = {
            "overall_strict_005": ev_m["overall"],
            "overall_010": {
                "oks_map_010": round(float(ev_m10.oks_map), 4),
                "oks_ap50_010": round(float(ev_m10.oks_ap50), 4),
                "swap_rate": round(float(ev_m10.swap_rate), 4),
            },
            "fps": round(float(t_m["fps"]), 2),
            "per_frame_mean_err": ev_m["per_frame_mean_err"],
        }
    return out


def _strip_per_frame_suite(suite: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in suite.items():
        if isinstance(v, dict) and "per_frame_err" in v:
            clean[k] = sa_mod.strip_per_frame_for_summary(v)
        elif isinstance(v, dict) and "per_frame_mean_err" in v:
            clean[k] = {kk: vv for kk, vv in v.items() if kk != "per_frame_mean_err"}
        else:
            clean[k] = v
    return clean


def _save_or_load_distilled_samples(
    cache_path: Path,
    loo_tr: Sequence[PoseSample],
    teacher: TopDownPosePredictor,
    schema_27: PoseSchema,
    *,
    distill_threshold: float = 0.50,
) -> Tuple[List[PoseSample], Dict[str, Any]]:
    stats_path = cache_path.with_suffix(".json")
    if cache_path.is_file() and stats_path.is_file():
        npz = np.load(cache_path, allow_pickle=False)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        out: List[PoseSample] = []
        for i, s in enumerate(loo_tr):
            k_key = f"k_{i}"
            d_key = f"d_{i}"
            if k_key in npz and d_key in npz:
                out.append(
                    PoseSample(
                        image_path=s.image_path,
                        frame_index=s.frame_index,
                        keypoints_xyv=npz[k_key].astype(np.float32),
                        is_negative=s.is_negative,
                        source_group=s.source_group,
                        image_rgb=s.image_rgb,
                        instance_names=s.instance_names,
                        metadata=dict(s.metadata),
                        defined_mask=npz[d_key].astype(np.float32),
                    )
                )
            else:
                out.append(s)
        print(
            f"[CACHE] Reusing HRNet-W32 distilled 11-lab corpus: fill_ratio={stats.get('fill_ratio')}",
            flush=True,
        )
        return out, stats

    print(
        "\n[DISTILL] Running HRNet-W32 Flip-TTA teacher over 3,950 11-lab training images...",
        flush=True,
    )
    t0 = time.perf_counter()
    distilled, stats = distill_panoptic_samples_from_topdown(
        loo_tr,
        teacher,
        schema_27,
        distill_threshold=float(distill_threshold),
        batch_size=32,
    )
    stats["distill_seconds"] = round(float(time.perf_counter() - t0), 2)
    arrays: Dict[str, np.ndarray] = {}
    for i, s in enumerate(distilled):
        arrays[f"k_{i}"] = np.asarray(s.keypoints_xyv, dtype=np.float32)
        if s.defined_mask is not None:
            arrays[f"d_{i}"] = np.asarray(s.defined_mask, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    sa_mod.save_json_clean(stats_path, stats)
    print(
        f"[DISTILL DONE] filled {stats['slots_filled']}/{stats['total_undefined_slots']} "
        f"({100.0 * stats['fill_ratio']:.1f}%) undefined slots in {stats['distill_seconds']:.1f}s!",
        flush=True,
    )
    return distilled, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SuperAnimal HRNet-W32 reproduction & FastPose v2.4 improvement benchmark"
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
        default=Path("output/fastpose_hrnet_v24_bench"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("paper/annolid_fastpose/hrnet_fastpose_v24_results.json"),
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--stage",
        choices=("all", "topdown", "fastpose"),
        default="all",
        help="Run 'topdown' (Exps 1-2: HRNet-W32 + lightweight Top-Down), 'fastpose' (Exps 3-5: distill + FastPose v2.4 + cascades + MARS), or 'all'.",
    )
    parser.add_argument("--hrnet-size", type=int, default=256)
    parser.add_argument("--epochs-hrnet", type=int, default=10)
    parser.add_argument("--epochs-td-light", type=int, default=12)
    parser.add_argument("--epochs-fastpose", type=int, default=12)
    parser.add_argument("--amp-dtype", type=str, default="none")
    parser.add_argument("--seed", type=int, default=42)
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
    amp_dt = (
        None if str(args.amp_dtype).lower() in {"", "none"} else str(args.amp_dtype)
    )
    hr_hw = (int(args.hrnet_size), int(args.hrnet_size))

    print(
        f"[INFO] HRNet-W32 & FastPose v2.4 Benchmark | device={train_device} "
        f"hrnet={hr_hw} ep_hr={args.epochs_hrnet} ep_td={args.epochs_td_light} "
        f"ep_fp={args.epochs_fastpose} amp={amp_dt}",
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
    # 0. Load TopViewMouse-5K LOO splits + Caltech MARS external eval
    # ------------------------------------------------------------------
    tr_json = args.tvm_root / "annotations" / "train.json"
    te_json = args.tvm_root / "annotations" / "test.json"
    im_dir = args.tvm_root / "images"

    loo_tr, schema_27, _ = load_panoptic_coco_samples(
        tr_json, im_dir, exclude_datasets=sa_mod.EXCLUDED_OOD
    )
    loo_te, _, loo_te_gt = load_panoptic_coco_samples(
        te_json, im_dir, exclude_datasets=sa_mod.EXCLUDED_OOD
    )
    of_tr, _, of_tr_gt = load_panoptic_coco_samples(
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
    tm_all_samples = list(tm_tr) + list(tm_te)
    tm_all_gt = PoseDataset(
        frames=list(tm_tr_gt.frames) + list(tm_te_gt.frames),
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    unann_23 = [
        k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(sa_mod.OPENFIELD_KPS)
    ]

    iid_areas = sa_mod.make_bbox_area_lookup(loo_te)
    of_areas = sa_mod.make_bbox_area_lookup(of_te)
    tm_test_areas = sa_mod.make_bbox_area_lookup(tm_te)
    tm_all_areas = sa_mod.make_bbox_area_lookup(tm_all_samples)

    mars_schema = mars_mod.make_mars_schema()
    mars_eval_samples, mars_eval_gt, mars_frame_meta = mars_mod.load_mars_eval_400(
        args.mars_root
    )
    eval_idx = {int(s.frame_index) for s in mars_eval_samples}
    mars_pool = mars_mod.sample_leakfree_mars_pool(
        args.mars_root, n_total=448, eval_indices=eval_idx, guard_band=15, seed=42
    )
    mars_val_samples = mars_pool[:48]
    mars_train_pool = mars_pool[48:]

    results["protocol"] = {
        "dataset": "SuperAnimal-TopViewMouse-5K (V2, 2024-09-13) + Caltech MARS (mars_eval_400)",
        "hrnet_input_size": list(hr_hw),
        "epochs_hrnet": int(args.epochs_hrnet),
        "epochs_td_light": int(args.epochs_td_light),
        "epochs_fastpose_v24": int(args.epochs_fastpose),
        "amp_dtype": amp_dt,
        "train_device": train_device,
    }
    sa_mod.save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment 1: Reproduce SuperAnimal Top-Down HRNet-W32 (29.3M)
    # ------------------------------------------------------------------
    hr32_ckpt, hr32_onnx, hr32_summ = _run_cached_topdown(
        args.work_dir / "td_hrnet_w32",
        train_samples=loo_tr,
        val_samples=loo_te,
        schema=schema_27,
        config=TopDownTrainConfig(
            backbone="hrnet_w32",
            pretrained=True,
            fuse_multiscale=False,
            input_size=hr_hw,
            heatmap_stride=4,
            heatmap_sigma=2.0,
            epochs=int(args.epochs_hrnet),
            batch_size=24,
            lr=1.0e-3,
            backbone_lr_mult=0.7,
            warmup_epochs=1,
            scheduler="cosine",
            ema_decay=0.985,
            ema_every=2,
            amp_dtype=amp_dt,
            device=train_device,
            seed=int(args.seed),
            val_interval=max(1, int(args.epochs_hrnet) // 5),
            export_onnx=True,
            save_last_checkpoint=False,
            balanced_group_sampling=True,
        ),
        label="HRNet-W32 Top-Down (SuperAnimal Reproduction, 29.3M)",
    )

    pred_hr32_tta = TopDownPosePredictor(
        hr32_ckpt, backend="torch", device=train_device, flip_tta=True, use_dark=True
    )
    zs_hr32 = _eval_topdown_suite(
        pred_hr32_tta,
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
        mars_schema=mars_schema,
        unann_23=unann_23,
    )
    print(
        f"[HRNet-W32 ZS+TTA] IID mAP={zs_hr32['iid_11lab_27kp']['bbox_oks_map_010']:.3f} p50={zs_hr32['iid_11lab_27kp']['p50_px']:.2f} | "
        f"OF mAP={zs_hr32['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={zs_hr32['ood_dlc_openfield']['rmse_px']:.2f} | "
        f"Tri9 mAP={zs_hr32['ood_trimouse_test9']['bbox_oks_map_010']:.3f} RMSE={zs_hr32['ood_trimouse_test9']['rmse_px']:.2f} | "
        f"Tri161 mAP={zs_hr32['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={zs_hr32['ood_trimouse_all161']['rmse_px']:.2f} | "
        f"MARS400 AP50(0.10)={zs_hr32['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f} RMSE={zs_hr32['ood_caltech_mars_400']['overall_strict_005']['rmse_px']:.2f}",
        flush=True,
    )

    # Zero-retraining ablations on HRNet-W32: No-Flip-TTA and No-DARK (standard argmax)
    pred_hr32_notta = TopDownPosePredictor(
        hr32_ckpt, backend="torch", device=train_device, flip_tta=False, use_dark=True
    )
    p_of_notta, _ = pred_hr32_notta.predict_samples_with_gt_bboxes(of_te)
    ev_of_notta = sa_mod.evaluate_panoptic_subset(
        of_te_gt,
        p_of_notta,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    p_tm_notta, _ = pred_hr32_notta.predict_samples_with_gt_bboxes(tm_all_samples)
    ev_tm_notta = sa_mod.evaluate_panoptic_subset(
        tm_all_gt,
        p_tm_notta,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_all_areas,
    )

    pred_hr32_nodark = TopDownPosePredictor(
        hr32_ckpt, backend="torch", device=train_device, flip_tta=True, use_dark=False
    )
    p_of_nodark, _ = pred_hr32_nodark.predict_samples_with_gt_bboxes(of_te)
    ev_of_nodark = sa_mod.evaluate_panoptic_subset(
        of_te_gt,
        p_of_nodark,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )

    # Automatic Two-Stage Hungarian Keypoint Matching (Ye et al. Fig. S2, fit strictly on
    # disjoint train frames — zero test leakage!) to isolate cross-lab anatomical slot drift.
    rng_of = random.Random(42)
    of_tr_shuf = list(of_tr)
    rng_of.shuffle(of_tr_shuf)
    of_match_ids = {int(s.frame_index) for s in of_tr_shuf[:15]}
    of_match_gt = PoseDataset(
        frames=[f for f in of_tr_gt.frames if int(f.frame_index) in of_match_ids],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    p_of_match, _ = pred_hr32_tta.predict_samples_with_gt_bboxes(of_tr_shuf[:15])
    of_hmatch = match_keypoint_vocabulary(p_of_match, of_match_gt)
    of_kmap = {k: of_hmatch["mapping"].get(k, k) for k in sa_mod.OPENFIELD_KPS}

    rng_tm = random.Random(42)
    tm_tr_shuf = list(tm_tr)
    rng_tm.shuffle(tm_tr_shuf)
    tm_match_ids = {int(s.frame_index) for s in tm_tr_shuf[:7]}
    tm_match_gt = PoseDataset(
        frames=[f for f in tm_tr_gt.frames if int(f.frame_index) in tm_match_ids],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    p_tm_match, _ = pred_hr32_tta.predict_samples_with_gt_bboxes(tm_tr_shuf[:7])
    tm_hmatch = match_keypoint_vocabulary(p_tm_match, tm_match_gt)
    tm_kmap = {k: tm_hmatch["mapping"].get(k, k) for k in sa_mod.TRIMOUSE_KPS}

    # Evaluate HRNet-W32 zero-shot with Hungarian conversion table on held-out test sets:
    p_of_zs_hm, _ = pred_hr32_tta.predict_samples_with_gt_bboxes(of_te)
    ev_of_hm = sa_mod.evaluate_panoptic_subset(
        of_te_gt,
        p_of_zs_hm,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
        keypoint_conversion=of_kmap,
    )
    p_tm9_zs_hm, _ = pred_hr32_tta.predict_samples_with_gt_bboxes(tm_te)
    ev_tm9_hm = sa_mod.evaluate_panoptic_subset(
        tm_te_gt,
        p_tm9_zs_hm,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_test_areas,
        keypoint_conversion=tm_kmap,
    )
    p_tm161_zs_hm, _ = pred_hr32_tta.predict_samples_with_gt_bboxes(tm_all_samples)
    ev_tm161_hm = sa_mod.evaluate_panoptic_subset(
        tm_all_gt,
        p_tm161_zs_hm,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_all_areas,
        keypoint_conversion=tm_kmap,
    )
    print(
        f"[HRNet-W32 Hungarian-Matched ZS (Zero Leakage)] "
        f"OF mAP={ev_of_hm['bbox_oks_map_010']:.4f} RMSE={ev_of_hm['rmse_px']:.2f} | "
        f"Tri9 mAP={ev_tm9_hm['bbox_oks_map_010']:.4f} p50={ev_tm9_hm['p50_px']:.2f} RMSE={ev_tm9_hm['rmse_px']:.2f} | "
        f"Tri161 mAP={ev_tm161_hm['bbox_oks_map_010']:.4f} p50={ev_tm161_hm['p50_px']:.2f} RMSE={ev_tm161_hm['rmse_px']:.2f}",
        flush=True,
    )

    # HRNet-W32 Few-Shot Memory Replay (exact SuperAnimal 1% Openfield N=10 & 5% TriMouse N=7)
    hr32_of10_ckpt, _, hr32_of10_summ = _run_cached_topdown(
        args.work_dir / "td_hrnet_w32_of_n10_replay_v2",
        train_samples=of_tr_shuf[:10],
        val_samples=of_tr_shuf[10:42],
        schema=schema_27,
        config=TopDownTrainConfig(
            backbone="hrnet_w32",
            pretrained=False,
            input_size=hr_hw,
            epochs=60,
            batch_size=8,
            lr=1.0e-4,
            backbone_lr_mult=1.0,
            warmup_epochs=2,
            ema_decay=0.0,
            amp_dtype=amp_dt,
            device=train_device,
            seed=42,
            init_weights=str(hr32_ckpt),
            init_mode="finetune",
            memory_replay=True,
            replay_threshold=0.55,
            freeze_bn_stats=True,
            balanced_group_sampling=False,
            export_onnx=False,
            save_last_checkpoint=False,
            val_interval=10,
        ),
        label="HRNet-W32 DLC-Openfield 1% (N=10) Memory Replay",
    )
    pred_hr_of10 = TopDownPosePredictor(
        hr32_of10_ckpt, backend="torch", device=train_device, flip_tta=True
    )
    p_of10, _ = pred_hr_of10.predict_samples_with_gt_bboxes(of_te)
    ev_hr_of10 = sa_mod.evaluate_panoptic_subset(
        of_te_gt,
        p_of10,
        eval_keypoints=sa_mod.OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=of_areas,
    )
    drop_hr_of10 = compute_keypoint_drop_rate(
        p_of10, score_threshold=0.10, keypoints=unann_23
    )
    p_iid_of10, _ = pred_hr_of10.predict_samples_with_gt_bboxes(loo_te)
    ev_iid_of10 = sa_mod.evaluate_panoptic_subset(
        loo_te_gt,
        p_iid_of10,
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=loo_te_gt.symmetry_pairs,
        bbox_areas_by_frame=iid_areas,
    )
    print(
        f"[HRNet-W32 OF N=10 Replay] mAP={ev_hr_of10['bbox_oks_map_010']:.3f} RMSE={ev_hr_of10['rmse_px']:.2f} "
        f"p50={ev_hr_of10['p50_px']:.2f} | drop23={drop_hr_of10['mean_dropped_per_instance']:.2f} "
        f"| IID27 mAP={ev_iid_of10['bbox_oks_map_010']:.3f}",
        flush=True,
    )

    # TriMouse N=7 (5%) Memory Replay (exact same disjoint Eval45 split as Rev. 4!)
    # Uses Hungarian keypoint_map fit strictly on the 7 training frames so HRNet-W32
    # aligns its spine/tail channels instead of unlearning them from 7 frames.
    tm_eval45 = list(tm_tr_shuf[107:])
    tm_eval45_ids = {int(s.frame_index) for s in tm_eval45}
    tm_eval45_gt = PoseDataset(
        frames=[f for f in tm_tr_gt.frames if int(f.frame_index) in tm_eval45_ids],
        keypoints=list(TOPVIEW_MOUSE_27_KEYPOINTS),
        edges=list(schema_27.base_edges()),
        symmetry_pairs=list(schema_27.symmetry_pairs),
        multi_animal=True,
    )
    tm_eval45_areas = sa_mod.make_bbox_area_lookup(tm_eval45)

    hr32_tm7_ckpt, _, hr32_tm7_summ = _run_cached_topdown(
        args.work_dir / "td_hrnet_w32_tm_n7_replay_matched",
        train_samples=tm_tr_shuf[:7],
        val_samples=tm_tr_shuf[76:107],
        schema=schema_27,
        config=TopDownTrainConfig(
            backbone="hrnet_w32",
            pretrained=False,
            input_size=hr_hw,
            epochs=40,
            batch_size=8,
            lr=1.0e-4,
            backbone_lr_mult=1.0,
            warmup_epochs=2,
            ema_decay=0.0,
            amp_dtype=amp_dt,
            device=train_device,
            seed=42,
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
        label="HRNet-W32 TriMouse 5% (N=7) Hungarian-Aligned Memory Replay",
    )
    pred_hr_tm7 = TopDownPosePredictor(
        hr32_tm7_ckpt, backend="torch", device=train_device, flip_tta=True
    )
    p_tm7_e45, _ = pred_hr_tm7.predict_samples_with_gt_bboxes(tm_eval45)
    ev_hr_tm7_e45 = sa_mod.evaluate_panoptic_subset(
        tm_eval45_gt,
        p_tm7_e45,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_eval45_areas,
    )
    p_tm7_t9, _ = pred_hr_tm7.predict_samples_with_gt_bboxes(tm_te)
    ev_hr_tm7_t9 = sa_mod.evaluate_panoptic_subset(
        tm_te_gt,
        p_tm7_t9,
        eval_keypoints=sa_mod.TRIMOUSE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tm_test_areas,
    )
    print(
        f"[HRNet-W32 TriMouse N=7 Replay] Eval45 mAP={ev_hr_tm7_e45['bbox_oks_map_010']:.3f} RMSE={ev_hr_tm7_e45['rmse_px']:.2f} | "
        f"Test9 mAP={ev_hr_tm7_t9['bbox_oks_map_010']:.3f} RMSE={ev_hr_tm7_t9['rmse_px']:.2f}",
        flush=True,
    )

    # Profile HRNet-W32 ONNX FP32 & Per-Channel QDQ INT8 on Apple M2 pure CPU
    calib_crops = _extract_calib_crops(loo_tr, hr_hw, max_crops=64)
    hr32_cpu_prof: Dict[str, Any] = {}
    if hr32_onnx is not None and hr32_onnx.is_file():
        hr32_i8 = hr32_onnx.with_name("best_int8_pc.onnx")
        if not hr32_i8.is_file():
            quantize_topdown_onnx_int8(
                hr32_onnx, hr32_i8, calibration_crops_rgb=calib_crops, per_channel=True
            )
        hr32_cpu_prof["fp32"] = _profile_topdown_ort_cpu(hr32_onnx, calib_crops)
        hr32_cpu_prof["int8"] = _profile_topdown_ort_cpu(hr32_i8, calib_crops)
        pred_hr32_i8 = TopDownPosePredictor(
            hr32_i8, backend="onnx", device="cpu", ort_provider="cpu", flip_tta=True
        )
        p_of_i8, _ = pred_hr32_i8.predict_samples_with_gt_bboxes(of_te)
        ev_of_i8 = sa_mod.evaluate_panoptic_subset(
            of_te_gt,
            p_of_i8,
            eval_keypoints=sa_mod.OPENFIELD_KPS,
            symmetry_pairs=(("left_ear", "right_ear"),),
            bbox_areas_by_frame=of_areas,
        )
        p_tm9_i8, _ = pred_hr32_i8.predict_samples_with_gt_bboxes(tm_te)
        ev_tm9_i8 = sa_mod.evaluate_panoptic_subset(
            tm_te_gt,
            p_tm9_i8,
            eval_keypoints=sa_mod.TRIMOUSE_KPS,
            symmetry_pairs=(("left_ear", "right_ear"),),
            bbox_areas_by_frame=tm_test_areas,
        )
        hr32_cpu_prof["int8_openfield"] = sa_mod.strip_per_frame_for_summary(ev_of_i8)
        hr32_cpu_prof["int8_trimouse_test9"] = sa_mod.strip_per_frame_for_summary(
            ev_tm9_i8
        )
        print(
            f"[HRNet-W32 CPU] FP32 {hr32_cpu_prof['fp32']['size_mb']:.1f}MB ({hr32_cpu_prof['fp32']['crops_fps_b1_mean']:.1f}/{hr32_cpu_prof['fp32']['crops_fps_b8_mean']:.1f} c/s) -> "
            f"INT8 {hr32_cpu_prof['int8']['size_mb']:.1f}MB ({hr32_cpu_prof['int8']['crops_fps_b1_mean']:.1f}/{hr32_cpu_prof['int8']['crops_fps_b8_mean']:.1f} c/s) | "
            f"INT8 OF mAP={ev_of_i8['bbox_oks_map_010']:.3f} Tri9 mAP={ev_tm9_i8['bbox_oks_map_010']:.3f}",
            flush=True,
        )

    results["hrnet_w32_superanimal"] = {
        "num_parameters": int(hr32_summ["num_parameters"]),
        "train_seconds": round(float(hr32_summ["train_seconds"]), 2),
        "best_epoch": int(hr32_summ["best_epoch"]),
        "zero_shot_gt_bbox_tta": _strip_per_frame_suite(zs_hr32),
        "zero_shot_hungarian_matched": {
            "openfield_conversion_table": of_kmap,
            "trimouse_conversion_table": tm_kmap,
            "trimouse_per_kp_agreement": {
                k: round(float(tm_hmatch["per_keypoint_agreement"].get(k, 0.0)), 4)
                for k in sa_mod.TRIMOUSE_KPS
            },
            "ood_dlc_openfield": sa_mod.strip_per_frame_for_summary(ev_of_hm),
            "ood_trimouse_test9": sa_mod.strip_per_frame_for_summary(ev_tm9_hm),
            "ood_trimouse_all161": sa_mod.strip_per_frame_for_summary(ev_tm161_hm),
        },
        "ablations": {
            "openfield_no_tta": sa_mod.strip_per_frame_for_summary(ev_of_notta),
            "trimouse_no_tta": sa_mod.strip_per_frame_for_summary(ev_tm_notta),
            "openfield_no_dark": sa_mod.strip_per_frame_for_summary(ev_of_nodark),
        },
        "few_shot_openfield_n10_replay": {
            "train_seconds": round(float(hr32_of10_summ["train_seconds"]), 2),
            "openfield": sa_mod.strip_per_frame_for_summary(ev_hr_of10),
            "unann23_drop": drop_hr_of10,
            "iid_27kp_retention": sa_mod.strip_per_frame_for_summary(ev_iid_of10),
        },
        "few_shot_trimouse_n7_replay": {
            "train_seconds": round(float(hr32_tm7_summ["train_seconds"]), 2),
            "eval45": sa_mod.strip_per_frame_for_summary(ev_hr_tm7_e45),
            "test9": sa_mod.strip_per_frame_for_summary(ev_hr_tm7_t9),
        },
        "cpu_quantization": hr32_cpu_prof,
    }
    sa_mod.save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment 2: Lightweight Top-Down (FastPose-TopDown-r18 & HRNet-W18-Small-v2)
    # ------------------------------------------------------------------
    light_td_results: Dict[str, Any] = {}
    td_r18_onnx: Optional[Path] = None
    td_hr18s_onnx: Optional[Path] = None
    for td_key, bb_name, bs_td, lr_td in [
        ("fastpose_topdown_r18", "resnet18", 32, 1.0e-3),
        ("hrnet_w18_small_v2_topdown", "hrnet_w18_small_v2", 28, 1.0e-3),
    ]:
        ckpt_l, onnx_l, summ_l = _run_cached_topdown(
            args.work_dir / f"td_{td_key}",
            train_samples=loo_tr,
            val_samples=loo_te,
            schema=schema_27,
            config=TopDownTrainConfig(
                backbone=bb_name,
                pretrained=True,
                fuse_multiscale=(bb_name == "hrnet_w18_small_v2"),
                input_size=hr_hw,
                heatmap_stride=4,
                heatmap_sigma=2.0,
                epochs=(
                    int(args.epochs_td_light)
                    if bb_name == "resnet18"
                    else min(int(args.epochs_td_light), 10)
                ),
                batch_size=bs_td,
                lr=lr_td,
                backbone_lr_mult=0.7,
                warmup_epochs=1,
                scheduler="cosine",
                ema_decay=0.985,
                ema_every=2,
                amp_dtype=amp_dt,
                device=train_device,
                seed=int(args.seed),
                val_interval=max(1, int(args.epochs_td_light) // 4),
                export_onnx=True,
                save_last_checkpoint=False,
                balanced_group_sampling=True,
            ),
            label=f"Lightweight Top-Down {td_key} ({bb_name})",
        )
        if td_key == "fastpose_topdown_r18":
            td_r18_onnx = onnx_l
        elif td_key == "hrnet_w18_small_v2_topdown":
            td_hr18s_onnx = onnx_l
        pred_l = TopDownPosePredictor(
            ckpt_l, backend="torch", device=train_device, flip_tta=True, use_dark=True
        )
        zs_l = _eval_topdown_suite(
            pred_l,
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
            mars_schema=mars_schema,
            unann_23=unann_23,
        )
        cpu_l: Dict[str, Any] = {}
        if onnx_l is not None and onnx_l.is_file():
            i8_l = onnx_l.with_name("best_int8_pc.onnx")
            if not i8_l.is_file():
                quantize_topdown_onnx_int8(
                    onnx_l, i8_l, calibration_crops_rgb=calib_crops, per_channel=True
                )
            cpu_l["fp32"] = _profile_topdown_ort_cpu(onnx_l, calib_crops)
            cpu_l["int8"] = _profile_topdown_ort_cpu(i8_l, calib_crops)
            p_i8_l = TopDownPosePredictor(
                i8_l, backend="onnx", device="cpu", ort_provider="cpu", flip_tta=True
            )
            p_of_l_i8, _ = p_i8_l.predict_samples_with_gt_bboxes(of_te)
            cpu_l["int8_openfield"] = sa_mod.strip_per_frame_for_summary(
                sa_mod.evaluate_panoptic_subset(
                    of_te_gt,
                    p_of_l_i8,
                    eval_keypoints=sa_mod.OPENFIELD_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=of_areas,
                )
            )
        light_td_results[td_key] = {
            "num_parameters": int(summ_l["num_parameters"]),
            "train_seconds": round(float(summ_l["train_seconds"]), 2),
            "best_epoch": int(summ_l["best_epoch"]),
            "zero_shot_gt_bbox_tta": _strip_per_frame_suite(zs_l),
            "zero_shot_hungarian_trimouse_all161": sa_mod.strip_per_frame_for_summary(
                sa_mod.evaluate_panoptic_subset(
                    tm_all_gt,
                    pred_l.predict_samples_with_gt_bboxes(tm_all_samples)[0],
                    eval_keypoints=sa_mod.TRIMOUSE_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=tm_all_areas,
                    keypoint_conversion=tm_kmap,
                )
            ),
            "cpu_quantization": cpu_l,
        }
        print(
            f"[TD {td_key}] {summ_l['num_parameters'] / 1e6:.2f}M | IID mAP={zs_l['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
            f"OF mAP={zs_l['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={zs_l['ood_dlc_openfield']['rmse_px']:.2f} | "
            f"Tri161 mAP={zs_l['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={zs_l['ood_trimouse_all161']['rmse_px']:.2f} | "
            f"INT8 {cpu_l.get('int8', {}).get('size_mb', 0):.2f}MB @ {cpu_l.get('int8', {}).get('crops_fps_b8_mean', 0):.1f} c/s",
            flush=True,
        )
    results["lightweight_topdown"] = light_td_results
    sa_mod.save_json_clean(args.out_json, results)

    if args.stage == "topdown":
        print(
            "\n[STAGE DONE] Top-Down HRNet-W32 & lightweight Top-Down complete!",
            flush=True,
        )
        return

    # ------------------------------------------------------------------
    # Experiment 3: HRNet-W32 -> Single-Stage FastPose v2.4 Distillation & Upgrade
    # ------------------------------------------------------------------
    distilled_loo_tr, distill_stats = _save_or_load_distilled_samples(
        args.work_dir / "hrnet_distilled_loo_tr.npz",
        loo_tr,
        pred_hr32_tta,
        schema_27,
        distill_threshold=0.50,
    )
    results["distillation_stats"] = distill_stats
    sa_mod.save_json_clean(args.out_json, results)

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

    v24_single_stage: Dict[str, Any] = {}
    v24_r18_dist_ckpt: Optional[Path] = None
    v24_r18_dist_onnx: Optional[Path] = None
    v24_zs_raw: Dict[str, Dict[str, Any]] = {}

    for m_key, bb_fp, tr_data, in_hw, kp_st, bs_fp, lr_fp in [
        (
            "supermouse_v24_r18_s2_sparse",
            "resnet18",
            loo_tr,
            (192, 256),
            2,
            24,
            2.0e-3,
        ),
        (
            "supermouse_v24_r18_s2_distilled",
            "resnet18",
            distilled_loo_tr,
            (192, 256),
            2,
            24,
            2.0e-3,
        ),
        (
            "supermouse_v24_hrnet18s_distilled",
            "hrnet_w18_small_v2",
            distilled_loo_tr,
            (192, 256),
            4,
            20,
            1.5e-3,
        ),
    ]:
        ckpt_f, onnx_f, summ_f = sa_mod.run_cached_training(
            args.work_dir / m_key,
            train_samples=tr_data,
            val_samples=loo_te,
            schema=schema_27,
            config=FastPoseTrainConfig(
                variant="small",
                backbone=bb_fp,
                pretrained=True,
                mode="multi",
                input_size=in_hw,
                kp_stride=kp_st,
                epochs=int(args.epochs_fastpose),
                batch_size=bs_fp,
                lr=lr_fp,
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
                val_interval=max(1, int(args.epochs_fastpose) // 4),
            ),
            label=f"FastPose v2.4 {m_key}",
        )
        # Keep disk lean by removing redundant last.pt after best.pt + best.onnx are verified
        last_p = ckpt_f.with_name("last.pt")
        if last_p.is_file():
            try:
                last_p.unlink()
            except OSError:
                pass
        if m_key == "supermouse_v24_r18_s2_distilled":
            v24_r18_dist_ckpt, v24_r18_dist_onnx = ckpt_f, onnx_f

        zs_f = sa_mod.evaluate_model_suite(
            onnx_f,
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
            eval_mars_fn=mars_mod.evaluate_mars_predictions,
            mars_schema=mars_schema,
        )
        v24_zs_raw[m_key] = zs_f

        # Per-channel static QDQ INT8 profiling on Apple M2 CPU
        calib_rgbs = [
            cv2.cvtColor(
                cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            for s in loo_tr[:: max(1, len(loo_tr) // 64)][:64]
        ]
        eval_prof_rgbs = [
            cv2.cvtColor(
                cv2.imread(str(s.image_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
            )
            for s in of_te[:40]
        ]
        i8_f = onnx_f.with_name("best_int8_pc.onnx")
        if not i8_f.is_file():
            quantize_fastpose_onnx_int8(
                onnx_f, i8_f, calibration_images_rgb=calib_rgbs, per_channel=True
            )
        fp32_prof = sa_mod.profile_ort_cpu_fps(onnx_f, eval_prof_rgbs)
        i8_prof = sa_mod.profile_ort_cpu_fps(i8_f, eval_prof_rgbs)

        v24_single_stage[m_key] = {
            "num_parameters": int(summ_f["num_parameters"]),
            "train_seconds": round(float(summ_f["train_seconds"]), 2),
            "best_epoch": int(summ_f["best_epoch"]),
            "input_size": list(in_hw),
            "kp_stride": int(kp_st),
            "zero_shot": _strip_per_frame_suite(zs_f),
            "cpu_fp32": fp32_prof,
            "cpu_int8": i8_prof,
        }
        # Also score Hungarian-matched TriMouse All161 using the teacher conversion table
        pred_v24_hm = FastPosePredictor(
            onnx_f,
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            center_threshold=0.25,
            kp_threshold=0.05,
        )
        p_v24_tm161, _ = pred_v24_hm.predict_samples(tm_all_samples, batch_size=8)
        v24_single_stage[m_key]["zero_shot_hungarian_trimouse_all161"] = (
            sa_mod.strip_per_frame_for_summary(
                sa_mod.evaluate_panoptic_subset(
                    tm_all_gt,
                    p_v24_tm161,
                    eval_keypoints=sa_mod.TRIMOUSE_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=tm_all_areas,
                    keypoint_conversion=tm_kmap,
                )
            )
        )
        print(
            f"[FP v2.4 {m_key}] IID mAP={zs_f['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
            f"OF mAP={zs_f['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={zs_f['ood_dlc_openfield']['rmse_px']:.2f} | "
            f"Tri161 mAP={zs_f['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={zs_f['ood_trimouse_all161']['rmse_px']:.2f} Rec={zs_f['ood_trimouse_all161']['instance_recall']:.3f} | "
            f"MARS400 AP50(0.10)={zs_f['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f} | "
            f"INT8 {i8_prof['size_mb']:.2f}MB @ {i8_prof['fps_b8_mean']:.1f} FPS",
            flush=True,
        )

    # Paired bootstrap statistical tests: Distilled vs. Sparse v2.4-S2
    if (
        "supermouse_v24_r18_s2_sparse" in v24_zs_raw
        and "supermouse_v24_r18_s2_distilled" in v24_zs_raw
    ):
        a_sp = v24_zs_raw["supermouse_v24_r18_s2_sparse"]
        b_di = v24_zs_raw["supermouse_v24_r18_s2_distilled"]
        v24_single_stage["distilled_vs_sparse_stats"] = {
            "iid": sa_mod.paired_bootstrap_ci(
                a_sp["iid_11lab_27kp"]["per_frame_err"],
                b_di["iid_11lab_27kp"]["per_frame_err"],
            ),
            "openfield": sa_mod.paired_bootstrap_ci(
                a_sp["ood_dlc_openfield"]["per_frame_err"],
                b_di["ood_dlc_openfield"]["per_frame_err"],
            ),
            "trimouse161": sa_mod.paired_bootstrap_ci(
                a_sp["ood_trimouse_all161"]["per_frame_err"],
                b_di["ood_trimouse_all161"]["per_frame_err"],
            ),
            "mars400": sa_mod.paired_bootstrap_ci(
                {
                    str(k): v
                    for k, v in a_sp["ood_caltech_mars_400"][
                        "per_frame_mean_err"
                    ].items()
                },
                {
                    str(k): v
                    for k, v in b_di["ood_caltech_mars_400"][
                        "per_frame_mean_err"
                    ].items()
                },
            ),
        }

    results["fastpose_v24_single_stage"] = v24_single_stage
    sa_mod.save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment 4: Detector-Free FastPose -> TopDown Cascades (Zero GT BBoxes!)
    # ------------------------------------------------------------------
    cascades_out: Dict[str, Any] = {}
    if v24_r18_dist_onnx is not None and v24_r18_dist_onnx.is_file():
        det_fp_v24 = FastPosePredictor(
            v24_r18_dist_onnx.with_name("best_int8_pc.onnx"),
            backend="onnx",
            device="cpu",
            ort_provider="cpu",
            center_threshold=0.25,
            kp_threshold=0.10,
        )
        # Cascade A: 3.40 MB FastPose-v2.4 INT8 detector -> 3.7 MB FastPose-TopDown-r18 INT8 refiner (pure CPU!)
        if (
            td_r18_onnx is not None
            and td_r18_onnx.with_name("best_int8_pc.onnx").is_file()
        ):
            ref_r18_i8 = TopDownPosePredictor(
                td_r18_onnx.with_name("best_int8_pc.onnx"),
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                flip_tta=True,
            )
            c_r18 = _eval_cascade_suite(
                CascadePosePredictor(det_fp_v24, ref_r18_i8),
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
                mars_schema=mars_schema,
                tm_kmap=tm_kmap,
            )
            cascades_out["fastpose_v24_int8_to_fastpose_td_r18_int8"] = (
                _strip_per_frame_suite(c_r18)
            )
            print(
                f"[CASCADE FP-v2.4 INT8 -> FP-TD-r18 INT8 (Pure CPU)] "
                f"IID mAP={c_r18['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
                f"OF mAP={c_r18['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={c_r18['ood_dlc_openfield']['rmse_px']:.2f} ({c_r18['of_fps']:.1f} FPS) | "
                f"Tri161 mAP={c_r18['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={c_r18['ood_trimouse_all161']['rmse_px']:.2f} | "
                f"MARS400 AP50(0.10)={c_r18['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f}",
                flush=True,
            )

        # Cascade B: 3.40 MB FastPose-v2.4 INT8 detector -> 4.30 MB HRNet-W18-Small-v2 INT8 refiner (pure CPU!)
        if (
            td_hr18s_onnx is not None
            and td_hr18s_onnx.with_name("best_int8_pc.onnx").is_file()
        ):
            ref_hr18s_i8 = TopDownPosePredictor(
                td_hr18s_onnx.with_name("best_int8_pc.onnx"),
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                flip_tta=True,
            )
            c_hr18s = _eval_cascade_suite(
                CascadePosePredictor(det_fp_v24, ref_hr18s_i8),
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
                mars_schema=mars_schema,
                tm_kmap=tm_kmap,
            )
            cascades_out["fastpose_v24_int8_to_hrnet_w18s_int8"] = (
                _strip_per_frame_suite(c_hr18s)
            )
            print(
                f"[CASCADE FP-v2.4 INT8 -> HRNet-W18s INT8 (Pure CPU)] "
                f"IID mAP={c_hr18s['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
                f"OF mAP={c_hr18s['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={c_hr18s['ood_dlc_openfield']['rmse_px']:.2f} ({c_hr18s['of_fps']:.1f} FPS) | "
                f"Tri161 mAP={c_hr18s['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={c_hr18s['ood_trimouse_all161']['rmse_px']:.2f} | "
                f"MARS400 AP50(0.10)={c_hr18s['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f}",
                flush=True,
            )

        # Cascade C: 3.40 MB FastPose-v2.4 INT8 detector -> 29.3M HRNet-W32 refiner (replaces 41M Faster R-CNN!)
        c_hr = _eval_cascade_suite(
            CascadePosePredictor(det_fp_v24, pred_hr32_tta),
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
            mars_schema=mars_schema,
            tm_kmap=tm_kmap,
        )
        cascades_out["fastpose_v24_int8_to_hrnet_w32"] = _strip_per_frame_suite(c_hr)
        print(
            f"[CASCADE FP-v2.4 INT8 -> HRNet-W32] "
            f"IID mAP={c_hr['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
            f"OF mAP={c_hr['ood_dlc_openfield']['bbox_oks_map_010']:.3f} RMSE={c_hr['ood_dlc_openfield']['rmse_px']:.2f} | "
            f"Tri161 mAP={c_hr['ood_trimouse_all161']['bbox_oks_map_010']:.3f} RMSE={c_hr['ood_trimouse_all161']['rmse_px']:.2f} | "
            f"MARS400 AP50(0.10)={c_hr['ood_caltech_mars_400']['overall_010']['oks_ap50_010']:.3f}",
            flush=True,
        )

    results["detector_free_cascades"] = cascades_out
    sa_mod.save_json_clean(args.out_json, results)

    # ------------------------------------------------------------------
    # Experiment 5: External Caltech MARS Few-Shot Transfer from FastPose v2.4 Distilled
    # ------------------------------------------------------------------
    mars_v24_out: Dict[str, Any] = {}
    if v24_r18_dist_ckpt is not None and v24_r18_dist_ckpt.is_file():
        mars_aug = PoseAugmentConfig(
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
        unann_20 = [
            k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in set(sa_mod.MARS_CANON_KPS)
        ]
        for n_shot in (10, 50, 200):
            sub_tr_m = mars_train_pool[:n_shot]
            ep_m = 30 if n_shot <= 50 else 25
            bs_m = min(16, max(4, n_shot // 2))
            tr_27, _ = project_samples_to_vocabulary(
                sub_tr_m, sa_mod.MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
            )
            va_27, _ = project_samples_to_vocabulary(
                mars_val_samples, sa_mod.MARS_CANON_KPS, TOPVIEW_MOUSE_27_KEYPOINTS
            )
            ckpt_mr, onnx_mr, summ_mr = sa_mod.run_cached_training(
                args.work_dir / f"mars_v24_n{n_shot}_replay27kp",
                train_samples=tr_27,
                val_samples=va_27,
                schema=schema_27,
                config=FastPoseTrainConfig(
                    variant="small",
                    backbone="resnet18",
                    pretrained=False,
                    mode="multi",
                    input_size=(192, 320),
                    kp_stride=2,
                    epochs=ep_m,
                    batch_size=bs_m,
                    lr=8.0e-4,
                    backbone_lr_mult=0.50,
                    warmup_epochs=2,
                    device=train_device,
                    seed=42,
                    augment=mars_aug,
                    auto_orient_augment=False,
                    init_weights=str(v24_r18_dist_ckpt),
                    init_mode="finetune",
                    memory_replay=True,
                    replay_threshold=0.55,
                    center_keypoint_indices=TOPVIEW_MOUSE_CORE_CENTER_INDICES,
                    val_interval=max(1, ep_m // 5),
                ),
                label=f"MARS N={n_shot} FastPose-v2.4-Distilled Replay 27kp (stride-2)",
            )
            lp = ckpt_mr.with_name("last.pt")
            if lp.is_file():
                try:
                    lp.unlink()
                except OSError:
                    pass
            p_mr = FastPosePredictor(
                onnx_mr,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.30,
                kp_threshold=0.12,
            )
            pds_mr27, _ = p_mr.predict_samples(mars_eval_samples, batch_size=8)
            pds_mr7 = sa_mod.project_pose_dataset_keypoints(
                pds_mr27,
                sa_mod.MARS_CANON_KPS,
                edges=sa_mod.MARS_CANON_EDGES,
                symmetry_pairs=sa_mod.MARS_CANON_SYMS,
            )
            ev_mr = mars_mod.evaluate_mars_predictions(
                mars_eval_gt, pds_mr7, mars_frame_meta, mars_schema, pcutoff=0.12
            )
            drop_20 = compute_keypoint_drop_rate(
                pds_mr27, score_threshold=0.10, keypoints=unann_20
            )
            mars_v24_out[f"n{n_shot}"] = {
                "train_seconds": round(float(summ_mr["train_seconds"]), 2),
                "overall": ev_mr["overall"],
                "by_regime": ev_mr["by_regime"],
                "unann20_drop": drop_20,
            }
            print(
                f"[MARS v2.4 N={n_shot:3d}] RMSE={ev_mr['overall']['rmse_px']:.2f} p50={ev_mr['overall']['p50_px']:.2f} "
                f"mAP(0.05)={ev_mr['overall']['oks_map']:.3f} AP50(0.05)={ev_mr['overall']['oks_ap50']:.3f} "
                f"AP50(0.10)={ev_mr['overall']['oks_ap50_sigma10']:.3f} Swaps={100 * ev_mr['overall']['swap_rate']:.2f}% "
                f"Drop20={drop_20['mean_dropped_per_instance']:.2f}",
                flush=True,
            )
    results["mars_few_shot_v24"] = mars_v24_out

    # ------------------------------------------------------------------
    # Re-score cached Rev. 4 FastPose v2.3 models under exact pycocotools COCO OKS
    # for 100% apples-to-apples Rev. 5 comparison tables!
    # ------------------------------------------------------------------
    v23_exact: Dict[str, Any] = {}
    v23_root = Path("output/fastpose_superanimal_bench")
    for v23_name in (
        "supermouse_v23_r18",
        "supermouse_v23_shufflenet",
        "supermouse_v23_r18_nogradmask",
    ):
        v23_onnx = v23_root / v23_name / "best.onnx"
        if v23_onnx.is_file():
            zs_23 = sa_mod.evaluate_model_suite(
                v23_onnx,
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
                eval_mars_fn=mars_mod.evaluate_mars_predictions,
                mars_schema=mars_schema,
            )
            p23 = FastPosePredictor(
                v23_onnx,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                center_threshold=0.25,
                kp_threshold=0.05,
            )
            p23_tm161, _ = p23.predict_samples(tm_all_samples, batch_size=8)
            v23_exact[v23_name] = {
                "zero_shot": _strip_per_frame_suite(zs_23),
                "zero_shot_hungarian_trimouse_all161": sa_mod.strip_per_frame_for_summary(
                    sa_mod.evaluate_panoptic_subset(
                        tm_all_gt,
                        p23_tm161,
                        eval_keypoints=sa_mod.TRIMOUSE_KPS,
                        symmetry_pairs=(("left_ear", "right_ear"),),
                        bbox_areas_by_frame=tm_all_areas,
                        keypoint_conversion=tm_kmap,
                    )
                ),
            }
            print(
                f"[v2.3 EXACT-COCO {v23_name}] IID={zs_23['iid_11lab_27kp']['bbox_oks_map_010']:.3f} | "
                f"OF={zs_23['ood_dlc_openfield']['bbox_oks_map_010']:.3f} | "
                f"Tri161={zs_23['ood_trimouse_all161']['bbox_oks_map_010']:.3f} "
                f"(HM={v23_exact[v23_name]['zero_shot_hungarian_trimouse_all161']['bbox_oks_map_010']:.3f})",
                flush=True,
            )
    results["fastpose_v23_exact_coco"] = v23_exact
    sa_mod.save_json_clean(args.out_json, results)
    print(
        "\n[DONE] HRNet-W32 reproduction & FastPose v2.4 benchmark complete!",
        flush=True,
    )


if __name__ == "__main__":
    main()
