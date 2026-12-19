#!/usr/bin/env python3
"""Stages 1-3 of the Annolid FastPose v3 leak-free multi-corpus publication suite.

Stage 1 (``stage1``): External Caltech MARS (15,000-frame corpus; 200-frame / 400-mouse
    ``mars_eval_400`` + 32-frame visually verified implant audit). Zero validation leakage
    (``val_samples=[]``, deterministic ``last.pt``), 3-seed controlled causal ablation
    (v2.2 -> +CLAHE -> +DARK/Unclipped/Centroid -> +ScaleNorm/OKS/ScaleHead -> +PolarityInv),
    4 FastPose v3 backbones (ResNet-18, HRNet-W18s+S32, ShuffleNetV2, MV3-Small+CLE+QAT),
    COCO-pretrained YOLO11n-Pose (2.91M) contender, Top-Down HRNet-W18s + Cascade, and N=400.

Stage 2 (``stage2``): MD5-deduplicated 10-Lab Panoptic Pretraining on TopViewMouse-5K V2
    (zero train/val/test MD5 overlap; internal val carved from train; untouched IID test;
    50 strictly held-out real empty arena frames) evaluated strictly zero-shot across FOUR
    unseen real laboratories:
      1. DLC-Openfield (54f, 4kp)
      2. Official 8-video maDLC Tri-Mouse (112f / 336 coat-identical dark mice, 12kp)
      3. Golden Lab WhiteMice (210f / 420 coat-identical WHITE mice, 8kp)
      4. External Caltech MARS (200f / 400 black+white mice, 7kp)
    Proves cross-family Polarity-Invariance transfer on BOTH single-stage FastPoseNet AND
    two-stage Top-Down HRNet-W32 / HRNet-W18s + detector-free pure-CPU INT8 cascades.

Stage 3 (``stage3``): Zero-Val-Leakage Few-Shot Continual Adaptation (3 seeds, deterministic
    ``last.pt``, ZERO extra target validation frames) on DLC-Openfield (N=10), official
    maDLC Tri-Mouse Leave-Videos-Out (N=5, 15 on 5 train videos -> 3 unseen test videos),
    Golden Lab WhiteMice (N=10), and external Caltech MARS (N=10, 50).

Note: For canonical camera-ready reproduction of guard-banded WhiteMice*, 12-epoch CLE+QAT,
disjoint-7 Sturman OFT, and Stage-6 FastPose v4 results, run ``scripts/run_fastpose_v3_r1_revisions.py``
and ``scripts/run_fastpose_v4_edge_suite.py`` afterward.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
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
from annolid.pose.dataset import PoseAugmentConfig, PoseSample  # noqa: E402
from annolid.pose.export import (  # noqa: E402
    export_fastpose_onnx,
    quantize_fastpose_onnx_int8,
)
from annolid.pose.hrnet import (  # noqa: E402
    CascadePosePredictor,
    TopDownPosePredictor,
    TopDownTrainConfig,
    distill_panoptic_samples_from_topdown,
    export_topdown_onnx,
    quantize_topdown_onnx_int8,
    train_topdown_pose,
)
from annolid.pose.panoptic import (  # noqa: E402
    TOPVIEW_MOUSE_27_KEYPOINTS,
    match_keypoint_vocabulary,
    project_samples_to_vocabulary,
)
from annolid.pose.predictor import FastPosePredictor  # noqa: E402
from annolid.pose.qat import FastPoseQATConfig, finetune_fastpose_qat  # noqa: E402
from annolid.pose.temporal import compute_keypoint_drop_rate  # noqa: E402
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose  # noqa: E402
from annolid.utils.safe_torch_load import safe_torch_load  # noqa: E402
from scripts.benchmark_fastpose_mars import (  # noqa: E402
    load_mars_eval_400,
    make_mars_schema,
    sample_leakfree_mars_pool,
)
from scripts.fastpose_v3_data import (  # noqa: E402
    MADLC_TRIMOUSE_KPS,
    MADLC_TRIMOUSE_SYMS,
    MARS_KPS,
    MARS_SYMS,
    OPENFIELD_KPS,
    WHITE_MICE_KPS,
    apply_holm_family,
    evaluate_comprehensive_pose,
    load_deduplicated_tvm5k_10lab_suite,
    load_madlc_trimouse_lvo,
    paired_cluster_comparison,
    save_json_clean,
    summarize_multiseed,
)

SUITE_DIR = Path("output/fastpose_v3_suite")
MARS_ROOT = Path("output/caltech_mars_top")
TVM5K_ROOT = Path("output/superanimal_tvm5k/TopViewMouse5K_20240913")
MADLC_ROOT = Path("output/open_datasets/madlc_trimouse")
MARS_VISUAL_IMPLANT_JSON = Path(
    "output/beyond_point_clicking_bench/mars_32f_visual_audit_gt.json"
)
YOLO_POSE_WEIGHTS = Path.home() / ".cache/annolid/ultralytics/weights/yolo11n-pose.pt"
SEEDS: Tuple[int, ...] = (42, 43, 44)


def _strip_per_frame(res: Mapping[str, Any]) -> Dict[str, Any]:
    """Return compact JSON summary without bulky per-frame dicts for clean paper JSON."""
    return {
        k: v
        for k, v in res.items()
        if k not in ("per_frame_err", "per_frame_pck020", "per_frame_cluster")
    }


def _load_sample_rgb(s: PoseSample) -> np.ndarray:
    if s.image_rgb is not None:
        return np.asarray(s.image_rgb, dtype=np.uint8)
    assert s.image_path is not None
    bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read {s.image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _predict_samples_fastpose(
    predictor: FastPosePredictor,
    samples: Sequence[PoseSample],
    schema: PoseSchema,
    *,
    batch_size: int = 16,
) -> PoseDataset:
    frames: List[PoseFrame] = []
    for i0 in range(0, len(samples), batch_size):
        chunk = samples[i0 : i0 + batch_size]
        rgbs = [_load_sample_rgb(s) for s in chunk]
        preds_batch = predictor.predict_batch_rgb(rgbs)
        for s, insts, rgb in zip(chunk, preds_batch, rgbs):
            frames.append(
                PoseFrame(
                    frame_index=int(s.frame_index),
                    instances=list(insts),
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
        multi_animal=(predictor.mode == "multi"),
        source_format="fastpose_pred",
    )


def _eval_empty_neg_fp(
    predictor: FastPosePredictor, neg_samples: Sequence[PoseSample]
) -> Dict[str, Any]:
    fp_frames = 0
    total_fp_insts = 0
    for s in neg_samples:
        rgb = _load_sample_rgb(s)
        insts = predictor.predict_image(rgb)
        if insts:
            fp_frames += 1
            total_fp_insts += len(insts)
    n = len(neg_samples)
    return {
        "n_empty_frames": n,
        "fp_frames": fp_frames,
        "fp_rate": round(float(fp_frames) / float(max(1, n)), 4),
        "total_fp_instances": total_fp_insts,
    }


def _train_and_eval_yolo11n_pose(
    train_samples: Sequence[PoseSample],
    eval_samples: Sequence[PoseSample],
    eval_gt_ds: PoseDataset,
    *,
    schema: PoseSchema,
    run_dir: Path,
    imgsz: int = 320,
    epochs: int = 40,
    seed: int = 42,
    device: str = "cpu",
    eval_kwargs: Mapping[str, Any],
    extra_train_kwargs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train COCO-pretrained YOLO11n-Pose (2.91M) with ZERO validation leakage (eval last.pt)."""
    cache_json = run_dir / "eval_cache.json"
    if cache_json.is_file():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
    from ultralytics import YOLO

    ds_dir = run_dir / "yolo_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    tr_img_d = ds_dir / "images" / "train"
    tr_lbl_d = ds_dir / "labels" / "train"
    tr_img_d.mkdir(parents=True, exist_ok=True)
    tr_lbl_d.mkdir(parents=True, exist_ok=True)

    k_cnt = len(schema.keypoints)
    kp_to_i = {k: i for i, k in enumerate(schema.keypoints)}
    flip_idx = list(range(k_cnt))
    for a, b in schema.symmetry_pairs:
        if a in kp_to_i and b in kp_to_i:
            ia, ib = kp_to_i[a], kp_to_i[b]
            flip_idx[ia] = ib
            flip_idx[ib] = ia

    for idx, s in enumerate(train_samples):
        rgb = _load_sample_rgb(s)
        h_i, w_i = rgb.shape[:2]
        img_out = tr_img_d / f"f_{idx:05d}.jpg"
        cv2.imwrite(str(img_out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        lines: List[str] = []
        for ii in range(int(s.keypoints_xyv.shape[0])):
            kps = s.keypoints_xyv[ii]
            vis = kps[:, 2] > 0.0
            if int(vis.sum()) < 2:
                continue
            xs = kps[vis, 0]
            ys = kps[vis, 1]
            pad_x = max(8.0, 0.12 * float(xs.max() - xs.min()))
            pad_y = max(8.0, 0.12 * float(ys.max() - ys.min()))
            x0 = max(0.0, float(xs.min()) - pad_x)
            y0 = max(0.0, float(ys.min()) - pad_y)
            x1 = min(float(w_i), float(xs.max()) + pad_x)
            y1 = min(float(h_i), float(ys.max()) + pad_y)
            xc = 0.5 * (x0 + x1) / float(w_i)
            yc = 0.5 * (y0 + y1) / float(h_i)
            bw = max(0.01, (x1 - x0) / float(w_i))
            bh = max(0.01, (y1 - y0) / float(h_i))
            parts = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"]
            for ki in range(k_cnt):
                if float(kps[ki, 2]) > 0.0:
                    kx = np.clip(float(kps[ki, 0]) / float(w_i), 0.0, 1.0)
                    ky = np.clip(float(kps[ki, 1]) / float(h_i), 0.0, 1.0)
                    parts.append(f"{kx:.6f} {ky:.6f} 2")
                else:
                    parts.append("0.000000 0.000000 0")
            lines.append(" ".join(parts))
        (tr_lbl_d / f"f_{idx:05d}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # Point val to train dir ONLY to satisfy Ultralytics YAML validator; NEVER select best.pt—
    # we strictly evaluate deterministic last.pt (zero validation leakage!).
    yaml_path = ds_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {ds_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/train\n"
        f"kpt_shape: [{k_cnt}, 3]\n"
        f"flip_idx: {flip_idx}\n"
        f"names:\n  0: mouse\n",
        encoding="utf-8",
    )

    weights_init = (
        str(YOLO_POSE_WEIGHTS) if YOLO_POSE_WEIGHTS.is_file() else "yolo11n-pose.yaml"
    )
    model = YOLO(weights_init)
    t0 = time.perf_counter()
    yolo_dev = (
        "mps" if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
    )
    model.train(
        data=str(yaml_path),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=16,
        device=yolo_dev,
        seed=int(seed),
        deterministic=True,
        workers=0,
        project=str((run_dir / "yolo_runs").resolve()),
        name="fit",
        exist_ok=True,
        verbose=False,
        plots=False,
        val=False,
        degrees=180.0,
        flipud=0.5,
        fliplr=0.5,
        **(dict(extra_train_kwargs) if extra_train_kwargs else {}),
    )
    train_s = time.perf_counter() - t0

    last_pt = run_dir / "yolo_runs" / "fit" / "weights" / "last.pt"
    pred_model = YOLO(str(last_pt))
    n_params = sum(p.numel() for p in pred_model.model.parameters())

    # Predict on eval_samples using deterministic last.pt
    pred_frames: List[PoseFrame] = []
    for s in eval_samples:
        rgb = _load_sample_rgb(s)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res_list = pred_model.predict(
            bgr, imgsz=int(imgsz), conf=0.20, device="cpu", verbose=False
        )
        insts: List[PoseInstance] = []
        if (
            res_list
            and res_list[0].keypoints is not None
            and len(res_list[0].boxes) > 0
        ):
            r0 = res_list[0]
            kpts_xy = r0.keypoints.xy.detach().cpu().numpy()
            kpts_cf = (
                r0.keypoints.conf.detach().cpu().numpy()
                if r0.keypoints.conf is not None
                else np.ones(kpts_xy.shape[:2], dtype=np.float32)
            )
            box_cf = r0.boxes.conf.detach().cpu().numpy()
            for ii in range(kpts_xy.shape[0]):
                kdict: Dict[str, PosePoint] = {}
                for ki, kname in enumerate(schema.keypoints):
                    px, py = float(kpts_xy[ii, ki, 0]), float(kpts_xy[ii, ki, 1])
                    sc = float(kpts_cf[ii, ki])
                    if (
                        math.isfinite(px)
                        and math.isfinite(py)
                        and (px > 0.0 or py > 0.0)
                    ):
                        kdict[kname] = PosePoint(
                            x=px,
                            y=py,
                            score=sc,
                            visibility=int(KeypointVisibility.VISIBLE),
                        )
                if kdict:
                    insts.append(
                        PoseInstance(
                            instance_name=f"mouse_{ii + 1}",
                            keypoints=kdict,
                            track_id=ii + 1,
                            score=float(box_cf[ii]),
                            is_predicted=True,
                        )
                    )
        pred_frames.append(
            PoseFrame(
                frame_index=int(s.frame_index),
                instances=insts,
                image_path=s.image_path.name if s.image_path is not None else "",
                image_width=int(rgb.shape[1]),
                image_height=int(rgb.shape[0]),
                video_name=str(s.source_group or ""),
            )
        )
    pred_ds = PoseDataset(
        frames=pred_frames,
        keypoints=list(schema.keypoints),
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=True,
        source_format="yolo11n_pose",
    )
    ev = evaluate_comprehensive_pose(eval_gt_ds, pred_ds, **eval_kwargs)
    ev["train_seconds"] = round(train_s, 2)
    ev["num_parameters"] = int(n_params)
    ev["pretrained_init"] = YOLO_POSE_WEIGHTS.is_file()
    save_json_clean(cache_json, ev)
    # Remove bulky temp images after caching results
    if ds_dir.exists():
        shutil.rmtree(ds_dir, ignore_errors=True)
    return ev


def _run_fastpose_train_eval(
    *,
    run_dir: Path,
    train_samples: Sequence[PoseSample],
    val_samples: Sequence[PoseSample],
    eval_samples: Sequence[PoseSample],
    eval_gt_ds: PoseDataset,
    schema: PoseSchema,
    train_cfg: FastPoseTrainConfig,
    eval_kwargs: Mapping[str, Any],
    also_int8: bool = False,
    also_tta: bool = False,
    also_cle_qat: bool = False,
) -> Dict[str, Any]:
    """Train (or load cached) FastPose checkpoint, export ONNX/INT8, and evaluate."""
    cache_json = run_dir / "eval_cache.json"
    if cache_json.is_file():
        return json.loads(cache_json.read_text(encoding="utf-8"))

    ckpt = (
        run_dir / "last.pt"
        if (not train_cfg.select_best_on_val and (run_dir / "last.pt").is_file())
        else run_dir / "best.pt"
    )
    onnx_fp32 = run_dir / "best.onnx"
    if not ckpt.is_file():
        res = train_fastpose(
            None,
            run_dir,
            config=train_cfg,
            pose_schema=schema,
            train_samples=train_samples,
            val_samples=val_samples,
        )
        train_s = float(res.train_seconds)
        n_params = int(res.num_parameters)
    else:
        summary_p = run_dir / "train_summary.json"
        if summary_p.is_file():
            sd = json.loads(summary_p.read_text(encoding="utf-8"))
            train_s = float(sd.get("train_seconds", 0.0))
            n_params = int(sd.get("num_parameters", 0))
        else:
            train_s, n_params = 0.0, 0
        if not onnx_fp32.is_file():
            export_fastpose_onnx(ckpt, onnx_fp32)

    pred_fp32 = FastPosePredictor(
        onnx_fp32 if onnx_fp32.is_file() else ckpt,
        backend="onnx" if onnx_fp32.is_file() else "torch",
        device="cpu",
        ort_provider="cpu",
    )
    pds = _predict_samples_fastpose(pred_fp32, eval_samples, schema)
    ev = evaluate_comprehensive_pose(eval_gt_ds, pds, **eval_kwargs)
    ev["train_seconds"] = round(train_s, 2)
    ev["num_parameters"] = int(n_params)
    ev["fp32_size_mb"] = (
        round(onnx_fp32.stat().st_size / (1024 * 1024), 3)
        if onnx_fp32.is_file()
        else None
    )

    if also_tta:
        pred_tta = FastPosePredictor(
            onnx_fp32 if onnx_fp32.is_file() else ckpt,
            backend="onnx" if onnx_fp32.is_file() else "torch",
            device="cpu",
            ort_provider="cpu",
            flip_tta=True,
        )
        pds_tta = _predict_samples_fastpose(pred_tta, eval_samples, schema)
        ev["flip_tta"] = _strip_per_frame(
            evaluate_comprehensive_pose(eval_gt_ds, pds_tta, **eval_kwargs)
        )

    if also_int8 and onnx_fp32.is_file():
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

    if also_cle_qat:
        qat_dir = run_dir / "cle_qat"
        qat_a8 = qat_dir / "best_qat_a8w8.onnx"
        if not qat_a8.is_file():
            qat_res = finetune_fastpose_qat(
                ckpt,
                qat_dir,
                train_samples=train_samples,
                val_samples=[],
                config=FastPoseQATConfig(
                    epochs=12,
                    batch_size=8,
                    lr=4e-4,
                    device=train_cfg.device,
                    seed=train_cfg.seed,
                    apply_cle=True,
                    quantize_output_heads=False,
                    kd_weight=0.5,
                    exclude_heads_only_onnx=True,
                    select_best_on_val=False,
                ),
            )
            if qat_res.int8_a8w8_onnx_path is not None:
                qat_a8 = qat_res.int8_a8w8_onnx_path
        if qat_a8.is_file():
            pred_q = FastPosePredictor(
                qat_a8, backend="onnx", device="cpu", ort_provider="cpu"
            )
            pds_q = _predict_samples_fastpose(pred_q, eval_samples, schema)
            ev_q = _strip_per_frame(
                evaluate_comprehensive_pose(eval_gt_ds, pds_q, **eval_kwargs)
            )
            ev_q["a8w8_size_mb"] = round(qat_a8.stat().st_size / (1024 * 1024), 3)
            ev["cle_qat_a8w8"] = ev_q

    save_json_clean(cache_json, ev)
    return ev


def run_stage1_mars(device: str, *, pilot_n200_only: bool = False) -> Dict[str, Any]:
    """Stage 1: External Caltech MARS causal ablation, backbones, YOLO11n-Pose & N=400."""
    print(
        f"\n=== STAGE 1: Caltech MARS Causal Ablation & Baselines (device={device}) ==="
    )
    stage_dir = SUITE_DIR / "stage1_mars"
    stage_dir.mkdir(parents=True, exist_ok=True)
    mars_schema = make_mars_schema()
    eval_samples, eval_gt_ds, frame_meta = load_mars_eval_400(MARS_ROOT)
    eval_indices = {int(s.frame_index) for s in eval_samples}
    visual_implant_gt = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    eval_kwargs = dict(
        eval_keypoints=MARS_KPS,
        symmetry_pairs=MARS_SYMS,
        mars_frame_meta=frame_meta,
        mars_visual_implant_gt=visual_implant_gt,
        n_boot=2000,
        seed=42,
    )

    # Pre-sample 3 independent leak-free training pools (N=200 and N=400, zero val frames!)
    pools_n200 = {
        sd: sample_leakfree_mars_pool(
            MARS_ROOT, n_total=200, eval_indices=eval_indices, guard_band=15, seed=sd
        )
        for sd in SEEDS
    }
    pools_n400 = {
        sd: sample_leakfree_mars_pool(
            MARS_ROOT, n_total=400, eval_indices=eval_indices, guard_band=15, seed=sd
        )
        for sd in SEEDS
    }

    aug_std = PoseAugmentConfig()
    aug_pol = PoseAugmentConfig(polarity_invert_prob=0.15, bg_washout_prob=0.08)

    def _cfg(
        *,
        backbone: str = "resnet18",
        seed: int = 42,
        epochs: int = 25,
        preprocess_mode: str = "standard",
        kp_offset_max: float = 0.75,
        predict_scale: bool = False,
        fuse_hrnet_s32: bool = False,
        subpixel_mode: str = "centroid",
        unbiased_gaussian: bool = False,
        center_mode: str = "bbox",
        scale_normalized_loss: bool = False,
        oks_weight: float = 0.0,
        scale_weight: float = 0.0,
        augment: PoseAugmentConfig = aug_std,
    ) -> FastPoseTrainConfig:
        return FastPoseTrainConfig(
            variant="small"
            if backbone in {"resnet18", "hrnet_w18_small_v2"}
            else "nano",
            backbone=backbone,
            pretrained=True,
            mode="multi",
            input_size=(192, 320),
            kp_stride=4,
            use_sppf=False,
            epochs=epochs,
            batch_size=16,
            device=device,
            seed=seed,
            preprocess_mode=preprocess_mode,
            kp_offset_max=kp_offset_max,
            predict_scale=predict_scale,
            fuse_hrnet_s32=fuse_hrnet_s32,
            subpixel_mode=subpixel_mode,
            unbiased_gaussian=unbiased_gaussian,
            center_mode=center_mode,
            scale_normalized_loss=scale_normalized_loss,
            oks_weight=oks_weight,
            scale_weight=scale_weight,
            select_best_on_val=False,  # Zero val leakage!
            augment=augment,
        )

    ablation_specs: List[Tuple[str, Dict[str, Any], bool, bool, bool]] = [
        ("v22_r18_base", {}, True, False, False),
        ("v22_r18_clahe", {"preprocess_mode": "clahe_blend"}, False, False, False),
        (
            "v3_r18_geom",
            {
                "kp_offset_max": 1.55,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
            },
            False,
            False,
            False,
        ),
        (
            "v3_r18_scale_oks",
            {
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
            },
            True,
            True,
            False,
        ),
        (
            "v3_r18_full",
            {
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
                "augment": aug_pol,
            },
            True,
            True,
            False,
        ),
        (
            "v3_h18s_scale_oks",
            {
                "backbone": "hrnet_w18_small_v2",
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "fuse_hrnet_s32": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
            },
            True,
            True,
            False,
        ),
        (
            "v3_h18s_full",
            {
                "backbone": "hrnet_w18_small_v2",
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "fuse_hrnet_s32": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
                "augment": aug_pol,
            },
            True,
            True,
            False,
        ),
        (
            "v3_shufflenet_full",
            {
                "backbone": "shufflenet_v2",
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
                "augment": aug_pol,
            },
            True,
            False,
            False,
        ),
        (
            "v3_mv3small_full",
            {
                "backbone": "mobilenet_v3_small",
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
                "augment": aug_pol,
            },
            True,
            False,
            True,
        ),
    ]

    raw_n200: Dict[str, List[Dict[str, Any]]] = {}
    for name, kw, do_i8, do_tta, do_qat in ablation_specs:
        raw_n200[name] = []
        for sd in SEEDS:
            print(f"  [MARS N=200] {name} seed={sd} ...", flush=True)
            ev = _run_fastpose_train_eval(
                run_dir=stage_dir / f"n200_{name}_s{sd}",
                train_samples=pools_n200[sd],
                val_samples=[],
                eval_samples=eval_samples,
                eval_gt_ds=eval_gt_ds,
                schema=mars_schema,
                train_cfg=_cfg(seed=sd, **kw),
                eval_kwargs=eval_kwargs,
                also_int8=(do_i8 and sd == 42),
                also_tta=(do_tta and sd == 42),
                also_cle_qat=(do_qat and sd == 42),
            )
            raw_n200[name].append(ev)

    # Modern contender: COCO-pretrained YOLO11n-Pose (2.91M) at matched N=200 (3 seeds)
    raw_n200["yolo11n_pose"] = []
    for sd in SEEDS:
        print(f"  [MARS N=200] yolo11n_pose seed={sd} ...", flush=True)
        ev_y = _train_and_eval_yolo11n_pose(
            pools_n200[sd],
            eval_samples,
            eval_gt_ds,
            schema=mars_schema,
            run_dir=stage_dir / f"n200_yolo11n_pose_s{sd}",
            imgsz=320,
            epochs=40,
            seed=sd,
            device=device,
            eval_kwargs=eval_kwargs,
        )
        raw_n200["yolo11n_pose"].append(ev_y)

    if pilot_n200_only:
        pilot_out = {
            "n200_seed42": {k: _strip_per_frame(v[0]) for k, v in raw_n200.items() if v}
        }
        save_json_clean(SUITE_DIR / "stage1_mars_pilot_s42.json", pilot_out)
        print(
            "Saved Stage 1 N=200 seed=42 pilot -> output/fastpose_v3_suite/stage1_mars_pilot_s42.json",
            flush=True,
        )
        return pilot_out

    # Scale-up N=400 (3 seeds): v2.2 vs v3 r18 vs v3 HRNet-W18s vs YOLO11n-Pose
    raw_n400: Dict[str, List[Dict[str, Any]]] = {}
    n400_specs = [
        ("v22_r18_base", {}, True, False),
        (
            "v3_r18_scale_oks",
            {
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
            },
            True,
            True,
        ),
        (
            "v3_h18s_scale_oks",
            {
                "backbone": "hrnet_w18_small_v2",
                "kp_offset_max": 1.55,
                "predict_scale": True,
                "fuse_hrnet_s32": True,
                "subpixel_mode": "dark",
                "unbiased_gaussian": True,
                "center_mode": "anatomical_centroid",
                "scale_normalized_loss": True,
                "oks_weight": 1.0,
                "scale_weight": 0.25,
            },
            True,
            True,
        ),
    ]
    for name, kw, do_i8, do_tta in n400_specs:
        raw_n400[name] = []
        for sd in SEEDS:
            print(f"  [MARS N=400] {name} seed={sd} ...", flush=True)
            ev = _run_fastpose_train_eval(
                run_dir=stage_dir / f"n400_{name}_s{sd}",
                train_samples=pools_n400[sd],
                val_samples=[],
                eval_samples=eval_samples,
                eval_gt_ds=eval_gt_ds,
                schema=mars_schema,
                train_cfg=_cfg(seed=sd, **kw),
                eval_kwargs=eval_kwargs,
                also_int8=(do_i8 and sd == 42),
                also_tta=(do_tta and sd == 42),
            )
            raw_n400[name].append(ev)

    raw_n400["yolo11n_pose"] = []
    for sd in SEEDS:
        print(f"  [MARS N=400] yolo11n_pose seed={sd} ...", flush=True)
        ev_y4 = _train_and_eval_yolo11n_pose(
            pools_n400[sd],
            eval_samples,
            eval_gt_ds,
            schema=mars_schema,
            run_dir=stage_dir / f"n400_yolo11n_pose_s{sd}",
            imgsz=320,
            epochs=40,
            seed=sd,
            device=device,
            eval_kwargs=eval_kwargs,
        )
        raw_n400["yolo11n_pose"].append(ev_y4)

    # Pre-specified Holm-Bonferroni family on seed=42 matched test frames
    comparisons: Dict[str, Dict[str, Any]] = {
        "n200_v3_r18_vs_v22_pck": paired_cluster_comparison(
            raw_n200["v3_r18_scale_oks"][0],
            raw_n200["v22_r18_base"][0],
            metric_key="per_frame_pck020",
        ),
        "n200_v3_r18_vs_v22_err": paired_cluster_comparison(
            raw_n200["v3_r18_scale_oks"][0],
            raw_n200["v22_r18_base"][0],
            metric_key="per_frame_err",
        ),
        "n200_v3_h18s_vs_v22_pck": paired_cluster_comparison(
            raw_n200["v3_h18s_scale_oks"][0],
            raw_n200["v22_r18_base"][0],
            metric_key="per_frame_pck020",
        ),
        "n200_v3_r18_vs_clahe_pck": paired_cluster_comparison(
            raw_n200["v3_r18_scale_oks"][0],
            raw_n200["v22_r18_clahe"][0],
            metric_key="per_frame_pck020",
        ),
        "n200_v3_h18s_vs_yolo11n_pck": paired_cluster_comparison(
            raw_n200["v3_h18s_scale_oks"][0],
            raw_n200["yolo11n_pose"][0],
            metric_key="per_frame_pck020",
        ),
        "n400_v3_h18s_vs_v22_pck": paired_cluster_comparison(
            raw_n400["v3_h18s_scale_oks"][0],
            raw_n400["v22_r18_base"][0],
            metric_key="per_frame_pck020",
        ),
        "n400_v3_h18s_vs_yolo11n_pck": paired_cluster_comparison(
            raw_n400["v3_h18s_scale_oks"][0],
            raw_n400["yolo11n_pose"][0],
            metric_key="per_frame_pck020",
        ),
    }
    apply_holm_family(comparisons, p_key="p_wilcoxon")

    out = {
        "protocol": {
            "dataset": "Caltech MARS Top-View (DOI: 10.22002/D1.2011)",
            "eval_split": "mars_eval_400 (200 frames / 400 mice: 200 black C57BL/6 + 200 white BALB/c)",
            "visual_implant_audit_n": len(visual_implant_gt or {}),
            "guard_band_frames": 15,
            "external_val_frames": 0,
            "checkpoint_selection": "deterministic last.pt (zero val leakage)",
            "seeds": list(SEEDS),
        },
        "n200_multiseed": {k: summarize_multiseed(v) for k, v in raw_n200.items()},
        "n200_seed42_detail": {k: _strip_per_frame(v[0]) for k, v in raw_n200.items()},
        "n400_multiseed": {k: summarize_multiseed(v) for k, v in raw_n400.items()},
        "n400_seed42_detail": {k: _strip_per_frame(v[0]) for k, v in raw_n400.items()},
        "paired_holm_family": comparisons,
    }
    save_json_clean(SUITE_DIR / "stage1_mars.json", out)
    return out


def _eval_panoptic_on_all_domains(
    predictor: Any,
    *,
    is_topdown: bool,
    tvm: Dict[str, Any],
    tri: Dict[str, Any],
    mars_samples: Sequence[PoseSample],
    mars_gt_ds: PoseDataset,
    mars_meta: Mapping[int, Mapping[str, Any]],
    mars_implant: Optional[Mapping[str, int]],
    pan_schema: PoseSchema,
    tri_hungarian_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Evaluate a 27-KP panoptic model (single-stage, top-down, or cascade) across IID + 4 OOD labs."""

    def _run_pred(samples: Sequence[PoseSample]) -> PoseDataset:
        if is_topdown:
            pds, _ = predictor.predict_samples_with_gt_bboxes(samples)
            return pds
        if isinstance(predictor, CascadePosePredictor):
            pds, _ = predictor.predict_samples(samples)
            return pds
        return _predict_samples_fastpose(predictor, samples, pan_schema)

    res: Dict[str, Any] = {}
    # 1. Untouched 10-lab IID test set
    p_iid = _run_pred(tvm["panoptic_iid_test"])
    res["iid_10lab"] = evaluate_comprehensive_pose(
        tvm["panoptic_iid_test_ds"],
        p_iid,
        eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
        symmetry_pairs=pan_schema.symmetry_pairs,
        bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
    )
    # 2. OOD 1: DLC-Openfield (54 official test frames, 4kp)
    p_of = _run_pred(tvm["ood_openfield_test"])
    res["ood_openfield"] = evaluate_comprehensive_pose(
        tvm["ood_openfield_test_ds"],
        p_of,
        eval_keypoints=OPENFIELD_KPS,
        symmetry_pairs=(("left_ear", "right_ear"),),
        bbox_areas_by_frame=tvm["ood_openfield_test_areas"],
    )
    unann_kps = [k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in OPENFIELD_KPS]
    res["ood_openfield"]["drop23"] = round(
        float(
            compute_keypoint_drop_rate(p_of, score_threshold=0.10, keypoints=unann_kps)[
                "mean_dropped_per_instance"
            ]
        ),
        3,
    )
    # 3. OOD 2: Official 8-video maDLC Tri-Mouse (112 frames / 336 coat-identical dark mice, 12kp)
    p_tri = _run_pred(tri["all_27"])
    res["ood_trimouse_direct"] = evaluate_comprehensive_pose(
        tri["all_27_ds"],
        p_tri,
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
    )
    # Fit zero-leakage Hungarian map on 5 train videos if not provided, evaluate on 3 unseen test videos
    p_tri_te = _run_pred(tri["test_27"])
    if tri_hungarian_map is None:
        p_tri_tr = _run_pred(tri["train_27"])
        gt_tri_tr = PoseDataset(
            frames=[
                fr
                for fr in tri["all_27_ds"].frames
                if tri["video_by_frame"].get(int(fr.frame_index))
                not in set(s.source_group for s in tri["test_27"])
            ],
            keypoints=list(MADLC_TRIMOUSE_KPS),
            edges=[],
            symmetry_pairs=list(MADLC_TRIMOUSE_SYMS),
            multi_animal=True,
        )
        m_res = match_keypoint_vocabulary(p_tri_tr, gt_tri_tr)
        tri_hungarian_map = dict(m_res.get("mapping") or {})
    res["ood_trimouse_lvo_hung"] = evaluate_comprehensive_pose(
        tri["test_27_ds"],
        p_tri_te,
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
        keypoint_conversion=tri_hungarian_map,
    )
    res["ood_trimouse_lvo_hung"]["keypoint_map"] = tri_hungarian_map
    # 4. OOD 3: Golden Lab WhiteMice (210 frames / 420 coat-identical WHITE mice, 8kp!)
    p_wm = _run_pred(tvm["ood_whitemice_all"])
    res["ood_whitemice"] = evaluate_comprehensive_pose(
        tvm["ood_whitemice_ds"],
        p_wm,
        eval_keypoints=WHITE_MICE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"), ("left_midside", "right_midside")),
        bbox_areas_by_frame=tvm["ood_whitemice_areas"],
    )
    # 5. OOD 4: External Caltech MARS (200 frames / 400 black+white mice, 7kp)
    p_mars = _run_pred(mars_samples)
    res["ood_mars"] = evaluate_comprehensive_pose(
        mars_gt_ds,
        p_mars,
        eval_keypoints=MARS_KPS,
        symmetry_pairs=MARS_SYMS,
        mars_frame_meta=mars_meta,
        mars_visual_implant_gt=mars_implant,
    )
    # 6. Real held-out empty negative frames (n=50) for single-stage / cascade models
    if not is_topdown and isinstance(predictor, FastPosePredictor):
        res["real_empty_neg_fp"] = _eval_empty_neg_fp(
            predictor, tvm["real_empty_neg_samples"]
        )
    return res


def run_stage2_panoptic(device: str) -> Dict[str, Any]:
    """Stage 2: Deduplicated 10-Lab Panoptic Pretraining, Cross-Family Polarity Transfer,
    HRNet-W32 Distillation, and Detector-Free Pure-CPU Cascades."""
    print(
        f"\n=== STAGE 2: Deduplicated 10-Lab Panoptic & 4-Lab OOD (device={device}) ==="
    )
    stage_dir = SUITE_DIR / "stage2_panoptic"
    stage_dir.mkdir(parents=True, exist_ok=True)
    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    mars_samples, mars_gt_ds, mars_meta = load_mars_eval_400(MARS_ROOT)
    mars_implant = (
        json.loads(MARS_VISUAL_IMPLANT_JSON.read_text(encoding="utf-8"))
        if MARS_VISUAL_IMPLANT_JSON.is_file()
        else None
    )
    pan_schema = tvm["schema"]
    core_idx = tvm["core_center_indices"]

    # Helper to train & cache Top-Down panoptic models
    def _run_td(
        name: str, backbone: str, epochs: int, pol_inv: bool
    ) -> Tuple[Path, Path, Dict[str, Any]]:
        rdir = stage_dir / name
        c_json = rdir / "eval_cache.json"
        ckpt = rdir / "best.pt"
        i8_onnx = rdir / "best_int8_pc.onnx"
        fp_onnx = rdir / "best.onnx"
        if not ckpt.is_file():
            print(
                f"  [Panoptic TD] Training {name} ({backbone}, ep={epochs}, pol={pol_inv}) ...",
                flush=True,
            )
            train_topdown_pose(
                tvm["panoptic_train"],
                tvm["panoptic_internal_val"],
                rdir,
                pose_schema=pan_schema,
                config=TopDownTrainConfig(
                    backbone=backbone,
                    pretrained=True,
                    fuse_multiscale=(backbone != "hrnet_w32"),
                    input_size=(256, 256),
                    epochs=epochs,
                    batch_size=32 if backbone != "hrnet_w32" else 16,
                    lr=1e-3 if backbone != "hrnet_w32" else 5e-4,
                    device=device,
                    seed=42,
                    val_interval=max(2, epochs // 4),
                    balanced_group_sampling=True,
                    balanced_group_power=0.5,
                    polarity_invert_prob=0.35 if pol_inv else 0.0,
                    bg_washout_prob=0.12 if pol_inv else 0.0,
                ),
            )
        if not fp_onnx.is_file():
            export_topdown_onnx(ckpt, fp_onnx)
        if not i8_onnx.is_file():
            cal_crops = [
                _load_sample_rgb(s)
                for s in tvm["panoptic_train"][:48]
                if not s.is_negative
            ]
            quantize_topdown_onnx_int8(
                fp_onnx, i8_onnx, calibration_crops_rgb=cal_crops, per_channel=True
            )

        if c_json.is_file():
            return ckpt, i8_onnx, json.loads(c_json.read_text(encoding="utf-8"))

        pred_td = TopDownPosePredictor(
            ckpt, backend="torch", device=device, flip_tta=True, use_dark=True
        )
        ev = _eval_panoptic_on_all_domains(
            pred_td,
            is_topdown=True,
            tvm=tvm,
            tri=tri,
            mars_samples=mars_samples,
            mars_gt_ds=mars_gt_ds,
            mars_meta=mars_meta,
            mars_implant=mars_implant,
            pan_schema=pan_schema,
        )
        ev["fp32_size_mb"] = round(fp_onnx.stat().st_size / (1024 * 1024), 3)
        ev["int8_size_mb"] = round(i8_onnx.stat().st_size / (1024 * 1024), 3)
        save_json_clean(c_json, ev)
        return ckpt, i8_onnx, ev

    # 1. Cross-family Polarity-Invariance Proof on Top-Down HRNet-W32 & HRNet-W18s!
    _w32_std_pt, _w32_std_i8, ev_w32_std = _run_td(
        "td_hrnet_w32_std", "hrnet_w32", epochs=10, pol_inv=False
    )
    w32_pol_pt, w32_pol_i8, ev_w32_pol = _run_td(
        "td_hrnet_w32_polinv", "hrnet_w32", epochs=10, pol_inv=True
    )
    h18s_td_pt, h18s_td_i8, ev_h18s_td = _run_td(
        "td_hrnet18s_polinv", "hrnet_w18_small_v2", epochs=12, pol_inv=True
    )

    # 2. Cross-Architecture Distillation from Polarity-Invariant HRNet-W32 Teacher
    distill_cache = stage_dir / "distilled_10lab_samples.pt"
    if distill_cache.is_file():
        d_payload = safe_torch_load(distill_cache, map_location="cpu")
        distilled_train = d_payload["samples"]
        distill_stats = d_payload["stats"]
    else:
        print(
            "  [Panoptic Distill] Running Flip-TTA HRNet-W32-PolInv teacher on 10-lab train...",
            flush=True,
        )
        teacher = TopDownPosePredictor(
            w32_pol_pt, backend="torch", device=device, flip_tta=True, use_dark=True
        )
        t0 = time.perf_counter()
        distilled_train, distill_stats = distill_panoptic_samples_from_topdown(
            tvm["panoptic_train"],
            teacher,
            pan_schema,
            distill_threshold=0.45,
            batch_size=32,
        )
        distill_stats["distill_seconds"] = round(time.perf_counter() - t0, 2)
        torch.save({"samples": distilled_train, "stats": distill_stats}, distill_cache)

    # 3. Single-Stage Panoptic Models (v2.3 GradMask OFF/ON vs v3 NoDist vs v3 Distilled R18/H18s/ShuffleNet)
    aug_std = PoseAugmentConfig()
    aug_pol = PoseAugmentConfig(polarity_invert_prob=0.35, bg_washout_prob=0.12)

    def _run_ss(
        name: str,
        *,
        train_list: Sequence[PoseSample],
        backbone: str,
        epochs: int,
        grad_mask: bool = True,
        v3: bool = True,
        pol_inv: bool = True,
    ) -> Tuple[Path, Path, Dict[str, Any]]:
        rdir = stage_dir / name
        c_json = rdir / "eval_cache.json"
        ckpt = rdir / "best.pt"
        fp_onnx = rdir / "best.onnx"
        i8_onnx = rdir / "best_int8_pc.onnx"

        eff_train = list(train_list)
        if not grad_mask:
            # Causal control: disable 3-state gradient mask (treat undefined as defined-absent)
            eff_train = [
                PoseSample(
                    image_path=s.image_path,
                    frame_index=s.frame_index,
                    keypoints_xyv=s.keypoints_xyv,
                    is_negative=s.is_negative,
                    source_group=s.source_group,
                    image_rgb=s.image_rgb,
                    instance_names=s.instance_names,
                    metadata=dict(s.metadata),
                    defined_mask=None,
                )
                for s in eff_train
            ]

        if not ckpt.is_file():
            print(
                f"  [Panoptic 1-Stage] Training {name} ({backbone}, ep={epochs}, v3={v3}, pol={pol_inv}) ...",
                flush=True,
            )
            train_fastpose(
                None,
                rdir,
                config=FastPoseTrainConfig(
                    variant="small"
                    if backbone in {"resnet18", "hrnet_w18_small_v2"}
                    else "nano",
                    backbone=backbone,
                    pretrained=True,
                    mode="multi",
                    input_size=(192, 256),
                    kp_stride=4,
                    use_sppf=False,
                    epochs=epochs,
                    batch_size=16,
                    device=device,
                    seed=42,
                    balanced_group_sampling=True,
                    balanced_group_power=0.5,
                    center_keypoint_indices=core_idx,
                    kp_offset_max=1.55 if v3 else 0.75,
                    predict_scale=v3,
                    fuse_hrnet_s32=(v3 and backbone == "hrnet_w18_small_v2"),
                    subpixel_mode="dark" if v3 else "centroid",
                    unbiased_gaussian=v3,
                    center_mode="anatomical_centroid" if v3 else "bbox",
                    scale_normalized_loss=v3,
                    oks_weight=1.0 if v3 else 0.0,
                    scale_weight=0.25 if v3 else 0.0,
                    augment=aug_pol if pol_inv else aug_std,
                ),
                pose_schema=pan_schema,
                train_samples=eff_train,
                val_samples=tvm["panoptic_internal_val"],
            )
        if not fp_onnx.is_file():
            export_fastpose_onnx(ckpt, fp_onnx)
        if not i8_onnx.is_file():
            cal_imgs = [
                _load_sample_rgb(s)
                for s in tvm["panoptic_train"][:48]
                if not s.is_negative
            ]
            quantize_fastpose_onnx_int8(
                fp_onnx, i8_onnx, calibration_images_rgb=cal_imgs, per_channel=True
            )

        if c_json.is_file():
            return ckpt, i8_onnx, json.loads(c_json.read_text(encoding="utf-8"))

        pred_fp = FastPosePredictor(
            fp_onnx, backend="onnx", device="cpu", ort_provider="cpu"
        )
        ev = _eval_panoptic_on_all_domains(
            pred_fp,
            is_topdown=False,
            tvm=tvm,
            tri=tri,
            mars_samples=mars_samples,
            mars_gt_ds=mars_gt_ds,
            mars_meta=mars_meta,
            mars_implant=mars_implant,
            pan_schema=pan_schema,
        )
        ev["fp32_size_mb"] = round(fp_onnx.stat().st_size / (1024 * 1024), 3)
        ev["int8_size_mb"] = round(i8_onnx.stat().st_size / (1024 * 1024), 3)
        # Also evaluate pure-CPU INT8 on OOD Openfield, WhiteMice, and MARS
        pred_i8 = FastPosePredictor(
            i8_onnx, backend="onnx", device="cpu", ort_provider="cpu"
        )
        ev["int8_ood_openfield"] = _strip_per_frame(
            evaluate_comprehensive_pose(
                tvm["ood_openfield_test_ds"],
                _predict_samples_fastpose(
                    pred_i8, tvm["ood_openfield_test"], pan_schema
                ),
                eval_keypoints=OPENFIELD_KPS,
                symmetry_pairs=(("left_ear", "right_ear"),),
                bbox_areas_by_frame=tvm["ood_openfield_test_areas"],
            )
        )
        ev["int8_ood_whitemice"] = _strip_per_frame(
            evaluate_comprehensive_pose(
                tvm["ood_whitemice_ds"],
                _predict_samples_fastpose(
                    pred_i8, tvm["ood_whitemice_all"], pan_schema
                ),
                eval_keypoints=WHITE_MICE_KPS,
                symmetry_pairs=(
                    ("left_ear", "right_ear"),
                    ("left_midside", "right_midside"),
                ),
                bbox_areas_by_frame=tvm["ood_whitemice_areas"],
            )
        )
        ev["int8_ood_mars"] = _strip_per_frame(
            evaluate_comprehensive_pose(
                mars_gt_ds,
                _predict_samples_fastpose(pred_i8, mars_samples, pan_schema),
                eval_keypoints=MARS_KPS,
                symmetry_pairs=MARS_SYMS,
                mars_frame_meta=mars_meta,
                mars_visual_implant_gt=mars_implant,
            )
        )
        save_json_clean(c_json, ev)
        return ckpt, i8_onnx, ev

    ss_results: Dict[str, Dict[str, Any]] = {}
    _, _, ss_results["v23_r18_nogm"] = _run_ss(
        "pan_v23_r18_nogm",
        train_list=tvm["panoptic_train"],
        backbone="resnet18",
        epochs=10,
        grad_mask=False,
        v3=False,
        pol_inv=False,
    )
    _, _, ss_results["v23_r18_gm"] = _run_ss(
        "pan_v23_r18_gm",
        train_list=tvm["panoptic_train"],
        backbone="resnet18",
        epochs=10,
        grad_mask=True,
        v3=False,
        pol_inv=False,
    )
    _, _, ss_results["v3_r18_nodist"] = _run_ss(
        "pan_v3_r18_nodist",
        train_list=tvm["panoptic_train"],
        backbone="resnet18",
        epochs=12,
        grad_mask=True,
        v3=True,
        pol_inv=True,
    )
    r18_dist_pt, r18_dist_i8, ss_results["v3_r18_dist"] = _run_ss(
        "pan_v3_r18_dist",
        train_list=distilled_train,
        backbone="resnet18",
        epochs=12,
        grad_mask=True,
        v3=True,
        pol_inv=True,
    )
    h18s_dist_pt, h18s_dist_i8, ss_results["v3_h18s_dist"] = _run_ss(
        "pan_v3_h18s_dist",
        train_list=distilled_train,
        backbone="hrnet_w18_small_v2",
        epochs=12,
        grad_mask=True,
        v3=True,
        pol_inv=True,
    )
    _, _, ss_results["v3_shuffle_dist"] = _run_ss(
        "pan_v3_shuffle_dist",
        train_list=distilled_train,
        backbone="shufflenet_v2",
        epochs=12,
        grad_mask=True,
        v3=True,
        pol_inv=True,
    )

    # 4. Detector-Free Pure-CPU INT8 Cascades (Zero GT Boxes, Zero GPU!)
    casc_results: Dict[str, Dict[str, Any]] = {}
    for cname, det_i8, ref_i8 in [
        ("v3_h18s_to_h18s_int8", h18s_dist_i8, h18s_td_i8),
        ("v3_h18s_to_w32_int8", h18s_dist_i8, w32_pol_i8),
    ]:
        c_json = stage_dir / f"cascade_{cname}.json"
        if c_json.is_file():
            casc_results[cname] = json.loads(c_json.read_text(encoding="utf-8"))
        else:
            print(f"  [Panoptic Cascade] Evaluating {cname} ...", flush=True)
            det_p = FastPosePredictor(
                det_i8, backend="onnx", device="cpu", ort_provider="cpu"
            )
            ref_p = TopDownPosePredictor(
                ref_i8,
                backend="onnx",
                device="cpu",
                ort_provider="cpu",
                flip_tta=False,
                use_dark=True,
            )
            casc = CascadePosePredictor(det_p, ref_p)
            ev_c = _eval_panoptic_on_all_domains(
                casc,
                is_topdown=False,
                tvm=tvm,
                tri=tri,
                mars_samples=mars_samples,
                mars_gt_ds=mars_gt_ds,
                mars_meta=mars_meta,
                mars_implant=mars_implant,
                pan_schema=pan_schema,
            )
            ev_c["total_int8_mb"] = round(
                (det_i8.stat().st_size + ref_i8.stat().st_size) / (1024 * 1024), 3
            )
            save_json_clean(c_json, ev_c)
            casc_results[cname] = ev_c

    # Holm-Bonferroni family for cross-lab zero-shot OOD rescues!
    ood_comparisons: Dict[str, Dict[str, Any]] = {
        "td_w32_polinv_vs_std_whitemice": paired_cluster_comparison(
            ev_w32_pol["ood_whitemice"],
            ev_w32_std["ood_whitemice"],
            metric_key="per_frame_pck020",
        ),
        "td_w32_polinv_vs_std_mars": paired_cluster_comparison(
            ev_w32_pol["ood_mars"],
            ev_w32_std["ood_mars"],
            metric_key="per_frame_pck020",
        ),
        "ss_v3_nodist_vs_v23_whitemice": paired_cluster_comparison(
            ss_results["v3_r18_nodist"]["ood_whitemice"],
            ss_results["v23_r18_gm"]["ood_whitemice"],
            metric_key="per_frame_pck020",
        ),
        "ss_v3_nodist_vs_v23_mars": paired_cluster_comparison(
            ss_results["v3_r18_nodist"]["ood_mars"],
            ss_results["v23_r18_gm"]["ood_mars"],
            metric_key="per_frame_pck020",
        ),
        "ss_v3_h18s_vs_v23_whitemice": paired_cluster_comparison(
            ss_results["v3_h18s_dist"]["ood_whitemice"],
            ss_results["v23_r18_gm"]["ood_whitemice"],
            metric_key="per_frame_pck020",
        ),
        "ss_v3_h18s_vs_v23_mars": paired_cluster_comparison(
            ss_results["v3_h18s_dist"]["ood_mars"],
            ss_results["v23_r18_gm"]["ood_mars"],
            metric_key="per_frame_pck020",
        ),
        "ss_v3_h18s_vs_v23_openfield": paired_cluster_comparison(
            ss_results["v3_h18s_dist"]["ood_openfield"],
            ss_results["v23_r18_gm"]["ood_openfield"],
            metric_key="per_frame_pck020",
        ),
        "ss_gm_vs_nogm_trimouse": paired_cluster_comparison(
            ss_results["v23_r18_gm"]["ood_trimouse_direct"],
            ss_results["v23_r18_nogm"]["ood_trimouse_direct"],
            metric_key="per_frame_pck020",
        ),
    }
    apply_holm_family(ood_comparisons, p_key="p_wilcoxon")

    def _compact_domain_dict(d: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            k: (
                _strip_per_frame(v)
                if isinstance(v, Mapping) and "per_frame_err" in v
                else v
            )
            for k, v in d.items()
        }

    out = {
        "dedup_audit": tvm["dedup_audit"],
        "split_counts": {
            "panoptic_train": len(tvm["panoptic_train"]),
            "panoptic_internal_val": len(tvm["panoptic_internal_val"]),
            "panoptic_iid_test": len(tvm["panoptic_iid_test"]),
            "heldout_empty_neg": len(tvm["real_empty_neg_samples"]),
            "ood_openfield_test": len(tvm["ood_openfield_test"]),
            "ood_trimouse_all": len(tri["all_27"]),
            "ood_trimouse_lvo_test": len(tri["test_27"]),
            "ood_whitemice_all": len(tvm["ood_whitemice_all"]),
            "ood_mars_eval": len(mars_samples),
        },
        "distill_stats": distill_stats,
        "topdown": {
            "hrnet_w32_std": _compact_domain_dict(ev_w32_std),
            "hrnet_w32_polinv": _compact_domain_dict(ev_w32_pol),
            "hrnet18s_polinv": _compact_domain_dict(ev_h18s_td),
        },
        "single_stage": {k: _compact_domain_dict(v) for k, v in ss_results.items()},
        "cascades": {k: _compact_domain_dict(v) for k, v in casc_results.items()},
        "paired_holm_family": ood_comparisons,
        "checkpoints": {
            "pan_v3_r18_dist": str(r18_dist_pt),
            "pan_v3_h18s_dist": str(h18s_dist_pt),
            "td_hrnet_w32_polinv": str(w32_pol_pt),
            "td_hrnet18s_polinv": str(h18s_td_pt),
        },
    }
    save_json_clean(SUITE_DIR / "stage2_panoptic.json", out)
    return out


def run_stage3_fewshot_lvo(device: str) -> Dict[str, Any]:
    """Stage 3: 100% Zero-Val-Leakage Few-Shot Continual Adaptation & maDLC Tri-Mouse LVO (3 seeds)."""
    print(
        f"\n=== STAGE 3: Zero-Val-Leakage Few-Shot Continual Adaptation & LVO (device={device}) ==="
    )
    stage_dir = SUITE_DIR / "stage3_fewshot"
    stage_dir.mkdir(parents=True, exist_ok=True)
    s2_json = SUITE_DIR / "stage2_panoptic.json"
    assert s2_json.is_file(), "Stage 2 must run before Stage 3!"
    s2 = json.loads(s2_json.read_text(encoding="utf-8"))
    pan_ckpt = Path(s2["checkpoints"]["pan_v3_h18s_dist"])

    tvm = load_deduplicated_tvm5k_10lab_suite(TVM5K_ROOT, val_fraction=0.05, seed=42)
    tri = load_madlc_trimouse_lvo(MADLC_ROOT)
    mars_samples, mars_gt_ds, mars_meta = load_mars_eval_400(MARS_ROOT)
    mars_eval_ids = {int(s.frame_index) for s in mars_samples}
    mars_schema = make_mars_schema()
    pan_schema = tvm["schema"]
    core_idx = tvm["core_center_indices"]
    aug_pol = PoseAugmentConfig(polarity_invert_prob=0.15, bg_washout_prob=0.08)

    def _fs_cfg(
        *,
        seed: int,
        epochs: int = 20,
        input_size: Tuple[int, int] = (192, 256),
        init_weights: Optional[str] = None,
        memory_replay: bool = False,
        backbone: str = "hrnet_w18_small_v2",
        center_idx: Optional[Tuple[int, ...]] = core_idx,
    ) -> FastPoseTrainConfig:
        return FastPoseTrainConfig(
            variant="small",
            backbone=backbone,
            pretrained=True,
            mode="multi",
            input_size=input_size,
            kp_stride=4,
            use_sppf=False,
            epochs=epochs,
            batch_size=min(16, max(2, 8)),
            lr=1e-3 if init_weights else 2e-3,
            device=device,
            seed=seed,
            init_weights=init_weights,
            init_mode="finetune",
            memory_replay=memory_replay,
            replay_threshold=0.50,
            center_keypoint_indices=center_idx,
            kp_offset_max=1.55,
            predict_scale=True,
            fuse_hrnet_s32=(backbone == "hrnet_w18_small_v2"),
            subpixel_mode="dark",
            unbiased_gaussian=True,
            center_mode="anatomical_centroid",
            scale_normalized_loss=True,
            oks_weight=1.0,
            scale_weight=0.25,
            select_best_on_val=False,  # STRICTLY ZERO extra target val frames!
            augment=aug_pol,
        )

    results: Dict[str, Any] = {}

    # 3A. DLC-Openfield (N=10 exact labels, 0 extra val frames, 3 seeds) + forgetting audit
    of_runs: Dict[str, List[Dict[str, Any]]] = {
        "imagenet": [],
        "naive_ft": [],
        "replay": [],
    }
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        idx = rng.choice(len(tvm["ood_openfield_train"]), size=10, replace=False)
        tr_sub = [tvm["ood_openfield_train"][int(i)] for i in idx]
        for mode_k, init_w, rep in [
            ("imagenet", None, False),
            ("naive_ft", str(pan_ckpt), False),
            ("replay", str(pan_ckpt), True),
        ]:
            rdir = stage_dir / f"openfield_n10_{mode_k}_s{sd}"
            c_json = rdir / "eval_cache.json"
            if c_json.is_file():
                ev = json.loads(c_json.read_text(encoding="utf-8"))
            else:
                print(f"  [FS Openfield N=10] {mode_k} s={sd} ...", flush=True)
                train_fastpose(
                    None,
                    rdir,
                    config=_fs_cfg(
                        seed=sd, epochs=20, init_weights=init_w, memory_replay=rep
                    ),
                    pose_schema=pan_schema,
                    train_samples=tr_sub,
                    val_samples=[],
                )
                pred = FastPosePredictor(
                    rdir / "best.onnx", backend="onnx", device="cpu", ort_provider="cpu"
                )
                p_of = _predict_samples_fastpose(
                    pred, tvm["ood_openfield_test"], pan_schema
                )
                ev = evaluate_comprehensive_pose(
                    tvm["ood_openfield_test_ds"],
                    p_of,
                    eval_keypoints=OPENFIELD_KPS,
                    symmetry_pairs=(("left_ear", "right_ear"),),
                    bbox_areas_by_frame=tvm["ood_openfield_test_areas"],
                )
                unann_kps = [
                    k for k in TOPVIEW_MOUSE_27_KEYPOINTS if k not in OPENFIELD_KPS
                ]
                ev["drop23"] = round(
                    float(
                        compute_keypoint_drop_rate(
                            p_of, score_threshold=0.10, keypoints=unann_kps
                        )["mean_dropped_per_instance"]
                    ),
                    3,
                )
                p_iid = _predict_samples_fastpose(
                    pred, tvm["panoptic_iid_test"], pan_schema
                )
                ev_iid = evaluate_comprehensive_pose(
                    tvm["panoptic_iid_test_ds"],
                    p_iid,
                    eval_keypoints=TOPVIEW_MOUSE_27_KEYPOINTS,
                    symmetry_pairs=pan_schema.symmetry_pairs,
                    bbox_areas_by_frame=tvm["panoptic_iid_test_areas"],
                )
                ev["iid_10lab_bbox_map010"] = ev_iid["bbox_oks_map_010"]
                save_json_clean(c_json, ev)
            of_runs[mode_k].append(ev)
    results["openfield_n10_zero_val_leak"] = {
        k: {
            **summarize_multiseed(v),
            "drop23_mean": round(float(np.mean([e["drop23"] for e in v])), 3),
            "iid_10lab_map010_mean": round(
                float(np.mean([e["iid_10lab_bbox_map010"] for e in v])), 4
            ),
        }
        for k, v in of_runs.items()
    }

    # 3B. Official 8-Video maDLC Tri-Mouse STRICT Leave-Videos-Out (5 train videos -> 3 unseen test videos!)
    tri_runs: Dict[str, List[Dict[str, Any]]] = {
        "n5_imagenet": [],
        "n5_replay": [],
        "n15_imagenet": [],
        "n15_replay": [],
        "n53_v3_h18s": [],
        "n53_yolo11n_pose": [],
    }
    tri_eval_kw = dict(
        eval_keypoints=MADLC_TRIMOUSE_KPS,
        symmetry_pairs=MADLC_TRIMOUSE_SYMS,
        bbox_areas_by_frame=tri["areas_by_frame"],
        cluster_by_frame=tri["video_by_frame"],
    )
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        perm = rng.permutation(len(tri["train_27"]))
        for n_b, tag_img, tag_rep in [
            (5, "n5_imagenet", "n5_replay"),
            (15, "n15_imagenet", "n15_replay"),
        ]:
            tr_sub = [tri["train_27"][int(i)] for i in perm[:n_b]]
            for mode_k, init_w, rep in [
                (tag_img, None, False),
                (tag_rep, str(pan_ckpt), True),
            ]:
                print(f"  [LVO TriMouse {mode_k}] s={sd} ...", flush=True)
                ev = _run_fastpose_train_eval(
                    run_dir=stage_dir / f"trimouse_lvo_{mode_k}_s{sd}",
                    train_samples=tr_sub,
                    val_samples=[],
                    eval_samples=tri["test_27"],
                    eval_gt_ds=tri["test_27_ds"],
                    schema=pan_schema,
                    train_cfg=_fs_cfg(
                        seed=sd, epochs=25, init_weights=init_w, memory_replay=rep
                    ),
                    eval_kwargs=tri_eval_kw,
                )
                tri_runs[mode_k].append(ev)

        # Full 5-video LVO (N=53 frames, 159 mice -> 3 unseen videos = 59 frames, 177 mice): FastPose v3 vs YOLO11n-Pose!
        print(f"  [LVO TriMouse N=53] v3_h18s vs yolo11n_pose s={sd} ...", flush=True)
        tri_runs["n53_v3_h18s"].append(
            _run_fastpose_train_eval(
                run_dir=stage_dir / f"trimouse_lvo_n53_v3_h18s_s{sd}",
                train_samples=tri["train_27"],
                val_samples=[],
                eval_samples=tri["test_27"],
                eval_gt_ds=tri["test_27_ds"],
                schema=pan_schema,
                train_cfg=_fs_cfg(
                    seed=sd, epochs=25, init_weights=str(pan_ckpt), memory_replay=True
                ),
                eval_kwargs=tri_eval_kw,
            )
        )
        tri_runs["n53_yolo11n_pose"].append(
            _train_and_eval_yolo11n_pose(
                tri["train_12"],
                tri["test_12"],
                tri["test_12_ds"],
                schema=tri["schema_12"],
                run_dir=stage_dir / f"trimouse_lvo_n53_yolo11n_s{sd}",
                imgsz=320,
                epochs=40,
                seed=sd,
                device=device,
                eval_kwargs=tri_eval_kw,
            )
        )
    results["trimouse_lvo_zero_val_leak"] = {
        k: summarize_multiseed(v) for k, v in tri_runs.items()
    }

    # 3C. Golden Lab WhiteMice (2 identical WHITE mice/frame, N=10 exact labels, 3 seeds)
    wm_all = tvm["ood_whitemice_all"]
    wm_test = wm_all[-60:]
    wm_pool = wm_all[:-60]
    from scripts.fastpose_v3_data import _samples_to_pose_dataset

    wm_test_ds = _samples_to_pose_dataset(
        wm_test, pan_schema, source_format="whitemice_test60"
    )
    wm_eval_kw = dict(
        eval_keypoints=WHITE_MICE_KPS,
        symmetry_pairs=(("left_ear", "right_ear"), ("left_midside", "right_midside")),
        bbox_areas_by_frame=tvm["ood_whitemice_areas"],
    )
    wm_runs: Dict[str, List[Dict[str, Any]]] = {"imagenet": [], "replay": []}
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        idx = rng.choice(len(wm_pool), size=10, replace=False)
        tr_sub = [wm_pool[int(i)] for i in idx]
        for mode_k, init_w, rep in [
            ("imagenet", None, False),
            ("replay", str(pan_ckpt), True),
        ]:
            print(f"  [FS WhiteMice N=10] {mode_k} s={sd} ...", flush=True)
            ev = _run_fastpose_train_eval(
                run_dir=stage_dir / f"whitemice_n10_{mode_k}_s{sd}",
                train_samples=tr_sub,
                val_samples=[],
                eval_samples=wm_test,
                eval_gt_ds=wm_test_ds,
                schema=pan_schema,
                train_cfg=_fs_cfg(
                    seed=sd, epochs=25, init_weights=init_w, memory_replay=rep
                ),
                eval_kwargs=wm_eval_kw,
            )
            wm_runs[mode_k].append(ev)
    results["whitemice_n10_zero_val_leak"] = {
        k: summarize_multiseed(v) for k, v in wm_runs.items()
    }

    # 3D. External Caltech MARS (N=10 & N=50 exact labels, ZERO extra 48 val frames, 3 seeds!)
    mars_runs: Dict[str, List[Dict[str, Any]]] = {
        "n10_imagenet": [],
        "n10_sliced": [],
        "n10_replay": [],
        "n50_imagenet": [],
        "n50_replay": [],
    }
    mars_eval_kw = dict(
        eval_keypoints=MARS_KPS,
        symmetry_pairs=MARS_SYMS,
        mars_frame_meta=mars_meta,
    )
    for sd in SEEDS:
        pool50 = sample_leakfree_mars_pool(
            MARS_ROOT, n_total=50, eval_indices=mars_eval_ids, guard_band=15, seed=sd
        )
        pool10 = pool50[:10]
        pool10_27, _ = project_samples_to_vocabulary(
            pool10, mars_schema.keypoints, pan_schema.keypoints
        )
        pool50_27, _ = project_samples_to_vocabulary(
            pool50, mars_schema.keypoints, pan_schema.keypoints
        )

        for tag, tr_s, sc, init_w, rep, c_idx in [
            ("n10_imagenet", pool10, mars_schema, None, False, None),
            ("n10_sliced", pool10, mars_schema, str(pan_ckpt), False, None),
            ("n10_replay", pool10_27, pan_schema, str(pan_ckpt), True, core_idx),
            ("n50_imagenet", pool50, mars_schema, None, False, None),
            ("n50_replay", pool50_27, pan_schema, str(pan_ckpt), True, core_idx),
        ]:
            print(f"  [FS MARS {tag}] s={sd} ...", flush=True)
            ev = _run_fastpose_train_eval(
                run_dir=stage_dir / f"mars_{tag}_s{sd}",
                train_samples=tr_s,
                val_samples=[],
                eval_samples=mars_samples,
                eval_gt_ds=mars_gt_ds,
                schema=sc,
                train_cfg=_fs_cfg(
                    seed=sd,
                    epochs=25,
                    input_size=(192, 320),
                    init_weights=init_w,
                    memory_replay=rep,
                    center_idx=c_idx,
                ),
                eval_kwargs=mars_eval_kw,
            )
            mars_runs[tag].append(ev)
    results["mars_fewshot_zero_val_leak"] = {
        k: summarize_multiseed(v) for k, v in mars_runs.items()
    }

    # Holm-Bonferroni family across all 4 unseen labs (seed=42 paired)
    fs_comparisons: Dict[str, Dict[str, Any]] = {
        "openfield_n10_replay_vs_imagenet": paired_cluster_comparison(
            of_runs["replay"][0], of_runs["imagenet"][0], metric_key="per_frame_pck020"
        ),
        "trimouse_n5_replay_vs_imagenet": paired_cluster_comparison(
            tri_runs["n5_replay"][0],
            tri_runs["n5_imagenet"][0],
            metric_key="per_frame_pck020",
        ),
        "trimouse_n15_replay_vs_imagenet": paired_cluster_comparison(
            tri_runs["n15_replay"][0],
            tri_runs["n15_imagenet"][0],
            metric_key="per_frame_pck020",
        ),
        "trimouse_n53_v3_vs_yolo11n": paired_cluster_comparison(
            tri_runs["n53_v3_h18s"][0],
            tri_runs["n53_yolo11n_pose"][0],
            metric_key="per_frame_pck020",
        ),
        "whitemice_n10_replay_vs_imagenet": paired_cluster_comparison(
            wm_runs["replay"][0], wm_runs["imagenet"][0], metric_key="per_frame_pck020"
        ),
        "mars_n10_replay_vs_imagenet": paired_cluster_comparison(
            mars_runs["n10_replay"][0],
            mars_runs["n10_imagenet"][0],
            metric_key="per_frame_pck020",
        ),
        "mars_n50_replay_vs_imagenet": paired_cluster_comparison(
            mars_runs["n50_replay"][0],
            mars_runs["n50_imagenet"][0],
            metric_key="per_frame_pck020",
        ),
    }
    apply_holm_family(fs_comparisons, p_key="p_wilcoxon")
    results["paired_holm_family"] = fs_comparisons

    save_json_clean(SUITE_DIR / "stage3_fewshot.json", results)
    return results


def main() -> None:
    global SEEDS
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("stage1", "stage2", "stage3", "all"),
        default="all",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--seeds",
        default="42,43,44",
        help="Comma-separated random seeds (default: 42,43,44).",
    )
    parser.add_argument(
        "--pilot-n200-only",
        action="store_true",
        help="Run Stage 1 N=200 only (cached for subsequent full run).",
    )
    args = parser.parse_args()
    SEEDS = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    dev = args.device
    if dev == "auto":
        dev = (
            "mps"
            if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    print(
        f"FastPose v3 Publication Suite (Stages 1-3) running on device={dev}, seeds={SEEDS}",
        flush=True,
    )

    if args.stage in ("stage1", "all"):
        run_stage1_mars(dev, pilot_n200_only=bool(args.pilot_n200_only))
    if args.stage in ("stage2", "all"):
        run_stage2_panoptic(dev)
    if args.stage in ("stage3", "all"):
        run_stage3_fewshot_lvo(dev)


if __name__ == "__main__":
    main()
