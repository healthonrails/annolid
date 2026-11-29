"""Head-to-head pose estimation benchmark suite: Annolid FastPose vs SLEAP UNet baselines.

Generates realistic single-animal and multi-animal synthetic lab datasets
(including curved postures, social interactions, and negative background frames),
trains all models on identical splits/budgets, evaluates with Annolid's canonical
``evaluate_pose_predictions`` (RMSE, MAE, p50/p90/p95, PCK, OKS mAP, L/R swaps,
negative-frame FP rate), and measures PyTorch + fused ONNX Runtime FPS.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import importlib.util
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annolid.annotation.pose_interop.model import PoseDataset, PoseFrame
from annolid.pose.baselines import (
    train_and_eval_sleap_single,
    train_and_eval_sleap_topdown,
)
from annolid.pose.dataset import (
    PoseSample,
    load_pose_samples,
    load_video_pose_samples,
    recommend_input_size,
    split_pose_samples,
    split_pose_samples_temporal,
)
from annolid.pose.predictor import FastPosePredictor
from annolid.pose.synthetic import (
    SyntheticPoseDatasetSpec,
    generate_synthetic_pose_dataset,
)
from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose
from annolid.postprocessing.pose_evaluation import evaluate_pose_predictions
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "PoseBenchmarkEntry",
    "PoseBenchmarkReport",
    "RealVideoBenchmarkSpec",
    "run_pose_benchmark",
    "run_real_video_benchmark",
    "format_benchmark_markdown",
    "write_benchmark_report",
]


@dataclass(frozen=True)
class PoseBenchmarkEntry:
    """Measured accuracy, speed, and model-size metrics for one benchmarked model."""

    scenario: str
    model_name: str
    backend: str
    num_parameters: int
    model_size_mb: float
    train_seconds: float
    ms_per_frame_b1: float
    fps_b1: float
    ms_per_frame_b8: float
    fps_b8: float
    rmse_px: Optional[float]
    mae_px: Optional[float]
    p50_px: Optional[float]
    p90_px: Optional[float]
    pck_4px: Optional[float]
    pck_8px: Optional[float]
    oks_map: float
    oks_ap50: float
    keypoint_f1: float
    swap_rate: Optional[float]
    neg_fp_rate: Optional[float]
    per_keypoint_rmse: Tuple[Tuple[str, float], ...] = ()
    p95_px: Optional[float] = None
    instance_recall: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        def _r(v: Optional[float], n: int = 4) -> Optional[float]:
            return None if v is None else round(float(v), n)

        d = {
            "scenario": self.scenario,
            "model_name": self.model_name,
            "backend": self.backend,
            "num_parameters": int(self.num_parameters),
            "model_size_mb": round(float(self.model_size_mb), 3),
            "train_seconds": round(float(self.train_seconds), 2),
            "ms_per_frame_b1": round(float(self.ms_per_frame_b1), 2),
            "fps_b1": round(float(self.fps_b1), 2),
            "ms_per_frame_b8": round(float(self.ms_per_frame_b8), 2),
            "fps_b8": round(float(self.fps_b8), 2),
            "rmse_px": _r(self.rmse_px, 3),
            "mae_px": _r(self.mae_px, 3),
            "p50_px": _r(self.p50_px, 3),
            "p90_px": _r(self.p90_px, 3),
            "p95_px": _r(self.p95_px, 3),
            "pck_4px": _r(self.pck_4px, 4),
            "pck_8px": _r(self.pck_8px, 4),
            "oks_map": round(float(self.oks_map), 4),
            "oks_ap50": round(float(self.oks_ap50), 4),
            "keypoint_f1": round(float(self.keypoint_f1), 4),
            "instance_recall": _r(self.instance_recall, 4),
            "swap_rate": _r(self.swap_rate, 4),
            "neg_fp_rate": _r(self.neg_fp_rate, 4),
        }
        if self.per_keypoint_rmse:
            d["per_keypoint_rmse"] = {
                k: round(float(v), 3) for k, v in self.per_keypoint_rmse
            }
        return d


@dataclass(frozen=True)
class RealVideoBenchmarkSpec:
    """One real video dataset specification for temporal-split pose benchmarking."""

    name: str
    video_path: str
    annotation_source: Optional[str] = None
    tracking_csv: Optional[str] = None
    input_size: Optional[Tuple[int, int]] = None  # None = auto aspect-preserving
    target_long_side: int = 256
    max_samples: int = 480
    min_frame_index: Optional[int] = None
    max_frame_index: Optional[int] = None
    val_fraction: float = 0.25
    gap_fraction: float = 0.05


@dataclass(frozen=True)
class PoseBenchmarkReport:
    """Complete multi-scenario benchmark comparison report."""

    output_dir: str
    device: str
    entries: Tuple[PoseBenchmarkEntry, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "device": self.device,
            "entries": [e.to_dict() for e in self.entries],
        }


def _subset_gt_dataset(
    full_gt: PoseDataset, val_samples: Sequence[PoseSample]
) -> PoseDataset:
    val_ids = {int(s.frame_index) for s in val_samples}
    frames: List[PoseFrame] = [
        f for f in full_gt.frames if int(f.frame_index) in val_ids
    ]
    return PoseDataset(
        frames=frames,
        keypoints=list(full_gt.keypoints),
        edges=list(full_gt.edges),
        symmetry_pairs=list(full_gt.symmetry_pairs),
        instances=list(full_gt.instances),
        multi_animal=full_gt.multi_animal,
        source_format=full_gt.source_format,
    )


def _negative_fp_rate(
    pred_ds: PoseDataset, val_samples: Sequence[PoseSample]
) -> Optional[float]:
    neg_ids = {int(s.frame_index) for s in val_samples if s.is_negative}
    if not neg_ids:
        return None
    pred_by_f = {int(f.frame_index): f for f in pred_ds.frames}
    fp = 0
    for f_idx in neg_ids:
        fr = pred_by_f.get(f_idx)
        if fr is not None and len(fr.instances) > 0:
            fp += 1
    return float(fp) / float(len(neg_ids))


def _entry_from_eval(
    *,
    scenario: str,
    model_name: str,
    backend: str,
    num_parameters: int,
    model_size_mb: float,
    train_seconds: float,
    ms_b1: float,
    fps_b1: float,
    ms_b8: float,
    fps_b8: float,
    gt_val: PoseDataset,
    pred_ds: PoseDataset,
    val_samples: Sequence[PoseSample],
    schema,
) -> PoseBenchmarkEntry:
    ev = evaluate_pose_predictions(
        gt_val,
        pred_ds,
        pose_schema=schema,
        pcutoff=0.2,
        pck_thresholds_px=(2.0, 4.0, 8.0),
    )
    neg_fp = _negative_fp_rate(pred_ds, val_samples)
    per_kp_rmse = tuple(
        (str(m.keypoint), float(m.rmse_px))
        for m in ev.per_keypoint
        if m.rmse_px is not None
    )
    inst_recall = (
        float(ev.matched_instances_total) / float(ev.gt_instances_total)
        if int(ev.gt_instances_total) > 0
        else None
    )
    return PoseBenchmarkEntry(
        scenario=scenario,
        model_name=model_name,
        backend=backend,
        num_parameters=int(num_parameters),
        model_size_mb=float(model_size_mb),
        train_seconds=float(train_seconds),
        ms_per_frame_b1=float(ms_b1),
        fps_b1=float(fps_b1),
        ms_per_frame_b8=float(ms_b8),
        fps_b8=float(fps_b8),
        rmse_px=ev.rmse_px,
        mae_px=ev.mae_px,
        p50_px=ev.p50_px,
        p90_px=ev.p90_px,
        pck_4px=ev.pck_px.get("4", ev.pck_px.get("4px")),
        pck_8px=ev.pck_px.get("8", ev.pck_px.get("8px")),
        oks_map=ev.oks_map,
        oks_ap50=ev.oks_ap50,
        keypoint_f1=ev.keypoint_f1,
        swap_rate=ev.swap_rate,
        neg_fp_rate=neg_fp,
        per_keypoint_rmse=per_kp_rmse,
        p95_px=ev.p95_px,
        instance_recall=inst_recall,
    )


def run_pose_benchmark(
    output_dir: str | Path,
    *,
    preset: str = "all",  # "single_mouse" | "multi_mouse" | "all"
    num_frames: int = 160,
    image_size: Tuple[int, int] = (256, 256),
    epochs: int = 25,
    batch_size: int = 16,
    variants: Sequence[str] = ("nano", "small"),
    sleap_base_filters: int = 24,
    device: str = "cpu",
    seed: int = 42,
    verbose: bool = False,
) -> PoseBenchmarkReport:
    """Run an end-to-end generated-dataset benchmark comparing FastPose vs SLEAP UNet."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    preset_norm = str(preset or "all").strip().lower()
    if preset_norm == "single_mouse":
        scenarios = [("single_mouse", 1, 1)]
    elif preset_norm == "multi_mouse":
        scenarios = [("multi_mouse", 2, 3)]
    else:
        scenarios = [("single_mouse", 1, 1), ("multi_mouse", 2, 3)]

    entries: List[PoseBenchmarkEntry] = []

    for sc_idx, (sc_name, min_a, max_a) in enumerate(scenarios):
        sc_dir = out_dir / sc_name
        ds_dir = sc_dir / "dataset"
        artifact = generate_synthetic_pose_dataset(
            ds_dir,
            SyntheticPoseDatasetSpec(
                num_frames=int(num_frames),
                image_size=image_size,
                min_animals=min_a,
                max_animals=max_a,
                negative_fraction=0.08,
                allow_close_interaction=True,
                seed=int(seed) + sc_idx * 100,
                dataset_name=sc_name,
            ),
        )
        all_samples, schema = load_pose_samples(
            ds_dir, pose_schema=artifact.schema, include_negative_frames=True
        )
        train_samples, val_samples = split_pose_samples(
            all_samples, val_fraction=0.25, seed=int(seed)
        )
        gt_val = _subset_gt_dataset(artifact.dataset, val_samples)

        # 1. SLEAP UNet Baseline
        if verbose:
            print(
                f"[{sc_name}] Training SLEAP baseline ({len(train_samples)} train / "
                f"{len(val_samples)} val, {epochs} epochs, f={sleap_base_filters})...",
                flush=True,
            )
        if max_a == 1:
            sl = train_and_eval_sleap_single(
                train_samples,
                val_samples,
                schema,
                input_size=image_size,
                epochs=int(epochs),
                batch_size=int(batch_size),
                base_filters=int(sleap_base_filters),
                device_name=device,
                seed=int(seed),
            )
        else:
            sl = train_and_eval_sleap_topdown(
                train_samples,
                val_samples,
                schema,
                input_size=image_size,
                epochs=int(epochs),
                batch_size=int(batch_size),
                base_filters=int(sleap_base_filters),
                device_name=device,
                seed=int(seed),
            )
        sl_entry = _entry_from_eval(
            scenario=sc_name,
            model_name=sl["name"],
            backend="pytorch",
            num_parameters=sl["num_parameters"],
            model_size_mb=sl["model_size_mb"],
            train_seconds=sl["train_seconds"],
            ms_b1=sl["ms_per_frame_b1"],
            fps_b1=sl["fps_b1"],
            ms_b8=sl["ms_per_frame_b8"],
            fps_b8=sl["fps_b8"],
            gt_val=gt_val,
            pred_ds=sl["pred_dataset"],
            val_samples=val_samples,
            schema=schema,
        )
        entries.append(sl_entry)
        if verbose:
            print(
                f"  -> {sl_entry.model_name}: train={sl_entry.train_seconds:.1f}s, "
                f"FPS(b1/b8)={sl_entry.fps_b1:.1f}/{sl_entry.fps_b8:.1f}, "
                f"RMSE={sl_entry.rmse_px}, OKS mAP={sl_entry.oks_map:.3f}",
                flush=True,
            )

        # 2. Annolid FastPose variants (PyTorch fused + ONNX Runtime fused)
        mode = "single" if max_a == 1 else "multi"
        for var in variants:
            if verbose:
                print(
                    f"[{sc_name}] Training Annolid FastPose-{var} ({mode}, {epochs} epochs)...",
                    flush=True,
                )
            var_dir = sc_dir / f"fastpose_{var}"
            res = train_fastpose(
                None,
                var_dir,
                config=FastPoseTrainConfig(
                    variant=str(var),
                    mode=mode,
                    input_size=image_size,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    device=device,
                    seed=int(seed),
                    export_onnx=True,
                ),
                pose_schema=schema,
                train_samples=train_samples,
                val_samples=val_samples,
            )
            pt_size_mb = float(res.num_parameters * 4) / (1024.0 * 1024.0)

            pred_pt = FastPosePredictor(
                res.best_checkpoint, backend="torch", device=device
            )
            ds_pt_b1, t_pt_b1 = pred_pt.predict_samples(val_samples, batch_size=1)
            _ds_pt_b8, t_pt_b8 = pred_pt.predict_samples(val_samples, batch_size=8)
            pt_entry = _entry_from_eval(
                scenario=sc_name,
                model_name=f"Annolid FastPose-{var}",
                backend="pytorch-fused",
                num_parameters=res.num_parameters,
                model_size_mb=pt_size_mb,
                train_seconds=res.train_seconds,
                ms_b1=t_pt_b1["ms_per_frame"],
                fps_b1=t_pt_b1["fps"],
                ms_b8=t_pt_b8["ms_per_frame"],
                fps_b8=t_pt_b8["fps"],
                gt_val=gt_val,
                pred_ds=ds_pt_b1,
                val_samples=val_samples,
                schema=schema,
            )
            entries.append(pt_entry)
            if verbose:
                print(
                    f"  -> FastPose-{var} (pt): train={pt_entry.train_seconds:.1f}s, "
                    f"FPS(b1/b8)={pt_entry.fps_b1:.1f}/{pt_entry.fps_b8:.1f}, "
                    f"RMSE={pt_entry.rmse_px}, OKS mAP={pt_entry.oks_map:.3f}",
                    flush=True,
                )

            if (
                res.onnx_path is not None
                and res.onnx_path.is_file()
                and importlib.util.find_spec("onnxruntime") is not None
            ):
                onnx_size_mb = float(res.onnx_path.stat().st_size) / (1024.0 * 1024.0)
                pred_ort = FastPosePredictor(
                    res.onnx_path, backend="onnx", device=device
                )
                ds_ort_b1, t_ort_b1 = pred_ort.predict_samples(
                    val_samples, batch_size=1
                )
                _ds_ort_b8, t_ort_b8 = pred_ort.predict_samples(
                    val_samples, batch_size=8
                )
                ort_entry = _entry_from_eval(
                    scenario=sc_name,
                    model_name=f"Annolid FastPose-{var}",
                    backend="onnxruntime",
                    num_parameters=res.num_parameters,
                    model_size_mb=onnx_size_mb,
                    train_seconds=res.train_seconds,
                    ms_b1=t_ort_b1["ms_per_frame"],
                    fps_b1=t_ort_b1["fps"],
                    ms_b8=t_ort_b8["ms_per_frame"],
                    fps_b8=t_ort_b8["fps"],
                    gt_val=gt_val,
                    pred_ds=ds_ort_b1,
                    val_samples=val_samples,
                    schema=schema,
                )
                entries.append(ort_entry)
                if verbose:
                    print(
                        f"  -> FastPose-{var} (ort): FPS(b1/b8)={ort_entry.fps_b1:.1f}/{ort_entry.fps_b8:.1f}, "
                        f"RMSE={ort_entry.rmse_px}, OKS mAP={ort_entry.oks_map:.3f}",
                        flush=True,
                    )

    report = PoseBenchmarkReport(
        output_dir=str(out_dir),
        device=str(device),
        entries=tuple(entries),
    )
    write_benchmark_report(report, out_dir)
    return report


def _fmt_px(val: Optional[float]) -> str:
    return "n/a" if val is None else f"{val:.2f}px"


def run_real_video_benchmark(
    specs: Sequence[RealVideoBenchmarkSpec],
    output_dir: str | Path,
    *,
    epochs: int = 35,
    batch_size: int = 16,
    variants: Sequence[str] = ("nano", "small"),
    fastpose_models: Optional[Sequence[Tuple[str, str, str, bool]]] = None,
    sleap_base_filters: int = 24,
    include_sleap: bool = True,
    benchmark_coreml: bool = True,
    device: str = "auto",
    seed: int = 42,
    verbose: bool = True,
) -> PoseBenchmarkReport:
    """Benchmark FastPose vs SLEAP-UNet on real annotated videos with strict temporal splits."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[PoseBenchmarkEntry] = []

    has_coreml = False
    if benchmark_coreml:
        try:
            import onnxruntime as ort

            has_coreml = "CoreMLExecutionProvider" in set(ort.get_available_providers())
        except Exception:
            has_coreml = False

    for spec in specs:
        sc_dir = out_dir / spec.name
        samples, schema, gt_full = load_video_pose_samples(
            spec.video_path,
            spec.annotation_source,
            tracking_csv=spec.tracking_csv,
            max_samples=int(spec.max_samples),
            min_frame_index=spec.min_frame_index,
            max_frame_index=spec.max_frame_index,
        )
        train_samples, val_samples = split_pose_samples_temporal(
            samples,
            val_fraction=float(spec.val_fraction),
            gap_fraction=float(spec.gap_fraction),
        )
        gt_val = _subset_gt_dataset(gt_full, val_samples)

        img_h, img_w = (
            (int(samples[0].image_rgb.shape[0]), int(samples[0].image_rgb.shape[1]))
            if samples and samples[0].image_rgb is not None
            else (256, 256)
        )
        in_hw = spec.input_size or recommend_input_size(
            (img_h, img_w), target_long_side=int(spec.target_long_side)
        )
        max_inst = max((int(s.keypoints_xyv.shape[0]) for s in samples), default=1)
        mode = "multi" if max_inst > 1 else "single"

        if verbose:
            tr_range = (
                f"{train_samples[0].frame_index}..{train_samples[-1].frame_index}"
                if train_samples
                else "none"
            )
            va_range = (
                f"{val_samples[0].frame_index}..{val_samples[-1].frame_index}"
                if val_samples
                else "none"
            )
            print(
                f"\n=== [{spec.name}] {img_w}x{img_h} -> input {in_hw[0]}x{in_hw[1]} "
                f"| mode={mode} | kps={len(schema.keypoints)} "
                f"| train={len(train_samples)} ({tr_range}) | val={len(val_samples)} ({va_range}) ===",
                flush=True,
            )

        if include_sleap:
            if verbose:
                print(
                    f"[{spec.name}] Training SLEAP baseline (f={sleap_base_filters}, {epochs} epochs) on {device}...",
                    flush=True,
                )
            if mode == "single":
                sl = train_and_eval_sleap_single(
                    train_samples,
                    val_samples,
                    schema,
                    input_size=in_hw,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    base_filters=int(sleap_base_filters),
                    device_name=device,
                    seed=int(seed),
                )
            else:
                sl = train_and_eval_sleap_topdown(
                    train_samples,
                    val_samples,
                    schema,
                    input_size=in_hw,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    base_filters=int(sleap_base_filters),
                    device_name=device,
                    seed=int(seed),
                )
            sl_entry = _entry_from_eval(
                scenario=spec.name,
                model_name=sl["name"],
                backend=f"pytorch-{device}",
                num_parameters=sl["num_parameters"],
                model_size_mb=sl["model_size_mb"],
                train_seconds=sl["train_seconds"],
                ms_b1=sl["ms_per_frame_b1"],
                fps_b1=sl["fps_b1"],
                ms_b8=sl["ms_per_frame_b8"],
                fps_b8=sl["fps_b8"],
                gt_val=gt_val,
                pred_ds=sl["pred_dataset"],
                val_samples=val_samples,
                schema=schema,
            )
            entries.append(sl_entry)
            if verbose:
                print(
                    f"  -> {sl_entry.model_name}: train={sl_entry.train_seconds:.1f}s, "
                    f"FPS(b1/b8)={sl_entry.fps_b1:.1f}/{sl_entry.fps_b8:.1f}, "
                    f"RMSE={_fmt_px(sl_entry.rmse_px)}, p50={_fmt_px(sl_entry.p50_px)}, "
                    f"p90={_fmt_px(sl_entry.p90_px)}, PCK@4/8={(sl_entry.pck_4px or 0) * 100:.1f}%/{(sl_entry.pck_8px or 0) * 100:.1f}%, "
                    f"OKS mAP={sl_entry.oks_map:.3f}, AP50={sl_entry.oks_ap50:.3f}, swap={sl_entry.swap_rate}",
                    flush=True,
                )

        model_list = (
            list(fastpose_models)
            if fastpose_models is not None
            else [(f"Annolid FastPose-{v}", str(v), "repres", False) for v in variants]
        )
        for label, var, bb, pretr in model_list:
            slug = f"fastpose_{var}_{bb}{'_pt' if pretr else ''}".replace(
                "-", "_"
            ).lower()
            if verbose:
                print(
                    f"[{spec.name}] Training {label} ({mode}, bb={bb}, pretr={pretr}, {epochs} epochs) on {device}...",
                    flush=True,
                )
            var_dir = sc_dir / slug
            res = train_fastpose(
                None,
                var_dir,
                config=FastPoseTrainConfig(
                    variant=str(var),
                    backbone=str(bb),
                    pretrained=bool(pretr),
                    mode=mode,
                    input_size=in_hw,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    device=device,
                    seed=int(seed),
                    export_onnx=True,
                ),
                pose_schema=schema,
                train_samples=train_samples,
                val_samples=val_samples,
            )
            pt_size_mb = float(res.num_parameters * 4) / (1024.0 * 1024.0)

            pred_pt = FastPosePredictor(
                res.best_checkpoint, backend="torch", device=device
            )
            ds_pt_b1, t_pt_b1 = pred_pt.predict_samples(val_samples, batch_size=1)
            _ds_pt_b8, t_pt_b8 = pred_pt.predict_samples(val_samples, batch_size=8)
            pt_entry = _entry_from_eval(
                scenario=spec.name,
                model_name=label,
                backend=f"pytorch-fused-{device}",
                num_parameters=res.num_parameters,
                model_size_mb=pt_size_mb,
                train_seconds=res.train_seconds,
                ms_b1=t_pt_b1["ms_per_frame"],
                fps_b1=t_pt_b1["fps"],
                ms_b8=t_pt_b8["ms_per_frame"],
                fps_b8=t_pt_b8["fps"],
                gt_val=gt_val,
                pred_ds=ds_pt_b1,
                val_samples=val_samples,
                schema=schema,
            )
            entries.append(pt_entry)
            if verbose:
                kp_str = ", ".join(
                    f"{k}:{v:.1f}" for k, v in pt_entry.per_keypoint_rmse
                )
                print(
                    f"  -> {label} ({pt_entry.backend}): train={pt_entry.train_seconds:.1f}s, "
                    f"FPS(b1/b8)={pt_entry.fps_b1:.1f}/{pt_entry.fps_b8:.1f}, "
                    f"RMSE={_fmt_px(pt_entry.rmse_px)}, p50={_fmt_px(pt_entry.p50_px)}, "
                    f"p90={_fmt_px(pt_entry.p90_px)}, PCK@4/8={(pt_entry.pck_4px or 0) * 100:.1f}%/{(pt_entry.pck_8px or 0) * 100:.1f}%, "
                    f"OKS mAP={pt_entry.oks_map:.3f}, AP50={pt_entry.oks_ap50:.3f}, swap={pt_entry.swap_rate}",
                    flush=True,
                )
                if kp_str:
                    print(f"     per-kp RMSE (px): {kp_str}", flush=True)

            if (
                res.onnx_path is not None
                and res.onnx_path.is_file()
                and importlib.util.find_spec("onnxruntime") is not None
            ):
                onnx_size_mb = float(res.onnx_path.stat().st_size) / (1024.0 * 1024.0)
                for prov_name, prov_label in [("cpu", "onnxruntime-cpu")] + (
                    [("coreml", "onnxruntime-coreml")] if has_coreml else []
                ):
                    try:
                        pred_ort = FastPosePredictor(
                            res.onnx_path,
                            backend="onnx",
                            device=device if prov_name != "cpu" else "cpu",
                            ort_provider=prov_name,
                        )
                        ds_ort_b1, t_ort_b1 = pred_ort.predict_samples(
                            val_samples, batch_size=1
                        )
                        _ds_ort_b8, t_ort_b8 = pred_ort.predict_samples(
                            val_samples, batch_size=8
                        )
                    except Exception as exc:
                        if verbose:
                            print(
                                f"  -> {label} ({prov_label}): skipped ({exc})",
                                flush=True,
                            )
                        continue
                    ort_entry = _entry_from_eval(
                        scenario=spec.name,
                        model_name=label,
                        backend=prov_label,
                        num_parameters=res.num_parameters,
                        model_size_mb=onnx_size_mb,
                        train_seconds=res.train_seconds,
                        ms_b1=t_ort_b1["ms_per_frame"],
                        fps_b1=t_ort_b1["fps"],
                        ms_b8=t_ort_b8["ms_per_frame"],
                        fps_b8=t_ort_b8["fps"],
                        gt_val=gt_val,
                        pred_ds=ds_ort_b1,
                        val_samples=val_samples,
                        schema=schema,
                    )
                    entries.append(ort_entry)
                    if verbose:
                        print(
                            f"  -> {label} ({prov_label}): FPS(b1/b8)={ort_entry.fps_b1:.1f}/{ort_entry.fps_b8:.1f}, "
                            f"RMSE={_fmt_px(ort_entry.rmse_px)}, OKS mAP={ort_entry.oks_map:.3f}",
                            flush=True,
                        )

    report = PoseBenchmarkReport(
        output_dir=str(out_dir),
        device=str(device),
        entries=tuple(entries),
    )
    write_benchmark_report(report, out_dir)
    return report


def format_benchmark_markdown(report: PoseBenchmarkReport) -> str:
    """Format a clean Markdown comparison table for CLI and documentation."""
    lines = [
        f"# Annolid FastPose vs SLEAP-UNet Benchmark (`device={report.device}`)",
        "",
        "| Scenario | Model | Backend | Params | Train (s) | FPS (b=1) | FPS (b=8) | RMSE (px) | p50 (px) | PCK@4px | OKS mAP | KP F1 | Neg FP |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in report.entries:
        p_m = f"{e.num_parameters / 1e6:.2f}M"
        rmse = "n/a" if e.rmse_px is None else f"{e.rmse_px:.2f}"
        p50 = "n/a" if e.p50_px is None else f"{e.p50_px:.2f}"
        pck4 = "n/a" if e.pck_4px is None else f"{e.pck_4px * 100:.1f}%"
        nfp = "n/a" if e.neg_fp_rate is None else f"{e.neg_fp_rate * 100:.0f}%"
        lines.append(
            f"| `{e.scenario}` | {e.model_name} | `{e.backend}` | {p_m} | "
            f"{e.train_seconds:.1f} | {e.fps_b1:.1f} | {e.fps_b8:.1f} | "
            f"{rmse} | {p50} | {pck4} | {e.oks_map:.3f} | {e.keypoint_f1:.3f} | {nfp} |"
        )
    return "\n".join(lines) + "\n"


def write_benchmark_report(
    report: PoseBenchmarkReport,
    output_dir: str | Path,
) -> Dict[str, str]:
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_report.json"
    csv_path = out_dir / "benchmark_report.csv"
    md_path = out_dir / "benchmark_report.md"

    atomic_write_json(json_path, report.to_dict(), indent=2)
    atomic_write_text(md_path, format_benchmark_markdown(report))

    buf = io.StringIO()
    if report.entries:
        keys = [
            k for k in report.entries[0].to_dict().keys() if k != "per_keypoint_rmse"
        ]
        writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for e in report.entries:
            writer.writerow(e.to_dict())
    atomic_write_text(csv_path, buf.getvalue())
    return {"json": str(json_path), "csv": str(csv_path), "md": str(md_path)}
