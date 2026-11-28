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
    split_pose_samples,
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
    "run_pose_benchmark",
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

    def to_dict(self) -> Dict[str, Any]:
        def _r(v: Optional[float], n: int = 4) -> Optional[float]:
            return None if v is None else round(float(v), n)

        return {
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
            "pck_4px": _r(self.pck_4px, 4),
            "pck_8px": _r(self.pck_8px, 4),
            "oks_map": round(float(self.oks_map), 4),
            "oks_ap50": round(float(self.oks_ap50), 4),
            "keypoint_f1": round(float(self.keypoint_f1), 4),
            "swap_rate": _r(self.swap_rate, 4),
            "neg_fp_rate": _r(self.neg_fp_rate, 4),
        }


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

            if res.onnx_path is not None and res.onnx_path.is_file():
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
        keys = list(report.entries[0].to_dict().keys())
        writer = csv.DictWriter(buf, fieldnames=keys)
        writer.writeheader()
        for e in report.entries:
            writer.writerow(e.to_dict())
    atomic_write_text(csv_path, buf.getvalue())
    return {"json": str(json_path), "csv": str(csv_path), "md": str(md_path)}
