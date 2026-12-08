"""Framework-agnostic orchestration and reporting service for Annolid FastPose Studio.

Coordinates FastPose dataset/video inspection, model discovery, background-safe
training (with temporal splits, validation evaluation, ONNX export, and QDQ INT8
quantization), batched inference & temporal post-processing, head-to-head
benchmarking, and self-contained HTML5/Markdown/JSON/CSV results reports.

This module keeps all optional ML dependencies (``torch``, ``onnx``,
``onnxruntime``, ``scipy``) strictly lazy-imported so ``annolid[gui]`` and
frozen desktop bundles remain lean.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html as _html
import importlib.util
import io
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.runs import allocate_run_dir, shared_runs_root

logger = logging.getLogger(__name__)

__all__ = [
    "FASTPOSE_PRESETS",
    "FastPoseHardwareSummary",
    "FastPoseModelInfo",
    "FastPoseSourceSummary",
    "FastPoseStudioTrainRequest",
    "FastPoseStudioTrainOutcome",
    "FastPoseStudioInferRequest",
    "FastPoseStudioInferOutcome",
    "FastPoseStudioExportOutcome",
    "FastPoseStudioProcessRequest",
    "FastPoseStudioProcessOutcome",
    "FastPoseStudioBenchmarkRequest",
    "FastPoseStudioBenchmarkOutcome",
    "FastPoseStudioReportRequest",
    "FastPoseStudioReportOutcome",
    "detect_fastpose_hardware_summary",
    "generate_fastpose_demo_dataset",
    "inspect_fastpose_source",
    "inspect_fastpose_checkpoint",
    "discover_fastpose_models",
    "run_fastpose_studio_training",
    "run_fastpose_studio_inference",
    "export_and_quantize_fastpose_model",
    "postprocess_fastpose_predictions",
    "run_fastpose_studio_benchmark",
    "generate_fastpose_results_report",
]

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

FASTPOSE_PRESETS: Dict[str, Dict[str, Any]] = {
    "single_cpu_fast": {
        "label": "Single Animal — Fastest CPU (ShuffleNetV2 + INT8)",
        "backbone": "shufflenet_v2",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "192x192",
        "epochs": 25,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "0.50M params, ~0.9 MB INT8, 114–162 FPS on pure CPU; best for single-animal open-field assays.",
    },
    "multi_peak_accuracy": {
        "label": "Multi-Animal — Peak Accuracy (ResNet-18, Auto Aspect)",
        "backbone": "resnet18",
        "variant": "small",
        "pretrained": True,
        "mode": "multi",
        "input_size": "auto",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "3.32M params, O(1) single-pass multi-animal localization; best on MPS/CoreML or 3.3 MB CPU INT8.",
    },
    "insect_compact": {
        "label": "Insect / Tiny ROI — Ultra-Compact (MobileNetV3-Small)",
        "backbone": "mobilenet_v3_small",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "auto",
        "epochs": 30,
        "batch_size": 16,
        "lr": 2.0e-3,
        "export_onnx": True,
        "quantize_int8": False,
        "note": "0.27–0.54M params, 80–101 FPS CPU FP32; use CLE + STE QAT A8W8 (Tab 3 / quantize-pose) for 0.79 MB @ 90.5 FPS CPU.",
    },
    "offline_scratch": {
        "label": "Offline Scratch — No Pretrained Weights (RepRes-nano)",
        "backbone": "repres",
        "variant": "nano",
        "pretrained": False,
        "mode": "auto",
        "input_size": "auto",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.5e-3,
        "export_onnx": True,
        "quantize_int8": False,
        "note": "1.7–1.8M BN-fused dense 3x3 RepRes; requires zero internet downloads.",
    },
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FastPoseHardwareSummary:
    platform_label: str
    cpu_count: int
    perf_cores: Optional[int]
    recommended_device: str
    torch_available: bool
    cuda_available: bool
    mps_available: bool
    onnx_available: bool
    onnxruntime_available: bool
    ort_providers: Tuple[str, ...] = ()

    def badge_text(self) -> str:
        parts = [f"Device: {self.recommended_device.upper()}"]
        if self.perf_cores:
            parts.append(f"CPU: {self.perf_cores}P/{self.cpu_count}T")
        else:
            parts.append(f"CPU: {self.cpu_count}T")
        if self.onnxruntime_available:
            provs = []
            if "CoreMLExecutionProvider" in self.ort_providers:
                provs.append("CoreML")
            if "CUDAExecutionProvider" in self.ort_providers:
                provs.append("CUDA")
            provs.append("CPU")
            parts.append(f"ORT: {'/'.join(provs)}")
        else:
            parts.append("ORT: unavailable")
        parts.append(
            "ONNX export: ready" if self.onnx_available else "ONNX export: off"
        )
        return "  |  ".join(parts)


@dataclass(frozen=True)
class FastPoseSourceSummary:
    source_path: str
    source_kind: str  # "video" | "dataset"
    num_samples: int
    num_negative_frames: int
    detected_mode: str  # "single" | "multi"
    keypoints: Tuple[str, ...]
    native_hw: Optional[Tuple[int, int]]
    recommended_input_hw: Tuple[int, int]
    orientation_summary: str
    recommended_preset: str
    pose_schema_path: Optional[str] = None
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseModelInfo:
    path: str
    display_name: str
    backend_kind: str  # "torch" | "onnx"
    backbone: str
    mode: str
    input_size: Tuple[int, int]
    keypoints: Tuple[str, ...]
    size_mb: float
    run_dir: Optional[str] = None
    best_val_rmse_px: Optional[float] = None
    best_val_loss: Optional[float] = None
    num_parameters: Optional[int] = None
    is_int8: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioTrainRequest:
    data_source: str
    output_dir: Optional[str] = None
    run_name: Optional[str] = None
    pose_schema: Optional[str] = None
    backbone: str = "resnet18"
    variant: str = "small"
    pretrained: bool = True
    mode: str = "auto"
    input_size: str = "auto"  # "auto" | "256" | "224x384"
    epochs: int = 35
    batch_size: int = 16
    lr: float = 2.0e-3
    device: str = "auto"
    seed: int = 42
    val_fraction: float = 0.20
    temporal_split: bool = True
    gap_fraction: float = 0.05
    max_video_samples: int = 400
    auto_orient_augment: bool = True
    use_sppf: bool = True
    bone_loss_weight: Optional[float] = None
    early_stop_patience: int = 0
    export_onnx: bool = True
    quantize_int8: bool = False
    exclude_sensitive_int8_ops: bool = False
    run_val_eval: bool = True
    preprocess_mode: str = "standard"
    anisotropic_scale_jitter: float = 0.0
    local_contrast_prob: float = 0.0


@dataclass(frozen=True)
class FastPoseStudioTrainOutcome:
    output_dir: str
    best_checkpoint: str
    last_checkpoint: str
    onnx_path: Optional[str]
    int8_onnx_path: Optional[str]
    pose_schema_path: str
    backbone: str
    mode: str
    input_size: Tuple[int, int]
    num_parameters: int
    epochs_trained: int
    best_epoch: int
    best_val_loss: float
    best_val_rmse_px: Optional[float]
    train_seconds: float
    cancelled: bool
    history: Tuple[Dict[str, float], ...] = ()
    val_eval: Optional[Dict[str, Any]] = None
    fp32_size_mb: Optional[float] = None
    int8_size_mb: Optional[float] = None
    val_fps_b1: Optional[float] = None
    val_fps_b8: Optional[float] = None
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioInferRequest:
    weights_path: str
    input_path: str
    output_dir: str
    backend: str = "auto"  # "auto" | "torch" | "onnx"
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"
    ort_provider: str = "auto"  # "auto" | "cpu" | "coreml" | "cuda"
    batch_size: int = 8
    score_threshold: float = 0.25
    center_threshold: float = 0.35
    flip_tta: bool = False
    max_frames: Optional[int] = None
    temporal_smooth: bool = True
    confidence_weighted: bool = False
    viterbi_heading: bool = False
    appearance_reid: bool = False
    max_animals: Optional[int] = None
    save_ndjson: bool = True
    save_tracking_csv: bool = True
    render_labeled_video: bool = False
    render_color_mode: str = "instance"
    render_trail_length: int = 12
    compute_kinematics: bool = False
    gt_eval_source: Optional[str] = None
    pose_schema: Optional[str] = None


@dataclass(frozen=True)
class FastPoseStudioInferOutcome:
    input_path: str
    input_kind: str  # "video" | "directory" | "image"
    output_dir: str
    backend: str
    frames_processed: int
    fps: float
    ms_per_frame: float
    total_seconds: float
    cancelled: bool
    ndjson_path: Optional[str] = None
    tracking_csv_path: Optional[str] = None
    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None
    eval_summary: Optional[Dict[str, Any]] = None
    eval_report_html: Optional[str] = None
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioExportOutcome:
    checkpoint_path: str
    onnx_path: str
    fp32_size_mb: float
    int8_onnx_path: Optional[str] = None
    int8_size_mb: Optional[float] = None
    fp32_cpu_fps: Optional[float] = None
    int8_cpu_fps: Optional[float] = None
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioProcessRequest:
    pose_source: str
    output_dir: str
    pose_schema: Optional[str] = None
    video_path: Optional[str] = None
    fps: float = 30.0
    mode: str = "temporal"  # "temporal" | "filter"
    # Temporal options (annolid.pose.temporal)
    link_tracks: bool = True
    confidence_weighted: bool = True
    viterbi_heading: bool = False
    guard_180_flip: bool = True
    # Filter options (annolid.postprocessing.pose_filtering)
    smooth_method: str = "savgol"
    smooth_window: int = 5
    interp_method: str = "linear"
    max_gap: int = 5
    min_confidence: float = 0.25
    max_jump_px: float = 0.0
    enforce_bone_limits: bool = False
    # Optional artifacts
    render_labeled_video: bool = False
    compute_kinematics: bool = False


@dataclass(frozen=True)
class FastPoseStudioProcessOutcome:
    output_dir: str
    frames_processed: int
    mode: str
    summary_text: str
    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioBenchmarkRequest:
    output_dir: str
    mode: str = "synthetic"  # "synthetic" | "video"
    preset: str = "single_mouse"  # "single_mouse" | "multi_mouse" | "all"
    video_path: Optional[str] = None
    tracking_csv: Optional[str] = None
    num_frames: int = 48
    image_size: str = "160x160"
    epochs: int = 8
    batch_size: int = 8
    variants: Tuple[str, ...] = ("nano",)
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True)
class FastPoseStudioBenchmarkOutcome:
    output_dir: str
    device: str
    entries: Tuple[Dict[str, Any], ...]
    markdown_table: str
    report_json_path: str
    report_csv_path: str
    report_md_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FastPoseStudioReportRequest:
    output_dir: str
    title: str = "Annolid FastPose Results Report"
    run_dir: Optional[str] = None
    predictions_source: Optional[str] = None
    ground_truth_source: Optional[str] = None
    tracking_csv_path: Optional[str] = None
    benchmark_json_path: Optional[str] = None
    pose_schema: Optional[str] = None
    pcutoff: float = 0.60
    oks_sigma: float = 0.05
    fps: float = 30.0
    include_kinematics: bool = True


@dataclass(frozen=True)
class FastPoseStudioReportOutcome:
    output_dir: str
    html_path: str
    markdown_path: str
    json_path: str
    csv_paths: Tuple[str, ...] = ()
    kpis: Dict[str, Any] = field(default_factory=dict)
    markdown_preview: str = ""
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _parse_input_size(
    raw: str,
    *,
    native_hw: Optional[Tuple[int, int]] = None,
    target_long_side: int = 320,
) -> Tuple[int, int]:
    text = str(raw or "auto").strip().lower()
    if not text or text == "auto":
        if native_hw is not None:
            from annolid.pose.dataset import recommend_input_size

            return recommend_input_size(native_hw, target_long_side=target_long_side)
        return (256, 256)
    if "x" in text:
        sh, sw = text.split("x", 1)
        h = max(64, (int(sh.strip()) // 16) * 16)
        w = max(64, (int(sw.strip()) // 16) * 16)
        return (h, w)
    sz = max(64, (int(text) // 16) * 16)
    return (sz, sz)


def _is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _VIDEO_EXTS


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _detect_perf_cores() -> Optional[int]:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
        val = int(out)
        return val if val > 0 else None
    except Exception:
        return None


def detect_fastpose_hardware_summary() -> FastPoseHardwareSummary:
    """Detect available accelerators, P-cores, and ONNX Runtime providers safely."""
    cpu_count = int(os.cpu_count() or 1)
    perf_cores = _detect_perf_cores()
    torch_ok = importlib.util.find_spec("torch") is not None
    cuda_ok = False
    mps_ok = False
    if torch_ok:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            mps_ok = bool(
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
        except (ImportError, OSError, RuntimeError, AttributeError):
            logger.debug(
                "Failed to probe PyTorch accelerator availability for FastPose",
                exc_info=True,
            )
    rec_dev = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")

    onnx_ok = importlib.util.find_spec("onnx") is not None
    ort_ok = importlib.util.find_spec("onnxruntime") is not None
    provs: Tuple[str, ...] = ()
    if ort_ok:
        try:
            import onnxruntime as ort

            provs = tuple(str(p) for p in ort.get_available_providers())
        except Exception:
            provs = ()

    plat = f"{platform.system()} {platform.machine()}"
    return FastPoseHardwareSummary(
        platform_label=plat,
        cpu_count=cpu_count,
        perf_cores=perf_cores,
        recommended_device=rec_dev,
        torch_available=torch_ok,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
        onnx_available=onnx_ok,
        onnxruntime_available=ort_ok,
        ort_providers=provs,
    )


def _sample_native_hw(samples: Sequence[Any]) -> Optional[Tuple[int, int]]:
    import cv2

    for s in samples:
        if getattr(s, "image_rgb", None) is not None:
            arr = s.image_rgb
            return (int(arr.shape[0]), int(arr.shape[1]))
        p = getattr(s, "image_path", None)
        if p is not None and Path(p).is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                return (int(img.shape[0]), int(img.shape[1]))
    return None


def generate_fastpose_demo_dataset(
    output_dir: str | Path,
    *,
    multi_animal: bool = False,
    num_frames: int = 48,
    image_size: Tuple[int, int] = (256, 256),
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a synthetic pose dataset + matching demo `.mp4` video for quick end-to-end tutorials."""
    import cv2

    from annolid.pose.synthetic import (
        SyntheticPoseDatasetSpec,
        generate_synthetic_pose_dataset,
    )

    out_root = Path(output_dir).expanduser().resolve()
    ds_dir = out_root / "dataset"
    out_root.mkdir(parents=True, exist_ok=True)
    art = generate_synthetic_pose_dataset(
        ds_dir,
        SyntheticPoseDatasetSpec(
            num_frames=max(16, int(num_frames)),
            image_size=(int(image_size[0]), int(image_size[1])),
            min_animals=2 if multi_animal else 1,
            max_animals=2 if multi_animal else 1,
            negative_fraction=0.08,
            allow_close_interaction=bool(multi_animal),
            seed=int(seed),
            dataset_name="demo_multi_mouse" if multi_animal else "demo_single_mouse",
        ),
    )

    # Also stitch the last 16 rendered frames into a real .mp4 clip for Tab 2 video inference!
    img_paths = sorted(ds_dir.glob("*.png"))
    clip_frames = img_paths[-min(16, len(img_paths)) :]
    video_path = out_root / "demo_clip.mp4"
    if clip_frames:
        first = cv2.imread(str(clip_frames[0]), cv2.IMREAD_COLOR)
        if first is not None:
            h, w = first.shape[:2]
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h)
            )
            try:
                for p in clip_frames:
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        writer.write(bgr)
            finally:
                writer.release()

    return {
        "output_dir": str(out_root),
        "dataset_dir": str(ds_dir),
        "video_path": str(video_path) if video_path.is_file() else None,
        "pose_schema_path": str(art.pose_schema_path),
        "num_frames": int(art.num_frames),
        "num_negative_frames": int(art.num_negative_frames),
        "multi_animal": bool(multi_animal),
        "image_size": [int(image_size[0]), int(image_size[1])],
    }


def inspect_fastpose_source(
    source_path: str | Path,
    *,
    pose_schema: Optional[str | Path] = None,
    max_video_samples: int = 120,
) -> FastPoseSourceSummary:
    """Inspect a dataset folder/file or video+annotations source before training."""
    from annolid.annotation.pose_schema import find_pose_schema_in_dir
    from annolid.pose.dataset import (
        PoseAugmentConfig,
        adapt_augment_config_for_samples,
        infer_pose_metadata,
        load_pose_samples,
        load_video_pose_samples,
        recommend_input_size,
    )

    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Training source not found: {src}")

    notes: List[str] = []
    if _is_video_file(src):
        source_kind = "video"
        samples, schema, _gt = load_video_pose_samples(
            src,
            pose_schema=pose_schema,
            max_samples=max(16, int(max_video_samples)),
        )
        schema_path_found = (
            Path(pose_schema).expanduser().resolve()
            if pose_schema
            else find_pose_schema_in_dir(src.parent, search_parent=True)
        )
    else:
        source_kind = "dataset"
        samples, schema = load_pose_samples(
            src, pose_schema=pose_schema, include_negative_frames=True
        )
        schema_path_found = (
            Path(pose_schema).expanduser().resolve()
            if pose_schema
            else find_pose_schema_in_dir(
                src if src.is_dir() else src.parent, search_parent=True
            )
        )

    if not samples:
        raise ValueError(f"No valid pose annotations found in: {src}")

    mode, kp_names, _edges, _sym = infer_pose_metadata(
        samples, schema, requested_mode="auto"
    )
    neg_count = sum(1 for s in samples if getattr(s, "is_negative", False))
    native_hw = _sample_native_hw(samples)
    target_long = (
        384 if (mode == "multi" and native_hw and max(native_hw) >= 640) else 256
    )
    rec_hw = (
        recommend_input_size(native_hw, target_long_side=target_long)
        if native_hw is not None
        else (256, 256)
    )

    adapted = adapt_augment_config_for_samples(samples, PoseAugmentConfig())
    if adapted.vflip_prob == 0.0:
        orient_txt = (
            f"Tethered / side-view orientation detected (auto-aug limits rotation "
            f"to ±{adapted.rotation_deg:.0f}°, vflip OFF)"
        )
        rec_preset = "insect_compact" if mode == "single" else "multi_peak_accuracy"
    else:
        orient_txt = "Free-roaming 360° orientation detected (full ±180° + flip aug)"
        rec_preset = "multi_peak_accuracy" if mode == "multi" else "single_cpu_fast"

    if source_kind == "video":
        notes.append(
            "Video-direct loading uses chronological temporal train/val split with a dropped gap."
        )
    if neg_count > 0:
        notes.append(
            f"Detected {neg_count} negative (empty) frame(s) for focal false-positive suppression."
        )

    return FastPoseSourceSummary(
        source_path=str(src),
        source_kind=source_kind,
        num_samples=len(samples),
        num_negative_frames=neg_count,
        detected_mode=mode,
        keypoints=tuple(kp_names),
        native_hw=native_hw,
        recommended_input_hw=rec_hw,
        orientation_summary=orient_txt,
        recommended_preset=rec_preset,
        pose_schema_path=str(schema_path_found) if schema_path_found else None,
        notes=tuple(notes),
    )


def inspect_fastpose_checkpoint(weights_path: str | Path) -> FastPoseModelInfo:
    """Read metadata for a FastPose `.pt` checkpoint or `.onnx` model."""
    from annolid.pose.export import onnx_metadata_path_for

    p = Path(weights_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")

    size_mb = float(p.stat().st_size) / (1024.0 * 1024.0)
    run_dir = p.parent
    summary_path = run_dir / "train_summary.json"
    summary: Dict[str, Any] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    cfg: Dict[str, Any] = {}
    backend_kind = "onnx" if p.suffix.lower() == ".onnx" else "torch"
    if backend_kind == "onnx":
        meta_p = onnx_metadata_path_for(p)
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                cfg = dict(meta.get("config") or {})
            except Exception:
                cfg = {}
    if not cfg and isinstance(summary.get("config"), dict):
        cfg = dict(summary["config"])
    if not cfg and backend_kind == "torch":
        from annolid.utils.safe_torch_load import safe_torch_load

        payload = safe_torch_load(p, map_location="cpu")
        if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
            cfg = dict(payload["config"])

    backbone = str(cfg.get("backbone") or "repres")
    mode = str(cfg.get("mode") or "single")
    in_sz = cfg.get("input_size") or [256, 256]
    if isinstance(in_sz, (list, tuple)) and len(in_sz) == 2:
        input_hw = (int(in_sz[0]), int(in_sz[1]))
    else:
        input_hw = (int(in_sz), int(in_sz))
    kps = tuple(str(k) for k in (cfg.get("keypoint_names") or ()))
    is_int8 = "int8" in p.stem.lower()
    tag = "ONNX INT8" if is_int8 else ("ONNX" if backend_kind == "onnx" else "PyTorch")
    display = f"{run_dir.name}/{p.name} [{backbone} · {mode} · {input_hw[0]}x{input_hw[1]} · {tag}]"

    return FastPoseModelInfo(
        path=str(p),
        display_name=display,
        backend_kind=backend_kind,
        backbone=backbone,
        mode=mode,
        input_size=input_hw,
        keypoints=kps,
        size_mb=round(size_mb, 3),
        run_dir=str(run_dir) if summary_path.is_file() else None,
        best_val_rmse_px=(
            float(summary["best_val_rmse_px"])
            if summary.get("best_val_rmse_px") is not None
            else None
        ),
        best_val_loss=(
            float(summary["best_val_loss"])
            if summary.get("best_val_loss") is not None
            else None
        ),
        num_parameters=(
            int(summary["num_parameters"])
            if summary.get("num_parameters") is not None
            else None
        ),
        is_int8=is_int8,
    )


def discover_fastpose_models(
    extra_roots: Sequence[str | Path] = (),
    *,
    limit: int = 24,
) -> List[FastPoseModelInfo]:
    """Discover trained FastPose `.pt` / `.onnx` checkpoints under runs roots."""
    roots: List[Path] = []
    seen_roots: set[str] = set()
    candidates_roots: List[str | Path] = []
    try:
        candidates_roots.append(shared_runs_root())
    except OSError:
        pass
    candidates_roots.extend(extra_roots)
    for root in candidates_roots:
        if not root:
            continue
        try:
            rp = Path(root).expanduser().resolve()
            is_dir = rp.is_dir()
        except OSError:
            continue
        key = str(rp)
        if is_dir and key not in seen_roots:
            seen_roots.add(key)
            roots.append(rp)

    found: List[Tuple[float, Path]] = []
    seen_files: set[str] = set()
    for root in roots:
        # Look for FastPose train_summary.json or *.fastpose.json safely (skip unreadable dirs).
        for pattern in ("train_summary.json", "*.fastpose.json"):
            try:
                matches = list(root.rglob(pattern))
            except OSError:
                continue
            for match in matches:
                parent = match.parent
                if pattern == "train_summary.json":
                    try:
                        data = json.loads(match.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if "best_checkpoint" not in data or "config" not in data:
                        continue
                    for fname in ("best_int8.onnx", "best.onnx", "best.pt"):
                        fp = parent / fname
                        if fp.is_file() and str(fp) not in seen_files:
                            seen_files.add(str(fp))
                            found.append((fp.stat().st_mtime, fp))
                else:
                    stem = match.name[: -len(".fastpose.json")]
                    fp = parent / f"{stem}.onnx"
                    if fp.is_file() and str(fp) not in seen_files:
                        seen_files.add(str(fp))
                        found.append((fp.stat().st_mtime, fp))

    found.sort(key=lambda item: item[0], reverse=True)
    out: List[FastPoseModelInfo] = []
    for _mtime, fp in found[: max(1, int(limit))]:
        try:
            out.append(inspect_fastpose_checkpoint(fp))
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Training Orchestration
# ---------------------------------------------------------------------------
def _subset_gt_pose_dataset(
    samples: Sequence[Any],
    schema: Any,
    *,
    multi_animal: bool,
) -> Any:
    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )

    frames = []
    kp_names = list(schema.keypoints)
    for s in samples:
        insts = []
        kps_arr = s.keypoints_xyv
        for i_idx in range(kps_arr.shape[0]):
            kp_dict = {}
            for ki, kn in enumerate(kp_names):
                vis = float(kps_arr[i_idx, ki, 2])
                if vis > 0.0:
                    kp_dict[kn] = PosePoint(
                        x=float(kps_arr[i_idx, ki, 0]),
                        y=float(kps_arr[i_idx, ki, 1]),
                        visibility=int(KeypointVisibility.VISIBLE),
                        score=1.0,
                    )
            if kp_dict:
                insts.append(
                    PoseInstance(
                        instance_name=f"gt_{i_idx + 1}",
                        keypoints=kp_dict,
                        track_id=i_idx + 1,
                        score=1.0,
                        is_predicted=False,
                    )
                )
        frames.append(
            PoseFrame(
                frame_index=int(s.frame_index),
                instances=insts,
                image_path=s.image_path.name if s.image_path else "",
            )
        )
    return PoseDataset(
        frames=frames,
        keypoints=kp_names,
        edges=list(schema.base_edges()),
        symmetry_pairs=list(schema.symmetry_pairs),
        multi_animal=multi_animal,
        source_format="fastpose_val_gt",
    )


def run_fastpose_studio_training(
    request: FastPoseStudioTrainRequest,
    *,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> FastPoseStudioTrainOutcome:
    """Run full FastPose Studio training: load -> split -> train -> eval -> export/INT8."""
    from annolid.pose.dataset import (
        PoseAugmentConfig,
        infer_pose_metadata,
        load_pose_samples,
        load_video_pose_samples,
        split_pose_samples,
        split_pose_samples_temporal,
    )
    from annolid.pose.trainer import FastPoseTrainConfig, train_fastpose

    src = Path(request.data_source).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Training source not found: {src}")

    if request.output_dir:
        out_dir = Path(request.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_label = request.run_name or src.stem
        out_dir = allocate_run_dir(
            task="fast_pose",
            model=f"{request.backbone}_{request.variant}",
            runs_root=shared_runs_root(),
            run_name=run_label,
        )

    warnings_list: List[str] = []
    if _is_video_file(src):
        all_samples, schema, _gt = load_video_pose_samples(
            src,
            pose_schema=request.pose_schema,
            max_samples=max(16, int(request.max_video_samples)),
        )
        if not all_samples:
            raise ValueError(f"No valid pose samples found in: {src}")
        tr_samples, va_samples = split_pose_samples_temporal(
            all_samples,
            val_fraction=float(request.val_fraction),
            gap_fraction=float(request.gap_fraction),
        )
    else:
        all_samples, schema = load_pose_samples(
            src,
            pose_schema=request.pose_schema,
            include_negative_frames=True,
        )
        if not all_samples:
            raise ValueError(f"No valid pose samples found in: {src}")
        if request.temporal_split and len(all_samples) >= 12:
            tr_samples, va_samples = split_pose_samples_temporal(
                all_samples,
                val_fraction=float(request.val_fraction),
                gap_fraction=float(request.gap_fraction),
            )
        else:
            tr_samples, va_samples = split_pose_samples(
                all_samples,
                val_fraction=float(request.val_fraction),
                seed=int(request.seed),
            )

    inferred_mode, _kps, _edges, _sym = infer_pose_metadata(
        tr_samples + va_samples, schema, requested_mode=request.mode
    )
    native_hw = _sample_native_hw(tr_samples[:4] or va_samples[:4])
    target_long = (
        384
        if (inferred_mode == "multi" and native_hw and max(native_hw) >= 640)
        else 256
    )
    in_hw = _parse_input_size(
        request.input_size, native_hw=native_hw, target_long_side=target_long
    )

    aug_cfg = PoseAugmentConfig(
        anisotropic_scale_jitter=float(request.anisotropic_scale_jitter or 0.0),
        local_contrast_prob=float(request.local_contrast_prob or 0.0),
    )
    train_cfg = FastPoseTrainConfig(
        variant=str(request.variant),
        backbone=str(request.backbone),
        pretrained=bool(request.pretrained),
        mode=str(request.mode),
        input_size=in_hw,
        use_sppf=bool(request.use_sppf),
        bone_loss_weight=request.bone_loss_weight,
        auto_orient_augment=bool(request.auto_orient_augment),
        epochs=max(1, int(request.epochs)),
        batch_size=max(1, int(request.batch_size)),
        lr=float(request.lr),
        device=str(request.device or "auto"),
        seed=int(request.seed),
        val_fraction=float(request.val_fraction),
        augment=aug_cfg,
        early_stop_patience=max(0, int(request.early_stop_patience)),
        export_onnx=bool(request.export_onnx),
        preprocess_mode=str(request.preprocess_mode or "standard"),
    )

    res = train_fastpose(
        None,
        out_dir,
        config=train_cfg,
        pose_schema=schema,
        train_samples=tr_samples,
        val_samples=va_samples,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    fp32_mb: Optional[float] = None
    int8_path: Optional[Path] = None
    int8_mb: Optional[float] = None

    if res.onnx_path is not None and res.onnx_path.is_file():
        fp32_mb = round(float(res.onnx_path.stat().st_size) / (1024.0 * 1024.0), 3)
        if request.quantize_int8 and not res.cancelled:
            if (
                str(request.backbone).lower() == "mobilenet_v3_small"
                and not request.exclude_sensitive_int8_ops
            ):
                warnings_list.append(
                    "MobileNetV3-Small static QDQ INT8 degrades SE/Hardswish activations without exclude_sensitive_int8_ops; keeping FP32 ONNX."
                )
            elif (
                importlib.util.find_spec("onnx") is not None
                and importlib.util.find_spec("onnxruntime") is not None
            ):
                try:
                    import cv2
                    from annolid.pose.export import quantize_fastpose_onnx_int8

                    if str(request.backbone).lower() == "mobilenet_v3_small":
                        warnings_list.append(
                            "Note: MobileNetV3-Small QDQ INT8 runs with sensitive SE/Hardswish ops excluded."
                        )
                    calib_imgs = []
                    calib_source = tr_samples[:48] or va_samples[:48]
                    for s in calib_source:
                        if s.image_rgb is not None:
                            calib_imgs.append(s.image_rgb)
                        elif s.image_path is not None and s.image_path.is_file():
                            bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                            if bgr is not None:
                                calib_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if not calib_imgs and calib_source is not va_samples[:48]:
                        for s in va_samples[:48]:
                            if s.image_rgb is not None:
                                calib_imgs.append(s.image_rgb)
                            elif s.image_path is not None and s.image_path.is_file():
                                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                                if bgr is not None:
                                    calib_imgs.append(
                                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                    )
                    if calib_imgs:
                        int8_path = quantize_fastpose_onnx_int8(
                            res.onnx_path,
                            out_dir / "best_int8.onnx",
                            calibration_images_rgb=calib_imgs,
                            exclude_sensitive_ops=bool(
                                request.exclude_sensitive_int8_ops
                            ),
                        )
                        int8_mb = round(
                            float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3
                        )
                except Exception as exc:
                    warnings_list.append(f"INT8 quantization skipped: {exc}")
            else:
                warnings_list.append(
                    "INT8 quantization skipped (requires both onnx and onnxruntime)."
                )
    elif request.export_onnx and not res.cancelled:
        warnings_list.append(
            "ONNX export was skipped or failed (ensure the optional `onnx` package is installed)."
        )

    val_eval_dict: Optional[Dict[str, Any]] = None
    val_fps_b1: Optional[float] = None
    val_fps_b8: Optional[float] = None
    if request.run_val_eval and va_samples and not res.cancelled:
        try:
            from annolid.pose.predictor import FastPosePredictor
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
            )

            pred = FastPosePredictor(
                res.best_checkpoint,
                backend="torch",
                device=str(request.device or "auto"),
            )
            pred_ds, t_b1 = pred.predict_samples(va_samples, batch_size=1)
            _pred_b8, t_b8 = pred.predict_samples(va_samples, batch_size=8)
            val_fps_b1 = round(float(t_b1["fps"]), 2)
            val_fps_b8 = round(float(t_b8["fps"]), 2)
            gt_val = _subset_gt_pose_dataset(
                va_samples, schema, multi_animal=(res.config.mode == "multi")
            )
            ev = evaluate_pose_predictions(gt_val, pred_ds, pose_schema=schema)
            val_eval_dict = ev.to_dict()
            val_eval_dict["val_fps_b1"] = val_fps_b1
            val_eval_dict["val_fps_b8"] = val_fps_b8
            atomic_write_json(out_dir / "val_evaluation.json", val_eval_dict, indent=2)
        except Exception as exc:
            warnings_list.append(f"Post-training validation eval failed: {exc}")

    return FastPoseStudioTrainOutcome(
        output_dir=str(out_dir),
        best_checkpoint=str(res.best_checkpoint),
        last_checkpoint=str(res.last_checkpoint),
        onnx_path=str(res.onnx_path) if res.onnx_path is not None else None,
        int8_onnx_path=str(int8_path) if int8_path is not None else None,
        pose_schema_path=str(res.pose_schema_path),
        backbone=str(res.config.backbone),
        mode=str(res.config.mode),
        input_size=tuple(res.config.input_size),
        num_parameters=int(res.num_parameters),
        epochs_trained=int(res.epochs_trained),
        best_epoch=int(res.best_epoch),
        best_val_loss=float(res.best_val_loss),
        best_val_rmse_px=res.best_val_rmse_px,
        train_seconds=float(res.train_seconds),
        cancelled=bool(res.cancelled),
        history=tuple(res.history),
        val_eval=val_eval_dict,
        fp32_size_mb=fp32_mb,
        int8_size_mb=int8_mb,
        val_fps_b1=val_fps_b1,
        val_fps_b8=val_fps_b8,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Inference & Post-Processing Orchestration
# ---------------------------------------------------------------------------
def run_fastpose_studio_inference(
    request: FastPoseStudioInferRequest,
    *,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> FastPoseStudioInferOutcome:
    """Run FastPose inference on video, image directory, or single image + optional post-processing."""
    from annolid.pose.predictor import FastPosePredictor

    inp = Path(request.input_path).expanduser().resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Inference input not found: {inp}")
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    predictor = FastPosePredictor(
        request.weights_path,
        backend=str(request.backend or "auto"),
        device=str(request.device or "auto"),
        ort_provider=str(request.ort_provider or "auto"),
        score_threshold=float(request.score_threshold),
        center_threshold=float(request.center_threshold),
        flip_tta=bool(request.flip_tta),
    )

    warnings_list: List[str] = []
    ndjson_path: Optional[str] = None
    tracking_csv_path: Optional[str] = None
    vid_fps = 30.0

    if _is_video_file(inp):
        input_kind = "video"
        summary = predictor.predict_video(
            inp,
            out_dir,
            batch_size=max(1, int(request.batch_size)),
            max_frames=request.max_frames,
            temporal_smooth=bool(request.temporal_smooth),
            confidence_weighted=bool(request.confidence_weighted),
            viterbi_heading=bool(request.viterbi_heading),
            appearance_reid=bool(request.appearance_reid),
            max_animals=request.max_animals,
            save_ndjson=bool(request.save_ndjson),
            save_tracking_csv=bool(request.save_tracking_csv),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        ndjson_path = summary.get("ndjson_path")
        tracking_csv_path = summary.get("tracking_csv_path")
        vid_fps = float(summary.get("video_fps") or 30.0)
    elif inp.is_dir():
        input_kind = "directory"
        summary = predictor.predict_directory(
            inp,
            out_dir,
            batch_size=max(1, int(request.batch_size)),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    elif _is_image_file(inp):
        import cv2

        input_kind = "image"
        t0 = time.perf_counter()
        bgr = cv2.imread(str(inp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read image: {inp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        insts = predictor.predict_batch_rgb([rgb])[0]
        predictor.schema.save(out_dir / "pose_schema.json")
        predictor._write_labelme_frame(
            out_dir / f"{inp.stem}.json",
            image_name=inp.name,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            instances=insts,
        )
        elapsed = max(1e-9, time.perf_counter() - t0)
        summary = {
            "frames_processed": 1,
            "cancelled": False,
            "backend": predictor.backend,
            "total_seconds": elapsed,
            "ms_per_frame": 1000.0 * elapsed,
            "fps": 1.0 / elapsed,
        }
        if progress_callback is not None:
            progress_callback(
                1, 1, {"fps": float(summary["fps"]), "elapsed_s": elapsed}
            )
    else:
        raise ValueError(f"Unsupported inference input: {inp}")

    cancelled = bool(summary.get("cancelled", False))
    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None
    eval_summary: Optional[Dict[str, Any]] = None
    eval_report_html: Optional[str] = None
    schema_arg = request.pose_schema or str(out_dir / "pose_schema.json")

    if not cancelled and request.render_labeled_video and input_kind == "video":
        try:
            from annolid.postprocessing.pose_video_renderer import (
                PoseVideoRenderConfig,
                render_pose_video,
            )

            vid_out = out_dir / f"{inp.stem}_fastpose_labeled.mp4"
            ren_cfg = PoseVideoRenderConfig(
                color_mode=str(request.render_color_mode or "instance"),
                trail_length=max(0, int(request.render_trail_length)),
                end_frame=(
                    int(request.max_frames) - 1
                    if request.max_frames is not None and int(request.max_frames) > 0
                    else None
                ),
            )
            ren = render_pose_video(
                inp, out_dir, vid_out, pose_schema=schema_arg, config=ren_cfg
            )
            labeled_video_path = str(ren.output_video_path)
        except Exception as exc:
            warnings_list.append(f"Labeled video render skipped: {exc}")

    if (
        not cancelled
        and request.compute_kinematics
        and int(summary.get("frames_processed", 0)) > 0
    ):
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin_rep = analyze_pose_kinematics(
                out_dir, pose_schema=schema_arg, fps=vid_fps
            )
            kin_dir = out_dir / "kinematics"
            write_pose_kinematics_bundle(kin_rep, kin_dir)
            kinematics_dir = str(kin_dir)
            kinematics_summary = kin_rep.to_dict()
        except Exception as exc:
            warnings_list.append(f"Kinematics computation skipped: {exc}")

    if not cancelled and request.gt_eval_source:
        try:
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
                write_pose_eval_report_bundle,
            )

            ev = evaluate_pose_predictions(
                request.gt_eval_source, out_dir, pose_schema=schema_arg
            )
            ev_dir = out_dir / "evaluation"
            artifacts = write_pose_eval_report_bundle(ev, ev_dir)
            eval_summary = ev.to_dict()
            eval_report_html = str(artifacts.get("html") or "")
        except Exception as exc:
            warnings_list.append(f"GT evaluation skipped: {exc}")

    outcome = FastPoseStudioInferOutcome(
        input_path=str(inp),
        input_kind=input_kind,
        output_dir=str(out_dir),
        backend=str(summary.get("backend") or predictor.backend),
        frames_processed=int(summary.get("frames_processed") or 0),
        fps=round(float(summary.get("fps") or 0.0), 2),
        ms_per_frame=round(float(summary.get("ms_per_frame") or 0.0), 3),
        total_seconds=round(float(summary.get("total_seconds") or 0.0), 3),
        cancelled=cancelled,
        ndjson_path=ndjson_path,
        tracking_csv_path=tracking_csv_path,
        labeled_video_path=labeled_video_path,
        kinematics_dir=kinematics_dir,
        kinematics_summary=kinematics_summary,
        eval_summary=eval_summary,
        eval_report_html=eval_report_html,
        warnings=tuple(warnings_list),
    )
    atomic_write_json(out_dir / "inference_summary.json", outcome.to_dict(), indent=2)
    return outcome


# ---------------------------------------------------------------------------
# Standalone Export & Quantize
# ---------------------------------------------------------------------------
def _sample_calibration_rgb(
    calibration_source: Optional[str | Path],
    *,
    input_size: Tuple[int, int],
    max_frames: int = 48,
) -> List[Any]:
    import cv2
    import numpy as np

    imgs: List[Any] = []
    if calibration_source:
        src = Path(calibration_source).expanduser().resolve()
        if _is_video_file(src):
            cap = cv2.VideoCapture(str(src))
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                step = max(1, total // max(1, max_frames)) if total > 0 else 1
                idx = 0
                while len(imgs) < max_frames:
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        break
                    if idx % step == 0:
                        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    idx += 1
            finally:
                cap.release()
        elif src.is_dir():
            for p in sorted(src.iterdir()):
                if len(imgs) >= max_frames:
                    break
                if _is_image_file(p):
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        elif _is_image_file(src):
            bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if bgr is not None:
                imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not imgs:
        rng = np.random.default_rng(42)
        h, w = int(input_size[0]), int(input_size[1])
        imgs = [rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8) for _ in range(8)]
    return imgs


def export_and_quantize_fastpose_model(
    checkpoint_path: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    quantize_int8: bool = True,
    exclude_sensitive_ops: bool = False,
    exclude_heads_only: bool = False,
    activation_bits: int = 8,
    calibration_method: str = "minmax",
    apply_cle: bool = False,
    qat_epochs: int = 0,
    qat_data_source: Optional[str | Path] = None,
    qat_device: str = "auto",
    calibration_source: Optional[str | Path] = None,
    benchmark_speed: bool = True,
) -> FastPoseStudioExportOutcome:
    """Export fused ONNX FP32 and optionally PTQ / A16W8 / Analytical CLE / STE QAT A8W8."""
    from annolid.pose.export import export_fastpose_onnx, quantize_fastpose_onnx_int8
    from annolid.pose.predictor import FastPosePredictor

    ckpt = Path(checkpoint_path).expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    out_dir = Path(output_dir).expanduser().resolve() if output_dir else ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    info = inspect_fastpose_checkpoint(ckpt)
    warnings_list: List[str] = []

    calib_imgs = _sample_calibration_rgb(
        calibration_source or qat_data_source, input_size=info.input_size, max_frames=32
    )

    int8_path: Optional[Path] = None
    int8_mb: Optional[float] = None
    if int(qat_epochs) > 0:
        if ckpt.suffix.lower() == ".onnx":
            raise ValueError(
                "CLE + STE QAT requires a PyTorch .pt checkpoint (not a pre-exported .onnx)."
            )
        ds_src = qat_data_source or calibration_source
        if not ds_src:
            raise ValueError(
                "CLE + STE QAT requires a labeled pose dataset directory in Calibration/Dataset Source."
            )
        from annolid.pose.dataset import load_pose_samples, split_pose_samples
        from annolid.pose.qat import FastPoseQATConfig, finetune_fastpose_qat

        all_samples, _schema = load_pose_samples(Path(ds_src).expanduser().resolve())
        if not all_samples:
            raise ValueError(f"No valid pose samples found for QAT in: {ds_src}")
        tr_s, va_s = split_pose_samples(all_samples, val_fraction=0.2, seed=42)
        qres = finetune_fastpose_qat(
            ckpt,
            out_dir / f"{ckpt.stem}_cle_qat",
            train_samples=tr_s,
            val_samples=va_s,
            calibration_images_rgb=calib_imgs,
            config=FastPoseQATConfig(
                epochs=int(qat_epochs),
                device=str(qat_device or "auto"),
                apply_cle=True,
                exclude_heads_only_onnx=bool(exclude_heads_only),
                calibration_method=str(calibration_method or "minmax"),
            ),
        )
        onnx_fp32 = qres.fp32_onnx_path or export_fastpose_onnx(
            qres.best_checkpoint, out_dir / f"{ckpt.stem}_qat.onnx"
        )
        int8_path = qres.int8_a8w8_onnx_path
        fp32_mb = round(float(onnx_fp32.stat().st_size) / (1024.0 * 1024.0), 3)
        if int8_path is not None and int8_path.is_file():
            int8_mb = round(float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3)
    else:
        if ckpt.suffix.lower() == ".onnx":
            onnx_fp32 = ckpt
        elif bool(apply_cle):
            import numpy as np
            import torch

            from annolid.pose.dataset import (
                letterbox_image_and_keypoints,
                normalize_rgb_to_chw,
            )
            from annolid.pose.model import FastPoseConfig, FastPoseNet
            from annolid.pose.qat import apply_cross_layer_equalization
            from annolid.pose.trainer import _atomic_torch_save
            from annolid.utils.safe_torch_load import safe_torch_load

            pl = safe_torch_load(ckpt, map_location="cpu")
            mcfg = FastPoseConfig.from_dict(pl["config"])
            model = FastPoseNet(mcfg).eval()
            model.load_state_dict(pl["model_state"])
            empty_kps = np.zeros((0, mcfg.num_keypoints, 3), dtype=np.float32)
            xs = [
                normalize_rgb_to_chw(
                    letterbox_image_and_keypoints(img, empty_kps, mcfg.input_size)[0],
                    preprocess_mode=mcfg.preprocess_mode,
                )
                for img in calib_imgs[:16]
            ]
            apply_cross_layer_equalization(
                model, torch.from_numpy(np.stack(xs, axis=0))
            )
            cle_ckpt = out_dir / f"{ckpt.stem}_cle.pt"
            _atomic_torch_save({**pl, "model_state": model.state_dict()}, cle_ckpt)
            onnx_fp32 = export_fastpose_onnx(
                cle_ckpt, out_dir / f"{ckpt.stem}_cle.onnx"
            )
        else:
            onnx_fp32 = export_fastpose_onnx(ckpt, out_dir / f"{ckpt.stem}.onnx")
        fp32_mb = round(float(onnx_fp32.stat().st_size) / (1024.0 * 1024.0), 3)

        if quantize_int8:
            if (
                info.backbone == "mobilenet_v3_small"
                and int(activation_bits) == 8
                and not bool(apply_cle)
            ):
                warnings_list.append(
                    "Note: Static PTQ A8W8 degrades MobileNetV3-Small; use CLE + STE QAT A8W8 or A16W8."
                )
            suffix = (
                f"{onnx_fp32.stem}_a{int(activation_bits)}w8.onnx"
                if int(activation_bits) == 16
                else f"{onnx_fp32.stem}_int8.onnx"
            )
            int8_path = quantize_fastpose_onnx_int8(
                onnx_fp32,
                out_dir / suffix,
                calibration_images_rgb=calib_imgs,
                exclude_sensitive_ops=bool(exclude_sensitive_ops),
                exclude_heads_only=bool(exclude_heads_only),
                activation_bits=int(activation_bits),
                calibration_method=str(calibration_method or "minmax"),
            )
            int8_mb = round(float(int8_path.stat().st_size) / (1024.0 * 1024.0), 3)

    fp32_fps: Optional[float] = None
    int8_fps: Optional[float] = None
    if benchmark_speed and importlib.util.find_spec("onnxruntime") is not None:
        probe_imgs = calib_imgs[: min(8, len(calib_imgs))]
        try:
            p_fp32 = FastPosePredictor(
                onnx_fp32, backend="onnx", device="cpu", ort_provider="cpu"
            )
            _ = p_fp32.predict_batch_rgb(probe_imgs[:1])
            t0 = time.perf_counter()
            for img in probe_imgs:
                _ = p_fp32.predict_batch_rgb([img])
            fp32_fps = round(len(probe_imgs) / max(1e-9, time.perf_counter() - t0), 1)
        except Exception as exc:
            warnings_list.append(f"FP32 speed probe failed: {exc}")
        if int8_path is not None and int8_path.is_file():
            try:
                p_i8 = FastPosePredictor(
                    int8_path, backend="onnx", device="cpu", ort_provider="cpu"
                )
                _ = p_i8.predict_batch_rgb(probe_imgs[:1])
                t0 = time.perf_counter()
                for img in probe_imgs:
                    _ = p_i8.predict_batch_rgb([img])
                int8_fps = round(
                    len(probe_imgs) / max(1e-9, time.perf_counter() - t0), 1
                )
            except Exception as exc:
                warnings_list.append(f"INT8 speed probe failed: {exc}")

    return FastPoseStudioExportOutcome(
        checkpoint_path=str(ckpt),
        onnx_path=str(onnx_fp32),
        fp32_size_mb=fp32_mb,
        int8_onnx_path=str(int8_path) if int8_path is not None else None,
        int8_size_mb=int8_mb,
        fp32_cpu_fps=fp32_fps,
        int8_cpu_fps=int8_fps,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Standalone Post-Processing
# ---------------------------------------------------------------------------
def postprocess_fastpose_predictions(
    request: FastPoseStudioProcessRequest,
) -> FastPoseStudioProcessOutcome:
    """Apply temporal tracking/One-Euro/Viterbi OR Savitzky-Golay/bone filtering to pose outputs."""
    from annolid.annotation.pose_interop.converters import read_pose_dataset
    from annolid.annotation.pose_interop.labelme import write_pose_to_labelme_dir

    src = Path(request.pose_source).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Pose source not found: {src}")
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_list: List[str] = []

    if str(request.mode).lower() == "filter":
        from annolid.postprocessing.pose_filtering import (
            PoseFilterConfig,
            filter_pose_source,
        )

        fcfg = PoseFilterConfig(
            min_confidence=float(request.min_confidence),
            max_jump_px=float(request.max_jump_px) if request.max_jump_px > 0 else None,
            enforce_bone_bounds=bool(request.enforce_bone_limits),
            interpolate=str(request.interp_method),
            max_gap_frames=int(request.max_gap),
            method=str(request.smooth_method),
            window_length=int(request.smooth_window),
            fps=float(request.fps or 30.0),
        )
        res = filter_pose_source(
            src, output_path=out_dir, pose_schema=request.pose_schema, config=fcfg
        )
        frames_processed = int(res.frames_processed)
        summary_text = (
            f"Filtered {res.frames_processed} frames "
            f"(masked={res.masked_low_confidence} low-conf, {res.masked_jump_outliers} jumps, "
            f"interpolated={res.gaps_interpolated}, smooth={request.smooth_method})."
        )
    else:
        from annolid.pose.temporal import smooth_pose_dataset_temporal

        ds = read_pose_dataset(src, pose_schema=request.pose_schema)
        sm = smooth_pose_dataset_temporal(
            ds,
            fps=float(request.fps or 30.0),
            link_tracks=bool(request.link_tracks),
            guard_180_flip=bool(request.guard_180_flip),
            viterbi_heading=bool(request.viterbi_heading),
            confidence_weighted=bool(request.confidence_weighted),
        )
        write_pose_to_labelme_dir(
            sm,
            out_dir,
            overwrite=True,
            write_pose_schema=True,
            pose_schema_override=request.pose_schema,
        )
        frames_processed = len(sm.frames)
        summary_text = (
            f"Temporal processed {frames_processed} frames "
            f"(Hungarian={request.link_tracks}, Conf-OneEuro={request.confidence_weighted}, "
            f"Viterbi={request.viterbi_heading})."
        )

    labeled_video_path: Optional[str] = None
    kinematics_dir: Optional[str] = None
    kinematics_summary: Optional[Dict[str, Any]] = None

    if request.render_labeled_video and request.video_path:
        try:
            from annolid.postprocessing.pose_video_renderer import (
                PoseVideoRenderConfig,
                render_pose_video,
            )

            vp = Path(request.video_path).expanduser().resolve()
            ren = render_pose_video(
                vp,
                out_dir,
                out_dir / f"{vp.stem}_processed_pose.mp4",
                pose_schema=request.pose_schema,
                config=PoseVideoRenderConfig(),
            )
            labeled_video_path = str(ren.output_video_path)
        except Exception as exc:
            warnings_list.append(f"Labeled video render skipped: {exc}")

    if request.compute_kinematics and frames_processed > 0:
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin = analyze_pose_kinematics(
                out_dir, pose_schema=request.pose_schema, fps=float(request.fps or 30.0)
            )
            kdir = out_dir / "kinematics"
            write_pose_kinematics_bundle(kin, kdir)
            kinematics_dir = str(kdir)
            kinematics_summary = kin.to_dict()
        except Exception as exc:
            warnings_list.append(f"Kinematics computation skipped: {exc}")

    return FastPoseStudioProcessOutcome(
        output_dir=str(out_dir),
        frames_processed=frames_processed,
        mode=str(request.mode),
        summary_text=summary_text,
        labeled_video_path=labeled_video_path,
        kinematics_dir=kinematics_dir,
        kinematics_summary=kinematics_summary,
        warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------
def run_fastpose_studio_benchmark(
    request: FastPoseStudioBenchmarkRequest,
) -> FastPoseStudioBenchmarkOutcome:
    """Run synthetic or video-direct FastPose vs SLEAP benchmark."""
    from annolid.pose.benchmark import (
        RealVideoBenchmarkSpec,
        format_benchmark_markdown,
        run_pose_benchmark,
        run_real_video_benchmark,
    )

    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = _parse_input_size(request.image_size)
    dev = request.device
    if str(dev).lower() == "auto":
        dev = detect_fastpose_hardware_summary().recommended_device

    if str(request.mode).lower() == "video" and request.video_path:
        vp = Path(request.video_path).expanduser().resolve()
        spec = RealVideoBenchmarkSpec(
            name=vp.stem,
            video_path=str(vp),
            tracking_csv=str(Path(request.tracking_csv).expanduser().resolve())
            if request.tracking_csv
            else None,
            max_samples=max(24, int(request.num_frames)),
            input_size=None if str(request.image_size).lower() == "auto" else hw,
        )
        report = run_real_video_benchmark(
            [spec],
            out_dir,
            epochs=max(1, int(request.epochs)),
            batch_size=max(1, int(request.batch_size)),
            variants=tuple(request.variants or ("nano",)),
            device=dev,
            seed=int(request.seed),
            verbose=False,
        )
    else:
        report = run_pose_benchmark(
            out_dir,
            preset=str(request.preset or "single_mouse"),
            num_frames=max(12, int(request.num_frames)),
            image_size=hw,
            epochs=max(1, int(request.epochs)),
            batch_size=max(1, int(request.batch_size)),
            variants=tuple(request.variants or ("nano",)),
            device=dev,
            seed=int(request.seed),
            verbose=False,
        )

    md = format_benchmark_markdown(report)
    return FastPoseStudioBenchmarkOutcome(
        output_dir=str(out_dir),
        device=str(report.device),
        entries=tuple(asdict(e) for e in report.entries),
        markdown_table=md,
        report_json_path=str(out_dir / "benchmark_report.json"),
        report_csv_path=str(out_dir / "benchmark_report.csv"),
        report_md_path=str(out_dir / "benchmark_report.md"),
    )


# ---------------------------------------------------------------------------
# Unified Self-Contained HTML5 / Markdown / JSON / CSV Results Report
# ---------------------------------------------------------------------------
def _fmt_opt(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return "n/a"
        return f"{fv:.{digits}f}{suffix}"
    except Exception:
        return str(val)


def _render_training_curve_svg(history: Sequence[Mapping[str, Any]]) -> str:
    """Render pure inline SVG training/validation loss & RMSE curve (zero matplotlib)."""
    if not history:
        return ""
    epochs = [float(r.get("epoch", i + 1)) for i, r in enumerate(history)]
    tr_loss = [
        (float(r.get("epoch", i + 1)), float(r["train_loss"]))
        for i, r in enumerate(history)
        if r.get("train_loss") is not None and math.isfinite(float(r["train_loss"]))
    ]
    va_loss = [
        (float(r.get("epoch", i + 1)), float(r["val_loss"]))
        for i, r in enumerate(history)
        if r.get("val_loss") is not None and math.isfinite(float(r["val_loss"]))
    ]
    if not tr_loss:
        return ""

    width, height = 660, 230
    pl, pr, pt, pb = 54, 24, 24, 34
    cw = width - pl - pr
    ch = height - pt - pb

    all_x = epochs
    x_min, x_max = min(all_x), max(max(all_x), min(all_x) + 1.0)
    all_y = [p[1] for p in tr_loss] + [p[1] for p in va_loss]
    y_min = 0.0
    y_max = max(max(all_y) * 1.08, 1e-4)

    def _sx(x: float) -> float:
        return pl + (x - x_min) / (x_max - x_min) * cw

    def _sy(y: float) -> float:
        return pt + ch - (y - y_min) / (y_max - y_min) * ch

    def _polyline(pts: Sequence[Tuple[float, float]]) -> str:
        return " ".join(f"{_sx(x):.1f},{_sy(y):.1f}" for x, y in pts)

    grid_lines: List[str] = []
    for k in range(5):
        yv = y_min + (y_max - y_min) * (k / 4.0)
        yy = _sy(yv)
        grid_lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{width - pr}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 6}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748b">{yv:.2f}</text>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="{pl}" y="16" font-size="12" font-weight="700" fill="#0f172a">'
        f"Training &amp; Validation Loss History</text>",
        *grid_lines,
        f'<line x1="{pl}" y1="{pt + ch}" x2="{width - pr}" y2="{pt + ch}" stroke="#94a3b8" stroke-width="1.2"/>',
        f'<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{_polyline(tr_loss)}"/>',
    ]
    if va_loss:
        parts.append(
            f'<polyline fill="none" stroke="#ea580c" stroke-width="2.2" '
            f'stroke-dasharray="5,3" points="{_polyline(va_loss)}"/>'
        )
        for vx, vy in va_loss:
            parts.append(
                f'<circle cx="{_sx(vx):.1f}" cy="{_sy(vy):.1f}" r="3" fill="#ea580c"/>'
            )
    parts.append(
        f'<rect x="{width - 190}" y="6" width="10" height="3" fill="#0d9488"/>'
        f'<text x="{width - 176}" y="11" font-size="10" fill="#334155">Train Loss</text>'
        f'<rect x="{width - 105}" y="6" width="10" height="3" fill="#ea580c"/>'
        f'<text x="{width - 91}" y="11" font-size="10" fill="#334155">Val Loss</text>'
        f'<text x="{pl + cw / 2:.1f}" y="{height - 6}" text-anchor="middle" '
        f'font-size="10" fill="#64748b">Epoch ({int(x_min)} → {int(x_max)})</text>'
        "</svg>"
    )
    return "\n".join(parts)


def _render_per_keypoint_bar_svg(per_kp: Sequence[Mapping[str, Any]]) -> str:
    """Render horizontal per-keypoint RMSE bar chart as inline SVG."""
    rows = [r for r in per_kp if r.get("rmse_px") is not None]
    if not rows:
        return ""
    max_val = max(float(r["rmse_px"]) for r in rows) or 1.0
    row_h = 24
    width = 660
    height = 38 + len(rows) * row_h + 14
    label_w = 130
    bar_max_w = width - label_w - 90

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        '<text x="14" y="20" font-size="12" font-weight="700" fill="#0f172a">'
        "Per-Keypoint Euclidean RMSE (px)</text>",
    ]
    for i, r in enumerate(rows):
        y = 34 + i * row_h
        val = float(r["rmse_px"])
        bw = max(2.0, (val / max_val) * bar_max_w)
        kp = _html.escape(str(r.get("keypoint") or f"kp_{i}"))
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="#334155">{kp}</text>'
            f'<rect x="{label_w}" y="{y + 2}" width="{bw:.1f}" height="15" rx="3" fill="#0d9488"/>'
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 13}" font-size="10" fill="#0f172a">{val:.2f} px</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_benchmark_bar_svg(entries: Sequence[Mapping[str, Any]]) -> str:
    """Render FPS comparison bar chart for benchmark entries."""
    rows = [e for e in entries if e.get("fps_b1") is not None]
    if not rows:
        return ""
    max_fps = max(float(e.get("fps_b1") or 0.0) for e in rows) or 1.0
    row_h = 26
    width = 680
    height = 38 + len(rows) * row_h + 14
    label_w = 275
    bar_max_w = width - label_w - 125

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        '<text x="14" y="20" font-size="12" font-weight="700" fill="#0f172a">'
        "Benchmark Throughput Comparison (FPS, batch=1)</text>",
    ]
    for i, e in enumerate(rows):
        y = 34 + i * row_h
        fps = float(e.get("fps_b1") or 0.0)
        bw = max(2.0, (fps / max_fps) * bar_max_w)
        raw_name = f"{e.get('model_name', '')} [{e.get('backend', '')}]"
        if len(raw_name) > 42:
            raw_name = raw_name[:41] + "…"
        name = _html.escape(raw_name)
        color = "#0d9488" if "fastpose" in raw_name.lower() else "#64748b"
        ap50 = e.get("oks_ap50")
        lbl_r = f"{fps:.1f} FPS" + (
            f" (AP50 {float(ap50):.2f})" if ap50 is not None else ""
        )
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 14}" text-anchor="end" font-size="10" fill="#334155">{name}</text>'
            f'<rect x="{label_w}" y="{y + 2}" width="{bw:.1f}" height="16" rx="3" fill="{color}"/>'
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 14}" font-size="10" fill="#0f172a">{lbl_r}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_fastpose_results_report(
    request: FastPoseStudioReportRequest,
) -> FastPoseStudioReportOutcome:
    """Generate a unified HTML5 + Markdown + JSON + CSV results report bundle."""
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_list: List[str] = []
    csv_paths: List[str] = []

    train_summary: Optional[Dict[str, Any]] = None
    val_eval_saved: Optional[Dict[str, Any]] = None
    infer_summary: Optional[Dict[str, Any]] = None
    eval_report_dict: Optional[Dict[str, Any]] = None
    tracking_eval: Optional[Dict[str, Any]] = None
    kinematics_dict: Optional[Dict[str, Any]] = None
    benchmark_entries: List[Dict[str, Any]] = []

    if request.run_dir:
        rdir = Path(request.run_dir).expanduser().resolve()
        ts = rdir / "train_summary.json"
        if ts.is_file():
            try:
                train_summary = json.loads(ts.read_text(encoding="utf-8"))
            except Exception as exc:
                warnings_list.append(f"Could not read train_summary.json: {exc}")
        ve = rdir / "val_evaluation.json"
        if ve.is_file():
            try:
                val_eval_saved = json.loads(ve.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                logger.debug(
                    "Failed to read FastPose validation evaluation summary %s",
                    ve,
                    exc_info=True,
                )

    if request.predictions_source:
        pdir = Path(request.predictions_source).expanduser().resolve()
        inf_p = (
            (pdir / "inference_summary.json")
            if pdir.is_dir()
            else (pdir.parent / "inference_summary.json")
        )
        if inf_p.is_file():
            try:
                infer_summary = json.loads(inf_p.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                logger.debug(
                    "Failed to read FastPose inference summary %s",
                    inf_p,
                    exc_info=True,
                )

    # Live evaluation if both GT and Predictions are provided
    if request.ground_truth_source and request.predictions_source:
        try:
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
                write_pose_eval_report_bundle,
            )

            ev = evaluate_pose_predictions(
                request.ground_truth_source,
                request.predictions_source,
                pose_schema=request.pose_schema,
                pcutoff=float(request.pcutoff),
                oks_sigma=float(request.oks_sigma),
            )
            eval_report_dict = ev.to_dict()
            ev_artifacts = write_pose_eval_report_bundle(ev, out_dir / "pose_eval")
            for k in ("per_keypoint_csv", "worst_frames_csv"):
                if ev_artifacts.get(k):
                    csv_paths.append(str(ev_artifacts[k]))
        except Exception as exc:
            warnings_list.append(f"Pose evaluation failed: {exc}")
    elif val_eval_saved is not None:
        eval_report_dict = val_eval_saved

    # Tracking CSV evaluation if provided
    if request.predictions_source and request.tracking_csv_path:
        try:
            from annolid.annotation.pose_interop.converters import read_pose_dataset
            from annolid.pose.temporal import evaluate_pose_tracking_vs_csv

            pred_ds = read_pose_dataset(
                request.predictions_source, pose_schema=request.pose_schema
            )
            tracking_eval = evaluate_pose_tracking_vs_csv(
                pred_ds, request.tracking_csv_path
            )
        except Exception as exc:
            warnings_list.append(f"Tracking CSV evaluation failed: {exc}")

    # Kinematics summary on predictions
    if request.include_kinematics and request.predictions_source:
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin = analyze_pose_kinematics(
                request.predictions_source,
                pose_schema=request.pose_schema,
                fps=float(request.fps or 30.0),
            )
            kinematics_dict = kin.to_dict()
            kin_artifacts = write_pose_kinematics_bundle(kin, out_dir / "kinematics")
            for p_str in kin_artifacts.values():
                if str(p_str).lower().endswith(".csv"):
                    csv_paths.append(str(p_str))
        except Exception as exc:
            warnings_list.append(f"Kinematics skipped: {exc}")

    # Benchmark JSON if provided
    if request.benchmark_json_path:
        bp = Path(request.benchmark_json_path).expanduser().resolve()
        if bp.is_file():
            try:
                bdata = json.loads(bp.read_text(encoding="utf-8"))
                if isinstance(bdata, dict) and isinstance(bdata.get("entries"), list):
                    benchmark_entries = list(bdata["entries"])
            except Exception as exc:
                warnings_list.append(f"Benchmark JSON parse failed: {exc}")

    # Assemble executive KPIs
    cfg_dict = (train_summary or {}).get("config") or {}
    kpis: Dict[str, Any] = {
        "backbone": cfg_dict.get("backbone") or "n/a",
        "mode": cfg_dict.get("mode") or "n/a",
        "input_size": cfg_dict.get("input_size"),
        "num_parameters": (train_summary or {}).get("num_parameters"),
        "epochs_trained": (train_summary or {}).get("epochs_trained"),
        "train_seconds": (train_summary or {}).get("train_seconds"),
        "best_val_rmse_px": (train_summary or {}).get("best_val_rmse_px"),
        "inference_fps": (infer_summary or {}).get("fps")
        or (eval_report_dict or {}).get("val_fps_b1"),
        "rmse_px": (eval_report_dict or {}).get("rmse_px"),
        "p50_px": (eval_report_dict or {}).get("p50_px"),
        "p95_px": (eval_report_dict or {}).get("p95_px"),
        "oks_map": (eval_report_dict or {}).get("oks_map"),
        "oks_ap50": (eval_report_dict or {}).get("oks_ap50"),
        "keypoint_f1": (eval_report_dict or {}).get("keypoint_f1"),
        "swap_rate": (eval_report_dict or {}).get("swap_rate"),
        "id_switches": (tracking_eval or {}).get("id_switches"),
    }

    # Write per-keypoint summary CSV directly in report root if present
    per_kp_rows = list((eval_report_dict or {}).get("per_keypoint") or [])
    if per_kp_rows:
        kp_csv = out_dir / "per_keypoint_metrics.csv"
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "keypoint",
                "matched",
                "gt",
                "recall",
                "rmse_px",
                "p50_px",
                "p90_px",
                "p95_px",
            ]
        )
        for r in per_kp_rows:
            w.writerow(
                [
                    r.get("keypoint"),
                    r.get("matched_count"),
                    r.get("gt_count"),
                    r.get("recall"),
                    r.get("rmse_px"),
                    r.get("p50_px"),
                    r.get("p90_px"),
                    r.get("p95_px"),
                ]
            )
        atomic_write_text(kp_csv, buf.getvalue(), encoding="utf-8")
        csv_paths.append(str(kp_csv))

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "title": request.title,
        "generated_at": generated_at,
        "kpis": kpis,
        "train_summary": train_summary,
        "inference_summary": infer_summary,
        "evaluation": eval_report_dict,
        "tracking_evaluation": tracking_eval,
        "kinematics": kinematics_dict,
        "benchmark_entries": benchmark_entries,
        "warnings": warnings_list,
    }
    json_path = out_dir / "fastpose_report.json"
    atomic_write_json(json_path, payload, indent=2)

    # Build Markdown report
    md_lines = [
        f"# {request.title}",
        "",
        f"*Generated by Annolid FastPose Studio on {generated_at}*",
        "",
        "## Executive Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Backbone / Mode | `{kpis['backbone']}` / `{kpis['mode']}` |",
        f"| Parameters | `{kpis['num_parameters']:,}` |"
        if isinstance(kpis.get("num_parameters"), int)
        else "| Parameters | n/a |",
        f"| Training Time | {_fmt_opt(kpis.get('train_seconds'), 1, ' s')} |",
        f"| Inference Throughput | {_fmt_opt(kpis.get('inference_fps'), 1, ' FPS')} |",
        f"| Euclidean RMSE | {_fmt_opt(kpis.get('rmse_px'), 2, ' px')} |",
        f"| Median / p95 Error | {_fmt_opt(kpis.get('p50_px'), 2, ' px')} / {_fmt_opt(kpis.get('p95_px'), 2, ' px')} |",
        f"| OKS mAP / AP50 | {_fmt_opt(kpis.get('oks_map'), 3)} / {_fmt_opt(kpis.get('oks_ap50'), 3)} |",
        f"| Keypoint F1 | {_fmt_opt(kpis.get('keypoint_f1'), 3)} |",
        f"| L/R Swap Rate | {_fmt_opt((kpis['swap_rate'] * 100.0) if kpis.get('swap_rate') is not None else None, 2, '%')} |",
    ]
    if tracking_eval:
        md_lines.extend(
            [
                "",
                "## Temporal Tracking Evaluation",
                "",
                f"- Frames evaluated: **{tracking_eval.get('frames_evaluated', 0)}**",
                f"- Detection recall: **{_fmt_opt((tracking_eval.get('detection_recall') or 0.0) * 100.0, 1, '%')}**",
                f"- Centroid RMSE / p50: **{_fmt_opt(tracking_eval.get('centroid_rmse_px'), 2, ' px')}** / **{_fmt_opt(tracking_eval.get('centroid_p50_px'), 2, ' px')}**",
                f"- ID switches: **{tracking_eval.get('id_switches', 0)}**",
            ]
        )
    if per_kp_rows:
        md_lines.extend(
            [
                "",
                "## Per-Keypoint Localization Accuracy",
                "",
                "| Keypoint | Matched | Recall | RMSE (px) | p50 (px) | p90 (px) | p95 (px) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in per_kp_rows:
            rec = r.get("recall")
            md_lines.append(
                f"| `{r.get('keypoint')}` | {r.get('matched_count')}/{r.get('gt_count')} | "
                f"{_fmt_opt(rec * 100.0 if rec is not None else None, 1, '%')} | "
                f"{_fmt_opt(r.get('rmse_px'), 2)} | {_fmt_opt(r.get('p50_px'), 2)} | "
                f"{_fmt_opt(r.get('p90_px'), 2)} | {_fmt_opt(r.get('p95_px'), 2)} |"
            )
    if benchmark_entries:
        md_lines.extend(
            [
                "",
                "## Head-to-Head Model Benchmark",
                "",
                "| Model | Backend | Params | FPS (b1) | RMSE (px) | OKS mAP | AP50 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for e in benchmark_entries:
            md_lines.append(
                f"| {e.get('model_name')} | `{e.get('backend')}` | "
                f"{int(e.get('num_parameters') or 0):,} | {_fmt_opt(e.get('fps_b1'), 1)} | "
                f"{_fmt_opt(e.get('rmse_px'), 2)} | {_fmt_opt(e.get('oks_map'), 3)} | "
                f"{_fmt_opt(e.get('oks_ap50'), 3)} |"
            )
    kin_rows = list((kinematics_dict or {}).get("keypoint_kinematics") or [])
    if kin_rows:
        md_lines.extend(
            [
                "",
                "## Pose Kinematics Summary",
                "",
                "| Instance | Keypoint | Mean Speed (px/s) | Max Speed (px/s) | Path Length (px) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for r in kin_rows[:24]:
            md_lines.append(
                f"| {r.get('instance', '')} | `{r.get('keypoint', '')}` | "
                f"{_fmt_opt(r.get('mean_speed_px_s'), 1)} | "
                f"{_fmt_opt(r.get('max_speed_px_s'), 1)} | "
                f"{_fmt_opt(r.get('total_distance_px'), 1)} |"
            )

    md_text = "\n".join(md_lines) + "\n"
    md_path = out_dir / "fastpose_report.md"
    atomic_write_text(md_path, md_text, encoding="utf-8")

    # Build self-contained HTML5 report with inline SVG charts
    train_svg = _render_training_curve_svg((train_summary or {}).get("history") or ())
    kp_svg = _render_per_keypoint_bar_svg(per_kp_rows)
    bench_svg = _render_benchmark_bar_svg(benchmark_entries)

    def _card(label: str, value: str, sub: str = "") -> str:
        return (
            '<div class="card">'
            f'<div class="card-label">{_html.escape(label)}</div>'
            f'<div class="card-val">{_html.escape(value)}</div>'
            + (f'<div class="card-sub">{_html.escape(sub)}</div>' if sub else "")
            + "</div>"
        )

    cards_html = "".join(
        [
            _card(
                "Backbone",
                str(kpis["backbone"]),
                f"mode={kpis['mode']}",
            ),
            _card(
                "Inference Speed",
                _fmt_opt(kpis.get("inference_fps"), 1, " FPS"),
                f"train={_fmt_opt(kpis.get('train_seconds'), 1, ' s')}",
            ),
            _card(
                "Euclidean RMSE",
                _fmt_opt(kpis.get("rmse_px"), 2, " px"),
                f"p50={_fmt_opt(kpis.get('p50_px'), 2)} · p95={_fmt_opt(kpis.get('p95_px'), 2)}",
            ),
            _card(
                "OKS mAP / AP50",
                f"{_fmt_opt(kpis.get('oks_map'), 3)} / {_fmt_opt(kpis.get('oks_ap50'), 3)}",
                f"KP F1={_fmt_opt(kpis.get('keypoint_f1'), 3)}",
            ),
            _card(
                "L/R Swap Rate",
                _fmt_opt(
                    kpis["swap_rate"] * 100.0
                    if kpis.get("swap_rate") is not None
                    else None,
                    2,
                    "%",
                ),
                f"ID sw={kpis['id_switches']}"
                if kpis.get("id_switches") is not None
                else "",
            ),
        ]
    )

    kp_table_html = ""
    if per_kp_rows:
        rows_tr = []
        for r in per_kp_rows:
            rec = r.get("recall")
            rows_tr.append(
                "<tr>"
                f"<td><code>{_html.escape(str(r.get('keypoint')))}</code></td>"
                f"<td>{r.get('matched_count')}/{r.get('gt_count')}</td>"
                f"<td>{_fmt_opt(rec * 100.0 if rec is not None else None, 1, '%')}</td>"
                f"<td>{_fmt_opt(r.get('rmse_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p50_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p90_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p95_px'), 2)}</td>"
                "</tr>"
            )
        kp_table_html = (
            "<h2>Per-Keypoint Accuracy</h2>"
            + kp_svg
            + "<table><thead><tr><th>Keypoint</th><th>Matched</th><th>Recall</th>"
            "<th>RMSE (px)</th><th>p50</th><th>p90</th><th>p95</th></tr></thead>"
            f"<tbody>{''.join(rows_tr)}</tbody></table>"
        )

    bench_html = ""
    if benchmark_entries:
        brows = []
        for e in benchmark_entries:
            brows.append(
                "<tr>"
                f"<td>{_html.escape(str(e.get('model_name')))}</td>"
                f"<td><code>{_html.escape(str(e.get('backend')))}</code></td>"
                f"<td>{int(e.get('num_parameters') or 0):,}</td>"
                f"<td>{_fmt_opt(e.get('fps_b1'), 1)}</td>"
                f"<td>{_fmt_opt(e.get('rmse_px'), 2)}</td>"
                f"<td>{_fmt_opt(e.get('oks_map'), 3)}</td>"
                f"<td>{_fmt_opt(e.get('oks_ap50'), 3)}</td>"
                "</tr>"
            )
        bench_html = (
            "<h2>Model Benchmark Comparison</h2>"
            + bench_svg
            + "<table><thead><tr><th>Model</th><th>Backend</th><th>Params</th>"
            "<th>FPS (b1)</th><th>RMSE (px)</th><th>OKS mAP</th><th>AP50</th></tr></thead>"
            f"<tbody>{''.join(brows)}</tbody></table>"
        )

    kin_html = ""
    if kin_rows:
        krows = []
        for r in kin_rows[:24]:
            krows.append(
                "<tr>"
                f"<td>{_html.escape(str(r.get('instance', '')))}</td>"
                f"<td><code>{_html.escape(str(r.get('keypoint', '')))}</code></td>"
                f"<td>{_fmt_opt(r.get('mean_speed_px_s'), 1)}</td>"
                f"<td>{_fmt_opt(r.get('max_speed_px_s'), 1)}</td>"
                f"<td>{_fmt_opt(r.get('total_distance_px'), 1)}</td>"
                "</tr>"
            )
        kin_html = (
            "<h2>Pose Kinematics Summary</h2>"
            "<table><thead><tr><th>Instance</th><th>Keypoint</th>"
            "<th>Mean Speed (px/s)</th><th>Max Speed (px/s)</th>"
            "<th>Total Path (px)</th></tr></thead>"
            f"<tbody>{''.join(krows)}</tbody></table>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(request.title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 28px; }}
  .container {{ max-width: 960px; margin: 0 auto; background: #fff; padding: 28px 34px; border-radius: 12px; box-shadow: 0 2px 12px rgba(15,23,42,0.06); }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #0f172a; border-bottom: 3px solid #0d9488; padding-bottom: 8px; }}
  h2 {{ margin-top: 26px; font-size: 16px; color: #0f766e; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 16px 0 22px; }}
  .card {{ background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px; padding: 12px 14px; }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #0f766e; font-weight: 700; }}
  .card-val {{ font-size: 19px; font-weight: 800; color: #0f172a; margin-top: 4px; }}
  .card-sub {{ font-size: 11px; color: #475569; margin-top: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <h1>{_html.escape(request.title)}</h1>
  <div class="meta">Generated by Annolid FastPose Studio · {_html.escape(generated_at)}</div>
  <div class="cards">{cards_html}</div>
  {"<h2>Training Convergence</h2>" + train_svg if train_svg else ""}
  {kp_table_html}
  {bench_html}
  {kin_html}
</div>
</body>
</html>
"""
    html_path = out_dir / "fastpose_report.html"
    atomic_write_text(html_path, html_doc, encoding="utf-8")

    return FastPoseStudioReportOutcome(
        output_dir=str(out_dir),
        html_path=str(html_path),
        markdown_path=str(md_path),
        json_path=str(json_path),
        csv_paths=tuple(csv_paths),
        kpis=kpis,
        markdown_preview=md_text,
        warnings=tuple(warnings_list),
    )
