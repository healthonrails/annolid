"""Presets and typed request/outcome schemas for Annolid FastPose Studio.

Kept strictly free of ML and Qt imports so ``annolid[gui]`` and frozen desktop
bundles remain lean.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "FASTPOSE_PRESETS",
    "FastPoseHardwareSummary",
    "FastPoseModelInfo",
    "FastPoseSourceSummary",
    "FastPoseStudioBenchmarkOutcome",
    "FastPoseStudioBenchmarkRequest",
    "FastPoseStudioExportOutcome",
    "FastPoseStudioInferOutcome",
    "FastPoseStudioInferRequest",
    "FastPoseStudioProcessOutcome",
    "FastPoseStudioProcessRequest",
    "FastPoseStudioTrainOutcome",
    "FastPoseStudioTrainRequest",
    "_IMAGE_EXTS",
    "_VIDEO_EXTS",
]

_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

FASTPOSE_PRESETS: Dict[str, Dict[str, Any]] = {
    "single_cpu_fast": {
        "label": "Single Animal — Fastest CPU v4 (ShuffleNetV2 Compact + INT8)",
        "backbone": "shufflenet_v2",
        "variant": "nano",
        "pretrained": True,
        "mode": "single",
        "input_size": "192x192",
        "epochs": 25,
        "batch_size": 16,
        "lr": 2.0e-3,
        "use_sppf": False,
        "kp_stride": 2,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "head_act": "relu",
        "use_repvgg_heads": True,
        "compact_heads": True,
        "single_v4_loss": True,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.25,
        "bg_washout_prob": 0.0,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "0.35M params, 0.73 MB INT8, 279–303 FPS pure CPU; compact ReLU RepVGG + conflict-free v4 single-animal head.",
    },
    "single_v4_accuracy": {
        "label": "Single Animal — Peak Accuracy v4 (ResNet-18 Compact + INT8)",
        "backbone": "resnet18",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "192x256",
        "epochs": 30,
        "batch_size": 16,
        "lr": 2.0e-3,
        "use_sppf": False,
        "kp_stride": 2,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "head_act": "relu",
        "use_repvgg_heads": True,
        "compact_heads": True,
        "single_v4_loss": True,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.25,
        "bg_washout_prob": 0.0,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "2.99M params, 2.98 MB INT8, 165–167 FPS pure CPU; 73.4% INT8 OFT-13KP OKS (75.5% PCK) for arenas with >=10% animal span.",
    },
    "multi_v4_hrnet": {
        "label": "Multi-Animal — Peak Accuracy v4 (HRNet-W18s s32 + RepVGG + INT8)",
        "backbone": "hrnet_w18_small_v2",
        "variant": "small",
        "pretrained": True,
        "mode": "multi",
        "input_size": "auto",
        "epochs": 25,
        "batch_size": 16,
        "lr": 2.0e-3,
        "use_sppf": False,
        "kp_stride": 4,
        "fuse_hrnet_s32": True,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "kp_offset_max": 1.55,
        "predict_scale": True,
        "center_mode": "anatomical_centroid",
        "scale_normalized_loss": True,
        "oks_weight": 1.0,
        "scale_weight": 0.25,
        "head_act": "silu",
        "use_repvgg_heads": True,
        "compact_heads": False,
        "single_v4_loss": False,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.15,
        "bg_washout_prob": 0.08,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "4.28M params, 4.83 MB INT8, 85–92 FPS pure CPU; 63.2% MARS N=200 OKS (83.6% PCK) with HRNet s32 fusion + white-coat PolInv.",
    },
    "multi_peak_accuracy": {
        "label": "Multi-Animal — Fast Balanced v4 (ResNet-18 RepVGG + INT8)",
        "backbone": "resnet18",
        "variant": "small",
        "pretrained": True,
        "mode": "multi",
        "input_size": "auto",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.0e-3,
        "use_sppf": False,
        "kp_stride": 4,
        "fuse_hrnet_s32": False,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "kp_offset_max": 1.55,
        "predict_scale": True,
        "center_mode": "anatomical_centroid",
        "scale_normalized_loss": True,
        "oks_weight": 1.0,
        "scale_weight": 0.25,
        "head_act": "silu",
        "use_repvgg_heads": True,
        "compact_heads": False,
        "single_v4_loss": False,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.15,
        "bg_washout_prob": 0.08,
        "export_onnx": True,
        "quantize_int8": True,
        "note": "3.22M params, 3.22 MB INT8, 129–135 FPS pure CPU; O(1) multi-animal localization with Scale-OKS + polarity invariance.",
    },
    "insect_compact": {
        "label": "Ultra-Compact Edge — MobileNetV3-Small (CLE+QAT Ready)",
        "backbone": "mobilenet_v3_small",
        "variant": "small",
        "pretrained": True,
        "mode": "single",
        "input_size": "auto",
        "epochs": 30,
        "batch_size": 16,
        "lr": 2.0e-3,
        "use_sppf": False,
        "kp_stride": 2,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "head_act": "relu",
        "use_repvgg_heads": True,
        "compact_heads": True,
        "single_v4_loss": True,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.0,
        "bg_washout_prob": 0.0,
        "export_onnx": True,
        "quantize_int8": False,
        "note": "0.34M params; run 12-ep leaf-head-protected CLE + STE QAT A8W8 (Tab 3 / quantize-pose) for 0.57 MB @ 271–306 FPS CPU.",
    },
    "offline_scratch": {
        "label": "Offline Scratch — Zero Downloads (RepRes-nano v4)",
        "backbone": "repres",
        "variant": "nano",
        "pretrained": False,
        "mode": "auto",
        "input_size": "auto",
        "epochs": 35,
        "batch_size": 16,
        "lr": 2.5e-3,
        "use_sppf": True,
        "kp_stride": 2,
        "subpixel_mode": "dark",
        "unbiased_gaussian": True,
        "head_act": "silu",
        "use_repvgg_heads": True,
        "compact_heads": False,
        "single_v4_loss": False,
        "adaptive_ema": True,
        "polarity_invert_prob": 0.0,
        "bg_washout_prob": 0.0,
        "export_onnx": True,
        "quantize_int8": False,
        "note": "1.7–1.8M BN-fused dense 3x3 RepRes with v4 DARK + adaptive EMA; requires zero internet downloads.",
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
    median_animal_span_frac: Optional[float] = None
    regime_recommendation: str = ""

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
    subpixel_mode: str = "centroid"
    use_repvgg_heads: bool = False
    compact_heads: bool = False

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
    exclude_heads_only_int8: bool = True
    run_val_eval: bool = True
    preprocess_mode: str = "standard"
    anisotropic_scale_jitter: float = 0.0
    local_contrast_prob: float = 0.0
    # FastPose v3 geometry, scale-OKS, and polarity-invariance options:
    kp_stride: Optional[int] = None
    kp_offset_max: float = 1.55
    predict_scale: bool = False
    fuse_hrnet_s32: bool = False
    subpixel_mode: str = "dark"
    unbiased_gaussian: bool = True
    center_mode: str = "bbox"
    scale_normalized_loss: bool = False
    oks_weight: float = 0.0
    scale_weight: float = 0.0
    select_best_on_val: bool = True
    polarity_invert_prob: float = 0.0
    bg_washout_prob: float = 0.0
    # FastPose v2.3/v3 continual transfer & panoptic memory replay:
    init_weights: Optional[str] = None
    init_mode: str = "finetune"
    memory_replay: bool = False
    replay_threshold: float = 0.65
    balanced_group_sampling: bool = False
    # FastPose v4 edge heads, adaptive EMA & Flip-TTA distillation:
    head_act: str = "silu"
    use_repvgg_heads: bool = False
    compact_heads: bool = False
    single_v4_loss: bool = False
    adaptive_ema: bool = True
    teacher_weights: Optional[str] = None
    distill_weight: float = 0.5
    distill_cwd_weight: float = 0.5
    distill_flip_tta: bool = True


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
    ort_num_threads: Optional[int] = None
    batch_size: int = 8
    score_threshold: float = 0.25
    center_threshold: float = 0.35
    pose_rescore_alpha: float = 0.25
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
