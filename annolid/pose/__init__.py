"""Annolid FastPose: high-speed, sub-pixel single- and multi-animal pose estimation.

This package keeps top-level imports lean (PEP 562 lazy loading) so core Annolid
entrypoints remain importable without optional ``torch`` / ``onnxruntime`` extras.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "FASTPOSE_VARIANTS",
    "FastPoseConfig",
    "TrueRepConv3x3",
    "FastPoseNet",
    "FastPoseLoss",
    "teacher_udp_flip_tta_forward",
    "compute_fastpose_kd_loss",
    "FastPoseTrainConfig",
    "FastPoseTrainResult",
    "FastPosePredictor",
    "train_fastpose",
    "export_fastpose_onnx",
    "quantize_fastpose_onnx_int8",
    "letterbox_and_normalize_batch_rgb",
    "load_video_pose_samples",
    "split_pose_samples_temporal",
    "recommend_input_size",
    "VALID_PREPROCESS_MODES",
    "preprocess_rgb_for_fastpose",
    "extract_pose_appearance_features",
    "extract_video_pose_appearance_features",
    "pose_appearance_distance",
    "link_pose_tracks_hungarian",
    "correct_pose_heading_flips_viterbi",
    "smooth_pose_dataset_temporal",
    "FastPoseQATConfig",
    "FastPoseQATResult",
    "apply_cross_layer_equalization",
    "measure_max_hidden_activation",
    "finetune_fastpose_qat",
    "evaluate_pose_tracking_vs_csv",
    "compute_pose_jitter_score",
    "compute_convex_hull_area_stability",
    "compute_keypoint_drop_rate",
    "DEFAULT_TOPVIEW_MOUSE_ALIASES",
    "TOPVIEW_MOUSE_27_KEYPOINTS",
    "canonicalize_keypoint_name",
    "load_panoptic_coco_samples",
    "project_samples_to_vocabulary",
    "compute_balanced_group_weights",
    "match_keypoint_vocabulary",
    "load_fastpose_init_weights",
    "build_memory_replay_samples",
    "adapt_fastpose_to_video",
    "TopDownPoseConfig",
    "TopDownTrainConfig",
    "TopDownTrainResult",
    "TopDownPoseNet",
    "TopDownPosePredictor",
    "CascadePosePredictor",
    "train_topdown_pose",
    "export_topdown_onnx",
    "quantize_topdown_onnx_int8",
    "distill_panoptic_samples_from_topdown",
    "generate_synthetic_pose_dataset",
    "run_pose_benchmark",
    "run_real_video_benchmark",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FASTPOSE_VARIANTS": ("annolid.pose.model", "FASTPOSE_VARIANTS"),
    "FastPoseConfig": ("annolid.pose.model", "FastPoseConfig"),
    "TrueRepConv3x3": ("annolid.pose.model", "TrueRepConv3x3"),
    "FastPoseNet": ("annolid.pose.model", "FastPoseNet"),
    "FastPoseLoss": ("annolid.pose.losses", "FastPoseLoss"),
    "teacher_udp_flip_tta_forward": (
        "annolid.pose.losses",
        "teacher_udp_flip_tta_forward",
    ),
    "compute_fastpose_kd_loss": ("annolid.pose.losses", "compute_fastpose_kd_loss"),
    "FastPoseTrainConfig": ("annolid.pose.trainer", "FastPoseTrainConfig"),
    "FastPoseTrainResult": ("annolid.pose.trainer", "FastPoseTrainResult"),
    "train_fastpose": ("annolid.pose.trainer", "train_fastpose"),
    "FastPosePredictor": ("annolid.pose.predictor", "FastPosePredictor"),
    "export_fastpose_onnx": ("annolid.pose.export", "export_fastpose_onnx"),
    "quantize_fastpose_onnx_int8": (
        "annolid.pose.export",
        "quantize_fastpose_onnx_int8",
    ),
    "letterbox_and_normalize_batch_rgb": (
        "annolid.pose.dataset",
        "letterbox_and_normalize_batch_rgb",
    ),
    "load_video_pose_samples": ("annolid.pose.dataset", "load_video_pose_samples"),
    "split_pose_samples_temporal": (
        "annolid.pose.dataset",
        "split_pose_samples_temporal",
    ),
    "recommend_input_size": ("annolid.pose.dataset", "recommend_input_size"),
    "VALID_PREPROCESS_MODES": ("annolid.pose.dataset", "VALID_PREPROCESS_MODES"),
    "preprocess_rgb_for_fastpose": (
        "annolid.pose.dataset",
        "preprocess_rgb_for_fastpose",
    ),
    "extract_pose_appearance_features": (
        "annolid.pose.temporal",
        "extract_pose_appearance_features",
    ),
    "extract_video_pose_appearance_features": (
        "annolid.pose.temporal",
        "extract_video_pose_appearance_features",
    ),
    "pose_appearance_distance": (
        "annolid.pose.temporal",
        "pose_appearance_distance",
    ),
    "link_pose_tracks_hungarian": (
        "annolid.pose.temporal",
        "link_pose_tracks_hungarian",
    ),
    "FastPoseQATConfig": ("annolid.pose.qat", "FastPoseQATConfig"),
    "FastPoseQATResult": ("annolid.pose.qat", "FastPoseQATResult"),
    "apply_cross_layer_equalization": (
        "annolid.pose.qat",
        "apply_cross_layer_equalization",
    ),
    "measure_max_hidden_activation": (
        "annolid.pose.qat",
        "measure_max_hidden_activation",
    ),
    "finetune_fastpose_qat": ("annolid.pose.qat", "finetune_fastpose_qat"),
    "correct_pose_heading_flips_viterbi": (
        "annolid.pose.temporal",
        "correct_pose_heading_flips_viterbi",
    ),
    "smooth_pose_dataset_temporal": (
        "annolid.pose.temporal",
        "smooth_pose_dataset_temporal",
    ),
    "evaluate_pose_tracking_vs_csv": (
        "annolid.pose.temporal",
        "evaluate_pose_tracking_vs_csv",
    ),
    "compute_pose_jitter_score": (
        "annolid.pose.temporal",
        "compute_pose_jitter_score",
    ),
    "compute_convex_hull_area_stability": (
        "annolid.pose.temporal",
        "compute_convex_hull_area_stability",
    ),
    "compute_keypoint_drop_rate": (
        "annolid.pose.temporal",
        "compute_keypoint_drop_rate",
    ),
    "DEFAULT_TOPVIEW_MOUSE_ALIASES": (
        "annolid.pose.panoptic",
        "DEFAULT_TOPVIEW_MOUSE_ALIASES",
    ),
    "TOPVIEW_MOUSE_27_KEYPOINTS": (
        "annolid.pose.panoptic",
        "TOPVIEW_MOUSE_27_KEYPOINTS",
    ),
    "canonicalize_keypoint_name": (
        "annolid.pose.panoptic",
        "canonicalize_keypoint_name",
    ),
    "load_panoptic_coco_samples": (
        "annolid.pose.panoptic",
        "load_panoptic_coco_samples",
    ),
    "project_samples_to_vocabulary": (
        "annolid.pose.panoptic",
        "project_samples_to_vocabulary",
    ),
    "compute_balanced_group_weights": (
        "annolid.pose.panoptic",
        "compute_balanced_group_weights",
    ),
    "match_keypoint_vocabulary": (
        "annolid.pose.panoptic",
        "match_keypoint_vocabulary",
    ),
    "load_fastpose_init_weights": (
        "annolid.pose.panoptic",
        "load_fastpose_init_weights",
    ),
    "build_memory_replay_samples": (
        "annolid.pose.panoptic",
        "build_memory_replay_samples",
    ),
    "adapt_fastpose_to_video": (
        "annolid.pose.panoptic",
        "adapt_fastpose_to_video",
    ),
    "TopDownPoseConfig": ("annolid.pose.hrnet", "TopDownPoseConfig"),
    "TopDownTrainConfig": ("annolid.pose.hrnet", "TopDownTrainConfig"),
    "TopDownTrainResult": ("annolid.pose.hrnet", "TopDownTrainResult"),
    "TopDownPoseNet": ("annolid.pose.hrnet", "TopDownPoseNet"),
    "TopDownPosePredictor": ("annolid.pose.hrnet", "TopDownPosePredictor"),
    "CascadePosePredictor": ("annolid.pose.hrnet", "CascadePosePredictor"),
    "train_topdown_pose": ("annolid.pose.hrnet", "train_topdown_pose"),
    "export_topdown_onnx": ("annolid.pose.hrnet", "export_topdown_onnx"),
    "quantize_topdown_onnx_int8": ("annolid.pose.hrnet", "quantize_topdown_onnx_int8"),
    "distill_panoptic_samples_from_topdown": (
        "annolid.pose.hrnet",
        "distill_panoptic_samples_from_topdown",
    ),
    "generate_synthetic_pose_dataset": (
        "annolid.pose.synthetic",
        "generate_synthetic_pose_dataset",
    ),
    "run_pose_benchmark": ("annolid.pose.benchmark", "run_pose_benchmark"),
    "run_real_video_benchmark": (
        "annolid.pose.benchmark",
        "run_real_video_benchmark",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
