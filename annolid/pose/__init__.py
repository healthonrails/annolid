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
    "FastPoseNet",
    "FastPoseLoss",
    "FastPoseTrainConfig",
    "FastPoseTrainResult",
    "FastPosePredictor",
    "train_fastpose",
    "export_fastpose_onnx",
    "generate_synthetic_pose_dataset",
    "run_pose_benchmark",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FASTPOSE_VARIANTS": ("annolid.pose.model", "FASTPOSE_VARIANTS"),
    "FastPoseConfig": ("annolid.pose.model", "FastPoseConfig"),
    "FastPoseNet": ("annolid.pose.model", "FastPoseNet"),
    "FastPoseLoss": ("annolid.pose.losses", "FastPoseLoss"),
    "FastPoseTrainConfig": ("annolid.pose.trainer", "FastPoseTrainConfig"),
    "FastPoseTrainResult": ("annolid.pose.trainer", "FastPoseTrainResult"),
    "train_fastpose": ("annolid.pose.trainer", "train_fastpose"),
    "FastPosePredictor": ("annolid.pose.predictor", "FastPosePredictor"),
    "export_fastpose_onnx": ("annolid.pose.export", "export_fastpose_onnx"),
    "generate_synthetic_pose_dataset": (
        "annolid.pose.synthetic",
        "generate_synthetic_pose_dataset",
    ),
    "run_pose_benchmark": ("annolid.pose.benchmark", "run_pose_benchmark"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
