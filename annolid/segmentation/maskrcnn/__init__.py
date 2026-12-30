"""Torchvision Mask R-CNN & Keypoint R-CNN package with PEP 562 lazy exports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "AnnolidCocoDataset": (
        "annolid.segmentation.maskrcnn.coco_dataset",
        "AnnolidCocoDataset",
    ),
    "AnnolidCocoKeypointDataset": (
        "annolid.segmentation.maskrcnn.coco_dataset",
        "AnnolidCocoKeypointDataset",
    ),
    "BaseRCNNTBLogger": (
        "annolid.segmentation.maskrcnn.tb_logger",
        "BaseRCNNTBLogger",
    ),
    "KeypointAugmentTransform": (
        "annolid.segmentation.maskrcnn.coco_dataset",
        "KeypointAugmentTransform",
    ),
    "KeypointRCNNTBLogger": (
        "annolid.segmentation.maskrcnn.keypoint_rcnn_train",
        "KeypointRCNNTBLogger",
    ),
    "KeypointSegmentor": (
        "annolid.segmentation.maskrcnn.keypoint_rcnn_train",
        "KeypointSegmentor",
    ),
    "MaskRCNNTBLogger": (
        "annolid.segmentation.maskrcnn.detectron2_train",
        "MaskRCNNTBLogger",
    ),
    "Segmentor": (
        "annolid.segmentation.maskrcnn.detectron2_train",
        "Segmentor",
    ),
    "atomic_torch_save": (
        "annolid.segmentation.maskrcnn.model",
        "atomic_torch_save",
    ),
    "build_keypoint_rcnn_model": (
        "annolid.segmentation.maskrcnn.model",
        "build_keypoint_rcnn_model",
    ),
    "build_maskrcnn_model": (
        "annolid.segmentation.maskrcnn.model",
        "build_maskrcnn_model",
    ),
    "get_maskrcnn_model": (
        "annolid.segmentation.maskrcnn.model",
        "get_maskrcnn_model",
    ),
    "normalize_maskrcnn_arch": (
        "annolid.segmentation.maskrcnn.model",
        "normalize_maskrcnn_arch",
    ),
    "predict_coco": (
        "annolid.segmentation.maskrcnn.model",
        "predict_coco",
    ),
    "predict_mask_to_labelme": (
        "annolid.segmentation.maskrcnn.inference",
        "predict_mask_to_labelme",
    ),
}

__all__ = [
    "AnnolidCocoDataset",
    "AnnolidCocoKeypointDataset",
    "BaseRCNNTBLogger",
    "KeypointAugmentTransform",
    "KeypointRCNNTBLogger",
    "KeypointSegmentor",
    "MaskRCNNTBLogger",
    "Segmentor",
    "atomic_torch_save",
    "build_keypoint_rcnn_model",
    "build_maskrcnn_model",
    "get_maskrcnn_model",
    "normalize_maskrcnn_arch",
    "predict_coco",
    "predict_mask_to_labelme",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
