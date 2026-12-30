"""Canonical torchvision Mask R-CNN & Keypoint R-CNN model builders and helpers."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Optional

import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as F

from annolid.utils.devices import resolve_torch_device

logger = logging.getLogger(__name__)

__all__ = [
    "atomic_torch_save",
    "build_keypoint_rcnn_model",
    "build_maskrcnn_model",
    "get_maskrcnn_model",
    "normalize_maskrcnn_arch",
    "predict_coco",
]


def normalize_maskrcnn_arch(model_arch: Optional[str]) -> str:
    """Normalize Mask R-CNN architecture aliases to ``resnet50_fpn_v2`` or ``resnet50_fpn``."""
    norm = str(model_arch or "resnet50_fpn_v2").strip().lower()
    if norm in {"resnet50_fpn", "maskrcnn_resnet50_fpn", "v1"}:
        return "resnet50_fpn"
    return "resnet50_fpn_v2"


def atomic_torch_save(payload: Any, path: str | Path) -> Path:
    """Atomically write a PyTorch checkpoint via temp file + ``os.replace``."""
    dst = Path(path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return dst


def _call_torchvision_factory(
    factory: Any, *, weights: Any, pretrained: bool
) -> torch.nn.Module:
    """Invoke a torchvision detection builder across modern and test-stub signatures."""
    if weights is None:
        try:
            return factory(weights=None, weights_backbone=None)
        except TypeError:
            pass
    try:
        return factory(weights=weights)
    except TypeError:
        return factory(pretrained=pretrained)


def _create_base_maskrcnn(*, model_arch: str, pretrained: bool) -> torch.nn.Module:
    resolved = normalize_maskrcnn_arch(model_arch)
    if resolved == "resnet50_fpn":
        try:
            from torchvision.models.detection import (
                MaskRCNN_ResNet50_FPN_Weights,
                maskrcnn_resnet50_fpn,
            )

            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
            return _call_torchvision_factory(
                maskrcnn_resnet50_fpn, weights=weights, pretrained=pretrained
            )
        except ImportError:
            return torchvision.models.detection.maskrcnn_resnet50_fpn(
                pretrained=pretrained
            )
    try:
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_V2_Weights,
            maskrcnn_resnet50_fpn_v2,
        )

        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        return _call_torchvision_factory(
            maskrcnn_resnet50_fpn_v2, weights=weights, pretrained=pretrained
        )
    except ImportError:
        return torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=pretrained)


def _load_compatible_state_dict(
    model: torch.nn.Module, loaded_state: Any
) -> tuple[list[str], list[str], list[str]]:
    """Load matching-shape checkpoint tensors so cross-dataset fine-tuning never crashes."""
    raw_state = (
        loaded_state["model"]
        if isinstance(loaded_state, Mapping) and "model" in loaded_state
        else loaded_state
    )
    if not isinstance(raw_state, Mapping):
        raise ValueError(
            f"Unsupported checkpoint payload type: {type(raw_state).__name__}"
        )
    model_state = model.state_dict()
    filtered: dict[str, Any] = {}
    skipped_shape: list[str] = []
    for key, tensor in raw_state.items():
        if (
            key in model_state
            and hasattr(tensor, "shape")
            and tuple(tensor.shape) != tuple(model_state[key].shape)
        ):
            skipped_shape.append(key)
            continue
        filtered[key] = tensor
    if skipped_shape:
        logger.warning(
            "Skipped %d shape-mismatched checkpoint tensor(s) during model load: %s",
            len(skipped_shape),
            ", ".join(skipped_shape[:8]),
        )
    incompatible = model.load_state_dict(filtered, strict=False)
    return (
        list(getattr(incompatible, "missing_keys", ())),
        list(getattr(incompatible, "unexpected_keys", ())),
        skipped_shape,
    )


def build_maskrcnn_model(
    num_classes: Optional[int] = None,
    *,
    weights: Optional[str | Path | Mapping[str, Any]] = None,
    model_arch: Optional[str] = None,
    num_hidden_layer: int = 256,
    finetuning: bool = True,
    pretrained: bool = True,
) -> torch.nn.Module:
    """Build a torchvision Mask R-CNN model with optional custom heads and checkpoint loading.

    Args:
        num_classes: Number of classes **including background** (required >= 2 when ``finetuning=True``).
        weights: Optional checkpoint path (loaded via ``safe_torch_load``) or preloaded state dict.
        model_arch: ``resnet50_fpn_v2`` (default) or ``resnet50_fpn``. Auto-detected from
            checkpoint metadata when ``model_arch`` is omitted.
        num_hidden_layer: Hidden channels for ``MaskRCNNPredictor``.
        finetuning: Replace COCO box and mask predictor heads for ``num_classes``.
        pretrained: Load COCO-pretrained weights when ``weights`` is ``None``.
    """
    loaded_state: Any = None
    resolved_arch = normalize_maskrcnn_arch(model_arch)
    if weights is not None:
        if isinstance(weights, Mapping):
            loaded_state = weights
        else:
            from annolid.utils.safe_torch_load import safe_torch_load

            loaded_state = safe_torch_load(weights, map_location="cpu")
        if (
            isinstance(loaded_state, Mapping)
            and loaded_state.get("model_arch")
            and not model_arch
        ):
            resolved_arch = normalize_maskrcnn_arch(str(loaded_state["model_arch"]))

    use_pretrained = bool(pretrained) and loaded_state is None
    model = _create_base_maskrcnn(model_arch=resolved_arch, pretrained=use_pretrained)

    if finetuning:
        if num_classes is None or int(num_classes) < 2:
            raise ValueError(
                f"num_classes must be an integer >= 2 (foreground classes + background) when finetuning=True, got {num_classes!r}."
            )
        nc = int(num_classes)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc)

        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask, int(num_hidden_layer), nc
        )

    if loaded_state is not None:
        _load_compatible_state_dict(model, loaded_state)

    return model


def build_keypoint_rcnn_model(
    num_classes: int,
    num_keypoints: int,
    *,
    weights: Optional[str | Path | Mapping[str, Any]] = None,
    pretrained: bool = True,
) -> torch.nn.Module:
    """Build a torchvision Keypoint R-CNN model with custom box & keypoint heads."""
    nc = int(num_classes)
    nk = int(num_keypoints)
    if nc < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes!r}.")
    if nk < 1:
        raise ValueError(f"num_keypoints must be >= 1, got {num_keypoints!r}.")

    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights,
        keypointrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor

    loaded_state: Any = None
    if weights is not None:
        if isinstance(weights, Mapping):
            loaded_state = weights
        else:
            from annolid.utils.safe_torch_load import safe_torch_load

            loaded_state = safe_torch_load(weights, map_location="cpu")

    if loaded_state is None and pretrained:
        model = _call_torchvision_factory(
            keypointrcnn_resnet50_fpn,
            weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1,
            pretrained=True,
        )
    else:
        model = _call_torchvision_factory(
            keypointrcnn_resnet50_fpn,
            weights=None,
            pretrained=False,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc)

    in_features_kp = model.roi_heads.keypoint_predictor.kps_score_lowres.in_channels
    model.roi_heads.keypoint_predictor = KeypointRCNNPredictor(in_features_kp, nk)

    if loaded_state is not None:
        _load_compatible_state_dict(model, loaded_state)

    return model


def get_maskrcnn_model(
    num_classes=None,
    num_hidden_layer=256,
    finetuning=True,
    pretrained: bool = True,
    *,
    model_arch: str = "resnet50_fpn",
):
    """Get a torchvision Mask R-CNN model for finetuning or pretrained COCO inference.

    Defaults to ``resnet50_fpn`` for backward compatibility with legacy callers.
    """
    return build_maskrcnn_model(
        num_classes=num_classes,
        model_arch=model_arch,
        num_hidden_layer=num_hidden_layer,
        finetuning=finetuning,
        pretrained=pretrained,
    )


def predict_coco(
    img,
    device=None,
    *,
    pretrained: bool = True,
    model: Optional[torch.nn.Module] = None,
):
    """Predict with the COCO-pretrained Mask R-CNN model (or a caller-supplied ``model``).

    Args:
        img: ``torch.Tensor`` ``(C, H, W)`` or PIL/NumPy image convertible via ``to_tensor``.
        device: Target torch device or device string (defaults to CUDA if available, else CPU).
        pretrained: Load pretrained weights when constructing a default model.
        model: Optional already-loaded model to reuse across frames without reloading.

    Returns:
        List containing the prediction dict (``boxes``, ``labels``, ``scores``, ``masks``).
    """
    resolved_device = (
        device
        if isinstance(device, torch.device)
        else resolve_torch_device(device, allow_mps=False, torch_module=torch)
    )

    if not isinstance(img, torch.Tensor):
        img = F.to_tensor(img)
    coco_model = (
        model
        if model is not None
        else get_maskrcnn_model(finetuning=False, pretrained=pretrained)
    )
    coco_model.to(resolved_device)
    coco_model.eval()

    with torch.inference_mode():
        return coco_model([img.to(resolved_device)])
