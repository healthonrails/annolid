"""
Lightweight RAFT optical-flow wrapper using torchvision models.

Usage:
    from annolid.motion.raft_wrapper import RAFTOpticalFlow
    raft = RAFTOpticalFlow(model_type="small", device="cuda")
    flow = raft(prev_frame, curr_frame)  # flow: torch.Tensor (B, 2, H, W)

Notes:
- Requires torch and torchvision>=0.15 with optical_flow models.
- Pads inputs to multiples of 8 (as RAFT expects), then unpads outputs.
- Accepts grayscale or RGB; grayscale is repeated to 3 channels.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F

from annolid.utils.devices import clear_device_cache

try:
    from torchvision.models.optical_flow import (
        raft_large,
        raft_small,
        Raft_Large_Weights,
        Raft_Small_Weights,
    )
except Exception as exc:  # pragma: no cover - optional dependency
    raft_large = raft_small = None
    Raft_Large_Weights = Raft_Small_Weights = None
    _import_error = exc
else:
    _import_error = None

# Torchvision RAFT downsamples by 8x and builds a 4-level correlation pyramid
# requiring feature maps >= 16x16, so padded inputs must be >= 128x128 and
# divisible by 8.
_RAFT_SPATIAL_DIVISOR = 8
_RAFT_MIN_SPATIAL_DIM = 128

_MAX_CACHED_RAFT_MODELS = 4
_RAFT_MODEL_CACHE: OrderedDict[tuple[Any, ...], "RAFTOpticalFlow"] = OrderedDict()
_RAFT_CACHE_LOCK = threading.Lock()


def _normalize_raft_model_type(model_type: str) -> str:
    return "large" if str(model_type or "").strip().lower() == "large" else "small"


def _resolve_raft_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    from annolid.utils.devices import resolve_torch_device

    return resolve_torch_device(device, fallback_to_auto=True, torch_module=torch)


def _normalize_num_flow_updates(num_flow_updates: Optional[int]) -> Optional[int]:
    if num_flow_updates is None:
        return None
    updates = int(num_flow_updates)
    if updates < 1:
        raise ValueError(f"num_flow_updates must be >= 1, got {num_flow_updates!r}")
    return updates


class RAFTOpticalFlow(torch.nn.Module):
    """
    Thin wrapper over torchvision RAFT. Choose ``model_type`` = ``'small'`` (faster)
    or ``'large'`` (higher accuracy). Returns flow as ``(B, 2, H, W)`` torch Tensor.
    """

    def __init__(
        self,
        model_type: str = "small",
        device: Optional[Union[str, torch.device]] = None,
        *,
        num_flow_updates: Optional[int] = None,
        weights_path: Optional[Union[str, Path]] = None,
        pretrained: bool = True,
    ):
        super().__init__()
        if raft_small is None or Raft_Small_Weights is None:
            raise ImportError(
                f"torchvision optical_flow models not available: {_import_error}"
            )

        self.model_type = _normalize_raft_model_type(model_type)
        self.device = _resolve_raft_device(device)
        self.num_flow_updates = _normalize_num_flow_updates(num_flow_updates)
        self.weights_path = (
            str(Path(weights_path).expanduser().resolve())
            if weights_path is not None
            else None
        )
        if self.weights_path is not None and not Path(self.weights_path).is_file():
            raise FileNotFoundError(
                f"RAFT weights checkpoint not found: {self.weights_path}"
            )

        if self.model_type == "large":
            weights_enum = Raft_Large_Weights.DEFAULT
            factory = raft_large
        else:
            weights_enum = Raft_Small_Weights.DEFAULT
            factory = raft_small

        use_tv_weights = (
            weights_enum if (pretrained and self.weights_path is None) else None
        )
        self.model = factory(weights=use_tv_weights, progress=False)
        if self.weights_path is not None:
            from annolid.utils.safe_torch_load import safe_torch_load, unwrap_state_dict

            raw_ckpt = safe_torch_load(self.weights_path, map_location="cpu")
            state_dict = unwrap_state_dict(raw_ckpt, strip_module_prefix=True)
            self.model.load_state_dict(state_dict, strict=True)

        self.model = self.model.to(self.device)
        self.transforms = weights_enum.transforms()
        self.model.eval()

    @staticmethod
    def _normalize_input_tensor(img: torch.Tensor, name: str) -> torch.Tensor:
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)
        if img.dim() != 4:
            raise ValueError(
                f"Expected 2D, 3D, or 4D tensor for RAFT {name}, got {tuple(img.shape)}"
            )
        if img.shape[1] == 1:
            return img.expand(-1, 3, -1, -1)
        if img.shape[1] > 3:
            return img[:, :3]
        if img.shape[1] != 3:
            raise ValueError(
                f"Unsupported channel count for RAFT {name}: {img.shape[1]}"
            )
        return img

    @staticmethod
    def _to_unit_float(img: torch.Tensor) -> torch.Tensor:
        """Convert a single image tensor to sanitized float32 in ``[0, 1]``."""
        if img.dtype == torch.uint8:
            return img.float() * (1.0 / 255.0)
        if hasattr(torch, "uint16") and img.dtype == torch.uint16:
            return img.float() * (1.0 / 65535.0)
        img_f = img.float()
        finite_mask = torch.isfinite(img_f)
        has_nonfinite = not bool(finite_mask.all())
        finite_vals = torch.where(finite_mask, img_f, img_f.new_zeros(()))
        is_255_scale = finite_vals.amax() > 1.5
        if has_nonfinite:
            posinf_fill = torch.where(
                is_255_scale,
                img_f.new_tensor(255.0),
                img_f.new_tensor(1.0),
            )
            img_f = torch.where(
                torch.isposinf(img_f),
                posinf_fill,
                torch.where(finite_mask, img_f, img_f.new_zeros(())),
            )
        scale = torch.where(
            is_255_scale,
            img_f.new_tensor(1.0 / 255.0),
            img_f.new_tensor(1.0),
        )
        return (img_f * scale).clamp(0.0, 1.0)

    @staticmethod
    def _prepare_dtype_for_device(
        img: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """Cast dtypes unsupported on MPS (float64/uint16) before host->device transfer."""
        if device.type == "mps":
            if img.dtype == torch.float64:
                return img.float()
            if hasattr(torch, "uint16") and img.dtype == torch.uint16:
                return img.float() * (1.0 / 65535.0)
        return img

    @classmethod
    def _prepare_pair(
        cls,
        img1: torch.Tensor,
        img2: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img1 = cls._normalize_input_tensor(img1, "img1")
        img2 = cls._normalize_input_tensor(img2, "img2")

        if img1.shape[0] != img2.shape[0] or img1.shape[-2:] != img2.shape[-2:]:
            raise ValueError(
                f"RAFT inputs must match in batch and spatial dimensions, got "
                f"{tuple(img1.shape)} and {tuple(img2.shape)}"
            )
        if img1.shape[-2] <= 0 or img1.shape[-1] <= 0:
            raise ValueError(
                f"RAFT inputs must have positive spatial dimensions, got {tuple(img1.shape)}"
            )

        img1 = cls._prepare_dtype_for_device(img1, device).to(
            device=device, non_blocking=False
        )
        img2 = cls._prepare_dtype_for_device(img2, device).to(
            device=device, non_blocking=False
        )

        # Fast-path: matching uint8 pair passes directly into torchvision's OpticalFlow transform.
        if img1.dtype == torch.uint8 and img2.dtype == torch.uint8:
            return img1, img2

        # Otherwise normalize each tensor independently to sanitized [0, 1] float32 so
        # mixed (float [0,1] + uint8 [0,255]), uint16, integer, or NaN inputs never corrupt each other.
        return cls._to_unit_float(img1), cls._to_unit_float(img2)

    @staticmethod
    def _compute_padding(height: int, width: int) -> tuple[int, int]:
        """Compute right/bottom padding satisfying both 8x divisibility and >=128px minimum."""
        target_h = max(
            _RAFT_MIN_SPATIAL_DIM,
            ((int(height) + _RAFT_SPATIAL_DIVISOR - 1) // _RAFT_SPATIAL_DIVISOR)
            * _RAFT_SPATIAL_DIVISOR,
        )
        target_w = max(
            _RAFT_MIN_SPATIAL_DIM,
            ((int(width) + _RAFT_SPATIAL_DIVISOR - 1) // _RAFT_SPATIAL_DIVISOR)
            * _RAFT_SPATIAL_DIVISOR,
        )
        return target_h - int(height), target_w - int(width)

    @torch.inference_mode()
    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        *,
        num_flow_updates: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            img1, img2: ``(B, C, H, W)``, ``(C, H, W)``, or ``(H, W)`` tensors in ``[0, 1]`` or ``[0, 255]``.
            num_flow_updates: Optional override for RAFT recurrent update steps (``>= 1``).
        Returns:
            flow: ``(B, 2, H, W)`` float32 ``torch.Tensor`` on the same device as the model.
        """
        if self.model.training:
            self.model.eval()
        updates = _normalize_num_flow_updates(
            num_flow_updates if num_flow_updates is not None else self.num_flow_updates
        )
        img1, img2 = self._prepare_pair(img1, img2, self.device)

        # Normalize to [-1, 1] float32 before replicate padding so padding works on all devices.
        img1, img2 = self.transforms(img1, img2)

        original_h, original_w = img1.shape[-2:]
        pad_h, pad_w = self._compute_padding(original_h, original_w)
        if pad_h or pad_w:
            img1 = F.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
            img2 = F.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")

        if updates is not None:
            try:
                flows = self.model(img1, img2, num_flow_updates=updates)
            except TypeError:
                flows = self.model(img1, img2)
        else:
            flows = self.model(img1, img2)
        flow = flows[-1]  # final refined flow

        if pad_h or pad_w:
            flow = flow[:, :, :original_h, :original_w]

        if not torch.isfinite(flow).all():
            flow = torch.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)

        return flow


def get_raft_model(
    model_type: str = "small",
    device: Optional[Union[str, torch.device]] = None,
    *,
    num_flow_updates: Optional[int] = None,
    weights_path: Optional[Union[str, Path]] = None,
) -> RAFTOpticalFlow:
    """Return a cached ``RAFTOpticalFlow`` instance keyed by model variant and resolved device."""
    normalized_type = _normalize_raft_model_type(model_type)
    resolved_device = _resolve_raft_device(device)
    updates = _normalize_num_flow_updates(num_flow_updates)
    resolved_weights = (
        str(Path(weights_path).expanduser().resolve())
        if weights_path is not None
        else None
    )
    if updates is None and resolved_weights is None:
        cache_key: tuple[Any, ...] = (normalized_type, str(resolved_device))
    else:
        cache_key = (
            normalized_type,
            str(resolved_device),
            updates,
            resolved_weights,
        )

    with _RAFT_CACHE_LOCK:
        cached = _RAFT_MODEL_CACHE.get(cache_key)
        if cached is not None:
            _RAFT_MODEL_CACHE.move_to_end(cache_key)
            return cached

    init_kwargs: dict[str, Any] = {}
    if updates is not None:
        init_kwargs["num_flow_updates"] = updates
    if resolved_weights is not None:
        init_kwargs["weights_path"] = resolved_weights
    model = RAFTOpticalFlow(
        model_type=normalized_type, device=resolved_device, **init_kwargs
    )

    evicted_devices: list[torch.device] = []
    with _RAFT_CACHE_LOCK:
        existing = _RAFT_MODEL_CACHE.get(cache_key)
        if existing is not None:
            _RAFT_MODEL_CACHE.move_to_end(cache_key)
            return existing
        _RAFT_MODEL_CACHE[cache_key] = model
        while len(_RAFT_MODEL_CACHE) > _MAX_CACHED_RAFT_MODELS:
            _, evicted = _RAFT_MODEL_CACHE.popitem(last=False)
            evicted_devices.append(evicted.device)

    for evicted_device in evicted_devices:
        clear_device_cache(torch_module=torch, device=evicted_device)
    return model


def clear_raft_model_cache() -> None:
    """Release cached RAFT models and clear accelerator caches."""
    with _RAFT_CACHE_LOCK:
        devices = [model.device for model in _RAFT_MODEL_CACHE.values()]
        _RAFT_MODEL_CACHE.clear()
    for dev in devices:
        clear_device_cache(torch_module=torch, device=dev)


def compute_raft_flow(
    prev_frame: torch.Tensor,
    curr_frame: torch.Tensor,
    model_type: str = "small",
    device: Optional[Union[str, torch.device]] = None,
    *,
    num_flow_updates: Optional[int] = None,
    weights_path: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Compute RAFT flow using a cached model and return ``(B, 2, H, W)`` tensor."""
    get_kwargs: dict[str, Any] = {}
    if weights_path is not None:
        get_kwargs["weights_path"] = weights_path
    raft = get_raft_model(model_type=model_type, device=device, **get_kwargs)
    try:
        with torch.inference_mode():
            if num_flow_updates is not None:
                return raft(prev_frame, curr_frame, num_flow_updates=num_flow_updates)
            return raft(prev_frame, curr_frame)
    except Exception:
        if raft.device.type != "cpu":
            clear_device_cache(torch_module=torch, device=raft.device)
        raise
