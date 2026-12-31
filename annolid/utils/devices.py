"""Lean PyTorch compute-device resolution and accelerator cache utilities.

Dependency invariant:
    Does not import ``torch`` at module import time so core, GUI, and CLI
    entrypoints remain safe for lean ``annolid[gui]`` and frozen bundles.
"""

from __future__ import annotations

import gc
import logging
import subprocess
from typing import Any

__all__ = [
    "clear_device_cache",
    "get_device",
    "has_gpu",
    "is_mps_available",
    "resolve_device_str",
    "resolve_torch_device",
]

logger = logging.getLogger(__name__)

_STANDARD_DEVICE_PREFIXES = ("cpu", "cuda", "mps", "xpu", "meta")


def _load_torch(torch_module: Any = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        import torch

        return torch
    except Exception:
        return None


def has_gpu() -> bool:
    """Return ``True`` when ``nvidia-smi`` executes cleanly."""
    try:
        subprocess.check_output(["nvidia-smi"], timeout=5)
        return True
    except Exception:
        return False


def is_mps_available(torch_module: Any = None) -> bool:
    """Return ``True`` when PyTorch Apple Silicon MPS backend is available."""
    torch = _load_torch(torch_module)
    if torch is None:
        return False
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def _is_cuda_available(torch_module: Any, index: int | None = None) -> bool:
    if torch_module is None:
        return False
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return False
    if index is None:
        return True
    device_count_fn = getattr(cuda, "device_count", None)
    if not callable(device_count_fn):
        return True
    try:
        count = int(device_count_fn())
    except (TypeError, ValueError, RuntimeError):
        return False
    if count <= 0:
        # Handle environments/tests where cuda.is_available() is patched to True
        # on a host without physical CUDA devices (device_count() == 0).
        return int(index) == 0
    return 0 <= int(index) < count


def get_device(
    *,
    allow_mps: bool = True,
    prefer_cuda_index: bool = False,
    torch_module: Any = None,
) -> str:
    """Return the best available PyTorch device string (``cuda``/``mps``/``cpu``)."""
    torch = _load_torch(torch_module)
    if torch is None:
        return "cpu"
    if _is_cuda_available(torch):
        return "cuda:0" if prefer_cuda_index else "cuda"
    if allow_mps and is_mps_available(torch):
        return "mps"
    return "cpu"


def resolve_device_str(
    requested: Any = None,
    *,
    allow_mps: bool = True,
    prefer_cuda_index: bool = False,
    fallback_to_auto: bool = False,
    fallback_to_cpu: bool = False,
    allow_index_shorthand: bool = False,
    allow_explicit_mps: bool = True,
    torch_module: Any = None,
) -> str:
    """Resolve a requested device specifier into a canonical PyTorch device string.

    Explicit ``"cpu"`` requests are always honored. Auto tokens (``None``,
    ``""``, ``"auto"``, ``"best"``) select the best available accelerator.
    """
    torch = _load_torch(torch_module)

    if requested is None:
        return get_device(
            allow_mps=allow_mps,
            prefer_cuda_index=prefer_cuda_index,
            torch_module=torch,
        )

    raw = str(requested).strip()
    lowered = raw.lower()
    if lowered in ("", "auto", "best"):
        return get_device(
            allow_mps=allow_mps,
            prefer_cuda_index=prefer_cuda_index,
            torch_module=torch,
        )

    if allow_index_shorthand:
        if lowered.isdigit():
            req_idx = int(lowered)
            if _is_cuda_available(torch, index=req_idx):
                return f"cuda:{req_idx}"
            if _is_cuda_available(torch) and (fallback_to_auto or fallback_to_cpu):
                return "cuda:0" if prefer_cuda_index else "cuda"
            if allow_mps and is_mps_available(torch):
                return "mps"
            return "cpu"
        if lowered.startswith("cuda") and ":" not in lowered:
            suffix = lowered[4:]
            if suffix.isdigit():
                raw = f"cuda:{int(suffix)}"
                lowered = raw

    if lowered == "cpu":
        return "cpu"

    if fallback_to_auto or fallback_to_cpu:
        if lowered == "cuda" or lowered.startswith("cuda:"):
            idx: int | None = None
            if ":" in lowered:
                idx_token = lowered.split(":", 1)[1]
                try:
                    idx = int(idx_token)
                except ValueError:
                    idx = -1
            if not _is_cuda_available(torch, idx):
                if fallback_to_auto:
                    return get_device(
                        allow_mps=allow_mps,
                        prefer_cuda_index=prefer_cuda_index,
                        torch_module=torch,
                    )
                return "cpu"
        elif lowered == "mps" or lowered.startswith("mps:"):
            if not (allow_explicit_mps and is_mps_available(torch)):
                if fallback_to_auto:
                    return get_device(
                        allow_mps=allow_mps,
                        prefer_cuda_index=prefer_cuda_index,
                        torch_module=torch,
                    )
                return "cpu"

    if any(
        lowered == prefix or lowered.startswith(f"{prefix}:")
        for prefix in _STANDARD_DEVICE_PREFIXES
    ):
        return lowered
    return raw


def resolve_torch_device(
    requested: Any = None,
    *,
    allow_mps: bool = True,
    prefer_cuda_index: bool = False,
    fallback_to_auto: bool = False,
    fallback_to_cpu: bool = False,
    allow_index_shorthand: bool = False,
    allow_explicit_mps: bool = True,
    fallback_str_without_torch: bool = False,
    torch_module: Any = None,
) -> Any:
    """Resolve a requested device specifier into a ``torch.device``.

    When ``fallback_str_without_torch=True`` and PyTorch is not installed,
    returns ``"cpu"`` instead of raising :class:`ImportError`.
    """
    torch = _load_torch(torch_module)
    if torch is None:
        if fallback_str_without_torch:
            return "cpu"
        raise ImportError("PyTorch is required to construct a torch.device.")

    device_str = resolve_device_str(
        requested,
        allow_mps=allow_mps,
        prefer_cuda_index=prefer_cuda_index,
        fallback_to_auto=fallback_to_auto,
        fallback_to_cpu=fallback_to_cpu,
        allow_index_shorthand=allow_index_shorthand,
        allow_explicit_mps=allow_explicit_mps,
        torch_module=torch,
    )
    return torch.device(device_str)


def clear_device_cache(
    torch_module: Any = None,
    device: Any = None,
    *,
    collect_gc: bool = False,
    require_available: bool = True,
) -> None:
    """Best-effort cache cleanup for CUDA/MPS backends."""
    if collect_gc:
        try:
            gc.collect()
        except (OSError, RuntimeError):
            logger.debug(
                "gc.collect() failed while clearing device cache", exc_info=True
            )

    torch = _load_torch(torch_module)
    if torch is None:
        return

    device_type = ""
    if device is not None:
        device_type = str(getattr(device, "type", device)).lower()

    if not device_type or device_type.startswith("cuda"):
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and hasattr(cuda, "empty_cache"):
                if not require_available or cuda.is_available():
                    cuda.empty_cache()
        except (RuntimeError, AttributeError, OSError):
            logger.debug("Failed to clear CUDA cache", exc_info=True)

    if not device_type or device_type.startswith("mps"):
        try:
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                if not require_available or (
                    mps_backend is not None and mps_backend.is_available()
                ):
                    mps.empty_cache()
        except (RuntimeError, AttributeError, OSError):
            logger.debug("Failed to clear MPS cache", exc_info=True)
