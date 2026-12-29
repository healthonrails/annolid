"""Utility helpers for video depth streams with PEP 562 lazy exports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "compute_scale_and_shift": ("annolid.depth.utils.util", "compute_scale_and_shift"),
    "get_interpolate_frames": ("annolid.depth.utils.util", "get_interpolate_frames"),
    "read_video_frames": ("annolid.depth.utils.dc_utils", "read_video_frames"),
    "save_video": ("annolid.depth.utils.dc_utils", "save_video"),
}

__all__ = [
    "compute_scale_and_shift",
    "get_interpolate_frames",
    "read_video_frames",
    "save_video",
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
