"""Expose the bundled Video-Depth-Anything helpers with PEP 562 lazy exports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "download_weights": ("annolid.depth.download_weights", "main"),
    "run_video_depth_anything": ("annolid.depth.run", "run_video_depth_anything"),
}

__all__ = ["download_weights", "run_video_depth_anything"]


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
