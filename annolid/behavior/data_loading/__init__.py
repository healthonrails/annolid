"""Behavioral sequence dataset loading helpers with PEP 562 lazy exports."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BehaviorDataset": ("annolid.behavior.data_loading.datasets", "BehaviorDataset"),
    "ResizeCenterCropNormalize": (
        "annolid.behavior.data_loading.transforms",
        "ResizeCenterCropNormalize",
    ),
}

__all__ = ["BehaviorDataset", "ResizeCenterCropNormalize"]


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
