"""Inference utilities for Annolid."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["ONNXBaseModel"]

_EXPORTS = {
    "ONNXBaseModel": "annolid.inference.onnx_model",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
