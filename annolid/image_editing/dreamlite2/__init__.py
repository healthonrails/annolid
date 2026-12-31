"""Lazy-loading DreamLite2 model and pipeline runtime for Annolid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .onnx_export import (
        DreamLite2OnnxExportConfig,
        DreamLite2OnnxExportReport,
        export_dreamlite2_to_onnx,
        is_dreamlite2_onnx_dir,
        verify_dreamlite2_onnx_bundle,
    )
    from .onnx_pipeline import DreamLite2OnnxPipeline
    from .pipeline import DreamLite2MobilePipeline, DreamLite2Pipeline
    from .taef2 import TAEF2Wrapper, load_taef2
    from .transformer import DreamLite2Transformer2DModel

__all__ = [
    "DreamLite2MobilePipeline",
    "DreamLite2OnnxExportConfig",
    "DreamLite2OnnxExportReport",
    "DreamLite2OnnxPipeline",
    "DreamLite2Pipeline",
    "DreamLite2Transformer2DModel",
    "TAEF2Wrapper",
    "export_dreamlite2_to_onnx",
    "is_dreamlite2_onnx_dir",
    "load_taef2",
    "verify_dreamlite2_onnx_bundle",
]


def __getattr__(name: str) -> Any:
    if name in {"DreamLite2Pipeline", "DreamLite2MobilePipeline"}:
        from . import pipeline

        return getattr(pipeline, name)
    if name == "DreamLite2OnnxPipeline":
        from .onnx_pipeline import DreamLite2OnnxPipeline

        return DreamLite2OnnxPipeline
    if name in {
        "DreamLite2OnnxExportConfig",
        "DreamLite2OnnxExportReport",
        "export_dreamlite2_to_onnx",
        "is_dreamlite2_onnx_dir",
        "verify_dreamlite2_onnx_bundle",
    }:
        from . import onnx_export

        return getattr(onnx_export, name)
    if name == "DreamLite2Transformer2DModel":
        from .transformer import DreamLite2Transformer2DModel

        return DreamLite2Transformer2DModel
    if name in {"TAEF2Wrapper", "load_taef2"}:
        from . import taef2

        return getattr(taef2, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
