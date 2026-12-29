"""Lean ONNX Runtime lazy-import helper shared across Annolid adapters.

Dependency invariant:
    Uses only the Python standard library at import time so importing this
    module never triggers eager ``onnxruntime`` loading in lean installs.
"""

from __future__ import annotations

from typing import Any

__all__ = ["require_onnxruntime"]


def require_onnxruntime(
    feature: str = "ONNX inference",
    *,
    auto_install_reason: str | None = None,
    install_hint: str = "pip install onnxruntime",
) -> Any:
    """Import and return ``onnxruntime`` with actionable diagnostics on failure."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        if auto_install_reason:
            try:
                from annolid.infrastructure.capabilities import ensure_capability

                ensure_capability("onnx", reason=auto_install_reason)
                import onnxruntime as ort  # type: ignore[import-not-found]

                return ort
            except Exception as install_exc:
                raise ModuleNotFoundError(
                    f"Optional dependency 'onnxruntime' is required for {feature}. "
                    f"Install it with: {install_hint} ({install_exc})"
                ) from exc
        raise ModuleNotFoundError(
            f"Optional dependency 'onnxruntime' is required for {feature}. "
            f"Install it with: {install_hint}"
        ) from exc
    except ImportError as exc:
        raise ImportError(
            f"Failed to import 'onnxruntime' for {feature}. This usually indicates "
            "a broken install or missing system DLLs. Reinstall onnxruntime "
            "(or onnxruntime-gpu) and ensure the Microsoft Visual C++ "
            f"Redistributable is installed on Windows. Original error: {exc}"
        ) from exc
    return ort
