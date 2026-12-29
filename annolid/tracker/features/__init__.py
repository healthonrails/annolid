"""DeepSORT appearance ReID feature subpackage with PEP 562 lazy exports."""

from __future__ import annotations

from typing import Any

__all__ = ["Extractor"]


def __getattr__(name: str) -> Any:
    if name == "Extractor":
        from .feature_extractor import Extractor

        globals()["Extractor"] = Extractor
        return Extractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
