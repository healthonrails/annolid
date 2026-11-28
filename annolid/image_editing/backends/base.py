from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

from annolid.image_editing.types import (
    VALID_IMAGE_EDIT_MODES,
    ImageEditMode,
    ImageEditRequest,
    ImageEditResult,
)


class ImageEditingBackend(ABC):
    """Backends implement a single model-agnostic entrypoint to generate/edit images."""

    name: str
    supported_modes: Tuple[ImageEditMode, ...] = VALID_IMAGE_EDIT_MODES

    @abstractmethod
    def run(self, request: ImageEditRequest) -> ImageEditResult:
        raise NotImplementedError

    def supports_mode(self, mode: ImageEditMode) -> bool:
        return mode in self.supported_modes

    def cancel(self) -> None:
        """Best-effort cooperative cancellation for long-running backends."""

    def unload(self) -> None:
        """Release cached model weights / GPU memory when supported."""


def filter_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return only kwargs accepted by ``callable_obj`` (best-effort)."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    accepted = set(sig.parameters.keys())
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in accepted}
