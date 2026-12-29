"""Shared base contracts and lean preprocessing helpers for Annolid detectors.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time so detector
    interfaces stay safe for lean ``annolid[gui]`` and frozen desktop bundles
    without importing ``onnxruntime``, ``torch``, ``tokenizers``, or GUI modules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import inspect
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from annolid.utils.numerics import stable_sigmoid
from annolid.utils.prompts import DetectionBoxCandidate

__all__ = [
    "BaseBoxDetector",
    "TextPromptDetector",
    "accepts_stop_event",
    "call_with_optional_stop",
    "normalize_image_rgb_3ch",
    "stable_sigmoid",
]


def normalize_image_rgb_3ch(image: Any) -> np.ndarray:
    """Normalize a 2D grayscale, 1-ch, 3-ch, or 4-ch image array into contiguous ``(H, W, 3)``."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.ascontiguousarray(np.repeat(arr[:, :, None], 3, axis=2))
    if arr.ndim == 3:
        channels = int(arr.shape[2])
        if channels == 3:
            return np.ascontiguousarray(arr)
        if channels == 1:
            return np.ascontiguousarray(np.repeat(arr, 3, axis=2))
        if channels == 4:
            return np.ascontiguousarray(arr[:, :, :3])
    raise ValueError(
        f"Expected 2D or 3D image with 1, 3, or 4 channels, got shape {arr.shape}."
    )


def accepts_stop_event(func: Callable[..., Any]) -> bool:
    """Return True if ``func`` accepts a ``stop_event`` keyword argument."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if "stop_event" in params:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def call_with_optional_stop(
    func: Callable[..., Any],
    *args: Any,
    stop_event: Any = None,
    **kwargs: Any,
) -> Any:
    """Invoke ``func`` passing ``stop_event`` only when its signature supports it."""
    if stop_event is not None and accepts_stop_event(func):
        return func(*args, stop_event=stop_event, **kwargs)
    return func(*args, **kwargs)


@runtime_checkable
class TextPromptDetector(Protocol):
    """Protocol satisfied by open-vocabulary box detectors in Annolid."""

    def predict_detections(
        self,
        image: Any,
        text_prompt: str | None = None,
        *,
        box_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        stop_event: Any = None,
    ) -> list[DetectionBoxCandidate]: ...

    def close(self) -> None: ...


class BaseBoxDetector(ABC):
    """Abstract base class for Annolid bounding-box detectors.

    Subclasses implement :meth:`predict_detections` and :meth:`close`; default
    ``predict_bboxes``, lazy GUI ``predict_shapes``, and context-manager
    lifecycle methods are provided automatically.
    """

    @abstractmethod
    def predict_detections(
        self,
        image: Any,
        text_prompt: str | None = None,
        *,
        box_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        stop_event: Any = None,
    ) -> list[DetectionBoxCandidate]:
        """Return sanitized, NMS-filtered bounding-box candidates."""

    def predict_bboxes(
        self,
        image: Any,
        text_prompt: str | None = None,
    ) -> list[tuple[np.ndarray, str]]:
        """Return ``(xyxy_array, label)`` pairs for detected objects."""
        candidates = self.predict_detections(image, text_prompt=text_prompt)
        return [(np.asarray(cand.bbox, dtype=float), cand.label) for cand in candidates]

    def predict_shapes(
        self,
        image: Any,
        text_prompt: str | None = None,
        *,
        box_threshold: float | None = None,
    ) -> list[Any]:
        """Return GUI ``Shape`` rectangle instances (lazily importing ``annolid.gui``)."""
        from annolid.gui.shape import Shape

        candidates = self.predict_detections(
            image,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
        )
        shapes: list[Any] = []
        for cand in candidates:
            x1, y1, x2, y2 = cand.bbox
            shape = Shape(label=str(cand.label), shape_type="rectangle", flags={})
            shape.addPoint((x1, y1))
            shape.addPoint((x2, y2))
            shape.other_data["score"] = str(cand.score)
            shapes.append(shape)
        return shapes

    def close(self) -> None:
        """Release underlying model sessions and caches."""

    def __enter__(self) -> BaseBoxDetector:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
