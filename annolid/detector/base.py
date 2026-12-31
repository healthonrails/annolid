"""Shared base contracts and lean preprocessing helpers for Annolid detectors.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time so detector
    interfaces stay safe for lean ``annolid[gui]`` and frozen desktop bundles
    without importing ``onnxruntime``, ``torch``, ``tokenizers``, ``PIL``,
    or GUI modules eagerly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import inspect
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from annolid.utils.numerics import stable_sigmoid
from annolid.utils.prompts import DetectionBoxCandidate

__all__ = [
    "BaseBoxDetector",
    "TextPromptDetector",
    "accepts_stop_event",
    "call_with_optional_stop",
    "image_hw",
    "load_image_pil_rgb",
    "load_image_rgb_array",
    "normalize_image_rgb_3ch",
    "stable_sigmoid",
]


def _is_torch_tensor(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(value, "detach")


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
        if channels >= 4:
            return np.ascontiguousarray(arr[:, :, :3])
    raise ValueError(
        f"Expected 2D or 3D image with 1, 3, or 4 channels, got shape {arr.shape}."
    )


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    rgb = normalize_image_rgb_3ch(arr)
    if rgb.dtype == np.uint8:
        return rgb
    if np.issubdtype(rgb.dtype, np.floating):
        finite = rgb[np.isfinite(rgb)]
        max_val = float(finite.max()) if finite.size > 0 else 0.0
        if max_val <= 1.0:
            return np.ascontiguousarray(
                np.clip(
                    np.rint(np.nan_to_num(rgb, nan=0.0) * 255.0), 0.0, 255.0
                ).astype(np.uint8)
            )
    return np.ascontiguousarray(
        np.clip(np.nan_to_num(rgb, nan=0.0), 0, 255).astype(np.uint8)
    )


def load_image_rgb_array(
    image: Any,
    *,
    as_uint8: bool = True,
) -> np.ndarray:
    """Coerce a path, PIL Image, NumPy array, or PyTorch tensor into contiguous ``(H, W, 3)`` RGB."""
    if image is None:
        raise ValueError("Expected an image input, got None.")

    if isinstance(image, (str, Path)):
        from PIL import Image

        with Image.open(image) as fh:
            return np.ascontiguousarray(np.asarray(fh.convert("RGB"), dtype=np.uint8))

    if hasattr(image, "convert") and hasattr(image, "size"):
        return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))

    if _is_torch_tensor(image):
        tensor = image.detach().cpu()
        if tensor.ndim == 3 and int(tensor.shape[0]) in (1, 3, 4):
            tensor = tensor.permute(1, 2, 0)
        arr = tensor.numpy()
        return _to_uint8_rgb(arr) if as_uint8 else normalize_image_rgb_3ch(arr)

    if isinstance(image, np.ndarray):
        return _to_uint8_rgb(image) if as_uint8 else normalize_image_rgb_3ch(image)

    raise TypeError(
        "image must be a file path (str/Path), PIL.Image.Image, numpy.ndarray, "
        f"or torch.Tensor; got {type(image).__name__}."
    )


def load_image_pil_rgb(image: Any) -> Any:
    """Coerce a path, PIL Image, NumPy array, or PyTorch tensor into a detached RGB ``PIL.Image``."""
    from PIL import Image

    if image is None:
        raise ValueError("Expected an image input, got None.")
    if isinstance(image, (str, Path)):
        with Image.open(image) as fh:
            return fh.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(load_image_rgb_array(image, as_uint8=True), mode="RGB")


def image_hw(image: Any) -> tuple[int, int]:
    """Return ``(height, width)`` for a NumPy array, PIL image, or PyTorch tensor."""
    if _is_torch_tensor(image):
        if image.ndim == 3 and int(image.shape[0]) in (1, 3, 4):
            return int(image.shape[1]), int(image.shape[2])
        return int(image.shape[0]), int(image.shape[1])
    if hasattr(image, "shape"):
        return int(image.shape[0]), int(image.shape[1])
    if (
        hasattr(image, "size")
        and isinstance(image.size, tuple)
        and len(image.size) == 2
    ):
        # PIL Image.size is (width, height)
        return int(image.size[1]), int(image.size[0])
    arr = load_image_rgb_array(image, as_uint8=False)
    return int(arr.shape[0]), int(arr.shape[1])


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
    ``predict_detections_tiled``, ``summarize_detections``, ``predict_bboxes``,
    lazy GUI ``predict_shapes``, and context-manager lifecycle methods are
    provided automatically.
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

    def predict_detections_tiled(
        self,
        image: Any,
        text_prompt: str | None = None,
        *,
        tile_grid: tuple[int, int] | Sequence[int] = (2, 2),
        tile_overlap: float = 0.15,
        box_threshold: float | None = None,
        nms_iou_threshold: float = 0.50,
        stop_event: Any = None,
        **kwargs: Any,
    ) -> list[DetectionBoxCandidate]:
        """Run :meth:`predict_detections` over overlapping tiles with seam NMS deduplication."""
        from annolid.detector.tiling import run_tiled_detections

        rgb = load_image_rgb_array(image, as_uint8=True)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        return run_tiled_detections(
            rgb,
            lambda tile: call_with_optional_stop(
                self.predict_detections,
                tile,
                text_prompt,
                box_threshold=box_threshold,
                nms_iou_threshold=nms_iou_threshold,
                stop_event=stop_event,
                **kwargs,
            ),
            image_width=w,
            image_height=h,
            tile_grid=tile_grid,
            tile_overlap=tile_overlap,
            nms_iou_threshold=nms_iou_threshold,
            stop_event=stop_event,
        )

    def summarize_detections(
        self,
        image: Any,
        text_prompt: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run :meth:`predict_detections` and return a JSON-serializable count summary."""
        from annolid.detector.tiling import summarize_detections

        candidates = self.predict_detections(image, text_prompt=text_prompt, **kwargs)
        return summarize_detections(candidates)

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
        from annolid.detector.text_prompt import candidates_to_rectangle_shapes

        candidates = self.predict_detections(
            image,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
        )
        return candidates_to_rectangle_shapes(candidates)

    def close(self) -> None:
        """Release underlying model sessions and caches."""

    def __enter__(self) -> BaseBoxDetector:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
