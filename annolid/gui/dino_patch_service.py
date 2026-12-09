"""Qt-friendly wrapper around Dinov3 patch similarity.

This module provides a reusable service object that keeps a cached instance of
``Dinov3FeatureExtractor`` and executes the heavy lifting on a dedicated
``QThread``.  The service exposes Qt signals so GUI widgets can trigger the
computation, stay responsive, and receive either the similarity outputs or a
human readable error message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple
import hashlib
import threading

import numpy as np
from PIL import Image
from qtpy import QtCore

from annolid.gui.qt_threads import (
    GuiThreadBridge,
    anchor_thread,
    attach_worker_to_thread,
    retire_thread,
)

if TYPE_CHECKING:
    from annolid.features import Dinov3FeatureExtractor


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


class _CachedFeatureExtractor:
    """Thread-safe single-frame feature cache over a Dinov3FeatureExtractor.

    Each model configuration keeps exactly one cached image embedding. When the
    frame/image changes, the previous cached tensor is dropped immediately.
    """

    def __init__(self, extractor: Dinov3FeatureExtractor) -> None:
        self._extractor = extractor
        self._lock = threading.Lock()
        self._cached_signature: Optional[Tuple[object, ...]] = None
        self._cached_features: object = None
        self._cache_hits = 0
        self._cache_misses = 0

    def __getattr__(self, name: str):
        return getattr(self._extractor, name)

    def _image_signature(self, image: Image.Image | np.ndarray) -> Tuple[object, ...]:
        if isinstance(image, Image.Image):
            pil = image.convert("RGB")
            digest = hashlib.sha1(pil.tobytes(), usedforsecurity=False).hexdigest()
            return ("pil", pil.width, pil.height, digest)
        arr = np.asarray(image)
        if arr.ndim < 2:
            return ("arr", "invalid")
        digest = hashlib.sha1(
            np.ascontiguousarray(arr).tobytes(), usedforsecurity=False
        ).hexdigest()
        return ("arr", int(arr.shape[1]), int(arr.shape[0]), str(arr.dtype), digest)

    def extract(
        self,
        image,
        *,
        color_space: Literal["RGB", "BGR"] = "RGB",
        return_type: Literal["torch", "numpy"] = "torch",
        return_layer: Optional[Literal["last", "all"]] = None,
        normalize: bool = True,
    ):
        signature = (
            self._image_signature(image),
            str(color_space),
            str(return_type),
            str(return_layer or ""),
            bool(normalize),
        )
        with self._lock:
            if (
                self._cached_signature == signature
                and self._cached_features is not None
            ):
                self._cache_hits += 1
                return self._cached_features

        features = self._extractor.extract(
            image,
            color_space=color_space,
            return_type=return_type,
            return_layer=return_layer,
            normalize=normalize,
        )

        with self._lock:
            self._cached_signature = signature
            self._cached_features = features
            self._cache_misses += 1
        return features

    def clear_image_cache(self) -> None:
        with self._lock:
            self._cached_signature = None
            self._cached_features = None

    @property
    def cache_stats(self) -> dict:
        with self._lock:
            return {"hits": int(self._cache_hits), "misses": int(self._cache_misses)}


_EXTRACTOR_CACHE: Dict[
    Tuple[str, int, Optional[str]],
    _CachedFeatureExtractor,
] = {}


def _get_or_create_extractor(
    model_name: str, short_side: int, device: Optional[str]
) -> _CachedFeatureExtractor:
    """Load (and cache) a Dinov3FeatureExtractor for the given configuration."""

    key = (model_name, short_side, device)
    extractor = _EXTRACTOR_CACHE.get(key)
    if extractor is not None:
        return extractor

    from annolid.features import Dinov3Config, Dinov3FeatureExtractor

    cfg = Dinov3Config(model_name=model_name, short_side=short_side, device=device)
    extractor = Dinov3FeatureExtractor(cfg)
    cached = _CachedFeatureExtractor(extractor)
    _EXTRACTOR_CACHE[key] = cached
    return cached


@dataclass
class DinoPatchRequest:
    image: Image.Image
    click_xy: Tuple[int, int]
    model_name: str
    short_side: int = 768
    device: Optional[str] = None
    alpha: float = 0.55


class _DinoPatchWorker(QtCore.QObject):
    """Worker object that performs the similarity computation on a QThread."""

    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)

    def __init__(self, request: DinoPatchRequest) -> None:
        super().__init__()
        self._request = request

    @QtCore.Slot()
    def run(self) -> None:
        try:
            extractor = _get_or_create_extractor(
                self._request.model_name,
                self._request.short_side,
                self._request.device,
            )
            from annolid.features.dinov3_patch_similarity import DinoPatchSimilarity

            engine = DinoPatchSimilarity(extractor)
            result = engine.similarity(
                self._request.image,
                click_xy=self._request.click_xy,
                alpha=self._request.alpha,
                return_overlay=True,
            )

            overlay_rgba = None
            if result.overlay is not None:
                overlay_rgba = np.array(result.overlay.convert("RGBA"))

            payload = {
                "heatmap": result.heat01,
                "box": result.box_xyxy,
                "overlay_rgba": overlay_rgba,
                "model": self._request.model_name,
                "click_xy": self._request.click_xy,
                "image_size": (
                    self._request.image.width,
                    self._request.image.height,
                ),
            }
            self.finished.emit(payload)
        except Exception as exc:  # pragma: no cover - GUI surface
            self.error.emit(str(exc))


class DinoPatchSimilarityService(QtCore.QObject):
    """Facade used by the GUI to request patch-similarity overlays."""

    started = QtCore.Signal()
    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[_DinoPatchWorker] = None
        self._bridge: Optional[GuiThreadBridge] = None
        self._busy: bool = False

    def is_busy(self) -> bool:
        if not self._busy:
            return False
        try:
            return self._thread is not None and self._thread.isRunning()
        except RuntimeError:
            self._busy = False
            return False

    def request(self, request: DinoPatchRequest) -> bool:
        """Queue a new similarity computation.

        Returns ``True`` if the job was accepted. When ``False`` the caller
        should refrain from submitting additional requests (e.g. wait until the
        current job completes).
        """

        if self.is_busy():
            return False

        worker = _DinoPatchWorker(request)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        self._thread = thread
        self._worker = worker
        self._bridge = bridge
        self._busy = True

        anchor_thread(
            thread,
            worker,
            bridge,
            on_finished=lambda t=thread: self._clear_thread_refs(t),
        )
        thread.started.connect(worker.run)
        bridge.connect(
            worker.finished,
            lambda payload, t=thread: self._handle_finished(payload, t),
            arity=1,
        )
        bridge.connect(
            worker.error,
            lambda message, t=thread: self._handle_error(message, t),
            arity=1,
        )
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.error.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.start()
        self.started.emit()
        return True

    @QtCore.Slot(dict)
    def _handle_finished(
        self, payload: dict, source_thread: Optional[QtCore.QThread] = None
    ) -> None:
        if source_thread is None or self._thread is source_thread:
            self._busy = False
        self.finished.emit(payload)

    @QtCore.Slot(str)
    def _handle_error(
        self, message: str, source_thread: Optional[QtCore.QThread] = None
    ) -> None:
        if source_thread is None or self._thread is source_thread:
            self._busy = False
        self.error.emit(message)

    def _clear_thread_refs(self, target_thread: QtCore.QThread) -> None:
        if self._thread is target_thread:
            self._busy = False
            self._thread = None
            self._worker = None
            self._bridge = None

    def close(self) -> None:
        thread = self._thread
        worker = self._worker
        bridge = self._bridge
        self._busy = False
        self._thread = None
        self._worker = None
        self._bridge = None
        retire_thread(
            thread,
            worker,
            bridge=bridge,
            wait_ms=2000,
            delete_later=True,
            error_context="Failed stopping DINO patch similarity worker thread",
        )

    def _cleanup(self) -> None:
        self.close()


@dataclass
class DinoPCARequest:
    image: Image.Image
    model_name: str
    short_side: int = 768
    device: Optional[str] = None
    output_size: Literal["input", "resized", "feature"] = "input"
    components: int = 3
    clip_percentile: Optional[float] = 1.0
    alpha: float = 0.65
    normalize: bool = True
    mask: Optional[np.ndarray] = None
    cluster_k: Optional[int] = None


class _DinoPCAWorker(QtCore.QObject):
    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)

    def __init__(self, request: DinoPCARequest) -> None:
        super().__init__()
        self._request = request

    @QtCore.Slot()
    def run(self) -> None:
        try:
            extractor = _get_or_create_extractor(
                self._request.model_name,
                self._request.short_side,
                self._request.device,
            )
            from annolid.features import Dinov3PCAMapper

            mapper = Dinov3PCAMapper(
                extractor,
                num_components=self._request.components,
                clip_percentile=self._request.clip_percentile,
            )
            result = mapper.map_image(
                self._request.image,
                output_size=self._request.output_size,
                return_type="array",
                normalize_features=self._request.normalize,
                mask=self._request.mask,
                cluster_k=self._request.cluster_k,
            )

            rgb = np.clip(result.output_rgb, 0.0, 1.0)
            rgb_uint8 = (rgb * 255.0).astype(np.uint8)
            alpha_val = int(np.clip(self._request.alpha * 255.0, 0, 255))
            overlay_rgba = np.dstack(
                [rgb_uint8, np.full(rgb_uint8.shape[:2], alpha_val, dtype=np.uint8)]
            )

            if self._request.mask is not None:
                mask = self._request.mask.astype(bool)
                if mask.shape != overlay_rgba.shape[:2]:
                    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
                    mask_img = mask_img.resize(
                        (overlay_rgba.shape[1], overlay_rgba.shape[0]),
                        resample=Image.NEAREST,
                    )
                    mask = np.array(mask_img) > 0
                overlay_rgba[..., :3][~mask] = 0
                overlay_rgba[..., 3][~mask] = 0

            payload = {
                "overlay_rgba": overlay_rgba,
                "model": self._request.model_name,
                "image_size": (
                    self._request.image.width,
                    self._request.image.height,
                ),
                "components": self._request.components,
                "cluster_labels": result.cluster_labels,
            }
            self.finished.emit(payload)
        except Exception as exc:  # pragma: no cover - GUI surface
            self.error.emit(str(exc))


class DinoPCAMapService(QtCore.QObject):
    started = QtCore.Signal()
    finished = QtCore.Signal(dict)
    error = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtCore.QObject] = None) -> None:
        super().__init__(parent)
        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[_DinoPCAWorker] = None
        self._bridge: Optional[GuiThreadBridge] = None
        self._busy: bool = False

    def is_busy(self) -> bool:
        if not self._busy:
            return False
        try:
            return self._thread is not None and self._thread.isRunning()
        except RuntimeError:
            self._busy = False
            return False

    def request(self, request: DinoPCARequest) -> bool:
        if self.is_busy():
            return False

        worker = _DinoPCAWorker(request)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        self._thread = thread
        self._worker = worker
        self._bridge = bridge
        self._busy = True

        anchor_thread(
            thread,
            worker,
            bridge,
            on_finished=lambda t=thread: self._clear_thread_refs(t),
        )
        thread.started.connect(worker.run)
        bridge.connect(
            worker.finished,
            lambda payload, t=thread: self._handle_finished(payload, t),
            arity=1,
        )
        bridge.connect(
            worker.error,
            lambda message, t=thread: self._handle_error(message, t),
            arity=1,
        )
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.error.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.start()
        self.started.emit()
        return True

    @QtCore.Slot(dict)
    def _handle_finished(
        self, payload: dict, source_thread: Optional[QtCore.QThread] = None
    ) -> None:
        if source_thread is None or self._thread is source_thread:
            self._busy = False
        self.finished.emit(payload)

    @QtCore.Slot(str)
    def _handle_error(
        self, message: str, source_thread: Optional[QtCore.QThread] = None
    ) -> None:
        if source_thread is None or self._thread is source_thread:
            self._busy = False
        self.error.emit(message)

    def _clear_thread_refs(self, target_thread: QtCore.QThread) -> None:
        if self._thread is target_thread:
            self._busy = False
            self._thread = None
            self._worker = None
            self._bridge = None

    def close(self) -> None:
        thread = self._thread
        worker = self._worker
        bridge = self._bridge
        self._busy = False
        self._thread = None
        self._worker = None
        self._bridge = None
        retire_thread(
            thread,
            worker,
            bridge=bridge,
            wait_ms=2000,
            delete_later=True,
            error_context="Failed stopping DINO PCA map worker thread",
        )

    def _cleanup(self) -> None:
        self.close()
