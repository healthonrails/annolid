from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
import threading

from .base import (
    LargeImageBackend,
    LargeImageBackendCapabilities,
    LargeImageLoadResult,
    LargeImageMetadata,
)
from .common import (
    OPENSLIDE_NATIVE_SUFFIXES,
    array_to_qimage,
    is_large_tiff_path,
    is_openslide_path,
    load_with_pillow,
    normalize_pil_mode,
    normalize_suffixes,
)
from .openslide_backend import OpenSlideBackend
from .tifffile_backend import TiffFileBackend
from .vips_backend import VipsBackend

logger = logging.getLogger(__name__)


def _backend_usability_report(path: Path) -> dict[str, dict[str, object]]:
    report: dict[str, dict[str, object]] = {}
    for backend in (OpenSlideBackend(), VipsBackend(), TiffFileBackend()):
        try:
            usable = bool(backend.can_handle(path))
            reason = "available" if usable else "unavailable"
            capabilities = backend.default_capabilities() if usable else None
        except Exception as exc:
            usable = False
            reason = str(exc)
            capabilities = None
        report[backend.name] = {
            "usable": usable,
            "reason": reason,
            "capabilities": capabilities,
        }
    return report


def _recommended_large_image_backend_name(
    info: dict[str, object], support: dict[str, dict[str, object]]
) -> str:
    has_multiple_pages = int(info.get("page_count") or 1) > 1
    if has_multiple_pages and bool(support.get("tifffile", {}).get("usable")):
        return "tifffile"
    if (
        not has_multiple_pages
        and bool(support.get("openslide", {}).get("usable"))
        and bool(info.get("openslide_compatible"))
    ):
        return "openslide"
    if (
        not has_multiple_pages
        and bool(support.get("pyvips", {}).get("usable"))
        and (bool(info.get("is_pyramidal")) or bool(info.get("huge_2d")))
    ):
        return "pyvips"
    if bool(support.get("tifffile", {}).get("usable")):
        return "tifffile"
    if bool(support.get("pyvips", {}).get("usable")):
        return "pyvips"
    return "qt"


def _performance_hint_for_backend(
    info: dict[str, object],
    support: dict[str, dict[str, object]],
    selected_backend: str,
) -> str | None:
    if selected_backend in {"openslide", "pyvips"}:
        return None
    if int(info.get("page_count") or 1) > 1:
        return None
    if not bool(info.get("is_tiff_family")):
        return None
    if not (bool(info.get("huge_2d")) or bool(info.get("is_pyramidal"))):
        return None
    if not bool(support.get("pyvips", {}).get("usable")):
        return (
            "For faster pan/zoom on very large TIFF files, install the libvips runtime "
            "and enable the optional large_image backend."
        )
    if bool(info.get("openslide_compatible")) and not bool(
        support.get("openslide", {}).get("usable")
    ):
        return (
            "This image can use OpenSlide-style navigation, but the OpenSlide runtime "
            "is not available in the current environment."
        )
    return None


class QtImageBackend(LargeImageBackend):
    name = "qt"
    DEFAULT_CAPABILITIES = LargeImageBackendCapabilities(
        supports_pages=False,
        supports_pyramids=False,
        supports_region_reads=True,
        supports_label_stack=False,
        supports_metadata_axes=False,
        supports_cache_optimization=False,
    )

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._cached_qimage = None
        self._level_shape_cache: tuple[int, int] | None = None
        self._closed = False
        self._lock = threading.RLock()

    def _decoded_qimage(self):
        from qtpy import QtGui

        with self._lock:
            if self._closed:
                raise RuntimeError("QtImageBackend is closed")
            if self.path is None:
                raise ValueError("Backend is not opened")
            if self._cached_qimage is None:
                qimg = QtGui.QImage(str(self.path))
                self._cached_qimage = qimg
                if not qimg.isNull():
                    self._level_shape_cache = (int(qimg.width()), int(qimg.height()))
            return self._cached_qimage

    def can_handle(self, path: Path) -> bool:
        from qtpy import QtGui

        reader = QtGui.QImageReader(str(path))
        if reader.canRead():
            return True
        qimage = QtGui.QImage(str(path))
        return not qimage.isNull()

    def open(self, path: Path) -> "QtImageBackend":
        return QtImageBackend(path)

    def probe(self, path: str | Path | None = None):
        from qtpy import QtGui

        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        reader = QtGui.QImageReader(str(resolved))
        size = reader.size()
        if size.isValid() and size.width() > 0 and size.height() > 0:
            return LargeImageMetadata(
                backend_name=self.name,
                width=int(size.width()),
                height=int(size.height()),
            )
        qimage = QtGui.QImage(str(resolved))
        if qimage.isNull():
            return None
        return LargeImageMetadata(
            backend_name=self.name,
            width=qimage.width(),
            height=qimage.height(),
        )

    def get_level_count(self) -> int:
        return 1

    def get_level_shape(self, level: int) -> tuple[int, int]:
        if int(level) != 0:
            raise IndexError("QtImageBackend only exposes level 0")
        with self._lock:
            if self._closed:
                raise RuntimeError("QtImageBackend is closed")
            if self._level_shape_cache is not None:
                return self._level_shape_cache
        metadata = self.probe()
        if metadata is None:
            raise ValueError("Backend is not opened")
        size = (int(metadata.width), int(metadata.height))
        with self._lock:
            if not self._closed:
                self._level_shape_cache = size
        return size

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        from qtpy import QtGui

        if int(level) != 0:
            raise IndexError("QtImageBackend only exposes level 0")
        with self._lock:
            qimage = self._decoded_qimage()
            if qimage.isNull():
                return QtGui.QImage()
            x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
            x0 = max(0, x_int)
            y0 = max(0, y_int)
            x1 = min(int(qimage.width()), x_int + w_int)
            y1 = min(int(qimage.height()), y_int + h_int)
            cw = max(0, x1 - x0)
            ch = max(0, y1 - y0)
            if cw <= 0 or ch <= 0:
                return QtGui.QImage()
            return qimage.copy(x0, y0, cw, ch)

    def get_thumbnail(self, max_size: int = 2048):
        from qtpy import QtCore

        target_max = max(1, int(max_size))
        with self._lock:
            qimage = self._decoded_qimage()
            if qimage.isNull():
                return qimage.copy()
            if max(int(qimage.width()), int(qimage.height())) <= target_max:
                return qimage.copy()
            return qimage.scaled(
                target_max,
                target_max,
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )

    def load(self, path: str | Path | None = None) -> LargeImageLoadResult:
        from qtpy import QtGui

        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            raise ValueError("Backend is not opened")
        if path is None:
            with self._lock:
                qimage = self._decoded_qimage().copy()
        else:
            qimage = QtGui.QImage(str(resolved))
        if qimage.isNull():
            raise ValueError(f"Qt could not load image: {resolved}")
        return LargeImageLoadResult(qimage=qimage, metadata=self.probe(resolved))

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cached_qimage = None
            self._level_shape_cache = None

    def capabilities(self) -> LargeImageBackendCapabilities:
        return self.DEFAULT_CAPABILITIES


class PillowImageBackend(LargeImageBackend):
    name = "pillow"
    DEFAULT_CAPABILITIES = LargeImageBackendCapabilities(
        supports_pages=False,
        supports_pyramids=False,
        supports_region_reads=True,
        supports_label_stack=False,
        supports_metadata_axes=False,
        supports_cache_optimization=False,
    )

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self._cached_image = None
        self._level_shape_cache: tuple[int, int] | None = None
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _normalize_pil_mode(image):
        return normalize_pil_mode(image)

    def _decoded_image(self):
        from PIL import Image

        with self._lock:
            if self._closed:
                raise RuntimeError("PillowImageBackend is closed")
            if self.path is None:
                raise ValueError("Backend is not opened")
            if self._cached_image is None:
                with Image.open(self.path) as image:
                    image.load()
                    normalized = self._normalize_pil_mode(image)
                    self._cached_image = normalized.copy()
                    self._level_shape_cache = (
                        int(self._cached_image.width),
                        int(self._cached_image.height),
                    )
            return self._cached_image

    def can_handle(self, path: Path) -> bool:
        try:
            from PIL import Image

            with Image.open(path) as image:
                image.verify()
            return True
        except Exception:
            return False

    def open(self, path: Path) -> "PillowImageBackend":
        return PillowImageBackend(path)

    @staticmethod
    def _dtype_for_pil_mode(mode: str) -> str:
        if mode in {"I;16", "I;16L", "I;16B"}:
            return "uint16"
        if mode == "I":
            return "int32"
        if mode == "F":
            return "float32"
        return "uint8"

    def probe(self, path: str | Path | None = None):
        resolved = Path(path) if path is not None else self.path
        if resolved is None:
            return None
        from PIL import Image

        with Image.open(resolved) as image:
            mode = str(getattr(image, "mode", "") or "")
            return LargeImageMetadata(
                backend_name=self.name,
                width=int(image.width),
                height=int(image.height),
                channels=len(image.getbands()),
                dtype=self._dtype_for_pil_mode(mode),
            )

    def get_level_count(self) -> int:
        return 1

    def get_level_shape(self, level: int) -> tuple[int, int]:
        if int(level) != 0:
            raise IndexError("PillowImageBackend only exposes level 0")
        with self._lock:
            if self._closed:
                raise RuntimeError("PillowImageBackend is closed")
            if self._level_shape_cache is not None:
                return self._level_shape_cache
        metadata = self.probe()
        if metadata is None:
            raise ValueError("Backend is not opened")
        size = (int(metadata.width), int(metadata.height))
        with self._lock:
            if not self._closed:
                self._level_shape_cache = size
        return size

    def read_region(self, x: int, y: int, w: int, h: int, level: int = 0):
        if int(level) != 0:
            raise IndexError("PillowImageBackend only exposes level 0")
        with self._lock:
            image = self._decoded_image()
            x_int, y_int, w_int, h_int = int(x), int(y), int(w), int(h)
            x0 = max(0, x_int)
            y0 = max(0, y_int)
            x1 = min(int(image.width), x_int + w_int)
            y1 = min(int(image.height), y_int + h_int)
            if x1 <= x0 or y1 <= y0:
                return image.crop((0, 0, 0, 0))
            return image.crop((x0, y0, x1, y1))

    def get_thumbnail(self, max_size: int = 2048):
        from PIL import Image

        target_max = max(1, int(max_size))
        with self._lock:
            image = self._decoded_image()
            if max(int(image.width), int(image.height)) <= target_max:
                return image.copy()
            thumb = image.copy()
        thumb.thumbnail((target_max, target_max), Image.Resampling.LANCZOS)
        return thumb

    def load(self, path: str | Path | None = None) -> LargeImageLoadResult:
        if path is not None:
            return load_with_pillow(Path(path))
        import numpy as np

        with self._lock:
            image = self._decoded_image()
            arr = np.asarray(image)
            channels = int(arr.shape[2]) if arr.ndim == 3 else 1
            meta = LargeImageMetadata(
                backend_name=self.name,
                width=int(image.width),
                height=int(image.height),
                channels=channels,
                dtype=str(arr.dtype),
            )
        return LargeImageLoadResult(qimage=array_to_qimage(arr), metadata=meta)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._level_shape_cache = None
            cached = self._cached_image
            self._cached_image = None
            if cached is not None:
                close_fn = getattr(cached, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except (OSError, AttributeError, RuntimeError):
                        logger.debug(
                            "Failed closing cached Pillow image for %s",
                            self.path,
                            exc_info=True,
                        )

    def capabilities(self) -> LargeImageBackendCapabilities:
        return LargeImageBackendCapabilities(
            supports_pages=False,
            supports_pyramids=False,
            supports_region_reads=True,
            supports_label_stack=False,
            supports_metadata_axes=False,
            supports_cache_optimization=False,
        )


def available_large_image_backends() -> list[LargeImageBackend]:
    return [
        QtImageBackend(),
        TiffFileBackend(),
        VipsBackend(),
        OpenSlideBackend(),
        PillowImageBackend(),
    ]


def _sniff_large_image_with_metadata(
    path: str | Path,
) -> tuple[dict[str, object], LargeImageMetadata | None]:
    resolved = Path(path)
    is_tiff = is_large_tiff_path(resolved)
    is_slide = is_openslide_path(resolved)
    is_native_slide = bool(normalize_suffixes(resolved) & OPENSLIDE_NATIVE_SUFFIXES)
    info: dict[str, object] = {
        "path": str(resolved),
        "is_tiff_family": is_tiff,
        "is_pyramidal": False,
        "is_ome": False,
        "huge_2d": False,
        "openslide_compatible": False,
    }
    if not (is_tiff or is_slide):
        return info, None
    support = _backend_usability_report(resolved)
    probe: LargeImageMetadata | None = None
    try:
        if bool(support.get("tifffile", {}).get("usable")):
            with TiffFileBackend(resolved) as tif_backend:
                probe = tif_backend.probe()
        elif bool(support.get("openslide", {}).get("usable")):
            with OpenSlideBackend(resolved) as slide_backend:
                probe = slide_backend.probe()
        elif bool(support.get("pyvips", {}).get("usable")):
            with VipsBackend(resolved) as vips_backend:
                probe = vips_backend.probe()
    except Exception:
        logger.debug("Initial large-image probe failed for %s", resolved, exc_info=True)
        probe = None
    if probe is not None:
        levels = int(probe.levels or 1)
        page_count = int(probe.page_count or 1)
        axes_upper = str(probe.axes or "").upper()
        has_stack_axis = any(ax in axes_upper for ax in ("Q", "I", "T", "Z"))
        if levels > 1 and page_count == levels and not has_stack_axis:
            page_count = 1
        info["width"] = probe.width
        info["height"] = probe.height
        info["channels"] = probe.channels
        info["dtype"] = probe.dtype
        info["levels"] = levels
        info["page_count"] = page_count
        info["is_ome"] = probe.is_ome
        info["is_pyramidal"] = levels > 1
        info["huge_2d"] = max(probe.width, probe.height) >= 8192
        info["physical_pixel_size_x"] = probe.physical_pixel_size_x
        info["physical_pixel_size_y"] = probe.physical_pixel_size_y
        info["physical_pixel_unit"] = probe.physical_pixel_unit
    openslide_usable = bool(support.get("openslide", {}).get("usable"))
    if openslide_usable and is_tiff and not is_native_slide and probe is not None:
        # Generic TIFFs that are OME, non-8-bit, single-channel grayscale/label
        # masks, or multi-page stacks should route to tifffile/pyvips rather than
        # OpenSlide's 8-bit RGBA generic-tiff reader.
        dtype_norm = str(probe.dtype or "").lower()
        non_8bit = bool(dtype_norm) and dtype_norm not in {"uint8", "uchar"}
        single_channel = probe.channels is None or int(probe.channels) <= 1
        if (
            bool(probe.is_ome)
            or non_8bit
            or single_channel
            or int(info.get("page_count") or 1) > 1
        ):
            openslide_usable = False
    info["openslide_compatible"] = openslide_usable
    info["backend_support"] = support
    info["backend_capabilities"] = {
        name: data.get("capabilities")
        for name, data in support.items()
        if data.get("capabilities") is not None
    }
    info["recommended_backend"] = _recommended_large_image_backend_name(info, support)
    info["performance_hint"] = _performance_hint_for_backend(
        info, support, str(info["recommended_backend"])
    )
    return info, probe


def sniff_large_image(path: str | Path) -> dict[str, object]:
    info, _probe = _sniff_large_image_with_metadata(path)
    return info


def _probe_large_tiff_with_available_backend(
    path: Path,
    info: dict[str, object] | None = None,
    probed_metadata: LargeImageMetadata | None = None,
) -> LargeImageMetadata | None:
    if probed_metadata is not None:
        return probed_metadata
    sniffed = info if info is not None else sniff_large_image(path)
    support = dict(sniffed.get("backend_support") or {})
    if bool(support.get("tifffile", {}).get("usable")):
        try:
            with TiffFileBackend(path) as tif_backend:
                return tif_backend.probe()
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
        ):
            logger.debug(
                "TiffFileBackend probe failed for %s; trying fallback backends",
                path,
                exc_info=True,
            )
    for backend in (
        OpenSlideBackend(),
        VipsBackend(),
        QtImageBackend(),
        PillowImageBackend(),
    ):
        try:
            if not backend.can_handle(path):
                continue
            opened = backend.open(path)
            try:
                return opened.probe()
            finally:
                opened.close()
        except Exception:
            logger.debug(
                "Fallback probe failed for %s with %s",
                path,
                backend.name,
                exc_info=True,
            )
            continue
    return None


def _open_large_image_with_info(
    resolved: Path, info: dict[str, object]
) -> LargeImageBackend:
    support = dict(info.get("backend_support") or {})
    candidates: list[LargeImageBackend] = []
    has_multiple_pages = int(info.get("page_count") or 1) > 1
    if (
        not has_multiple_pages
        and bool(info.get("openslide_compatible"))
        and bool(support.get("openslide", {}).get("usable"))
    ):
        candidates.append(OpenSlideBackend())
    if (
        not has_multiple_pages
        and (
            bool(info.get("is_pyramidal"))
            or bool(info.get("huge_2d"))
            or not bool(support.get("tifffile", {}).get("usable"))
        )
        and bool(support.get("pyvips", {}).get("usable"))
    ):
        candidates.append(VipsBackend())
    if bool(support.get("tifffile", {}).get("usable")):
        candidates.append(TiffFileBackend())
    candidates.extend([QtImageBackend(), PillowImageBackend()])
    for backend in candidates:
        try:
            if backend.name in {"qt", "pillow"} and not backend.can_handle(resolved):
                continue
            return backend.open(resolved)
        except Exception:
            logger.debug(
                "Large image open failed for %s with %s",
                resolved,
                backend.name,
                exc_info=True,
            )
            continue
    return PillowImageBackend().open(resolved)


def open_large_image(path: str | Path) -> LargeImageBackend:
    resolved = Path(path)
    info = sniff_large_image(resolved)
    return _open_large_image_with_info(resolved, info)


def _ordered_backends_for_path(path: Path) -> list[LargeImageBackend]:
    backends = available_large_image_backends()
    if not (is_large_tiff_path(path) or is_openslide_path(path)):
        return backends
    preferred = ("openslide", "pyvips", "tifffile", "qt", "pillow")
    ordered: list[LargeImageBackend] = []
    for name in preferred:
        ordered.extend([backend for backend in backends if backend.name == name])
    return ordered


def load_image_with_backends(path: str | Path) -> LargeImageLoadResult:
    resolved = Path(path)
    if is_large_tiff_path(resolved) or is_openslide_path(resolved):
        info = sniff_large_image(resolved)
        backend = _open_large_image_with_info(resolved, info)
        try:
            result = backend.load()
        finally:
            backend.close()
        if result.metadata is not None:
            metadata = replace(
                result.metadata,
                recommended_backend=str(
                    info.get("recommended_backend")
                    or result.metadata.recommended_backend
                    or ""
                )
                or None,
                performance_hint=str(
                    info.get("performance_hint")
                    or result.metadata.performance_hint
                    or ""
                )
                or None,
            )
            return LargeImageLoadResult(qimage=result.qimage, metadata=metadata)
        return result
    for backend in _ordered_backends_for_path(resolved):
        if not backend.can_handle(resolved):
            continue
        try:
            opened = backend.open(resolved)
            try:
                return opened.load()
            finally:
                opened.close()
        except Exception:
            logger.debug(
                "Image load failed for %s with %s",
                resolved,
                backend.name,
                exc_info=True,
            )
            continue
    return load_with_pillow(resolved)


def probe_large_image(path: str | Path):
    resolved = Path(path)
    if is_large_tiff_path(resolved) or is_openslide_path(resolved):
        info, probed_meta = _sniff_large_image_with_metadata(resolved)
        metadata = _probe_large_tiff_with_available_backend(
            resolved, info=info, probed_metadata=probed_meta
        )
        if metadata is not None:
            metadata = replace(
                metadata,
                recommended_backend=str(
                    info.get("recommended_backend")
                    or metadata.recommended_backend
                    or ""
                )
                or None,
                performance_hint=str(
                    info.get("performance_hint") or metadata.performance_hint or ""
                )
                or None,
            )
        return metadata
    for backend in _ordered_backends_for_path(resolved):
        if not backend.can_handle(resolved):
            continue
        try:
            opened = backend.open(resolved)
            try:
                return opened.probe()
            finally:
                opened.close()
        except Exception:
            logger.debug(
                "Image probe failed for %s with %s",
                resolved,
                backend.name,
                exc_info=True,
            )
            continue
    return None
