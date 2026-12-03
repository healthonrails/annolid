"""Toolbar viewport video recording and snapshot widget for Annolid."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

from annolid.utils.logger import logger
from annolid.utils.qt2cv import convert_qt_image_to_rgb_cv_image

_CAPTURE_SOURCE_CHOICES = (
    ("active_view", "Active viewport (Canvas / 3D / Large TIFF)"),
    ("canvas", "Annotation canvas only"),
    ("window", "Full Annolid window"),
)

_FORMAT_CHOICES = (
    ("mp4", "MP4 Video (*.mp4)"),
    ("avi", "AVI Video - Motion JPEG (*.avi)"),
    ("mkv", "MKV Video (*.mkv)"),
)

_CODEC_CANDIDATES: dict[str, tuple[str, ...]] = {
    ".mp4": ("mp4v", "avc1", "H264", "XVID"),
    ".m4v": ("mp4v", "avc1", "XVID"),
    ".mov": ("mp4v", "avc1", "MJPG"),
    ".avi": ("MJPG", "XVID", "mp4v"),
    ".mkv": ("mp4v", "MJPG", "XVID"),
}

_DEFAULT_FPS = 30.0
_MIN_FPS = 1.0
_MAX_FPS = 120.0
_DEFAULT_QUEUE_MAXSIZE = 90
_HEADLESS_QPA_PLATFORMS = frozenset({"offscreen", "minimal", "minimalegl", "vnc"})
_GPU_WIDGET_CLASS_NAMES = frozenset(
    {
        "QWebEngineView",
        "RenderWidgetHostViewQtDelegateWidget",
        "QQuickWidget",
        "QOpenGLWidget",
    }
)


@dataclass
class RecordingConfig:
    """User-configurable settings for viewport recording."""

    fps: float = _DEFAULT_FPS
    match_source_fps: bool = True
    capture_source: str = "active_view"
    codec_format: str = "mp4"
    show_overlay: bool = False
    keep_aspect_ratio: bool = True
    max_queue_frames: int = _DEFAULT_QUEUE_MAXSIZE

    def normalized(self) -> "RecordingConfig":
        try:
            fps_val = float(self.fps)
            if not np.isfinite(fps_val):
                fps_val = _DEFAULT_FPS
        except (TypeError, ValueError):
            fps_val = _DEFAULT_FPS
        fps_val = max(_MIN_FPS, min(_MAX_FPS, fps_val))

        source = str(self.capture_source or "active_view").strip().lower()
        if source not in {"active_view", "canvas", "window"}:
            source = "active_view"

        fmt = str(self.codec_format or "mp4").strip().lower().lstrip(".")
        if fmt not in {"mp4", "avi", "mkv"}:
            fmt = "mp4"

        try:
            queue_cap = max(4, min(600, int(self.max_queue_frames)))
        except (TypeError, ValueError):
            queue_cap = _DEFAULT_QUEUE_MAXSIZE

        return RecordingConfig(
            fps=fps_val,
            match_source_fps=bool(self.match_source_fps),
            capture_source=source,
            codec_format=fmt,
            show_overlay=bool(self.show_overlay),
            keep_aspect_ratio=bool(self.keep_aspect_ratio),
            max_queue_frames=queue_cap,
        )


def normalize_even_size(width: int, height: int) -> tuple[int, int]:
    """Return even >= 2 pixel dimensions required by YUV420p/MP4 codecs."""
    w = max(2, int(width))
    h = max(2, int(height))
    if w % 2:
        w = max(2, w - 1)
    if h % 2:
        h = max(2, h - 1)
    return (w, h)


def fit_frame_to_size(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int],
    *,
    keep_aspect_ratio: bool = True,
) -> np.ndarray:
    """Resize or letterbox a BGR frame to exact ``(target_w, target_h)``."""
    target_w, target_h = int(target_size[0]), int(target_size[1])
    if target_w <= 0 or target_h <= 0:
        return frame_bgr
    src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if src_w == target_w and src_h == target_h:
        return np.ascontiguousarray(frame_bgr)
    if src_w <= 0 or src_h <= 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)

    if not keep_aspect_ratio:
        interp = (
            cv2.INTER_AREA
            if (target_w < src_w or target_h < src_h)
            else cv2.INTER_LINEAR
        )
        return np.ascontiguousarray(
            cv2.resize(frame_bgr, (target_w, target_h), interpolation=interp)
        )

    scale = min(target_w / float(src_w), target_h / float(src_h))
    scaled_w = max(1, min(target_w, int(round(src_w * scale))))
    scaled_h = max(1, min(target_h, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (scaled_w, scaled_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), (30, 22, 18), dtype=np.uint8)
    off_x = (target_w - scaled_w) // 2
    off_y = (target_h - scaled_h) // 2
    canvas[off_y : off_y + scaled_h, off_x : off_x + scaled_w] = resized
    return canvas


def format_elapsed_clock(seconds: float) -> str:
    """Format elapsed seconds as ``MM:SS`` (or ``H:MM:SS`` above one hour)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def stamp_recording_overlay(
    frame_bgr: np.ndarray, *, elapsed_s: float, frame_index: int
) -> np.ndarray:
    """Draw a compact recording timestamp and frame badge in the top-left corner."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[0] < 32 or frame_bgr.shape[1] < 120:
        return frame_bgr
    stamped = frame_bgr.copy()
    label = f"REC {format_elapsed_clock(elapsed_s)}  #{int(frame_index)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad_x, pad_y = 8, 6
    x0, y0 = 10, 10
    x1 = min(stamped.shape[1] - 1, x0 + tw + pad_x * 2 + 14)
    y1 = min(stamped.shape[0] - 1, y0 + th + baseline + pad_y * 2)
    roi = stamped[y0:y1, x0:x1]
    if roi.size > 0:
        roi[:] = (roi.astype(np.float32) * 0.45).astype(np.uint8)
    dot_x = x0 + pad_x + 4
    dot_y = y0 + (y1 - y0) // 2
    cv2.circle(stamped, (dot_x, dot_y), 4, (55, 65, 245), -1, lineType=cv2.LINE_AA)
    text_org = (x0 + pad_x + 14, y0 + pad_y + th)
    cv2.putText(
        stamped,
        label,
        text_org,
        font,
        scale,
        (240, 244, 248),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return stamped


def codec_candidates_for_path(path: Path) -> tuple[str, ...]:
    """Return ordered FourCC codec candidates suited to ``path.suffix``."""
    return _CODEC_CANDIDATES.get(path.suffix.lower(), ("mp4v", "MJPG", "XVID"))


def compute_cfr_write_count(
    elapsed_s: float,
    fps: float,
    scheduled_frames: int,
    *,
    max_burst: int = 6,
) -> int:
    """Compute how many CFR frame slots to emit for ``elapsed_s`` to avoid speed drift.

    Returns ``0`` if capture ticked ahead of schedule, ``1`` on nominal cadence,
    or up to ``max_burst`` to bridge minor UI stalls without freezing or
    ballooning output after long pauses.
    """
    if fps <= 0.0 or not np.isfinite(elapsed_s) or elapsed_s < 0.0:
        return 1
    if scheduled_frames <= 0:
        return 1
    target_total = int(elapsed_s * fps) + 1
    delta = target_total - int(scheduled_frames)
    if delta <= 0:
        return 0
    return min(max(1, int(max_burst)), delta)


def _is_headless_qpa() -> bool:
    """Return True when Qt is running on a headless/offscreen QPA platform."""
    platform = ""
    try:
        platform = str(QtGui.QGuiApplication.platformName() or "").strip().lower()
    except Exception:
        platform = ""
    if not platform:
        platform = str(os.environ.get("QT_QPA_PLATFORM", "") or "").strip().lower()
    return platform in _HEADLESS_QPA_PLATFORMS


def _is_gpu_widget_instance(widget: Any) -> bool:
    if widget is None:
        return False
    for cls in type(widget).__mro__:
        if cls.__name__ in _GPU_WIDGET_CLASS_NAMES:
            return True
    return callable(getattr(widget, "grabFramebuffer", None))


def widget_uses_gpu_surface(widget: Any) -> bool:
    """Detect whether ``widget`` or a visible child uses a GPU-composited surface."""
    if widget is None:
        return False
    if _is_gpu_widget_instance(widget):
        return True
    web_view = getattr(widget, "_web_view", None)
    if web_view is not None:
        try:
            if not hasattr(web_view, "isVisible") or web_view.isVisible():
                return True
        except RuntimeError:
            pass
    if isinstance(widget, QtWidgets.QWidget):
        try:
            for child in widget.findChildren(QtWidgets.QWidget):
                if _is_gpu_widget_instance(child):
                    try:
                        if child.isVisible():
                            return True
                    except RuntimeError:
                        continue
        except RuntimeError:
            return False
    return False


def _grab_native_window_region(widget: Any) -> Optional[QtGui.QPixmap]:
    """Capture ``widget`` from its native backing window via ``QScreen.grabWindow``.

    This captures GPU-composited child surfaces (such as Chromium/WebEngine 3D
    or PDF views) that can render blank under software ``QWidget.grab()``.
    """
    if widget is None or not hasattr(widget, "winId"):
        return None
    if hasattr(widget, "isVisible") and not widget.isVisible():
        return None
    width = int(widget.width()) if hasattr(widget, "width") else 0
    height = int(widget.height()) if hasattr(widget, "height") else 0
    if width <= 0 or height <= 0:
        return None

    top_win = widget.window() if hasattr(widget, "window") else widget
    if top_win is None:
        top_win = widget
    try:
        win_id = int(top_win.winId())
    except (TypeError, ValueError, RuntimeError):
        return None
    if not win_id:
        return None

    screen = None
    if hasattr(top_win, "windowHandle"):
        handle = top_win.windowHandle()
        if handle is not None:
            screen = handle.screen()
    if screen is None:
        screen = QtGui.QGuiApplication.primaryScreen()
    if screen is None:
        return None

    rel_x, rel_y = 0, 0
    if widget is not top_win and hasattr(widget, "mapTo"):
        origin = widget.mapTo(top_win, QtCore.QPoint(0, 0))
        rel_x, rel_y = int(origin.x()), int(origin.y())

    pixmap = screen.grabWindow(win_id, rel_x, rel_y, width, height)
    if pixmap is None or pixmap.isNull() or pixmap.width() <= 0 or pixmap.height() <= 0:
        return None
    return pixmap


def capture_widget_pixmap(
    widget: Any,
    *,
    allow_native_grab: Optional[bool] = None,
) -> Optional[QtGui.QPixmap]:
    """Capture a ``QPixmap`` from ``widget`` with OpenGL and WebEngine fallbacks."""
    if widget is None:
        return None

    # 1. Direct OpenGL framebuffer readback when the target is a visible QOpenGLWidget.
    grab_fb = getattr(widget, "grabFramebuffer", None)
    if callable(grab_fb):
        is_valid = widget.isValid() if hasattr(widget, "isValid") else True
        is_visible = widget.isVisible() if hasattr(widget, "isVisible") else True
        if is_valid and is_visible:
            try:
                fb_img = grab_fb()
                if fb_img is not None and not fb_img.isNull():
                    return QtGui.QPixmap.fromImage(fb_img)
            except Exception as exc:
                logger.debug("grabFramebuffer fallback to widget.grab: %s", exc)

    native_allowed = (
        (not _is_headless_qpa())
        if allow_native_grab is None
        else bool(allow_native_grab)
    )
    tried_native = False

    # 2. Prefer native window capture for GPU-composited views (QWebEngineView /
    #    Three.js / PDF / Web viewers) on live desktop displays.
    if native_allowed and widget_uses_gpu_surface(widget):
        tried_native = True
        try:
            native_pm = _grab_native_window_region(widget)
            if native_pm is not None and not native_pm.isNull():
                return native_pm
        except Exception as exc:
            logger.debug("Native window grab fallback to widget.grab: %s", exc)

    # 3. Standard Qt widget grab (fast path for Canvas, Large TIFF, headless tests).
    pixmap = widget.grab()
    if pixmap is not None and not pixmap.isNull():
        return pixmap

    # 4. Last-resort native window grab if widget.grab() returned null on desktop.
    if native_allowed and not tried_native:
        try:
            native_pm = _grab_native_window_region(widget)
            if native_pm is not None and not native_pm.isNull():
                return native_pm
        except Exception as exc:
            logger.debug("Last-resort native window grab failed: %s", exc)
    return pixmap


def _unique_fallback_path(base_path: Path) -> Path:
    """Return ``base_path`` or a numbered sibling so fallback never overwrites files."""
    if not base_path.exists():
        return base_path
    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent
    for idx in range(1, 1000):
        candidate = parent / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
    return base_path


def open_video_writer_with_fallback(
    output_path: Path,
    fps: float,
    size: tuple[int, int],
    *,
    writer_factory: Callable[[str, int, float, tuple[int, int]], Any] = cv2.VideoWriter,
) -> tuple[Any, str]:
    """Open an OpenCV VideoWriter trying format-appropriate FourCC fallbacks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for codec in codec_candidates_for_path(output_path):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = None
        try:
            writer = writer_factory(str(output_path), fourcc, float(fps), size)
            if writer is not None and writer.isOpened():
                return writer, codec
        except Exception as exc:
            logger.debug("VideoWriter probe failed for codec %s: %s", codec, exc)
        if writer is not None:
            try:
                writer.release()
            except (cv2.error, OSError, RuntimeError, AttributeError):
                logger.debug(
                    "Failed releasing video writer during codec probe %s",
                    codec,
                    exc_info=True,
                )
        # Clean any 0-byte stub created by a failed codec probe.
        try:
            if output_path.exists() and output_path.stat().st_size == 0:
                output_path.unlink()
        except OSError:
            pass
    return None, ""


def open_video_writer_for_recording(
    output_path: Path,
    fps: float,
    size: tuple[int, int],
    *,
    allow_container_fallback: bool = True,
    writer_factory: Callable[[str, int, float, tuple[int, int]], Any] = cv2.VideoWriter,
) -> tuple[Any, str, Path]:
    """Open a VideoWriter, falling back to AVI (MJPG) if the requested container fails."""
    writer, codec = open_video_writer_with_fallback(
        output_path, fps, size, writer_factory=writer_factory
    )
    if writer is not None:
        return writer, codec, output_path

    if allow_container_fallback and output_path.suffix.lower() != ".avi":
        fallback_path = _unique_fallback_path(output_path.with_suffix(".avi"))
        writer, codec = open_video_writer_with_fallback(
            fallback_path, fps, size, writer_factory=writer_factory
        )
        if writer is not None:
            return writer, codec, fallback_path

    return None, "", output_path


class _AsyncFrameWriter:
    """Bounded background thread that writes BGR frames to ``cv2.VideoWriter``."""

    def __init__(
        self,
        video_writer: Any,
        *,
        max_queue_frames: int = _DEFAULT_QUEUE_MAXSIZE,
    ) -> None:
        self._writer = video_writer
        self._queue: queue.Queue[Optional[tuple[np.ndarray, int]]] = queue.Queue(
            maxsize=max(4, int(max_queue_frames))
        )
        self._lock = threading.Lock()
        self._written_frames = 0
        self._dropped_frames = 0
        self._error: Optional[str] = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="annolid-video-recorder",
            daemon=True,
        )
        self._thread.start()

    @property
    def written_frames(self) -> int:
        with self._lock:
            return int(self._written_frames)

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return int(self._dropped_frames)

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def submit(self, frame_bgr: np.ndarray, repeat: int = 1) -> bool:
        """Enqueue a frame without blocking the Qt GUI thread."""
        if self._closed:
            return False
        count = max(1, int(repeat))
        try:
            self._queue.put_nowait((frame_bgr, count))
            return True
        except queue.Full:
            with self._lock:
                self._dropped_frames += count
            return False

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        return
                    frame_bgr, repeat = item
                    for _ in range(repeat):
                        self._writer.write(frame_bgr)
                        with self._lock:
                            self._written_frames += 1
                except Exception as exc:
                    with self._lock:
                        if self._error is None:
                            self._error = str(exc)
                    logger.warning("Video recording writer error: %s", exc)
                    return
                finally:
                    self._queue.task_done()
        finally:
            try:
                if self._writer is not None:
                    self._writer.release()
            except Exception as exc:
                logger.debug("Error releasing video writer: %s", exc)

    def stop(self, timeout_s: float = 10.0) -> tuple[int, int, Optional[str]]:
        """Flush queued frames, stop the writer thread, and release VideoWriter."""
        if not self._closed:
            self._closed = True
            # Guarantee sentinel delivery even if queue is momentarily full.
            while True:
                try:
                    self._queue.put(None, timeout=0.2)
                    break
                except queue.Full:
                    try:
                        dropped = self._queue.get_nowait()
                        self._queue.task_done()
                        if dropped is not None:
                            with self._lock:
                                self._dropped_frames += int(dropped[1])
                    except queue.Empty:
                        pass
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.5, float(timeout_s)))
        with self._lock:
            return int(self._written_frames), int(self._dropped_frames), self._error


class RecordingSettingsDialog(QtWidgets.QDialog):
    """Compact settings dialog for toolbar viewport recording."""

    def __init__(
        self, config: RecordingConfig, parent: Optional[QtWidgets.QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Recording Settings"))
        self.setMinimumWidth(360)
        cfg = config.normalized()

        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        self.source_combo = QtWidgets.QComboBox(self)
        for key, label in _CAPTURE_SOURCE_CHOICES:
            self.source_combo.addItem(self.tr(label), key)
        src_idx = self.source_combo.findData(cfg.capture_source)
        if src_idx >= 0:
            self.source_combo.setCurrentIndex(src_idx)
        form.addRow(self.tr("Capture source:"), self.source_combo)

        self.format_combo = QtWidgets.QComboBox(self)
        for key, label in _FORMAT_CHOICES:
            self.format_combo.addItem(self.tr(label), key)
        fmt_idx = self.format_combo.findData(cfg.codec_format)
        if fmt_idx >= 0:
            self.format_combo.setCurrentIndex(fmt_idx)
        form.addRow(self.tr("Default format:"), self.format_combo)

        self.fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.fps_spin.setRange(_MIN_FPS, _MAX_FPS)
        self.fps_spin.setDecimals(1)
        self.fps_spin.setSingleStep(5.0)
        self.fps_spin.setValue(cfg.fps)
        form.addRow(self.tr("Target FPS:"), self.fps_spin)

        self.match_source_fps_cb = QtWidgets.QCheckBox(
            self.tr("Match loaded video FPS when available"), self
        )
        self.match_source_fps_cb.setChecked(cfg.match_source_fps)
        form.addRow("", self.match_source_fps_cb)

        self.overlay_cb = QtWidgets.QCheckBox(
            self.tr("Burn elapsed time && frame counter badge"), self
        )
        self.overlay_cb.setChecked(cfg.show_overlay)
        form.addRow("", self.overlay_cb)

        self.aspect_cb = QtWidgets.QCheckBox(
            self.tr("Preserve aspect ratio on resize (letterbox)"), self
        )
        self.aspect_cb.setChecked(cfg.keep_aspect_ratio)
        form.addRow("", self.aspect_cb)

        layout.addLayout(form)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def config(self) -> RecordingConfig:
        return RecordingConfig(
            fps=float(self.fps_spin.value()),
            match_source_fps=self.match_source_fps_cb.isChecked(),
            capture_source=str(self.source_combo.currentData() or "active_view"),
            codec_format=str(self.format_combo.currentData() or "mp4"),
            show_overlay=self.overlay_cb.isChecked(),
            keep_aspect_ratio=self.aspect_cb.isChecked(),
        ).normalized()


class RecordingWidget(QtWidgets.QWidget):
    """Encapsulates toolbar viewport video recording, pause/resume, and snapshots."""

    recording_started = QtCore.Signal(str)
    recording_stopped = QtCore.Signal(str, int, float)
    recording_paused_changed = QtCore.Signal(bool)
    recording_status_changed = QtCore.Signal(str)
    recording_failed = QtCore.Signal(str)

    def __init__(
        self,
        canvas: Any,
        fps: float = _DEFAULT_FPS,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        active_view_getter: Optional[Callable[[], Any]] = None,
        window_getter: Optional[Callable[[], Any]] = None,
        source_fps_getter: Optional[Callable[[], Optional[float]]] = None,
        default_dir_getter: Optional[Callable[[], Optional[str]]] = None,
        source_stem_getter: Optional[Callable[[], Optional[str]]] = None,
        settings_getter: Optional[Callable[[], Any]] = None,
    ) -> None:
        super().__init__(parent)
        self._canvas_getter = (
            canvas if callable(canvas) else (lambda canvas_ref=canvas: canvas_ref)
        )
        self._active_view_getter = active_view_getter
        self._window_getter = window_getter
        self._source_fps_getter = source_fps_getter
        self._default_dir_getter = default_dir_getter
        self._source_stem_getter = source_stem_getter
        self._settings_getter = settings_getter

        self.fps = float(fps) if fps is not None else _DEFAULT_FPS
        self._config = RecordingConfig(fps=self.fps).normalized()
        self._load_persisted_config()

        self.is_recording = False
        self.is_paused = False
        self._starting = False
        self.video_writer: Any = None
        self._async_writer: Optional[_AsyncFrameWriter] = None
        self.output_filename: Optional[str] = None
        self.last_saved_path: Optional[str] = None
        self._last_directory: Optional[str] = None
        self.capture_timer: Optional[QtCore.QTimer] = None
        self._target_size: Optional[tuple[int, int]] = None
        self._active_fps: float = self._config.fps
        self._active_codec: str = ""
        self._recording_started_mono: float = 0.0
        self._pause_started_mono: float = 0.0
        self._paused_total_s: float = 0.0
        self._scheduled_frames: int = 0
        self._last_clock_label: str = ""

        self.here = Path(__file__).resolve().parent.parent
        self.record_icon = QtGui.QIcon(str(self.here / "icons/record.png"))
        self.stop_record_icon = QtGui.QIcon(str(self.here / "icons/stop_record.png"))

        # Primary toolbar toggle action
        self.record_action = QtWidgets.QAction(self.record_icon, "Record", self)
        self.record_action.setIconText("Record")
        self.record_action.setCheckable(True)
        self.record_action.setToolTip(
            self.tr(
                "Record active viewport to video (right-click for Pause, Snapshot & Settings)"
            )
        )
        self.record_action.setStatusTip(
            self.tr("Start or stop recording the active viewport to MP4/AVI/MKV")
        )
        self.record_action.toggled.connect(self.toggle_record)

        # Secondary actions (exposed via context menu & View/Settings menus)
        self.pause_action = QtWidgets.QAction(self.tr("Pause Recording"), self)
        self.pause_action.setCheckable(True)
        self.pause_action.setEnabled(False)
        self.pause_action.toggled.connect(self.set_paused)

        self.snapshot_action = QtWidgets.QAction(self.tr("Save View Snapshot…"), self)
        self.snapshot_action.setStatusTip(
            self.tr("Save a high-resolution PNG/JPEG image of the current view")
        )
        self.snapshot_action.triggered.connect(
            lambda _checked=False: self.save_snapshot()
        )

        self.settings_action = QtWidgets.QAction(self.tr("Recording Settings…"), self)
        self.settings_action.setStatusTip(
            self.tr("Configure recording source, FPS, format, and timestamp overlay")
        )
        self.settings_action.triggered.connect(
            lambda _checked=False: self.open_settings_dialog()
        )

        self.open_last_folder_action = QtWidgets.QAction(
            self.tr("Open Last Recording Folder"), self
        )
        self.open_last_folder_action.setEnabled(False)
        self.open_last_folder_action.triggered.connect(
            lambda _checked=False: self.open_last_recording_folder()
        )

    # ------------------------------------------------------------------ config
    @property
    def config(self) -> RecordingConfig:
        return self._config

    def set_config(self, config: RecordingConfig) -> None:
        self._config = config.normalized()
        self.fps = self._config.fps
        self._save_persisted_config()

    def _settings_object(self) -> Any:
        if callable(self._settings_getter):
            try:
                return self._settings_getter()
            except Exception:
                return None
        return None

    def _load_persisted_config(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "value"):
            return
        try:
            fps = settings.value("recording/fps", self._config.fps)
            match_src = settings.value(
                "recording/match_source_fps", self._config.match_source_fps
            )
            source = settings.value(
                "recording/capture_source", self._config.capture_source
            )
            fmt = settings.value("recording/codec_format", self._config.codec_format)
            overlay = settings.value(
                "recording/show_overlay", self._config.show_overlay
            )
            aspect = settings.value(
                "recording/keep_aspect_ratio", self._config.keep_aspect_ratio
            )
            last_dir = settings.value("recording/last_directory", "")
            self._config = RecordingConfig(
                fps=float(fps) if fps not in (None, "") else self._config.fps,
                match_source_fps=self._as_bool(match_src, True),
                capture_source=str(source or "active_view"),
                codec_format=str(fmt or "mp4"),
                show_overlay=self._as_bool(overlay, False),
                keep_aspect_ratio=self._as_bool(aspect, True),
            ).normalized()
            self.fps = self._config.fps
            if isinstance(last_dir, str) and last_dir.strip():
                self._last_directory = last_dir.strip()
        except Exception as exc:
            logger.debug("Unable to load recording settings: %s", exc)

    def _save_persisted_config(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "setValue"):
            return
        try:
            settings.setValue("recording/fps", float(self._config.fps))
            settings.setValue(
                "recording/match_source_fps", bool(self._config.match_source_fps)
            )
            settings.setValue("recording/capture_source", self._config.capture_source)
            settings.setValue("recording/codec_format", self._config.codec_format)
            settings.setValue("recording/show_overlay", bool(self._config.show_overlay))
            settings.setValue(
                "recording/keep_aspect_ratio", bool(self._config.keep_aspect_ratio)
            )
            if self._last_directory:
                settings.setValue("recording/last_directory", self._last_directory)
        except Exception as exc:
            logger.debug("Unable to persist recording settings: %s", exc)

    @staticmethod
    def _as_bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
            return default
        if value is None:
            return default
        return bool(value)

    def build_menu(self, parent: Optional[QtWidgets.QWidget] = None) -> QtWidgets.QMenu:
        """Create a Recording menu containing start/stop, pause, snapshot, and settings."""
        menu = QtWidgets.QMenu(self.tr("&Recording"), parent or self.parentWidget())
        menu.addAction(self.record_action)
        menu.addAction(self.pause_action)
        menu.addSeparator()
        menu.addAction(self.snapshot_action)
        menu.addAction(self.open_last_folder_action)
        menu.addSeparator()
        menu.addAction(self.settings_action)
        return menu

    def attach_toolbar_button(
        self,
        button: QtWidgets.QWidget,
        menu: Optional[QtWidgets.QMenu] = None,
    ) -> None:
        """Attach the recording context menu to a toolbar button."""
        target_menu = menu if menu is not None else self.build_menu(button)
        button.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)

        def _show_context_menu(
            pos: QtCore.QPoint,
            btn: QtWidgets.QWidget = button,
            ctx_menu: QtWidgets.QMenu = target_menu,
        ) -> None:
            ctx_menu.exec_(btn.mapToGlobal(pos))

        button.customContextMenuRequested.connect(_show_context_menu)

    def open_settings_dialog(self) -> bool:
        if self.is_recording:
            QtWidgets.QMessageBox.information(
                self._dialog_parent(),
                self.tr("Recording Active"),
                self.tr(
                    "Stop the current recording before changing recording settings."
                ),
            )
            return False
        dialog = RecordingSettingsDialog(self._config, parent=self._dialog_parent())
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return False
        self.set_config(dialog.config())
        self._emit_status(
            self.tr("Recording settings updated (%s, %.0f FPS).")
            % (self._config.codec_format.upper(), self._config.fps)
        )
        return True

    # ------------------------------------------------------------------ toggle
    def toggle_record(self, checked: bool) -> None:
        if checked:
            self.start_recording()
        else:
            if (
                self.is_recording
                or self._async_writer is not None
                or self.video_writer is not None
            ):
                self.stop_recording()
            else:
                self._reset_ui_idle()

    def set_paused(self, paused: bool) -> None:
        if not self.is_recording:
            if self.pause_action.isChecked():
                with QtCore.QSignalBlocker(self.pause_action):
                    self.pause_action.setChecked(False)
            return
        want_paused = bool(paused)
        if want_paused == self.is_paused:
            return
        now = time.monotonic()
        if want_paused:
            self.is_paused = True
            self._pause_started_mono = now
            self.pause_action.setText(self.tr("Resume Recording"))
            elapsed = self.elapsed_seconds(now)
            self._update_recording_action_label(elapsed)
            self._emit_status(
                self.tr("Recording paused (%s).") % format_elapsed_clock(elapsed)
            )
        else:
            if self._pause_started_mono > 0.0:
                self._paused_total_s += max(0.0, now - self._pause_started_mono)
                self._pause_started_mono = 0.0
            self.is_paused = False
            self.pause_action.setText(self.tr("Pause Recording"))
            elapsed = self.elapsed_seconds(now)
            self._update_recording_action_label(elapsed)
            self._emit_status(
                self.tr("Recording resumed (%s).") % format_elapsed_clock(elapsed)
            )
        self.recording_paused_changed.emit(self.is_paused)

    def pause_recording(self) -> None:
        if self.is_recording and not self.is_paused:
            self.pause_action.setChecked(True)

    def resume_recording(self) -> None:
        if self.is_recording and self.is_paused:
            self.pause_action.setChecked(False)

    def elapsed_seconds(self, now_mono: Optional[float] = None) -> float:
        if self._recording_started_mono <= 0.0:
            return 0.0
        now = time.monotonic() if now_mono is None else float(now_mono)
        paused = self._paused_total_s
        if self.is_paused and self._pause_started_mono > 0.0:
            paused += max(0.0, now - self._pause_started_mono)
        return max(0.0, (now - self._recording_started_mono) - paused)

    # ------------------------------------------------------------------ start
    def start_recording(self, output_path: Optional[str | Path] = None) -> bool:
        if self.is_recording:
            return True
        if self._starting:
            return False
        self._starting = True
        try:
            return self._start_recording_impl(output_path)
        finally:
            self._starting = False

    def _start_recording_impl(self, output_path: Optional[str | Path] = None) -> bool:
        target_widget = self._resolve_target_widget()
        if target_widget is None:
            self._notify_canvas_missing_before_recording()
            return False

        selected_path = self._resolve_output_path(output_path)
        if selected_path is None:
            # User cancelled the save dialog — silently restore unchecked state.
            self._set_action_unchecked()
            return False

        # Grab initial frame BEFORE mutating recording state or opening VideoWriter
        # so invalid/empty viewports never leave stuck UI state or stub files.
        pixmap = self._grab_canvas_pixmap(target_widget)
        if pixmap is None or pixmap.isNull():
            self._notify_capture_error(
                self.tr("Unable to capture an image from the active view.")
            )
            return False

        initial_bgr = self._pixmap_to_bgr(pixmap)
        if initial_bgr is None or initial_bgr.size == 0:
            self._notify_capture_error(
                self.tr("Captured frame is empty. Open a view before recording.")
            )
            return False

        target_size = normalize_even_size(initial_bgr.shape[1], initial_bgr.shape[0])
        fps = self._resolve_effective_fps()

        writer, codec, actual_path = open_video_writer_for_recording(
            selected_path, fps, target_size
        )
        if writer is None:
            msg = self.tr("Could not open video writer for %s") % str(selected_path)
            QtWidgets.QMessageBox.critical(
                self._dialog_parent(), self.tr("Recording Error"), msg
            )
            self.recording_failed.emit(msg)
            self._set_action_unchecked()
            return False

        fell_back_container = actual_path != selected_path
        if fell_back_container:
            logger.warning(
                "Requested %s encoder unavailable; falling back to %s (%s).",
                selected_path.suffix or "video",
                actual_path,
                codec,
            )

        self._last_directory = str(actual_path.parent)
        self._save_persisted_config()

        self.output_filename = str(actual_path)
        self.video_writer = writer
        self._active_codec = codec
        self._active_fps = fps
        self._target_size = target_size
        self._async_writer = _AsyncFrameWriter(
            writer, max_queue_frames=self._config.max_queue_frames
        )
        self._recording_started_mono = time.monotonic()
        self._pause_started_mono = 0.0
        self._paused_total_s = 0.0
        self._scheduled_frames = 0
        self._last_clock_label = ""
        self.is_paused = False
        self.is_recording = True

        # Ensure checked state matches when start_recording() is called directly.
        if not self.record_action.isChecked():
            with QtCore.QSignalBlocker(self.record_action):
                self.record_action.setChecked(True)
        self.record_action.setIcon(self.stop_record_icon)
        self._update_recording_action_label(0.0)
        self.pause_action.setEnabled(True)
        with QtCore.QSignalBlocker(self.pause_action):
            self.pause_action.setChecked(False)
        self.pause_action.setText(self.tr("Pause Recording"))
        self.settings_action.setEnabled(False)

        # Write frame 0 immediately so even brief clips have valid content.
        frame0 = fit_frame_to_size(
            initial_bgr,
            target_size,
            keep_aspect_ratio=self._config.keep_aspect_ratio,
        )
        if self._config.show_overlay:
            frame0 = stamp_recording_overlay(frame0, elapsed_s=0.0, frame_index=0)
        if self._async_writer.submit(frame0, repeat=1):
            self._scheduled_frames = 1

        interval_ms = max(8, int(round(1000.0 / fps)))
        self.capture_timer = QtCore.QTimer(self)
        self.capture_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.capture_timer.timeout.connect(self.capture_frame)
        self.capture_timer.start(interval_ms)

        self.recording_started.emit(self.output_filename)
        if fell_back_container:
            self._emit_status(
                self.tr("%s codec unavailable; recording to %s (%dx%d @ %.1f FPS, %s)…")
                % (
                    (selected_path.suffix.lstrip(".") or "video").upper(),
                    actual_path.name,
                    target_size[0],
                    target_size[1],
                    fps,
                    codec,
                )
            )
        else:
            self._emit_status(
                self.tr("Recording %s (%dx%d @ %.1f FPS, %s)…")
                % (actual_path.name, target_size[0], target_size[1], fps, codec)
            )
        return True

    # ------------------------------------------------------------------ capture
    def capture_frame(self) -> None:
        """Capture the current frame from the target widget and write/enqueue BGR."""
        if not self.is_recording or self.is_paused:
            return

        if self._async_writer is not None and self._async_writer.error is not None:
            err = self._async_writer.error
            self._abort_recording_due_to_error(
                self.tr("Video encoding failed: %s") % err
            )
            return

        target_widget = self._resolve_target_widget()
        if target_widget is None:
            self._abort_recording_due_to_missing_canvas(
                self.tr("Active view is no longer available. Recording stopped.")
            )
            return

        pixmap = self._grab_canvas_pixmap(target_widget)
        if pixmap is None or pixmap.isNull():
            return

        frame_bgr = self._pixmap_to_bgr(pixmap)
        if frame_bgr is None or frame_bgr.size == 0:
            return

        if self._target_size is not None:
            frame_bgr = fit_frame_to_size(
                frame_bgr,
                self._target_size,
                keep_aspect_ratio=self._config.keep_aspect_ratio,
            )

        # Background-writer path (standard start_recording flow with CFR pacing)
        if self._async_writer is not None:
            elapsed = self.elapsed_seconds()
            repeat = compute_cfr_write_count(
                elapsed,
                self._active_fps,
                self._scheduled_frames,
            )
            if repeat > 0:
                if self._config.show_overlay:
                    frame_bgr = stamp_recording_overlay(
                        frame_bgr,
                        elapsed_s=elapsed,
                        frame_index=self._scheduled_frames,
                    )
                if self._async_writer.submit(frame_bgr, repeat=repeat):
                    self._scheduled_frames += repeat
            self._update_recording_action_label(elapsed)
            return

        # Direct synchronous path (preserved for unit tests injecting video_writer)
        if self.video_writer is not None:
            self.video_writer.write(frame_bgr)

    # ------------------------------------------------------------------ stop
    def stop_recording(self, show_message: bool = True) -> Optional[str]:
        was_active = (
            self.is_recording
            or self._async_writer is not None
            or self.video_writer is not None
        )
        elapsed_s = self.elapsed_seconds() if self.is_recording else 0.0
        output_path = self.output_filename

        self.is_recording = False
        self.is_paused = False

        if self.capture_timer is not None:
            try:
                if self.capture_timer.isActive():
                    self.capture_timer.stop()
                self.capture_timer.deleteLater()
            except RuntimeError:
                pass
            self.capture_timer = None

        written_frames = 0
        dropped_frames = 0
        writer_error: Optional[str] = None

        if self._async_writer is not None:
            written_frames, dropped_frames, writer_error = self._async_writer.stop()
            self._async_writer = None
            self.video_writer = None
        elif self.video_writer is not None:
            try:
                if (
                    hasattr(self.video_writer, "isOpened")
                    and self.video_writer.isOpened()
                ):
                    self.video_writer.release()
                elif hasattr(self.video_writer, "release"):
                    self.video_writer.release()
            except Exception as exc:
                logger.debug("Error releasing synchronous video writer: %s", exc)
            self.video_writer = None

        self.output_filename = None
        self._target_size = None
        self._recording_started_mono = 0.0
        self._pause_started_mono = 0.0
        self._paused_total_s = 0.0
        self._scheduled_frames = 0
        self._reset_ui_idle()

        if not was_active or not output_path:
            return None

        out_file = Path(output_path)
        file_exists = out_file.exists() and out_file.stat().st_size > 0
        if not file_exists:
            try:
                if out_file.exists():
                    out_file.unlink()
            except OSError:
                pass
            if written_frames == 0:
                msg = self.tr("No frames were captured; recording discarded.")
            else:
                msg = (
                    self.tr(
                        "Encoder produced an empty file for %s; try AVI (MJPG) in Recording Settings."
                    )
                    % out_file.name
                )
            self.recording_failed.emit(msg)
            self._emit_status(msg)
            if show_message:
                QtWidgets.QMessageBox.warning(
                    self._dialog_parent(), self.tr("Recording Empty"), msg
                )
            return None

        self.last_saved_path = str(out_file)
        self.open_last_folder_action.setEnabled(True)
        self.recording_stopped.emit(
            str(out_file), int(written_frames), float(elapsed_s)
        )

        size_mb = (
            out_file.stat().st_size / (1024.0 * 1024.0) if out_file.exists() else 0.0
        )
        drop_note = f", {dropped_frames} dropped" if dropped_frames > 0 else ""
        summary = self.tr("Saved recording %s (%d frames, %s, %.2f MB%s)") % (
            out_file.name,
            written_frames,
            format_elapsed_clock(elapsed_s),
            size_mb,
            drop_note,
        )
        if writer_error:
            summary = f"{summary} — warning: {writer_error}"
        self._emit_status(summary)

        if show_message:
            QtWidgets.QMessageBox.information(
                self._dialog_parent(),
                self.tr("Recording Saved"),
                self.tr(
                    "Recording saved to:\n%s\n\nFrames: %d  |  Duration: %s  |  Size: %.2f MB"
                )
                % (
                    str(out_file),
                    written_frames,
                    format_elapsed_clock(elapsed_s),
                    size_mb,
                ),
            )
        return str(out_file)

    # ------------------------------------------------------------------ snapshot
    def save_snapshot(self, output_path: Optional[str | Path] = None) -> Optional[str]:
        """Save a single PNG/JPEG snapshot of the active viewport."""
        target_widget = self._resolve_target_widget()
        if target_widget is None:
            QtWidgets.QMessageBox.warning(
                self._dialog_parent(),
                self.tr("Snapshot Error"),
                self.tr("Active view is not available for snapshot capture."),
            )
            return None
        pixmap = self._grab_canvas_pixmap(target_widget)
        if pixmap is None or pixmap.isNull():
            QtWidgets.QMessageBox.warning(
                self._dialog_parent(),
                self.tr("Snapshot Error"),
                self.tr("Unable to capture snapshot from the active view."),
            )
            return None

        if output_path is None:
            default_dir = self._resolve_default_directory()
            stem = self._resolve_source_stem()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            suggested = str(Path(default_dir) / f"{stem}_snapshot_{timestamp}.png")
            chosen, chosen_filter = QtWidgets.QFileDialog.getSaveFileName(
                self._dialog_parent(),
                self.tr("Save View Snapshot"),
                suggested,
                self.tr("PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)"),
            )
            if not chosen:
                return None
            dest = Path(chosen).expanduser()
            if not dest.suffix:
                suffix = ".jpg" if "jpeg" in str(chosen_filter).lower() else ".png"
                dest = dest.with_suffix(suffix)
        else:
            dest = Path(output_path).expanduser()
            if not dest.suffix:
                dest = dest.with_suffix(".png")

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_name(f".{dest.name}.{os.getpid()}.tmp{dest.suffix}")
        try:
            saved = bool(pixmap.toImage().save(str(tmp_dest)))
            if not saved or not tmp_dest.exists():
                raise OSError(f"Qt failed to encode snapshot to {dest}")
            os.replace(tmp_dest, dest)
        except Exception as exc:
            try:
                tmp_dest.unlink(missing_ok=True)
            except OSError:
                pass
            QtWidgets.QMessageBox.critical(
                self._dialog_parent(),
                self.tr("Snapshot Error"),
                self.tr("Failed to save snapshot:\n%s") % str(exc),
            )
            return None

        self._last_directory = str(dest.parent)
        self.last_saved_path = str(dest)
        self.open_last_folder_action.setEnabled(True)
        self._save_persisted_config()
        self._emit_status(self.tr("Snapshot saved: %s") % dest.name)
        return str(dest)

    def open_last_recording_folder(self) -> bool:
        folder = None
        if self.last_saved_path:
            folder = str(Path(self.last_saved_path).parent)
        elif self._last_directory:
            folder = self._last_directory
        if not folder or not Path(folder).exists():
            return False
        return bool(QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))

    # ------------------------------------------------------------------ internals
    def _dialog_parent(self) -> QtWidgets.QWidget:
        parent = self.parentWidget()
        return parent if parent is not None else self

    def _emit_status(self, text: str) -> None:
        self.recording_status_changed.emit(str(text))

    def _update_recording_action_label(self, elapsed_s: float) -> None:
        clock = format_elapsed_clock(elapsed_s)
        prefix = "Paused" if self.is_paused else "Stop"
        key = f"{prefix}:{clock}"
        if key == self._last_clock_label:
            return
        self._last_clock_label = key
        self.record_action.setText(
            f"Stop Recording ({clock})"
            if not self.is_paused
            else f"Recording Paused ({clock})"
        )
        self.record_action.setIconText(f"{prefix}\n{clock}")

    def _reset_ui_idle(self) -> None:
        self._last_clock_label = ""
        self._set_action_unchecked()
        self.pause_action.setEnabled(False)
        with QtCore.QSignalBlocker(self.pause_action):
            self.pause_action.setChecked(False)
        self.pause_action.setText(self.tr("Pause Recording"))
        self.settings_action.setEnabled(True)

    def _resolve_default_directory(self) -> str:
        if self._last_directory and Path(self._last_directory).is_dir():
            return self._last_directory
        if callable(self._default_dir_getter):
            try:
                candidate = self._default_dir_getter()
                if candidate and Path(candidate).is_dir():
                    return str(candidate)
            except (OSError, RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed resolving default recording directory from getter",
                    exc_info=True,
                )
        return str(Path.home())

    def _resolve_source_stem(self) -> str:
        if callable(self._source_stem_getter):
            try:
                stem = str(self._source_stem_getter() or "").strip()
                if stem:
                    safe = "".join(
                        ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in stem
                    ).strip("_")
                    if safe:
                        return safe[:64]
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed resolving recording source stem from getter", exc_info=True
                )
        return "canvas"

    def _resolve_output_path(self, output_path: Optional[str | Path]) -> Optional[Path]:
        if output_path is not None:
            path = Path(output_path).expanduser()
            if not path.suffix:
                path = path.with_suffix(f".{self._config.codec_format}")
            return path

        default_dir = self._resolve_default_directory()
        stem = self._resolve_source_stem()
        ext = self._config.codec_format
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suggested = str(Path(default_dir) / f"{stem}_recording_{timestamp}.{ext}")
        filters = ";;".join(label for _key, label in _FORMAT_CHOICES)
        selected_filter = dict(_FORMAT_CHOICES).get(ext, _FORMAT_CHOICES[0][1])

        chosen, chosen_filter = QtWidgets.QFileDialog.getSaveFileName(
            self._dialog_parent(),
            self.tr("Save Recording As"),
            suggested,
            filters,
            selected_filter,
        )
        if not chosen:
            return None

        dest = Path(chosen).expanduser()
        if not dest.suffix:
            inferred = ext
            for key, label in _FORMAT_CHOICES:
                if label == chosen_filter:
                    inferred = key
                    break
            dest = dest.with_suffix(f".{inferred}")
        return dest

    def _resolve_effective_fps(self) -> float:
        if self._config.match_source_fps and callable(self._source_fps_getter):
            try:
                src_fps = self._source_fps_getter()
                if src_fps is not None:
                    val = float(src_fps)
                    if np.isfinite(val) and _MIN_FPS <= val <= _MAX_FPS:
                        return val
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed resolving source FPS for video recording", exc_info=True
                )
        return float(self._config.fps)

    def _resolve_target_widget(self) -> Any:
        source = self._config.capture_source
        if source == "window" and callable(self._window_getter):
            try:
                win = self._window_getter()
                if win is not None:
                    return win
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed resolving target window for video recording", exc_info=True
                )
        if source == "active_view" and callable(self._active_view_getter):
            try:
                active = self._active_view_getter()
                if active is not None:
                    return active
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed resolving active view for video recording", exc_info=True
                )
        return self._canvas_or_none()

    def _pixmap_to_bgr(self, pixmap: QtGui.QPixmap) -> Optional[np.ndarray]:
        qimage = pixmap.toImage()
        if qimage.isNull():
            return None
        rgb = convert_qt_image_to_rgb_cv_image(qimage)
        if rgb.size == 0:
            return None
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def _notify_canvas_missing_before_recording(self) -> None:
        QtWidgets.QMessageBox.warning(
            self._dialog_parent(),
            self.tr("Recording Error"),
            self.tr("Canvas is no longer available. Recording cannot be started."),
        )
        self._set_action_unchecked()

    def _notify_capture_error(self, message: str) -> None:
        QtWidgets.QMessageBox.warning(
            self._dialog_parent(), self.tr("Recording Error"), message
        )
        self.recording_failed.emit(message)
        self._set_action_unchecked()

    def _abort_recording_due_to_missing_canvas(self, message: str) -> None:
        # Stop timer and writer BEFORE opening a modal dialog to avoid nested
        # timer re-entrancy while the warning dialog runs its own event loop.
        self.stop_recording(show_message=False)
        self.recording_failed.emit(message)
        QtWidgets.QMessageBox.warning(
            self._dialog_parent(), self.tr("Recording Aborted"), message
        )

    def _abort_recording_due_to_error(self, message: str) -> None:
        self.stop_recording(show_message=False)
        self.recording_failed.emit(message)
        QtWidgets.QMessageBox.critical(
            self._dialog_parent(), self.tr("Recording Error"), message
        )

    def _canvas_or_none(self) -> Any:
        try:
            return self._canvas_getter()
        except Exception:  # pragma: no cover - conservative guard
            return None

    def _grab_canvas_pixmap(self, canvas: Any) -> Optional[QtGui.QPixmap]:
        try:
            return capture_widget_pixmap(canvas)
        except RuntimeError:
            if self.is_recording:
                self._abort_recording_due_to_missing_canvas(
                    self.tr("Canvas was closed while recording.")
                )
            return None

    def _set_action_unchecked(self) -> None:
        if self.record_action.isChecked():
            with QtCore.QSignalBlocker(self.record_action):
                self.record_action.setChecked(False)
        self.record_action.setIcon(self.record_icon)
        self.record_action.setText("Record")
        self.record_action.setIconText("Record")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        if self.is_recording or self._async_writer is not None:
            self.stop_recording(show_message=False)
        super().closeEvent(event)


__all__ = [
    "RecordingConfig",
    "RecordingSettingsDialog",
    "RecordingWidget",
    "capture_widget_pixmap",
    "codec_candidates_for_path",
    "compute_cfr_write_count",
    "fit_frame_to_size",
    "format_elapsed_clock",
    "normalize_even_size",
    "open_video_writer_for_recording",
    "open_video_writer_with_fallback",
    "stamp_recording_overlay",
    "widget_uses_gpu_surface",
]
