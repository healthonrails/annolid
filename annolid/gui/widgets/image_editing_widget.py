"""DreamLite2 Canvas Video Frame Editing dock widget and background execution host."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, List, Optional, Tuple
import uuid

import cv2
import numpy as np
from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.image_editing_panel import (
    ImageEditingConfig,
    ImageEditingWidget,
    _save_pil_atomic,
)
from annolid.gui.workers import FlexibleWorker
from annolid.image_editing.backend import create_backend
from annolid.image_editing.errors import EditCancelledError, ImageEditingError
from annolid.image_editing.types import (
    DREAMLITE2_REPO_ID,
    ImageEditRequest,
    ImageEditResult,
)
from annolid.services.video_frame_edits import (
    VideoFrameEditStore,
    export_edited_video,
)

try:
    from annolid.utils.annotation_compat import shape_to_mask  # type: ignore
except (ImportError, OSError):
    shape_to_mask = None  # type: ignore

logger = logging.getLogger(__name__)

_MAX_CACHED_PIPELINES = 2
_MAX_PREVIEW_TEMP_FILES = 24


@dataclass(frozen=True)
class _RangeEditResult:
    """Internal result payload emitted after a video frame-range batch edit."""

    edited_frames: List[int]
    last_frame_index: Optional[int]


@dataclass(frozen=True)
class _VideoExportResult:
    """Internal result payload emitted after exporting an edited video."""

    summary: dict[str, Any]


@dataclass(frozen=True)
class _OnnxExportResult:
    """Internal result payload emitted after converting DreamLite2 to ONNX."""

    report: dict[str, Any]


class ImageEditingDockWidget(QtWidgets.QDockWidget):
    """Dock host managing DreamLite2 canvas frame editing, mask painting, and export."""

    _progressSignal = QtCore.Signal(str, int, int)

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window.tr("Image Editing (DreamLite2)"), window)
        self.window = window
        self.setObjectName("ImageEditingDock")

        self.editor_widget = ImageEditingWidget(self)
        self._connect_editor_signals()
        self.setWidget(self.editor_widget)
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
            | QtWidgets.QDockWidget.DockWidgetClosable
        )

        self._progressSignal.connect(
            self._on_progress_update, QtCore.Qt.QueuedConnection
        )

        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[FlexibleWorker] = None
        self._bridge: Optional[object] = None
        self._active_backend: Optional[object] = None
        self._cancel_requested: bool = False
        self._run_started_mono: float = 0.0
        self._last_result_meta: dict[str, Any] = {}
        self._last_prompt: str = ""
        self._last_range_video_key: Optional[str] = None
        self._cache_lock = threading.Lock()
        self._backend_cache: OrderedDict[tuple, object] = OrderedDict()
        self._owned_temp_paths: List[Path] = []
        self._pinned_temp_paths: set[Path] = set()
        self._hid_unrelated_docks: bool = False

        self.visibilityChanged.connect(self._on_dock_visibility_changed)
        self._connect_canvas_signals()
        self._load_persisted_preferences()
        self.refresh_canvas_frame_state()
        self.destroyed.connect(lambda *_: self.shutdown())

    def _connect_editor_signals(self) -> None:
        ed = self.editor_widget
        ed.runRequested.connect(self._handle_request)
        ed.runRangeRequested.connect(self._handle_range_request)
        ed.cancelRequested.connect(self.cancel_job)
        ed.unloadRequested.connect(self.unload_cached_backends)
        ed.exportOnnxRequested.connect(self._on_export_onnx_requested)
        ed.matchFrameSizeRequested.connect(self._match_active_frame_size)
        ed.applyPreviewToFrameRequested.connect(self._apply_result_to_active_frame)
        ed.loadPreviewOnCanvasRequested.connect(self._load_result_on_canvas)

        ed.maskToolChanged.connect(self._on_mask_tool_changed)
        ed.brushSizeChanged.connect(self._on_brush_size_changed)
        ed.maskFromShapesRequested.connect(self._on_import_shapes_to_mask)
        ed.maskUndoRequested.connect(self._on_undo_mask_stroke)
        ed.maskInvertRequested.connect(self._on_invert_mask)
        ed.maskClearRequested.connect(self._on_clear_mask)

        ed.showEditedToggled.connect(self._on_show_edited_toggled)
        ed.compareToggled.connect(self._on_compare_toggled)
        ed.compareSplitChanged.connect(self._on_compare_split_changed)
        ed.undoFrameEditRequested.connect(self._on_undo_frame_edit)
        ed.redoFrameEditRequested.connect(self._on_redo_frame_edit)
        ed.revertFrameEditRequested.connect(self._on_revert_frame_edit)
        ed.jumpToFrameRequested.connect(self._on_jump_to_frame)
        ed.exportVideoRequested.connect(self._on_export_edited_video)
        ed.clearAllEditsRequested.connect(self._on_clear_all_edits)

    def _connect_canvas_signals(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is None:
            return
        mask_sig = getattr(canvas, "editMaskChanged", None)
        if mask_sig is not None and hasattr(mask_sig, "connect"):
            mask_sig.connect(self._sync_mask_status_from_canvas)
        tool_sig = getattr(canvas, "editMaskToolChanged", None)
        if tool_sig is not None and hasattr(tool_sig, "connect"):
            tool_sig.connect(self.editor_widget.sync_mask_tool_buttons)
        radius_sig = getattr(canvas, "editMaskBrushRadiusChanged", None)
        if radius_sig is not None and hasattr(radius_sig, "connect"):
            radius_sig.connect(self.editor_widget.sync_brush_size_spin)
        split_sig = getattr(canvas, "frameCompareSplitChanged", None)
        if split_sig is not None and hasattr(split_sig, "connect"):
            split_sig.connect(self._on_canvas_compare_split_changed)

    def _has_active_canvas_image(self) -> bool:
        """Return True when the main window has an active video frame or canvas image."""
        if getattr(self.window, "video_file", None) and (
            getattr(self.window, "frame_number", None) is not None
        ):
            return True
        img = getattr(self.window, "image", None)
        if isinstance(img, QtGui.QImage) and not img.isNull():
            return True
        canvas = getattr(self.window, "canvas", None)
        pm = getattr(canvas, "pixmap", None) if canvas is not None else None
        if isinstance(pm, QtGui.QPixmap) and not pm.isNull():
            return True
        getter = getattr(self.window, "_get_pil_image_from_state", None)
        if callable(getter):
            try:
                return getter() is not None
            except Exception:
                return False
        return False

    def _related_docks_to_keep(self) -> List[QtWidgets.QDockWidget]:
        keep: List[QtWidgets.QDockWidget] = [self]
        if getattr(self.window, "video_file", None):
            timeline = getattr(self.window, "timeline_dock", None)
            if isinstance(timeline, QtWidgets.QDockWidget):
                keep.append(timeline)
        return keep

    def hide_unrelated_docks(self) -> None:
        """Auto-hide other unrelated docks on the host window for focused editing."""
        set_vis = getattr(self.window, "set_unrelated_docks_visible", None)
        if callable(set_vis):
            self._hid_unrelated_docks = True
            set_vis(False, exclude=self._related_docks_to_keep())

    def _restore_unrelated_docks(self) -> None:
        if not self._hid_unrelated_docks:
            return
        self._hid_unrelated_docks = False
        set_vis = getattr(self.window, "set_unrelated_docks_visible", None)
        if callable(set_vis):
            set_vis(True)

    def _on_dock_visibility_changed(self, visible: bool) -> None:
        if visible:
            if (
                not self._hid_unrelated_docks
                and not getattr(self, "_suppress_auto_hide", False)
                and not getattr(self.window, "_restoring_unrelated_docks", False)
                and self.window.isVisible()
            ):
                self.hide_unrelated_docks()
            if not self._has_active_canvas_image():
                self.set_mode("text_to_image")
            self.refresh_canvas_frame_state()
        else:
            # Only restore unrelated docks when this dock itself was explicitly
            # hidden/closed — not when the host window is minimized or tabbed.
            if self._hid_unrelated_docks and self.isHidden():
                self._restore_unrelated_docks()

    def show_or_raise(self, *, hide_other_docks: bool = True) -> None:
        if hide_other_docks:
            self.hide_unrelated_docks()
        self._suppress_auto_hide = not hide_other_docks
        try:
            if self.isHidden():
                self.show()
            self.raise_()
        finally:
            self._suppress_auto_hide = False
        try:
            target_w = min(380, max(320, int(self.window.width() * 0.27)))
            self.window.resizeDocks([self], [target_w], QtCore.Qt.Horizontal)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug("Could not resize Image Editing dock on show", exc_info=True)
        self.refresh_canvas_frame_state()

    def set_mode(self, mode: str) -> None:
        idx = self.editor_widget.mode_combo.findData(mode)
        if idx >= 0:
            self.editor_widget.mode_combo.setCurrentIndex(idx)

    def set_mask_brush_active(self, active: bool) -> None:
        tool = "brush" if active else None
        self.editor_widget.sync_mask_tool_buttons(tool)
        self._on_mask_tool_changed(tool)

    def on_active_frame_changed(self, _frame_idx: int) -> None:
        self.refresh_canvas_frame_state()

    def refresh_canvas_frame_state(self) -> None:
        """Synchronize frame banner, undo/redo/compare controls, mask readout, and list."""
        is_video = bool(getattr(self.window, "video_file", None))
        total_frames = int(getattr(self.window, "num_frames", 0) or 0)
        frame_index: Optional[int] = None
        if is_video and getattr(self.window, "frame_number", None) is not None:
            frame_index = int(self.window.frame_number)
        elif self._has_active_canvas_image():
            frame_index = 0

        has_edit_fn = getattr(self.window, "has_edited_video_frame", None)
        has_edit = bool(has_edit_fn()) if callable(has_edit_fn) else False
        can_undo_fn = getattr(self.window, "can_undo_canvas_frame_edit", None)
        can_undo = bool(can_undo_fn()) if callable(can_undo_fn) else False
        can_redo_fn = getattr(self.window, "can_redo_canvas_frame_edit", None)
        can_redo = bool(can_redo_fn()) if callable(can_redo_fn) else False
        show_fn = getattr(self.window, "is_showing_edited_video_frames", None)
        show_edited = bool(show_fn()) if callable(show_fn) else True

        canvas = getattr(self.window, "canvas", None)
        compare_enabled = bool(
            canvas is not None
            and callable(getattr(canvas, "isFrameCompareEnabled", None))
            and canvas.isFrameCompareEnabled()
        )
        compare_split = (
            float(canvas.frameCompareSplit())
            if canvas is not None
            and callable(getattr(canvas, "frameCompareSplit", None))
            else 0.5
        )
        self.editor_widget.update_canvas_frame_banner(
            is_video=is_video,
            frame_index=frame_index,
            total_frames=total_frames,
            has_edit=has_edit,
            can_undo=can_undo,
            can_redo=can_redo,
            show_edited=show_edited,
            compare_enabled=compare_enabled,
            compare_split=compare_split,
        )
        video_key = str(getattr(self.window, "video_file", None) or "")
        if is_video and video_key and video_key != self._last_range_video_key:
            self._last_range_video_key = video_key
            max_idx = max(0, total_frames - 1)
            start_val = int(frame_index or 0)
            self.editor_widget.range_start_spin.setValue(min(max_idx, start_val))
            self.editor_widget.range_end_spin.setValue(min(max_idx, start_val + 5))
        elif not is_video:
            self._last_range_video_key = None

        if canvas is not None:
            if callable(getattr(canvas, "editMaskTool", None)):
                self.editor_widget.sync_mask_tool_buttons(canvas.editMaskTool())
            if callable(getattr(canvas, "editMaskBrushRadius", None)):
                self.editor_widget.sync_brush_size_spin(canvas.editMaskBrushRadius())
        self._sync_mask_status_from_canvas()

        get_store = getattr(self.window, "get_video_frame_edit_store", None)
        store = get_store(create=False) if callable(get_store) else None
        entries = store.list_edited_frames() if store is not None else []
        self.editor_widget.update_edited_frames_list(entries)

    # ------------------------------------------------------------------
    # Canvas mask & compare slots
    # ------------------------------------------------------------------
    def _sync_mask_status_from_canvas(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is None:
            return
        has_mask = bool(
            callable(getattr(canvas, "hasEditMask", None)) and canvas.hasEditMask()
        )
        ratio = (
            float(canvas.editMaskCoverageRatio())
            if callable(getattr(canvas, "editMaskCoverageRatio", None))
            else 0.0
        )
        can_undo = bool(
            callable(getattr(canvas, "canUndoEditMaskStroke", None))
            and canvas.canUndoEditMaskStroke()
        )
        self.editor_widget.update_mask_status(
            has_mask=has_mask, coverage_ratio=ratio, can_undo=can_undo
        )

    def _on_mask_tool_changed(self, tool: Optional[str]) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "setEditMaskTool", None)):
            try:
                canvas.setEditMaskTool(
                    tool, brush_radius=int(self.editor_widget.brush_size_spin.value())
                )
            except RuntimeError:
                return
            if tool is not None:
                self.set_mode("inpaint")

    def _on_brush_size_changed(self, radius: int) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(
            getattr(canvas, "setEditMaskBrushRadius", None)
        ):
            canvas.setEditMaskBrushRadius(int(radius))

    def _on_import_shapes_to_mask(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is None or not callable(
            getattr(canvas, "importSelectedShapesToEditMask", None)
        ):
            return
        if canvas.importSelectedShapesToEditMask():
            self.set_mode("inpaint")
            self._set_status_text("Imported selected shapes into edit mask.")
        else:
            self._set_status_text(
                "Select one or more polygon/box shapes on the canvas first."
            )

    def _on_undo_mask_stroke(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "undoEditMaskStroke", None)):
            canvas.undoEditMaskStroke()

    def _on_invert_mask(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "invertEditMask", None)):
            canvas.invertEditMask()

    def _on_clear_mask(self) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "clearEditMask", None)):
            canvas.clearEditMask()

    def _on_show_edited_toggled(self, enabled: bool) -> None:
        setter = getattr(self.window, "set_show_edited_video_frames", None)
        if callable(setter):
            setter(bool(enabled))
        self.refresh_canvas_frame_state()

    def _on_compare_toggled(self, enabled: bool) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(
            getattr(canvas, "setFrameCompareEnabled", None)
        ):
            canvas.setFrameCompareEnabled(bool(enabled))
        self.editor_widget.compare_slider.setEnabled(bool(enabled))

    def _on_compare_split_changed(self, ratio: float) -> None:
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and callable(
            getattr(canvas, "setFrameCompareSplit", None)
        ):
            canvas.setFrameCompareSplit(float(ratio))

    def _on_canvas_compare_split_changed(self, ratio: float) -> None:
        self.editor_widget.compare_slider.blockSignals(True)
        self.editor_widget.compare_slider.setValue(
            int(round(max(0.0, min(1.0, float(ratio))) * 100))
        )
        self.editor_widget.compare_slider.blockSignals(False)

    def _on_undo_frame_edit(self) -> None:
        fn = getattr(self.window, "undo_canvas_frame_edit", None)
        if callable(fn):
            fn()
        self.refresh_canvas_frame_state()

    def _on_redo_frame_edit(self) -> None:
        fn = getattr(self.window, "redo_canvas_frame_edit", None)
        if callable(fn):
            fn()
        self.refresh_canvas_frame_state()

    def _on_revert_frame_edit(self) -> None:
        fn = getattr(self.window, "revert_canvas_frame_edit", None)
        if callable(fn):
            fn()
        self.refresh_canvas_frame_state()

    def _on_jump_to_frame(self, frame_idx: int) -> None:
        setter = getattr(self.window, "setFrameNumber", None)
        if callable(setter):
            setter(int(frame_idx))

    def _on_clear_all_edits(self) -> None:
        get_store = getattr(self.window, "get_video_frame_edit_store", None)
        store = get_store(create=False) if callable(get_store) else None
        if store is None or not store.list_edited_frames():
            return
        reply = QtWidgets.QMessageBox.question(
            self.window,
            self.window.tr("Clear All Video Frame Edits"),
            self.window.tr(
                "Remove all saved DreamLite2 edits for this video? "
                "The original source video and annotations remain untouched."
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        removed = store.clear_all()
        refresher = getattr(self.window, "_refresh_current_canvas_frame_display", None)
        if callable(refresher):
            refresher()
        self.refresh_canvas_frame_state()
        self._set_status_text(f"Cleared {removed} edited frame(s).")

    # ------------------------------------------------------------------
    # Worker execution: single frame, frame range, and video export
    # ------------------------------------------------------------------
    def _set_status_text(self, text: str) -> None:
        try:
            self.editor_widget.status_label.setText(text)
        except RuntimeError:
            pass

    @QtCore.Slot(str, int, int)
    def _on_progress_update(self, message: str, step: int, total: int) -> None:
        try:
            self.editor_widget.set_progress_status(message, step, total)
        except RuntimeError:
            pass

    def _set_busy(self, busy: bool, status: str = "") -> None:
        self.editor_widget.run_button.setEnabled(not busy)
        self.editor_widget.run_range_button.setEnabled(not busy)
        self.editor_widget.export_onnx_button.setEnabled(not busy)
        self.editor_widget.export_video_button.setEnabled(
            (not busy) and self.editor_widget.edited_frames_list.count() > 0
        )
        self.editor_widget.cancel_button.setEnabled(busy)
        if busy:
            self.editor_widget.set_progress_status(status, 0, 0)
        else:
            self.editor_widget.progress_bar.setVisible(False)

    def _launch_worker(self, fn, *args, status: str) -> None:
        self._cancel_requested = False
        with self._cache_lock:
            self._active_backend = None
        self._run_started_mono = time.monotonic()
        self._set_busy(True, status)

        from annolid.gui.qt_threads import attach_worker_to_thread

        self._worker = FlexibleWorker(fn, *args)
        self._thread, self._bridge = attach_worker_to_thread(self._worker, owner=self)
        self._thread.started.connect(self._worker.run)
        self._bridge.connect(
            self._worker.finished_signal, self._handle_finished, arity=1
        )
        self._worker.finished_signal.connect(
            self._thread.quit, QtCore.Qt.DirectConnection
        )
        self._thread.start()

    def _is_busy(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def _emit_progress(self, stage: str, step: int, total: int) -> None:
        try:
            self._progressSignal.emit(stage, int(step), int(total))
        except RuntimeError:
            pass

    def cancel_job(self) -> None:
        self._cancel_requested = True
        with self._cache_lock:
            backend = self._active_backend
        if backend is not None and hasattr(backend, "cancel"):
            try:
                backend.cancel()
            except (RuntimeError, OSError, AttributeError, ImageEditingError):
                logger.debug(
                    "Failed cancelling active DreamLite2 backend", exc_info=True
                )
        if self._worker is not None:
            try:
                self._worker.request_stop()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed requesting stop on image-editing worker", exc_info=True
                )
        self._set_status_text("Cancelling…")

    def unload_cached_backends(self) -> None:
        with self._cache_lock:
            cached_items = list(self._backend_cache.values())
            self._backend_cache.clear()
        for backend in cached_items:
            if hasattr(backend, "unload"):
                try:
                    backend.unload()
                except (RuntimeError, OSError, AttributeError, ImageEditingError):
                    logger.debug(
                        "Failed unloading cached DreamLite2 backend", exc_info=True
                    )
        self._set_status_text("Cached DreamLite2 model unloaded.")

    def _cleanup_unpinned_temp_files(self, *, keep_recent: int = 0) -> None:
        keep_limit = max(0, int(keep_recent))
        removable = [
            p for p in self._owned_temp_paths if p not in self._pinned_temp_paths
        ]
        to_delete = removable[:-keep_limit] if keep_limit > 0 else removable
        for path in to_delete:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        deleted_set = set(to_delete)
        self._owned_temp_paths = [
            p for p in self._owned_temp_paths if p not in deleted_set
        ]

    def shutdown(self, wait_ms: int = 2000) -> None:
        """Cancel any active worker, stop brush mode, unload weights, and clean temps."""
        try:
            self.set_mask_brush_active(False)
        except RuntimeError:
            pass
        self.cancel_job()
        thread = self._thread
        worker = self._worker
        bridge = self._bridge
        self._worker = None
        self._thread = None
        self._bridge = None
        if thread is not None:
            from annolid.gui.qt_threads import retire_thread

            retire_thread(thread, worker, bridge=bridge, wait_ms=int(wait_ms))
        with self._cache_lock:
            self._active_backend = None
        self.unload_cached_backends()
        self._cleanup_unpinned_temp_files(keep_recent=0)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.set_mask_brush_active(False)
        self._save_persisted_preferences()
        self._restore_unrelated_docks()
        super().closeEvent(event)

    def _settings_object(self):
        return getattr(self.window, "settings", None)

    def _load_persisted_preferences(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "value"):
            return
        try:
            variant = str(
                settings.value("image_editing/dreamlite2_variant", "") or ""
            ).strip()
            if variant:
                idx = self.editor_widget.variant_combo.findData(variant)
                if idx >= 0:
                    self.editor_widget.variant_combo.setCurrentIndex(idx)

            model_id = settings.value("image_editing/dreamlite2_model_id", "")
            if isinstance(model_id, str) and model_id.strip():
                self.editor_widget.model_id_edit.setText(model_id.strip())

            device = settings.value("image_editing/device", "")
            if isinstance(device, str) and device.strip():
                self.editor_widget.device_combo.setCurrentText(device.strip())

            dtype = settings.value("image_editing/dtype", "")
            if isinstance(dtype, str) and dtype.strip():
                idx = self.editor_widget.dtype_combo.findData(dtype.strip())
                if idx >= 0:
                    self.editor_widget.dtype_combo.setCurrentIndex(idx)

            runtime = settings.value("image_editing/runtime", "")
            if isinstance(runtime, str) and runtime.strip():
                idx = self.editor_widget.runtime_combo.findData(runtime.strip())
                if idx >= 0:
                    self.editor_widget.runtime_combo.setCurrentIndex(idx)

            onnx_ep = settings.value("image_editing/onnx_provider", "")
            if isinstance(onnx_ep, str) and onnx_ep.strip():
                idx = self.editor_widget.onnx_provider_combo.findData(onnx_ep.strip())
                if idx >= 0:
                    self.editor_widget.onnx_provider_combo.setCurrentIndex(idx)

            cur_runtime = str(self.editor_widget.runtime_combo.currentData() or "auto")
            cur_model = (
                self.editor_widget.model_id_edit.text().strip() or DREAMLITE2_REPO_ID
            )
            cur_variant = str(
                self.editor_widget.variant_combo.currentData() or "mobile"
            )
            if cur_runtime in ("auto", "onnx"):
                from annolid.image_editing.backend import (
                    resolve_dreamlite2_onnx_source,
                )

                local_onnx = resolve_dreamlite2_onnx_source(
                    cur_model, variant=cur_variant, runtime=cur_runtime
                )
                if local_onnx:
                    self.editor_widget.model_id_edit.setText(local_onnx)
                    onnx_idx = self.editor_widget.runtime_combo.findData("onnx")
                    if onnx_idx >= 0:
                        self.editor_widget.runtime_combo.setCurrentIndex(onnx_idx)
                    self.editor_widget.status_label.setText(
                        f"Ready (local ONNX: {Path(local_onnx).name})"
                    )
                elif cur_model.lower() == DREAMLITE2_REPO_ID.lower():
                    from annolid.image_editing.onnx_hub import (
                        get_published_dreamlite2_onnx_release,
                        is_onnx_auto_download_enabled,
                    )

                    rel = get_published_dreamlite2_onnx_release(cur_variant)
                    if rel is not None and is_onnx_auto_download_enabled():
                        self.editor_widget.status_label.setText(
                            f"Ready (DreamLite2 ONNX ~{rel.total_size_mb:.0f} MB auto-downloads & caches on first run)"
                        )
        except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
            logger.debug(
                "Failed loading persisted DreamLite2 preferences", exc_info=True
            )

    def _save_persisted_preferences(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "setValue"):
            return
        try:
            settings.setValue(
                "image_editing/dreamlite2_variant",
                str(self.editor_widget.variant_combo.currentData() or "mobile"),
            )
            settings.setValue(
                "image_editing/dreamlite2_model_id",
                self.editor_widget.model_id_edit.text().strip(),
            )
            settings.setValue(
                "image_editing/device",
                self.editor_widget.device_combo.currentText().strip(),
            )
            settings.setValue(
                "image_editing/dtype",
                str(self.editor_widget.dtype_combo.currentData() or "auto"),
            )
            settings.setValue(
                "image_editing/runtime",
                str(self.editor_widget.runtime_combo.currentData() or "auto"),
            )
            settings.setValue(
                "image_editing/onnx_provider",
                str(self.editor_widget.onnx_provider_combo.currentData() or "auto"),
            )
        except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
            logger.debug(
                "Failed saving persisted DreamLite2 preferences", exc_info=True
            )

    def _match_active_frame_size(self) -> None:
        getter = getattr(self.window, "_get_pil_image_from_state", None)
        img = getter() if callable(getter) else None
        if img is None:
            self.editor_widget.status_label.setText("No active frame loaded.")
            return
        w = max(64, min(4096, int(img.width)))
        h = max(64, min(4096, int(img.height)))
        custom_idx = self.editor_widget.size_preset_combo.findData("custom")
        if custom_idx >= 0:
            self.editor_widget.size_preset_combo.setCurrentIndex(custom_idx)
        self.editor_widget.width_spin.setValue(w)
        self.editor_widget.height_spin.setValue(h)
        self.editor_widget.status_label.setText(f"Matched frame size: {w}×{h}")

    def _prepare_and_run_backend(
        self, cfg: ImageEditingConfig, request: ImageEditRequest
    ) -> ImageEditResult:
        if self._cancel_requested:
            raise EditCancelledError("DreamLite2 run cancelled.")
        backend = self._get_backend(cfg)
        with self._cache_lock:
            self._active_backend = backend
        if self._cancel_requested:
            raise EditCancelledError("DreamLite2 run cancelled.")
        return _run_backend(backend, request, progress_callback=self._emit_progress)

    def _handle_request(self, cfg: ImageEditingConfig) -> None:
        if self._is_busy():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Busy"),
                self.window.tr("A DreamLite2 job is already running. Please wait."),
            )
            return

        self._save_persisted_preferences()
        try:
            request = self._build_request(cfg)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Invalid configuration"),
                str(exc),
            )
            return

        self._last_prompt = cfg.prompt
        self._launch_worker(
            self._prepare_and_run_backend,
            cfg,
            request,
            status=f"Starting DreamLite2 ({cfg.variant})…",
        )

    def _handle_range_request(
        self, cfg: ImageEditingConfig, start_frame: int, end_frame: int, step: int
    ) -> None:
        if self._is_busy():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Busy"),
                self.window.tr("A DreamLite2 job is already running. Please wait."),
            )
            return
        video_file = getattr(self.window, "video_file", None)
        if not video_file:
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("No video open"),
                self.window.tr("Open a video before running a frame-range edit."),
            )
            return
        if cfg.mode == "text_to_image":
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Unsupported mode for range edit"),
                self.window.tr(
                    "Choose 'Edit Current Frame', 'Inpaint Mask / Selected Shapes', "
                    "or 'Compose with References' for video frame-range editing."
                ),
            )
            return

        get_store = getattr(self.window, "get_video_frame_edit_store", None)
        store = get_store(create=True) if callable(get_store) else None
        if store is None:
            return

        canvas = getattr(self.window, "canvas", None)
        painted_mask = (
            canvas.getEditMaskImage()
            if canvas is not None
            and callable(getattr(canvas, "getEditMaskImage", None))
            else None
        )
        if cfg.mode == "inpaint" and painted_mask is None:
            getter = getattr(self.window, "_get_pil_image_from_state", None)
            cur_img = getter() if callable(getter) else None
            if cur_img is not None:
                try:
                    painted_mask = self._mask_from_selected_shapes(cur_img)
                except ValueError as exc:
                    QtWidgets.QMessageBox.warning(
                        self.window,
                        self.window.tr("Missing edit mask"),
                        str(exc),
                    )
                    return

        ref_images: Optional[List[Image.Image]] = None
        if cfg.ref_image_paths:
            ref_images = []
            for path in cfg.ref_image_paths:
                with Image.open(path) as im:
                    ref_images.append(im.convert("RGB").copy())
        if cfg.mode == "ref_image_edit" and not ref_images:
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Missing reference image"),
                self.window.tr(
                    "Select at least one reference image for range composition."
                ),
            )
            return

        self._save_persisted_preferences()
        self._launch_worker(
            self._run_frame_range_job,
            cfg,
            str(video_file),
            store,
            int(start_frame),
            int(end_frame),
            max(1, int(step)),
            painted_mask,
            ref_images,
            status=f"Editing frames {start_frame}–{end_frame}…",
        )

    def _run_frame_range_job(
        self,
        cfg: ImageEditingConfig,
        video_file: str,
        store: VideoFrameEditStore,
        start_frame: int,
        end_frame: int,
        step: int,
        mask_image: Optional[Image.Image],
        ref_images: Optional[List[Image.Image]],
    ) -> _RangeEditResult:
        if self._cancel_requested:
            raise EditCancelledError("Frame range edit cancelled.")
        backend = self._get_backend(cfg)
        with self._cache_lock:
            self._active_backend = backend

        frame_indices = list(range(start_frame, end_frame + 1, step))
        total = len(frame_indices)
        edited_done: List[int] = []

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            raise ImageEditingError(f"Could not open video file: {video_file}")
        try:
            current_pos: Optional[int] = None
            for pos, frame_idx in enumerate(frame_indices, start=1):
                if self._cancel_requested:
                    raise EditCancelledError("Frame range edit cancelled.")
                if (
                    current_pos is None
                    or frame_idx < current_pos
                    or (frame_idx - current_pos) > 10
                ):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    current_pos = frame_idx
                else:
                    while current_pos < frame_idx:
                        if not cap.grab():
                            break
                        current_pos += 1
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                current_pos = frame_idx + 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(frame_rgb, mode="RGB")

                self._emit_progress(
                    f"Editing frame {frame_idx} ({pos}/{total})…", pos - 1, total
                )
                req = ImageEditRequest(
                    mode=cfg.mode,
                    prompt=cfg.prompt,
                    negative_prompt=cfg.negative_prompt,
                    width=cfg.width,
                    height=cfg.height,
                    steps=cfg.steps,
                    cfg_scale=cfg.cfg_scale,
                    text_guidance_scale=cfg.text_guidance_scale,
                    image_guidance_scale=cfg.image_guidance_scale,
                    seed=(cfg.seed if cfg.seed is not None else None),
                    init_image=pil_frame,
                    mask_image=(mask_image if cfg.mode == "inpaint" else None),
                    ref_images=ref_images,
                    num_images=1,
                    mask_dilate=cfg.mask_dilate,
                    mask_feather=cfg.mask_feather,
                    preserve_unmasked=cfg.preserve_unmasked,
                )
                res = _run_backend(backend, req)
                if res.images:
                    out_img = res.images[0]
                    if out_img.size != pil_frame.size:
                        out_img = out_img.resize(
                            pil_frame.size, Image.Resampling.LANCZOS
                        )
                    store.apply_edit(
                        frame_idx,
                        out_img,
                        prompt=cfg.prompt,
                        mode=cfg.mode,
                        variant=cfg.variant,
                        seed=res.meta.get("seed"),
                    )
                    edited_done.append(frame_idx)
                self._emit_progress(
                    f"Edited frame {frame_idx} ({pos}/{total})", pos, total
                )
        finally:
            cap.release()

        return _RangeEditResult(
            edited_frames=edited_done,
            last_frame_index=(edited_done[-1] if edited_done else None),
        )

    def _on_export_edited_video(self) -> None:
        if self._is_busy():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Busy"),
                self.window.tr("Wait for the active job to finish before exporting."),
            )
            return
        video_file = getattr(self.window, "video_file", None)
        if not video_file:
            return
        get_store = getattr(self.window, "get_video_frame_edit_store", None)
        store = get_store(create=False) if callable(get_store) else None
        if store is None or not store.list_edited_frames():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("No edited frames"),
                self.window.tr("Apply at least one frame edit before exporting."),
            )
            return

        src_path = Path(str(video_file)).expanduser()
        suggested = str(src_path.with_name(f"{src_path.stem}_edited.mp4"))
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window,
            self.window.tr("Export Edited Video"),
            suggested,
            "MP4 Video (*.mp4);;AVI Video (*.avi)",
        )
        if not chosen:
            return
        dest = Path(chosen).expanduser()
        if not dest.suffix:
            dest = dest.with_suffix(".mp4")

        self._launch_worker(
            self._run_video_export_job,
            str(src_path),
            str(dest),
            store,
            status="Exporting edited video…",
        )

    def _run_video_export_job(
        self,
        source_video: str,
        output_video: str,
        store: VideoFrameEditStore,
    ) -> _VideoExportResult:
        def _progress(frame_idx: int, total: int) -> None:
            if frame_idx == 1 or frame_idx == total or frame_idx % 10 == 0:
                self._emit_progress(
                    f"Exporting video frame {frame_idx}/{total}…", frame_idx, total
                )

        try:
            summary = export_edited_video(
                source_video,
                output_video,
                store,
                cancel_check=lambda: self._cancel_requested,
                progress_callback=_progress,
            )
        except InterruptedError as exc:
            raise EditCancelledError(str(exc)) from exc
        return _VideoExportResult(summary=summary)

    def _build_request(self, cfg: ImageEditingConfig) -> ImageEditRequest:
        mode = cfg.mode
        init_image: Optional[Image.Image] = None
        mask_image: Optional[Image.Image] = None
        ref_images: Optional[List[Image.Image]] = None

        if mode in ("image_to_image", "inpaint", "ref_image_edit"):
            getter = getattr(self.window, "_get_pil_image_from_state", None)
            init_image = getter() if callable(getter) else None
            if mode in ("image_to_image", "inpaint") and init_image is None:
                # Allow generating directly onto an empty canvas without requiring
                # the user to open an existing image first.
                mode = "text_to_image"

        if mode == "inpaint":
            mask_image = self._resolve_inpaint_mask(init_image)

        if mode == "ref_image_edit":
            loaded_refs: List[Image.Image] = []
            for path in cfg.ref_image_paths:
                with Image.open(path) as im:
                    loaded_refs.append(im.convert("RGB").copy())
            if not loaded_refs and init_image is not None:
                loaded_refs.append(init_image.convert("RGB").copy())
            if not loaded_refs:
                mode = "text_to_image"
            else:
                ref_images = loaded_refs

        return ImageEditRequest(
            mode=mode,
            prompt=cfg.prompt,
            negative_prompt=cfg.negative_prompt,
            width=cfg.width,
            height=cfg.height,
            steps=cfg.steps,
            cfg_scale=cfg.cfg_scale,
            text_guidance_scale=cfg.text_guidance_scale,
            image_guidance_scale=cfg.image_guidance_scale,
            seed=cfg.seed,
            init_image=init_image,
            mask_image=mask_image,
            ref_images=ref_images,
            num_images=cfg.num_images,
            mask_dilate=cfg.mask_dilate,
            mask_feather=cfg.mask_feather,
            preserve_unmasked=cfg.preserve_unmasked,
        )

    def _resolve_inpaint_mask(self, image: Optional[Image.Image]) -> Image.Image:
        """Combine painted canvas edit mask and/or selected annotation shapes."""
        if image is None:
            raise ValueError("No image available for mask generation.")

        canvas = getattr(self.window, "canvas", None)
        painted_arr: Optional[np.ndarray] = None
        if canvas is not None and callable(getattr(canvas, "getEditMaskArray", None)):
            painted_arr = canvas.getEditMaskArray()

        shapes_arr: Optional[np.ndarray] = None
        selected = getattr(canvas, "selectedShapes", []) if canvas is not None else []
        if selected and shape_to_mask is not None:
            try:
                shapes_img = self._mask_from_selected_shapes(image)
                shapes_arr = np.asarray(shapes_img, dtype=np.uint8)
            except ValueError:
                shapes_arr = None

        target_shape = (int(image.height), int(image.width))
        if painted_arr is not None and painted_arr.shape != target_shape:
            painted_arr = cv2.resize(
                painted_arr,
                (int(image.width), int(image.height)),
                interpolation=cv2.INTER_NEAREST,
            )

        if painted_arr is not None and shapes_arr is not None:
            combined = np.maximum(painted_arr, shapes_arr)
            return Image.fromarray(combined, mode="L")
        if painted_arr is not None:
            return Image.fromarray(painted_arr, mode="L")
        if shapes_arr is not None:
            return Image.fromarray(shapes_arr, mode="L")

        raise ValueError(
            "Paint an edit mask on the canvas (Brush) or select one or more shapes "
            "to use as an inpaint mask."
        )

    def _on_export_onnx_requested(self) -> None:
        if self._is_busy():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Busy"),
                self.window.tr(
                    "Wait for the active job to finish before exporting ONNX."
                ),
            )
            return

        ed = self.editor_widget
        variant = str(ed.variant_combo.currentData() or "mobile")
        dlg = QtWidgets.QDialog(self.window)
        dlg.setWindowTitle(self.window.tr("Optimize & Export DreamLite2 to ONNX"))
        form = QtWidgets.QFormLayout(dlg)

        prec_combo = QtWidgets.QComboBox(dlg)
        prec_combo.addItem(
            "INT8 — Leaf-Protected Dynamic INT8 + FP16 Embeds (Recommended CPU)",
            userData="int8",
        )
        prec_combo.addItem("Safe FP16 — Mixed-Precision 2× Smaller", userData="fp16")
        prec_combo.addItem(
            "Hybrid — INT8 Text Encoder + Safe FP16 DiT", userData="hybrid"
        )
        prec_combo.addItem("FP32 — Reference Precision", userData="fp32")

        include_te_cb = QtWidgets.QCheckBox(
            "Export Qwen3.5 text encoder (100% zero-PyTorch ONNX runtime)", dlg
        )
        include_te_cb.setChecked(True)
        verify_cb = QtWidgets.QCheckBox("Verify numerical parity vs. PyTorch", dlg)
        verify_cb.setChecked(True)
        bench_cb = QtWidgets.QCheckBox("Run CPU latency benchmark after export", dlg)
        bench_cb.setChecked(False)

        from annolid.image_editing.dreamlite2.onnx_export import (
            default_dreamlite2_onnx_dir,
        )

        default_out = str(
            default_dreamlite2_onnx_dir(variant=variant, precision="int8")
        )
        out_edit = QtWidgets.QLineEdit(default_out, dlg)
        browse_btn = QtWidgets.QPushButton("…", dlg)
        browse_btn.setMaximumWidth(28)

        def _sync_default_out(_idx: int) -> None:
            prec_val = str(prec_combo.currentData() or "int8")
            cur_text = out_edit.text().strip()
            known_defaults = {
                str(default_dreamlite2_onnx_dir(variant=variant, precision=p))
                for p in ("int8", "fp16", "hybrid", "fp32")
            }
            if not cur_text or cur_text in known_defaults:
                out_edit.setText(
                    str(
                        default_dreamlite2_onnx_dir(variant=variant, precision=prec_val)
                    )
                )

        prec_combo.currentIndexChanged.connect(_sync_default_out)

        def _pick_dir() -> None:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                dlg, "Select ONNX Export Directory"
            )
            if chosen:
                out_edit.setText(chosen)

        browse_btn.clicked.connect(_pick_dir)
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(out_edit, 1)
        out_row.addWidget(browse_btn)

        form.addRow("Optimization", prec_combo)
        form.addRow("Output dir", out_row)
        form.addRow("", include_te_cb)
        form.addRow("", verify_cb)
        form.addRow("", bench_cb)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, dlg
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        output_dir = out_edit.text().strip()
        if not output_dir:
            return

        self._launch_worker(
            self._run_onnx_export_job,
            ed.model_id_edit.text().strip() or DREAMLITE2_REPO_ID,
            variant,
            output_dir,
            str(prec_combo.currentData() or "int8"),
            include_te_cb.isChecked(),
            verify_cb.isChecked(),
            bench_cb.isChecked(),
            ed.local_files_only_cb.isChecked(),
            status="Exporting & optimizing DreamLite2 ONNX…",
        )

    def _run_onnx_export_job(
        self,
        model_id: str,
        variant: str,
        output_dir: str,
        precision: str,
        include_text_encoder: bool,
        verify: bool,
        benchmark: bool,
        local_files_only: bool,
    ) -> _OnnxExportResult:
        from annolid.image_editing.dreamlite2.onnx_export import (
            DreamLite2OnnxExportConfig,
            export_dreamlite2_to_onnx,
        )

        cfg = DreamLite2OnnxExportConfig(
            model_id=model_id,
            variant=variant,  # type: ignore[arg-type]
            output_dir=output_dir,
            precision=precision,  # type: ignore[arg-type]
            include_text_encoder=bool(include_text_encoder),
            verify=bool(verify),
            benchmark=bool(benchmark),
            local_files_only=bool(local_files_only),
        )
        report = export_dreamlite2_to_onnx(
            cfg,
            progress_callback=self._emit_progress,
            cancel_check=lambda: self._cancel_requested,
        )
        return _OnnxExportResult(report=report.to_dict())

    def _get_backend(self, cfg: ImageEditingConfig):
        key = (
            cfg.variant,
            cfg.model_id,
            cfg.device,
            cfg.dtype,
            cfg.local_files_only,
            cfg.runtime,
            cfg.onnx_provider,
        )
        with self._cache_lock:
            backend = self._backend_cache.get(key)
            if backend is not None:
                self._backend_cache.move_to_end(key)
                return backend

        backend = create_backend(
            variant=cfg.variant,
            model_id=cfg.model_id,
            device=cfg.device,
            dtype=cfg.dtype,
            local_files_only=cfg.local_files_only,
            runtime=cfg.runtime,
            onnx_provider=cfg.onnx_provider,
        )
        evicted: List[object] = []
        with self._cache_lock:
            while len(self._backend_cache) >= _MAX_CACHED_PIPELINES:
                _old_key, old_backend = self._backend_cache.popitem(last=False)
                evicted.append(old_backend)
            self._backend_cache[key] = backend
        for old_backend in evicted:
            if hasattr(old_backend, "unload"):
                try:
                    old_backend.unload()
                except (RuntimeError, OSError, AttributeError, ImageEditingError):
                    logger.debug(
                        "Failed unloading evicted DreamLite2 backend",
                        exc_info=True,
                    )
        return backend

    def _mask_from_selected_shapes(self, image: Optional[Image.Image]) -> Image.Image:
        if image is None:
            raise ValueError("No image available for mask generation.")
        if shape_to_mask is None:
            raise ValueError(
                "Mask generation requires Annolid's annotation helpers (shape_to_mask missing)."
            )
        canvas = getattr(self.window, "canvas", None)
        shapes = getattr(canvas, "selectedShapes", []) if canvas is not None else []
        if not shapes:
            raise ValueError("Select one or more shapes to use as an inpaint mask.")

        h, w = image.height, image.width
        mask = np.zeros((h, w), dtype=np.uint8)
        for shape in shapes:
            pts = [_point_to_xy(p) for p in getattr(shape, "points", [])]
            shape_type = getattr(shape, "shape_type", None) or "polygon"
            min_pts = 3 if shape_type == "polygon" else 2
            if len(pts) < min_pts:
                continue
            shape_mask = shape_to_mask((h, w), pts, shape_type)
            mask[shape_mask] = 255
        if mask.max() == 0:
            raise ValueError("Selected shapes produced an empty mask.")
        return Image.fromarray(mask, mode="L")

    def _handle_finished(self, payload: object) -> None:
        elapsed = (
            max(0.0, time.monotonic() - self._run_started_mono)
            if self._run_started_mono > 0.0
            else 0.0
        )
        self._set_busy(False)
        with self._cache_lock:
            self._active_backend = None

        from annolid.gui.qt_threads import retire_thread

        thread = self._thread
        worker = self._worker
        bridge = self._bridge
        self._thread = None
        self._worker = None
        self._bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)

        if isinstance(payload, EditCancelledError):
            self.editor_widget.status_label.setText("Cancelled.")
            self.refresh_canvas_frame_state()
            return

        if isinstance(payload, Exception):
            self.editor_widget.status_label.setText("Failed.")
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("DreamLite2 editing failed"),
                str(payload),
            )
            self.refresh_canvas_frame_state()
            return

        if isinstance(payload, _RangeEditResult):
            count = len(payload.edited_frames)
            refresher = getattr(
                self.window, "_refresh_current_canvas_frame_display", None
            )
            if callable(refresher):
                refresher()
            self.refresh_canvas_frame_state()
            self.editor_widget.status_label.setText(
                f"Done: edited {count} video frame(s) in {elapsed:.1f}s."
            )
            return

        if isinstance(payload, _OnnxExportResult):
            rep = payload.report
            out_dir = str(rep.get("output_dir", ""))
            size_mb = float(rep.get("total_size_mb", 0.0))
            ratio = float(rep.get("compression_ratio", 1.0))
            prec = str(rep.get("precision", "int8")).upper()
            if out_dir:
                self.editor_widget.model_id_edit.setText(out_dir)
                onnx_idx = self.editor_widget.runtime_combo.findData("onnx")
                if onnx_idx >= 0:
                    self.editor_widget.runtime_combo.setCurrentIndex(onnx_idx)
                self._save_persisted_preferences()
            self.refresh_canvas_frame_state()
            self.editor_widget.status_label.setText(
                f"Exported ONNX ({prec}, {size_mb:.1f} MB, {ratio:.2f}× smaller in {elapsed:.1f}s)."
            )
            return

        if isinstance(payload, _VideoExportResult):
            summary = payload.summary
            out_name = Path(str(summary.get("output_video", ""))).name
            applied = int(summary.get("edited_frames_applied", 0))
            total = int(summary.get("total_frames", 0))
            audio_note = (
                "with audio" if summary.get("audio_preserved") else "video-only"
            )
            self.refresh_canvas_frame_state()
            self.editor_widget.status_label.setText(
                f"Exported {out_name} ({applied}/{total} edited frames, {audio_note}, {elapsed:.1f}s)."
            )
            return

        if not isinstance(payload, ImageEditResult) or not payload.images:
            self.editor_widget.status_label.setText("No image produced.")
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("DreamLite2 editing failed"),
                self.window.tr("No image was produced."),
            )
            return

        out_dir = Path(tempfile.gettempdir()) / "annolid_generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        batch_id = uuid.uuid4().hex
        saved_paths: List[Path] = []
        for idx, img in enumerate(payload.images):
            suffix = f"_{idx:02d}" if len(payload.images) > 1 else ""
            out_path = out_dir / f"annolid_dreamlite2_{batch_id}{suffix}.png"
            _save_pil_atomic(img.convert("RGB"), out_path)
            saved_paths.append(out_path)
            self._owned_temp_paths.append(out_path)

        self._cleanup_unpinned_temp_files(
            keep_recent=max(_MAX_PREVIEW_TEMP_FILES, len(saved_paths))
        )

        self._last_result_meta = dict(payload.meta or {})
        resolved_dir = self._last_result_meta.get("resolved_model_dir")
        if (
            self._last_result_meta.get("runtime") == "onnx"
            and isinstance(resolved_dir, str)
            and resolved_dir
            and Path(resolved_dir).is_dir()
            and self.editor_widget.model_id_edit.text().strip().lower()
            == DREAMLITE2_REPO_ID.lower()
        ):
            self.editor_widget.model_id_edit.setText(resolved_dir)
            onnx_idx = self.editor_widget.runtime_combo.findData("onnx")
            if onnx_idx >= 0:
                self.editor_widget.runtime_combo.setCurrentIndex(onnx_idx)
            self._save_persisted_preferences()
        variant_name = str(self._last_result_meta.get("variant", "mobile"))
        self.editor_widget.set_result_paths(saved_paths)
        self.editor_widget.status_label.setText(
            f"Done (DreamLite2-{variant_name}, {len(saved_paths)} image(s) in {elapsed:.1f}s)."
        )

        result_mode = str(self._last_result_meta.get("mode", "") or "")
        canvas_was_empty = not self._has_active_canvas_image()
        if canvas_was_empty or (
            result_mode == "text_to_image"
            and self._canvas_holds_unannotated_generated_image()
        ):
            self._load_result_on_canvas(str(saved_paths[0]))
            self.refresh_canvas_frame_state()
        elif self.editor_widget.auto_load_canvas_cb.isChecked():
            if result_mode == "text_to_image" and not getattr(
                self.window, "video_file", None
            ):
                self._load_result_on_canvas(str(saved_paths[0]))
                self.refresh_canvas_frame_state()
            else:
                self._apply_result_to_active_frame(str(saved_paths[0]))

    def _apply_result_to_active_frame(self, image_path: str) -> None:
        self._pinned_temp_paths.add(Path(image_path))
        apply_fn = getattr(self.window, "apply_edited_frame_to_canvas", None)
        if callable(apply_fn):
            ok = apply_fn(
                image_path,
                preserve_annotations=True,
                prompt=self._last_prompt,
                mode=str(self._last_result_meta.get("mode", "")),
                variant=str(self._last_result_meta.get("variant", "mobile")),
                seed=self._last_result_meta.get("seed"),
            )
            if ok:
                # Automatically stop brush tool so user can inspect or drag split-wipe immediately.
                self.set_mask_brush_active(False)
                self.refresh_canvas_frame_state()
                self._set_status_text("Applied edit to active canvas frame.")
            return
        self._load_result_on_canvas(image_path)

    def _canvas_holds_unannotated_generated_image(self) -> bool:
        """Return True when the canvas only shows a clean, unannotated generated image."""
        if getattr(self.window, "video_file", None):
            return False
        if getattr(self.window, "dirty", False):
            return False
        canvas = getattr(self.window, "canvas", None)
        if canvas is not None and bool(getattr(canvas, "shapes", None)):
            return False
        cur_path = getattr(self.window, "imagePath", None)
        if not cur_path:
            return False
        try:
            resolved_cur = Path(str(cur_path)).resolve()
        except OSError:
            return False
        known = list(self._owned_temp_paths) + list(self._pinned_temp_paths)
        for p in known:
            try:
                if p.resolve() == resolved_cur:
                    return True
            except OSError:
                continue
        return False

    def _load_result_on_canvas(self, image_path: str) -> None:
        self._pinned_temp_paths.add(Path(image_path))
        display = getattr(self.window, "display_generated_image", None)
        if callable(display):
            display(image_path)
        else:
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Image generated"),
                self.window.tr("Saved: %s") % image_path,
            )


def _point_to_xy(point) -> Tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        try:
            return (float(point.x()), float(point.y()))
        except (TypeError, ValueError, AttributeError):
            logger.debug(
                "Point x()/y() extraction failed for %s; trying sequence fallback",
                type(point).__name__,
            )
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        return (float(point[0]), float(point[1]))
    raise ValueError(f"Unsupported point type: {point!r}")


def _run_backend(
    backend, request: ImageEditRequest, *, progress_callback=None
) -> ImageEditResult:
    try:
        return backend.run(request, progress_callback=progress_callback)
    except ImageEditingError:
        raise
    except Exception as exc:
        raise ImageEditingError(str(exc)) from exc


__all__ = ["ImageEditingConfig", "ImageEditingDockWidget", "ImageEditingWidget"]
