from __future__ import annotations

import json
import hashlib
from pathlib import Path
import time

from qtpy import QtCore, QtGui, QtWidgets

from annolid.utils.image_adjustments import (
    apply_brightness_contrast_uint8,
    normalize_brightness_contrast_value,
)
from annolid.utils.logger import logger
from annolid.utils.qt2cv import (
    convert_cv_image_to_qt_image,
    convert_qt_image_to_rgb_cv_image,
)


class CanvasWorkflowMixin:
    """Canvas rendering and brightness/contrast workflow mixin."""

    _FIRST_FRAME_ENRICHMENT_DELAY_MS = 150
    _SCRUB_ENRICHMENT_DELAY_MS = 60
    _COLD_STORE_DEFER_BYTES = 4 * 1024 * 1024
    _COLD_STORE_FALLBACK_DELAY_MS = 1500

    def image_to_canvas(self, qimage, filename, frame_number):
        render_started_ts = time.perf_counter()
        prev_shapes = (
            [shape.copy() for shape in (getattr(self.canvas, "shapes", None) or [])]
            if self._config.get("keep_prev")
            else []
        )
        canvas = getattr(self, "canvas", None)
        can_batch_canvas_updates = bool(
            canvas is not None
            and callable(getattr(canvas, "setUpdatesEnabled", None))
            and callable(getattr(canvas, "updatesEnabled", None))
        )
        had_updates_enabled = (
            bool(canvas.updatesEnabled()) if can_batch_canvas_updates else True
        )
        if can_batch_canvas_updates and had_updates_enabled:
            canvas.setUpdatesEnabled(False)
        try:
            self._image_to_canvas_body(
                qimage=qimage,
                filename=filename,
                frame_number=frame_number,
                prev_shapes=prev_shapes,
                render_started_ts=render_started_ts,
            )
        finally:
            if can_batch_canvas_updates and had_updates_enabled:
                canvas.setUpdatesEnabled(True)
                if callable(getattr(canvas, "update", None)):
                    canvas.update()

    def _image_to_canvas_body(
        self,
        *,
        qimage,
        filename,
        frame_number,
        prev_shapes,
        render_started_ts: float,
    ) -> None:
        try:
            self.resetState(clear_trails=False)
        except TypeError:
            self.resetState()
        self.canvas.setEnabled(True)
        self._active_image_view = "canvas"
        viewer_stack = getattr(self, "_viewer_stack", None)
        if viewer_stack is not None and viewer_stack.currentWidget() is not self.canvas:
            viewer_stack.setCurrentWidget(self.canvas)
        if getattr(self.canvas, "_patch_similarity_pixmap", None) is not None:
            self.canvas.setPatchSimilarityOverlay(None)
        self._deactivate_pca_map()
        if isinstance(filename, str):
            filename = Path(filename)
        self.imagePath = str(filename)
        self.filename = str(filename)
        self.image = qimage
        self.imageData = qimage
        active_drag_fn = getattr(self, "_is_active_drag_scrubbing", None)
        if callable(active_drag_fn):
            is_scrubbing = bool(active_drag_fn())
        else:
            is_scrubbing = bool(
                callable(getattr(self, "_is_slider_scrubbing_active", None))
                and self._is_slider_scrubbing_active()
            )
        sync_frame_jump = getattr(self, "_sync_frame_jump_input", None)
        if callable(sync_frame_jump):
            display_frame = (
                int(getattr(self, "frame_number", frame_number))
                if is_scrubbing
                else int(frame_number)
            )
            sync_frame_jump(display_frame)
        pixmap = QtGui.QPixmap.fromImage(qimage)
        defer_ai_sync = bool(
            is_scrubbing
            or getattr(self, "isPlaying", False)
            or getattr(self, "video_loader", None) is not None
        )
        try:
            self.canvas.loadPixmap(pixmap, defer_ai_sync=defer_ai_sync)
        except TypeError:
            self.canvas.loadPixmap(pixmap)
        self._last_rendered_frame_number = int(frame_number)
        if getattr(self, "_pending_frame_seek", None) == int(frame_number):
            self._pending_frame_seek = None
        self.setClean()

        video_file_key_for_zoom = (
            str(self.video_file) if self.video_file else str(self.filename)
        )
        if not self._config["keep_prev_scale"]:
            if self.video_loader is not None and self.video_file:
                if self._fit_window_applied_video_key != video_file_key_for_zoom:
                    self.setFitWindow(True)
                    self.adjustScale(initial=True)
                    self._fit_window_applied_video_key = video_file_key_for_zoom
            else:
                self.adjustScale(initial=True)
        elif video_file_key_for_zoom in self.zoom_values:
            self.zoomMode = self.zoom_values[video_file_key_for_zoom][0]
            self.setZoom(self.zoom_values[video_file_key_for_zoom][1])
        else:
            self.adjustScale(initial=True)

        if video_file_key_for_zoom:
            self.zoom_values[video_file_key_for_zoom] = (
                self.zoomMode,
                self.zoomWidget.value(),
            )

        for orientation in self.scroll_values:
            if self.filename in self.scroll_values[orientation]:
                self.setScroll(
                    orientation, self.scroll_values[orientation][self.filename]
                )

        def _apply_keep_prev_if_needed(label_loaded: bool) -> None:
            if not (self._config.get("keep_prev") and prev_shapes and not label_loaded):
                return
            if self.noShapes():
                self.loadShapes(prev_shapes, replace=False)
                self.setDirty()
                return
            # Avoid duplicating persistent zones already placed by loadPredictShapes.
            existing_labels = {
                str(getattr(s, "label", "") or "")
                for s in (getattr(self.canvas, "shapes", None) or [])
            }
            carry = [
                s
                for s in prev_shapes
                if str(getattr(s, "label", "") or "") not in existing_labels
            ]
            if carry:
                self.loadShapes(carry, replace=False)
                self.setDirty()

        if is_scrubbing:
            self._schedule_scrub_enrichment(
                frame_number=int(frame_number),
                filename=filename,
                qimage=qimage,
                delay_ms=int(self._SCRUB_ENRICHMENT_DELAY_MS),
            )
            return

        should_defer_enrichment = bool(
            getattr(self, "_defer_first_frame_enrichment", False)
        ) and bool(getattr(self, "video_file", None))
        if should_defer_enrichment:
            setattr(self, "_defer_first_frame_enrichment", False)
        if bool(getattr(self, "video_file", None)) and (
            self._should_defer_cold_store_enrichment(
                frame_number=int(frame_number),
                filename=filename,
            )
        ):
            setattr(
                self,
                "_pending_initial_store_enrichment",
                (int(frame_number), str(filename), qimage),
            )
            self._schedule_cold_store_enrichment_fallback(
                frame_number=int(frame_number),
                filename=str(filename),
            )
            logger.info(
                "Frame %s painted in %.1fms; deferring cold annotation-store load until background index is ready.",
                frame_number,
                (time.perf_counter() - render_started_ts) * 1000.0,
            )
            return
        if should_defer_enrichment:
            label_loaded = self._run_fast_annotation_enrichment(
                frame_number=int(frame_number),
                filename=filename,
            )
            _apply_keep_prev_if_needed(label_loaded)
            self._schedule_frame_enrichment(
                frame_number=int(frame_number),
                filename=filename,
                qimage=qimage,
                delay_ms=int(self._FIRST_FRAME_ENRICHMENT_DELAY_MS),
            )
            logger.info(
                "Frame %s painted in %.1fms; deferred enrichment scheduled (%dms).",
                frame_number,
                (time.perf_counter() - render_started_ts) * 1000.0,
                int(self._FIRST_FRAME_ENRICHMENT_DELAY_MS),
            )
            return
        label_loaded = self._run_frame_enrichment(
            frame_number=int(frame_number),
            filename=filename,
            qimage=qimage,
        )
        _apply_keep_prev_if_needed(label_loaded)

    def _should_defer_cold_store_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
    ) -> bool:
        """Return True when frame 0 would stall on scanning a large cold NDJSON store."""
        _ = frame_number
        if getattr(self, "tracking_data_controller", None) is None:
            return False
        results_dir = getattr(self, "video_results_folder", None)
        if not results_dir:
            return False
        try:
            folder = Path(results_dir)
            store_path = folder / f"{folder.name}_annotations.ndjson"
            if not store_path.is_file():
                return False
            if store_path.stat().st_size < int(self._COLD_STORE_DEFER_BYTES):
                return False
            if filename is not None and Path(filename).with_suffix(".json").is_file():
                return False
            from annolid.infrastructure import AnnotationStore

            store = AnnotationStore(store_path)
            return not store.has_cached_index()
        except Exception:
            return False

    def _schedule_cold_store_enrichment_fallback(
        self,
        *,
        frame_number: int,
        filename: str,
    ) -> None:
        """Guard against orphaned cold-store deferral if no sidecar worker runs."""
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(self, "_cold_store_fallback_token", token)
        delay_ms = max(250, int(getattr(self, "_COLD_STORE_FALLBACK_DELAY_MS", 1500)))
        QtCore.QTimer.singleShot(
            delay_ms,
            lambda: self._run_cold_store_enrichment_fallback(
                token=token,
                frame_number=int(frame_number),
                filename=str(filename),
            ),
        )

    def _run_cold_store_enrichment_fallback(
        self,
        *,
        token: str,
        frame_number: int,
        filename: str,
    ) -> None:
        if str(getattr(self, "_cold_store_fallback_token", "") or "") != str(token):
            return
        pending = getattr(self, "_pending_initial_store_enrichment", None)
        if not pending:
            return
        try:
            pending_frame, pending_filename, _ = pending
        except Exception:
            return
        if int(pending_frame) != int(frame_number) or str(pending_filename) != str(
            filename
        ):
            return
        controller = getattr(self, "tracking_data_controller", None)
        is_loading_fn = getattr(controller, "is_sidecar_loading", None)
        if callable(is_loading_fn):
            try:
                if is_loading_fn():
                    delay_ms = max(
                        250, int(getattr(self, "_COLD_STORE_FALLBACK_DELAY_MS", 1500))
                    )
                    QtCore.QTimer.singleShot(
                        delay_ms,
                        lambda: self._run_cold_store_enrichment_fallback(
                            token=token,
                            frame_number=int(frame_number),
                            filename=str(filename),
                        ),
                    )
                    return
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug(
                    "Failed to defer cold-store enrichment fallback for frame %s",
                    frame_number,
                    exc_info=True,
                )
        self._apply_pending_initial_store_enrichment()

    def _apply_pending_initial_store_enrichment(self) -> None:
        """Populate frame-0 annotations once background NDJSON indexing finishes."""
        pending = getattr(self, "_pending_initial_store_enrichment", None)
        if not pending:
            return
        setattr(self, "_pending_initial_store_enrichment", None)
        try:
            pending_frame, pending_filename, pending_qimage = pending
        except Exception:
            return
        current_frame = getattr(self, "frame_number", None)
        try:
            if current_frame is None or int(current_frame) != int(pending_frame):
                return
        except Exception:
            return
        if str(getattr(self, "filename", "") or "") != str(pending_filename):
            return
        self._run_frame_enrichment(
            frame_number=int(pending_frame),
            filename=Path(pending_filename),
            qimage=pending_qimage,
        )

    def _schedule_scrub_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(self, "_scrub_enrichment_token", token)
        QtCore.QTimer.singleShot(
            max(0, int(delay_ms)),
            lambda: self._run_scheduled_scrub_enrichment(
                token=token,
                frame_number=frame_number,
                filename=filename,
                qimage=qimage,
            ),
        )

    def _run_scheduled_scrub_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        if str(getattr(self, "_scrub_enrichment_token", "") or "") != str(token):
            return
        if getattr(self, "_last_rendered_frame_number", None) != int(frame_number):
            return
        self._run_frame_enrichment(
            frame_number=int(frame_number),
            filename=filename,
            qimage=qimage,
        )
        setattr(self, "_last_rendered_was_scrub_preview", False)

    def _run_fast_annotation_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
    ) -> bool:
        try:
            return bool(self.loadPredictShapes(frame_number, filename))
        except Exception:
            logger.debug(
                "Failed to load shapes for frame %s", frame_number, exc_info=True
            )
            return False

    def _schedule_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(self, "_frame_enrichment_token", token)
        QtCore.QTimer.singleShot(
            max(0, int(delay_ms)),
            lambda: self._run_scheduled_frame_enrichment(
                token=token,
                frame_number=frame_number,
                filename=filename,
                qimage=qimage,
            ),
        )

    def _run_scheduled_frame_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        active_token = str(getattr(self, "_frame_enrichment_token", "") or "")
        if active_token != str(token):
            return
        current_frame = getattr(self, "frame_number", None)
        try:
            current_frame_int = int(current_frame) if current_frame is not None else -1
        except Exception:
            current_frame_int = -1
        if current_frame_int != int(frame_number):
            return
        if str(getattr(self, "filename", "") or "") != str(filename):
            return
        self._run_visual_overlay_enrichment(
            frame_number=int(frame_number),
            qimage=qimage,
        )

    def _run_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> bool:
        enrich_started_ts = time.perf_counter()
        label_loaded = self._run_fast_annotation_enrichment(
            frame_number=int(frame_number),
            filename=filename,
        )
        self._run_visual_overlay_enrichment(
            frame_number=int(frame_number),
            qimage=qimage,
        )
        enrich_elapsed_ms = (time.perf_counter() - enrich_started_ts) * 1000.0
        if enrich_elapsed_ms >= 250.0:
            logger.info(
                "Frame %s enrichment took %.1fms.",
                frame_number,
                enrich_elapsed_ms,
            )
        else:
            logger.debug(
                "Frame %s enrichment finished in %.1fms.",
                frame_number,
                enrich_elapsed_ms,
            )
        return label_loaded

    def _run_visual_overlay_enrichment(
        self,
        *,
        frame_number: int,
        qimage: QtGui.QImage,
    ) -> None:
        depth_manager = getattr(self, "depth_manager", None)
        optical_flow_manager = getattr(self, "optical_flow_manager", None)
        needs_depth_overlay = False
        needs_flow_overlay = False
        if depth_manager is not None:
            has_depth_overlay = getattr(depth_manager, "has_overlay_for_frame", None)
            needs_depth_overlay = (
                bool(has_depth_overlay(frame_number))
                if callable(has_depth_overlay)
                else True
            )
        if optical_flow_manager is not None:
            has_flow_overlay = getattr(
                optical_flow_manager, "has_overlay_for_frame", None
            )
            needs_flow_overlay = (
                bool(has_flow_overlay(frame_number))
                if callable(has_flow_overlay)
                else True
            )

        large_image_view = getattr(self, "large_image_view", None)
        if large_image_view is not None and (
            getattr(self, "large_image_backend", None) is not None
            or getattr(self, "_active_image_view", "canvas") != "canvas"
        ):
            large_image_view.clear()
        frame_rgb = None
        if needs_depth_overlay and bool(
            getattr(depth_manager, "requires_frame_rgb", True)
        ):
            try:
                frame_rgb = convert_qt_image_to_rgb_cv_image(qimage).copy()
            except Exception:
                frame_rgb = None
        if needs_depth_overlay and depth_manager is not None:
            depth_manager.update_overlay_for_frame(frame_number, frame_rgb)
        elif (
            depth_manager is not None
            and getattr(self, "canvas", None) is not None
            and getattr(self.canvas, "_depth_preview_pixmap", None) is not None
        ):
            is_depth_live_fn = getattr(depth_manager, "is_live_running", None)
            if not (callable(is_depth_live_fn) and bool(is_depth_live_fn())):
                self.canvas.setDepthPreviewOverlay(None)
        if needs_flow_overlay and optical_flow_manager is not None:
            optical_flow_manager.update_overlay_for_frame(frame_number, frame_rgb)
        elif (
            optical_flow_manager is not None
            and getattr(self, "canvas", None) is not None
            and getattr(self.canvas, "_flow_preview_pixmap", None) is not None
        ):
            is_live_fn = getattr(optical_flow_manager, "is_live_running", None)
            if not (callable(is_live_fn) and bool(is_live_fn())):
                self.canvas.setFlowPreviewOverlay(None)
        self._refresh_behavior_overlay(frame_number=int(frame_number))

    @staticmethod
    def _qimage_to_bytes(qimage: QtGui.QImage, fmt: str = "PNG"):
        """Serialize a QImage into raw bytes compatible with LabelMe utilities."""
        if qimage is None or qimage.isNull():
            return None

        buffer = QtCore.QBuffer()
        if not buffer.open(QtCore.QIODevice.WriteOnly):
            logger.warning("Unable to open buffer for QImage serialization.")
            return None

        succeeded = qimage.save(buffer, fmt)
        buffer.close()

        if not succeeded:
            logger.warning("Failed to serialize QImage to %s", fmt)
            return None

        return bytes(buffer.data())

    @staticmethod
    def _sanitize_brightness_contrast_value(value: int | float | None) -> int:
        return normalize_brightness_contrast_value(value)

    def _video_brightness_contrast_key(
        self, video_path: str | None = None
    ) -> str | None:
        candidate = str(video_path or getattr(self, "video_file", "") or "").strip()
        if not candidate:
            return None
        try:
            return str(Path(candidate).expanduser().resolve())
        except Exception:
            return candidate

    @staticmethod
    def _video_brightness_contrast_settings_key(video_key: str) -> str:
        digest = hashlib.sha1(
            video_key.encode("utf-8"), usedforsecurity=False
        ).hexdigest()
        return f"video/brightness_contrast/{digest}"

    def get_video_brightness_contrast_values(
        self, video_path: str | None = None
    ) -> tuple[int, int]:
        video_key = self._video_brightness_contrast_key(video_path)
        if not video_key:
            return (0, 0)

        cache = getattr(self, "video_brightness_contrast_values", None)
        if isinstance(cache, dict) and video_key in cache:
            cached_b, cached_c = cache.get(video_key, (0, 0))
            return (
                self._sanitize_brightness_contrast_value(cached_b),
                self._sanitize_brightness_contrast_value(cached_c),
            )

        settings = getattr(self, "settings", None)
        payload = None
        if settings is not None and hasattr(settings, "value"):
            try:
                payload = settings.value(
                    self._video_brightness_contrast_settings_key(video_key),
                    "",
                    type=str,
                )
            except Exception:
                payload = None

        brightness = 0
        contrast = 0
        if payload:
            try:
                data = json.loads(str(payload))
                if isinstance(data, dict):
                    brightness = data.get("brightness", 0)
                    contrast = data.get("contrast", 0)
                elif isinstance(data, (list, tuple)) and len(data) >= 2:
                    brightness = data[0]
                    contrast = data[1]
            except Exception:
                brightness = 0
                contrast = 0

        brightness = self._sanitize_brightness_contrast_value(brightness)
        contrast = self._sanitize_brightness_contrast_value(contrast)
        if isinstance(cache, dict):
            cache[video_key] = (brightness, contrast)
        return (brightness, contrast)

    def set_video_brightness_contrast_values(
        self, brightness: int, contrast: int, video_path: str | None = None
    ) -> None:
        video_key = self._video_brightness_contrast_key(video_path)
        if not video_key:
            return

        brightness = self._sanitize_brightness_contrast_value(brightness)
        contrast = self._sanitize_brightness_contrast_value(contrast)
        cache = getattr(self, "video_brightness_contrast_values", None)
        if isinstance(cache, dict):
            cache[video_key] = (brightness, contrast)

        settings = getattr(self, "settings", None)
        if settings is not None and hasattr(settings, "setValue"):
            try:
                settings.setValue(
                    self._video_brightness_contrast_settings_key(video_key),
                    json.dumps(
                        {"brightness": int(brightness), "contrast": int(contrast)},
                        separators=(",", ":"),
                    ),
                )
            except Exception:
                logger.debug(
                    "Failed to persist video brightness/contrast for %s",
                    video_key,
                    exc_info=True,
                )

    def brightnessContrast(self, value):
        """Interactive brightness/contrast adjustment with live preview."""
        _ = value
        if self.image is None or self.image.isNull():
            QtWidgets.QMessageBox.information(
                self,
                self.tr("Brightness/Contrast"),
                self.tr("Open an image or video frame first."),
            )
            return

        original_image = QtGui.QImage(self.image)
        original_data = self.imageData
        frame_key = self.filename or self.imagePath or "__current__"
        video_key = self._video_brightness_contrast_key()
        video_brightness, video_contrast = self.get_video_brightness_contrast_values(
            video_key
        )
        init_brightness, init_contrast = self.brightnessContrast_values.get(
            frame_key,
            (video_brightness, video_contrast),
        )
        init_brightness = int(init_brightness or 0)
        init_contrast = int(init_contrast or 0)

        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(self.tr("Brightness / Contrast"))
        layout = QtWidgets.QVBoxLayout(dialog)

        brightness_label = QtWidgets.QLabel(self.tr("Brightness: 0"), dialog)
        brightness_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, dialog)
        brightness_slider.setRange(-100, 100)
        brightness_slider.setValue(init_brightness)

        contrast_label = QtWidgets.QLabel(self.tr("Contrast: 0"), dialog)
        contrast_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, dialog)
        contrast_slider.setRange(-100, 100)
        contrast_slider.setValue(init_contrast)

        layout.addWidget(brightness_label)
        layout.addWidget(brightness_slider)
        layout.addWidget(contrast_label)
        layout.addWidget(contrast_slider)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel
            | QtWidgets.QDialogButtonBox.Reset,
            QtCore.Qt.Horizontal,
            dialog,
        )
        layout.addWidget(buttons)

        def _apply_preview(brightness: int, contrast: int) -> None:
            adjusted = self._apply_brightness_contrast_qimage(
                original_image, brightness, contrast
            )
            if adjusted is None or adjusted.isNull():
                return
            # Keep self.image and self.imageData intact so brightness/contrast
            # remains a non-destructive display adjustment and never corrupts
            # saved training frames or compounds on subsequent dialog opens.
            self.canvas.loadPixmap(QtGui.QPixmap.fromImage(adjusted))
            self.paintCanvas()

        def _on_change() -> None:
            b = int(brightness_slider.value())
            c = int(contrast_slider.value())
            brightness_label.setText(self.tr("Brightness: %d") % b)
            contrast_label.setText(self.tr("Contrast: %d") % c)
            _apply_preview(b, c)

        brightness_slider.valueChanged.connect(_on_change)
        contrast_slider.valueChanged.connect(_on_change)
        _on_change()

        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        reset_button = buttons.button(QtWidgets.QDialogButtonBox.Reset)
        if reset_button is not None:
            reset_button.clicked.connect(
                lambda: (brightness_slider.setValue(0), contrast_slider.setValue(0))
            )

        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            b = int(brightness_slider.value())
            c = int(contrast_slider.value())
            self.brightnessContrast_values[frame_key] = (b, c)
            if video_key:
                self.set_video_brightness_contrast_values(
                    brightness=b,
                    contrast=c,
                    video_path=video_key,
                )
        else:
            self.image = original_image
            self.imageData = original_data
            self.canvas.loadPixmap(QtGui.QPixmap.fromImage(original_image))
            self.paintCanvas()

    def _apply_brightness_contrast_qimage(
        self, image: QtGui.QImage, brightness: int, contrast: int
    ) -> QtGui.QImage:
        """Apply brightness/contrast and return a new QImage."""
        if image is None or image.isNull():
            return QtGui.QImage()
        try:
            rgb_image = convert_qt_image_to_rgb_cv_image(image)
            adjusted = apply_brightness_contrast_uint8(
                rgb_image,
                brightness=brightness,
                contrast=contrast,
            )
            if adjusted is None:
                return QtGui.QImage()
            return convert_cv_image_to_qt_image(adjusted)
        except Exception:
            logger.debug("Failed to apply brightness/contrast.", exc_info=True)
            return QtGui.QImage()

    def adjustScale(self, initial=False):
        """Safely adjust zoom while handling cases with no active pixmap."""
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            if getattr(self, "large_image_view", None) is None:
                logger.debug("adjustScale skipped: tiled view is not available.")
                return False
            if getattr(self, "large_image_backend", None) is None:
                logger.debug("adjustScale skipped: tiled backend is not ready.")
                return False
            super().adjustScale(initial=initial)
            return True
        canvas_pixmap = getattr(self.canvas, "pixmap", None)
        if canvas_pixmap is None or canvas_pixmap.isNull():
            logger.debug("adjustScale skipped: canvas pixmap not ready.")
            return

        if not getattr(self, "filename", None):
            logger.debug("adjustScale skipped: no active filename.")
            return

        frame_number = getattr(self, "frame_number", None)
        filename = getattr(self, "filename", None)
        if frame_number is None or filename is None:
            logger.debug("adjustScale skipped: missing frame context.")
            return

        super().adjustScale(initial=initial)
        self.addRecentFile(self.filename)
        self.toggleActions(True)
        if self._df_deeplabcut is not None:
            self._load_deeplabcut_results(frame_number)
        return True
