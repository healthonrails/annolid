"""Controller for canvas frame painting, deferred overlay enrichment, and brightness/contrast."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.image_adjustments import (
    apply_brightness_contrast_uint8,
    normalize_brightness_contrast_value,
)
from annolid.utils.logger import logger
from annolid.utils.qt2cv import (
    convert_cv_image_to_qt_image,
    convert_qt_image_to_rgb_cv_image,
)

__all__ = ["CanvasEnrichmentController"]


class CanvasEnrichmentController(WindowControllerBase):
    """Coordinate canvas frame rendering, deferred annotation/overlay enrichment, and display adjustments."""

    DEFAULT_FIRST_FRAME_ENRICHMENT_DELAY_MS = 150
    DEFAULT_SCRUB_ENRICHMENT_DELAY_MS = 60
    DEFAULT_COLD_STORE_DEFER_BYTES = 4 * 1024 * 1024
    DEFAULT_COLD_STORE_FALLBACK_DELAY_MS = 1500

    def image_to_canvas(self, qimage: Any, filename: Any, frame_number: Any) -> None:
        win = self._window
        render_started_ts = time.perf_counter()
        config = getattr(win, "_config", None) or {}
        canvas = getattr(win, "canvas", None)
        prev_shapes = (
            [shape.copy() for shape in (getattr(canvas, "shapes", None) or [])]
            if config.get("keep_prev")
            else []
        )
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
            self._win_method("_image_to_canvas_body", self.image_to_canvas_body)(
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

    def image_to_canvas_body(
        self,
        *,
        qimage: Any,
        filename: Any,
        frame_number: Any,
        prev_shapes: list[Any],
        render_started_ts: float,
    ) -> None:
        win = self._window
        reset_state = getattr(win, "resetState", None)
        if callable(reset_state):
            try:
                reset_state(clear_trails=False)
            except TypeError:
                reset_state()
        canvas = getattr(win, "canvas", None)
        if canvas is not None and callable(getattr(canvas, "setEnabled", None)):
            canvas.setEnabled(True)
        win._active_image_view = "canvas"
        viewer_stack = getattr(win, "_viewer_stack", None)
        if (
            viewer_stack is not None
            and canvas is not None
            and viewer_stack.currentWidget() is not canvas
        ):
            viewer_stack.setCurrentWidget(canvas)
        if (
            canvas is not None
            and getattr(canvas, "_patch_similarity_pixmap", None) is not None
        ):
            canvas.setPatchSimilarityOverlay(None)
        deactivate_pca = getattr(win, "_deactivate_pca_map", None)
        if callable(deactivate_pca):
            deactivate_pca()
        if isinstance(filename, str):
            filename = Path(filename)
        win.imagePath = str(filename)
        win.filename = str(filename)

        # Preserve original decoded frame and substitute any persisted DreamLite2 canvas edit.
        frame_idx_int = int(frame_number)
        reset_single = getattr(win, "_reset_single_image_edit_state", None)
        if callable(reset_single):
            reset_single(clear_original=True)
        win._original_frame_qimage = qimage
        win._original_frame_number = frame_idx_int
        video_file_str = str(getattr(win, "video_file", None) or "")
        win._original_frame_source_key = (
            (video_file_str, frame_idx_int, "")
            if video_file_str
            else ("", None, str(win.imagePath or win.filename or ""))
        )
        display_qimage = qimage
        compare_original_qimage = None
        if bool(getattr(win, "video_file", None)) and bool(
            getattr(win, "_show_edited_video_frames", True)
        ):
            get_store = getattr(win, "get_video_frame_edit_store", None)
            store = get_store(create=False) if callable(get_store) else None
            edit_entry = store.get_edit(frame_idx_int) if store is not None else None
            if edit_entry is not None:
                loaded_edit = QtGui.QImage(str(edit_entry.image_path))
                if not loaded_edit.isNull():
                    display_qimage = loaded_edit
                    compare_original_qimage = qimage

        win.image = display_qimage
        win.imageData = display_qimage
        active_drag_fn = getattr(win, "_is_active_drag_scrubbing", None)
        if callable(active_drag_fn):
            is_scrubbing = bool(active_drag_fn())
        else:
            is_scrubbing = bool(
                callable(getattr(win, "_is_slider_scrubbing_active", None))
                and win._is_slider_scrubbing_active()
            )
        sync_frame_jump = getattr(win, "_sync_frame_jump_input", None)
        if callable(sync_frame_jump):
            display_frame = (
                int(getattr(win, "frame_number", frame_number))
                if is_scrubbing
                else frame_idx_int
            )
            sync_frame_jump(display_frame)
        if canvas is not None and callable(getattr(canvas, "loadPixmap", None)):
            pixmap = QtGui.QPixmap.fromImage(display_qimage)
            defer_ai_sync = bool(
                is_scrubbing
                or getattr(win, "isPlaying", False)
                or getattr(win, "video_loader", None) is not None
            )
            try:
                canvas.loadPixmap(pixmap, defer_ai_sync=defer_ai_sync)
            except TypeError:
                canvas.loadPixmap(pixmap)
            if compare_original_qimage is not None:
                set_cmp = getattr(canvas, "setFrameComparePixmap", None)
                if callable(set_cmp):
                    set_cmp(QtGui.QPixmap.fromImage(compare_original_qimage))
            else:
                clear_cmp = getattr(canvas, "clearFrameCompare", None)
                if callable(clear_cmp):
                    clear_cmp()
        win._last_rendered_frame_number = int(frame_number)
        if getattr(win, "_pending_frame_seek", None) == int(frame_number):
            win._pending_frame_seek = None
        set_clean = getattr(win, "setClean", None)
        if callable(set_clean):
            set_clean()

        active_diff_ghost = getattr(win, "_active_diff_ghost_overlay", None)
        if canvas is not None:
            if (
                callable(getattr(canvas, "setDiffGhostShapes", None))
                and isinstance(active_diff_ghost, tuple)
                and len(active_diff_ghost) == 2
                and int(active_diff_ghost[0]) == int(frame_number)
            ):
                canvas.setDiffGhostShapes(active_diff_ghost[1])
            elif callable(getattr(canvas, "clearDiffGhostShapes", None)):
                canvas.clearDiffGhostShapes()

        config = getattr(win, "_config", None) or {}
        video_file = getattr(win, "video_file", None)
        video_loader = getattr(win, "video_loader", None)
        zoom_values = getattr(win, "zoom_values", None)
        video_file_key_for_zoom = str(video_file) if video_file else str(win.filename)
        adjust_scale = getattr(win, "adjustScale", None)
        set_fit_window = getattr(win, "setFitWindow", None)
        set_zoom = getattr(win, "setZoom", None)
        if not config.get("keep_prev_scale"):
            if video_loader is not None and video_file:
                if (
                    getattr(win, "_fit_window_applied_video_key", None)
                    != video_file_key_for_zoom
                ):
                    if callable(set_fit_window):
                        set_fit_window(True)
                    if callable(adjust_scale):
                        adjust_scale(initial=True)
                    win._fit_window_applied_video_key = video_file_key_for_zoom
            elif callable(adjust_scale):
                adjust_scale(initial=True)
        elif isinstance(zoom_values, dict) and video_file_key_for_zoom in zoom_values:
            win.zoomMode = zoom_values[video_file_key_for_zoom][0]
            if callable(set_zoom):
                set_zoom(zoom_values[video_file_key_for_zoom][1])
        elif callable(adjust_scale):
            adjust_scale(initial=True)

        zoom_widget = getattr(win, "zoomWidget", None)
        if (
            video_file_key_for_zoom
            and isinstance(zoom_values, dict)
            and zoom_widget is not None
            and callable(getattr(zoom_widget, "value", None))
        ):
            zoom_values[video_file_key_for_zoom] = (
                getattr(win, "zoomMode", None),
                zoom_widget.value(),
            )

        scroll_values = getattr(win, "scroll_values", None)
        set_scroll = getattr(win, "setScroll", None)
        if isinstance(scroll_values, dict) and callable(set_scroll):
            for orientation in scroll_values:
                if win.filename in scroll_values[orientation]:
                    set_scroll(orientation, scroll_values[orientation][win.filename])

        def _apply_keep_prev_if_needed(label_loaded: bool) -> None:
            if not (config.get("keep_prev") and prev_shapes and not label_loaded):
                return
            load_shapes = getattr(win, "loadShapes", None)
            if not callable(load_shapes):
                return
            set_dirty = getattr(win, "setDirty", None)
            no_shapes = getattr(win, "noShapes", None)
            if callable(no_shapes) and no_shapes():
                load_shapes(prev_shapes, replace=False)
                if callable(set_dirty):
                    set_dirty()
                return
            # Avoid duplicating persistent zones already placed by loadPredictShapes.
            existing_labels = {
                str(getattr(s, "label", "") or "")
                for s in (getattr(canvas, "shapes", None) or [])
            }
            carry = [
                s
                for s in prev_shapes
                if str(getattr(s, "label", "") or "") not in existing_labels
            ]
            if carry:
                load_shapes(carry, replace=False)
                if callable(set_dirty):
                    set_dirty()

        if is_scrubbing:
            scrub_delay = int(
                getattr(
                    win,
                    "_SCRUB_ENRICHMENT_DELAY_MS",
                    self.DEFAULT_SCRUB_ENRICHMENT_DELAY_MS,
                )
            )
            self._win_method(
                "_schedule_scrub_enrichment", self.schedule_scrub_enrichment
            )(
                frame_number=int(frame_number),
                filename=filename,
                qimage=qimage,
                delay_ms=scrub_delay,
            )
            return

        should_defer_enrichment = bool(
            getattr(win, "_defer_first_frame_enrichment", False)
        ) and bool(getattr(win, "video_file", None))
        if should_defer_enrichment:
            setattr(win, "_defer_first_frame_enrichment", False)
        if bool(getattr(win, "video_file", None)) and (
            self._win_method(
                "_should_defer_cold_store_enrichment",
                self.should_defer_cold_store_enrichment,
            )(
                frame_number=int(frame_number),
                filename=filename,
            )
        ):
            setattr(
                win,
                "_pending_initial_store_enrichment",
                (int(frame_number), str(filename), qimage),
            )
            self._win_method(
                "_schedule_cold_store_enrichment_fallback",
                self.schedule_cold_store_enrichment_fallback,
            )(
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
            label_loaded = self._win_method(
                "_run_fast_annotation_enrichment",
                self.run_fast_annotation_enrichment,
            )(
                frame_number=int(frame_number),
                filename=filename,
            )
            _apply_keep_prev_if_needed(label_loaded)
            first_frame_delay = int(
                getattr(
                    win,
                    "_FIRST_FRAME_ENRICHMENT_DELAY_MS",
                    self.DEFAULT_FIRST_FRAME_ENRICHMENT_DELAY_MS,
                )
            )
            self._win_method(
                "_schedule_frame_enrichment", self.schedule_frame_enrichment
            )(
                frame_number=int(frame_number),
                filename=filename,
                qimage=qimage,
                delay_ms=first_frame_delay,
            )
            logger.info(
                "Frame %s painted in %.1fms; deferred enrichment scheduled (%dms).",
                frame_number,
                (time.perf_counter() - render_started_ts) * 1000.0,
                first_frame_delay,
            )
            return
        label_loaded = self._win_method(
            "_run_frame_enrichment", self.run_frame_enrichment
        )(
            frame_number=int(frame_number),
            filename=filename,
            qimage=qimage,
        )
        _apply_keep_prev_if_needed(label_loaded)

    def should_defer_cold_store_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path | None,
    ) -> bool:
        """Return True when frame 0 would stall on scanning a large cold NDJSON store."""
        _ = frame_number
        win = self._window
        if getattr(win, "tracking_data_controller", None) is None:
            return False
        results_dir = getattr(win, "video_results_folder", None)
        if not results_dir:
            return False
        try:
            folder = Path(results_dir)
            store_path = folder / f"{folder.name}_annotations.ndjson"
            if not store_path.is_file():
                return False
            defer_bytes = int(
                getattr(
                    win,
                    "_COLD_STORE_DEFER_BYTES",
                    self.DEFAULT_COLD_STORE_DEFER_BYTES,
                )
            )
            if store_path.stat().st_size < defer_bytes:
                return False
            if filename is not None and Path(filename).with_suffix(".json").is_file():
                return False
            from annolid.infrastructure import AnnotationStore

            store = AnnotationStore(store_path)
            return not store.has_cached_index()
        except Exception:
            logger.debug(
                "Failed checking cold annotation store deferral for %s",
                results_dir,
                exc_info=True,
            )
            return False

    def schedule_cold_store_enrichment_fallback(
        self,
        *,
        frame_number: int,
        filename: str,
    ) -> None:
        """Guard against orphaned cold-store deferral if no sidecar worker runs."""
        win = self._window
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(win, "_cold_store_fallback_token", token)
        delay_ms = max(
            250,
            int(
                getattr(
                    win,
                    "_COLD_STORE_FALLBACK_DELAY_MS",
                    self.DEFAULT_COLD_STORE_FALLBACK_DELAY_MS,
                )
            ),
        )
        fallback_cb = self._win_method(
            "_run_cold_store_enrichment_fallback",
            self.run_cold_store_enrichment_fallback,
        )
        safe_single_shot(
            win,
            delay_ms,
            lambda: fallback_cb(
                token=token,
                frame_number=int(frame_number),
                filename=str(filename),
            ),
        )

    def run_cold_store_enrichment_fallback(
        self,
        *,
        token: str,
        frame_number: int,
        filename: str,
    ) -> None:
        if not self._is_window_alive():
            return
        win = self._window
        if str(getattr(win, "_cold_store_fallback_token", "") or "") != str(token):
            return
        pending = getattr(win, "_pending_initial_store_enrichment", None)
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
        controller = getattr(win, "tracking_data_controller", None)
        is_loading_fn = getattr(controller, "is_sidecar_loading", None)
        if callable(is_loading_fn):
            try:
                if is_loading_fn():
                    delay_ms = max(
                        250,
                        int(
                            getattr(
                                win,
                                "_COLD_STORE_FALLBACK_DELAY_MS",
                                self.DEFAULT_COLD_STORE_FALLBACK_DELAY_MS,
                            )
                        ),
                    )
                    fallback_cb = self._win_method(
                        "_run_cold_store_enrichment_fallback",
                        self.run_cold_store_enrichment_fallback,
                    )
                    safe_single_shot(
                        win,
                        delay_ms,
                        lambda: fallback_cb(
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
        self._win_method(
            "_apply_pending_initial_store_enrichment",
            self.apply_pending_initial_store_enrichment,
        )()

    def apply_pending_initial_store_enrichment(self) -> None:
        """Populate frame-0 annotations once background NDJSON indexing finishes."""
        if not self._is_window_alive():
            return
        win = self._window
        pending = getattr(win, "_pending_initial_store_enrichment", None)
        if not pending:
            return
        setattr(win, "_pending_initial_store_enrichment", None)
        try:
            pending_frame, pending_filename, pending_qimage = pending
        except Exception:
            return
        current_frame = getattr(win, "frame_number", None)
        try:
            if current_frame is None or int(current_frame) != int(pending_frame):
                return
        except Exception:
            return
        if str(getattr(win, "filename", "") or "") != str(pending_filename):
            return
        self._win_method("_run_frame_enrichment", self.run_frame_enrichment)(
            frame_number=int(pending_frame),
            filename=Path(pending_filename),
            qimage=pending_qimage,
        )

    def schedule_scrub_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        win = self._window
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(win, "_scrub_enrichment_token", token)
        scrub_cb = self._win_method(
            "_run_scheduled_scrub_enrichment",
            self.run_scheduled_scrub_enrichment,
        )
        safe_single_shot(
            win,
            max(0, int(delay_ms)),
            lambda: scrub_cb(
                token=token,
                frame_number=frame_number,
                filename=filename,
                qimage=qimage,
            ),
        )

    def run_scheduled_scrub_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        if not self._is_window_alive():
            return
        win = self._window
        if str(getattr(win, "_scrub_enrichment_token", "") or "") != str(token):
            return
        if getattr(win, "_last_rendered_frame_number", None) != int(frame_number):
            return
        current_filename = str(getattr(win, "filename", "") or "")
        if current_filename and current_filename != str(filename):
            return
        if str(getattr(win, "_active_image_view", "canvas") or "canvas") != "canvas":
            return
        self._win_method("_run_frame_enrichment", self.run_frame_enrichment)(
            frame_number=int(frame_number),
            filename=filename,
            qimage=qimage,
        )
        setattr(win, "_last_rendered_was_scrub_preview", False)

    def run_fast_annotation_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
    ) -> bool:
        win = self._window
        load_predict = getattr(win, "loadPredictShapes", None)
        if not callable(load_predict):
            return False
        try:
            return bool(load_predict(frame_number, filename))
        except Exception:
            logger.debug(
                "Failed to load shapes for frame %s", frame_number, exc_info=True
            )
            return False

    def schedule_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
        delay_ms: int,
    ) -> None:
        win = self._window
        token = f"{frame_number}|{filename}|{time.time_ns()}"
        setattr(win, "_frame_enrichment_token", token)
        enrich_cb = self._win_method(
            "_run_scheduled_frame_enrichment",
            self.run_scheduled_frame_enrichment,
        )
        safe_single_shot(
            win,
            max(0, int(delay_ms)),
            lambda: enrich_cb(
                token=token,
                frame_number=frame_number,
                filename=filename,
                qimage=qimage,
            ),
        )

    def run_scheduled_frame_enrichment(
        self,
        *,
        token: str,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> None:
        if not self._is_window_alive():
            return
        win = self._window
        active_token = str(getattr(win, "_frame_enrichment_token", "") or "")
        if active_token != str(token):
            return
        current_frame = getattr(win, "frame_number", None)
        try:
            current_frame_int = int(current_frame) if current_frame is not None else -1
        except Exception:
            current_frame_int = -1
        if current_frame_int != int(frame_number):
            return
        if str(getattr(win, "filename", "") or "") != str(filename):
            return
        self._win_method(
            "_run_visual_overlay_enrichment", self.run_visual_overlay_enrichment
        )(
            frame_number=int(frame_number),
            qimage=qimage,
        )

    def run_frame_enrichment(
        self,
        *,
        frame_number: int,
        filename: Path,
        qimage: QtGui.QImage,
    ) -> bool:
        enrich_started_ts = time.perf_counter()
        label_loaded = self._win_method(
            "_run_fast_annotation_enrichment", self.run_fast_annotation_enrichment
        )(
            frame_number=int(frame_number),
            filename=filename,
        )
        self._win_method(
            "_run_visual_overlay_enrichment", self.run_visual_overlay_enrichment
        )(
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

    def run_visual_overlay_enrichment(
        self,
        *,
        frame_number: int,
        qimage: QtGui.QImage,
        rgb_converter: Any = None,
    ) -> None:
        win = self._window
        depth_manager = getattr(win, "depth_manager", None)
        optical_flow_manager = getattr(win, "optical_flow_manager", None)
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

        large_image_view = getattr(win, "large_image_view", None)
        if large_image_view is not None and (
            getattr(win, "large_image_backend", None) is not None
            or getattr(win, "_active_image_view", "canvas") != "canvas"
        ):
            large_image_view.clear()
        frame_rgb = None
        if needs_depth_overlay and bool(
            getattr(depth_manager, "requires_frame_rgb", True)
        ):
            converter = (
                rgb_converter
                if callable(rgb_converter)
                else convert_qt_image_to_rgb_cv_image
            )
            try:
                frame_rgb = converter(qimage).copy()
            except Exception:
                logger.debug(
                    "Failed converting frame %s QImage to RGB for overlay enrichment",
                    frame_number,
                    exc_info=True,
                )
                frame_rgb = None
        canvas = getattr(win, "canvas", None)
        if needs_depth_overlay and depth_manager is not None:
            depth_manager.update_overlay_for_frame(frame_number, frame_rgb)
        elif (
            depth_manager is not None
            and canvas is not None
            and getattr(canvas, "_depth_preview_pixmap", None) is not None
        ):
            is_depth_live_fn = getattr(depth_manager, "is_live_running", None)
            if not (callable(is_depth_live_fn) and bool(is_depth_live_fn())):
                canvas.setDepthPreviewOverlay(None)
        if needs_flow_overlay and optical_flow_manager is not None:
            optical_flow_manager.update_overlay_for_frame(frame_number, frame_rgb)
        elif (
            optical_flow_manager is not None
            and canvas is not None
            and getattr(canvas, "_flow_preview_pixmap", None) is not None
        ):
            is_live_fn = getattr(optical_flow_manager, "is_live_running", None)
            if not (callable(is_live_fn) and bool(is_live_fn())):
                canvas.setFlowPreviewOverlay(None)
        refresh_behavior = getattr(win, "_refresh_behavior_overlay", None)
        if callable(refresh_behavior):
            refresh_behavior(frame_number=int(frame_number))

    @staticmethod
    def qimage_to_bytes(qimage: QtGui.QImage, fmt: str = "PNG") -> bytes | None:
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
    def sanitize_brightness_contrast_value(value: int | float | None) -> int:
        return normalize_brightness_contrast_value(value)

    def video_brightness_contrast_key(
        self, video_path: str | None = None
    ) -> str | None:
        candidate = str(
            video_path or getattr(self._window, "video_file", "") or ""
        ).strip()
        if not candidate:
            return None
        try:
            return str(Path(candidate).expanduser().resolve())
        except Exception:
            return candidate

    @staticmethod
    def video_brightness_contrast_settings_key(video_key: str) -> str:
        digest = hashlib.sha1(
            video_key.encode("utf-8"), usedforsecurity=False
        ).hexdigest()
        return f"video/brightness_contrast/{digest}"

    def get_video_brightness_contrast_values(
        self, video_path: str | None = None
    ) -> tuple[int, int]:
        win = self._window
        video_key = self._win_method(
            "_video_brightness_contrast_key", self.video_brightness_contrast_key
        )(video_path)
        if not video_key:
            return (0, 0)

        sanitize = self._win_method(
            "_sanitize_brightness_contrast_value",
            self.sanitize_brightness_contrast_value,
        )
        cache = getattr(win, "video_brightness_contrast_values", None)
        if isinstance(cache, dict) and video_key in cache:
            cached_b, cached_c = cache.get(video_key, (0, 0))
            return (sanitize(cached_b), sanitize(cached_c))

        settings = getattr(win, "settings", None)
        payload = None
        if settings is not None and hasattr(settings, "value"):
            try:
                settings_key = self._win_method(
                    "_video_brightness_contrast_settings_key",
                    self.video_brightness_contrast_settings_key,
                )(video_key)
                payload = settings.value(settings_key, "", type=str)
            except Exception:
                payload = None

        brightness: Any = 0
        contrast: Any = 0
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

        brightness_val = sanitize(brightness)
        contrast_val = sanitize(contrast)
        if isinstance(cache, dict):
            cache[video_key] = (brightness_val, contrast_val)
        return (brightness_val, contrast_val)

    def set_video_brightness_contrast_values(
        self, brightness: int, contrast: int, video_path: str | None = None
    ) -> None:
        win = self._window
        video_key = self._win_method(
            "_video_brightness_contrast_key", self.video_brightness_contrast_key
        )(video_path)
        if not video_key:
            return

        sanitize = self._win_method(
            "_sanitize_brightness_contrast_value",
            self.sanitize_brightness_contrast_value,
        )
        brightness_val = sanitize(brightness)
        contrast_val = sanitize(contrast)
        cache = getattr(win, "video_brightness_contrast_values", None)
        if isinstance(cache, dict):
            cache[video_key] = (brightness_val, contrast_val)

        settings = getattr(win, "settings", None)
        if settings is not None and hasattr(settings, "setValue"):
            try:
                settings_key = self._win_method(
                    "_video_brightness_contrast_settings_key",
                    self.video_brightness_contrast_settings_key,
                )(video_key)
                settings.setValue(
                    settings_key,
                    json.dumps(
                        {
                            "brightness": int(brightness_val),
                            "contrast": int(contrast_val),
                        },
                        separators=(",", ":"),
                    ),
                )
            except Exception:
                logger.debug(
                    "Failed to persist video brightness/contrast for %s",
                    video_key,
                    exc_info=True,
                )

    def brightness_contrast(self, value: Any) -> None:
        """Interactive brightness/contrast adjustment with live preview."""
        _ = value
        win = self._window
        parent_widget = self._parent_widget()
        image = getattr(win, "image", None)
        if image is None or image.isNull():
            QtWidgets.QMessageBox.information(
                parent_widget,
                self._tr("Brightness/Contrast"),
                self._tr("Open an image or video frame first."),
            )
            return
        if str(getattr(win, "_active_image_view", "canvas") or "canvas") == "tiled":
            QtWidgets.QMessageBox.information(
                parent_widget,
                self._tr("Brightness/Contrast"),
                self._tr(
                    "Interactive brightness/contrast preview is available in Canvas mode. "
                    "Switch to Canvas Preview to adjust display brightness or contrast."
                ),
            )
            return

        original_image = QtGui.QImage(image)
        original_data = getattr(win, "imageData", None)
        frame_key = (
            getattr(win, "filename", None)
            or getattr(win, "imagePath", None)
            or "__current__"
        )
        video_key = self._win_method(
            "_video_brightness_contrast_key", self.video_brightness_contrast_key
        )()
        video_brightness, video_contrast = self._win_method(
            "get_video_brightness_contrast_values",
            self.get_video_brightness_contrast_values,
        )(video_key)
        bc_values = getattr(win, "brightnessContrast_values", None)
        if not isinstance(bc_values, dict):
            bc_values = {}
            win.brightnessContrast_values = bc_values
        init_brightness, init_contrast = bc_values.get(
            frame_key,
            (video_brightness, video_contrast),
        )
        init_brightness = int(init_brightness or 0)
        init_contrast = int(init_contrast or 0)

        dialog = QtWidgets.QDialog(parent_widget)
        dialog.setWindowTitle(self._tr("Brightness / Contrast"))
        layout = QtWidgets.QVBoxLayout(dialog)

        brightness_label = QtWidgets.QLabel(self._tr("Brightness: 0"), dialog)
        brightness_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, dialog)
        brightness_slider.setRange(-100, 100)
        brightness_slider.setValue(init_brightness)

        contrast_label = QtWidgets.QLabel(self._tr("Contrast: 0"), dialog)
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

        apply_qimage_fn = self._win_method(
            "_apply_brightness_contrast_qimage",
            self.apply_brightness_contrast_qimage,
        )

        def _load_canvas_pixmap_preserving_shapes(qimg: QtGui.QImage) -> None:
            canvas = getattr(win, "canvas", None)
            load_pixmap = (
                getattr(canvas, "loadPixmap", None) if canvas is not None else None
            )
            if not callable(load_pixmap):
                return
            pixmap = QtGui.QPixmap.fromImage(qimg)
            try:
                load_pixmap(pixmap, clear_shapes=False)
            except TypeError:
                load_pixmap(pixmap)

        def _apply_preview(brightness: int, contrast: int) -> None:
            adjusted = apply_qimage_fn(original_image, brightness, contrast)
            if adjusted is None or adjusted.isNull():
                return
            # Keep self.image and self.imageData intact so brightness/contrast
            # remains a non-destructive display adjustment and never corrupts
            # saved training frames or compounds on subsequent dialog opens.
            if (
                str(getattr(win, "_active_image_view", "canvas") or "canvas")
                == "canvas"
            ):
                _load_canvas_pixmap_preserving_shapes(adjusted)
                paint_canvas = getattr(win, "paintCanvas", None)
                if callable(paint_canvas):
                    paint_canvas()

        def _on_change() -> None:
            b = int(brightness_slider.value())
            c = int(contrast_slider.value())
            brightness_label.setText(self._tr("Brightness: %d") % b)
            contrast_label.setText(self._tr("Contrast: %d") % c)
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
            bc_values[frame_key] = (b, c)
            if video_key:
                self._win_method(
                    "set_video_brightness_contrast_values",
                    self.set_video_brightness_contrast_values,
                )(
                    brightness=b,
                    contrast=c,
                    video_path=video_key,
                )
        else:
            win.image = original_image
            win.imageData = original_data
            if (
                str(getattr(win, "_active_image_view", "canvas") or "canvas")
                == "canvas"
            ):
                _load_canvas_pixmap_preserving_shapes(original_image)
                paint_canvas = getattr(win, "paintCanvas", None)
                if callable(paint_canvas):
                    paint_canvas()

    @staticmethod
    def apply_brightness_contrast_qimage(
        image: QtGui.QImage, brightness: int, contrast: int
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
