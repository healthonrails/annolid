from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional
import os

from qtpy import QtCore, QtWidgets

from annolid.data import videos
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.io.large_image.common import is_large_tiff_path
from annolid.gui.widgets.youtube_dialog import YouTubeVideoDialog
from annolid.gui.widgets.video_slider import VideoSlider
from annolid.gui.window_base import QT5
from annolid.utils.logger import logger


class _VideoOpenSidecarWorker(QtCore.QObject):
    """Run heavy open-time directory/sidecar scans completely off the GUI thread."""

    finished = QtCore.Signal(object, str)

    def __init__(
        self,
        *,
        token: str,
        results_dir: Path,
        video_filename: str,
        depth_ndjson_path: Optional[Path],
        flow_ndjson_path: Optional[Path],
        scan_embedding_files: bool,
        seed_scanner: Optional[Callable[[Path], set[int]]] = None,
        missing_scanner: Optional[Callable[[Path], set[int]]] = None,
        embedding_scanner: Optional[Callable[[Path], list[Path]]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self._token = str(token)
        self._results_dir = Path(results_dir)
        self._video_filename = str(video_filename)
        self._depth_ndjson_path = depth_ndjson_path
        self._flow_ndjson_path = flow_ndjson_path
        self._scan_embedding_files = bool(scan_embedding_files)
        self._seed_scanner = seed_scanner
        self._missing_scanner = missing_scanner
        self._embedding_scanner = embedding_scanner
        self._cancel_event = cancel_event or threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        payload: dict[str, Any] = {
            "cancelled": False,
            "seed_frames": None,
            "missing_frames": None,
            "embedding_files": None,
            "depth_index": None,
            "flow_index": None,
        }
        try:
            if self._cancel_event.is_set():
                payload["cancelled"] = True
                return
            if self._seed_scanner is not None:
                try:
                    payload["seed_frames"] = self._seed_scanner(self._results_dir)
                except Exception:
                    logger.debug(
                        "Background manual-seed scan failed for %s.",
                        self._results_dir,
                        exc_info=True,
                    )
            if self._cancel_event.is_set():
                payload["cancelled"] = True
                return
            if self._missing_scanner is not None:
                try:
                    payload["missing_frames"] = self._missing_scanner(self._results_dir)
                except Exception:
                    logger.debug(
                        "Background missing-instance scan failed for %s.",
                        self._results_dir,
                        exc_info=True,
                    )
            if self._cancel_event.is_set():
                payload["cancelled"] = True
                return
            if self._scan_embedding_files and self._embedding_scanner is not None:
                try:
                    payload["embedding_files"] = self._embedding_scanner(
                        self._results_dir
                    )
                except Exception:
                    logger.debug(
                        "Background embedding image scan failed for %s.",
                        self._results_dir,
                        exc_info=True,
                    )
            if self._cancel_event.is_set():
                payload["cancelled"] = True
                return
            if (
                self._depth_ndjson_path is not None
                and self._depth_ndjson_path.is_file()
            ):
                try:
                    from annolid.gui.widgets.depth_manager import DepthManager

                    payload["depth_index"] = DepthManager.index_depth_ndjson_file(
                        self._depth_ndjson_path,
                        cancel_event=self._cancel_event,
                    )
                except Exception:
                    logger.debug(
                        "Background depth NDJSON index failed for %s.",
                        self._depth_ndjson_path,
                        exc_info=True,
                    )
            if self._cancel_event.is_set():
                payload["cancelled"] = True
                return
            if self._flow_ndjson_path is not None and self._flow_ndjson_path.is_file():
                try:
                    from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool

                    payload["flow_index"] = OpticalFlowTool.index_flow_ndjson_file(
                        self._flow_ndjson_path,
                        cancel_event=self._cancel_event,
                    )
                except Exception:
                    logger.debug(
                        "Background optical-flow NDJSON index failed for %s.",
                        self._flow_ndjson_path,
                        exc_info=True,
                    )
            if self._cancel_event.is_set():
                payload["cancelled"] = True
        finally:
            self.finished.emit(payload, self._token)


class _VideoOpenSidecarCallbacks(QtCore.QObject):
    """Ensure video-open sidecar callbacks execute on the GUI thread."""

    def __init__(self, window: Any, parent=None) -> None:
        super().__init__(parent)
        self._window = window

    @QtCore.Slot(object, str)
    def on_finished(self, payload: object, token: str) -> None:
        handler = getattr(self._window, "_handle_video_open_sidecar_finished", None)
        if callable(handler):
            handler(payload if isinstance(payload, dict) else {}, str(token))


class _SeekProxyBuildWorker(QtCore.QObject):
    """Build a local seek-indexed proxy for sparse-keyframe videos off the UI thread."""

    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(object, str)

    def __init__(
        self,
        *,
        token: str,
        video_filename: str,
        expected_frames: int,
        expected_width: Optional[int],
        expected_height: Optional[int],
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self._token = str(token)
        self._video_filename = str(video_filename)
        self._expected_frames = int(expected_frames)
        self._expected_width = expected_width
        self._expected_height = expected_height
        self._cancel_event = cancel_event or threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        from annolid.core.media.seek_proxy import build_seek_proxy

        def _on_progress(cur_frame: int, total_frames: int) -> None:
            if not self._cancel_event.is_set():
                self.progress.emit(int(cur_frame), int(total_frames), self._token)

        result = None
        try:
            result = build_seek_proxy(
                self._video_filename,
                expected_frames=self._expected_frames,
                expected_width=self._expected_width,
                expected_height=self._expected_height,
                cancel_event=self._cancel_event,
                progress_callback=_on_progress,
            )
        except Exception as exc:
            logger.debug(
                "Background seek-proxy worker failed for %s: %s",
                self._video_filename,
                exc,
                exc_info=True,
            )
            result = None
        finally:
            self.finished.emit(result, self._token)


class _SeekProxyBuildCallbacks(QtCore.QObject):
    """Deliver seek-proxy progress/completion callbacks on the GUI thread."""

    def __init__(self, window: Any, parent=None) -> None:
        super().__init__(parent)
        self._window = window

    @QtCore.Slot(int, int, str)
    def on_progress(self, cur_frame: int, total_frames: int, token: str) -> None:
        handler = getattr(self._window, "_handle_seek_proxy_progress", None)
        if callable(handler):
            handler(int(cur_frame), int(total_frames), str(token))

    @QtCore.Slot(object, str)
    def on_finished(self, result: object, token: str) -> None:
        handler = getattr(self._window, "_handle_seek_proxy_finished", None)
        if callable(handler):
            handler(result, str(token))


class VideoWorkflowMixin:
    """Video loading workflow extracted from the main app window."""

    def _load_video(self, video_path):
        """Open a video for annotation frame by frame."""
        if not video_path:
            return
        self.openVideo(from_video_list=True, video_path=video_path)

    def open_youtube_video(self):
        """Launch the YouTube download dialog and open the selected video."""
        dialog = YouTubeVideoDialog(self)
        if dialog.exec_() == QtWidgets.QDialog.Accepted and dialog.downloaded_path:
            self.openVideo(from_video_list=True, video_path=str(dialog.downloaded_path))

    def handle_extracted_frames(self, dirpath):
        self.importDirImages(dirpath)

    def openVideo(
        self,
        _value=False,
        from_video_list=False,
        video_path=None,
        programmatic_call=False,
    ):
        """Open a video for annotation frame by frame."""
        start_ts = time.perf_counter()
        step_ts = start_ts

        def _log_step(name: str) -> None:
            nonlocal step_ts
            now = time.perf_counter()
            logger.info(
                "Lifecycle open step '%s' took %.1fms (total %.1fms).",
                name,
                (now - step_ts) * 1000.0,
                (now - start_ts) * 1000.0,
            )
            step_ts = now

        logger.info(
            "Lifecycle open requested (from_list=%s, programmatic=%s, input=%s).",
            bool(from_video_list),
            bool(programmatic_call),
            str(video_path or ""),
        )
        video_filename = self._resolve_video_filename(
            from_video_list=from_video_list,
            video_path=video_path,
        )
        _log_step("resolve_filename")

        video_filename = str(video_filename or "")
        if not video_filename:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info("Lifecycle open cancelled by user in %.1fms.", elapsed_ms)
            return

        if not self._confirm_video_switch(programmatic_call=programmatic_call):
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info("Lifecycle open cancelled by user in %.1fms.", elapsed_ms)
            return
        _log_step("confirm_switch")
        if video_filename and is_large_tiff_path(video_filename):
            logger.info(
                "Redirecting TIFF stack open to the large-image viewer path: %s",
                video_filename,
            )
            if hasattr(self, "loadFile"):
                self.loadFile(video_filename)
            return
        if hasattr(self, "setLargeImageDocksActive"):
            self.setLargeImageDocksActive(False)
        self.stepSizeWidget.setEnabled(True)

        if video_filename:
            is_pdf_document = Path(video_filename).suffix.lower() == ".pdf"
            if is_pdf_document:
                try:
                    import importlib.util

                    if importlib.util.find_spec("fitz") is None:
                        from annolid.gui.runtime_installer import ensure_gui_capability

                        if not ensure_gui_capability(
                            self, "pdf", feature_title="Open PDF on Canvas"
                        ):
                            return
                except Exception as exc:
                    logger.debug(
                        "PDF capability precheck failed for %s: %s",
                        video_filename,
                        exc,
                        exc_info=True,
                    )
                close_non_canvas = getattr(self, "_close_active_non_canvas_view", None)
                if callable(close_non_canvas):
                    try:
                        close_non_canvas()
                    except Exception as exc:
                        logger.debug(
                            "Failed closing active non-canvas view before opening PDF: %s",
                            exc,
                            exc_info=True,
                        )
                set_view = getattr(self, "_set_active_view", None)
                if callable(set_view):
                    try:
                        set_view("canvas")
                    except Exception as exc:
                        logger.debug(
                            "Failed switching active view to canvas for PDF: %s",
                            exc,
                            exc_info=True,
                        )
            if getattr(self, "isPlaying", False):
                stop_playing = getattr(self, "stopPlaying", None)
                if callable(stop_playing):
                    stop_playing()
                else:
                    self.isPlaying = False
            self._cancel_video_open_sidecar_worker()
            self._cancel_seek_proxy_worker()
            setattr(self, "_is_slider_scrubbing", False)
            setattr(self, "_resume_playback_after_scrub", False)
            setattr(self, "_pending_initial_store_enrichment", None)
            setattr(self, "_last_rendered_frame_number", None)
            setattr(self, "_last_rendered_was_scrub_preview", False)
            setattr(self, "_scrub_enrichment_token", "")
            clear_seek_status = getattr(self, "_clear_seek_status_indicator", None)
            if callable(clear_seek_status):
                clear_seek_status()
            self._cleanup_audio_ui()
            _log_step("cleanup_audio_ui")
            cur_video_folder = Path(video_filename).parent
            self.video_results_folder = Path(video_filename).with_suffix("")

            self.video_results_folder.mkdir(exist_ok=True, parents=True)
            self.annotation_dir = self.video_results_folder
            self.video_file = video_filename
            try:
                if hasattr(self, "embedding_search_widget"):
                    self.embedding_search_widget.set_video_path(Path(video_filename))
                    self.embedding_search_widget.set_annotation_dir(
                        self.video_results_folder
                    )
            except Exception as exc:
                logger.debug(
                    "Failed updating embedding search widget context for %s: %s",
                    video_filename,
                    exc,
                    exc_info=True,
                )
            self.behavior_controller.attach_annotation_store_for_video(
                self.video_results_folder
            )
            _log_step("setup_paths_and_embedding")
            previous_video_loader = getattr(self, "video_loader", None)
            try:
                new_video_loader = self._create_video_loader(video_filename)
            except Exception as exc:
                logger.warning(
                    "Lifecycle open loader init failed for %s: %s", video_filename, exc
                )
                QtWidgets.QMessageBox.about(
                    self,
                    "Not a valid media file",
                    "Please check and open a valid video, PDF, or TIFF stack file.",
                )
                if getattr(self, "frame_loader", None) is not None:
                    self.frame_loader.video_loader = None
                if previous_video_loader is not None and hasattr(
                    previous_video_loader, "release"
                ):
                    try:
                        previous_video_loader.release()
                    except Exception:
                        logger.debug(
                            "Failed to release previous video loader after open failure.",
                            exc_info=True,
                        )
                self.video_file = None
                self.video_loader = None
                return
            self.video_loader = new_video_loader
            clear_annot_caches = getattr(self, "_clear_frame_annotation_caches", None)
            if callable(clear_annot_caches):
                clear_annot_caches()
            setattr(self, "_last_behavior_overlay_signature", None)
            if getattr(self, "canvas", None) is not None:
                if hasattr(self.canvas, "setBehaviorText"):
                    self.canvas.setBehaviorText(None)
                if hasattr(self.canvas, "clearPoseTrails"):
                    self.canvas.clearPoseTrails()
            if previous_video_loader is not None:
                self.frame_number = 0
            _log_step("create_video_loader")
            self._configure_project_schema_for_video(video_filename)
            self.fps = self.video_loader.get_fps()
            self.num_frames = self.video_loader.total_frames()
            if self.num_frames and self.frame_number >= self.num_frames:
                self.frame_number = 0
            _log_step("read_video_metadata")
            if (
                self.fps
                and self.fps > 0
                and getattr(self.behavior_controller, "events_count", 0) > 0
                and hasattr(self.behavior_controller, "rebind_fps")
            ):
                max_idx = max(0, int(self.num_frames) - 1) if self.num_frames else None
                if self.behavior_controller.rebind_fps(
                    float(self.fps), max_frame=max_idx
                ):
                    self.behavior_log_widget.set_events(
                        list(self.behavior_controller.iter_events()),
                        fps=self.fps,
                    )
            self.behavior_log_widget.set_fps(self.fps)
            max_frame_index = max(0, int(self.num_frames or 0) - 1)
            if self.timeline_panel is not None:
                self.timeline_panel.set_time_range(0, max_frame_index)
                self.timeline_panel.refresh_behavior_catalog()
            self._apply_timeline_dock_visibility(video_open=True)
            if self.caption_widget is not None:
                self.caption_widget.set_video_context(
                    video_filename,
                    self.fps,
                    self.num_frames,
                )
                if getattr(self.caption_widget, "behavior_widget", None) is not None:
                    try:
                        self.caption_widget.behavior_widget.set_current_frame(
                            self.frame_number if self.frame_number is not None else 0
                        )
                    except Exception as exc:
                        logger.debug(
                            "Failed updating caption behavior widget frame: %s",
                            exc,
                            exc_info=True,
                        )
            if is_pdf_document:
                # PDFs should step page-by-page (step=1) by default rather than
                # skipping pages with video-oriented frame strides.
                self.step_size = 1
                try:
                    self.stepSizeWidget.set_value(1)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed setting stepSizeWidget to 1 for PDF: %s",
                        exc,
                        exc_info=True,
                    )
            else:
                self._configure_audio_for_video(self.video_file, self.fps, eager=False)
                audit_fn = getattr(self, "audit_opened_video_timing_async", None)
                if callable(audit_fn) and self.video_file:
                    audit_fn(self.video_file)
            _log_step("ui_timeline_caption_audio")
            clear_media_controls = getattr(
                self, "_clear_status_bar_media_controls", None
            )
            if callable(clear_media_controls):
                clear_media_controls()
            else:
                for attr_name in (
                    "seekbar",
                    "playButton",
                    "frameJumpLabel",
                    "frameJumpInput",
                    "saveButton",
                ):
                    widget = getattr(self, attr_name, None)
                    if widget is not None:
                        self.statusBar().removeWidget(widget)
                        setattr(self, attr_name, None)
            self.seekbar = VideoSlider()
            self.behavior_controller.attach_slider(self.seekbar)
            if hasattr(self.seekbar, "setFrameInputVisible"):
                self.seekbar.setFrameInputVisible(False)
            self.seekbar.keyPress.connect(self.keyPressEvent)
            self.seekbar.keyRelease.connect(self.keyReleaseEvent)
            logger.info(f"Working on video:{self.video_file}.")
            logger.info(f"FPS: {self.fps}, Total number of frames: {self.num_frames}")

            self.seekbar.valueChanged.connect(lambda f: self.set_frame_number(int(f)))
            if hasattr(self.seekbar, "sliderPressed") and hasattr(
                self, "_on_seekbar_slider_pressed"
            ):
                self.seekbar.sliderPressed.connect(self._on_seekbar_slider_pressed)
            if hasattr(self.seekbar, "sliderReleased") and hasattr(
                self, "_on_seekbar_slider_released"
            ):
                self.seekbar.sliderReleased.connect(self._on_seekbar_slider_released)

            self.seekbar.setMinimum(0)
            self.seekbar.setMaximum(max_frame_index)
            self.seekbar.setEnabled(True)
            self.seekbar.resizeEvent()
            self.seekbar.setTooltipCallable(self.tooltip_callable)
            self.playButton = QtWidgets.QPushButton("Play", self)
            self.playButton.setIcon(
                QtWidgets.QApplication.style().standardIcon(
                    QtWidgets.QStyle.SP_MediaPlay
                )
            )
            self.playButton.clicked.connect(self.togglePlay)
            self.frameJumpLabel = QtWidgets.QLabel("Frame:", self)
            self.frameJumpInput = self._create_frame_jump_input(
                minimum=0,
                maximum=max_frame_index,
                value=int(self.frame_number or 0),
            )
            self.saveButton = QtWidgets.QPushButton("Save Timestamps", self)
            self.saveButton.clicked.connect(self.saveTimestampList)
            self.statusBar().addPermanentWidget(self.playButton)
            self.statusBar().addPermanentWidget(self.frameJumpLabel)
            self.statusBar().addPermanentWidget(self.frameJumpInput)
            self.statusBar().addPermanentWidget(self.seekbar, stretch=1)
            self.statusBar().addPermanentWidget(self.saveButton)
            _log_step("setup_seekbar_controls")

            if getattr(self, "frame_loader", None) is None:
                from annolid.gui.workers import LoadFrameThread

                self.frame_loader = LoadFrameThread()
            previous_frame_loader_video = getattr(
                self.frame_loader, "video_loader", None
            )
            if hasattr(self.frame_loader, "set_video_loader"):
                self.frame_loader.set_video_loader(
                    self.video_loader, release_previous=True
                )
            else:
                self.frame_loader.video_loader = self.video_loader
                previous_frame_loader_video = None
            if (
                previous_video_loader is not None
                and previous_video_loader is not self.video_loader
                and previous_video_loader is not previous_frame_loader_video
                and hasattr(previous_video_loader, "release")
            ):
                try:
                    previous_video_loader.release()
                except Exception:
                    logger.debug(
                        "Failed to release previous video loader on switch.",
                        exc_info=True,
                    )
            if self.frame_loader.thread() is not self.frame_worker:
                self.frame_loader.moveToThread(self.frame_worker)
            if not bool(
                getattr(self.frame_loader, "_annolid_signals_connected", False)
            ):
                if hasattr(self.frame_loader, "res_frame_sequenced"):
                    self.frame_loader.res_frame_sequenced.connect(self._on_frame_loaded)
                else:
                    self.frame_loader.res_frame.connect(self._on_frame_loaded)
                if hasattr(self.frame_loader, "frame_error_sequenced") and hasattr(
                    self, "_on_frame_load_error"
                ):
                    self.frame_loader.frame_error_sequenced.connect(
                        self._on_frame_load_error
                    )
                elif hasattr(self.frame_loader, "frame_error") and hasattr(
                    self, "_on_frame_load_error"
                ):
                    self.frame_loader.frame_error.connect(self._on_frame_load_error)
                if hasattr(self.frame_loader, "seek_progress") and hasattr(
                    self, "_on_frame_seek_progress"
                ):
                    self.frame_loader.seek_progress.connect(
                        self._on_frame_seek_progress
                    )
                setattr(self.frame_loader, "_annolid_signals_connected", True)
            if not self.frame_worker.isRunning():
                # Pass NormalPriority positionally for PyQt5/PySide6 compatibility
                # (PyQt5 SIP rejects the `priority=` keyword argument).
                self.frame_worker.start(QtCore.QThread.NormalPriority)
            _log_step("connect_frame_loader")

            # Prioritize first-frame paint; defer expensive enrichment work so the
            # canvas becomes interactive immediately after open.
            setattr(self, "_defer_first_frame_enrichment", True)
            self.set_frame_number(self.frame_number)
            self._apply_timeline_caption_if_available(
                self.frame_number, only_if_empty=True
            )
            self._schedule_video_sidecar_preload(video_filename)
            self._schedule_sparse_keyframe_seek_proxy(video_filename)
            _log_step("load_first_frame_and_defer_sidecars")

            self.actions.openNextImg.setEnabled(True)
            self.actions.openPrevImg.setEnabled(True)
            self._schedule_video_open_background_tasks(
                open_started_ts=start_ts,
                programmatic_call=programmatic_call,
                cur_video_folder=cur_video_folder,
                video_filename=video_filename,
                sidecars_preloaded_async=True,
            )
            foreground_elapsed = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Lifecycle open foreground ready in %.1fms. Remaining tasks running in background.",
                foreground_elapsed,
            )
        else:
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Lifecycle open ended without selecting a video (%.1fms).", elapsed_ms
            )

    def _schedule_video_open_background_tasks(
        self,
        *,
        open_started_ts: float,
        programmatic_call: bool,
        cur_video_folder: Path,
        video_filename: str,
        sidecars_preloaded_async: bool = False,
    ) -> None:
        """Run non-critical open tasks after first-frame readiness."""
        open_token = f"{video_filename}|{time.time_ns()}"
        setattr(self, "_video_open_background_token", open_token)

        task_queue: list[tuple[str, Callable[[], None]]] = []

        def _refresh_seed_marks() -> None:
            results_dir = getattr(self, "video_results_folder", None)
            if results_dir is not None:
                self._refresh_manual_seed_slider_marks(results_dir)

        def _refresh_missing_marks() -> None:
            results_dir = getattr(self, "video_results_folder", None)
            if results_dir is not None:
                self._refresh_missing_instance_slider_marks_from_tracking_stats(
                    results_dir
                )

        def _restore_label_queue() -> None:
            queue_widget = getattr(self, "frame_selection_queue_widget", None)
            if queue_widget is not None:
                try:
                    restored = queue_widget.set_video_context(
                        video_filename,
                        annotation_dir=self.video_results_folder,
                        fps=getattr(self, "fps", None),
                        autoload_queue=True,
                    )
                    if restored:
                        queue_widget.set_current_frame(
                            int(getattr(self, "frame_number", 0) or 0)
                        )
                except Exception:
                    logger.debug(
                        "Failed restoring label queue for %s.",
                        video_filename,
                        exc_info=True,
                    )

        def _prefetch_neighbor_labels() -> None:
            prefetch_fn = getattr(self, "_prefetch_label_for_frame", None)
            if not callable(prefetch_fn):
                return
            should_defer_cold = getattr(
                self, "_should_defer_cold_store_enrichment", None
            )
            if callable(should_defer_cold):
                try:
                    if should_defer_cold(frame_number=0, filename=None):
                        return
                except Exception as exc:
                    logger.debug(
                        "Cold store deferral check failed during neighbor prefetch: %s",
                        exc,
                        exc_info=True,
                    )
            total_frames = int(getattr(self, "num_frames", 0) or 0)
            if total_frames <= 1:
                return
            current_frame = int(getattr(self, "frame_number", 0) or 0)
            fallback_path = (
                Path(self.filename) if getattr(self, "filename", None) else None
            )
            upper = min(total_frames, current_frame + 5)
            for frame_idx in range(current_frame + 1, upper):
                try:
                    prefetch_fn(int(frame_idx), fallback_path)
                except Exception:
                    logger.debug(
                        "Failed to prefetch annotation label for frame %s.",
                        frame_idx,
                        exc_info=True,
                    )

        def _load_tracking() -> None:
            self.load_tracking_results(cur_video_folder, video_filename)

        def _finalize_segments() -> None:
            if self.filename:
                self.open_segment_editor_action.setEnabled(True)
                self._load_segments_for_active_video()
                if self.caption_widget is not None:
                    self.caption_widget.set_video_segments(
                        self._current_video_defined_segments
                    )
                self._load_data_in_caption_widget(self.video_file)
                if not programmatic_call:
                    self._emit_live_frame_update()
                logger.info(
                    "Video '%s' loaded. Segment definition enabled.", self.filename
                )
            else:
                self.open_segment_editor_action.setEnabled(False)
                self._current_video_defined_segments = []
                if self.caption_widget is not None:
                    self.caption_widget.set_video_segments([])

        if sidecars_preloaded_async:
            # Seed/missing-instance marks are already scanned off-thread by
            # `_VideoOpenSidecarWorker`. Launch async tracking/behavior/store-index
            # worker FIRST so it runs off-thread in parallel with UI setup.
            task_queue.append(("load_tracking_results", _load_tracking))
            task_queue.append(("restore_label_queue", _restore_label_queue))
            task_queue.append(
                ("prefetch_neighbor_annotations", _prefetch_neighbor_labels)
            )
            task_queue.append(("finalize_segments", _finalize_segments))
        else:
            task_queue.append(("refresh_manual_seed_marks", _refresh_seed_marks))
            task_queue.append(("refresh_missing_marks", _refresh_missing_marks))
            task_queue.append(
                ("prefetch_neighbor_annotations", _prefetch_neighbor_labels)
            )
            task_queue.append(("load_tracking_results", _load_tracking))
            task_queue.append(("restore_label_queue", _restore_label_queue))
            task_queue.append(("finalize_segments", _finalize_segments))

        def _drain(index: int = 0) -> None:
            active_video = str(getattr(self, "video_file", "") or "")
            active_token = str(getattr(self, "_video_open_background_token", "") or "")
            if active_video != str(video_filename) or active_token != open_token:
                return
            if index >= len(task_queue):
                total_ms = (time.perf_counter() - open_started_ts) * 1000.0
                logger.info("Lifecycle open completed in %.1fms.", total_ms)
                return
            task_name, task_fn = task_queue[index]
            task_start = time.perf_counter()
            try:
                task_fn()
            except Exception:
                logger.debug(
                    "Background open task '%s' failed for %s.",
                    task_name,
                    active_video,
                    exc_info=True,
                )
            task_ms = (time.perf_counter() - task_start) * 1000.0
            total_ms = (time.perf_counter() - open_started_ts) * 1000.0
            logger.info(
                "Lifecycle background task '%s' finished in %.1fms (total %.1fms).",
                task_name,
                task_ms,
                total_ms,
            )
            QtCore.QTimer.singleShot(0, lambda: _drain(index + 1))

        QtCore.QTimer.singleShot(0, _drain)

    def _cancel_video_open_sidecar_worker(self) -> None:
        """Stop any in-flight video-open directory/sidecar worker safely."""
        from annolid.gui.qt_threads import retire_thread

        setattr(self, "_video_open_sidecar_token", "")
        worker = getattr(self, "_video_open_sidecar_worker", None)
        thread = getattr(self, "_video_open_sidecar_thread", None)
        setattr(self, "_video_open_sidecar_worker", None)
        setattr(self, "_video_open_sidecar_thread", None)
        if worker is not None:
            try:
                worker.cancel()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed cancelling video-open sidecar worker: %s",
                    exc,
                    exc_info=True,
                )
        retire_thread(thread, worker, wait_ms=200)

    def _schedule_video_sidecar_preload(self, video_filename: str) -> None:
        """Preload directory/seed/embedding/depth/flow sidecars off the GUI thread."""
        preload_token = f"{video_filename}|{time.time_ns()}"
        setattr(self, "_pending_video_sidecar_preload", preload_token)
        setattr(self, "_video_open_sidecar_token", preload_token)
        setattr(self, "_video_open_sidecar_started_ts", time.perf_counter())

        def _launch_preload_worker() -> None:
            active_video = str(getattr(self, "video_file", "") or "")
            pending_token = str(
                getattr(self, "_pending_video_sidecar_preload", "") or ""
            )
            if (
                not active_video
                or active_video != str(video_filename or "")
                or pending_token != preload_token
            ):
                return

            results_dir = getattr(self, "video_results_folder", None)
            if results_dir is None:
                results_dir = Path(active_video).with_suffix("")

            depth_manager = getattr(self, "depth_manager", None)
            depth_path: Optional[Path] = None
            depth_uses_async = False
            if depth_manager is not None:
                resolve_depth = getattr(
                    depth_manager, "resolve_depth_ndjson_path", None
                )
                apply_depth = getattr(
                    depth_manager, "apply_indexed_depth_records", None
                )
                if callable(resolve_depth) and callable(apply_depth):
                    depth_uses_async = True
                    try:
                        depth_path = resolve_depth()
                    except Exception:
                        depth_path = None
                else:
                    try:
                        depth_manager.load_depth_ndjson_records()
                    except Exception:
                        logger.debug(
                            "Deferred depth sidecar preload failed for %s.",
                            active_video,
                            exc_info=True,
                        )

            flow_manager = getattr(self, "optical_flow_manager", None)
            flow_path: Optional[Path] = None
            flow_uses_async = False
            if flow_manager is not None:
                resolve_flow = getattr(flow_manager, "resolve_flow_ndjson_path", None)
                apply_flow = getattr(flow_manager, "apply_indexed_records", None)
                if callable(resolve_flow) and callable(apply_flow):
                    flow_uses_async = True
                    try:
                        flow_path = resolve_flow(active_video)
                    except Exception:
                        flow_path = None
                else:
                    try:
                        flow_manager.load_records(active_video)
                    except Exception:
                        logger.debug(
                            "Deferred optical-flow sidecar preload failed for %s.",
                            active_video,
                            exc_info=True,
                        )

            setattr(self, "_video_open_sidecar_depth_async", depth_uses_async)
            setattr(self, "_video_open_sidecar_flow_async", flow_uses_async)

            seed_scanner = getattr(self, "_discover_manual_seed_frames", None)
            missing_scanner = getattr(
                self, "_discover_missing_instance_frames_from_tracking_stats", None
            )
            embedding_scanner = getattr(self, "_scan_embedding_image_files", None)
            has_embedding_widget = hasattr(self, "embedding_search_widget")

            callbacks = getattr(self, "_video_open_sidecar_callbacks", None)
            if callbacks is None:
                cb_parent = self if isinstance(self, QtCore.QObject) else None
                callbacks = _VideoOpenSidecarCallbacks(self, parent=cb_parent)
                setattr(self, "_video_open_sidecar_callbacks", callbacks)

            from annolid.gui.qt_threads import anchor_thread

            thread = configure_worker_thread_stack(QtCore.QThread())
            worker = _VideoOpenSidecarWorker(
                token=preload_token,
                results_dir=Path(results_dir),
                video_filename=active_video,
                depth_ndjson_path=depth_path,
                flow_ndjson_path=flow_path,
                scan_embedding_files=has_embedding_widget,
                seed_scanner=seed_scanner if callable(seed_scanner) else None,
                missing_scanner=missing_scanner if callable(missing_scanner) else None,
                embedding_scanner=(
                    embedding_scanner if callable(embedding_scanner) else None
                ),
            )
            worker.moveToThread(thread)
            anchor_thread(thread, worker)
            thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
            worker.finished.connect(callbacks.on_finished, QtCore.Qt.QueuedConnection)
            worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
            setattr(self, "_video_open_sidecar_worker", worker)
            setattr(self, "_video_open_sidecar_thread", thread)
            thread.start()

        QtCore.QTimer.singleShot(0, _launch_preload_worker)

    def _handle_video_open_sidecar_finished(
        self, payload: dict[str, Any], token: str
    ) -> None:
        if str(token) != str(getattr(self, "_video_open_sidecar_token", "") or ""):
            return
        setattr(self, "_video_open_sidecar_worker", None)
        setattr(self, "_video_open_sidecar_thread", None)
        if payload.get("cancelled"):
            return

        results_dir = getattr(self, "video_results_folder", None)
        seed_frames = payload.get("seed_frames")
        if seed_frames is not None and results_dir is not None:
            try:
                self._refresh_manual_seed_slider_marks(
                    results_dir, prediscovered_frames=seed_frames
                )
            except Exception:
                logger.debug(
                    "Failed applying background manual seed marks.", exc_info=True
                )

        missing_frames = payload.get("missing_frames")
        if missing_frames is not None and results_dir is not None:
            try:
                self._refresh_missing_instance_slider_marks_from_tracking_stats(
                    results_dir, prediscovered_frames=missing_frames
                )
            except Exception:
                logger.debug(
                    "Failed applying background missing-instance marks.", exc_info=True
                )

        embedding_files = payload.get("embedding_files")
        if embedding_files is not None and hasattr(
            self, "_refresh_embedding_file_list"
        ):
            try:
                self._refresh_embedding_file_list(prediscovered_files=embedding_files)
            except Exception:
                logger.debug(
                    "Failed applying background embedding file list.", exc_info=True
                )

        if bool(getattr(self, "_video_open_sidecar_depth_async", False)):
            depth_manager = getattr(self, "depth_manager", None)
            if depth_manager is not None and hasattr(
                depth_manager, "apply_indexed_depth_records"
            ):
                depth_index = payload.get("depth_index")
                if isinstance(depth_index, tuple) and len(depth_index) == 3:
                    d_path, d_offsets, d_bad = depth_index
                    depth_manager.apply_indexed_depth_records(
                        d_path, d_offsets, bad_lines=int(d_bad)
                    )
                else:
                    depth_manager.apply_indexed_depth_records(None, {})

        if bool(getattr(self, "_video_open_sidecar_flow_async", False)):
            flow_manager = getattr(self, "optical_flow_manager", None)
            if flow_manager is not None and hasattr(
                flow_manager, "apply_indexed_records"
            ):
                flow_index = payload.get("flow_index")
                if isinstance(flow_index, tuple) and len(flow_index) == 4:
                    f_path, f_offsets, f_mag_max, f_bad = flow_index
                    flow_manager.apply_indexed_records(
                        f_path, f_offsets, f_mag_max, bad_lines=int(f_bad)
                    )
                else:
                    flow_manager.apply_indexed_records(None, {}, None)

        started_ts = float(
            getattr(self, "_video_open_sidecar_started_ts", time.perf_counter())
        )
        elapsed_ms = (time.perf_counter() - started_ts) * 1000.0
        logger.info(
            "Background sidecar/directory preload completed in %.1fms for %s.",
            elapsed_ms,
            str(getattr(self, "video_file", "") or ""),
        )

    def _confirm_video_switch(self, *, programmatic_call: bool) -> bool:
        is_dirty = bool(getattr(self, "dirty", False))
        has_video = getattr(self, "video_loader", None) is not None
        if programmatic_call or not (is_dirty or has_video):
            return True
        if is_dirty and callable(getattr(self, "mayContinue", None)):
            if not self.mayContinue():
                return False
        elif has_video:
            message_box = QtWidgets.QMessageBox()
            message_box.setWindowTitle("Unsaved Changes or Closing the Existing Video")
            message_box.setText(
                "The existing video will be closed,\n"
                "and any unsaved changes may be lost.\n"
                "Do you want to continue and open the new video?"
            )
            message_box.setStandardButtons(
                QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel
            )
            if message_box.exec() != QtWidgets.QMessageBox.Ok:
                return False
        close_non_canvas = getattr(self, "_close_active_non_canvas_view", None)
        if callable(close_non_canvas):
            close_non_canvas()
        closed = self.closeFile()
        return True if closed is None else bool(closed)

    def _resolve_video_filename(
        self,
        *,
        from_video_list: bool,
        video_path,
    ):
        if from_video_list:
            self._remember_last_video_open_dir(video_path)
            return video_path
        start_dir = self._preferred_video_open_dir()
        formats = ["*.*"]
        filters = self.tr(f"Video files {formats[0]}")
        video_filename = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Annolid - Choose Video"),
            str(start_dir),
            filters,
        )
        if QT5:
            video_filename, _ = video_filename
        self._remember_last_video_open_dir(video_filename)
        return video_filename

    def _preferred_video_open_dir(self) -> Path:
        """Return a stable directory for the open-video dialog.

        Prefer real video directories over frame-export folders that can contain
        hundreds of thousands of images and slow down dialog initialization.
        """
        current_video = str(getattr(self, "video_file", "") or "").strip()
        if current_video:
            return self._sanitize_video_dialog_dir(
                Path(current_video).expanduser().parent
            )

        remembered = str(getattr(self, "_last_video_open_dir", "") or "").strip()
        if remembered:
            return self._sanitize_video_dialog_dir(Path(remembered).expanduser())

        results_dir = getattr(self, "video_results_folder", None)
        if isinstance(results_dir, Path):
            return self._sanitize_video_dialog_dir(results_dir.parent)

        current_filename = str(getattr(self, "filename", "") or "").strip()
        if current_filename:
            path = Path(current_filename).expanduser()
            image_like_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            if path.suffix.lower() in image_like_suffixes and path.parent.parent:
                return self._sanitize_video_dialog_dir(path.parent.parent)
            return self._sanitize_video_dialog_dir(path.parent)

        return self._sanitize_video_dialog_dir(Path("."))

    def _sanitize_video_dialog_dir(self, candidate: Path) -> Path:
        """Return a responsive directory for QFileDialog initialization.

        Native file dialogs can stall for seconds when opening very large
        frame-export/result folders. For such directories, use the parent.
        """
        path = Path(candidate).expanduser()
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path

        if not resolved.exists() or not resolved.is_dir():
            return Path.home()

        if self._looks_like_heavy_frame_directory(resolved):
            parent = resolved.parent
            if parent.exists() and parent.is_dir():
                logger.info(
                    "Using parent directory for video picker to avoid heavy frame folder startup: %s -> %s",
                    resolved,
                    parent,
                )
                return parent
        return resolved

    @staticmethod
    def _looks_like_heavy_frame_directory(directory: Path) -> bool:
        """Heuristic: detect large frame/result folders that slow file dialogs."""
        image_suffixes = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",
        }
        max_probe = 256
        min_total_for_heavy = 120
        min_images_for_heavy = 80
        image_count = 0
        entry_count = 0
        has_store_marker = False

        try:
            with os.scandir(directory) as it:
                for entry in it:
                    entry_count += 1
                    if entry.is_file():
                        name_lower = entry.name.lower()
                        suffix = Path(name_lower).suffix
                        if suffix in image_suffixes:
                            image_count += 1
                        if name_lower.endswith("_annotations.ndjson") or (
                            name_lower.endswith(".json")
                            and "_" in name_lower
                            and name_lower.rsplit("_", 1)[-1]
                            .replace(".json", "")
                            .isdigit()
                        ):
                            has_store_marker = True
                    if entry_count >= max_probe:
                        break
        except OSError:
            return False

        if entry_count < min_total_for_heavy:
            return bool(has_store_marker and image_count >= 20)
        return bool(image_count >= min_images_for_heavy or has_store_marker)

    def _remember_last_video_open_dir(self, video_filename) -> None:
        candidate = str(video_filename or "").strip()
        if not candidate:
            return
        try:
            path = Path(candidate).expanduser()
            parent = path.parent
            if str(parent):
                setattr(self, "_last_video_open_dir", str(parent))
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "Failed remembering last video open dir for %r: %s",
                candidate,
                exc,
                exc_info=True,
            )

    def _cancel_seek_proxy_worker(self) -> None:
        """Stop any in-flight background seek-proxy transcode cleanly."""
        from annolid.gui.qt_threads import retire_thread

        setattr(self, "_seek_proxy_token", "")
        setattr(self, "_seek_proxy_video_filename", "")
        worker = getattr(self, "_seek_proxy_worker", None)
        thread = getattr(self, "_seek_proxy_thread", None)
        setattr(self, "_seek_proxy_worker", None)
        setattr(self, "_seek_proxy_thread", None)
        if worker is not None:
            try:
                worker.cancel()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed cancelling seek-proxy worker: %s", exc, exc_info=True
                )
        retire_thread(thread, worker, wait_ms=500)

    def _schedule_sparse_keyframe_seek_proxy(self, video_filename: str) -> None:
        """Build a local seek-indexed proxy off-thread for sparse-keyframe CFR videos."""
        loader = getattr(self, "video_loader", None)
        if loader is None:
            return
        stats_fn = getattr(loader, "keyframe_seek_stats", None)
        if not callable(stats_fn):
            return
        try:
            stats = stats_fn()
        except Exception:
            return

        from annolid.core.media.seek_proxy import should_build_seek_proxy

        total_frames = int(getattr(self, "num_frames", 0) or 0)
        if not should_build_seek_proxy(
            keyframe_stats=stats,
            total_frames=total_frames,
        ):
            return

        token = f"{video_filename}|{time.time_ns()}"
        setattr(self, "_seek_proxy_token", token)
        setattr(self, "_seek_proxy_video_filename", str(video_filename))
        expected_width = getattr(loader, "_width", None)
        expected_height = getattr(loader, "_height", None)

        logger.info(
            "Building local seek-indexed proxy in background for '%s' "
            "(keyframes=%s, max_gop=%s) so mid-video slider seeking becomes instant.",
            Path(video_filename).name,
            stats.get("keyframe_count"),
            stats.get("max_gop"),
        )

        callbacks = getattr(self, "_seek_proxy_callbacks", None)
        if callbacks is None:
            cb_parent = self if isinstance(self, QtCore.QObject) else None
            callbacks = _SeekProxyBuildCallbacks(self, parent=cb_parent)
            setattr(self, "_seek_proxy_callbacks", callbacks)

        from annolid.gui.qt_threads import anchor_thread

        thread = configure_worker_thread_stack(QtCore.QThread())
        worker = _SeekProxyBuildWorker(
            token=token,
            video_filename=str(video_filename),
            expected_frames=total_frames,
            expected_width=expected_width,
            expected_height=expected_height,
        )
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        worker.progress.connect(callbacks.on_progress, QtCore.Qt.QueuedConnection)
        worker.finished.connect(callbacks.on_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        setattr(self, "_seek_proxy_worker", worker)
        setattr(self, "_seek_proxy_thread", thread)
        thread.start()

    def _handle_seek_proxy_progress(
        self, cur_frame: int, total_frames: int, token: str
    ) -> None:
        if str(token) != str(getattr(self, "_seek_proxy_token", "") or ""):
            return
        if bool(getattr(self, "_seek_status_message_active", False)):
            return
        if total_frames <= 0:
            return
        pct = max(0, min(99, int((cur_frame * 100) / total_frames)))
        status_bar_fn = getattr(self, "statusBar", None)
        if callable(status_bar_fn):
            try:
                status_bar = status_bar_fn()
                if status_bar is not None:
                    status_bar.showMessage(
                        f"Indexing sparse-keyframe video for instant seeking ({pct}%)...",
                        3000,
                    )
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed showing seek-proxy progress on status bar: %s",
                    exc,
                    exc_info=True,
                )

    def _handle_seek_proxy_finished(self, result: object, token: str) -> None:
        if str(token) != str(getattr(self, "_seek_proxy_token", "") or ""):
            return
        expected_video = str(getattr(self, "_seek_proxy_video_filename", "") or "")
        setattr(self, "_seek_proxy_worker", None)
        setattr(self, "_seek_proxy_thread", None)
        setattr(self, "_seek_proxy_token", "")
        setattr(self, "_seek_proxy_video_filename", "")
        if result is None or bool(getattr(result, "cancelled", False)):
            return
        proxy_path = getattr(result, "proxy_path", None)
        if not proxy_path:
            reason = getattr(result, "reason", None)
            if reason:
                logger.info("Background seek-proxy skipped: %s", reason)
            return

        active_video = str(getattr(self, "video_file", "") or "")
        if not active_video:
            return
        if expected_video and active_video != expected_video:
            return
        try:
            proxy_loader = videos.CV2Video(str(proxy_path))
        except Exception as exc:
            logger.debug("Failed opening built seek proxy %s: %s", proxy_path, exc)
            return

        expected_frames = int(getattr(self, "num_frames", 0) or 0)
        if expected_frames > 0 and int(proxy_loader.total_frames()) != expected_frames:
            logger.warning(
                "Discarding seek proxy for '%s': frame count mismatch (%d != %d).",
                Path(active_video).name,
                int(proxy_loader.total_frames()),
                expected_frames,
            )
            try:
                proxy_loader.release()
            except Exception as exc:
                logger.debug(
                    "Failed releasing mismatched seek-proxy video loader: %s",
                    exc,
                    exc_info=True,
                )
            return

        try:
            proxy_loader.source_video_file = Path(active_video)
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            logger.debug(
                "Failed attaching source_video_file to seek-proxy loader: %s",
                exc,
                exc_info=True,
            )

        frame_loader = getattr(self, "frame_loader", None)
        old_loader = getattr(self, "video_loader", None)
        self.video_loader = proxy_loader
        if frame_loader is not None:
            swap_fn = getattr(frame_loader, "swap_video_loader", None)
            if callable(swap_fn):
                swap_fn(proxy_loader, release_previous=True)
            elif hasattr(frame_loader, "set_video_loader"):
                frame_loader.set_video_loader(proxy_loader, release_previous=True)
            else:
                frame_loader.video_loader = proxy_loader
                if (
                    old_loader is not None
                    and old_loader is not proxy_loader
                    and hasattr(old_loader, "release")
                ):
                    try:
                        old_loader.release()
                    except Exception as exc:
                        logger.debug(
                            "Failed releasing previous video loader after seek-proxy swap: %s",
                            exc,
                            exc_info=True,
                        )
        elif (
            old_loader is not None
            and old_loader is not proxy_loader
            and hasattr(old_loader, "release")
        ):
            try:
                old_loader.release()
            except Exception as exc:
                logger.debug(
                    "Failed releasing previous video loader after seek-proxy swap: %s",
                    exc,
                    exc_info=True,
                )

        elapsed_s = float(getattr(result, "elapsed_sec", 0.0) or 0.0)
        encoder = getattr(result, "encoder", None) or "cache"
        video_name = Path(active_video).name
        logger.info(
            "Seek-indexed proxy ready for '%s' in %.1fs (encoder=%s); slider seeking is now instant.",
            video_name,
            elapsed_s,
            encoder,
        )
        status_bar_fn = getattr(self, "statusBar", None)
        if callable(status_bar_fn):
            try:
                status_bar = status_bar_fn()
                if status_bar is not None:
                    status_bar.showMessage(
                        f"Seek index ready for {video_name} — slider seeking is now instant.",
                        4000,
                    )
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed showing seek-proxy ready notice on status bar: %s",
                    exc,
                    exc_info=True,
                )

    @staticmethod
    def _create_video_loader(video_filename: str):
        suffix_lower = Path(video_filename).suffix.lower()
        if suffix_lower == ".pdf":
            return videos.PdfPageStackVideo(video_filename)
        if suffix_lower in {".tif", ".tiff"} or video_filename.lower().endswith(
            (".ome.tif", ".ome.tiff")
        ):
            return videos.TiffStackVideo(video_filename)
        loader = videos.CV2Video(video_filename)
        stats_fn = getattr(loader, "keyframe_seek_stats", None)
        if callable(stats_fn):
            try:
                from annolid.core.media.seek_proxy import (
                    resolve_cached_seek_proxy,
                    should_build_seek_proxy,
                )

                stats = stats_fn()
                total_frames = int(loader.total_frames())
                if should_build_seek_proxy(
                    keyframe_stats=stats,
                    total_frames=total_frames,
                ):
                    cached_proxy = resolve_cached_seek_proxy(
                        video_filename,
                        expected_frames=total_frames,
                        expected_width=getattr(loader, "_width", None),
                        expected_height=getattr(loader, "_height", None),
                    )
                    if cached_proxy is not None:
                        proxy_loader = videos.CV2Video(str(cached_proxy))
                        proxy_loader.source_video_file = Path(video_filename)
                        loader.release()
                        logger.info(
                            "Using cached seek-indexed proxy for '%s' (%s); slider seeking is instant.",
                            Path(video_filename).name,
                            cached_proxy.name,
                        )
                        return proxy_loader
            except Exception:
                logger.debug(
                    "Seek-proxy cache lookup skipped for %s.",
                    video_filename,
                    exc_info=True,
                )
        return loader
