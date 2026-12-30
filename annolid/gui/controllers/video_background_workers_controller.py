"""Controller for video-open deferred tasks, off-thread sidecar preloads, and seek-proxy building."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from qtpy import QtCore

from annolid.data import videos
from annolid.gui.qt_threads import configure_worker_thread_stack, safe_single_shot
from annolid.utils.logger import logger

__all__ = [
    "VideoBackgroundWorkersController",
    "_SeekProxyBuildCallbacks",
    "_SeekProxyBuildWorker",
    "_VideoOpenSidecarCallbacks",
    "_VideoOpenSidecarWorker",
]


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


class VideoBackgroundWorkersController:
    """Coordinate post-open deferred task queues, sidecar preloading, and seek-proxy builds."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def schedule_video_open_background_tasks(
        self,
        *,
        open_started_ts: float,
        programmatic_call: bool,
        cur_video_folder: Path,
        video_filename: str,
        sidecars_preloaded_async: bool = False,
    ) -> None:
        """Run non-critical open tasks after first-frame readiness."""
        win = self._window
        open_token = f"{video_filename}|{time.time_ns()}"
        setattr(win, "_video_open_background_token", open_token)

        task_queue: list[tuple[str, Callable[[], None]]] = []

        def _refresh_seed_marks() -> None:
            results_dir = getattr(win, "video_results_folder", None)
            if results_dir is not None:
                win._refresh_manual_seed_slider_marks(results_dir)

        def _refresh_missing_marks() -> None:
            results_dir = getattr(win, "video_results_folder", None)
            if results_dir is not None:
                win._refresh_missing_instance_slider_marks_from_tracking_stats(
                    results_dir
                )

        def _restore_label_queue() -> None:
            queue_widget = getattr(win, "frame_selection_queue_widget", None)
            if queue_widget is not None:
                try:
                    restored = queue_widget.set_video_context(
                        video_filename,
                        annotation_dir=win.video_results_folder,
                        fps=getattr(win, "fps", None),
                        autoload_queue=True,
                    )
                    if restored:
                        queue_widget.set_current_frame(
                            int(getattr(win, "frame_number", 0) or 0)
                        )
                except Exception:
                    logger.debug(
                        "Failed restoring label queue for %s.",
                        video_filename,
                        exc_info=True,
                    )

        def _prefetch_neighbor_labels() -> None:
            prefetch_fn = getattr(win, "_prefetch_label_for_frame", None)
            if not callable(prefetch_fn):
                return
            should_defer_cold = getattr(
                win, "_should_defer_cold_store_enrichment", None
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
            total_frames = int(getattr(win, "num_frames", 0) or 0)
            if total_frames <= 1:
                return
            current_frame = int(getattr(win, "frame_number", 0) or 0)
            fallback_path = (
                Path(win.filename) if getattr(win, "filename", None) else None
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
            win.load_tracking_results(cur_video_folder, video_filename)

        def _finalize_segments() -> None:
            if win.filename:
                win.open_segment_editor_action.setEnabled(True)
                win._load_segments_for_active_video()
                if win.caption_widget is not None:
                    win.caption_widget.set_video_segments(
                        win._current_video_defined_segments
                    )
                win._load_data_in_caption_widget(win.video_file)
                if not programmatic_call:
                    win._emit_live_frame_update()
                logger.info(
                    "Video '%s' loaded. Segment definition enabled.", win.filename
                )
            else:
                win.open_segment_editor_action.setEnabled(False)
                win._current_video_defined_segments = []
                if win.caption_widget is not None:
                    win.caption_widget.set_video_segments([])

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
            active_video = str(getattr(win, "video_file", "") or "")
            active_token = str(getattr(win, "_video_open_background_token", "") or "")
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
            safe_single_shot(win, 0, lambda: _drain(index + 1))

        safe_single_shot(win, 0, _drain)

    def cancel_video_open_sidecar_worker(self) -> None:
        """Stop any in-flight video-open directory/sidecar worker safely."""
        from annolid.gui.qt_threads import retire_thread

        win = self._window
        setattr(win, "_video_open_sidecar_token", "")
        worker = getattr(win, "_video_open_sidecar_worker", None)
        thread = getattr(win, "_video_open_sidecar_thread", None)
        setattr(win, "_video_open_sidecar_worker", None)
        setattr(win, "_video_open_sidecar_thread", None)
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

    def schedule_video_sidecar_preload(self, video_filename: str) -> None:
        """Preload directory/seed/embedding/depth/flow sidecars off the GUI thread."""
        win = self._window
        preload_token = f"{video_filename}|{time.time_ns()}"
        setattr(win, "_pending_video_sidecar_preload", preload_token)
        setattr(win, "_video_open_sidecar_token", preload_token)
        setattr(win, "_video_open_sidecar_started_ts", time.perf_counter())

        def _launch_preload_worker() -> None:
            active_video = str(getattr(win, "video_file", "") or "")
            pending_token = str(
                getattr(win, "_pending_video_sidecar_preload", "") or ""
            )
            if (
                not active_video
                or active_video != str(video_filename or "")
                or pending_token != preload_token
            ):
                return

            results_dir = getattr(win, "video_results_folder", None)
            if results_dir is None:
                results_dir = Path(active_video).with_suffix("")

            depth_manager = getattr(win, "depth_manager", None)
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

            flow_manager = getattr(win, "optical_flow_manager", None)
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

            setattr(win, "_video_open_sidecar_depth_async", depth_uses_async)
            setattr(win, "_video_open_sidecar_flow_async", flow_uses_async)

            seed_scanner = getattr(win, "_discover_manual_seed_frames", None)
            missing_scanner = getattr(
                win, "_discover_missing_instance_frames_from_tracking_stats", None
            )
            embedding_scanner = getattr(win, "_scan_embedding_image_files", None)
            has_embedding_widget = hasattr(win, "embedding_search_widget")

            callbacks = getattr(win, "_video_open_sidecar_callbacks", None)
            if callbacks is None:
                cb_parent = win if isinstance(win, QtCore.QObject) else None
                callbacks = _VideoOpenSidecarCallbacks(win, parent=cb_parent)
                setattr(win, "_video_open_sidecar_callbacks", callbacks)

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
            setattr(win, "_video_open_sidecar_worker", worker)
            setattr(win, "_video_open_sidecar_thread", thread)
            thread.start()

        safe_single_shot(win, 0, _launch_preload_worker)

    def handle_video_open_sidecar_finished(
        self, payload: dict[str, Any], token: str
    ) -> None:
        win = self._window
        if str(token) != str(getattr(win, "_video_open_sidecar_token", "") or ""):
            return
        setattr(win, "_video_open_sidecar_worker", None)
        setattr(win, "_video_open_sidecar_thread", None)
        if payload.get("cancelled"):
            return

        results_dir = getattr(win, "video_results_folder", None)
        seed_frames = payload.get("seed_frames")
        if seed_frames is not None and results_dir is not None:
            try:
                win._refresh_manual_seed_slider_marks(
                    results_dir, prediscovered_frames=seed_frames
                )
            except Exception:
                logger.debug(
                    "Failed applying background manual seed marks.", exc_info=True
                )

        missing_frames = payload.get("missing_frames")
        if missing_frames is not None and results_dir is not None:
            try:
                win._refresh_missing_instance_slider_marks_from_tracking_stats(
                    results_dir, prediscovered_frames=missing_frames
                )
            except Exception:
                logger.debug(
                    "Failed applying background missing-instance marks.", exc_info=True
                )

        embedding_files = payload.get("embedding_files")
        if embedding_files is not None and hasattr(win, "_refresh_embedding_file_list"):
            try:
                win._refresh_embedding_file_list(prediscovered_files=embedding_files)
            except Exception:
                logger.debug(
                    "Failed applying background embedding file list.", exc_info=True
                )

        if bool(getattr(win, "_video_open_sidecar_depth_async", False)):
            depth_manager = getattr(win, "depth_manager", None)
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

        if bool(getattr(win, "_video_open_sidecar_flow_async", False)):
            flow_manager = getattr(win, "optical_flow_manager", None)
            if (
                flow_manager is not None
                and hasattr(flow_manager, "apply_indexed_records")
                and not (
                    callable(getattr(flow_manager, "is_live_running", None))
                    and flow_manager.is_live_running()
                )
            ):
                flow_index = payload.get("flow_index")
                if isinstance(flow_index, tuple) and len(flow_index) == 4:
                    f_path, f_offsets, f_mag_max, f_bad = flow_index
                    flow_manager.apply_indexed_records(
                        f_path, f_offsets, f_mag_max, bad_lines=int(f_bad)
                    )
                else:
                    flow_manager.apply_indexed_records(None, {}, None)
                frame_num = getattr(win, "frame_number", None)
                if frame_num is not None and callable(
                    getattr(flow_manager, "update_overlay_for_frame", None)
                ):
                    try:
                        flow_manager.update_overlay_for_frame(int(frame_num))
                    except Exception:
                        logger.debug(
                            "Failed refreshing optical flow overlay after async sidecar index.",
                            exc_info=True,
                        )

        started_ts = float(
            getattr(win, "_video_open_sidecar_started_ts", time.perf_counter())
        )
        elapsed_ms = (time.perf_counter() - started_ts) * 1000.0
        logger.info(
            "Background sidecar/directory preload completed in %.1fms for %s.",
            elapsed_ms,
            str(getattr(win, "video_file", "") or ""),
        )

    def cancel_seek_proxy_worker(self) -> None:
        """Stop any in-flight background seek-proxy transcode cleanly."""
        from annolid.gui.qt_threads import retire_thread

        win = self._window
        setattr(win, "_seek_proxy_token", "")
        setattr(win, "_seek_proxy_video_filename", "")
        worker = getattr(win, "_seek_proxy_worker", None)
        thread = getattr(win, "_seek_proxy_thread", None)
        setattr(win, "_seek_proxy_worker", None)
        setattr(win, "_seek_proxy_thread", None)
        if worker is not None:
            try:
                worker.cancel()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed cancelling seek-proxy worker: %s", exc, exc_info=True
                )
        retire_thread(thread, worker, wait_ms=500)

    def schedule_sparse_keyframe_seek_proxy(self, video_filename: str) -> None:
        """Build a local seek-indexed proxy off-thread for sparse-keyframe CFR videos."""
        win = self._window
        loader = getattr(win, "video_loader", None)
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

        total_frames = int(getattr(win, "num_frames", 0) or 0)
        if not should_build_seek_proxy(
            keyframe_stats=stats,
            total_frames=total_frames,
        ):
            return

        token = f"{video_filename}|{time.time_ns()}"
        setattr(win, "_seek_proxy_token", token)
        setattr(win, "_seek_proxy_video_filename", str(video_filename))
        expected_width = getattr(loader, "_width", None)
        expected_height = getattr(loader, "_height", None)

        logger.info(
            "Building local seek-indexed proxy in background for '%s' "
            "(keyframes=%s, max_gop=%s) so mid-video slider seeking becomes instant.",
            Path(video_filename).name,
            stats.get("keyframe_count"),
            stats.get("max_gop"),
        )

        callbacks = getattr(win, "_seek_proxy_callbacks", None)
        if callbacks is None:
            cb_parent = win if isinstance(win, QtCore.QObject) else None
            callbacks = _SeekProxyBuildCallbacks(win, parent=cb_parent)
            setattr(win, "_seek_proxy_callbacks", callbacks)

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
        setattr(win, "_seek_proxy_worker", worker)
        setattr(win, "_seek_proxy_thread", thread)
        thread.start()

    def handle_seek_proxy_progress(
        self, cur_frame: int, total_frames: int, token: str
    ) -> None:
        win = self._window
        if str(token) != str(getattr(win, "_seek_proxy_token", "") or ""):
            return
        if bool(getattr(win, "_seek_status_message_active", False)):
            return
        if total_frames <= 0:
            return
        pct = max(0, min(99, int((cur_frame * 100) / total_frames)))
        status_bar_fn = getattr(win, "statusBar", None)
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

    def handle_seek_proxy_finished(self, result: object, token: str) -> None:
        win = self._window
        if str(token) != str(getattr(win, "_seek_proxy_token", "") or ""):
            return
        expected_video = str(getattr(win, "_seek_proxy_video_filename", "") or "")
        setattr(win, "_seek_proxy_worker", None)
        setattr(win, "_seek_proxy_thread", None)
        setattr(win, "_seek_proxy_token", "")
        setattr(win, "_seek_proxy_video_filename", "")
        if result is None or bool(getattr(result, "cancelled", False)):
            return
        proxy_path = getattr(result, "proxy_path", None)
        if not proxy_path:
            reason = getattr(result, "reason", None)
            if reason:
                logger.info("Background seek-proxy skipped: %s", reason)
            return

        active_video = str(getattr(win, "video_file", "") or "")
        if not active_video:
            return
        if expected_video and active_video != expected_video:
            return
        try:
            proxy_loader = videos.CV2Video(str(proxy_path))
        except Exception as exc:
            logger.debug("Failed opening built seek proxy %s: %s", proxy_path, exc)
            return

        expected_frames = int(getattr(win, "num_frames", 0) or 0)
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

        frame_loader = getattr(win, "frame_loader", None)
        old_loader = getattr(win, "video_loader", None)
        win.video_loader = proxy_loader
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
        status_bar_fn = getattr(win, "statusBar", None)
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
