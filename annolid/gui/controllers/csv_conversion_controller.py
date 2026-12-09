"""Controller managing background LabelMe-to-CSV tracking conversion workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy import QtCore, QtWidgets

from annolid.annotation import labelme2csv
from annolid.gui.workers import FlexibleWorker
from annolid.utils.logger import logger


class CsvConversionController:
    """Coordinate queued background CSV export jobs and worker teardown."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _parent_qobject(self) -> QtCore.QObject | None:
        return self._window if isinstance(self._window, QtCore.QObject) else None

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _show_status_message(self, message: str, timeout_ms: int = 3000) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            bar = status_bar_fn()
            if bar is not None:
                bar.showMessage(message, timeout_ms)
        except (RuntimeError, AttributeError, TypeError):
            logger.debug("Failed showing CSV status bar message", exc_info=True)

    def convert_json_to_tracked_csv(
        self,
        *,
        include_tracked_output: bool = True,
        force_rewrite_tracking_csv: bool = False,
    ) -> None:
        out_folder = getattr(self._window, "video_results_folder", None)
        if not out_folder or not Path(out_folder).exists():
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                "No Predictions Found",
                "Help Annolid achieve precise predictions by labeling a frame. Your input is valuable!",
            )
            return

        out_path = Path(out_folder)
        csv_output_path = out_path.parent / f"{out_path.name}_tracking.csv"

        csv_thread = getattr(self._window, "csv_thread", None)
        if csv_thread and csv_thread.isRunning():
            job = (
                out_path,
                csv_output_path,
                bool(include_tracked_output),
                bool(force_rewrite_tracking_csv),
            )
            queue = getattr(self._window, "_csv_conversion_queue", None)
            if queue is not None and job not in queue:
                queue.append(job)
                self._show_status_message("Queued tracking CSV conversion...", 3000)
            return

        self.start_csv_conversion(
            out_path,
            csv_output_path,
            include_tracked_output=bool(include_tracked_output),
            force_rewrite_tracking_csv=bool(force_rewrite_tracking_csv),
        )

    def start_csv_conversion(
        self,
        out_folder: Path,
        csv_output_path: Path,
        *,
        include_tracked_output: bool = True,
        force_rewrite_tracking_csv: bool = False,
    ) -> None:
        """Kick off a background CSV conversion job for the given folder."""
        init_progress = getattr(self._window, "_initialize_progress_bar", None)
        if callable(init_progress):
            init_progress(owner="csv_conversion")
        self._window._last_tracking_csv_path = str(csv_output_path)
        self._show_status_message(
            f"Generating tracking CSV: {csv_output_path.name}", 3000
        )

        try:
            from annolid.gui.qt_threads import attach_worker_to_thread

            tracked_csv_path = out_folder.parent / f"{out_folder.name}_tracked.csv"
            worker = FlexibleWorker(
                task_function=labelme2csv.convert_json_to_csv,
                json_folder=str(out_folder),
                csv_file=str(csv_output_path),
                tracked_csv_file=(
                    str(tracked_csv_path) if include_tracked_output else None
                ),
                fps=getattr(self._window, "fps", 30.0),
                force_rewrite_tracking_csv=bool(force_rewrite_tracking_csv),
                progress_callback=getattr(
                    self._window, "_csv_worker_progress_proxy", None
                ),
            )
            thread, bridge = attach_worker_to_thread(
                worker, owner=self._parent_qobject()
            )
            self._window.csv_worker = worker
            self._window.csv_thread = thread
            self._window._csv_bridge = bridge

            self.connect_worker_signals()

            thread.start()

            def _emit_start(expected_worker: Any = worker) -> None:
                if getattr(self._window, "csv_worker", None) is expected_worker:
                    try:
                        expected_worker.start_signal.emit()
                    except RuntimeError:
                        logger.debug(
                            "CSV worker deleted before start signal fired",
                            exc_info=True,
                        )

            from annolid.gui.qt_threads import safe_single_shot

            safe_single_shot(self._window, 0, _emit_start)
        except Exception as exc:
            from annolid.gui.qt_threads import retire_thread

            QtWidgets.QMessageBox.critical(
                self._parent_widget(), "Error", f"An unexpected error occurred: {exc}"
            )
            self._hide_progress_bar_safely(
                "Failed to hide progress bar after CSV conversion start error"
            )
            started_thread = getattr(self._window, "csv_thread", None)
            started_worker = getattr(self._window, "csv_worker", None)
            started_bridge = getattr(self._window, "_csv_bridge", None)
            self._window.csv_worker = None
            self._window.csv_thread = None
            self._window._csv_bridge = None
            if isinstance(started_thread, QtCore.QThread):
                retire_thread(
                    started_thread,
                    started_worker,
                    bridge=started_bridge,
                    wait_ms=2000,
                )
            self._window._last_tracking_csv_path = None
            self._drain_next_queued_job()

    def _hide_progress_bar_safely(self, context_msg: str) -> None:
        try:
            if hasattr(self._window, "_hide_progress_bar"):
                self._window._hide_progress_bar()
        except (RuntimeError, AttributeError, TypeError):
            logger.debug(context_msg, exc_info=True)

    def _drain_next_queued_job(self) -> None:
        queue = getattr(self._window, "_csv_conversion_queue", None)
        if queue:
            next_out, next_csv, next_include_tracked, next_force_rewrite = queue.pop(0)
            self.start_csv_conversion(
                next_out,
                next_csv,
                include_tracked_output=next_include_tracked,
                force_rewrite_tracking_csv=next_force_rewrite,
            )

    def on_csv_conversion_finished(self, result: Any = None) -> None:
        """Handle cleanup and user feedback after CSV conversion completes."""
        self._hide_progress_bar_safely(
            "Failed to hide progress bar when CSV conversion finished"
        )
        self._window._progress_bar_owner = None

        if result == "Stopped":
            self.cleanup_csv_worker()
            return

        if isinstance(result, str) and result.startswith("No annotation"):
            QtWidgets.QMessageBox.information(
                self._parent_widget(), "Tracking CSV", result
            )
            self._window._last_tracking_csv_path = None
            self.cleanup_csv_worker()
            return

        if isinstance(result, Exception):
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                "Tracking CSV Error",
                f"Failed to generate tracking CSV:\n{result}",
            )
            self.cleanup_csv_worker()
            return

        csv_path = getattr(self._window, "_last_tracking_csv_path", None)
        if csv_path:
            path_obj = Path(csv_path)
            if path_obj.exists():
                QtWidgets.QMessageBox.information(
                    self._parent_widget(),
                    "Tracking Complete",
                    f"Review the file at:\n{csv_path}",
                )
            else:
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    "Tracking CSV Missing",
                    f"Expected tracking file was not found:\n{csv_path}\n"
                    "Please try saving again.",
                )
            self._window._last_tracking_csv_path = None
        self.cleanup_csv_worker()

    def connect_worker_signals(self) -> None:
        """Connect worker signals to their respective slots safely."""
        worker = getattr(self._window, "csv_worker", None)
        thread = getattr(self._window, "csv_thread", None)
        if worker is None or thread is None:
            return

        worker.start_signal.connect(worker.run)

        on_finished = self._win_method(
            "_on_csv_conversion_finished", self.on_csv_conversion_finished
        )
        on_cleanup = self._win_method("_cleanup_csv_worker", self.cleanup_csv_worker)
        update_progress = getattr(self._window, "_update_progress_bar", None)

        if isinstance(thread, QtCore.QThread):
            from annolid.gui.qt_threads import GuiThreadBridge, anchor_thread

            bridge = getattr(self._window, "_csv_bridge", None)
            if not isinstance(bridge, GuiThreadBridge):
                bridge = GuiThreadBridge(owner=self._parent_qobject())
                self._window._csv_bridge = bridge
            anchor_thread(thread, worker, bridge)
            bridge.connect(worker.finished_signal, on_finished, arity=1)
            if callable(update_progress):
                bridge.connect(worker.progress_signal, update_progress, arity=1)
            bridge.set_finished_callback(on_cleanup)
            worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
        else:
            worker.finished_signal.connect(on_finished)
            worker.finished_signal.connect(thread.quit)
            thread.finished.connect(on_cleanup)
            thread.finished.connect(thread.deleteLater)
            if callable(update_progress):
                worker.progress_signal.connect(update_progress)

        seekbar = getattr(self._window, "seekbar", None)
        if seekbar is not None:
            seekbar.removeMarksByType("predicted")
            seekbar.removeMarksByType("predicted_existing")

    def cleanup_csv_worker(self) -> None:
        """Clear references once the CSV conversion thread has fully finished."""
        try:
            csv_thread = getattr(self._window, "csv_thread", None)
            if csv_thread and isinstance(csv_thread, QtCore.QThread):
                if csv_thread.isRunning():
                    return
        except (RuntimeError, AttributeError, TypeError):
            logger.debug(
                "CSV conversion thread already deleted during cleanup check",
                exc_info=True,
            )
        self._window.csv_thread = None
        self._window.csv_worker = None
        self._window._csv_bridge = None
        self._drain_next_queued_job()

    def stop_csv_worker(self) -> None:
        """Request a graceful stop of any active CSV conversion."""
        queue = getattr(self._window, "_csv_conversion_queue", None)
        if queue:
            queue.clear()

        worker = getattr(self._window, "csv_worker", None)
        if worker is not None:
            try:
                worker.request_stop()
            except RuntimeError:
                logger.debug("CSV worker already deleted.", exc_info=True)

        thread = getattr(self._window, "csv_thread", None)
        bridge = getattr(self._window, "_csv_bridge", None)
        if isinstance(thread, QtCore.QThread):
            from annolid.gui.qt_threads import retire_thread

            self._window.csv_thread = None
            self._window.csv_worker = None
            self._window._csv_bridge = None
            retire_thread(
                thread,
                worker,
                bridge=bridge,
                wait_ms=2000,
                delete_later=True,
            )
            self._drain_next_queued_job()
            return
        if thread is not None:
            try:
                thread.quit()
                thread.wait(2000)
            except RuntimeError:
                logger.debug("CSV thread already cleaned up.", exc_info=True)

        self.cleanup_csv_worker()


__all__ = ["CsvConversionController"]
