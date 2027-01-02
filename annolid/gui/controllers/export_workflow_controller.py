"""Controller for asynchronous Quality Control LabelMe and Glitter2 NIX export workflows."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable

from qtpy import QtCore, QtWidgets

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.gui.widgets.glitter2_dialog import Glitter2Dialog
from annolid.utils.logger import logger

__all__ = [
    "ExportWorkflowController",
    "_Glitter2ExportBridge",
    "_Glitter2ExportWorker",
    "_QualityControlExportBridge",
    "_QualityControlExportWorker",
]


class _QualityControlExportWorker(QtCore.QObject):
    """Background worker exporting tracking CSV frames to LabelMe JSON without blocking UI."""

    progress = QtCore.Signal(int, str)
    finished = QtCore.Signal(int, bool, str)

    def __init__(
        self,
        *,
        video_file: str,
        tracking_results: str,
        output_dir: str,
        skip_frames: int = 30,
        keypoint_area_threshold: int = 265,
        key_frames: bool = False,
        swap_left_right: bool = False,
        score_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        self._video_file = str(video_file)
        self._tracking_results = str(tracking_results)
        self._output_dir = str(output_dir)
        self._skip_frames = max(1, int(skip_frames or 1))
        self._keypoint_area_threshold = int(keypoint_area_threshold)
        self._key_frames = bool(key_frames)
        self._swap_left_right = bool(swap_left_right)
        self._score_threshold = float(score_threshold)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        from annolid.postprocessing.quality_control import TracksResults

        exported_count = 0
        error_message = ""
        cancelled = False
        try:
            with TracksResults(self._video_file, self._tracking_results) as trs:
                for pct, msg in trs.to_labelme_json(
                    self._output_dir,
                    keypoint_area_threshold=self._keypoint_area_threshold,
                    key_frames=self._key_frames,
                    skip_frames=self._skip_frames,
                    swap_left_right_by_arena_half=self._swap_left_right,
                    score_threshold=self._score_threshold,
                    cancel_check=self._cancel_event.is_set,
                ):
                    msg_str = str(msg or "")
                    if msg_str.endswith(".json"):
                        exported_count += 1
                    elif msg_str == "Cancelled":
                        cancelled = True
                        break
                    self.progress.emit(int(round(float(pct))), msg_str)
                    if self._cancel_event.is_set():
                        trs.stop()
                        cancelled = True
                        break
        except Exception as exc:
            logger.exception("Quality Control LabelMe conversion failed")
            error_message = str(exc) or exc.__class__.__name__
        finally:
            self.finished.emit(
                exported_count,
                bool(cancelled or self._cancel_event.is_set()),
                error_message,
            )


class _QualityControlExportBridge(QtCore.QObject):
    """Main-thread QObject receiver ensuring Qt widgets are updated on the GUI thread."""

    def __init__(self, on_progress, on_finished, parent=None, owner=None) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._active = True
        if isinstance(owner, QtCore.QObject):
            try:
                owner.destroyed.connect(self.deactivate)
            except RuntimeError:
                self._active = False

    def deactivate(self) -> None:
        self._active = False
        self._on_progress = None
        self._on_finished = None

    @QtCore.Slot(int, str)
    def handle_progress(self, pct: int, label: str) -> None:
        if not self._active or not callable(self._on_progress):
            return
        self._on_progress(pct, label)

    @QtCore.Slot(int, bool, str)
    def handle_finished(
        self, exported_count: int, cancelled: bool, error_message: str
    ) -> None:
        if not self._active or not callable(self._on_finished):
            return
        self._on_finished(exported_count, cancelled, error_message)


class _Glitter2ExportWorker(QtCore.QObject):
    """Background worker executing Glitter2 NIX export without blocking the UI thread."""

    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(object, str)

    def __init__(self, export_kwargs: dict[str, object]) -> None:
        super().__init__()
        self._export_kwargs = dict(export_kwargs)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        from annolid.services.export import export_glitter2_nix

        result = None
        error_message = ""
        try:
            result = export_glitter2_nix(
                **self._export_kwargs,
                progress_callback=lambda done, total, msg: self.progress.emit(
                    int(done), int(total), str(msg)
                ),
                cancel_check=self._cancel_event.is_set,
            )
        except Exception as exc:
            logger.exception("Glitter2 NIX export failed")
            error_message = str(exc) or exc.__class__.__name__
        finally:
            self.finished.emit(result, error_message)


class _Glitter2ExportBridge(QtCore.QObject):
    """Main-thread QObject receiver ensuring Qt widgets are only touched on the UI thread."""

    def __init__(self, on_progress, on_finished, parent=None, owner=None) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._active = True
        if isinstance(owner, QtCore.QObject):
            try:
                owner.destroyed.connect(self.deactivate)
            except RuntimeError:
                self._active = False

    def deactivate(self) -> None:
        self._active = False
        self._on_progress = None
        self._on_finished = None

    @QtCore.Slot(int, int, str)
    def handle_progress(self, done: int, total: int, label: str) -> None:
        if not self._active or not callable(self._on_progress):
            return
        self._on_progress(done, total, label)

    @QtCore.Slot(object, str)
    def handle_finished(self, result: object, error_message: str) -> None:
        if not self._active or not callable(self._on_finished):
            return
        self._on_finished(result, error_message)


class ExportWorkflowController(WindowControllerBase):
    """Coordinate Quality Control LabelMe and Glitter2 NIX export workflows."""

    def quality_control(self, *, async_export: bool = True) -> bool:
        from annolid.gui.widgets.quality_control_dialog import QualityControlDialog
        from annolid.postprocessing.quality_control import TracksResults

        win = self._window
        existing_thread = getattr(win, "_qc_export_thread", None)
        if existing_thread is not None:
            try:
                if existing_thread.isRunning():
                    QtWidgets.QMessageBox.information(
                        self._parent_widget(),
                        "Quality Control Export",
                        "A Quality Control conversion is already in progress.",
                    )
                    return False
            except RuntimeError:
                win._qc_export_thread = None

        initial_video = None
        raw_video = str(getattr(win, "video_file", "") or "").strip()
        if raw_video and Path(raw_video).is_file():
            initial_video = raw_video
        suffix = str(
            getattr(win, "_pred_res_folder_suffix", "_pred_res") or "_pred_res"
        )

        try:
            qc_dialog = QualityControlDialog(
                parent=self._parent_widget(),
                initial_video_file=initial_video,
                default_output_suffix=suffix,
            )
        except TypeError:
            qc_dialog = QualityControlDialog()

        if not qc_dialog.exec_():
            return False

        video_file = str(getattr(qc_dialog, "video_file", "") or "").strip() or None
        tracking_results = (
            str(getattr(qc_dialog, "tracking_results", "") or "").strip() or None
        )
        skip_num_frames = max(1, int(getattr(qc_dialog, "skip_num_frames", 30) or 30))
        raw_score_threshold = getattr(qc_dialog, "score_threshold", 0.01)
        score_threshold = float(
            0.01 if raw_score_threshold is None else raw_score_threshold
        )
        raw_kp_area = getattr(qc_dialog, "keypoint_area_threshold", 265)
        keypoint_area_threshold = int(265 if raw_kp_area is None else raw_kp_area)
        key_frames = bool(getattr(qc_dialog, "key_frames", False))
        swap_left_right = bool(getattr(qc_dialog, "swap_left_right", False))
        explicit_out = str(getattr(qc_dialog, "output_dir", "") or "").strip() or None

        if video_file is None or tracking_results is None:
            QtWidgets.QMessageBox.about(
                self._parent_widget(),
                "No input video or tracking results",
                "Please select both a video file and tracking results first.",
            )
            return False

        out_dir = (
            Path(explicit_out).expanduser()
            if explicit_out
            else Path(f"{str(Path(video_file).with_suffix(''))}{suffix}")
        )
        out_dir.mkdir(exist_ok=True, parents=True)

        handle_qc_result = self._win_method(
            "_handle_qc_export_result", self.handle_qc_export_result
        )
        if not async_export:
            exported_count = 0
            try:
                with TracksResults(video_file, tracking_results) as trs:
                    for _pct, msg in trs.to_labelme_json(
                        str(out_dir),
                        keypoint_area_threshold=keypoint_area_threshold,
                        key_frames=key_frames,
                        skip_frames=skip_num_frames,
                        swap_left_right_by_arena_half=swap_left_right,
                        score_threshold=score_threshold,
                    ):
                        if str(msg or "").endswith(".json"):
                            exported_count += 1
            except Exception as exc:
                handle_qc_result(out_dir, 0, cancelled=False, error_message=str(exc))
                return False
            handle_qc_result(out_dir, exported_count, cancelled=False, error_message="")
            return exported_count > 0

        worker = _QualityControlExportWorker(
            video_file=video_file,
            tracking_results=tracking_results,
            output_dir=str(out_dir),
            skip_frames=skip_num_frames,
            keypoint_area_threshold=keypoint_area_threshold,
            key_frames=key_frames,
            swap_left_right=swap_left_right,
            score_threshold=score_threshold,
        )
        thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(thread)

        progress = QtWidgets.QProgressDialog(
            "Converting tracking results to LabelMe frames…",
            "Cancel",
            0,
            100,
            self._parent_widget(),
        )
        progress.setWindowTitle("Quality Control Export")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel, QtCore.Qt.DirectConnection)

        def _on_progress(pct: int, label: str) -> None:
            if getattr(win, "_qc_export_progress", None) is not progress:
                return
            try:
                progress.setValue(max(0, min(100, int(pct))))
                if label:
                    progress.setLabelText(f"Exporting for QC: {label}")
            except RuntimeError as exc:
                logger.debug("QC export progress dialog deleted: %s", exc)

        def _on_finished(
            exported_count: int, cancelled: bool, error_message: str
        ) -> None:
            if getattr(win, "_qc_export_progress", None) is progress:
                win._qc_export_progress = None
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "QC export progress canceled signal already disconnected",
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError as exc:
                logger.debug("QC export progress dialog already deleted: %s", exc)

            if getattr(win, "_qc_export_thread", None) is thread:
                win._qc_export_thread = None
            if getattr(win, "_qc_export_worker", None) is worker:
                win._qc_export_worker = None
            if getattr(win, "_qc_export_bridge", None) is bridge:
                win._qc_export_bridge = None
            retire_thread(
                thread, worker, bridge=bridge, wait_ms=2000, delete_later=True
            )

            handle_qc_result(
                out_dir,
                exported_count,
                cancelled=cancelled,
                error_message=error_message,
            )

        bridge = _QualityControlExportBridge(
            _on_progress, _on_finished, owner=self._parent_qobject()
        )
        anchor_thread(thread, worker, bridge)
        worker.progress.connect(bridge.handle_progress, QtCore.Qt.QueuedConnection)
        worker.finished.connect(bridge.handle_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)

        win._qc_export_worker = worker
        win._qc_export_thread = thread
        win._qc_export_bridge = bridge
        win._qc_export_progress = progress
        progress.show()
        thread.start()
        return True

    def handle_qc_export_result(
        self,
        out_dir: Path,
        exported_count: int,
        *,
        cancelled: bool = False,
        error_message: str = "",
    ) -> None:
        win = self._window
        if cancelled:
            self._show_status("Quality Control export cancelled.", 4000)
            return
        if error_message:
            self._show_status("Quality Control export failed.", 4000)
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                "Quality Control Export Failed",
                f"Failed to convert tracking results to LabelMe:\n{error_message}",
            )
            return
        if exported_count <= 0:
            self._show_status("Quality Control export produced 0 frames.", 4000)
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                "Quality Control Export",
                "No frames matched the selected sampling interval and confidence threshold.",
            )
            return
        self._show_status(f"Exported {exported_count} frame(s) to {out_dir}.", 5000)
        import_dir = getattr(win, "importDirImages", None)
        if callable(import_dir):
            import_dir(str(out_dir))

    def glitter2(
        self,
        *,
        async_export: bool = True,
        glitter2_dialog_cls: Callable[..., Any] | None = None,
    ) -> bool:
        """Overlay predicted masks/bboxes on video and convert to Glitter2 NIX CSV."""
        win = self._window
        existing_thread = getattr(win, "_glitter2_export_thread", None)
        if existing_thread is not None:
            try:
                if existing_thread.isRunning():
                    QtWidgets.QMessageBox.information(
                        self._parent_widget(),
                        "Glitter2 Export",
                        "A Glitter2 export is already in progress.",
                    )
                    return False
            except RuntimeError:
                win._glitter2_export_thread = None

        initial_video = None
        raw_video = str(getattr(win, "video_file", "") or "").strip()
        if raw_video and Path(raw_video).is_file():
            initial_video = raw_video

        dialog_cls = glitter2_dialog_cls or Glitter2Dialog
        try:
            g_dialog = dialog_cls(
                parent=self._parent_widget(),
                initial_video_file=initial_video,
            )
        except TypeError:
            g_dialog = dialog_cls()

        if not g_dialog.exec_():
            return False

        video_file = str(getattr(g_dialog, "video_file", "") or "").strip() or None
        tracking_results = (
            str(getattr(g_dialog, "tracking_results", "") or "").strip() or None
        )
        out_nix_csv_file = (
            str(getattr(g_dialog, "out_nix_csv_file", "") or "").strip() or None
        )
        zone_info_json = (
            str(getattr(g_dialog, "zone_info_json", "") or "").strip() or None
        )
        score_threshold = getattr(g_dialog, "score_threshold", None)
        motion_threshold = getattr(g_dialog, "motion_threshold", None)
        pretrained_model = (
            str(getattr(g_dialog, "pretrained_model", "") or "").strip() or None
        )
        subject_names = getattr(g_dialog, "subject_names", None)
        behavior_names = getattr(g_dialog, "behaviors", None)
        overlay_mask = bool(getattr(g_dialog, "overlay_mask", True))
        write_video = bool(getattr(g_dialog, "write_video", True))
        swap_left_right = bool(getattr(g_dialog, "swap_left_right", True))

        if video_file is None or tracking_results is None:
            QtWidgets.QMessageBox.about(
                self._parent_widget(),
                "No input video or tracking results",
                "Please select both a video file and tracking results first.",
            )
            return False

        from annolid.services.export import (
            default_glitter2_nix_csv_path,
            export_glitter2_nix,
        )

        if out_nix_csv_file is None:
            out_nix_csv_file = str(default_glitter2_nix_csv_path(tracking_results))

        export_kwargs: dict[str, object] = {
            "video_file": video_file,
            "tracking_results": tracking_results,
            "out_nix_csv_file": out_nix_csv_file,
            "zone_info": zone_info_json,
            "overlay_mask": overlay_mask,
            "score_threshold": score_threshold,
            "motion_threshold": motion_threshold,
            "pretrained_model": pretrained_model,
            "subject_names": subject_names,
            "behavior_names": behavior_names,
            "write_video": write_video,
            "show_window": False,
            "swap_left_right": swap_left_right,
        }

        handle_glitter_result = self._win_method(
            "_handle_glitter2_export_result", self.handle_glitter2_export_result
        )
        if not async_export:
            try:
                result = export_glitter2_nix(**export_kwargs)
            except Exception as exc:
                logger.exception("Glitter2 NIX export failed")
                QtWidgets.QMessageBox.critical(
                    self._parent_widget(),
                    "Glitter2 Export Failed",
                    f"Glitter2 export failed:\n{exc}",
                )
                return False
            handle_glitter_result(result, error_message="")
            return not bool(getattr(result, "cancelled", False))

        worker = _Glitter2ExportWorker(export_kwargs)
        thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(thread)

        progress = QtWidgets.QProgressDialog(
            "Preparing Glitter2 NIX export…",
            "Cancel",
            0,
            0,
            self._parent_widget(),
        )
        progress.setWindowTitle("Glitter2 Export")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel, QtCore.Qt.DirectConnection)

        def _on_progress(done: int, total: int, label: str) -> None:
            if getattr(win, "_glitter2_export_progress", None) is not progress:
                return
            try:
                if total > 0:
                    if progress.maximum() != total:
                        progress.setRange(0, total)
                    progress.setValue(min(done, total))
                if label:
                    progress.setLabelText(label)
            except RuntimeError as exc:
                logger.debug("Glitter2 export progress dialog deleted: %s", exc)

        def _on_finished(result: object, error_message: str) -> None:
            cancelled = worker.is_cancelled() or bool(
                getattr(result, "cancelled", False)
            )
            if getattr(win, "_glitter2_export_progress", None) is progress:
                win._glitter2_export_progress = None
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Glitter2 export progress canceled signal already disconnected",
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError as exc:
                logger.debug("Glitter2 export progress dialog already deleted: %s", exc)

            if getattr(win, "_glitter2_export_thread", None) is thread:
                win._glitter2_export_thread = None
            if getattr(win, "_glitter2_export_worker", None) is worker:
                win._glitter2_export_worker = None
            if getattr(win, "_glitter2_export_bridge", None) is bridge:
                win._glitter2_export_bridge = None
            retire_thread(
                thread, worker, bridge=bridge, wait_ms=2000, delete_later=True
            )

            handle_glitter_result(
                result,
                error_message=error_message,
                cancelled=cancelled,
            )

        bridge = _Glitter2ExportBridge(
            _on_progress, _on_finished, owner=self._parent_qobject()
        )
        anchor_thread(thread, worker, bridge)
        worker.progress.connect(bridge.handle_progress, QtCore.Qt.QueuedConnection)
        worker.finished.connect(bridge.handle_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)

        win._glitter2_export_worker = worker
        win._glitter2_export_thread = thread
        win._glitter2_export_bridge = bridge
        win._glitter2_export_progress = progress
        progress.show()
        thread.start()
        return True

    def handle_glitter2_export_result(
        self,
        result: object,
        *,
        error_message: str = "",
        cancelled: bool = False,
    ) -> None:
        if cancelled or bool(getattr(result, "cancelled", False)):
            self._show_status("Glitter2 export cancelled.", 4000)
            return

        if error_message:
            self._show_status("Glitter2 export failed.", 4000)
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                "Glitter2 Export Failed",
                f"Glitter2 export failed:\n{error_message}",
            )
            return

        lines = ["Glitter2 export finished."]
        nix_csv = getattr(result, "nix_csv_path", None)
        tracked_video = getattr(result, "tracked_video_path", None)
        motion_csv = getattr(result, "motion_csv_path", None)
        frames_processed = getattr(result, "frames_processed", None)
        warnings = list(getattr(result, "warnings", None) or ())

        if nix_csv is not None:
            lines.append(f"NIX CSV: {nix_csv}")
        if tracked_video is not None:
            lines.append(f"Tracked video: {tracked_video}")
        if motion_csv is not None:
            lines.append(f"Motion CSV: {motion_csv}")
        if frames_processed is not None:
            lines.append(f"Frames processed: {frames_processed}")
        if warnings:
            lines.append("")
            lines.append("Warnings:")
            for warning in warnings:
                lines.append(f"- {warning}")

        self._show_status("Glitter2 export completed.", 4000)
        QtWidgets.QMessageBox.information(
            self._parent_widget(),
            "Glitter2 Export Finished",
            "\n".join(lines),
        )

    def cleanup(self, *, wait_ms: int = 2000) -> None:
        """Cancel and retire any active Quality Control or Glitter2 export workers."""
        win = self._window
        for prefix in ("_qc_export", "_glitter2_export"):
            worker = getattr(win, f"{prefix}_worker", None)
            thread = getattr(win, f"{prefix}_thread", None)
            bridge = getattr(win, f"{prefix}_bridge", None)
            progress = getattr(win, f"{prefix}_progress", None)

            setattr(win, f"{prefix}_worker", None)
            setattr(win, f"{prefix}_thread", None)
            setattr(win, f"{prefix}_bridge", None)
            setattr(win, f"{prefix}_progress", None)

            if bridge is not None and callable(getattr(bridge, "deactivate", None)):
                try:
                    bridge.deactivate()
                except Exception:
                    logger.debug(
                        "Failed deactivating %s bridge during cleanup",
                        prefix,
                        exc_info=True,
                    )
            if worker is not None and callable(getattr(worker, "cancel", None)):
                try:
                    worker.cancel()
                except Exception:
                    logger.debug(
                        "Failed cancelling %s worker during cleanup",
                        prefix,
                        exc_info=True,
                    )
            if progress is not None:
                try:
                    progress.canceled.disconnect()
                except (RuntimeError, TypeError, AttributeError):
                    logger.debug(
                        "Progress canceled signal already disconnected for %s",
                        prefix,
                        exc_info=True,
                    )
                try:
                    progress.close()
                    progress.deleteLater()
                except RuntimeError as exc:
                    logger.debug(
                        "Progress dialog already deleted for %s: %s", prefix, exc
                    )
            if thread is not None:
                retire_thread(
                    thread,
                    worker,
                    bridge=bridge,
                    wait_ms=wait_ms,
                    delete_later=True,
                )
