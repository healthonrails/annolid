"""Lean GUI dialog for mask-free pixel freezing, noise-floor calibration, and classic bgsub tracking.

Pure Qt (qtpy/PySide6) + service-layer calls with zero eager ``pandas``,
``matplotlib``, or PyTorch imports so it works cleanly in ``annolid[gui]`` and
frozen desktop bundles. Background work uses ``annolid.gui.qt_threads`` for
unparented QThread management, GUI-thread signal routing, and safe teardown.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Callable, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import (
    GuiThreadBridge,
    attach_worker_to_thread,
    retire_thread,
)

__all__ = ["ClassicAnalysisDialog"]


class _ClassicTaskWorker(QtCore.QObject):
    finished = QtCore.Signal(str, object)
    failed = QtCore.Signal(str, str)
    done = QtCore.Signal()

    def __init__(self, task_name: str, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._task_name = task_name
        self._fn = fn

    @QtCore.Slot()
    def run(self) -> None:
        try:
            res = self._fn()
        except Exception as exc:
            self.failed.emit(self._task_name, str(exc))
        else:
            self.finished.emit(self._task_name, res)
        finally:
            self.done.emit()


def _bgr_to_qpixmap(
    bgr_img: Any, *, max_w: int = 640, max_h: int = 340
) -> QtGui.QPixmap:
    import cv2

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    qimg = QtGui.QImage(
        rgb.data, w, h, int(rgb.strides[0]), QtGui.QImage.Format_RGB888
    ).copy()
    pix = QtGui.QPixmap.fromImage(qimg)
    if pix.width() > max_w or pix.height() > max_h:
        pix = pix.scaled(
            max_w,
            max_h,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
    return pix


class ClassicAnalysisDialog(QtWidgets.QDialog):
    """Training-free CPU toolkit: Pixel-Change Freezing, Noise Calibration, and Classic BgSub Tracking."""

    jumpToFrameRequested = QtCore.Signal(int)

    def __init__(
        self,
        *,
        initial_video: Optional[str | Path] = None,
        initial_zone_file: Optional[str | Path] = None,
        initial_px_per_cm: Optional[float] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Classic Pixel Freezing & Training-Free BgSub Tracker (CPU)"
        )
        self.resize(900, 680)
        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[_ClassicTaskWorker] = None
        self._bridge: Optional[GuiThreadBridge] = None
        self._cancel_event = threading.Event()
        self._shutting_down = False
        self._last_freezing_result: Any = None
        self._last_tracking_result: Any = None
        self._build_ui()

        if initial_video:
            self.video_edit.setText(str(Path(initial_video).expanduser()))
        if initial_zone_file:
            self.zone_edit.setText(str(Path(initial_zone_file).expanduser()))
        if initial_px_per_cm is not None and float(initial_px_per_cm) > 0.0:
            self.px_per_cm_spin.setValue(float(initial_px_per_cm))

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Shared input header
        io_group = QtWidgets.QGroupBox("Video & Context", self)
        io_grid = QtWidgets.QGridLayout(io_group)

        self.video_edit = QtWidgets.QLineEdit(self)
        self.video_edit.setPlaceholderText(
            "Path to video file (.mp4/.avi/.mov/.wmv) or folder for batch"
        )
        browse_vid_btn = QtWidgets.QPushButton("Video…", self)
        browse_vid_btn.clicked.connect(self._browse_video)

        self.zone_edit = QtWidgets.QLineEdit(self)
        self.zone_edit.setPlaceholderText(
            "Optional *_zones.json (positive ROIs and/or exclusion_mask polygons)"
        )
        browse_zone_btn = QtWidgets.QPushButton("Zones JSON…", self)
        browse_zone_btn.clicked.connect(self._browse_zone_file)

        self.epochs_edit = QtWidgets.QLineEdit(self)
        self.epochs_edit.setPlaceholderText(
            "Optional named epochs (e.g. Baseline=0:180,CS1=180:210,ITI1=210:270 or JSON/CSV path)"
        )

        self.output_dir_edit = QtWidgets.QLineEdit(self)
        self.output_dir_edit.setPlaceholderText(
            "Optional output folder for CSVs, SVGs, heatmaps, and QA clips"
        )
        browse_out_btn = QtWidgets.QPushButton("Output…", self)
        browse_out_btn.clicked.connect(self._browse_output_dir)

        io_grid.addWidget(QtWidgets.QLabel("Video / Folder:"), 0, 0)
        io_grid.addWidget(self.video_edit, 0, 1)
        io_grid.addWidget(browse_vid_btn, 0, 2)
        io_grid.addWidget(QtWidgets.QLabel("Zones / Exclusion:"), 1, 0)
        io_grid.addWidget(self.zone_edit, 1, 1)
        io_grid.addWidget(browse_zone_btn, 1, 2)
        io_grid.addWidget(QtWidgets.QLabel("Named Epochs:"), 2, 0)
        io_grid.addWidget(self.epochs_edit, 2, 1, 1, 2)
        io_grid.addWidget(QtWidgets.QLabel("Output Folder:"), 3, 0)
        io_grid.addWidget(self.output_dir_edit, 3, 1)
        io_grid.addWidget(browse_out_btn, 3, 2)
        root.addWidget(io_group)

        # Two cohesive tabs
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(
            self._build_freezing_tab(), "1. Pixel-Change Freezing & Calibration"
        )
        self.tabs.addTab(self._build_bgsub_tab(), "2. Classic BgSub Tracker (CPU)")
        root.addWidget(self.tabs, 1)

        # Status bar
        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel(
            "Ready. Double-click any freezing bout row to jump to its start frame.",
            self,
        )
        self.status_label.setWordWrap(True)
        self.cancel_task_btn = QtWidgets.QPushButton("Cancel Task", self)
        self.cancel_task_btn.setEnabled(False)
        self.cancel_task_btn.clicked.connect(self._request_cancel)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.cancel_task_btn)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_freezing_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        # Noise-floor calibration strip
        cal_row = QtWidgets.QHBoxLayout()
        self.cal_video_edit = QtWidgets.QLineEdit(page)
        self.cal_video_edit.setPlaceholderText(
            "Optional empty-chamber calibration clip (leave blank to calibrate on first frames of main video)"
        )
        cal_browse_btn = QtWidgets.QPushButton("Calibration Clip…", page)
        cal_browse_btn.clicked.connect(self._browse_cal_video)
        self.cal_run_btn = QtWidgets.QPushButton("Calibrate Noise Floor", page)
        self.cal_run_btn.clicked.connect(self._run_noise_calibration)
        cal_row.addWidget(QtWidgets.QLabel("Empty Chamber:"))
        cal_row.addWidget(self.cal_video_edit, 1)
        cal_row.addWidget(cal_browse_btn)
        cal_row.addWidget(self.cal_run_btn)
        lay.addLayout(cal_row)

        # Freezing parameters row
        param_row = QtWidgets.QHBoxLayout()
        self.motion_cutoff_spin = QtWidgets.QDoubleSpinBox(page)
        self.motion_cutoff_spin.setRange(0.1, 255.0)
        self.motion_cutoff_spin.setDecimals(2)
        self.motion_cutoff_spin.setValue(10.0)

        self.freeze_thresh_spin = QtWidgets.QDoubleSpinBox(page)
        self.freeze_thresh_spin.setRange(0.0, 1_000_000.0)
        self.freeze_thresh_spin.setDecimals(3)
        self.freeze_thresh_spin.setValue(200.0)

        self.thresh_mode_combo = QtWidgets.QComboBox(page)
        self.thresh_mode_combo.addItems(["pixels", "fraction"])

        self.min_dur_spin = QtWidgets.QDoubleSpinBox(page)
        self.min_dur_spin.setRange(0.05, 60.0)
        self.min_dur_spin.setDecimals(2)
        self.min_dur_spin.setValue(1.0)

        self.fz_scale_spin = QtWidgets.QDoubleSpinBox(page)
        self.fz_scale_spin.setRange(0.1, 1.0)
        self.fz_scale_spin.setSingleStep(0.1)
        self.fz_scale_spin.setValue(1.0)

        self.fz_qa_video_chk = QtWidgets.QCheckBox("Export QA video", page)

        self.run_freezing_btn = QtWidgets.QPushButton("Run Pixel Freezing", page)
        self.run_freezing_btn.clicked.connect(self._run_pixel_freezing)

        param_row.addWidget(QtWidgets.QLabel("Pixel Cutoff:"))
        param_row.addWidget(self.motion_cutoff_spin)
        param_row.addWidget(QtWidgets.QLabel("Freeze Thresh:"))
        param_row.addWidget(self.freeze_thresh_spin)
        param_row.addWidget(self.thresh_mode_combo)
        param_row.addWidget(QtWidgets.QLabel("Min Dur (s):"))
        param_row.addWidget(self.min_dur_spin)
        param_row.addWidget(QtWidgets.QLabel("Scale:"))
        param_row.addWidget(self.fz_scale_spin)
        param_row.addWidget(self.fz_qa_video_chk)
        param_row.addWidget(self.run_freezing_btn)
        lay.addLayout(param_row)

        self.fz_summary_label = QtWidgets.QLabel("No pixel-freezing run yet.", page)
        self.fz_summary_label.setWordWrap(True)
        lay.addWidget(self.fz_summary_label)

        self.fz_bouts_table = QtWidgets.QTableWidget(0, 7, page)
        self.fz_bouts_table.setHorizontalHeaderLabels(
            [
                "Bout",
                "Start Frame",
                "End Frame",
                "Start (s)",
                "End (s)",
                "Duration (s)",
                "Mean Motion",
            ]
        )
        self.fz_bouts_table.verticalHeader().setVisible(False)
        self.fz_bouts_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.fz_bouts_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.fz_bouts_table.horizontalHeader().setStretchLastSection(True)
        self.fz_bouts_table.cellDoubleClicked.connect(self._on_bout_double_clicked)
        lay.addWidget(self.fz_bouts_table, 1)
        return page

    def _build_bgsub_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget(self)
        lay = QtWidgets.QVBoxLayout(page)

        row1 = QtWidgets.QHBoxLayout()
        self.polarity_combo = QtWidgets.QComboBox(page)
        self.polarity_combo.addItems(["abs", "dark", "light"])

        self.pct_spin = QtWidgets.QDoubleSpinBox(page)
        self.pct_spin.setRange(50.0, 99.99)
        self.pct_spin.setDecimals(2)
        self.pct_spin.setValue(99.5)

        self.min_diff_spin = QtWidgets.QDoubleSpinBox(page)
        self.min_diff_spin.setRange(0.0, 255.0)
        self.min_diff_spin.setValue(5.0)

        self.bg_scale_spin = QtWidgets.QDoubleSpinBox(page)
        self.bg_scale_spin.setRange(0.1, 1.0)
        self.bg_scale_spin.setSingleStep(0.1)
        self.bg_scale_spin.setValue(1.0)

        self.px_per_cm_spin = QtWidgets.QDoubleSpinBox(page)
        self.px_per_cm_spin.setRange(0.0, 10000.0)
        self.px_per_cm_spin.setDecimals(2)
        self.px_per_cm_spin.setSpecialValueText("px only")
        self.px_per_cm_spin.setValue(0.0)

        row1.addWidget(QtWidgets.QLabel("Polarity:"))
        row1.addWidget(self.polarity_combo)
        row1.addWidget(QtWidgets.QLabel("Percentile:"))
        row1.addWidget(self.pct_spin)
        row1.addWidget(QtWidgets.QLabel("Min Diff:"))
        row1.addWidget(self.min_diff_spin)
        row1.addWidget(QtWidgets.QLabel("Scale:"))
        row1.addWidget(self.bg_scale_spin)
        row1.addWidget(QtWidgets.QLabel("px/cm:"))
        row1.addWidget(self.px_per_cm_spin)
        lay.addLayout(row1)

        row2 = QtWidgets.QHBoxLayout()
        self.remove_wire_chk = QtWidgets.QCheckBox("Remove Wire/Tether", page)
        self.wire_krn_spin = QtWidgets.QSpinBox(page)
        self.wire_krn_spin.setRange(3, 51)
        self.wire_krn_spin.setSingleStep(2)
        self.wire_krn_spin.setValue(5)

        self.use_window_chk = QtWidgets.QCheckBox("Soft Prior Window", page)
        self.use_window_chk.setChecked(True)
        self.win_size_spin = QtWidgets.QSpinBox(page)
        self.win_size_spin.setRange(16, 1000)
        self.win_size_spin.setValue(100)
        self.win_weight_spin = QtWidgets.QDoubleSpinBox(page)
        self.win_weight_spin.setRange(0.0, 1.0)
        self.win_weight_spin.setSingleStep(0.05)
        self.win_weight_spin.setValue(0.9)

        self.preview_bgsub_btn = QtWidgets.QPushButton("Preview Frames", page)
        self.preview_bgsub_btn.clicked.connect(self._run_bgsub_preview)
        self.run_bgsub_btn = QtWidgets.QPushButton("Track Video / Folder", page)
        self.run_bgsub_btn.clicked.connect(self._run_bgsub_tracking)

        row2.addWidget(self.remove_wire_chk)
        row2.addWidget(QtWidgets.QLabel("Kernel:"))
        row2.addWidget(self.wire_krn_spin)
        row2.addWidget(self.use_window_chk)
        row2.addWidget(QtWidgets.QLabel("Size:"))
        row2.addWidget(self.win_size_spin)
        row2.addWidget(QtWidgets.QLabel("Weight:"))
        row2.addWidget(self.win_weight_spin)
        row2.addStretch(1)
        row2.addWidget(self.preview_bgsub_btn)
        row2.addWidget(self.run_bgsub_btn)
        lay.addLayout(row2)

        self.bg_summary_label = QtWidgets.QLabel("No classic tracking run yet.", page)
        self.bg_summary_label.setWordWrap(True)
        lay.addWidget(self.bg_summary_label)

        self.bg_preview_label = QtWidgets.QLabel(
            "Click 'Preview Frames' to inspect random-frame detection before tracking.",
            page,
        )
        self.bg_preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.bg_preview_label.setMinimumHeight(260)
        lay.addWidget(self.bg_preview_label, 1)
        return page

    # ------------------------------------------------------------------
    # Browsers & Lifecycle Helpers
    # ------------------------------------------------------------------
    def _browse_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.mpg *.mpeg);;All Files (*)",
        )
        if path:
            self.video_edit.setText(path)

    def _browse_cal_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Empty-Chamber Calibration Video",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.mpg *.mpeg);;All Files (*)",
        )
        if path:
            self.cal_video_edit.setText(path)

    def _browse_zone_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Zone JSON", "", "JSON Files (*.json)"
        )
        if path:
            self.zone_edit.setText(path)

    def _browse_output_dir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Directory"
        )
        if folder:
            self.output_dir_edit.setText(folder)

    def _on_bout_double_clicked(self, row: int, _col: int) -> None:
        item = self.fz_bouts_table.item(row, 1)
        if item is not None:
            try:
                self.jumpToFrameRequested.emit(int(item.text()))
            except ValueError:
                pass

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        for btn in (
            self.cal_run_btn,
            self.run_freezing_btn,
            self.preview_bgsub_btn,
            self.run_bgsub_btn,
        ):
            btn.setEnabled(not busy)
        self.cancel_task_btn.setEnabled(busy)
        if msg:
            self.status_label.setText(msg)

    def _request_cancel(self) -> None:
        self._cancel_event.set()
        self.cancel_task_btn.setEnabled(False)
        self.status_label.setText("Cancelling background task…")

    def _stop_active_worker(self, *, wait_ms: int = 2000) -> None:
        self._cancel_event.set()
        thread = self._thread
        worker = self._worker
        bridge = self._bridge
        self._thread = None
        self._worker = None
        self._bridge = None
        if thread is not None or worker is not None or bridge is not None:
            retire_thread(
                thread,
                worker,
                bridge=bridge,
                wait_ms=wait_ms,
                error_context="Failed stopping ClassicAnalysisDialog worker thread",
            )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._shutting_down = True
        self._stop_active_worker(wait_ms=2000)
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._shutting_down = True
        self._stop_active_worker(wait_ms=2000)
        super().done(result)

    def _dispatch(self, task_name: str, fn: Callable[[], Any], status_msg: str) -> None:
        if self._thread is not None:
            self.status_label.setText(
                "Another classic analysis task is already running."
            )
            return
        self._cancel_event.clear()
        self._set_busy(True, status_msg)
        worker = _ClassicTaskWorker(task_name, fn)
        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=self._on_worker_thread_finished,
        )
        bridge.connect(worker.finished, self._on_task_finished)
        bridge.connect(worker.failed, self._on_task_failed)
        worker.done.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        self._thread = thread
        self._worker = worker
        self._bridge = bridge
        thread.start()

    def _on_worker_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._bridge = None
        if not self._shutting_down:
            self._set_busy(False)

    def _build_bgsub_config(self):
        from annolid.tracker.classic_bgsub import ClassicBgSubConfig

        return ClassicBgSubConfig(
            polarity=self.polarity_combo.currentText(),
            percentile_threshold=float(self.pct_spin.value()),
            min_pixel_diff=float(self.min_diff_spin.value()),
            downsample_scale=float(self.bg_scale_spin.value()),
            remove_wire=self.remove_wire_chk.isChecked(),
            wire_kernel_size=int(self.wire_krn_spin.value()),
            use_window=self.use_window_chk.isChecked(),
            window_size=int(self.win_size_spin.value()),
            window_weight=float(self.win_weight_spin.value()),
        )

    def _build_freezing_config(self):
        from annolid.postprocessing.pixel_freezing import PixelFreezingConfig

        return PixelFreezingConfig(
            motion_cutoff=float(self.motion_cutoff_spin.value()),
            freeze_threshold=float(self.freeze_thresh_spin.value()),
            threshold_mode=self.thresh_mode_combo.currentText(),
            min_duration_s=float(self.min_dur_spin.value()),
            downsample_scale=float(self.fz_scale_spin.value()),
        )

    # ------------------------------------------------------------------
    # Actions (calling service layer only)
    # ------------------------------------------------------------------
    def _run_noise_calibration(self) -> None:
        target = self.cal_video_edit.text().strip() or self.video_edit.text().strip()
        if not target:
            self.status_label.setText("Specify a calibration clip or video file first.")
            return
        zone_file = self.zone_edit.text().strip() or None
        out_dir = self.output_dir_edit.text().strip() or None
        scale = float(self.fz_scale_spin.value())

        def _work():
            from annolid.services.classic_analysis import run_noise_floor_calibration

            return run_noise_floor_calibration(
                target,
                downsample_scale=scale,
                zone_file=zone_file,
                output_dir=out_dir,
            )

        self._dispatch("calibrate", _work, "Calibrating camera noise floor…")

    def _run_pixel_freezing(self) -> None:
        target = self.video_edit.text().strip()
        if not target:
            self.status_label.setText("Specify a video file or folder first.")
            return
        cfg = self._build_freezing_config()
        zone_file = self.zone_edit.text().strip() or None
        epochs = self.epochs_edit.text().strip() or None
        out_dir = self.output_dir_edit.text().strip() or None
        qa_video = self.fz_qa_video_chk.isChecked()
        cancel_ev = self._cancel_event

        def _work():
            from annolid.services.classic_analysis import run_pixel_freezing_service

            return run_pixel_freezing_service(
                target,
                config=cfg,
                zone_file=zone_file,
                epochs=epochs,
                output_dir=out_dir,
                write_qa_video=qa_video,
                cancel_check=cancel_ev.is_set,
            )

        self._dispatch("freezing", _work, "Running mask-free pixel freezing analysis…")

    def _run_bgsub_preview(self) -> None:
        target = self.video_edit.text().strip()
        if not target:
            self.status_label.setText("Specify a video file first for preview.")
            return
        cfg = self._build_bgsub_config()
        zone_file = self.zone_edit.text().strip() or None

        def _work():
            from annolid.services.classic_analysis import run_classic_bgsub_preview

            return run_classic_bgsub_preview(
                target, config=cfg, num_examples=3, zone_file=zone_file
            )

        self._dispatch("bgsub_preview", _work, "Generating random-frame bgsub preview…")

    def _run_bgsub_tracking(self) -> None:
        target = self.video_edit.text().strip()
        if not target:
            self.status_label.setText("Specify a video file or folder first.")
            return
        cfg = self._build_bgsub_config()
        zone_file = self.zone_edit.text().strip() or None
        epochs = self.epochs_edit.text().strip() or None
        out_dir = self.output_dir_edit.text().strip() or str(
            Path(target).expanduser().resolve().parent
            / f"{Path(target).stem}_classic_bgsub"
        )
        ppc = float(self.px_per_cm_spin.value())
        cancel_ev = self._cancel_event

        def _work():
            from annolid.services.classic_analysis import run_classic_bgsub_service

            return run_classic_bgsub_service(
                target,
                config=cfg,
                zone_file=zone_file,
                px_per_cm=ppc if ppc > 0.0 else None,
                epochs=epochs,
                output_dir=out_dir,
                cancel_check=cancel_ev.is_set,
            )

        self._dispatch(
            "bgsub_track", _work, "Running training-free classic bgsub tracking…"
        )

    def _on_task_failed(self, task_name: str, err: str) -> None:
        if self._shutting_down:
            return
        self._set_busy(False, f"{task_name} failed: {err}")

    def _on_task_finished(self, task_name: str, payload: Any) -> None:
        if self._shutting_down:
            return
        self._set_busy(False)
        if task_name == "calibrate":
            cal = payload["calibration"]
            self.motion_cutoff_spin.setValue(float(cal.recommended_motion_cutoff))
            warn_suffix = f" Warning: {cal.warnings[0]}" if cal.warnings else ""
            self.fz_summary_label.setText(
                f"Noise calibration ({cal.frames_sampled} frames): mean={cal.mean_diff:.2f}, "
                f"p99.99={cal.p99_99:.2f} → recommended cutoff={cal.recommended_motion_cutoff:.2f} (applied)."
                f"{warn_suffix}"
            )
            self.status_label.setText(
                "Noise-floor calibration complete (check warning)."
                if cal.warnings
                else "Noise-floor calibration complete."
            )
        elif task_name == "freezing":
            self._last_freezing_result = payload
            mode = payload.get("mode", "single")
            if mode == "single" and "result" in payload:
                res = payload["result"]
                self.fz_summary_label.setText(
                    f"Freezing: {res.freezing_percent:.2f}% ({res.freezing_seconds:.2f}s / "
                    f"{res.total_duration_s:.2f}s) · {len(res.bouts)} bout(s) · "
                    f"mean motion={res.mean_changed_pixels:.1f} px"
                )
                self.fz_bouts_table.setRowCount(len(res.bouts))
                for r, bout in enumerate(res.bouts):
                    vals = [
                        str(bout.bout_index),
                        str(bout.start_frame),
                        str(bout.end_frame),
                        f"{bout.start_s:.2f}",
                        f"{bout.end_s:.2f}",
                        f"{bout.duration_s:.2f}",
                        f"{bout.mean_changed_pixels:.1f}",
                    ]
                    for c, txt in enumerate(vals):
                        self.fz_bouts_table.setItem(
                            r, c, QtWidgets.QTableWidgetItem(txt)
                        )
            else:
                p = payload.get("payload", {})
                self.fz_summary_label.setText(
                    f"Completed {mode} pixel freezing ({p.get('video_count', p.get('arena_count', 0))} items)."
                )
            self.status_label.setText("Pixel-change freezing analysis complete.")
        elif task_name == "bgsub_preview":
            grid = payload.get("grid")
            samples = payload.get("samples") or []
            if grid is not None:
                self.bg_preview_label.setPixmap(_bgr_to_qpixmap(grid))
            self.bg_summary_label.setText(
                f"Previewed {len(samples)} random frame(s). Adjust polarity/percentile/wire kernel if needed."
            )
            self.status_label.setText("Random-frame preview ready.")
        elif task_name == "bgsub_track":
            self._last_tracking_result = payload
            mode = payload.get("mode", "single")
            if mode == "single" and "result" in payload:
                res = payload["result"]
                cm_str = (
                    f" ({res.total_distance_cm:.1f} cm)"
                    if res.total_distance_cm is not None
                    else ""
                )
                self.bg_summary_label.setText(
                    f"Tracked {res.frame_count} frames · Distance: {res.total_distance_px:.1f} px{cm_str} · "
                    f"Saved: {payload.get('artifacts', {}).get('tracking_csv', '')}"
                )
                trace_png = payload.get("artifacts", {}).get("trace_on_background_png")
                if trace_png and Path(trace_png).is_file():
                    pix = QtGui.QPixmap(trace_png)
                    if not pix.isNull():
                        self.bg_preview_label.setPixmap(
                            pix.scaled(
                                640,
                                340,
                                QtCore.Qt.KeepAspectRatio,
                                QtCore.Qt.SmoothTransformation,
                            )
                        )
            else:
                p = payload.get("payload", {})
                self.bg_summary_label.setText(
                    f"Batch tracked {p.get('video_count', 0)} videos · Contact sheet: {p.get('contact_sheet_html', '')}"
                )
            self.status_label.setText("Classic bgsub tracking complete.")
