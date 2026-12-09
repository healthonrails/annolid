"""Non-blocking Video Timing Integrity Guard & 1-Click CFR Conversion dialog.

Pure Qt + worker ``QThread`` implementation (never blocks the UI thread with ``ffprobe``
or ``ffmpeg`` calls, always cleans up and emits ``finished`` even on error).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtWidgets

from annolid.core.media.timing import (
    VideoTimingReport,
    convert_video_to_cfr,
    inspect_video_timing,
)

__all__ = ["VideoTimingGuardDialog"]


class _TimingProbeWorker(QtCore.QObject):
    resultReady = QtCore.Signal(object)
    errorOccurred = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, video_path: str, max_packets: int = 1200) -> None:
        super().__init__()
        self._video_path = video_path
        self._max_packets = int(max_packets)

    @QtCore.Slot()
    def run(self) -> None:
        try:
            rep = inspect_video_timing(self._video_path, max_packets=self._max_packets)
            self.resultReady.emit(rep)
        except Exception as exc:
            self.errorOccurred.emit(str(exc))
        finally:
            self.finished.emit()


class _CfrConvertWorker(QtCore.QObject):
    resultReady = QtCore.Signal(str)
    errorOccurred = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(
        self, src_path: str, dst_path: str, target_fps: Optional[float] = None
    ) -> None:
        super().__init__()
        self._src_path = src_path
        self._dst_path = dst_path
        self._target_fps = target_fps

    @QtCore.Slot()
    def run(self) -> None:
        try:
            out = convert_video_to_cfr(
                self._src_path,
                self._dst_path,
                target_fps=self._target_fps,
            )
            self.resultReady.emit(str(out))
        except Exception as exc:
            self.errorOccurred.emit(str(exc))
        finally:
            self.finished.emit()


class VideoTimingGuardDialog(QtWidgets.QDialog):
    """Audit video VFR/dropped-frame timing and convert to CFR or attach hardware timestamps."""

    cfrVideoReady = QtCore.Signal(str)
    timestampsCsvSelected = QtCore.Signal(str)

    def __init__(
        self,
        *,
        video_path: Optional[str | Path] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Video Timing Integrity Guard (VFR / CFR / Hardware Timestamps)"
        )
        self.resize(640, 380)
        self._worker_thread: Optional[QtCore.QThread] = None
        self._worker: Optional[QtCore.QObject] = None
        self._last_report: Optional[VideoTimingReport] = None

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        src_row = QtWidgets.QHBoxLayout()
        src_row.addWidget(QtWidgets.QLabel("Video File:", self))
        self.video_edit = QtWidgets.QLineEdit(str(video_path or ""), self)
        src_row.addWidget(self.video_edit, 1)
        browse_btn = QtWidgets.QPushButton("Browse…", self)
        browse_btn.clicked.connect(self._browse_video)
        src_row.addWidget(browse_btn)
        self.audit_btn = QtWidgets.QPushButton("Audit Timing", self)
        self.audit_btn.clicked.connect(self.start_audit)
        src_row.addWidget(self.audit_btn)
        root.addLayout(src_row)

        self.summary_box = QtWidgets.QPlainTextEdit(self)
        self.summary_box.setReadOnly(True)
        self.summary_box.setPlaceholderText(
            "Click 'Audit Timing' to check for Variable Frame Rate (VFR), container vs. actual FPS drift, and dropped-frame gaps."
        )
        root.addWidget(self.summary_box, 1)

        action_row = QtWidgets.QHBoxLayout()
        action_row.addWidget(QtWidgets.QLabel("Target CFR FPS:", self))
        self.target_fps_spin = QtWidgets.QDoubleSpinBox(self)
        self.target_fps_spin.setRange(0.0, 1000.0)
        self.target_fps_spin.setDecimals(2)
        self.target_fps_spin.setSpecialValueText("Auto")
        self.target_fps_spin.setValue(0.0)
        action_row.addWidget(self.target_fps_spin)

        self.convert_cfr_btn = QtWidgets.QPushButton("Convert to CFR Copy…", self)
        self.convert_cfr_btn.clicked.connect(self._convert_to_cfr_dialog)
        action_row.addWidget(self.convert_cfr_btn)

        self.attach_ts_btn = QtWidgets.QPushButton(
            "Attach Hardware Timestamps CSV…", self
        )
        self.attach_ts_btn.clicked.connect(self._attach_timestamps_csv)
        action_row.addWidget(self.attach_ts_btn)
        action_row.addStretch(1)
        root.addLayout(action_row)

        footer = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Ready.", self)
        footer.addWidget(self.status_label, 1)
        close_btn = QtWidgets.QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _browse_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)",
        )
        if path:
            self.video_edit.setText(path)

    def _set_busy(self, busy: bool) -> None:
        self.audit_btn.setEnabled(not busy)
        self.convert_cfr_btn.setEnabled(not busy)

    def _cleanup_thread(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        self._set_busy(False)
        thread = self._worker_thread
        worker = self._worker
        bridge = getattr(self, "_worker_bridge", None)
        self._worker_thread = None
        self._worker = None
        self._worker_bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)

    def apply_timing_report(self, report: VideoTimingReport) -> None:
        self._last_report = report
        gap_count = len(report.dropped_frame_gaps)
        status = (
            "WARNING (VFR / Dropped Frames)"
            if (report.is_vfr or gap_count > 0)
            else "OK (Constant Frame Rate)"
        )
        lines = [
            f"Timing Health: {status}",
            f"Video: {report.video_path}",
            f"Probe Backend: {report.probe_backend}",
            f"Nominal FPS: {report.nominal_fps or 'n/a'} | Average FPS: {report.average_fps or 'n/a'}",
            f"Effective Median FPS: {report.effective_fps or 'n/a'} | CV(dt): {report.cv_dt:.4f}",
            f"Frames Sampled: {report.probed_frames} | VFR Detected: {report.is_vfr}",
            f"Dropped-Frame Gaps (>1.5x median dt): {gap_count}",
        ]
        if report.recommendation:
            lines.append(f"Recommendation: {report.recommendation}")
        if report.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in report.warnings:
                lines.append(f"  - {w}")
        self.summary_box.setPlainText("\n".join(lines))
        self.status_label.setText(f"Audit complete: {status}")

    def start_audit(self) -> None:
        vpath = self.video_edit.text().strip()
        if not vpath:
            self.status_label.setText("Select a video file first.")
            return
        if self._worker_thread is not None:
            return
        self._set_busy(True)
        self.status_label.setText("Probing video timing in background…")
        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _TimingProbeWorker(vpath)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)
        bridge.connect(worker.resultReady, self.apply_timing_report, arity=1)
        bridge.connect(
            worker.errorOccurred,
            lambda msg: self.status_label.setText(f"Timing probe failed: {msg}"),
            arity=1,
        )
        bridge.connect(worker.finished, self._cleanup_thread, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._worker_thread = thread
        self._worker = worker
        self._worker_bridge = bridge
        thread.start()

    def _convert_to_cfr_dialog(self) -> None:
        src = self.video_edit.text().strip()
        if not src:
            self.status_label.setText("Select a source video first.")
            return
        src_p = Path(src)
        default_out = str(src_p.with_name(f"{src_p.stem}_cfr.mp4"))
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save CFR Video Copy", default_out, "MP4 Video (*.mp4)"
        )
        if not dst or self._worker_thread is not None:
            return
        tfps = float(self.target_fps_spin.value())
        self._set_busy(True)
        self.status_label.setText("Converting video to Constant Frame Rate (CFR)…")
        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _CfrConvertWorker(src, dst, target_fps=tfps if tfps > 0.0 else None)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        thread.started.connect(worker.run)
        bridge.connect(worker.resultReady, self._on_cfr_ready, arity=1)
        bridge.connect(
            worker.errorOccurred,
            lambda msg: self.status_label.setText(f"CFR conversion failed: {msg}"),
            arity=1,
        )
        bridge.connect(worker.finished, self._cleanup_thread, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._worker_thread = thread
        self._worker = worker
        self._worker_bridge = bridge
        thread.start()

    def _on_cfr_ready(self, out_path: str) -> None:
        self.status_label.setText(f"CFR copy created: {Path(out_path).name}")
        self.cfrVideoReady.emit(out_path)

    def _attach_timestamps_csv(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Hardware Frame Timestamps CSV",
            "",
            "CSV/TSV Files (*.csv *.tsv)",
        )
        if path:
            self.status_label.setText(
                f"Hardware timestamps attached: {Path(path).name}"
            )
            self.timestampsCsvSelected.emit(path)
