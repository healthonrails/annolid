"""Interactive Audio Analysis Workbench widget for Annolid.

Provides native Qt (QPainter + QImage) waveform and alias-free STFT spectrogram
visualization, acoustic metrics, adaptive vocalization/event detection,
bandpass & speed/time-expansion playback, labeled segment management,
Audacity/CSV/JSON/WAV import-export, and video/timeline synchronization.

No eager `matplotlib` or `pandas` imports — works identically in lean
`annolid[gui]` installs and frozen desktop bundles.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
import threading
from typing import List, Optional, Sequence, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.core.media.audio import write_audio_file_atomic
from annolid.data.audios import AudioLoader
from annolid.gui.qt_threads import (
    anchor_thread,
    configure_worker_thread_stack,
    retire_thread,
)
from annolid.gui.widgets.audio_canvas import COLORMAP_NAMES, AudioAnalysisCanvas
from annolid.services.audio_analysis import (
    AcousticMetrics,
    AudioAnalysisSummary,
    AudioSegmentAnnotation,
    EventDetectionConfig,
    SpectrogramConfig,
    compute_acoustic_metrics,
    detect_acoustic_events,
    downsample_waveform_envelope,
    export_analysis_json,
    export_segment_clips,
    export_segments_audacity_labels,
    export_segments_csv,
    format_frequency,
    format_time_short,
    import_segments_audacity_labels,
    import_segments_json,
    prepare_playback_samples,
)
from annolid.utils.audio_playback import (
    current_playback_generation,
    get_audio_playback_elapsed_sec,
    is_audio_playing,
    play_audio_buffer,
    stop_audio_playback,
)

# Backward-compatible module-level helper exports.
_downsample_waveform_envelope = downsample_waveform_envelope
_write_wav_atomic = write_audio_file_atomic

_SEGMENT_ANNOTATION_ROLE = int(Qt.UserRole) + 1

_SPEED_CHOICES: Tuple[Tuple[str, float], ...] = (
    ("0.1x (USV)", 0.1),
    ("0.25x", 0.25),
    ("0.5x", 0.5),
    ("1.0x", 1.0),
    ("1.5x", 1.5),
    ("2.0x", 2.0),
)

_BAND_PRESETS: Tuple[Tuple[str, float, Optional[float]], ...] = (
    ("Full Band", 0.0, None),
    ("Speech (0–8 kHz)", 0.0, 8000.0),
    ("Audible (0–20 kHz)", 0.0, 20000.0),
    ("USV (20–120 kHz)", 20000.0, 120000.0),
    ("Custom", 0.0, None),
)


class _EventDetectionWorker(QtCore.QObject):
    """Runs acoustic event detection off the Qt UI thread."""

    finished = QtCore.Signal(object, str, int)

    def __init__(
        self,
        samples: np.ndarray,
        sample_rate: int,
        config: EventDetectionConfig,
        token: int,
    ) -> None:
        super().__init__()
        self._samples = samples
        self._sample_rate = int(sample_rate)
        self._config = config
        self._token = int(token)
        self._stop_event = threading.Event()

    def cancel(self) -> None:
        self._stop_event.set()

    def is_cancelled(self) -> bool:
        return self._stop_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        if self.is_cancelled():
            return
        try:
            events = detect_acoustic_events(
                self._samples, self._sample_rate, config=self._config
            )
            if not self.is_cancelled():
                self.finished.emit(events, "", self._token)
        except Exception as exc:
            if not self.is_cancelled():
                self.finished.emit([], str(exc), self._token)


class EventDetectionDialog(QtWidgets.QDialog):
    """Parameter dialog for adaptive band-limited sound/vocalization detection."""

    def __init__(
        self,
        *,
        nyquist_hz: float,
        default_min_hz: float = 0.0,
        default_max_hz: Optional[float] = None,
        default_label: str = "vocalization",
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detect Acoustic Events / Vocalizations")
        nyq = max(100.0, float(nyquist_hz))

        form = QtWidgets.QFormLayout(self)

        self.label_edit = QtWidgets.QLineEdit(default_label or "vocalization", self)
        form.addRow("Event label:", self.label_edit)

        self.min_freq_spin = QtWidgets.QDoubleSpinBox(self)
        self.min_freq_spin.setRange(0.0, nyq)
        self.min_freq_spin.setDecimals(0)
        self.min_freq_spin.setSingleStep(500.0)
        self.min_freq_spin.setSuffix(" Hz")
        self.min_freq_spin.setValue(max(0.0, min(float(default_min_hz), nyq)))
        form.addRow("Min frequency:", self.min_freq_spin)

        self.max_freq_spin = QtWidgets.QDoubleSpinBox(self)
        self.max_freq_spin.setRange(10.0, nyq)
        self.max_freq_spin.setDecimals(0)
        self.max_freq_spin.setSingleStep(500.0)
        self.max_freq_spin.setSuffix(" Hz")
        self.max_freq_spin.setValue(
            nyq
            if default_max_hz is None
            else max(10.0, min(float(default_max_hz), nyq))
        )
        form.addRow("Max frequency:", self.max_freq_spin)

        self.threshold_spin = QtWidgets.QDoubleSpinBox(self)
        self.threshold_spin.setRange(2.0, 60.0)
        self.threshold_spin.setDecimals(1)
        self.threshold_spin.setSingleStep(1.0)
        self.threshold_spin.setSuffix(" dB")
        self.threshold_spin.setValue(12.0)
        self.threshold_spin.setToolTip(
            "Detection threshold above the adaptive lower-quartile noise floor."
        )
        form.addRow("SNR threshold:", self.threshold_spin)

        self.min_dur_spin = QtWidgets.QDoubleSpinBox(self)
        self.min_dur_spin.setRange(2.0, 60000.0)
        self.min_dur_spin.setDecimals(1)
        self.min_dur_spin.setSingleStep(10.0)
        self.min_dur_spin.setSuffix(" ms")
        self.min_dur_spin.setValue(25.0)
        form.addRow("Min duration:", self.min_dur_spin)

        self.merge_gap_spin = QtWidgets.QDoubleSpinBox(self)
        self.merge_gap_spin.setRange(0.0, 10000.0)
        self.merge_gap_spin.setDecimals(1)
        self.merge_gap_spin.setSingleStep(10.0)
        self.merge_gap_spin.setSuffix(" ms")
        self.merge_gap_spin.setValue(50.0)
        form.addRow("Merge gap:", self.merge_gap_spin)

        self.max_events_spin = QtWidgets.QSpinBox(self)
        self.max_events_spin.setRange(1, 5000)
        self.max_events_spin.setValue(500)
        form.addRow("Max events:", self.max_events_spin)

        self.replace_detected_chk = QtWidgets.QCheckBox(
            "Replace previous auto-detected segments (keep manual segments)", self
        )
        self.replace_detected_chk.setChecked(True)
        form.addRow("", self.replace_detected_chk)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def build_config(self) -> EventDetectionConfig:
        lo = float(self.min_freq_spin.value())
        hi = float(self.max_freq_spin.value())
        if hi <= lo:
            hi = lo + 10.0
        return EventDetectionConfig(
            min_freq_hz=lo,
            max_freq_hz=hi,
            threshold_db=float(self.threshold_spin.value()),
            min_duration_s=float(self.min_dur_spin.value()) / 1000.0,
            merge_gap_s=float(self.merge_gap_spin.value()) / 1000.0,
            max_events=int(self.max_events_spin.value()),
            default_label=self.label_edit.text().strip() or "vocalization",
        )

    @property
    def replace_detected(self) -> bool:
        return bool(self.replace_detected_chk.isChecked())


class AudioWidget(QtWidgets.QWidget):
    """Interactive audio waveform, spectrogram, acoustic metrics & segment workbench."""

    timeSeekRequested = QtCore.Signal(float)
    segmentsExportToBehaviorRequested = QtCore.Signal(list)
    externalAudioLoaded = QtCore.Signal(str, object)

    AUDIO_EXTENSIONS = (
        "*.wav",
        "*.mp3",
        "*.flac",
        "*.ogg",
        "*.m4a",
        "*.aac",
        "*.opus",
        "*.wma",
        "*.aiff",
        "*.aif",
    )

    CLICK_DRAG_THRESHOLD_SEC = 0.05

    def __init__(
        self,
        audio_path: str = "",
        audio_loader: Optional[AudioLoader] = None,
        parent=None,
        *,
        fps: Optional[float] = None,
        autoload: bool = True,
    ):
        """Construct the AudioWidget workbench.

        Args:
            audio_path: Path to the audio or video file.
            audio_loader: Optional preloaded ``AudioLoader``.
            parent: Optional parent ``QWidget``.
            fps: Optional video FPS for frame-accurate timeline sync & exports.
            autoload: When False, skip synchronous ``AudioLoader`` creation so
                callers can decode asynchronously on a worker thread.
        """
        super().__init__(parent)
        self.audio_path = str(audio_path or "")
        self._fps: Optional[float] = float(fps) if fps and fps > 0 else None
        self._mono_samples: Optional[np.ndarray] = None
        self._sample_rate: int = 0
        self._duration_sec: float = 0.0
        self._selection: Optional[Tuple[float, float]] = None
        self._segments: List[AudioSegmentAnnotation] = []
        self._updating_selection_controls: bool = False
        self._updating_spec_controls: bool = False
        self._mouse_down_xdata: Optional[float] = None
        self._is_loading: bool = False
        self._local_playback_active: bool = False
        self._local_playback_generation: Optional[int] = None
        self._local_playback_origin_s: float = 0.0
        self._local_playback_end_s: float = 0.0
        self._local_playback_speed: float = 1.0
        self._local_playback_is_selection: bool = False
        self._detect_token: int = 0
        self._detect_thread: Optional[QtCore.QThread] = None
        self._detect_worker: Optional[_EventDetectionWorker] = None

        self.audio_loader: Optional[AudioLoader] = audio_loader

        self._playhead_timer = QtCore.QTimer(self)
        self._playhead_timer.setInterval(33)
        self._playhead_timer.timeout.connect(self._on_playhead_tick)

        self.controls_widget = QtWidgets.QWidget(self)
        self._build_controls(self.controls_widget)

        self.spec_controls_widget = QtWidgets.QWidget(self)
        self._build_spec_controls(self.spec_controls_widget)

        self._build_segments_panel()

        plots_widget = QtWidgets.QWidget(self)
        plots_layout = QtWidgets.QVBoxLayout(plots_widget)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(2)

        self.canvas = AudioAnalysisCanvas(plots_widget)
        self.canvas.selectionChanging.connect(self._on_canvas_selection_changing)
        self.canvas.selectionChanged.connect(self._on_canvas_selection_changed)
        self.canvas.timeSeekRequested.connect(self._on_canvas_time_seek)
        self.canvas.shiftPreviewRequested.connect(self._preview_1s_at)
        self.canvas.segmentClicked.connect(self._select_segment_by_index)
        self.canvas.segmentDoubleClicked.connect(self._focus_and_play_segment)
        self.canvas.cursorInfoChanged.connect(self._on_cursor_info_changed)
        plots_layout.addWidget(self.canvas, 1)

        footer_bar = QtWidgets.QHBoxLayout()
        footer_bar.setContentsMargins(6, 2, 6, 3)
        footer_bar.setSpacing(10)
        self.metrics_label = QtWidgets.QLabel("", plots_widget)
        self.metrics_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.metrics_label.setStyleSheet("font-size: 11px;")
        self.cursor_label = QtWidgets.QLabel("", plots_widget)
        self.cursor_label.setStyleSheet("font-size: 11px; color: palette(mid);")
        footer_bar.addWidget(self.metrics_label, 1)
        footer_bar.addWidget(self.cursor_label)
        plots_layout.addLayout(footer_bar)

        splitter = QtWidgets.QSplitter(Qt.Horizontal, self)
        splitter.addWidget(plots_widget)
        splitter.addWidget(self.segments_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)

        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(2)
        self.layout.addWidget(self.controls_widget)
        self.layout.addWidget(self.spec_controls_widget)
        self.layout.addWidget(splitter, 1)
        self.setLayout(self.layout)

        self._setup_shortcuts()

        if self.audio_loader is None and self.audio_path and autoload:
            try:
                self.audio_loader = AudioLoader(self.audio_path, fps=self._fps or 29.97)
            except Exception:
                self.audio_loader = None

        self._refresh_plots()

    # ------------------------------------------------------------------ #
    # Static / Class Dialog Helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def file_dialog_filter(cls) -> str:
        formats = " ".join(cls.AUDIO_EXTENSIONS)
        return f"Audio Files ({formats});;All Files (*.*)"

    @classmethod
    def select_audio_file(
        cls,
        parent=None,
        start_dir: Optional[str] = None,
        caption: str = "Choose Audio",
    ) -> Optional[str]:
        start_dir = start_dir or str(Path.home())
        selection = QtWidgets.QFileDialog.getOpenFileName(
            parent,
            caption,
            start_dir,
            cls.file_dialog_filter(),
        )
        if isinstance(selection, tuple):
            selection = selection[0]
        selection = str(selection)
        return selection or None

    @classmethod
    def create_from_dialog(
        cls,
        parent=None,
        start_dir: Optional[str] = None,
        caption: str = "Choose Audio",
        *,
        show_error: bool = True,
        error_title: str = "Audio",
        error_message: str = "Unable to load the selected audio file.",
    ):
        audio_path = cls.select_audio_file(
            parent=parent, start_dir=start_dir, caption=caption
        )
        if not audio_path:
            return None, None

        widget = cls(audio_path, parent=parent)
        if widget.audio_loader is None:
            if show_error:
                QtWidgets.QMessageBox.information(
                    parent,
                    error_title,
                    error_message,
                )
            widget.close()
            return None, None
        return widget, audio_path

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #
    def _build_controls(self, container: QtWidgets.QWidget) -> None:
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(6, 4, 6, 2)
        layout.setSpacing(5)

        self.open_audio_button = QtWidgets.QPushButton("Open…", container)
        self.open_audio_button.setToolTip(
            "Load an external audio file (WAV, FLAC, MP3, OGG, USV WAV, etc.)"
        )

        self.play_selection_button = QtWidgets.QPushButton("Play Selection", container)
        self.play_all_button = QtWidgets.QPushButton("Play All", container)
        self.stop_button = QtWidgets.QPushButton("Stop", container)

        self.loop_checkbox = QtWidgets.QCheckBox("Loop", container)
        self.loop_checkbox.setToolTip("Loop playback of the active selection (L)")

        self.speed_combo = QtWidgets.QComboBox(container)
        for text, val in _SPEED_CHOICES:
            self.speed_combo.addItem(text, userData=float(val))
        self.speed_combo.setCurrentIndex(3)  # 1.0x
        self.speed_combo.setToolTip(
            "Playback speed / time-expansion (0.1x makes 20–120 kHz USVs audible)"
        )

        self.selection_start_spin = QtWidgets.QDoubleSpinBox(container)
        self.selection_start_spin.setDecimals(3)
        self.selection_start_spin.setSingleStep(0.1)
        self.selection_start_spin.setPrefix("Start: ")
        self.selection_start_spin.setSuffix("s")

        self.selection_end_spin = QtWidgets.QDoubleSpinBox(container)
        self.selection_end_spin.setDecimals(3)
        self.selection_end_spin.setSingleStep(0.1)
        self.selection_end_spin.setPrefix("End: ")
        self.selection_end_spin.setSuffix("s")

        self.zoom_out_button = QtWidgets.QToolButton(container)
        self.zoom_out_button.setText("−")
        self.zoom_out_button.setToolTip("Zoom out (-)")

        self.zoom_in_button = QtWidgets.QToolButton(container)
        self.zoom_in_button.setText("+")
        self.zoom_in_button.setToolTip("Zoom in (+)")

        self.zoom_sel_button = QtWidgets.QToolButton(container)
        self.zoom_sel_button.setText("Fit")
        self.zoom_sel_button.setToolTip("Zoom to selection")

        self.zoom_reset_button = QtWidgets.QToolButton(container)
        self.zoom_reset_button.setText("100%")
        self.zoom_reset_button.setToolTip("Reset zoom (0)")

        self.toggle_spec_controls_btn = QtWidgets.QToolButton(container)
        self.toggle_spec_controls_btn.setText("Spec ▾")
        self.toggle_spec_controls_btn.setCheckable(True)
        self.toggle_spec_controls_btn.setChecked(True)
        self.toggle_spec_controls_btn.setToolTip(
            "Show or hide spectrogram, bandpass, and event detection controls"
        )

        self.metadata_label = QtWidgets.QLabel("", container)
        self.metadata_label.setStyleSheet("font-size: 11px; font-weight: 600;")

        self.status_label = QtWidgets.QLabel("", container)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.status_label.setMinimumWidth(140)
        self.status_label.setStyleSheet("font-size: 11px;")

        layout.addWidget(self.open_audio_button)
        layout.addWidget(self.play_selection_button)
        layout.addWidget(self.play_all_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.loop_checkbox)
        layout.addWidget(self.speed_combo)
        layout.addSpacing(4)
        layout.addWidget(self.selection_start_spin)
        layout.addWidget(self.selection_end_spin)
        layout.addSpacing(4)
        layout.addWidget(self.zoom_out_button)
        layout.addWidget(self.zoom_in_button)
        layout.addWidget(self.zoom_sel_button)
        layout.addWidget(self.zoom_reset_button)
        layout.addWidget(self.toggle_spec_controls_btn)
        layout.addStretch(1)
        layout.addWidget(self.metadata_label)
        layout.addSpacing(6)
        layout.addWidget(self.status_label)

        self.open_audio_button.clicked.connect(self.open_external_audio_dialog)
        self.play_selection_button.clicked.connect(self.play_selection)
        self.play_all_button.clicked.connect(self.play_all)
        self.stop_button.clicked.connect(self.stop_playback)
        self.selection_start_spin.valueChanged.connect(self._on_selection_spin_changed)
        self.selection_end_spin.valueChanged.connect(self._on_selection_spin_changed)
        self.zoom_out_button.clicked.connect(self.zoom_out)
        self.zoom_in_button.clicked.connect(self.zoom_in)
        self.zoom_sel_button.clicked.connect(self.zoom_to_selection)
        self.zoom_reset_button.clicked.connect(self.reset_zoom)
        self.toggle_spec_controls_btn.toggled.connect(self._on_toggle_spec_controls)

    def _build_spec_controls(self, container: QtWidgets.QWidget) -> None:
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(6, 1, 6, 3)
        layout.setSpacing(6)

        layout.addWidget(QtWidgets.QLabel("FFT:", container))
        self.nfft_combo = QtWidgets.QComboBox(container)
        for nfft in (256, 512, 1024, 2048, 4096):
            self.nfft_combo.addItem(str(nfft), userData=nfft)
        self.nfft_combo.setCurrentIndex(2)  # 1024

        layout.addWidget(self.nfft_combo)

        layout.addWidget(QtWidgets.QLabel("Map:", container))
        self.colormap_combo = QtWidgets.QComboBox(container)
        for name in COLORMAP_NAMES:
            self.colormap_combo.addItem(name, userData=name)
        layout.addWidget(self.colormap_combo)

        layout.addWidget(QtWidgets.QLabel("Band:", container))
        self.band_preset_combo = QtWidgets.QComboBox(container)
        for name, _lo, _hi in _BAND_PRESETS:
            self.band_preset_combo.addItem(name, userData=name)
        layout.addWidget(self.band_preset_combo)

        self.freq_min_spin = QtWidgets.QDoubleSpinBox(container)
        self.freq_min_spin.setRange(0.0, 250000.0)
        self.freq_min_spin.setDecimals(0)
        self.freq_min_spin.setSingleStep(500.0)
        self.freq_min_spin.setPrefix("Min ")
        self.freq_min_spin.setSuffix(" Hz")
        layout.addWidget(self.freq_min_spin)

        self.freq_max_spin = QtWidgets.QDoubleSpinBox(container)
        self.freq_max_spin.setRange(10.0, 250000.0)
        self.freq_max_spin.setDecimals(0)
        self.freq_max_spin.setSingleStep(500.0)
        self.freq_max_spin.setPrefix("Max ")
        self.freq_max_spin.setSuffix(" Hz")
        self.freq_max_spin.setValue(24000.0)
        layout.addWidget(self.freq_max_spin)

        self.db_floor_spin = QtWidgets.QSpinBox(container)
        self.db_floor_spin.setRange(-120, -25)
        self.db_floor_spin.setSingleStep(5)
        self.db_floor_spin.setValue(-90)
        self.db_floor_spin.setPrefix("Floor ")
        self.db_floor_spin.setSuffix(" dB")
        layout.addWidget(self.db_floor_spin)

        self.bandpass_checkbox = QtWidgets.QCheckBox("Bandpass", container)
        self.bandpass_checkbox.setToolTip(
            "Apply [Min Hz, Max Hz] zero-phase bandpass filter during playback & metrics"
        )
        layout.addWidget(self.bandpass_checkbox)

        self.detect_events_button = QtWidgets.QPushButton("Detect Events…", container)
        self.detect_events_button.setToolTip(
            "Automatically detect vocalizations or sound bouts above adaptive noise floor"
        )
        layout.addWidget(self.detect_events_button)
        layout.addStretch(1)

        self.nfft_combo.currentIndexChanged.connect(self._apply_spectrogram_settings)
        self.colormap_combo.currentIndexChanged.connect(
            self._apply_spectrogram_settings
        )
        self.band_preset_combo.currentIndexChanged.connect(self._on_band_preset_changed)
        self.freq_min_spin.valueChanged.connect(self._on_manual_freq_changed)
        self.freq_max_spin.valueChanged.connect(self._on_manual_freq_changed)
        self.db_floor_spin.valueChanged.connect(self._apply_spectrogram_settings)
        self.bandpass_checkbox.toggled.connect(self._on_bandpass_toggled)
        self.detect_events_button.clicked.connect(self.open_event_detection_dialog)

    def _build_segments_panel(self) -> None:
        self.segments_panel = QtWidgets.QWidget(self)
        self.segments_panel.setMinimumWidth(210)
        panel_layout = QtWidgets.QVBoxLayout(self.segments_panel)
        panel_layout.setContentsMargins(6, 4, 6, 4)
        panel_layout.setSpacing(4)

        self.segments_header_label = QtWidgets.QLabel("Segments", self.segments_panel)
        self.segments_header_label.setStyleSheet("font-weight: 600;")
        panel_layout.addWidget(self.segments_header_label)

        add_row = QtWidgets.QHBoxLayout()
        add_row.setSpacing(4)
        self.segment_label_edit = QtWidgets.QLineEdit(self.segments_panel)
        self.segment_label_edit.setPlaceholderText("Label (e.g. call, USV)")
        self.add_segment_button = QtWidgets.QPushButton(
            "Add Segment", self.segments_panel
        )
        add_row.addWidget(self.segment_label_edit, 1)
        add_row.addWidget(self.add_segment_button)
        panel_layout.addLayout(add_row)

        self.segments_list = QtWidgets.QListWidget(self.segments_panel)
        self.segments_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        panel_layout.addWidget(self.segments_list, 1)

        edit_row = QtWidgets.QHBoxLayout()
        edit_row.setSpacing(4)
        self.rename_segment_button = QtWidgets.QPushButton(
            "Rename", self.segments_panel
        )
        self.remove_segment_button = QtWidgets.QPushButton(
            "Remove", self.segments_panel
        )
        self.clear_segments_button = QtWidgets.QPushButton("Clear", self.segments_panel)
        edit_row.addWidget(self.rename_segment_button)
        edit_row.addWidget(self.remove_segment_button)
        edit_row.addWidget(self.clear_segments_button)
        panel_layout.addLayout(edit_row)

        io_row = QtWidgets.QHBoxLayout()
        io_row.setSpacing(4)
        self.save_segment_button = QtWidgets.QPushButton("Save…", self.segments_panel)
        self.save_segment_button.setToolTip(
            "Save the selected segment (or active selection) as an audio file"
        )
        self.export_menu_button = QtWidgets.QPushButton("Export…", self.segments_panel)
        export_menu = QtWidgets.QMenu(self.export_menu_button)
        self.action_export_csv = export_menu.addAction("Export Segments CSV…")
        self.action_export_audacity = export_menu.addAction(
            "Export Audacity Labels (.txt)…"
        )
        self.action_export_json = export_menu.addAction("Export Analysis JSON…")
        self.action_export_clips = export_menu.addAction(
            "Batch Export All Segment WAVs…"
        )
        export_menu.addSeparator()
        self.action_export_png = export_menu.addAction("Save Spectrogram Image (.png)…")
        self.export_menu_button.setMenu(export_menu)
        io_row.addWidget(self.save_segment_button)
        io_row.addWidget(self.export_menu_button)
        panel_layout.addLayout(io_row)

        sync_row = QtWidgets.QHBoxLayout()
        sync_row.setSpacing(4)
        self.import_labels_button = QtWidgets.QPushButton(
            "Import…", self.segments_panel
        )
        self.import_labels_button.setToolTip(
            "Import segments from Audacity label track (.txt) or Annolid audio JSON"
        )
        self.send_to_timeline_button = QtWidgets.QPushButton(
            "→ Timeline", self.segments_panel
        )
        self.send_to_timeline_button.setToolTip(
            "Send audio segments to Annolid's main Behavior Timeline & Log"
        )
        sync_row.addWidget(self.import_labels_button)
        sync_row.addWidget(self.send_to_timeline_button)
        panel_layout.addLayout(sync_row)

        self.add_segment_button.clicked.connect(self.add_segment_from_selection)
        self.rename_segment_button.clicked.connect(self.rename_selected_segment)
        self.remove_segment_button.clicked.connect(self.remove_selected_segment)
        self.clear_segments_button.clicked.connect(self.clear_segments)
        self.save_segment_button.clicked.connect(self.save_selected_or_current_segment)
        self.import_labels_button.clicked.connect(self.import_labels_dialog)
        self.send_to_timeline_button.clicked.connect(self.send_segments_to_timeline)
        self.segments_list.itemSelectionChanged.connect(self._on_segment_selected)
        self.segments_list.itemDoubleClicked.connect(
            self._on_segment_item_double_clicked
        )
        self.action_export_csv.triggered.connect(self.export_segments_csv_dialog)
        self.action_export_audacity.triggered.connect(
            self.export_audacity_labels_dialog
        )
        self.action_export_json.triggered.connect(self.export_analysis_json_dialog)
        self.action_export_clips.triggered.connect(self.export_all_segment_clips_dialog)
        self.action_export_png.triggered.connect(self.export_spectrogram_png_dialog)

    def _setup_shortcuts(self) -> None:
        """Register dock-scoped shortcuts (never hijacking main window shortcuts)."""

        def _bind(key_seq: str, slot) -> QtWidgets.QShortcut:
            sc = QtWidgets.QShortcut(QtGui.QKeySequence(key_seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            return sc

        self._shortcuts = [
            _bind("Space", self._toggle_play_shortcut),
            _bind("+", self.zoom_in),
            _bind("=", self.zoom_in),
            _bind("-", self.zoom_out),
            _bind("0", self.reset_zoom),
            _bind("L", lambda: self.loop_checkbox.toggle()),
            _bind("A", self.add_segment_from_selection),
            _bind("Delete", self.remove_selected_segment),
        ]

    # ------------------------------------------------------------------ #
    # Audio Loading & Plotting
    # ------------------------------------------------------------------ #
    def set_loading(self, loading: bool, message: str = "Decoding audio…") -> None:
        self._is_loading = bool(loading)
        if loading:
            self.status_label.setText(message)
        self._update_controls_state()

    def set_audio_loader(
        self,
        audio_loader: Optional[AudioLoader],
        *,
        audio_path: Optional[str] = None,
        fps: Optional[float] = None,
        clear_segments: bool = False,
    ) -> None:
        """Update the widget with a new audio loader and redraw the plots."""
        self.stop_playback()
        self._cancel_detection_worker()
        self._is_loading = False
        self.audio_loader = audio_loader
        if audio_path is not None:
            self.audio_path = str(audio_path)
        elif audio_loader is not None and getattr(audio_loader, "source_path", None):
            self.audio_path = str(audio_loader.source_path)
        if fps is not None and fps > 0:
            self._fps = float(fps)
        elif audio_loader is not None and getattr(audio_loader, "fps", None):
            loader_fps = float(getattr(audio_loader, "fps") or 0.0)
            if loader_fps > 0:
                self._fps = loader_fps
        if clear_segments:
            self.clear_segments()
        self._refresh_plots()

    def open_external_audio_dialog(self) -> None:
        start_dir = (
            str(Path(self.audio_path).parent) if self.audio_path else str(Path.home())
        )
        chosen = self.select_audio_file(
            parent=self,
            start_dir=start_dir,
            caption="Choose Audio File",
        )
        if not chosen:
            return
        try:
            loader = AudioLoader(chosen, fps=self._fps or 29.97)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Audio",
                f"Unable to load the selected audio file:\n{exc}",
            )
            return
        self.set_audio_loader(loader, audio_path=chosen, clear_segments=True)
        self.externalAudioLoaded.emit(chosen, loader)

    def _refresh_plots(self) -> None:
        if self.audio_loader:
            self.plot()
        else:
            self.clear()
        self._update_controls_state()

    def plot(self) -> None:
        """Update the native waveform & spectrogram canvas from ``self.audio_loader``."""
        if not self.audio_loader:
            self.clear()
            return
        raw_y = np.asarray(self.audio_loader.audio_data, dtype=np.float32)
        if raw_y.ndim == 2:
            if raw_y.shape[0] <= 8 and raw_y.shape[1] > raw_y.shape[0]:
                y = np.mean(raw_y, axis=0, dtype=np.float32)
            else:
                y = np.mean(raw_y, axis=1, dtype=np.float32)
        else:
            y = raw_y.reshape(-1)
        sample_rate = int(
            round(float(getattr(self.audio_loader, "sample_rate", 0) or 0))
        )
        if sample_rate <= 0 or y.size == 0:
            self.clear()
            return

        self._mono_samples = y
        self._sample_rate = sample_rate
        self._duration_sec = float(y.shape[0]) / float(sample_rate)

        nyquist = 0.5 * float(sample_rate)
        self._updating_spec_controls = True
        try:
            self.freq_min_spin.setRange(0.0, max(0.0, nyquist - 1.0))
            self.freq_max_spin.setRange(10.0, max(10.0, nyquist))
            # Default to full band when a new sample rate loads.
            if self.band_preset_combo.currentText() == "Full Band" or (
                self.freq_max_spin.value() > nyquist
            ):
                self.freq_min_spin.setValue(0.0)
                self.freq_max_spin.setValue(nyquist)
        finally:
            self._updating_spec_controls = False

        self._sync_selection_limits()
        if self._selection is not None:
            s0 = max(0.0, min(self._selection[0], self._duration_sec))
            s1 = max(s0, min(self._selection[1], self._duration_sec))
            self._selection = (s0, s1) if s1 > s0 else None

        self.canvas.set_audio(y, float(sample_rate), fps=self._fps)
        self._apply_spectrogram_settings()
        self.canvas.set_selection(self._selection)
        self._sync_canvas_segments()

        ch = int(getattr(self.audio_loader, "num_channels", 1) or 1)
        sr_txt = (
            f"{sample_rate / 1000.0:.1f} kHz"
            if sample_rate >= 1000
            else f"{sample_rate} Hz"
        )
        ch_txt = "Mono" if ch <= 1 else f"{ch}ch"
        self.metadata_label.setText(
            f"{sr_txt} · {format_time_short(self._duration_sec)} · {ch_txt}"
        )
        self._update_metrics_readout()
        self._update_controls_state()

    def clear(self) -> None:
        """Clear any plotted data and reset selection state."""
        self.stop_playback()
        self._mono_samples = None
        self._sample_rate = 0
        self._duration_sec = 0.0
        self._selection = None
        self.canvas.clear()
        self.metadata_label.setText("")
        self.metrics_label.setText("")
        self.cursor_label.setText("")
        self._sync_selection_limits()
        self._update_controls_state()

    # ------------------------------------------------------------------ #
    # Spectrogram, Zoom & Playhead Sync
    # ------------------------------------------------------------------ #
    def _on_toggle_spec_controls(self, checked: bool) -> None:
        self.spec_controls_widget.setVisible(bool(checked))
        self.toggle_spec_controls_btn.setText("Spec ▾" if checked else "Spec ▸")

    def _on_band_preset_changed(self) -> None:
        if self._updating_spec_controls:
            return
        preset_name = self.band_preset_combo.currentText()
        nyquist = 0.5 * float(self._sample_rate) if self._sample_rate > 0 else 24000.0
        for name, lo, hi in _BAND_PRESETS:
            if name == preset_name:
                if name == "Custom":
                    return
                self._updating_spec_controls = True
                try:
                    eff_lo = min(lo, max(0.0, nyquist - 10.0))
                    eff_hi = nyquist if hi is None else min(hi, nyquist)
                    if eff_hi <= eff_lo:
                        eff_lo = 0.0
                        eff_hi = nyquist
                    self.freq_min_spin.setValue(eff_lo)
                    self.freq_max_spin.setValue(eff_hi)
                finally:
                    self._updating_spec_controls = False
                break
        self._apply_spectrogram_settings()
        self._update_metrics_readout()

    def _on_manual_freq_changed(self) -> None:
        if self._updating_spec_controls:
            return
        self._updating_spec_controls = True
        try:
            custom_idx = self.band_preset_combo.findText("Custom")
            if custom_idx >= 0:
                self.band_preset_combo.setCurrentIndex(custom_idx)
        finally:
            self._updating_spec_controls = False
        self._apply_spectrogram_settings()
        self._update_metrics_readout()

    def _on_bandpass_toggled(self, _checked: bool) -> None:
        self._apply_spectrogram_settings()
        self._update_metrics_readout()

    def _current_spectrogram_config(self) -> SpectrogramConfig:
        nfft = int(self.nfft_combo.currentData() or 1024)
        fmin = float(self.freq_min_spin.value())
        fmax = float(self.freq_max_spin.value())
        if fmax <= fmin:
            fmax = fmin + 10.0
        return SpectrogramConfig(
            nfft=nfft,
            window="hann",
            fmin_hz=fmin,
            fmax_hz=fmax,
            db_floor=float(self.db_floor_spin.value()),
            db_ceil=0.0,
        )

    def _apply_spectrogram_settings(self) -> None:
        cfg = self._current_spectrogram_config()
        cmap = str(self.colormap_combo.currentData() or "inferno")
        bp = bool(self.bandpass_checkbox.isChecked())
        self.canvas.set_spectrogram_config(cfg, colormap=cmap, bandpass_active=bp)

    def zoom_in(self) -> None:
        self.canvas.zoom_in()

    def zoom_out(self) -> None:
        self.canvas.zoom_out()

    def zoom_to_selection(self) -> None:
        self.canvas.zoom_to_selection()

    def reset_zoom(self) -> None:
        self.canvas.reset_zoom()

    def set_playhead_time(self, time_s: Optional[float]) -> None:
        """Update the visual playhead cursor (used by main video sync)."""
        if self._local_playback_active:
            return
        self.canvas.set_playhead_time(time_s)

    def _on_cursor_info_changed(self, info: str) -> None:
        self.cursor_label.setText(info)

    def _on_canvas_time_seek(self, time_s: float) -> None:
        self.timeSeekRequested.emit(float(time_s))

    # ------------------------------------------------------------------ #
    # Controls State & Selection Sync
    # ------------------------------------------------------------------ #
    def _update_controls_state(self) -> None:
        has_audio = bool(
            self.audio_loader
            and getattr(self.audio_loader, "audio_data", None) is not None
            and self._duration_sec > 0.0
        )
        has_selection = bool(
            self._selection and self._selection[1] > self._selection[0]
        )
        has_segment_selected = bool(self.segments_list.selectedItems())
        has_segments = self.segments_list.count() > 0

        self.play_selection_button.setEnabled(has_audio and has_selection)
        self.play_all_button.setEnabled(has_audio)
        self.stop_button.setEnabled(has_audio)
        self.loop_checkbox.setEnabled(has_audio)
        self.speed_combo.setEnabled(has_audio)
        self.zoom_in_button.setEnabled(has_audio)
        self.zoom_out_button.setEnabled(has_audio)
        self.zoom_sel_button.setEnabled(has_audio and has_selection)
        self.zoom_reset_button.setEnabled(has_audio)
        self.detect_events_button.setEnabled(has_audio and not self._is_loading)
        self.add_segment_button.setEnabled(has_audio and has_selection)
        self.save_segment_button.setEnabled(
            has_audio and (has_selection or has_segment_selected)
        )
        self.export_menu_button.setEnabled(has_audio)
        self.import_labels_button.setEnabled(has_audio)
        self.send_to_timeline_button.setEnabled(has_segments)
        self.rename_segment_button.setEnabled(has_segment_selected)
        self.remove_segment_button.setEnabled(has_segment_selected)
        self.clear_segments_button.setEnabled(has_segments)
        self.segments_header_label.setText(
            f"Segments ({len(self._segments)})" if self._segments else "Segments"
        )

        if self._is_loading:
            return
        if not has_audio:
            self.status_label.setText("No audio loaded.")
        elif has_selection:
            dur = self._selection[1] - self._selection[0]
            self.status_label.setText(f"Sel: {dur:.3f}s")
        else:
            self.status_label.setText(
                "Drag to select · Click to seek · Shift-click plays 1s · Wheel zooms."
            )

    def _sync_selection_limits(self) -> None:
        self._updating_selection_controls = True
        try:
            max_value = max(0.0, float(self._duration_sec))
            for spin in (self.selection_start_spin, self.selection_end_spin):
                spin.setRange(0.0, max_value)
        finally:
            self._updating_selection_controls = False

    def _set_selection(
        self,
        start_sec: float,
        end_sec: float,
        *,
        update_span: bool = True,
        update_metrics: bool = True,
    ) -> None:
        start = float(min(start_sec, end_sec))
        end = float(max(start_sec, end_sec))
        if self._duration_sec > 0.0:
            start = max(0.0, min(start, self._duration_sec))
            end = max(0.0, min(end, self._duration_sec))
        if end <= start:
            self._selection = None
        else:
            self._selection = (start, end)

        self._updating_selection_controls = True
        try:
            self.selection_start_spin.setValue(start)
            self.selection_end_spin.setValue(end)
        finally:
            self._updating_selection_controls = False

        if update_span:
            self.canvas.set_selection(self._selection)

        if update_metrics:
            self._update_metrics_readout()
        self._update_controls_state()

    def _on_canvas_selection_changing(self, xmin: float, xmax: float) -> None:
        self._set_selection(xmin, xmax, update_span=False, update_metrics=False)

    def _on_canvas_selection_changed(self, xmin: float, xmax: float) -> None:
        self._set_selection(xmin, xmax, update_span=False, update_metrics=True)

    def _on_selection_spin_changed(self) -> None:
        if self._updating_selection_controls:
            return
        start = float(self.selection_start_spin.value())
        end = float(self.selection_end_spin.value())
        self._set_selection(start, end)

    # ------------------------------------------------------------------ #
    # Live Acoustic Metrics Readout
    # ------------------------------------------------------------------ #
    def _current_band_filter_bounds(self) -> Tuple[Optional[float], Optional[float]]:
        if not self.bandpass_checkbox.isChecked():
            return None, None
        lo = float(self.freq_min_spin.value())
        hi = float(self.freq_max_spin.value())
        return (lo if lo > 0.0 else None), (hi if hi > lo else None)

    def current_metrics(self) -> Optional[AcousticMetrics]:
        """Compute acoustic metrics for the active selection (or entire clip)."""
        if self._mono_samples is None or self._sample_rate <= 0:
            return None
        fmin, fmax = self._current_band_filter_bounds()
        if self._selection is not None and self._selection[1] > self._selection[0]:
            start_s, end_s = self._selection
        else:
            start_s, end_s = 0.0, self._duration_sec
        return compute_acoustic_metrics(
            self._mono_samples,
            self._sample_rate,
            start_s=start_s,
            end_s=end_s,
            fmin_hz=fmin,
            fmax_hz=fmax,
        )

    def _update_metrics_readout(self) -> None:
        metrics = self.current_metrics()
        if metrics is None:
            self.metrics_label.setText("")
            return
        scope = "Sel" if self._selection else "Clip"
        parts = [
            f"{scope}: RMS {metrics.rms_dbfs:.1f} dBFS",
            f"Peak {metrics.peak_dbfs:.1f} dBFS",
            f"PeakF {format_frequency(metrics.dominant_freq_hz)}",
            f"Centroid {format_frequency(metrics.spectral_centroid_hz)}",
        ]
        if metrics.f0_hz is not None:
            parts.append(f"F0 {format_frequency(metrics.f0_hz)}")
        if metrics.snr_db is not None:
            parts.append(f"SNR {metrics.snr_db:.1f} dB")
        if metrics.clipping_ratio > 0.001:
            parts.append(f"Clip {metrics.clipping_ratio * 100.0:.1f}%")
        self.metrics_label.setText(" · ".join(parts))

    # ------------------------------------------------------------------ #
    # Playback (with Speed, Bandpass, USV Time-Expansion & Live Playhead)
    # ------------------------------------------------------------------ #
    def _selected_speed(self) -> float:
        val = self.speed_combo.currentData()
        try:
            return max(0.05, min(8.0, float(val)))
        except (TypeError, ValueError):
            return 1.0

    def _current_audio_slice(self, start_sec: float, end_sec: float) -> np.ndarray:
        if not self.audio_loader:
            return np.asarray([])
        slicer = getattr(self.audio_loader, "slice_seconds", None)
        if callable(slicer):
            return np.asarray(slicer(float(start_sec), float(end_sec)))
        sr = float(self.audio_loader.sample_rate)
        start = int(round(max(0.0, start_sec) * sr))
        end = int(round(max(0.0, end_sec) * sr))
        end = max(start, end)
        return self.audio_loader.audio_data[start:end]

    def _start_playhead_tracking(
        self,
        *,
        origin_s: float,
        end_s: float,
        speed: float,
        is_selection: bool,
    ) -> None:
        self._local_playback_active = True
        self._local_playback_generation = current_playback_generation()
        self._local_playback_origin_s = float(origin_s)
        self._local_playback_end_s = float(end_s)
        self._local_playback_speed = max(0.05, float(speed))
        self._local_playback_is_selection = bool(is_selection)
        self.canvas.set_playhead_time(origin_s)
        if not self._playhead_timer.isActive():
            self._playhead_timer.start()

    def _on_playhead_tick(self) -> None:
        if not self._local_playback_active:
            self._playhead_timer.stop()
            return
        gen = self._local_playback_generation
        elapsed = get_audio_playback_elapsed_sec(expected_generation=gen)
        if elapsed is not None:
            pos = self._local_playback_origin_s + elapsed * self._local_playback_speed
            self.canvas.set_playhead_time(min(pos, self._local_playback_end_s))
        if not is_audio_playing(expected_generation=gen):
            self._playhead_timer.stop()
            was_selection = self._local_playback_is_selection
            self._local_playback_active = False
            self._local_playback_generation = None
            if (
                was_selection
                and self.loop_checkbox.isChecked()
                and self._selection is not None
            ):
                self.play_selection()

    def _toggle_play_shortcut(self) -> None:
        focused = QtWidgets.QApplication.focusWidget()
        if isinstance(focused, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
            return
        if self._local_playback_active:
            self.stop_playback()
        elif self._selection is not None:
            self.play_selection()
        else:
            self.play_all()

    def play_selection(self) -> None:
        if not self.audio_loader or not self._selection:
            return
        start, end = self._selection
        samples = self._current_audio_slice(start, end)
        if samples.size == 0:
            return
        self.stop_playback()
        sr = int(self.audio_loader.sample_rate)
        speed = self._selected_speed()
        low_hz, high_hz = self._current_band_filter_bounds()
        needs_processing = (
            abs(speed - 1.0) > 1e-4
            or low_hz is not None
            or high_hz is not None
            or sr > 48_000
        )
        if needs_processing:
            play_buf, play_sr = prepare_playback_samples(
                samples, sr, speed=speed, low_hz=low_hz, high_hz=high_hz
            )
        else:
            play_buf, play_sr = samples, sr

        started = play_audio_buffer(play_buf, int(play_sr), blocking=False)
        if not started:
            self.status_label.setText("Audio playback unavailable.")
            return
        self._start_playhead_tracking(
            origin_s=start, end_s=end, speed=speed, is_selection=True
        )

    def play_all(self) -> None:
        if not self.audio_loader:
            return
        self.stop_playback()
        sr = int(self.audio_loader.sample_rate)
        speed = self._selected_speed()
        low_hz, high_hz = self._current_band_filter_bounds()
        needs_processing = (
            abs(speed - 1.0) > 1e-4
            or low_hz is not None
            or high_hz is not None
            or sr > 48_000
        )
        if not needs_processing:
            play_method = getattr(self.audio_loader, "play", None)
            if callable(play_method):
                try:
                    started = play_method(start_frame=0)
                except TypeError:
                    started = play_method()
                if started is False:
                    self.status_label.setText("Audio playback unavailable.")
                    return
                self._start_playhead_tracking(
                    origin_s=0.0,
                    end_s=self._duration_sec,
                    speed=1.0,
                    is_selection=False,
                )
                return
            play_buf, play_sr = self.audio_loader.audio_data, sr
        else:
            play_buf, play_sr = prepare_playback_samples(
                self.audio_loader.audio_data,
                sr,
                speed=speed,
                low_hz=low_hz,
                high_hz=high_hz,
            )

        started = play_audio_buffer(play_buf, int(play_sr), blocking=False)
        if not started:
            self.status_label.setText("Audio playback unavailable.")
            return
        self._start_playhead_tracking(
            origin_s=0.0,
            end_s=self._duration_sec,
            speed=speed,
            is_selection=False,
        )

    def stop_playback(self) -> None:
        self._local_playback_active = False
        self._local_playback_generation = None
        if self._playhead_timer.isActive():
            self._playhead_timer.stop()
        if self.audio_loader:
            stop_method = getattr(self.audio_loader, "stop", None)
            if callable(stop_method):
                stop_method()
            else:
                stop_audio_playback()
        else:
            stop_audio_playback()
        self.status_label.setText("")

    # ------------------------------------------------------------------ #
    # Event / Vocalization Detection
    # ------------------------------------------------------------------ #
    def open_event_detection_dialog(self) -> None:
        if self._mono_samples is None or self._sample_rate <= 0:
            return
        nyquist = 0.5 * float(self._sample_rate)
        dlg = EventDetectionDialog(
            nyquist_hz=nyquist,
            default_min_hz=float(self.freq_min_spin.value()),
            default_max_hz=float(self.freq_max_spin.value()),
            default_label=self.segment_label_edit.text().strip() or "vocalization",
            parent=self,
        )
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        self.run_event_detection(
            dlg.build_config(),
            replace_detected=dlg.replace_detected,
            synchronous=False,
        )

    def _cancel_detection_worker(self) -> None:
        self._detect_token += 1
        thread = self._detect_thread
        worker = self._detect_worker
        self._detect_thread = None
        self._detect_worker = None
        if worker is not None:
            with contextlib.suppress(Exception):
                worker.cancel()
        retire_thread(thread, worker, wait_ms=500)

    def run_event_detection(
        self,
        config: EventDetectionConfig,
        *,
        replace_detected: bool = True,
        synchronous: bool = False,
    ) -> List[AudioSegmentAnnotation]:
        """Run adaptive vocalization/event detection and populate the segments list."""
        if self._mono_samples is None or self._sample_rate <= 0:
            return []
        if synchronous:
            events = detect_acoustic_events(
                self._mono_samples, self._sample_rate, config=config
            )
            self._apply_detected_events(events, replace_detected=replace_detected)
            return events

        self._cancel_detection_worker()
        self._detect_token += 1
        token = self._detect_token
        self._pending_replace_detected = bool(replace_detected)
        self.detect_events_button.setEnabled(False)
        self.status_label.setText("Detecting acoustic events…")

        thread = configure_worker_thread_stack(QtCore.QThread())
        worker = _EventDetectionWorker(
            self._mono_samples, self._sample_rate, config, token
        )
        worker.moveToThread(thread)
        anchor_thread(thread, worker)
        thread.started.connect(worker.run, QtCore.Qt.QueuedConnection)
        worker.finished.connect(self._on_detection_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        self._detect_thread = thread
        self._detect_worker = worker
        thread.start()
        return []

    @QtCore.Slot(object, str, int)
    def _on_detection_finished(self, events: object, error: str, token: int) -> None:
        if int(token) != int(self._detect_token):
            return
        self._detect_thread = None
        self._detect_worker = None
        self._update_controls_state()
        if error:
            self.status_label.setText(f"Detection failed: {error}")
            return
        detected = list(events) if isinstance(events, list) else []
        self._apply_detected_events(
            detected,
            replace_detected=bool(getattr(self, "_pending_replace_detected", True)),
        )

    def _apply_detected_events(
        self,
        detected: Sequence[AudioSegmentAnnotation],
        *,
        replace_detected: bool = True,
    ) -> None:
        if replace_detected:
            kept = [s for s in self._segments if s.source != "detected"]
        else:
            kept = list(self._segments)
        merged = kept + list(detected)
        merged.sort(key=lambda s: (s.start_s, s.end_s))
        self._set_segments(merged)
        self.status_label.setText(f"Detected {len(detected)} event(s).")

    # ------------------------------------------------------------------ #
    # Segments Management
    # ------------------------------------------------------------------ #
    def segments(self) -> List[AudioSegmentAnnotation]:
        """Return a copy of all current labeled/detected audio segments."""
        return list(self._segments)

    def _format_segment(
        self,
        start: float,
        end: float,
        *,
        annotation: Optional[AudioSegmentAnnotation] = None,
    ) -> str:
        base = f"{start:.3f}s – {end:.3f}s"
        if annotation is None:
            return base
        lbl = annotation.label or "segment"
        dur = annotation.duration_s
        extra = ""
        if annotation.metrics is not None and annotation.metrics.dominant_freq_hz > 0:
            extra = f" · {format_frequency(annotation.metrics.dominant_freq_hz)}"
        tag = " [auto]" if annotation.source == "detected" else ""
        return f"{lbl}{tag}  {base} ({dur:.2f}s{extra})"

    def _rebuild_segments_list(self, *, select_index: int = -1) -> None:
        self.segments_list.blockSignals(True)
        try:
            self.segments_list.clear()
            for seg in self._segments:
                item = QtWidgets.QListWidgetItem(
                    self._format_segment(seg.start_s, seg.end_s, annotation=seg)
                )
                item.setData(Qt.UserRole, (float(seg.start_s), float(seg.end_s)))
                item.setData(_SEGMENT_ANNOTATION_ROLE, seg)
                if seg.metrics is not None:
                    item.setToolTip(
                        f"Label: {seg.label}\n"
                        f"Span: {seg.start_s:.3f}s – {seg.end_s:.3f}s ({seg.duration_s:.3f}s)\n"
                        f"RMS: {seg.metrics.rms_dbfs:.1f} dBFS · PeakF: {format_frequency(seg.metrics.dominant_freq_hz)}"
                    )
                self.segments_list.addItem(item)
            if 0 <= select_index < self.segments_list.count():
                self.segments_list.setCurrentRow(select_index)
        finally:
            self.segments_list.blockSignals(False)
        self._sync_canvas_segments()
        self._update_controls_state()

    def _set_segments(
        self,
        segments: Sequence[AudioSegmentAnnotation],
        *,
        select_index: int = -1,
    ) -> None:
        self._segments = list(segments)
        self._rebuild_segments_list(select_index=select_index)

    def _sync_canvas_segments(self) -> None:
        row = self.segments_list.currentRow()
        self.canvas.set_segments(self._segments, selected_index=row)

    def _on_segment_selected(self) -> None:
        items = self.segments_list.selectedItems()
        if not items:
            self._sync_canvas_segments()
            self._update_controls_state()
            return
        segment = items[0].data(Qt.UserRole)
        if not segment:
            self._sync_canvas_segments()
            self._update_controls_state()
            return
        start, end = segment
        self._set_selection(float(start), float(end))
        self._sync_canvas_segments()

    def _select_segment_by_index(self, idx: int) -> None:
        if 0 <= idx < self.segments_list.count():
            self.segments_list.setCurrentRow(idx)

    def _focus_and_play_segment(self, idx: int) -> None:
        if 0 <= idx < len(self._segments):
            self.segments_list.setCurrentRow(idx)
            self.zoom_to_selection()
            self.play_selection()

    def _on_segment_item_double_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        row = self.segments_list.row(item)
        if row >= 0:
            self._focus_and_play_segment(row)

    def add_segment_from_selection(
        self, label: Optional[str] = None, *, notes: str = ""
    ) -> Optional[AudioSegmentAnnotation]:
        if not self._selection:
            return None
        start, end = self._selection
        if end <= start:
            return None
        chosen_label = (
            str(label).strip()
            if isinstance(label, str) and label.strip()
            else (
                self.segment_label_edit.text().strip()
                or f"segment_{len(self._segments) + 1}"
            )
        )
        metrics = None
        if self._mono_samples is not None and self._sample_rate > 0:
            fmin, fmax = self._current_band_filter_bounds()
            metrics = compute_acoustic_metrics(
                self._mono_samples,
                self._sample_rate,
                start_s=start,
                end_s=end,
                fmin_hz=fmin,
                fmax_hz=fmax,
            )
        ann = AudioSegmentAnnotation(
            start_s=float(start),
            end_s=float(end),
            label=chosen_label,
            notes=str(notes or ""),
            source="manual",
            metrics=metrics,
        )
        self._segments.append(ann)
        self._segments.sort(key=lambda s: (s.start_s, s.end_s))
        new_idx = self._segments.index(ann)
        self._rebuild_segments_list(select_index=new_idx)
        return ann

    def rename_selected_segment(self) -> None:
        row = self.segments_list.currentRow()
        if row < 0 or row >= len(self._segments):
            return
        seg = self._segments[row]
        new_label, ok = QtWidgets.QInputDialog.getText(
            self,
            "Rename Segment",
            "Segment label:",
            text=seg.label,
        )
        if not ok or not new_label.strip():
            return
        updated = AudioSegmentAnnotation(
            start_s=seg.start_s,
            end_s=seg.end_s,
            label=new_label.strip(),
            notes=seg.notes,
            source=seg.source,
            fmin_hz=seg.fmin_hz,
            fmax_hz=seg.fmax_hz,
            metrics=seg.metrics,
        )
        self._segments[row] = updated
        self._rebuild_segments_list(select_index=row)

    def remove_selected_segment(self) -> None:
        row = self.segments_list.currentRow()
        if row < 0 or row >= len(self._segments):
            return
        self._segments.pop(row)
        self._rebuild_segments_list()

    def clear_segments(self) -> None:
        self._segments.clear()
        self.segments_list.clear()
        self._sync_canvas_segments()
        self._update_controls_state()

    # ------------------------------------------------------------------ #
    # Saving, Export, Import & Timeline Integration
    # ------------------------------------------------------------------ #
    def save_selected_or_current_segment(self) -> None:
        segment = None
        items = self.segments_list.selectedItems()
        if items:
            segment = items[0].data(Qt.UserRole)
        if not segment and self._selection:
            segment = self._selection
        if not segment or not self.audio_loader:
            return

        start, end = map(float, segment)
        if end <= start:
            return

        default_base = (
            Path(self.audio_path).with_suffix("")
            if self.audio_path
            else Path.home() / "audio"
        )
        default_name = (
            f"{default_base.name}_segment_{int(start * 1000)}_{int(end * 1000)}.wav"
        )
        default_path = str(default_base.with_name(default_name))
        save_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Audio Segment",
            default_path,
            "WAV (*.wav);;FLAC (*.flac);;OGG (*.ogg);;All Files (*.*)",
        )
        save_path = str(save_path)
        if not save_path:
            return

        samples = self._current_audio_slice(start, end)
        if samples.size == 0:
            return

        try:
            write_audio_file_atomic(
                save_path, samples, int(self.audio_loader.sample_rate)
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Save Segment",
                f"Failed to save segment:\n{exc}",
            )
            return

        self.status_label.setText(f"Saved: {Path(save_path).name}")

    def _default_export_stem(self) -> Path:
        if self.audio_path:
            return Path(self.audio_path).with_suffix("")
        return Path.home() / "audio_analysis"

    def export_segments_csv_dialog(self) -> None:
        if not self._segments:
            QtWidgets.QMessageBox.information(
                self, "Export Segments CSV", "Add or detect at least one segment first."
            )
            return
        default_path = f"{self._default_export_stem()}_segments.csv"
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Audio Segments CSV", default_path, "CSV (*.csv)"
        )
        if not chosen:
            return
        try:
            export_segments_csv(self._segments, chosen, fps=self._fps)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export CSV", f"Failed to export CSV:\n{exc}"
            )
            return
        self.status_label.setText(f"Exported: {Path(chosen).name}")

    def export_audacity_labels_dialog(self) -> None:
        if not self._segments:
            QtWidgets.QMessageBox.information(
                self,
                "Export Audacity Labels",
                "Add or detect at least one segment first.",
            )
            return
        default_path = f"{self._default_export_stem()}_labels.txt"
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Audacity Label Track",
            default_path,
            "Audacity Labels (*.txt)",
        )
        if not chosen:
            return
        try:
            export_segments_audacity_labels(self._segments, chosen)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export Labels", f"Failed to export labels:\n{exc}"
            )
            return
        self.status_label.setText(f"Exported: {Path(chosen).name}")

    def build_analysis_summary(self) -> AudioAnalysisSummary:
        overall = (
            compute_acoustic_metrics(self._mono_samples, self._sample_rate)
            if self._mono_samples is not None and self._sample_rate > 0
            else None
        )
        ch = int(getattr(self.audio_loader, "num_channels", 1) or 1)
        return AudioAnalysisSummary(
            source_path=self.audio_path,
            sample_rate=self._sample_rate,
            duration_s=self._duration_sec,
            num_samples=int(self._mono_samples.shape[0])
            if self._mono_samples is not None
            else 0,
            num_channels=ch,
            overall_metrics=overall,
            segments=tuple(self._segments),
        )

    def export_analysis_json_dialog(self) -> None:
        if self._mono_samples is None or self._sample_rate <= 0:
            return
        default_path = f"{self._default_export_stem()}_audio_analysis.json"
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Audio Analysis JSON", default_path, "JSON (*.json)"
        )
        if not chosen:
            return
        try:
            export_analysis_json(self.build_analysis_summary(), chosen, fps=self._fps)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Export JSON", f"Failed to export JSON:\n{exc}"
            )
            return
        self.status_label.setText(f"Exported: {Path(chosen).name}")

    def export_all_segment_clips_dialog(self) -> None:
        if not self._segments or self._mono_samples is None or self._sample_rate <= 0:
            QtWidgets.QMessageBox.information(
                self,
                "Batch Export Segments",
                "Add or detect at least one segment first.",
            )
            return
        start_dir = (
            str(Path(self.audio_path).parent) if self.audio_path else str(Path.home())
        )
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose Folder for Exported Segment Clips", start_dir
        )
        if not out_dir:
            return
        try:
            written = export_segment_clips(
                self._mono_samples,
                self._sample_rate,
                self._segments,
                out_dir,
                prefix=self._default_export_stem().name,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Batch Export", f"Failed to export clips:\n{exc}"
            )
            return
        self.status_label.setText(f"Exported {len(written)} clip(s).")

    def export_spectrogram_png_dialog(self) -> None:
        if not self.canvas.has_audio:
            return
        default_path = f"{self._default_export_stem()}_spectrogram.png"
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Spectrogram Image", default_path, "PNG Image (*.png)"
        )
        if not chosen:
            return
        if not self.canvas.save_png(chosen):
            QtWidgets.QMessageBox.warning(
                self, "Save Image", "Unable to render spectrogram PNG."
            )
            return
        self.status_label.setText(f"Saved: {Path(chosen).name}")

    def import_labels_dialog(self) -> None:
        start_dir = (
            str(Path(self.audio_path).parent) if self.audio_path else str(Path.home())
        )
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Import Audio Labels",
            start_dir,
            "Label Files (*.txt *.json);;Audacity Labels (*.txt);;Analysis JSON (*.json);;All Files (*.*)",
        )
        if not chosen:
            return
        try:
            if Path(chosen).suffix.lower() == ".json":
                loaded = import_segments_json(
                    chosen, duration_s=self._duration_sec or None
                )
            else:
                loaded = import_segments_audacity_labels(
                    chosen, duration_s=self._duration_sec or None
                )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Import Labels", f"Failed to import labels:\n{exc}"
            )
            return

        # Enrich imported segments with acoustic metrics when audio is loaded
        enriched: List[AudioSegmentAnnotation] = []
        for seg in loaded:
            metrics = (
                compute_acoustic_metrics(
                    self._mono_samples,
                    self._sample_rate,
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                )
                if self._mono_samples is not None and self._sample_rate > 0
                else None
            )
            enriched.append(
                AudioSegmentAnnotation(
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                    label=seg.label,
                    notes=seg.notes,
                    source=seg.source,
                    fmin_hz=seg.fmin_hz,
                    fmax_hz=seg.fmax_hz,
                    metrics=metrics,
                )
            )
        combined = self._segments + enriched
        combined.sort(key=lambda s: (s.start_s, s.end_s))
        self._set_segments(combined)
        self.status_label.setText(f"Imported {len(enriched)} segment(s).")

    def send_segments_to_timeline(self) -> None:
        if not self._segments:
            return
        self.segmentsExportToBehaviorRequested.emit(list(self._segments))

    # ------------------------------------------------------------------ #
    # 1-Second Preview & Legacy Event Compatibility
    # ------------------------------------------------------------------ #
    def _preview_1s_at(self, time_s: float) -> None:
        if not self.audio_loader:
            return
        start_sec = max(0.0, float(time_s))
        end_sec = start_sec + 1.0
        if self._duration_sec > 0.0:
            start_sec = min(start_sec, self._duration_sec)
            end_sec = min(self._duration_sec, end_sec)
        self._set_selection(start_sec, end_sec)
        self.play_selection()

    @staticmethod
    def _is_left_mouse_button(button) -> bool:
        if button is None:
            return False
        if button == 1 or button == Qt.LeftButton:
            return True
        return getattr(button, "value", None) == 1

    def _on_canvas_press(self, event) -> None:
        """Backward-compatible handler for synthetic click events in tests."""
        if not self._is_left_mouse_button(getattr(event, "button", None)):
            return
        if not self.audio_loader:
            return
        if getattr(event, "xdata", None) is None:
            return
        self._mouse_down_xdata = float(event.xdata)

    def _on_canvas_release(self, event) -> None:
        """Backward-compatible handler for synthetic click events in tests."""
        if not self._is_left_mouse_button(getattr(event, "button", None)):
            return
        if not self.audio_loader:
            return
        xdata = getattr(event, "xdata", None)
        if xdata is None or self._mouse_down_xdata is None:
            self._mouse_down_xdata = None
            return

        x_up = float(xdata)
        x_down = float(self._mouse_down_xdata)
        self._mouse_down_xdata = None

        if abs(x_up - x_down) > self.CLICK_DRAG_THRESHOLD_SEC:
            return
        if not math.isfinite(x_up):
            return
        self._preview_1s_at(x_up)

    def closeEvent(self, event) -> None:
        self._cancel_detection_worker()
        self.stop_playback()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    path = sys.argv[1] if len(sys.argv) > 1 else ""
    widget = AudioWidget(path)
    widget.show()
    sys.exit(app.exec_())
