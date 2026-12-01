from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets


def _discover_companion_tracking_csv(video_path: str | Path) -> Optional[str]:
    """Return a companion *_tracking.csv or *_tracked.csv for *video_path* if present."""
    vp = Path(video_path).expanduser()
    if not vp.is_file():
        return None
    for suffix in ("_tracking.csv", "_tracked.csv"):
        candidate = vp.with_name(f"{vp.stem}{suffix}")
        if candidate.is_file():
            return str(candidate)
    return None


class QualityControlDialog(QtWidgets.QDialog):
    """Dialog to configure tracking CSV to LabelMe frame conversion for visual QC."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        initial_video_file: Optional[str | Path] = None,
        initial_tracking_results: Optional[str | Path] = None,
        initial_output_dir: Optional[str | Path] = None,
        default_output_suffix: str = "_pred_res",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Quality Control — Convert Tracking Results to LabelMe")
        self.setMinimumWidth(560)

        self.video_file: Optional[str] = None
        self.tracking_results: Optional[str] = None
        self.output_dir: Optional[str] = None
        self.skip_num_frames: int = 30
        self.score_threshold: float = 0.01
        self.keypoint_area_threshold: int = 265
        self.key_frames: bool = False
        self.swap_left_right: bool = False
        self._default_output_suffix: str = str(default_output_suffix or "_pred_res")
        self._syncing_skip_controls: bool = False

        self._build_ui()

        if initial_video_file:
            v_str = str(Path(initial_video_file).expanduser())
            self.inputVideoFileLineEdit.setText(v_str)
            if not initial_tracking_results:
                discovered = _discover_companion_tracking_csv(v_str)
                if discovered:
                    self.inputFileLineEdit.setText(discovered)
        if initial_tracking_results:
            self.inputFileLineEdit.setText(
                str(Path(initial_tracking_results).expanduser())
            )
        if initial_output_dir:
            self.outputDirLineEdit.setText(str(Path(initial_output_dir).expanduser()))
        self._update_output_placeholder()

    def _build_ui(self) -> None:
        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setContentsMargins(12, 12, 12, 12)
        vbox.setSpacing(10)

        intro = QtWidgets.QLabel(
            "Sample predicted tracking results onto video frames and export LabelMe "
            "JSON pairs so you can inspect, correct, and re-train on hard frames.",
            self,
        )
        intro.setWordWrap(True)
        vbox.addWidget(intro)

        # Video input group (attribute names preserved for compatibility)
        self.groupBoxVideoFiles = QtWidgets.QGroupBox("Video file", self)
        video_hbox = QtWidgets.QHBoxLayout(self.groupBoxVideoFiles)
        self.inputVideoFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputVideoFileLineEdit.setPlaceholderText("Select source video file…")
        self.inputVideoFileLineEdit.textChanged.connect(self._on_video_text_changed)
        self.inputVideoFileButton = QtWidgets.QPushButton("Browse…", self)
        self.inputVideoFileButton.clicked.connect(self.onInputVideoFileButtonClicked)
        video_hbox.addWidget(self.inputVideoFileLineEdit, 1)
        video_hbox.addWidget(self.inputVideoFileButton)
        vbox.addWidget(self.groupBoxVideoFiles)

        # Tracking CSV group
        self.groupBoxFiles = QtWidgets.QGroupBox("Tracking results CSV file", self)
        csv_hbox = QtWidgets.QHBoxLayout(self.groupBoxFiles)
        self.inputFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputFileLineEdit.setPlaceholderText(
            "Select *_tracking.csv or *_tracked.csv…"
        )
        self.inputFileLineEdit.textChanged.connect(self._on_tracking_text_changed)
        self.inputFileButton = QtWidgets.QPushButton("Browse…", self)
        self.inputFileButton.clicked.connect(self.onInputFileButtonClicked)
        csv_hbox.addWidget(self.inputFileLineEdit, 1)
        csv_hbox.addWidget(self.inputFileButton)
        vbox.addWidget(self.groupBoxFiles)

        # Optional output directory
        out_group = QtWidgets.QGroupBox("Output folder (optional)", self)
        out_hbox = QtWidgets.QHBoxLayout(out_group)
        self.outputDirLineEdit = QtWidgets.QLineEdit(self)
        self.outputDirLineEdit.setPlaceholderText(
            "Defaults to <video_stem>_pred_res next to video"
        )
        self.outputDirLineEdit.textChanged.connect(
            lambda txt: setattr(self, "output_dir", txt.strip() or None)
        )
        self.outputDirButton = QtWidgets.QPushButton("Browse…", self)
        self.outputDirButton.clicked.connect(self._on_output_dir_button_clicked)
        out_hbox.addWidget(self.outputDirLineEdit, 1)
        out_hbox.addWidget(self.outputDirButton)
        vbox.addWidget(out_group)

        # Frame sampling controls
        sample_group = QtWidgets.QGroupBox("Frame sampling & export options", self)
        sample_vbox = QtWidgets.QVBoxLayout(sample_group)
        sample_vbox.setSpacing(6)

        self.label1 = QtWidgets.QLabel(
            f"Export every {self.skip_num_frames} frames (default={self.skip_num_frames})",
            self,
        )
        sample_vbox.addWidget(self.label1)

        skip_row = QtWidgets.QHBoxLayout()
        skip_row.addWidget(QtWidgets.QLabel("Frame interval:", self))
        self.framesLineEdit = QtWidgets.QLineEdit(self)
        self.framesLineEdit.setText(str(self.skip_num_frames))
        self.framesLineEdit.setMaximumWidth(90)
        self.framesLineEdit.setValidator(QtGui.QIntValidator(1, 2_147_483_647, self))
        self.framesLineEdit.setInputMethodHints(QtCore.Qt.ImhDigitsOnly)
        self.framesLineEdit.textChanged.connect(self.onFramesTextChanged)
        skip_row.addWidget(self.framesLineEdit)

        self.slider = self._create_slider()
        skip_row.addWidget(self.slider, 1)
        sample_vbox.addLayout(skip_row)

        opts_row = QtWidgets.QHBoxLayout()
        opts_row.addWidget(QtWidgets.QLabel("Min score:", self))
        self.scoreThresholdSpin = QtWidgets.QDoubleSpinBox(self)
        self.scoreThresholdSpin.setRange(0.0, 1.0)
        self.scoreThresholdSpin.setSingleStep(0.05)
        self.scoreThresholdSpin.setDecimals(2)
        self.scoreThresholdSpin.setValue(self.score_threshold)
        self.scoreThresholdSpin.valueChanged.connect(
            lambda val: setattr(self, "score_threshold", float(val))
        )
        opts_row.addWidget(self.scoreThresholdSpin)

        opts_row.addSpacing(10)
        opts_row.addWidget(QtWidgets.QLabel("Keypoint area threshold (px²):", self))
        self.keypointAreaSpin = QtWidgets.QSpinBox(self)
        self.keypointAreaSpin.setRange(0, 100_000)
        self.keypointAreaSpin.setSingleStep(16)
        self.keypointAreaSpin.setValue(self.keypoint_area_threshold)
        self.keypointAreaSpin.setToolTip(
            "Masks smaller than this area are converted to point shapes instead of polygons"
        )
        self.keypointAreaSpin.valueChanged.connect(
            lambda val: setattr(self, "keypoint_area_threshold", int(val))
        )
        opts_row.addWidget(self.keypointAreaSpin)
        opts_row.addStretch(1)
        sample_vbox.addLayout(opts_row)

        flags_row = QtWidgets.QHBoxLayout()
        self.keyFramesCheckBox = QtWidgets.QCheckBox(
            "Sample every Nth detected frame (key-frame index)", self
        )
        self.keyFramesCheckBox.setChecked(self.key_frames)
        self.keyFramesCheckBox.toggled.connect(
            lambda checked: setattr(self, "key_frames", bool(checked))
        )
        self.swapLeftRightCheckBox = QtWidgets.QCheckBox(
            "Swap Left/Right labels by arena half", self
        )
        self.swapLeftRightCheckBox.setChecked(self.swap_left_right)
        self.swapLeftRightCheckBox.setToolTip(
            "Off by default so existing Left/Right labels are preserved unchanged"
        )
        self.swapLeftRightCheckBox.toggled.connect(
            lambda checked: setattr(self, "swap_left_right", bool(checked))
        )
        flags_row.addWidget(self.keyFramesCheckBox)
        flags_row.addWidget(self.swapLeftRightCheckBox)
        flags_row.addStretch(1)
        sample_vbox.addLayout(flags_row)

        vbox.addWidget(sample_group)

        self.validation_label = QtWidgets.QLabel("", self)
        self.validation_label.setWordWrap(True)
        self.validation_label.setVisible(False)
        vbox.addWidget(self.validation_label)

        qbtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonbox = QtWidgets.QDialogButtonBox(qbtn, self)
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)
        vbox.addWidget(self.buttonbox)

    def _create_slider(self) -> QtWidgets.QSlider:
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        slider.setMinimum(1)
        slider.setMaximum(1000)
        slider.setSingleStep(1)
        slider.setPageStep(30)
        slider.setValue(int(self.skip_num_frames))
        slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        slider.setTickInterval(100)
        slider.valueChanged.connect(self.onSliderChange)
        return slider

    def _update_output_placeholder(self) -> None:
        if self.video_file:
            default_out = (
                f"{Path(self.video_file).with_suffix('')}{self._default_output_suffix}"
            )
            self.outputDirLineEdit.setPlaceholderText(f"Default: {default_out}")
        else:
            self.outputDirLineEdit.setPlaceholderText(
                f"Defaults to <video_stem>{self._default_output_suffix} next to video"
            )

    def _on_video_text_changed(self, txt: str) -> None:
        self.video_file = txt.strip() or None
        self._update_output_placeholder()
        self.validation_label.setVisible(False)

    def _on_tracking_text_changed(self, txt: str) -> None:
        self.tracking_results = txt.strip() or None
        self.validation_label.setVisible(False)

    def _start_dir(self, preferred: Optional[str] = None) -> str:
        for candidate in (preferred, self.video_file, self.tracking_results):
            if candidate:
                p = Path(candidate).expanduser()
                if p.is_dir():
                    return str(p)
                if p.parent.is_dir():
                    return str(p.parent)
        return str(Path.cwd())

    def onInputVideoFileButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open video file",
            directory=self._start_dir(self.video_file),
            filter="Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if selected:
            self.video_file = selected
            self.inputVideoFileLineEdit.setText(selected)
            if not self.tracking_results:
                discovered = _discover_companion_tracking_csv(selected)
                if discovered:
                    self.inputFileLineEdit.setText(discovered)

    def onInputFileButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open tracking results CSV file",
            directory=self._start_dir(self.tracking_results),
            filter="CSV Files (*.csv);;All Files (*)",
        )
        if selected:
            self.tracking_results = selected
            self.inputFileLineEdit.setText(selected)

    def _on_output_dir_button_clicked(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder for LabelMe Frames",
            self._start_dir(self.output_dir),
        )
        if selected:
            self.output_dir = selected
            self.outputDirLineEdit.setText(selected)

    def onSliderChange(self, position: int) -> None:
        if self._syncing_skip_controls:
            return
        self._syncing_skip_controls = True
        try:
            self.skip_num_frames = (
                max(1, int(position)) if position and str(position).isdigit() else 1
            )
            self.framesLineEdit.setText(str(self.skip_num_frames))
            self.label1.setText(f"Export every {self.skip_num_frames} frames.")
        finally:
            self._syncing_skip_controls = False

    def onFramesTextChanged(self, text: str) -> None:
        if self._syncing_skip_controls:
            return
        cleaned = str(text or "").strip()
        if not cleaned.isdigit():
            return
        value = max(1, int(cleaned))
        self._syncing_skip_controls = True
        try:
            self.skip_num_frames = value
            if 1 <= value <= self.slider.maximum():
                self.slider.setValue(value)
            self.label1.setText(f"Export every {self.skip_num_frames} frames.")
        finally:
            self._syncing_skip_controls = False

    def validate_inputs(self) -> Optional[str]:
        if not self.video_file:
            return "Please select a video file."
        if not Path(self.video_file).expanduser().is_file():
            return f"Video file not found: {self.video_file}"
        if not self.tracking_results:
            return "Please select a tracking results CSV file."
        if not Path(self.tracking_results).expanduser().is_file():
            return f"Tracking CSV not found: {self.tracking_results}"
        return None

    def accept(self) -> None:  # noqa: N802
        err = self.validate_inputs()
        if err:
            self.validation_label.setText(err)
            self.validation_label.setStyleSheet("color: #dc2626; font-weight: 600;")
            self.validation_label.setVisible(True)
            return
        super().accept()
