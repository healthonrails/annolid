from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtWidgets

_VIDEO_FILE_FILTER = (
    "Video Files (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.mpg *.mpeg);;All Files (*)"
)
_CSV_FILE_FILTER = "CSV Files (*.csv);;All Files (*)"
_JSON_FILE_FILTER = "JSON Files (*.json);;All Files (*)"
_MODEL_FILE_FILTER = "Model Checkpoints (*.pt *.pth *.ckpt);;All Files (*)"


@dataclass(frozen=True)
class Glitter2DialogConfig:
    """Validated user configuration collected from ``Glitter2Dialog``."""

    video_file: str
    tracking_results: str
    out_nix_csv_file: Optional[str] = None
    zone_info_json: Optional[str] = None
    score_threshold: float = 0.15
    motion_threshold: float = 0.0
    pretrained_model: Optional[str] = None
    subject_names: Optional[str] = None
    behaviors: Optional[str] = None
    overlay_mask: bool = True
    write_video: bool = True
    swap_left_right: bool = True


class Glitter2Dialog(QtWidgets.QDialog):
    """Dialog for configuring Glitter2 NIX CSV export and dense motion analysis."""

    def __init__(
        self,
        parent=None,
        *,
        initial_video_file: Optional[str | Path] = None,
        initial_tracking_results: Optional[str | Path] = None,
        initial_zone_info: Optional[str | Path] = None,
        initial_out_nix_csv: Optional[str | Path] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Convert to Glitter2 NIX Format")
        self.setMinimumWidth(560)

        self.video_file: Optional[str] = None
        self.tracking_results: Optional[str] = None
        self.out_nix_csv_file: Optional[str] = None
        self.zone_info_json: Optional[str] = None
        self.score_threshold: float = 0.15
        self.motion_threshold: float = 0.0
        self.pretrained_model: Optional[str] = None
        self.subject_names: Optional[str] = None
        self.behaviors: Optional[str] = None
        self.overlay_mask: bool = True
        self.write_video: bool = True
        self.swap_left_right: bool = True

        self._syncing_score = False
        self._syncing_motion = False

        self._init_controls()
        self._build_layout()
        self._apply_initial_paths(
            initial_video_file=initial_video_file,
            initial_tracking_results=initial_tracking_results,
            initial_zone_info=initial_zone_info,
            initial_out_nix_csv=initial_out_nix_csv,
        )

    def _init_controls(self) -> None:
        qbtn = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        self.buttonbox = QtWidgets.QDialogButtonBox(qbtn, self)
        self.buttonbox.accepted.connect(self.accept)
        self.buttonbox.rejected.connect(self.reject)

        self.groupBoxVideoFiles = QtWidgets.QGroupBox("Video file", self)
        self.inputVideoFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputVideoFileLineEdit.setPlaceholderText("Select source video file…")
        self.inputVideoFileLineEdit.textChanged.connect(self._on_video_text_changed)
        self.inputVideoFileButton = QtWidgets.QPushButton("Browse…", self)
        self.inputVideoFileButton.clicked.connect(self.onInputVideoFileButtonClicked)
        video_layout = QtWidgets.QHBoxLayout()
        video_layout.addWidget(self.inputVideoFileLineEdit)
        video_layout.addWidget(self.inputVideoFileButton)
        self.groupBoxVideoFiles.setLayout(video_layout)

        self.groupBoxFiles = QtWidgets.QGroupBox("Tracking results CSV file", self)
        self.inputFileLineEdit = QtWidgets.QLineEdit(self)
        self.inputFileLineEdit.setPlaceholderText(
            "Select Annolid tracking results CSV…"
        )
        self.inputFileLineEdit.textChanged.connect(self._on_tracking_text_changed)
        self.inputFileButton = QtWidgets.QPushButton("Browse…", self)
        self.inputFileButton.clicked.connect(self.onInputFileButtonClicked)
        tracking_layout = QtWidgets.QHBoxLayout()
        tracking_layout.addWidget(self.inputFileLineEdit)
        tracking_layout.addWidget(self.inputFileButton)
        self.groupBoxFiles.setLayout(tracking_layout)

        self.groupBoxOutputCsv = QtWidgets.QGroupBox(
            "Output Glitter2 NIX CSV (Optional)", self
        )
        self.outputNixCsvLineEdit = QtWidgets.QLineEdit(self)
        self.outputNixCsvLineEdit.setPlaceholderText(
            "Defaults to <tracking_stem>_nix.csv"
        )
        self.outputNixCsvLineEdit.textChanged.connect(self._on_output_csv_text_changed)
        self.outputNixCsvButton = QtWidgets.QPushButton("Save As…", self)
        self.outputNixCsvButton.clicked.connect(self.onOutputNixCsvButtonClicked)
        out_csv_layout = QtWidgets.QHBoxLayout()
        out_csv_layout.addWidget(self.outputNixCsvLineEdit)
        out_csv_layout.addWidget(self.outputNixCsvButton)
        self.groupBoxOutputCsv.setLayout(out_csv_layout)

        self.label1 = QtWidgets.QLabel(
            f"Class score threshold (default={self.score_threshold:.2f})", self
        )
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.slider.setMinimum(0)
        self.slider.setMaximum(100)
        self.slider.setValue(int(round(self.score_threshold * 100)))
        self.slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.slider.setTickInterval(10)
        self.slider.valueChanged.connect(self.onSliderChange)

        self.score_spinbox = QtWidgets.QDoubleSpinBox(self)
        self.score_spinbox.setRange(0.0, 1.0)
        self.score_spinbox.setDecimals(2)
        self.score_spinbox.setSingleStep(0.01)
        self.score_spinbox.setValue(self.score_threshold)
        self.score_spinbox.valueChanged.connect(self._on_score_spinbox_changed)

        self.label2 = QtWidgets.QLabel(
            f"Motion threshold for freezing analysis (default={self.motion_threshold:.2f}, 0 disables)",
            self,
        )
        self.motion_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.motion_slider.setMinimum(0)
        self.motion_slider.setMaximum(100)
        self.motion_slider.setValue(int(round(self.motion_threshold * 100)))
        self.motion_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.motion_slider.setTickInterval(10)
        self.motion_slider.valueChanged.connect(self.onMotionSliderChange)

        self.motion_spinbox = QtWidgets.QDoubleSpinBox(self)
        self.motion_spinbox.setRange(0.0, 1.0)
        self.motion_spinbox.setDecimals(2)
        self.motion_spinbox.setSingleStep(0.01)
        self.motion_spinbox.setValue(self.motion_threshold)
        self.motion_spinbox.valueChanged.connect(self._on_motion_spinbox_changed)

        self.groupSubjectNames = QtWidgets.QGroupBox(
            "Subject names (comma-separated, Optional)", self
        )
        self.subjectNamesLineEdit = QtWidgets.QLineEdit(self)
        self.subjectNamesLineEdit.setPlaceholderText("mouse_01,mouse_02,…")
        self.subjectNamesLineEdit.textChanged.connect(self._on_subject_text_changed)
        self.subjectNamesLineEdit.editingFinished.connect(
            self.onSubjectLineEditingFinished
        )
        subject_layout = QtWidgets.QHBoxLayout()
        subject_layout.addWidget(self.subjectNamesLineEdit)
        self.groupSubjectNames.setLayout(subject_layout)

        self.groupBehaviorNames = QtWidgets.QGroupBox(
            "Behavior names (comma-separated, Optional)", self
        )
        self.behaviorNamesLineEdit = QtWidgets.QLineEdit(self)
        self.behaviorNamesLineEdit.setPlaceholderText("grooming,rearing,…")
        self.behaviorNamesLineEdit.textChanged.connect(self._on_behavior_text_changed)
        self.behaviorNamesLineEdit.editingFinished.connect(
            self.onBehaviorNamesFinishedEditing
        )
        behavior_layout = QtWidgets.QHBoxLayout()
        behavior_layout.addWidget(self.behaviorNamesLineEdit)
        self.groupBehaviorNames.setLayout(behavior_layout)

        self.groupBoxZoneFiles = QtWidgets.QGroupBox(
            "Zone info JSON file or polygon coordinates (Optional)", self
        )
        self.inputZoneInfoLineEdit = QtWidgets.QLineEdit(self)
        self.inputZoneInfoLineEdit.setPlaceholderText(
            "Optional LabelMe zone JSON file…"
        )
        self.inputZoneInfoLineEdit.textChanged.connect(self._on_zone_text_changed)
        self.inputZoneInfoButton = QtWidgets.QPushButton("Browse…", self)
        self.inputZoneInfoButton.clicked.connect(self.onInputZoneInfoButtonClicked)
        zone_layout = QtWidgets.QHBoxLayout()
        zone_layout.addWidget(self.inputZoneInfoLineEdit)
        zone_layout.addWidget(self.inputZoneInfoButton)
        self.groupBoxZoneFiles.setLayout(zone_layout)

        self.groupBoxPretrainedModelFiles = QtWidgets.QGroupBox(
            "Pretrained motion model checkpoint (Optional)", self
        )
        self.pretrainedModelLineEdit = QtWidgets.QLineEdit(self)
        self.pretrainedModelLineEdit.setPlaceholderText(
            "Optional PyTorch deformation model (.pt/.pth)…"
        )
        self.pretrainedModelLineEdit.textChanged.connect(self._on_model_text_changed)
        self.pretrainedModelButton = QtWidgets.QPushButton("Browse…", self)
        self.pretrainedModelButton.clicked.connect(self.onPretrainedModelButtonClicked)
        model_layout = QtWidgets.QHBoxLayout()
        model_layout.addWidget(self.pretrainedModelLineEdit)
        model_layout.addWidget(self.pretrainedModelButton)
        self.groupBoxPretrainedModelFiles.setLayout(model_layout)

        self.groupBoxOptions = QtWidgets.QGroupBox("Export options", self)
        self.writeVideoCheckBox = QtWidgets.QCheckBox(
            "Render annotated tracked video (*_tracked.mp4)", self
        )
        self.writeVideoCheckBox.setChecked(self.write_video)
        self.writeVideoCheckBox.toggled.connect(self._on_write_video_toggled)

        self.overlayMaskCheckBox = QtWidgets.QCheckBox(
            "Overlay segmentation masks on tracked video", self
        )
        self.overlayMaskCheckBox.setChecked(self.overlay_mask)
        self.overlayMaskCheckBox.toggled.connect(self._on_overlay_mask_toggled)

        self.swapLeftRightCheckBox = QtWidgets.QCheckBox(
            "Auto-swap Left/Right labels across video horizontal midpoint", self
        )
        self.swapLeftRightCheckBox.setChecked(self.swap_left_right)
        self.swapLeftRightCheckBox.toggled.connect(self._on_swap_left_right_toggled)

        options_layout = QtWidgets.QVBoxLayout()
        options_layout.addWidget(self.writeVideoCheckBox)
        options_layout.addWidget(self.overlayMaskCheckBox)
        options_layout.addWidget(self.swapLeftRightCheckBox)
        self.groupBoxOptions.setLayout(options_layout)

    def _build_layout(self) -> None:
        vbox = QtWidgets.QVBoxLayout()
        vbox.addWidget(self.groupBoxVideoFiles)
        vbox.addWidget(self.groupBoxFiles)
        vbox.addWidget(self.groupBoxOutputCsv)

        vbox.addWidget(self.label1)
        score_row = QtWidgets.QHBoxLayout()
        score_row.addWidget(self.slider, stretch=1)
        score_row.addWidget(self.score_spinbox)
        vbox.addLayout(score_row)

        vbox.addWidget(self.groupSubjectNames)
        vbox.addWidget(self.groupBehaviorNames)

        vbox.addWidget(self.label2)
        motion_row = QtWidgets.QHBoxLayout()
        motion_row.addWidget(self.motion_slider, stretch=1)
        motion_row.addWidget(self.motion_spinbox)
        vbox.addLayout(motion_row)

        vbox.addWidget(self.groupBoxZoneFiles)
        vbox.addWidget(self.groupBoxPretrainedModelFiles)
        vbox.addWidget(self.groupBoxOptions)
        vbox.addWidget(self.buttonbox)
        self.setLayout(vbox)

    def _apply_initial_paths(
        self,
        *,
        initial_video_file: Optional[str | Path],
        initial_tracking_results: Optional[str | Path],
        initial_zone_info: Optional[str | Path],
        initial_out_nix_csv: Optional[str | Path],
    ) -> None:
        if initial_video_file:
            video_str = str(initial_video_file).strip()
            if video_str:
                self.inputVideoFileLineEdit.setText(video_str)
        if initial_tracking_results:
            tracking_str = str(initial_tracking_results).strip()
            if tracking_str:
                self.inputFileLineEdit.setText(tracking_str)
        if initial_zone_info:
            zone_str = str(initial_zone_info).strip()
            if zone_str:
                self.inputZoneInfoLineEdit.setText(zone_str)
        if initial_out_nix_csv:
            out_str = str(initial_out_nix_csv).strip()
            if out_str:
                self.outputNixCsvLineEdit.setText(out_str)
        if self.video_file:
            self._suggest_companion_files(self.video_file)

    def _start_directory(self, preferred_path: Optional[str] = None) -> str:
        for candidate in (
            preferred_path,
            self.tracking_results,
            self.video_file,
            self.zone_info_json,
        ):
            if not candidate:
                continue
            path = Path(candidate)
            if path.is_dir():
                return str(path)
            if path.parent.exists():
                return str(path.parent)
        return str(Path.cwd())

    def _suggest_companion_files(self, video_path_str: str) -> None:
        video_path = Path(video_path_str)
        if not video_path.exists():
            return
        parent = video_path.parent
        stem = video_path.stem

        if not self.tracking_results:
            for candidate in (
                parent / f"{stem}_tracking.csv",
                parent / f"{stem}_tracked.csv",
                parent / stem / f"{stem}_tracking.csv",
                parent / stem / f"{stem}_tracked.csv",
            ):
                if candidate.is_file():
                    self.inputFileLineEdit.setText(str(candidate))
                    break

        if not self.zone_info_json:
            for candidate in (
                parent / f"{stem}_zones.json",
                parent / "zone_info.json",
            ):
                if candidate.is_file():
                    self.inputZoneInfoLineEdit.setText(str(candidate))
                    break

    def _on_video_text_changed(self, text: str) -> None:
        self.video_file = text.strip() or None

    def _on_tracking_text_changed(self, text: str) -> None:
        cleaned = text.strip() or None
        self.tracking_results = cleaned
        if cleaned:
            default_out = Path(cleaned).with_name(f"{Path(cleaned).stem}_nix.csv")
            self.outputNixCsvLineEdit.setPlaceholderText(f"Default: {default_out}")
        else:
            self.outputNixCsvLineEdit.setPlaceholderText(
                "Defaults to <tracking_stem>_nix.csv"
            )

    def _on_output_csv_text_changed(self, text: str) -> None:
        self.out_nix_csv_file = text.strip() or None

    def _on_zone_text_changed(self, text: str) -> None:
        self.zone_info_json = text.strip() or None

    def _on_subject_text_changed(self, text: str) -> None:
        self.subject_names = text.strip() or None

    def _on_behavior_text_changed(self, text: str) -> None:
        self.behaviors = text.strip() or None

    def _on_model_text_changed(self, text: str) -> None:
        self.pretrained_model = text.strip() or None

    def _on_write_video_toggled(self, checked: bool) -> None:
        self.write_video = bool(checked)
        self.overlayMaskCheckBox.setEnabled(self.write_video)

    def _on_overlay_mask_toggled(self, checked: bool) -> None:
        self.overlay_mask = bool(checked)

    def _on_swap_left_right_toggled(self, checked: bool) -> None:
        self.swap_left_right = bool(checked)

    def onInputVideoFileButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open video file",
            directory=self._start_directory(self.video_file),
            filter=_VIDEO_FILE_FILTER,
        )
        if selected:
            self.inputVideoFileLineEdit.setText(selected)
            self._suggest_companion_files(selected)

    def onInputFileButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open tracking results CSV file",
            directory=self._start_directory(self.tracking_results),
            filter=_CSV_FILE_FILTER,
        )
        if selected:
            self.inputFileLineEdit.setText(selected)

    def onOutputNixCsvButtonClicked(self) -> None:
        default_dir = self._start_directory(self.out_nix_csv_file)
        if self.out_nix_csv_file:
            initial = self.out_nix_csv_file
        elif self.tracking_results:
            src = Path(self.tracking_results)
            initial = str(src.with_name(f"{src.stem}_nix.csv"))
        else:
            initial = str(Path(default_dir) / "tracking_nix.csv")
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            parent=self,
            caption="Save Glitter2 NIX CSV",
            directory=initial,
            filter=_CSV_FILE_FILTER,
        )
        if selected:
            self.outputNixCsvLineEdit.setText(selected)

    def onInputZoneInfoButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open zone info JSON file",
            directory=self._start_directory(self.zone_info_json),
            filter=_JSON_FILE_FILTER,
        )
        if selected:
            self.inputZoneInfoLineEdit.setText(selected)

    def onSubjectLineEditingFinished(self) -> None:
        self.subject_names = self.subjectNamesLineEdit.text().strip() or None

    def onBehaviorNamesFinishedEditing(self) -> None:
        self.behaviors = self.behaviorNamesLineEdit.text().strip() or None

    def onPretrainedModelButtonClicked(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent=self,
            caption="Open pretrained motion model file",
            directory=self._start_directory(self.pretrained_model),
            filter=_MODEL_FILE_FILTER,
        )
        if selected:
            self.pretrainedModelLineEdit.setText(selected)

    # Backward-compatible typo alias for legacy callers.
    onPrtrainedModelButtonClicked = onPretrainedModelButtonClicked

    def onSliderChange(self, value: Optional[int] = None) -> None:
        if self._syncing_score:
            return
        self._syncing_score = True
        try:
            slider_val = self.slider.value() if value is None else int(value)
            self.score_threshold = round(slider_val / 100.0, 2)
            self.score_spinbox.setValue(self.score_threshold)
            self.label1.setText(f"Class score threshold: {self.score_threshold:.2f}")
        finally:
            self._syncing_score = False

    def _on_score_spinbox_changed(self, value: float) -> None:
        if self._syncing_score:
            return
        self._syncing_score = True
        try:
            self.score_threshold = round(float(value), 2)
            self.slider.setValue(int(round(self.score_threshold * 100)))
            self.label1.setText(f"Class score threshold: {self.score_threshold:.2f}")
        finally:
            self._syncing_score = False

    def onMotionSliderChange(self, value: Optional[int] = None) -> None:
        if self._syncing_motion:
            return
        self._syncing_motion = True
        try:
            slider_val = self.motion_slider.value() if value is None else int(value)
            self.motion_threshold = round(slider_val / 100.0, 2)
            self.motion_spinbox.setValue(self.motion_threshold)
            self.label2.setText(
                f"Motion threshold: {self.motion_threshold:.2f}"
                + (
                    " (freezing analysis disabled)"
                    if self.motion_threshold <= 0
                    else ""
                )
            )
        finally:
            self._syncing_motion = False

    def _on_motion_spinbox_changed(self, value: float) -> None:
        if self._syncing_motion:
            return
        self._syncing_motion = True
        try:
            self.motion_threshold = round(float(value), 2)
            self.motion_slider.setValue(int(round(self.motion_threshold * 100)))
            self.label2.setText(
                f"Motion threshold: {self.motion_threshold:.2f}"
                + (
                    " (freezing analysis disabled)"
                    if self.motion_threshold <= 0
                    else ""
                )
            )
        finally:
            self._syncing_motion = False

    def validate(self) -> Optional[str]:
        """Return an error message if inputs are missing or invalid, else None."""
        if not self.video_file:
            return "Please choose a video file."
        if not Path(self.video_file).is_file():
            return f"Video file not found:\n{self.video_file}"
        if not self.tracking_results:
            return "Please choose a tracking results CSV file."
        if not Path(self.tracking_results).is_file():
            return f"Tracking results CSV file not found:\n{self.tracking_results}"
        if (
            self.zone_info_json
            and self.zone_info_json.lower().endswith(".json")
            and not Path(self.zone_info_json).is_file()
        ):
            return f"Zone info JSON file not found:\n{self.zone_info_json}"
        if self.pretrained_model and not Path(self.pretrained_model).is_file():
            return f"Pretrained motion model file not found:\n{self.pretrained_model}"
        return None

    def accept(self) -> None:
        error = self.validate()
        if error is not None:
            QtWidgets.QMessageBox.warning(self, "Invalid Glitter2 Input", error)
            return
        super().accept()

    def config(self) -> Glitter2DialogConfig:
        """Return a structured snapshot of the current dialog selections."""
        return Glitter2DialogConfig(
            video_file=self.video_file or "",
            tracking_results=self.tracking_results or "",
            out_nix_csv_file=self.out_nix_csv_file,
            zone_info_json=self.zone_info_json,
            score_threshold=float(self.score_threshold),
            motion_threshold=float(self.motion_threshold),
            pretrained_model=self.pretrained_model,
            subject_names=self.subject_names,
            behaviors=self.behaviors,
            overlay_mask=bool(self.overlayMaskCheckBox.isChecked()),
            write_video=bool(self.writeVideoCheckBox.isChecked()),
            swap_left_right=bool(self.swapLeftRightCheckBox.isChecked()),
        )
