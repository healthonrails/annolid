from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from qtpy import QtCore, QtWidgets

from annolid.behavior.segment_labeling import is_likely_non_vision_model
from annolid.gui.widgets.behavior_segment_dialog import _screen_fitted_dialog_size
from annolid.gui.widgets.caption_theme import is_dark_palette


def _dedupe_preserve_order(values: Sequence[str] | None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _csv_to_list(text: str) -> list[str]:
    return [
        part.strip()
        for part in str(text or "").replace(";", ",").split(",")
        if part.strip()
    ]


class BehaviorSlashDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        video_path: str = "",
        labels: Sequence[str] | None = None,
        providers: Sequence[str] | None = None,
        provider_models: Mapping[str, Sequence[str]] | None = None,
        selected_provider: str = "",
        selected_model: str = "",
        segment_seconds: float = 1.0,
        frames_per_grid: int = 9,
        max_segments: int = 0,
        subject_term: str = "",
        video_description: str = "",
        behavior_definitions: str = "",
        focus_points: str = "",
        overwrite_existing: bool = False,
        task_mode: str = "label",
        instance_count: int = 0,
        experiment_context: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Behavior analysis & labeling")
        self.setModal(True)
        init_w, init_h, min_w = _screen_fitted_dialog_size(
            self,
            preferred_width=740,
            preferred_height=680,
            min_width=700,
        )
        self.setMinimumWidth(min_w)
        self.resize(init_w, init_h)
        self._provider_models = {
            str(key or "").strip(): _dedupe_preserve_order(value)
            for key, value in dict(provider_models or {}).items()
        }

        outer = QtWidgets.QVBoxLayout(self)
        outer.setSpacing(10)

        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll_body = QtWidgets.QWidget(scroll)
        scroll_layout = QtWidgets.QVBoxLayout(scroll_body)
        scroll_layout.setContentsMargins(2, 2, 6, 2)
        scroll_layout.setSpacing(10)
        scroll.setWidget(scroll_body)
        outer.addWidget(scroll, 1)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignRight)
        self._form_layout = form
        scroll_layout.addLayout(form)

        self.task_mode_combo = QtWidgets.QComboBox(scroll_body)
        self.task_mode_combo.addItem(
            "Label behavior segments (defined list, frame grids)", "label"
        )
        self.task_mode_combo.addItem(
            "Describe behavior timeline (open-ended every N seconds)",
            "describe_timeline",
        )
        self.task_mode_combo.addItem(
            "Describe behavior summary (open-ended narrative)",
            "describe_summary",
        )
        mode_idx = self.task_mode_combo.findData(
            str(task_mode or "label").strip().lower()
        )
        if mode_idx >= 0:
            self.task_mode_combo.setCurrentIndex(mode_idx)
        form.addRow("Task mode", self.task_mode_combo)

        video_row = QtWidgets.QWidget(scroll_body)
        video_layout = QtWidgets.QHBoxLayout(video_row)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(8)
        self.video_path_edit = QtWidgets.QLineEdit(str(video_path or ""))
        self.video_path_edit.setPlaceholderText("Select a video file")
        self.video_browse_button = QtWidgets.QPushButton("Browse...", scroll_body)
        self.video_browse_button.clicked.connect(self._browse_video)
        video_layout.addWidget(self.video_path_edit, 1)
        video_layout.addWidget(self.video_browse_button, 0)
        form.addRow("Video", video_row)

        self.labels_edit = QtWidgets.QPlainTextEdit(scroll_body)
        self.labels_edit.setPlaceholderText(
            "still, walk, front groom, back groom, abdomen move"
        )
        self.labels_edit.setPlainText(", ".join(_dedupe_preserve_order(labels)))
        self.labels_edit.setFixedHeight(64)
        form.addRow("Behavior labels", self.labels_edit)

        route_row = QtWidgets.QWidget(scroll_body)
        route_layout = QtWidgets.QHBoxLayout(route_row)
        route_layout.setContentsMargins(0, 0, 0, 0)
        route_layout.setSpacing(8)
        self.provider_combo = QtWidgets.QComboBox(scroll_body)
        self.provider_combo.setEditable(True)
        provider_names = _dedupe_preserve_order(providers)
        for provider in provider_names:
            self.provider_combo.addItem(provider)
        if selected_provider and self.provider_combo.findText(selected_provider) < 0:
            self.provider_combo.addItem(selected_provider)
        if selected_provider:
            self.provider_combo.setCurrentText(selected_provider)
        self.model_combo = QtWidgets.QComboBox(scroll_body)
        self.model_combo.setEditable(True)
        route_layout.addWidget(self.provider_combo, 1)
        route_layout.addWidget(self.model_combo, 2)
        form.addRow("AI model", route_row)

        self.vision_warning_label = QtWidgets.QLabel("", scroll_body)
        self.vision_warning_label.setWordWrap(True)
        self.vision_warning_label.setVisible(False)
        form.addRow("", self.vision_warning_label)

        self.provider_combo.currentTextChanged.connect(self._refresh_models)
        self.model_combo.currentTextChanged.connect(self._update_vision_warning)
        self._refresh_models(self.provider_combo.currentText(), selected_model)

        settings_row = QtWidgets.QWidget(scroll_body)
        settings_layout = QtWidgets.QHBoxLayout(settings_row)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(8)
        self.seconds_spin = QtWidgets.QDoubleSpinBox(scroll_body)
        self.seconds_spin.setRange(0.05, 3600.0)
        self.seconds_spin.setDecimals(2)
        self.seconds_spin.setValue(float(segment_seconds or 1.0))
        self.seconds_spin.setSuffix(" s")
        self.frames_spin = QtWidgets.QSpinBox(scroll_body)
        self.frames_spin.setRange(1, 64)
        self.frames_spin.setValue(max(1, int(frames_per_grid or 9)))
        self.max_segments_spin = QtWidgets.QSpinBox(scroll_body)
        self.max_segments_spin.setRange(0, 1_000_000)
        self.max_segments_spin.setSpecialValueText("All")
        self.max_segments_spin.setValue(max(0, int(max_segments or 0)))
        self._every_label = QtWidgets.QLabel("Every", scroll_body)
        self._frames_label = QtWidgets.QLabel("Frames/grid", scroll_body)
        self._max_label = QtWidgets.QLabel("Max", scroll_body)
        settings_layout.addWidget(self._every_label, 0)
        settings_layout.addWidget(self.seconds_spin, 1)
        settings_layout.addWidget(self._frames_label, 0)
        settings_layout.addWidget(self.frames_spin, 1)
        settings_layout.addWidget(self._max_label, 0)
        settings_layout.addWidget(self.max_segments_spin, 1)
        form.addRow("Sampling", settings_row)

        subject_row = QtWidgets.QWidget(scroll_body)
        subject_layout = QtWidgets.QHBoxLayout(subject_row)
        subject_layout.setContentsMargins(0, 0, 0, 0)
        subject_layout.setSpacing(8)
        self.subject_term_edit = QtWidgets.QLineEdit(str(subject_term or ""))
        self.subject_term_edit.setPlaceholderText("fly, mouse, zebrafish, animal")
        self.instance_count_spin = QtWidgets.QSpinBox(scroll_body)
        self.instance_count_spin.setRange(0, 999)
        self.instance_count_spin.setSpecialValueText("Auto")
        self.instance_count_spin.setValue(max(0, int(instance_count or 0)))
        subject_layout.addWidget(self.subject_term_edit, 2)
        subject_layout.addWidget(QtWidgets.QLabel("Instances", scroll_body), 0)
        subject_layout.addWidget(self.instance_count_spin, 1)
        form.addRow("Subject term", subject_row)

        self.video_description_edit = QtWidgets.QPlainTextEdit(scroll_body)
        self.video_description_edit.setPlaceholderText(
            "Short video context or assay description"
        )
        self.video_description_edit.setPlainText(str(video_description or ""))
        self.video_description_edit.setFixedHeight(64)
        form.addRow("Custom prompt", self.video_description_edit)

        self.experiment_context_edit = QtWidgets.QPlainTextEdit(scroll_body)
        self.experiment_context_edit.setPlaceholderText(
            "Optional experiment details (protocol, condition, treatment, trial)"
        )
        self.experiment_context_edit.setPlainText(str(experiment_context or ""))
        self.experiment_context_edit.setFixedHeight(56)
        form.addRow("Experiment", self.experiment_context_edit)

        self.behavior_definitions_edit = QtWidgets.QPlainTextEdit(scroll_body)
        self.behavior_definitions_edit.setPlaceholderText(
            "Optional definitions for ambiguous behaviors"
        )
        self.behavior_definitions_edit.setPlainText(str(behavior_definitions or ""))
        self.behavior_definitions_edit.setFixedHeight(64)
        form.addRow("Definitions", self.behavior_definitions_edit)

        self.focus_points_edit = QtWidgets.QPlainTextEdit(scroll_body)
        self.focus_points_edit.setPlaceholderText(
            "Optional visual cues or body parts to focus on"
        )
        self.focus_points_edit.setPlainText(str(focus_points or ""))
        self.focus_points_edit.setFixedHeight(64)
        form.addRow("Focus", self.focus_points_edit)

        self.overwrite_check = QtWidgets.QCheckBox(
            "Overwrite existing behavior timeline and segment log entries", scroll_body
        )
        self.overwrite_check.setChecked(bool(overwrite_existing))
        form.addRow("Overwrite", self.overwrite_check)

        self.helper_label = QtWidgets.QLabel(
            "Existing segment-label logs are reused by default, so only missing frame ranges are sent to the model.",
            self,
        )
        self.helper_label.setWordWrap(True)
        outer.addWidget(self.helper_label)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        self._ok_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        if self._ok_button is not None:
            self._ok_button.setText("Run labeling")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

        self.task_mode_combo.currentIndexChanged.connect(self._update_task_mode_ui)
        self._apply_palette_styles()
        self._update_task_mode_ui()
        self._update_vision_warning()

    def _apply_palette_styles(self) -> None:
        dark = is_dark_palette(self)
        subtle_color = "#94a3b8" if dark else "#475569"
        warning_color = "#fbbf24" if dark else "#b45309"
        self.vision_warning_label.setStyleSheet(
            f"color: {warning_color}; font-weight: 600;"
        )
        self.helper_label.setStyleSheet(f"color: {subtle_color};")

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event is not None and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
        ):
            self._apply_palette_styles()

    def _browse_video(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select video",
            str(Path.home()),
            "Videos (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.flv);;All Files (*)",
        )
        if path:
            self.video_path_edit.setText(path)

    def _refresh_models(self, provider: str, selected_model: str = "") -> None:
        current = str(selected_model or self.model_combo.currentText() or "").strip()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        models = self._provider_models.get(str(provider or "").strip(), [])
        for model in models:
            self.model_combo.addItem(model)
        if current and self.model_combo.findText(current) < 0:
            self.model_combo.addItem(current)
        if current:
            self.model_combo.setCurrentText(current)
        elif models:
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)
        self._update_vision_warning()

    def _update_vision_warning(self) -> None:
        provider = self.provider_combo.currentText().strip()
        model = self.model_combo.currentText().strip()
        is_non_vision = bool(
            model and is_likely_non_vision_model(provider=provider, model=model)
        )
        if is_non_vision:
            self.vision_warning_label.setText(
                f"'{model}' appears to be text-only; Annolid will route image requests "
                "to the caption vision profile if configured, or pick a vision model above."
            )
            self.vision_warning_label.setVisible(True)
        else:
            self.vision_warning_label.setText("")
            self.vision_warning_label.setVisible(False)

    def _update_task_mode_ui(self) -> None:
        mode = str(self.task_mode_combo.currentData() or "label")
        is_label = mode == "label"
        is_summary = mode == "describe_summary"
        self._every_label.setVisible(not is_summary)
        self.seconds_spin.setVisible(not is_summary)
        self._max_label.setVisible(is_label)
        self.max_segments_spin.setVisible(is_label)
        self._frames_label.setText("Sample frames" if is_summary else "Frames/grid")
        if self._ok_button is not None:
            self._ok_button.setText("Run labeling" if is_label else "Describe behavior")
        if is_label:
            self.helper_label.setText(
                "Existing segment-label logs are reused by default, so only missing frame ranges are sent to the model."
            )
        elif mode == "describe_timeline":
            self.helper_label.setText(
                "Generates per-step observable behavior descriptions and saves timeline sidecar, CSV, and segment log files."
            )
        else:
            self.helper_label.setText(
                "Samples frames uniformly across the video and writes a concise narrative behavior description."
            )

    def values(self) -> Dict[str, Any]:
        return {
            "task_mode": str(self.task_mode_combo.currentData() or "label"),
            "video_path": self.video_path_edit.text().strip(),
            "behavior_labels": _csv_to_list(self.labels_edit.toPlainText()),
            "llm_provider": self.provider_combo.currentText().strip(),
            "llm_model": self.model_combo.currentText().strip(),
            "segment_seconds": float(self.seconds_spin.value()),
            "sample_frames_per_segment": int(self.frames_spin.value()),
            "max_segments": int(self.max_segments_spin.value()),
            "subject_term": self.subject_term_edit.text().strip(),
            "instance_count": int(self.instance_count_spin.value()),
            "video_description": self.video_description_edit.toPlainText().strip(),
            "experiment_context": self.experiment_context_edit.toPlainText().strip(),
            "behavior_definitions": self.behavior_definitions_edit.toPlainText().strip(),
            "focus_points": self.focus_points_edit.toPlainText().strip(),
            "overwrite_existing": self.overwrite_check.isChecked(),
        }

    def accept(self) -> None:  # pragma: no cover - exercised through callers
        values = self.values()
        if not values["video_path"]:
            QtWidgets.QMessageBox.warning(
                self,
                "Behavior analysis",
                "Select a video before running behavior analysis.",
            )
            return
        if (
            values.get("task_mode", "label") == "label"
            and not values["behavior_labels"]
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Behavior labeling",
                "Enter at least one behavior label.",
            )
            return
        super().accept()
