"""Dialog for configuring segment summary and timeline behavior descriptions."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from qtpy import QtCore, QtWidgets
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTimeEdit,
    QVBoxLayout,
)

from annolid.behavior import prompting as behavior_prompting
from annolid.behavior.describe_timeline import (
    DEFAULT_BEHAVIOR_SAMPLE_COUNT,
    DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
    DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
    TIMELINE_CONFIRM_THRESHOLD_WINDOWS,
)
from annolid.behavior.segment_labeling import is_likely_non_vision_model
from annolid.gui.widgets.caption_theme import is_dark_palette


def _screen_fitted_dialog_size(
    widget: QtWidgets.QWidget,
    *,
    preferred_width: int,
    preferred_height: int,
    min_width: int,
) -> tuple[int, int, int]:
    """Clamp dialog dimensions to available screen geometry on smaller displays."""
    screen = None
    try:
        screen = widget.screen()
    except Exception:
        screen = None
    if screen is None:
        app = QtWidgets.QApplication.instance()
        if app is not None:
            try:
                screen = app.primaryScreen()
            except Exception:
                screen = None
    if screen is None:
        return preferred_width, preferred_height, min_width
    avail = screen.availableGeometry()
    avail_w = max(480, int(avail.width()))
    avail_h = max(440, int(avail.height()))
    width = min(preferred_width, max(480, avail_w - 60))
    height = min(preferred_height, max(440, avail_h - 80))
    return width, height, min(min_width, width)


class BehaviorSegmentDialog(QDialog):
    """Collect segment/timeline range, context metadata, and prompt for behavior description."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget],
        *,
        start_time: QtCore.QTime,
        end_time: QtCore.QTime,
        notes: Optional[str],
        video_description: Optional[str] = None,
        instance_count: Optional[int] = None,
        experiment_context: Optional[str] = None,
        behavior_definitions: Optional[str] = None,
        focus_points: Optional[str] = None,
        subject_term: Optional[str] = None,
        prompt_text: str,
        segment_presets: Optional[Sequence[Dict[str, Any]]] = None,
        video_fps: Optional[float] = None,
        total_frames: Optional[int] = None,
        initial_preset_index: int = 0,
        current_frame: Optional[int] = None,
        sample_count_default: int = DEFAULT_BEHAVIOR_SAMPLE_COUNT,
        timeline_step_default: int = DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS,
        timeline_batch_default: int = DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE,
        overwrite_existing: bool = False,
        existing_timeline_count: int = 0,
        provider_name: str = "",
        model_name: str = "",
    ):
        super().__init__(parent)
        self.setWindowTitle("Describe behavior")
        self.setModal(True)
        init_w, init_h, min_w = _screen_fitted_dialog_size(
            self,
            preferred_width=680,
            preferred_height=680,
            min_width=620,
        )
        self.setMinimumWidth(min_w)
        self.resize(init_w, init_h)
        self._segment_presets = list(segment_presets or [])
        self._segment_selector: Optional[QComboBox] = None
        self._video_fps = float(video_fps or 0.0)
        self._total_frames = max(0, int(total_frames or 0))
        self._syncing_time = False
        self._syncing_frame = False
        self.start_frame_spin: Optional[QSpinBox] = None
        self.end_frame_spin: Optional[QSpinBox] = None
        self._current_frame = current_frame
        self._current_preset_index: int = -1
        self._initial_preset_index = max(0, initial_preset_index)
        self._existing_timeline_count = max(0, int(existing_timeline_count or 0))
        self._provider_name = str(provider_name or "").strip()
        self._model_name = str(model_name or "").strip()
        self._model_is_non_vision = bool(
            self._model_name
            and is_likely_non_vision_model(
                provider=self._provider_name, model=self._model_name
            )
        )

        outer_layout = QVBoxLayout(self)
        outer_layout.setSpacing(10)

        header_label = QLabel(
            "Describe observable behavior for a sampled segment or generate a per-step "
            "timestamped timeline (HH:MM:SS). Use identical start/end times for a single frame."
        )
        header_label.setWordWrap(True)
        outer_layout.addWidget(header_label)

        if self._provider_name or self._model_name:
            route_parts = [p for p in (self._provider_name, self._model_name) if p]
            route_text = f"Active vision route: {' / '.join(route_parts)}"
            self.model_info_label = QLabel(route_text, self)
            self.model_info_label.setWordWrap(True)
            if self._model_is_non_vision:
                self.model_info_label.setText(
                    f"{route_text} — Warning: selected model may not support vision input."
                )
            outer_layout.addWidget(self.model_info_label)
        else:
            self.model_info_label = QLabel("", self)
            self.model_info_label.setVisible(False)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll_content = QtWidgets.QWidget(scroll)
        layout = QVBoxLayout(scroll_content)
        layout.setContentsMargins(2, 2, 6, 2)
        layout.setSpacing(10)
        scroll.setWidget(scroll_content)
        outer_layout.addWidget(scroll, 1)

        # ---- Group 1: Segment & Sampling ----
        range_group = QGroupBox("Segment & Sampling", scroll_content)
        range_layout = QVBoxLayout(range_group)
        range_layout.setSpacing(8)

        if self._segment_presets:
            preset_row = QHBoxLayout()
            preset_row.addWidget(QLabel("Defined segment:"))
            self._segment_selector = QComboBox()
            self._segment_selector.addItem("Custom (enter times)", None)
            for preset in self._segment_presets:
                self._segment_selector.addItem(preset["label"], preset)
            self._segment_selector.currentIndexChanged.connect(
                self._on_segment_selected
            )
            preset_row.addWidget(self._segment_selector, 1)
            range_layout.addLayout(preset_row)
            target_index = min(
                self._initial_preset_index, len(self._segment_presets) - 1
            )
            self._segment_selector.setCurrentIndex(target_index + 1)
            self._current_preset_index = target_index

        form_layout = QFormLayout()
        self._form_layout = form_layout
        self.start_edit = QTimeEdit(
            start_time if start_time.isValid() else QtCore.QTime(0, 0, 0)
        )
        self.start_edit.setDisplayFormat("HH:mm:ss")
        self.end_edit = QTimeEdit(
            end_time if end_time.isValid() else QtCore.QTime(0, 0, 0)
        )
        self.end_edit.setDisplayFormat("HH:mm:ss")
        self.run_mode_combo = QComboBox()
        self.run_mode_combo.addItem("Segment summary (sample frames)", "summary")
        self.run_mode_combo.addItem("Timeline (describe every N seconds)", "timeline")
        self.sample_count_spin = QSpinBox()
        self.sample_count_spin.setRange(1, 200)
        self.sample_count_spin.setValue(
            max(1, int(sample_count_default or DEFAULT_BEHAVIOR_SAMPLE_COUNT))
        )
        self.timeline_step_spin = QSpinBox()
        self.timeline_step_spin.setRange(1, 60)
        self.timeline_step_spin.setValue(
            max(1, int(timeline_step_default or DEFAULT_BEHAVIOR_TIMELINE_STEP_SECONDS))
        )
        self.timeline_batch_spin = QSpinBox()
        self.timeline_batch_spin.setRange(1, 64)
        self.timeline_batch_spin.setValue(
            max(1, int(timeline_batch_default or DEFAULT_BEHAVIOR_TIMELINE_BATCH_SIZE))
        )
        self.overwrite_timeline_check = QCheckBox(
            "Overwrite existing cached timeline descriptions"
        )
        self.overwrite_timeline_check.setChecked(bool(overwrite_existing))
        self.overwrite_timeline_check.setToolTip(
            "When unchecked, existing timestamp descriptions in the timeline sidecar "
            "are reused so interrupted runs resume automatically."
        )

        form_layout.addRow("Run mode:", self.run_mode_combo)
        form_layout.addRow("Start time:", self.start_edit)
        form_layout.addRow("End time:", self.end_edit)
        form_layout.addRow("Sample frames:", self.sample_count_spin)
        form_layout.addRow("Describe every (s):", self.timeline_step_spin)
        form_layout.addRow("Max images/request:", self.timeline_batch_spin)
        form_layout.addRow("Cache policy:", self.overwrite_timeline_check)

        if self._total_frames > 0:
            row_start = QHBoxLayout()
            self.start_frame_spin = QSpinBox()
            self.start_frame_spin.setRange(0, self._total_frames - 1)
            self.start_frame_spin.setValue(self._time_to_frame(self.start_edit.time()))
            row_start.addWidget(self.start_frame_spin)
            set_start_btn = QPushButton("Use current")
            set_start_btn.setToolTip("Set start frame from current playback frame")
            set_start_btn.clicked.connect(
                lambda: self._apply_current_frame(to_start=True)
            )
            row_start.addWidget(set_start_btn)
            form_layout.addRow("Start frame:", row_start)

            row_end = QHBoxLayout()
            self.end_frame_spin = QSpinBox()
            self.end_frame_spin.setRange(0, self._total_frames - 1)
            end_frame_value = max(
                self._time_to_frame(self.end_edit.time()),
                self.start_frame_spin.value(),
            )
            self.end_frame_spin.setValue(end_frame_value)
            row_end.addWidget(self.end_frame_spin)
            set_end_btn = QPushButton("Use current")
            set_end_btn.setToolTip("Set end frame from current playback frame")
            set_end_btn.clicked.connect(
                lambda: self._apply_current_frame(to_start=False)
            )
            row_end.addWidget(set_end_btn)
            form_layout.addRow("End frame:", row_end)

            util_row = QHBoxLayout()
            swap_btn = QPushButton("Swap")
            swap_btn.setToolTip("Swap start and end frames")
            swap_btn.clicked.connect(self._swap_frames)
            util_row.addWidget(swap_btn)
            snap_btn = QPushButton("Snap to times")
            snap_btn.setToolTip("Reset frames from the HH:MM:SS values")
            snap_btn.clicked.connect(self._sync_frames_from_times)
            util_row.addWidget(snap_btn)
            util_row.addStretch(1)
            range_layout.addLayout(form_layout)
            range_layout.addLayout(util_row)
        else:
            range_layout.addLayout(form_layout)

        self._timeline_estimate_label = QLabel()
        self._timeline_estimate_label.setWordWrap(True)
        range_layout.addWidget(self._timeline_estimate_label)
        layout.addWidget(range_group)

        # ---- Group 2: Observation Context ----
        context_group = QGroupBox("Observation Context (Optional)", scroll_content)
        context_form = QFormLayout(context_group)

        self.subject_term_edit = QLineEdit()
        self.subject_term_edit.setPlaceholderText("animal, mouse, fly, zebrafish")
        self.subject_term_edit.setText(str(subject_term or "").strip())
        context_form.addRow("Subject / organism:", self.subject_term_edit)

        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Optional segment label or short note")
        self.notes_edit.setText(notes or "")
        context_form.addRow("Segment notes:", self.notes_edit)

        self.instance_count_spin = QSpinBox()
        self.instance_count_spin.setRange(0, 999)
        self.instance_count_spin.setSpecialValueText("Auto")
        try:
            count_default = int(instance_count) if instance_count is not None else 0
        except Exception:
            count_default = 0
        self.instance_count_spin.setValue(max(0, count_default))
        context_form.addRow("Instances in video:", self.instance_count_spin)

        self.video_description_edit = QPlainTextEdit()
        self.video_description_edit.setPlaceholderText(
            "Describe what this video shows (setup, subjects, expected context)."
        )
        self.video_description_edit.setPlainText(str(video_description or "").strip())
        self.video_description_edit.setMaximumHeight(64)
        context_form.addRow("Video description:", self.video_description_edit)

        self.experiment_context_edit = QPlainTextEdit()
        self.experiment_context_edit.setPlaceholderText(
            "Experiment details (condition, phase, protocol, treatment, trial info)."
        )
        self.experiment_context_edit.setPlainText(str(experiment_context or "").strip())
        self.experiment_context_edit.setMaximumHeight(64)
        context_form.addRow("Experiment context:", self.experiment_context_edit)

        self.behavior_definitions_edit = QPlainTextEdit()
        self.behavior_definitions_edit.setPlaceholderText(
            "Behavior definitions (e.g., aggression bout, slap in face, run away, fight initiation)."
        )
        self.behavior_definitions_edit.setPlainText(
            str(behavior_definitions or "").strip()
        )
        self.behavior_definitions_edit.setMaximumHeight(76)
        context_form.addRow("Behavior definitions:", self.behavior_definitions_edit)

        self.focus_points_edit = QPlainTextEdit()
        self.focus_points_edit.setPlaceholderText(
            "Things to focus on (e.g., starts/stops, initiator, responder, counts, intensity)."
        )
        self.focus_points_edit.setPlainText(str(focus_points or "").strip())
        self.focus_points_edit.setMaximumHeight(64)
        context_form.addRow("Focus points:", self.focus_points_edit)
        layout.addWidget(context_group)

        # ---- Group 3: Prompt Sent to Model ----
        prompt_group = QGroupBox("Prompt Sent to Model", scroll_content)
        prompt_layout = QVBoxLayout(prompt_group)
        prompt_layout.setSpacing(6)
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("Describe the behavior here…")
        self.prompt_edit.setMinimumHeight(110)
        self._prompt_updating = False
        self._user_modified_prompt = False
        initial_prompt = str(prompt_text or "").strip()
        if not initial_prompt or self._has_context_fields():
            rendered_default = self._render_template()
            bare_default = behavior_prompting.build_behavior_narrative_prompt(
                segment_label=self.segment_descriptor(),
                subject_term=self.subject_term() or "animal",
            )
            if not initial_prompt or initial_prompt == bare_default:
                initial_prompt = rendered_default
        self._set_prompt_text(initial_prompt)
        prompt_layout.addWidget(self.prompt_edit)

        template_row = QHBoxLayout()
        save_tpl_btn = QPushButton("Save as default")
        save_tpl_btn.setToolTip(
            "Save the current prompt text as your reusable behavior prompt template."
        )
        save_tpl_btn.clicked.connect(self._save_prompt_template)
        template_row.addWidget(save_tpl_btn)

        reset_default_btn = QPushButton("Reset default")
        reset_default_btn.setToolTip(
            "Restore Annolid's built-in default behavior prompt template."
        )
        reset_default_btn.clicked.connect(self._reset_prompt_template)
        template_row.addWidget(reset_default_btn)

        template_row.addStretch(1)
        reset_btn = QPushButton("Use template")
        reset_btn.setToolTip(
            "Regenerate the prompt from the active segment and context fields."
        )
        reset_btn.clicked.connect(lambda: self._maybe_autofill_prompt(force=True))
        template_row.addWidget(reset_btn)
        prompt_layout.addLayout(template_row)
        layout.addWidget(prompt_group)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok_btn = button_box.button(QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText("Describe")
        button_box.accepted.connect(self._handle_accept)
        button_box.rejected.connect(self.reject)
        outer_layout.addWidget(button_box)

        self.start_edit.timeChanged.connect(lambda _: self._handle_time_changed(True))
        self.end_edit.timeChanged.connect(lambda _: self._handle_time_changed(False))
        self.subject_term_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.notes_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.instance_count_spin.valueChanged.connect(
            lambda _: self._maybe_autofill_prompt()
        )
        self.video_description_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.experiment_context_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.behavior_definitions_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.focus_points_edit.textChanged.connect(self._maybe_autofill_prompt)
        self.prompt_edit.textChanged.connect(self._on_prompt_changed)
        self.run_mode_combo.currentIndexChanged.connect(
            lambda _: self._update_mode_visibility()
        )
        self.sample_count_spin.valueChanged.connect(
            lambda _: self._update_timeline_estimate()
        )
        self.timeline_step_spin.valueChanged.connect(
            lambda _: self._update_timeline_estimate()
        )
        self.timeline_batch_spin.valueChanged.connect(
            lambda _: self._update_timeline_estimate()
        )
        self.overwrite_timeline_check.toggled.connect(
            lambda _: self._update_timeline_estimate()
        )
        if self.start_frame_spin:
            self.start_frame_spin.valueChanged.connect(
                lambda val: self._handle_frame_changed(True, val)
            )
        if self.end_frame_spin:
            self.end_frame_spin.valueChanged.connect(
                lambda val: self._handle_frame_changed(False, val)
            )

        self._apply_palette_styles()
        self._update_mode_visibility()
        self._update_timeline_estimate()

    def _apply_palette_styles(self) -> None:
        dark = is_dark_palette(self)
        subtle_color = "#94a3b8" if dark else "#475569"
        warning_color = "#fbbf24" if dark else "#b45309"
        self._timeline_estimate_label.setStyleSheet(f"color: {subtle_color};")
        if self._model_is_non_vision:
            self.model_info_label.setStyleSheet(
                f"color: {warning_color}; font-weight: 600;"
            )
        else:
            self.model_info_label.setStyleSheet(f"color: {subtle_color};")

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event is not None and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
        ):
            self._apply_palette_styles()

    def _has_context_fields(self) -> bool:
        return bool(
            self.video_description()
            or self.instance_count() is not None
            or self.experiment_context()
            or self.behavior_definitions()
            or self.focus_points()
            or self.subject_term()
        )

    def _save_prompt_template(self) -> None:
        text = self.prompt_text()
        if not text:
            return
        behavior_prompting.save_user_behavior_prompt_template(text)

    def _reset_prompt_template(self) -> None:
        behavior_prompting.reset_user_behavior_prompt_template()
        self._maybe_autofill_prompt(force=True)

    def run_mode(self) -> str:
        return str(self.run_mode_combo.currentData() or "summary")

    def sample_count(self) -> int:
        return int(self.sample_count_spin.value())

    def timeline_step_seconds(self) -> int:
        return int(self.timeline_step_spin.value())

    def timeline_batch_size(self) -> int:
        return int(self.timeline_batch_spin.value())

    def overwrite_existing(self) -> bool:
        return bool(self.overwrite_timeline_check.isChecked())

    def subject_term(self) -> str:
        return self.subject_term_edit.text().strip()

    def _set_row_visible(self, field: QtWidgets.QWidget, visible: bool) -> None:
        label = getattr(self, "_form_layout", None)
        if isinstance(label, QFormLayout):
            row_label = label.labelForField(field)
            if row_label is not None:
                row_label.setVisible(visible)
        field.setVisible(visible)

    def _update_mode_visibility(self) -> None:
        mode = self.run_mode()
        is_summary = mode == "summary"
        is_timeline = mode == "timeline"
        self._set_row_visible(self.sample_count_spin, is_summary)
        self._set_row_visible(self.timeline_step_spin, is_timeline)
        self._set_row_visible(self.timeline_batch_spin, is_timeline)
        self._set_row_visible(self.overwrite_timeline_check, is_timeline)
        self._timeline_estimate_label.setVisible(True)
        self._update_timeline_estimate()

    def _timeline_window_count(self) -> int:
        if self.end_time() < self.start_time():
            return 0
        step = max(1, int(self.timeline_step_seconds()))
        duration_ms = self.start_time().msecsTo(self.end_time())
        return int(duration_ms // (step * 1000)) + 1

    def _update_timeline_estimate(self) -> None:
        if self.run_mode() != "timeline":
            n_samples = self.sample_count()
            start_f = self.start_frame_value()
            end_f = self.end_frame_value()
            if start_f is not None and end_f is not None:
                span = abs(end_f - start_f) + 1
                actual = min(n_samples, span)
                self._timeline_estimate_label.setText(
                    f"Will sample {actual} frame(s) across frames {min(start_f, end_f)}–{max(start_f, end_f)} (1 model call)."
                )
            else:
                self._timeline_estimate_label.setText(
                    f"Will describe up to {n_samples} sampled frame(s) in 1 model call."
                )
            return
        windows = self._timeline_window_count()
        batch = max(1, int(self.timeline_batch_size()))
        requests = (windows + batch - 1) // batch if windows > 0 else 0
        msg = f"Will generate ~{windows} timestamped lines (≈{requests} model calls at {batch} images/request)."
        if self._existing_timeline_count > 0 and not self.overwrite_existing():
            msg += f" Up to {self._existing_timeline_count} cached point(s) will be reused."
        if windows >= TIMELINE_CONFIRM_THRESHOLD_WINDOWS:
            msg += " This may take a long time for long videos."
        self._timeline_estimate_label.setText(msg)

    def _apply_current_frame(self, to_start: bool) -> None:
        if self._current_frame is None:
            return
        spin = self.start_frame_spin if to_start else self.end_frame_spin
        if spin is None:
            return
        spin.blockSignals(True)
        spin.setValue(self._current_frame)
        spin.blockSignals(False)
        self._sync_time_from_frame(to_start, self._current_frame)
        self._maybe_autofill_prompt()
        self._update_timeline_estimate()

    def _swap_frames(self) -> None:
        if self.start_frame_spin is None or self.end_frame_spin is None:
            return
        a = self.start_frame_spin.value()
        b = self.end_frame_spin.value()
        self.start_frame_spin.blockSignals(True)
        self.end_frame_spin.blockSignals(True)
        self.start_frame_spin.setValue(b)
        self.end_frame_spin.setValue(a)
        self.start_frame_spin.blockSignals(False)
        self.end_frame_spin.blockSignals(False)
        self._sync_time_from_frame(True, self.start_frame_spin.value())
        self._sync_time_from_frame(False, self.end_frame_spin.value())
        self._maybe_autofill_prompt(force=True)
        self._update_timeline_estimate()

    def _sync_frames_from_times(self) -> None:
        self._sync_frame_from_time(True)
        self._sync_frame_from_time(False)
        self._maybe_autofill_prompt(force=True)
        self._update_timeline_estimate()

    def _on_segment_selected(self, index: int) -> None:
        if not self._segment_selector:
            return
        preset = self._segment_selector.itemData(index)
        if not preset:
            self._current_preset_index = -1
            return
        self._current_preset_index = index - 1 if index > 0 else -1
        start = preset.get("start")
        end = preset.get("end")
        if isinstance(start, QtCore.QTime) and start.isValid():
            self.start_edit.blockSignals(True)
            self.start_edit.setTime(start)
            self.start_edit.blockSignals(False)
        if isinstance(end, QtCore.QTime) and end.isValid():
            self.end_edit.blockSignals(True)
            self.end_edit.setTime(end)
            self.end_edit.blockSignals(False)
        if self.start_frame_spin is not None:
            start_frame_val = preset.get("start_frame")
            if isinstance(start_frame_val, int):
                self.start_frame_spin.blockSignals(True)
                self.start_frame_spin.setValue(start_frame_val)
                self.start_frame_spin.blockSignals(False)
        if self.end_frame_spin is not None:
            end_frame_val = preset.get("end_frame")
            if isinstance(end_frame_val, int):
                self.end_frame_spin.blockSignals(True)
                self.end_frame_spin.setValue(end_frame_val)
                self.end_frame_spin.blockSignals(False)
        note_text = preset.get("notes") or ""
        self.notes_edit.setText(note_text)
        self._maybe_autofill_prompt(force=True)
        self._update_timeline_estimate()

    @staticmethod
    def compose_descriptor(start: QtCore.QTime, end: QtCore.QTime, note: str) -> str:
        start_text = start.toString("HH:mm:ss")
        end_text = end.toString("HH:mm:ss")
        base = start_text if start_text == end_text else f"{start_text}-{end_text}"
        note = (note or "").strip()
        if note:
            return f"{base} ({note})"
        return base

    def _render_template(self) -> str:
        return behavior_prompting.build_behavior_narrative_prompt(
            segment_label=self.segment_descriptor(),
            subject_term=self.subject_term() or "animal",
            video_description=self.video_description(),
            instance_count=self.instance_count(),
            experiment_context=self.experiment_context(),
            behavior_definitions=self.behavior_definitions(),
            focus_points=self.focus_points(),
        )

    def _render_behavior_context_block(self) -> str:
        return behavior_prompting.format_behavior_context_block(
            video_description=self.video_description(),
            instance_count=self.instance_count(),
            experiment_context=self.experiment_context(),
            behavior_definitions=self.behavior_definitions(),
            focus_points=self.focus_points(),
        )

    def _set_prompt_text(self, text: str) -> None:
        self._prompt_updating = True
        self.prompt_edit.setPlainText(text)
        self._prompt_updating = False
        self._user_modified_prompt = False

    def _maybe_autofill_prompt(self, *_, force: bool = False) -> None:
        if not force and self._user_modified_prompt:
            return
        self._set_prompt_text(self._render_template())

    def _on_prompt_changed(self) -> None:
        if self._prompt_updating:
            return
        self._user_modified_prompt = True

    def selected_preset_index(self) -> Optional[int]:
        return self._current_preset_index if self._current_preset_index >= 0 else None

    def _handle_time_changed(self, is_start: bool) -> None:
        if self._syncing_frame:
            return
        self._syncing_time = True
        try:
            self._sync_frame_from_time(is_start)
        finally:
            self._syncing_time = False
        self._maybe_autofill_prompt()
        self._update_timeline_estimate()

    def _handle_frame_changed(self, is_start: bool, value: int) -> None:
        if self._syncing_time:
            return
        self._syncing_frame = True
        try:
            self._sync_time_from_frame(is_start, value)
        finally:
            self._syncing_frame = False
        self._maybe_autofill_prompt()
        self._update_timeline_estimate()

    def _sync_frame_from_time(self, is_start: bool) -> None:
        spin = self.start_frame_spin if is_start else self.end_frame_spin
        if spin is None or self._video_fps <= 0:
            return
        target_time = self.start_edit.time() if is_start else self.end_edit.time()
        frame_value = self._time_to_frame(target_time)
        spin.blockSignals(True)
        spin.setValue(frame_value)
        spin.blockSignals(False)

    def _sync_time_from_frame(self, is_start: bool, frame_value: int) -> None:
        if self._video_fps <= 0:
            return
        target_edit = self.start_edit if is_start else self.end_edit
        time_val = self._frame_to_time(frame_value)
        target_edit.blockSignals(True)
        target_edit.setTime(time_val)
        target_edit.blockSignals(False)

    def _time_to_frame(self, time_val: QtCore.QTime) -> int:
        if not time_val.isValid() or self._video_fps <= 0:
            return 0
        msecs = time_val.msecsSinceStartOfDay()
        frame = int(round((msecs / 1000.0) * self._video_fps))
        max_frame = max(0, self._total_frames - 1)
        return max(0, min(frame, max_frame))

    def _frame_to_time(self, frame_index: int) -> QtCore.QTime:
        if self._video_fps <= 0:
            return QtCore.QTime(0, 0, 0)
        total_msecs = int(round((frame_index / self._video_fps) * 1000))
        max_msecs = (24 * 60 * 60 * 1000) - 1
        clamped = max(0, min(total_msecs, max_msecs))
        base = QtCore.QTime(0, 0, 0)
        return base.addMSecs(clamped)

    def start_time(self) -> QtCore.QTime:
        return self.start_edit.time()

    def end_time(self) -> QtCore.QTime:
        return self.end_edit.time()

    def notes(self) -> str:
        return self.notes_edit.text().strip()

    def video_description(self) -> str:
        return self.video_description_edit.toPlainText().strip()

    def instance_count(self) -> Optional[int]:
        value = int(self.instance_count_spin.value())
        return value if value > 0 else None

    def experiment_context(self) -> str:
        return self.experiment_context_edit.toPlainText().strip()

    def behavior_definitions(self) -> str:
        return self.behavior_definitions_edit.toPlainText().strip()

    def focus_points(self) -> str:
        return self.focus_points_edit.toPlainText().strip()

    def prompt_text(self) -> str:
        return self.prompt_edit.toPlainText().strip()

    def segment_descriptor(self) -> str:
        return self.compose_descriptor(self.start_time(), self.end_time(), self.notes())

    def start_frame_value(self) -> Optional[int]:
        if self.start_frame_spin is not None:
            return self.start_frame_spin.value()
        if self._video_fps > 0:
            return self._time_to_frame(self.start_time())
        return None

    def end_frame_value(self) -> Optional[int]:
        if self.end_frame_spin is not None:
            return self.end_frame_spin.value()
        if self._video_fps > 0:
            return self._time_to_frame(self.end_time())
        return None

    def _handle_accept(self) -> None:
        if self.end_time() < self.start_time():
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid segment",
                "End time must be equal to or later than the start time.",
            )
            return
        if self.run_mode() == "timeline":
            windows = self._timeline_window_count()
            if windows >= TIMELINE_CONFIRM_THRESHOLD_WINDOWS:
                resp = QtWidgets.QMessageBox.question(
                    self,
                    "Long timeline",
                    f"This will generate about {windows} per-step descriptions.\n\n"
                    "This can take a long time and produce a large caption.\n\n"
                    "Continue?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No,
                )
                if resp != QtWidgets.QMessageBox.Yes:
                    return
        self.accept()
