from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.postprocessing import (
    FolderInspectionSummary,
    GovernorPolicy,
    IdentityGovernorResult,
    PolicyValidationReport,
    inspect_annotation_folder,
    run_identity_governor,
    run_temporal_identity_repair,
    validate_governor_policy,
)
from annolid.postprocessing._identity_common import has_annotation_frames
from annolid.postprocessing.zone_schema import load_zone_shapes
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.logger import logger


def _default_policy_template() -> dict[str, Any]:
    return {
        "metric_aliases": {
            "in_left": "zone.inside.left_zone",
            "in_right": "zone.inside.right_zone",
            "nearest": "distance.nearest",
            "area_px": "area",
        },
        "rules": [
            {
                "name": "alpha_when_right",
                "assign_label": "alpha",
                "conditions": [
                    {"metric": "in_right", "op": "eq", "value": True},
                    {"metric": "area_px", "op": "gte", "value": 80.0},
                ],
                "min_streak_frames": 2,
                "priority": 10,
            },
            {
                "name": "beta_when_left",
                "assign_label": "beta",
                "conditions": [
                    {"metric": "in_left", "op": "eq", "value": True},
                    {"metric": "area_px", "op": "gte", "value": 80.0},
                ],
                "min_streak_frames": 2,
                "priority": 10,
            },
        ],
        "ambiguity_conditions": [{"metric": "nearest", "op": "lte", "value": 5.0}],
        "max_backtrack_frames": 500,
        "max_forward_gap_frames": 1,
        "min_correction_span_frames": 1,
        "canonical_track_ids": {"alpha": "1", "beta": "2"},
    }


def _two_subject_zone_distance_template() -> dict[str, Any]:
    return {
        "metric_aliases": {
            "in_home": "zone.inside.home_zone",
            "in_target": "zone.inside.target_zone",
            "nearest": "distance.nearest",
            "area_px": "area",
        },
        "rules": [
            {
                "name": "subject_a_in_target_zone",
                "assign_label": "subject_a",
                "conditions": [
                    {"metric": "in_target", "op": "eq", "value": True},
                    {"metric": "area_px", "op": "gte", "value": 80},
                ],
                "min_streak_frames": 2,
                "priority": 10,
            },
            {
                "name": "subject_b_in_home_zone",
                "assign_label": "subject_b",
                "conditions": [
                    {"metric": "in_home", "op": "eq", "value": True},
                    {"metric": "area_px", "op": "gte", "value": 80},
                ],
                "min_streak_frames": 2,
                "priority": 10,
            },
        ],
        "ambiguity_conditions": [{"metric": "nearest", "op": "lte", "value": 6.0}],
        "max_backtrack_frames": 400,
        "max_forward_gap_frames": 1,
        "min_correction_span_frames": 1,
        "canonical_track_ids": {"subject_a": "1", "subject_b": "2"},
    }


def _three_vole_social_template() -> dict[str, Any]:
    return {
        "metric_aliases": {
            "in_left_social": "zone.inside.left_social_zone",
            "in_right_social": "zone.inside.right_social_zone",
            "near_stim_a": "distance.to_track.2",
            "near_stim_b": "distance.to_track.3",
            "nearest": "distance.nearest",
        },
        "interesting_labels": ["rover", "stim_a", "stim_b"],
        "rules": [
            {
                "name": "rover_near_stim_a",
                "assign_label": "rover",
                "conditions": [
                    {"metric": "in_left_social", "op": "eq", "value": True},
                    {"metric": "near_stim_a", "op": "lte", "value": 50.0},
                ],
                "min_streak_frames": 2,
                "priority": 12,
            },
            {
                "name": "stim_a_when_not_rover_side",
                "assign_label": "stim_a",
                "conditions": [
                    {"metric": "in_left_social", "op": "eq", "value": False},
                    {"metric": "near_stim_b", "op": "gte", "value": 20.0},
                ],
                "priority": 8,
            },
            {
                "name": "stim_b_when_not_rover_side",
                "assign_label": "stim_b",
                "conditions": [
                    {"metric": "in_right_social", "op": "eq", "value": True},
                    {"metric": "near_stim_a", "op": "gte", "value": 20.0},
                ],
                "priority": 8,
            },
        ],
        "ambiguity_conditions": [{"metric": "nearest", "op": "lte", "value": 7.0}],
        "max_backtrack_frames": 500,
        "max_forward_gap_frames": 1,
        "min_correction_span_frames": 2,
        "canonical_track_ids": {"rover": "1", "stim_a": "2", "stim_b": "3"},
    }


def _distance_only_template() -> dict[str, Any]:
    return {
        "rules": [
            {
                "name": "subject_a_far_from_track2",
                "assign_label": "subject_a",
                "conditions": [
                    {"metric": "distance.to_track.2", "op": "gte", "value": 40}
                ],
            },
            {
                "name": "subject_b_far_from_track1",
                "assign_label": "subject_b",
                "conditions": [
                    {"metric": "distance.to_track.1", "op": "gte", "value": 40}
                ],
            },
        ],
    }


def _policy_snippets() -> list[tuple[str, str, dict[str, Any]]]:
    return [
        (
            "Generic identity template",
            "Balanced default template for two identities with zone + area + ambiguity constraints.",
            _default_policy_template(),
        ),
        (
            "2-subject arena (zone + distance)",
            "For two tracked subjects in home/target zones; tune zone names and thresholds.",
            _two_subject_zone_distance_template(),
        ),
        (
            "3-vole social assay",
            "Starter for rover/stim_a/stim_b social tracking; tune track IDs, zone names, and cutoffs.",
            _three_vole_social_template(),
        ),
        (
            "Distance-only fallback",
            "No zone dependency; useful when only relative spacing is reliable.",
            _distance_only_template(),
        ),
    ]


class _NumericTableWidgetItem(QtWidgets.QTableWidgetItem):
    """QTableWidgetItem that sorts numerically when constructed with integer values."""

    def __init__(self, text: str, sort_key: int | float | None = None) -> None:
        super().__init__(text)
        self._sort_key = sort_key

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        if (
            isinstance(other, _NumericTableWidgetItem)
            and self._sort_key is not None
            and other._sort_key is not None
        ):
            return self._sort_key < other._sort_key
        return super().__lt__(other)


class _IdentityRepairWorker(QtCore.QObject):
    """Background Qt worker so long repair runs never block the UI thread."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, runner) -> None:
        super().__init__()
        self._runner = runner

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._runner()
            self.succeeded.emit(result)
        except Exception as exc:
            logger.error("Identity governor failed: %s", exc, exc_info=True)
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class IdentityGovernorDialog(QtWidgets.QDialog):
    """Interactive dialog for policy-driven and temporal-continuity identity repair."""

    jump_to_frame_requested = QtCore.Signal(int)
    repair_applied = QtCore.Signal(object)

    def __init__(
        self,
        *,
        initial_annotation_dir: str | Path | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Identity Governor")
        self.resize(1080, 790)
        self._last_result: IdentityGovernorResult | None = None
        self._last_inspection: FolderInspectionSummary | None = None
        self._snippets = _policy_snippets()
        self._worker_thread: QtCore.QThread | None = None
        self._worker: _IdentityRepairWorker | None = None
        self._build_ui(initial_annotation_dir=initial_annotation_dir)

    def _build_ui(self, *, initial_annotation_dir: str | Path | None) -> None:
        root_default = (
            str(Path(initial_annotation_dir).expanduser().resolve())
            if initial_annotation_dir
            else str(Path.cwd())
        )

        layout = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical, self)
        layout.addWidget(split, 1)

        top = QtWidgets.QWidget(split)
        top_layout = QtWidgets.QVBoxLayout(top)

        intro = QtWidgets.QLabel(
            "Policy-based and temporal-continuity identity repair for tracked instances "
            "(supports both per-frame LabelMe JSON files and AnnotationStore NDJSON).",
            top,
        )
        intro.setWordWrap(True)
        top_layout.addWidget(intro)

        form = QtWidgets.QFormLayout()
        top_layout.addLayout(form)

        annotation_row = QtWidgets.QHBoxLayout()
        self.annotation_dir_edit = QtWidgets.QLineEdit(root_default, top)
        browse_annotation_btn = QtWidgets.QPushButton("Browse...", top)
        browse_annotation_btn.clicked.connect(self._browse_annotation_dir)
        self.inspect_folder_btn = QtWidgets.QPushButton("Inspect Folder", top)
        self.inspect_folder_btn.clicked.connect(self._inspect_current_folder)
        annotation_row.addWidget(self.annotation_dir_edit, 1)
        annotation_row.addWidget(browse_annotation_btn)
        annotation_row.addWidget(self.inspect_folder_btn)
        form.addRow("Annotation Folder:", annotation_row)

        self.folder_info_label = QtWidgets.QLabel("", top)
        self.folder_info_label.setWordWrap(True)
        self.folder_info_label.setStyleSheet("color: #4b5563;")
        self.folder_info_label.setVisible(False)
        form.addRow("", self.folder_info_label)

        self.mode_combo = QtWidgets.QComboBox(top)
        self.mode_combo.addItem("Policy rules", "policy")
        self.mode_combo.addItem("Temporal continuity", "temporal")
        self.mode_combo.currentIndexChanged.connect(self._refresh_mode_ui)
        form.addRow("Repair Mode:", self.mode_combo)

        zone_row = QtWidgets.QHBoxLayout()
        self.zone_file_edit = QtWidgets.QLineEdit(top)
        self.zone_file_edit.setPlaceholderText("(Optional) path to *_zones.json")
        browse_zone_btn = QtWidgets.QPushButton("Browse...", top)
        self.browse_zone_btn = browse_zone_btn
        browse_zone_btn.clicked.connect(self._browse_zone_file)
        zone_row.addWidget(self.zone_file_edit, 1)
        zone_row.addWidget(browse_zone_btn)
        form.addRow("Zone JSON:", zone_row)

        report_row = QtWidgets.QHBoxLayout()
        self.report_path_edit = QtWidgets.QLineEdit(top)
        self.report_path_edit.setPlaceholderText(
            "(Optional) default: <annotation_dir>/identity_governor_report.json"
        )
        browse_report_btn = QtWidgets.QPushButton("Browse...", top)
        browse_report_btn.clicked.connect(self._browse_report_path)
        report_row.addWidget(self.report_path_edit, 1)
        report_row.addWidget(browse_report_btn)
        form.addRow("Report Path:", report_row)

        temporal_row = QtWidgets.QHBoxLayout()
        self.temporal_start_frame_spin = QtWidgets.QSpinBox(top)
        self.temporal_start_frame_spin.setRange(0, 1_000_000_000)
        self.temporal_start_frame_spin.setValue(0)
        self.temporal_end_frame_spin = QtWidgets.QSpinBox(top)
        self.temporal_end_frame_spin.setRange(-1, 1_000_000_000)
        self.temporal_end_frame_spin.setSpecialValueText("All")
        self.temporal_end_frame_spin.setValue(-1)
        self.temporal_expected_count_spin = QtWidgets.QSpinBox(top)
        self.temporal_expected_count_spin.setRange(0, 200)
        self.temporal_expected_count_spin.setSpecialValueText("Auto")
        self.temporal_expected_count_spin.setValue(0)
        self.temporal_gap_spin = QtWidgets.QSpinBox(top)
        self.temporal_gap_spin.setRange(0, 10_000)
        self.temporal_gap_spin.setValue(5)
        self.temporal_distance_spin = QtWidgets.QDoubleSpinBox(top)
        self.temporal_distance_spin.setRange(0.0, 1_000_000.0)
        self.temporal_distance_spin.setDecimals(1)
        self.temporal_distance_spin.setValue(80.0)
        self.temporal_distance_spin.setSuffix(" px")
        temporal_row.addWidget(QtWidgets.QLabel("Start", top))
        temporal_row.addWidget(self.temporal_start_frame_spin)
        temporal_row.addWidget(QtWidgets.QLabel("End", top))
        temporal_row.addWidget(self.temporal_end_frame_spin)
        temporal_row.addWidget(QtWidgets.QLabel("Count", top))
        temporal_row.addWidget(self.temporal_expected_count_spin)
        temporal_row.addWidget(QtWidgets.QLabel("Gap", top))
        temporal_row.addWidget(self.temporal_gap_spin)
        temporal_row.addWidget(QtWidgets.QLabel("Distance", top))
        temporal_row.addWidget(self.temporal_distance_spin)
        temporal_row.addStretch(1)
        self.temporal_controls = [
            self.temporal_expected_count_spin,
            self.temporal_gap_spin,
            self.temporal_distance_spin,
        ]
        form.addRow("Range & Temporal:", temporal_row)

        policy_actions = QtWidgets.QHBoxLayout()
        self.template_combo = QtWidgets.QComboBox(top)
        self.template_combo.addItems([snippet[0] for snippet in self._snippets])
        self.template_combo.currentIndexChanged.connect(self._refresh_template_hint)
        self.insert_template_btn = QtWidgets.QPushButton("Insert Template", top)
        self.insert_template_btn.clicked.connect(self._insert_selected_template)
        self.load_policy_btn = QtWidgets.QPushButton("Load Policy...", top)
        self.load_policy_btn.clicked.connect(self._load_policy_json)
        self.save_policy_btn = QtWidgets.QPushButton("Save Policy...", top)
        self.save_policy_btn.clicked.connect(self._save_policy_json)
        self.format_policy_btn = QtWidgets.QPushButton("Format JSON", top)
        self.format_policy_btn.clicked.connect(self._format_policy_json)
        self.validate_policy_btn = QtWidgets.QPushButton("Validate", top)
        self.validate_policy_btn.clicked.connect(self._validate_policy_ui)
        policy_actions.addWidget(self.template_combo, 1)
        policy_actions.addWidget(self.insert_template_btn)
        policy_actions.addWidget(self.load_policy_btn)
        policy_actions.addWidget(self.save_policy_btn)
        policy_actions.addWidget(self.format_policy_btn)
        policy_actions.addWidget(self.validate_policy_btn)
        top_layout.addLayout(policy_actions)

        self.template_hint_label = QtWidgets.QLabel(top)
        self.template_hint_label.setWordWrap(True)
        self.template_hint_label.setStyleSheet("color: #4b5563;")
        top_layout.addWidget(self.template_hint_label)

        self.validation_label = QtWidgets.QLabel("", top)
        self.validation_label.setWordWrap(True)
        self.validation_label.setVisible(False)
        top_layout.addWidget(self.validation_label)

        self.policy_edit = QtWidgets.QPlainTextEdit(top)
        self.policy_edit.setPlaceholderText("Paste policy JSON (or YAML) here...")
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.policy_edit.setFont(font)
        self.policy_edit.setPlainText(
            json.dumps(_default_policy_template(), ensure_ascii=False, indent=2)
        )
        self._refresh_template_hint()
        self._refresh_mode_ui()
        top_layout.addWidget(self.policy_edit, 1)

        run_bar = QtWidgets.QHBoxLayout()
        self.preview_btn = QtWidgets.QPushButton("Preview (Dry-Run)", top)
        self.preview_btn.clicked.connect(lambda: self._start_run(apply_changes=False))
        self.apply_btn = QtWidgets.QPushButton("Apply Fixes", top)
        self.apply_btn.clicked.connect(lambda: self._start_run(apply_changes=True))
        self.apply_btn.setStyleSheet(
            "QPushButton { background-color: #b43f3f; color: white; font-weight: 600; }"
        )
        self.progress_bar = QtWidgets.QProgressBar(top)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setVisible(False)
        run_bar.addWidget(self.preview_btn)
        run_bar.addWidget(self.apply_btn)
        run_bar.addWidget(self.progress_bar)
        run_bar.addStretch(1)
        top_layout.addLayout(run_bar)

        bottom = QtWidgets.QWidget(split)
        bottom_layout = QtWidgets.QVBoxLayout(bottom)

        self.summary_label = QtWidgets.QLabel("No run yet.", bottom)
        self.summary_label.setWordWrap(True)
        bottom_layout.addWidget(self.summary_label)

        self.results_tabs = QtWidgets.QTabWidget(bottom)

        self.corrections_table = QtWidgets.QTableWidget(0, 9, self.results_tabs)
        self.corrections_table.setHorizontalHeaderLabels(
            [
                "Track ID",
                "From",
                "To",
                "Frame Start",
                "Frame End",
                "Rule",
                "Evidence Start",
                "Evidence End",
                "Count",
            ]
        )
        self.corrections_table.horizontalHeader().setStretchLastSection(True)
        self.corrections_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.corrections_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.corrections_table.setSortingEnabled(True)
        self.corrections_table.horizontalHeader().setSortIndicator(
            3, QtCore.Qt.AscendingOrder
        )
        self.corrections_table.cellDoubleClicked.connect(
            self._on_correction_row_activated
        )
        self.results_tabs.addTab(self.corrections_table, "Corrections (0)")

        self.diagnostics_table = QtWidgets.QTableWidget(0, 4, self.results_tabs)
        self.diagnostics_table.setHorizontalHeaderLabels(
            ["Frame", "Severity", "Issue", "Details"]
        )
        self.diagnostics_table.horizontalHeader().setStretchLastSection(True)
        self.diagnostics_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.diagnostics_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.diagnostics_table.setSortingEnabled(True)
        self.diagnostics_table.horizontalHeader().setSortIndicator(
            0, QtCore.Qt.AscendingOrder
        )
        self.diagnostics_table.cellDoubleClicked.connect(
            self._on_diagnostic_row_activated
        )
        self.results_tabs.addTab(self.diagnostics_table, "Diagnostics (0)")

        bottom_layout.addWidget(self.results_tabs, 1)

        footer = QtWidgets.QHBoxLayout()
        self.open_report_btn = QtWidgets.QPushButton("Open Report", bottom)
        self.open_report_btn.setEnabled(False)
        self.open_report_btn.clicked.connect(self._open_report)
        hint_jump = QtWidgets.QLabel(
            "Tip: Double-click any row to jump to that frame in the viewer.",
            bottom,
        )
        hint_jump.setStyleSheet("color: #6b7280;")
        self.close_btn = QtWidgets.QPushButton("Close", bottom)
        self.close_btn.clicked.connect(self.reject)
        footer.addWidget(self.open_report_btn)
        footer.addWidget(hint_jump)
        footer.addStretch(1)
        footer.addWidget(self.close_btn)
        bottom_layout.addLayout(footer)

        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

    def _template_payload(self, index: int) -> dict[str, Any]:
        if not self._snippets:
            return _default_policy_template()
        safe_index = max(0, min(int(index), len(self._snippets) - 1))
        return copy.deepcopy(self._snippets[safe_index][2])

    def _refresh_template_hint(self) -> None:
        if not self._snippets:
            self.template_hint_label.setText("")
            return
        safe_index = max(
            0, min(self.template_combo.currentIndex(), len(self._snippets) - 1)
        )
        self.template_hint_label.setText(self._snippets[safe_index][1])

    def _repair_mode(self) -> str:
        data = self.mode_combo.currentData() if hasattr(self, "mode_combo") else None
        return str(data or "policy")

    def _refresh_mode_ui(self) -> None:
        temporal = self._repair_mode() == "temporal"
        for widget in getattr(self, "temporal_controls", []):
            widget.setEnabled(temporal)
        self.zone_file_edit.setEnabled(not temporal)
        self.browse_zone_btn.setEnabled(not temporal)
        for widget in (
            self.template_combo,
            self.insert_template_btn,
            self.load_policy_btn,
            self.save_policy_btn,
            self.format_policy_btn,
            self.validate_policy_btn,
            self.policy_edit,
        ):
            widget.setEnabled(not temporal)
        default_report = (
            "temporal_identity_repair_report.json"
            if temporal
            else "identity_governor_report.json"
        )
        self.report_path_edit.setPlaceholderText(
            f"(Optional) default: <annotation_dir>/{default_report}"
        )
        self.template_hint_label.setText(
            "Uses multi-cue frame-to-frame continuity (centroid, velocity, overlap, area, orientation); "
            "best for CUTIE/SAM outputs with one stable label per animal."
            if temporal
            else self._snippets[
                max(0, min(self.template_combo.currentIndex(), len(self._snippets) - 1))
            ][1]
        )
        if temporal:
            self.validation_label.setVisible(False)

    def _insert_selected_template(self) -> None:
        payload = self._template_payload(self.template_combo.currentIndex())
        self.policy_edit.setPlainText(json.dumps(payload, ensure_ascii=False, indent=2))
        self._set_validation_status("", kind="none")

    def _browse_annotation_dir(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select annotation folder",
            self.annotation_dir_edit.text().strip() or str(Path.cwd()),
        )
        if selected:
            self.annotation_dir_edit.setText(selected)
            self._inspect_current_folder(quiet=True)

    def _inspect_current_folder(
        self, *, quiet: bool = False
    ) -> FolderInspectionSummary | None:
        raw_dir = self.annotation_dir_edit.text().strip()
        if not raw_dir:
            return None
        folder = Path(raw_dir).expanduser()
        try:
            summary = inspect_annotation_folder(folder, max_frames=200)
        except Exception as exc:
            if not quiet:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Folder Inspection Failed",
                    f"Could not inspect folder:\n{exc}",
                )
            self.folder_info_label.setVisible(False)
            return None

        self._last_inspection = summary
        if summary.discovered_zone_files and not self.zone_file_edit.text().strip():
            self.zone_file_edit.setText(str(summary.discovered_zone_files[0]))

        parts: list[str] = [
            f"Frames: {summary.frame_count} "
            f"(JSON: {summary.disk_json_frames}, Store: {summary.store_frames})"
        ]
        if summary.min_frame is not None and summary.max_frame is not None:
            parts.append(f"Span: {summary.min_frame}..{summary.max_frame}")
        if summary.estimated_instance_count is not None:
            parts.append(f"Est. instances/frame: {summary.estimated_instance_count}")
        if summary.label_counts:
            top_labels = ", ".join(list(summary.label_counts.keys())[:6])
            extra = (
                f" (+{len(summary.label_counts) - 6})"
                if len(summary.label_counts) > 6
                else ""
            )
            parts.append(f"Labels: {top_labels}{extra}")
        if summary.discovered_zone_files:
            parts.append(f"Zones: {summary.discovered_zone_files[0].name}")
        extras: list[str] = []
        if summary.has_body_parts:
            extras.append("body parts")
        if summary.has_keypoints:
            extras.append("keypoints")
        if extras:
            parts.append(f"Child annotations: {', '.join(extras)}")

        self.folder_info_label.setText(" | ".join(parts))
        self.folder_info_label.setVisible(True)
        return summary

    def _browse_zone_file(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select zone JSON",
            self.zone_file_edit.text().strip()
            or self.annotation_dir_edit.text().strip(),
            "JSON Files (*.json)",
        )
        if selected:
            self.zone_file_edit.setText(selected)

    def _browse_report_path(self) -> None:
        default_name = (
            "temporal_identity_repair_report.json"
            if self._repair_mode() == "temporal"
            else "identity_governor_report.json"
        )
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save report as",
            self.report_path_edit.text().strip()
            or str(Path(self.annotation_dir_edit.text().strip() or ".") / default_name),
            "JSON Files (*.json)",
        )
        if selected:
            self.report_path_edit.setText(selected)

    def _load_policy_json(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Load policy JSON or YAML",
            self.annotation_dir_edit.text().strip() or str(Path.cwd()),
            "Policy Files (*.json *.yaml *.yml);;JSON Files (*.json);;YAML Files (*.yaml *.yml)",
        )
        if not selected:
            return
        try:
            path = Path(selected)
            text = path.read_text(encoding="utf-8")
            if path.suffix.lower() in {".yaml", ".yml"}:
                import yaml  # type: ignore[import-untyped]

                payload = yaml.safe_load(text)
            else:
                payload = json.loads(text)
            if not isinstance(payload, Mapping):
                raise ValueError("Policy file must contain a JSON/YAML object.")
            self.policy_edit.setPlainText(
                json.dumps(dict(payload), ensure_ascii=False, indent=2)
            )
            self._validate_policy_ui(show_dialog=False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "Invalid Policy File", f"Failed to load policy:\n{exc}"
            )

    def _save_policy_json(self) -> None:
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save policy JSON or YAML",
            self.annotation_dir_edit.text().strip() or str(Path.cwd()),
            "JSON Files (*.json);;YAML Files (*.yaml *.yml)",
        )
        if not selected:
            return
        try:
            payload = self._parse_policy()
            target = Path(selected)
            if target.suffix.lower() in {".yaml", ".yml"}:
                import yaml  # type: ignore[import-untyped]

                rendered = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
                atomic_write_text(target, rendered, encoding="utf-8")
            else:
                atomic_write_json(
                    target, payload, indent=2, ensure_ascii=False, trailing_newline=True
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, "Save Failed", f"Could not save policy:\n{exc}"
            )

    def _format_policy_json(self) -> None:
        try:
            payload = self._parse_policy()
            self.policy_edit.setPlainText(
                json.dumps(payload, ensure_ascii=False, indent=2)
            )
            self._validate_policy_ui(show_dialog=False)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, "Invalid Policy", f"Policy is invalid:\n{exc}"
            )

    def _load_optional_zone_specs(self):
        zone_text = self.zone_file_edit.text().strip()
        if not zone_text:
            return None, False, None
        zone_path = Path(zone_text).expanduser()
        if not zone_path.exists() or not zone_path.is_file():
            return None, True, f"Zone file not found: {zone_path}"
        try:
            payload = json.loads(zone_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return None, True, f"Invalid zone JSON '{zone_path}': {exc}"
        if not isinstance(payload, Mapping):
            return None, True, f"Zone file '{zone_path}' must contain a JSON object."
        return load_zone_shapes(payload), True, None

    def _set_validation_status(self, message: str, *, kind: str) -> None:
        if not message or kind == "none":
            self.validation_label.setText("")
            self.validation_label.setVisible(False)
            return
        palette = {
            "ok": "color: #166534; font-weight: 500;",
            "warn": "color: #92400e; font-weight: 500;",
            "error": "color: #991b1b; font-weight: 600;",
        }
        self.validation_label.setStyleSheet(palette.get(kind, "color: #374151;"))
        self.validation_label.setText(message)
        self.validation_label.setVisible(True)

    def _parse_policy_raw(self) -> dict[str, Any]:
        raw = self.policy_edit.toPlainText().strip()
        if not raw:
            raise ValueError("Policy JSON cannot be empty.")
        try:
            payload = json.loads(raw)
        except Exception as json_exc:
            # Allow YAML input if valid YAML object.
            try:
                import yaml  # type: ignore[import-untyped]

                payload = yaml.safe_load(raw)
            except Exception:
                raise ValueError(f"JSON parse error: {json_exc}") from json_exc
            if not isinstance(payload, Mapping):
                raise ValueError(f"JSON parse error: {json_exc}") from json_exc
        if not isinstance(payload, Mapping):
            raise ValueError("Policy must be a JSON/YAML object.")
        return dict(payload)

    def _parse_policy(self) -> dict[str, Any]:
        payload = self._parse_policy_raw()
        validation = validate_governor_policy(payload)
        if not validation.is_valid:
            raise ValueError("; ".join(validation.errors))
        GovernorPolicy.from_dict(payload)
        return payload

    def _validate_policy_ui(
        self, *, show_dialog: bool = False
    ) -> PolicyValidationReport:
        try:
            payload = self._parse_policy_raw()
        except Exception as exc:
            report = PolicyValidationReport(errors=(str(exc),))
            self._set_validation_status(f"Invalid policy: {exc}", kind="error")
            if show_dialog:
                QtWidgets.QMessageBox.warning(self, "Invalid Policy", str(exc))
            return report

        zone_specs, zone_provided, zone_error = self._load_optional_zone_specs()
        if zone_error:
            report = PolicyValidationReport(errors=(zone_error,))
            self._set_validation_status(f"Zone file error: {zone_error}", kind="error")
            if show_dialog:
                QtWidgets.QMessageBox.warning(self, "Invalid Zone File", zone_error)
            return report
        report = validate_governor_policy(
            payload,
            zone_specs=zone_specs,
            zone_file_provided=zone_provided,
        )
        if not report.is_valid:
            msg = "Policy error: " + "; ".join(report.errors)
            self._set_validation_status(msg, kind="error")
        elif report.warnings:
            msg = "Valid with warnings: " + " | ".join(report.warnings)
            self._set_validation_status(msg, kind="warn")
        else:
            rule_count = len(GovernorPolicy.from_dict(payload).rules)
            self._set_validation_status(
                f"Policy valid ({rule_count} rule(s)).", kind="ok"
            )
        return report

    def _validated_inputs(
        self,
    ) -> (
        tuple[
            Path,
            str,
            dict[str, Any],
            str | None,
            str | None,
            dict[str, Any],
        ]
        | None
    ):
        annotation_dir = Path(
            self.annotation_dir_edit.text().strip() or "."
        ).expanduser()
        if not annotation_dir.exists() or not annotation_dir.is_dir():
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Folder",
                f"Annotation folder not found:\n{annotation_dir}",
            )
            return None
        if not has_annotation_frames(annotation_dir):
            QtWidgets.QMessageBox.warning(
                self,
                "No Frame Annotations",
                "The selected annotation folder has no frame JSON files or AnnotationStore records.",
            )
            return None

        start_frame = int(self.temporal_start_frame_spin.value())
        end_raw = int(self.temporal_end_frame_spin.value())
        end_frame = end_raw if end_raw >= 0 else None
        if end_frame is not None and end_frame < start_frame:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Frame Range",
                f"End frame ({end_frame}) cannot be less than Start frame ({start_frame}).",
            )
            return None

        mode = self._repair_mode()
        policy: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if mode == "temporal":
            expected_count = int(self.temporal_expected_count_spin.value())
            options = {
                "start_frame": start_frame,
                "expected_instance_count": expected_count or None,
                "max_gap_frames": int(self.temporal_gap_spin.value()),
                "max_match_distance": float(self.temporal_distance_spin.value()),
            }
            if end_frame is not None:
                options["end_frame"] = end_frame
        else:
            try:
                policy = self._parse_policy()
            except Exception as exc:
                self._set_validation_status(f"Invalid policy: {exc}", kind="error")
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Policy", f"Could not parse policy:\n{exc}"
                )
                return None
            if start_frame > 0:
                options["start_frame"] = start_frame
            if end_frame is not None:
                options["end_frame"] = end_frame

        zone_path = self.zone_file_edit.text().strip()
        if zone_path and mode != "temporal":
            zone_file = Path(zone_path).expanduser()
            if not zone_file.exists() or not zone_file.is_file():
                QtWidgets.QMessageBox.warning(
                    self, "Invalid Zone File", f"Zone file not found:\n{zone_file}"
                )
                return None
            zone_value = str(zone_file)
        else:
            zone_value = None

        report_text = self.report_path_edit.text().strip()
        report_value = str(Path(report_text).expanduser()) if report_text else None
        return annotation_dir, mode, policy, zone_value, report_value, options

    def _confirm_apply(self) -> bool:
        hint = ""
        if self._last_result is not None and self._last_result.dry_run:
            hint = (
                f"\nLast preview proposed {len(self._last_result.proposed_corrections)} "
                "correction span(s)."
            )
        answer = QtWidgets.QMessageBox.question(
            self,
            "Confirm Apply",
            (
                "This will rewrite frame annotations (JSON files and/or AnnotationStore "
                "NDJSON records) for corrected spans."
                f"{hint}\n\n"
                "Run apply mode now?"
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return answer == QtWidgets.QMessageBox.Yes

    def _execute_repair(
        self,
        *,
        annotation_dir: Path,
        mode: str,
        policy: dict[str, Any],
        zone_file: str | None,
        report_path: str | None,
        options: dict[str, Any],
        apply_changes: bool,
    ) -> IdentityGovernorResult:
        if mode == "temporal":
            return run_temporal_identity_repair(
                annotation_dir=annotation_dir,
                apply_changes=apply_changes,
                report_path=report_path,
                **options,
            )
        return run_identity_governor(
            annotation_dir=annotation_dir,
            policy=policy,
            zone_file=zone_file,
            apply_changes=apply_changes,
            report_path=report_path,
            **options,
        )

    def _set_running_state(self, running: bool, *, apply_changes: bool = False) -> None:
        self.preview_btn.setEnabled(not running)
        self.apply_btn.setEnabled(not running)
        self.inspect_folder_btn.setEnabled(not running)
        self.mode_combo.setEnabled(not running)
        self.annotation_dir_edit.setEnabled(not running)
        self.report_path_edit.setEnabled(not running)
        self.close_btn.setEnabled(not running)
        self.progress_bar.setVisible(running)
        set_widget_busy_cursor(self, running)
        if running:
            verb = (
                "Applying identity fixes"
                if apply_changes
                else "Running dry-run preview"
            )
            self.summary_label.setText(f"{verb}...")
        else:
            self._refresh_mode_ui()

    def _start_run(self, *, apply_changes: bool) -> None:
        if self._worker_thread is not None:
            return
        validated = self._validated_inputs()
        if validated is None:
            return
        annotation_dir, mode, policy, zone_file, report_path, options = validated
        if apply_changes and not self._confirm_apply():
            return

        from annolid.gui.qt_threads import attach_worker_to_thread

        self._set_running_state(True, apply_changes=apply_changes)
        worker = _IdentityRepairWorker(
            lambda: self._execute_repair(
                annotation_dir=annotation_dir,
                mode=mode,
                policy=policy,
                zone_file=zone_file,
                report_path=report_path,
                options=options,
                apply_changes=apply_changes,
            )
        )

        def _on_succeeded(result: IdentityGovernorResult) -> None:
            set_widget_busy_cursor(self, False)
            self._render_result(result)
            if not result.dry_run and result.updated_files > 0:
                self.repair_applied.emit(result)

        def _on_failed(err_text: str) -> None:
            set_widget_busy_cursor(self, False)
            self.summary_label.setText(f"Run failed: {err_text}")
            QtWidgets.QMessageBox.critical(
                self,
                "Identity Governor Error",
                f"Failed to run identity governor:\n{err_text}",
            )

        def _cleanup() -> None:
            self._set_running_state(False)
            self._worker = None
            self._worker_thread = None
            self._worker_bridge = None

        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=_cleanup,
        )
        thread.started.connect(worker.run)
        bridge.connect(worker.succeeded, _on_succeeded, arity=1)
        bridge.connect(worker.failed, _on_failed, arity=1)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)

        self._worker_thread = thread
        self._worker = worker
        self._worker_bridge = bridge
        thread.start()

    def _run(self, *, apply_changes: bool) -> None:
        """Synchronous execution entry point preserved for direct callers and unit tests."""
        validated = self._validated_inputs()
        if validated is None:
            return
        annotation_dir, mode, policy, zone_file, report_path, options = validated
        if apply_changes and not self._confirm_apply():
            return

        set_widget_busy_cursor(self, True)
        try:
            result = self._execute_repair(
                annotation_dir=annotation_dir,
                mode=mode,
                policy=policy,
                zone_file=zone_file,
                report_path=report_path,
                options=options,
                apply_changes=apply_changes,
            )
            set_widget_busy_cursor(self, False)
            self._render_result(result)
            if not result.dry_run and result.updated_files > 0:
                self.repair_applied.emit(result)
        except Exception as exc:
            set_widget_busy_cursor(self, False)
            logger.error("Identity governor failed: %s", exc, exc_info=True)
            QtWidgets.QMessageBox.critical(
                self,
                "Identity Governor Error",
                f"Failed to run identity governor:\n{exc}",
            )
        finally:
            set_widget_busy_cursor(self, False)

    def _populate_diagnostics(self, result: IdentityGovernorResult) -> int:
        rows: list[tuple[int | None, str, str, str]] = []
        for warning in result.warnings:
            rows.append((None, "Warning", "policy_or_audit_warning", str(warning)))
        for event in result.quality_events:
            frame_raw = event.get("frame")
            try:
                frame_num: int | None = (
                    int(frame_raw) if frame_raw is not None else None
                )
            except (TypeError, ValueError):
                frame_num = None
            issue = str(event.get("issue") or "")
            severity = (
                "Info"
                if issue in {"id_switch_corrected", "missing_id_filled"}
                else "Warning"
            )
            details_parts = [
                f"{key}={val}"
                for key, val in event.items()
                if key not in {"frame", "issue"}
            ]
            rows.append((frame_num, severity, issue, ", ".join(details_parts)))

        was_sorting = self.diagnostics_table.isSortingEnabled()
        self.diagnostics_table.setSortingEnabled(False)
        self.diagnostics_table.setRowCount(len(rows))
        for row_idx, (frame_num, severity, issue, details) in enumerate(rows):
            frame_item = _NumericTableWidgetItem(
                str(frame_num) if frame_num is not None else "-",
                sort_key=frame_num if frame_num is not None else -1,
            )
            self.diagnostics_table.setItem(row_idx, 0, frame_item)
            self.diagnostics_table.setItem(
                row_idx, 1, QtWidgets.QTableWidgetItem(severity)
            )
            self.diagnostics_table.setItem(
                row_idx, 2, QtWidgets.QTableWidgetItem(issue)
            )
            self.diagnostics_table.setItem(
                row_idx, 3, QtWidgets.QTableWidgetItem(details)
            )
        self.diagnostics_table.resizeColumnsToContents()
        self.diagnostics_table.setSortingEnabled(was_sorting)
        self.results_tabs.setTabText(1, f"Diagnostics ({len(rows)})")
        return len(rows)

    def _render_result(self, result: IdentityGovernorResult) -> None:
        self._last_result = result
        corrections = list(result.proposed_corrections)

        was_sorting = self.corrections_table.isSortingEnabled()
        self.corrections_table.setSortingEnabled(False)
        self.corrections_table.setRowCount(len(corrections))
        for row_idx, correction in enumerate(corrections):
            items = [
                QtWidgets.QTableWidgetItem(str(correction.track_id)),
                QtWidgets.QTableWidgetItem(str(correction.observed_label)),
                QtWidgets.QTableWidgetItem(str(correction.corrected_label)),
                _NumericTableWidgetItem(
                    str(correction.frame_start), sort_key=int(correction.frame_start)
                ),
                _NumericTableWidgetItem(
                    str(correction.frame_end), sort_key=int(correction.frame_end)
                ),
                QtWidgets.QTableWidgetItem(str(correction.rule_name)),
                _NumericTableWidgetItem(
                    str(correction.rule_frame_start),
                    sort_key=int(correction.rule_frame_start),
                ),
                _NumericTableWidgetItem(
                    str(correction.rule_frame_end),
                    sort_key=int(correction.rule_frame_end),
                ),
                _NumericTableWidgetItem(
                    str(correction.observation_count),
                    sort_key=int(correction.observation_count),
                ),
            ]
            for col_idx, item in enumerate(items):
                self.corrections_table.setItem(row_idx, col_idx, item)
        self.corrections_table.resizeColumnsToContents()
        self.corrections_table.setSortingEnabled(was_sorting)
        self.results_tabs.setTabText(0, f"Corrections ({len(corrections)})")

        diag_count = self._populate_diagnostics(result)

        mode_text = "Apply" if not result.dry_run else "Preview"
        summary_parts = [
            f"{mode_text} complete.",
            f"Corrections: {len(corrections)}",
            f"Scanned files: {result.scanned_files}",
            f"Scanned observations: {result.scanned_observations}",
            f"Updated files: {result.updated_files}",
            f"Updated shapes: {result.updated_shapes}",
        ]
        if diag_count > 0:
            summary_parts.append(f"Diagnostics: {diag_count}")
        self.summary_label.setText(" | ".join(summary_parts))
        self.open_report_btn.setEnabled(bool(result.report_path))

        warning_note = ""
        if result.warnings:
            warning_note = "\n\nWarnings:\n- " + "\n- ".join(result.warnings)

        if result.dry_run:
            QtWidgets.QMessageBox.information(
                self,
                "Preview Complete",
                (
                    f"Preview complete.\n\n"
                    f"Proposed corrections: {len(corrections)}\n"
                    f"Diagnostics: {diag_count}\n"
                    f"Report: {result.report_path}"
                    f"{warning_note}"
                ),
            )
        else:
            QtWidgets.QMessageBox.information(
                self,
                "Apply Complete",
                (
                    f"Identity repair complete.\n\n"
                    f"Updated files: {result.updated_files}\n"
                    f"Updated shapes: {result.updated_shapes}\n"
                    f"Report: {result.report_path}"
                    f"{warning_note}"
                ),
            )

    def _on_correction_row_activated(self, row: int, _col: int) -> None:
        item = self.corrections_table.item(row, 3)
        if item is None:
            return
        try:
            frame_idx = int(item.text())
        except (TypeError, ValueError):
            return
        self.jump_to_frame_requested.emit(frame_idx)

    def _on_diagnostic_row_activated(self, row: int, _col: int) -> None:
        item = self.diagnostics_table.item(row, 0)
        if item is None:
            return
        try:
            frame_idx = int(item.text())
        except (TypeError, ValueError):
            return
        self.jump_to_frame_requested.emit(frame_idx)

    def _open_report(self) -> None:
        if self._last_result is None:
            return
        report_path = Path(self._last_result.report_path)
        if not report_path.exists():
            QtWidgets.QMessageBox.warning(
                self, "Missing Report", f"Report file not found:\n{report_path}"
            )
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(report_path)))

    def _is_repair_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.isRunning()

    def reject(self) -> None:
        if self._is_repair_running():
            QtWidgets.QMessageBox.information(
                self,
                "Repair Running",
                "Identity repair is currently running. Please wait for it to finish.",
            )
            return
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._is_repair_running():
            QtWidgets.QMessageBox.information(
                self,
                "Repair Running",
                "Identity repair is currently running. Please wait for it to finish.",
            )
            event.ignore()
            return
        super().closeEvent(event)
