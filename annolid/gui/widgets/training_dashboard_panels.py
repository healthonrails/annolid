"""UI tab/toolbar/run-list/inspector panel builders and renderers for TrainingDashboardWidget."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.tensorboard import TensorBoardEmbedWidget
from annolid.gui.widgets.training_charts import (
    RunComparisonMatrixWidget,
    SystemTelemetryWidget,
    TrainingArtifactsGalleryWidget,
    TrainingMetricsCanvas,
)
from annolid.gui.widgets.training_dashboard_charts import (
    TrainingRunState,
    _format_metric,
    _format_timestamp,
    collect_artifact_badges,
    collect_signal_badges,
    format_progress_state,
    format_run_info_lines,
)
from annolid.services.training_monitor import RunMetadata, tail_log_text
from annolid.utils.logger import logger

__all__ = [
    "TrainingDashboardPanelsMixin",
]


class TrainingDashboardPanelsMixin:
    """UI construction and panel rendering mixin composed into TrainingDashboardWidget."""

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Header row
        header = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(2)
        title = QtWidgets.QLabel(self.tr("Training Monitor & Visualization"))
        t_font = title.font()
        t_font.setPointSize(max(13, t_font.pointSize() + 3))
        t_font.setBold(True)
        title.setFont(t_font)
        self.summary_subtitle = QtWidgets.QLabel(
            self.tr(
                "Monitor live training runs, compare curves, browse plots, and launch TensorBoard."
            )
        )
        self.summary_subtitle.setProperty("muted", True)
        title_box.addWidget(title)
        title_box.addWidget(self.summary_subtitle)
        header.addLayout(title_box, 1)

        right_header = QtWidgets.QVBoxLayout()
        right_header.setSpacing(2)
        badge_row = QtWidgets.QHBoxLayout()
        badge_row.setSpacing(8)
        self.live_summary_badge = QtWidgets.QLabel(self.tr("0 active · 0 runs"))
        badge_font = self.live_summary_badge.font()
        badge_font.setBold(True)
        self.live_summary_badge.setFont(badge_font)

        self.train_new_btn = QtWidgets.QPushButton(self.tr("Train Model…"), self)
        self.train_new_btn.setToolTip(
            self.tr("Launch the Training Wizard or Train Models dialog")
        )
        train_menu = QtWidgets.QMenu(self.train_new_btn)
        train_menu.addAction(
            self.tr("Training Wizard (Guided)…"),
            lambda: self.train_model_requested.emit("wizard"),
        )
        train_menu.addAction(
            self.tr("Train Models (Advanced Dialog)…"),
            lambda: self.train_model_requested.emit("dialog"),
        )
        train_menu.addAction(
            self.tr("FastPose Studio…"),
            lambda: self.train_model_requested.emit("fastpose_studio"),
        )
        self.train_new_btn.setMenu(train_menu)

        self.export_menu_btn = QtWidgets.QPushButton(self.tr("Export / Trackers"), self)
        export_menu = QtWidgets.QMenu(self.export_menu_btn)
        export_menu.addAction(
            self.tr("Export HTML5 + SVG Report…"), self._export_experiment_report
        )
        export_menu.addAction(
            self.tr("Export Comparison CSV…"), self._export_comparison_csv
        )
        export_menu.addSeparator()
        export_menu.addAction(self.tr("Export Runs to MLflow…"), self._export_to_mlflow)
        export_menu.addAction(
            self.tr("Export Selected Run to W&B (Offline)…"), self._export_to_wandb
        )
        export_menu.addAction(
            self.tr("Export Selected Run to Rerun (.rrd)…"), self._export_to_rerun
        )
        export_menu.addSeparator()
        export_menu.addAction(
            self.tr("External Trackers Status…"), self._show_trackers_status
        )
        self.export_menu_btn.setMenu(export_menu)

        badge_row.addStretch(1)
        badge_row.addWidget(self.live_summary_badge)
        badge_row.addWidget(self.train_new_btn)
        badge_row.addWidget(self.export_menu_btn)
        right_header.addLayout(badge_row)

        self.telemetry_status_label = QtWidgets.QLabel(self.tr("System: —"), self)
        self.telemetry_status_label.setProperty("muted", True)
        self.telemetry_status_label.setAlignment(QtCore.Qt.AlignRight)
        right_header.addWidget(self.telemetry_status_label)
        header.addLayout(right_header)
        layout.addLayout(header)

        # Runs root bar
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(6)
        self.runs_root_edit = QtWidgets.QLineEdit(self)
        self.runs_root_edit.setPlaceholderText(
            self.tr(
                "Runs root (shared across YOLO, FastPose, DINO KPSEG, R-CNN, and behavior classifiers)"
            )
        )
        self.runs_root_browse = QtWidgets.QPushButton(self.tr("Browse…"))
        self.runs_root_browse.clicked.connect(self._browse_runs_root)
        self.refresh_btn = QtWidgets.QPushButton(self.tr("Rescan Runs"))
        self.refresh_btn.clicked.connect(self._refresh_runs_list)
        self.open_root_top_btn = QtWidgets.QPushButton(self.tr("Open Root"))
        self.open_root_top_btn.clicked.connect(self._open_runs_root)

        bar.addWidget(QtWidgets.QLabel(self.tr("Runs root:")))
        bar.addWidget(self.runs_root_edit, 1)
        bar.addWidget(self.runs_root_browse)
        bar.addWidget(self.refresh_btn)
        bar.addWidget(self.open_root_top_btn)
        layout.addLayout(bar)

        # TensorBoard control strip
        tb_frame = QtWidgets.QFrame(self)
        tb_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        tb_bar = QtWidgets.QHBoxLayout(tb_frame)
        tb_bar.setContentsMargins(8, 6, 8, 6)
        tb_bar.setSpacing(6)

        tb_bar.addWidget(QtWidgets.QLabel(self.tr("TensorBoard Scope:")))
        self.tb_scope_combo = QtWidgets.QComboBox(tb_frame)
        self.tb_scope_combo.addItem(self.tr("Selected Run"), "selected")
        self.tb_scope_combo.addItem(self.tr("Compare Checked Runs"), "compared")
        self.tb_scope_combo.addItem(self.tr("All Runs (Root)"), "root")
        tb_bar.addWidget(self.tb_scope_combo)

        self.start_tb_btn = QtWidgets.QPushButton(self.tr("Start TensorBoard"))
        self.start_tb_btn.clicked.connect(self._start_tensorboard)
        self.stop_tb_btn = QtWidgets.QPushButton(self.tr("Stop"))
        self.stop_tb_btn.setEnabled(False)
        self.stop_tb_btn.clicked.connect(self._stop_tensorboard)
        self.open_projector_btn = QtWidgets.QPushButton(self.tr("Projector"))
        self.open_projector_btn.setToolTip(
            self.tr("Launch TensorBoard directly on the Embedding Projector tab")
        )
        self.open_projector_btn.clicked.connect(
            lambda: self.start_tensorboard_for_current_scope(open_projector=True)
        )
        self.open_tb_btn = QtWidgets.QPushButton(self.tr("Open in Browser"))
        self.open_tb_btn.setEnabled(False)
        self.open_tb_btn.clicked.connect(self._open_tensorboard_in_browser)
        self.tb_status = QtWidgets.QLabel(self.tr("TensorBoard: idle"))
        self.tb_status.setProperty("muted", True)
        self.tb_status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

        tb_bar.addWidget(self.start_tb_btn)
        tb_bar.addWidget(self.stop_tb_btn)
        tb_bar.addWidget(self.open_projector_btn)
        tb_bar.addWidget(self.open_tb_btn)
        tb_bar.addWidget(self.tb_status, 1)
        layout.addWidget(tb_frame)

        # Primary tabs
        self.tabs = QtWidgets.QTabWidget(self)
        layout.addWidget(self.tabs, 1)

        self.active_tab = QtWidgets.QWidget(self)
        self.tb_tab = QtWidgets.QWidget(self)
        self.runs_tab = QtWidgets.QWidget(self)
        self.tabs.addTab(self.active_tab, self.tr("Monitor && Curves"))
        self.tabs.addTab(self.tb_tab, self.tr("TensorBoard"))
        self.tabs.addTab(self.runs_tab, self.tr("Runs Explorer"))

        self._build_active_tab()
        self._build_tb_tab()
        self._build_runs_tab()

        self.runs_root_edit.editingFinished.connect(self._on_runs_root_changed)

    def _build_active_tab(self) -> None:
        layout = QtWidgets.QVBoxLayout(self.active_tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # Filter & comparison bar above runs table
        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setSpacing(6)
        self.run_filter_edit = QtWidgets.QLineEdit(self.active_tab)
        self.run_filter_edit.setPlaceholderText(
            self.tr("Filter runs by task, model, status, tag, alias, or folder…")
        )
        self.run_filter_edit.textChanged.connect(
            lambda *_: self._refresh_active_table(sync_selected=False)
        )
        self.active_only_check = QtWidgets.QCheckBox(
            self.tr("Active session only"), self.active_tab
        )
        self.active_only_check.toggled.connect(
            lambda *_: self._refresh_active_table(sync_selected=False)
        )
        self.starred_only_check = QtWidgets.QCheckBox(
            self.tr("Starred only"), self.active_tab
        )
        self.starred_only_check.toggled.connect(
            lambda *_: self._refresh_active_table(sync_selected=False)
        )
        self.clear_compare_btn = QtWidgets.QPushButton(
            self.tr("Clear Compare"), self.active_tab
        )
        self.clear_compare_btn.setEnabled(False)
        self.clear_compare_btn.clicked.connect(self._clear_compared_runs)
        self.compare_in_tb_btn = QtWidgets.QPushButton(
            self.tr("Compare Checked in TensorBoard"), self.active_tab
        )
        self.compare_in_tb_btn.setEnabled(False)
        self.compare_in_tb_btn.clicked.connect(self._launch_tensorboard_for_compared)

        filter_row.addWidget(self.run_filter_edit, 1)
        filter_row.addWidget(self.active_only_check)
        filter_row.addWidget(self.starred_only_check)
        filter_row.addWidget(self.clear_compare_btn)
        filter_row.addWidget(self.compare_in_tb_btn)
        layout.addLayout(filter_row)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical, self.active_tab)

        self.active_table = QtWidgets.QTableWidget(0, 11, splitter)
        self.active_table.setHorizontalHeaderLabels(
            [
                "Cmp",
                "Task",
                "Model",
                "Status",
                "Epoch / Step",
                "Train Loss",
                "Val Loss",
                "Metric",
                "Signals",
                "Updated",
                "Run Dir",
            ]
        )
        self.active_table.verticalHeader().setVisible(False)
        self.active_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.active_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.active_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.active_table.setAlternatingRowColors(True)
        self.active_table.horizontalHeader().setStretchLastSection(True)
        self.active_table.cellDoubleClicked.connect(self._open_selected_run_dir)
        self.active_table.itemChanged.connect(self._on_table_item_changed)
        splitter.addWidget(self.active_table)

        # Lower inspector pane
        details = QtWidgets.QWidget(splitter)
        details_layout = QtWidgets.QVBoxLayout(details)
        details_layout.setContentsMargins(0, 6, 0, 0)
        details_layout.setSpacing(6)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(6)
        self.selected_run_label = QtWidgets.QLabel(
            self.tr("Select a run to inspect metrics, curves, plots, and logs."),
            details,
        )
        self.selected_run_label.setProperty("muted", True)
        self.selected_run_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        header_row.addWidget(self.selected_run_label, 1)

        self.star_run_btn = QtWidgets.QPushButton(self.tr("☆ Star"), details)
        self.star_run_btn.setCheckable(True)
        self.star_run_btn.setEnabled(False)
        self.star_run_btn.setToolTip(
            self.tr(
                "Bookmark this run as a starred favorite (saved in annolid_run_meta.json)"
            )
        )
        self.star_run_btn.clicked.connect(self._toggle_selected_run_star)
        header_row.addWidget(self.star_run_btn)

        self.stop_training_btn = QtWidgets.QPushButton(
            self.tr("Stop Training"), details
        )
        self.stop_training_btn.clicked.connect(self._stop_selected_training)
        self.stop_training_btn.setEnabled(False)
        header_row.addWidget(self.stop_training_btn)

        self.run_inference_btn = QtWidgets.QPushButton(
            self.tr("Run Inference…"), details
        )
        self.run_inference_btn.clicked.connect(self._run_inference_for_selected_run)
        self.run_inference_btn.setEnabled(False)
        header_row.addWidget(self.run_inference_btn)

        self.open_run_tb_btn = QtWidgets.QPushButton(
            self.tr("View in TensorBoard"), details
        )
        self.open_run_tb_btn.clicked.connect(self._launch_tensorboard_for_selected_run)
        self.open_run_tb_btn.setEnabled(False)
        header_row.addWidget(self.open_run_tb_btn)

        self.open_log_btn = QtWidgets.QPushButton(self.tr("Open Log"), details)
        self.open_log_btn.clicked.connect(self._open_selected_log)
        self.open_log_btn.setEnabled(False)
        header_row.addWidget(self.open_log_btn)

        self.open_run_btn = QtWidgets.QPushButton(self.tr("Open Folder"), details)
        self.open_run_btn.clicked.connect(self._open_selected_run_dir)
        self.open_run_btn.setEnabled(False)
        header_row.addWidget(self.open_run_btn)
        details_layout.addLayout(header_row)

        # Progress + KPI strip
        kpi_row = QtWidgets.QHBoxLayout()
        kpi_row.setSpacing(6)
        self.progress_bar = QtWidgets.QProgressBar(details)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Progress: —")
        self.progress_bar.setEnabled(False)
        self.progress_bar.setMinimumWidth(180)
        kpi_row.addWidget(self.progress_bar, 2)

        self._kpi_cards: Dict[str, Tuple[QtWidgets.QLabel, QtWidgets.QLabel]] = {}
        for kpi_key, caption in (
            ("train_loss", "Train Loss"),
            ("val_loss", "Val Loss"),
            ("metric", "Primary Metric"),
            ("artifacts", "Artifacts"),
        ):
            card = QtWidgets.QFrame(details)
            card.setFrameShape(QtWidgets.QFrame.StyledPanel)
            cl = QtWidgets.QVBoxLayout(card)
            cl.setContentsMargins(8, 4, 8, 4)
            cl.setSpacing(1)
            cap = QtWidgets.QLabel(caption, card)
            cap.setProperty("muted", True)
            cap_f = cap.font()
            cap_f.setPointSize(max(8, cap_f.pointSize() - 1))
            cap.setFont(cap_f)
            val = QtWidgets.QLabel("—", card)
            val_f = val.font()
            val_f.setBold(True)
            val.setFont(val_f)
            cl.addWidget(cap)
            cl.addWidget(val)
            self._kpi_cards[kpi_key] = (cap, val)
            kpi_row.addWidget(card, 1)
        details_layout.addLayout(kpi_row)

        # Automated training health & anomaly diagnostics banner
        self.health_banner = QtWidgets.QLabel("", details)
        self.health_banner.setWordWrap(True)
        self.health_banner.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.health_banner.setContentsMargins(8, 5, 8, 5)
        self.health_banner.setVisible(False)
        details_layout.addWidget(self.health_banner)

        # Inspector sub-tabs (Curves first!)
        self.details_tabs = QtWidgets.QTabWidget(details)
        details_layout.addWidget(self.details_tabs, 1)

        self.curves_tab = QtWidgets.QWidget(self.details_tabs)
        curves_layout = QtWidgets.QVBoxLayout(self.curves_tab)
        curves_layout.setContentsMargins(2, 2, 2, 2)
        self.metrics_canvas = TrainingMetricsCanvas(self.curves_tab)
        curves_layout.addWidget(self.metrics_canvas, 1)
        self.details_tabs.addTab(self.curves_tab, self.tr("Curves"))

        self.plots_tab = QtWidgets.QWidget(self.details_tabs)
        plots_layout = QtWidgets.QVBoxLayout(self.plots_tab)
        plots_layout.setContentsMargins(2, 2, 2, 2)
        self.artifacts_gallery = TrainingArtifactsGalleryWidget(self.plots_tab)
        self.artifacts_gallery.open_tensorboard_images_requested.connect(
            self._launch_tensorboard_images_for_selected_run
        )
        plots_layout.addWidget(self.artifacts_gallery, 1)
        self.details_tabs.addTab(self.plots_tab, self.tr("Plots && Images"))

        self.compare_tab = QtWidgets.QWidget(self.details_tabs)
        compare_layout = QtWidgets.QVBoxLayout(self.compare_tab)
        compare_layout.setContentsMargins(2, 2, 2, 2)
        self.compare_matrix = RunComparisonMatrixWidget(self.compare_tab)
        self.compare_matrix.export_report_requested.connect(
            self._export_experiment_report
        )
        self.compare_matrix.export_csv_requested.connect(self._export_comparison_csv)
        compare_layout.addWidget(self.compare_matrix, 1)
        self.details_tabs.addTab(self.compare_tab, self.tr("Compare && Diff"))

        self.notes_tab = QtWidgets.QWidget(self.details_tabs)
        notes_layout = QtWidgets.QVBoxLayout(self.notes_tab)
        notes_layout.setContentsMargins(6, 6, 6, 6)
        notes_layout.setSpacing(6)
        meta_form = QtWidgets.QFormLayout()
        meta_form.setSpacing(6)
        self.meta_alias_edit = QtWidgets.QLineEdit(self.notes_tab)
        self.meta_alias_edit.setPlaceholderText(
            self.tr("Optional short experiment name (e.g. 'baseline-lr2e-3')")
        )
        self.meta_alias_edit.textChanged.connect(self._on_metadata_edited)
        self.meta_tags_edit = QtWidgets.QLineEdit(self.notes_tab)
        self.meta_tags_edit.setPlaceholderText(
            self.tr("Comma-separated tags (e.g. baseline, mouse-topview, aug-v2)")
        )
        self.meta_tags_edit.textChanged.connect(self._on_metadata_edited)
        self.meta_starred_check = QtWidgets.QCheckBox(
            self.tr("Star this run as a favorite / best candidate"), self.notes_tab
        )
        self.meta_starred_check.toggled.connect(self._on_metadata_edited)
        meta_form.addRow(self.tr("Alias:"), self.meta_alias_edit)
        meta_form.addRow(self.tr("Tags:"), self.meta_tags_edit)
        meta_form.addRow("", self.meta_starred_check)
        notes_layout.addLayout(meta_form)

        notes_layout.addWidget(QtWidgets.QLabel(self.tr("Lab Notes / Observations:")))
        self.meta_notes_edit = QtWidgets.QPlainTextEdit(self.notes_tab)
        self.meta_notes_edit.setPlaceholderText(
            self.tr(
                "Record dataset changes, augmentation hypotheses, failure cases, or next steps…\n"
                "Saved non-destructively to annolid_run_meta.json inside the run folder."
            )
        )
        self.meta_notes_edit.textChanged.connect(self._on_metadata_edited)
        notes_layout.addWidget(self.meta_notes_edit, 1)

        notes_actions = QtWidgets.QHBoxLayout()
        self.save_meta_btn = QtWidgets.QPushButton(
            self.tr("Save Notes && Tags"), self.notes_tab
        )
        self.save_meta_btn.setEnabled(False)
        self.save_meta_btn.clicked.connect(self._save_selected_run_metadata)
        self.meta_status_label = QtWidgets.QLabel("", self.notes_tab)
        self.meta_status_label.setProperty("muted", True)
        notes_actions.addWidget(self.save_meta_btn)
        notes_actions.addWidget(self.meta_status_label, 1)
        notes_layout.addLayout(notes_actions)
        self.details_tabs.addTab(self.notes_tab, self.tr("Notes && Tags"))

        self.epochs_tab = QtWidgets.QWidget(self.details_tabs)
        epochs_layout = QtWidgets.QVBoxLayout(self.epochs_tab)
        self.epoch_table = QtWidgets.QTableWidget(0, 0, self.epochs_tab)
        self.epoch_table.verticalHeader().setVisible(False)
        self.epoch_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.epoch_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.epoch_table.setAlternatingRowColors(True)
        self.epoch_table.horizontalHeader().setStretchLastSection(True)
        epochs_layout.addWidget(self.epoch_table, 1)
        self.details_tabs.addTab(self.epochs_tab, self.tr("Metrics Table"))

        self.timeline_tab = QtWidgets.QWidget(self.details_tabs)
        timeline_layout = QtWidgets.QVBoxLayout(self.timeline_tab)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.timeline_view = QtWidgets.QPlainTextEdit(self.timeline_tab)
        self.timeline_view.setReadOnly(True)
        self.timeline_view.setFont(mono)
        timeline_layout.addWidget(self.timeline_view, 1)
        self.details_tabs.addTab(self.timeline_tab, self.tr("Timeline"))

        self.log_tab = QtWidgets.QWidget(self.details_tabs)
        log_layout = QtWidgets.QVBoxLayout(self.log_tab)
        log_bar = QtWidgets.QHBoxLayout()
        self.log_filter_edit = QtWidgets.QLineEdit(self.log_tab)
        self.log_filter_edit.setPlaceholderText(
            self.tr("Filter log lines (e.g. epoch, loss, mAP, error)…")
        )
        self.log_filter_edit.textChanged.connect(self._apply_log_filter)
        self.follow_log_checkbox = QtWidgets.QCheckBox(
            self.tr("Follow log"), self.log_tab
        )
        self.follow_log_checkbox.setChecked(True)
        self.follow_log_checkbox.stateChanged.connect(
            lambda _=None: setattr(
                self, "_follow_log", bool(self.follow_log_checkbox.isChecked())
            )
        )
        copy_log_btn = QtWidgets.QPushButton(self.tr("Copy"), self.log_tab)
        copy_log_btn.clicked.connect(
            lambda: QtWidgets.QApplication.clipboard().setText(
                self.log_view.toPlainText()
            )
        )
        log_bar.addWidget(self.log_filter_edit, 1)
        log_bar.addWidget(self.follow_log_checkbox)
        log_bar.addWidget(copy_log_btn)
        log_layout.addLayout(log_bar)

        self.log_view = QtWidgets.QPlainTextEdit(self.log_tab)
        self.log_view.setReadOnly(True)
        self.log_view.setFont(mono)
        log_layout.addWidget(self.log_view, 1)
        self.details_tabs.addTab(self.log_tab, self.tr("Log"))

        self.info_tab = QtWidgets.QWidget(self.details_tabs)
        info_layout = QtWidgets.QVBoxLayout(self.info_tab)
        self.info_view = QtWidgets.QPlainTextEdit(self.info_tab)
        self.info_view.setReadOnly(True)
        self.info_view.setFont(mono)
        info_layout.addWidget(self.info_view, 1)
        self.details_tabs.addTab(self.info_tab, self.tr("Config && Artifacts"))

        self.system_tab = QtWidgets.QWidget(self.details_tabs)
        system_layout = QtWidgets.QVBoxLayout(self.system_tab)
        system_layout.setContentsMargins(2, 2, 2, 2)
        self.telemetry_widget = SystemTelemetryWidget(self.system_tab)
        system_layout.addWidget(self.telemetry_widget, 1)
        self.details_tabs.addTab(self.system_tab, self.tr("System"))

        splitter.addWidget(details)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        sel_model = self.active_table.selectionModel()
        if sel_model is not None:
            try:
                sel_model.selectionChanged.connect(self._on_active_selection_changed)
            except (RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed connecting active runs table selectionChanged signal: %s",
                    exc,
                )

    def _build_tb_tab(self) -> None:
        layout = QtWidgets.QVBoxLayout(self.tb_tab)
        layout.setContentsMargins(6, 6, 6, 6)
        self.tb_embed = TensorBoardEmbedWidget(self.tb_tab)
        self.tb_embed.start_requested.connect(self._start_tensorboard)
        self.tb_embed.status_changed.connect(self._on_tb_status_changed)
        self.tb_embed.session_started.connect(self._on_tb_session_started)
        self.tb_embed.session_stopped.connect(self._on_tb_session_stopped)
        layout.addWidget(self.tb_embed, 1)

    def _build_runs_tab(self) -> None:
        layout = QtWidgets.QVBoxLayout(self.runs_tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        hint = QtWidgets.QLabel(
            self.tr(
                "Discovered training runs under Runs Root. Double-click a run to "
                "inspect its curves and plots, or open its folder / TensorBoard."
            )
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        layout.addWidget(hint)

        self.runs_list = QtWidgets.QListWidget(self.runs_tab)
        self.runs_list.itemDoubleClicked.connect(self._inspect_run_list_item)
        layout.addWidget(self.runs_list, 1)

        row = QtWidgets.QHBoxLayout()
        self.inspect_list_run_btn = QtWidgets.QPushButton(self.tr("Inspect in Monitor"))
        self.inspect_list_run_btn.clicked.connect(self._inspect_selected_list_run)
        self.tb_list_run_btn = QtWidgets.QPushButton(self.tr("Open in TensorBoard"))
        self.tb_list_run_btn.clicked.connect(self._tb_selected_list_run)
        self.open_list_folder_btn = QtWidgets.QPushButton(self.tr("Open Run Folder"))
        self.open_list_folder_btn.clicked.connect(self._open_selected_list_run_folder)
        self.open_runs_root_btn = QtWidgets.QPushButton(self.tr("Open Runs Root"))
        self.open_runs_root_btn.clicked.connect(self._open_runs_root)

        row.addWidget(self.inspect_list_run_btn)
        row.addWidget(self.tb_list_run_btn)
        row.addWidget(self.open_list_folder_btn)
        row.addWidget(self.open_runs_root_btn)
        row.addStretch(1)
        layout.addLayout(row)

    # ------------------------------------------------------------------ #
    # Active Table & Selection Rendering
    # ------------------------------------------------------------------ #

    def _refresh_active_table(self, *, sync_selected: bool = True) -> None:
        selected_key = self._selected_run_key or self._current_selected_run_key()
        ordered = self._filtered_ordered_runs()
        visible_keys = {str(st.run_dir) for st in ordered}
        running_count = sum(1 for st in self._runs.values() if st.status == "running")
        self.live_summary_badge.setText(
            self.tr("%d active · %d total runs") % (running_count, len(self._runs))
        )

        self._rebuilding_table = True
        try:
            self.active_table.setRowCount(0)
            for idx, state in enumerate(ordered):
                key = str(state.run_dir)
                self.active_table.insertRow(idx)

                cmp_item = QtWidgets.QTableWidgetItem("")
                cmp_item.setFlags(
                    QtCore.Qt.ItemIsEnabled
                    | QtCore.Qt.ItemIsSelectable
                    | QtCore.Qt.ItemIsUserCheckable
                )
                cmp_item.setCheckState(
                    QtCore.Qt.Checked
                    if key in self._compared_keys
                    else QtCore.Qt.Unchecked
                )
                cmp_item.setData(QtCore.Qt.UserRole, key)
                self.active_table.setItem(idx, self._COL_COMPARE, cmp_item)

                meta = (
                    state.discovered.metadata
                    if state.discovered is not None
                    else RunMetadata()
                )
                findings = (
                    state.discovered.health_findings
                    if state.discovered is not None
                    else ()
                )

                self.active_table.setItem(
                    idx, self._COL_TASK, QtWidgets.QTableWidgetItem(state.task)
                )
                model_display = state.model
                if meta.alias:
                    model_display = (
                        f"{meta.alias} ({state.model})"
                        if state.model and meta.alias != state.model
                        else meta.alias
                    )
                if meta.starred:
                    model_display = f"★ {model_display}"
                model_item = QtWidgets.QTableWidgetItem(model_display)
                if meta.notes:
                    model_item.setToolTip(meta.notes)
                self.active_table.setItem(idx, self._COL_MODEL, model_item)

                has_crit = any(f.severity == "critical" for f in findings)
                has_warn = any(f.severity == "warning" for f in findings)
                status_text = state.status
                if has_crit or has_warn:
                    status_text = f"{state.status} ⚠"
                status_item = QtWidgets.QTableWidgetItem(status_text)
                if findings:
                    status_item.setToolTip(
                        "\n".join(
                            f"[{f.severity.upper()}] {f.message}" for f in findings
                        )
                    )
                if state.status == "failed" or has_crit:
                    status_item.setForeground(QtGui.QBrush(QtGui.QColor(220, 38, 38)))
                elif has_warn:
                    status_item.setForeground(QtGui.QBrush(QtGui.QColor(234, 88, 12)))
                elif state.status == "running":
                    status_item.setForeground(QtGui.QBrush(QtGui.QColor(37, 99, 235)))
                elif state.status == "finished":
                    status_item.setForeground(QtGui.QBrush(QtGui.QColor(22, 163, 74)))
                self.active_table.setItem(idx, self._COL_STATUS, status_item)

                epoch_txt = ""
                if state.last_epoch is not None:
                    if state.total_epochs is not None and state.total_epochs > 0:
                        epoch_txt = f"{state.last_epoch}/{state.total_epochs}"
                    else:
                        epoch_txt = str(state.last_epoch)
                self.active_table.setItem(
                    idx, self._COL_PROGRESS, QtWidgets.QTableWidgetItem(epoch_txt)
                )
                self.active_table.setItem(
                    idx,
                    self._COL_TRAIN_LOSS,
                    QtWidgets.QTableWidgetItem(_format_metric(state.train_loss, 4)),
                )
                self.active_table.setItem(
                    idx,
                    self._COL_VAL_LOSS,
                    QtWidgets.QTableWidgetItem(_format_metric(state.val_loss, 4)),
                )

                metric_txt = "—"
                if state.primary_metric_value is not None:
                    short_name = (state.primary_metric_name or "").split("/")[-1]
                    metric_txt = (
                        f"{short_name}={_format_metric(state.primary_metric_value, 4)}"
                        if short_name
                        else _format_metric(state.primary_metric_value, 4)
                    )
                self.active_table.setItem(
                    idx, self._COL_METRIC, QtWidgets.QTableWidgetItem(metric_txt)
                )

                signals = collect_signal_badges(state, meta)
                sig_item = QtWidgets.QTableWidgetItem(" · ".join(signals))
                if meta.tags:
                    sig_item.setToolTip("Tags: " + ", ".join(meta.tags))
                self.active_table.setItem(idx, self._COL_ARTIFACTS, sig_item)
                self.active_table.setItem(
                    idx,
                    self._COL_UPDATED,
                    QtWidgets.QTableWidgetItem(_format_timestamp(state.updated_at)),
                )
                self.active_table.setItem(
                    idx,
                    self._COL_RUN_DIR,
                    QtWidgets.QTableWidgetItem(str(state.run_dir)),
                )

            self.active_table.resizeColumnsToContents()
            self.active_table.setColumnWidth(self._COL_COMPARE, 44)
        finally:
            self._rebuilding_table = False

        self._update_compare_buttons()
        if selected_key and selected_key in visible_keys:
            self._select_run(str(selected_key), sync_from_disk=sync_selected)
        elif ordered:
            self._select_run(str(ordered[0].run_dir), sync_from_disk=True)
        else:
            self._selected_run_key = None
            self._refresh_selected_details()

    def _on_table_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._rebuilding_table or item.column() != self._COL_COMPARE:
            return
        key = str(item.data(QtCore.Qt.UserRole) or "")
        if not key:
            return
        if item.checkState() == QtCore.Qt.Checked:
            self._compared_keys.add(key)
            st = self._runs.get(key)
            if st is not None:
                self._sync_state_from_disk(st, include_tb_scalars=True)
        else:
            self._compared_keys.discard(key)
        self._update_compare_buttons()
        self._refresh_curves_canvas()
        self._refresh_comparison_matrix()

    def _clear_compared_runs(self) -> None:
        self._compared_keys.clear()
        self._refresh_active_table(sync_selected=False)

    def _update_compare_buttons(self) -> None:
        count = len(self._compared_keys)
        self.clear_compare_btn.setEnabled(count > 0)
        self.compare_in_tb_btn.setEnabled(count > 0)
        if count > 0:
            self.compare_in_tb_btn.setText(self.tr("Compare %d in TensorBoard") % count)
        else:
            self.compare_in_tb_btn.setText(self.tr("Compare Checked in TensorBoard"))

    def _select_run(self, key: str, *, sync_from_disk: bool = True) -> None:
        self._selected_run_key = key
        current = self._current_selected_run_key()
        if current != key:
            for row in range(self.active_table.rowCount()):
                if self._run_key_at_row(row) == key:
                    self.active_table.blockSignals(True)
                    self.active_table.setCurrentCell(row, self._COL_TASK)
                    self.active_table.blockSignals(False)
                    break
        state = self._runs.get(key)
        if state is not None and sync_from_disk:
            self._sync_state_from_disk(state, include_tb_scalars=True)
        self._refresh_selected_details()

    def _on_active_selection_changed(self, *_args) -> None:
        if self._rebuilding_table:
            return
        key = self._current_selected_run_key()
        if key == self._selected_run_key:
            return
        self._selected_run_key = key
        if key and key in self._runs:
            self._sync_state_from_disk(self._runs[key], include_tb_scalars=True)
        self._refresh_selected_details()

    # ------------------------------------------------------------------ #
    # Selected Run Inspector & Panel Renderers
    # ------------------------------------------------------------------ #

    def _on_metadata_edited(self, *_args) -> None:
        if self._loading_metadata or not self._selected_run_key:
            return
        self._meta_dirty = True
        self.save_meta_btn.setText(self.tr("Save Notes && Tags *"))

    def _load_metadata_editor(
        self, state: Optional[TrainingRunState], *, force: bool = False
    ) -> None:
        if state is None:
            self._metadata_loaded_key = None
            self._meta_dirty = False
            self._loading_metadata = True
            try:
                self.meta_alias_edit.setText("")
                self.meta_tags_edit.setText("")
                self.meta_starred_check.setChecked(False)
                self.meta_notes_edit.setPlainText("")
            finally:
                self._loading_metadata = False
            self.meta_alias_edit.setEnabled(False)
            self.meta_tags_edit.setEnabled(False)
            self.meta_starred_check.setEnabled(False)
            self.meta_notes_edit.setEnabled(False)
            self.save_meta_btn.setEnabled(False)
            self.save_meta_btn.setText(self.tr("Save Notes && Tags"))
            self.meta_status_label.setText("")
            return

        key = str(state.run_dir)
        self.meta_alias_edit.setEnabled(True)
        self.meta_tags_edit.setEnabled(True)
        self.meta_starred_check.setEnabled(True)
        self.meta_notes_edit.setEnabled(True)
        self.save_meta_btn.setEnabled(True)
        if not force and self._metadata_loaded_key == key and self._meta_dirty:
            return
        self._metadata_loaded_key = key
        meta = (
            state.discovered.metadata if state.discovered is not None else RunMetadata()
        )
        self._loading_metadata = True
        try:
            self.meta_alias_edit.setText(meta.alias)
            self.meta_tags_edit.setText(", ".join(meta.tags))
            self.meta_starred_check.setChecked(bool(meta.starred))
            self.meta_notes_edit.setPlainText(meta.notes)
        finally:
            self._loading_metadata = False
        self._meta_dirty = False
        self.save_meta_btn.setText(self.tr("Save Notes && Tags"))
        if meta.updated_at:
            self.meta_status_label.setText(
                self.tr("Last saved: %s") % _format_timestamp(meta.updated_at)
            )
        else:
            self.meta_status_label.setText(
                self.tr("Stored in %s") % (state.run_dir / "annolid_run_meta.json")
            )

    def _refresh_selected_details(self) -> None:
        key = self._selected_run_key
        state = self._runs.get(key) if key else None
        if state is None:
            self.selected_run_label.setText(
                self.tr("Select a run to inspect metrics, curves, plots, and logs.")
            )
            self.star_run_btn.setEnabled(False)
            self.star_run_btn.setChecked(False)
            self.star_run_btn.setText(self.tr("☆ Star"))
            self.open_log_btn.setEnabled(False)
            self.open_run_btn.setEnabled(False)
            self.open_run_tb_btn.setEnabled(False)
            self.stop_training_btn.setText(self.tr("Stop Training"))
            self.stop_training_btn.setEnabled(False)
            self.run_inference_btn.setEnabled(False)
            self.progress_bar.setEnabled(False)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Progress: —")
            for _cap, val in self._kpi_cards.values():
                val.setText("—")
            self._render_health_banner(None)
            self._load_metadata_editor(None)
            self.epoch_table.setRowCount(0)
            self.epoch_table.setColumnCount(0)
            self._raw_log_text = ""
            self.log_view.setPlainText("")
            self.timeline_view.setPlainText("")
            self.info_view.setPlainText("")
            self.artifacts_gallery.set_run(None)
            self._refresh_curves_canvas()
            self._refresh_comparison_matrix()
            return

        meta = (
            state.discovered.metadata if state.discovered is not None else RunMetadata()
        )
        title_prefix = f"{meta.alias} · " if meta.alias else ""
        self.selected_run_label.setText(
            f"{title_prefix}{state.task} · {state.model} · {state.status} · {state.run_dir}"
        )
        self.star_run_btn.setEnabled(True)
        self.star_run_btn.setChecked(bool(meta.starred))
        self.star_run_btn.setText(
            self.tr("★ Starred") if meta.starred else self.tr("☆ Star")
        )
        self.open_log_btn.setEnabled(
            state.log_path is not None and state.log_path.exists()
        )
        self.open_run_btn.setEnabled(state.run_dir.exists())
        self.open_run_tb_btn.setEnabled(state.run_dir.exists())
        self.open_projector_btn.setToolTip(
            self.tr(
                "Open TensorBoard Embedding Projector for this run (projector_config.pbtxt detected)"
            )
            if state.has_projector
            else self.tr("Launch TensorBoard directly on the Embedding Projector tab")
        )

        has_running_proc = state.process is not None and state.process.poll() is None
        running_managers = [
            m
            for m in self._training_managers
            if callable(getattr(m, "stop_training", None))
            and (not callable(getattr(m, "is_running", None)) or m.is_running())
        ]
        matcher = getattr(self, "_manager_matches_run", None)
        if state.process is not None:
            has_running_mgr = False
        elif callable(matcher):
            has_matched = any(matcher(m, state) for m in running_managers)
            known_task = str(state.task or "").strip().lower()
            has_running_mgr = has_matched or (
                bool(running_managers) and (not known_task or known_task == "train")
            )
        else:
            has_running_mgr = bool(running_managers)
        can_stop = state.status == "running" and (has_running_proc or has_running_mgr)
        is_stopping = state.status == "running" and key in getattr(
            self, "_stopping_keys", set()
        )
        self.stop_training_btn.setText(
            self.tr("Stopping…") if is_stopping else self.tr("Stop Training")
        )
        self.stop_training_btn.setEnabled(can_stop and not is_stopping)
        self.run_inference_btn.setEnabled(self._find_run_checkpoint(state) is not None)

        # KPI cards
        self._kpi_cards["train_loss"][1].setText(_format_metric(state.train_loss, 4))
        self._kpi_cards["val_loss"][1].setText(_format_metric(state.val_loss, 4))
        metric_cap, metric_val = self._kpi_cards["metric"]
        if state.primary_metric_name:
            metric_cap.setText(state.primary_metric_name.split("/")[-1])
            metric_val.setText(_format_metric(state.primary_metric_value, 4))
        else:
            metric_cap.setText("Primary Metric")
            metric_val.setText("—")

        art_parts = collect_artifact_badges(state)
        self._kpi_cards["artifacts"][1].setText(
            " · ".join(art_parts) if art_parts else "—"
        )

        self._render_progress(state)
        self._render_health_banner(state)
        self._load_metadata_editor(state, force=False)
        self._refresh_curves_canvas()
        self._refresh_comparison_matrix()
        self.artifacts_gallery.set_run(state.discovered)
        self._render_epoch_table(state)
        self._render_timeline(state)
        self._render_log_tail(state)
        self._render_run_info(state)

    def _render_progress(self, state: TrainingRunState) -> None:
        enabled, min_v, max_v, val, fmt = format_progress_state(state)
        self.progress_bar.setEnabled(enabled)
        self.progress_bar.setRange(min_v, max_v)
        if val is not None:
            self.progress_bar.setValue(val)
        self.progress_bar.setFormat(self.tr("Running…") if fmt == "Running…" else fmt)

    def _render_epoch_table(self, state: TrainingRunState) -> None:
        if not state.csv_rows or not state.csv_columns:
            self.epoch_table.setRowCount(0)
            self.epoch_table.setColumnCount(0)
            return

        columns = list(state.csv_columns)
        for step_key in ("epoch", "Epoch", "iteration", "iter", "step"):
            if step_key in columns:
                columns.remove(step_key)
                columns.insert(0, step_key)
                break

        current_headers = [
            ""
            if self.epoch_table.horizontalHeaderItem(i) is None
            else self.epoch_table.horizontalHeaderItem(i).text()
            for i in range(self.epoch_table.columnCount())
        ]
        if self.epoch_table.columnCount() != len(columns) or current_headers != columns:
            self.epoch_table.clear()
            self.epoch_table.setColumnCount(len(columns))
            self.epoch_table.setHorizontalHeaderLabels(columns)

        self.epoch_table.setRowCount(len(state.csv_rows))
        for r, row in enumerate(state.csv_rows):
            for c, col in enumerate(columns):
                self.epoch_table.setItem(
                    r, c, QtWidgets.QTableWidgetItem(str(row.get(col, "")))
                )
        self.epoch_table.resizeColumnsToContents()
        try:
            self.epoch_table.scrollToBottom()
        except RuntimeError as exc:
            logger.debug("Failed scrolling epoch table to bottom: %s", exc)

    def _render_timeline(self, state: TrainingRunState) -> None:
        text = "\n".join(state.epoch_timeline)
        if self.timeline_view.toPlainText() == text:
            return
        self.timeline_view.setPlainText(text)
        try:
            cursor = self.timeline_view.textCursor()
            cursor.movePosition(QtGui.QTextCursor.End)
            self.timeline_view.setTextCursor(cursor)
            self.timeline_view.centerCursor()
        except RuntimeError as exc:
            logger.debug("Failed scrolling timeline view to end: %s", exc)

    def _render_log_tail(self, state: TrainingRunState) -> None:
        if state.log_path is None or not state.log_path.exists():
            self._raw_log_text = ""
            self.log_view.setPlainText("")
            return
        resolve_fn = getattr(self, "_resolve_dashboard_symbol", None)
        tail_fn = (
            resolve_fn("tail_log_text", tail_log_text)
            if callable(resolve_fn)
            else tail_log_text
        )
        text = tail_fn(state.log_path, max_lines=300)
        if text == self._raw_log_text:
            return
        self._raw_log_text = text
        self._apply_log_filter()

    def _apply_log_filter(self) -> None:
        needle = self.log_filter_edit.text().strip().lower()
        if not needle:
            shown = self._raw_log_text
        else:
            shown = "\n".join(
                line
                for line in self._raw_log_text.splitlines()
                if needle in line.lower()
            )
        if self.log_view.toPlainText() == shown:
            return
        self.log_view.setPlainText(shown)
        if self._follow_log:
            try:
                cursor = self.log_view.textCursor()
                cursor.movePosition(QtGui.QTextCursor.End)
                self.log_view.setTextCursor(cursor)
            except RuntimeError as exc:
                logger.debug("Failed scrolling log view to end: %s", exc)

    def _render_run_info(self, state: TrainingRunState) -> None:
        text = "\n".join(format_run_info_lines(state))
        if self.info_view.toPlainText() != text:
            self.info_view.setPlainText(text)

    # ------------------------------------------------------------------ #
    # Runs Explorer Panel Actions
    # ------------------------------------------------------------------ #

    def _selected_list_run_path(self) -> Optional[Path]:
        item = self.runs_list.currentItem()
        if item is None:
            return None
        raw = item.data(QtCore.Qt.UserRole) or item.text()
        return Path(str(raw)) if raw else None

    def _inspect_run_list_item(self, item: QtWidgets.QListWidgetItem) -> None:
        raw = item.data(QtCore.Qt.UserRole) or item.text()
        if not raw:
            return
        self.select_run_dir(Path(str(raw)))
        self.tabs.setCurrentWidget(self.active_tab)

    def _inspect_selected_list_run(self) -> None:
        path = self._selected_list_run_path()
        if path is not None:
            self.select_run_dir(path)
            self.tabs.setCurrentWidget(self.active_tab)

    def _tb_selected_list_run(self) -> None:
        path = self._selected_list_run_path()
        if path is not None:
            self.select_run_dir(path)
            self.start_tensorboard_for_current_scope(
                log_dir_override=path, switch_to_tab=True
            )

    def _open_selected_list_run_folder(self) -> None:
        path = self._selected_list_run_path()
        if path is not None and path.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
