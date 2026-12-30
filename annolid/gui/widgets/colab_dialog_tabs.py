"""Tab/panel builders, prefill helpers, and live-monitor UI mixin for ColabStudioDialog."""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path
from typing import Any, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.colab import (
    ColabJobRecord,
    PREDICT_MODEL_CHOICES,
    SUPPORTED_ACCELERATORS,
    TRAIN_MODEL_CHOICES,
    list_notebook_templates,
    load_metrics_from_results_csv,
)
from annolid.gui.widgets.colab_dialog_widgets import (
    _ColabMetricsChartWidget,
    _format_duration,
    collect_monitor_plot_paths,
)


class ColabStudioTabsMixin:
    """UI layout builders, config prefillers, and Live Monitor renderers for ColabStudioDialog."""

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(8)

        # Header banner
        header_row = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_label = QtWidgets.QLabel(self.tr("Google Colab Studio"))
        title_font = title_label.font()
        title_font.setPointSize(max(13, title_font.pointSize() + 3))
        title_font.setBold(True)
        title_label.setFont(title_font)
        subtitle = QtWidgets.QLabel(
            self.tr(
                "Sign in with your personal Gmail account (Google Colab + Google Drive) — "
                "no Google Cloud setup required."
            )
        )
        subtitle.setWordWrap(True)
        title_box.addWidget(title_label)
        title_box.addWidget(subtitle)
        header_row.addLayout(title_box, 1)

        backend_box = QtWidgets.QHBoxLayout()
        backend_box.addWidget(QtWidgets.QLabel(self.tr("Mode:")))
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.addItem(self.tr("Auto (Recommended)"), "auto")
        self.backend_combo.addItem(
            self.tr("Personal Gmail Direct Run (Colab CLI)"), "cli"
        )
        self.backend_combo.addItem(
            self.tr("Browser Notebook (.ipynb + Drive)"), "notebook"
        )
        self.backend_combo.addItem(self.tr("Colab REST API (Advanced)"), "api")
        self.backend_combo.setToolTip(
            self.tr(
                "Leave on Auto (Recommended) to run directly with your personal Gmail account, "
                "or pick Browser Notebook to save an .ipynb file."
            )
        )
        backend_box.addWidget(self.backend_combo)
        header_row.addLayout(backend_box)
        root.addLayout(header_row)

        # Persistent Personal Account Bar across all tabs
        account_frame = QtWidgets.QFrame()
        account_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        acct_row = QtWidgets.QHBoxLayout(account_frame)
        acct_row.setContentsMargins(10, 6, 10, 6)
        self.header_account_dot = QtWidgets.QLabel("●")
        self.header_account_label = QtWidgets.QLabel(
            self.tr("Personal Colab Account: checking…")
        )
        acct_font = self.header_account_label.font()
        acct_font.setBold(True)
        self.header_account_label.setFont(acct_font)
        self.header_usage_label = QtWidgets.QLabel("")
        self.header_sign_in_btn = QtWidgets.QPushButton(self.tr("Sign In with Google"))
        self.header_sign_in_btn.clicked.connect(self._on_personal_sign_in_clicked)
        self.header_switch_account_btn = QtWidgets.QPushButton(
            self.tr("Switch Account")
        )
        self.header_switch_account_btn.clicked.connect(self._on_switch_account_clicked)
        self.header_refresh_account_btn = QtWidgets.QPushButton(
            self.tr("Check Account")
        )
        self.header_refresh_account_btn.clicked.connect(
            self._on_refresh_account_clicked
        )
        self.header_sim2real_btn = QtWidgets.QPushButton(self.tr("Sim-to-Real Studio…"))
        self.header_sim2real_btn.setToolTip(
            self.tr(
                "Generate environment-matched Mouse/Fly 3D synthetic datasets from example videos and iterate on Colab"
            )
        )
        self.header_sim2real_btn.clicked.connect(self._on_open_sim2real_studio_clicked)
        self._action_buttons.extend(
            [
                self.header_sign_in_btn,
                self.header_switch_account_btn,
                self.header_refresh_account_btn,
            ]
        )
        acct_row.addWidget(self.header_account_dot)
        acct_row.addWidget(self.header_account_label)
        acct_row.addWidget(self.header_usage_label, 1)
        acct_row.addWidget(self.header_sim2real_btn)
        acct_row.addWidget(self.header_sign_in_btn)
        acct_row.addWidget(self.header_switch_account_btn)
        acct_row.addWidget(self.header_refresh_account_btn)
        root.addWidget(account_frame)

        # Main tabs (preserve auth=0, train=1, predict=2 for compatibility)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_auth_tab(), self.tr("Account && Runtimes"))
        self.tabs.addTab(self._build_train_tab(), self.tr("Train on Colab"))
        self.tabs.addTab(self._build_predict_tab(), self.tr("Inference on Colab"))
        self.tabs.addTab(self._build_monitor_tab(), self.tr("Live Monitor"))
        self.tabs.addTab(self._build_jobs_tab(), self.tr("Jobs && Notebooks"))
        root.addWidget(self.tabs, 1)

        # Compact global progress & action bar at the bottom
        footer = QtWidgets.QHBoxLayout()
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximumWidth(260)
        self.status_label = QtWidgets.QLabel(self.tr("Ready"))
        self.view_monitor_btn = QtWidgets.QPushButton(self.tr("Open Monitor"))
        self.view_monitor_btn.clicked.connect(lambda: self.select_tab("monitor"))
        self.cancel_btn = QtWidgets.QPushButton(self.tr("Stop / Cancel"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_active_task)
        close_btn = QtWidgets.QPushButton(self.tr("Close"))
        close_btn.clicked.connect(self.close)

        footer.addWidget(self.progress_bar)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.view_monitor_btn)
        footer.addWidget(self.cancel_btn)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_auth_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(10)

        # Simple 3-step Quick Start bar for first-time users
        qs_frame = QtWidgets.QFrame()
        qs_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        qs_layout = QtWidgets.QHBoxLayout(qs_frame)
        qs_layout.setContentsMargins(10, 6, 10, 6)
        qs_label = QtWidgets.QLabel(
            self.tr(
                "<b>Quick Start:</b>  "
                "1. Sign in with your personal Gmail  →  "
                "2. Pick your dataset or video in <i>Train</i> / <i>Inference</i>  →  "
                "3. Click <b>Run on Colab</b> (results download automatically & can back up to Google Drive)"
            )
        )
        qs_label.setWordWrap(True)
        qs_layout.addWidget(qs_label, 1)
        layout.addWidget(qs_frame)

        # Friendly Personal Gmail Account card
        personal_group = QtWidgets.QGroupBox(
            self.tr("Personal Gmail Account — Colab && Google Drive (Recommended)")
        )
        p_layout = QtWidgets.QVBoxLayout(personal_group)
        p_intro = QtWidgets.QLabel(
            self.tr(
                "Sign in with your personal Gmail account (Colab Free, Pro, or Pro+) "
                "for GPU training, inference, and Google Drive mounting — no Google Cloud project required."
            )
        )
        p_intro.setWordWrap(True)
        p_layout.addWidget(p_intro)

        p_grid = QtWidgets.QGridLayout()
        self.account_email_label = QtWidgets.QLabel(self.tr("Not checked yet"))
        self.account_provider_label = QtWidgets.QLabel("—")
        self.account_balance_label = QtWidgets.QLabel("—")
        self.account_expiry_label = QtWidgets.QLabel("—")
        p_grid.addWidget(QtWidgets.QLabel(self.tr("Signed-In Account:")), 0, 0)
        p_grid.addWidget(self.account_email_label, 0, 1)
        p_grid.addWidget(QtWidgets.QLabel(self.tr("Auth Method:")), 0, 2)
        p_grid.addWidget(self.account_provider_label, 0, 3)
        p_grid.addWidget(QtWidgets.QLabel(self.tr("Compute Units / Usage:")), 1, 0)
        p_grid.addWidget(self.account_balance_label, 1, 1)
        p_grid.addWidget(QtWidgets.QLabel(self.tr("Session Token:")), 1, 2)
        p_grid.addWidget(self.account_expiry_label, 1, 3)
        p_grid.setColumnStretch(1, 1)
        p_grid.setColumnStretch(3, 1)
        p_layout.addLayout(p_grid)

        p_btns = QtWidgets.QHBoxLayout()
        self.personal_sign_in_btn = QtWidgets.QPushButton(
            self.tr("Sign In with Personal Google Account")
        )
        self.personal_sign_in_btn.clicked.connect(self._on_personal_sign_in_clicked)
        self.switch_account_btn = QtWidgets.QPushButton(
            self.tr("Sign Out / Switch Account")
        )
        self.switch_account_btn.clicked.connect(self._on_switch_account_clicked)
        self.live_probe_btn = QtWidgets.QPushButton(self.tr("Test Live Connection"))
        self.live_probe_btn.clicked.connect(lambda: self._on_run_diagnostics(live=True))
        manage_cu_btn = QtWidgets.QPushButton(self.tr("Manage Colab Compute Units…"))
        manage_cu_btn.clicked.connect(
            lambda: webbrowser.open("https://colab.research.google.com/signup")
        )
        self._action_buttons.extend(
            [self.personal_sign_in_btn, self.switch_account_btn, self.live_probe_btn]
        )
        p_btns.addWidget(self.personal_sign_in_btn)
        p_btns.addWidget(self.switch_account_btn)
        p_btns.addWidget(self.live_probe_btn)
        p_btns.addWidget(manage_cu_btn)
        p_btns.addStretch()
        p_layout.addLayout(p_btns)
        layout.addWidget(personal_group)

        # Collapsible Advanced OAuth / Cloud Settings (hidden by default for cleaner UX)
        self.advanced_auth_toggle = QtWidgets.QToolButton()
        self.advanced_auth_toggle.setText(
            self.tr("Advanced OAuth / Google Cloud Settings")
        )
        self.advanced_auth_toggle.setCheckable(True)
        self.advanced_auth_toggle.setChecked(False)
        self.advanced_auth_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.advanced_auth_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.advanced_auth_toggle.toggled.connect(self._on_toggle_advanced_auth)
        layout.addWidget(self.advanced_auth_toggle)

        self.advanced_auth_group = QtWidgets.QGroupBox()
        self.advanced_auth_group.setVisible(False)
        auth_layout = QtWidgets.QVBoxLayout(self.advanced_auth_group)

        self.auth_summary_label = QtWidgets.QLabel(self.tr("Checking authentication…"))
        self.auth_summary_label.setWordWrap(True)
        auth_layout.addWidget(self.auth_summary_label)

        grid = QtWidgets.QGridLayout()
        self.cli_status_label = QtWidgets.QLabel("—")
        self.oauth_colab_status_label = QtWidgets.QLabel("—")
        self.oauth_drive_status_label = QtWidgets.QLabel("—")
        self.adc_status_label = QtWidgets.QLabel("—")

        grid.addWidget(QtWidgets.QLabel(self.tr("Colab CLI (`colab`):")), 0, 0)
        grid.addWidget(self.cli_status_label, 0, 1)
        cli_btns = QtWidgets.QHBoxLayout()
        self.install_cli_btn = QtWidgets.QPushButton(self.tr("Install Colab CLI"))
        self.install_cli_btn.clicked.connect(self._on_install_cli_clicked)
        copy_cli_btn = QtWidgets.QPushButton(self.tr("Copy CLI Install Cmd"))
        copy_cli_btn.clicked.connect(
            lambda: self._copy_text("uv tool install google-colab-cli")
        )
        cli_btns.addWidget(self.install_cli_btn)
        cli_btns.addWidget(copy_cli_btn)
        grid.addLayout(cli_btns, 0, 2)

        grid.addWidget(QtWidgets.QLabel(self.tr("Google OAuth (Colab API):")), 1, 0)
        grid.addWidget(self.oauth_colab_status_label, 1, 1, 1, 2)

        grid.addWidget(QtWidgets.QLabel(self.tr("Google OAuth (Drive Sync):")), 2, 0)
        grid.addWidget(self.oauth_drive_status_label, 2, 1, 1, 2)

        grid.addWidget(QtWidgets.QLabel(self.tr("Google Cloud ADC (`gcloud`):")), 3, 0)
        grid.addWidget(self.adc_status_label, 3, 1)
        copy_adc_btn = QtWidgets.QPushButton(self.tr("Copy ADC Login Cmd"))
        copy_adc_btn.clicked.connect(self._copy_adc_command)
        grid.addWidget(copy_adc_btn, 3, 2)
        grid.setColumnStretch(1, 1)
        auth_layout.addLayout(grid)

        form = QtWidgets.QFormLayout()
        cred_row = QtWidgets.QHBoxLayout()
        self.credentials_edit = QtWidgets.QLineEdit(self._service.auth.credentials_file)
        cred_browse = QtWidgets.QPushButton(self.tr("Browse…"))
        cred_browse.clicked.connect(self._browse_credentials_file)
        cred_row.addWidget(self.credentials_edit, 1)
        cred_row.addWidget(cred_browse)
        form.addRow(self.tr("OAuth Client JSON:"), cred_row)

        tok_row = QtWidgets.QHBoxLayout()
        self.token_edit = QtWidgets.QLineEdit(self._service.auth.token_file)
        tok_browse = QtWidgets.QPushButton(self.tr("Browse…"))
        tok_browse.clicked.connect(self._browse_token_file)
        tok_row.addWidget(self.token_edit, 1)
        tok_row.addWidget(tok_browse)
        form.addRow(self.tr("OAuth Token File:"), tok_row)
        auth_layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        self.auth_method_combo = QtWidgets.QComboBox()
        self.auth_method_combo.addItem(
            self.tr("Personal Google Account (Recommended)"), "personal"
        )
        self.auth_method_combo.addItem(self.tr("Auto"), "auto")
        self.auth_method_combo.addItem(
            self.tr("Colab CLI OAuth2 (Code Flow)"), "colab-cli"
        )
        self.auth_method_combo.addItem(
            self.tr("Google OAuth2 (Colab + Drive)"), "oauth2"
        )
        self.auth_method_combo.addItem(self.tr("Google Drive OAuth Only"), "drive")
        self.auth_method_combo.addItem(self.tr("Google Cloud ADC (gcloud)"), "adc")

        self.login_btn = QtWidgets.QPushButton(self.tr("Sign In"))
        self.login_btn.clicked.connect(self._on_login_clicked)
        self.logout_btn = QtWidgets.QPushButton(self.tr("Clear OAuth Token"))
        self.logout_btn.clicked.connect(self._on_logout_clicked)
        self.refresh_auth_btn = QtWidgets.QPushButton(self.tr("Refresh Status"))
        self.refresh_auth_btn.clicked.connect(self.refresh_auth_status)
        self.doctor_btn = QtWidgets.QPushButton(self.tr("Run Diagnostics"))
        self.doctor_btn.clicked.connect(lambda: self._on_run_diagnostics(live=False))

        self._action_buttons.extend([self.login_btn, self.logout_btn, self.doctor_btn])
        btn_row.addWidget(QtWidgets.QLabel(self.tr("Method:")))
        btn_row.addWidget(self.auth_method_combo)
        btn_row.addWidget(self.login_btn)
        btn_row.addWidget(self.logout_btn)
        btn_row.addWidget(self.refresh_auth_btn)
        btn_row.addWidget(self.doctor_btn)
        btn_row.addStretch()
        auth_layout.addLayout(btn_row)
        layout.addWidget(self.advanced_auth_group)

        # Active runtimes table
        rt_group = QtWidgets.QGroupBox(self.tr("Active Colab Runtimes"))
        rt_layout = QtWidgets.QVBoxLayout(rt_group)

        self.sessions_table = QtWidgets.QTableWidget(0, 5)
        self.sessions_table.setHorizontalHeaderLabels(
            [
                self.tr("Name / Session"),
                self.tr("Backend"),
                self.tr("Accelerator"),
                self.tr("State"),
                self.tr("URL"),
            ]
        )
        self.sessions_table.horizontalHeader().setStretchLastSection(True)
        self.sessions_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.sessions_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        rt_layout.addWidget(self.sessions_table)

        rt_btns = QtWidgets.QHBoxLayout()
        self.refresh_sessions_btn = QtWidgets.QPushButton(self.tr("Refresh Runtimes"))
        self.refresh_sessions_btn.clicked.connect(self._on_refresh_sessions)
        self.open_session_url_btn = QtWidgets.QPushButton(
            self.tr("Open Selected in Browser")
        )
        self.open_session_url_btn.clicked.connect(self._on_open_selected_session_url)
        self.mount_drive_session_btn = QtWidgets.QPushButton(
            self.tr("Mount Personal Drive")
        )
        self.mount_drive_session_btn.setToolTip(
            self.tr(
                "Mount your personal Google Drive (/content/drive/MyDrive) inside the selected Colab runtime"
            )
        )
        self.mount_drive_session_btn.clicked.connect(
            self._on_mount_drive_selected_session
        )
        self.check_specs_btn = QtWidgets.QPushButton(self.tr("Check Eligible GPUs"))
        self.check_specs_btn.clicked.connect(self._on_check_specs)
        self.stop_session_btn = QtWidgets.QPushButton(self.tr("Stop Selected Runtime"))
        self.stop_session_btn.clicked.connect(self._on_stop_selected_session)
        self._action_buttons.extend(
            [
                self.refresh_sessions_btn,
                self.mount_drive_session_btn,
                self.check_specs_btn,
                self.stop_session_btn,
            ]
        )
        rt_btns.addWidget(self.refresh_sessions_btn)
        rt_btns.addWidget(self.open_session_url_btn)
        rt_btns.addWidget(self.mount_drive_session_btn)
        rt_btns.addWidget(self.check_specs_btn)
        rt_btns.addWidget(self.stop_session_btn)
        rt_btns.addStretch()
        rt_layout.addLayout(rt_btns)
        layout.addWidget(rt_group, 1)

        return page

    def _on_toggle_advanced_auth(self, checked: bool) -> None:
        self.advanced_auth_group.setVisible(bool(checked))
        self.advanced_auth_toggle.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )

    def _on_toggle_train_advanced(self, checked: bool) -> None:
        self.train_advanced_group.setVisible(bool(checked))
        self.train_advanced_toggle.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )

    def _on_toggle_predict_advanced(self, checked: bool) -> None:
        self.predict_advanced_group.setVisible(bool(checked))
        self.predict_advanced_toggle.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )

    def _build_train_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(10)

        form = QtWidgets.QFormLayout()

        self.train_model_combo = QtWidgets.QComboBox()
        for model_name in TRAIN_MODEL_CHOICES:
            self.train_model_combo.addItem(model_name, model_name)
        self.train_model_combo.currentIndexChanged.connect(self._on_train_model_changed)
        form.addRow(self.tr("Model:"), self.train_model_combo)

        ds_row = QtWidgets.QHBoxLayout()
        self.train_dataset_edit = QtWidgets.QLineEdit()
        self.train_dataset_edit.setPlaceholderText(
            self.tr("Path to data.yaml, spec.yaml, COCO folder, or .zip archive")
        )
        ds_file_btn = QtWidgets.QPushButton(self.tr("File…"))
        ds_file_btn.clicked.connect(self._browse_train_dataset_file)
        ds_dir_btn = QtWidgets.QPushButton(self.tr("Folder…"))
        ds_dir_btn.clicked.connect(self._browse_train_dataset_dir)
        ds_row.addWidget(self.train_dataset_edit, 1)
        ds_row.addWidget(ds_file_btn)
        ds_row.addWidget(ds_dir_btn)
        form.addRow(self.tr("Dataset:"), ds_row)

        wt_row = QtWidgets.QHBoxLayout()
        self.train_weights_combo = QtWidgets.QComboBox()
        self.train_weights_combo.setEditable(True)
        for preset in (
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11n-pose.pt",
            "yolo11s-pose.pt",
            "yolo11n.pt",
            "yolo26s-seg.pt",
            "yolo26s-pose.pt",
            "",
        ):
            self.train_weights_combo.addItem(preset)
        wt_browse = QtWidgets.QPushButton(self.tr("Browse…"))
        wt_browse.clicked.connect(self._browse_train_weights)
        wt_row.addWidget(self.train_weights_combo, 1)
        wt_row.addWidget(wt_browse)
        form.addRow(self.tr("Initial Weights:"), wt_row)

        hp_row = QtWidgets.QHBoxLayout()
        self.train_epochs_spin = QtWidgets.QSpinBox()
        self.train_epochs_spin.setRange(1, 100000)
        self.train_epochs_spin.setValue(100)
        self.train_batch_spin = QtWidgets.QSpinBox()
        self.train_batch_spin.setRange(1, 512)
        self.train_batch_spin.setValue(16)
        self.train_imgsz_spin = QtWidgets.QSpinBox()
        self.train_imgsz_spin.setRange(64, 4096)
        self.train_imgsz_spin.setSingleStep(32)
        self.train_imgsz_spin.setValue(640)
        self.train_preset_combo = QtWidgets.QComboBox()
        self.train_preset_combo.addItem("(none)", "")
        for p in ("balanced", "small_dataset", "fast", "high_accuracy"):
            self.train_preset_combo.addItem(p, p)

        hp_row.addWidget(QtWidgets.QLabel(self.tr("Epochs/Iters:")))
        hp_row.addWidget(self.train_epochs_spin)
        hp_row.addWidget(QtWidgets.QLabel(self.tr("Batch:")))
        hp_row.addWidget(self.train_batch_spin)
        hp_row.addWidget(QtWidgets.QLabel(self.tr("Imgsz:")))
        hp_row.addWidget(self.train_imgsz_spin)
        hp_row.addWidget(QtWidgets.QLabel(self.tr("Preset:")))
        hp_row.addWidget(self.train_preset_combo)
        form.addRow(self.tr("Parameters:"), hp_row)

        hw_row = QtWidgets.QHBoxLayout()
        self.train_gpu_combo = QtWidgets.QComboBox()
        for acc in SUPPORTED_ACCELERATORS:
            self.train_gpu_combo.addItem(acc, acc)
        self.train_mount_drive_check = QtWidgets.QCheckBox(
            self.tr("Back up results to my Google Drive")
        )
        self.train_mount_drive_check.setToolTip(
            self.tr(
                "Mount your personal Google Drive inside Colab (`colab drivemount`) and save outputs to Drive (no Google Cloud needed)"
            )
        )
        self.train_plots_check = QtWidgets.QCheckBox(self.tr("Save training plots"))
        self.train_plots_check.setChecked(True)
        hw_row.addWidget(QtWidgets.QLabel(self.tr("GPU:")))
        hw_row.addWidget(self.train_gpu_combo)
        hw_row.addWidget(self.train_mount_drive_check)
        hw_row.addWidget(self.train_plots_check)
        hw_row.addStretch()
        form.addRow(self.tr("Colab GPU & Drive:"), hw_row)

        layout.addLayout(form)

        # Collapsible Advanced Colab & Drive Options (clean defaults hidden until needed)
        self.train_advanced_toggle = QtWidgets.QToolButton()
        self.train_advanced_toggle.setText(self.tr("Advanced Colab && Drive Options"))
        self.train_advanced_toggle.setCheckable(True)
        self.train_advanced_toggle.setChecked(False)
        self.train_advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.train_advanced_toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonTextBesideIcon
        )
        self.train_advanced_toggle.toggled.connect(self._on_toggle_train_advanced)
        layout.addWidget(self.train_advanced_toggle)

        self.train_advanced_group = QtWidgets.QGroupBox()
        self.train_advanced_group.setVisible(False)
        adv_form = QtWidgets.QFormLayout(self.train_advanced_group)

        sess_row = QtWidgets.QHBoxLayout()
        self.train_session_edit = QtWidgets.QLineEdit()
        self.train_session_edit.setPlaceholderText(
            self.tr("Optional session name (reuse or create, e.g. annolid-gpu)")
        )
        self.train_high_mem_check = QtWidgets.QCheckBox(self.tr("High-RAM"))
        self.train_keep_rt_check = QtWidgets.QCheckBox(self.tr("Keep runtime alive"))
        sess_row.addWidget(self.train_session_edit, 1)
        sess_row.addWidget(self.train_high_mem_check)
        sess_row.addWidget(self.train_keep_rt_check)
        adv_form.addRow(self.tr("Session & RAM:"), sess_row)

        out_row = QtWidgets.QHBoxLayout()
        self.train_output_edit = QtWidgets.QLineEdit()
        self.train_output_edit.setPlaceholderText(
            self.tr(
                "Optional local output folder (defaults to ~/.annolid/colab/outputs/<job>)"
            )
        )
        out_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        out_btn.clicked.connect(lambda: self._browse_dir_into(self.train_output_edit))
        out_row.addWidget(self.train_output_edit, 1)
        out_row.addWidget(out_btn)
        adv_form.addRow(self.tr("Local Output Dir:"), out_row)

        drive_row = QtWidgets.QHBoxLayout()
        self.train_drive_folder_edit = QtWidgets.QLineEdit("Annolid/colab")
        self.train_upload_drive_check = QtWidgets.QCheckBox(
            self.tr("Upload .ipynb to Drive")
        )
        self.train_upload_drive_check.setChecked(True)
        self.train_open_browser_check = QtWidgets.QCheckBox(self.tr("Open in browser"))
        self.train_open_browser_check.setChecked(True)
        drive_row.addWidget(self.train_drive_folder_edit, 1)
        drive_row.addWidget(self.train_upload_drive_check)
        drive_row.addWidget(self.train_open_browser_check)
        adv_form.addRow(self.tr("Drive Folder:"), drive_row)

        self.train_install_spec_combo = QtWidgets.QComboBox()
        self.train_install_spec_combo.setEditable(True)
        self.train_install_spec_combo.addItem("annolid")
        self.train_install_spec_combo.addItem(
            "git+https://github.com/healthonrails/annolid.git"
        )
        self.train_install_spec_combo.setToolTip(
            self.tr(
                "PyPI release (`annolid`) or latest GitHub main (`git+https://...`) installed on the Colab VM."
            )
        )
        adv_form.addRow(self.tr("Colab Pip Spec:"), self.train_install_spec_combo)

        self.train_extra_args_edit = QtWidgets.QLineEdit()
        self.train_extra_args_edit.setPlaceholderText(
            self.tr(
                "Optional extra annolid-run train args (e.g. --patience 30 --cos-lr)"
            )
        )
        adv_form.addRow(self.tr("Extra CLI Args:"), self.train_extra_args_edit)
        layout.addWidget(self.train_advanced_group)

        actions = QtWidgets.QHBoxLayout()
        self.run_train_btn = QtWidgets.QPushButton(self.tr("Run Training on Colab"))
        self.run_train_btn.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 6px 14px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #93c5fd; }"
        )
        self.run_train_btn.clicked.connect(
            lambda: self._start_train_job(force_notebook=False)
        )
        self.gen_train_nb_btn = QtWidgets.QPushButton(
            self.tr("Save Colab Notebook (.ipynb)")
        )
        self.gen_train_nb_btn.clicked.connect(
            lambda: self._start_train_job(force_notebook=True)
        )
        self._action_buttons.extend([self.run_train_btn, self.gen_train_nb_btn])
        actions.addWidget(self.run_train_btn)
        actions.addWidget(self.gen_train_nb_btn)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addStretch()
        return page

    def _build_predict_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(10)

        form = QtWidgets.QFormLayout()

        self.predict_model_combo = QtWidgets.QComboBox()
        for model_name in PREDICT_MODEL_CHOICES:
            self.predict_model_combo.addItem(model_name, model_name)
        self.predict_model_combo.currentIndexChanged.connect(
            self._on_predict_model_changed
        )
        form.addRow(self.tr("Model:"), self.predict_model_combo)

        src_row = QtWidgets.QHBoxLayout()
        self.predict_source_edit = QtWidgets.QLineEdit()
        self.predict_source_edit.setPlaceholderText(
            self.tr("Video file (.mp4/.avi/.mov), image, or folder of images")
        )
        src_file_btn = QtWidgets.QPushButton(self.tr("Video/Image…"))
        src_file_btn.clicked.connect(self._browse_predict_source_file)
        src_dir_btn = QtWidgets.QPushButton(self.tr("Folder…"))
        src_dir_btn.clicked.connect(
            lambda: self._browse_dir_into(self.predict_source_edit)
        )
        src_row.addWidget(self.predict_source_edit, 1)
        src_row.addWidget(src_file_btn)
        src_row.addWidget(src_dir_btn)
        form.addRow(self.tr("Input Source:"), src_row)

        wt_row = QtWidgets.QHBoxLayout()
        self.predict_weights_combo = QtWidgets.QComboBox()
        self.predict_weights_combo.setEditable(True)
        for preset in (
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11n-pose.pt",
            "yoloe-26s-seg.pt",
            "",
        ):
            self.predict_weights_combo.addItem(preset)
        wt_browse = QtWidgets.QPushButton(self.tr("Browse…"))
        wt_browse.clicked.connect(self._browse_predict_weights)
        wt_row.addWidget(self.predict_weights_combo, 1)
        wt_row.addWidget(wt_browse)
        form.addRow(self.tr("Model Weights:"), wt_row)

        opts_row = QtWidgets.QHBoxLayout()
        self.predict_conf_spin = QtWidgets.QDoubleSpinBox()
        self.predict_conf_spin.setRange(0.01, 1.0)
        self.predict_conf_spin.setSingleStep(0.05)
        self.predict_conf_spin.setValue(0.25)
        self.predict_iou_spin = QtWidgets.QDoubleSpinBox()
        self.predict_iou_spin.setRange(0.05, 1.0)
        self.predict_iou_spin.setSingleStep(0.05)
        self.predict_iou_spin.setValue(0.70)
        self.predict_imgsz_spin = QtWidgets.QSpinBox()
        self.predict_imgsz_spin.setRange(0, 4096)
        self.predict_imgsz_spin.setSingleStep(32)
        self.predict_imgsz_spin.setValue(640)
        opts_row.addWidget(QtWidgets.QLabel(self.tr("Conf:")))
        opts_row.addWidget(self.predict_conf_spin)
        opts_row.addWidget(QtWidgets.QLabel(self.tr("IoU:")))
        opts_row.addWidget(self.predict_iou_spin)
        opts_row.addWidget(QtWidgets.QLabel(self.tr("Imgsz (0=auto):")))
        opts_row.addWidget(self.predict_imgsz_spin)
        opts_row.addStretch()
        form.addRow(self.tr("Inference Params:"), opts_row)

        flags_row = QtWidgets.QHBoxLayout()
        self.predict_save_csv_check = QtWidgets.QCheckBox(
            self.tr("Export tracking CSV")
        )
        self.predict_save_csv_check.setChecked(True)
        self.predict_save_video_check = QtWidgets.QCheckBox(
            self.tr("Save preview video")
        )
        self.predict_no_tracking_check = QtWidgets.QCheckBox(
            self.tr("Disable tracking")
        )
        flags_row.addWidget(self.predict_save_csv_check)
        flags_row.addWidget(self.predict_save_video_check)
        flags_row.addWidget(self.predict_no_tracking_check)
        flags_row.addStretch()
        form.addRow(self.tr("Outputs:"), flags_row)

        hw_row = QtWidgets.QHBoxLayout()
        self.predict_gpu_combo = QtWidgets.QComboBox()
        for acc in SUPPORTED_ACCELERATORS:
            self.predict_gpu_combo.addItem(acc, acc)
        self.predict_mount_drive_check = QtWidgets.QCheckBox(
            self.tr("Back up results to my Google Drive")
        )
        self.predict_mount_drive_check.setToolTip(
            self.tr(
                "Mount your personal Google Drive inside Colab (`colab drivemount`) and save outputs to Drive (no Google Cloud needed)"
            )
        )
        hw_row.addWidget(QtWidgets.QLabel(self.tr("GPU:")))
        hw_row.addWidget(self.predict_gpu_combo)
        hw_row.addWidget(self.predict_mount_drive_check)
        hw_row.addStretch()
        form.addRow(self.tr("Colab GPU & Drive:"), hw_row)

        layout.addLayout(form)

        # Collapsible Advanced Colab & Drive Options
        self.predict_advanced_toggle = QtWidgets.QToolButton()
        self.predict_advanced_toggle.setText(self.tr("Advanced Colab && Drive Options"))
        self.predict_advanced_toggle.setCheckable(True)
        self.predict_advanced_toggle.setChecked(False)
        self.predict_advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.predict_advanced_toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonTextBesideIcon
        )
        self.predict_advanced_toggle.toggled.connect(self._on_toggle_predict_advanced)
        layout.addWidget(self.predict_advanced_toggle)

        self.predict_advanced_group = QtWidgets.QGroupBox()
        self.predict_advanced_group.setVisible(False)
        adv_form = QtWidgets.QFormLayout(self.predict_advanced_group)

        sess_row = QtWidgets.QHBoxLayout()
        self.predict_session_edit = QtWidgets.QLineEdit()
        self.predict_session_edit.setPlaceholderText(
            self.tr("Optional session name (reuse warm session or create)")
        )
        self.predict_high_mem_check = QtWidgets.QCheckBox(self.tr("High-RAM"))
        self.predict_keep_rt_check = QtWidgets.QCheckBox(self.tr("Keep runtime alive"))
        sess_row.addWidget(self.predict_session_edit, 1)
        sess_row.addWidget(self.predict_high_mem_check)
        sess_row.addWidget(self.predict_keep_rt_check)
        adv_form.addRow(self.tr("Session & RAM:"), sess_row)

        out_row = QtWidgets.QHBoxLayout()
        self.predict_output_edit = QtWidgets.QLineEdit()
        self.predict_output_edit.setPlaceholderText(
            self.tr(
                "Optional local output folder (defaults to ~/.annolid/colab/outputs/<job>)"
            )
        )
        out_btn = QtWidgets.QPushButton(self.tr("Browse…"))
        out_btn.clicked.connect(lambda: self._browse_dir_into(self.predict_output_edit))
        out_row.addWidget(self.predict_output_edit, 1)
        out_row.addWidget(out_btn)
        adv_form.addRow(self.tr("Local Output Dir:"), out_row)

        drive_row = QtWidgets.QHBoxLayout()
        self.predict_drive_folder_edit = QtWidgets.QLineEdit("Annolid/colab")
        self.predict_upload_drive_check = QtWidgets.QCheckBox(
            self.tr("Upload .ipynb to Drive")
        )
        self.predict_upload_drive_check.setChecked(True)
        self.predict_open_browser_check = QtWidgets.QCheckBox(
            self.tr("Open in browser")
        )
        self.predict_open_browser_check.setChecked(True)
        drive_row.addWidget(self.predict_drive_folder_edit, 1)
        drive_row.addWidget(self.predict_upload_drive_check)
        drive_row.addWidget(self.predict_open_browser_check)
        adv_form.addRow(self.tr("Drive Folder:"), drive_row)

        self.predict_install_spec_combo = QtWidgets.QComboBox()
        self.predict_install_spec_combo.setEditable(True)
        self.predict_install_spec_combo.addItem("annolid")
        self.predict_install_spec_combo.addItem(
            "git+https://github.com/healthonrails/annolid.git"
        )
        self.predict_install_spec_combo.setToolTip(
            self.tr(
                "PyPI release (`annolid`) or latest GitHub main (`git+https://...`) installed on the Colab VM."
            )
        )
        adv_form.addRow(self.tr("Colab Pip Spec:"), self.predict_install_spec_combo)

        self.predict_classes_edit = QtWidgets.QLineEdit()
        self.predict_classes_edit.setPlaceholderText(
            self.tr("Optional YOLOE text classes (e.g. mouse,arena)")
        )
        adv_form.addRow(self.tr("Classes (optional):"), self.predict_classes_edit)

        self.predict_extra_args_edit = QtWidgets.QLineEdit()
        self.predict_extra_args_edit.setPlaceholderText(
            self.tr("Optional extra annolid-run predict args")
        )
        adv_form.addRow(self.tr("Extra CLI Args:"), self.predict_extra_args_edit)
        layout.addWidget(self.predict_advanced_group)

        actions = QtWidgets.QHBoxLayout()
        self.run_predict_btn = QtWidgets.QPushButton(self.tr("Run Inference on Colab"))
        self.run_predict_btn.setStyleSheet(
            "QPushButton { background-color: #2563eb; color: white; font-weight: bold; padding: 6px 14px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #93c5fd; }"
        )
        self.run_predict_btn.clicked.connect(
            lambda: self._start_predict_job(force_notebook=False)
        )
        self.gen_predict_nb_btn = QtWidgets.QPushButton(
            self.tr("Save Colab Notebook (.ipynb)")
        )
        self.gen_predict_nb_btn.clicked.connect(
            lambda: self._start_predict_job(force_notebook=True)
        )
        self._action_buttons.extend([self.run_predict_btn, self.gen_predict_nb_btn])
        actions.addWidget(self.run_predict_btn)
        actions.addWidget(self.gen_predict_nb_btn)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addStretch()
        return page

    def _build_monitor_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        # Live Run Summary Strip
        summary_frame = QtWidgets.QFrame()
        summary_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        s_grid = QtWidgets.QGridLayout(summary_frame)
        s_grid.setContentsMargins(10, 8, 10, 8)

        self.monitor_stage_label = QtWidgets.QLabel(self.tr("IDLE"))
        st_font = self.monitor_stage_label.font()
        st_font.setBold(True)
        self.monitor_stage_label.setFont(st_font)
        self.monitor_gpu_label = QtWidgets.QLabel("—")
        self.monitor_session_label = QtWidgets.QLabel("—")
        self.monitor_elapsed_label = QtWidgets.QLabel("00:00:00")
        self.monitor_job_label = QtWidgets.QLabel("—")

        s_grid.addWidget(QtWidgets.QLabel(self.tr("Stage:")), 0, 0)
        s_grid.addWidget(self.monitor_stage_label, 0, 1)
        s_grid.addWidget(QtWidgets.QLabel(self.tr("GPU:")), 0, 2)
        s_grid.addWidget(self.monitor_gpu_label, 0, 3)
        s_grid.addWidget(QtWidgets.QLabel(self.tr("Elapsed:")), 0, 4)
        s_grid.addWidget(self.monitor_elapsed_label, 0, 5)

        s_grid.addWidget(QtWidgets.QLabel(self.tr("Job:")), 1, 0)
        s_grid.addWidget(self.monitor_job_label, 1, 1, 1, 3)
        s_grid.addWidget(QtWidgets.QLabel(self.tr("Session:")), 1, 4)
        s_grid.addWidget(self.monitor_session_label, 1, 5)
        s_grid.setColumnStretch(3, 1)

        ctrl_row = QtWidgets.QHBoxLayout()
        self.monitor_open_colab_btn = QtWidgets.QPushButton(
            self.tr("Open Runtime in Colab Browser")
        )
        self.monitor_open_colab_btn.setEnabled(False)
        self.monitor_open_colab_btn.clicked.connect(self._on_monitor_open_colab)
        self.monitor_open_output_btn = QtWidgets.QPushButton(
            self.tr("Open Output Folder")
        )
        self.monitor_open_output_btn.setEnabled(False)
        self.monitor_open_output_btn.clicked.connect(self._on_monitor_open_output)
        self.monitor_open_dashboard_btn = QtWidgets.QPushButton(
            self.tr("Training Dashboard…")
        )
        self.monitor_open_dashboard_btn.setToolTip(
            self.tr(
                "Inspect & compare this run in the unified Training Monitor & Visualization Dashboard"
            )
        )
        self.monitor_open_dashboard_btn.setEnabled(False)
        self.monitor_open_dashboard_btn.clicked.connect(
            self._on_monitor_open_training_dashboard
        )
        self.monitor_cancel_btn = QtWidgets.QPushButton(self.tr("Stop / Cancel Run"))
        self.monitor_cancel_btn.setEnabled(False)
        self.monitor_cancel_btn.clicked.connect(self._cancel_active_task)
        ctrl_row.addWidget(self.monitor_open_colab_btn)
        ctrl_row.addWidget(self.monitor_open_output_btn)
        ctrl_row.addWidget(self.monitor_open_dashboard_btn)
        ctrl_row.addWidget(self.monitor_cancel_btn)
        ctrl_row.addStretch()
        s_grid.addLayout(ctrl_row, 2, 0, 1, 6)
        layout.addWidget(summary_frame)

        # Epoch / Step Progress bar
        ep_row = QtWidgets.QHBoxLayout()
        ep_row.addWidget(QtWidgets.QLabel(self.tr("Step / Epoch:")))
        self.monitor_epoch_bar = QtWidgets.QProgressBar()
        self.monitor_epoch_bar.setRange(0, 100)
        self.monitor_epoch_bar.setValue(0)
        self.monitor_epoch_bar.setFormat(self.tr("Waiting for training/inference…"))
        ep_row.addWidget(self.monitor_epoch_bar, 1)
        layout.addLayout(ep_row)

        # KPI Metric Cards
        kpi_row = QtWidgets.QHBoxLayout()
        self._kpi_values: dict[str, QtWidgets.QLabel] = {}
        for key, caption in (
            ("step", self.tr("Epoch / Step")),
            ("train_loss", self.tr("Train Loss")),
            ("map50", self.tr("Box mAP50")),
            ("mask_map50", self.tr("Mask mAP50")),
            ("gpu_mem", self.tr("GPU Mem")),
            ("artifacts", self.tr("Artifacts")),
        ):
            card = QtWidgets.QFrame()
            card.setFrameShape(QtWidgets.QFrame.StyledPanel)
            cl = QtWidgets.QVBoxLayout(card)
            cl.setContentsMargins(8, 5, 8, 5)
            cap_lbl = QtWidgets.QLabel(caption)
            val_lbl = QtWidgets.QLabel("—")
            vf = val_lbl.font()
            vf.setBold(True)
            vf.setPointSize(max(10, vf.pointSize() + 1))
            val_lbl.setFont(vf)
            cl.addWidget(cap_lbl)
            cl.addWidget(val_lbl)
            self._kpi_values[key] = val_lbl
            kpi_row.addWidget(card, 1)
        layout.addLayout(kpi_row)

        # Live Curves + Plots Preview sub-tabs
        self.monitor_visual_tabs = QtWidgets.QTabWidget()
        self.monitor_chart = _ColabMetricsChartWidget()
        self.monitor_visual_tabs.addTab(
            self.monitor_chart, self.tr("Live Loss && mAP Curves")
        )

        plots_page = QtWidgets.QWidget()
        plots_layout = QtWidgets.QVBoxLayout(plots_page)
        plot_bar = QtWidgets.QHBoxLayout()
        plot_bar.addWidget(QtWidgets.QLabel(self.tr("Output Plot:")))
        self.monitor_plot_combo = QtWidgets.QComboBox()
        self.monitor_plot_combo.currentIndexChanged.connect(
            self._on_monitor_plot_selected
        )
        plot_bar.addWidget(self.monitor_plot_combo, 1)
        plots_layout.addLayout(plot_bar)

        self.monitor_plot_preview = QtWidgets.QLabel(
            self.tr(
                "Training plots (results.png, confusion_matrix.png, val_batch0_pred.jpg) "
                "will appear here once downloaded."
            )
        )
        self.monitor_plot_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.monitor_plot_preview.setMinimumHeight(170)
        plots_layout.addWidget(self.monitor_plot_preview, 1)
        self.monitor_visual_tabs.addTab(plots_page, self.tr("Training Plots Preview"))
        layout.addWidget(self.monitor_visual_tabs)

        # Filterable Live Console Log
        log_bar = QtWidgets.QHBoxLayout()
        log_bar.addWidget(QtWidgets.QLabel(self.tr("Live Log:")))
        self.log_filter_edit = QtWidgets.QLineEdit()
        self.log_filter_edit.setPlaceholderText(
            self.tr("Filter lines (e.g. Epoch, WARN, mAP, error)…")
        )
        self.log_filter_edit.textChanged.connect(self._apply_log_filter)
        self.log_autoscroll_check = QtWidgets.QCheckBox(self.tr("Auto-scroll"))
        self.log_autoscroll_check.setChecked(True)
        copy_log_btn = QtWidgets.QPushButton(self.tr("Copy"))
        copy_log_btn.clicked.connect(
            lambda: self._copy_text(self.log_view.toPlainText())
        )
        save_log_btn = QtWidgets.QPushButton(self.tr("Save Log…"))
        save_log_btn.clicked.connect(self._on_save_log_clicked)
        clear_log_btn = QtWidgets.QPushButton(self.tr("Clear"))
        clear_log_btn.clicked.connect(self._clear_monitor_log)
        log_bar.addWidget(self.log_filter_edit, 1)
        log_bar.addWidget(self.log_autoscroll_check)
        log_bar.addWidget(copy_log_btn)
        log_bar.addWidget(save_log_btn)
        log_bar.addWidget(clear_log_btn)
        layout.addLayout(log_bar)

        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.log_view.setFont(mono)
        layout.addWidget(self.log_view, 1)

        return page

    def _build_jobs_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(10)

        jobs_group = QtWidgets.QGroupBox(self.tr("Recorded Colab Jobs"))
        jobs_layout = QtWidgets.QVBoxLayout(jobs_group)
        self.jobs_table = QtWidgets.QTableWidget(0, 6)
        self.jobs_table.setHorizontalHeaderLabels(
            [
                self.tr("Job ID"),
                self.tr("Kind"),
                self.tr("Model"),
                self.tr("Backend"),
                self.tr("Status"),
                self.tr("Local Output"),
            ]
        )
        self.jobs_table.horizontalHeader().setStretchLastSection(True)
        self.jobs_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.jobs_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        jobs_layout.addWidget(self.jobs_table)

        job_btns = QtWidgets.QHBoxLayout()
        refresh_jobs_btn = QtWidgets.QPushButton(self.tr("Refresh"))
        refresh_jobs_btn.clicked.connect(self.refresh_jobs)
        inspect_btn = QtWidgets.QPushButton(self.tr("Inspect in Monitor"))
        inspect_btn.clicked.connect(self._on_inspect_selected_job)
        self.pull_job_btn = QtWidgets.QPushButton(self.tr("Pull Results from Drive"))
        self.pull_job_btn.clicked.connect(self._on_pull_selected_job)
        self.pull_drive_folder_btn = QtWidgets.QPushButton(
            self.tr("Pull Drive Folder…")
        )
        self.pull_drive_folder_btn.setToolTip(
            self.tr(
                "Pull finished outputs from any Google Drive job folder path (e.g. Annolid/colab/<job_id>)"
            )
        )
        self.pull_drive_folder_btn.clicked.connect(self._on_pull_drive_folder_clicked)
        open_colab_btn = QtWidgets.QPushButton(self.tr("Open in Colab"))
        open_colab_btn.clicked.connect(self._on_open_selected_job_url)
        open_out_btn = QtWidgets.QPushButton(self.tr("Open Output Folder"))
        open_out_btn.clicked.connect(self._on_open_selected_job_folder)
        load_preds_btn = QtWidgets.QPushButton(self.tr("Load Predictions in Annolid"))
        load_preds_btn.clicked.connect(self._on_load_selected_predictions)
        self._action_buttons.extend([self.pull_job_btn, self.pull_drive_folder_btn])
        job_btns.addWidget(refresh_jobs_btn)
        job_btns.addWidget(inspect_btn)
        job_btns.addWidget(self.pull_job_btn)
        job_btns.addWidget(self.pull_drive_folder_btn)
        job_btns.addWidget(open_colab_btn)
        job_btns.addWidget(open_out_btn)
        job_btns.addWidget(load_preds_btn)
        job_btns.addStretch()
        jobs_layout.addLayout(job_btns)
        layout.addWidget(jobs_group, 2)

        tpl_group = QtWidgets.QGroupBox(self.tr("Official Annolid Colab Notebooks"))
        tpl_layout = QtWidgets.QVBoxLayout(tpl_group)
        self.templates_list = QtWidgets.QListWidget()
        for tpl in list_notebook_templates():
            item = QtWidgets.QListWidgetItem(
                f"[{tpl['category'].upper()}] {tpl['title']} — {tpl['description']}"
            )
            item.setData(QtCore.Qt.UserRole, tpl["key"])
            item.setToolTip(tpl["colab_url"])
            self.templates_list.addItem(item)
        if self.templates_list.count() > 0:
            self.templates_list.setCurrentRow(0)
        tpl_layout.addWidget(self.templates_list)

        tpl_btns = QtWidgets.QHBoxLayout()
        open_tpl_btn = QtWidgets.QPushButton(self.tr("Open Selected Notebook in Colab"))
        open_tpl_btn.clicked.connect(self._on_open_selected_template)
        tpl_btns.addWidget(open_tpl_btn)
        tpl_btns.addStretch()
        tpl_layout.addLayout(tpl_btns)
        layout.addWidget(tpl_group, 1)

        return page

    # ------------------------------------------------------------------ #
    # Prefill & Tab Navigation
    # ------------------------------------------------------------------ #

    def select_tab(self, tab_name: str) -> None:
        key = str(tab_name or "").strip().lower()
        if key in self._TAB_KEYS:
            self.tabs.setCurrentIndex(self._TAB_KEYS.index(key))

    def _apply_initial_paths(
        self,
        *,
        dataset_path: Optional[str],
        video_path: Optional[str],
        weights_path: Optional[str],
    ) -> None:
        if dataset_path:
            self.train_dataset_edit.setText(str(dataset_path))
        if video_path:
            self.predict_source_edit.setText(str(video_path))
        if weights_path:
            self.predict_weights_combo.setCurrentText(str(weights_path))

    def prefill_training_config(self, config: dict[str, Any]) -> None:
        import shlex

        backend = str(config.get("backend") or "yolo").strip().lower()
        model_map = {
            "yolo": "yolo",
            "fast_pose": "fast_pose",
            "fastpose": "fast_pose",
            "dino_kpseg": "dino_kpseg",
            "maskrcnn": "maskrcnn_detectron2",
            "maskrcnn_detectron2": "maskrcnn_detectron2",
            "keypoint_rcnn": "keypoint_rcnn",
            "tcn_behavior": "tcn_behavior",
            "behavior_classifier": "behavior_classifier",
            "polygon_classifier": "polygon_classifier",
        }
        model_name = model_map.get(backend, backend)
        idx = self.train_model_combo.findData(model_name)
        if idx >= 0:
            self.train_model_combo.setCurrentIndex(idx)
        if config.get("dataset_path"):
            self.train_dataset_edit.setText(str(config["dataset_path"]))
        if config.get("model"):
            self.train_weights_combo.setCurrentText(str(config["model"]))
        elif config.get("weights"):
            self.train_weights_combo.setCurrentText(str(config["weights"]))
        elif model_name != "yolo":
            self.train_weights_combo.setCurrentText("")
        if config.get("epochs"):
            self.train_epochs_spin.setValue(max(1, int(config["epochs"])))
        elif config.get("max_iterations"):
            self.train_epochs_spin.setValue(max(1, int(config["max_iterations"])))
        if config.get("batch"):
            self.train_batch_spin.setValue(max(1, int(config["batch"])))
        if config.get("imgsz"):
            self.train_imgsz_spin.setValue(max(64, int(config["imgsz"])))
        if config.get("output_dir"):
            self.train_output_edit.setText(str(config["output_dir"]))
        else:
            self.train_output_edit.setText("")

        extra_tokens: list[str] = []
        if model_name == "yolo":
            from annolid.gui.widgets.yolo_training_ui_shared import (
                default_yolo_plots_enabled,
                get_yolo_train_preset,
            )

            preset_val = (
                str(config.get("preset_key") or config.get("preset") or "")
                .strip()
                .lower()
            )
            p_idx = (
                self.train_preset_combo.findData(preset_val)
                if preset_val and preset_val != "custom"
                else 0
            )
            self.train_preset_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
            preset_obj = None
            if p_idx > 0 and preset_val:
                try:
                    preset_obj = get_yolo_train_preset(preset_val)
                except ValueError:
                    preset_obj = None

            if "plots" in config and config["plots"] is not None:
                self.train_plots_check.setChecked(bool(config["plots"]))
            else:
                self.train_plots_check.setChecked(default_yolo_plots_enabled())

            def _differs_float(key: str, default_val: Optional[float]) -> bool:
                if config.get(key) is None:
                    return False
                if default_val is None:
                    return True
                return abs(float(config[key]) - float(default_val)) > 1e-9

            def _differs_int(key: str, default_val: Optional[int]) -> bool:
                if config.get(key) is None:
                    return False
                if default_val is None:
                    return True
                return int(config[key]) != int(default_val)

            if _differs_float(
                "lr0", preset_obj.lr0 if preset_obj is not None else None
            ):
                extra_tokens.extend(["--lr0", str(config["lr0"])])
            if _differs_int(
                "patience", preset_obj.patience if preset_obj is not None else None
            ):
                extra_tokens.extend(["--patience", str(int(config["patience"]))])
            freeze_val = config.get("freeze")
            if (
                freeze_val is not None
                and int(freeze_val) > 0
                and (preset_obj is None or int(freeze_val) != int(preset_obj.freeze))
            ):
                extra_tokens.extend(["--freeze", str(int(freeze_val))])
            optimizer_val = str(config.get("optimizer") or "").strip()
            if optimizer_val and (
                preset_obj is None
                or optimizer_val.lower() != str(preset_obj.optimizer).lower()
            ):
                extra_tokens.extend(["--optimizer", optimizer_val])
            if config.get("cos_lr") is True and (
                preset_obj is None or not bool(preset_obj.cos_lr)
            ):
                extra_tokens.append("--cos-lr")
            cache_val = config.get("cache")
            preset_cache = preset_obj.cache if preset_obj is not None else None
            if cache_val is not None and (
                preset_obj is None or cache_val != preset_cache
            ):
                if cache_val is True:
                    extra_tokens.extend(["--cache", "ram"])
                elif isinstance(cache_val, str) and cache_val.strip():
                    extra_tokens.extend(["--cache", cache_val.strip()])
            if _differs_float(
                "lrf", preset_obj.lrf if preset_obj is not None else None
            ):
                extra_tokens.extend(["--override", f"lrf={config['lrf']}"])
            if _differs_float(
                "weight_decay",
                preset_obj.weight_decay if preset_obj is not None else None,
            ):
                extra_tokens.extend(
                    ["--override", f"weight_decay={config['weight_decay']}"]
                )
            if _differs_int(
                "close_mosaic",
                preset_obj.close_mosaic if preset_obj is not None else None,
            ):
                extra_tokens.extend(
                    ["--override", f"close_mosaic={int(config['close_mosaic'])}"]
                )
            if config.get("resume") is True:
                extra_tokens.append("--resume")
        elif model_name == "fast_pose":
            self.train_plots_check.setChecked(False)
            raw_fp_preset = config.get("preset_key") or config.get("preset")
            preset_val = str(raw_fp_preset or "").strip()
            if preset_val and preset_val.lower() != "custom":
                p_idx = self.train_preset_combo.findData(preset_val)
                if p_idx < 0:
                    self.train_preset_combo.addItem(preset_val, preset_val)
                    p_idx = self.train_preset_combo.findData(preset_val)
                if p_idx >= 0:
                    self.train_preset_combo.setCurrentIndex(p_idx)
            else:
                self.train_preset_combo.setCurrentIndex(0)
            if config.get("init_weights"):
                self.train_weights_combo.setCurrentText(str(config["init_weights"]))
            if config.get("backbone"):
                extra_tokens.extend(["--backbone", str(config["backbone"])])
            if config.get("variant"):
                extra_tokens.extend(["--variant", str(config["variant"])])
            if config.get("mode"):
                extra_tokens.extend(["--mode", str(config["mode"])])
            if config.get("input_size"):
                in_sz = str(config["input_size"]).strip()
                if in_sz and in_sz.lower() != "auto":
                    if in_sz.isdigit():
                        self.train_imgsz_spin.setValue(max(64, int(in_sz)))
                    else:
                        extra_tokens.extend(["--input-size", in_sz])
            if config.get("pretrained"):
                extra_tokens.append("--pretrained")
            if config.get("export_onnx") is False:
                extra_tokens.append("--no-onnx")
            if config.get("lr"):
                extra_tokens.extend(["--lr", str(config["lr"])])
            if config.get("distill_cwd_weight") is not None:
                extra_tokens.extend(
                    ["--distill-cwd-weight", str(config["distill_cwd_weight"])]
                )
        elif model_name == "behavior_classifier":
            if config.get("feature_backbone"):
                extra_tokens.extend(
                    ["--feature-backbone", str(config["feature_backbone"])]
                )
            if config.get("learning_rate"):
                extra_tokens.extend(["--learning-rate", str(config["learning_rate"])])
            if config.get("validation_split") is not None:
                extra_tokens.extend(
                    ["--validation-split", str(config["validation_split"])]
                )
            if config.get("unfreeze_dinov3"):
                extra_tokens.append("--unfreeze-dinov3")
        elif model_name == "polygon_classifier":
            if config.get("model_type"):
                extra_tokens.extend(["--model-type", str(config["model_type"])])
            if config.get("test_csv"):
                extra_tokens.extend(["--test-csv", str(config["test_csv"])])
            if config.get("learning_rate"):
                extra_tokens.extend(["--learning-rate", str(config["learning_rate"])])
            if config.get("window_size"):
                extra_tokens.extend(["--window-size", str(config["window_size"])])
            if config.get("hidden_dim"):
                extra_tokens.extend(["--hidden-dim", str(config["hidden_dim"])])
            if config.get("num_residual_blocks"):
                extra_tokens.extend(
                    ["--num-residual-blocks", str(config["num_residual_blocks"])]
                )
            if config.get("kernel_size"):
                extra_tokens.extend(["--kernel-size", str(config["kernel_size"])])
            if config.get("dropout") is not None:
                extra_tokens.extend(["--dropout", str(config["dropout"])])
        self.train_extra_args_edit.setText(
            shlex.join(extra_tokens) if extra_tokens else ""
        )
        self._prefilled_train_extra_args = self.train_extra_args_edit.text()
        self.select_tab("train")

    def prefill_inference_config(self, config: dict[str, Any]) -> None:
        model_type = str(config.get("model_type") or "yolo").strip().lower()
        model_map = {
            "yolo": "yolo_labelme",
            "fast_pose": "fast_pose",
            "fastpose": "fast_pose",
            "dino_kpseg": "dino_kpseg",
            "detectron2": "maskrcnn_detectron2",
            "maskrcnn_detectron2": "maskrcnn_detectron2",
            "keypoint_rcnn": "keypoint_rcnn",
            "tcn_behavior": "tcn_behavior",
            "behavior_classifier": "behavior_classifier",
            "polygon_classifier": "polygon_classifier",
        }
        model_name = model_map.get(model_type, "yolo_labelme")
        idx = self.predict_model_combo.findData(model_name)
        if idx >= 0:
            self.predict_model_combo.setCurrentIndex(idx)
        videos = list(config.get("videos") or [])
        if videos:
            self.predict_source_edit.setText(str(videos[0]))
        elif config.get("source_path"):
            self.predict_source_edit.setText(str(config["source_path"]))
        if config.get("model_path"):
            self.predict_weights_combo.setCurrentText(str(config["model_path"]))
        elif model_name not in {"yolo", "yolo_labelme"} and self._is_yolo_weight_token(
            self.predict_weights_combo.currentText()
        ):
            self.predict_weights_combo.setCurrentText("")
        if config.get("score_threshold") is not None:
            self.predict_conf_spin.setValue(float(config["score_threshold"]))
        if config.get("iou_threshold") is not None:
            self.predict_iou_spin.setValue(float(config["iou_threshold"]))
        if config.get("imgsz"):
            self.predict_imgsz_spin.setValue(int(config["imgsz"]))
        else:
            self.predict_imgsz_spin.setValue(0)
        if config.get("output_dir"):
            self.predict_output_edit.setText(str(config["output_dir"]))
        else:
            self.predict_output_edit.setText("")
        if config.get("classes"):
            self.predict_classes_edit.setText(str(config["classes"]))
        else:
            self.predict_classes_edit.setText("")
        raw_extra_args = config.get("extra_args")
        if isinstance(raw_extra_args, str):
            self.predict_extra_args_edit.setText(raw_extra_args.strip())
        elif isinstance(raw_extra_args, (list, tuple)) and raw_extra_args:
            import shlex

            self.predict_extra_args_edit.setText(
                shlex.join(str(tok) for tok in raw_extra_args)
            )
        else:
            self.predict_extra_args_edit.setText("")
        self.predict_save_csv_check.setChecked(bool(config.get("save_csv", True)))
        self.predict_save_video_check.setChecked(bool(config.get("save_video", False)))
        self.predict_no_tracking_check.setChecked(
            not bool(config.get("enable_tracking", True))
        )
        self.select_tab("predict")

    # ------------------------------------------------------------------ #
    # Live Monitor Helpers
    # ------------------------------------------------------------------ #

    def _reset_monitor(
        self,
        *,
        kind: str,
        model: str,
        session_name: str = "",
        total_steps: Optional[int] = None,
    ) -> None:
        self._monitor_parser.reset(
            kind=kind,
            model=model,
            session_name=session_name,
        )
        if total_steps:
            self._monitor_parser.state.total_steps = int(total_steps)
        self._monitor_started_at = time.monotonic()
        self._monitor_output_dir = None
        self._monitor_plot_paths = []
        self.monitor_plot_combo.clear()
        self.monitor_plot_preview.setPixmap(QtGui.QPixmap())
        self.monitor_plot_preview.setText(
            self.tr("Training plots will appear here once downloaded.")
        )
        self.monitor_open_colab_btn.setEnabled(False)
        self.monitor_open_output_btn.setEnabled(False)
        self.monitor_open_dashboard_btn.setEnabled(False)
        self.monitor_chart.clear()
        self._elapsed_timer.start()
        self._render_monitor_state()

    def _tick_elapsed_timer(self) -> None:
        if self._monitor_started_at is not None:
            self.monitor_elapsed_label.setText(
                _format_duration(time.monotonic() - self._monitor_started_at)
            )

    def _render_monitor_state(self) -> None:
        st = self._monitor_parser.state
        self.monitor_stage_label.setText(st.stage.upper())
        self.monitor_gpu_label.setText(st.gpu_name or "—")
        self.monitor_session_label.setText(st.session_name or "—")
        self.monitor_job_label.setText(
            f"{st.job_id} ({st.model})" if st.job_id else (st.model or "—")
        )
        self.monitor_open_colab_btn.setEnabled(bool(st.colab_url))

        if st.total_steps and st.total_steps > 0:
            pct = max(0, min(100, int(round((st.current_step / st.total_steps) * 100))))
            self.monitor_epoch_bar.setValue(pct)
            self.monitor_epoch_bar.setFormat(
                f"{st.step_unit.title()} {st.current_step} / {st.total_steps} ({pct}%)"
            )
            self._kpi_values["step"].setText(f"{st.current_step}/{st.total_steps}")
        elif st.current_step > 0:
            self.monitor_epoch_bar.setValue(100 if st.stage == "completed" else 50)
            self.monitor_epoch_bar.setFormat(
                f"{st.step_unit.title()} {st.current_step}"
            )
            self._kpi_values["step"].setText(str(st.current_step))
        else:
            self.monitor_epoch_bar.setValue(100 if st.stage == "completed" else 0)
            self.monitor_epoch_bar.setFormat(
                self.tr("Completed")
                if st.stage == "completed"
                else self.tr("Waiting for training/inference…")
            )
            self._kpi_values["step"].setText("—")

        latest = st.latest_metrics
        self._kpi_values["train_loss"].setText(
            f"{latest.train_loss:.4f}"
            if latest and latest.train_loss is not None
            else "—"
        )
        self._kpi_values["map50"].setText(
            f"{latest.map50:.4f}" if latest and latest.map50 is not None else "—"
        )
        self._kpi_values["mask_map50"].setText(
            f"{latest.mask_map50:.4f}"
            if latest and latest.mask_map50 is not None
            else "—"
        )
        self._kpi_values["gpu_mem"].setText(
            (latest.gpu_mem if latest and latest.gpu_mem else st.gpu_mem_used) or "—"
        )
        self._kpi_values["artifacts"].setText(
            str(st.artifact_count) if st.artifact_count else "—"
        )
        self.monitor_chart.set_points(st.history)

    def _populate_monitor_outputs(self, output_dir: Optional[str]) -> None:
        if not output_dir:
            return
        root = Path(output_dir)
        if not root.is_dir():
            return
        self._monitor_output_dir = root
        self.monitor_open_output_btn.setEnabled(True)
        self.monitor_open_dashboard_btn.setEnabled(True)

        # Replay full results.csv / training_log.csv / metrics.csv into live chart if available
        replayed = False
        for csv_name in ("results.csv", "training_log.csv", "metrics.csv"):
            for csv_cand in sorted(root.rglob(csv_name)):
                pts = load_metrics_from_results_csv(csv_cand)
                if pts:
                    self._monitor_parser.state.history = pts
                    self._monitor_parser.state.latest_metrics = pts[-1]
                    self._monitor_parser.state.current_step = pts[-1].step
                    self._monitor_parser.state.total_steps = pts[-1].total_steps
                    self._render_monitor_state()
                    replayed = True
                    break
            if replayed:
                break

        imgs = collect_monitor_plot_paths(root)
        self._monitor_plot_paths = imgs
        self.monitor_plot_combo.blockSignals(True)
        self.monitor_plot_combo.clear()
        for p in imgs:
            self.monitor_plot_combo.addItem(p.relative_to(root).as_posix(), str(p))
        self.monitor_plot_combo.blockSignals(False)
        if imgs:
            self._on_monitor_plot_selected(0)

    def _on_monitor_plot_selected(self, index: int) -> None:
        if index < 0 or index >= len(self._monitor_plot_paths):
            return
        img_path = self._monitor_plot_paths[index]
        pix = QtGui.QPixmap(str(img_path))
        if pix.isNull():
            self.monitor_plot_preview.setText(f"Unable to load image: {img_path.name}")
            return
        target_w = max(480, self.monitor_plot_preview.width() - 12)
        target_h = max(170, self.monitor_plot_preview.height() - 8)
        scaled = pix.scaled(
            target_w,
            target_h,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self.monitor_plot_preview.setPixmap(scaled)

    def _on_monitor_open_colab(self) -> None:
        url = self._monitor_parser.state.colab_url
        if url:
            webbrowser.open(url)

    def _on_monitor_open_output(self) -> None:
        if self._monitor_output_dir and self._monitor_output_dir.exists():
            self._open_local_folder(self._monitor_output_dir)

    def _on_monitor_open_training_dashboard(self) -> None:
        if self._monitor_output_dir and self._monitor_output_dir.exists():
            self.openTrainingDashboardRequested.emit(str(self._monitor_output_dir))

    def inspect_job_in_monitor(self, rec: ColabJobRecord) -> None:
        """Load a recorded Colab job's metrics, plots, and links into the Live Monitor tab."""
        self._elapsed_timer.stop()
        self._monitor_started_at = None
        self._monitor_parser.reset(
            job_id=rec.job_id,
            kind=rec.kind,
            model=rec.model,
            session_name=rec.session_name,
        )
        st = self._monitor_parser.state
        st.stage = rec.status or "completed"
        st.colab_url = rec.colab_url
        summary = dict(rec.result_summary or {})
        gpu_name = str(summary.get("gpu_name") or rec.accelerator or "").strip()
        if gpu_name:
            st.gpu_name = gpu_name
        gpu_mem = str(summary.get("gpu_mem") or "").strip()
        if not gpu_mem and summary.get("gpu_vram_gb"):
            gpu_mem = f"{summary['gpu_vram_gb']} GB"
        if gpu_mem:
            st.gpu_mem_used = gpu_mem
        st.artifact_count = int(
            summary.get("artifact_count") or len(rec.downloaded_files)
        )
        elapsed = summary.get("elapsed_seconds")
        if elapsed is not None:
            self.monitor_elapsed_label.setText(_format_duration(float(elapsed)))
        else:
            self.monitor_elapsed_label.setText("—")
        summary_lines = summary.get("summary_lines")
        if isinstance(summary_lines, list) and summary_lines:
            self._monitor_raw_lines = [str(line) for line in summary_lines]
            self.log_view.setPlainText("\n".join(self._monitor_raw_lines))
        self._render_monitor_state()
        self._populate_monitor_outputs(rec.local_output_dir)
        self.select_tab("monitor")

    def _clear_monitor_log(self) -> None:
        self._monitor_raw_lines.clear()
        if hasattr(self, "_pending_log_lines"):
            self._pending_log_lines.clear()
        self.log_view.clear()

    def _apply_log_filter(self, query: str) -> None:
        if hasattr(self, "_flush_pending_logs"):
            self._flush_pending_logs()
        needle = str(query or "").strip().lower()
        if not needle:
            self.log_view.setPlainText("\n".join(self._monitor_raw_lines))
        else:
            matched = [
                line for line in self._monitor_raw_lines if needle in line.lower()
            ]
            self.log_view.setPlainText("\n".join(matched))
        if self.log_autoscroll_check.isChecked():
            sb = self.log_view.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())

    def _on_save_log_clicked(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Save Colab Log"),
            "colab_run.log",
            "Log Files (*.log *.txt);;All Files (*)",
        )
        if path:
            Path(path).write_text(
                "\n".join(self._monitor_raw_lines) + "\n", encoding="utf-8"
            )
            self._append_log(f"Saved log to {path}")


__all__ = ["ColabStudioTabsMixin"]
