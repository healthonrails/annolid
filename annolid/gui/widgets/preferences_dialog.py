"""Unified application Preferences dialog for Annolid."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.managers.settings_manager import (
    SettingsManager,
    coerce_setting_bool,
)
from annolid.gui.theme import THEME_CHOICES, normalize_theme_name
from annolid.gui.widgets.settings_profile_flow import SettingsProfileManagerWidget
from annolid.gui.widgets.settings_ui_shared import (
    apply_status_label_tone,
    create_scrollable_vbox_tab,
    fit_dialog_geometry,
    make_hint_label,
    make_section_group,
)

logger = logging.getLogger(__name__)


class PreferencesDialog(QtWidgets.QDialog):
    """Centralized Preferences window for appearance, session, display, tools, profiles, and backup."""

    _SECTION_ORDER: tuple[tuple[str, str], ...] = (
        ("general", "General & Session"),
        ("display", "Annotation & Display"),
        ("tools", "Workflows & Tools"),
        ("profiles", "Settings Profiles"),
        ("backup", "Backup & Reset"),
    )

    def __init__(
        self,
        window: Any,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        initial_section: str = "general",
    ) -> None:
        super().__init__(
            parent
            if parent is not None
            else (window if isinstance(window, QtWidgets.QWidget) else None)
        )
        self._window = window
        self.setWindowTitle(self.tr("Preferences"))

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        self.nav_list = QtWidgets.QListWidget(self)
        self.nav_list.setFixedWidth(185)
        self.nav_list.setSpacing(2)
        self._section_keys: list[str] = []
        for key, label in self._SECTION_ORDER:
            self._section_keys.append(key)
            item = QtWidgets.QListWidgetItem(self.tr(label))
            item.setData(QtCore.Qt.UserRole, key)
            self.nav_list.addItem(item)
        body.addWidget(self.nav_list, 0)

        self.pages = QtWidgets.QStackedWidget(self)
        self._tool_summary_labels: dict[str, QtWidgets.QLabel] = {}
        self.pages.addWidget(self._build_general_page())
        self.pages.addWidget(self._build_display_page())
        self.pages.addWidget(self._build_tools_page())
        self.pages.addWidget(self._build_profiles_page())
        self.pages.addWidget(self._build_backup_page())
        body.addWidget(self.pages, 1)
        root.addLayout(body, 1)

        self.nav_list.currentRowChanged.connect(self._on_section_changed)

        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Apply
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        apply_btn = self.button_box.button(QtWidgets.QDialogButtonBox.Apply)
        if apply_btn is not None:
            apply_btn.clicked.connect(self.apply_changes)
        self.button_box.accepted.connect(self._on_accept)
        self.button_box.rejected.connect(self.reject)
        root.addWidget(self.button_box)

        self._load_from_window()
        self.select_section(initial_section)
        fit_dialog_geometry(
            self,
            default_size=(820, 580),
            min_size=(660, 480),
            max_size=(980, 740),
            width_ratio=0.58,
            height_ratio=0.74,
        )

    # ------------------------------------------------------------------ #
    # Navigation helpers
    # ------------------------------------------------------------------ #
    def select_section(self, section_key: str) -> None:
        key = str(section_key or "general").strip().lower()
        try:
            idx = self._section_keys.index(key)
        except ValueError:
            idx = 0
        self.nav_list.setCurrentRow(idx)

    def _on_section_changed(self, row: int) -> None:
        if 0 <= row < self.pages.count():
            self.pages.setCurrentIndex(row)
            key = self._section_keys[row]
            if key == "tools":
                self.refresh_tool_summaries()
            elif key == "profiles" and hasattr(self, "profile_manager_widget"):
                self.profile_manager_widget.refresh()

    # ------------------------------------------------------------------ #
    # Page builders
    # ------------------------------------------------------------------ #
    def _build_general_page(self) -> QtWidgets.QWidget:
        scroll, content, layout = create_scrollable_vbox_tab(
            parent=self, margins=(4, 4, 4, 4)
        )
        layout.addWidget(
            make_hint_label(
                self.tr(
                    "Configure application appearance, auto-saving, session restoration, and workspace docks."
                ),
                content,
                font_size_px=12,
            )
        )

        # Appearance
        appearance_group, appearance_form = make_section_group(
            self.tr("Appearance"), content
        )
        self.theme_combo = QtWidgets.QComboBox(appearance_group)
        for theme_key, theme_label in THEME_CHOICES:
            self.theme_combo.addItem(self.tr(theme_label), theme_key)
        appearance_form.addRow(self.tr("Application theme:"), self.theme_combo)
        appearance_form.addRow(
            "",
            make_hint_label(
                self.tr(
                    "System restores the native OS style; Light, Dark, and Modern apply Fusion stylesheets."
                ),
                appearance_group,
            ),
        )
        layout.addWidget(appearance_group)

        # Session & Saving
        session_group, session_form = make_section_group(
            self.tr("Session && Saving"), content
        )
        self.auto_save_checkbox = QtWidgets.QCheckBox(
            self.tr("Auto-save annotations when switching frames or files"),
            session_group,
        )
        self.restore_last_file_checkbox = QtWidgets.QCheckBox(
            self.tr("Restore last worked file when reopening its folder"),
            session_group,
        )
        session_form.addRow(self.auto_save_checkbox)
        session_form.addRow(self.restore_last_file_checkbox)
        layout.addWidget(session_group)

        # Workspace & Agent
        workspace_group, workspace_form = make_section_group(
            self.tr("Workspace && Agent"), content
        )
        self.agent_mode_checkbox = QtWidgets.QCheckBox(
            self.tr("Enable Agent Mode (behavior & AI workflow docks)"),
            workspace_group,
        )
        self.bot_autostart_checkbox = QtWidgets.QCheckBox(
            self.tr("Auto-start Annolid Bot background services on launch"),
            workspace_group,
        )
        self.timeline_dock_checkbox = QtWidgets.QCheckBox(
            self.tr("Show Timeline dock automatically when a video is open"),
            workspace_group,
        )
        self.embedding_search_checkbox = QtWidgets.QCheckBox(
            self.tr("Show Frame Search (Embedding) dock"),
            workspace_group,
        )
        self.agent_mode_checkbox.toggled.connect(self._update_dependent_checkboxes)
        workspace_form.addRow(self.agent_mode_checkbox)
        workspace_form.addRow(self.bot_autostart_checkbox)
        workspace_form.addRow(self.timeline_dock_checkbox)
        workspace_form.addRow(self.embedding_search_checkbox)
        layout.addWidget(workspace_group)

        layout.addStretch(1)
        return scroll

    def _build_display_page(self) -> QtWidgets.QWidget:
        scroll, content, layout = create_scrollable_vbox_tab(
            parent=self, margins=(4, 4, 4, 4)
        )
        layout.addWidget(
            make_hint_label(
                self.tr(
                    "Control pose overlays, zone rendering, and large-TIFF pyramid cache budgets."
                ),
                content,
                font_size_px=12,
            )
        )

        # Pose & Keypoints
        pose_group, pose_form = make_section_group(
            self.tr("Pose && Keypoints"), content
        )
        self.pose_edges_checkbox = QtWidgets.QCheckBox(
            self.tr("Show pose skeleton edges on canvas"), pose_group
        )
        self.pose_bbox_display_checkbox = QtWidgets.QCheckBox(
            self.tr("Show pose bounding boxes on canvas"), pose_group
        )
        self.pose_bbox_save_checkbox = QtWidgets.QCheckBox(
            self.tr("Save pose bounding boxes for YOLO pose inference"), pose_group
        )
        pose_form.addRow(self.pose_edges_checkbox)
        pose_form.addRow(self.pose_bbox_display_checkbox)
        pose_form.addRow(self.pose_bbox_save_checkbox)
        layout.addWidget(pose_group)

        # Zones
        zones_group, zones_form = make_section_group(
            self.tr("Zones && Overlays"), content
        )
        self.zones_all_frames_checkbox = QtWidgets.QCheckBox(
            self.tr("Display zones across all video frames"), zones_group
        )
        zones_form.addRow(self.zones_all_frames_checkbox)
        layout.addWidget(zones_group)

        # Large Image Cache
        cache_group, cache_form = make_section_group(
            self.tr("Large TIFF Pyramid Cache"), content
        )
        self.cache_max_entries_spin = QtWidgets.QSpinBox(cache_group)
        self.cache_max_entries_spin.setRange(1, 1000)
        self.cache_max_entries_spin.setSuffix(self.tr(" files"))
        cache_form.addRow(
            self.tr("Maximum cached TIFF files:"), self.cache_max_entries_spin
        )

        self.cache_max_size_gb_spin = QtWidgets.QSpinBox(cache_group)
        self.cache_max_size_gb_spin.setRange(1, 500)
        self.cache_max_size_gb_spin.setSuffix(" GB")
        cache_form.addRow(
            self.tr("Maximum total cache size:"), self.cache_max_size_gb_spin
        )
        layout.addWidget(cache_group)

        layout.addStretch(1)
        return scroll

    def _add_tool_launcher_row(
        self,
        form: QtWidgets.QFormLayout,
        parent: QtWidgets.QWidget,
        *,
        key: str,
        title: str,
        button_label: str,
        callback: Callable[[], None],
    ) -> None:
        row = QtWidgets.QWidget(parent)
        hbox = QtWidgets.QHBoxLayout(row)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(8)
        summary = make_hint_label("", row, font_size_px=11)
        btn = QtWidgets.QPushButton(button_label, row)
        btn.clicked.connect(lambda _checked=False: self._launch_subdialog(callback))
        hbox.addWidget(summary, 1)
        hbox.addWidget(btn, 0)
        self._tool_summary_labels[key] = summary
        form.addRow(title, row)

    def _build_tools_page(self) -> QtWidgets.QWidget:
        scroll, content, layout = create_scrollable_vbox_tab(
            parent=self, margins=(4, 4, 4, 4)
        )
        layout.addWidget(
            make_hint_label(
                self.tr(
                    "Launch specialized workflow configuration dialogs and view their active settings at a glance."
                ),
                content,
                font_size_px=12,
            )
        )

        ai_group, ai_form = make_section_group(self.tr("AI, Agents && Voice"), content)
        self._add_tool_launcher_row(
            ai_form,
            ai_group,
            key="llm",
            title=self.tr("AI Models & Agent Runtime:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("open_ai_model_settings"),
        )
        self._add_tool_launcher_row(
            ai_form,
            ai_group,
            key="tts",
            title=self.tr("Voice & Narration (TTS):"),
            button_label=self.tr("Open Studio…"),
            callback=lambda: self._call_window("open_voice_studio"),
        )
        self._add_tool_launcher_row(
            ai_form,
            ai_group,
            key="runtime",
            title=self.tr("Runtime & Optional Packages:"),
            button_label=self.tr("Manage…"),
            callback=lambda: self._call_window("open_runtime_manager_dialog"),
        )
        layout.addWidget(ai_group)

        vision_group, vision_form = make_section_group(
            self.tr("Segmentation, Tracking && Vision"), content
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="advanced",
            title=self.tr("Advanced Parameters (Cutie/DINO/SAM3):"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("set_advanced_params"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="optical_flow",
            title=self.tr("Optical Flow:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("configure_optical_flow_settings"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="depth",
            title=self.tr("Video Depth Anything:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("configure_video_depth_settings"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="sam3d",
            title=self.tr("SAM 3D Objects:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("configure_sam3d_settings"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="dino_views",
            title=self.tr("Patch Similarity:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("_open_patch_similarity_settings"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="pca_map",
            title=self.tr("PCA Feature Map:"),
            button_label=self.tr("Configure…"),
            callback=lambda: self._call_window("_open_pca_map_settings"),
        )
        self._add_tool_launcher_row(
            vision_form,
            vision_group,
            key="recording",
            title=self.tr("Viewport Recording:"),
            button_label=self.tr("Configure…"),
            callback=self._open_recording_settings,
        )
        layout.addWidget(vision_group)
        layout.addStretch(1)
        return scroll

    def _build_profiles_page(self) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)
        layout.addWidget(
            make_hint_label(
                self.tr(
                    "Save, inspect, apply, or delete reusable workflow settings profiles stored in workspace memory."
                ),
                container,
                font_size_px=12,
            )
        )
        self.profile_manager_widget = SettingsProfileManagerWidget(
            self._window, container
        )
        self.profile_manager_widget.profileApplied.connect(
            lambda _wf, _name: self.refresh_tool_summaries()
        )
        layout.addWidget(self.profile_manager_widget, 1)
        return container

    def _build_backup_page(self) -> QtWidgets.QWidget:
        scroll, content, layout = create_scrollable_vbox_tab(
            parent=self, margins=(4, 4, 4, 4)
        )
        layout.addWidget(
            make_hint_label(
                self.tr(
                    "Export or import desktop QSettings preferences as JSON, clear recent history, or reset to factory defaults."
                ),
                content,
                font_size_px=12,
            )
        )

        io_group, io_form = make_section_group(
            self.tr("Export && Import Settings"), content
        )
        io_buttons = QtWidgets.QWidget(io_group)
        io_row = QtWidgets.QHBoxLayout(io_buttons)
        io_row.setContentsMargins(0, 0, 0, 0)
        io_row.setSpacing(8)
        self.export_settings_button = QtWidgets.QPushButton(
            self.tr("Export Settings…"), io_buttons
        )
        self.export_settings_button.clicked.connect(self._export_settings)
        self.import_settings_button = QtWidgets.QPushButton(
            self.tr("Import Settings…"), io_buttons
        )
        self.import_settings_button.clicked.connect(self._import_settings)
        io_row.addWidget(self.export_settings_button)
        io_row.addWidget(self.import_settings_button)
        io_row.addStretch(1)
        io_form.addRow(self.tr("JSON snapshot:"), io_buttons)
        io_form.addRow(
            "",
            make_hint_label(
                self.tr(
                    "Exports window preferences, display toggles, and workflow defaults (excludes LLM API keys in ~/.annolid/.env)."
                ),
                io_group,
            ),
        )
        layout.addWidget(io_group)

        maint_group, maint_form = make_section_group(
            self.tr("Maintenance && Reset"), content
        )
        maint_buttons = QtWidgets.QWidget(maint_group)
        maint_row = QtWidgets.QHBoxLayout(maint_buttons)
        maint_row.setContentsMargins(0, 0, 0, 0)
        maint_row.setSpacing(8)
        self.clear_recent_button = QtWidgets.QPushButton(
            self.tr("Clear Recent History"), maint_buttons
        )
        self.clear_recent_button.clicked.connect(self._clear_recent_history)
        self.reset_defaults_button = QtWidgets.QPushButton(
            self.tr("Reset All Settings to Defaults…"), maint_buttons
        )
        self.reset_defaults_button.clicked.connect(self._reset_settings_to_defaults)
        maint_row.addWidget(self.clear_recent_button)
        maint_row.addWidget(self.reset_defaults_button)
        maint_row.addStretch(1)
        maint_form.addRow(self.tr("Actions:"), maint_buttons)
        layout.addWidget(maint_group)

        self.backup_status_label = make_hint_label("", content)
        layout.addWidget(self.backup_status_label)
        layout.addStretch(1)
        return scroll

    # ------------------------------------------------------------------ #
    # Data load & apply
    # ------------------------------------------------------------------ #
    def _settings_manager(self) -> Optional[SettingsManager]:
        mgr = getattr(self._window, "settings_manager", None)
        if isinstance(mgr, SettingsManager):
            return mgr
        raw_settings = getattr(self._window, "settings", None)
        if isinstance(raw_settings, QtCore.QSettings):
            cached = getattr(self, "_fallback_settings_manager", None)
            if (
                isinstance(cached, SettingsManager)
                and cached.qt_settings is raw_settings
            ):
                return cached
            self._fallback_settings_manager = SettingsManager(qt_settings=raw_settings)
            return self._fallback_settings_manager
        return None

    def _read_setting(self, key: str, default: Any, value_type: Optional[type] = None):
        mgr = self._settings_manager()
        if mgr is not None:
            return mgr.get_setting(key, default, value_type)
        settings = getattr(self._window, "settings", None)
        if settings is None or not hasattr(settings, "value"):
            return default
        try:
            if value_type is bool:
                return coerce_setting_bool(settings.value(key, default), bool(default))
            if value_type is not None:
                return settings.value(key, default, type=value_type)
            return settings.value(key, default)
        except Exception:
            return default

    def _write_setting(self, key: str, value: Any) -> None:
        mgr = self._settings_manager()
        if mgr is not None:
            mgr.set_setting(key, value, sync=False)
            return
        settings = getattr(self._window, "settings", None)
        if settings is not None and hasattr(settings, "setValue"):
            try:
                settings.setValue(key, value)
            except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed writing preference setting %s",
                    key,
                    exc_info=True,
                )

    def _load_from_window(self) -> None:
        theme = normalize_theme_name(self._read_setting("ui/theme", "", str))
        theme_idx = self.theme_combo.findData(theme)
        self.theme_combo.setCurrentIndex(theme_idx if theme_idx >= 0 else 0)

        auto_save = bool(
            (getattr(self._window, "_config", None) or {}).get(
                "auto_save", self._read_setting("app/auto_save", False, bool)
            )
        )
        self.auto_save_checkbox.setChecked(auto_save)
        self.restore_last_file_checkbox.setChecked(
            bool(self._read_setting("session/restore_last_worked_file", True, bool))
        )

        self.agent_mode_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_agent_mode_enabled",
                    self._read_setting("ui/agent_mode", True, bool),
                )
            )
        )
        self.bot_autostart_checkbox.setChecked(
            bool(self._read_setting("ui/bot_autostart", True, bool))
        )
        self.timeline_dock_checkbox.setChecked(
            bool(self._read_setting("timeline/show_dock", False, bool))
        )
        self.embedding_search_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_show_embedding_search",
                    self._read_setting("ui/show_embedding_search", False, bool),
                )
            )
        )

        self.pose_edges_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_show_pose_edges",
                    self._read_setting("pose/show_edges", True, bool),
                )
            )
        )
        self.pose_bbox_display_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_show_pose_bboxes",
                    self._read_setting("pose/show_bbox", True, bool),
                )
            )
        )
        self.pose_bbox_save_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_save_pose_bbox",
                    self._read_setting("pose/save_bbox", True, bool),
                )
            )
        )
        self.zones_all_frames_checkbox.setChecked(
            bool(
                getattr(
                    self._window,
                    "_display_zones_on_all_frames",
                    self._read_setting("zones/display_on_all_frames", True, bool),
                )
            )
        )

        cache_policy_fn = getattr(self._window, "largeImageCachePolicy", None)
        if callable(cache_policy_fn):
            policy = cache_policy_fn()
            max_entries = int(policy.get("max_entries", 24))
            max_size_gb = int(policy.get("max_size_gb", 8))
        else:
            max_entries = int(
                self._read_setting("large_image_cache/max_entries", 24, int) or 24
            )
            max_size_gb = int(
                self._read_setting("large_image_cache/max_size_gb", 8, int) or 8
            )
        self.cache_max_entries_spin.setValue(max(1, max_entries))
        self.cache_max_size_gb_spin.setValue(max(1, max_size_gb))

        self._update_dependent_checkboxes()
        self.refresh_tool_summaries()

    def _update_dependent_checkboxes(self, *_args) -> None:
        agent_on = self.agent_mode_checkbox.isChecked()
        self.bot_autostart_checkbox.setEnabled(agent_on)
        self.embedding_search_checkbox.setEnabled(agent_on)

    def apply_changes(self) -> None:
        """Persist General & Display preferences and synchronize live window state."""
        w = self._window

        # Theme
        selected_theme = str(self.theme_combo.currentData() or "")
        apply_ui_theme = getattr(w, "apply_ui_theme", None)
        if callable(apply_ui_theme):
            apply_ui_theme(selected_theme, persist=True)
        else:
            self._write_setting("ui/theme", selected_theme)

        # Auto-save
        want_auto_save = self.auto_save_checkbox.isChecked()
        self._write_setting("app/auto_save", want_auto_save)
        cfg = getattr(w, "_config", None)
        if isinstance(cfg, dict):
            cfg["auto_save"] = want_auto_save
        actions_obj = getattr(w, "actions", None)
        save_auto_act = getattr(actions_obj, "saveAuto", None)
        if isinstance(save_auto_act, QtWidgets.QAction):
            with QtCore.QSignalBlocker(save_auto_act):
                save_auto_act.setChecked(want_auto_save)
        on_auto_save = getattr(w, "_on_auto_save_toggled", None)
        if callable(on_auto_save):
            try:
                on_auto_save(want_auto_save)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed notifying window of auto-save toggle",
                    exc_info=True,
                )

        # Session & Bot autostart
        self._write_setting(
            "session/restore_last_worked_file",
            self.restore_last_file_checkbox.isChecked(),
        )
        self._write_setting(
            "ui/bot_autostart",
            self.bot_autostart_checkbox.isChecked(),
        )

        # Agent mode & embedding search
        want_agent = self.agent_mode_checkbox.isChecked()
        if callable(getattr(w, "toggle_agent_mode", None)):
            w.toggle_agent_mode(want_agent)
        else:
            self._write_setting("ui/agent_mode", want_agent)
        self._sync_menu_action("toggle_agent_mode", want_agent)

        want_embed = self.embedding_search_checkbox.isChecked()
        if callable(getattr(w, "toggle_embedding_search", None)):
            w.toggle_embedding_search(want_embed)
        else:
            self._write_setting("ui/show_embedding_search", want_embed)
        self._sync_menu_action("toggle_embedding_search", want_embed)

        # Timeline dock preference
        want_timeline = self.timeline_dock_checkbox.isChecked()
        if callable(getattr(w, "_on_toggle_timeline_requested", None)):
            w._on_toggle_timeline_requested(want_timeline)
        else:
            self._write_setting("timeline/show_dock", want_timeline)

        # Pose display & save
        want_edges = self.pose_edges_checkbox.isChecked()
        if callable(getattr(w, "toggle_pose_edges_display", None)):
            w.toggle_pose_edges_display(want_edges)
        else:
            self._write_setting("pose/show_edges", want_edges)
        self._sync_menu_action("toggle_pose_edges", want_edges)

        want_bbox_disp = self.pose_bbox_display_checkbox.isChecked()
        if callable(getattr(w, "toggle_pose_bbox_display", None)):
            w.toggle_pose_bbox_display(want_bbox_disp)
        else:
            self._write_setting("pose/show_bbox", want_bbox_disp)
        self._sync_menu_action("toggle_pose_bbox_display", want_bbox_disp)

        want_bbox_save = self.pose_bbox_save_checkbox.isChecked()
        if callable(getattr(w, "toggle_pose_bbox_saving", None)):
            w.toggle_pose_bbox_saving(want_bbox_save)
        else:
            self._write_setting("pose/save_bbox", want_bbox_save)
        self._sync_menu_action("toggle_pose_bbox_save", want_bbox_save)

        # Zones on all frames
        want_zones = self.zones_all_frames_checkbox.isChecked()
        self._write_setting("zones/display_on_all_frames", want_zones)
        setattr(w, "_display_zones_on_all_frames", want_zones)
        zones_act = getattr(actions_obj, "displayZonesAllFrames", None)
        if isinstance(zones_act, QtWidgets.QAction):
            with QtCore.QSignalBlocker(zones_act):
                zones_act.setChecked(want_zones)

        # Large image cache policy
        set_cache = getattr(w, "setLargeImageCachePolicy", None)
        if callable(set_cache):
            set_cache(
                max_entries=int(self.cache_max_entries_spin.value()),
                max_size_gb=int(self.cache_max_size_gb_spin.value()),
            )
        else:
            self._write_setting(
                "large_image_cache/max_entries",
                int(self.cache_max_entries_spin.value()),
            )
            self._write_setting(
                "large_image_cache/max_size_gb",
                int(self.cache_max_size_gb_spin.value()),
            )

        settings = getattr(w, "settings", None)
        if settings is not None and callable(getattr(settings, "sync", None)):
            try:
                settings.sync()
            except (RuntimeError, OSError, AttributeError):
                logger.debug(
                    "Failed syncing application settings after applying preferences",
                    exc_info=True,
                )

    def _sync_menu_action(self, action_key: str, checked: bool) -> None:
        menu_ctrl = getattr(self._window, "menu_controller", None)
        actions_map = getattr(menu_ctrl, "_actions", None)
        if isinstance(actions_map, dict):
            act = actions_map.get(action_key)
            if isinstance(act, QtWidgets.QAction) and act.isCheckable():
                with QtCore.QSignalBlocker(act):
                    act.setChecked(bool(checked))

    def _on_accept(self) -> None:
        self.apply_changes()
        self.accept()

    # ------------------------------------------------------------------ #
    # Tool summaries & launchers
    # ------------------------------------------------------------------ #
    def _call_window(self, method_name: str) -> None:
        fn = getattr(self._window, method_name, None)
        if callable(fn):
            fn()

    def _open_recording_settings(self) -> None:
        rec = getattr(self._window, "recording_widget", None)
        open_fn = getattr(rec, "open_settings_dialog", None)
        if callable(open_fn):
            open_fn()

    def _launch_subdialog(self, callback: Callable[[], None]) -> None:
        try:
            callback()
        finally:
            self.refresh_tool_summaries()

    def refresh_tool_summaries(self) -> None:
        """Update concise live summary labels for each specialized settings tool."""
        w = self._window

        # LLM
        llm_summary = "Not loaded"
        try:
            from annolid.utils.llm_settings import load_llm_settings, provider_label

            llm_cfg = load_llm_settings()
            prov = str(llm_cfg.get("provider") or "ollama")
            label = provider_label(llm_cfg, prov)
            model = str(
                (llm_cfg.get("last_models") or {}).get(prov)
                or ((llm_cfg.get(prov) or {}).get("preferred_models") or [""])[0]
                or ""
            ).strip()
            llm_summary = f"{label} · {model}" if model else label
        except Exception:
            llm_summary = "Configure providers, API keys, agent timeouts & updates"
        self._set_tool_summary("llm", llm_summary)

        # TTS
        tts_summary = "Configure voice engine & profiles"
        try:
            from annolid.utils.tts_settings import (
                describe_tts_settings,
                load_tts_settings,
            )

            tts_summary = describe_tts_settings(load_tts_settings())
        except (
            ImportError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
        ):
            logger.debug(
                "Failed loading TTS settings summary for preferences dialog",
                exc_info=True,
            )
        self._set_tool_summary("tts", tts_summary)

        self._set_tool_summary(
            "runtime", "Manage isolated optional ML packages & runtime"
        )

        # Advanced Parameters
        eps = float(getattr(w, "epsilon_for_polygon", 2.0))
        cpu_tag = "CPU only" if getattr(w, "use_cpu_only", False) else "Auto GPU/CPU"
        cutie = getattr(w, "cutie_weights_override", None) or "toolbar default"
        self._set_tool_summary(
            "advanced", f"ε={eps:.1f} · {cpu_tag} · Cutie: {Path(str(cutie)).name}"
        )

        # Optical Flow
        of_mgr = getattr(w, "optical_flow_manager", None)
        of_backend = getattr(of_mgr, "optical_flow_backend", "farneback")
        of_viz = getattr(
            of_mgr,
            "flow_visualization",
            getattr(of_mgr, "optical_flow_viz", "hsv"),
        )
        self._set_tool_summary("optical_flow", f"{of_backend} · overlay: {of_viz}")

        # Depth
        depth_mgr = getattr(w, "depth_manager", None)
        if depth_mgr is not None and callable(
            getattr(depth_mgr, "resolved_depth_config", None)
        ):
            dcfg = depth_mgr.resolved_depth_config()
        else:
            dcfg = (getattr(w, "_config", None) or {}).get("video_depth_anything", {})
        depth_device = str(dcfg.get("device") or "auto")
        self._set_tool_summary(
            "depth",
            f"encoder: {dcfg.get('encoder', 'vits')} · input: {dcfg.get('input_size', 518)}px · device: {depth_device}",
        )

        # SAM 3D
        sam3d_mgr = getattr(w, "sam3d_manager", None)
        if sam3d_mgr is not None and callable(
            getattr(sam3d_mgr, "resolved_sam3d_config", None)
        ):
            scfg = sam3d_mgr.resolved_sam3d_config()
        else:
            scfg = (getattr(w, "_config", None) or {}).get("sam3d", {})
        self._set_tool_summary(
            "sam3d",
            f"repo: {scfg.get('repo_path') or 'sam-3d-objects'} · tag: {scfg.get('checkpoint_tag') or 'hf'}",
        )

        # DINO Patch & PCA
        ps_model = str(getattr(w, "patch_similarity_model", "") or "default")
        ps_alpha = float(getattr(w, "patch_similarity_alpha", 0.55))
        self._set_tool_summary("dino_views", f"{ps_model} · opacity {ps_alpha:.2f}")

        pca_model = str(getattr(w, "pca_map_model", "") or "default")
        pca_alpha = float(getattr(w, "pca_map_alpha", 0.65))
        pca_clusters = int(getattr(w, "pca_map_clusters", 0))
        cluster_txt = f"{pca_clusters} clusters" if pca_clusters > 0 else "continuous"
        self._set_tool_summary(
            "pca_map", f"{pca_model} · opacity {pca_alpha:.2f} · {cluster_txt}"
        )

        # Recording
        rec = getattr(w, "recording_widget", None)
        rec_cfg = getattr(rec, "config", None)
        if rec_cfg is not None:
            self._set_tool_summary(
                "recording",
                f"{str(rec_cfg.codec_format).upper()} · {rec_cfg.fps:.0f} FPS · {rec_cfg.capture_source}",
            )
        else:
            self._set_tool_summary("recording", "Configure viewport recording defaults")

    def _set_tool_summary(self, key: str, text: str) -> None:
        label = self._tool_summary_labels.get(key)
        if label is not None:
            label.setText(text)

    # ------------------------------------------------------------------ #
    # Backup, Import & Reset actions
    # ------------------------------------------------------------------ #
    def _set_backup_status(self, message: str, tone: str = "muted") -> None:
        self.backup_status_label.setText(message)
        apply_status_label_tone(self.backup_status_label, tone, font_size_px=11)

    def _export_settings(self) -> bool:
        mgr = self._settings_manager()
        if mgr is None:
            self._set_backup_status("SettingsManager unavailable.", "warning")
            return False
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Export Application Settings"),
            str(Path.home() / "annolid_settings.json"),
            self.tr("JSON Files (*.json);;All Files (*)"),
        )
        if not path:
            return False
        ok = mgr.export_settings(path)
        if ok:
            self._set_backup_status(f"Exported settings to {path}.", "success")
        else:
            self._set_backup_status(f"Failed to export settings to {path}.", "error")
        return ok

    def _import_settings(self) -> bool:
        mgr = self._settings_manager()
        if mgr is None:
            self._set_backup_status("SettingsManager unavailable.", "warning")
            return False
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Import Application Settings"),
            str(Path.home()),
            self.tr("JSON Files (*.json);;All Files (*)"),
        )
        if not path:
            return False
        ok = mgr.import_settings(path)
        if not ok:
            self._set_backup_status(f"Failed to import settings from {path}.", "error")
            return False
        sync_fn = getattr(self._window, "_sync_window_from_settings", None)
        if callable(sync_fn):
            sync_fn()
        self._load_from_window()
        self._set_backup_status(f"Imported settings from {path}.", "success")
        return True

    def _clear_recent_history(self) -> None:
        reply = QtWidgets.QMessageBox.question(
            self,
            self.tr("Clear Recent History"),
            self.tr("Clear all recent projects and recent files from history?"),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        clear_fn = getattr(self._window, "clear_recent_history", None)
        if callable(clear_fn):
            clear_fn()
        self._set_backup_status("Cleared recent projects and files.", "success")

    def _reset_settings_to_defaults(self) -> bool:
        mgr = self._settings_manager()
        if mgr is None:
            self._set_backup_status("SettingsManager unavailable.", "warning")
            return False
        reply = QtWidgets.QMessageBox.question(
            self,
            self.tr("Reset Application Settings"),
            self.tr(
                "Reset all desktop preferences to defaults? "
                "(Your annotation files and ~/.annolid/.env API keys will not be deleted.)"
            ),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return False
        mgr.reset_to_defaults()
        sync_fn = getattr(self._window, "_sync_window_from_settings", None)
        if callable(sync_fn):
            sync_fn()
        self._load_from_window()
        self._set_backup_status("Application settings reset to defaults.", "success")
        return True
