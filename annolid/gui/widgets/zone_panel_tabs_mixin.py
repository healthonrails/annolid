"""UI construction mixin for Zone Studio (ZonePanelWidget)."""

from __future__ import annotations

from qtpy import QtCore, QtWidgets

from annolid.gui.theme import is_dark_theme
from annolid.gui.widgets.zone_manager_utils import (
    ZONE_ACCESS_STATE_OPTIONS,
    ZONE_KIND_OPTIONS,
    ZONE_OCCUPANT_ROLE_OPTIONS,
    ZONE_PHASE_OPTIONS,
    available_arena_layout_presets,
    preset_definition_for_key,
)


def build_zone_panel_stylesheet(*, dark: bool = False) -> str:
    """Build a contrast-safe Light or Dark stylesheet for Zone Studio."""
    if dark:
        bg_window = "#12151B"
        bg_card = "#181D25"
        bg_input = "#0F1319"
        bg_alt = "#151B23"
        bg_button = "#202733"
        bg_button_hover = "#273040"
        bg_button_disabled = "#161A22"
        bg_tab = "#151A22"
        bg_tab_sel = "#1E2633"
        bg_header = "#1E2530"
        border = "#2A3342"
        text = "#E9EEF5"
        text_muted = "#9BA7B8"
        text_disabled = "#667080"
        accent = "#2B7FFF"
        accent_hover = "#3B8BFF"
        accent_disabled_bg = "#1E3A5F"
        accent_disabled_text = "#9BA7B8"
    else:
        bg_window = "#F5F7FA"
        bg_card = "#FFFFFF"
        bg_input = "#FFFFFF"
        bg_alt = "#F6F8FB"
        bg_button = "#F2F5F9"
        bg_button_hover = "#E7EEF6"
        bg_button_disabled = "#F8FAFC"
        bg_tab = "#EBF0F5"
        bg_tab_sel = "#FFFFFF"
        bg_header = "#F1F5F9"
        border = "#D4DEE8"
        text = "#141D26"
        text_muted = "#526071"
        text_disabled = "#94A3B8"
        accent = "#2563EB"
        accent_hover = "#1D4ED8"
        accent_disabled_bg = "#93C5FD"
        accent_disabled_text = "#F8FAFC"

    return f"""
QWidget#zonePanel {{
    background: {bg_window};
    color: {text};
}}
QWidget#zonePanel QScrollArea,
QWidget#zonePanel QScrollArea > QWidget > QWidget {{
    background: {bg_card};
    color: {text};
}}
QWidget#zonePanel QLabel {{
    background: transparent;
    color: {text};
}}
QWidget#zonePanel QCheckBox {{
    background: {bg_card};
    color: {text};
    spacing: 6px;
}}
QWidget#zonePanel QCheckBox::indicator:unchecked {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {border};
    background: {bg_input};
}}
QWidget#zonePanel QCheckBox::indicator:unchecked:hover {{
    border-color: {accent};
}}
QFrame[card="true"],
QFrame#zoneHero,
QFrame#zoneCard {{
    background: {bg_card};
    border: 1px solid {border};
    border-radius: 10px;
}}
QLabel[zoneCardTitle="true"] {{
    background: transparent;
    color: {text_muted};
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
}}
QLabel[zoneCardValue="true"] {{
    background: transparent;
    color: {text};
    font-size: 14px;
    font-weight: 700;
}}
QLabel[zoneHeroTitle="true"] {{
    background: transparent;
    color: {text};
    font-size: 17px;
    font-weight: 700;
}}
QLabel[zoneHeroSubtitle="true"],
QLabel[zoneHint="true"] {{
    background: transparent;
    color: {text_muted};
    font-size: 11px;
}}
QWidget#zonePanel QLineEdit,
QWidget#zonePanel QComboBox,
QWidget#zonePanel QSpinBox {{
    background: {bg_input};
    color: {text};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 4px 7px;
}}
QWidget#zonePanel QLineEdit:focus,
QWidget#zonePanel QComboBox:focus,
QWidget#zonePanel QSpinBox:focus {{
    border: 1px solid {accent};
}}
QWidget#zonePanel QPushButton {{
    background: {bg_button};
    color: {text};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 5px 9px;
    font-weight: 600;
}}
QWidget#zonePanel QPushButton:hover {{
    background: {bg_button_hover};
    border-color: {accent};
}}
QWidget#zonePanel QPushButton:disabled {{
    background: {bg_button_disabled};
    color: {text_disabled};
}}
QWidget#zonePanel QPushButton[primary="true"] {{
    background: {accent};
    color: #FFFFFF;
    border: none;
    font-weight: 700;
}}
QWidget#zonePanel QPushButton[primary="true"]:hover {{
    background: {accent_hover};
}}
QWidget#zonePanel QPushButton[primary="true"]:disabled {{
    background: {accent_disabled_bg};
    color: {accent_disabled_text};
}}
QWidget#zonePanel QListWidget,
QWidget#zonePanel QTableWidget {{
    border: 1px solid {border};
    border-radius: 8px;
    background: {bg_input};
    alternate-background-color: {bg_alt};
    color: {text};
    gridline-color: {border};
    padding: 2px;
}}
QWidget#zonePanel QHeaderView::section {{
    background: {bg_header};
    color: {text};
    border: none;
    border-bottom: 1px solid {border};
    border-right: 1px solid {border};
    padding: 4px 6px;
    font-weight: 600;
}}
QWidget#zonePanel QTabWidget::pane {{
    border: 1px solid {border};
    border-radius: 10px;
    background: {bg_card};
    top: -1px;
}}
QWidget#zonePanel QTabBar::tab {{
    padding: 5px 8px;
    margin-right: 2px;
    border: 1px solid {border};
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    background: {bg_tab};
    color: {text_muted};
    font-weight: 600;
}}
QWidget#zonePanel QTabBar::tab:selected {{
    background: {bg_tab_sel};
    color: {text};
}}
QWidget#zonePanel QGroupBox {{
    border: 1px solid {border};
    border-radius: 8px;
    margin-top: 10px;
    padding: 8px;
    padding-top: 12px;
    font-weight: 600;
    color: {text};
    background: {bg_card};
}}
QWidget#zonePanel QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    background: transparent;
    color: {text};
}}
"""


ZONE_PANEL_STYLESHEET = build_zone_panel_stylesheet(dark=False)


class ZonePanelTabsMixin:
    """Layout builders for Zone Studio header, Quick Start, Define, Details, and Metrics tabs."""

    def _apply_theme_stylesheet(self) -> None:
        dark = is_dark_theme(self)
        if getattr(self, "_applied_dark_theme", None) is dark:
            return
        self._applied_dark_theme = dark
        self._applying_theme_stylesheet = True
        try:
            self.setStyleSheet(build_zone_panel_stylesheet(dark=dark))
        finally:
            self._applying_theme_stylesheet = False

    def _build_ui(self) -> None:
        self._apply_theme_stylesheet()

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        root.addWidget(self._build_hero_card())
        root.addWidget(self._build_summary_strip())
        root.addWidget(self._build_quick_start_card())

        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.addTab(self._build_define_tab(), "Zones")
        self.tabs.addTab(self._build_details_tab(), "Details")
        self.tabs.addTab(self._build_policy_tab(), "Policies")
        self.tabs.addTab(self._build_metrics_tab(), "Metrics")
        root.addWidget(self.tabs, 1)

        bottom_row = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumWidth(0)
        self.close_button = QtWidgets.QPushButton("Close", self)
        self.close_button.clicked.connect(self.close)
        bottom_row.addWidget(self.status_label, 1)
        bottom_row.addWidget(self.close_button)
        root.addLayout(bottom_row)

        self._connect_default_change_signals()

    def _build_hero_card(self) -> QtWidgets.QFrame:
        hero = QtWidgets.QFrame(self)
        hero.setObjectName("zoneHero")
        hero.setProperty("card", True)
        hero_layout = QtWidgets.QVBoxLayout(hero)
        hero_layout.setContentsMargins(12, 10, 12, 10)
        hero_layout.setSpacing(4)
        title = QtWidgets.QLabel("Zone Studio")
        title.setProperty("zoneHeroTitle", True)
        subtitle = QtWidgets.QLabel(
            "Draw on the live frame, tag region semantics, define occupancy policies, and preview exported metrics."
        )
        subtitle.setWordWrap(True)
        subtitle.setProperty("zoneHeroSubtitle", True)
        hero_layout.addWidget(title)
        hero_layout.addWidget(subtitle)
        return hero

    def _build_summary_strip(self) -> QtWidgets.QFrame:
        summary_strip = QtWidgets.QFrame(self)
        summary_strip.setProperty("card", True)
        summary_layout = QtWidgets.QHBoxLayout(summary_strip)
        summary_layout.setContentsMargins(10, 6, 10, 6)
        summary_layout.setSpacing(8)
        self.zone_count_value = self._create_inline_metric(summary_layout, "Zones", "0")
        self.selected_zone_value = self._create_inline_metric(
            summary_layout, "Selected", "None", stretch=1
        )
        self.metrics_ready_value = self._create_inline_metric(
            summary_layout, "Ready", "0"
        )
        return summary_strip

    def _build_quick_start_card(self) -> QtWidgets.QFrame:
        quick_start = QtWidgets.QFrame(self)
        quick_start.setObjectName("zoneCard")
        quick_start.setProperty("card", True)
        quick_layout = QtWidgets.QVBoxLayout(quick_start)
        quick_layout.setContentsMargins(12, 8, 12, 8)
        quick_layout.setSpacing(6)

        quick_row = QtWidgets.QHBoxLayout()
        quick_row.setSpacing(6)
        quick_label = QtWidgets.QLabel("Quick Start")
        quick_label.setProperty("zoneHeroSubtitle", True)
        self.dirty_indicator_label = QtWidgets.QLabel("")
        self.dirty_indicator_label.setProperty("zoneHint", True)
        quick_row.addWidget(quick_label)
        quick_row.addStretch(1)
        quick_row.addWidget(self.dirty_indicator_label)

        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.setMinimumWidth(0)
        self.preset_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.preset_combo.setMinimumContentsLength(10)
        self.preset_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self._preset_definitions = available_arena_layout_presets()
        self._preset_available = bool(self._preset_definitions)
        if self._preset_available:
            for preset in self._preset_definitions:
                self.preset_combo.addItem(
                    str(preset.get("title") or preset.get("key") or "Preset"),
                    userData=str(preset.get("key") or "").strip(),
                )
        else:
            self.preset_combo.addItem("No presets available", userData="")
            self.preset_combo.setEnabled(False)
        self.preset_combo.currentIndexChanged.connect(self._update_preset_hint)

        self.generate_preset_button = QtWidgets.QPushButton("Generate Preset")
        self.generate_preset_button.clicked.connect(self.generate_selected_preset)
        self.generate_preset_button.setEnabled(self._preset_available)
        self.generate_preset_button.setProperty("primary", True)

        self.preset_hint_label = QtWidgets.QLabel("")
        self.preset_hint_label.setWordWrap(True)
        self.preset_hint_label.setMinimumWidth(0)
        self.preset_hint_label.setProperty("zoneHint", True)

        self.refresh_current_button = QtWidgets.QPushButton("Refresh Canvas")
        self.refresh_current_button.clicked.connect(self.refresh_from_current_canvas)
        self.load_zone_button = QtWidgets.QPushButton("Load Zone JSON")
        self.load_zone_button.clicked.connect(self.open_zone_file)
        self.save_zone_quick_button = QtWidgets.QPushButton("Save")
        self.save_zone_quick_button.setToolTip(
            "Save zones directly to the current Zone JSON target (Ctrl+S)"
        )
        self.save_zone_quick_button.clicked.connect(self._save_zone_interactive)
        self.save_zone_button = QtWidgets.QPushButton("Save Zone JSON…")
        self.save_zone_button.setToolTip("Choose a file name and save Zone JSON")
        self.save_zone_button.clicked.connect(self.save_zone_file_as)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.generate_preset_button)

        file_grid = QtWidgets.QGridLayout()
        file_grid.setSpacing(6)
        file_grid.addWidget(self.refresh_current_button, 0, 0)
        file_grid.addWidget(self.load_zone_button, 0, 1)
        file_grid.addWidget(self.save_zone_quick_button, 1, 0)
        file_grid.addWidget(self.save_zone_button, 1, 1)

        quick_layout.addLayout(quick_row)
        quick_layout.addLayout(preset_row)
        quick_layout.addWidget(self.preset_hint_label)
        quick_layout.addLayout(file_grid)
        self._update_preset_hint()
        return quick_start

    def _connect_default_change_signals(self) -> None:
        self.default_zone_kind_combo.currentTextChanged.connect(
            lambda *_: self._publish_zone_defaults()
        )
        self.default_phase_combo.currentTextChanged.connect(
            lambda *_: self._publish_zone_defaults()
        )
        self.default_occupant_combo.currentTextChanged.connect(
            lambda *_: self._publish_zone_defaults()
        )
        self.default_access_combo.currentTextChanged.connect(
            lambda *_: self._publish_zone_defaults()
        )
        self.default_tags_edit.editingFinished.connect(self._publish_zone_defaults)
        self.default_zone_group_edit.editingFinished.connect(
            self._publish_zone_defaults
        )
        self.default_barrier_checkbox.toggled.connect(
            lambda *_: self._publish_zone_defaults()
        )

    def _build_define_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        page = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        source_box = QtWidgets.QGroupBox("Frame Context", page)
        source_layout = QtWidgets.QFormLayout(source_box)
        source_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.source_label = QtWidgets.QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setMinimumWidth(0)
        self.save_target_label = QtWidgets.QLabel("")
        self.save_target_label.setWordWrap(True)
        self.save_target_label.setMinimumWidth(0)
        self.canvas_status = QtWidgets.QLabel(
            "Use the main Annolid toolbar or the canvas context menu to switch between draw and edit modes."
        )
        self.canvas_status.setWordWrap(True)
        self.canvas_status.setMinimumWidth(0)
        self.canvas_status.setProperty("zoneHint", True)
        source_layout.addRow("Current frame", self.source_label)
        source_layout.addRow("Zone JSON", self.save_target_label)
        source_layout.addRow("Canvas", self.canvas_status)
        self.show_zones_all_frames_checkbox = QtWidgets.QCheckBox(
            "Show saved zones on all frames"
        )
        self.show_zones_all_frames_checkbox.setToolTip(
            "When enabled, Annolid overlays zones from the zone JSON on every frame."
        )
        self.show_zones_all_frames_checkbox.toggled.connect(
            self._set_display_zones_on_all_frames
        )
        source_layout.addRow(self.show_zones_all_frames_checkbox)
        layout.addWidget(source_box)

        list_box = QtWidgets.QGroupBox("Zone Inventory", page)
        list_layout = QtWidgets.QVBoxLayout(list_box)
        self.shape_list_label = QtWidgets.QLabel(
            "Inventory shows explicit zones and keyword-detected zone candidates from the canvas."
        )
        self.shape_list_label.setWordWrap(True)
        self.shape_list_label.setMinimumWidth(0)
        self.shape_list_label.setProperty("zoneHint", True)

        filter_row = QtWidgets.QHBoxLayout()
        filter_row.setSpacing(6)
        self.zone_filter_edit = QtWidgets.QLineEdit()
        self.zone_filter_edit.setMinimumWidth(0)
        self.zone_filter_edit.setClearButtonEnabled(True)
        self.zone_filter_edit.setPlaceholderText("Filter zones…")
        self.zone_filter_edit.textChanged.connect(
            lambda *_: self._refresh_shape_list(select_shape=self._selected_shape)
        )
        self.zone_sort_combo = QtWidgets.QComboBox()
        self.zone_sort_combo.addItem("Sort: Label", userData="label")
        self.zone_sort_combo.addItem("Sort: Kind", userData="kind")
        self.zone_sort_combo.addItem("Sort: Area", userData="area_desc")
        self.zone_sort_combo.currentIndexChanged.connect(
            lambda *_: self._refresh_shape_list(select_shape=self._selected_shape)
        )
        filter_row.addWidget(self.zone_filter_edit, 1)
        filter_row.addWidget(self.zone_sort_combo)

        self.inventory_summary_label = QtWidgets.QLabel("Showing 0 of 0 zones")
        self.inventory_summary_label.setWordWrap(True)
        self.inventory_summary_label.setMinimumWidth(0)
        self.inventory_summary_label.setProperty("zoneHint", True)

        self.validation_banner_label = QtWidgets.QLabel("")
        self.validation_banner_label.setWordWrap(True)
        self.validation_banner_label.setMinimumWidth(0)
        self.validation_banner_label.setProperty("zoneHint", True)
        self.validation_banner_label.setVisible(False)

        inventory_actions = QtWidgets.QHBoxLayout()
        inventory_actions.setSpacing(6)
        self.promote_keyword_zones_button = QtWidgets.QPushButton("Promote Keywords")
        self.promote_keyword_zones_button.setToolTip(
            "Upgrade all keyword-detected zones on this frame to explicit zone metadata"
        )
        self.promote_keyword_zones_button.clicked.connect(
            self.promote_all_keyword_zones
        )
        self.toggle_zones_visibility_button = QtWidgets.QPushButton("Toggle Visibility")
        self.toggle_zones_visibility_button.setToolTip(
            "Show or hide all zone shapes on the current canvas"
        )
        self.toggle_zones_visibility_button.clicked.connect(
            self.toggle_all_zones_visibility
        )
        inventory_actions.addWidget(self.promote_keyword_zones_button)
        inventory_actions.addWidget(self.toggle_zones_visibility_button)

        self.shape_list = QtWidgets.QListWidget(self)
        self.shape_list.setMinimumHeight(140)
        self.shape_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.shape_list.currentRowChanged.connect(self._on_shape_row_changed)
        self.shape_list.itemSelectionChanged.connect(self._on_shape_selection_changed)
        self.shape_list.itemDoubleClicked.connect(
            lambda *_: self.tabs.setCurrentIndex(1)
        )

        list_layout.addWidget(self.shape_list_label)
        list_layout.addLayout(filter_row)
        list_layout.addWidget(self.inventory_summary_label)
        list_layout.addWidget(self.validation_banner_label)
        list_layout.addLayout(inventory_actions)
        list_layout.addWidget(self.shape_list, 1)
        layout.addWidget(list_box, 1)

        scroll.setWidget(page)
        return scroll

    def _build_details_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        page = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.selected_summary_label = QtWidgets.QLabel(
            "No zone selected. Pick a zone on the canvas or from the list."
        )
        self.selected_summary_label.setWordWrap(True)
        self.selected_summary_label.setProperty("zoneHint", True)
        layout.addWidget(self.selected_summary_label)

        selected_box = QtWidgets.QGroupBox("Selected Zone", page)
        selected_layout = QtWidgets.QFormLayout(selected_box)
        selected_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.zone_label_edit = QtWidgets.QLineEdit()
        self.zone_label_edit.setMinimumWidth(0)
        self.zone_label_edit.setPlaceholderText("zone label")
        self.zone_description_edit = QtWidgets.QLineEdit()
        self.zone_description_edit.setMinimumWidth(0)
        self.zone_description_edit.setPlaceholderText("optional description")
        self.zone_kind_combo = self._create_metadata_combo(list(ZONE_KIND_OPTIONS))
        self.phase_combo = self._create_metadata_combo(list(ZONE_PHASE_OPTIONS))
        self.occupant_combo = self._create_metadata_combo(
            list(ZONE_OCCUPANT_ROLE_OPTIONS)
        )
        self.access_combo = self._create_metadata_combo(list(ZONE_ACCESS_STATE_OPTIONS))
        for combo in (
            self.zone_kind_combo,
            self.phase_combo,
            self.occupant_combo,
            self.access_combo,
        ):
            combo.setMinimumWidth(0)
            combo.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
            )
        self.tags_edit = QtWidgets.QLineEdit()
        self.tags_edit.setMinimumWidth(0)
        self.tags_edit.setPlaceholderText("comma,separated,tags")
        self.zone_group_edit = QtWidgets.QLineEdit()
        self.zone_group_edit.setMinimumWidth(0)
        self.zone_group_edit.setPlaceholderText("occupancy group, e.g. chamber")
        self.barrier_adjacent_checkbox = QtWidgets.QCheckBox(
            "Force barrier-adjacent metric"
        )
        self.barrier_adjacent_checkbox.setToolTip(
            "Force barrier-adjacent proximity metrics for this zone"
        )
        self.neutral_zone_checkbox = QtWidgets.QCheckBox(
            "Neutral transit zone (exclude from social)"
        )
        self.neutral_zone_checkbox.setToolTip(
            "Mark as neutral transit zone (excluded from social scoring by default)"
        )
        self.include_in_social_checkbox = QtWidgets.QCheckBox(
            "Include in social summaries"
        )

        selected_layout.addRow("Label", self.zone_label_edit)
        selected_layout.addRow("Description", self.zone_description_edit)
        selected_layout.addRow("Zone kind", self.zone_kind_combo)
        selected_layout.addRow("Phase", self.phase_combo)
        selected_layout.addRow("Occupant role", self.occupant_combo)
        selected_layout.addRow("Access state", self.access_combo)
        selected_layout.addRow("Zone group", self.zone_group_edit)
        selected_layout.addRow("Tags", self.tags_edit)
        selected_layout.addRow(self.barrier_adjacent_checkbox)
        selected_layout.addRow(self.neutral_zone_checkbox)
        selected_layout.addRow(self.include_in_social_checkbox)

        self.classify_selected_button = QtWidgets.QPushButton("Use as Zone")
        self.classify_selected_button.clicked.connect(
            self._classify_selected_shape_as_zone
        )
        self.apply_selected_button = QtWidgets.QPushButton("Apply Zone Details")
        self.apply_selected_button.setProperty("primary", True)
        self.apply_selected_button.clicked.connect(self._apply_selected_zone_details)
        self.unmark_zone_button = QtWidgets.QPushButton("Unmark Zone")
        self.unmark_zone_button.setToolTip(
            "Convert this shape back into a regular non-zone annotation without deleting it"
        )
        self.unmark_zone_button.clicked.connect(self._unmark_selected_shape_as_zone)
        self.use_as_defaults_button = QtWidgets.QPushButton("Use Selected as Defaults")
        self.use_as_defaults_button.clicked.connect(self._use_selected_as_defaults)
        self.reset_color_button = QtWidgets.QPushButton("Reset Color")
        self.reset_color_button.setToolTip(
            "Reset custom zone color back to the default zone-kind palette"
        )
        self.reset_color_button.clicked.connect(self._reset_selected_shape_color)
        self.stroke_button = QtWidgets.QPushButton("Recolor")
        self.stroke_button.clicked.connect(self._recolor_selected_shape)
        self.duplicate_button = QtWidgets.QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(self._duplicate_selected_shape)
        self.delete_button = QtWidgets.QPushButton("Delete Selected")
        self.delete_button.clicked.connect(self._delete_selected_shape)

        actions_grid = QtWidgets.QGridLayout()
        actions_grid.setSpacing(6)
        actions_grid.addWidget(self.classify_selected_button, 0, 0)
        actions_grid.addWidget(self.apply_selected_button, 0, 1)
        actions_grid.addWidget(self.unmark_zone_button, 1, 0)
        actions_grid.addWidget(self.use_as_defaults_button, 1, 1)
        actions_grid.addWidget(self.stroke_button, 2, 0)
        actions_grid.addWidget(self.reset_color_button, 2, 1)
        actions_grid.addWidget(self.duplicate_button, 3, 0)
        actions_grid.addWidget(self.delete_button, 3, 1)

        selected_layout.addRow(actions_grid)
        layout.addWidget(selected_box)

        defaults_box = QtWidgets.QGroupBox("Defaults for New Zones", page)
        defaults_layout = QtWidgets.QFormLayout(defaults_box)
        defaults_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.default_zone_kind_combo = self._create_metadata_combo(
            list(ZONE_KIND_OPTIONS)
        )
        self.default_phase_combo = self._create_metadata_combo(list(ZONE_PHASE_OPTIONS))
        self.default_occupant_combo = self._create_metadata_combo(
            list(ZONE_OCCUPANT_ROLE_OPTIONS)
        )
        self.default_access_combo = self._create_metadata_combo(
            list(ZONE_ACCESS_STATE_OPTIONS)
        )
        for combo in (
            self.default_zone_kind_combo,
            self.default_phase_combo,
            self.default_occupant_combo,
            self.default_access_combo,
        ):
            combo.setMinimumWidth(0)
            combo.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
            )
        self.default_tags_edit = QtWidgets.QLineEdit()
        self.default_tags_edit.setMinimumWidth(0)
        self.default_tags_edit.setPlaceholderText("comma,separated,tags")
        self.default_zone_group_edit = QtWidgets.QLineEdit()
        self.default_zone_group_edit.setMinimumWidth(0)
        self.default_zone_group_edit.setPlaceholderText(
            "default group for mutually exclusive zones"
        )
        self.default_barrier_checkbox = QtWidgets.QCheckBox(
            "Mark new zones as barrier-adjacent"
        )
        defaults_layout.addRow("Zone kind", self.default_zone_kind_combo)
        defaults_layout.addRow("Phase", self.default_phase_combo)
        defaults_layout.addRow("Occupant role", self.default_occupant_combo)
        defaults_layout.addRow("Access state", self.default_access_combo)
        defaults_layout.addRow("Zone group", self.default_zone_group_edit)
        defaults_layout.addRow("Tags", self.default_tags_edit)
        defaults_layout.addRow(self.default_barrier_checkbox)
        layout.addWidget(defaults_box)

        scroll.setWidget(page)
        return scroll

    def _build_metrics_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        page = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        summary_box = QtWidgets.QGroupBox("Selected Zone Preview", page)
        summary_layout = QtWidgets.QFormLayout(summary_box)
        summary_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.selected_area_value = QtWidgets.QLabel("0 px²")
        self.selected_area_value.setWordWrap(True)
        self.selected_area_value.setMinimumWidth(0)
        self.selected_area_value.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )
        self.selected_area_value.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        self.selected_geometry_value = QtWidgets.QLabel("—")
        self.selected_geometry_value.setWordWrap(True)
        self.selected_geometry_value.setMinimumWidth(0)
        self.selected_geometry_value.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )
        self.selected_geometry_value.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse
        )
        self.selected_metric_summary = QtWidgets.QLabel(
            "Select a zone to preview area and the metrics it will affect."
        )
        self.selected_metric_summary.setWordWrap(True)
        self.selected_metric_summary.setMinimumWidth(0)
        self.selected_metric_summary.setProperty("zoneHint", True)
        summary_layout.addRow("Area", self.selected_area_value)
        summary_layout.addRow("Geometry", self.selected_geometry_value)
        summary_layout.addRow("Preview", self.selected_metric_summary)
        layout.addWidget(summary_box)

        self.metric_table = QtWidgets.QTableWidget(0, 3, page)
        self.metric_table.setMinimumHeight(240)
        self.metric_table.setWordWrap(True)
        self.metric_table.setHorizontalHeaderLabels(["Metric", "Computation", "Impact"])
        self.metric_table.horizontalHeader().setStretchLastSection(True)
        self.metric_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Interactive
        )
        self.metric_table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.Stretch
        )
        self.metric_table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.Stretch
        )
        self.metric_table.setColumnWidth(0, 105)
        self.metric_table.verticalHeader().setVisible(False)
        self.metric_table.verticalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )
        self.metric_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.metric_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.metric_table.setAlternatingRowColors(True)
        layout.addWidget(self.metric_table, 1)

        self.metrics_footer_label = QtWidgets.QLabel(
            "Phase, occupant role, access state, and barrier-adjacent flags influence which zones appear in assay-aware summaries."
        )
        self.metrics_footer_label.setWordWrap(True)
        self.metrics_footer_label.setProperty("zoneHint", True)
        layout.addWidget(self.metrics_footer_label)

        self.open_zone_analysis_button = QtWidgets.QPushButton(
            "Open Zone Analysis Studio…", page
        )
        self.open_zone_analysis_button.setProperty("primary", True)
        self.open_zone_analysis_button.setToolTip(
            "Launch Zone Analysis Studio for the open video and zone definitions"
        )
        self.open_zone_analysis_button.clicked.connect(
            self._open_zone_analysis_studio_from_panel
        )
        layout.addWidget(self.open_zone_analysis_button)

        scroll.setWidget(page)
        return scroll

    def _open_zone_analysis_studio_from_panel(self) -> None:
        owner = self._owner_window
        opener = getattr(owner, "place_preference_analyze", None) if owner else None
        if callable(opener):
            opener()

    def _create_inline_metric(
        self,
        parent_layout: QtWidgets.QHBoxLayout,
        title: str,
        value: str,
        *,
        stretch: int = 0,
    ) -> QtWidgets.QLabel:
        box = QtWidgets.QWidget(self)
        box.setStyleSheet("background: transparent;")
        box_layout = QtWidgets.QHBoxLayout(box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.setSpacing(4)
        title_label = QtWidgets.QLabel(f"{title}:")
        title_label.setProperty("zoneCardTitle", True)
        value_label = QtWidgets.QLabel(value)
        value_label.setProperty("zoneCardValue", True)
        value_label.setMinimumWidth(0)
        if stretch:
            value_label.setSizePolicy(
                QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
            )
        box_layout.addWidget(title_label)
        box_layout.addWidget(value_label, 1 if stretch else 0)
        if not stretch:
            box_layout.addStretch(1)
        parent_layout.addWidget(box, stretch)
        return value_label

    def _update_preset_hint(self) -> None:
        hint = getattr(self, "preset_hint_label", None)
        if hint is None:
            return
        if not self._preset_available:
            hint.setText(
                "Draw zones directly on the canvas with polygon/rectangle/circle tools."
            )
            return
        key = str(self.preset_combo.currentData() or "").strip()
        preset = preset_definition_for_key(key)
        if preset is None:
            hint.setText("")
            return
        desc = str(preset.get("description") or "").strip()
        rec_profile = str(preset.get("recommended_profile") or "").strip()
        suffix = f" (pairs with '{rec_profile}' profile)" if rec_profile else ""
        hint.setText(f"{desc}{suffix}")

    def _update_dirty_indicator(self) -> None:
        label = getattr(self, "dirty_indicator_label", None)
        if label is None:
            return
        parts: list[str] = []
        if self._dirty:
            parts.append("Unsaved zones*")
        if self._policy_dirty:
            parts.append("Unsaved policy*")
        label.setText(" | ".join(parts))


__all__ = [
    "ZONE_PANEL_STYLESHEET",
    "ZonePanelTabsMixin",
    "build_zone_panel_stylesheet",
]
