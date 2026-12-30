"""Main window menu and toolbar controller for Annolid GUI."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Dict, TYPE_CHECKING

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.controllers.menu_ai_tools import MenuAiToolsMixin
from annolid.gui.controllers.menu_view_analysis import MenuViewAnalysisMixin
from annolid.gui.window_base import format_tool_button_text, newAction, utils
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow

__all__ = [
    "MenuAiToolsMixin",
    "MenuController",
    "MenuViewAnalysisMixin",
]


class MenuController(MenuAiToolsMixin, MenuViewAnalysisMixin):
    """Manage Annolid main window menus, tool actions, and related widgets."""

    def __init__(self, window: "AnnolidWindow") -> None:
        self._window = window
        self._action_factory = functools.partial(newAction, window)
        self._actions: Dict[str, QtWidgets.QAction] = {}

    def setup(self) -> None:
        """Create actions, populate menus/toolbars, and configure custom menus."""
        self._ensure_all_menus()
        self._ensure_docks_menu()
        self._create_core_actions()
        self._populate_tools_and_menus()
        self._reorder_top_menus()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _is_menu_alive(self, menu: object) -> bool:
        """Return True when a QMenu wrapper still points to a live Qt object."""
        if not isinstance(menu, QtWidgets.QMenu):
            return False
        try:
            _ = menu.title()
            _ = menu.menuAction()
            return True
        except RuntimeError:
            # PySide/PyQt raise when the wrapped C++ object has been deleted.
            return False

    def _ensure_named_menu(self, name: str, title: str) -> QtWidgets.QMenu:
        """Get a top-level menu by name, recreating it if missing/stale."""
        w = self._window
        if not hasattr(w, "menus"):
            w.menus = SimpleNamespace()
        menu = getattr(w.menus, name, None)
        if self._is_menu_alive(menu):
            try:
                menu.setTitle(w.tr(title))
                return menu
            except RuntimeError as exc:
                logger.debug("Stale menu %s failed setTitle: %s", name, exc)
        menu = QtWidgets.QMenu(w.tr(title), w)
        setattr(w.menus, name, menu)
        return menu

    def _ensure_all_menus(self) -> None:
        """Create all custom menus for organized, user-friendly navigation."""
        w = self._window
        action = self._action_factory

        # Base menus can be missing in some UI reconstruction paths.
        # Ensure menu references are live wrappers before population/reorder.
        self._ensure_named_menu("file", "&File")
        self._ensure_named_menu("edit", "&Edit")
        self._ensure_named_menu("view", "&View")
        self._ensure_named_menu("help", "&Help")

        # Video Tools menu
        self._ensure_named_menu("video_tools", "&Video Tools")
        w.open_segment_editor_action = action(
            w.tr("Define Video Segments..."),
            w._open_segment_editor_dialog,
            shortcut="Ctrl+Shift+Alt+S",
            tip=w.tr("Define tracking segments for the current video"),
        )
        w.open_segment_editor_action.setEnabled(False)

        # AI & Models menu - central hub for machine learning
        self._ensure_named_menu("ai_models", "&AI && Models")

        # Analysis menu - reports and visualization
        self._ensure_named_menu("analysis", "&Analysis")

        # Convert menu - format conversions
        self._ensure_named_menu("convert", "&Convert")

        # Settings menu
        self._ensure_named_menu("settings", "&Settings")

    def _ensure_docks_menu(self) -> None:
        """Create a dynamic View->Docks submenu for showing/hiding dock widgets."""
        w = self._window
        self._docks_menu = QtWidgets.QMenu(w.tr("&Docks"), w)
        self._docks_menu.aboutToShow.connect(self._populate_docks_menu)

    def _iter_toggleable_docks(self) -> list[QtWidgets.QDockWidget]:
        w = self._window
        docks = [
            dock
            for dock in w.findChildren(QtWidgets.QDockWidget)
            if isinstance(dock, QtWidgets.QDockWidget)
        ]
        # Keep menu stable and easy to scan.
        docks.sort(key=lambda d: str(d.windowTitle() or d.objectName() or "").lower())
        return docks

    def _set_all_docks_visible(self, visible: bool) -> None:
        for dock in self._iter_toggleable_docks():
            try:
                dock.setVisible(bool(visible))
            except Exception as exc:
                logger.debug("Failed setting dock visibility: %s", exc)
                continue

    def _populate_docks_menu(self) -> None:
        menu = getattr(self, "_docks_menu", None)
        if menu is None:
            return
        menu.clear()
        # PDF view control is not a dock, but users expect it near dock/view toggles.
        try:
            toggle_pdf_view_action = getattr(
                self._window, "toggle_pdf_view_action", None
            )
            if isinstance(toggle_pdf_view_action, QtWidgets.QAction):
                toggle_pdf_view_action.setChecked(self._is_pdf_view_active())
                menu.addAction(toggle_pdf_view_action)
                menu.addSeparator()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed adding PDF view toggle to dock menu: %s", exc)
        docks = self._iter_toggleable_docks()
        if not docks:
            no_docks = QtWidgets.QAction(self._window.tr("No docks available"), menu)
            no_docks.setEnabled(False)
            menu.addAction(no_docks)
            return

        for dock in docks:
            try:
                action = dock.toggleViewAction()
                title = str(dock.windowTitle() or dock.objectName() or "").strip()
                if title:
                    action.setText(title)
                menu.addAction(action)
            except Exception as exc:
                logger.debug("Failed adding dock toggle action: %s", exc)
                continue

        menu.addSeparator()
        show_all = QtWidgets.QAction(self._window.tr("Show All Docks"), menu)
        show_all.triggered.connect(lambda: self._set_all_docks_visible(True))
        menu.addAction(show_all)
        hide_all = QtWidgets.QAction(self._window.tr("Hide All Docks"), menu)
        hide_all.triggered.connect(lambda: self._set_all_docks_visible(False))
        menu.addAction(hide_all)

    def _create_core_actions(self) -> None:
        w = self._window
        registry = self._actions
        settings_profile_specs = self._settings_profile_action_specs()

        self._create_draw_and_toolbar_widgets()

        simple_specs = [
            *self._view_analysis_file_action_specs(settings_profile_specs),
            *self._ai_and_workflow_action_specs(settings_profile_specs),
        ]
        for spec in simple_specs:
            action = self._create_action_from_spec(spec)
            name = spec["name"]
            registry[name] = action
            if hasattr(w, "actions") and not hasattr(w.actions, name):
                try:
                    setattr(w.actions, name, action)
                except (AttributeError, TypeError) as exc:
                    logger.debug(
                        "Failed attaching action %s to window.actions: %s", name, exc
                    )

        w.shortcuts = w._config["shortcuts"]

        self._create_ai_tool_and_recording_widgets(settings_profile_specs)
        self._create_threejs_and_view_actions()
        self._create_pose_keypoint_actions()

        # Toolbar toggle
        w.toggle_toolbar_action = w.tools.toggleViewAction()
        w.toggle_toolbar_action.setText(w.tr("Show &Toolbar"))
        registry["toggle_toolbar"] = w.toggle_toolbar_action

    def _create_action_from_spec(self, spec: dict) -> QtWidgets.QAction:
        action = self._action_factory(
            spec["text"],
            spec["slot"],
            spec.get("shortcut"),
            spec.get("icon_name"),
            spec.get("tip"),
            checkable=spec.get("checkable", False),
            enabled=spec.get("enabled", True),
            checked=spec.get("checked", False),
        )
        icon_path = spec.get("icon_path")
        if icon_path:
            action.setIcon(QtGui.QIcon(str(icon_path)))
        action.setIconText(self._format_tool_button_text(action.text()))
        return action

    @staticmethod
    def _format_tool_button_text(text: str) -> str:
        return format_tool_button_text(text)

    def _populate_tools_and_menus(self) -> None:
        w = self._window
        actions = self._actions

        tool_actions = [
            actions["frames"],
            actions["open_video"],
            actions["step_size"],
            w.actions.open,
            w.actions.openDir,
            w.actions.openPrevImg,
            w.actions.openNextImg,
            w.actions.save,
            w.actions.deleteFile,
            w.actions.createMode,
            w.actions.editMode,
            w.actions.duplicateShapes,
            w.actions.deleteShapes,
            w.actions.undo,
            w.actions.brightnessContrast,
            w.actions.fitWindow,
            w.actions.zoomOut,
            w.actions.zoomIn,
            actions["ai_model_widget"],
            w.aiRectangle.aiRectangleAction,
            actions["tracks"],
            actions["glitter2"],
            actions["coco"],
            actions["models"],
            w.createPolygonSAMMode,
            None,
            actions["colab"],
            actions["video_depth_anything"],
            actions["sam3d_reconstruct"],
            actions["visualization"],
            actions["open_florence2"],
            actions["open_image_editing"],
            w.patch_similarity_action,
            w.pca_map_action,
            w.recording_widget.record_action,
        ]
        w.actions.tool = tuple(tool_actions)

        w.tools.clear()
        w.tools.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        w.tools.setIconSize(QtCore.QSize(32, 32))
        # Use AnnolidToolButton widgets to guarantee multi-line labels (macOS styles
        # often force toolbar labels to single-line otherwise).
        for item in w.actions.tool:
            if item is None:
                w.tools.addSeparator()
                continue

            # QWidgetAction: embeds its own widget (combo boxes, prompt panel, etc).
            if isinstance(item, QtWidgets.QWidgetAction):
                w.tools.addAction(item)
                continue

            # QMenu objects (rare in the main toolbar).
            if hasattr(item, "menuAction") and not isinstance(item, QtWidgets.QAction):
                w.tools.addAction(item.menuAction())
                continue

            if isinstance(item, QtWidgets.QAction):
                formatted = self._format_tool_button_text(item.text())
                try:
                    item.setIconText(formatted)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed setting formatted toolbar iconText: %s", exc)
                widget_action = w.tools.add_stacked_action(
                    item,
                    formatted,
                    width=58,
                    min_height=68,
                    icon_size=QtCore.QSize(32, 32),
                )
                if item is w.recording_widget.record_action:
                    btn = w.tools.widgetForAction(widget_action)
                    if btn is not None:
                        w.recording_widget.attach_toolbar_button(btn, w.recording_menu)
                continue

            # Fallback: keep existing behavior.
            w.tools.addAction(item)

        # ============================================================
        # FILE MENU - Open, Save, Export operations only
        # ============================================================
        overlay_menu = self._build_submenu(
            "&Overlays",
            (
                actions["import_svg_overlay"],
                actions["import_label_image_overlay"],
                actions["import_raster_image_layers"],
                actions["import_label_image_mapping"],
                actions["toggle_vector_overlays_visible"],
                actions["toggle_label_image_overlay_visible"],
                actions["toggle_optical_flow_overlay_visible"],
                actions["toggle_depth_overlay_visible"],
                actions["set_label_image_overlay_opacity"],
                actions["clear_label_image_overlay"],
                actions["export_vector_overlay"],
            ),
        )
        large_tiff_menu = self._build_submenu(
            "Large &TIFF",
            (
                actions["optimize_large_tiff"],
                actions["show_large_tiff_cache_info"],
                actions["configure_large_tiff_cache_limits"],
                actions["open_large_tiff_cache_folder"],
                actions["clear_current_large_tiff_cache"],
                actions["clear_all_large_tiff_caches"],
            ),
        )
        w.menus.recent = QtWidgets.QMenu(w.tr("Open &Recent"), w)
        w.menus.recent.aboutToShow.connect(self._populate_recent_menu)
        file_sections = [
            (
                actions["new_project_wizard"],
                actions["open_project"],
                actions["project_hub"],
                actions["audit_annotations"],
                w.menus.recent,
            ),
            (
                w.actions.open,
                w.actions.openDir,
                w.actions.close,
                actions["open_video"],
                actions["open_youtube_video"],
                actions["open_3d"],
                actions["open_caption"],
            ),
            (overlay_menu, large_tiff_menu),
            (
                w.actions.save,
                w.actions.saveAs,
                w.actions.saveAuto,
                actions["recover_unsaved_drafts"],
            ),
            (actions["open_audio"],),
            (
                actions["save_labels"],
                actions["export_dataset_wizard"],
                actions["export_project"],
            ),
        ]
        self._add_menu_sections(w.menus.file, file_sections)

        self._populate_video_and_ai_menus()
        self._populate_view_analysis_convert_settings_help_menus()

    @staticmethod
    def _add_menu_sections(menu: QtWidgets.QMenu, sections) -> None:
        """Add grouped actions to a menu with separators between sections."""
        if menu is None:
            return
        total = len(sections)
        for idx, section in enumerate(sections):
            utils.addActions(menu, tuple(section))
            if idx < total - 1:
                menu.addSeparator()

    def _build_submenu(self, title: str, items) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self._window.tr(title), self._window)
        utils.addActions(menu, tuple(items))
        return menu

    def _reorder_top_menus(self) -> None:
        """Keep top-level menu order consistent and professional."""
        w = self._window
        bar = w.menuBar()
        # Professional menu order: File, Edit, View, then domain menus, then Settings/Help
        desired_names = [
            "file",
            "edit",
            "view",
            "video_tools",
            "ai_models",
            "analysis",
            "convert",
            "settings",
            "help",
        ]
        top_menu_titles = {
            "file": "&File",
            "edit": "&Edit",
            "view": "&View",
            "video_tools": "&Video Tools",
            "ai_models": "&AI && Models",
            "analysis": "&Analysis",
            "convert": "&Convert",
            "settings": "&Settings",
            "help": "&Help",
        }
        menus = [
            self._ensure_named_menu(name, top_menu_titles[name])
            for name in desired_names
        ]

        # Remove existing menu actions so we can re-add in a stable order.
        # Use menuAction() directly (instead of addMenu(menu)) to avoid platform-
        # specific issues where a detached QMenu can fail to reappear.
        for action in list(bar.actions()):
            menu = action.menu()
            if menu is not None and menu in menus:
                bar.removeAction(action)

        # Re-add in the requested order.
        # PySide6 can invalidate the old QAction wrapper after removeAction(),
        # so reattach the QMenu itself instead of reusing menu.menuAction().
        for menu in menus:
            if not self._is_menu_alive(menu):
                continue
            bar.addMenu(menu)
