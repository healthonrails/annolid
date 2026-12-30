from __future__ import annotations

from typing import Any, Dict, List, Optional
import weakref

from qtpy import QtCore, QtWidgets

from annolid.utils.logger import logger


class SettingsTimelineMixin:
    """Shared settings/timeline behaviors extracted from the main app window."""

    def _timeline_user_enabled(self) -> bool:
        """Return True if the user wants the timeline dock visible when a video is open."""
        try:
            return bool(self.settings.value("timeline/show_dock", False, type=bool))
        except Exception:
            return False

    def _timeline_video_open(self) -> bool:
        """Return True when a media file is loaded and the dock can be shown."""
        return bool(
            getattr(self, "video_loader", None) is not None
            and getattr(self, "video_file", None)
        )

    def _timeline_dock_should_show(self, video_open: bool) -> bool:
        """Return True when the dock should be visible for the current state."""
        return bool(video_open and self._timeline_user_enabled())

    def _timeline_toggle_action(self) -> Optional[QtWidgets.QAction]:
        return getattr(self, "_toggle_timeline_action", None)

    def _sync_timeline_toggle_action(
        self, *, video_open: bool, user_enabled: Optional[bool] = None
    ) -> None:
        action = self._timeline_toggle_action()
        if action is None:
            return
        if user_enabled is None:
            user_enabled = self._timeline_user_enabled()

        action.blockSignals(True)
        try:
            action.setChecked(bool(user_enabled))
            action.setEnabled(bool(video_open))
        finally:
            action.blockSignals(False)

    def _setup_timeline_view_toggle(self) -> None:
        """Add a checkable View menu action for the timeline dock (off by default)."""
        if getattr(self, "timeline_dock", None) is None:
            return

        self._toggle_timeline_action = QtWidgets.QAction("Timeline", self)
        self._toggle_timeline_action.setCheckable(True)
        self._sync_timeline_toggle_action(video_open=False)
        self._toggle_timeline_action.toggled.connect(self._on_toggle_timeline_requested)

        view_menu = None
        try:
            view_menu = getattr(getattr(self, "menus", None), "view", None)
        except Exception:
            view_menu = None
        if view_menu is None:
            view_menu = self.menuBar().addMenu(self.tr("&View"))

        view_menu.addAction(self._toggle_timeline_action)

        try:
            self.timeline_dock.visibilityChanged.connect(
                self._on_timeline_dock_visibility_changed
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed connecting timeline dock visibilityChanged: %s", exc)

    def _apply_timeline_dock_visibility(self, *, video_open: bool) -> None:
        """Apply timeline dock visibility based on video state and user preference."""
        if getattr(self, "timeline_dock", None) is None:
            return
        was_normal = bool(self.windowState() == QtCore.Qt.WindowNoState)
        previous_size = self.size() if was_normal else None
        user_enabled = self._timeline_user_enabled()
        should_show = self._timeline_dock_should_show(video_open)

        self._sync_timeline_toggle_action(
            video_open=video_open, user_enabled=user_enabled
        )

        blocker = QtCore.QSignalBlocker(self.timeline_dock)
        try:
            if should_show:
                self.timeline_dock.show()
                self.timeline_dock.raise_()
            else:
                self.timeline_dock.hide()
        finally:
            del blocker

        weak_self = weakref.ref(self)
        if was_normal and previous_size is not None:
            target_size = QtCore.QSize(previous_size)

            def _restore_window_size() -> None:
                win = weak_self()
                if win is None or bool(getattr(win, "_cleanup_done", False)):
                    return
                try:
                    win.resize(target_size)
                except RuntimeError:
                    return

            from annolid.gui.qt_threads import safe_single_shot

            safe_single_shot(self, 0, _restore_window_size)

        def _apply_dock_sizes_if_alive() -> None:
            win = weak_self()
            if win is None or bool(getattr(win, "_cleanup_done", False)):
                return
            try:
                win._apply_fixed_dock_sizes()
            except RuntimeError:
                return

        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(self, 0, _apply_dock_sizes_if_alive)

    def _apply_fixed_dock_sizes(self) -> None:
        """Set sensible initial dock sizes while keeping docks user-resizable."""
        right_docks = [
            getattr(self, "file_dock", None),
            getattr(self, "label_dock", None),
            getattr(self, "shape_dock", None),
            getattr(self, "flag_dock", None),
            getattr(self, "keypoint_sequence_dock", None),
            getattr(self, "zone_dock", None),
            getattr(self, "viewer_layer_dock", None),
            getattr(self, "vector_overlay_dock", None),
            getattr(self, "video_dock", None),
            getattr(self, "behavior_log_dock", None),
            getattr(self, "behavior_controls_dock", None),
            getattr(self, "embedding_search_dock", None),
            getattr(self, "label_queue_dock", None),
        ]
        bottom_docks = [
            getattr(self, "timeline_dock", None),
            getattr(self, "audio_dock", None),
            getattr(self, "caption_dock", None),
        ]

        def _tight_hint(
            dock: QtWidgets.QDockWidget, *, vertical: bool
        ) -> Optional[int]:
            widget = dock.widget()
            hint = widget.sizeHint() if widget is not None else dock.sizeHint()
            if not hint.isValid():
                return None
            if vertical:
                return int(max(220, min(300, hint.width() + 12)))
            return int(max(130, min(320, hint.height() + 14)))

        win_width = max(int(self.width() or 0), 960)
        target_width = int(min(300, max(230, win_width * 0.19)))

        visible_right_docks: List[QtWidgets.QDockWidget] = []
        for dock in right_docks:
            if dock is None:
                continue
            dock.setMinimumWidth(200)
            dock.setMaximumWidth(16777215)
            if dock.isVisible():
                visible_right_docks.append(dock)
        if visible_right_docks:
            self.resizeDocks(
                visible_right_docks,
                [target_width] * len(visible_right_docks),
                QtCore.Qt.Horizontal,
            )

        # Balance vertical proportions across the 3 primary right-dock tab groups
        win_height = max(int(self.height() or 0), 720)
        primary_vertical_groups = [
            (getattr(self, "flag_dock", None), int(win_height * 0.25)),
            (getattr(self, "shape_dock", None), int(win_height * 0.43)),
            (getattr(self, "video_dock", None), int(win_height * 0.32)),
        ]
        vert_docks = [
            d for d, _h in primary_vertical_groups if d is not None and d.isVisible()
        ]
        vert_heights = [
            h for d, h in primary_vertical_groups if d is not None and d.isVisible()
        ]
        if len(vert_docks) >= 2:
            self.resizeDocks(vert_docks, vert_heights, QtCore.Qt.Vertical)

        visible_bottom_docks: List[QtWidgets.QDockWidget] = []
        bottom_sizes: List[int] = []
        for dock in bottom_docks:
            if dock is None:
                continue
            height = _tight_hint(dock, vertical=False)
            if height is None:
                continue
            dock.setMinimumHeight(90)
            dock.setMaximumHeight(16777215)
            if dock.isVisible():
                visible_bottom_docks.append(dock)
                bottom_sizes.append(height)
        if visible_bottom_docks and bottom_sizes:
            self.resizeDocks(
                visible_bottom_docks,
                bottom_sizes,
                QtCore.Qt.Vertical,
            )

    def _on_toggle_timeline_requested(self, checked: bool) -> None:
        try:
            self.settings.setValue("timeline/show_dock", bool(checked))
        except Exception as exc:
            logger.debug("Failed saving timeline/show_dock setting: %s", exc)
        video_open = self._timeline_video_open()
        self._apply_timeline_dock_visibility(video_open=video_open)
        if checked and video_open and getattr(self, "timeline_panel", None) is not None:
            try:
                self.timeline_panel.refresh_behavior_catalog()
            except Exception as exc:
                logger.debug("Failed refreshing timeline behavior catalog: %s", exc)

    def _on_timeline_dock_visibility_changed(self, visible: bool) -> None:
        """Keep the View menu action in sync when the user closes/floats the dock."""
        action = self._timeline_toggle_action()
        if action is None or not action.isEnabled():
            return
        if action.isChecked() == bool(visible):
            return
        action.blockSignals(True)
        try:
            action.setChecked(bool(visible))
        finally:
            action.blockSignals(False)
        try:
            self.settings.setValue("timeline/show_dock", bool(visible))
        except Exception as exc:
            logger.debug("Failed persisting timeline dock visibility: %s", exc)

    def _load_agent_run_settings(self) -> Dict[str, Any]:
        settings = self.settings
        return {
            "schema_path": settings.value("agent_run/schema_path", "", type=str),
            "vision_adapter": settings.value(
                "agent_run/vision_adapter", "none", type=str
            ),
            "vision_weights": settings.value("agent_run/vision_weights", "", type=str),
            "vision_pretrained": settings.value(
                "agent_run/vision_pretrained", False, type=bool
            ),
            "vision_score_threshold": settings.value(
                "agent_run/vision_score_threshold", 0.5, type=float
            ),
            "vision_device": settings.value("agent_run/vision_device", "", type=str),
            "llm_adapter": settings.value("agent_run/llm_adapter", "none", type=str),
            "llm_profile": settings.value("agent_run/llm_profile", "", type=str),
            "llm_provider": settings.value("agent_run/llm_provider", "", type=str),
            "llm_model": settings.value("agent_run/llm_model", "", type=str),
            "llm_persist": settings.value("agent_run/llm_persist", False, type=bool),
            "include_llm_summary": settings.value(
                "agent_run/include_llm_summary", False, type=bool
            ),
            "llm_summary_prompt": settings.value(
                "agent_run/llm_summary_prompt",
                "Summarize the behaviors defined in this behavior spec.",
                type=str,
            ),
            "stride": settings.value("agent_run/stride", 1, type=int),
            "max_frames": settings.value("agent_run/max_frames", -1, type=int),
            "streaming": settings.value("agent_run/streaming", False, type=bool),
            "anchor_rerun": settings.value("agent_run/anchor_rerun", False, type=bool),
        }

    def _save_agent_run_settings(self, values: Dict[str, Any]) -> None:
        settings = self.settings
        settings.setValue("agent_run/schema_path", values.get("schema_path") or "")
        settings.setValue(
            "agent_run/vision_adapter", values.get("vision_adapter", "none")
        )
        settings.setValue(
            "agent_run/vision_weights", values.get("vision_weights") or ""
        )
        settings.setValue(
            "agent_run/vision_pretrained",
            bool(values.get("vision_pretrained", False)),
        )
        settings.setValue(
            "agent_run/vision_score_threshold",
            float(values.get("vision_score_threshold", 0.5)),
        )
        settings.setValue("agent_run/vision_device", values.get("vision_device") or "")
        settings.setValue("agent_run/llm_adapter", values.get("llm_adapter", "none"))
        settings.setValue("agent_run/llm_profile", values.get("llm_profile") or "")
        settings.setValue("agent_run/llm_provider", values.get("llm_provider") or "")
        settings.setValue("agent_run/llm_model", values.get("llm_model") or "")
        settings.setValue(
            "agent_run/llm_persist", bool(values.get("llm_persist", False))
        )
        settings.setValue(
            "agent_run/include_llm_summary",
            bool(values.get("include_llm_summary", False)),
        )
        settings.setValue(
            "agent_run/llm_summary_prompt",
            values.get("llm_summary_prompt")
            or "Summarize the behaviors defined in this behavior spec.",
        )
        settings.setValue("agent_run/stride", int(values.get("stride", 1)))
        max_frames = values.get("max_frames")
        settings.setValue(
            "agent_run/max_frames", -1 if max_frames is None else int(max_frames)
        )
        settings.setValue("agent_run/streaming", bool(values.get("streaming", False)))
        settings.setValue(
            "agent_run/anchor_rerun", bool(values.get("anchor_rerun", False))
        )

    def toggle_agent_mode(self, checked: bool = False) -> None:
        enabled = bool(checked)
        self._agent_mode_enabled = enabled
        self.settings.setValue("ui/agent_mode", enabled)
        self._apply_agent_mode(enabled)
        self.statusBar().showMessage(
            self.tr("Agent mode enabled")
            if enabled
            else self.tr("Agent mode disabled"),
            3000,
        )

    def toggle_embedding_search(self, checked: bool = False) -> None:
        enabled = bool(checked)
        self._show_embedding_search = enabled
        self.settings.setValue("ui/show_embedding_search", enabled)
        dock = getattr(self, "embedding_search_dock", None)
        if dock is None:
            return
        dock.setVisible(bool(self._agent_mode_enabled) and bool(enabled))
        if enabled:
            try:
                dock.raise_()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed raising dock widget: %s", exc)

    def _apply_agent_mode(self, enabled: bool) -> None:
        behavior_log = getattr(self, "behavior_log_dock", None)
        if behavior_log is not None:
            behavior_log.setVisible(bool(enabled))

        behavior_controls = getattr(self, "behavior_controls_dock", None)
        if behavior_controls is not None:
            behavior_controls.setVisible(bool(enabled))

        embedding_search = getattr(self, "embedding_search_dock", None)
        if embedding_search is not None:
            embedding_search.setVisible(
                bool(enabled) and bool(getattr(self, "_show_embedding_search", False))
            )

        try:
            action = self.menu_controller._actions.get("run_agent")
            if action is not None:
                action.setEnabled(bool(enabled))
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed toggling run_agent action state: %s", exc)

    def toggle_pose_edges_display(self, checked: bool = False) -> None:
        """Toggle skeleton edge overlay for pose keypoints."""
        self._show_pose_edges = bool(checked)
        try:
            self.settings.setValue("pose/show_edges", self._show_pose_edges)
        except Exception as exc:
            logger.debug("Failed saving pose/show_edges setting: %s", exc)
        try:
            self.canvas.setShowPoseEdges(self._show_pose_edges)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating canvas pose edges visibility: %s", exc)

    def toggle_pose_bbox_display(self, checked: bool = False) -> None:
        """Toggle pose bounding box visibility on the canvas."""
        self._show_pose_bboxes = bool(checked)
        try:
            self.settings.setValue("pose/show_bbox", self._show_pose_bboxes)
        except Exception as exc:
            logger.debug("Failed saving pose/show_bbox setting: %s", exc)
        try:
            self.canvas.setShowPoseBBoxes(self._show_pose_bboxes)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating canvas pose bbox visibility: %s", exc)

    def toggle_pose_bbox_saving(self, checked: bool = False) -> None:
        """Toggle saving pose bounding boxes for YOLO pose inference."""
        self._save_pose_bbox = bool(checked)
        try:
            self.settings.setValue("pose/save_bbox", self._save_pose_bbox)
        except Exception as exc:
            logger.debug("Failed saving pose/save_bbox setting: %s", exc)

    def apply_ui_theme(self, theme_name: str, *, persist: bool = True) -> str:
        """Apply and optionally persist a UI theme, keeping theme menu checkmarks synced."""
        from annolid.gui.theme import apply_theme, normalize_theme_name

        normalized = normalize_theme_name(theme_name)
        if persist:
            manager = getattr(self, "settings_manager", None)
            if manager is not None and callable(getattr(manager, "set_theme", None)):
                manager.set_theme(normalized)
            else:
                try:
                    self.settings.setValue("ui/theme", normalized)
                    self.settings.sync()
                except Exception as exc:
                    logger.debug("Failed persisting ui/theme setting: %s", exc)
        try:
            app = QtWidgets.QApplication.instance()
            apply_theme(app, normalized, refresh=True)
        except Exception as exc:
            logger.debug("Failed applying UI theme %s: %s", normalized, exc)

        theme_actions = getattr(self, "_theme_actions", None)
        if isinstance(theme_actions, dict):
            for key, action in theme_actions.items():
                if isinstance(action, QtWidgets.QAction):
                    with QtCore.QSignalBlocker(action):
                        action.setChecked(key == normalized)
        return normalized

    def open_ai_model_settings(
        self, _checked: bool = False, *, initial_tab: Optional[str] = None
    ) -> bool:
        """Open AI Model & Agent Settings from the main window and sync active LLM panels."""
        _ = _checked
        from annolid.gui.widgets.llm_settings_dialog import LLMSettingsDialog
        from annolid.gui.widgets.provider_runtime_sync import (
            refresh_runtime_llm_settings,
        )
        from annolid.utils.llm_settings import load_llm_settings, save_llm_settings

        current = load_llm_settings()
        dialog = LLMSettingsDialog(self, settings=dict(current))
        if initial_tab:
            dialog.focus_tab(initial_tab)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return False

        updated = dialog.get_settings()
        save_llm_settings(updated)

        # Notify any live AI Chat or Caption widgets so their provider/model selectors refresh.
        ai_mgr = getattr(self, "ai_chat_manager", None)
        chat_widget = getattr(ai_mgr, "ai_chat_widget", None) or getattr(
            self, "ai_chat_widget", None
        )
        if chat_widget is not None:
            refresh_runtime_llm_settings(
                chat_widget,
                after_refresh=getattr(chat_widget, "_refresh_header_chips", None),
            )
        caption_widget = getattr(self, "caption_widget", None)
        if caption_widget is not None:
            refresh_runtime_llm_settings(caption_widget)

        bar = self.statusBar() if hasattr(self, "statusBar") else None
        if bar is not None:
            bar.showMessage(self.tr("AI Model & Agent settings updated."), 3000)
        return True

    def open_preferences_dialog(
        self, _checked: bool = False, *, initial_section: str = "general"
    ) -> bool:
        """Open the unified Annolid Preferences dialog."""
        _ = _checked
        from annolid.gui.widgets.preferences_dialog import PreferencesDialog

        dialog = PreferencesDialog(self, parent=self, initial_section=initial_section)
        return dialog.exec_() == QtWidgets.QDialog.Accepted

    def open_settings_profile_manager(
        self, _checked: bool = False, *, initial_workflow: Optional[str] = None
    ) -> None:
        """Open the Settings Profiles browser and manager dialog."""
        _ = _checked
        from annolid.gui.widgets.settings_profile_flow import (
            SettingsProfileManagerDialog,
        )

        dialog = SettingsProfileManagerDialog(
            self, parent=self, initial_workflow=initial_workflow
        )
        dialog.exec_()

    def _sync_window_from_settings(self) -> None:
        """Re-apply live UI state from persisted QSettings after Import or Reset."""
        from annolid.gui.managers.settings_manager import coerce_setting_bool

        settings = getattr(self, "settings", None)
        if settings is None:
            return

        theme = str(settings.value("ui/theme", "") or "")
        self.apply_ui_theme(theme, persist=False)

        agent_on = coerce_setting_bool(settings.value("ui/agent_mode", True), True)
        self._agent_mode_enabled = agent_on
        self._apply_agent_mode(agent_on)

        embed_on = coerce_setting_bool(
            settings.value("ui/show_embedding_search", False), False
        )
        self.toggle_embedding_search(embed_on)

        pose_edges = coerce_setting_bool(settings.value("pose/show_edges", True), True)
        self.toggle_pose_edges_display(pose_edges)
        pose_bbox = coerce_setting_bool(settings.value("pose/show_bbox", True), True)
        self.toggle_pose_bbox_display(pose_bbox)
        pose_save = coerce_setting_bool(settings.value("pose/save_bbox", True), True)
        self.toggle_pose_bbox_saving(pose_save)

        auto_save = coerce_setting_bool(settings.value("app/auto_save", False), False)
        cfg = getattr(self, "_config", None)
        if isinstance(cfg, dict):
            cfg["auto_save"] = auto_save
        save_auto_act = getattr(getattr(self, "actions", None), "saveAuto", None)
        if isinstance(save_auto_act, QtWidgets.QAction):
            with QtCore.QSignalBlocker(save_auto_act):
                save_auto_act.setChecked(auto_save)
        on_auto_save = getattr(self, "_on_auto_save_toggled", None)
        if callable(on_auto_save):
            try:
                on_auto_save(auto_save)
            except Exception as exc:
                logger.debug("Failed invoking auto-save toggle callback: %s", exc)

        zones_all = coerce_setting_bool(
            settings.value("zones/display_on_all_frames", True), True
        )
        self._display_zones_on_all_frames = zones_all
        zones_act = getattr(
            getattr(self, "actions", None), "displayZonesAllFrames", None
        )
        if isinstance(zones_act, QtWidgets.QAction):
            with QtCore.QSignalBlocker(zones_act):
                zones_act.setChecked(zones_all)

        set_cache = getattr(self, "setLargeImageCachePolicy", None)
        if callable(set_cache):
            try:
                raw_entries = settings.value("large_image_cache/max_entries", 24)
                raw_size_gb = settings.value("large_image_cache/max_size_gb", 8)
                set_cache(
                    max_entries=max(
                        1, int(raw_entries if raw_entries is not None else 24)
                    ),
                    max_size_gb=max(
                        1, int(raw_size_gb if raw_size_gb is not None else 8)
                    ),
                )
            except Exception as exc:
                logger.debug("Failed applying large-image cache settings: %s", exc)

        menu_ctrl = getattr(self, "menu_controller", None)
        actions_map = getattr(menu_ctrl, "_actions", None)
        if isinstance(actions_map, dict):
            for key, value in (
                ("toggle_agent_mode", agent_on),
                ("toggle_embedding_search", embed_on),
                ("toggle_pose_edges", pose_edges),
                ("toggle_pose_bbox_display", pose_bbox),
                ("toggle_pose_bbox_save", pose_save),
            ):
                act = actions_map.get(key)
                if isinstance(act, QtWidgets.QAction) and act.isCheckable():
                    with QtCore.QSignalBlocker(act):
                        act.setChecked(bool(value))

        flow_mgr = getattr(self, "optical_flow_manager", None)
        if flow_mgr is not None and callable(
            getattr(flow_mgr, "reload_settings", None)
        ):
            try:
                flow_mgr.reload_settings(reset_missing=True, refresh_overlay=True)
            except Exception as exc:
                logger.debug("Failed reloading optical flow settings: %s", exc)

        self._apply_timeline_dock_visibility(video_open=self._timeline_video_open())
