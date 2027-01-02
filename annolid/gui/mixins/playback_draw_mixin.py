from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets
import warnings

from annolid.core.media.video import PlaybackClock, compute_playback_interval_ms
from annolid.gui.large_image_modes import (
    is_tile_native_create_mode,
    large_image_draw_mode_label,
)
from annolid.gui.qt_compat import normalize_orientation
from annolid.gui.window_base import format_tool_button_text, utils
from annolid.utils.logger import logger


class PlaybackDrawMixin:
    """Playback controls, draw-mode actions, and tool panel population."""

    def segmentAnything(
        self,
    ):
        self.toggleDrawMode(False, createMode="polygonSAM")
        self.canvas.loadSamPredictor()
        if not getattr(self.canvas, "sam_predictor", None):
            error = getattr(self.canvas, "_sam_last_load_error", None)
            if error == "missing_dependency":
                QtWidgets.QMessageBox.information(
                    self,
                    "Segment Anything not installed",
                    "Install Segment Anything first:\n\n"
                    "  pip install git+https://github.com/facebookresearch/segment-anything.git",
                )
            elif error == "no_pixmap":
                QtWidgets.QMessageBox.information(
                    self,
                    "No image loaded",
                    "Open an image first, then enable Segment Anything.",
                )
            else:
                QtWidgets.QMessageBox.information(
                    self,
                    "Segment Anything unavailable",
                    "SAM predictor was not initialized.",
                )
            self.toggleDrawMode(True)

    def populateModeActions(self):
        tool, menu = self.actions.tool, self.actions.menu
        rec_widget = getattr(self, "recording_widget", None)
        rec_action = getattr(rec_widget, "record_action", None)
        rec_menu = getattr(self, "recording_menu", None)
        self.tools.clear()
        self.tools.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tools.setIconSize(QtCore.QSize(32, 32))
        for item in tool:
            if item is None:
                self.tools.addSeparator()
                continue
            if isinstance(item, QtWidgets.QWidgetAction):
                self.tools.addAction(item)
                continue
            if hasattr(item, "menuAction") and not isinstance(item, QtWidgets.QAction):
                self.tools.addAction(item.menuAction())
                continue
            if isinstance(item, QtWidgets.QAction):
                if item is rec_action and getattr(rec_widget, "is_recording", False):
                    stacked = item.iconText() or format_tool_button_text(item.text())
                else:
                    stacked = format_tool_button_text(item.text())
                try:
                    item.setIconText(stacked)
                except (RuntimeError, TypeError, AttributeError):
                    logger.debug(
                        "Failed to set stacked icon text on toolbar action",
                        exc_info=True,
                    )
                widget_action = self.tools.add_stacked_action(
                    item,
                    stacked,
                    width=58,
                    min_height=68,
                    icon_size=QtCore.QSize(32, 32),
                )
                if item is rec_action and rec_widget is not None:
                    btn = self.tools.widgetForAction(widget_action)
                    if btn is not None:
                        rec_widget.attach_toolbar_button(btn, rec_menu)
                continue
            self.tools.addAction(item)
        kp_action = getattr(self, "toggle_keypoint_sequence_action", None)
        if kp_action is not None and kp_action not in tool:
            try:
                self.tools.add_stacked_action(
                    kp_action,
                    "Keypoint\nSequence",
                    width=58,
                    min_height=68,
                    icon_size=QtCore.QSize(32, 32),
                )
            except Exception:
                self.tools.addAction(kp_action)
        self.canvas.menus[0].clear()
        utils.addActions(self.canvas.menus[0], menu)
        self.menus.edit.clear()
        actions = (
            self.actions.createMode,
            self.actions.createRectangleMode,
            getattr(self.actions, "createOrientedRectangleMode", None),
            self.actions.createCircleMode,
            getattr(self.actions, "createCircle3PMode", None),
            self.actions.createLineMode,
            self.actions.createPointMode,
            self.actions.createLineStripMode,
            self.actions.editMode,
        )
        utils.addActions(
            self.menus.edit,
            tuple(a for a in actions if a is not None) + self.actions.editMenu,
        )

    def scrollRequest(self, delta, orientation):
        orientation = normalize_orientation(orientation)
        units = -delta * 0.1
        bar = self.scrollBars.get(orientation)
        if bar is None:
            logger.debug(
                "Ignoring scroll request with unknown orientation: %r", orientation
            )
            return
        value = bar.value() + bar.singleStep() * units
        self.setScroll(orientation, value)

    def resetState(self, *, clear_trails: bool = True):
        cancel_vis = getattr(self, "_cancel_pending_shape_visibility_apply", None)
        if callable(cancel_vis):
            cancel_vis()
        had_large_image = (
            getattr(self, "large_image_backend", None) is not None
            or getattr(self, "_active_image_view", "canvas") != "canvas"
        )
        previous_backend = getattr(self, "large_image_backend", None)
        self.labelList.clear()
        self.image = QtGui.QImage()
        self.filename = None
        self.imagePath = None
        self.imageData = None
        self.labelFile = None
        self.otherData = None
        self.large_image_backend = None
        self._active_image_view = "canvas"
        self._large_image_surface_reason = ""
        self._selected_viewer_layer_id = None
        cancel_large_opt = getattr(self, "_cancelLargeImageOptimization", None)
        if callable(cancel_large_opt):
            try:
                cancel_large_opt(wait_ms=100)
            except Exception as exc:
                logger.debug(
                    "Failed cancelling large-image optimization in resetState: %s",
                    exc,
                )
        clear_stack_nav = getattr(self, "_clear_large_image_stack_navigation", None)
        if callable(clear_stack_nav):
            try:
                clear_stack_nav()
            except Exception as exc:
                logger.debug(
                    "Failed clearing large-image stack navigation in resetState: %s",
                    exc,
                )
        set_docks_active = getattr(self, "setLargeImageDocksActive", None)
        if had_large_image and callable(set_docks_active):
            try:
                set_docks_active(False)
            except Exception as exc:
                logger.debug(
                    "Failed deactivating large-image docks in resetState: %s", exc
                )
        if had_large_image and getattr(self, "large_image_view", None) is not None:
            self.large_image_view.clear()
        if previous_backend is not None:
            close_fn = getattr(previous_backend, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.debug(
                        "Failed closing large-image backend in resetState: %s", exc
                    )
        if hasattr(self, "_refreshVectorOverlayDock"):
            self._refreshVectorOverlayDock()
        sync_large_doc = getattr(self, "_syncLargeImageDocument", None)
        if had_large_image and callable(sync_large_doc):
            try:
                sync_large_doc()
            except Exception as exc:
                logger.debug(
                    "Failed syncing large-image document in resetState: %s", exc
                )
        viewer_stack = getattr(self, "_viewer_stack", None)
        canvas = getattr(self, "canvas", None)
        if (
            viewer_stack is not None
            and canvas is not None
            and viewer_stack.currentWidget() is not canvas
        ):
            viewer_stack.setCurrentWidget(canvas)
        if canvas is not None:
            for attr, args in (
                ("setEditMaskTool", (None,)),
                ("clearEditMask", ()),
                ("setFrameComparePixmap", (None,)),
            ):
                fn = getattr(canvas, attr, None)
                if callable(fn):
                    try:
                        fn(*args)
                    except (RuntimeError, TypeError, AttributeError):
                        pass
        try:
            self.canvas.resetState(clear_trails=clear_trails)
        except TypeError:
            self.canvas.resetState()

    def _get_playback_clock(self) -> PlaybackClock:
        clock = getattr(self, "_playback_clock", None)
        if clock is None:
            from annolid.utils.audio_playback import get_audio_playback_elapsed_sec

            clock = PlaybackClock(
                audio_elapsed_fn=lambda gen: get_audio_playback_elapsed_sec(
                    expected_generation=gen
                )
            )
            self._playback_clock = clock
        return clock

    def _anchor_playback_clock(
        self, frame_number: int | None = None, *, speed: float | None = None
    ) -> None:
        from annolid.utils.audio_playback import (
            current_playback_generation,
            is_audio_playing,
        )

        frame = (
            int(getattr(self, "frame_number", 0) or 0)
            if frame_number is None
            else int(frame_number)
        )
        effective_speed = (
            float(getattr(self, "_playback_speed", 1.0) or 1.0)
            if speed is None
            else float(speed)
        )
        pts_ms = None
        resolve_ts = getattr(self, "_resolve_frame_timestamp_ms", None)
        if callable(resolve_ts):
            try:
                pts_ms = resolve_ts(frame)
            except Exception:
                pts_ms = None
        if pts_ms is None:
            frame_loader = getattr(self, "frame_loader", None)
            get_cached_ts = getattr(frame_loader, "get_cached_timestamp", None)
            if callable(get_cached_ts):
                try:
                    pts_ms = get_cached_ts(frame)
                except Exception:
                    pts_ms = None
        if pts_ms is None:
            pts_ms = getattr(self, "current_frame_time_stamp", None)
        audio_gen = current_playback_generation() if is_audio_playing() else None
        self._get_playback_clock().anchor(
            frame,
            fps=getattr(self, "fps", 0.0),
            speed=effective_speed,
            pts_ms=pts_ms,
            audio_generation=audio_gen,
        )

    def _reset_playback_clock(self) -> None:
        clock = getattr(self, "_playback_clock", None)
        if clock is not None:
            clock.reset()

    def playVideo(self, isPlaying=False):
        self.isPlaying = bool(isPlaying)
        timer = getattr(self, "timer", None)
        if self.video_loader is None:
            self._reset_playback_clock()
            if (
                hasattr(self, "_has_large_image_page_navigation")
                and self._has_large_image_page_navigation()
            ):
                if self.isPlaying:
                    if timer is None:
                        timer = QtCore.QTimer(self)
                        timer.timeout.connect(self.openNextImg)
                        self.timer = timer
                    if not timer.isActive():
                        interval_ms = compute_playback_interval_ms(
                            getattr(self, "fps", 0.0),
                            getattr(self, "_playback_speed", 1.0),
                            min_ms=30,
                            default_ms=120,
                        )
                        timer.start(interval_ms)
                else:
                    if timer is not None and timer.isActive():
                        timer.stop()
                if hasattr(self, "_set_play_button_state"):
                    self._set_play_button_state(self.isPlaying)
                return
            if timer is not None and timer.isActive():
                timer.stop()
            self.isPlaying = False
            if hasattr(self, "_set_play_button_state"):
                self._set_play_button_state(False)
            return

        if self.isPlaying:
            if timer is None:
                timer = QtCore.QTimer(self)
                timer.timeout.connect(self.openNextImg)
                self.timer = timer
            if not timer.isActive():
                num_frames = getattr(self, "num_frames", None)
                try:
                    total_frames = int(num_frames) if num_frames is not None else 0
                except (TypeError, ValueError):
                    total_frames = 0
                current_frame = int(getattr(self, "frame_number", 0) or 0)
                if total_frames > 1 and current_frame >= total_frames - 1:
                    set_frame = getattr(self, "set_frame_number", None)
                    if callable(set_frame):
                        prev_suppress = bool(
                            getattr(self, "_suppress_audio_seek", False)
                        )
                        self._suppress_audio_seek = True
                        try:
                            set_frame(0)
                        finally:
                            self._suppress_audio_seek = prev_suppress
                    else:
                        self.frame_number = 0
                    if int(getattr(self, "frame_number", 0) or 0) >= total_frames - 1:
                        self.isPlaying = False
                        self._reset_playback_clock()
                        if hasattr(self, "_set_play_button_state"):
                            self._set_play_button_state(False)
                        return
                if hasattr(self, "_play_synchronized_video_audio"):
                    self._play_synchronized_video_audio(
                        self.frame_number, ensure_ready=True
                    )
                else:
                    audio_loader = self._active_audio_loader(ensure_ready=True)
                    if audio_loader:
                        audio_loader.play(start_frame=self.frame_number)
                self._anchor_playback_clock(self.frame_number)
                interval_ms = compute_playback_interval_ms(
                    self.fps,
                    getattr(self, "_playback_speed", 1.0),
                    min_ms=5,
                    default_ms=20,
                )
                timer.start(interval_ms)
        else:
            if timer is not None and timer.isActive():
                timer.stop()
            self._reset_playback_clock()
            if hasattr(self, "_stop_synchronized_video_audio"):
                self._stop_synchronized_video_audio()
            else:
                audio_loader = self._active_audio_loader()
                if audio_loader:
                    audio_loader.stop()
        if hasattr(self, "_set_play_button_state"):
            self._set_play_button_state(self.isPlaying)

    def startPlaying(self):
        self.playVideo(isPlaying=True)

    def stopPlaying(self):
        self.playVideo(isPlaying=False)

    def toggleDrawMode(self, edit=True, createMode="polygon"):
        draw_actions = {
            "polygon": getattr(self.actions, "createMode", None),
            "rectangle": getattr(self.actions, "createRectangleMode", None),
            "oriented_rectangle": getattr(
                self.actions, "createOrientedRectangleMode", None
            ),
            "circle": getattr(self.actions, "createCircleMode", None),
            "circle_3p": getattr(self.actions, "createCircle3PMode", None),
            "point": getattr(self.actions, "createPointMode", None),
            "line": getattr(self.actions, "createLineMode", None),
            "linestrip": getattr(self.actions, "createLineStripMode", None),
            "ai_polygon": getattr(self.actions, "createAiPolygonMode", None),
            "ai_mask": getattr(self.actions, "createAiMaskMode", None),
            "grounding_sam": getattr(self.actions, "createGroundingSAMMode", None),
            "polygonSAM": getattr(self, "createPolygonSAMMode", None),
        }
        large_image_view = getattr(self, "large_image_view", None)
        use_native_tiled_creation = bool(
            getattr(self, "_active_image_view", "canvas") == "tiled"
            and large_image_view is not None
            and bool(edit) is False
            and is_tile_native_create_mode(createMode)
        )
        if (
            not bool(edit)
            and getattr(self, "_active_image_view", "canvas") == "tiled"
            and not use_native_tiled_creation
            and hasattr(self, "activateLargeImageCanvasEditMode")
        ):
            try:
                reason = self.tr("%s tool") % large_image_draw_mode_label(createMode)
                self.activateLargeImageCanvasEditMode(reason=reason)
            except Exception:
                logger.debug(
                    "Failed to switch large-image editing to canvas preview.",
                    exc_info=True,
                )

        if (
            getattr(self, "canvas", None) is not None
            and hasattr(self.canvas, "cancelCurrentDrawing")
            and (
                bool(edit)
                or (
                    not bool(edit)
                    and getattr(self.canvas, "createMode", None) != createMode
                )
            )
        ):
            self.canvas.cancelCurrentDrawing(clear_sam_mask=True)

        self.canvas.setEditing(bool(edit))
        if not edit:
            self.canvas.createMode = createMode
        if large_image_view is not None and hasattr(large_image_view, "setEditing"):
            large_image_view.setEditing(bool(edit))
            if not edit:
                large_image_view.createMode = createMode

        if edit:
            for action in draw_actions.values():
                if action is not None:
                    action.setEnabled(True)
            if getattr(self.actions, "editMode", None) is not None:
                self.actions.editMode.setEnabled(False)
        else:
            for mode, action in draw_actions.items():
                if action is not None:
                    action.setEnabled(createMode != mode)
            if getattr(self.actions, "editMode", None) is not None:
                self.actions.editMode.setEnabled(True)

        update_polygon_actions = getattr(
            self, "_update_polygon_tool_action_state", None
        )
        if callable(update_polygon_actions):
            update_polygon_actions()
        self._sync_draw_mode_action_checks(edit=bool(edit), createMode=str(createMode))
        if not edit and createMode in ("ai_polygon", "ai_mask"):
            try:
                model_name = ""
                if hasattr(self, "_selectAiModelComboBox"):
                    model_name = self._selectAiModelComboBox.currentText()
                custom_models = None
                if hasattr(self, "ai_model_manager"):
                    custom_models = getattr(
                        self.ai_model_manager, "custom_model_names", None
                    )
                if getattr(self, "canvas", None) is not None and hasattr(
                    self.canvas, "initializeAiModel"
                ):
                    self.canvas.initializeAiModel(
                        name=model_name,
                        _custom_ai_models=custom_models,
                    )
            except Exception:
                logger.debug(
                    "Failed to initialize AI model for draw mode.", exc_info=True
                )

    def _setup_drawing_mode_actions(self) -> None:
        if getattr(self, "_draw_mode_actions_initialized", False):
            return
        self._draw_mode_actions_initialized = True

        group = QtWidgets.QActionGroup(self)
        group.setExclusive(True)
        self._draw_mode_action_group = group

        def _safe_disconnect(action: QtWidgets.QAction) -> None:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=RuntimeWarning,
                    message=r".*Failed to disconnect.*",
                )
                for sig in ("triggered", "toggled"):
                    try:
                        getattr(action, sig).disconnect()
                    except (RuntimeError, TypeError, AttributeError):
                        logger.debug(
                            "No existing %s connection to disconnect on draw-mode action",
                            sig,
                        )

        def _wire(action: QtWidgets.QAction, *, edit: bool, mode: str) -> None:
            if action is None:
                return
            action.setCheckable(True)
            group.addAction(action)
            _safe_disconnect(action)

            def _on_toggled(checked: bool) -> None:
                if not checked:
                    return
                if edit:
                    self.toggleDrawMode(True, createMode="polygon")
                    return
                if mode == "polygonSAM":
                    self.segmentAnything()
                    return
                self.toggleDrawMode(False, createMode=mode)

            action.toggled.connect(_on_toggled)

        _wire(getattr(self.actions, "editMode", None), edit=True, mode="edit")
        _wire(getattr(self.actions, "createMode", None), edit=False, mode="polygon")
        _wire(
            getattr(self.actions, "createRectangleMode", None),
            edit=False,
            mode="rectangle",
        )
        _wire(
            getattr(self.actions, "createOrientedRectangleMode", None),
            edit=False,
            mode="oriented_rectangle",
        )
        _wire(
            getattr(self.actions, "createCircleMode", None), edit=False, mode="circle"
        )
        _wire(
            getattr(self.actions, "createCircle3PMode", None),
            edit=False,
            mode="circle_3p",
        )
        _wire(getattr(self.actions, "createLineMode", None), edit=False, mode="line")
        _wire(getattr(self.actions, "createPointMode", None), edit=False, mode="point")
        _wire(
            getattr(self.actions, "createLineStripMode", None),
            edit=False,
            mode="linestrip",
        )
        _wire(
            getattr(self.actions, "createAiPolygonMode", None),
            edit=False,
            mode="ai_polygon",
        )
        _wire(
            getattr(self.actions, "createAiMaskMode", None),
            edit=False,
            mode="ai_mask",
        )
        _wire(
            getattr(self.actions, "createGroundingSAMMode", None),
            edit=False,
            mode="grounding_sam",
        )
        _wire(
            getattr(self, "createPolygonSAMMode", None), edit=False, mode="polygonSAM"
        )

        try:
            if getattr(self.actions, "editMode", None) is not None:
                self.actions.editMode.setChecked(True)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed to set initial editMode checked state",
                exc_info=True,
            )

    def _sync_draw_mode_action_checks(self, *, edit: bool, createMode: str) -> None:
        actions = {
            "edit": getattr(self.actions, "editMode", None),
            "polygon": getattr(self.actions, "createMode", None),
            "rectangle": getattr(self.actions, "createRectangleMode", None),
            "oriented_rectangle": getattr(
                self.actions, "createOrientedRectangleMode", None
            ),
            "circle": getattr(self.actions, "createCircleMode", None),
            "circle_3p": getattr(self.actions, "createCircle3PMode", None),
            "line": getattr(self.actions, "createLineMode", None),
            "point": getattr(self.actions, "createPointMode", None),
            "linestrip": getattr(self.actions, "createLineStripMode", None),
            "ai_polygon": getattr(self.actions, "createAiPolygonMode", None),
            "ai_mask": getattr(self.actions, "createAiMaskMode", None),
            "grounding_sam": getattr(self.actions, "createGroundingSAMMode", None),
            "polygonSAM": getattr(self, "createPolygonSAMMode", None),
        }

        target = "edit" if edit else createMode
        for key, action in actions.items():
            if action is None or not action.isCheckable():
                continue
            should = key == target
            if action.isChecked() == should:
                continue
            action.blockSignals(True)
            try:
                action.setChecked(should)
            finally:
                action.blockSignals(False)
