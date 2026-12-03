from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.large_image_modes import large_image_draw_mode_label
from annolid.gui.qt_compat import normalize_orientation
from annolid.utils.annotation_compat import newAction
from annolid.utils.logger import logger


class WindowLayoutMixin:
    """Action/shortcut construction, zoom/viewport controls, and dock/statusbar layout."""

    def _mk_action(
        self,
        text: str,
        slot=None,
        *,
        checkable: bool = False,
        checked: bool = False,
        enabled: bool = True,
        shortcut=None,
    ) -> QtWidgets.QAction:
        return newAction(
            self,
            text,
            slot=slot,
            shortcut=shortcut,
            checkable=checkable,
            checked=checked,
            enabled=enabled,
        )

    def _init_actions(self) -> None:
        self.actions.open = self._mk_action(
            self.tr("Open"),
            getattr(self, "openFile", None),
            shortcut=self._shortcut("open"),
        )
        self.actions.open.setIcon(self._icon("open_file.svg"))
        self.actions.openDir = self._mk_action(
            self.tr("Open Dir"),
            getattr(self, "openDir", None),
            shortcut=self._shortcut("open_dir"),
        )
        self.actions.openDir.setIcon(self._icon("open_folder.svg"))
        self.actions.close = self._mk_action(
            self.tr("Close"),
            getattr(self, "closeFile", None),
            shortcut=self._shortcut("close"),
        )
        self.actions.close.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_DialogCloseButton)
        )
        self.actions.openVideo = self._mk_action(
            self.tr("Open Video"),
            shortcut=self._shortcut("open_video"),
        )
        self.actions.openVideo.setIcon(self._icon("open_video.png"))
        self.actions.openNextImg = self._mk_action(
            self.tr("Next Image"),
            getattr(self, "openNextImg", None),
            shortcut=self._shortcut("open_next"),
        )
        self.actions.openNextImg.setIcon(self._icon("next_frame.svg"))
        self.actions.openPrevImg = self._mk_action(
            self.tr("Prev Image"),
            getattr(self, "openPrevImg", None),
            shortcut=self._shortcut("open_prev"),
        )
        self.actions.openPrevImg.setIcon(self._icon("prev_frame.svg"))
        self.actions.save = self._mk_action(
            self.tr("Save"),
            getattr(self, "saveFile", None),
            shortcut=self._shortcut("save"),
        )
        self.actions.save.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_DialogSaveButton)
        )
        self.actions.saveAs = self._mk_action(
            self.tr("Save As"),
            getattr(self, "saveFileAs", None),
            shortcut=self._shortcut("save_as"),
        )
        self.actions.saveAuto = self._mk_action(
            self.tr("Auto Save"),
            checkable=True,
            checked=bool(self._config.get("auto_save", True)),
            enabled=True,
            shortcut=self._shortcut("toggle_auto_save"),
        )
        if hasattr(self, "_on_auto_save_toggled"):
            try:
                self.actions.saveAuto.toggled.connect(self._on_auto_save_toggled)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed connecting saveAuto toggled signal: %s", exc)
        self.actions.keepPrevMode = self._mk_action(
            self.tr("Keep Prev"),
            self.toggleKeepPrevMode,
            checkable=True,
            checked=bool(self._config.get("keep_prev", False)),
            shortcut=self._shortcut("toggle_keep_prev_mode"),
        )
        self.actions.keepPrevMode.setIcon(self._icon("keep_prev.svg"))
        self.actions.displayZonesAllFrames = self._mk_action(
            self.tr("Show Zones On All Frames"),
            self.toggleDisplayZonesOnAllFrames,
            checkable=True,
            checked=bool(getattr(self, "_display_zones_on_all_frames", True)),
        )
        self.actions.zoomIn = self._mk_action(
            self.tr("Zoom In"),
            lambda: self._step_zoom(+10),
            shortcut=self._shortcut("zoom_in"),
        )
        self.actions.zoomIn.setIcon(self._icon("zoom_in.svg"))
        self.actions.zoomOut = self._mk_action(
            self.tr("Zoom Out"),
            lambda: self._step_zoom(-10),
            shortcut=self._shortcut("zoom_out"),
        )
        self.actions.zoomOut.setIcon(self._icon("zoom_out.svg"))
        self.actions.zoomOrg = self._mk_action(
            self.tr("Original Size"),
            self.setZoomToOriginal,
            shortcut=self._shortcut("zoom_to_original"),
        )
        self.actions.zoomOrg.setIcon(self._icon("zoom_original.svg"))
        self.actions.fitWindow = self._mk_action(
            self.tr("Fit Window"),
            self.setFitWindow,
            checkable=True,
            checked=True,
            shortcut=self._shortcut("fit_window"),
        )
        self.actions.fitWindow.setIcon(self._icon("fit_window.svg"))
        self.actions.fitWidth = self._mk_action(
            self.tr("Fit Width"),
            self.setFitWidth,
            checkable=True,
            checked=False,
            shortcut=self._shortcut("fit_width"),
        )
        self.actions.fitWidth.setIcon(self._icon("fit_width.svg"))
        self.actions.fitSelection = self._mk_action(
            self.tr("Fit to Selection"),
            self.fitSelection,
            shortcut=self._shortcut("fit_selection"),
            enabled=False,
        )
        self.actions.fitSelection.setIcon(self._icon("fit_window.svg"))
        self.actions.brightnessContrast = self._mk_action(
            self.tr("Brightness/Contrast"),
            self.brightnessContrast,
        )
        self.actions.brightnessContrast.setIcon(self._icon("contrast.svg"))
        self.actions.deleteFile = self._mk_action(
            self.tr("Delete File"),
            getattr(self, "deleteFile", None),
            shortcut=self._shortcut("delete_file"),
        )
        self.actions.deleteFile.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_TrashIcon)
        )
        self.actions.editLabel = self._mk_action(
            self.tr("Edit Label"),
            getattr(self, "editLabel", None),
            shortcut=self._shortcut("edit_label"),
            enabled=False,
        )
        self.actions.editLabel.setIcon(self._icon("edit_polygons.svg"))
        self.actions.toggleLockShapes = self._mk_action(
            self.tr("Lock / Unlock Shape"),
            getattr(self, "toggleLockSelectedShapes", None),
            shortcut=self._shortcut("lock_shape"),
            enabled=False,
        )
        self.actions.toggleLockShapes.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_DialogApplyButton)
        )
        self.actions.copyShapes = self._mk_action(
            self.tr("Copy Polygons"),
            getattr(self, "copySelectedShapes", None),
            shortcut=self._shortcut("copy_polygon"),
            enabled=False,
        )
        self.actions.copyShapes.setIcon(self._icon("duplicate_polygons.svg"))
        self.actions.pasteShapes = self._mk_action(
            self.tr("Paste Polygons"),
            getattr(self, "pasteSelectedShapes", None),
            shortcut=self._shortcut("paste_polygon"),
            enabled=False,
        )
        self.actions.pasteShapes.setIcon(self._icon("duplicate_polygons.svg"))
        self.actions.selectAllShapes = self._mk_action(
            self.tr("Select All Shapes"),
            getattr(self, "selectAllShapes", None),
            shortcut=self._shortcut("select_all_shapes"),
            enabled=False,
        )
        self.actions.deleteShapes = self._mk_action(
            self.tr("Delete Polygons"),
            self.deleteSelectedShapes,
            shortcut=self._shortcut("delete_polygon"),
        )
        self.actions.deleteShapes.setIcon(self._icon("delete_polygons.svg"))
        self.actions.deleteShapes.setEnabled(False)
        self.actions.duplicateShapes = self._mk_action(
            self.tr("Duplicate Polygons"),
            self.duplicateSelectedShapes,
            shortcut=self._shortcut("duplicate_polygon"),
        )
        self.actions.duplicateShapes.setIcon(self._icon("duplicate_polygons.svg"))
        self.actions.duplicateShapes.setEnabled(False)
        self.actions.mergeShapes = self._mk_action(
            self.tr("Merge Selected Shapes"),
            getattr(self, "mergeSelectedShapes", None),
        )
        self.actions.mergeShapes.setIcon(self._icon("edit_polygons.svg"))
        self.actions.mergeShapes.setEnabled(False)
        self.actions.startAdjoiningPolygon = self._mk_action(
            self.tr("Start Adjoining Polygon"),
            getattr(self, "startAdjoiningPolygonFromSelection", None),
        )
        self.actions.startAdjoiningPolygon.setIcon(self._icon("duplicate_polygons.svg"))
        self.actions.startAdjoiningPolygon.setEnabled(False)
        self.actions.inferPagePolygons = self._mk_action(
            self.tr("Infer Page Polygons"),
            getattr(self, "inferCurrentLargeImagePagePolygons", None),
        )
        self.actions.inferPagePolygons.setIcon(self._icon("duplicate_polygons.svg"))
        self.actions.inferPagePolygons.setEnabled(False)
        self.actions.collapsePolygons = self._mk_action(
            self.tr("Collapse Selected Polygons"),
            getattr(self, "collapseSelectedPolygons", None),
        )
        self.actions.collapsePolygons.setIcon(self._icon("delete_polygons.svg"))
        self.actions.collapsePolygons.setEnabled(False)
        self.actions.restorePolygons = self._mk_action(
            self.tr("Restore Selected Polygons"),
            getattr(self, "restoreSelectedPolygons", None),
        )
        self.actions.restorePolygons.setIcon(self._icon("undo.svg"))
        self.actions.restorePolygons.setEnabled(False)
        self.actions.addPointToEdge = self._mk_action(
            self.tr("Add Point to Edge"),
            getattr(self, "addPointToEdgeAction", None),
            shortcut=self._shortcut("add_point_to_edge"),
            enabled=False,
        )
        self.actions.removePoint = self._mk_action(
            self.tr("Remove Point"),
            getattr(self, "removeSelectedPoint", None),
            shortcut=self._shortcut("remove_selected_point"),
        )
        self.actions.undo = self._mk_action(
            self.tr("Undo"),
            self.undoShapeEdit,
            shortcut=self._shortcut("undo"),
        )
        self.actions.undo.setIcon(self._icon("undo.svg"))
        self.actions.redo = self._mk_action(
            self.tr("Redo"),
            self.redoShapeEdit,
            shortcut=self._shortcut("redo"),
            enabled=False,
        )
        self.actions.undoLastPoint = self._mk_action(
            self.tr("Undo Last Point"),
            getattr(self, "undoLastPointAction", None),
            enabled=False,
        )
        self.actions.showAllPolygons = self._mk_action(
            self.tr("Show All Shapes"),
            getattr(self, "showAllShapes", None),
            shortcut=self._shortcut("show_all_polygons"),
        )
        self.actions.hideAllPolygons = self._mk_action(
            self.tr("Hide All Shapes"),
            getattr(self, "hideAllShapes", None),
            shortcut=self._shortcut("hide_all_polygons"),
        )
        self.actions.toggleAllPolygons = self._mk_action(
            self.tr("Toggle All Shapes"),
            getattr(self, "toggleAllShapes", None),
            shortcut=self._shortcut("toggle_all_polygons"),
        )
        canvas_cfg = self._config.get("canvas") or {}
        self.actions.toggleShowLabelNames = self._mk_action(
            self.tr("Show Labels on Canvas"),
            getattr(self, "toggleShowLabelNames", None),
            checkable=True,
            checked=bool(canvas_cfg.get("show_label_names", True)),
        )
        self.actions.toggleShowBehaviorOverlay = self._mk_action(
            self.tr("Show Behavior Overlay"),
            getattr(self, "toggleShowBehaviorOverlay", None),
            checkable=True,
            checked=bool(canvas_cfg.get("show_behavior_overlay", True)),
        )
        self.actions.toggleAllowPointsOutsideImage = self._mk_action(
            self.tr("Allow Points Outside Image"),
            getattr(self, "toggleAllowPointsOutsideImage", None),
            checkable=True,
            checked=bool(canvas_cfg.get("allow_points_outside_image", False)),
        )

        self.actions.createMode = self._mk_action(
            self.tr("Create Polygons"),
            checkable=True,
            shortcut=self._shortcut("create_polygon"),
        )
        self.actions.createMode.setIcon(self._icon("create_polygons.svg"))
        self.actions.createRectangleMode = self._mk_action(
            self.tr("Rectangle"),
            checkable=True,
            shortcut=self._shortcut("create_rectangle"),
        )
        self.actions.createRectangleMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_FileDialogDetailedView)
        )
        self.actions.createOrientedRectangleMode = self._mk_action(
            self.tr("Oriented Rectangle"),
            checkable=True,
            shortcut=self._shortcut("create_oriented_rectangle"),
        )
        self.actions.createOrientedRectangleMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_FileDialogDetailedView)
        )
        self.actions.createCircleMode = self._mk_action(
            self.tr("Circle"),
            checkable=True,
            shortcut=self._shortcut("create_circle"),
        )
        self.actions.createCircleMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_BrowserReload)
        )
        self.actions.createCircle3PMode = self._mk_action(
            self.tr("Circle (3-Point)"),
            checkable=True,
            shortcut=self._shortcut("create_circle_3p"),
        )
        self.actions.createCircle3PMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_BrowserReload)
        )
        self.actions.createLineMode = self._mk_action(
            self.tr("Line"),
            checkable=True,
            shortcut=self._shortcut("create_line"),
        )
        self.actions.createLineMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_ArrowRight)
        )
        self.actions.createPointMode = self._mk_action(
            self.tr("Point"),
            checkable=True,
            shortcut=self._shortcut("create_point"),
        )
        self.actions.createPointMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_DialogApplyButton)
        )
        self.actions.createLineStripMode = self._mk_action(
            self.tr("Line Strip"),
            checkable=True,
            shortcut=self._shortcut("create_linestrip"),
        )
        self.actions.createLineStripMode.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.SP_MediaSeekForward)
        )
        self.actions.createAiPolygonMode = self._mk_action(
            self.tr("AI Polygon"), checkable=True, enabled=False
        )
        self.actions.createAiPolygonMode.setIcon(self._icon("ai_polygons.svg"))
        self.actions.createAiMaskMode = self._mk_action(
            self.tr("AI Mask"), checkable=True, enabled=False
        )
        self.actions.createAiMaskMode.setIcon(self._icon("ai_polygons.svg"))
        self.actions.editMode = self._mk_action(
            self.tr("Edit Polygons"),
            checkable=True,
            shortcut=self._shortcut("edit_polygon"),
        )
        self.actions.editMode.setIcon(self._icon("edit_polygons.svg"))
        self.actions.editMode.setChecked(True)

        self.actions.tool = (
            self.actions.open,
            self.actions.openDir,
            self.actions.openPrevImg,
            self.actions.openNextImg,
            self.actions.fitWindow,
            self.actions.fitWidth,
            self.actions.zoomOut,
            self.actions.zoomIn,
            self.actions.zoomOrg,
            self.actions.brightnessContrast,
            self.actions.keepPrevMode,
            self.actions.save,
        )
        self.actions.menu = (
            self.actions.createMode,
            self.actions.createRectangleMode,
            self.actions.createOrientedRectangleMode,
            self.actions.createCircleMode,
            self.actions.createCircle3PMode,
            self.actions.createLineMode,
            self.actions.createPointMode,
            self.actions.createLineStripMode,
            None,
            self.actions.createAiPolygonMode,
            self.actions.createAiMaskMode,
        )
        self.actions.editMenu = (
            None,
            self.actions.editLabel,
            self.actions.toggleLockShapes,
            self.actions.fitSelection,
            None,
            self.actions.copyShapes,
            self.actions.pasteShapes,
            self.actions.duplicateShapes,
            self.actions.deleteShapes,
            self.actions.selectAllShapes,
            None,
            self.actions.undo,
            self.actions.redo,
            self.actions.undoLastPoint,
            self.actions.addPointToEdge,
            self.actions.removePoint,
            self.actions.mergeShapes,
            self.actions.inferPagePolygons,
            self.actions.collapsePolygons,
            self.actions.restorePolygons,
        )
        self.actions.onShapesPresent = (
            self.actions.save,
            self.actions.saveAs,
            self.actions.deleteFile,
        )

    def _shortcut(self, key: str):
        shortcuts = self._config.get("shortcuts", {}) or {}
        if key in shortcuts and shortcuts.get(key):
            return shortcuts.get(key)
        defaults = {
            # Qt handles Ctrl/Cmd platform mapping for standard Save.
            "save": QtGui.QKeySequence.Save,
            "save_as": QtGui.QKeySequence.SaveAs,
            "toggle_auto_save": "Ctrl+Alt+S",
            "toggle_keypoint_sequence": "Ctrl+Shift+K",
            "create_polygon": "Ctrl+N",
            "create_rectangle": "Ctrl+R",
            "create_point": "Ctrl+I",
            "edit_polygon": "Ctrl+J",
            "edit_label": "Ctrl+E",
            "delete_polygon": "Delete",
            "duplicate_polygon": "Ctrl+D",
            "copy_polygon": "Ctrl+C",
            "paste_polygon": "Ctrl+V",
            "select_all_shapes": "Ctrl+A",
            "lock_shape": "Ctrl+Shift+L",
            "fit_selection": "Ctrl+Shift+G",
            "undo": "Ctrl+Z",
            "redo": QtGui.QKeySequence.Redo,
            "add_point_to_edge": "Ctrl+Shift+P",
            "toggle_all_polygons": "T",
        }
        return defaults.get(key)

    def _icon(self, filename: str) -> QtGui.QIcon:
        path = self._icons_dir / filename
        if path.exists():
            return QtGui.QIcon(str(path))
        return QtGui.QIcon()

    def setScroll(self, orientation, value: int) -> None:
        bars = getattr(self, "scrollBars", None)
        if not isinstance(bars, dict):
            return
        orientation = normalize_orientation(orientation)
        bar = bars.get(orientation)
        if bar is not None:
            bar.setValue(int(value))

    def setZoom(self, value: int) -> None:
        self.zoomWidget.setValue(int(value))

    def _on_zoom_changed(self, _value: int) -> None:
        self.zoomMode = self.MANUAL_ZOOM

    def _step_zoom(self, delta: int) -> None:
        self.setZoom(max(1, min(1000, self.zoomWidget.value() + int(delta))))
        if self._apply_threejs_toolbar_zoom(delta):
            return
        if self._has_renderable_image() and hasattr(self, "paintCanvas"):
            self.paintCanvas()

    def _sync_scroll_area_layout(self) -> None:
        scroll_area = getattr(self, "_main_scroll_area", None)
        if scroll_area is None:
            return
        try:
            stack = getattr(self, "_viewer_stack", None)
            if stack is not None:
                stack.updateGeometry()
            scroll_area.updateGeometry()
            layout = scroll_area.layout()
            if layout is not None:
                layout.activate()
            QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.LayoutRequest)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed syncing viewer scroll-area layout geometry: %s", exc)

    def zoomRequest(self, delta: int, pos) -> None:
        step = 10 if delta > 0 else -10
        canvas = getattr(self, "canvas", None)
        bars = getattr(self, "scrollBars", None)
        h_bar = bars.get(QtCore.Qt.Horizontal) if isinstance(bars, dict) else None
        v_bar = bars.get(QtCore.Qt.Vertical) if isinstance(bars, dict) else None

        anchor_img = None
        vp_x = None
        vp_y = None
        if (
            canvas is not None
            and pos is not None
            and getattr(self, "_active_image_view", "canvas") == "canvas"
            and hasattr(canvas, "transformPos")
        ):
            old_h_val = float(h_bar.value()) if h_bar is not None else 0.0
            old_v_val = float(v_bar.value()) if v_bar is not None else 0.0
            anchor_img = canvas.transformPos(QtCore.QPointF(pos))
            vp_x = float(pos.x()) - old_h_val
            vp_y = float(pos.y()) - old_v_val

        self._step_zoom(step)

        # Keep the exact image pixel under cursor `pos` anchored after zoom.
        if (
            canvas is not None
            and anchor_img is not None
            and vp_x is not None
            and vp_y is not None
            and getattr(self, "_active_image_view", "canvas") == "canvas"
        ):
            self._sync_scroll_area_layout()
            new_scale = float(getattr(canvas, "scale", 1.0) or 1.0)
            new_offset = (
                canvas.offsetToCenter()
                if hasattr(canvas, "offsetToCenter")
                else QtCore.QPointF(0.0, 0.0)
            )
            new_canvas_x = (float(anchor_img.x()) + float(new_offset.x())) * new_scale
            new_canvas_y = (float(anchor_img.y()) + float(new_offset.y())) * new_scale
            if h_bar is not None:
                h_bar.setValue(int(round(new_canvas_x - vp_x)))
            if v_bar is not None:
                v_bar.setValue(int(round(new_canvas_y - vp_y)))

    def fitSelection(self, _value=False) -> bool:
        """Zoom and scroll canvas (or tiled view) to frame selected shape(s)."""
        from annolid.gui.shape_geometry import shapes_bounding_box

        canvas = getattr(self, "canvas", None)
        if canvas is None or not self._has_renderable_image():
            return False
        selected = list(getattr(canvas, "selectedShapes", None) or [])
        if not selected and getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            selected = list(getattr(tiled, "selectedShapes", None) or [])
        if not selected:
            label_list = getattr(self, "labelList", None)
            if label_list is not None:
                for item in label_list.selectedItems():
                    shape = item.shape() if hasattr(item, "shape") else None
                    if shape is not None:
                        selected.append(shape)
        if not selected:
            return False

        if getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            if tiled is not None and hasattr(tiled, "fit_to_selection"):
                if not tiled.fit_to_selection(selected):
                    return False
                self.zoomMode = self.MANUAL_ZOOM
                if getattr(self.actions, "fitWindow", None) is not None:
                    self.actions.fitWindow.setChecked(False)
                if getattr(self.actions, "fitWidth", None) is not None:
                    self.actions.fitWidth.setChecked(False)
                zoom_pct = max(
                    1, min(1000, int(round(float(tiled.current_scale()) * 100.0)))
                )
                self.zoomWidget.blockSignals(True)
                try:
                    self.zoomWidget.setValue(zoom_pct)
                finally:
                    self.zoomWidget.blockSignals(False)
                return True

        bbox = shapes_bounding_box(selected)
        if bbox is None:
            return False
        min_x, min_y, max_x, max_y = bbox
        sel_w = max(16.0, float(max_x - min_x))
        sel_h = max(16.0, float(max_y - min_y))
        view_w, view_h = self._viewport_size()
        # Add 25% margin around selection for comfortable editing context.
        ratio = min(float(view_w) / (sel_w * 1.25), float(view_h) / (sel_h * 1.25))
        zoom_pct = max(1, min(1000, int(round(ratio * 100.0))))
        self.zoomMode = self.MANUAL_ZOOM
        if getattr(self.actions, "fitWindow", None) is not None:
            self.actions.fitWindow.setChecked(False)
        if getattr(self.actions, "fitWidth", None) is not None:
            self.actions.fitWidth.setChecked(False)
        self.setZoom(zoom_pct)
        if hasattr(self, "paintCanvas"):
            self.paintCanvas()
        self._sync_scroll_area_layout()

        scale = float(getattr(canvas, "scale", zoom_pct / 100.0) or 1.0)
        offset = (
            canvas.offsetToCenter()
            if hasattr(canvas, "offsetToCenter")
            else QtCore.QPointF(0.0, 0.0)
        )
        cx_widget = (0.5 * (min_x + max_x) + float(offset.x())) * scale
        cy_widget = (0.5 * (min_y + max_y) + float(offset.y())) * scale
        bars = getattr(self, "scrollBars", None)
        if isinstance(bars, dict):
            h_bar = bars.get(QtCore.Qt.Horizontal)
            v_bar = bars.get(QtCore.Qt.Vertical)
            if h_bar is not None:
                h_bar.setValue(int(round(cx_widget - view_w * 0.5)))
            if v_bar is not None:
                v_bar.setValue(int(round(cy_widget - view_h * 0.5)))
        return True

    def setZoomToOriginal(self) -> None:
        self.zoomMode = self.MANUAL_ZOOM
        self.setZoom(100)
        if self._reset_threejs_toolbar_view():
            return
        if self._has_renderable_image() and hasattr(self, "paintCanvas"):
            self.paintCanvas()

    def setFitWindow(self, value=True) -> None:
        enabled = bool(value)
        self.zoomMode = self.FIT_WINDOW if enabled else self.MANUAL_ZOOM
        self.actions.fitWindow.setChecked(enabled)
        self.actions.fitWidth.setChecked(
            False if enabled else self.actions.fitWidth.isChecked()
        )
        if enabled and self._reset_threejs_toolbar_view():
            return
        if self._has_renderable_image():
            self.adjustScale()
            hook = getattr(self, "_onFitModeApplied", None)
            if enabled and callable(hook):
                try:
                    hook("fit_window")
                except Exception as exc:
                    logger.debug("Failed persisting fit_window zoom hook: %s", exc)

    def setFitWidth(self, value=True) -> None:
        enabled = bool(value)
        self.zoomMode = self.FIT_WIDTH if enabled else self.MANUAL_ZOOM
        self.actions.fitWidth.setChecked(enabled)
        self.actions.fitWindow.setChecked(
            False if enabled else self.actions.fitWindow.isChecked()
        )
        if enabled and self._reset_threejs_toolbar_view():
            return
        if self._has_renderable_image():
            self.adjustScale()
            hook = getattr(self, "_onFitModeApplied", None)
            if enabled and callable(hook):
                try:
                    hook("fit_width")
                except Exception as exc:
                    logger.debug("Failed persisting fit_width zoom hook: %s", exc)

    def _canvas_pixmap_size(self) -> tuple[int, int]:
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            tiled = getattr(self, "large_image_view", None)
            if tiled is not None:
                return tiled.content_size()
        canvas = getattr(self, "canvas", None)
        pixmap = getattr(canvas, "pixmap", None)
        if pixmap is None or pixmap.isNull():
            return (0, 0)
        return (pixmap.width(), pixmap.height())

    def _viewport_size(self) -> tuple[int, int]:
        central = self.centralWidget()
        if isinstance(central, QtWidgets.QScrollArea):
            viewport = central.viewport()
            return (max(1, viewport.width() - 2), max(1, viewport.height() - 2))
        return (max(1, self.width() - 2), max(1, self.height() - 2))

    def scaleFitWindow(self) -> int:
        img_w, img_h = self._canvas_pixmap_size()
        if img_w <= 0 or img_h <= 0:
            return self.zoomWidget.value()
        view_w, view_h = self._viewport_size()
        ratio = min(view_w / img_w, view_h / img_h)
        return max(1, min(1000, int(ratio * 100)))

    def scaleFitWidth(self) -> int:
        img_w, _img_h = self._canvas_pixmap_size()
        if img_w <= 0:
            return self.zoomWidget.value()
        view_w, _view_h = self._viewport_size()
        ratio = view_w / img_w
        return max(1, min(1000, int(ratio * 100)))

    def adjustScale(self, initial=False):
        if self.zoomMode == self.FIT_WINDOW:
            self.zoomWidget.blockSignals(True)
            self.zoomWidget.setValue(self.scaleFitWindow())
            self.zoomWidget.blockSignals(False)
        elif self.zoomMode == self.FIT_WIDTH:
            self.zoomWidget.blockSignals(True)
            self.zoomWidget.setValue(self.scaleFitWidth())
            self.zoomWidget.blockSignals(False)
        if self._has_renderable_image() and hasattr(self, "paintCanvas"):
            self.paintCanvas()

    def _has_renderable_image(self) -> bool:
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            return getattr(self, "large_image_backend", None) is not None
        image = getattr(self, "image", None)
        return image is not None and hasattr(image, "isNull") and not image.isNull()

    def _active_threejs_viewer(self):
        stack = getattr(self, "_viewer_stack", None)
        manager = getattr(self, "threejs_manager", None)
        if stack is None or manager is None:
            return None
        viewer = manager.viewer_widget() if hasattr(manager, "viewer_widget") else None
        if viewer is None or stack.currentWidget() is not viewer:
            return None
        return viewer

    def _apply_threejs_toolbar_zoom(self, delta: int) -> bool:
        viewer = self._active_threejs_viewer()
        if viewer is None:
            return False
        zoom_view = getattr(viewer, "zoom_view", None)
        if not callable(zoom_view):
            return False
        factor = 1.15 if int(delta) > 0 else 1.0 / 1.15
        zoom_view(factor)
        return True

    def _reset_threejs_toolbar_view(self) -> bool:
        viewer = self._active_threejs_viewer()
        if viewer is None:
            return False
        reset_view = getattr(viewer, "reset_view", None)
        if not callable(reset_view):
            return False
        reset_view()
        return True

    def brightnessContrast(self, _value=False):
        # Hook for subclasses. AnnolidWindow overrides this with runtime conversion.
        return None

    def _set_play_button_state(
        self, is_playing: bool, *, enabled: bool | None = None
    ) -> None:
        play_button = getattr(self, "playButton", None)
        if play_button is None:
            return
        try:
            icon_style = (
                QtWidgets.QStyle.SP_MediaStop
                if bool(is_playing)
                else QtWidgets.QStyle.SP_MediaPlay
            )
            play_button.setIcon(QtWidgets.QApplication.style().standardIcon(icon_style))
            play_button.setText("Pause" if bool(is_playing) else "Play")
            if enabled is not None:
                play_button.setEnabled(bool(enabled))
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed updating play button icon/text state: %s", exc)

    def _clear_status_bar_media_controls(self) -> None:
        for attr_name in (
            "seekbar",
            "playButton",
            "saveButton",
            "frameJumpInput",
            "frameJumpLabel",
        ):
            widget = getattr(self, attr_name, None)
            if widget is None:
                continue
            try:
                self.statusBar().removeWidget(widget)
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed removing statusBar media control %s: %s", attr_name, exc
                )
            setattr(self, attr_name, None)
        self._seekbar_owner = None
        self._play_button_owner = None
        self._large_image_seekbar_drag_active = False

    def _create_frame_jump_input(
        self, *, minimum: int, maximum: int, value: int
    ) -> QtWidgets.QSpinBox:
        frame_jump = QtWidgets.QSpinBox(self)
        frame_jump.setRange(int(minimum), int(maximum))
        frame_jump.setValue(int(value))
        frame_jump.setAlignment(QtCore.Qt.AlignCenter)
        frame_jump.setToolTip("Jump to frame/page")
        frame_jump.setStatusTip(frame_jump.toolTip())
        frame_jump.setFixedWidth(88)
        jump_handler = getattr(self, "jump_to_frame", None)
        if callable(jump_handler):
            frame_jump.editingFinished.connect(jump_handler)
        return frame_jump

    def _ensureLargeImageModeWidgets(self) -> None:
        if getattr(self, "_large_image_surface_label", None) is not None:
            return
        surface_label = QtWidgets.QLabel(self)
        surface_label.setObjectName("largeImageSurfaceIndicator")
        surface_label.setStyleSheet("font-weight: 600;")
        surface_label.hide()
        mode_label = QtWidgets.QLabel(self)
        mode_label.setObjectName("largeImageModeIndicator")
        mode_label.hide()
        return_button = QtWidgets.QToolButton(self)
        return_button.setObjectName("largeImageReturnButton")
        return_button.setText(self.tr("Return to Tiled Viewer"))
        return_button.clicked.connect(self.returnToLargeImageTiledView)
        return_button.hide()
        self._large_image_surface_label = surface_label
        self._large_image_mode_label = mode_label
        self._large_image_return_button = return_button

    def _updateLargeImageModeWidgets(self) -> None:
        self._ensureLargeImageModeWidgets()
        surface_label = self._large_image_surface_label
        mode_label = self._large_image_mode_label
        return_button = self._large_image_return_button
        document = getattr(self, "large_image_document", None)
        if document is not None:
            surface = str(getattr(document, "surface", "canvas") or "canvas")
            draw_mode = str(getattr(document, "draw_mode", "polygon") or "polygon")
            if surface == "tiled":
                surface_label.setText(self.tr("Large Image: Tiled Viewer"))
                mode_label.setText(
                    self.tr("Mode: Editing")
                    if bool(getattr(document, "editing", True))
                    else self.tr("Mode: %s") % large_image_draw_mode_label(draw_mode)
                )
            else:
                surface_label.setText(self.tr("Large Image: Canvas Preview"))
                fallback_reason = str(
                    getattr(self, "_large_image_surface_reason", "") or ""
                ).strip()
                mode_label.setText(
                    self.tr("Fallback: %s") % fallback_reason
                    if fallback_reason
                    else self.tr("Mode: %s") % large_image_draw_mode_label(draw_mode)
                )
        for widget in (surface_label, mode_label, return_button):
            try:
                widget.hide()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed hiding large-image status widget: %s", exc)

    def _large_image_irrelevant_docks(self) -> list[QtWidgets.QDockWidget]:
        docks = []
        for name in (
            "video_dock",
            "timeline_dock",
            "behavior_log_dock",
            "behavior_controls_dock",
            "audio_dock",
            "caption_dock",
            "embedding_search_dock",
            "label_queue_dock",
            "florence_dock",
            # Keep the keypoint sequencer out of the default large-image/overlay
            # workflow. Users can still open it manually when needed.
            "keypoint_sequence_dock",
        ):
            dock = getattr(self, name, None)
            if isinstance(dock, QtWidgets.QDockWidget):
                docks.append(dock)
        return docks

    def _large_image_related_docks(self) -> list[QtWidgets.QDockWidget]:
        docks = []
        for name in (
            "file_dock",
            "flag_dock",
            "label_dock",
            "shape_dock",
            "viewer_layer_dock",
            "vector_overlay_dock",
        ):
            dock = getattr(self, name, None)
            if isinstance(dock, QtWidgets.QDockWidget):
                docks.append(dock)
        return docks

    def setLargeImageDocksActive(self, active: bool) -> None:
        if active:
            related_states = getattr(self, "_large_image_related_docks_states", None)
            if related_states is None:
                related_states = {}
                self._large_image_related_docks_states = related_states
            flag_dock = getattr(self, "flag_dock", None)
            for dock in self._large_image_irrelevant_docks():
                try:
                    if dock not in self._large_image_hidden_docks_states:
                        self._large_image_hidden_docks_states[dock] = dock.isHidden()
                    dock.hide()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed hiding irrelevant large-image dock: %s", exc)
                    continue
            for dock in self._large_image_related_docks():
                try:
                    if dock not in related_states:
                        related_states[dock] = dock.isHidden()
                    if dock is flag_dock:
                        # Large TIFF workflow: keep Flags dock closed to avoid
                        # stealing focus/opening extra dock UI on image load.
                        dock.hide()
                        continue
                    dock.show()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed toggling related large-image dock: %s", exc)
                    continue
            return

        for dock, was_hidden in list(self._large_image_hidden_docks_states.items()):
            try:
                if was_hidden:
                    dock.hide()
                else:
                    dock.show()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed restoring hidden large-image dock: %s", exc)
                continue
        self._large_image_hidden_docks_states.clear()
        related_states = getattr(self, "_large_image_related_docks_states", {})
        for dock, was_hidden in list(related_states.items()):
            try:
                if was_hidden:
                    dock.hide()
                else:
                    dock.show()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed restoring related large-image dock: %s", exc)
                continue
        related_states.clear()


__all__ = [
    "WindowLayoutMixin",
]
