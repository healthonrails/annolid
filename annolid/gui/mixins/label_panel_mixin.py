from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt
import warnings

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    keypoint_visibility_from_shape_object,
    set_keypoint_visibility_on_shape_object,
)
from annolid.gui.polygon_tools import is_collapsed_polygon
from annolid.gui.polygon_tools import restore_polygon_shape
from annolid.gui.shape import Shape
from annolid.gui.window_base import AnnolidLabelListItem
from annolid.utils.logger import logger


class LabelPanelMixin:
    """Label/file list synchronization and keypoint visibility controls."""

    def _refresh_shape_views(self) -> None:
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            try:
                canvas.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed updating canvas during shape view refresh: %s", exc
                )

        large_view = getattr(self, "large_image_view", None)
        if large_view is not None:
            try:
                if hasattr(large_view, "_refresh_overlay_geometry"):
                    large_view._refresh_overlay_geometry()
            except Exception as exc:
                logger.debug("Failed refreshing tiled overlay geometry: %s", exc)
            try:
                if hasattr(large_view, "update"):
                    large_view.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating tiled view during shape refresh: %s", exc)
            try:
                selected_pair_id = getattr(
                    self, "_selected_overlay_landmark_pair_id", None
                )
                if hasattr(large_view, "set_selected_landmark_pair"):
                    large_view.set_selected_landmark_pair(selected_pair_id)
            except Exception as exc:
                logger.debug(
                    "Failed syncing selected landmark pair to tiled view: %s", exc
                )

    def _refresh_label_colors_for_label(self, label: str) -> None:
        label = str(label or "").strip()
        if not label:
            return
        shapes = [
            shape
            for shape in getattr(self.canvas, "shapes", []) or []
            if str(getattr(shape, "label", "") or "").strip() == label
        ]
        self._refresh_label_list_items_for_shapes(shapes)
        self._rebuild_unique_label_list()
        self._refresh_shape_views()

        timeline_panel = getattr(self, "timeline_panel", None)
        if timeline_panel is not None:
            try:
                timeline_panel.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed updating timeline panel for label color change: %s", exc
                )

    def _choose_label_color(self, label: str) -> None:
        label = str(label or "").strip()
        if not label:
            return
        current_rgb = self._get_rgb_by_label(label)
        current = QtGui.QColor(*current_rgb)
        color = QtWidgets.QColorDialog.getColor(
            current,
            self,
            self.tr("Choose color for '%s'") % label,
        )
        if not color.isValid():
            return
        if self._set_label_color_override(label, color):
            self._refresh_label_colors_for_label(label)
            try:
                self.statusBar().showMessage(
                    self.tr("Updated color for label '%s'.") % label, 3000
                )
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed showing label color update status message: %s", exc
                )

    def _reset_label_color(self, label: str) -> None:
        label = str(label or "").strip()
        if not label:
            return
        changed = self._reset_label_color_override(label)
        self._refresh_label_colors_for_label(label)
        try:
            message = (
                self.tr("Reset color for label '%s'.") % label
                if changed
                else self.tr("Label '%s' already uses its default color.") % label
            )
            self.statusBar().showMessage(message, 3000)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing label color reset status message: %s", exc)

    def _label_list_item_for_shape(self, shape):
        if shape is None:
            return None
        for idx in range(self.labelList.count()):
            item = self.labelList.item(idx)
            if isinstance(item, AnnolidLabelListItem) and item.shape() is shape:
                return item
        return None

    def _resolve_pdf_manager(self):
        manager = getattr(self, "pdf_manager", None)
        if manager is not None:
            return manager
        ensure = getattr(self, "ensure_pdf_manager", None)
        if callable(ensure):
            try:
                manager = ensure()
            except Exception:
                manager = None
            if manager is not None:
                return manager
        return getattr(self, "_pdf_manager", None)

    def _select_shape_row_in_propagation_dialog(self, dialog, selected_shape) -> bool:
        """Select the exact canvas shape in the propagation dialog."""
        shape_list = getattr(dialog, "shape_list", None)
        if shape_list is None or selected_shape is None:
            return False
        for i in range(shape_list.count()):
            item = shape_list.item(i)
            if item.data(QtCore.Qt.UserRole) is selected_shape:
                shape_list.setCurrentRow(i)
                return True
        return False

    def _on_shape_list_order_changed(self) -> None:
        shapes = [item.shape() for item in self.labelList]
        current = self.canvas.shapes
        # Only a permutation of the current annotation is a reorder.
        if len(shapes) != len(current) or {id(s) for s in shapes} != {
            id(s) for s in current
        }:
            return
        if [id(s) for s in shapes] == [id(s) for s in current]:
            return
        if not self.canvas.shapesBackups:
            self.canvas.storeShapes()
        self.canvas.shapes = shapes
        self.canvas.storeShapes()
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None:
            selected = list(self.canvas.selectedShapes)
            large_view.set_shapes(shapes)
            large_view.set_selected_shapes(selected)
        self.canvas.update()
        self.setDirty()

    def _on_unique_label_order_changed(self) -> None:
        visible_order = [
            str(self.uniqLabelList.item(i).data(QtCore.Qt.UserRole))
            for i in range(self.uniqLabelList.count())
        ]
        previous = getattr(self, "_unique_label_order", [])
        visible_labels = set(visible_order)
        self._unique_label_order = visible_order + [
            label for label in previous if label not in visible_labels
        ]

    def _rebuild_unique_label_list(self) -> None:
        selected = set()
        try:
            for it in self.uniqLabelList.selectedItems():
                val = it.data(QtCore.Qt.UserRole)
                if val:
                    selected.add(str(val))
        except Exception:
            selected = set()

        counts: dict[str, int] = {}
        for shape in getattr(self.canvas, "shapes", []) or []:
            label = str(getattr(shape, "label", "") or "").strip()
            if not label:
                continue
            counts[label] = counts.get(label, 0) + 1

        preferred = getattr(self, "_unique_label_order", [])
        preferred_set = set(preferred)
        ordered = [label for label in preferred if label in counts]
        ordered.extend(sorted(set(counts) - preferred_set, key=lambda s: s.lower()))

        self.uniqLabelList.blockSignals(True)
        try:
            self.uniqLabelList.clear()
            for label in ordered:
                item = self.uniqLabelList.createItemFromLabel(label)
                self.uniqLabelList.addItem(item)
                rgb = self._get_rgb_by_label(label)
                count = counts[label]
                display = f"{label} [{count}]"
                self.uniqLabelList.setItemLabel(item, display, rgb)
                if label in selected:
                    item.setSelected(True)
        finally:
            self.uniqLabelList.blockSignals(False)

    def _cancel_pending_shape_visibility_apply(self) -> None:
        """Stop any queued deferred shape visibility timer and drop stale updates."""
        timer = getattr(self, "_shape_visibility_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping shape visibility timer: %s", exc)
        self._shape_visibility_apply_pending = False
        self._pending_shape_visibility = {}

    def _schedule_shape_visibility_apply(self) -> None:
        """Coalesce repeated shape visibility changes into one cancellable deferred apply."""
        if getattr(self, "_shape_visibility_apply_pending", False):
            return
        self._shape_visibility_apply_pending = True
        timer = getattr(self, "_shape_visibility_timer", None)
        if timer is None:
            parent = self if isinstance(self, QtCore.QObject) else None
            timer = QtCore.QTimer(parent)
            timer.setSingleShot(True)
            timer.setInterval(0)
            timer.timeout.connect(self._apply_pending_shape_visibility_changes)
            self._shape_visibility_timer = timer
        timer.start(0)

    def _apply_pending_shape_visibility_changes(self) -> None:
        """Apply queued visibility changes after the current event loop turn."""
        self._shape_visibility_apply_pending = False
        pending = getattr(self, "_pending_shape_visibility", None) or {}
        self._pending_shape_visibility = {}
        if not pending:
            return
        self._shape_visibility_apply_in_progress = True

        canvas = getattr(self, "canvas", None)
        large_view = getattr(self, "large_image_view", None)
        tiled_hide_applied = False

        try:
            for key, entry in list(pending.items()):
                if isinstance(entry, tuple) and len(entry) == 2:
                    shape, visible_flag = entry
                elif (
                    isinstance(entry, bool)
                    and key is not None
                    and not isinstance(key, int)
                ):
                    shape, visible_flag = key, entry
                else:
                    continue
                if shape is None:
                    continue

                visible_flag = bool(visible_flag)

                try:
                    shape.visible = visible_flag
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed setting shape.visible in batch apply: %s", exc)

                # Clear selection before hiding to avoid stale selected handles/items.
                if not visible_flag and canvas is not None:
                    try:
                        selected = list(getattr(canvas, "selectedShapes", []) or [])
                        if any(s is shape for s in selected):
                            selected = [s for s in selected if s is not shape]
                            if (
                                str(getattr(self, "_active_image_view", "canvas"))
                                == "tiled"
                            ):
                                # Avoid cross-view selection signal loops while
                                # handling a label-list visibility toggle.
                                canvas.selectedShapes = selected
                                selected_ids = {id(s) for s in selected}
                                for canvas_shape in list(
                                    getattr(canvas, "shapes", []) or []
                                ):
                                    try:
                                        canvas_shape.selected = (
                                            id(canvas_shape) in selected_ids
                                        )
                                    except (AttributeError, RuntimeError):
                                        continue
                                if hasattr(canvas, "update"):
                                    canvas.update()
                            else:
                                canvas.selectShapes(selected)
                    except Exception as exc:
                        logger.debug(
                            "Failed clearing canvas selection for hidden shape: %s", exc
                        )

                try:
                    if canvas is not None and hasattr(canvas, "setShapeVisible"):
                        canvas.setShapeVisible(shape, visible_flag)
                except Exception as exc:
                    logger.debug("Failed syncing shape visibility to canvas: %s", exc)

                try:
                    if large_view is not None and hasattr(
                        large_view, "setShapeVisible"
                    ):
                        large_view.setShapeVisible(
                            shape,
                            visible_flag,
                            emit_selection=False,
                        )
                        if (
                            not visible_flag
                            and str(getattr(self, "_active_image_view", "canvas"))
                            == "tiled"
                        ):
                            tiled_hide_applied = True
                except Exception as exc:
                    logger.debug(
                        "Failed syncing shape visibility to tiled view: %s", exc
                    )

                # Keep label-list checkbox/data consistent with the final applied state.
                try:
                    item = self._label_list_item_for_shape(shape)
                    if item is not None:
                        role = getattr(
                            self.labelList,
                            "VISIBILITY_STATE_ROLE",
                            int(Qt.UserRole) + 10,
                        )
                        with QtCore.QSignalBlocker(self.labelList):
                            item.setCheckState(
                                Qt.Checked if visible_flag else Qt.Unchecked
                            )
                            item.setData(role, visible_flag)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed syncing label-list checkbox visibility state: %s", exc
                    )
        finally:
            self._shape_visibility_apply_in_progress = False

        if tiled_hide_applied:
            try:
                if canvas is not None and hasattr(canvas, "update"):
                    canvas.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating canvas after tiled hide: %s", exc)
            try:
                if large_view is not None and hasattr(large_view, "update"):
                    large_view.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating tiled view after tiled hide: %s", exc)
        else:
            try:
                self._refresh_shape_views()
            except Exception as exc:
                logger.debug(
                    "Failed refreshing shape views after visibility toggle: %s", exc
                )

        try:
            if hasattr(self, "_update_polygon_tool_action_state"):
                self._update_polygon_tool_action_state()
        except Exception as exc:
            logger.debug("Failed updating polygon tool action state: %s", exc)

        # Refresh the overlay dock in the same apply pass so tests and UI state
        # stay consistent after a single event-loop flush. The visibility change
        # itself is already deferred/coalesced, which is the important safety
        # boundary for the crash.
        try:
            if hasattr(self, "_refreshVectorOverlayDock"):
                self._refreshVectorOverlayDock()
        except Exception as exc:
            logger.debug(
                "Failed refreshing vector overlay dock after visibility toggle: %s", exc
            )

        try:
            self.setDirty()
        except Exception as exc:
            logger.debug("Failed marking window dirty after visibility toggle: %s", exc)

    def _setup_label_list_connections(self) -> None:
        if getattr(self, "_label_list_connections_setup", False):
            return
        self._label_list_connections_setup = True
        # Hosts may use plain Qt lists without drag-reordering support.
        for widget, handler in (
            (self.labelList, self._on_shape_list_order_changed),
            (self.uniqLabelList, self._on_unique_label_order_changed),
        ):
            order_changed = getattr(widget, "orderChanged", None)
            if order_changed is not None:
                order_changed.connect(handler)

        def on_selection_changed() -> None:
            if getattr(self, "_noSelectionSlot", False):
                return
            shapes = []
            for it in self.labelList.selectedItems():
                try:
                    shape = it.shape()
                except Exception:
                    shape = None
                if shape is not None:
                    shapes.append(shape)
            try:
                self._noSelectionSlot = True
                self.canvas.selectShapes(shapes)
            finally:
                self._noSelectionSlot = False

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=r".*Failed to disconnect.*",
            )
            try:
                self.labelList.itemSelectionChanged.disconnect()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "labelList.itemSelectionChanged had no prior connection: %s", exc
                )
        self.labelList.itemSelectionChanged.connect(on_selection_changed)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=r".*Failed to disconnect.*",
            )
            try:
                self.labelList.itemDoubleClicked.disconnect()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "labelList.itemDoubleClicked had no prior connection: %s", exc
                )
        self.labelList.itemDoubleClicked.connect(self.editLabel)

        def on_shape_visibility_changed(shape: Shape, visible: bool) -> None:
            if shape is None:
                return

            visible_flag = bool(visible)
            canvas_obj = getattr(self, "canvas", None)
            if (
                canvas_obj is not None
                and hasattr(canvas_obj, "instanceFocusMode")
                and canvas_obj.instanceFocusMode() != "manual"
            ):
                canvas_obj.setInstanceFocusMode("manual")

            if visible_flag and is_collapsed_polygon(shape):
                try:
                    restore_polygon_shape(shape)
                except Exception as exc:
                    logger.debug("Failed restoring collapsed polygon on show: %s", exc)

            if not hasattr(self, "_pending_shape_visibility"):
                self._pending_shape_visibility = {}

            self._pending_shape_visibility[id(shape)] = (shape, visible_flag)
            self._schedule_shape_visibility_apply()

        def _select_shapes_and_run(shapes: list[Shape], callback) -> None:
            shape_list = [s for s in (shapes or []) if s is not None]
            if not shape_list:
                return
            try:
                self._noSelectionSlot = True
                self.canvas.selectShapes(shape_list)
                selected_ids = {id(s) for s in shape_list}
                with QtCore.QSignalBlocker(self.labelList):
                    for idx in range(self.labelList.count()):
                        it = self.labelList.item(idx)
                        try:
                            s_obj = (
                                it.shape()
                                if isinstance(it, AnnolidLabelListItem)
                                else None
                            )
                            it.setSelected(
                                s_obj is not None and id(s_obj) in selected_ids
                            )
                        except Exception:
                            continue
            finally:
                self._noSelectionSlot = False
            try:
                callback()
            except Exception as exc:
                logger.debug("Failed running label-list action callback: %s", exc)

        def on_shape_delete_requested(shape: Shape) -> None:
            if shape is not None:
                _select_shapes_and_run([shape], self.deleteSelectedShapes)

        def on_shapes_delete_requested(shapes: list[Shape]) -> None:
            _select_shapes_and_run(shapes, self.deleteSelectedShapes)

        def on_shapes_switch_requested(shapes: list[Shape]) -> None:
            shape_list = [s for s in (shapes or []) if s is not None]
            if len(shape_list) == 2:
                _select_shapes_and_run(shape_list, self.switchSelectedShapeLabels)

        def on_shape_edit_label_requested(shape: Shape) -> None:
            if shape is not None:
                _select_shapes_and_run([shape], self.editLabel)

        def on_shapes_lock_toggle_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "toggleLockSelectedShapes"):
                _select_shapes_and_run(shapes, self.toggleLockSelectedShapes)

        def on_shapes_fit_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "fitSelection"):
                _select_shapes_and_run(shapes, self.fitSelection)

        def on_shapes_copy_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "copySelectedShapes"):
                _select_shapes_and_run(shapes, self.copySelectedShapes)

        def on_shapes_duplicate_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "duplicateSelectedShapes"):
                _select_shapes_and_run(shapes, self.duplicateSelectedShapes)

        def on_shapes_merge_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "mergeSelectedShapes"):
                _select_shapes_and_run(shapes, self.mergeSelectedShapes)

        def on_shapes_view_only_requested(shapes: list[Shape]) -> None:
            if hasattr(self, "viewOnlyShapes"):
                self.viewOnlyShapes(shapes)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=r".*Failed to disconnect.*",
            )
            for sig_name in (
                "shapeVisibilityChanged",
                "shapeDeleteRequested",
                "shapesDeleteRequested",
                "shapesSwitchRequested",
                "shapeEditLabelRequested",
                "shapesLockToggleRequested",
                "shapesFitRequested",
                "shapesCopyRequested",
                "shapesDuplicateRequested",
                "shapesMergeRequested",
                "shapesViewOnlyRequested",
                "labelColorChangeRequested",
                "labelColorResetRequested",
            ):
                sig = getattr(self.labelList, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "labelList.%s disconnect skipped: %s", sig_name, exc
                        )
            for sig_name in ("labelColorChangeRequested", "labelColorResetRequested"):
                sig = getattr(self.uniqLabelList, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "uniqLabelList.%s disconnect skipped: %s", sig_name, exc
                        )

        signal_bindings = (
            (self.labelList, "shapeVisibilityChanged", on_shape_visibility_changed),
            (self.labelList, "shapeDeleteRequested", on_shape_delete_requested),
            (self.labelList, "shapesDeleteRequested", on_shapes_delete_requested),
            (self.labelList, "shapesSwitchRequested", on_shapes_switch_requested),
            (self.labelList, "shapeEditLabelRequested", on_shape_edit_label_requested),
            (
                self.labelList,
                "shapesLockToggleRequested",
                on_shapes_lock_toggle_requested,
            ),
            (self.labelList, "shapesFitRequested", on_shapes_fit_requested),
            (self.labelList, "shapesCopyRequested", on_shapes_copy_requested),
            (
                self.labelList,
                "shapesDuplicateRequested",
                on_shapes_duplicate_requested,
            ),
            (self.labelList, "shapesMergeRequested", on_shapes_merge_requested),
            (self.labelList, "shapesViewOnlyRequested", on_shapes_view_only_requested),
            (self.labelList, "labelColorChangeRequested", self._choose_label_color),
            (self.labelList, "labelColorResetRequested", self._reset_label_color),
            (
                self.uniqLabelList,
                "labelColorChangeRequested",
                self._choose_label_color,
            ),
            (self.uniqLabelList, "labelColorResetRequested", self._reset_label_color),
        )
        for widget, sig_name, handler in signal_bindings:
            sig = getattr(widget, sig_name, None)
            if sig is not None:
                try:
                    sig.connect(handler)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug("Failed connecting %s signal: %s", sig_name, exc)

        if not getattr(self, "_label_list_shortcuts_setup", False):
            self._label_list_shortcuts_setup = True
            self._label_list_shortcuts = []

            def _delete_selected_from_label_list() -> None:
                if self.labelList.selectedItems():
                    self.deleteSelectedShapes()

            delete_seqs = (
                QtGui.QKeySequence(Qt.Key_Delete),
                QtGui.QKeySequence(Qt.Key_Backspace),
                QtGui.QKeySequence("Meta+Backspace"),
            )
            for seq in delete_seqs:
                shortcut = QtWidgets.QShortcut(seq, self.labelList)
                shortcut.setContext(Qt.WidgetWithChildrenShortcut)
                shortcut.activated.connect(_delete_selected_from_label_list)
                self._label_list_shortcuts.append(shortcut)

            select_all = QtWidgets.QShortcut(
                QtGui.QKeySequence.SelectAll, self.labelList
            )
            select_all.setContext(Qt.WidgetWithChildrenShortcut)
            select_all.activated.connect(self.labelList.selectAll)
            self._label_list_shortcuts.append(select_all)

    def _setup_file_list_connections(self) -> None:
        if getattr(self, "_file_list_connections_setup", False):
            return
        self._file_list_connections_setup = True

        self.fileListWidget.currentItemChanged.connect(
            self._on_file_list_current_item_changed
        )
        self.fileListWidget.itemChanged.connect(self._on_file_list_item_changed)

    def _checked_file_paths(self) -> list[str]:
        checked: list[str] = []
        for idx in range(self.fileListWidget.count()):
            item = self.fileListWidget.item(idx)
            if item is None:
                continue
            if item.isHidden():
                continue
            if item.checkState() != Qt.Unchecked:
                checked.append(item.text())
        return checked

    def _try_open_pdf_from_file_list_path(self, path_text: str) -> bool:
        path = Path(str(path_text or "").strip())
        if str(path.suffix or "").lower() != ".pdf":
            return False
        try:
            manager = self._resolve_pdf_manager()
            if manager is not None:
                manager.show_pdf_in_viewer(str(path))
                return True
        except Exception:
            return False
        return False

    def _set_current_file_item(self, path: str) -> None:
        if not path:
            return
        matches = self.fileListWidget.findItems(path, Qt.MatchExactly)
        if not matches:
            return
        current = self.fileListWidget.currentItem()
        if current is matches[0]:
            return
        blocker = QtCore.QSignalBlocker(self.fileListWidget)
        try:
            self.fileListWidget.setCurrentItem(matches[0])
            self.fileListWidget.scrollToItem(
                matches[0], QtWidgets.QAbstractItemView.PositionAtCenter
            )
        finally:
            del blocker
        try:
            if hasattr(self, "_update_file_selection_counter"):
                self._update_file_selection_counter()
        except Exception as exc:
            logger.debug(
                "Failed updating file selection counter after refresh: %s", exc
            )

    def _nearest_checked_file_path(self, row: int) -> str | None:
        count = self.fileListWidget.count()
        if count <= 0:
            return None

        for idx in range(max(0, row), count):
            it = self.fileListWidget.item(idx)
            if it is not None and not it.isHidden() and it.checkState() != Qt.Unchecked:
                return it.text()
        for idx in range(min(row - 1, count - 1), -1, -1):
            it = self.fileListWidget.item(idx)
            if it is not None and not it.isHidden() and it.checkState() != Qt.Unchecked:
                return it.text()
        return None

    def _on_file_list_current_item_changed(self, current, previous) -> None:
        try:
            if hasattr(self, "_update_file_selection_counter"):
                self._update_file_selection_counter()
        except Exception as exc:
            logger.debug(
                "Failed updating file selection counter on current item change: %s", exc
            )
        if current is None:
            return
        if self.video_loader is not None:
            return

        path = current.text()
        if not path:
            return
        if current.checkState() == Qt.Unchecked:
            if self.filename is not None and not self.mayContinue():
                blocker = QtCore.QSignalBlocker(self.fileListWidget)
                try:
                    self.fileListWidget.setCurrentItem(previous)
                finally:
                    del blocker
                return
            self.resetState()
            self.setWindowTitle("Annolid")
            return
        if self.filename == path:
            return

        if not self.mayContinue():
            blocker = QtCore.QSignalBlocker(self.fileListWidget)
            try:
                self.fileListWidget.setCurrentItem(previous)
            finally:
                del blocker
            return

        if self._try_open_pdf_from_file_list_path(path):
            return
        self.loadFile(path)
        if self.caption_widget is not None:
            self.caption_widget.set_image_path(self.filename)
        self._update_frame_display_and_emit_update()

    def _on_file_list_item_changed(self, item) -> None:
        if item is None:
            return
        if self.video_loader is not None:
            return
        path = item.text()
        if not path:
            return

        if item.checkState() == Qt.Unchecked:
            if self.filename == path:
                if not self.mayContinue():
                    with QtCore.QSignalBlocker(self.fileListWidget):
                        item.setCheckState(Qt.Checked)
                    return
                fallback_path = self._nearest_checked_file_path(
                    self.fileListWidget.row(item)
                )
                if fallback_path:
                    self._set_current_file_item(fallback_path)
                    if not self._try_open_pdf_from_file_list_path(fallback_path):
                        self.loadFile(fallback_path)
                        if self.caption_widget is not None:
                            self.caption_widget.set_image_path(self.filename)
                        self._update_frame_display_and_emit_update()
                else:
                    self.resetState()
                    self.setWindowTitle("Annolid")
            return

        if (
            item.checkState() != Qt.Unchecked
            and self.fileListWidget.currentItem() is item
        ):
            active_filename = str(getattr(self, "filename", "") or "")
            active_image_path = str(getattr(self, "imagePath", "") or "")
            if path and (active_filename == path or active_image_path == path):
                return
            if not self.mayContinue():
                with QtCore.QSignalBlocker(self.fileListWidget):
                    item.setCheckState(Qt.Unchecked)
                return
            if self._try_open_pdf_from_file_list_path(path):
                return
            self.loadFile(path)
            if self.caption_widget is not None:
                self.caption_widget.set_image_path(self.filename)
            self._update_frame_display_and_emit_update()

    def _set_label_list_item_text(
        self,
        item: AnnolidLabelListItem,
        *,
        base_text: str,
        marker: str,
        rgb: tuple[int, int, int],
    ) -> None:
        r, g, b = rgb
        item.setText(f"{base_text} {marker}")
        item.setForeground(QtGui.QBrush(QtGui.QColor(r, g, b)))

    @staticmethod
    def _format_label_list_entry(shape: Shape) -> tuple[str, str]:
        base_text = (
            str(shape.label)
            if shape.group_id is None
            else "{} ({})".format(shape.label, shape.group_id)
        )
        is_locked = (
            bool(shape.is_locked())
            if hasattr(shape, "is_locked")
            else bool(getattr(shape, "locked", False))
        )
        if is_locked:
            base_text = f"{base_text} [Locked]"
        marker = "●"
        if str(getattr(shape, "shape_type", "") or "").lower() == "point":
            visibility = keypoint_visibility_from_shape_object(shape)
            marker = "○" if visibility == int(KeypointVisibility.OCCLUDED) else "●"
        return base_text, marker

    def addLabel(self, shape, *, rebuild_unique: bool = True):
        base_text, marker = self._format_label_list_entry(shape)

        label_list_item = AnnolidLabelListItem(base_text, shape)
        try:
            visible = bool(getattr(shape, "visible", True))
            role = getattr(
                self.labelList, "VISIBILITY_STATE_ROLE", int(Qt.UserRole) + 10
            )
            with QtCore.QSignalBlocker(self.labelList):
                label_list_item.setFlags(
                    label_list_item.flags()
                    | Qt.ItemIsUserCheckable
                    | Qt.ItemIsSelectable
                )
                label_list_item.setCheckState(Qt.Checked if visible else Qt.Unchecked)
                label_list_item.setData(role, bool(visible))
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "Failed initializing label list item visibility state: %s", exc
            )

        self.labelList.addItem(label_list_item)
        self.labelDialog.addLabelHistory(str(shape.label))
        for action in self.actions.onShapesPresent:
            action.setEnabled(True)

        rgb = self._update_shape_color(shape)
        self._set_label_list_item_text(
            label_list_item,
            base_text=base_text,
            marker=marker,
            rgb=rgb,
        )
        if rebuild_unique:
            self._rebuild_unique_label_list()

    def propagateSelectedShape(self):
        from annolid.gui.widgets.shape_dialog import ShapePropagationDialog

        if not self.canvas.selectedShapes:
            QtWidgets.QMessageBox.information(
                self, "No Shape Selected", "Please select a shape first."
            )
            return

        selected_shape = self.canvas.selectedShapes[0]
        total_frames = getattr(self, "num_frames", None)
        if total_frames is None or int(total_frames) <= 0:
            QtWidgets.QMessageBox.information(
                self,
                "Video Required",
                "Shape propagation requires an open video or multi-frame sequence.",
            )
            return
        current_frame = int(getattr(self, "frame_number", 0) or 0)
        max_frame = int(total_frames) - 1

        dialog = ShapePropagationDialog(
            self.canvas, self, current_frame, max_frame, parent=self
        )

        self._select_shape_row_in_propagation_dialog(dialog, selected_shape)

        result = dialog.exec_()
        if getattr(dialog, "background_action_started", False):
            self.statusBar().showMessage("Shape propagation running in background.")
        elif result == QtWidgets.QDialog.Accepted:
            self.statusBar().showMessage("Shape propagation completed.")
        else:
            self.statusBar().showMessage("Shape propagation canceled.")

    def switchSelectedShapeLabels(self):
        from annolid.gui.widgets.shape_dialog import ShapePropagationDialog

        selected_shapes = list(getattr(self.canvas, "selectedShapes", []) or [])
        if len(selected_shapes) != 2:
            QtWidgets.QMessageBox.information(
                self,
                "Select Two Shapes",
                "Please select exactly two shapes with different labels first.",
            )
            return
        if str(selected_shapes[0].label) == str(selected_shapes[1].label):
            QtWidgets.QMessageBox.information(
                self,
                "Different Labels Required",
                "Selected shapes must have different labels to switch.",
            )
            return

        selected_shape = selected_shapes[0]
        target_shape = selected_shapes[1]
        total_frames = getattr(self, "num_frames", None)
        if total_frames is None or int(total_frames) <= 0:
            QtWidgets.QMessageBox.information(
                self,
                "Video Required",
                "Switching labels across frames requires an open video or multi-frame sequence.",
            )
            return
        current_frame = int(getattr(self, "frame_number", 0) or 0)
        max_frame = int(total_frames) - 1

        dialog = ShapePropagationDialog(
            self.canvas, self, current_frame, max_frame, parent=self
        )
        self._select_shape_row_in_propagation_dialog(dialog, selected_shape)
        dialog.action_combo.setCurrentText("Switch Labels")
        target_idx = dialog.label_switch_combo.findData(str(target_shape.label))
        if target_idx >= 0:
            dialog.label_switch_combo.setCurrentIndex(target_idx)
        else:
            dialog.rename_line.setText(str(target_shape.label))

        result = dialog.exec_()
        if getattr(dialog, "background_action_started", False):
            self.statusBar().showMessage(
                "Label switch propagation running in background."
            )
        elif result == QtWidgets.QDialog.Accepted:
            self.statusBar().showMessage("Label switch propagation completed.")
        else:
            self.statusBar().showMessage("Label switch propagation canceled.")

    def editLabel(self, item=None):
        if item and not isinstance(item, AnnolidLabelListItem):
            raise TypeError("item must be AnnolidLabelListItem type")

        if not self.canvas.editing():
            return
        if not item:
            item = self.currentItem()
        if item is None:
            return
        shape = item.shape()
        if shape is None:
            return
        is_locked = (
            bool(shape.is_locked())
            if hasattr(shape, "is_locked")
            else bool(getattr(shape, "locked", False))
        )
        if is_locked:
            try:
                self.statusBar().showMessage(
                    self.tr(
                        "Shape is locked. Unlock it (Ctrl+Shift+L) before editing."
                    ),
                    3000,
                )
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed showing locked shape edit status message: %s", exc)
            return

        raw_flags = dict(shape.flags or {})
        bool_flags = {k: v for k, v in raw_flags.items() if isinstance(v, bool)}
        non_bool_meta = {k: v for k, v in raw_flags.items() if not isinstance(v, bool)}
        text, flags, group_id, description = self.labelDialog.popUp(
            text=str(shape.label),
            flags=bool_flags,
            group_id=shape.group_id,
            description=shape.description,
        )
        if text is None:
            return
        if not self.validateLabel(text):
            self.errorMessage(
                self.tr("Invalid label"),
                self.tr("Invalid label '{}' with validation type '{}'").format(
                    text, self._config["validate_label"]
                ),
            )
            return

        merged_flags = dict(flags or {})
        zone_meta_keys = {
            "semantic_type",
            "shape_category",
            "zone_kind",
            "zone_label",
        }
        is_zone = bool(merged_flags.get("zone"))
        for key, value in non_bool_meta.items():
            if not is_zone and key in zone_meta_keys:
                continue
            if (
                key == "zone_kind"
                and value
                and merged_flags.get("zone_kind") == "custom"
            ):
                merged_flags[key] = value
            else:
                merged_flags.setdefault(key, value)

        shape.label = text
        shape.flags = merged_flags
        shape.group_id = group_id
        shape.description = description
        self.labelDialog.addLabelHistory(str(text))
        if getattr(self, "canvas", None) is not None:
            self.canvas.storeShapes()

        rgb = self._update_shape_color(shape)
        base_text, marker = self._format_label_list_entry(shape)
        self._set_label_list_item_text(
            item,
            base_text=base_text,
            marker=marker,
            rgb=rgb,
        )
        self.canvas.update()
        self.setDirty()
        self._rebuild_unique_label_list()

    def _selected_shapes_for_keypoint_visibility(self) -> list[Shape]:
        shapes = list(getattr(self.canvas, "selectedShapes", None) or [])
        if shapes:
            return shapes
        try:
            item = self.currentItem()
        except Exception:
            item = None
        if isinstance(item, AnnolidLabelListItem):
            shape = item.shape()
            if shape is not None:
                return [shape]
        return []

    def _refresh_label_list_items_for_shapes(self, shapes: list[Shape]) -> None:
        if not shapes:
            return
        target_ids = {id(s) for s in shapes}
        for item in self.labelList:
            if not isinstance(item, AnnolidLabelListItem):
                continue
            shape = item.shape()
            if shape is None or id(shape) not in target_ids:
                continue
            rgb = self._update_shape_color(shape)
            base_text, marker = self._format_label_list_entry(shape)
            self._set_label_list_item_text(
                item,
                base_text=base_text,
                marker=marker,
                rgb=rgb,
            )

    def set_selected_keypoint_visibility(self, visible: bool) -> None:
        shapes = [
            s
            for s in self._selected_shapes_for_keypoint_visibility()
            if str(getattr(s, "shape_type", "") or "").lower() == "point"
            and not (s.is_locked() if hasattr(s, "is_locked") else False)
        ]
        if not shapes:
            self.statusBar().showMessage(
                "Select one or more unlocked keypoint (point) shapes first."
            )
            return

        target = KeypointVisibility.VISIBLE if visible else KeypointVisibility.OCCLUDED
        for shape in shapes:
            set_keypoint_visibility_on_shape_object(shape, int(target))

        if getattr(self, "canvas", None) is not None:
            self.canvas.storeShapes()
        self._refresh_label_list_items_for_shapes(shapes)
        self.canvas.update()
        self.setDirty()

    def toggle_selected_keypoint_visibility(self) -> None:
        shapes = [
            s
            for s in self._selected_shapes_for_keypoint_visibility()
            if str(getattr(s, "shape_type", "") or "").lower() == "point"
            and not (s.is_locked() if hasattr(s, "is_locked") else False)
        ]
        if not shapes:
            self.statusBar().showMessage(
                "Select one or more unlocked keypoint (point) shapes first."
            )
            return

        for shape in shapes:
            current = keypoint_visibility_from_shape_object(shape)
            target = (
                KeypointVisibility.VISIBLE
                if current == int(KeypointVisibility.OCCLUDED)
                else KeypointVisibility.OCCLUDED
            )
            set_keypoint_visibility_on_shape_object(shape, int(target))

        if getattr(self, "canvas", None) is not None:
            self.canvas.storeShapes()
        self._refresh_label_list_items_for_shapes(shapes)
        self.canvas.update()
        self.setDirty()
