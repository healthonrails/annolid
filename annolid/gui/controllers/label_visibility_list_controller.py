"""Controller for deferred shape visibility batching, label-list signal wiring, and file-list navigation."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.controllers._binding import WindowControllerBase
from annolid.gui.polygon_tools import is_collapsed_polygon, restore_polygon_shape
from annolid.gui.shape import Shape
from annolid.gui.window_base import AnnolidLabelListItem
from annolid.utils.logger import logger

__all__ = ["LabelVisibilityListController"]


class LabelVisibilityListController(WindowControllerBase):
    """Coordinate batched shape visibility updates, label-list bindings, and file-list navigation."""

    def cancel_pending_shape_visibility_apply(self) -> None:
        """Stop any queued deferred shape visibility timer and drop stale updates."""
        win = self._window
        timer = getattr(win, "_shape_visibility_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping shape visibility timer: %s", exc)
        win._shape_visibility_apply_pending = False
        win._pending_shape_visibility = {}

    def schedule_shape_visibility_apply(self) -> None:
        """Coalesce repeated shape visibility changes into one cancellable deferred apply."""
        win = self._window
        if getattr(win, "_shape_visibility_apply_pending", False):
            return
        win._shape_visibility_apply_pending = True
        timer = getattr(win, "_shape_visibility_timer", None)
        if timer is None:
            parent = win if isinstance(win, QtCore.QObject) else None
            timer = QtCore.QTimer(parent)
            timer.setSingleShot(True)
            timer.setInterval(0)
            timer.timeout.connect(
                self._win_method(
                    "_apply_pending_shape_visibility_changes",
                    self.apply_pending_shape_visibility_changes,
                )
            )
            win._shape_visibility_timer = timer
        timer.start(0)

    def apply_pending_shape_visibility_changes(self) -> None:
        """Apply queued visibility changes after the current event loop turn."""
        win = self._window
        win._shape_visibility_apply_pending = False
        pending = getattr(win, "_pending_shape_visibility", None) or {}
        win._pending_shape_visibility = {}
        if not pending:
            return
        win._shape_visibility_apply_in_progress = True

        canvas = getattr(win, "canvas", None)
        large_view = getattr(win, "large_image_view", None)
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
                                str(getattr(win, "_active_image_view", "canvas"))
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
                            and str(getattr(win, "_active_image_view", "canvas"))
                            == "tiled"
                        ):
                            tiled_hide_applied = True
                except Exception as exc:
                    logger.debug(
                        "Failed syncing shape visibility to tiled view: %s", exc
                    )

                # Keep label-list checkbox/data consistent with the final applied state.
                try:
                    label_list = getattr(win, "labelList", None)
                    item_lookup = getattr(win, "_label_list_item_for_shape", None)
                    item = item_lookup(shape) if callable(item_lookup) else None
                    if item is not None and label_list is not None:
                        role = getattr(
                            label_list,
                            "VISIBILITY_STATE_ROLE",
                            int(Qt.UserRole) + 10,
                        )
                        with QtCore.QSignalBlocker(label_list):
                            item.setCheckState(
                                Qt.Checked if visible_flag else Qt.Unchecked
                            )
                            item.setData(role, visible_flag)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed syncing label-list checkbox visibility state: %s", exc
                    )
        finally:
            win._shape_visibility_apply_in_progress = False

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
                refresh_views = getattr(win, "_refresh_shape_views", None)
                if callable(refresh_views):
                    refresh_views()
            except Exception as exc:
                logger.debug(
                    "Failed refreshing shape views after visibility toggle: %s", exc
                )

        try:
            if hasattr(win, "_update_polygon_tool_action_state"):
                win._update_polygon_tool_action_state()
        except Exception as exc:
            logger.debug("Failed updating polygon tool action state: %s", exc)

        # Refresh the overlay dock in the same apply pass so tests and UI state
        # stay consistent after a single event-loop flush. The visibility change
        # itself is already deferred/coalesced, which is the important safety
        # boundary for the crash.
        try:
            if hasattr(win, "_refreshVectorOverlayDock"):
                win._refreshVectorOverlayDock()
        except Exception as exc:
            logger.debug(
                "Failed refreshing vector overlay dock after visibility toggle: %s", exc
            )

        try:
            if canvas is not None and hasattr(canvas, "storeShapes"):
                canvas.storeShapes()
        except Exception as exc:
            logger.debug(
                "Failed recording undo snapshot after visibility toggle: %s", exc
            )

        try:
            if hasattr(win, "setDirty"):
                win.setDirty()
        except Exception as exc:
            logger.debug("Failed marking window dirty after visibility toggle: %s", exc)

    def setup_label_list_connections(self) -> None:
        win = self._window
        label_list = getattr(win, "labelList", None)
        if label_list is None:
            return
        if getattr(win, "_label_list_connections_setup", False):
            return
        win._label_list_connections_setup = True
        uniq_label_list = getattr(win, "uniqLabelList", None)
        # Hosts may use plain Qt lists without drag-reordering support.
        for widget, handler in (
            (label_list, getattr(win, "_on_shape_list_order_changed", None)),
            (uniq_label_list, getattr(win, "_on_unique_label_order_changed", None)),
        ):
            if widget is None:
                continue
            order_changed = getattr(widget, "orderChanged", None)
            if order_changed is not None and callable(handler):
                order_changed.connect(handler)

        def on_selection_changed() -> None:
            if getattr(win, "_noSelectionSlot", False):
                return
            canvas_obj = getattr(win, "canvas", None)
            if canvas_obj is None:
                return
            shapes = []
            for it in label_list.selectedItems():
                try:
                    shape = it.shape()
                except Exception:
                    shape = None
                if shape is not None:
                    shapes.append(shape)
            try:
                win._noSelectionSlot = True
                canvas_obj.selectShapes(shapes)
            finally:
                win._noSelectionSlot = False

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=r".*Failed to disconnect.*",
            )
            try:
                label_list.itemSelectionChanged.disconnect()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "labelList.itemSelectionChanged had no prior connection: %s", exc
                )
        label_list.itemSelectionChanged.connect(on_selection_changed)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=r".*Failed to disconnect.*",
            )
            try:
                label_list.itemDoubleClicked.disconnect()
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "labelList.itemDoubleClicked had no prior connection: %s", exc
                )
        edit_label_fn = getattr(win, "editLabel", None)
        if callable(edit_label_fn):
            label_list.itemDoubleClicked.connect(edit_label_fn)

        def on_shape_visibility_changed(shape: Shape, visible: bool) -> None:
            if shape is None:
                return

            visible_flag = bool(visible)
            canvas_obj = getattr(win, "canvas", None)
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

            if not hasattr(win, "_pending_shape_visibility"):
                win._pending_shape_visibility = {}

            win._pending_shape_visibility[id(shape)] = (shape, visible_flag)
            self._win_method(
                "_schedule_shape_visibility_apply",
                self.schedule_shape_visibility_apply,
            )()

        def _select_shapes_and_run(shapes: list[Shape], callback: Any) -> None:
            shape_list = [s for s in (shapes or []) if s is not None]
            if not shape_list:
                return
            try:
                win._noSelectionSlot = True
                canvas_obj = getattr(win, "canvas", None)
                if canvas_obj is not None and hasattr(canvas_obj, "selectShapes"):
                    canvas_obj.selectShapes(shape_list)
                selected_ids = {id(s) for s in shape_list}
                with QtCore.QSignalBlocker(label_list):
                    for idx in range(label_list.count()):
                        it = label_list.item(idx)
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
                win._noSelectionSlot = False
            if not callable(callback):
                return
            try:
                callback()
            except Exception as exc:
                logger.debug("Failed running label-list action callback: %s", exc)

        def on_shape_delete_requested(shape: Shape) -> None:
            delete_fn = getattr(win, "deleteSelectedShapes", None)
            if shape is not None and callable(delete_fn):
                _select_shapes_and_run([shape], delete_fn)

        def on_shapes_delete_requested(shapes: list[Shape]) -> None:
            delete_fn = getattr(win, "deleteSelectedShapes", None)
            if callable(delete_fn):
                _select_shapes_and_run(shapes, delete_fn)

        def on_shapes_switch_requested(shapes: list[Shape]) -> None:
            shape_list = [s for s in (shapes or []) if s is not None]
            switch_fn = getattr(win, "switchSelectedShapeLabels", None)
            if len(shape_list) == 2 and callable(switch_fn):
                _select_shapes_and_run(shape_list, switch_fn)

        def on_shape_edit_label_requested(shape: Shape) -> None:
            edit_fn = getattr(win, "editLabel", None)
            if shape is not None and callable(edit_fn):
                _select_shapes_and_run([shape], edit_fn)

        def on_shapes_lock_toggle_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "toggleLockSelectedShapes"):
                _select_shapes_and_run(shapes, win.toggleLockSelectedShapes)

        def on_shapes_fit_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "fitSelection"):
                _select_shapes_and_run(shapes, win.fitSelection)

        def on_shapes_copy_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "copySelectedShapes"):
                _select_shapes_and_run(shapes, win.copySelectedShapes)

        def on_shapes_duplicate_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "duplicateSelectedShapes"):
                _select_shapes_and_run(shapes, win.duplicateSelectedShapes)

        def on_shapes_merge_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "mergeSelectedShapes"):
                _select_shapes_and_run(shapes, win.mergeSelectedShapes)

        def on_shapes_view_only_requested(shapes: list[Shape]) -> None:
            if hasattr(win, "viewOnlyShapes"):
                win.viewOnlyShapes(shapes)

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
                sig = getattr(label_list, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect()
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "labelList.%s disconnect skipped: %s", sig_name, exc
                        )
            if uniq_label_list is not None:
                for sig_name in (
                    "labelColorChangeRequested",
                    "labelColorResetRequested",
                ):
                    sig = getattr(uniq_label_list, sig_name, None)
                    if sig is not None:
                        try:
                            sig.disconnect()
                        except (AttributeError, RuntimeError, TypeError) as exc:
                            logger.debug(
                                "uniqLabelList.%s disconnect skipped: %s", sig_name, exc
                            )

        choose_color_fn = getattr(win, "_choose_label_color", None)
        reset_color_fn = getattr(win, "_reset_label_color", None)
        signal_bindings = [
            (label_list, "shapeVisibilityChanged", on_shape_visibility_changed),
            (label_list, "shapeDeleteRequested", on_shape_delete_requested),
            (label_list, "shapesDeleteRequested", on_shapes_delete_requested),
            (label_list, "shapesSwitchRequested", on_shapes_switch_requested),
            (label_list, "shapeEditLabelRequested", on_shape_edit_label_requested),
            (
                label_list,
                "shapesLockToggleRequested",
                on_shapes_lock_toggle_requested,
            ),
            (label_list, "shapesFitRequested", on_shapes_fit_requested),
            (label_list, "shapesCopyRequested", on_shapes_copy_requested),
            (
                label_list,
                "shapesDuplicateRequested",
                on_shapes_duplicate_requested,
            ),
            (label_list, "shapesMergeRequested", on_shapes_merge_requested),
            (label_list, "shapesViewOnlyRequested", on_shapes_view_only_requested),
            (label_list, "labelColorChangeRequested", choose_color_fn),
            (label_list, "labelColorResetRequested", reset_color_fn),
        ]
        if uniq_label_list is not None:
            signal_bindings.extend(
                [
                    (
                        uniq_label_list,
                        "labelColorChangeRequested",
                        choose_color_fn,
                    ),
                    (uniq_label_list, "labelColorResetRequested", reset_color_fn),
                ]
            )
        for widget, sig_name, handler in signal_bindings:
            sig = getattr(widget, sig_name, None)
            if sig is not None and callable(handler):
                try:
                    sig.connect(handler)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug("Failed connecting %s signal: %s", sig_name, exc)

        if not getattr(win, "_label_list_shortcuts_setup", False) and isinstance(
            label_list, QtWidgets.QWidget
        ):
            win._label_list_shortcuts_setup = True
            win._label_list_shortcuts = []

            def _delete_selected_from_label_list() -> None:
                delete_fn = getattr(win, "deleteSelectedShapes", None)
                if label_list.selectedItems() and callable(delete_fn):
                    delete_fn()

            delete_seqs = (
                QtGui.QKeySequence(Qt.Key_Delete),
                QtGui.QKeySequence(Qt.Key_Backspace),
                QtGui.QKeySequence("Meta+Backspace"),
            )
            for seq in delete_seqs:
                shortcut = QtWidgets.QShortcut(seq, label_list)
                shortcut.setContext(Qt.WidgetWithChildrenShortcut)
                shortcut.activated.connect(_delete_selected_from_label_list)
                win._label_list_shortcuts.append(shortcut)

            select_all = QtWidgets.QShortcut(QtGui.QKeySequence.SelectAll, label_list)
            select_all.setContext(Qt.WidgetWithChildrenShortcut)
            select_all.activated.connect(label_list.selectAll)
            win._label_list_shortcuts.append(select_all)

    def setup_file_list_connections(self) -> None:
        win = self._window
        file_list = getattr(win, "fileListWidget", None)
        if file_list is None:
            return
        if getattr(win, "_file_list_connections_setup", False):
            return
        win._file_list_connections_setup = True

        file_list.currentItemChanged.connect(
            self._win_method(
                "_on_file_list_current_item_changed",
                self.on_file_list_current_item_changed,
            )
        )
        file_list.itemChanged.connect(
            self._win_method(
                "_on_file_list_item_changed",
                self.on_file_list_item_changed,
            )
        )

    def checked_file_paths(self) -> list[str]:
        file_list = getattr(self._window, "fileListWidget", None)
        if file_list is None:
            return []
        checked: list[str] = []
        for idx in range(file_list.count()):
            item = file_list.item(idx)
            if item is None:
                continue
            if item.isHidden():
                continue
            if item.checkState() != Qt.Unchecked:
                checked.append(item.text())
        return checked

    def try_open_pdf_from_file_list_path(self, path_text: str) -> bool:
        path = Path(str(path_text or "").strip())
        if str(path.suffix or "").lower() != ".pdf":
            return False
        try:
            resolve_pdf = getattr(self._window, "_resolve_pdf_manager", None)
            manager = resolve_pdf() if callable(resolve_pdf) else None
            if manager is not None:
                manager.show_pdf_in_viewer(str(path))
                return True
        except Exception:
            return False
        return False

    def set_current_file_item(self, path: str) -> None:
        win = self._window
        if not path:
            return
        file_list = getattr(win, "fileListWidget", None)
        if file_list is None:
            return
        matches = file_list.findItems(path, Qt.MatchExactly)
        if not matches:
            return
        current = file_list.currentItem()
        if current is matches[0]:
            return
        blocker = QtCore.QSignalBlocker(file_list)
        try:
            file_list.setCurrentItem(matches[0])
            file_list.scrollToItem(
                matches[0], QtWidgets.QAbstractItemView.PositionAtCenter
            )
        finally:
            del blocker
        try:
            if hasattr(win, "_update_file_selection_counter"):
                win._update_file_selection_counter()
        except Exception as exc:
            logger.debug(
                "Failed updating file selection counter after refresh: %s", exc
            )

    def nearest_checked_file_path(self, row: int) -> str | None:
        file_list = getattr(self._window, "fileListWidget", None)
        if file_list is None:
            return None
        count = file_list.count()
        if count <= 0:
            return None

        for idx in range(max(0, row), count):
            it = file_list.item(idx)
            if it is not None and not it.isHidden() and it.checkState() != Qt.Unchecked:
                return it.text()
        for idx in range(min(row - 1, count - 1), -1, -1):
            it = file_list.item(idx)
            if it is not None and not it.isHidden() and it.checkState() != Qt.Unchecked:
                return it.text()
        return None

    def on_file_list_current_item_changed(self, current: Any, previous: Any) -> None:
        win = self._window
        try:
            if hasattr(win, "_update_file_selection_counter"):
                win._update_file_selection_counter()
        except Exception as exc:
            logger.debug(
                "Failed updating file selection counter on current item change: %s", exc
            )
        if current is None:
            return
        if getattr(win, "video_loader", None) is not None:
            return

        path = current.text()
        if not path:
            return
        if current.checkState() == Qt.Unchecked:
            may_continue = getattr(win, "mayContinue", None)
            file_list = getattr(win, "fileListWidget", None)
            if (
                getattr(win, "filename", None) is not None
                and callable(may_continue)
                and not may_continue()
            ):
                if file_list is not None:
                    blocker = QtCore.QSignalBlocker(file_list)
                    try:
                        file_list.setCurrentItem(previous)
                    finally:
                        del blocker
                return
            reset_state = getattr(win, "resetState", None)
            if callable(reset_state):
                reset_state()
            set_title = getattr(win, "setWindowTitle", None)
            if callable(set_title):
                set_title("Annolid")
            return
        if getattr(win, "filename", None) == path:
            return

        may_continue = getattr(win, "mayContinue", None)
        if callable(may_continue) and not may_continue():
            file_list = getattr(win, "fileListWidget", None)
            if file_list is not None:
                blocker = QtCore.QSignalBlocker(file_list)
                try:
                    file_list.setCurrentItem(previous)
                finally:
                    del blocker
            return

        if self._win_method(
            "_try_open_pdf_from_file_list_path",
            self.try_open_pdf_from_file_list_path,
        )(path):
            return
        load_file = getattr(win, "loadFile", None)
        if callable(load_file):
            load_file(path)
        if getattr(win, "caption_widget", None) is not None:
            win.caption_widget.set_image_path(getattr(win, "filename", None))
        update_frame = getattr(win, "_update_frame_display_and_emit_update", None)
        if callable(update_frame):
            update_frame()

    def on_file_list_item_changed(self, item: Any) -> None:
        win = self._window
        if item is None:
            return
        if getattr(win, "video_loader", None) is not None:
            return
        path = item.text()
        if not path:
            return

        file_list = getattr(win, "fileListWidget", None)
        if file_list is None:
            return

        if item.checkState() == Qt.Unchecked:
            if getattr(win, "filename", None) == path:
                may_continue = getattr(win, "mayContinue", None)
                if callable(may_continue) and not may_continue():
                    with QtCore.QSignalBlocker(file_list):
                        item.setCheckState(Qt.Checked)
                    return
                fallback_path = self._win_method(
                    "_nearest_checked_file_path",
                    self.nearest_checked_file_path,
                )(file_list.row(item))
                if fallback_path:
                    self._win_method(
                        "_set_current_file_item",
                        self.set_current_file_item,
                    )(fallback_path)
                    if not self._win_method(
                        "_try_open_pdf_from_file_list_path",
                        self.try_open_pdf_from_file_list_path,
                    )(fallback_path):
                        load_file = getattr(win, "loadFile", None)
                        if callable(load_file):
                            load_file(fallback_path)
                        if getattr(win, "caption_widget", None) is not None:
                            win.caption_widget.set_image_path(
                                getattr(win, "filename", None)
                            )
                        update_frame = getattr(
                            win, "_update_frame_display_and_emit_update", None
                        )
                        if callable(update_frame):
                            update_frame()
                else:
                    reset_state = getattr(win, "resetState", None)
                    if callable(reset_state):
                        reset_state()
                    set_title = getattr(win, "setWindowTitle", None)
                    if callable(set_title):
                        set_title("Annolid")
            return

        if item.checkState() != Qt.Unchecked and file_list.currentItem() is item:
            active_filename = str(getattr(win, "filename", "") or "")
            active_image_path = str(getattr(win, "imagePath", "") or "")
            if path and (active_filename == path or active_image_path == path):
                return
            may_continue = getattr(win, "mayContinue", None)
            if callable(may_continue) and not may_continue():
                with QtCore.QSignalBlocker(file_list):
                    item.setCheckState(Qt.Unchecked)
                return
            if self._win_method(
                "_try_open_pdf_from_file_list_path",
                self.try_open_pdf_from_file_list_path,
            )(path):
                return
            load_file = getattr(win, "loadFile", None)
            if callable(load_file):
                load_file(path)
            if getattr(win, "caption_widget", None) is not None:
                win.caption_widget.set_image_path(getattr(win, "filename", None))
            update_frame = getattr(win, "_update_frame_display_and_emit_update", None)
            if callable(update_frame):
                update_frame()
