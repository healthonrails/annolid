from __future__ import annotations

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    keypoint_visibility_from_shape_object,
    set_keypoint_visibility_on_shape_object,
)
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.label_visibility_list_controller import (
    LabelVisibilityListController,
)
from annolid.gui.shape import Shape
from annolid.gui.window_base import AnnolidLabelListItem
from annolid.utils.logger import logger
from annolid.utils.zone_shapes import is_zone_shape_payload


def _label_visibility_list_controller_for(
    host: object,
) -> LabelVisibilityListController:
    return resolve_window_controller(
        host,
        mixin_cls=LabelPanelMixin,
        prop_name="label_visibility_list_controller",
        cache_attr="_label_visibility_list_controller",
        factory=LabelVisibilityListController,
    )


class LabelPanelMixin:
    """Label/file list synchronization and keypoint visibility controls."""

    @property
    def label_visibility_list_controller(self) -> LabelVisibilityListController:
        return _label_visibility_list_controller_for(self)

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
        from annolid.gui.file_dock import resolve_pdf_manager

        return resolve_pdf_manager(self)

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
        _label_visibility_list_controller_for(
            self
        ).cancel_pending_shape_visibility_apply()

    def _schedule_shape_visibility_apply(self) -> None:
        """Coalesce repeated shape visibility changes into one cancellable deferred apply."""
        _label_visibility_list_controller_for(self).schedule_shape_visibility_apply()

    def _apply_pending_shape_visibility_changes(self) -> None:
        """Apply queued visibility changes after the current event loop turn."""
        _label_visibility_list_controller_for(
            self
        ).apply_pending_shape_visibility_changes()

    def _setup_label_list_connections(self) -> None:
        _label_visibility_list_controller_for(self).setup_label_list_connections()

    def _setup_file_list_connections(self) -> None:
        _label_visibility_list_controller_for(self).setup_file_list_connections()

    def _checked_file_paths(self) -> list[str]:
        return _label_visibility_list_controller_for(self).checked_file_paths()

    def _try_open_pdf_from_file_list_path(self, path_text: str) -> bool:
        return _label_visibility_list_controller_for(
            self
        ).try_open_pdf_from_file_list_path(path_text)

    def _set_current_file_item(self, path: str) -> None:
        _label_visibility_list_controller_for(self).set_current_file_item(path)

    def _nearest_checked_file_path(self, row: int) -> str | None:
        return _label_visibility_list_controller_for(self).nearest_checked_file_path(
            row
        )

    def _on_file_list_current_item_changed(self, current, previous) -> None:
        _label_visibility_list_controller_for(self).on_file_list_current_item_changed(
            current, previous
        )

    def _on_file_list_item_changed(self, item) -> None:
        _label_visibility_list_controller_for(self).on_file_list_item_changed(item)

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
        was_zone = is_zone_shape_payload(shape)
        bool_flags = {k: v for k, v in raw_flags.items() if isinstance(v, bool)}
        if was_zone:
            bool_flags.setdefault("zone", True)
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
        if not is_zone and isinstance(getattr(shape, "other_data", None), dict):
            for key in zone_meta_keys | {"zone"}:
                shape.other_data.pop(key, None)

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
