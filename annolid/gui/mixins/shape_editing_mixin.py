from __future__ import annotations

import inspect

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.shape_creation_controller import ShapeCreationController
from annolid.gui.polygon_tools import collapse_polygon_shape
from annolid.gui.polygon_tools import is_collapsed_polygon
from annolid.gui.polygon_tools import restore_polygon_shape
from annolid.utils.logger import logger
from annolid.utils.zone_shapes import is_zone_shape_payload


def _shape_creation_controller_for(host: object) -> ShapeCreationController:
    return resolve_window_controller(
        host,
        mixin_cls=ShapeEditingMixin,
        prop_name="shape_creation_controller",
        cache_attr="_shape_creation_controller",
        factory=ShapeCreationController,
    )


class ShapeEditingMixin:
    """Shape list/canvas editing actions."""

    @property
    def shape_creation_controller(self) -> ShapeCreationController:
        return _shape_creation_controller_for(self)

    def _load_shapes_preserving_caption(self, shapes, *, replace: bool = True) -> None:
        load_fn = getattr(self, "loadShapes", None)
        if not callable(load_fn):
            editor = (
                self._active_shape_editor()
                if hasattr(self, "_active_shape_editor")
                else getattr(self, "canvas", None)
            )
            if editor is not None and hasattr(editor, "loadShapes"):
                editor.loadShapes(shapes, replace=replace)
            return
        try:
            params = inspect.signature(load_fn).parameters
            supports_preserve = "preserve_caption" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            supports_preserve = False
        if supports_preserve:
            load_fn(shapes, replace=replace, preserve_caption=True)
        else:
            load_fn(shapes, replace=replace)

    def _sync_shape_visibility_without_signal(self, shape, visible: bool) -> bool:
        visible_flag = bool(visible)
        synced = False

        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "setShapeVisible"):
            try:
                canvas.setShapeVisible(
                    shape,
                    visible_flag,
                    emit_selection=False,
                )
                synced = True
            except TypeError:
                try:
                    canvas.setShapeVisible(shape, visible_flag)
                    synced = True
                except Exception as exc:
                    logger.debug(
                        "Failed syncing shape visibility on canvas fallback call: %s",
                        exc,
                    )
            except Exception as exc:
                logger.debug("Failed syncing shape visibility on canvas: %s", exc)

        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "setShapeVisible"):
            try:
                large_view.setShapeVisible(
                    shape,
                    visible_flag,
                    emit_selection=False,
                )
                synced = True
            except TypeError:
                try:
                    large_view.setShapeVisible(shape, visible_flag)
                    synced = True
                except Exception as exc:
                    logger.debug(
                        "Failed syncing shape visibility on tiled view fallback call: %s",
                        exc,
                    )
            except Exception as exc:
                logger.debug("Failed syncing shape visibility on tiled view: %s", exc)

        try:
            item = self._label_list_item_for_shape(shape)
        except Exception:
            item = None
        if item is not None:
            try:
                with QtCore.QSignalBlocker(self.labelList):
                    item.setCheckState(Qt.Checked if visible_flag else Qt.Unchecked)
                    item.setData(
                        self.labelList.VISIBILITY_STATE_ROLE,
                        bool(visible_flag),
                    )
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed updating labelList visibility checkbox: %s", exc)

        return synced

    def _active_shape_editor(self):
        if getattr(self, "_active_image_view", "canvas") == "tiled":
            editor = getattr(self, "large_image_view", None)
            if editor is not None and hasattr(editor, "setLastLabel"):
                return editor
        return self.canvas

    def remLabels(self, shapes) -> None:
        super().remLabels(shapes)
        self._rebuild_unique_label_list()

    def deleteSelectedShapes(self, _value=False) -> None:
        # Prefer explicit selection from Label Instances dock when available.
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return

        active_editor = self._active_shape_editor()
        selected_shapes = []
        for item in self.labelList.selectedItems():
            try:
                shape = item.shape()
            except Exception:
                shape = None
            if shape is not None:
                selected_shapes.append(shape)
        if selected_shapes:
            try:
                canvas.selectShapes(selected_shapes)
            except Exception as exc:
                logger.debug(
                    "Failed syncing labelList selection to canvas before delete: %s",
                    exc,
                )

        if active_editor is not canvas and not selected_shapes:
            editor_selection = list(getattr(active_editor, "selectedShapes", []) or [])
            if editor_selection:
                try:
                    canvas.selectShapes(editor_selection)
                except Exception as exc:
                    logger.debug(
                        "Failed syncing active editor selection to canvas: %s", exc
                    )

        had_selection = bool(getattr(canvas, "selectedShapes", None))
        all_locked = had_selection and all(s.is_locked() for s in canvas.selectedShapes)
        deleted = canvas.deleteSelected() or []
        if deleted and active_editor is not canvas:
            try:
                if hasattr(active_editor, "set_selected_shapes"):
                    active_editor.set_selected_shapes([])
                elif hasattr(active_editor, "selectedShapes"):
                    active_editor.selectedShapes = []
            except Exception as exc:
                logger.debug(
                    "Failed clearing active editor selection after delete: %s", exc
                )
            try:
                if hasattr(active_editor, "set_shapes"):
                    active_editor.set_shapes(getattr(canvas, "shapes", []))
            except Exception as exc:
                logger.debug(
                    "Failed refreshing active editor shapes after delete: %s", exc
                )

        if deleted:
            self.remLabels(deleted)
            self.setDirty()
            try:
                self.labelList.clearSelection()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed clearing labelList selection after delete: %s", exc
                )
        elif all_locked:
            try:
                self.statusBar().showMessage(
                    self.tr(
                        "Selected shape(s) are locked. Unlock (Ctrl+Shift+L) before deleting."
                    ),
                    3000,
                )
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed showing locked shape delete status message: %s", exc
                )

    def canMergeSelectedShapes(self) -> bool:
        canvas = self.canvas
        if (
            self._active_shape_editor() is not canvas
            or not canvas.editing()
            or len(canvas.selectedShapes) < 2
        ):
            return False
        selected = list(canvas.selectedShapes)
        if any(
            s.is_locked() or not bool(getattr(s, "visible", True)) for s in selected
        ):
            return False
        if all(
            s.shape_type == "mask" and getattr(s, "mask", None) is not None
            for s in selected
        ):
            return True
        if all(str(getattr(s, "shape_type", "")).lower() == "point" for s in selected):
            from annolid.gui.pose_instance_merge import group_pose_instance_shapes

            candidate_labels = {
                str(getattr(s, "label", "") or "").strip()
                for s in (getattr(canvas, "shapes", None) or ())
                if str(getattr(s, "shape_type", "") or "").lower() != "point"
            }
            groups = group_pose_instance_shapes(
                selected,
                pose_schema=getattr(canvas, "_pose_schema", None),
                candidate_labels=candidate_labels,
            )
            return len(groups) >= 2
        return all(
            s.shape_type in {"polygon", "rectangle", "oriented_rectangle"}
            and getattr(s, "mask", None) is None
            for s in selected
        )

    def mergeSelectedShapes(self, _value=False) -> bool:
        from qtpy import QtWidgets
        from shapely.errors import ShapelyError
        from annolid.gui.shape_merge import merge_shapes

        if not self.canMergeSelectedShapes():
            return False
        selected_ids = {id(s) for s in self.canvas.selectedShapes}
        selected = [s for s in self.canvas.shapes if id(s) in selected_ids]
        if selected and all(
            str(getattr(s, "shape_type", "")).lower() == "point" for s in selected
        ):
            return self.mergePoseInstances(interactive=False)
        try:
            merged = merge_shapes(selected)
        except (ValueError, ShapelyError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cannot Merge Shapes", str(exc))
            return False
        replacement = []
        for shape in self.canvas.shapes:
            if shape is selected[0]:
                replacement.append(merged)
            if id(shape) not in selected_ids:
                replacement.append(shape)
        if not self.canvas.shapesBackups:
            self.canvas.storeShapes()
        self.canvas.deSelectShape()
        self._load_shapes_preserving_caption(replacement, replace=True)
        self.canvas.selectShapes([merged])
        self.setDirty()
        return True

    def mergePoseInstances(
        self,
        survivor_key=None,
        donor_key=None,
        *,
        interactive: bool = True,
    ) -> bool:
        """Merge two partial pose instances on the current frame into one."""
        from annolid.gui.pose_instance_merge import (
            group_pose_instance_shapes,
            merge_pose_instance_shapes,
        )

        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return False
        pose_schema = getattr(canvas, "_pose_schema", None)
        all_shapes = list(getattr(canvas, "shapes", ()) or ())
        groups = group_pose_instance_shapes(all_shapes, pose_schema=pose_schema)
        if len(groups) < 2:
            if interactive:
                QtWidgets.QMessageBox.information(
                    self,
                    self.tr("Merge Pose Instances"),
                    self.tr(
                        "At least two pose instances (groups of point keypoints) are "
                        "required on the current frame to merge."
                    ),
                )
            return False

        by_key = {g.bucket_key: g for g in groups}
        survivor_group = by_key.get(survivor_key) if survivor_key is not None else None
        donor_group = by_key.get(donor_key) if donor_key is not None else None

        if survivor_group is None or donor_group is None:
            selected = list(getattr(canvas, "selectedShapes", ()) or ())
            selected_ids = {id(s) for s in selected}
            selected_groups = [
                g for g in groups if any(id(s) in selected_ids for s in g.shapes)
            ]
            if len(selected_groups) >= 2 and not interactive:
                survivor_group = survivor_group or selected_groups[0]
                donor_group = donor_group or selected_groups[1]
            elif len(groups) == 2 and not interactive:
                survivor_group = survivor_group or groups[0]
                donor_group = donor_group or groups[1]
            elif interactive:
                dialog = QtWidgets.QDialog(self)
                dialog.setWindowTitle(self.tr("Merge Partial Pose Instances"))
                dlg_layout = QtWidgets.QVBoxLayout(dialog)
                dlg_layout.addWidget(
                    QtWidgets.QLabel(
                        self.tr(
                            "Keep keypoints from the Survivor instance and adopt missing "
                            "or occluded keypoints from the Donor instance:"
                        )
                    )
                )
                form = QtWidgets.QFormLayout()
                surv_combo = QtWidgets.QComboBox(dialog)
                donor_combo = QtWidgets.QComboBox(dialog)
                for g in groups:
                    surv_combo.addItem(g.display_name, g.bucket_key)
                    donor_combo.addItem(g.display_name, g.bucket_key)
                if survivor_group is not None:
                    idx = surv_combo.findData(survivor_group.bucket_key)
                    if idx >= 0:
                        surv_combo.setCurrentIndex(idx)
                elif selected_groups:
                    idx = surv_combo.findData(selected_groups[0].bucket_key)
                    if idx >= 0:
                        surv_combo.setCurrentIndex(idx)
                default_donor = donor_group or (
                    selected_groups[1]
                    if len(selected_groups) >= 2
                    else next(
                        (g for g in groups if g.bucket_key != surv_combo.currentData()),
                        groups[-1],
                    )
                )
                d_idx = donor_combo.findData(default_donor.bucket_key)
                if d_idx >= 0:
                    donor_combo.setCurrentIndex(d_idx)
                form.addRow(self.tr("Keep (Survivor):"), surv_combo)
                form.addRow(self.tr("Merge & remove (Donor):"), donor_combo)
                dlg_layout.addLayout(form)
                buttons = QtWidgets.QDialogButtonBox(
                    QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
                    parent=dialog,
                )
                buttons.accepted.connect(dialog.accept)
                buttons.rejected.connect(dialog.reject)
                dlg_layout.addWidget(buttons)
                if dialog.exec_() != QtWidgets.QDialog.Accepted:
                    return False
                survivor_group = by_key.get(surv_combo.currentData())
                donor_group = by_key.get(donor_combo.currentData())

        if (
            survivor_group is None
            or donor_group is None
            or survivor_group.bucket_key == donor_group.bucket_key
        ):
            if interactive:
                QtWidgets.QMessageBox.warning(
                    self,
                    self.tr("Merge Pose Instances"),
                    self.tr("Please select two distinct pose instances to merge."),
                )
            return False

        if any(
            getattr(s, "is_locked", lambda: False)()
            for s in list(survivor_group.shapes) + list(donor_group.shapes)
        ):
            if interactive:
                QtWidgets.QMessageBox.warning(
                    self,
                    self.tr("Merge Pose Instances"),
                    self.tr("Unlock both pose instances before merging."),
                )
            return False

        try:
            result = merge_pose_instance_shapes(
                all_shapes,
                survivor_group.shapes,
                donor_group.shapes,
                pose_schema=pose_schema,
            )
        except ValueError as exc:
            if interactive:
                QtWidgets.QMessageBox.warning(
                    self, self.tr("Cannot Merge Pose Instances"), str(exc)
                )
            return False

        if not getattr(canvas, "shapesBackups", None):
            canvas.storeShapes()
        canvas.deSelectShape()
        self._load_shapes_preserving_caption(result.shapes, replace=True)

        # Select the merged survivor instance keypoints.
        merged_groups = group_pose_instance_shapes(
            list(getattr(canvas, "shapes", ()) or ()),
            pose_schema=pose_schema,
        )
        merged_survivor = next(
            (g for g in merged_groups if g.bucket_key == survivor_group.bucket_key),
            None,
        )
        if merged_survivor is not None and hasattr(canvas, "selectShapes"):
            canvas.selectShapes(list(merged_survivor.shapes))
        if hasattr(self, "setDirty"):
            self.setDirty()
        try:
            self.statusBar().showMessage(
                self.tr(
                    "Merged '%s' into '%s' (+%d keypoint(s) adopted, %d duplicate(s) removed)."
                )
                % (
                    result.donor_label,
                    result.survivor_label,
                    len(result.adopted_keypoints),
                    result.removed_donor_count,
                ),
                4000,
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing pose merge status message: %s", exc)
        return True

    def viewOnlyShapes(self, shapes) -> int:
        """Show only ``shapes`` on the canvas and hide all other shapes."""
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return 0
        target_ids = {id(s) for s in (shapes or ()) if s is not None}
        if not target_ids:
            return 0
        if hasattr(canvas, "setInstanceFocusMode"):
            canvas.setInstanceFocusMode("manual")
        all_shapes = list(getattr(canvas, "shapes", ()) or ())
        changed = 0
        for shape in all_shapes:
            want = id(shape) in target_ids
            if want and is_collapsed_polygon(shape):
                try:
                    restore_polygon_shape(shape)
                except Exception as exc:
                    logger.debug(
                        "Failed restoring collapsed polygon during view-only toggle: %s",
                        exc,
                    )
            if bool(getattr(shape, "visible", True)) != want:
                changed += 1
            self._sync_shape_visibility_without_signal(shape, want)
        if hasattr(canvas, "selectShapes"):
            canvas.selectShapes([s for s in all_shapes if id(s) in target_ids])
        if hasattr(self, "_refresh_shape_views"):
            self._refresh_shape_views()
        else:
            canvas.update()
        if changed:
            if hasattr(canvas, "storeShapes"):
                canvas.storeShapes()
            if hasattr(self, "setDirty"):
                self.setDirty()
        return changed

    def duplicateSelectedShapes(self, _value=False) -> None:
        duplicated = self.canvas.duplicateSelectedShapes() or []
        if not duplicated:
            return
        existing_ids: set[int] = set()
        for idx in range(self.labelList.count()):
            try:
                shape = self.labelList.item(idx).shape()
                if shape is not None:
                    existing_ids.add(id(shape))
            except Exception:
                continue
        for shape in duplicated:
            if shape is not None and id(shape) not in existing_ids:
                self.addLabel(shape, rebuild_unique=False)
        if (
            hasattr(self.canvas, "isNegativeFrame")
            and self.canvas.isNegativeFrame()
            and any(not is_zone_shape_payload(s) for s in duplicated if s is not None)
        ):
            self.canvas.setNegativeFrame(False)
        if getattr(self, "large_image_view", None) is not None:
            self.large_image_view.set_shapes(self.canvas.shapes)
        self._rebuild_unique_label_list()
        self.shapeSelectionChanged(duplicated)
        self.setDirty()

    def _collect_selected_shapes_for_action(self) -> list:
        canvas = getattr(self, "canvas", None)
        selected = list(getattr(canvas, "selectedShapes", None) or [])
        if selected:
            return selected
        result = []
        label_list = getattr(self, "labelList", None)
        if label_list is not None:
            for item in label_list.selectedItems():
                shape = item.shape() if hasattr(item, "shape") else None
                if shape is not None and not any(s is shape for s in result):
                    result.append(shape)
        return result

    def copySelectedShapes(self, _value=False) -> list:
        selected = self._collect_selected_shapes_for_action()
        if not selected:
            return []
        copied = []
        for shape in selected:
            clone = shape.copy()
            clone.locked = False
            if isinstance(getattr(clone, "other_data", None), dict):
                clone.other_data.pop("overlay_locked", None)
            clone.selected = False
            clone.shared_vertex_ids = []
            clone.shared_edge_ids = []
            copied.append(clone)
        self._copied_shapes = copied
        paste_action = getattr(getattr(self, "actions", None), "pasteShapes", None)
        if paste_action is not None:
            paste_action.setEnabled(True)
        try:
            self.statusBar().showMessage(
                self.tr("Copied %d shape(s).") % len(copied), 2500
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing copied shapes status message: %s", exc)
        return list(copied)

    @staticmethod
    def _shape_coord_signature(shape) -> tuple:
        pts = tuple(
            (round(float(p.x()), 2), round(float(p.y()), 2))
            for p in (getattr(shape, "points", None) or [])
        )
        return (str(getattr(shape, "shape_type", "") or ""), pts)

    def pasteSelectedShapes(self, _value=False) -> list:
        canvas = getattr(self, "canvas", None)
        clipboard = list(getattr(self, "_copied_shapes", None) or [])
        if canvas is None or not clipboard:
            return []
        pasted = []
        for template in clipboard:
            clone = template.copy()
            clone.locked = False
            if isinstance(getattr(clone, "other_data", None), dict):
                clone.other_data.pop("overlay_locked", None)
            clone.selected = False
            clone.shared_vertex_ids = []
            clone.shared_edge_ids = []
            pasted.append(clone)

        existing_sigs = {
            self._shape_coord_signature(s)
            for s in (getattr(canvas, "shapes", None) or [])
        }
        if any(self._shape_coord_signature(s) in existing_sigs for s in pasted):
            canvas.boundedShiftShapes(pasted)

        for shape in pasted:
            canvas.shapes.append(shape)
            canvas.visible[id(shape)] = bool(getattr(shape, "visible", True))
            self.addLabel(shape, rebuild_unique=False)
        if (
            hasattr(canvas, "isNegativeFrame")
            and canvas.isNegativeFrame()
            and any(not is_zone_shape_payload(s) for s in pasted)
        ):
            canvas.setNegativeFrame(False)
        if hasattr(canvas, "_shared_finalize_topology_edit"):
            canvas._shared_finalize_topology_edit()
        canvas.storeShapes()
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "set_shapes"):
            try:
                large_view.set_shapes(canvas.shapes)
            except Exception as exc:
                logger.debug("Failed syncing pasted shapes to tiled view: %s", exc)
        self._rebuild_unique_label_list()
        canvas.selectShapes(pasted)
        canvas.update()
        self.setDirty()
        return pasted

    def selectAllShapes(self, _value=False) -> list:
        canvas = getattr(self, "canvas", None)
        if canvas is None or not hasattr(canvas, "selectAllVisibleShapes"):
            return []
        if not canvas.editing() and hasattr(self, "toggleDrawMode"):
            self.toggleDrawMode(True)
        return canvas.selectAllVisibleShapes()

    def setSelectedShapesLocked(self, locked: bool) -> int:
        selected = self._collect_selected_shapes_for_action()
        if not selected:
            return 0
        target = bool(locked)
        changed = []
        for shape in selected:
            was_locked = (
                bool(shape.is_locked())
                if hasattr(shape, "is_locked")
                else bool(getattr(shape, "locked", False))
            )
            if was_locked != target:
                shape.locked = target
                if not target and isinstance(getattr(shape, "other_data", None), dict):
                    shape.other_data.pop("overlay_locked", None)
                changed.append(shape)
        if not changed:
            return 0
        canvas = getattr(self, "canvas", None)
        if canvas is not None:
            canvas.storeShapes()
        if hasattr(self, "_refresh_label_list_items_for_shapes"):
            self._refresh_label_list_items_for_shapes(changed)
        if hasattr(self, "_refresh_shape_views"):
            self._refresh_shape_views()
        elif canvas is not None:
            canvas.update()
        self.shapeSelectionChanged(selected)
        self.setDirty()
        try:
            verb = "Locked" if target else "Unlocked"
            self.statusBar().showMessage(
                self.tr("%s %d shape(s).") % (verb, len(changed)), 2500
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing lock toggle status message: %s", exc)
        return len(changed)

    def toggleLockSelectedShapes(self, _value=False) -> bool:
        selected = self._collect_selected_shapes_for_action()
        if not selected:
            return False
        all_locked = all(s.is_locked() for s in selected)
        target = not all_locked
        self.setSelectedShapesLocked(target)
        return target

    def _set_all_shapes_visible(self, visible: bool) -> int:
        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return 0
        shapes = list(getattr(canvas, "shapes", None) or [])
        if not shapes:
            return 0
        visible_flag = bool(visible)
        changed = 0
        for shape in shapes:
            if visible_flag and is_collapsed_polygon(shape):
                try:
                    restore_polygon_shape(shape)
                except Exception as exc:
                    logger.debug(
                        "Failed restoring collapsed polygon during toggle-all visibility: %s",
                        exc,
                    )
            if bool(getattr(shape, "visible", True)) != visible_flag:
                changed += 1
            self._sync_shape_visibility_without_signal(shape, visible_flag)
        if not visible_flag and getattr(canvas, "selectedShapes", None):
            canvas.deSelectShape()
        if hasattr(self, "_refresh_shape_views"):
            self._refresh_shape_views()
        else:
            canvas.update()
        if hasattr(self, "_update_polygon_tool_action_state"):
            try:
                self._update_polygon_tool_action_state()
            except Exception as exc:
                logger.debug("Failed updating polygon tool action state: %s", exc)
        if changed:
            if hasattr(canvas, "storeShapes"):
                canvas.storeShapes()
            self.setDirty()
        return changed

    def showAllShapes(self, _value=False) -> int:
        return self._set_all_shapes_visible(True)

    def hideAllShapes(self, _value=False) -> int:
        return self._set_all_shapes_visible(False)

    def toggleAllShapes(self, _value=False) -> int:
        canvas = getattr(self, "canvas", None)
        shapes = (
            list(getattr(canvas, "shapes", None) or []) if canvas is not None else []
        )
        if not shapes:
            return 0
        any_visible = any(bool(getattr(s, "visible", True)) for s in shapes)
        return self._set_all_shapes_visible(not any_visible)

    def undoLastPointAction(self, _value=False) -> None:
        editor = self._active_shape_editor()
        if editor is not None and hasattr(editor, "undoLastPoint"):
            editor.undoLastPoint()

    def addPointToEdgeAction(self, _value=False) -> bool:
        canvas = getattr(self, "canvas", None)
        if canvas is None or not hasattr(canvas, "addPointToEdge"):
            return False
        if canvas.addPointToEdge():
            canvas.storeShapes()
            self.setDirty()
            return True
        return False

    def toggleShowLabelNames(self, enabled: bool) -> None:
        flag = bool(enabled)
        canvas_cfg = self._config.setdefault("canvas", {})
        if isinstance(canvas_cfg, dict):
            canvas_cfg["show_label_names"] = flag
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "setShowLabelNames"):
            canvas.setShowLabelNames(flag)
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "setShowLabelNames"):
            large_view.setShowLabelNames(flag)

    def toggleShowBehaviorOverlay(self, enabled: bool) -> None:
        flag = bool(enabled)
        canvas_cfg = self._config.setdefault("canvas", {})
        if isinstance(canvas_cfg, dict):
            canvas_cfg["show_behavior_overlay"] = flag
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "setShowBehaviorOverlay"):
            canvas.setShowBehaviorOverlay(flag)
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "setShowBehaviorOverlay"):
            large_view.setShowBehaviorOverlay(flag)

    def _sync_behavior_overlay_to_tiled_view(self) -> None:
        canvas = getattr(self, "canvas", None)
        large_view = getattr(self, "large_image_view", None)
        if canvas is None or large_view is None:
            return
        if hasattr(large_view, "setShowBehaviorOverlay") and hasattr(
            canvas, "showBehaviorOverlay"
        ):
            large_view.setShowBehaviorOverlay(canvas.showBehaviorOverlay())
        if hasattr(large_view, "setBehaviorOverlayPosition") and hasattr(
            canvas, "behaviorOverlayPosition"
        ):
            large_view.setBehaviorOverlayPosition(canvas.behaviorOverlayPosition())
        if hasattr(large_view, "setBehaviorText"):
            large_view.setBehaviorText(getattr(canvas, "current_behavior_text", None))
        if hasattr(large_view, "setBehaviorOverlayItems"):
            large_view.setBehaviorOverlayItems(
                getattr(canvas, "_behavior_overlay_items", None)
            )

    def toggleAllowPointsOutsideImage(self, enabled: bool) -> None:
        flag = bool(enabled)
        canvas_cfg = self._config.setdefault("canvas", {})
        if isinstance(canvas_cfg, dict):
            canvas_cfg["allow_points_outside_image"] = flag
        canvas = getattr(self, "canvas", None)
        if canvas is not None and hasattr(canvas, "setAllowPointsOutsideImage"):
            canvas.setAllowPointsOutsideImage(flag)
        large_view = getattr(self, "large_image_view", None)
        if large_view is not None and hasattr(large_view, "setAllowPointsOutsideImage"):
            large_view.setAllowPointsOutsideImage(flag)

    def saveFileAs(self, _value=False) -> bool:
        if not getattr(self, "filename", None):
            return False
        default_path = ""
        try:
            default_path = self.getLabelFile()
        except Exception:
            default_path = str(self.filename)
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            self.tr("Save Annotations As"),
            default_path,
            self.tr("Label files (*.json)"),
        )
        if not target:
            return False
        if not str(target).lower().endswith(".json"):
            target = f"{target}.json"
        if hasattr(self, "_saveFile"):
            self._saveFile(target)
            return True
        return False

    def _selected_shapes_for_polygon_tools(self) -> list:
        shapes = []
        seen_ids: set[int] = set()

        def _append_unique(shape) -> None:
            if shape is None:
                return
            sid = id(shape)
            if sid not in seen_ids:
                seen_ids.add(sid)
                shapes.append(shape)

        editor = self._active_shape_editor()
        for candidate in (
            list(getattr(editor, "selectedShapes", []) or []),
            list(getattr(self.canvas, "selectedShapes", []) or []),
        ):
            for shape in candidate:
                _append_unique(shape)
        for item in self.labelList.selectedItems():
            try:
                shape = item.shape()
            except Exception:
                shape = None
            _append_unique(shape)
        current = self.currentItem()
        if current is not None:
            try:
                shape = current.shape()
            except Exception:
                shape = None
            _append_unique(shape)
        return shapes

    def canCollapseSelectedPolygons(self) -> bool:
        for shape in self._selected_shapes_for_polygon_tools():
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            if bool(getattr(shape, "visible", True)) and not is_collapsed_polygon(
                shape
            ):
                return True
        return False

    def canRestoreSelectedPolygons(self) -> bool:
        for shape in self._selected_shapes_for_polygon_tools():
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            if is_collapsed_polygon(shape):
                return True
        return False

    def canInferCurrentLargeImagePagePolygons(self) -> bool:
        if not bool(getattr(self, "_has_large_image_page_navigation", lambda: False)()):
            return False
        for shape in getattr(self.canvas, "shapes", []) or []:
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            if bool(getattr(shape, "visible", True)) and not is_collapsed_polygon(
                shape
            ):
                return False
        return True

    def collapseSelectedPolygons(self, _value=False) -> int:
        collapsed = 0
        synced_any = False
        shapes = [
            shape
            for shape in self._selected_shapes_for_polygon_tools()
            if str(getattr(shape, "shape_type", "") or "").lower() == "polygon"
        ]
        if not shapes:
            return 0
        for shape in shapes:
            if shape.is_locked():
                continue
            if not bool(getattr(shape, "visible", True)):
                continue
            if is_collapsed_polygon(shape):
                continue
            if not collapse_polygon_shape(shape):
                continue
            collapsed += 1
            synced_any = (
                self._sync_shape_visibility_without_signal(shape, False) or synced_any
            )
        if collapsed:
            canvas = getattr(self, "canvas", None)
            if canvas is not None and hasattr(canvas, "storeShapes"):
                canvas.storeShapes()
            if not synced_any:
                self._refresh_shape_views()
            self._rebuild_unique_label_list()
            self.setDirty()
        return collapsed

    def restoreSelectedPolygons(self, _value=False) -> int:
        restored = 0
        synced_any = False
        shapes = [
            shape
            for shape in self._selected_shapes_for_polygon_tools()
            if str(getattr(shape, "shape_type", "") or "").lower() == "polygon"
        ]
        if not shapes:
            return 0
        for shape in shapes:
            if shape.is_locked():
                continue
            if not is_collapsed_polygon(shape):
                continue
            if not restore_polygon_shape(shape):
                continue
            restored += 1
            synced_any = (
                self._sync_shape_visibility_without_signal(shape, True) or synced_any
            )
        if restored:
            canvas = getattr(self, "canvas", None)
            if canvas is not None and hasattr(canvas, "storeShapes"):
                canvas.storeShapes()
            if not synced_any:
                self._refresh_shape_views()
            self._rebuild_unique_label_list()
            self.setDirty()
        return restored

    def inferCurrentLargeImagePagePolygons(self, _value=False) -> bool:
        inferer = getattr(self, "inferCurrentLargeImagePageAnnotations", None)
        if not callable(inferer):
            return False
        if not self.canInferCurrentLargeImagePagePolygons():
            return False
        try:
            return bool(inferer())
        except Exception:
            return False

    def startAdjoiningPolygonFromSelection(self, _value=False, edge_index=None) -> None:
        editor = self._active_shape_editor()
        tiled_editor = getattr(self, "large_image_view", None)

        try:
            self.toggleDrawMode(False, createMode="polygon")
        except Exception as exc:
            logger.debug(
                "Failed switching to polygon draw mode for adjoining polygon: %s", exc
            )

        starter = getattr(editor, "startAdjoiningPolygonFromSelection", None)
        if callable(starter):
            try:
                if starter(edge_index):
                    return
            except Exception as exc:
                logger.debug("Active editor failed starting adjoining polygon: %s", exc)

        if tiled_editor is None or tiled_editor is editor:
            return

        starter = getattr(tiled_editor, "startAdjoiningPolygonFromSelection", None)
        if not callable(starter):
            return
        try:
            starter(edge_index)
        except Exception:
            return

    def startSharedBoundaryReshape(self, _value=False) -> None:
        editor = self._active_shape_editor()
        tiled_editor = getattr(self, "large_image_view", None)

        starter = getattr(editor, "startSharedBoundaryReshape", None)
        if callable(starter):
            try:
                if starter():
                    return
            except Exception as exc:
                logger.debug(
                    "Active editor failed starting shared boundary reshape: %s", exc
                )

        if tiled_editor is None or tiled_editor is editor:
            return

        starter = getattr(tiled_editor, "startSharedBoundaryReshape", None)
        if not callable(starter):
            return
        try:
            starter()
        except Exception:
            return

    def newShape(self):
        """Pop-up and give focus to the label editor."""
        _shape_creation_controller_for(self).new_shape()

    def _try_apply_keypoint_sequence_labeling(self) -> bool:
        return _shape_creation_controller_for(
            self
        ).try_apply_keypoint_sequence_labeling()

    @staticmethod
    def _shape_point_xy(point: object) -> tuple[float, float] | None:
        return ShapeCreationController.shape_point_xy(point)

    @classmethod
    def _point_in_polygon(
        cls,
        x: float,
        y: float,
        vertices: list[tuple[float, float]],
    ) -> bool:
        return ShapeCreationController.point_in_polygon(x, y, vertices)

    @staticmethod
    def _is_zone_shape_object(shape: object) -> bool:
        return ShapeCreationController.is_zone_shape_object(shape)

    def _collect_preselected_polygons(self, editor: object) -> list[object]:
        return _shape_creation_controller_for(self).collect_preselected_polygons(editor)

    def _prompt_overlapping_polygon_owner(
        self,
        shape: object,
        containing_entries: list[dict[str, object]],
    ) -> dict[str, object] | None:
        return _shape_creation_controller_for(self).prompt_overlapping_polygon_owner(
            shape, containing_entries
        )

    @staticmethod
    def _bind_point_to_polygon_entry(
        shape: object,
        entry: dict[str, object],
        *,
        set_instance_flag: bool,
    ) -> None:
        ShapeCreationController.bind_point_to_polygon_entry(
            shape, entry, set_instance_flag=set_instance_flag
        )

    def _resolve_created_point_polygon_association(
        self,
        shape: object,
        *,
        editor: object = None,
        preselected_polygons: list[object] | tuple[object, ...] = (),
    ) -> None:
        _shape_creation_controller_for(self).resolve_created_point_polygon_association(
            shape,
            editor=editor,
            preselected_polygons=preselected_polygons,
        )
