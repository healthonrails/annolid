"""Zone inventory, selection, metadata editing, and metrics preview mixin."""

from __future__ import annotations

import logging

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.zone_manager_utils import (
    apply_zone_shape_style,
    default_zone_label,
    is_zone_shape,
    make_color_swatch_icon,
    normalize_zone_flags,
    shape_to_zone_payload,
    zone_payload_to_shape,
)
from annolid.gui.widgets.zone_studio_metrics import (
    audit_zone_shapes,
    build_metric_rows_for_shape,
    compute_shape_geometry_stats,
    format_area_text,
    format_perimeter_text,
    is_barrier_adjacent_spec,
    is_neutral_transit_spec,
    shape_zone_spec,
    shape_zone_state,
)

logger = logging.getLogger(__name__)


class ZonePanelShapesMixin:
    """Mixin for shape inventory, selection sync, details editing, and metrics preview."""

    def _existing_labels(self) -> list[str]:
        return [str(getattr(shape, "label", "") or "") for shape in self.canvas.shapes]

    def _shape_matches_inventory_filter(self, shape) -> bool:
        filter_edit = getattr(self, "zone_filter_edit", None)
        token = (
            str(filter_edit.text() or "").strip().lower()
            if filter_edit is not None
            else ""
        )
        if not token:
            return True
        flags = dict(getattr(shape, "flags", {}) or {})
        haystack = " ".join(
            [
                str(getattr(shape, "label", "") or ""),
                str(getattr(shape, "description", "") or ""),
                str(flags.get("zone_kind") or ""),
                str(flags.get("phase") or ""),
                str(flags.get("occupant_role") or ""),
                str(flags.get("access_state") or ""),
                str(flags.get("zone_group") or ""),
                str(getattr(shape, "shape_type", "") or ""),
                ", ".join(str(tag or "") for tag in (flags.get("tags") or [])),
            ]
        ).lower()
        return token in haystack

    def _shape_zone_spec(self, shape):
        return shape_zone_spec(shape)

    def _shape_zone_state(self, shape) -> str:
        return shape_zone_state(shape)

    def _shape_is_inventory_zone_candidate(self, shape) -> bool:
        return self._shape_zone_state(shape) in {"zone", "zone (keyword)"}

    def _sort_inventory_shapes(self, shapes: list) -> list:
        sort_combo = getattr(self, "zone_sort_combo", None)
        sort_mode = (
            str(sort_combo.currentData() or "label").strip()
            if sort_combo is not None
            else "label"
        )
        if sort_mode == "kind":
            return sorted(
                shapes,
                key=lambda shape: (
                    str((getattr(shape, "flags", {}) or {}).get("zone_kind") or ""),
                    str(getattr(shape, "label", "") or ""),
                ),
            )
        if sort_mode == "area_desc":
            return sorted(
                shapes,
                key=lambda shape: (
                    -float(self._shape_area(shape)),
                    str(getattr(shape, "label", "") or ""),
                ),
            )
        return sorted(shapes, key=lambda shape: str(getattr(shape, "label", "") or ""))

    def _apply_shape_style(
        self,
        shape,
        *,
        custom_color: QtGui.QColor | str | None = None,
        clear_custom_color: bool = False,
    ) -> None:
        apply_zone_shape_style(
            shape,
            custom_color=custom_color,
            clear_custom_color=clear_custom_color,
        )

    def _handle_new_shape(self) -> None:
        shapes = list(getattr(self.canvas, "shapes", None) or [])
        if not shapes:
            self._known_shape_ids.clear()
            return
        shape = shapes[-1]
        shape_id = id(shape)
        if shape_id in self._known_shape_ids:
            self._known_shape_ids = {id(s) for s in shapes}
            return
        self._known_shape_ids = {id(s) for s in shapes}
        if not self._dock_active:
            return
        zone_state = self._shape_zone_state(shape)
        if zone_state == "zone":
            self._apply_shape_style(shape)
            self._sync_owner_label_item(shape)
            self.canvas.update()
            self._mark_dirty()
            self._refresh_shape_list(select_shape=shape)
            self._publish_zone_defaults()
            self._set_status(f"Added zone '{shape.label}' with Zone Studio defaults.")
            return
        self._refresh_shape_list(select_shape=shape)
        if zone_state == "zone (keyword)":
            self._set_status(
                "Shape added and recognized as a zone from label/description keywords. "
                "Review details and click 'Use as Zone' to save explicit metadata."
            )
            return
        self._set_status(
            "Shape added. Select it and click 'Use as Zone' if it should be included in zone analysis."
        )

    def _delete_selected_shape(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        was_zone = is_zone_shape(shape)
        self._syncing_selection = True
        try:
            self.canvas.selectShapes([shape])
            deleted = self.canvas.deleteSelected() or []
        finally:
            self._syncing_selection = False
        if deleted:
            parent = getattr(self, "_owner_window", None) or self.parent()
            rem_labels = getattr(parent, "remLabels", None) if parent else None
            if callable(rem_labels):
                try:
                    rem_labels(deleted)
                except (AttributeError, RuntimeError, TypeError):
                    logger.debug(
                        "Could not remove deleted zone from owner labelList",
                        exc_info=True,
                    )
            self._known_shape_ids = {
                id(s) for s in (getattr(self.canvas, "shapes", None) or [])
            }
            self._selected_shape = None
            self._refresh_shape_list()
            if was_zone:
                self._mark_dirty()
            self._set_status("Deleted selected zone.")

    def _recolor_selected_shape(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        current = getattr(shape, "line_color", None)
        current_qcolor = (
            QtGui.QColor(current)
            if current is not None and not isinstance(current, QtGui.QColor)
            else current or QtGui.QColor("#4a90e2")
        )
        color = QtWidgets.QColorDialog.getColor(current_qcolor, self, "Pick Zone Color")
        if not color.isValid():
            return
        self._apply_shape_style(shape, custom_color=color)
        self._sync_owner_label_item(shape)
        self.canvas.update()
        self._refresh_shape_list(select_shape=shape)
        self._mark_dirty()
        self._set_status(
            f"Updated color for '{shape.label or '(unnamed)'}' ({color.name()})."
        )

    def _reset_selected_shape_color(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        self._apply_shape_style(shape, clear_custom_color=True)
        self._sync_owner_label_item(shape)
        self.canvas.update()
        self._refresh_shape_list(select_shape=shape)
        self._mark_dirty()
        self._set_status(
            f"Reset color for '{shape.label or '(unnamed)'}' to zone-kind palette."
        )

    def _duplicate_selected_shape(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        flags = dict(getattr(shape, "flags", {}) or {})
        spec = self._shape_zone_spec(shape)
        zone_kind = (
            str(
                flags.get("zone_kind")
                or (spec.zone_kind if spec is not None else "zone")
            ).strip()
            or "zone"
        )
        new_label = default_zone_label(zone_kind, self._existing_labels())
        cloned_payload = shape_to_zone_payload(
            shape,
            label=new_label,
            zone_kind=flags.get("zone_kind"),
            phase=flags.get("phase"),
            occupant_role=flags.get("occupant_role"),
            access_state=flags.get("access_state"),
            tags=flags.get("tags"),
            description=getattr(shape, "description", "") or "",
            extra_flags=flags,
        )
        cloned_payload["label"] = new_label
        shifted_points: list[list[float]] = []
        for point in cloned_payload.get("points") or []:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                shifted_points.append([float(point[0]) + 8.0, float(point[1]) + 8.0])
        if shifted_points:
            cloned_payload["points"] = shifted_points
        duplicate = zone_payload_to_shape(cloned_payload)
        all_shapes = list(self.canvas.shapes or [])
        insert_index = (
            all_shapes.index(shape) + 1 if shape in all_shapes else len(all_shapes)
        )
        all_shapes.insert(insert_index, duplicate)
        self._load_shapes_to_canvas(all_shapes, replace=True)
        self._selected_shape = duplicate
        self.canvas.selectShapes([duplicate])
        self._refresh_shape_list(select_shape=duplicate)
        self._mark_dirty()
        self._set_status(f"Duplicated zone as '{duplicate.label}'.")

    def promote_all_keyword_zones(self) -> int:
        """Upgrade all keyword-detected zone shapes on canvas to explicit zone metadata."""
        promoted = 0
        for shape in list(self.canvas.shapes or []):
            if self._shape_zone_state(shape) != "zone (keyword)":
                continue
            spec = self._shape_zone_spec(shape)
            flags = dict(getattr(shape, "flags", {}) or {})
            label = str(
                getattr(shape, "label", "") or ""
            ).strip() or default_zone_label(
                spec.zone_kind if spec is not None else "custom",
                self._existing_labels(),
            )
            shape.label = label
            shape.flags = normalize_zone_flags(
                shape,
                label=label,
                zone_kind=(
                    flags.get("zone_kind")
                    or (spec.zone_kind if spec is not None else "custom")
                ),
                phase=(
                    flags.get("phase") or (spec.phase if spec is not None else "custom")
                ),
                occupant_role=(
                    flags.get("occupant_role")
                    or (spec.occupant_role if spec is not None else "unknown")
                ),
                access_state=(
                    flags.get("access_state")
                    or (spec.access_state if spec is not None else "unknown")
                ),
                tags=flags.get("tags"),
                extra_flags=flags,
            )
            self._apply_shape_style(shape)
            self._sync_owner_label_item(shape)
            promoted += 1
        if promoted:
            self.canvas.storeShapes()
            self.canvas.update()
            self._mark_dirty()
            self._refresh_shape_list(select_shape=self._selected_shape)
            self._publish_zone_defaults()
            self._set_status(
                f"Promoted {promoted} keyword-detected zone(s) to explicit zone metadata."
            )
        else:
            self._set_status("No keyword-only zones needed promotion.")
        return promoted

    def toggle_all_zones_visibility(self) -> bool:
        """Toggle visibility of all zone shapes on the current canvas."""
        zones = [shape for shape in (self.canvas.shapes or []) if is_zone_shape(shape)]
        if not zones:
            self._set_status("No zones on canvas to show or hide.")
            return True
        is_visible_fn = getattr(self.canvas, "isVisible", None)

        def _shape_is_visible(shape) -> bool:
            if callable(is_visible_fn):
                try:
                    return bool(is_visible_fn(shape))
                except TypeError:
                    pass
            return bool(getattr(shape, "visible", True))

        any_visible = any(_shape_is_visible(shape) for shape in zones)
        target_visible = not any_visible
        owner = getattr(self, "_owner_window", None) or self.parent()
        sync_vis = (
            getattr(owner, "_sync_shape_visibility_without_signal", None)
            if owner is not None
            else None
        )
        set_shape_visible = getattr(self.canvas, "setShapeVisible", None)
        for shape in zones:
            synced = False
            if callable(sync_vis):
                synced = bool(sync_vis(shape, target_visible))
            if not synced:
                if callable(set_shape_visible):
                    set_shape_visible(shape, target_visible)
                else:
                    shape.visible = target_visible
            elif bool(getattr(shape, "visible", True)) != target_visible:
                shape.visible = target_visible
        if not target_visible:
            hidden_ids = {id(shape) for shape in zones}
            current_selected = list(getattr(self.canvas, "selectedShapes", None) or [])
            remaining_selected = [
                shape for shape in current_selected if id(shape) not in hidden_ids
            ]
            if len(remaining_selected) != len(current_selected):
                self._syncing_selection = True
                try:
                    select_shapes = getattr(self.canvas, "selectShapes", None)
                    if callable(select_shapes):
                        select_shapes(remaining_selected)
                    else:
                        self.canvas.selectedShapes = remaining_selected
                finally:
                    self._syncing_selection = False
            if (
                self._selected_shape is not None
                and id(self._selected_shape) in hidden_ids
            ):
                self._selected_shape = None
        self.canvas.update()
        self._refresh_shape_list(select_shape=self._selected_shape)
        self._set_status(
            f"{'Shown' if target_visible else 'Hidden'} {len(zones)} zone(s) on the canvas."
        )
        return target_visible

    # ------------------------------------------------------------------ #
    # Selection synchronization
    # ------------------------------------------------------------------ #
    def _handle_canvas_selection(self, shapes: list) -> None:
        if self._syncing_selection or not self._dock_active:
            return
        selected = list(shapes or [])
        shape = selected[0] if selected else None
        self._selected_shape = shape
        self._syncing_selection = True
        try:
            if shape is None:
                self.shape_list.clearSelection()
                self._set_status("No zone selected.")
            else:
                row = self._row_for_shape(shape)
                if row is not None:
                    self.shape_list.setCurrentRow(row)
                else:
                    self.shape_list.clearSelection()
                self._set_status(f"Selected '{shape.label}'.")
        finally:
            self._syncing_selection = False
        self._sync_selected_fields()
        self._update_stats()

    def _select_shape_from_list(self, shape) -> None:
        if shape is None:
            self._selected_shape = None
            self._syncing_selection = True
            try:
                self.canvas.selectShapes([])
            finally:
                self._syncing_selection = False
            self._sync_selected_fields()
            self._update_stats()
            return
        if shape is self._selected_shape:
            return
        self._selected_shape = shape
        self._syncing_selection = True
        try:
            self.canvas.selectShapes([shape])
            self._set_status(f"Selected '{shape.label}'.")
        finally:
            self._syncing_selection = False
        self._sync_selected_fields()
        self._update_stats()

    def _on_shape_selection_changed(self) -> None:
        if self._syncing_selection:
            return
        item = self.shape_list.currentItem()
        shape = item.data(QtCore.Qt.UserRole) if item is not None else None
        self._select_shape_from_list(shape)

    def _on_shape_row_changed(self, row: int) -> None:
        if self._syncing_selection or row < 0:
            return
        item = self.shape_list.item(row)
        if item is None:
            return
        shape = item.data(QtCore.Qt.UserRole)
        if shape is None:
            return
        self._select_shape_from_list(shape)

    def _row_for_shape(self, shape) -> int | None:
        for row in range(self.shape_list.count()):
            item = self.shape_list.item(row)
            if item is not None and item.data(QtCore.Qt.UserRole) is shape:
                return row
        return None

    # ------------------------------------------------------------------ #
    # Geometry & metrics preview
    # ------------------------------------------------------------------ #
    def _shape_area(self, shape) -> float:
        return compute_shape_geometry_stats(shape).area_px2

    def _zone_area_text(self, shape) -> str:
        return format_area_text(
            self._shape_area(shape),
            px_per_cm=self._owner_px_per_cm(),
        )

    def _metric_rows_for_shape(self, shape) -> list[tuple[str, str, str]]:
        return build_metric_rows_for_shape(shape)

    def _update_metrics_table(self) -> None:
        rows = self._metric_rows_for_shape(self._selected_shape)
        self.metric_table.setRowCount(len(rows))
        for row_index, (metric, meaning, impact) in enumerate(rows):
            for column_index, value in enumerate((metric, meaning, impact)):
                item = QtWidgets.QTableWidgetItem(value)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                self.metric_table.setItem(row_index, column_index, item)

    def _update_metrics_preview(self) -> None:
        shape = self._selected_shape
        px_per_cm = self._owner_px_per_cm()
        if shape is None:
            self.selected_area_value.setText("0 px²")
            if hasattr(self, "selected_geometry_value"):
                self.selected_geometry_value.setText("—")
            default_text = (
                "New zones will default to "
                f"kind '{self.default_zone_kind_combo.currentText().strip() or 'custom'}', "
                f"phase '{self.default_phase_combo.currentText().strip() or 'custom'}', "
                f"role '{self.default_occupant_combo.currentText().strip() or 'unknown'}', "
                f"access '{self.default_access_combo.currentText().strip() or 'unknown'}'."
            )
            self.selected_metric_summary.setText(default_text)
            self._update_metrics_table()
            return

        stats = compute_shape_geometry_stats(shape)
        self.selected_area_value.setText(
            format_area_text(stats.area_px2, px_per_cm=px_per_cm)
        )
        if hasattr(self, "selected_geometry_value"):
            perim_text = format_perimeter_text(stats.perimeter_px, px_per_cm=px_per_cm)
            if stats.centroid_xy is not None:
                cx, cy = stats.centroid_xy
                self.selected_geometry_value.setText(
                    f"Perimeter {perim_text}\nCentroid ({cx:.1f}, {cy:.1f})"
                )
            else:
                self.selected_geometry_value.setText(f"Perimeter {perim_text}")

        if not is_zone_shape(shape):
            preview = (
                f"'{getattr(shape, 'label', '') or '(unnamed)'}' is currently a regular annotation shape. "
                "Use it as a zone to include it in zone metrics and exports."
            )
            self.selected_metric_summary.setText(preview)
            self._update_metrics_table()
            return

        flags = dict(getattr(shape, "flags", {}) or {})
        spec = self._shape_zone_spec(shape)
        zone_kind = str(
            flags.get("zone_kind") or (spec.zone_kind if spec is not None else "custom")
        ).strip()
        barrier_enabled = is_barrier_adjacent_spec(spec, flags)
        preview = (
            f"'{getattr(shape, 'label', '') or zone_kind}' contributes occupancy, dwell, entry, first-entry, and transition metrics. "
            f"Barrier-adjacent summary is {'enabled' if barrier_enabled else 'disabled'}."
        )
        self.selected_metric_summary.setText(preview)
        self._update_metrics_table()

    # ------------------------------------------------------------------ #
    # Selected zone editing
    # ------------------------------------------------------------------ #
    def _sync_selected_fields(self) -> None:
        shape = self._selected_shape
        widgets = [
            self.zone_label_edit,
            self.zone_description_edit,
            self.tags_edit,
            self.zone_group_edit,
            self.zone_kind_combo,
            self.phase_combo,
            self.occupant_combo,
            self.access_combo,
        ]
        checkboxes = [
            self.barrier_adjacent_checkbox,
            self.neutral_zone_checkbox,
            self.include_in_social_checkbox,
        ]
        for widget in widgets:
            widget.blockSignals(True)
        for checkbox in checkboxes:
            checkbox.blockSignals(True)
        try:
            if shape is None:
                self.zone_label_edit.setText("")
                self.zone_description_edit.setText("")
                self.tags_edit.setText("")
                self.zone_group_edit.setText("")
                self._set_combo_text(self.zone_kind_combo, "custom")
                self._set_combo_text(self.phase_combo, "custom")
                self._set_combo_text(self.occupant_combo, "unknown")
                self._set_combo_text(self.access_combo, "unknown")
                self.barrier_adjacent_checkbox.setChecked(False)
                self.neutral_zone_checkbox.setChecked(False)
                self.include_in_social_checkbox.setChecked(False)
                self.selected_summary_label.setText(
                    "No zone selected. Pick a zone on the canvas or from the list."
                )
            else:
                flags = dict(getattr(shape, "flags", {}) or {})
                spec = self._shape_zone_spec(shape)
                self.zone_label_edit.setText(str(getattr(shape, "label", "") or ""))
                self.zone_description_edit.setText(
                    str(getattr(shape, "description", "") or "")
                )
                if is_zone_shape(shape):
                    resolved_kind = str(
                        flags.get("zone_kind")
                        or (spec.zone_kind if spec is not None else "custom")
                        or "custom"
                    )
                    resolved_phase = str(
                        flags.get("phase")
                        or (spec.phase if spec is not None else "custom")
                        or "custom"
                    )
                    resolved_group = str(
                        flags.get("zone_group")
                        or flags.get("occupancy_group")
                        or resolved_kind
                        or "custom"
                    )
                    self.tags_edit.setText(
                        ", ".join(str(tag) for tag in flags.get("tags") or [])
                    )
                    self.zone_group_edit.setText(
                        str(
                            flags.get("zone_group")
                            or flags.get("occupancy_group")
                            or flags.get("zone_kind")
                            or ""
                        )
                    )
                    self._set_combo_text(self.zone_kind_combo, resolved_kind)
                    self._set_combo_text(self.phase_combo, resolved_phase)
                    self._set_combo_text(
                        self.occupant_combo,
                        str(
                            flags.get("occupant_role")
                            or (spec.occupant_role if spec is not None else "unknown")
                            or "unknown"
                        ),
                    )
                    self._set_combo_text(
                        self.access_combo,
                        str(
                            flags.get("access_state")
                            or (spec.access_state if spec is not None else "unknown")
                            or "unknown"
                        ),
                    )
                    self.barrier_adjacent_checkbox.setChecked(
                        bool(flags.get("barrier_adjacent"))
                    )
                    self.neutral_zone_checkbox.setChecked(
                        bool(flags.get("neutral_zone"))
                        or is_neutral_transit_spec(spec, flags)
                    )
                    self.include_in_social_checkbox.setChecked(
                        bool(flags.get("include_in_social"))
                    )
                    zone_state = self._shape_zone_state(shape)
                else:
                    resolved_kind = str(flags.get("zone_kind") or "custom")
                    resolved_group = str(flags.get("zone_group") or resolved_kind)
                    resolved_phase = str(flags.get("phase") or "custom")
                    self.tags_edit.setText(self.default_tags_edit.text().strip())
                    self.zone_group_edit.setText(
                        self.default_zone_group_edit.text().strip()
                    )
                    self._set_combo_text(
                        self.zone_kind_combo,
                        self.default_zone_kind_combo.currentText().strip() or "custom",
                    )
                    self._set_combo_text(
                        self.phase_combo,
                        self.default_phase_combo.currentText().strip() or "custom",
                    )
                    self._set_combo_text(
                        self.occupant_combo,
                        self.default_occupant_combo.currentText().strip() or "unknown",
                    )
                    self._set_combo_text(
                        self.access_combo,
                        self.default_access_combo.currentText().strip() or "unknown",
                    )
                    self.barrier_adjacent_checkbox.setChecked(
                        self.default_barrier_checkbox.isChecked()
                    )
                    self.neutral_zone_checkbox.setChecked(False)
                    self.include_in_social_checkbox.setChecked(False)
                    zone_state = "not_zone"
                self.selected_summary_label.setText(
                    f"Editing '{shape.label or '(unnamed)'}' | {self._zone_area_text(shape)} | "
                    f"state={zone_state} | kind={resolved_kind} | "
                    f"group={resolved_group} | phase={resolved_phase}"
                )
        finally:
            for widget in widgets:
                widget.blockSignals(False)
            for checkbox in checkboxes:
                checkbox.blockSignals(False)
        self._update_action_states()
        self._update_stats()
        self._update_metrics_preview()

    def _set_combo_text(self, combo: QtWidgets.QComboBox, value: str) -> None:
        text = str(value or "").strip()
        index = combo.findText(text)
        if index >= 0:
            combo.setCurrentIndex(index)
        else:
            combo.setEditText(text)

    def _apply_selected_zone_details(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        label = self.zone_label_edit.text().strip()
        if not label:
            label = default_zone_label(
                self.zone_kind_combo.currentText().strip(), self._existing_labels()
            )
        extra_flags = dict(getattr(shape, "flags", {}) or {})
        zone_group = self.zone_group_edit.text().strip()
        if zone_group:
            extra_flags["zone_group"] = zone_group
        else:
            extra_flags.pop("zone_group", None)
        if self.barrier_adjacent_checkbox.isChecked():
            extra_flags["barrier_adjacent"] = True
        else:
            extra_flags.pop("barrier_adjacent", None)
        if self.neutral_zone_checkbox.isChecked():
            extra_flags["neutral_zone"] = True
        else:
            extra_flags.pop("neutral_zone", None)
        if self.include_in_social_checkbox.isChecked():
            extra_flags["include_in_social"] = True
        else:
            extra_flags.pop("include_in_social", None)

        shape.label = label
        shape.description = self.zone_description_edit.text().strip()
        shape.flags = normalize_zone_flags(
            shape,
            label=label,
            zone_kind=self.zone_kind_combo.currentText().strip() or "custom",
            phase=self.phase_combo.currentText().strip() or "custom",
            occupant_role=self.occupant_combo.currentText().strip() or "unknown",
            access_state=self.access_combo.currentText().strip() or "unknown",
            tags=self.tags_edit.text().strip(),
            extra_flags=extra_flags,
        )
        self._apply_shape_style(shape)
        self._sync_owner_label_item(shape)
        self.canvas.storeShapes()
        self.canvas.update()
        self._refresh_shape_list(select_shape=shape)
        self._refresh_policy_zone_choices()
        self._mark_dirty()
        self._set_status(f"Updated zone '{shape.label}'.")
        self._sync_selected_fields()
        self._publish_zone_defaults()

    def _classify_selected_shape_as_zone(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        self._apply_selected_zone_details()
        self._set_status(f"'{shape.label}' is now set as a zone.")

    def _unmark_selected_shape_as_zone(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        flags = dict(getattr(shape, "flags", {}) or {})
        for key in (
            "zone",
            "shape_category",
            "zone_kind",
            "zone_label",
            "zone_group",
            "occupancy_group",
            "phase",
            "occupant_role",
            "access_state",
            "barrier_adjacent",
            "neutral_zone",
            "include_in_social",
            "zone_color",
            "inferred_from_legacy",
            "compatibility_mode",
            "schema_version",
        ):
            flags.pop(key, None)
        flags["semantic_type"] = "shape"
        shape.flags = flags
        self._sync_owner_label_item(shape)
        self.canvas.storeShapes()
        self.canvas.update()
        self._mark_dirty()
        self._refresh_shape_list(select_shape=shape)
        self._sync_selected_fields()
        self._publish_zone_defaults()
        self._set_status(
            f"Unmarked '{shape.label or '(unnamed)'}' as a zone (kept on canvas as a regular shape)."
        )

    def _use_selected_as_defaults(self) -> None:
        shape = self._selected_shape
        if shape is None:
            return
        flags = dict(getattr(shape, "flags", {}) or {})
        self._set_combo_text(
            self.default_zone_kind_combo,
            str(flags.get("zone_kind") or "custom"),
        )
        self._set_combo_text(
            self.default_phase_combo,
            str(flags.get("phase") or "custom"),
        )
        self._set_combo_text(
            self.default_occupant_combo,
            str(flags.get("occupant_role") or "unknown"),
        )
        self._set_combo_text(
            self.default_access_combo,
            str(flags.get("access_state") or "unknown"),
        )
        self.default_tags_edit.setText(
            ", ".join(str(tag) for tag in flags.get("tags") or [])
        )
        self.default_zone_group_edit.setText(
            str(flags.get("zone_group") or flags.get("zone_kind") or "")
        )
        self.default_barrier_checkbox.setChecked(bool(flags.get("barrier_adjacent")))
        self._publish_zone_defaults()
        self._set_status(
            f"Using '{shape.label or '(unnamed)'}' semantics for newly drawn zones."
        )

    def _refresh_validation_summary(self) -> None:
        banner = getattr(self, "validation_banner_label", None)
        promote_btn = getattr(self, "promote_keyword_zones_button", None)
        audit = audit_zone_shapes(
            list(getattr(self.canvas, "shapes", None) or []),
            policy_rules=self._zone_policy_rows(),
        )
        if promote_btn is not None:
            promote_btn.setEnabled(audit.keyword_only_count > 0)
            promote_btn.setText(
                f"Promote Keywords ({audit.keyword_only_count})"
                if audit.keyword_only_count > 0
                else "Promote Keywords"
            )
        if banner is not None:
            if audit.warning_count > 0:
                banner.setText(
                    f"Checks ({audit.warning_count}): " + " ".join(audit.warnings[:2])
                )
                banner.setToolTip("\n".join(audit.warnings))
                banner.setVisible(True)
            else:
                banner.setText("")
                banner.setToolTip("")
                banner.setVisible(False)

    def _refresh_shape_list(self, select_shape=None) -> None:
        current = select_shape or self._selected_shape
        all_shapes = list(self.canvas.shapes or [])
        inventory_shapes = [
            shape
            for shape in all_shapes
            if self._shape_is_inventory_zone_candidate(shape)
        ]
        filtered_shapes = [
            shape
            for shape in inventory_shapes
            if self._shape_matches_inventory_filter(shape)
        ]
        shapes = self._sort_inventory_shapes(filtered_shapes)
        self.shape_list.blockSignals(True)
        try:
            self.shape_list.clear()
            for shape in shapes:
                flags = getattr(shape, "flags", {}) or {}
                zone_state = self._shape_zone_state(shape)
                group = str(flags.get("zone_group") or flags.get("zone_kind") or "-")
                vis_suffix = (
                    "" if bool(getattr(shape, "visible", True)) else "  [hidden]"
                )
                item = QtWidgets.QListWidgetItem(
                    f"{shape.label or '(unnamed)'}  |  {zone_state}  |  "
                    f"{flags.get('zone_kind', '-') if is_zone_shape(shape) else '-'}  |  "
                    f"group={group if is_zone_shape(shape) else '-'}  |  "
                    f"{self._zone_area_text(shape)}{vis_suffix}"
                )
                item.setData(QtCore.Qt.UserRole, shape)
                if (
                    is_zone_shape(shape)
                    and getattr(shape, "line_color", None) is not None
                ):
                    item.setIcon(make_color_swatch_icon(QtGui.QColor(shape.line_color)))
                self.shape_list.addItem(item)
            if current is not None:
                row = self._row_for_shape(current)
                if row is not None:
                    self.shape_list.setCurrentRow(row)
        finally:
            self.shape_list.blockSignals(False)
        if hasattr(self, "inventory_summary_label"):
            zone_count = sum(
                1
                for shape in inventory_shapes
                if self._shape_zone_state(shape) == "zone"
            )
            self.inventory_summary_label.setText(
                f"Showing {len(shapes)} of {len(inventory_shapes)} zone candidates ({zone_count} explicit zones)"
            )
        self._refresh_validation_summary()
        self._sync_selected_fields()
        self._update_stats()
        self._refresh_policy_zone_choices()

    def _update_action_states(self) -> None:
        has_selection = self._selected_shape is not None
        selected_is_zone = bool(
            self._selected_shape is not None and is_zone_shape(self._selected_shape)
        )
        for widget_name in (
            "classify_selected_button",
            "apply_selected_button",
            "use_as_defaults_button",
            "stroke_button",
            "duplicate_button",
            "delete_button",
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setEnabled(has_selection)
        if hasattr(self, "unmark_zone_button"):
            self.unmark_zone_button.setEnabled(selected_is_zone)
        if hasattr(self, "reset_color_button"):
            has_custom_color = bool(
                has_selection
                and (getattr(self._selected_shape, "flags", {}) or {}).get("zone_color")
            )
            self.reset_color_button.setEnabled(has_custom_color)

    def _count_analysis_ready_zones(self) -> int:
        count = 0
        for shape in self.canvas.shapes:
            if not is_zone_shape(shape):
                continue
            flags = dict(getattr(shape, "flags", {}) or {})
            if all(
                str(flags.get(key) or "").strip()
                for key in ("zone_kind", "phase", "occupant_role", "access_state")
            ):
                count += 1
        return count

    def _update_stats(self) -> None:
        zone_shapes = [shape for shape in self.canvas.shapes if is_zone_shape(shape)]
        self.zone_count_value.setText(str(len(zone_shapes)))
        selected_label = (
            str(getattr(self._selected_shape, "label", "") or "").strip()
            if self._selected_shape is not None
            else ""
        )
        self.selected_zone_value.setText(selected_label or "None")
        self.metrics_ready_value.setText(str(self._count_analysis_ready_zones()))


__all__ = ["ZonePanelShapesMixin"]
