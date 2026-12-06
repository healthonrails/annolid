"""Zone occupancy policy authoring UI and persistence mixin for ZonePanelWidget."""

from __future__ import annotations

import json
from pathlib import Path

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.zone_manager_utils import (
    is_zone_shape,
    zone_file_for_source,
    zone_policy_file_for_zone_path,
)
from annolid.gui.widgets.zone_policy_utils import (
    POLICY_MODE_SPECS,
    build_policy_payload,
    flatten_policy_payload,
    format_policy_rule_frames,
    policy_mode_description,
    validate_policy_rule_inputs,
)
from annolid.utils.atomic_io import atomic_write_json


class ZonePanelPolicyMixin:
    """Mixin implementing the Zone Policies tab, rule editor, and policy JSON I/O."""

    def _build_policy_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        page = QtWidgets.QWidget(scroll)
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        file_box = QtWidgets.QGroupBox("Policy File", page)
        file_layout = QtWidgets.QFormLayout(file_box)
        file_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.policy_path_label = QtWidgets.QLabel("")
        self.policy_path_label.setWordWrap(True)
        self.policy_path_label.setMinimumWidth(0)
        self.policy_path_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )
        self.policy_status_label = QtWidgets.QLabel(
            "Policies change zone membership columns for exports without moving centroids or rewriting JSON annotations."
        )
        self.policy_status_label.setWordWrap(True)
        self.policy_status_label.setMinimumWidth(0)
        self.policy_status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum
        )
        self.policy_status_label.setProperty("zoneHint", True)
        policy_file_row = QtWidgets.QHBoxLayout()
        policy_file_row.setSpacing(6)
        self.load_policy_button = QtWidgets.QPushButton("Load")
        self.load_policy_button.setToolTip("Load a Zone Occupancy Policy JSON file")
        self.load_policy_button.clicked.connect(self.open_zone_policy_file)
        self.save_policy_quick_button = QtWidgets.QPushButton("Save")
        self.save_policy_quick_button.setToolTip(
            "Save policy rules to the current Policy JSON target (Ctrl+S)"
        )
        self.save_policy_quick_button.clicked.connect(self._save_policy_interactive)
        self.save_policy_button = QtWidgets.QPushButton("Save As…")
        self.save_policy_button.setToolTip(
            "Choose a file name and save the Zone Occupancy Policy JSON"
        )
        self.save_policy_button.clicked.connect(self.save_zone_policy_file_as)
        policy_file_row.addWidget(self.load_policy_button)
        policy_file_row.addWidget(self.save_policy_quick_button)
        policy_file_row.addWidget(self.save_policy_button)
        file_layout.addRow("Target", self.policy_path_label)
        file_layout.addRow("Behavior", self.policy_status_label)
        file_layout.addRow(policy_file_row)
        layout.addWidget(file_box)

        rule_box = QtWidgets.QGroupBox("Rule Builder", page)
        rule_layout = QtWidgets.QFormLayout(rule_box)
        rule_layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self.policy_instance_edit = QtWidgets.QLineEdit()
        self.policy_instance_edit.setMinimumWidth(0)
        self.policy_instance_edit.setPlaceholderText("tracked instance, e.g. stim_D")
        self.policy_rule_name_edit = QtWidgets.QLineEdit()
        self.policy_rule_name_edit.setMinimumWidth(0)
        self.policy_rule_name_edit.setPlaceholderText("optional rule name")
        self.policy_group_combo = QtWidgets.QComboBox()
        self.policy_group_combo.setMinimumWidth(0)
        self.policy_group_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.policy_group_combo.setEditable(True)
        self.policy_mode_combo = QtWidgets.QComboBox()
        self.policy_mode_combo.setMinimumWidth(0)
        self.policy_mode_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.policy_mode_combo.addItems([spec.key for spec in POLICY_MODE_SPECS])
        self.policy_mode_combo.currentTextChanged.connect(self._update_policy_mode_hint)
        self.policy_mode_hint_label = QtWidgets.QLabel("")
        self.policy_mode_hint_label.setWordWrap(True)
        self.policy_mode_hint_label.setMinimumWidth(0)
        self.policy_mode_hint_label.setProperty("zoneHint", True)

        self.policy_zones_edit = QtWidgets.QLineEdit()
        self.policy_zones_edit.setMinimumWidth(0)
        self.policy_zones_edit.setPlaceholderText("zone labels, comma separated")
        self.policy_zone_picker_combo = QtWidgets.QComboBox()
        self.policy_zone_picker_combo.setMinimumWidth(0)
        self.policy_zone_picker_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.policy_zone_picker_combo.setMinimumContentsLength(8)
        self.policy_zone_picker_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.policy_add_zone_button = QtWidgets.QPushButton("+ Add")
        self.policy_add_zone_button.setToolTip(
            "Append the chosen canvas zone label to the rule's zone list"
        )
        self.policy_add_zone_button.clicked.connect(self._append_picker_zone_to_rule)
        zone_picker_row = QtWidgets.QHBoxLayout()
        zone_picker_row.setSpacing(6)
        zone_picker_row.addWidget(self.policy_zone_picker_combo, 1)
        zone_picker_row.addWidget(self.policy_add_zone_button)

        self.policy_start_frame_spin = QtWidgets.QSpinBox()
        self.policy_start_frame_spin.setMinimumWidth(55)
        self.policy_start_frame_spin.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed
        )
        self.policy_start_frame_spin.setRange(-1, 2147483647)
        self.policy_start_frame_spin.setSpecialValueText("Any")
        self.policy_start_frame_spin.setValue(-1)
        self.policy_end_frame_spin = QtWidgets.QSpinBox()
        self.policy_end_frame_spin.setMinimumWidth(55)
        self.policy_end_frame_spin.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed
        )
        self.policy_end_frame_spin.setRange(-1, 2147483647)
        self.policy_end_frame_spin.setSpecialValueText("Any")
        self.policy_end_frame_spin.setValue(-1)
        frame_row = QtWidgets.QHBoxLayout()
        frame_row.setSpacing(6)
        frame_row.addWidget(QtWidgets.QLabel("Start"))
        frame_row.addWidget(self.policy_start_frame_spin, 1)
        frame_row.addWidget(QtWidgets.QLabel("End"))
        frame_row.addWidget(self.policy_end_frame_spin, 1)

        self.add_policy_rule_button = QtWidgets.QPushButton("Add Rule")
        self.add_policy_rule_button.setProperty("primary", True)
        self.add_policy_rule_button.clicked.connect(self.add_zone_policy_rule)
        self.update_policy_rule_button = QtWidgets.QPushButton("Update")
        self.update_policy_rule_button.setToolTip(
            "Apply edits to the currently selected policy rule row"
        )
        self.update_policy_rule_button.setEnabled(False)
        self.update_policy_rule_button.clicked.connect(
            self.update_selected_zone_policy_rule
        )
        self.remove_policy_rule_button = QtWidgets.QPushButton("Remove")
        self.remove_policy_rule_button.setToolTip("Remove the selected policy rule row")
        self.remove_policy_rule_button.clicked.connect(
            self.remove_selected_zone_policy_rule
        )
        rule_actions = QtWidgets.QHBoxLayout()
        rule_actions.setSpacing(6)
        rule_actions.addWidget(self.add_policy_rule_button)
        rule_actions.addWidget(self.update_policy_rule_button)
        rule_actions.addWidget(self.remove_policy_rule_button)

        rule_layout.addRow("Instance", self.policy_instance_edit)
        rule_layout.addRow("Rule name", self.policy_rule_name_edit)
        rule_layout.addRow("Zone group", self.policy_group_combo)
        rule_layout.addRow("Mode", self.policy_mode_combo)
        rule_layout.addRow(self.policy_mode_hint_label)
        rule_layout.addRow("Zones", self.policy_zones_edit)
        rule_layout.addRow("Pick zone", zone_picker_row)
        rule_layout.addRow("Frames", frame_row)
        rule_layout.addRow(rule_actions)
        layout.addWidget(rule_box)
        self._update_policy_mode_hint()

        self.policy_rule_table = QtWidgets.QTableWidget(0, 6, page)
        self.policy_rule_table.setMinimumHeight(140)
        self.policy_rule_table.setAlternatingRowColors(True)
        self.policy_rule_table.setHorizontalHeaderLabels(
            ["Instance", "Rule", "Group", "Mode", "Zones", "Frames"]
        )
        self.policy_rule_table.horizontalHeader().setStretchLastSection(True)
        self.policy_rule_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )
        self.policy_rule_table.horizontalHeader().setSectionResizeMode(
            4, QtWidgets.QHeaderView.Stretch
        )
        self.policy_rule_table.verticalHeader().setVisible(False)
        self.policy_rule_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.policy_rule_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.policy_rule_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.policy_rule_table.itemSelectionChanged.connect(
            self._on_policy_rule_selection_changed
        )
        layout.addWidget(self.policy_rule_table, 1)

        scroll.setWidget(page)
        return scroll

    def _confirm_discard_policy_changes(self) -> bool:
        if not self._policy_dirty:
            return True
        reply = QtWidgets.QMessageBox.question(
            self,
            "Discard unsaved policy changes?",
            "Current zone occupancy policy edits have not been saved. Replace them?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return reply == QtWidgets.QMessageBox.Yes

    def _default_policy_path(self) -> Path | None:
        if getattr(self, "_zone_file_path", None) is not None:
            derived = zone_policy_file_for_zone_path(self._zone_file_path)
            if derived is not None:
                return derived
        source = self._current_source() or self._current_canvas_image_path()
        return zone_policy_file_for_zone_path(zone_file_for_source(source))

    def _update_policy_mode_hint(self) -> None:
        hint = getattr(self, "policy_mode_hint_label", None)
        if hint is None:
            return
        hint.setText(policy_mode_description(self.policy_mode_combo.currentText()))

    def _append_picker_zone_to_rule(self) -> None:
        picked = self.policy_zone_picker_combo.currentText().strip()
        if not picked:
            return
        existing = [
            part.strip()
            for part in self.policy_zones_edit.text().split(",")
            if part.strip()
        ]
        if picked not in existing:
            existing.append(picked)
            self.policy_zones_edit.setText(", ".join(existing))

    def _zone_policy_rows(self) -> list[dict]:
        rules: list[dict] = []
        table = getattr(self, "policy_rule_table", None)
        if table is None:
            return rules
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            if item is None:
                continue
            rule = item.data(QtCore.Qt.UserRole)
            if isinstance(rule, dict):
                rules.append(dict(rule))
        return rules

    def _zone_policy_payload(self) -> dict:
        return build_policy_payload(self._zone_policy_rows())

    def _flatten_policy_payload(self, payload: dict) -> list[dict]:
        return flatten_policy_payload(payload)

    def _populate_policy_table_row(self, row: int, rule: dict) -> None:
        table = self.policy_rule_table
        values = [
            str(rule.get("instance_name") or ""),
            str(rule.get("name") or ""),
            str(rule.get("zone_group") or ""),
            str(rule.get("mode") or ""),
            ", ".join(str(zone) for zone in rule.get("zones") or []),
            format_policy_rule_frames(rule),
        ]
        for column, value in enumerate(values):
            item = QtWidgets.QTableWidgetItem(value)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            if column == 0:
                item.setData(QtCore.Qt.UserRole, dict(rule))
            table.setItem(row, column, item)

    def _add_zone_policy_table_row(self, rule: dict) -> None:
        row = self.policy_rule_table.rowCount()
        self.policy_rule_table.insertRow(row)
        self._populate_policy_table_row(row, rule)

    def _on_policy_rule_selection_changed(self) -> None:
        table = getattr(self, "policy_rule_table", None)
        update_btn = getattr(self, "update_policy_rule_button", None)
        if table is None:
            return
        rows = sorted({index.row() for index in table.selectedIndexes()})
        if not rows:
            if update_btn is not None:
                update_btn.setEnabled(False)
            return
        if update_btn is not None:
            update_btn.setEnabled(True)
        item = table.item(rows[0], 0)
        rule = item.data(QtCore.Qt.UserRole) if item is not None else None
        if not isinstance(rule, dict):
            return
        self.policy_instance_edit.setText(str(rule.get("instance_name") or ""))
        self.policy_rule_name_edit.setText(str(rule.get("name") or ""))
        self._set_combo_text(self.policy_group_combo, str(rule.get("zone_group") or ""))
        self._set_combo_text(self.policy_mode_combo, str(rule.get("mode") or ""))
        self.policy_zones_edit.setText(
            ", ".join(str(z) for z in (rule.get("zones") or []))
        )
        self.policy_start_frame_spin.setValue(
            int(rule["start_frame"]) if "start_frame" in rule else -1
        )
        self.policy_end_frame_spin.setValue(
            int(rule["end_frame"]) if "end_frame" in rule else -1
        )

    def _refresh_policy_zone_choices(self) -> None:
        group_combo = getattr(self, "policy_group_combo", None)
        if group_combo is None:
            return
        current_group = group_combo.currentText().strip()
        groups: list[str] = []
        labels: list[str] = []
        for shape in self.canvas.shapes or []:
            if not is_zone_shape(shape):
                continue
            flags = dict(getattr(shape, "flags", {}) or {})
            label = str(getattr(shape, "label", "") or "").strip()
            group = str(flags.get("zone_group") or flags.get("zone_kind") or "").strip()
            if label and label not in labels:
                labels.append(label)
            if group and group not in groups:
                groups.append(group)
        group_combo.blockSignals(True)
        try:
            group_combo.clear()
            group_combo.addItems(groups or ["chamber", "tether", "interaction"])
            if current_group:
                self._set_combo_text(group_combo, current_group)
        finally:
            group_combo.blockSignals(False)

        picker = getattr(self, "policy_zone_picker_combo", None)
        add_zone_btn = getattr(self, "policy_add_zone_button", None)
        if picker is not None:
            current_pick = picker.currentText().strip()
            picker.blockSignals(True)
            try:
                picker.clear()
                picker.addItems(labels)
                if current_pick and current_pick in labels:
                    picker.setCurrentText(current_pick)
            finally:
                picker.blockSignals(False)
            picker.setEnabled(bool(labels))
        if add_zone_btn is not None:
            add_zone_btn.setEnabled(bool(labels))

        zones_edit = getattr(self, "policy_zones_edit", None)
        if zones_edit is not None:
            zones_edit.setPlaceholderText(
                "zone labels, comma separated"
                if not labels
                else f"zone labels, e.g. {', '.join(labels[:3])}"
            )

    def _build_policy_rule_from_inputs(self) -> dict | None:
        instance_name = self.policy_instance_edit.text().strip()
        mode = self.policy_mode_combo.currentText().strip()
        zone_group = self.policy_group_combo.currentText().strip()
        zones = [
            part.strip()
            for part in self.policy_zones_edit.text().split(",")
            if part.strip()
        ]
        start_frame = int(self.policy_start_frame_spin.value())
        end_frame = int(self.policy_end_frame_spin.value())
        err = validate_policy_rule_inputs(
            instance_name=instance_name,
            mode=mode,
            zones=zones,
            start_frame=start_frame if start_frame >= 0 else None,
            end_frame=end_frame if end_frame >= 0 else None,
        )
        if err is not None:
            QtWidgets.QMessageBox.warning(self, err[0], err[1])
            return None
        rule: dict[str, object] = {
            "instance_name": instance_name,
            "name": self.policy_rule_name_edit.text().strip()
            or f"{instance_name}_{mode}",
            "zone_group": zone_group,
            "mode": mode,
            "zones": zones,
        }
        if start_frame >= 0:
            rule["start_frame"] = start_frame
        if end_frame >= 0:
            rule["end_frame"] = end_frame
        return rule

    def add_zone_policy_rule(self) -> None:
        rule = self._build_policy_rule_from_inputs()
        if rule is None:
            return
        self._add_zone_policy_table_row(rule)
        self._policy_dirty = True
        self._update_save_target_label()
        self._refresh_validation_summary()
        self._set_status(f"Added zone policy rule '{rule['name']}'.")

    def update_selected_zone_policy_rule(self) -> None:
        table = self.policy_rule_table
        rows = sorted({index.row() for index in table.selectedIndexes()})
        if not rows:
            return
        rule = self._build_policy_rule_from_inputs()
        if rule is None:
            return
        self._populate_policy_table_row(rows[0], rule)
        self._policy_dirty = True
        self._update_save_target_label()
        self._refresh_validation_summary()
        self._set_status(f"Updated zone policy rule '{rule['name']}'.")

    def remove_selected_zone_policy_rule(self) -> None:
        table = self.policy_rule_table
        rows = sorted({index.row() for index in table.selectedIndexes()}, reverse=True)
        for row in rows:
            table.removeRow(row)
        if rows:
            self._policy_dirty = True
            self._update_save_target_label()
            self._refresh_validation_summary()
            self._set_status("Removed selected zone policy rule.")

    def open_zone_policy_file(self) -> None:
        if not self._confirm_discard_policy_changes():
            return
        start_dir = (
            str(self._zone_policy_file_path)
            if self._zone_policy_file_path is not None
            else self._dialog_start_dir()
        )
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Zone Occupancy Policy JSON",
            start_dir,
            "JSON Files (*.json)",
        )
        if filename:
            self.load_zone_policy_file(filename)

    def load_zone_policy_file(self, filename: str) -> None:
        try:
            with Path(filename).open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Load failed", str(exc))
            return
        if not isinstance(payload, dict):
            QtWidgets.QMessageBox.warning(
                self,
                "Load failed",
                "Zone occupancy policy must be a JSON object.",
            )
            return
        self.policy_rule_table.setRowCount(0)
        for rule in self._flatten_policy_payload(payload):
            self._add_zone_policy_table_row(rule)
        self._zone_policy_file_path = Path(filename)
        self._policy_dirty = False
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is not None:
            setattr(parent, "zone_policy_path", str(self._zone_policy_file_path))
        self._update_save_target_label()
        self._refresh_validation_summary()
        self._set_status(
            f"Loaded {self.policy_rule_table.rowCount()} zone policy rule(s)."
        )

    def save_zone_policy_file_as(self) -> None:
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Zone Occupancy Policy JSON",
            str(
                self._zone_policy_file_path
                or self._default_policy_path()
                or Path.home()
            ),
            "JSON Files (*.json)",
        )
        if not filename:
            return
        self._zone_policy_file_path = Path(filename)
        self._update_save_target_label()
        self.save_zone_policy_file()

    def save_zone_policy_file(self) -> bool:
        if self._zone_policy_file_path is None:
            self._zone_policy_file_path = self._default_policy_path()
        if self._zone_policy_file_path is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing path",
                "Choose a file name for the zone occupancy policy JSON.",
            )
            return False
        payload = self._zone_policy_payload()
        try:
            atomic_write_json(
                self._zone_policy_file_path,
                payload,
                indent=2,
                sort_keys=True,
                trailing_newline=True,
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Save failed", str(exc))
            return False
        self._policy_dirty = False
        self._update_save_target_label()
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is not None:
            setattr(parent, "zone_policy_path", str(self._zone_policy_file_path))
        self._set_status(
            f"Saved {len(self._zone_policy_rows())} zone policy rule(s) to {self._zone_policy_file_path}."
        )
        return True


__all__ = ["ZonePanelPolicyMixin"]
