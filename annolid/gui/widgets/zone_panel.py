from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.widgets.zone_manager_utils import (
    build_zone_popup_defaults,
    default_zone_label,
    generate_arena_layout_preset,
    is_zone_shape,
    make_color_swatch_icon,
    shape_to_zone_payload,
    zone_file_for_source,
    zone_payload_to_shape,
    zone_policy_file_for_zone_path,
)
from annolid.gui.widgets.zone_panel_policy_mixin import ZonePanelPolicyMixin
from annolid.gui.widgets.zone_panel_shapes_mixin import ZonePanelShapesMixin
from annolid.gui.widgets.zone_panel_tabs_mixin import ZonePanelTabsMixin
from annolid.postprocessing.zone_schema import (
    ZONE_SCHEMA_VERSION,
    load_zone_shapes,
)

logger = logging.getLogger(__name__)


class ZonePanelWidget(
    ZonePanelTabsMixin,
    ZonePanelPolicyMixin,
    ZonePanelShapesMixin,
    QtWidgets.QWidget,
):
    """User-facing Zone Studio panel for frame-backed zone authoring and policies."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        zone_path: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("zonePanel")

        self._owner_window = parent
        self.canvas = getattr(parent, "canvas", None)
        if self.canvas is None:
            raise ValueError("ZonePanelWidget requires a parent with a canvas.")
        self._source_for_paths = (
            self._current_source() or self._current_canvas_image_path()
        )
        self._explicit_zone_path = bool(zone_path)
        self._zone_file_path = (
            Path(zone_path)
            if zone_path
            else zone_file_for_source(self._current_source())
        )
        self._zone_policy_file_path = self._default_policy_path()
        self._dirty = False
        self._policy_dirty = False
        self._syncing_selection = False
        self._dock_active = True
        self._selected_shape = None
        self._preset_available = False
        self._known_shape_ids: set[int] = {
            id(shape) for shape in (getattr(self.canvas, "shapes", None) or [])
        }

        self.canvas.newShape.connect(self._handle_new_shape)
        self.canvas.selectionChanged.connect(self._handle_canvas_selection)
        self.canvas.shapeMoved.connect(self._mark_dirty_and_refresh)

        self._build_ui()
        self._setup_shortcuts()
        self.refresh_from_current_canvas()
        self._publish_zone_defaults()

    # ------------------------------------------------------------------ #
    # Lifecycle & shortcuts
    # ------------------------------------------------------------------ #
    def set_dock_active(self, active: bool) -> None:
        self._dock_active = bool(active)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if not getattr(self, "_applying_theme_stylesheet", False) and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self._apply_theme_stylesheet()

    def _setup_shortcuts(self) -> None:
        # Handle Ctrl+S via ShortcutOverride/KeyPress so focusing Zone Studio
        # never collides ambiguously with MainWindow's WindowShortcut Ctrl+S.
        self._save_shortcut = None

    def event(self, event: QtCore.QEvent) -> bool:
        if (
            event.type() == QtCore.QEvent.ShortcutOverride
            and isinstance(event, QtGui.QKeyEvent)
            and event.matches(QtGui.QKeySequence.Save)
        ):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.matches(QtGui.QKeySequence.Save):
            self._save_active_tab_document()
            event.accept()
            return
        super().keyPressEvent(event)

    def _save_active_tab_document(self) -> None:
        if self.tabs.currentIndex() == 2:
            self._save_policy_interactive()
        else:
            self._save_zone_interactive()

    def _save_zone_interactive(self) -> bool:
        if self._zone_file_path is None and self._default_save_path() is None:
            self.save_zone_file_as()
            return not self._dirty and self._zone_file_path is not None
        return self.save_zone_file()

    def _save_policy_interactive(self) -> bool:
        if self._zone_policy_file_path is None and self._default_policy_path() is None:
            self.save_zone_policy_file_as()
            return not self._policy_dirty and self._zone_policy_file_path is not None
        return self.save_zone_policy_file()

    def _create_metadata_combo(self, options: list[str]) -> QtWidgets.QComboBox:
        combo = QtWidgets.QComboBox()
        combo.setEditable(True)
        combo.addItems(options)
        return combo

    # ------------------------------------------------------------------ #
    # Owner & canvas context helpers
    # ------------------------------------------------------------------ #
    def _set_status(self, text: str) -> None:
        self.status_label.setText(str(text or ""))

    def _confirm_discard_changes(self) -> bool:
        if not self._dirty:
            return True
        reply = QtWidgets.QMessageBox.question(
            self,
            "Discard unsaved changes?",
            "Current zone edits have not been saved. Replace them?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return reply == QtWidgets.QMessageBox.Yes

    def _update_source_label(self) -> None:
        source = self._current_source() or "(current canvas)"
        self.source_label.setText(source)

    def _update_save_target_label(self) -> None:
        target = str(self._zone_file_path) if self._zone_file_path else "(not set)"
        if self._dirty and self._zone_file_path:
            target = f"{target} *"
        self.save_target_label.setText(target)
        policy_target = (
            str(self._zone_policy_file_path)
            if self._zone_policy_file_path
            else "(not set)"
        )
        if self._policy_dirty and self._zone_policy_file_path:
            policy_target = f"{policy_target} *"
        policy_label = getattr(self, "policy_path_label", None)
        if policy_label is not None:
            policy_label.setText(policy_target)
        self._update_dirty_indicator()

    def _current_source(self) -> str:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is None:
            return ""
        source = getattr(parent, "video_file", None) or getattr(
            parent, "filename", None
        )
        return str(source or "").strip()

    def _current_canvas_pixmap(self) -> QtGui.QPixmap | None:
        pixmap = getattr(self.canvas, "pixmap", None)
        if pixmap is not None and not pixmap.isNull():
            return pixmap
        return None

    def _current_canvas_size(self) -> tuple[int, int] | None:
        pixmap = self._current_canvas_pixmap()
        if pixmap is None:
            return None
        return int(pixmap.width()), int(pixmap.height())

    def _current_canvas_image_path(self) -> str:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is None:
            return ""
        return str(getattr(parent, "filename", "") or "").strip()

    def _owner_px_per_cm(self) -> float | None:
        parent = getattr(self, "_owner_window", None) or self.parent()
        calib = getattr(parent, "_last_spatial_calibration", None) if parent else None
        raw = getattr(calib, "px_per_cm_nominal", None) if calib is not None else None
        try:
            val = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            return None
        return val if val is not None and val > 0.0 else None

    def _sync_owner_label_item(self, shape) -> None:
        """Keep the main window's Shapes Dock item label/color in sync if present."""
        parent = getattr(self, "_owner_window", None) or self.parent()
        label_list = getattr(parent, "labelList", None) if parent is not None else None
        if label_list is None or not hasattr(label_list, "findItemByShape"):
            return
        try:
            item = label_list.findItemByShape(shape)
        except (AttributeError, RuntimeError, TypeError):
            return
        if item is None:
            return
        try:
            if hasattr(item, "setText"):
                item.setText(str(getattr(shape, "label", "") or ""))
            line_color = getattr(shape, "line_color", None)
            if isinstance(line_color, QtGui.QColor) and hasattr(item, "setIcon"):
                item.setIcon(make_color_swatch_icon(line_color))
        except (AttributeError, RuntimeError, TypeError):
            logger.debug(
                "Could not refresh owner labelList item for zone", exc_info=True
            )

    def _display_zones_on_all_frames_enabled(self) -> bool:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is None:
            return True
        return bool(getattr(parent, "_display_zones_on_all_frames", True))

    def _set_display_zones_on_all_frames(self, enabled: bool) -> None:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is None:
            return
        toggler = getattr(parent, "toggleDisplayZonesOnAllFrames", None)
        if callable(toggler):
            toggler(bool(enabled))
        else:
            parent._display_zones_on_all_frames = bool(enabled)
            settings = getattr(parent, "settings", None)
            if settings is not None and hasattr(settings, "setValue"):
                try:
                    settings.setValue("zones/display_on_all_frames", bool(enabled))
                except (RuntimeError, AttributeError, TypeError, OSError):
                    logger.debug(
                        "Failed to persist zones/display_on_all_frames setting",
                        exc_info=True,
                    )
            current_frame = int(getattr(parent, "frame_number", 0) or 0)
            frame_setter = getattr(parent, "set_frame_number", None)
            if (
                callable(frame_setter)
                and int(getattr(parent, "num_frames", 0) or 0) > 0
            ):
                frame_setter(current_frame)
        status = (
            "Showing saved zones on all frames."
            if enabled
            else "Showing zones only when present on the current frame."
        )
        self._set_status(status)

    def _publish_zone_defaults(self) -> None:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is None:
            return
        extra_flags: dict[str, object] = {}
        if self.default_barrier_checkbox.isChecked():
            extra_flags["barrier_adjacent"] = True
        defaults = build_zone_popup_defaults(
            label=default_zone_label(
                self.default_zone_kind_combo.currentText().strip(),
                self._existing_labels(),
            ),
            zone_kind=self.default_zone_kind_combo.currentText().strip() or "custom",
            phase=self.default_phase_combo.currentText().strip() or "custom",
            occupant_role=self.default_occupant_combo.currentText().strip()
            or "unknown",
            access_state=self.default_access_combo.currentText().strip() or "unknown",
            tags=self.default_tags_edit.text().strip(),
            description="",
        )
        if extra_flags:
            defaults["flags"].update(extra_flags)
        zone_group = self.default_zone_group_edit.text().strip()
        if zone_group:
            defaults["flags"]["zone_group"] = zone_group
        setattr(parent, "_zone_authoring_defaults", defaults)
        self._update_metrics_preview()

    def _load_shapes_to_canvas(self, shapes: list, *, replace: bool = True) -> None:
        parent = getattr(self, "_owner_window", None) or self.parent()
        loader = getattr(parent, "loadShapes", None)
        if callable(loader):
            loader(shapes, replace=replace)
        else:
            self.canvas.loadShapes(shapes, replace=replace)
        self._known_shape_ids = {
            id(shape) for shape in (getattr(self.canvas, "shapes", None) or [])
        }
        if hasattr(self.canvas, "setEditing"):
            self.canvas.setEditing(True)

    # ------------------------------------------------------------------ #
    # Preset generation & canvas refresh
    # ------------------------------------------------------------------ #
    def _merge_generated_zones(
        self, generated_shapes: list, *, replace_existing_zones: bool = True
    ) -> None:
        if replace_existing_zones:
            base_shapes = [
                shape for shape in self.canvas.shapes if not is_zone_shape(shape)
            ]
        else:
            base_shapes = list(self.canvas.shapes or [])
        self._load_shapes_to_canvas(base_shapes + list(generated_shapes), replace=True)
        if generated_shapes:
            self._selected_shape = generated_shapes[0]
            self._refresh_shape_list(select_shape=generated_shapes[0])
            self.canvas.selectShapes([generated_shapes[0]])
        self._mark_dirty()
        self._set_status(
            f"Generated {len(generated_shapes)} zone(s) on the current canvas."
        )

    def generate_selected_preset(self) -> None:
        if not self._preset_available:
            QtWidgets.QMessageBox.information(
                self,
                "No presets available",
                "No arena presets are available. You can still draw and save zones manually.",
            )
            return
        dimensions = self._current_canvas_size()
        if dimensions is None:
            QtWidgets.QMessageBox.warning(
                self,
                "No frame loaded",
                "Load a video frame before generating an arena preset.",
            )
            return

        preset_key = self.preset_combo.currentData() or self.preset_combo.currentText()
        if not preset_key:
            QtWidgets.QMessageBox.warning(
                self, "Missing preset", "Choose an arena preset to generate."
            )
            return

        existing_zone_count = sum(
            1 for shape in self.canvas.shapes if is_zone_shape(shape)
        )
        if existing_zone_count:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Replace existing zones?",
                "Generate a new preset and replace the current zone shapes on this canvas?\n"
                "Non-zone annotations will be preserved.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return

        width, height = dimensions
        try:
            generated_shapes = generate_arena_layout_preset(preset_key, width, height)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Preset generation failed", str(exc))
            return

        if not generated_shapes:
            QtWidgets.QMessageBox.information(
                self,
                "No shapes generated",
                "The selected preset did not generate any shapes.",
            )
            return

        self._merge_generated_zones(generated_shapes, replace_existing_zones=True)
        self._publish_zone_defaults()
        self.canvas.setFocus()
        self._refresh_shape_list(select_shape=generated_shapes[0])
        self.tabs.setCurrentIndex(1)

    def refresh_from_current_canvas(self) -> None:
        self.show_zones_all_frames_checkbox.blockSignals(True)
        self.show_zones_all_frames_checkbox.setChecked(
            self._display_zones_on_all_frames_enabled()
        )
        self.show_zones_all_frames_checkbox.blockSignals(False)
        pixmap = self._current_canvas_pixmap()
        if pixmap is None:
            self.canvas_status.setText(
                "Load a video or image in the main canvas before drawing zones."
            )
            self._update_source_label()
            self._update_save_target_label()
            self.shape_list.clear()
            self._selected_shape = None
            self._sync_selected_fields()
            self._update_stats()
            return
        current_source = self._current_source() or self._current_canvas_image_path()
        source_changed = bool(
            current_source and current_source != self._source_for_paths
        )
        if source_changed:
            self._source_for_paths = current_source
            self._zone_file_path = zone_file_for_source(current_source)
            self._explicit_zone_path = False
            self._dirty = False
            if not self._policy_dirty:
                self._zone_policy_file_path = self._default_policy_path()
                self.policy_rule_table.setRowCount(0)
        else:
            if self._zone_file_path is None:
                self._zone_file_path = zone_file_for_source(current_source)
            if self._zone_policy_file_path is None:
                self._zone_policy_file_path = self._default_policy_path()
            if current_source and not self._source_for_paths:
                self._source_for_paths = current_source
        self._known_shape_ids = {
            id(shape) for shape in (getattr(self.canvas, "shapes", None) or [])
        }
        self._update_source_label()
        self._update_save_target_label()
        self.canvas.setEditing(True)
        self._refresh_shape_list()
        self._refresh_policy_zone_choices()
        if source_changed and self._policy_dirty:
            self._set_status(
                "Canvas switched with unsaved zone policy edits; policy save target preserved."
            )
        else:
            self._set_status("Canvas ready for zone editing.")
        self._publish_zone_defaults()
        self._update_stats()

    def _dialog_start_dir(self) -> str:
        if self._zone_file_path is not None:
            parent_dir = self._zone_file_path.parent
            if parent_dir.exists():
                return str(parent_dir)
        source = self._current_source() or self._current_canvas_image_path()
        if source:
            source_dir = Path(source).parent
            if source_dir.exists():
                return str(source_dir)
        return str(Path.home())

    # ------------------------------------------------------------------ #
    # Dirty state & Zone JSON load / save
    # ------------------------------------------------------------------ #
    def _mark_dirty(self) -> None:
        self._dirty = True
        self._update_save_target_label()

    def _mark_dirty_and_refresh(self, *args, **kwargs) -> None:
        _ = args, kwargs
        selected = list(getattr(self.canvas, "selectedShapes", None) or [])
        if selected and not any(is_zone_shape(shape) for shape in selected):
            return
        if (
            not selected
            and self._selected_shape is not None
            and not is_zone_shape(self._selected_shape)
        ):
            return
        if not any(is_zone_shape(shape) for shape in (self.canvas.shapes or [])):
            return
        self._mark_dirty()
        if self._dock_active:
            self._refresh_shape_list()

    def open_zone_file(self) -> None:
        if not self._confirm_discard_changes():
            return
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Zone JSON",
            self._dialog_start_dir(),
            "LabelMe JSON (*.json)",
        )
        if not filename:
            return
        self.load_zone_file(filename, replace=True)

    def load_zone_file(self, filename: str, *, replace: bool = True) -> None:
        try:
            lf = LabelFile(filename)
        except LabelFileError as exc:
            QtWidgets.QMessageBox.warning(self, "Load failed", str(exc))
            return

        try:
            zone_specs = load_zone_shapes(
                {
                    "shapes": lf.shapes,
                    "imagePath": lf.imagePath,
                    "imageData": lf.imageData,
                    "flags": lf.flags,
                    "caption": lf.caption,
                    **(lf.otherData or {}),
                }
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Load failed", str(exc))
            return

        shapes = [zone_payload_to_shape(spec.to_shape_dict()) for spec in zone_specs]
        if replace:
            current = [
                shape for shape in self.canvas.shapes if not is_zone_shape(shape)
            ]
            self._load_shapes_to_canvas(current + shapes, replace=True)
        else:
            self._load_shapes_to_canvas(shapes, replace=False)
        self._dirty = False
        self._zone_file_path = Path(filename)
        self._explicit_zone_path = True
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is not None:
            setattr(parent, "zone_path", str(self._zone_file_path))
            invalidate_zones = getattr(parent, "_invalidate_zone_overlay_cache", None)
            if callable(invalidate_zones):
                try:
                    invalidate_zones(self._zone_file_path.parent)
                except (RuntimeError, AttributeError, TypeError, ValueError, OSError):
                    logger.debug(
                        "Failed to invalidate zone overlay cache after loading zones",
                        exc_info=True,
                    )
        sibling_policy = zone_policy_file_for_zone_path(self._zone_file_path)
        if not self._policy_dirty or self._zone_policy_file_path is None:
            self._zone_policy_file_path = sibling_policy or self._default_policy_path()
        self._refresh_shape_list(select_shape=shapes[0] if shapes else None)
        self._update_save_target_label()
        self._refresh_policy_zone_choices()
        self._set_status(f"Loaded {len(shapes)} zone(s) from {filename}.")

    def _default_save_path(self) -> Path | None:
        if self._zone_file_path is not None:
            return self._zone_file_path
        source = self._current_source() or self._current_canvas_image_path()
        return zone_file_for_source(source)

    def save_zone_file_as(self) -> None:
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Zone JSON",
            str(self._default_save_path() or Path.home() / "zones.json"),
            "LabelMe JSON (*.json)",
        )
        if not filename:
            return
        self._zone_file_path = Path(filename)
        self._explicit_zone_path = True
        self._update_save_target_label()
        self.save_zone_file()

    def save_zone_file(self) -> bool:
        pixmap = self._current_canvas_pixmap()
        if pixmap is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Nothing to save",
                "Load a frame before saving zone annotations.",
            )
            return False
        if self._zone_file_path is None:
            self._zone_file_path = self._default_save_path()
        if self._zone_file_path is None:
            QtWidgets.QMessageBox.warning(
                self, "Missing path", "Choose a file name for the zone JSON."
            )
            return False

        self._zone_file_path.parent.mkdir(parents=True, exist_ok=True)
        zone_shapes = [shape for shape in self.canvas.shapes if is_zone_shape(shape)]
        if not zone_shapes:
            QtWidgets.QMessageBox.information(
                self,
                "No zones found",
                "There are no zone-tagged shapes on the current canvas yet.",
            )
            return False
        shapes = [
            shape_to_zone_payload(
                shape,
                label=getattr(shape, "label", "") or None,
                zone_kind=(getattr(shape, "flags", {}) or {}).get("zone_kind"),
                phase=(getattr(shape, "flags", {}) or {}).get("phase"),
                occupant_role=(getattr(shape, "flags", {}) or {}).get("occupant_role"),
                access_state=(getattr(shape, "flags", {}) or {}).get("access_state"),
                tags=(getattr(shape, "flags", {}) or {}).get("tags"),
                description=getattr(shape, "description", "") or "",
                extra_flags=getattr(shape, "flags", None),
            )
            for shape in zone_shapes
        ]
        try:
            lf = LabelFile()
            lf.save(
                str(self._zone_file_path),
                shapes,
                self._current_canvas_image_path() or self._current_source(),
                int(pixmap.height()),
                int(pixmap.width()),
                imageData=None,
                otherData={"zone_schema_version": ZONE_SCHEMA_VERSION},
                flags={},
                caption="zone manager export",
            )
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Save failed", str(exc))
            return False

        self._dirty = False
        self._update_save_target_label()
        self._set_status(f"Saved {len(shapes)} zone(s) to {self._zone_file_path}.")
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is not None:
            setattr(parent, "zone_path", str(self._zone_file_path))
            invalidate_zones = getattr(parent, "_invalidate_zone_overlay_cache", None)
            if callable(invalidate_zones):
                try:
                    invalidate_zones(self._zone_file_path.parent)
                except (RuntimeError, AttributeError, TypeError, ValueError, OSError):
                    logger.debug(
                        "Failed to invalidate zone overlay cache after saving zones",
                        exc_info=True,
                    )
        return True

    def _clear_zone_defaults(self) -> None:
        parent = getattr(self, "_owner_window", None) or self.parent()
        if parent is not None and hasattr(parent, "_zone_authoring_defaults"):
            setattr(parent, "_zone_authoring_defaults", None)
