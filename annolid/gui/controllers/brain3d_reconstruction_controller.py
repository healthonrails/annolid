"""Controller for Brain 3D mesh preview, sagittal-to-coronal reconstruction, and plane edits."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

from qtpy import QtWidgets

from annolid.gui.brain_3d_model import (
    Brain3DConfig,
    apply_coronal_polygon_edit,
    brain_model_from_other_data,
    build_brain_3d_model,
    export_brain_model_mesh_obj,
    materialize_coronal_plane_shapes,
    reslice_brain_model,
    store_brain_model_in_other_data,
)
from annolid.gui.label_file import LabelFile as _DefaultLabelFile
from annolid.gui.polygon_tools import polygon_identity_key
from annolid.gui.status import post_window_status
from annolid.gui.widgets.brain_3d_dock import Brain3DSessionDockWidget
from annolid.utils.logger import logger

__all__ = ["Brain3dReconstructionController"]


class Brain3dReconstructionController:
    """Coordinate Brain 3D model building, coronal reslicing, mesh previews, and region edits."""

    _DEFAULT_PENDING_REGION_ATTR = "_brain3d_pending_region_id"

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def open_mesh_preview(self, _value: Any = False) -> bool:
        win = self._window
        model = brain_model_from_other_data(getattr(win, "otherData", None))
        if model is None:
            post_window_status(
                win, self._tr("No Brain 3D model found. Build the model first."), 5000
            )
            return False
        manager = getattr(win, "threejs_manager", None)
        if manager is None:
            post_window_status(win, self._tr("Three.js viewer is not available."), 5000)
            return False
        try:
            export_dir = Path(tempfile.gettempdir()) / "annolid_brain3d_preview"
            export_dir.mkdir(parents=True, exist_ok=True)
            filename = f"brain3d_preview_{int(time.time() * 1000)}.obj"
            mesh_path, object_region_map = export_brain_model_mesh_obj(
                model,
                export_dir / filename,
            )
        except Exception as exc:
            post_window_status(
                win,
                self._tr("Failed to export Brain 3D mesh preview: %s") % str(exc),
                5000,
            )
            return False
        try:
            opened = bool(
                manager.show_model_in_viewer(
                    str(mesh_path),
                    pick_mode="brain3d_region",
                    object_region_map=object_region_map,
                )
            )
        except Exception:
            opened = False
        if not opened:
            post_window_status(
                win,
                self._tr("Unable to open Brain 3D mesh preview in Three.js viewer."),
                5000,
            )
            return False
        post_window_status(
            win,
            self._tr("Opened Brain 3D mesh preview: %s") % str(mesh_path.name),
            4000,
        )
        return True

    def on_mesh_region_picked(self, region_id: str) -> None:
        win = self._window
        target = str(region_id or "")
        if not target:
            return
        default_attr = self._DEFAULT_PENDING_REGION_ATTR
        pending_attr = getattr(win, "_BRAIN3D_PENDING_REGION_KEY", default_attr)
        setattr(win, pending_attr, target)
        dock = getattr(win, "brain3d_session_dock", None)
        if isinstance(dock, Brain3DSessionDockWidget):
            if not dock.select_region(target, emit_signal=True):
                on_sel = getattr(win, "_onBrain3DRegionSelectionChanged", None)
                if callable(on_sel):
                    on_sel(target)
        else:
            on_sel = getattr(win, "_onBrain3DRegionSelectionChanged", None)
            if callable(on_sel):
                on_sel(target)

    @staticmethod
    def _cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
        raw = cfg.get(key, default)
        return int(default) if raw in (None, "") else int(raw)

    @staticmethod
    def _cfg_float(cfg: dict[str, Any], key: str, default: float) -> float:
        raw = cfg.get(key, default)
        return float(default) if raw in (None, "") else float(raw)

    def collect_sagittal_pages(self) -> list[dict[str, object]]:
        win = self._window
        pages: list[dict[str, object]] = []
        if bool(getattr(win, "_has_large_image_page_navigation", lambda: False)()):
            backend = getattr(win, "large_image_backend", None)
            page_count = int(getattr(backend, "get_page_count", lambda: 1)() or 1)
            current_page = int(getattr(win, "frame_number", 0) or 0)
            page_loader = getattr(win, "_large_image_page_label_file", None)
            materialize = getattr(win, "_materialize_label_shapes", None)
            for page_index in range(page_count):
                page = page_loader(page_index) if callable(page_loader) else None
                if page is not None:
                    _, label_file = page
                    raw_shapes = list(getattr(label_file, "shapes", []) or [])
                    shapes = (
                        materialize(raw_shapes) if callable(materialize) else raw_shapes
                    )
                elif page_index == current_page:
                    canvas = getattr(win, "canvas", None)
                    shapes = list(getattr(canvas, "shapes", []) or [])
                else:
                    continue
                if not shapes:
                    continue
                pages.append({"page_index": int(page_index), "shapes": list(shapes)})
            return pages
        canvas = getattr(win, "canvas", None)
        shapes = list(getattr(canvas, "shapes", []) or [])
        if shapes:
            pages.append({"page_index": 0, "shapes": shapes})
        return pages

    def config_from_overrides(
        self,
        overrides: dict[str, object] | None = None,
    ) -> Brain3DConfig:
        win = self._window
        cfg = win._config if isinstance(getattr(win, "_config", None), dict) else {}
        point_count = int((cfg.get("brain3d_point_count") if cfg else 64) or 64)
        interpolation_density = int(
            (cfg.get("brain3d_interpolation_density") if cfg else 1) or 1
        )
        spacing = cfg.get("brain3d_coronal_spacing") if cfg else 1.0
        plane_count = cfg.get("brain3d_coronal_plane_count") if cfg else None
        smoothing_longitudinal = (
            cfg.get("brain3d_smoothing_longitudinal") if cfg else 0.0
        )
        smoothing_inplane = cfg.get("brain3d_smoothing_inplane") if cfg else 0.0
        snapping_enabled = bool(
            cfg.get("brain3d_snapping_enabled", False) if cfg else False
        )
        snapping_strength = cfg.get("brain3d_snapping_strength") if cfg else 0.0
        snapping_max_distance = cfg.get("brain3d_snapping_max_distance") if cfg else 8.0
        if isinstance(overrides, dict):
            point_count = int(overrides.get("point_count", point_count) or point_count)
            interpolation_density = int(
                overrides.get("interpolation_density", interpolation_density)
                or interpolation_density
            )
            spacing = overrides.get("coronal_spacing", spacing)
            plane_count = overrides.get("coronal_plane_count", plane_count)
            smoothing_longitudinal = overrides.get(
                "smoothing_longitudinal", smoothing_longitudinal
            )
            smoothing_inplane = overrides.get("smoothing_inplane", smoothing_inplane)
            snapping_enabled = bool(overrides.get("snapping_enabled", snapping_enabled))
            snapping_strength = overrides.get("snapping_strength", snapping_strength)
            snapping_max_distance = overrides.get(
                "snapping_max_distance", snapping_max_distance
            )
        return Brain3DConfig(
            point_count=max(3, int(point_count)),
            interpolation_density=max(1, int(interpolation_density)),
            coronal_spacing=(None if spacing is None else float(spacing)),
            coronal_plane_count=(
                None if plane_count in (None, "") else int(plane_count)
            ),
            smoothing_longitudinal=float(smoothing_longitudinal or 0.0),
            smoothing_inplane=float(smoothing_inplane or 0.0),
            snapping_enabled=bool(snapping_enabled),
            snapping_strength=float(snapping_strength or 0.0),
            snapping_max_distance=max(0.1, float(snapping_max_distance or 8.0)),
        )

    def prompt_reconstruction_config(self) -> dict[str, object] | None:
        win = self._window
        cfg = win._config if isinstance(getattr(win, "_config", None), dict) else {}
        dialog = QtWidgets.QDialog(self._parent_widget())
        dialog.setWindowTitle(self._tr("Build Brain 3D Reconstruction"))
        form = QtWidgets.QFormLayout(dialog)

        mode_combo = QtWidgets.QComboBox(dialog)
        mode_combo.addItem(self._tr("By spacing"), "spacing")
        mode_combo.addItem(self._tr("By plane count"), "count")

        spacing_spin = QtWidgets.QDoubleSpinBox(dialog)
        spacing_spin.setRange(0.1, 10000.0)
        spacing_spin.setDecimals(3)
        spacing_spin.setValue(self._cfg_float(cfg, "brain3d_coronal_spacing", 1.0))

        plane_count_spin = QtWidgets.QSpinBox(dialog)
        plane_count_spin.setRange(0, 20000)
        plane_count_spin.setValue(self._cfg_int(cfg, "brain3d_coronal_plane_count", 0))

        point_count_spin = QtWidgets.QSpinBox(dialog)
        point_count_spin.setRange(3, 4096)
        point_count_spin.setValue(self._cfg_int(cfg, "brain3d_point_count", 64))

        interpolation_density_spin = QtWidgets.QSpinBox(dialog)
        interpolation_density_spin.setRange(1, 32)
        interpolation_density_spin.setValue(
            self._cfg_int(cfg, "brain3d_interpolation_density", 1)
        )

        smooth_long_spin = QtWidgets.QDoubleSpinBox(dialog)
        smooth_long_spin.setRange(0.0, 1.0)
        smooth_long_spin.setDecimals(3)
        smooth_long_spin.setSingleStep(0.05)
        smooth_long_spin.setValue(
            self._cfg_float(cfg, "brain3d_smoothing_longitudinal", 0.0)
        )

        smooth_plane_spin = QtWidgets.QDoubleSpinBox(dialog)
        smooth_plane_spin.setRange(0.0, 1.0)
        smooth_plane_spin.setDecimals(3)
        smooth_plane_spin.setSingleStep(0.05)
        smooth_plane_spin.setValue(
            self._cfg_float(cfg, "brain3d_smoothing_inplane", 0.0)
        )

        snapping_enabled_check = QtWidgets.QCheckBox(dialog)
        snapping_enabled_check.setChecked(
            bool(cfg.get("brain3d_snapping_enabled", False))
        )

        snapping_strength_spin = QtWidgets.QDoubleSpinBox(dialog)
        snapping_strength_spin.setRange(0.0, 1.0)
        snapping_strength_spin.setDecimals(3)
        snapping_strength_spin.setSingleStep(0.05)
        snapping_strength_spin.setValue(
            self._cfg_float(cfg, "brain3d_snapping_strength", 0.0)
        )

        snapping_distance_spin = QtWidgets.QDoubleSpinBox(dialog)
        snapping_distance_spin.setRange(0.1, 1000.0)
        snapping_distance_spin.setDecimals(2)
        snapping_distance_spin.setSingleStep(0.5)
        snapping_distance_spin.setValue(
            self._cfg_float(cfg, "brain3d_snapping_max_distance", 8.0)
        )

        form.addRow(self._tr("Coronal output"), mode_combo)
        form.addRow(self._tr("Coronal spacing"), spacing_spin)
        form.addRow(self._tr("Coronal plane count"), plane_count_spin)
        form.addRow(self._tr("Contour point count"), point_count_spin)
        form.addRow(self._tr("Interpolation density"), interpolation_density_spin)
        form.addRow(self._tr("Longitudinal smoothing"), smooth_long_spin)
        form.addRow(self._tr("Coronal in-plane smoothing"), smooth_plane_spin)
        form.addRow(self._tr("Enable reference snapping"), snapping_enabled_check)
        form.addRow(self._tr("Snapping strength"), snapping_strength_spin)
        form.addRow(self._tr("Snapping max distance"), snapping_distance_spin)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return None

        mode = str(mode_combo.currentData() or "spacing")
        return {
            "point_count": int(point_count_spin.value()),
            "interpolation_density": int(interpolation_density_spin.value()),
            "coronal_spacing": (
                float(spacing_spin.value()) if mode == "spacing" else None
            ),
            "coronal_plane_count": (
                int(plane_count_spin.value()) if mode == "count" else None
            ),
            "smoothing_longitudinal": float(smooth_long_spin.value()),
            "smoothing_inplane": float(smooth_plane_spin.value()),
            "snapping_enabled": bool(snapping_enabled_check.isChecked()),
            "snapping_strength": float(snapping_strength_spin.value()),
            "snapping_max_distance": float(snapping_distance_spin.value()),
        }

    def start_reconstruction_workflow(self, _value: Any = False) -> bool:
        win = self._window
        config_overrides = self._win_method(
            "_promptBrain3DReconstructionConfig",
            self.prompt_reconstruction_config,
        )()
        if config_overrides is None:
            return False
        if not self._win_method(
            "buildBrain3DModelFromSagittalPages",
            self.build_model_from_sagittal_pages,
        )(_value=False, config_overrides=config_overrides):
            return False
        open_session = getattr(win, "openBrain3DSession", None)
        if callable(open_session):
            open_session()
        self._win_method(
            "regenerateBrain3DCoronalPlanes",
            self.regenerate_coronal_planes,
        )()
        self._win_method("openBrain3DMeshPreview", self.open_mesh_preview)()
        detect_source = getattr(win, "_detect_existing_3d_source", None)
        open_viewer = getattr(win, "_open_3d_volume_viewer", None)
        if callable(detect_source) and callable(open_viewer):
            try:
                source_path = detect_source()
            except Exception:
                source_path = None
            if source_path:
                try:
                    open_viewer(source_path)
                except Exception as exc:
                    logger.debug(
                        "Failed opening Brain 3D viewer for %s: %s", source_path, exc
                    )
        return True

    def build_model_from_sagittal_pages(
        self,
        _value: Any = False,
        *,
        config_overrides: dict[str, object] | None = None,
    ) -> bool:
        win = self._window
        pages = self._win_method(
            "_collect_brain3d_sagittal_pages",
            self.collect_sagittal_pages,
        )()
        if not pages:
            post_window_status(
                win,
                self._tr("No sagittal polygon pages found for 3D reconstruction."),
                5000,
            )
            return False

        config = self._win_method(
            "_brain3d_config_from_overrides",
            self.config_from_overrides,
        )(config_overrides)
        model = build_brain_3d_model(pages, config)
        if not isinstance(getattr(win, "otherData", None), dict):
            win.otherData = {}
        win.otherData = store_brain_model_in_other_data(win.otherData, model)
        set_dirty = getattr(win, "_set_dirty_with_brain3d_internal_guard", None)
        if callable(set_dirty):
            set_dirty()
        post_window_status(
            win,
            self._tr("Built Brain 3D model from %d sagittal page(s).") % len(pages),
            5000,
        )
        refresh_dock = getattr(win, "_refreshBrain3DSessionDock", None)
        if callable(refresh_dock):
            refresh_dock()
        return True

    @staticmethod
    def shape_to_labelme(shape: Any) -> dict[str, object]:
        other = dict(getattr(shape, "other_data", {}) or {})
        return {
            "label": str(getattr(shape, "label", "") or ""),
            "points": [(float(p.x()), float(p.y())) for p in (shape.points or [])],
            "group_id": getattr(shape, "group_id", None),
            "shape_type": "polygon",
            "flags": dict(getattr(shape, "flags", {}) or {}),
            "description": str(getattr(shape, "description", "") or ""),
            "mask": None,
            "visible": bool(getattr(shape, "visible", True)),
            "shared_vertex_ids": list(getattr(shape, "shared_vertex_ids", []) or []),
            "shared_edge_ids": list(getattr(shape, "shared_edge_ids", []) or []),
            **other,
        }

    def target_planes_for_local_regeneration(self, model: Any) -> set[int]:
        requests = list(model.metadata.get("local_regeneration_requests") or [])
        target_indices: set[int] = set()
        for request in requests:
            if not isinstance(request, dict):
                continue
            raw_plane = request.get("plane_index")
            plane_index = -1 if raw_plane in (None, "") else int(raw_plane)
            if plane_index < 0:
                continue
            raw_radius = request.get("radius")
            radius = 1 if raw_radius in (None, "") else max(0, int(raw_radius))
            for idx in range(plane_index - radius, plane_index + radius + 1):
                if idx >= 0:
                    target_indices.add(int(idx))
        if not target_indices:
            fallback_plane = int(getattr(self._window, "frame_number", 0) or 0)
            target_indices.add(fallback_plane)
        model.metadata["local_regeneration_requests"] = []
        return target_indices

    def is_threejs_view_active(self) -> bool:
        try:
            manager = getattr(self._window, "threejs_manager", None)
            viewer_stack = getattr(self._window, "viewer_stack", None)
            if manager is None or viewer_stack is None:
                return False
            viewer = manager.viewer_widget()
            if viewer is None:
                return False
            return viewer_stack.currentWidget() is viewer
        except Exception:
            return False

    def regenerate_coronal_planes(
        self, _value: Any = False, *, local_only: bool = False
    ) -> int:
        win = self._window
        model = brain_model_from_other_data(getattr(win, "otherData", None))
        if (
            model is None
            and not self._win_method(
                "buildBrain3DModelFromSagittalPages",
                self.build_model_from_sagittal_pages,
            )()
        ):
            return 0
        model = brain_model_from_other_data(getattr(win, "otherData", None))
        if model is None:
            return 0

        planes = reslice_brain_model(
            model,
            orientation="coronal",
            spacing=model.config.coronal_spacing,
            plane_count=model.config.coronal_plane_count,
        )
        resolver = getattr(win, "_large_image_stack_label_path", None)
        write_pages = callable(resolver)
        written = 0
        image_path = str(getattr(win, "imagePath", "") or "")
        image_name = os.path.basename(image_path) if image_path else "image.png"
        image = getattr(win, "image", None)
        image_width = int(image.width()) if image is not None else 0
        image_height = int(image.height()) if image is not None else 0
        if model.image_shape is not None:
            image_width = max(image_width, int(model.image_shape[0] or 0))
            image_height = max(image_height, int(model.image_shape[1] or 0))
        target_plane_indices = (
            self._win_method(
                "_brain3d_target_planes_for_local_regeneration",
                self.target_planes_for_local_regeneration,
            )(model)
            if bool(local_only)
            else None
        )
        resolve_label_file_cls = getattr(win, "_resolve_label_file_cls", None)
        label_file_cls = (
            resolve_label_file_cls()
            if callable(resolve_label_file_cls)
            else _DefaultLabelFile
        )
        to_labelme = self._win_method(
            "_brain3d_shape_to_labelme", self.shape_to_labelme
        )

        for plane in planes:
            if (
                target_plane_indices is not None
                and int(plane.plane_index) not in target_plane_indices
            ):
                continue
            shapes = materialize_coronal_plane_shapes(plane, include_hidden=False)
            shape_payload = [to_labelme(shape) for shape in list(shapes or [])]
            if write_pages:
                raw_label_path = str(
                    resolver(page_index=int(plane.plane_index)) or ""
                ).strip()
                if raw_label_path:
                    label_path = Path(raw_label_path)
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    page_other_data = dict(getattr(win, "otherData", {}) or {})
                    page_other_data = store_brain_model_in_other_data(
                        page_other_data, model
                    )
                    page_other_data["large_image_page"] = {
                        "page_index": int(plane.plane_index),
                        "brain3d_generated": True,
                        "brain3d_orientation": "coronal",
                        "brain3d_plane_position": float(plane.plane_position),
                    }
                    label_file_cls().save(
                        filename=str(label_path),
                        shapes=shape_payload,
                        imagePath=image_name,
                        imageData=None,
                        imageHeight=max(1, int(image_height or 1)),
                        imageWidth=max(1, int(image_width or 1)),
                        otherData=page_other_data,
                        flags={},
                        caption=None,
                    )
                    written += 1

            if int(plane.plane_index) == int(getattr(win, "frame_number", 0) or 0):
                load_shapes = getattr(win, "loadShapes", None)
                if callable(load_shapes):
                    load_shapes(list(shapes), replace=True)

        if not isinstance(getattr(win, "otherData", None), dict):
            win.otherData = {}
        win.otherData = store_brain_model_in_other_data(win.otherData, model)
        set_dirty = getattr(win, "_set_dirty_with_brain3d_internal_guard", None)
        if callable(set_dirty):
            set_dirty()
        post_window_status(
            win,
            self._tr("Regenerated %d coronal plane annotation page(s).") % int(written),
            5000,
        )
        if (
            bool(local_only)
            and self._win_method(
                "_is_threejs_view_active_for_brain3d", self.is_threejs_view_active
            )()
        ):
            try:
                self._win_method("openBrain3DMeshPreview", self.open_mesh_preview)()
            except Exception as exc:
                logger.debug(
                    "Failed refreshing Brain 3D mesh preview after coronal regeneration: %s",
                    exc,
                )
        refresh_dock = getattr(win, "_refreshBrain3DSessionDock", None)
        if callable(refresh_dock):
            refresh_dock()
        return int(written)

    def apply_current_coronal_edits(self, _value: Any = False) -> bool:
        win = self._window
        model = brain_model_from_other_data(getattr(win, "otherData", None))
        if model is None:
            post_window_status(
                win,
                self._tr("No Brain 3D model found. Build the model first."),
                5000,
            )
            return False
        plane_index = int(getattr(win, "frame_number", 0) or 0)
        canvas = getattr(win, "canvas", None)
        shapes = list(getattr(canvas, "shapes", []) or [])
        updated = 0
        for shape in shapes:
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            other = dict(getattr(shape, "other_data", {}) or {})
            region_id = str(other.get("region_id", "") or "")
            if not region_id:
                label, group_id, description = polygon_identity_key(shape)
                region_id = f"{label}|{group_id}|{description}"
            snap_strength = (
                float(model.config.snapping_strength or 0.0)
                if bool(getattr(model.config, "snapping_enabled", False))
                else 0.0
            )
            apply_coronal_polygon_edit(
                model,
                plane_index,
                region_id,
                shape,
                snapping_strength=snap_strength,
                snapping_max_distance=float(
                    getattr(model.config, "snapping_max_distance", 8.0) or 8.0
                ),
            )
            updated += 1
        if updated <= 0:
            post_window_status(win, self._tr("No polygon edits to apply."), 3000)
            return False
        win.otherData = store_brain_model_in_other_data(win.otherData, model)
        set_dirty = getattr(win, "_set_dirty_with_brain3d_internal_guard", None)
        if callable(set_dirty):
            set_dirty()
        regenerated = self._win_method(
            "regenerateBrain3DCoronalPlanes", self.regenerate_coronal_planes
        )(local_only=True)
        post_window_status(
            win,
            self._tr(
                "Applied %d coronal polygon edit(s) to Brain 3D model; regenerated %d nearby plane(s)."
            )
            % (updated, int(regenerated)),
            5000,
        )
        refresh_dock = getattr(win, "_refreshBrain3DSessionDock", None)
        if callable(refresh_dock):
            refresh_dock()
        return True

    def apply_selected_region_state(self, state: str) -> bool:
        win = self._window
        dock = getattr(win, "brain3d_session_dock", None)
        if not isinstance(dock, Brain3DSessionDockWidget):
            return False
        region_id = str(dock.selected_region_id() or "")
        if not region_id:
            return False
        plane_index = int(dock.plane_spin.value())
        on_state = getattr(win, "_onBrain3DRegionStateRequested", None)
        if callable(on_state):
            on_state(plane_index, region_id, str(state))
        return True

    def create_region_on_plane(self, _value: Any = False) -> bool:
        return self._win_method(
            "_applyBrain3DSelectedRegionState", self.apply_selected_region_state
        )("created")

    def hide_region_on_plane(self, _value: Any = False) -> bool:
        return self._win_method(
            "_applyBrain3DSelectedRegionState", self.apply_selected_region_state
        )("hidden")

    def restore_region_on_plane(self, _value: Any = False) -> bool:
        return self._win_method(
            "_applyBrain3DSelectedRegionState", self.apply_selected_region_state
        )("present")
