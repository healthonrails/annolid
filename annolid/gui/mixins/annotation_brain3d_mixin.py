from __future__ import annotations

import hashlib
import time
from numbers import Number

from qtpy import QtCore

from annolid.gui.brain_3d_model import (
    Brain3DConfig,
    brain_model_from_other_data,
    materialize_coronal_plane_shapes,
    reslice_brain_model,
    set_region_presence_on_plane,
    store_brain_model_in_other_data,
)
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.brain3d_reconstruction_controller import (
    Brain3dReconstructionController,
)
from annolid.gui.label_file import LabelFile as _DefaultLabelFile
from annolid.gui.status import post_window_status
from annolid.gui.widgets.brain_3d_dock import Brain3DSessionDockWidget
from annolid.utils.logger import logger


def _brain3d_reconstruction_controller_for(
    host: object,
) -> Brain3dReconstructionController:
    return resolve_window_controller(
        host,
        mixin_cls=AnnotationBrain3DMixin,
        prop_name="brain3d_reconstruction_controller",
        cache_attr="_brain3d_reconstruction_controller",
        factory=Brain3dReconstructionController,
    )


class AnnotationBrain3DMixin:
    """Brain 3D reconstruction session, coronal reslicing, and region highlight sync."""

    @property
    def brain3d_reconstruction_controller(self) -> Brain3dReconstructionController:
        return _brain3d_reconstruction_controller_for(self)

    def _resolve_label_file_cls(self):
        return _DefaultLabelFile

    _BRAIN3D_HIGHLIGHT_STROKE_KEY = "brain3d_overlay_stroke"
    _BRAIN3D_HIGHLIGHT_FILL_KEY = "brain3d_overlay_fill"
    _BRAIN3D_HIGHLIGHT_FLAG_KEY = "brain3d_highlight"
    _BRAIN3D_HIGHLIGHT_MODE_KEY = "brain3d_highlight_mode"
    _BRAIN3D_PENDING_REGION_KEY = "_brain3d_pending_region_id"
    _BRAIN3D_INTERNAL_MUTATION_KEY = "_brain3d_internal_mutation_in_progress"

    @staticmethod
    def _brain3d_polygon_signature(shapes) -> str:
        entries: list[tuple[str, str, str, tuple[tuple[float, float], ...]]] = []
        for shape in list(shapes or []):
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            points = [
                (round(float(point.x()), 4), round(float(point.y()), 4))
                for point in list(getattr(shape, "points", []) or [])
            ]
            if len(points) < 3:
                continue
            entries.append(
                (
                    str(getattr(shape, "label", "") or ""),
                    str(
                        ""
                        if getattr(shape, "group_id", None) is None
                        else getattr(shape, "group_id")
                    ),
                    str(getattr(shape, "description", "") or ""),
                    tuple(points),
                )
            )
        entries.sort(key=lambda value: (value[0], value[1], value[2], len(value[3])))
        payload = repr(entries).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _brain3d_current_page_index(self) -> int:
        return int(getattr(self, "frame_number", 0) or 0)

    def _brain3d_current_page_info(self) -> dict:
        if not isinstance(getattr(self, "otherData", None), dict):
            return {}
        return dict(self.otherData.get("large_image_page") or {})

    def _brain3d_is_current_page_generated_coronal(self) -> bool:
        page_info = self._brain3d_current_page_info()
        if bool(page_info.get("brain3d_generated", False)):
            return True
        if (
            str(page_info.get("brain3d_orientation", "") or "").strip().lower()
            == "coronal"
        ):
            return True
        return False

    def _set_dirty_with_brain3d_internal_guard(self) -> None:
        setattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, True)
        try:
            self.setDirty()
        finally:
            setattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, False)

    def _invalidate_brain3d_model(self, *, reason: str) -> bool:
        if not isinstance(getattr(self, "otherData", None), dict):
            return False
        if "brain_3d_model" not in self.otherData:
            return False
        updated = dict(self.otherData)
        updated.pop("brain_3d_model", None)
        sync = dict(updated.get("brain3d_sync") or {})
        sync.update(
            {
                "valid": False,
                "invalidated": True,
                "reason": str(reason or "source_update"),
                "page_index": int(self._brain3d_current_page_index()),
                "source_orientation": "sagittal",
                "updated_at_epoch_s": float(time.time()),
            }
        )
        updated["brain3d_sync"] = sync
        self.otherData = updated
        post_window_status(
            self,
            self.tr(
                "Brain 3D model invalidated by sagittal source edits. Rebuild or regenerate before continuing."
            ),
            5000,
        )
        return True

    def _onAnnotationDirty(self) -> None:
        if bool(getattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, False)):
            return
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            return
        if (
            str(getattr(model, "source_orientation", "") or "sagittal").lower()
            != "sagittal"
        ):
            return
        if self._brain3d_is_current_page_generated_coronal():
            return
        source_signatures = dict(
            getattr(model, "metadata", {}).get("source_page_signatures") or {}
        )
        source_indices = {
            int(value)
            for value in list(
                getattr(model, "metadata", {}).get("source_page_indices") or []
            )
            if isinstance(value, Number)
        }
        page_index = int(self._brain3d_current_page_index())
        if source_indices and page_index not in source_indices:
            return
        if not source_signatures and not source_indices:
            self._invalidate_brain3d_model(reason="source_page_changed")
            return
        expected = str(source_signatures.get(str(page_index), "") or "")
        if not expected:
            self._invalidate_brain3d_model(reason="source_page_changed")
            return
        current = self._brain3d_polygon_signature(
            getattr(self.canvas, "shapes", []) or []
        )
        if current != expected:
            self._invalidate_brain3d_model(reason="source_page_changed")

    def _brain3d_prepare_save(self, _filename: str) -> None:
        if bool(getattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, False)):
            return
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            return
        if not self._brain3d_is_current_page_generated_coronal():
            return
        setattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, True)
        try:
            self.applyCurrentCoronalEditsToBrain3DModel()
        finally:
            setattr(self, self._BRAIN3D_INTERNAL_MUTATION_KEY, False)

    def _ensureBrain3DSessionDock(self) -> Brain3DSessionDockWidget:
        dock = getattr(self, "brain3d_session_dock", None)
        if isinstance(dock, Brain3DSessionDockWidget):
            return dock
        dock = Brain3DSessionDockWidget(self)
        dock.rebuildRequested.connect(self.buildBrain3DModelFromSagittalPages)
        dock.regenerateRequested.connect(self.regenerateBrain3DCoronalPlanes)
        dock.applyEditsRequested.connect(self.applyCurrentCoronalEditsToBrain3DModel)
        dock.openPreviewRequested.connect(self.openBrain3DMeshPreview)
        dock.planeSelectionChanged.connect(self._onBrain3DPlaneSelectionChanged)
        dock.regionSelectionChanged.connect(self._onBrain3DRegionSelectionChanged)
        dock.highlightModeChanged.connect(self._onBrain3DHighlightModeChanged)
        dock.regionStateRequested.connect(self._onBrain3DRegionStateRequested)
        self.brain3d_session_dock = dock
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
        try:
            if getattr(self, "viewer_layer_dock", None) is not None:
                self.tabifyDockWidget(dock, self.viewer_layer_dock)
            elif getattr(self, "shape_dock", None) is not None:
                self.tabifyDockWidget(dock, self.shape_dock)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed tabifying Brain 3D session dock: %s", exc)
        return dock

    def openBrain3DSession(self, _value=False) -> None:
        dock = self._ensureBrain3DSessionDock()
        dock.show()
        dock.raise_()
        if isinstance(getattr(self, "otherData", None), dict):
            mode = str(
                (self.otherData.get(self._BRAIN3D_HIGHLIGHT_MODE_KEY) or "region_only")
            )
            dock.set_highlight_mode(mode)
        self._refreshBrain3DSessionDock()

    def _refreshBrain3DSessionDock(self) -> None:
        dock = getattr(self, "brain3d_session_dock", None)
        if not isinstance(dock, Brain3DSessionDockWidget):
            return
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            dock.set_summary(region_count=0, source_page_count=0, plane_count=0)
            dock.set_regions([])
            dock.set_highlight_summary(
                highlighted_count=0, total_polygons=0, mode="region_only"
            )
            return
        planes = reslice_brain_model(
            model,
            orientation="coronal",
            spacing=model.config.coronal_spacing,
            plane_count=model.config.coronal_plane_count,
        )
        plane_count = len(planes)
        current_plane = int(getattr(self, "frame_number", 0) or 0)
        if plane_count > 0:
            current_plane = min(max(current_plane, 0), plane_count - 1)
        source_page_count = int(model.metadata.get("source_page_count", 0) or 0)
        dock.set_summary(
            region_count=len(model.regions),
            source_page_count=source_page_count,
            plane_count=plane_count,
        )
        dock.set_current_plane(current_plane)
        if plane_count <= 0:
            dock.set_regions([])
            dock.set_highlight_summary(
                highlighted_count=0, total_polygons=0, mode="region_only"
            )
            return
        plane = planes[current_plane]
        dock.set_regions(
            [
                {
                    "region_id": str(region.region_id),
                    "label": str(region.label),
                    "state": str(region.state),
                    "source": str(region.source),
                    "points_count": len(region.points),
                }
                for region in list(plane.regions or [])
            ]
        )
        pending_region = str(getattr(self, self._BRAIN3D_PENDING_REGION_KEY, "") or "")
        if pending_region:
            if dock.select_region(pending_region, emit_signal=False):
                setattr(self, self._BRAIN3D_PENDING_REGION_KEY, "")
        self._refreshBrain3DHighlightSummary()

    def _onBrain3DPlaneSelectionChanged(self, plane_index: int) -> None:
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            return
        target = int(plane_index)
        if bool(getattr(self, "_has_large_image_page_navigation", lambda: False)()):
            self.setLargeImagePageNumber(target)
        else:
            planes = reslice_brain_model(
                model,
                orientation="coronal",
                spacing=model.config.coronal_spacing,
                plane_count=model.config.coronal_plane_count,
            )
            if 0 <= target < len(planes):
                self.loadShapes(
                    materialize_coronal_plane_shapes(
                        planes[target], include_hidden=False
                    ),
                    replace=True,
                )
        self._refreshBrain3DSessionDock()

    def _onBrain3DRegionStateRequested(
        self, plane_index: int, region_id: str, state: str
    ) -> None:
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            return
        set_region_presence_on_plane(
            model, int(plane_index), str(region_id), str(state)
        )
        self.otherData = store_brain_model_in_other_data(self.otherData, model)
        self._set_dirty_with_brain3d_internal_guard()
        self.regenerateBrain3DCoronalPlanes(local_only=True)

    def _onBrain3DHighlightModeChanged(self, mode: str) -> None:
        normalized = str(mode or "").strip().lower()
        if normalized not in {"region_only", "label_group"}:
            normalized = "region_only"
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        self.otherData[self._BRAIN3D_HIGHLIGHT_MODE_KEY] = normalized
        dock = getattr(self, "brain3d_session_dock", None)
        if isinstance(dock, Brain3DSessionDockWidget):
            self._applyBrain3DRegionHighlight(dock.selected_region_id())
            self._refreshBrain3DHighlightSummary()

    def _onBrain3DRegionSelectionChanged(self, region_id: str) -> None:
        target = str(region_id or "")
        if not target:
            self._clearBrain3DRegionHighlight()
            return
        if not self._focusBrain3DRegionOnNearestPlane(target):
            self._clearBrain3DRegionHighlight()
            return
        canvas = getattr(self, "canvas", None)
        matched = []
        for shape in list(getattr(canvas, "shapes", []) or []):
            if str(getattr(shape, "shape_type", "") or "").lower() != "polygon":
                continue
            other = dict(getattr(shape, "other_data", {}) or {})
            region = str(other.get("region_id", "") or "")
            if not region:
                polygon_edit = dict(other.get("polygon_edit") or {})
                region = str(polygon_edit.get("region_id", "") or "")
            if region == target:
                matched.append(shape)
        self._applyBrain3DRegionHighlight(target)
        if not matched:
            return
        setattr(self, self._BRAIN3D_PENDING_REGION_KEY, "")
        try:
            canvas.selectShapes(matched)
        except Exception:
            try:
                canvas.selectedShapes = list(matched)
            except Exception:
                return
        if hasattr(self, "shapeSelectionChanged"):
            try:
                self.shapeSelectionChanged(matched)
            except Exception as exc:
                logger.debug(
                    "Failed notifying shapeSelectionChanged from Brain 3D selection: %s",
                    exc,
                )

    def _brain3d_best_plane_for_region(self, model, region_id: str) -> int | None:
        target = str(region_id or "")
        if not target:
            return None
        planes = reslice_brain_model(
            model,
            orientation="coronal",
            spacing=model.config.coronal_spacing,
            plane_count=model.config.coronal_plane_count,
        )
        available_polygon: list[int] = []
        available_state_only: list[int] = []
        for plane in list(planes or []):
            for region in list(getattr(plane, "regions", []) or []):
                if str(getattr(region, "region_id", "") or "") != target:
                    continue
                state = str(getattr(region, "state", "present") or "present")
                if state in {"hidden", "zero_area"}:
                    continue
                plane_index = int(getattr(plane, "plane_index", -1))
                available_state_only.append(plane_index)
                if len(list(getattr(region, "points", []) or [])) >= 3:
                    available_polygon.append(plane_index)
                break
        available = available_polygon or available_state_only
        if not available:
            return None
        current = int(getattr(self, "frame_number", 0) or 0)
        return min(available, key=lambda idx: (abs(int(idx) - current), int(idx)))

    def _focusBrain3DRegionOnNearestPlane(self, region_id: str) -> bool:
        target = str(region_id or "")
        if not target:
            return False
        model = brain_model_from_other_data(getattr(self, "otherData", None))
        if model is None:
            return False
        desired_plane = self._brain3d_best_plane_for_region(model, target)
        if desired_plane is None:
            return False
        current_plane = int(getattr(self, "frame_number", 0) or 0)
        if int(desired_plane) == int(current_plane):
            return True
        if bool(getattr(self, "_has_large_image_page_navigation", lambda: False)()):
            try:
                self.setLargeImagePageNumber(int(desired_plane))
                return True
            except Exception:
                return False
        try:
            planes = reslice_brain_model(
                model,
                orientation="coronal",
                spacing=model.config.coronal_spacing,
                plane_count=model.config.coronal_plane_count,
            )
            plane_by_index = {
                int(getattr(plane, "plane_index", -1)): plane for plane in list(planes)
            }
            plane = plane_by_index.get(int(desired_plane))
            if plane is None:
                return False
            self.loadShapes(
                materialize_coronal_plane_shapes(plane, include_hidden=False),
                replace=True,
            )
            self.frame_number = int(desired_plane)
            return True
        except Exception:
            return False

    @staticmethod
    def _brain3d_region_id_from_shape(shape) -> str:
        other = dict(getattr(shape, "other_data", {}) or {})
        region = str(other.get("region_id", "") or "")
        if region:
            return region
        polygon_edit = dict(other.get("polygon_edit") or {})
        return str(polygon_edit.get("region_id", "") or "")

    def _clearBrain3DRegionHighlight(self) -> None:
        canvas = getattr(self, "canvas", None)
        changed = False
        for shape in list(getattr(canvas, "shapes", []) or []):
            other = dict(getattr(shape, "other_data", {}) or {})
            if (
                self._BRAIN3D_HIGHLIGHT_FLAG_KEY in other
                or self._BRAIN3D_HIGHLIGHT_STROKE_KEY in other
                or self._BRAIN3D_HIGHLIGHT_FILL_KEY in other
            ):
                other.pop(self._BRAIN3D_HIGHLIGHT_FLAG_KEY, None)
                other.pop(self._BRAIN3D_HIGHLIGHT_STROKE_KEY, None)
                other.pop(self._BRAIN3D_HIGHLIGHT_FILL_KEY, None)
                shape.other_data = other
                changed = True
        if changed:
            try:
                if canvas is not None:
                    canvas.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed updating canvas after clearing Brain 3D highlight: %s", exc
                )
            large_view = getattr(self, "large_image_view", None)
            if large_view is not None:
                try:
                    large_view.viewport().update()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed updating large_image_view viewport after clearing Brain 3D highlight: %s",
                        exc,
                    )
        self._refreshBrain3DHighlightSummary()

    def _applyBrain3DRegionHighlight(self, region_id: str) -> None:
        target = str(region_id or "")
        if not target:
            self._clearBrain3DRegionHighlight()
            return
        mode = "region_only"
        if isinstance(getattr(self, "otherData", None), dict):
            mode = (
                str(
                    self.otherData.get(self._BRAIN3D_HIGHLIGHT_MODE_KEY)
                    or "region_only"
                )
                .strip()
                .lower()
            )
        target_label = target.split("|", 1)[0] if "|" in target else target
        canvas = getattr(self, "canvas", None)
        changed = False
        for shape in list(getattr(canvas, "shapes", []) or []):
            other = dict(getattr(shape, "other_data", {}) or {})
            shape_region = self._brain3d_region_id_from_shape(shape)
            shape_label = (
                shape_region.split("|", 1)[0] if "|" in shape_region else shape_region
            )
            match = shape_region == target
            if mode == "label_group" and target_label:
                match = bool(shape_label and shape_label == target_label)
            if match:
                other[self._BRAIN3D_HIGHLIGHT_FLAG_KEY] = True
                other[self._BRAIN3D_HIGHLIGHT_STROKE_KEY] = "#ffb300"
                other[self._BRAIN3D_HIGHLIGHT_FILL_KEY] = "#ffb300"
            else:
                other.pop(self._BRAIN3D_HIGHLIGHT_FLAG_KEY, None)
                other.pop(self._BRAIN3D_HIGHLIGHT_STROKE_KEY, None)
                other.pop(self._BRAIN3D_HIGHLIGHT_FILL_KEY, None)
            if dict(getattr(shape, "other_data", {}) or {}) != other:
                shape.other_data = other
                changed = True
        if changed:
            try:
                if canvas is not None:
                    canvas.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug(
                    "Failed updating canvas after applying Brain 3D highlight: %s", exc
                )
            large_view = getattr(self, "large_image_view", None)
            if large_view is not None:
                try:
                    large_view.viewport().update()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed updating large_image_view viewport after applying Brain 3D highlight: %s",
                        exc,
                    )
        self._refreshBrain3DHighlightSummary()

    def _refreshBrain3DHighlightSummary(self) -> None:
        dock = getattr(self, "brain3d_session_dock", None)
        if not isinstance(dock, Brain3DSessionDockWidget):
            return
        canvas = getattr(self, "canvas", None)
        shapes = [
            shape
            for shape in list(getattr(canvas, "shapes", []) or [])
            if str(getattr(shape, "shape_type", "") or "").lower() == "polygon"
        ]
        highlighted = 0
        for shape in shapes:
            other = dict(getattr(shape, "other_data", {}) or {})
            if bool(other.get(self._BRAIN3D_HIGHLIGHT_FLAG_KEY, False)):
                highlighted += 1
        mode = "region_only"
        if isinstance(getattr(self, "otherData", None), dict):
            mode = (
                str(
                    self.otherData.get(self._BRAIN3D_HIGHLIGHT_MODE_KEY)
                    or "region_only"
                )
                .strip()
                .lower()
            )
        dock.set_highlight_summary(
            highlighted_count=highlighted,
            total_polygons=len(shapes),
            mode=mode,
        )

    def _syncBrain3DSelectionFromShapes(self, selected_shapes) -> None:
        dock = getattr(self, "brain3d_session_dock", None)
        if not isinstance(dock, Brain3DSessionDockWidget):
            return
        for shape in list(selected_shapes or []):
            region = self._brain3d_region_id_from_shape(shape)
            if not region:
                continue
            self._applyBrain3DRegionHighlight(region)
            if dock.select_region(region, emit_signal=False):
                setattr(self, self._BRAIN3D_PENDING_REGION_KEY, "")
                return
            setattr(self, self._BRAIN3D_PENDING_REGION_KEY, region)
        self._clearBrain3DRegionHighlight()

    def openBrain3DMeshPreview(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(self).open_mesh_preview(_value)

    def _onBrain3DMeshRegionPicked(self, region_id: str) -> None:
        _brain3d_reconstruction_controller_for(self).on_mesh_region_picked(region_id)

    def _collect_brain3d_sagittal_pages(self) -> list[dict[str, object]]:
        return _brain3d_reconstruction_controller_for(self).collect_sagittal_pages()

    def _brain3d_config_from_overrides(
        self,
        overrides: dict[str, object] | None = None,
    ) -> Brain3DConfig:
        return _brain3d_reconstruction_controller_for(self).config_from_overrides(
            overrides
        )

    def _promptBrain3DReconstructionConfig(self) -> dict[str, object] | None:
        return _brain3d_reconstruction_controller_for(
            self
        ).prompt_reconstruction_config()

    def startBrain3DReconstructionWorkflow(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(
            self
        ).start_reconstruction_workflow(_value)

    def buildBrain3DModelFromSagittalPages(
        self,
        _value=False,
        *,
        config_overrides: dict[str, object] | None = None,
    ) -> bool:
        return _brain3d_reconstruction_controller_for(
            self
        ).build_model_from_sagittal_pages(_value, config_overrides=config_overrides)

    @staticmethod
    def _brain3d_shape_to_labelme(shape) -> dict[str, object]:
        return Brain3dReconstructionController.shape_to_labelme(shape)

    def _brain3d_target_planes_for_local_regeneration(self, model) -> set[int]:
        return _brain3d_reconstruction_controller_for(
            self
        ).target_planes_for_local_regeneration(model)

    def _is_threejs_view_active_for_brain3d(self) -> bool:
        return _brain3d_reconstruction_controller_for(self).is_threejs_view_active()

    def regenerateBrain3DCoronalPlanes(self, _value=False, *, local_only=False) -> int:
        return _brain3d_reconstruction_controller_for(self).regenerate_coronal_planes(
            _value, local_only=local_only
        )

    def applyCurrentCoronalEditsToBrain3DModel(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(self).apply_current_coronal_edits(
            _value
        )

    def _applyBrain3DSelectedRegionState(self, state: str) -> bool:
        return _brain3d_reconstruction_controller_for(self).apply_selected_region_state(
            state
        )

    def createBrain3DRegionOnPlane(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(self).create_region_on_plane(
            _value
        )

    def hideBrain3DRegionOnPlane(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(self).hide_region_on_plane(_value)

    def restoreBrain3DRegionOnPlane(self, _value=False) -> bool:
        return _brain3d_reconstruction_controller_for(self).restore_region_on_plane(
            _value
        )


__all__ = [
    "AnnotationBrain3DMixin",
]
