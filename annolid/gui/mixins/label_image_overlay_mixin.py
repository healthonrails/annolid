from __future__ import annotations

import logging
import math
from pathlib import Path

from qtpy import QtCore, QtWidgets

from annolid.gui.label_image_overlay import label_entry_text, load_label_mapping_csv
from annolid.gui.status import post_window_status
from annolid.gui.large_image import open_large_image
from annolid.gui.viewer_layers import RasterLabelLayer, raster_label_layer_from_state
from annolid.utils.coerce import safe_float, safe_int

logger = logging.getLogger(__name__)


def _safe_opacity(raw, default: float = 0.45) -> float:
    val = safe_float(raw, default=default)
    if val is None or not math.isfinite(val):
        return float(default)
    return max(0.0, min(1.0, float(val)))


class LabelImageOverlayMixin:
    """Large-image label TIFF overlay workflow inspired by napari labels."""

    def _postLabelImageStatus(self, message: str, timeout: int = 4000) -> None:
        post_window_status(self, message, timeout)

    def _mark_label_overlay_dirty(self) -> None:
        if hasattr(self, "setDirty"):
            try:
                self.setDirty()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed marking window dirty after label overlay change",
                    exc_info=True,
                )

    def _close_replaced_label_backend(self, old_backend, *, keep_backend=None) -> None:
        if old_backend is None or old_backend is keep_backend:
            return
        if old_backend is getattr(self, "large_image_backend", None):
            return
        close_fn = getattr(old_backend, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.debug("Failed closing replaced label overlay backend: %s", exc)

    def _resolve_label_overlay_path(self, raw_path: str | Path) -> Path | None:
        text = str(raw_path or "").strip()
        if not text:
            return None
        candidate = Path(text).expanduser()
        if candidate.exists() or candidate.is_absolute():
            return candidate
        label_file = getattr(self, "labelFile", None)
        for anchor in (
            getattr(label_file, "filename", None),
            getattr(self, "filename", None),
            getattr(self, "imagePath", None),
        ):
            anchor_text = str(anchor or "").strip()
            if not anchor_text:
                continue
            resolved = Path(anchor_text).expanduser().parent / candidate
            if resolved.exists():
                return resolved
        return candidate

    def _sync_label_overlay_other_data(self, large_view) -> dict:
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        state = dict(large_view.label_overlay_state() or {})
        existing = dict(self.otherData.get("label_image_overlay") or {})
        raw_opacity = state.get("opacity")
        if raw_opacity is None:
            raw_opacity = existing.get("opacity")
        opacity = _safe_opacity(raw_opacity, default=0.45)
        raw_page = state.get("page_index")
        if raw_page is None:
            raw_page = existing.get("page_index")
        page_index = max(0, int(safe_int(raw_page, default=0) or 0))
        record = {
            **existing,
            "source_path": str(
                state.get("source_path") or existing.get("source_path") or ""
            ),
            "mapping_path": str(
                state.get("mapping_path")
                if state.get("mapping_path") is not None
                else (existing.get("mapping_path") or "")
            ),
            "opacity": max(0.0, min(1.0, opacity)),
            "visible": bool(state.get("visible", existing.get("visible", True))),
            "selected_label": (
                large_view.selected_label_value()
                if hasattr(large_view, "selected_label_value")
                else state.get("selected_label")
            ),
            "page_index": page_index,
            "transform": dict(
                state.get("transform") or existing.get("transform") or {}
            ),
        }
        self.otherData["label_image_overlay"] = record
        return record

    def currentLabelImageLayer(self) -> RasterLabelLayer | None:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None or not hasattr(large_view, "label_overlay_state"):
            return None
        state = dict(large_view.label_overlay_state() or {})
        mapping = {}
        if hasattr(large_view, "_label_mapping"):
            mapping = dict(getattr(large_view, "_label_mapping", {}) or {})
        return raster_label_layer_from_state(state, mapping_table=mapping)

    def describeLabelImageOverlayValue(self, label_value: int) -> str:
        large_view = getattr(self, "large_image_view", None)
        mapping = {}
        if large_view is not None and hasattr(large_view, "_label_mapping"):
            mapping = dict(getattr(large_view, "_label_mapping", {}) or {})
        return self.tr("Region %s") % label_entry_text(int(label_value), mapping)

    def importLabelImageOverlay(self, _value: bool = False) -> None:
        image_path = str(getattr(self, "imagePath", "") or "")
        large_view = getattr(self, "large_image_view", None)
        if (
            not image_path
            or large_view is None
            or getattr(self, "_active_image_view", "") != "tiled"
        ):
            self.errorMessage(
                self.tr("Label Overlay"),
                self.tr(
                    "Open a large TIFF image before importing a label image overlay."
                ),
            )
            return
        start_dir = str(Path(image_path).parent)
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Import Label Image Overlay"),
            start_dir,
            self.tr(
                "Label TIFF files (*.tif *.tiff *.ome.tif *.ome.tiff);;All files (*)"
            ),
        )
        if not filename:
            return
        try:
            backend = open_large_image(filename)
        except Exception as exc:
            self.errorMessage(
                self.tr("Label Overlay"),
                self.tr("Failed to open label image overlay: %s") % str(exc),
            )
            return
        selected_page = self._resolve_initial_label_overlay_page(backend)
        try:
            backend.set_page(int(selected_page))
        except Exception:
            selected_page = int(getattr(backend, "get_current_page", lambda: 0)() or 0)

        base_backend = getattr(self, "large_image_backend", None)
        if base_backend is not None:
            try:
                base_shape = tuple(base_backend.get_level_shape(0))
                label_shape = tuple(backend.get_level_shape(0))
            except Exception:
                base_shape = ()
                label_shape = ()
            if base_shape and label_shape and base_shape != label_shape:
                QtWidgets.QMessageBox.information(
                    self,
                    self.tr("Label Overlay"),
                    self.tr(
                        "The label image size (%d × %d) does not exactly match the base image size (%d × %d). "
                        "Annolid will still load it as a best-effort overlay."
                    )
                    % (
                        int(label_shape[0]),
                        int(label_shape[1]),
                        int(base_shape[0]),
                        int(base_shape[1]),
                    ),
                )
        record = dict(
            (getattr(self, "otherData", {}) or {}).get("label_image_overlay") or {}
        )
        previous_source = str(record.get("source_path", "") or "").strip()
        same_source = False
        if previous_source:
            try:
                same_source = (
                    Path(previous_source).expanduser().resolve()
                    == Path(filename).expanduser().resolve()
                )
            except OSError:
                same_source = previous_source == str(filename)
        opacity = _safe_opacity(record.get("opacity"), default=0.45)
        visible = bool(record.get("visible", True))
        selected_label = record.get("selected_label") if same_source else None
        transform = self._default_label_overlay_transform(backend)
        mapping = {}
        mapping_path = str(record.get("mapping_path", "") or "") if same_source else ""
        if mapping_path:
            resolved_mapping = self._resolve_label_overlay_path(mapping_path)
            if resolved_mapping is not None and resolved_mapping.exists():
                try:
                    mapping = load_label_mapping_csv(resolved_mapping)
                except Exception as exc:
                    logger.debug(
                        "Failed reloading label mapping %s: %s", resolved_mapping, exc
                    )
                    mapping = {}
        previous_backend = (
            large_view.label_layer_backend()
            if hasattr(large_view, "label_layer_backend")
            else None
        )
        try:
            large_view.set_label_layer(
                backend,
                opacity=opacity,
                mapping=mapping,
                source_path=filename,
                mapping_path=mapping_path,
                visible=visible,
                page_index=selected_page,
                transform=transform,
            )
        except Exception:
            self._close_replaced_label_backend(backend, keep_backend=previous_backend)
            raise
        self._close_replaced_label_backend(previous_backend, keep_backend=backend)
        large_view.set_selected_label_value(selected_label)
        self._sync_label_overlay_other_data(large_view)
        self._mark_label_overlay_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        self._postLabelImageStatus(
            self.tr("Loaded label image overlay from %s (page %d)")
            % (Path(filename).name, int(selected_page) + 1)
        )
        self._syncLabelImageOverlayActionState()

    def importLabelImageMapping(self, _value: bool = False) -> None:
        large_view = getattr(self, "large_image_view", None)
        if (
            large_view is None
            or getattr(large_view, "label_layer_backend", lambda: None)() is None
        ):
            self.errorMessage(
                self.tr("Label Mapping"),
                self.tr(
                    "Load a label image overlay before importing a label mapping file."
                ),
            )
            return
        source_path = str(getattr(self, "imagePath", "") or "")
        start_dir = str(Path(source_path).parent) if source_path else str(Path.home())
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Import Label Mapping"),
            start_dir,
            self.tr("CSV/TSV files (*.csv *.tsv *.txt);;All files (*)"),
        )
        if not filename:
            return
        try:
            mapping = load_label_mapping_csv(filename)
        except Exception as exc:
            self.errorMessage(
                self.tr("Label Mapping"),
                self.tr("Failed to load label mapping: %s") % str(exc),
            )
            return
        large_view.set_label_mapping(mapping, mapping_path=filename)
        self._sync_label_overlay_other_data(large_view)
        self._mark_label_overlay_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        self._postLabelImageStatus(
            self.tr("Loaded %d label ids from %s") % (len(mapping), Path(filename).name)
        )
        self._syncLabelImageOverlayActionState()

    def setLabelImageOverlayOpacity(self, _value: bool = False) -> None:
        large_view = getattr(self, "large_image_view", None)
        if (
            large_view is None
            or getattr(large_view, "label_layer_backend", lambda: None)() is None
        ):
            self.errorMessage(
                self.tr("Label Overlay"),
                self.tr("Load a label image overlay before changing its opacity."),
            )
            return
        raw_cur_opacity = large_view.label_overlay_state().get("opacity")
        current = int(
            round((0.45 if raw_cur_opacity is None else float(raw_cur_opacity)) * 100.0)
        )
        value, ok = QtWidgets.QInputDialog.getInt(
            self,
            self.tr("Label Overlay Opacity"),
            self.tr("Opacity percent:"),
            current,
            0,
            100,
            5,
        )
        if not ok:
            return
        opacity = float(value) / 100.0
        large_view.set_label_layer_opacity(opacity)
        self._sync_label_overlay_other_data(large_view)
        self._mark_label_overlay_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        self._postLabelImageStatus(
            self.tr("Updated label overlay opacity to %d%%") % int(value)
        )
        self._syncLabelImageOverlayActionState()

    def setLabelImageOverlayVisible(self, visible: bool) -> bool:
        large_view = getattr(self, "large_image_view", None)
        if (
            large_view is None
            or getattr(large_view, "label_layer_backend", lambda: None)() is None
        ):
            return False
        visible_flag = bool(visible)
        previous_visible = (
            bool(large_view.label_layer_visible())
            if hasattr(large_view, "label_layer_visible")
            else None
        )
        large_view.set_label_layer_visible(visible_flag)
        self._sync_label_overlay_other_data(large_view)
        if previous_visible != visible_flag:
            self._mark_label_overlay_dirty()
        self._syncLabelImageOverlayActionState()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        self._postLabelImageStatus(
            self.tr("Label image overlay %s")
            % (self.tr("shown") if visible_flag else self.tr("hidden"))
        )
        return True

    def toggleLabelImageOverlayVisible(self, value: bool = False) -> None:
        if not self.setLabelImageOverlayVisible(bool(value)):
            self._syncLabelImageOverlayActionState()

    def clearLabelImageOverlay(self, _value: bool = False) -> None:
        large_view = getattr(self, "large_image_view", None)
        previous_backend = (
            large_view.label_layer_backend()
            if large_view is not None and hasattr(large_view, "label_layer_backend")
            else None
        )
        had_overlay = previous_backend is not None
        if large_view is not None:
            large_view.clear_label_layer()
        self._close_replaced_label_backend(previous_backend)
        if isinstance(getattr(self, "otherData", None), dict):
            removed = self.otherData.pop("label_image_overlay", None)
            had_overlay = had_overlay or (removed is not None)
        if had_overlay:
            self._mark_label_overlay_dirty()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()
        self._postLabelImageStatus(self.tr("Cleared label image overlay"))
        self._syncLabelImageOverlayActionState()

    def _restoreLabelImageOverlayFromState(self) -> None:
        large_view = getattr(self, "large_image_view", None)
        previous_backend = (
            large_view.label_layer_backend()
            if large_view is not None and hasattr(large_view, "label_layer_backend")
            else None
        )
        if large_view is None or getattr(self, "_active_image_view", "") != "tiled":
            if large_view is not None:
                large_view.clear_label_layer()
            self._close_replaced_label_backend(previous_backend)
            return
        record = dict(
            (getattr(self, "otherData", {}) or {}).get("label_image_overlay") or {}
        )
        source_path = str(record.get("source_path", "") or "")
        if not source_path:
            large_view.clear_label_layer()
            self._close_replaced_label_backend(previous_backend)
            return
        path = self._resolve_label_overlay_path(source_path)
        if path is None or not path.exists():
            large_view.clear_label_layer()
            self._close_replaced_label_backend(previous_backend)
            self._postLabelImageStatus(
                self.tr("Label overlay file is missing: %s")
                % str(path.name if path is not None else source_path),
                2500,
            )
            return
        try:
            backend = open_large_image(path)
        except Exception as exc:
            logger.debug("Failed opening restored label overlay %s: %s", path, exc)
            large_view.clear_label_layer()
            self._close_replaced_label_backend(previous_backend)
            return
        base_backend = getattr(self, "large_image_backend", None)
        selected_page = max(0, int(safe_int(record.get("page_index"), default=0) or 0))
        if base_backend is not None:
            try:
                page_count = int(
                    getattr(base_backend, "get_page_count", lambda: 1)() or 1
                )
                label_page_count = int(
                    getattr(backend, "get_page_count", lambda: 1)() or 1
                )
                page_index = int(
                    getattr(base_backend, "get_current_page", lambda: 0)() or 0
                )
                if label_page_count == page_count and page_count > 1:
                    selected_page = page_index
                    backend.set_page(page_index)
                else:
                    backend.set_page(selected_page)
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
            ):
                logger.debug(
                    "Failed synchronizing restored label overlay page index",
                    exc_info=True,
                )
        mapping = {}
        mapping_path = str(record.get("mapping_path", "") or "")
        if mapping_path:
            resolved_mapping = self._resolve_label_overlay_path(mapping_path)
            if resolved_mapping is not None and resolved_mapping.exists():
                try:
                    mapping = load_label_mapping_csv(resolved_mapping)
                except Exception as exc:
                    logger.debug(
                        "Failed restoring label mapping %s: %s", resolved_mapping, exc
                    )
                    mapping = {}
        try:
            large_view.set_label_layer(
                backend,
                opacity=_safe_opacity(record.get("opacity"), default=0.45),
                mapping=mapping,
                source_path=str(path),
                mapping_path=mapping_path,
                visible=bool(record.get("visible", True)),
                page_index=selected_page,
                transform=dict(record.get("transform") or {}),
            )
        except Exception:
            self._close_replaced_label_backend(backend, keep_backend=previous_backend)
            raise
        self._close_replaced_label_backend(previous_backend, keep_backend=backend)
        large_view.set_selected_label_value(record.get("selected_label"))
        self._syncLabelImageOverlayActionState()
        if hasattr(self, "_syncLargeImageDocument"):
            self._syncLargeImageDocument()

    def _syncLabelImageOverlayActionState(self) -> None:
        actions = getattr(self, "actions", None)
        action = getattr(actions, "toggle_label_image_overlay_visible", None)
        if action is None:
            return
        layer = self.currentLabelImageLayer()
        has_overlay = layer is not None
        visible = bool(layer.visible) if layer is not None else False
        if isinstance(action, QtCore.QObject):
            with QtCore.QSignalBlocker(action):
                action.setEnabled(bool(has_overlay))
                action.setChecked(bool(visible))
            return
        action.setEnabled(bool(has_overlay))
        action.setChecked(bool(visible))

    def _default_label_overlay_transform(self, label_backend) -> dict[str, float]:
        large_view = getattr(self, "large_image_view", None)
        if large_view is None:
            return {"tx": 0.0, "ty": 0.0, "sx": 1.0, "sy": 1.0}
        base_w, base_h = tuple(
            getattr(large_view, "content_size", lambda: (0, 0))() or (0, 0)
        )
        try:
            label_w, label_h = tuple(label_backend.get_level_shape(0))
        except Exception:
            label_w, label_h = (0, 0)
        if base_w <= 0 or base_h <= 0 or label_w <= 0 or label_h <= 0:
            return {"tx": 0.0, "ty": 0.0, "sx": 1.0, "sy": 1.0}
        width_ratio = max(base_w, label_w) / max(1.0, min(base_w, label_w))
        height_ratio = max(base_h, label_h) / max(1.0, min(base_h, label_h))
        if width_ratio <= 1.5 and height_ratio <= 1.5:
            return {"tx": 0.0, "ty": 0.0, "sx": 1.0, "sy": 1.0}
        pixel_scale = min(
            (base_w * 0.9) / float(label_w), (base_h * 0.9) / float(label_h)
        )
        scaled_w = float(label_w) * pixel_scale
        scaled_h = float(label_h) * pixel_scale
        # TiledImageView scales label tiles relative to base content_size
        # (`scene_w = content_w * sx`), so normalize by base dimensions here
        # to preserve the label image's aspect ratio at 90% centered fit.
        sx = max(1e-6, scaled_w / float(base_w))
        sy = max(1e-6, scaled_h / float(base_h))
        tx = (float(base_w) - scaled_w) / 2.0
        ty = (float(base_h) - scaled_h) / 2.0
        return {"tx": tx, "ty": ty, "sx": sx, "sy": sy}

    def _resolve_initial_label_overlay_page(self, label_backend) -> int:
        page_count = max(
            1, int(getattr(label_backend, "get_page_count", lambda: 1)() or 1)
        )
        if page_count <= 1:
            return 0
        base_backend = getattr(self, "large_image_backend", None)
        if base_backend is not None:
            try:
                base_page_count = int(
                    getattr(base_backend, "get_page_count", lambda: 1)() or 1
                )
                base_page_index = int(
                    getattr(base_backend, "get_current_page", lambda: 0)() or 0
                )
                if base_page_count == page_count:
                    return min(max(base_page_index, 0), page_count - 1)
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                logger.debug(
                    "Failed querying base backend page for initial label overlay page",
                    exc_info=True,
                )
        best_page = 0
        best_score = -1
        current_page = int(getattr(label_backend, "get_current_page", lambda: 0)() or 0)
        try:
            level_count = max(
                1, int(getattr(label_backend, "get_level_count", lambda: 1)() or 1)
            )
            sample_level = max(0, level_count - 1)
            label_w, label_h = tuple(label_backend.get_level_shape(sample_level))
            sample_w = min(int(label_w), 512)
            sample_h = min(int(label_h), 512)
            if page_count <= 32:
                candidate_pages = list(range(page_count))
            else:
                first_pages = list(range(16))
                step = max(1, (page_count - 16) // 16)
                sampled_rest = list(range(16, page_count, step))[:16]
                candidate_pages = sorted(set(first_pages + sampled_rest))
            for page_idx in candidate_pages:
                try:
                    label_backend.set_page(page_idx)
                    sample = label_backend.read_region(
                        0, 0, sample_w, sample_h, level=sample_level
                    )
                    score = int((sample != 0).sum())
                except Exception as exc:
                    logger.debug(
                        "Failed sampling label overlay page %s: %s", page_idx, exc
                    )
                    score = -1
                if score > best_score:
                    best_page = page_idx
                    best_score = score
        finally:
            try:
                label_backend.set_page(current_page)
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
            ):
                logger.debug(
                    "Failed restoring label overlay backend page to %s",
                    current_page,
                    exc_info=True,
                )
        return int(best_page)
