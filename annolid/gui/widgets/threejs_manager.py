"""Embedded Three.js viewer manager for the Annolid stacked viewer area."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.threejs_support import supports_threejs_canvas
from annolid.gui.widgets.threejs_tiff_payloads import ThreeJsTiffPayloadMixin
from annolid.gui.widgets.threejs_viewer import (
    ThreeJsViewerWidget,
    _ensure_webengine_loaded,
)
from annolid.gui.widgets.threejs_zarr_payloads import ThreeJsZarrPayloadMixin
from annolid.simulation import export_simulation_view_payload
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.logger import logger

if TYPE_CHECKING:
    from annolid.gui.app import AnnolidWindow

__all__ = [
    "ThreeJsManager",
    "ThreeJsTiffPayloadMixin",
    "ThreeJsZarrPayloadMixin",
]


class ThreeJsManager(ThreeJsTiffPayloadMixin, ThreeJsZarrPayloadMixin, QtCore.QObject):
    """Manage an embedded Three.js viewer in the shared stacked viewer area."""

    _ZARR_TARGET_SAMPLED_VOXELS = 1_000_000
    _ZARR_MAX_POINTS = 120_000
    _ZARR_MULTISCALE_MAX_VOXELS = 16_000_000
    _TIFF_TARGET_SAMPLED_VOXELS = 1_000_000
    _TIFF_PAYLOAD_CACHE_VERSION = "tiff-volume-spacing-v2-napari-reference-v4"

    def __init__(
        self, window: "AnnolidWindow", viewer_stack: QtWidgets.QStackedWidget
    ) -> None:
        super().__init__(window)
        self.window = window
        self.viewer_stack = viewer_stack
        self.threejs_viewer: Optional[ThreeJsViewerWidget] = None
        self._zarr_payload_cache: dict[str, tuple[int, Path]] = {}
        self._tiff_payload_cache: dict[str, tuple[int, Path]] = {}

    def ensure_threejs_viewer(self) -> ThreeJsViewerWidget:
        if (
            self.threejs_viewer is not None
            and not self.threejs_viewer.webengine_available
            and _ensure_webengine_loaded()
        ):
            stale = self.threejs_viewer
            self.threejs_viewer = None
            try:
                self.viewer_stack.removeWidget(stale)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed removing stale Three.js viewer widget", exc_info=True
                )
            try:
                stale.deleteLater()
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed scheduling deletion for stale Three.js viewer",
                    exc_info=True,
                )
        if self.threejs_viewer is None:
            viewer = ThreeJsViewerWidget(self.window)
            viewer.status_changed.connect(
                lambda msg: self.window.statusBar().showMessage(msg, 3000)
            )
            viewer.flybody_command_requested.connect(
                self._handle_flybody_viewer_command
            )
            viewer.region_picked.connect(self._handle_region_picked)
            self.viewer_stack.addWidget(viewer)
            self.threejs_viewer = viewer
        return self.threejs_viewer

    def is_supported(self, path: str | Path) -> bool:
        return supports_threejs_canvas(path)

    def show_model_in_viewer(
        self,
        model_path: str | Path,
        *,
        pick_mode: str = "",
        object_region_map: dict[str, str] | None = None,
    ) -> bool:
        path = Path(model_path)
        if not self.is_supported(path):
            return False
        viewer = self.ensure_threejs_viewer()
        is_zarr_source = path.suffix.lower() == ".zarr"
        is_tiff_source = path.suffix.lower() in {".tif", ".tiff"}
        try:
            if is_zarr_source:
                payload_path = self._resolve_zarr_simulation_payload(path)
                viewer.load_simulation_payload(payload_path, title=path.stem)
            elif is_tiff_source:
                payload_path = self._resolve_tiff_simulation_payload(path)
                viewer.load_simulation_payload(
                    payload_path,
                    title=path.stem,
                    asset_roots=self._atlas_asset_roots_for_tiff(path),
                )
            else:
                viewer.load_model(
                    path,
                    pick_mode=pick_mode,
                    object_region_map=object_region_map,
                )
        except Exception as exc:
            logger.warning("Failed to load model in Three.js viewer: %s", exc)
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Three.js Viewer"),
                self.window.tr("Unable to load model in Three.js canvas:\n%1").replace(
                    "%1", str(exc)
                ),
            )
            return False
        # Hide unrelated docks when switching to the 3D canvas.
        self.window.set_unrelated_docks_visible(False)
        self.window._set_active_view("threejs")
        try:
            close_action = getattr(getattr(self.window, "actions", None), "close", None)
            if close_action is not None:
                close_action.setEnabled(True)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed enabling close action for Three.js viewer", exc_info=True
            )
        if is_zarr_source:
            self.window.statusBar().showMessage(
                self.window.tr("Loaded Zarr volume %1").replace("%1", path.name), 3000
            )
        elif is_tiff_source:
            self.window.statusBar().showMessage(
                self.window.tr("Loaded TIFF volume %1").replace("%1", path.name), 3000
            )
        else:
            self.window.statusBar().showMessage(
                self.window.tr("Loaded 3D model %1").replace("%1", path.name), 3000
            )
        return True

    @staticmethod
    def _cache_filename_hash(cache_key: str) -> str:
        return hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:12]

    def _resolve_zarr_simulation_payload(self, path: Path) -> Path:
        cache_key = str(path.resolve())
        mtime_ns = int(path.stat().st_mtime_ns)
        cached = self._zarr_payload_cache.get(cache_key)
        if cached is not None and int(cached[0]) == mtime_ns and cached[1].exists():
            return cached[1]
        payload = self._build_zarr_simulation_payload(path)
        out_dir = Path(tempfile.gettempdir()) / "annolid_threejs_zarr"
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_hash = self._cache_filename_hash(cache_key)
        out_path = out_dir / f"{path.stem}_{cache_hash}_threejs_payload.json"
        atomic_write_text(
            out_path,
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )
        self._zarr_payload_cache[cache_key] = (mtime_ns, out_path)
        return out_path

    def _resolve_tiff_simulation_payload(self, path: Path) -> Path:
        overlay_paths = self._resolve_tiff_overlay_paths(path)
        cache_paths = [path]
        if overlay_paths is not None:
            cache_paths = [overlay_paths["reference"], overlay_paths["annotation"]]
            metadata_path = overlay_paths.get("metadata")
            if metadata_path is not None:
                cache_paths.append(metadata_path)
            cache_paths.extend(
                self._candidate_atlas_catalog_paths(overlay_paths["reference"].parent)
            )
        cache_key = "|".join(
            [self._TIFF_PAYLOAD_CACHE_VERSION] + [str(p.resolve()) for p in cache_paths]
        )
        mtime_ns = max(int(p.stat().st_mtime_ns) for p in cache_paths)
        cached = self._tiff_payload_cache.get(cache_key)
        if cached is not None and int(cached[0]) == mtime_ns and cached[1].exists():
            return cached[1]
        if overlay_paths is not None:
            payload = self._build_tiff_overlay_simulation_payload(
                reference_path=overlay_paths["reference"],
                annotation_path=overlay_paths["annotation"],
                metadata_path=overlay_paths.get("metadata"),
            )
            output_stem = overlay_paths["reference"].stem
        else:
            payload = self._build_tiff_simulation_payload(path)
            output_stem = path.stem
        out_dir = Path(tempfile.gettempdir()) / "annolid_threejs_tiff"
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_hash = self._cache_filename_hash(cache_key)
        out_path = out_dir / (
            f"{output_stem}_{self._TIFF_PAYLOAD_CACHE_VERSION}_{cache_hash}_threejs_payload.json"
        )
        atomic_write_text(
            out_path,
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )
        self._tiff_payload_cache[cache_key] = (mtime_ns, out_path)
        return out_path

    def show_url_in_viewer(self, url: str) -> bool:
        viewer = self.ensure_threejs_viewer()
        try:
            viewer.load_url(url)
        except Exception as exc:
            logger.warning("Failed to load URL in Three.js viewer: %s", exc)
            return False
        self.window.set_unrelated_docks_visible(False)
        self.window._set_active_view("threejs")
        try:
            close_action = getattr(getattr(self.window, "actions", None), "close", None)
            if close_action is not None:
                close_action.setEnabled(True)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed enabling close action after loading Three.js URL",
                exc_info=True,
            )
        return True

    def show_simulation_in_viewer(self, simulation_path: str | Path) -> bool:
        path = Path(simulation_path)
        if not path.exists():
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Simulation Viewer"),
                self.window.tr("Simulation file not found:\n%1").replace(
                    "%1", str(path)
                ),
            )
            return False
        viewer = self.ensure_threejs_viewer()
        started = time.perf_counter()
        payload_path = path
        try:
            payload_path = self._resolve_simulation_payload_path(path)
            viewer.load_simulation_payload(payload_path, title=path.stem)
        except Exception as exc:
            logger.warning("Failed to load simulation in Three.js viewer: %s", exc)
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Simulation Viewer"),
                self.window.tr(
                    "Unable to open FlyBody/simulation output in the 3D viewer:\n%1"
                ).replace("%1", str(exc)),
            )
            return False
        logger.info(
            "Prepared Three.js simulation view for %s using %s in %.1fms",
            path,
            payload_path,
            (time.perf_counter() - started) * 1000.0,
        )
        self.window.set_unrelated_docks_visible(False)
        self.window._set_active_view("threejs")
        self.window.statusBar().showMessage(
            self.window.tr("Loaded simulation view %1").replace("%1", path.name), 3000
        )
        return True

    def update_simulation_in_viewer(
        self, simulation_path: str | Path, *, title: str | None = None
    ) -> bool:
        path = Path(simulation_path)
        if not path.exists():
            return False
        viewer = self.ensure_threejs_viewer()
        started = time.perf_counter()
        payload_path = path
        try:
            payload_path = self._resolve_simulation_payload_path(path)
            viewer.update_simulation_payload(payload_path, title=title or path.stem)
        except Exception as exc:
            logger.warning("Failed to update simulation in Three.js viewer: %s", exc)
            return False
        logger.info(
            "Updated Three.js simulation view for %s using %s in %.1fms",
            path,
            payload_path,
            (time.perf_counter() - started) * 1000.0,
        )
        return True

    def _resolve_simulation_payload_path(self, path: Path) -> Path:
        if self._is_prebuilt_simulation_payload(path):
            return path
        return export_simulation_view_payload(path)

    @staticmethod
    def _is_prebuilt_simulation_payload(path: Path) -> bool:
        if path.suffix.lower() != ".json":
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return (
            isinstance(payload, dict) and payload.get("kind") == "annolid-simulation-v1"
        )

    def viewer_widget(self) -> Optional[ThreeJsViewerWidget]:
        return self.threejs_viewer

    def close_threejs(self) -> None:
        """Close Three.js 3D view and return to canvas."""
        # Switch back to canvas.
        try:
            self.window._set_active_view("canvas")
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed switching back to canvas when closing Three.js viewer",
                exc_info=True,
            )

    def _handle_flybody_viewer_command(self, action: str, behavior: str) -> None:
        handler = getattr(self.window, "handle_flybody_viewer_command", None)
        if callable(handler):
            handler(action, behavior)

    def _handle_region_picked(self, region_id: str) -> None:
        handler = getattr(self.window, "_onBrain3DMeshRegionPicked", None)
        if callable(handler):
            handler(str(region_id or ""))
