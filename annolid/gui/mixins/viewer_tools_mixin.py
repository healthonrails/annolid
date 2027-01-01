from __future__ import annotations

import json
import tempfile
from pathlib import Path
import subprocess
import time

from qtpy import QtWidgets

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.simulation_viewer_controller import (
    SimulationViewerController,
)
from annolid.gui.flybody_support import (
    pick_ready_flybody_runtime,
    summarize_flybody_status,
)
from annolid.gui.threejs_support import supports_threejs_canvas
from annolid.gui.threejs_examples import (
    attach_flybody_floor,
    attach_flybody_mesh,
    attach_flybody_mesh_parts,
    generate_threejs_example,
)
from annolid.simulation import run_simulation_workflow
from annolid.utils.atomic_io import atomic_write_text
from annolid.gui.qt_threads import safe_single_shot
from annolid.utils.logger import logger

_LIVE_FLYBODY_EXAMPLE_STEPS = 96
_LIVE_FLYBODY_EXAMPLE_SEED = 7
_LIVE_FLYBODY_EXAMPLE_CACHE_TTL_SECONDS = 300.0
_LIVE_FLYBODY_SUBPROCESS_TIMEOUT_SECONDS = 45.0
_LIVE_FLYBODY_PAYLOAD_VERSION = 3


def _is_recent_live_flybody_payload(
    payload_path: str | Path,
    *,
    max_age_seconds: float = _LIVE_FLYBODY_EXAMPLE_CACHE_TTL_SECONDS,
    behavior: str | None = None,
    controller: str | None = None,
) -> bool:
    path = Path(payload_path)
    if not path.exists():
        return False
    try:
        age_seconds = time.time() - path.stat().st_mtime
        if age_seconds < 0 or age_seconds > max_age_seconds:
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("kind") != "annolid-simulation-v1":
        return False
    adapter = str(payload.get("adapter") or "")
    if adapter != "flybody-live":
        return False
    metadata = payload.get("metadata") or {}
    run_metadata = metadata.get("run_metadata") or {}
    if int(run_metadata.get("payload_version") or 0) != _LIVE_FLYBODY_PAYLOAD_VERSION:
        return False
    if behavior is not None and str(run_metadata.get("behavior") or "") != str(
        behavior
    ):
        return False
    if controller is not None and str(run_metadata.get("controller") or "") != str(
        controller
    ):
        return False
    return True


def _run_logged_subprocess(
    command: list[str],
    *,
    cwd: str | Path,
    timeout_seconds: float,
) -> None:
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log_file:
        try:
            subprocess.run(
                command,
                cwd=str(Path(cwd)),
                check=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_seconds,
            )
            return
        except subprocess.TimeoutExpired as exc:
            log_file.seek(0)
            log_tail = log_file.read()[-4000:].strip()
            detail = (
                f"Timed out after {timeout_seconds:.0f}s."
                if not log_tail
                else f"Timed out after {timeout_seconds:.0f}s.\n\n{log_tail}"
            )
            raise RuntimeError(detail) from exc
        except subprocess.CalledProcessError as exc:
            log_file.seek(0)
            log_tail = log_file.read()[-4000:].strip()
            detail = (
                f"Command exited with status {exc.returncode}."
                if not log_tail
                else f"Command exited with status {exc.returncode}.\n\n{log_tail}"
            )
            raise RuntimeError(detail) from exc


def _read_log_tail(path: str | Path, *, max_chars: int = 4000) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except Exception:
        return ""
    return text[-max_chars:].strip()


def _prepare_live_flybody_view_payload(
    payload_path: str | Path,
    *,
    base_dir: str | Path,
) -> str:
    payload_file = Path(payload_path)
    payload = json.loads(payload_file.read_text(encoding="utf-8"))
    frames = payload.get("frames") or []
    has_articulated_parts = any(
        isinstance(frame, dict) and bool(frame.get("body_poses")) for frame in frames
    )
    if has_articulated_parts:
        payload = attach_flybody_mesh_parts(payload, base_dir)
    if not payload.get("mesh"):
        payload = attach_flybody_mesh(payload, base_dir)
    payload = attach_flybody_floor(payload)
    floor = (payload.get("environment") or {}).get("floor") or {}
    model_scale = float(
        ((frames or [{}])[0].get("model_pose") or {}).get("scale") or 7.5
    )
    if isinstance(floor.get("position"), list) and len(floor["position"]) >= 3:
        floor_position = floor["position"]
        normalized_floor = dict(floor)
        normalized_floor["position"] = [
            0.0,
            float(floor_position[2]) * model_scale,
            0.0,
        ]
        payload["environment"] = dict(payload.get("environment") or {})
        payload["environment"]["floor"] = normalized_floor
    payload.setdefault("display", {})
    payload["display"].update(
        {
            "show_points": False,
            "show_labels": False,
            "show_edges": False,
            "show_trails": False,
        }
    )
    payload["playback"] = {
        "autoplay": True,
        "loop": True,
        "interval_ms": 42,
    }
    atomic_write_text(
        payload_file,
        json.dumps(payload, separators=(",", ":")),
        encoding="utf-8",
    )
    return str(payload_file)


def _simulation_viewer_controller_for(host: object) -> SimulationViewerController:
    return resolve_window_controller(
        host,
        mixin_cls=ViewerToolsMixin,
        prop_name="simulation_viewer_controller",
        cache_attr="_simulation_viewer_controller",
        factory=SimulationViewerController,
    )


class ViewerToolsMixin:
    """3D viewer and PCA map UI helpers."""

    @property
    def simulation_viewer_controller(self) -> SimulationViewerController:
        return _simulation_viewer_controller_for(self)

    def _normalize_3d_source_path(self, source_path: str | Path) -> str:
        raw = str(source_path or "").strip()
        if not raw:
            return ""
        path = Path(raw).expanduser()
        parts = [path, *path.parents]
        for candidate in parts:
            if str(candidate.suffix or "").lower() == ".zarr":
                return str(candidate)
        return str(path)

    def _resolve_picked_3d_source(
        self,
        *,
        selected_paths: list[str] | None = None,
        current_dir: str = "",
        hinted_path: str = "",
    ) -> str | None:
        for candidate in list(selected_paths or []):
            normalized = self._normalize_3d_source_path(candidate)
            if self._is_openable_3d_source(normalized):
                return normalized
        if hinted_path:
            normalized = self._normalize_3d_source_path(hinted_path)
            if self._is_openable_3d_source(normalized):
                return normalized
        if current_dir:
            normalized = self._normalize_3d_source_path(current_dir)
            if (
                normalized
                and normalized != "."
                and self._is_openable_3d_source(normalized)
            ):
                return normalized
        return None

    def _is_openable_3d_source(self, source_path: str | Path) -> bool:
        path = Path(str(source_path or "").strip()).expanduser()
        if not path.exists():
            return False
        if path.is_dir():
            return path.suffix.lower() == ".zarr"
        suffix = path.suffix.lower()
        return suffix == ".json" or supports_threejs_canvas(path)

    def _resolve_threejs_manager(self):
        manager = getattr(self, "threejs_manager", None)
        if manager is not None:
            return manager
        ensure_fn = getattr(self, "ensure_threejs_manager", None)
        if not callable(ensure_fn):
            return None
        try:
            manager = ensure_fn()
        except Exception:
            manager = None
        return manager

    def _show_flybody_static_example(self, manager) -> bool:
        from annolid.gui.threejs_examples import default_threejs_examples_dir

        try:
            base_dir = default_threejs_examples_dir()
            example_path = generate_threejs_example("flybody_simulation_json", base_dir)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("FlyBody 3D Example"),
                self.tr("Failed to generate FlyBody example:\n%1").replace(
                    "%1", str(exc)
                ),
            )
            return False
        if manager.show_simulation_in_viewer(example_path):
            self.statusBar().showMessage(
                self.tr(
                    "Loaded FlyBody 3D example. Start a live simulation when ready."
                ),
                5000,
            )
            return True
        return False

    def _detect_existing_3d_source(self) -> str | None:
        source_path = None
        try:
            from annolid.data import videos as _videos_mod

            if (
                isinstance(self.video_loader, _videos_mod.TiffStackVideo)
                and self.video_file
            ):
                source_path = str(self.video_file)
        except (ImportError, OSError, AttributeError, TypeError):
            logger.debug(
                "Failed checking whether active video_loader is a TiffStackVideo",
                exc_info=True,
            )

        if source_path and supports_threejs_canvas(source_path):
            return source_path

        current_image = Path(str(getattr(self, "imagePath", "") or "")).expanduser()
        if current_image.exists() and supports_threejs_canvas(current_image):
            return str(current_image)
        return None

    def _pick_3d_source_from_dialog(self) -> str | None:
        start_dir = (
            str(Path(self.filename).parent) if getattr(self, "filename", None) else "."
        )
        filters = self.tr(
            "3D sources (*.ply *.csv *.xyz *.stl *.STL *.obj *.OBJ *.glb *.gltf *.zarr *.tif *.tiff *.json *.jpg *.jpeg *.png *.webp *.bmp *.gif);;All files (*.*)"
        )
        dialog = QtWidgets.QFileDialog(
            self, self.tr("Choose 3D Model/Simulation Source")
        )
        dialog.setDirectory(start_dir)
        dialog.setNameFilter(filters)
        # AnyFile keeps the non-native dialog from treating .zarr stores only as
        # navigable folders; selected paths are validated before use.
        dialog.setFileMode(QtWidgets.QFileDialog.AnyFile)
        dialog.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)
        dialog.setOption(QtWidgets.QFileDialog.ReadOnly, True)
        hinted_source = {"path": ""}

        def _accept_zarr_dir(candidate_path: str) -> None:
            normalized = self._normalize_3d_source_path(candidate_path)
            if not normalized:
                return
            path = Path(normalized)
            if path.exists() and path.is_dir() and path.suffix.lower() == ".zarr":
                hinted_source["path"] = normalized
                safe_single_shot(dialog, 0, dialog.accept)

        dialog.directoryEntered.connect(_accept_zarr_dir)
        dialog.currentChanged.connect(_accept_zarr_dir)
        paths: list[str] = []
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            paths = dialog.selectedFiles()
        try:
            current_dir = str(dialog.directory().absolutePath() or "").strip()
        except Exception:
            current_dir = ""
        return self._resolve_picked_3d_source(
            selected_paths=paths,
            current_dir=current_dir,
            hinted_path=str(hinted_source.get("path", "") or ""),
        )

    def open_3d_viewer(self):
        """Open Annolid's Three.js 3D viewer for model/simulation sources."""
        source_path = (
            self._detect_existing_3d_source() or self._pick_3d_source_from_dialog()
        )
        if source_path:
            logger.info("3D viewer: selected source '%s'.", source_path)
        if not source_path:
            logger.info("3D viewer: no source selected.")
            return

        manager = self._resolve_threejs_manager()
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("3D Viewer"),
                self.tr("Three.js viewer is not available in this session."),
            )
            return

        try:
            suffix = Path(source_path).suffix.lower()
        except Exception:
            suffix = ""

        if suffix == ".json":
            if manager.show_simulation_in_viewer(source_path):
                logger.info(
                    "3D viewer: Three.js simulation opened for '%s'.", source_path
                )
                return
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("3D Viewer"),
                self.tr(
                    "Unable to open JSON source in Three.js viewer.\n\n"
                    f"Source: {source_path}"
                ),
            )
            return

        if manager.is_supported(source_path):
            if manager.show_model_in_viewer(source_path):
                logger.info("3D viewer: Three.js model opened for '%s'.", source_path)
                return
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("3D Viewer"),
                self.tr(
                    f"Unable to open model in Three.js viewer.\n\nSource: {source_path}"
                ),
            )
            return

        supported = ".stl, .obj, .ply, .csv, .xyz, .glb, .gltf, volume .zarr/.tif/.tiff, simulation .json, 360 panorama (.jpg/.jpeg/.png/.webp/.bmp/.gif)"
        QtWidgets.QMessageBox.information(
            self,
            self.tr("Unsupported 3D Source"),
            self.tr(
                "This 3D source format is not supported by the Three.js viewer.\n\n"
                f"Source: {source_path}\n"
                f"Detected suffix: {suffix or '(none)'}\n\n"
                f"Supported sources: {supported}"
            ),
        )

    def open_threejs_example(self, example_id: str):
        from annolid.gui.threejs_examples import default_threejs_examples_dir
        from annolid.gui.widgets.web_viewer_helpers import (
            _is_safe_external_browser_url,
        )

        manager = self._resolve_threejs_manager()
        if manager is None:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Three.js Examples"),
                self.tr("Three.js canvas is not available in this session."),
            )
            return
        try:
            base_dir = default_threejs_examples_dir()
            example_path = generate_threejs_example(example_id, base_dir)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Three.js Examples"),
                self.tr("Failed to generate example:\n%1").replace("%1", str(exc)),
            )
            return
        if example_path.suffix.lower() == ".json":
            if manager.show_simulation_in_viewer(example_path):
                if example_id == "flybody_simulation_json":
                    self.statusBar().showMessage(
                        self.tr(
                            "Loaded FlyBody 3D example. Use the FlyBody controls in the 3D viewer for live motion."
                        ),
                        6000,
                    )
                return
        if not manager.show_model_in_viewer(example_path):
            # If it's an HTML file, we can try to open it directly if the manager supports it
            # or use the system browser.
            if example_path.suffix.lower() == ".html":
                from annolid.gui.widgets.threejs_viewer_server import (
                    _ensure_threejs_http_server,
                )

                base_url = _ensure_threejs_http_server()
                url = f"{base_url}/threejs/{example_path.name}"
                if hasattr(
                    manager, "show_url_in_viewer"
                ) and manager.show_url_in_viewer(url):
                    return
                if _is_safe_external_browser_url(url):
                    import webbrowser

                    webbrowser.open(url)
                return

            QtWidgets.QMessageBox.warning(
                self,
                self.tr("Three.js Examples"),
                self.tr("Unable to open generated example in Three.js viewer."),
            )

    def start_live_flybody_example(self) -> None:
        _simulation_viewer_controller_for(self).start_live_flybody_example()

    def _start_live_flybody_behavior_example(
        self, *, behavior: str, label: str
    ) -> None:
        _simulation_viewer_controller_for(self).start_live_flybody_behavior_example(
            behavior=behavior, label=label
        )

    def handle_flybody_viewer_command(self, action: str, behavior: str) -> None:
        _simulation_viewer_controller_for(self).handle_flybody_viewer_command(
            action, behavior
        )

    def _flybody_runtime_summary_lines(self) -> tuple[list[str], bool]:
        return _simulation_viewer_controller_for(self).flybody_runtime_summary_lines(
            summarize_fn=summarize_flybody_status
        )

    def show_flybody_status_dialog(self) -> None:
        _simulation_viewer_controller_for(self).show_flybody_status_dialog()

    def show_rat_ncap_status_dialog(self) -> None:
        _simulation_viewer_controller_for(self).show_rat_ncap_status_dialog()

    def _start_live_flybody_example(
        self, manager, *, behavior: str, label: str
    ) -> bool:
        return _simulation_viewer_controller_for(self).start_live_flybody_process(
            manager,
            behavior=behavior,
            label=label,
            is_recent_payload_fn=_is_recent_live_flybody_payload,
            pick_runtime_fn=pick_ready_flybody_runtime,
            generate_example_fn=generate_threejs_example,
            prepare_payload_fn=_prepare_live_flybody_view_payload,
            read_log_tail_fn=_read_log_tail,
        )

    def _stop_live_flybody_example(self) -> None:
        _simulation_viewer_controller_for(self).stop_live_flybody_example()

    def install_flybody_optional(self) -> None:
        _simulation_viewer_controller_for(self).install_flybody_optional(
            run_logged_subprocess_fn=_run_logged_subprocess
        )

    def open_simulation_studio(self, *, initial_tab: str = "mouse_mujoco"):
        return _simulation_viewer_controller_for(self).open_simulation_studio(
            initial_tab=initial_tab
        )

    def open_simulation_3d_viewer(self) -> None:
        _simulation_viewer_controller_for(self).open_simulation_3d_viewer()

    def run_simulation_3d_viewer(self) -> None:
        _simulation_viewer_controller_for(self).run_simulation_3d_viewer(
            run_simulation_workflow_fn=run_simulation_workflow,
        )

    def _on_pca_map_started(self):
        self.statusBar().showMessage(self.tr("Computing PCA feature map…"))

    def _on_pca_map_finished(self, payload: dict) -> None:
        if not self.pca_map_action.isChecked():
            return
        overlay = payload.get("overlay_rgba")
        self.canvas.setPCAMapOverlay(overlay)
        cluster_labels = payload.get("cluster_labels") or []
        if cluster_labels:
            labels_text = ", ".join(cluster_labels)
            message = self.tr("PCA clustering ready (%s)") % labels_text
        else:
            message = self.tr("PCA feature map ready.")
        self.statusBar().showMessage(message, 4000)

    def _on_pca_map_error(self, message: str) -> None:
        self.canvas.setPCAMapOverlay(None)
        QtWidgets.QMessageBox.warning(
            self,
            self.tr("PCA Feature Map"),
            message,
        )
        self._deactivate_pca_map()

    def _open_pca_map_settings(self):
        controller = getattr(self, "dino_controller", None)
        if controller is None and hasattr(self, "ensure_dino_controller"):
            try:
                controller = self.ensure_dino_controller()
            except Exception:
                controller = None
        if controller is not None:
            controller.open_pca_map_settings()
